"""Pluggable tool suite + generic MCP client bridge for faf live (duplex & chat_bridge).

Safety tiers:
  - public:     safe for external/guest preview links (time, timer, weather, calculate, convert_units)
  - local:      available on Tailscale/LAN sessions (ask_expert, web_search, fetch_page, capture_snapshot, save_note)
  - privileged: opt-in external MCP servers and fleet status (mcp_*, get_fleet_status_summary)
"""
from __future__ import annotations

import ast
import asyncio
import ipaddress
import json
import math
import operator
import os
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse
from zoneinfo import ZoneInfo

import httpx

# ---------- Safe AST math evaluator ----------

_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def safe_calculate(expr: str) -> float:
    cleaned = expr.strip().replace("^", "**")
    if len(cleaned) > 200:
        raise ValueError("Expression too long")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id.lower() in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id.lower()]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id.lower())
            if fn is None:
                raise ValueError(f"Unsupported function: {node.func.id}")
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")

    return _eval(tree)


# ---------- Unit conversions ----------

_UNIT_GROUPS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "millimetre": 0.001, "millimetres": 0.001,
        "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01, "centimetre": 0.01, "centimetres": 0.01,
        "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
        "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0,
        "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
        "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
        "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
        "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
    },
    "mass": {
        "mg": 1e-6, "milligram": 1e-6, "milligrams": 1e-6,
        "g": 0.001, "gram": 0.001, "grams": 0.001,
        "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
        "t": 1000.0, "tonne": 1000.0, "tonnes": 1000.0,
        "oz": 0.028349523125, "ounce": 0.028349523125, "ounces": 0.028349523125,
        "lb": 0.45359237, "lbs": 0.45359237, "pound": 0.45359237, "pounds": 0.45359237,
        "st": 6.35029318, "stone": 6.35029318,
    },
    "volume": {
        "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001, "millilitre": 0.001, "millilitres": 0.001,
        "l": 1.0, "litre": 1.0, "litres": 1.0, "liter": 1.0, "liters": 1.0,
        "tsp": 0.00492892, "tbsp": 0.0147868, "floz": 0.0295735, "cup": 0.236588, "cups": 0.236588,
        "pt": 0.473176, "pint": 0.568261, "pints": 0.568261, "gal": 3.78541, "gallon": 3.78541, "gallons": 3.78541,
    },
    "speed": {
        "mps": 1.0, "m/s": 1.0, "kph": 1 / 3.6, "km/h": 1 / 3.6, "mph": 0.44704, "knot": 0.514444, "knots": 0.514444,
    },
    "data": {
        "b": 1.0, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
        "kib": 1024.0, "mib": 1024.0**2, "gib": 1024.0**3, "tib": 1024.0**4,
    },
}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    fu = re.sub(r"\s+", "", from_unit.strip().lower())
    tu = re.sub(r"\s+", "", to_unit.strip().lower())
    # Temperature special case
    temp_map = {"c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k"}
    if fu in temp_map and tu in temp_map:
        fc, tc = temp_map[fu], temp_map[tu]
        c = value if fc == "c" else ((value - 32.0) * 5.0 / 9.0 if fc == "f" else value - 273.15)
        out = c if tc == "c" else (c * 9.0 / 5.0 + 32.0 if tc == "f" else c + 273.15)
        return {"value": value, "from": from_unit, "to": to_unit, "result": round(out, 4)}

    for group, table in _UNIT_GROUPS.items():
        if fu in table and tu in table:
            res = value * table[fu] / table[tu]
            return {"value": value, "from": from_unit, "to": to_unit, "group": group, "result": round(res, 6)}
    return {"error": f"Cannot convert '{from_unit}' to '{to_unit}'"}


# ---------- SSRF guard for fetch_page ----------

def _is_safe_public_url(url: str) -> tuple[bool, str]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "Only http/https URLs are allowed"
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local") or host.endswith(".ts.net"):
        return False, "Private/local hostnames are blocked"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        for _, _, _, _, sockaddr in infos:
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, "Private IP ranges are blocked"
    except Exception as exc:
        return False, f"DNS lookup failed: {exc}"
    return True, ""


# ---------- Generic MCP Bridge (Streamable HTTP JSON-RPC 2.0) ----------

class McpBridge:
    """Lightweight generic MCP client for Streamable HTTP JSON-RPC 2.0 MCP servers.

    Configured via FAF_MCP_SERVERS JSON env var, e.g.:
      [{"name": "ha", "url": "http://127.0.0.1:8123/mcp", "headers": {"Authorization": "Bearer ..."}}]
    """

    def __init__(self) -> None:
        self._servers: list[dict[str, Any]] = []
        self._tools: dict[str, dict[str, Any]] = {}  # prefixed_name -> {server, remote_name, schema}
        self._loaded = False

    def _parse_config(self) -> list[dict[str, Any]]:
        raw = os.environ.get("FAF_MCP_SERVERS", "").strip()
        if not raw:
            return []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [s for s in data if isinstance(s, dict) and s.get("name") and s.get("url")]
        except Exception as exc:
            print(f"[mcp] invalid FAF_MCP_SERVERS JSON: {exc}", flush=True)
        return []

    async def _rpc(self, server: dict[str, Any], method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if isinstance(server.get("headers"), dict):
            headers.update({str(k): str(v) for k, v in server["headers"].items()})
        if server.get("_session_id"):
            headers["Mcp-Session-Id"] = server["_session_id"]
        payload = {"jsonrpc": "2.0", "id": int(time.time() * 1000) & 0x7FFFFFFF, "method": method, "params": params or {}}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(str(server["url"]), json=payload, headers=headers)
            sid = resp.headers.get("mcp-session-id")
            if sid:
                server["_session_id"] = sid
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "text/event-stream" in ct:
                for line in resp.text.splitlines():
                    if line.startswith("data:"):
                        try:
                            return json.loads(line[5:].strip())
                        except Exception:
                            continue
                return {}
            return resp.json()

    async def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._servers = self._parse_config()
        for srv in self._servers:
            sname = re.sub(r"[^a-z0-9_]", "_", str(srv["name"]).lower())
            try:
                await self._rpc(srv, "initialize", {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "faf-live", "version": "0.2.0"},
                })
                res = await self._rpc(srv, "tools/list", {})
                tools = (res.get("result") or {}).get("tools") or []
                for t in tools:
                    rname = str(t.get("name") or "")
                    if not rname:
                        continue
                    pname = f"mcp_{sname}_{re.sub(r'[^a-zA-Z0-9_]', '_', rname)}"
                    self._tools[pname] = {
                        "server": srv,
                        "remote_name": rname,
                        "schema": {
                            "type": "function",
                            "function": {
                                "name": pname,
                                "description": f"[MCP:{sname}] {t.get('description') or rname}",
                                "parameters": t.get("inputSchema") or {"type": "object", "properties": {}},
                            },
                        },
                    }
                print(f"[mcp] connected '{sname}': {len(tools)} tools", flush=True)
            except Exception as exc:
                print(f"[mcp] server '{sname}' skipped: {exc}", flush=True)

    def schemas(self) -> list[dict[str, Any]]:
        return [entry["schema"] for entry in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        entry = self._tools.get(name)
        if not entry:
            return {"error": f"Unknown MCP tool: {name}"}
        try:
            res = await self._rpc(entry["server"], "tools/call", {
                "name": entry["remote_name"],
                "arguments": args or {},
            })
            if "error" in res:
                return {"error": str(res["error"])}
            content = (res.get("result") or {}).get("content") or []
            texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
            return {"ok": True, "result": "\n".join(t for t in texts if t)[:2000] or json.dumps(res.get("result"))[:1000]}
        except Exception as exc:
            return {"error": f"MCP call failed: {exc}"}


_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "rime fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light showers",
    81: "showers",
    82: "heavy showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm with hail",
}


# ---------- Built-in Tool Registry ----------

TOOL_TIERS: dict[str, str] = {
    "get_current_time": "public",
    "set_timer": "public",
    "get_weather": "public",
    "calculate": "public",
    "convert_units": "public",
    "web_search": "local",
    "fetch_page": "local",
    "ask_expert": "local",
    "capture_snapshot": "local",
    "save_note": "local",
    "get_fleet_status_summary": "privileged",
}

BUILTIN_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in a given IANA timezone (default UTC).",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string", "description": "IANA timezone e.g. Europe/Dublin, America/New_York, UTC"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a countdown timer in the user's browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "description": "Duration in seconds (1 to 86400)"},
                    "label": {"type": "string", "description": "Short timer label"},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather, temperature, wind, and sky condition for a city or place.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City or place name"}},
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a single exact mathematical expression (arithmetic, powers, sqrt, trig, logs).",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '(149.99 * 1.23) / 4'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert one quantity between units of length, mass, volume, temperature, speed, or data size.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live web for current facts, news, prices, or documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "description": "1 to 5 (default 4)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch and extract readable text from a public HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_expert",
            "description": "Hand a multi-step problem, engineering or planning question, coding/debugging task, or explicit expert request to the background expert model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Clear self-contained question for the expert model"},
                    "context": {"type": "string", "description": "Optional extra context from what you see or heard"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_snapshot",
            "description": "Save the current live camera or screen-share frame with a short label.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string", "description": "Short description for the saved snapshot"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a voice note to a timestamped Markdown file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fleet_status_summary",
            "description": "Check whether the voice assistant and local expert are online.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# ---------- Live Duplex Tool-Call Parsing ----------

_TOOL_TAG_RE = re.compile(
    r"\[\[TOOL:([a-zA-Z0-9_]+)\s*(\{.*?\})?\]\]|<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


def extract_duplex_tool_calls(text: str) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    """Extract tool tags from duplex spoken text, returning (clean_text, [(name, args), ...])."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for m in _TOOL_TAG_RE.finditer(text or ""):
        if m.group(1):
            name = m.group(1)
            raw_args = m.group(2) or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {}
            except Exception:
                args = {}
            calls.append((name, args))
        elif m.group(3):
            try:
                obj = json.loads(m.group(3))
                name = str(obj.get("name") or "")
                args = obj.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                if name and isinstance(args, dict):
                    calls.append((name, args))
            except Exception:
                pass
    clean = _TOOL_TAG_RE.sub("", text or "").strip()
    clean = re.sub(r"\s{2,}", " ", clean)
    return clean, calls


class StreamingToolTagFilter:
    """Incrementally strips [[TOOL:...]] and <tool_call>...</tool_call> across chunk boundaries.

    Returns (visible_text, completed_calls, suppressing_audio) per chunk so partial
    tool-call JSON is neither leaked into captions nor spoken aloud.
    """

    _OPEN_MARKERS = ("[[TOOL:", "<tool_call>")
    _CLOSE_FOR = {"[[TOOL:": "]]", "<tool_call>": "</tool_call>"}
    _MAX_TAG_CHARS = 2000

    def __init__(self) -> None:
        self._buf = ""
        self._active_open: str | None = None
        self._trim_extra_close_bracket = False

    def reset(self) -> None:
        self._buf = ""
        self._active_open = None
        self._trim_extra_close_bracket = False

    @property
    def in_tag(self) -> bool:
        return self._active_open is not None

    def feed(self, chunk: str) -> tuple[str, list[tuple[str, dict[str, Any]]], bool]:
        if chunk:
            self._buf += chunk
        if self._trim_extra_close_bracket and self._buf:
            stripped = self._buf.lstrip("]")
            if stripped != self._buf:
                self._buf = stripped
            if self._buf:
                self._trim_extra_close_bracket = False
        visible_parts: list[str] = []
        calls: list[tuple[str, dict[str, Any]]] = []
        suppressing = self._active_open is not None

        while self._buf:
            if self._active_open is not None:
                close_tok = self._CLOSE_FOR[self._active_open]
                end_idx = self._buf.find(close_tok)
                if end_idx == -1:
                    if len(self._buf) > self._MAX_TAG_CHARS:
                        visible_parts.append(self._buf)
                        self._buf = ""
                        self._active_open = None
                    else:
                        suppressing = True
                    break
                full_tag = self._buf[: end_idx + len(close_tok)]
                self._buf = self._buf[end_idx + len(close_tok) :]
                if close_tok == "]]":
                    self._buf = self._buf.lstrip("]")
                    self._trim_extra_close_bracket = not self._buf
                self._active_open = None
                suppressing = True
                _, parsed = extract_duplex_tool_calls(full_tag)
                calls.extend(parsed)
                continue

            # Find earliest complete opening marker
            best_idx = -1
            best_marker: str | None = None
            for m in self._OPEN_MARKERS:
                idx = self._buf.find(m)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_marker = m

            if best_idx != -1 and best_marker is not None:
                if best_idx > 0:
                    visible_parts.append(self._buf[:best_idx])
                self._buf = self._buf[best_idx:]
                self._active_open = best_marker
                suppressing = True
                continue

            # Hold back only a trailing prefix that could still complete an opening marker
            hold = 0
            for m in self._OPEN_MARKERS:
                max_k = min(len(m) - 1, len(self._buf))
                for k in range(max_k, 0, -1):
                    if self._buf.endswith(m[:k]) and k > hold:
                        hold = k
                        break
            if hold > 0:
                if len(self._buf) > hold:
                    visible_parts.append(self._buf[:-hold])
                self._buf = self._buf[-hold:]
                suppressing = suppressing or True
            else:
                visible_parts.append(self._buf)
                self._buf = ""
            break

        visible = re.sub(r"\s{2,}", " ", "".join(visible_parts)).strip()
        return visible, calls, suppressing

    def flush(self) -> str:
        """Flush any non-tag trailing partial prefix (e.g. a lone '[') at end of turn."""
        if self._active_open is not None:
            self.reset()
            return ""
        rem = self._buf
        self.reset()
        return rem.strip()


def build_duplex_tools_prompt(schemas: list[dict[str, Any]]) -> str:
    if not schemas:
        return ""
    instant_lines: list[str] = []
    expert_line: str | None = None
    tool_names: set[str] = set()
    for s in schemas:
        fn = s.get("function") or {}
        name = fn.get("name", "")
        tool_names.add(name)
        desc = (fn.get("description") or "").strip().split(".")[0]
        props = list(((fn.get("parameters") or {}).get("properties") or {}).keys())
        args_hint = ", ".join(f'"{p}": ...' for p in props)
        if name == "ask_expert":
            expert_line = (
                "- ask_expert(question, context): Multi-step reasoning, cutting or layout plans, "
                "engineering specs, coding/debugging, or whenever the user says 'ask the expert'. "
                'Tag: [[TOOL:ask_expert {"question": "<self-contained question>"}]]'
            )
        else:
            instant_lines.append(f"- {name}({', '.join(props)}): {desc} -> [[TOOL:{name} {{{args_hint}}}]]")

    out = [
        "\n\nTool rules:",
        "When a request matches a tool below, start your VERY FIRST token with [[TOOL: and emit only that tag.",
        "Instant tools (result comes right back before you answer; do not narrate the lookup):",
        *instant_lines,
    ]
    if expert_line:
        out.extend([
            "Background tool (runs asynchronously; after emitting the tag you may briefly say it's with the expert and keep chatting normally):",
            expert_line,
        ])

    examples: list[str] = ["\nExamples:"]
    if "get_weather" in tool_names:
        examples.append('User: What is the weather in Galway right now?\nAssistant: [[TOOL:get_weather {"location": "Galway"}]]')
    if "get_current_time" in tool_names:
        examples.append('User: What time is it in Tokyo?\nAssistant: [[TOOL:get_current_time {"timezone": "Asia/Tokyo"}]]')
    if "set_timer" in tool_names:
        examples.append('User: Set a 5 minute pasta timer.\nAssistant: [[TOOL:set_timer {"seconds": 300, "label": "pasta"}]]')
    if "convert_units" in tool_names:
        examples.append('User: Convert 10 miles to km.\nAssistant: [[TOOL:convert_units {"value": 10, "from_unit": "miles", "to_unit": "km"}]]')
    if "calculate" in tool_names:
        examples.append('User: What is 18% of 240?\nAssistant: [[TOOL:calculate {"expression": "240 * 0.18"}]]')
    if "web_search" in tool_names:
        examples.append('User: Search the web for the latest Linux kernel release.\nAssistant: [[TOOL:web_search {"query": "latest Linux kernel release"}]]')
    if "ask_expert" in tool_names:
        examples.append('User: Ask the expert how to write a retry decorator in Python.\nAssistant: [[TOOL:ask_expert {"question": "How do I write a retry decorator with backoff in Python?"}]]')
    out.extend(examples)
    return "\n".join(out)


# ---------- Tool Registry + Executor ----------

class LiveToolRegistry:
    """Manages built-in tools + optional MCP bridge with per-session safety tier filtering."""

    def __init__(self, data_dir: Path, probe_fn: Any) -> None:
        self.data_dir = data_dir
        self._probe_fn = probe_fn
        self.mcp = McpBridge()

    async def get_schemas(self, *, is_cf_guest: bool) -> list[dict[str, Any]]:
        allowed_tiers = {"public"} if is_cf_guest else {"public", "local", "privileged"}
        has_searx = bool(os.environ.get("FAF_SEARXNG_URL", "").strip())
        out = [
            s for s in BUILTIN_TOOL_SCHEMAS
            if TOOL_TIERS.get((s.get("function") or {}).get("name", ""), "local") in allowed_tiers
            and ((s.get("function") or {}).get("name") != "web_search" or has_searx)
        ]
        if "privileged" in allowed_tiers:
            await self.mcp.ensure_loaded()
            out.extend(self.mcp.schemas())
        return out

    def is_allowed(self, name: str, *, is_cf_guest: bool) -> bool:
        if not is_cf_guest:
            return True
        return TOOL_TIERS.get(name, "privileged") == "public"

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        faf_url: str,
        is_cf_guest: bool,
        latest_frame_jpeg: bytes | None = None,
    ) -> dict[str, Any]:
        if not self.is_allowed(name, is_cf_guest=is_cf_guest):
            return {"error": f"Tool '{name}' is disabled on guest preview sessions"}

        if name == "get_current_time":
            tz_name = str(args.get("timezone") or "UTC").strip()
            try:
                tz = ZoneInfo(tz_name)
            except Exception:
                tz = timezone.utc
                tz_name = "UTC"
            now = datetime.now(tz)
            return {"timezone": tz_name, "time": now.strftime("%Y-%m-%d %H:%M:%S %Z"), "unix": int(now.timestamp())}

        if name == "set_timer":
            secs = max(1, min(86400, int(args.get("seconds", 60))))
            label = str(args.get("label") or f"{secs}s timer")[:60]
            return {"ok": True, "seconds": secs, "label": label, "client_action": "start_timer"}

        if name == "calculate":
            try:
                val = safe_calculate(str(args.get("expression") or ""))
                return {"expression": str(args.get("expression")), "result": round(val, 8) if abs(val) < 1e12 else val}
            except Exception as exc:
                return {"error": f"Calculation error: {exc}"}

        if name == "convert_units":
            try:
                return convert_units(float(args["value"]), str(args["from_unit"]), str(args["to_unit"]))
            except Exception as exc:
                return {"error": f"Conversion error: {exc}"}

        if name == "get_weather":
            loc = str(args.get("location") or "").strip()
            if not loc:
                return {"error": "location is required"}
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    g = await client.get(
                        f"https://geocoding-api.open-meteo.com/v1/search?name={quote_plus(loc)}&count=1&language=en&format=json"
                    )
                    g.raise_for_status()
                    res = (g.json().get("results") or [])
                    if not res:
                        return {"error": f"Location not found: {loc}"}
                    place = res[0]
                    lat, lon = place["latitude"], place["longitude"]
                    w = await client.get(
                        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                        "&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"
                    )
                    w.raise_for_status()
                    cur = w.json().get("current") or {}
                    wmo = cur.get("weather_code")
                    cond = _WMO_WEATHER_CODES.get(int(wmo), "unknown") if isinstance(wmo, (int, float)) else "unknown"
                    return {
                        "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
                        "condition": cond,
                        "temp_c": cur.get("temperature_2m"),
                        "feels_like_c": cur.get("apparent_temperature"),
                        "humidity_pct": cur.get("relative_humidity_2m"),
                        "wind_kph": cur.get("wind_speed_10m"),
                    }
            except Exception as exc:
                return {"error": f"Weather lookup failed: {exc}"}

        if name == "web_search":
            q = str(args.get("query") or "").strip()
            if not q:
                return {"error": "query is required"}
            max_res = max(1, min(5, int(args.get("max_results", 4))))
            searx = os.environ.get("FAF_SEARXNG_URL", "").strip().rstrip("/")
            try:
                async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
                    if searx:
                        r = await client.get(f"{searx}/search", params={"q": q, "format": "json"})
                        r.raise_for_status()
                        items = [
                            {"title": it.get("title", ""), "url": it.get("url", ""), "snippet": (it.get("content") or "")[:240]}
                            for it in (r.json().get("results") or [])[:max_res]
                        ]
                        return {"query": q, "results": items}
                    # Zero-key DuckDuckGo Instant Answer fallback
                    r = await client.get(
                        "https://api.duckduckgo.com/",
                        params={"q": q, "format": "json", "no_html": "1", "skip_disambig": "1"},
                    )
                    r.raise_for_status()
                    d = r.json()
                    items = []
                    if d.get("AbstractText"):
                        items.append({"title": d.get("Heading", q), "url": d.get("AbstractURL", ""), "snippet": d["AbstractText"][:300]})
                    for topic in (d.get("RelatedTopics") or [])[:max_res]:
                        if isinstance(topic, dict) and topic.get("Text"):
                            items.append({"title": topic["Text"][:80], "url": topic.get("FirstURL", ""), "snippet": topic["Text"][:240]})
                    return {"query": q, "results": items[:max_res]}
            except Exception as exc:
                return {"error": f"Search failed: {exc}"}

        if name == "fetch_page":
            url = str(args.get("url") or "").strip()
            ok, reason = _is_safe_public_url(url)
            if not ok:
                return {"error": reason}
            try:
                async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
                    r = await client.get(url, headers={"User-Agent": "faf-live/0.2"})
                    r.raise_for_status()
                    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.I | re.S)
                    txt = re.sub(r"<[^>]+>", " ", raw)
                    txt = re.sub(r"\s+", " ", txt).strip()
                    return {"url": url, "text": txt[:2000]}
            except Exception as exc:
                return {"error": f"Fetch failed: {exc}"}

        if name == "ask_expert":
            question = str(args.get("question") or "").strip()
            context = str(args.get("context") or "").strip()
            if not question:
                return {"error": "question is required"}
            expert_url = os.environ.get("FAF_EXPERT_URL", "").strip().rstrip("/")
            if not expert_url:
                return {"error": "FAF_EXPERT_URL is not configured"}
            expert_model = os.environ.get("FAF_EXPERT_MODEL", "").strip() or "default"
            expert_key = os.environ.get("FAF_EXPERT_API_KEY", "").strip()
            headers = {"Content-Type": "application/json"}
            if expert_key:
                headers["Authorization"] = f"Bearer {expert_key}"
            user_msg = f"{question}\n\nContext: {context}" if context else question
            expert_max_tokens = int(os.environ.get("FAF_EXPERT_MAX_TOKENS", "320") or "320")
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    # Stream SSE so asyncio task cancellation closes the socket promptly and triggers backend cancel.
                    async with client.stream(
                        "POST",
                        f"{expert_url}/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": expert_model,
                            "messages": [
                                {"role": "system", "content": "Give a concise, accurate, direct answer suitable to be spoken aloud in 2-4 sentences."},
                                {"role": "user", "content": user_msg},
                            ],
                            "temperature": 0.2,
                            "max_tokens": expert_max_tokens,
                            "stream": True,
                        },
                    ) as r:
                        r.raise_for_status()
                        ctype = (r.headers.get("content-type") or "").lower()
                        model_out = expert_model
                        if "text/event-stream" in ctype:
                            parts: list[str] = []
                            async for line in r.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                payload = line[6:].strip()
                                if payload == "[DONE]":
                                    break
                                ev = json.loads(payload)
                                if ev.get("model"):
                                    model_out = ev["model"]
                                choices = ev.get("choices") or []
                                if choices:
                                    txt = ((choices[0].get("delta") or {}).get("content") or "")
                                    if txt:
                                        parts.append(txt)
                            ans = "".join(parts).strip()
                        else:
                            data = json.loads((await r.aread()).decode("utf-8"))
                            model_out = data.get("model") or expert_model
                            ans = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                        return {"ok": True, "model": model_out, "answer": ans[:1500]}
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return {"error": f"Expert query failed: {exc}"}

        if name == "capture_snapshot":
            if not latest_frame_jpeg:
                return {"error": "No live camera or screen frame available right now"}
            label = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(args.get("label") or "snapshot"))[:40].strip("_") or "snapshot"
            snap_dir = Path(os.environ.get("FAF_SNAPSHOTS_DIR", str(self.data_dir / "snapshots")))
            snap_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            fname = f"{ts}_{label}.jpg"
            (snap_dir / fname).write_bytes(latest_frame_jpeg)
            return {"ok": True, "filename": fname, "bytes": len(latest_frame_jpeg), "client_action": "snapshot_saved"}

        if name == "save_note":
            title = str(args.get("title") or "Voice Note").strip()[:80]
            content = str(args.get("content") or "").strip()
            if not content:
                return {"error": "content is required"}
            notes_dir = Path(os.environ.get("FAF_NOTES_DIR", str(self.data_dir / "notes")))
            notes_dir.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.lower())[:40].strip("-") or "note"
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            fname = f"{ts}_{slug}.md"
            (notes_dir / fname).write_text(f"# {title}\n\n_{ts} UTC_\n\n{content}\n", encoding="utf-8")
            return {"ok": True, "filename": fname}

        if name == "get_fleet_status_summary":
            st = await self._probe_fn(faf_url)
            return {
                "faf_live": "online",
                "faf_server_online": st["backend_online"],
                "mode": st["mode"],
                "model_id": st["model_id"] or "none",
            }

        await self.mcp.ensure_loaded()
        if self.mcp.has_tool(name):
            return await self.mcp.call(name, args)

        return {"error": f"Unknown tool: {name}"}
