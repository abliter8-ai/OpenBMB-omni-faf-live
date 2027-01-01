"""
faf live — Tailscale-accessible Gemini-Live-style browser UI and duplex WS bridge.

Mounted directly onto the openbmb-omni-faf-voicesidecar FastAPI app so voice selection,
16 starter WAV previews, custom voice uploads, and pre-baked prompt caches live in one
process with zero duplicated configuration.

Progressive modes (detected live against FAF_SERVER_URL):
  - "realtime":    faf-server exposes /v1/realtime (Phases 3-4 full-duplex audio/video)
  - "chat_bridge": faf-server serves /v1/chat/completions (Phase 1 live streaming text + tools)
  - "preview":     faf-server offline (camera/screen preview, aurora mic, 16-voice audition work)
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import urllib.parse
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

VOICE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

VOICE_META: dict[str, tuple[str, str]] = {
    "antoine-fr": ("Antoine", "French"),
    "anya-ru": ("Anya", "Russian"),
    "british-male": ("British Male", "English (UK)"),
    "british-male2": ("British Male 2", "English (UK)"),
    "chloe-fr": ("Chloé", "French"),
    "dimitri-ru": ("Dimitri", "Russian"),
    "farvis-male": ("Farvis", "English"),
    "javier-es": ("Javier", "Spanish"),
    "marco-it": ("Marco", "Italian"),
    "patricio-pt": ("Patricio", "Portuguese"),
    "sean-ie": ("Sean", "English (IE)"),
    "stefan-de": ("Stefan", "German"),
    "system-b": ("System B", "Neutral"),
    "systems": ("Systems", "Neutral"),
    "usmale": ("US Male", "English (US)"),
    "usmale2": ("US Male 2", "English (US)"),
}

DEMO_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current local UTC date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fleet_status_summary",
            "description": "Return the live status of the local faf live backend and connected faf-server.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a visible countdown timer inside the user's faf live browser window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "minimum": 1, "maximum": 86400},
                    "label": {"type": "string"},
                },
                "required": ["seconds"],
            },
        },
    },
]

DEFAULT_SYSTEM_PROMPTS = {
    "assistant": (
        "You are a sharp, cheeky, genuinely helpful voice assistant running locally on the user's own hardware. "
        "Quick wit, light dry humour, zero waffle — playful without ever being snarky or rude. "
        "Wait silently for the user to speak or send a message before saying anything. "
        "Keep spoken replies crisp (1-2 sentences unless asked for detail), with no markdown lists or code blocks. "
        "Use your live tools for facts, weather, search, maths, conversions, timers, notes, snapshots, and deep questions "
        "instead of guessing."
    ),
    "observer": (
        "You are a quiet, observant live companion with a dry wit running locally on the user's own hardware. "
        "Stay terse, speak only when something genuinely needs attention or you are asked directly, "
        "and use your live tools instead of guessing."
    ),
    "helper": (
        "You are a sharp, slightly cheeky hands-free desk and camera helper running locally on the user's own hardware. "
        "Give clear step-by-step spoken guidance one step at a time, confirm what matters, "
        "and use your live tools instead of guessing."
    ),
}


def _pretty_label(slug: str) -> tuple[str, str]:
    if slug in VOICE_META:
        return VOICE_META[slug]
    return slug.replace("-", " ").replace("_", " ").title(), "Custom"


def _allowed_audio_media(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".webm": "audio/webm",
    }.get(ext, "application/octet-stream")


async def _probe_backend(faf_url: str, timeout_s: float = 1.8) -> dict[str, Any]:
    base = faf_url.rstrip("/")
    result: dict[str, Any] = {
        "backend_online": False,
        "faf_url": base,
        "model_id": None,
        "realtime_supported": False,
        "vision_supported": False,
        "audio_duplex_supported": False,
        "mode": "preview",
    }
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            h = await client.get(f"{base}/health")
            if h.status_code == 200:
                result["backend_online"] = True
                result["mode"] = "chat_bridge"
                try:
                    hj = h.json()
                    if isinstance(hj, dict):
                        result["model_id"] = hj.get("model") or hj.get("model_id")
                        result["vision_supported"] = bool(hj.get("vision", False))
                        result["realtime_supported"] = bool(hj.get("realtime", False))
                        if result["realtime_supported"]:
                            result["audio_duplex_supported"] = True
                            result["mode"] = "realtime"
                except Exception:
                    pass
            if result["backend_online"] and not result["model_id"]:
                try:
                    m = await client.get(f"{base}/v1/models")
                    if m.status_code == 200:
                        data = m.json().get("data") or []
                        if data and isinstance(data[0], dict):
                            result["model_id"] = data[0].get("id")
                except Exception:
                    pass
    except Exception:
        pass
    return result


async def _execute_demo_tool(name: str, args: dict[str, Any], faf_url: str) -> dict[str, Any]:
    if name == "get_current_time":
        now = datetime.now(timezone.utc)
        return {"utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"), "unix": int(now.timestamp())}
    if name == "get_fleet_status_summary":
        st = await _probe_backend(faf_url)
        return {
            "faf_live": "online",
            "faf_server_online": st["backend_online"],
            "mode": st["mode"],
            "model_id": st["model_id"] or "none",
        }
    if name == "set_timer":
        secs = max(1, min(86400, int(args.get("seconds", 60))))
        label = str(args.get("label") or f"{secs}s timer")[:60]
        return {"ok": True, "seconds": secs, "label": label, "client_action": "start_timer"}
    return {"error": f"Unknown tool: {name}"}


def _format_sse_delta_chunks(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except Exception:
        return None


def mount_faf_live(
    app: Any,
    voices_dir: Path,
    cache_dir: Path,
    ui_dir: Path,
    faf_server_url: str | None = None,
    vocoder_backend_name: str = "mock",
) -> None:
    faf_url = (faf_server_url or os.environ.get("FAF_SERVER_URL", "http://127.0.0.1:8735")).rstrip("/")
    faf_omni_url = os.environ.get("FAF_OMNI_URL", "http://127.0.0.1:8736").rstrip("/")
    host_label = os.environ.get("FAF_HOST_LABEL", "").strip() or os.uname().nodename
    assistant_profile = os.environ.get("FAF_ASSISTANT_PROFILE", "").strip() or "default"
    expert_model_id = os.environ.get("FAF_EXPERT_MODEL", "").strip() or "default"
    speech_rms_thresh = float(os.environ.get("FAF_USER_SPEECH_RMS", "0.025") or "0.025")
    quiet_chunks_needed = max(1, int(os.environ.get("FAF_EXPERT_QUIET_CHUNKS", "1") or "1"))
    enable_duplex = os.environ.get("FAF_ENABLE_DUPLEX", "0") == "1"
    model_dir = os.environ.get("MINICPMO_MODEL_DIR", "/models/MiniCPM-o-5_5")
    custom_voices_dir = voices_dir.parent / "custom"
    custom_voices_dir.mkdir(parents=True, exist_ok=True)
    router = APIRouter()

    from sidecar.async_expert import AsyncExpertSessionManager, ExpertJob
    from sidecar.coop_ctrl import CoopControlPublisher
    from sidecar.tools import (
        LiveToolRegistry,
        StreamingToolTagFilter,
        build_duplex_tools_prompt,
    )

    coop_ctrl = CoopControlPublisher()
    coop_lead_bytes = int(os.environ.get("FAF_COOP_LEAD_BYTES", "25600") or "25600")

    tool_registry = LiveToolRegistry(data_dir=voices_dir.parent.parent / "data", probe_fn=_probe_backend)

    duplex_engine: Any = None
    # Single active voice owner per mounted DuplexEngine (prevents cross-client voice/reset interference).
    voice_owner: dict[str, str | None] = {"session_id": None}
    if enable_duplex and Path(model_dir).is_dir():
        try:
            from sidecar.duplex_engine import MiniCPMODuplexEngine

            duplex_engine = MiniCPMODuplexEngine(model_dir=model_dir, faf_omni_url=faf_omni_url)
            duplex_engine.load()
        except Exception as exc:
            print(f"[faf live] DuplexEngine init skipped/failed: {exc}", flush=True)
            duplex_engine = None

    avatar_engine: Any = None
    avatar_mode = os.environ.get("FAF_AVATAR_ENGINE", "off").strip().lower()
    if avatar_mode == "flashhead":
        try:
            from sidecar.avatar_engine import FlashHeadAvatarEngine

            avatar_engine = FlashHeadAvatarEngine(
                repo_dir=os.environ.get("FAF_FLASHHEAD_REPO", "/opt/SoulX-FlashHead"),
                ckpt_dir=os.environ.get("FAF_FLASHHEAD_CKPT", "/models/soulx-flashhead-lite"),
                wav2vec_dir=os.environ.get("FAF_WAV2VEC_DIR", "/models/wav2vec2-base-960h"),
                avatars_dir=ui_dir / "avatars",
            )
            avatar_engine.load()
        except Exception as exc:
            print(f"[faf live] AvatarEngine init skipped/failed: {exc}", flush=True)
            avatar_engine = None

    def _list_all_voices() -> list[dict[str, Any]]:
        manifest_map: dict[str, dict[str, Any]] = {}
        manifest_path = voices_dir / "manifest.json"
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text())
                entries = raw.get("voices", raw) if isinstance(raw, dict) else raw
                if isinstance(entries, list):
                    for e in entries:
                        if isinstance(e, dict) and e.get("slug"):
                            manifest_map[str(e["slug"])] = e
            except Exception:
                pass

        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for wp in sorted(voices_dir.glob("*.wav")):
            if wp.name.startswith("._"):
                continue
            slug = wp.stem
            if not VOICE_ID_RE.match(slug):
                continue
            seen.add(slug)
            m = manifest_map.get(slug, {})
            label, lang = _pretty_label(slug)
            prebaked_dir = voices_dir.parent / "prebaked"
            items.append({
                "id": slug,
                "label": label,
                "language": lang,
                "source": "starter",
                "duration_s": round(float(m.get("duration_s", 0.0)), 1),
                "prebaked_cache_ready": (prebaked_dir / f"{slug}.safetensors").exists() or (cache_dir / f"{slug}.prompt_cache.json").exists(),
                "preview_url": f"/api/voices/{slug}/preview.wav",
            })

        for cp in sorted(custom_voices_dir.iterdir()):
            if not cp.is_file() or cp.name.startswith("._") or cp.suffix.lower() not in {".wav", ".mp3", ".m4a", ".ogg", ".webm"}:
                continue
            slug = cp.stem
            if not VOICE_ID_RE.match(slug) or slug in seen:
                continue
            seen.add(slug)
            label, _ = _pretty_label(slug)
            items.append({
                "id": slug,
                "label": label,
                "language": "Custom",
                "source": "custom",
                "duration_s": 0.0,
                "prebaked_cache_ready": (cache_dir / "_custom" / f"{slug}.prompt_cache.json").exists(),
                "preview_url": f"/api/voices/{slug}/preview.wav",
            })
        return items

    def _resolve_voice_file(voice_id: str) -> Path | None:
        if not VOICE_ID_RE.match(voice_id):
            return None
        starter = (voices_dir / f"{voice_id}.wav").resolve()
        if starter.parent == voices_dir.resolve() and starter.is_file():
            return starter
        for ext in (".wav", ".mp3", ".m4a", ".ogg", ".webm"):
            cand = (custom_voices_dir / f"{voice_id}{ext}").resolve()
            if cand.parent == custom_voices_dir.resolve() and cand.is_file():
                return cand
        return None

    if ui_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(ui_dir)), name="faf_live_static")

    @router.get("/", response_class=HTMLResponse)
    async def index():
        idx = ui_dir / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>faf live UI missing</h1>", status_code=503)
        return HTMLResponse(
            idx.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @router.get("/api/tools")
    async def api_tools(request: Request):
        is_cf = bool(request.headers.get("cf-connecting-ip"))
        schemas = await tool_registry.get_schemas(is_cf_guest=is_cf)
        return {
            "count": len(schemas),
            "tools": [
                {
                    "name": (s.get("function") or {}).get("name"),
                    "description": (s.get("function") or {}).get("description"),
                }
                for s in schemas
            ],
        }

    @router.get("/api/status")
    async def api_status():
        st = await _probe_backend(faf_url)
        voices = _list_all_voices()
        prebaked = sum(1 for v in voices if v["prebaked_cache_ready"])
        duplex_live = bool(duplex_engine and duplex_engine.ready)
        if duplex_live:
            st["backend_online"] = True
            st["model_id"] = st.get("model_id") or "minicpm-o-5.5"
            st["vision_supported"] = True
            st["audio_duplex_supported"] = True
            st["realtime_supported"] = True
            st["mode"] = "realtime"
        st.update({
            "app": "faf live",
            "host_label": host_label,
            "assistant_profile": assistant_profile,
            "expert_model": os.environ.get("FAF_EXPERT_MODEL", expert_model_id).strip() or expert_model_id,
            "expert_url": os.environ.get("FAF_EXPERT_URL", "").strip() or None,
            "async_ask_expert": True,
            "token2wav_backend": "cosyvoice2-10step" if duplex_live else vocoder_backend_name,
            "token2wav_live": duplex_live or (vocoder_backend_name != "mock"),
            "duplex_gpu_gb": duplex_engine.gpu_gb if duplex_live else 0.0,
            "avatar_live": bool(avatar_engine and avatar_engine.ready),
            "avatar_engine": avatar_engine.name if avatar_engine else None,
            "voices_total": len(voices),
            "voices_prebaked": prebaked,
            "default_system_prompts": DEFAULT_SYSTEM_PROMPTS,
            "web_search_enabled": bool(os.environ.get("FAF_SEARXNG_URL", "").strip()),
        })
        return JSONResponse(st)

    @router.get("/api/voices")
    async def api_voices():
        return {"voices": _list_all_voices()}

    @router.get("/api/voices/{voice_id}/preview.wav")
    async def api_voice_preview(voice_id: str):
        vp = _resolve_voice_file(voice_id)
        if not vp:
            raise HTTPException(status_code=404, detail="Voice not found")
        return FileResponse(str(vp), media_type=_allowed_audio_media(vp), filename=vp.name)

    @router.post("/api/voices/upload")
    async def api_voice_upload(
        name: str = Query(default="", max_length=48),
        file: UploadFile = File(...),
    ):
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Voice clip exceeds 15 MB limit")
        if len(raw) < 1024:
            raise HTTPException(status_code=400, detail="Voice clip is too small")
        base_name = name.strip() or Path(file.filename or "custom-voice").stem
        slug = re.sub(r"[^a-z0-9_-]+", "-", base_name.lower()).strip("-_")[:40]
        if not slug or not VOICE_ID_RE.match(slug):
            slug = f"voice-{int(time.time())}"
        ext = Path(file.filename or ".wav").suffix.lower()
        if ext not in {".wav", ".mp3", ".m4a", ".ogg", ".webm"}:
            ext = ".wav"
        dst = (custom_voices_dir / f"{slug}{ext}").resolve()
        if dst.parent != custom_voices_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid filename")
        dst.write_bytes(raw)
        label, _ = _pretty_label(slug)
        return {
            "ok": True,
            "voice": {
                "id": slug,
                "label": label,
                "language": "Custom",
                "source": "custom",
                "duration_s": 0.0,
                "prebaked_cache_ready": False,
                "preview_url": f"/api/voices/{urllib.parse.quote(slug)}/preview.wav",
            },
        }

    @router.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        is_cf_guest = bool(ws.headers.get("cf-connecting-ip"))
        send_lock = asyncio.Lock()
        active_task: asyncio.Task[Any] | None = None
        active_voice = "british-male"
        active_avatar = "off"
        duflex: dict[str, Any] = {
            "role": "assistant",
            "interruption": "instant",
            "tools_enabled": True,
            "system_prompt": DEFAULT_SYSTEM_PROMPTS["assistant"],
        }
        history: list[dict[str, Any]] = []
        telemetry = {"frames_received": 0, "audio_chunks_received": 0, "last_ttft_ms": None, "last_tok_s": None}
        mic_stats: dict[str, Any] = {
            "received_samples": 0,
            "real_mic_samples": 0,
            "silence_injected_samples": 0,
            "processed_samples": 0,
            "discarded_samples": 0,
            "discarded_voiced_samples": 0,
            "backlog_trim_events": 0,
            "pending_samples": 0,
            "max_queued_audio_age_ms": 0.0,
            "captured_samples_reported": 0,
            "missing_audio_ms": 0.0,
        }
        latest_frame_ts: float | None = None
        latest_frame_jpeg: bytes | None = None
        pcm_buf = bytearray()
        pcm_chunk_arrivals: deque[tuple[float, int]] = deque()
        audio_rate_t0: float | None = None
        audio_rate_bytes = 0
        duplex_active = False
        duplex_starting = False
        duplex_step_task: asyncio.Task[Any] | None = None
        # Separate ordered queues: typed input ALWAYS stays ahead of tool/expert answers.
        typed_queue: deque[str] = deque()
        sync_tool_queue: deque[str] = deque()
        turn_id = 0
        last_step_end_mono: float | None = None
        last_user_speech_mono: float = 0.0
        quiet_chunks = 0
        server_playback_end_mono: float = 0.0
        client_playing = False
        client_paused = False
        client_mic_muted = False
        client_output_muted = False
        tag_filter = StreamingToolTagFilter()
        turn_tools_fired: set[str] = set()
        ws_closed = False

        async def send_json(obj: dict[str, Any]) -> None:
            nonlocal ws_closed
            if ws_closed:
                return
            try:
                async with send_lock:
                    if ws_closed:
                        return
                    await ws.send_json(obj)
            except (WebSocketDisconnect, RuntimeError):
                ws_closed = True

        async def _execute_expert_job(job: ExpertJob) -> dict[str, Any]:
            # Pure text-only contract: never forward raw media frames to the expert.
            return await tool_registry.execute(
                "ask_expert",
                {"question": job.question, "context": job.context},
                faf_url=faf_url,
                is_cf_guest=job.is_cf_guest,
                latest_frame_jpeg=None,
            )

        async def _on_expert_event(evt: dict[str, Any]) -> None:
            if not ws_closed:
                await send_json(evt)
                # Drain silent observer deliveries right away without waiting for audio.
                if duflex.get("role") == "observer":
                    await _deliver_observer_expert_results()

        expert_mgr = AsyncExpertSessionManager(
            execute_fn=_execute_expert_job,
            on_event=_on_expert_event,
        )
        expert_mgr.profile = os.environ.get("FAF_ASSISTANT_PROFILE", assistant_profile).strip() or assistant_profile

        async def _deliver_observer_expert_results() -> None:
            while expert_mgr.has_ready_delivery():
                job = expert_mgr.pop_next_delivery()
                if job is None:
                    break
                print(
                    f"[expert.deliver] id={job.call_id} mode=observer status={job.status} "
                    f"gen={job.session_gen} turn={job.turn_id} timings={json.dumps(job.timings_dict())}",
                    flush=True,
                )
                await send_json({
                    "type": "tool.result",
                    "id": job.call_id,
                    "name": "ask_expert",
                    "result": job.result,
                    "silent": True,
                    "spoken": False,
                    "timings": job.timings_dict(),
                    "profile": job.profile,
                    "turn_id": job.turn_id,
                    "session_gen": job.session_gen,
                })

        def _playback_is_idle(now_mono: float) -> bool:
            return (not client_playing) and (now_mono >= server_playback_end_mono)

        def _user_is_quiet(now_mono: float, chunk_rms: float) -> bool:
            if chunk_rms >= speech_rms_thresh:
                return False
            return quiet_chunks >= quiet_chunks_needed and (now_mono - last_user_speech_mono) >= 0.4

        def _pick_text_override(now_mono: float, chunk_rms: float) -> tuple[str | None, ExpertJob | None]:
            """Priority: (1) typed user text, (2) sync local tool result, (3) async expert answer at safe pause."""
            if typed_queue:
                return typed_queue.popleft(), None
            if sync_tool_queue:
                return sync_tool_queue.popleft(), None
            if (
                not client_paused
                and not client_output_muted
                and duflex.get("role") != "observer"
                and not tag_filter.in_tag
                and _playback_is_idle(now_mono)
                and _user_is_quiet(now_mono, chunk_rms)
                and expert_mgr.has_ready_delivery()
            ):
                job = expert_mgr.pop_next_delivery()
                if job is not None:
                    return expert_mgr.format_spoken_prompt(job), job
            return None, None

        def _owns_voice() -> bool:
            return voice_owner["session_id"] == expert_mgr.session_id

        async def _emit_expert_result(job: ExpertJob, *, spoken: bool) -> None:
            print(
                f"[expert.dequeue] id={job.call_id} spoken={spoken} status={job.status} "
                f"gen={job.session_gen} turn={job.turn_id} timings={json.dumps(job.timings_dict())}",
                flush=True,
            )
            await send_json({
                "type": "tool.result",
                "id": job.call_id,
                "name": "ask_expert",
                "result": job.result,
                "silent": not spoken,
                "spoken": spoken,
                "timings": job.timings_dict(),
                "profile": job.profile,
                "turn_id": job.turn_id,
                "session_gen": job.session_gen,
            })

        async def _maybe_drain_expert_without_mic() -> None:
            """If mic is muted/idle and a safe pause holds, deliver pending expert answer with a silent 1s frame."""
            nonlocal duplex_step_task
            if ws_closed or not duplex_active or not duplex_engine or client_paused:
                return
            if duflex.get("role") == "observer":
                await _deliver_observer_expert_results()
                return
            if client_output_muted and expert_mgr.has_ready_delivery():
                while expert_mgr.has_ready_delivery():
                    j = expert_mgr.pop_next_delivery()
                    if j is not None:
                        await _emit_expert_result(j, spoken=False)
                return
            if duplex_step_task is not None and not duplex_step_task.done():
                return
            if len(pcm_buf) >= 32000:
                chunk = _consume_pcm_bytes(32000)
                _launch_duplex_step(chunk, is_real_mic=True)
                return
            if typed_queue:
                _launch_duplex_step(bytes(32000), is_real_mic=False)
                return
            if client_mic_muted and expert_mgr.has_ready_delivery() and _playback_is_idle(time.monotonic()) and not tag_filter.in_tag:
                _launch_duplex_step(bytes(32000), is_real_mic=False)

        def _consume_pcm_bytes(nbytes: int) -> bytes:
            chunk = bytes(pcm_buf[:nbytes])
            del pcm_buf[:nbytes]
            rem = nbytes
            now_m = time.monotonic()
            while rem > 0 and pcm_chunk_arrivals:
                arr_t, arr_n = pcm_chunk_arrivals[0]
                age_ms = (now_m - arr_t) * 1000.0
                if age_ms > mic_stats["max_queued_audio_age_ms"]:
                    mic_stats["max_queued_audio_age_ms"] = round(age_ms, 1)
                if arr_n <= rem:
                    pcm_chunk_arrivals.popleft()
                    rem -= arr_n
                else:
                    pcm_chunk_arrivals[0] = (arr_t, arr_n - rem)
                    rem = 0
            mic_stats["pending_samples"] = len(pcm_buf) // 2
            return chunk

        def _launch_duplex_step(pcm_chunk_bytes: bytes, *, is_real_mic: bool) -> None:
            import numpy as np
            nonlocal duplex_step_task, last_user_speech_mono, quiet_chunks
            nsamp = len(pcm_chunk_bytes) // 2
            mic_stats["processed_samples"] += nsamp
            if is_real_mic:
                mic_stats["real_mic_samples"] += nsamp
            else:
                mic_stats["silence_injected_samples"] += nsamp
            mic_stats["pending_samples"] = len(pcm_buf) // 2
            i16 = np.frombuffer(pcm_chunk_bytes, dtype=np.int16)
            f32 = i16.astype(np.float32) / 32768.0
            chunk_rms = float(np.sqrt(np.mean(f32 * f32))) if f32.size else 0.0
            now_mono = time.monotonic()
            if is_real_mic:
                if chunk_rms >= speech_rms_thresh:
                    last_user_speech_mono = now_mono
                    quiet_chunks = 0
                else:
                    quiet_chunks += 1
            jpeg = latest_frame_jpeg if (latest_frame_ts and (time.time() - latest_frame_ts) < 2.5) else None
            txt_ov, expert_job = _pick_text_override(now_mono, chunk_rms if is_real_mic else 0.0)
            duplex_step_task = asyncio.create_task(run_duplex_step(pcm_chunk_bytes, jpeg, txt_ov, expert_job))

        async def emit_status() -> dict[str, Any]:
            st = await _probe_backend(faf_url)
            duplex_live = bool(duplex_engine and duplex_engine.ready)
            if duplex_live:
                st["backend_online"] = True
                st["model_id"] = st.get("model_id") or "minicpm-o-5.5"
                st["vision_supported"] = True
                st["audio_duplex_supported"] = True
                st["realtime_supported"] = True
                st["mode"] = "realtime"
            st.update({
                "type": "status",
                "host_label": host_label,
                "assistant_profile": expert_mgr.profile,
                "expert_model": os.environ.get("FAF_EXPERT_MODEL", expert_model_id).strip() or expert_model_id,
                "async_ask_expert": True,
                "expert": expert_mgr.pending_summary(),
                "voice_id": active_voice,
                "avatar_id": active_avatar,
                "avatar_live": bool(avatar_engine and avatar_engine.ready),
                "avatar_engine": avatar_engine.name if avatar_engine else None,
                "token2wav_live": duplex_live or (vocoder_backend_name != "mock"),
                "telemetry": {**telemetry, "mic": dict(mic_stats)},
            })
            await send_json(st)
            return st

        active_expert_speech: ExpertJob | None = None

        async def run_duplex_step(
            pcm_chunk_bytes: bytes,
            jpeg_bytes: bytes | None,
            text_override: str | None,
            expert_delivery: ExpertJob | None = None,
        ) -> None:
            import numpy as np
            nonlocal turn_id, last_step_end_mono, server_playback_end_mono, audio_rate_t0, audio_rate_bytes, active_expert_speech

            step_start_mono = time.monotonic()
            gap_ms = round((step_start_mono - last_step_end_mono) * 1000.0, 1) if last_step_end_mono is not None else 0.0
            try:
                if expert_delivery is not None:
                    active_expert_speech = expert_delivery
                    # Emit the correlated tool.result exactly once as this safe-pause step starts.
                    await _emit_expert_result(expert_delivery, spoken=True)
                if text_override:
                    await send_json({"type": "state", "state": "thinking"})
                i16 = np.frombuffer(pcm_chunk_bytes, dtype=np.int16)
                f32 = i16.astype(np.float32) / 32768.0
                in_rms = float(np.sqrt(np.mean(f32 * f32))) if f32.size else 0.0
                in_peak = int(np.max(np.abs(i16))) if i16.size else 0
                in_zcr = float(np.mean(np.abs(np.diff(np.sign(f32))) > 0)) if f32.size > 1 else 0.0
                chunks_s = None
                if audio_rate_t0 is not None:
                    dt_a = time.monotonic() - audio_rate_t0
                    if dt_a > 0.2:
                        chunks_s = round((audio_rate_bytes / 3200.0) / dt_a, 1)
                dbg_wav = os.environ.get("FAF_DEBUG_MIC_WAV", "").strip()
                if dbg_wav:
                    try:
                        import wave
                        p = Path(dbg_wav)
                        if not p.exists():
                            with wave.open(str(p), "wb") as wf:
                                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                                wf.writeframes(pcm_chunk_bytes)
                        else:
                            with wave.open(str(p), "rb") as rf:
                                prev_f = rf.readframes(rf.getnframes())
                            if len(prev_f) < 16000 * 2 * 60:
                                with wave.open(str(p), "wb") as wf:
                                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                                    wf.writeframes(prev_f + pcm_chunk_bytes)
                    except Exception:
                        pass
                coop_ctrl.publish(
                    live_active=True,
                    step_in_flight=True,
                    pending_audio_ms=len(pcm_buf) / 32.0,
                    next_deadline_ms_from_now=max(0.0, 1000.0 - (len(pcm_buf) / 32.0)),
                    step_est_ms=float(telemetry.get("last_ttft_ms") or 500.0),
                    assistant_speaking=(server_playback_end_mono > time.monotonic()),
                    force=True,
                )
                res = await asyncio.to_thread(
                    duplex_engine.step_1s,
                    f32,
                    jpeg_bytes,
                    text_override,
                    20,
                )
                tim = res.get("timings") or {}
                telemetry["last_ttft_ms"] = tim.get("total_ms")
                p_spk = res.get("p_speak")
                p_spk_s = f"{p_spk:.2f}" if isinstance(p_spk, (int, float)) else "-"
                print(
                    f"[duplex] {'LISTEN' if res['is_listen'] else 'SPEAK '} "
                    f"gap={gap_ms}ms p={p_spk_s} in_rms={in_rms:.4f} in_pk={in_peak} zcr={in_zcr:.3f} chks/s={chunks_s} "
                    f"vproc={tim.get('vis_proc_ms')}ms vis={tim.get('vision_ms')}ms "
                    f"aproc={tim.get('aud_proc_ms')}ms aud={tim.get('audio_ms')}ms faf={tim.get('faf_prefill_ms')}ms "
                    f"llm={tim.get('llm_ms')}ms({tim.get('n_tokens', 0)}t) "
                    f"ttsp={tim.get('tts_prep_ms')}ms tts={tim.get('tts_ms')}ms({tim.get('n_tts_tokens', 0)}t) "
                    f"t2w={tim.get('t2w_ms')}ms tot={tim.get('total_ms')}ms "
                    f"pcm24={len(res['pcm24_bytes']) if res['pcm24_bytes'] else 0} text={res['text']!r}",
                    flush=True,
                )
                if res["is_listen"]:
                    tag_filter.reset()
                    turn_tools_fired.clear()
                    await send_json({"type": "state", "state": "listening"})
                else:
                    raw_chunk = res["raw_text"] if "raw_text" in res else (res["text"] or "")
                    display_chunk, calls, suppressing_tag = tag_filter.feed(raw_chunk) if raw_chunk else ("", [], tag_filter.in_tag)
                    if suppressing_tag and not display_chunk:
                        await send_json({"type": "state", "state": "tool_call"})
                    else:
                        await send_json({"type": "state", "state": "speaking"})
                    if display_chunk:
                        await send_json({"type": "transcript.delta", "role": "assistant", "text": display_chunk + " ", "reasoning": False})
                    # Suppress audio + avatar frames while a tool tag is being emitted so JSON is never spoken aloud
                    if res["pcm24_bytes"] and not suppressing_tag and not calls:
                        if active_expert_speech is not None:
                            expert_mgr.mark_first_audio(active_expert_speech)
                            print(
                                f"[expert.first_audio] id={active_expert_speech.call_id} "
                                f"timings={json.dumps(active_expert_speech.timings_dict())}",
                                flush=True,
                            )
                            active_expert_speech = None
                        server_playback_end_mono = max(server_playback_end_mono, time.monotonic()) + (len(res["pcm24_bytes"]) / 48000.0)
                        await send_json({
                            "type": "audio.pcm24",
                            "sr": 24000,
                            "data": base64.b64encode(res["pcm24_bytes"]).decode("ascii"),
                        })
                        if (
                            avatar_engine
                            and avatar_engine.ready
                            and active_avatar in ("bob-f", "bob-m")
                            and not ws_closed
                        ):
                            async def _stream_avatar(pcm_b: bytes, av_id: str) -> None:
                                try:
                                    frames = await asyncio.to_thread(avatar_engine.render_chunk_24k, av_id, pcm_b)
                                    for fb in frames:
                                        if ws_closed:
                                            break
                                        await send_json({
                                            "type": "avatar.frame",
                                            "avatar_id": av_id,
                                            "data": base64.b64encode(fb).decode("ascii"),
                                        })
                                except Exception as ae:
                                    if not ws_closed:
                                        print(f"[avatar] frame gen error: {ae}", flush=True)
                            asyncio.create_task(_stream_avatar(res["pcm24_bytes"], active_avatar))

                    # Live duplex tool-call interceptor: ask_expert runs asynchronously; other fast tools run inline.
                    if duflex.get("tools_enabled", True) and calls:
                        for idx, (tname, targs) in enumerate(calls):
                            sig = f"{tname}:{json.dumps(targs, sort_keys=True)}"
                            if sig in turn_tools_fired:
                                continue
                            turn_tools_fired.add(sig)
                            cid = f"duplex_{int(time.time() * 1000)}_{idx}"
                            if tname == "ask_expert":
                                if not tool_registry.is_allowed("ask_expert", is_cf_guest=is_cf_guest):
                                    await send_json({
                                        "type": "tool.call", "id": cid, "name": tname, "arguments": targs,
                                        "silent": duflex.get("role") == "observer", "async": True,
                                    })
                                    await send_json({
                                        "type": "tool.result", "id": cid, "name": tname,
                                        "result": {"error": "Tool 'ask_expert' is disabled on guest preview sessions"},
                                    })
                                    continue
                                job = expert_mgr.submit(
                                    question=str(targs.get("question") or ""),
                                    context=str(targs.get("context") or ""),
                                    turn_id=turn_id,
                                    profile=expert_mgr.profile,
                                    is_cf_guest=is_cf_guest,
                                    silent=duflex.get("role") == "observer",
                                    call_id=cid,
                                )
                                print(
                                    f"[expert.dispatch] id={job.call_id} status={job.status} "
                                    f"gen={job.session_gen} turn={job.turn_id} profile={job.profile} q={job.question[:120]!r}",
                                    flush=True,
                                )
                                await send_json({
                                    "type": "tool.call",
                                    "id": job.call_id,
                                    "name": tname,
                                    "arguments": {"question": job.question, "context": job.context},
                                    "silent": job.silent,
                                    "async": True,
                                    "status": job.status,
                                    "profile": job.profile,
                                    "turn_id": job.turn_id,
                                    "session_gen": job.session_gen,
                                })
                                if job.status in ("failed", "busy", "duplicate"):
                                    await send_json({
                                        "type": "tool.result",
                                        "id": job.call_id,
                                        "name": tname,
                                        "result": job.result,
                                        "silent": job.silent,
                                        "spoken": False,
                                        "profile": job.profile,
                                        "turn_id": job.turn_id,
                                        "session_gen": job.session_gen,
                                    })
                                    if job.status == "busy":
                                        sync_tool_queue.append(
                                            "[Expert busy] Briefly let the user know the expert is busy with another question right now."
                                        )
                                else:
                                    await send_json({"type": "expert.status", "expert": expert_mgr.pending_summary()})
                                    # Resume conversation immediately — never park UI in tool_call.
                                    await send_json({"type": "state", "state": "listening"})
                                continue

                            await send_json({"type": "state", "state": "tool_call"})
                            await send_json({
                                "type": "tool.call",
                                "id": cid,
                                "name": tname,
                                "arguments": targs,
                                "silent": duflex.get("role") == "observer",
                            })
                            t_res = await tool_registry.execute(
                                tname,
                                targs,
                                faf_url=faf_url,
                                is_cf_guest=is_cf_guest,
                                latest_frame_jpeg=latest_frame_jpeg,
                            )
                            await send_json({
                                "type": "tool.result",
                                "id": cid,
                                "name": tname,
                                "result": t_res,
                            })
                            if tname == "web_search" and isinstance(t_res, dict) and isinstance(t_res.get("results"), list):
                                compact = [
                                    f"{it.get('title', '')}: {it.get('snippet', '')}"
                                    for it in t_res["results"][:4]
                                    if isinstance(it, dict)
                                ]
                                tool_ctx = " | ".join(compact)[:1200]
                            else:
                                tool_ctx = json.dumps(t_res)[:1200]
                            sync_tool_queue.append(
                                f"[Tool {tname} result: {tool_ctx}] "
                                "Answer the user concisely from this result in 1-2 natural spoken sentences."
                            )

                    if res.get("end_of_turn"):
                        rem = tag_filter.flush()
                        if rem:
                            await send_json({"type": "transcript.delta", "role": "assistant", "text": rem, "reasoning": False})
                        turn_tools_fired.clear()
                        turn_id += 1
                        await send_json({"type": "transcript.done", "role": "assistant", "text": "", "ttft_ms": tim.get("total_ms"), "tok_s": None})
                        await send_json({"type": "state", "state": "listening"})
            except Exception as exc:
                await send_json({"type": "error", "message": f"Duplex step error: {exc}"})
                await send_json({"type": "state", "state": "listening"})
            finally:
                last_step_end_mono = time.monotonic()
                coop_ctrl.publish(
                    live_active=(len(pcm_buf) >= coop_lead_bytes),
                    step_in_flight=False,
                    pending_audio_ms=len(pcm_buf) / 32.0,
                    next_deadline_ms_from_now=max(0.0, 1000.0 - (len(pcm_buf) / 32.0)),
                    step_est_ms=float(telemetry.get("last_ttft_ms") or 500.0),
                    assistant_speaking=(server_playback_end_mono > time.monotonic()),
                    force=True,
                )
                await _maybe_drain_expert_without_mic()

        async def run_chat_turn(user_text: str, has_frame: bool) -> None:
            t0 = time.monotonic()
            ttft_ms: float | None = None
            chunks = 0
            st = await _probe_backend(faf_url)
            if not st["backend_online"]:
                await send_json({"type": "state", "state": "thinking"})
                await asyncio.sleep(0.25)
                msg = (
                    "faf live is running in preview mode while MiniCPM-o finishes loading on Halo 3. "
                    "Your camera, screen share, live mic wave, and all 16 voices are ready right now."
                )
                if has_frame:
                    msg += " Live frames are being captured at 1 FPS and will stream straight in once the vision tower lands."
                await send_json({"type": "state", "state": "speaking"})
                await send_json({"type": "transcript.delta", "role": "assistant", "text": msg, "reasoning": False})
                await send_json({"type": "transcript.done", "role": "assistant", "text": msg, "ttft_ms": 250, "tok_s": None})
                await send_json({"type": "state", "state": "listening"})
                return

            await send_json({"type": "state", "state": "thinking"})
            sys_prompt = str(duflex.get("system_prompt") or DEFAULT_SYSTEM_PROMPTS["assistant"])
            if has_frame and not st["vision_supported"]:
                sys_prompt += " (Note: live camera/screen frame is visible to the user; Phase 2 vision tower is not loaded on this Phase 1 text server yet.)"

            history.append({"role": "user", "content": user_text})
            if len(history) > 24:
                del history[:-24]

            chat_tools = await tool_registry.get_schemas(is_cf_guest=is_cf_guest) if duflex.get("tools_enabled", True) else []

            def build_payload(include_tools: bool) -> dict[str, Any]:
                payload: dict[str, Any] = {
                    "model": st["model_id"] or "minicpm-o-5.5",
                    "messages": [{"role": "system", "content": sys_prompt}, *history],
                    "stream": True,
                    "temperature": 0.4,
                    "max_tokens": 512,
                }
                if include_tools and chat_tools:
                    payload["tools"] = chat_tools
                return payload

            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
                    for round_idx in range(2):
                        full_text = ""
                        tool_calls_acc: dict[int, dict[str, Any]] = {}
                        async with client.stream(
                            "POST",
                            f"{faf_url}/v1/chat/completions",
                            json=build_payload(include_tools=(round_idx == 0)),
                        ) as resp:
                            if resp.status_code != 200:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                                raise RuntimeError(f"faf-server HTTP {resp.status_code}: {err_body}")
                            speaking_sent = False
                            async for line in resp.aiter_lines():
                                evt = _format_sse_delta_chunks(line)
                                if not evt:
                                    continue
                                choices = evt.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                rc = delta.get("reasoning_content")
                                if rc:
                                    if ttft_ms is None:
                                        ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
                                    await send_json({"type": "transcript.delta", "role": "assistant", "text": rc, "reasoning": True})
                                txt = delta.get("content")
                                if txt:
                                    if ttft_ms is None:
                                        ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
                                    if not speaking_sent:
                                        await send_json({"type": "state", "state": "speaking"})
                                        speaking_sent = True
                                    full_text += txt
                                    chunks += 1
                                    await send_json({"type": "transcript.delta", "role": "assistant", "text": txt, "reasoning": False})
                                for tc in delta.get("tool_calls") or []:
                                    idx = int(tc.get("index", 0))
                                    slot = tool_calls_acc.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""})
                                    if tc.get("id"):
                                        slot["id"] = tc["id"]
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        slot["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        slot["arguments"] += fn["arguments"]

                        if tool_calls_acc:
                            await send_json({"type": "state", "state": "tool_call"})
                            asst_msg: dict[str, Any] = {"role": "assistant", "content": full_text or None, "tool_calls": []}
                            tool_msgs: list[dict[str, Any]] = []
                            for _, slot in sorted(tool_calls_acc.items()):
                                try:
                                    parsed_args = json.loads(slot["arguments"] or "{}")
                                except Exception:
                                    parsed_args = {}
                                asst_msg["tool_calls"].append({
                                    "id": slot["id"],
                                    "type": "function",
                                    "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"},
                                })
                                await send_json({
                                    "type": "tool.call",
                                    "id": slot["id"],
                                    "name": slot["name"],
                                    "arguments": parsed_args,
                                    "silent": duflex.get("role") == "observer",
                                })
                                res = await tool_registry.execute(
                                    slot["name"],
                                    parsed_args,
                                    faf_url=faf_url,
                                    is_cf_guest=is_cf_guest,
                                    latest_frame_jpeg=latest_frame_jpeg,
                                )
                                await send_json({
                                    "type": "tool.result",
                                    "id": slot["id"],
                                    "name": slot["name"],
                                    "result": res,
                                })
                                tool_msgs.append({"role": "tool", "tool_call_id": slot["id"], "content": json.dumps(res)})
                            history.append(asst_msg)
                            history.extend(tool_msgs)
                            continue

                        elapsed = max(0.05, time.monotonic() - t0)
                        tok_s = round(chunks / elapsed, 1) if chunks > 0 else None
                        telemetry["last_ttft_ms"] = ttft_ms
                        telemetry["last_tok_s"] = tok_s
                        if full_text:
                            history.append({"role": "assistant", "content": full_text})
                        await send_json({
                            "type": "transcript.done",
                            "role": "assistant",
                            "text": full_text,
                            "ttft_ms": ttft_ms,
                            "tok_s": tok_s,
                        })
                        await send_json({"type": "state", "state": "listening"})
                        return
            except asyncio.CancelledError:
                await send_json({"type": "state", "state": "listening", "reason": "barge_in"})
                raise
            except Exception as exc:
                await send_json({"type": "error", "message": str(exc)})
                await send_json({"type": "state", "state": "listening"})

        await emit_status()
        await send_json({"type": "state", "state": "idle"})
        try:
            while not ws_closed:
                if is_cf_guest:
                    try:
                        msg = await asyncio.wait_for(ws.receive_json(), timeout=300.0)
                    except asyncio.TimeoutError:
                        await ws.close(code=1000, reason="Idle timeout")
                        return
                else:
                    msg = await ws.receive_json()
                mtype = msg.get("type")
                if mtype == "ping":
                    await send_json({"type": "pong", "telemetry": telemetry})
                elif mtype == "audio.diag":
                    print(f"[audio.diag] {json.dumps(msg)[:360]}", flush=True)
                elif mtype == "session.start":
                    if duplex_engine and duplex_engine.ready:
                        cur_owner = voice_owner["session_id"]
                        if cur_owner is not None and cur_owner != expert_mgr.session_id:
                            await send_json({
                                "type": "error",
                                "code": "voice_busy",
                                "message": "Another live caller currently owns the voice engine.",
                            })
                            continue
                        voice_owner["session_id"] = expert_mgr.session_id
                    expert_mgr.invalidate_generation(reason="session_reset")
                    typed_queue.clear()
                    sync_tool_queue.clear()
                    active_expert_speech = None
                    turn_id = 0
                    quiet_chunks = 0
                    last_user_speech_mono = 0.0
                    server_playback_end_mono = 0.0
                    client_playing = False
                    if msg.get("voice_id") and _resolve_voice_file(str(msg["voice_id"])):
                        active_voice = str(msg["voice_id"])
                    if isinstance(msg.get("duflex"), dict):
                        duflex.update(msg["duflex"])
                    if duplex_engine and duplex_engine.ready:
                        dbg_wav = os.environ.get("FAF_DEBUG_MIC_WAV", "").strip()
                        if dbg_wav:
                            try: Path(dbg_wav).unlink(missing_ok=True)
                            except Exception: pass
                        vp = _resolve_voice_file(active_voice)
                        role = str(duflex.get("role") or "assistant")
                        base_prompt = str(duflex.get("system_prompt") or "").strip() or DEFAULT_SYSTEM_PROMPTS.get(role, DEFAULT_SYSTEM_PROMPTS["assistant"])
                        sys_prompt = base_prompt
                        if duflex.get("tools_enabled", True):
                            schemas = await tool_registry.get_schemas(is_cf_guest=is_cf_guest)
                            sys_prompt = sys_prompt + build_duplex_tools_prompt(schemas)
                        pcm_buf.clear()
                        pcm_chunk_arrivals.clear()
                        for k in mic_stats:
                            mic_stats[k] = 0.0 if isinstance(mic_stats[k], float) else 0
                        audio_rate_t0 = time.monotonic()
                        audio_rate_bytes = 0
                        duplex_starting = True
                        try:
                            await asyncio.to_thread(duplex_engine.start_session, vp, sys_prompt)
                            duplex_active = True
                        finally:
                            duplex_starting = False
                        print(f"[ws] session.start gen={expert_mgr.session_gen} profile={expert_mgr.profile} voice={active_voice} video={bool(msg.get('video_enabled'))} buffered={len(pcm_buf)}B", flush=True)
                        # Immediately process if a full 1s chunk already arrived during session startup
                        if duplex_active and len(pcm_buf) >= 32000 and (duplex_step_task is None or duplex_step_task.done()):
                            chunk = _consume_pcm_bytes(32000)
                            _launch_duplex_step(chunk, is_real_mic=True)
                    await emit_status()
                    await send_json({"type": "state", "state": "listening"})
                elif mtype == "expert.cancel":
                    cid = str(msg.get("id") or "").strip()
                    if cid:
                        ok = expert_mgr.cancel_call(cid, reason="user_cancel")
                        await send_json({"type": "expert.cancelled", "id": cid, "ok": ok, "expert": expert_mgr.pending_summary()})
                    else:
                        n = expert_mgr.invalidate_generation(reason="user_cancel_all")
                        await send_json({"type": "expert.cancelled", "id": "*", "count": n, "expert": expert_mgr.pending_summary()})
                elif mtype == "playback.state":
                    client_playing = bool(msg.get("playing", False))
                    rem_ms = msg.get("remaining_ms")
                    if not client_playing:
                        server_playback_end_mono = 0.0
                        await _maybe_drain_expert_without_mic()
                    elif isinstance(rem_ms, (int, float)) and rem_ms > 0:
                        server_playback_end_mono = max(server_playback_end_mono, time.monotonic() + (float(rem_ms) / 1000.0))
                elif mtype == "mic.state":
                    if "muted" in msg:
                        client_mic_muted = bool(msg["muted"])
                    if "paused" in msg:
                        client_paused = bool(msg["paused"])
                    if "output_muted" in msg:
                        client_output_muted = bool(msg["output_muted"])
                    await _maybe_drain_expert_without_mic()
                elif mtype == "voice.select":
                    if duplex_engine and duplex_engine.ready and voice_owner["session_id"] not in (None, expert_mgr.session_id):
                        await send_json({"type": "error", "code": "voice_busy", "message": "Cannot change voice owned by another caller."})
                        continue
                    vid = str(msg.get("voice_id", ""))
                    vp = _resolve_voice_file(vid)
                    if vp:
                        active_voice = vid
                        if duplex_engine and duplex_engine.ready and _owns_voice():
                            await asyncio.to_thread(duplex_engine.select_voice, vp)
                        await send_json({"type": "voice.selected", "voice_id": active_voice})
                elif mtype == "avatar.select":
                    if duplex_engine and duplex_engine.ready and voice_owner["session_id"] not in (None, expert_mgr.session_id):
                        await send_json({"type": "error", "code": "voice_busy", "message": "Cannot change avatar owned by another caller."})
                        continue
                    aid = str(msg.get("avatar_id", "off"))
                    if aid in ("off", "bob-robot", "bob-f", "bob-m"):
                        active_avatar = aid
                        if avatar_engine and avatar_engine.ready and aid in ("bob-f", "bob-m"):
                            await asyncio.to_thread(avatar_engine.prepare_avatar, aid)
                        await send_json({"type": "avatar.selected", "avatar_id": active_avatar})
                elif mtype == "duflex.update":
                    if isinstance(msg.get("duflex"), dict):
                        role = msg["duflex"].get("role")
                        if role in DEFAULT_SYSTEM_PROMPTS and not msg["duflex"].get("system_prompt"):
                            msg["duflex"]["system_prompt"] = DEFAULT_SYSTEM_PROMPTS[role]
                        old_prof = expert_mgr.profile
                        duflex.update(msg["duflex"])
                        new_prof = str(msg["duflex"].get("profile") or old_prof).strip()
                        if new_prof != old_prof:
                            expert_mgr.invalidate_generation(reason="profile_switch", new_profile=new_prof)
                            await send_json({"type": "expert.status", "expert": expert_mgr.pending_summary()})
                        await send_json({"type": "duflex.updated", "duflex": duflex})
                elif mtype == "frame.jpeg":
                    telemetry["frames_received"] += 1
                    latest_frame_ts = time.time()
                    if msg.get("data"):
                        try:
                            latest_frame_jpeg = base64.b64decode(msg["data"])
                        except Exception:
                            pass
                    if telemetry["frames_received"] % 5 == 1:
                        await send_json({"type": "telemetry", "telemetry": telemetry})
                elif mtype == "audio.pcm16":
                    if duplex_engine and duplex_engine.ready and not _owns_voice():
                        continue
                    telemetry["audio_chunks_received"] += 1
                    if isinstance(msg.get("captured_samples"), int):
                        mic_stats["captured_samples_reported"] = max(
                            mic_stats["captured_samples_reported"], int(msg["captured_samples"])
                        )
                    if (duplex_active or duplex_starting) and duplex_engine and msg.get("data"):
                        try:
                            import numpy as np
                            raw_pcm = base64.b64decode(msg["data"])
                            pcm_buf.extend(raw_pcm)
                            now_m = time.monotonic()
                            pcm_chunk_arrivals.append((now_m, len(raw_pcm)))
                            audio_rate_bytes += len(raw_pcm)
                            mic_stats["received_samples"] += len(raw_pcm) // 2
                        except Exception:
                            raw_pcm = b""
                        # Keep buffer fresh: drop stale backlog past 2s so live latency never drifts
                        if len(pcm_buf) > 64000:
                            drop_n = len(pcm_buf) - 32000
                            dropped = bytes(pcm_buf[:drop_n])
                            del pcm_buf[:drop_n]
                            rem = drop_n
                            while rem > 0 and pcm_chunk_arrivals:
                                _, an = pcm_chunk_arrivals[0]
                                if an <= rem:
                                    pcm_chunk_arrivals.popleft()
                                    rem -= an
                                else:
                                    pcm_chunk_arrivals[0] = (pcm_chunk_arrivals[0][0], an - rem)
                                    rem = 0
                            disc_s = drop_n // 2
                            mic_stats["discarded_samples"] += disc_s
                            mic_stats["backlog_trim_events"] += 1
                            voiced_s = 0
                            for off in range(0, len(dropped) - 3199, 3200):
                                seg = np.frombuffer(dropped[off : off + 3200], dtype=np.int16).astype(np.float32) / 32768.0
                                if float(np.sqrt(np.mean(seg * seg))) >= speech_rms_thresh:
                                    voiced_s += 1600
                            mic_stats["discarded_voiced_samples"] += voiced_s
                            mic_stats["missing_audio_ms"] = round(mic_stats["discarded_samples"] / 16.0, 1)
                            print(
                                f"[duplex.mic.trim] dropped_ms={round(disc_s/16.0,1)} "
                                f"voiced_ms={round(voiced_s/16.0,1)} total_dropped_ms={mic_stats['missing_audio_ms']}",
                                flush=True,
                            )
                        mic_stats["pending_samples"] = len(pcm_buf) // 2
                        if duplex_active and coop_ctrl.enabled:
                            in_flight = (duplex_step_task is not None and not duplex_step_task.done())
                            coop_ctrl.publish(
                                live_active=(in_flight or len(pcm_buf) >= coop_lead_bytes),
                                step_in_flight=in_flight,
                                pending_audio_ms=len(pcm_buf) / 32.0,
                                next_deadline_ms_from_now=max(0.0, 1000.0 - (len(pcm_buf) / 32.0)),
                                step_est_ms=float(telemetry.get("last_ttft_ms") or 500.0),
                                assistant_speaking=(server_playback_end_mono > time.monotonic()),
                            )
                        # 1.0 second of 16 kHz mono int16 = 32,000 bytes
                        if duplex_active and len(pcm_buf) >= 32000 and (duplex_step_task is None or duplex_step_task.done()):
                            chunk = _consume_pcm_bytes(32000)
                            _launch_duplex_step(chunk, is_real_mic=True)
                elif mtype == "user.utterance":
                    if duplex_engine and duplex_engine.ready and not _owns_voice():
                        await send_json({"type": "error", "code": "voice_busy", "message": "Voice session owned by another caller."})
                        continue
                    text = str(msg.get("text") or "").strip()
                    if not text:
                        continue
                    if duplex_active and duplex_engine:
                        turn_id += 1
                        await send_json({"type": "transcript.done", "role": "user", "text": text})
                        typed_queue.append(text)
                        if duplex_step_task is None or duplex_step_task.done():
                            if len(pcm_buf) >= 32000:
                                chunk = _consume_pcm_bytes(32000)
                                _launch_duplex_step(chunk, is_real_mic=True)
                            else:
                                _launch_duplex_step(bytes(32000), is_real_mic=False)
                        continue
                    if active_task and not active_task.done():
                        active_task.cancel()
                    has_frame = bool(msg.get("has_frame")) or (latest_frame_ts is not None and (time.time() - latest_frame_ts) < 3.0)
                    await send_json({"type": "transcript.done", "role": "user", "text": text})
                    active_task = asyncio.create_task(run_chat_turn(text, has_frame))
                elif mtype == "barge_in":
                    if duplex_engine and duplex_engine.ready and voice_owner["session_id"] not in (None, expert_mgr.session_id):
                        await send_json({"type": "error", "code": "voice_busy", "message": "Cannot interrupt another caller's voice session."})
                        continue
                    # Normal interruption leaves valid in-flight expert work alive; just reset speech/playback gate.
                    tag_filter.reset()
                    active_expert_speech = None
                    server_playback_end_mono = 0.0
                    client_playing = False
                    turn_id += 1
                    if duplex_active and duplex_engine and _owns_voice():
                        duplex_engine.barge_in()
                    if active_task and not active_task.done():
                        active_task.cancel()
                    else:
                        await send_json({"type": "state", "state": "listening", "reason": "barge_in"})
                elif mtype == "session.stop":
                    tag_filter.reset()
                    active_expert_speech = None
                    expert_mgr.invalidate_generation(reason="session_stop")
                    typed_queue.clear()
                    sync_tool_queue.clear()
                    server_playback_end_mono = 0.0
                    client_playing = False
                    if duplex_active and duplex_engine and _owns_voice():
                        print(f"[duplex.mic.summary] {json.dumps(mic_stats)}", flush=True)
                        coop_ctrl.publish(live_active=False, force=True)
                        duplex_active = False
                        pcm_buf.clear()
                        pcm_chunk_arrivals.clear()
                        voice_owner["session_id"] = None
                        await asyncio.to_thread(duplex_engine.stop_session)
                    if active_task and not active_task.done():
                        active_task.cancel()
                    history.clear()
                    await send_json({"type": "expert.status", "expert": expert_mgr.pending_summary()})
                    await send_json({"type": "state", "state": "idle"})
        except (WebSocketDisconnect, RuntimeError):
            ws_closed = True
            if active_task and not active_task.done():
                active_task.cancel()
            return
        finally:
            ws_closed = True
            await expert_mgr.aclose()
            if _owns_voice():
                try:
                    if duplex_active and duplex_engine:
                        print(f"[duplex.mic.summary] {json.dumps(mic_stats)}", flush=True)
                        coop_ctrl.publish(live_active=False, force=True)
                        duplex_active = False
                        await asyncio.shield(asyncio.to_thread(duplex_engine.stop_session))
                finally:
                    voice_owner["session_id"] = None

    app.include_router(router)
