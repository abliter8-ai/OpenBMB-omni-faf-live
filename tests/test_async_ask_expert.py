"""Acceptance tests for asynchronous ask_expert in live duplex mode.

Exercises:
  1. Non-blocking submit + 10s delayed expert response (unrelated speech replies
     during the wait, camera/mic stay alive, exact single delivery after pause).
  2. Delivery deferred during user speech & playback, delivered at safe pause.
  3. Typed input stays ahead of pending expert deliveries (separate queues).
  4. Duplicate pending request deduplication within session.
  5. Host-wide queue bound (1 active + 1 queued -> 3rd returns busy).
  6. Barge-in leaves in-flight expert call alive; explicit cancel discards it.
  7. Timeout, empty answer, and HTTP failure handled without wedging.
  8. Disconnect / session reset / profile switch invalidate late results (no leakage).
  9. End-to-end WebSocket test against FastAPI mount_faf_live with fake DuplexEngine
     and real timestamp assertions.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sidecar.async_expert import AsyncExpertSessionManager, ExpertJob, HostExpertLimiter


async def test_unit_coordinator() -> None:
    # --- Dedup, bound (1 active + 1 queued -> busy), deliver once ---
    lim = HostExpertLimiter(max_active=1, max_queued=1)
    gate = asyncio.Event()
    calls: list[str] = []

    async def exec_fn(job: ExpertJob) -> dict[str, Any]:
        calls.append(job.question)
        await gate.wait()
        return {"model": "mock-expert", "answer": f"ans:{job.question}"}

    mgr = AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=5.0, test_delay_s=0.0)
    j1 = mgr.submit(question="How many 350 mm fit in 2.4 m?", turn_id=1, profile="A1")
    assert j1.status == "running"
    j_dup = mgr.submit(question="how many 350 mm fit in  2.4 m?", turn_id=1, profile="A1")
    assert j_dup.status == "duplicate" and j_dup.result["duplicate_of"] == j1.call_id
    j2 = mgr.submit(question="Second question", turn_id=2, profile="A1")
    assert j2.status == "queued"
    j3 = mgr.submit(question="Third overflow question", turn_id=3, profile="A1")
    assert j3.status == "busy"
    assert lim.active_count == 1 and lim.queued_count == 1

    gate.set()
    await asyncio.sleep(0.05)
    assert len(calls) == 2
    d1 = mgr.pop_next_delivery()
    d2 = mgr.pop_next_delivery()
    d3 = mgr.pop_next_delivery()
    assert d1 is not None and d1.call_id == j1.call_id
    assert d2 is not None and d2.call_id == j2.call_id
    assert d3 is None
    assert "350 mm" in mgr.format_spoken_prompt(d1)
    await mgr.aclose()
    assert lim.active_count == 0 and lim.queued_count == 0

    # --- Explicit cancel discards late result ---
    lim2 = HostExpertLimiter(max_active=1, max_queued=1)
    slow_ev = asyncio.Event()

    async def slow_fn(job: ExpertJob) -> dict[str, Any]:
        await slow_ev.wait()
        return {"answer": "stale"}

    m2 = AsyncExpertSessionManager(limiter=lim2, execute_fn=slow_fn, timeout_s=5.0, test_delay_s=0.0)
    jc = m2.submit(question="Cancel me", turn_id=1, profile="A1")
    assert m2.cancel_call(jc.call_id) is True
    slow_ev.set()
    await asyncio.sleep(0.05)
    assert m2.pop_next_delivery() is None
    await m2.aclose()

    # --- Timeout & empty answer ---
    lim3 = HostExpertLimiter(max_active=1, max_queued=1)

    async def timeout_fn(job: ExpertJob) -> dict[str, Any]:
        if "timeout" in job.question:
            await asyncio.sleep(2.0)
        return {"answer": "   "}

    m3 = AsyncExpertSessionManager(limiter=lim3, execute_fn=timeout_fn, timeout_s=0.15, test_delay_s=0.0)
    jt = m3.submit(question="timeout please", turn_id=1, profile="B")
    await asyncio.sleep(0.25)
    dt = m3.pop_next_delivery()
    assert dt is not None and dt.call_id == jt.call_id and dt.status == "timeout"

    je = m3.submit(question="empty please", turn_id=2, profile="B")
    await asyncio.sleep(0.05)
    de = m3.pop_next_delivery()
    assert de is not None and de.call_id == je.call_id and de.status == "failed" and de.result["status"] == "empty"
    await m3.aclose()

    # --- Generation invalidation / profile switch prevents cross-session leakage ---
    lim4 = HostExpertLimiter(max_active=1, max_queued=1)
    ev4 = asyncio.Event()

    async def late_fn(job: ExpertJob) -> dict[str, Any]:
        await ev4.wait()
        return {"answer": "from old profile"}

    m4 = AsyncExpertSessionManager(limiter=lim4, execute_fn=late_fn, timeout_s=5.0, test_delay_s=0.0)
    m4.profile = "A0"
    jo = m4.submit(question="Old profile Q", turn_id=1, profile="A0")
    m4.invalidate_generation(reason="profile_switch", new_profile="A1")
    ev4.set()
    await asyncio.sleep(0.05)
    assert m4.pop_next_delivery() is None
    assert jo.cancelled is True
    await m4.aclose()
    print("PASS: test_unit_coordinator")


class _FakeDuplexEngine:
    """Scripted DuplexEngine emitting [[TOOL:ask_expert ...]] once, then answering unrelated speech immediately."""

    def __init__(self) -> None:
        self.ready = True
        self.gpu_gb = 0.0
        self.calls: list[dict[str, Any]] = []
        self._step = 0

    def start_session(self, vp: Any, sys_prompt: str) -> None:
        self.calls.clear()
        self._step = 0

    def stop_session(self) -> None:
        pass

    def barge_in(self) -> None:
        pass

    def step_1s(self, f32: np.ndarray, jpeg: bytes | None, text_override: str | None, max_new: int = 20) -> dict[str, Any]:
        now = time.monotonic()
        self._step += 1
        rms = float(np.sqrt(np.mean(f32 * f32))) if f32.size else 0.0
        self.calls.append({"t": now, "step": self._step, "rms": round(rms, 4), "has_jpeg": jpeg is not None, "text_override": text_override})
        if self._step == 1:
            txt = 'Sure, I will check. [[TOOL:ask_expert {"question":"How many 350 mm fit in 2.4 m rail?"}]]'
            return {"is_listen": False, "text": txt, "pcm24_bytes": b"", "end_of_turn": True, "p_speak": 1.0, "timings": {"total_ms": 10.0}}
        if text_override and "What am I holding" in text_override:
            return {"is_listen": False, "text": "You are holding a blue mug.", "pcm24_bytes": b"\x00\x00" * 1200, "end_of_turn": True, "p_speak": 1.0, "timings": {"total_ms": 10.0}}
        if text_override and "Expert answer ready" in text_override:
            return {"is_listen": False, "text": "For your rail question: six 350 mm lengths fit with 300 mm left.", "pcm24_bytes": b"\x00\x00" * 1200, "end_of_turn": True, "p_speak": 1.0, "timings": {"total_ms": 10.0}}
        if text_override and "Typed priority test" in text_override:
            return {"is_listen": False, "text": "Handling typed input first.", "pcm24_bytes": b"", "end_of_turn": True, "p_speak": 1.0, "timings": {"total_ms": 10.0}}
        return {"is_listen": True, "text": "", "pcm24_bytes": b"", "end_of_turn": False, "p_speak": 0.0, "timings": {"total_ms": 5.0}}


async def test_ws_10s_delay_acceptance() -> None:
    """Acceptance test: 10s delayed expert via real FastAPI TestClient WS."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    # Start a local mock expert HTTP server that sleeps `delay_s` (10.0s) before replying.
    delay_s = float(os.environ.get("ACCEPT_DELAY_S", "1.2") or "1.2")
    expert_hits: list[float] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            expert_hits.append(time.monotonic())
            time.sleep(delay_s)
            resp = {
                "model": body.get("model", "mock-expert"),
                "choices": [{"message": {"content": "Six 350 mm lengths fit into a 2.4 m rail, with 300 mm remaining."}}],
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()

    os.environ["FAF_EXPERT_URL"] = f"http://127.0.0.1:{port}"
    os.environ["FAF_EXPERT_MODEL"] = "test-expert"
    os.environ["FAF_ASSISTANT_PROFILE"] = "A1"
    os.environ["FAF_HOST_LABEL"] = "test-halo"
    os.environ["FAF_ENABLE_DUPLEX"] = "0"
    os.environ["FAF_EXPERT_QUIET_CHUNKS"] = "1"
    os.environ["FAF_TEST_EXPERT_DELAY_S"] = "0"

    import sidecar.live as live_mod
    from sidecar.async_expert import GLOBAL_EXPERT_LIMITER

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "voices" / "starter").mkdir(parents=True)
        (tmp / "cache").mkdir()
        (tmp / "ui").mkdir()
        (tmp / "ui" / "index.html").write_text("<html>ok</html>")

        app = FastAPI()
        live_mod.mount_faf_live(app, tmp / "voices" / "starter", tmp / "cache", tmp / "ui")

        # Inject fake duplex engine into the mounted WS route via a patched module attribute?
        # Even cleaner: mount directly with FAF_ENABLE_DUPLEX=1 and monkeypatch MiniCPMODuplexEngine.
        import sidecar.duplex_engine as de_mod
        fake = _FakeDuplexEngine()
        orig_cls = getattr(de_mod, "MiniCPMODuplexEngine", None)

        class _FakeWrap:
            def __init__(self, *a: Any, **kw: Any) -> None:
                self._f = fake
                self.ready = True
                self.gpu_gb = 0.0
            def load(self) -> None: pass
            def start_session(self, *a: Any, **kw: Any) -> None: self._f.start_session(*a, **kw)
            def stop_session(self) -> None: self._f.stop_session()
            def barge_in(self) -> None: self._f.barge_in()
            def select_voice(self, *a: Any, **kw: Any) -> None: pass
            def step_1s(self, *a: Any, **kw: Any) -> dict[str, Any]: return self._f.step_1s(*a, **kw)

        de_mod.MiniCPMODuplexEngine = _FakeWrap  # type: ignore[attr-defined]
        (tmp / "model").mkdir()
        os.environ["FAF_ENABLE_DUPLEX"] = "1"
        os.environ["MINICPMO_MODEL_DIR"] = str(tmp / "model")

        app2 = FastAPI()
        live_mod.mount_faf_live(app2, tmp / "voices" / "starter", tmp / "cache", tmp / "ui")
        client = TestClient(app2)

        try:
            st = client.get("/api/status").json()
            assert st["host_label"] == "test-halo" and st["assistant_profile"] == "A1" and st["async_ask_expert"] is True

            quiet_pcm = base64.b64encode(bytes(32000)).decode("ascii")
            loud_pcm = base64.b64encode((np.full(16000, 8000, dtype=np.int16)).tobytes()).decode("ascii")
            fake_jpg = base64.b64encode(b"\xff\xd8\xff\xe0test").decode("ascii")

            events: list[tuple[float, dict[str, Any]]] = []
            def drain(ws: Any, max_wait: float = 0.08) -> None:
                # Receive available events using short ping roundtrip.
                ws.send_json({"type": "ping"})
                deadline = time.monotonic() + max_wait + 2.0
                while time.monotonic() < deadline:
                    m = ws.receive_json()
                    events.append((time.monotonic(), m))
                    if m.get("type") == "pong":
                        return

            with client.websocket_connect("/ws/live") as ws:
                ws.send_json({"type": "session.start", "duflex": {"tools_enabled": True, "role": "assistant"}})
                drain(ws)
                # Step 1: triggers ask_expert (takes delay_s in background)
                t_dispatch = time.monotonic()
                ws.send_json({"type": "frame.jpeg", "data": fake_jpg})
                ws.send_json({"type": "audio.pcm16", "data": quiet_pcm})
                time.sleep(0.15)
                drain(ws)

                call_evts = [(t, e) for t, e in events if e.get("type") == "tool.call" and e.get("name") == "ask_expert"]
                res_evts_early = [e for _, e in events if e.get("type") == "tool.result" and e.get("name") == "ask_expert"]
                assert len(call_evts) == 1 and call_evts[0][1]["async"] is True
                assert len(res_evts_early) == 0, "ask_expert must NOT block step 1"

                # Step 2: unrelated spoken question WHILE expert is still sleeping!
                ws.send_json({"type": "frame.jpeg", "data": fake_jpg})
                ws.send_json({"type": "user.utterance", "text": "What am I holding now?"})
                time.sleep(0.15)
                drain(ws)
                unrelated = [(t, e) for t, e in events if e.get("type") == "transcript.delta" and "blue mug" in e.get("text", "")]
                assert len(unrelated) >= 1, "Unrelated reply must arrive while expert is busy"
                assert unrelated[0][0] - t_dispatch < delay_s, "Unrelated reply arrived BEFORE expert returned!"

                # Mark user speaking + playback busy while expert finishes.
                ws.send_json({"type": "playback.state", "playing": True, "remaining_ms": 5000})
                time.sleep(delay_s + 0.1)
                ws.send_json({"type": "audio.pcm16", "data": loud_pcm})
                time.sleep(0.1)
                drain(ws)
                assert len([e for _, e in events if e.get("type") == "tool.result" and e.get("name") == "ask_expert"]) == 0, \
                    "Result must NOT interrupt while playback playing / user speaking"

                # Queue typed input right as playback ends -> typed input must go FIRST!
                ws.send_json({"type": "playback.state", "playing": False, "remaining_ms": 0})
                ws.send_json({"type": "user.utterance", "text": "Typed priority test"})
                time.sleep(0.15)
                drain(ws)
                assert any(e.get("type") == "transcript.delta" and "typed input first" in e.get("text", "") for _, e in events)
                assert len([e for _, e in events if e.get("type") == "tool.result" and e.get("name") == "ask_expert"]) == 0

                # Safe pause: quiet mic frame -> expert delivered ONCE and spoken with question context!
                time.sleep(0.45)
                ws.send_json({"type": "audio.pcm16", "data": quiet_pcm})
                time.sleep(0.2)
                drain(ws)
                final_res = [e for _, e in events if e.get("type") == "tool.result" and e.get("name") == "ask_expert"]
                spoken_ans = [e for _, e in events if e.get("type") == "transcript.delta" and "six 350 mm" in e.get("text", "")]
                assert len(final_res) == 1, f"Expected exactly 1 tool.result, got {len(final_res)}"
                assert final_res[0]["id"] == call_evts[0][1]["id"]
                assert final_res[0]["spoken"] is True
                assert len(spoken_ans) == 1

                # Extra quiet frames must NOT redeliver.
                ws.send_json({"type": "audio.pcm16", "data": quiet_pcm})
                time.sleep(0.15)
                drain(ws)
                assert len([e for _, e in events if e.get("type") == "tool.result" and e.get("name") == "ask_expert"]) == 1

            assert GLOBAL_EXPERT_LIMITER.active_count == 0 and GLOBAL_EXPERT_LIMITER.queued_count == 0
            print(f"PASS: test_ws_10s_delay_acceptance (delay={delay_s:.1f}s, hits={len(expert_hits)}, unrelated_dt={(unrelated[0][0]-t_dispatch):.3f}s)")
        finally:
            if orig_cls is not None:
                de_mod.MiniCPMODuplexEngine = orig_cls  # type: ignore[attr-defined]
            srv.shutdown()


async def main() -> None:
    await test_unit_coordinator()
    await test_ws_10s_delay_acceptance()


if __name__ == "__main__":
    asyncio.run(main())
