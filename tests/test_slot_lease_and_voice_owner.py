"""Deterministic tests for SlotLease idempotent cancellation and single voice owner."""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sidecar.async_expert import AsyncExpertSessionManager, ExpertJob, HostExpertLimiter


async def test_cancel_before_task_startup() -> None:
    async def exec_fn(job: ExpertJob) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {"answer": f"ok:{job.question}"}

    for case in ("cancel_call", "profile_change", "session_reset", "disconnect"):
        lim = HostExpertLimiter(max_active=1, max_queued=1)
        mgr = AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=1.0, test_delay_s=0.0)
        j = mgr.submit(question="q1", profile="A1")
        if case == "cancel_call":
            assert mgr.cancel_call(j.call_id) is True
        elif case == "profile_change":
            mgr.invalidate_generation(reason="profile_switch", new_profile="B")
        elif case == "session_reset":
            mgr.invalidate_generation(reason="session_reset")
        elif case == "disconnect":
            await mgr.aclose()
        assert lim.active_count == 0 and lim.queued_count == 0, (case, lim.active_count, lim.queued_count)
        await asyncio.sleep(0.02)
        assert lim.active_count == 0 and lim.queued_count == 0
        assert mgr.pop_next_delivery() is None

        fresh = AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=1.0, test_delay_s=0.0)
        jf = fresh.submit(question="fresh", profile="B")
        await asyncio.wait_for(jf.task, timeout=1.0)
        assert jf.status == "completed" and jf.result["answer"] == "ok:fresh"
        await fresh.aclose()
        assert lim.active_count == 0 and lim.queued_count == 0


async def test_cancel_queued_and_mid_flight_and_promotion_race() -> None:
    in_flight = 0
    max_in_flight = 0
    started_ev = asyncio.Event()
    release_ev = asyncio.Event()

    async def exec_fn(job: ExpertJob) -> dict[str, Any]:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if job.question == "active":
            started_ev.set()
            await release_ev.wait()
        else:
            await asyncio.sleep(0.01)
        in_flight -= 1
        return {"answer": f"ans:{job.question}"}

    # 1) Cancel queued waiter while active runs
    lim = HostExpertLimiter(max_active=1, max_queued=1)
    mgr = AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=2.0, test_delay_s=0.0)
    j1 = mgr.submit(question="active")
    await started_ev.wait()
    j2 = mgr.submit(question="queued_cancel")
    assert j2.status == "queued" and lim.queued_count == 1
    assert mgr.cancel_call(j2.call_id) is True
    assert lim.active_count == 1 and lim.queued_count == 0
    j3 = mgr.submit(question="overflow_check_replaces_slot")
    assert j3.status == "queued"
    j4 = mgr.submit(question="must_be_busy")
    assert j4.status == "busy"
    release_ev.set()
    await asyncio.gather(j1.task, j2.task, j3.task, return_exceptions=True)
    assert lim.active_count == 0 and lim.queued_count == 0
    assert max_in_flight == 1
    ds = [mgr.pop_next_delivery(), mgr.pop_next_delivery(), mgr.pop_next_delivery()]
    assert [d.call_id if d else None for d in ds] == [j1.call_id, j3.call_id, None]
    await mgr.aclose()

    # 2) Cancel waiter EXACTLY as active releases and promotes it (same event-loop tick!)
    lim2 = HostExpertLimiter(max_active=1, max_queued=1)
    m2 = AsyncExpertSessionManager(limiter=lim2, execute_fn=exec_fn, timeout_s=2.0, test_delay_s=0.0)
    started_ev.clear()
    release_ev.clear()
    a1 = m2.submit(question="active")
    a2 = m2.submit(question="promoted_then_cancelled")
    assert a1.lease is not None and a2.lease is not None
    # Synchronously release a1 (promotes a2 to active immediately!) and cancel a2 before loop ticks.
    assert a1.lease.release() is True
    assert a1.lease.release() is False  # idempotent!
    assert a2.lease.state == "active" and lim2.active_count == 1
    assert m2.cancel_call(a2.call_id) is True
    assert lim2.active_count == 0 and lim2.queued_count == 0
    # Fresh job must run immediately with zero leaked slot!
    release_ev.set()
    a3 = m2.submit(question="after_race")
    await asyncio.wait_for(a3.task, timeout=1.0)
    assert a3.status == "completed" and lim2.active_count == 0 and lim2.queued_count == 0
    await m2.aclose()


async def test_double_release_never_allows_two_concurrent() -> None:
    lim = HostExpertLimiter(max_active=1, max_queued=1)
    l1 = lim.try_reserve()
    assert l1 is not None and l1.state == "active"
    l2 = lim.try_reserve()
    assert l2 is not None and l2.state == "queued"
    assert lim.try_reserve() is None  # busy!
    assert l1.release() is True
    assert l1.release() is False  # double release is a no-op
    assert l2.state == "active" and lim.active_count == 1 and lim.queued_count == 0
    # l3 must queue behind l2, NOT run concurrently!
    l3 = lim.try_reserve()
    assert l3 is not None and l3.state == "queued"
    assert l2.release() is True
    assert l2.release() is False
    assert l3.state == "active" and lim.active_count == 1
    assert l3.release() is True
    assert lim.active_count == 0 and lim.queued_count == 0


async def test_cancellation_stress() -> None:
    rng = random.Random(653)
    lim = HostExpertLimiter(max_active=1, max_queued=1)
    in_flight = 0
    max_in_flight = 0

    async def exec_fn(job: ExpertJob) -> dict[str, Any]:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(rng.uniform(0.001, 0.008))
            return {"answer": f"ok:{job.call_id}"}
        finally:
            in_flight -= 1

    mgrs = [
        AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=1.0, test_delay_s=0.0)
        for _ in range(3)
    ]
    for i in range(200):
        m = mgrs[i % len(mgrs)]
        j = m.submit(question=f"q{i}", profile="B")
        act = rng.random()
        if j.status in ("running", "queued"):
            if act < 0.30:
                m.cancel_call(j.call_id)
            elif act < 0.42:
                m.invalidate_generation(reason="session_reset")
            elif act < 0.50:
                m.invalidate_generation(reason="profile_switch", new_profile="A1" if m.profile == "B" else "B")
            else:
                await asyncio.sleep(rng.uniform(0.0, 0.006))
                if rng.random() < 0.35:
                    m.cancel_call(j.call_id)
    for m in mgrs:
        await m.aclose()
    await asyncio.sleep(0.05)
    assert lim.active_count == 0 and lim.queued_count == 0, (lim.active_count, lim.queued_count)
    assert max_in_flight <= 1, max_in_flight

    fresh = AsyncExpertSessionManager(limiter=lim, execute_fn=exec_fn, timeout_s=1.0, test_delay_s=0.0)
    jf = fresh.submit(question="final_fresh", profile="B")
    await asyncio.wait_for(jf.task, timeout=1.0)
    assert jf.status == "completed"
    await fresh.aclose()
    assert lim.active_count == 0 and lim.queued_count == 0


async def test_single_voice_owner_isolation() -> None:
    import socket
    import uvicorn
    import websockets
    from fastapi import FastAPI
    import sidecar.live as live_mod
    import sidecar.duplex_engine as de_mod

    state_log: list[str] = []

    class FakeDuplexEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.ready = True
            self.gpu_gb = 2.49
            self.voice: str | None = None

        def load(self) -> None:
            pass

        def start_session(self, vp: Path | None, sys_prompt: str) -> None:
            self.voice = vp.name if vp else None
            state_log.append(f"start:{self.voice}")

        def select_voice(self, vp: Path) -> None:
            self.voice = vp.name
            state_log.append(f"voice:{self.voice}")

        def barge_in(self) -> None:
            state_log.append("barge_in")

        def stop_session(self) -> None:
            state_log.append("stop")

        def step_1s(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"is_listen": True, "p_speak": 0.0, "text": "", "pcm24_bytes": b"", "timings": {"total_ms": 5.0}}

    orig_cls = de_mod.MiniCPMODuplexEngine
    de_mod.MiniCPMODuplexEngine = FakeDuplexEngine
    os.environ["FAF_ENABLE_DUPLEX"] = "1"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vdir = root / "voices" / "starter"
        cdir = root / "voices" / "prebaked"
        mdir = root / "model"
        uidir = root / "ui"
        for d in (vdir, cdir, mdir, uidir):
            d.mkdir(parents=True)
        (vdir / "british-male.wav").write_bytes(b"RIFF")
        (vdir / "usmale.wav").write_bytes(b"RIFF")
        os.environ["MINICPMO_MODEL_DIR"] = str(mdir)
        app = FastAPI()
        live_mod.mount_faf_live(app, vdir, cdir, uidir, vocoder_backend_name="mock")

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        stask = asyncio.create_task(srv.serve())
        for _ in range(50):
            if srv.started:
                break
            await asyncio.sleep(0.02)
        url = f"ws://127.0.0.1:{port}/ws/live"
        try:
            async with websockets.connect(url) as ws1:
                await ws1.recv(); await ws1.recv()
                await ws1.send(json.dumps({"type": "session.start", "voice_id": "british-male"}))
                await ws1.recv(); await ws1.recv()
                assert state_log == ["start:british-male.wav"], state_log

                async with websockets.connect(url) as ws2:
                    await ws2.recv(); await ws2.recv()
                    await ws2.send(json.dumps({"type": "session.start", "voice_id": "usmale"}))
                    err = json.loads(await ws2.recv())
                    assert err.get("type") == "error" and err.get("code") == "voice_busy", err
                    await ws2.send(json.dumps({"type": "voice.select", "voice_id": "usmale"}))
                    err2 = json.loads(await ws2.recv())
                    assert err2.get("code") == "voice_busy", err2
                    await ws2.send(json.dumps({"type": "barge_in"}))
                    err3 = json.loads(await ws2.recv())
                    assert err3.get("code") == "voice_busy", err3
                    await ws2.send(json.dumps({"type": "session.stop"}))
                    await ws2.recv(); await ws2.recv()
                await asyncio.sleep(0.05)
                # ws2 disconnected: MUST NOT have changed voice, interrupted, or stopped ws1!
                assert state_log == ["start:british-male.wav"], state_log

            for _ in range(50):
                if "stop" in state_log:
                    break
                await asyncio.sleep(0.01)
            assert "stop" in state_log, state_log

            async with websockets.connect(url) as ws3:
                await ws3.recv(); await ws3.recv()
                await ws3.send(json.dumps({"type": "session.start", "voice_id": "usmale"}))
                await ws3.recv(); await ws3.recv()
                assert "start:usmale.wav" in state_log, state_log
        finally:
            srv.should_exit = True
            await stask
            de_mod.MiniCPMODuplexEngine = orig_cls


async def test_no_early_promotion_until_cleanup_closes() -> None:
    for mode in ("cancel_call", "session_reset", "disconnect", "timeout"):
        lim = HostExpertLimiter(max_active=1, max_queued=1)
        started, cleaning, allow_exit, second = [asyncio.Event() for _ in range(4)]
        trace: list[str] = []

        async def execute(job: ExpertJob) -> dict[str, Any]:
            trace.append("enter " + job.question)
            if job.question == "A":
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    trace.append("cleaning A")
                    cleaning.set()
                    await allow_exit.wait()
                    trace.append("closed A")
            else:
                second.set()
                return {"answer": "ok"}

        tout = 0.08 if mode == "timeout" else 5.0
        m1 = AsyncExpertSessionManager(limiter=lim, execute_fn=execute, test_delay_s=0, timeout_s=tout)
        m2 = AsyncExpertSessionManager(limiter=lim, execute_fn=execute, test_delay_s=0, timeout_s=5.0)
        a = m1.submit(question="A")
        await asyncio.wait_for(started.wait(), 1)
        b = m2.submit(question="B")
        await asyncio.sleep(0)
        close_task = None
        if mode == "cancel_call":
            assert m1.cancel_call(a.call_id) is True
        elif mode == "session_reset":
            assert m1.invalidate_generation(reason="session_reset") == 1
        elif mode == "disconnect":
            close_task = asyncio.create_task(m1.aclose())
        try:
            await asyncio.wait_for(cleaning.wait(), 1)
            # B MUST NOT enter while A is still unwinding/closing its stream.
            assert not second.is_set(), f"{mode}: B entered before A closed: {trace}"
            try:
                await asyncio.wait_for(second.wait(), 0.08)
            except asyncio.TimeoutError:
                pass
            assert not second.is_set(), f"{mode}: B entered during A cleanup: {trace}"
        finally:
            allow_exit.set()
        tasks = [t for t in (a.task, b.task, close_task) if t is not None]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 2)
        assert trace.index("closed A") < trace.index("enter B"), (mode, trace)
        assert (lim.active_count, lim.queued_count) == (0, 0), (mode, lim.active_count, lim.queued_count)
        assert b.status == "completed", (mode, b.status)
        assert m2.pop_next_delivery() is b and m2.pop_next_delivery() is None
        await m1.aclose()
        await m2.aclose()


async def main() -> None:
    await test_cancel_before_task_startup()
    print("PASS: test_cancel_before_task_startup")
    await test_cancel_queued_and_mid_flight_and_promotion_race()
    print("PASS: test_cancel_queued_and_mid_flight_and_promotion_race")
    await test_no_early_promotion_until_cleanup_closes()
    print("PASS: test_no_early_promotion_until_cleanup_closes")
    await test_double_release_never_allows_two_concurrent()
    print("PASS: test_double_release_never_allows_two_concurrent")
    await test_cancellation_stress()
    print("PASS: test_cancellation_stress")
    await test_single_voice_owner_isolation()
    print("PASS: test_single_voice_owner_isolation")


if __name__ == "__main__":
    asyncio.run(main())
