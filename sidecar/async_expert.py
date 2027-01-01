"""Bounded asynchronous ask_expert coordinator for faf live duplex mode.

Design invariants:
  - Never blocks the duplex loop or microphone admission.
  - Host-wide admission bound: default max_active=1, max_queued=1 (per process/host).
  - Every slot reservation is owned by a single `SlotLease` with idempotent `release()`,
    so cancellation before task startup, while queued, during execution, or exactly at
    waiter promotion can never strand a slot, double-release, or run two backend jobs.
  - Per-session deduplication for identical pending (question, context) requests.
  - Worker tasks NEVER write to the WebSocket or call DuplexEngine directly; they
    enqueue completion records onto the owning session's delivery queue.
  - Only the live loop drains delivery records at a safe pause (user not speaking,
    playback idle, no typed text waiting, not inside a streaming tool tag).
  - Normal turn changes & barge-in leave valid expert calls alive.
  - Explicit cancel, disconnect, session reset, and profile switch invalidate calls
    and discard any late results (guarded by session_id + session_gen + delivered_ids).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


def _norm_text(val: str) -> str:
    return " ".join((val or "").strip().lower().split())


class SlotLease:
    """Explicit single-owner reservation for HostExpertLimiter (idempotent release)."""

    def __init__(
        self,
        limiter: HostExpertLimiter,
        state: str,
        future: asyncio.Future[None] | None = None,
    ) -> None:
        self._limiter = limiter
        self._state = state  # "active" | "queued" | "released"
        self.future = future

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_active(self) -> bool:
        return self._state == "active"

    def _promote(self) -> bool:
        """Atomically transfer active ownership from releaser to this queued lease."""
        if self._state != "queued":
            return False
        if self.future is None or self.future.done():
            self._state = "released"
            return False
        self._state = "active"
        self.future.set_result(None)
        return True

    def release(self) -> bool:
        """Release reservation at most once. Returns True only on the transition to released."""
        if self._state == "released":
            return False
        prev = self._state
        self._state = "released"
        if prev == "queued":
            self._limiter._drop_queued(self)
            return True
        # prev == "active": hand slot to next live waiter or decrement _active
        self._limiter._release_active_slot()
        return True


class HostExpertLimiter:
    """Process/host-wide bound: at most `max_active` running and `max_queued` waiting."""

    def __init__(self, max_active: int = 1, max_queued: int = 1) -> None:
        self.max_active = max(1, int(max_active))
        self.max_queued = max(0, int(max_queued))
        self._active: int = 0
        self._waiters: deque[SlotLease] = deque()

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def queued_count(self) -> int:
        return len(self._waiters)

    def try_reserve(self) -> SlotLease | None:
        """Synchronously reserve an active or queued SlotLease without awaiting."""
        if self._active < self.max_active:
            self._active += 1
            return SlotLease(self, "active", None)
        if len(self._waiters) < self.max_queued:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            lease = SlotLease(self, "queued", fut)
            self._waiters.append(lease)
            return lease
        return None

    def _drop_queued(self, lease: SlotLease) -> None:
        try:
            self._waiters.remove(lease)
        except ValueError:
            pass
        if lease.future is not None and not lease.future.done():
            lease.future.cancel()

    def _release_active_slot(self) -> None:
        while self._waiters:
            nxt = self._waiters.popleft()
            if nxt._promote():
                # Active ownership transferred to nxt; _active remains unchanged.
                return
        self._active = max(0, self._active - 1)


# Single host-wide limiter shared across all WS sessions in this sidecar process.
GLOBAL_EXPERT_LIMITER = HostExpertLimiter(
    max_active=int(os.environ.get("FAF_EXPERT_MAX_ACTIVE", "1") or "1"),
    max_queued=int(os.environ.get("FAF_EXPERT_MAX_QUEUED", "1") or "1"),
)


@dataclass
class ExpertJob:
    call_id: str
    session_id: str
    session_gen: int
    turn_id: int
    profile: str
    question: str
    context: str
    dedup_key: str
    is_cf_guest: bool
    silent: bool
    submitted_at: float
    deadline_s: float
    started_at: float | None = None
    finished_at: float | None = None
    dequeued_at: float | None = None
    first_matching_audio_at: float | None = None
    playback_verified: bool = False
    has_started_execution: bool = False
    cancelled: bool = False
    cancel_reason: str = ""
    status: str = "queued"  # queued | running | completed | failed | timeout | cancelled | busy | duplicate
    result: dict[str, Any] = field(default_factory=dict)
    lease: SlotLease | None = None
    task: asyncio.Task[None] | None = None

    def timings_dict(self) -> dict[str, Any]:
        q_ms = None
        inf_ms = None
        ctd_ms = None
        d2a_ms = None
        c2a_ms = None
        tot_ms = None
        if self.started_at is not None:
            q_ms = round((self.started_at - self.submitted_at) * 1000.0, 1)
        if self.started_at is not None and self.finished_at is not None:
            inf_ms = round((self.finished_at - self.started_at) * 1000.0, 1)
        if self.finished_at is not None and self.dequeued_at is not None:
            ctd_ms = round((self.dequeued_at - self.finished_at) * 1000.0, 1)
        if self.dequeued_at is not None and self.first_matching_audio_at is not None:
            d2a_ms = round((self.first_matching_audio_at - self.dequeued_at) * 1000.0, 1)
        if self.finished_at is not None and self.first_matching_audio_at is not None:
            c2a_ms = round((self.first_matching_audio_at - self.finished_at) * 1000.0, 1)
        end_ref = self.first_matching_audio_at or self.dequeued_at or self.finished_at
        if end_ref is not None:
            tot_ms = round((end_ref - self.submitted_at) * 1000.0, 1)
        return {
            "submitted_at": round(self.submitted_at, 4),
            "started_at": round(self.started_at, 4) if self.started_at is not None else None,
            "finished_at": round(self.finished_at, 4) if self.finished_at is not None else None,
            "dequeued_at": round(self.dequeued_at, 4) if self.dequeued_at is not None else None,
            "first_matching_audio_at": (
                round(self.first_matching_audio_at, 4) if self.first_matching_audio_at is not None else None
            ),
            "queue_ms": q_ms,
            "inference_ms": inf_ms,
            "completion_to_dequeue_ms": ctd_ms,
            "dequeue_to_first_audio_ms": d2a_ms,
            "completion_to_first_audio_ms": c2a_ms,
            "playback_verified": self.playback_verified,
            "total_ms": tot_ms,
        }

    def public_meta(self) -> dict[str, Any]:
        return {
            "id": self.call_id,
            "session_id": self.session_id,
            "session_gen": self.session_gen,
            "turn_id": self.turn_id,
            "profile": self.profile,
            "question": self.question,
            "context": self.context,
            "status": self.status,
            "silent": self.silent,
            "async": True,
        }


class AsyncExpertSessionManager:
    """Owns async ask_expert jobs and completion deliveries for one WS session."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        limiter: HostExpertLimiter | None = None,
        execute_fn: Callable[[ExpertJob], Awaitable[dict[str, Any]]],
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        timeout_s: float | None = None,
        test_delay_s: float | None = None,
    ) -> None:
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.limiter = limiter or GLOBAL_EXPERT_LIMITER
        self._execute_fn = execute_fn
        self._on_event = on_event
        self.timeout_s = float(
            timeout_s if timeout_s is not None else (os.environ.get("FAF_EXPERT_TIMEOUT_S", "45") or "45")
        )
        self.test_delay_s = float(
            test_delay_s if test_delay_s is not None else (os.environ.get("FAF_TEST_EXPERT_DELAY_S", "0") or "0")
        )
        self.session_gen: int = 1
        self.profile: str = (
            os.environ.get("FAF_ASSISTANT_PROFILE", "").strip()
            or os.environ.get("FAF_EXPERT_MODEL", "default").strip()
        )
        self._jobs: dict[str, ExpertJob] = {}
        self._pending_dedup: dict[str, str] = {}
        self._ready_queue: deque[ExpertJob] = deque()
        self._delivered_ids: set[str] = set()
        self._closed: bool = False

    def pending_summary(self) -> dict[str, Any]:
        active = 0
        queued = 0
        items: list[dict[str, Any]] = []
        for job in self._jobs.values():
            if job.session_gen != self.session_gen or job.cancelled:
                continue
            if job.status in ("running", "queued"):
                if job.status == "running":
                    active += 1
                else:
                    queued += 1
                items.append({
                    "id": job.call_id,
                    "status": job.status,
                    "question": job.question[:100],
                    "turn_id": job.turn_id,
                })
        return {
            "active": active,
            "queued": queued,
            "host_active": self.limiter.active_count,
            "host_queued": self.limiter.queued_count,
            "pending_deliveries": len(self._ready_queue),
            "items": items,
        }

    def has_ready_delivery(self) -> bool:
        while self._ready_queue:
            top = self._ready_queue[0]
            if not self._is_deliverable(top):
                self._ready_queue.popleft()
                continue
            return True
        return False

    def _is_deliverable(self, job: ExpertJob) -> bool:
        return (
            not self._closed
            and not job.cancelled
            and job.session_id == self.session_id
            and job.session_gen == self.session_gen
            and job.profile == self.profile
            and job.call_id not in self._delivered_ids
        )

    def _release_job_lease(self, job: ExpertJob) -> None:
        if job.lease is not None:
            job.lease.release()

    def submit(
        self,
        *,
        question: str,
        context: str = "",
        turn_id: int = 0,
        profile: str | None = None,
        is_cf_guest: bool = False,
        silent: bool = False,
        call_id: str | None = None,
    ) -> ExpertJob:
        """Queue an ask_expert call synchronously without awaiting inference or slots."""
        q = (question or "").strip()
        ctx = (context or "").strip()
        prof = (profile or self.profile).strip() or "default"
        self.profile = prof
        cid = call_id or f"exp_{uuid.uuid4().hex[:10]}"
        now = time.monotonic()
        dedup_key = f"{self.session_gen}|{prof}|{_norm_text(q)}|{_norm_text(ctx)}"

        if not q:
            return ExpertJob(
                call_id=cid, session_id=self.session_id, session_gen=self.session_gen,
                turn_id=turn_id, profile=prof, question=q, context=ctx, dedup_key=dedup_key,
                is_cf_guest=is_cf_guest, silent=silent, submitted_at=now, deadline_s=self.timeout_s,
                finished_at=now, status="failed",
                result={"ok": False, "error": "question is required", "status": "failed"},
            )

        existing_id = self._pending_dedup.get(dedup_key)
        if existing_id and existing_id in self._jobs:
            ex = self._jobs[existing_id]
            if not ex.cancelled and ex.status in ("queued", "running") and ex.session_gen == self.session_gen:
                return ExpertJob(
                    call_id=cid, session_id=self.session_id, session_gen=self.session_gen,
                    turn_id=turn_id, profile=prof, question=q, context=ctx, dedup_key=dedup_key,
                    is_cf_guest=is_cf_guest, silent=silent, submitted_at=now, deadline_s=self.timeout_s,
                    finished_at=now, status="duplicate",
                    result={
                        "ok": True,
                        "status": "duplicate",
                        "duplicate_of": ex.call_id,
                        "message": "That exact question is already in progress with the expert.",
                    },
                )

        lease = self.limiter.try_reserve()
        if lease is None:
            return ExpertJob(
                call_id=cid, session_id=self.session_id, session_gen=self.session_gen,
                turn_id=turn_id, profile=prof, question=q, context=ctx, dedup_key=dedup_key,
                is_cf_guest=is_cf_guest, silent=silent, submitted_at=now, deadline_s=self.timeout_s,
                finished_at=now, status="busy",
                result={
                    "ok": False,
                    "status": "busy",
                    "error": "The expert is busy with other requests right now (queue full). Please try again shortly.",
                },
            )

        job = ExpertJob(
            call_id=cid,
            session_id=self.session_id,
            session_gen=self.session_gen,
            turn_id=turn_id,
            profile=prof,
            question=q,
            context=ctx,
            dedup_key=dedup_key,
            is_cf_guest=is_cf_guest,
            silent=silent,
            submitted_at=now,
            deadline_s=self.timeout_s,
            status="queued" if lease.state == "queued" else "running",
            lease=lease,
        )
        self._jobs[cid] = job
        self._pending_dedup[dedup_key] = cid
        try:
            job.task = asyncio.create_task(self._run_job(job))
        except Exception:
            self._release_job_lease(job)
            self._pending_dedup.pop(dedup_key, None)
            self._jobs.pop(cid, None)
            raise
        return job

    async def _run_job(self, job: ExpertJob) -> None:
        lease = job.lease
        try:
            if lease is None:
                return
            remaining = max(0.1, job.deadline_s - (time.monotonic() - job.submitted_at))
            if lease.future is not None:
                await asyncio.wait_for(asyncio.shield(lease.future), timeout=remaining)
            if job.cancelled or not lease.is_active or job.session_gen != self.session_gen or self._closed:
                job.status = "cancelled"
                return
            job.started_at = time.monotonic()
            job.status = "running"
            if self._on_event:
                await self._on_event({"type": "expert.status", "expert": self.pending_summary()})

            remaining = max(0.1, job.deadline_s - (time.monotonic() - job.submitted_at))

            async def _invoke() -> dict[str, Any]:
                if self.test_delay_s > 0:
                    await asyncio.sleep(self.test_delay_s)
                return await self._execute_fn(job)

            job.has_started_execution = True
            raw_res = await asyncio.wait_for(_invoke(), timeout=remaining)
            job.finished_at = time.monotonic()
            if job.cancelled or not lease.is_active or job.session_gen != self.session_gen or self._closed:
                job.status = "cancelled"
                return
            if not isinstance(raw_res, dict):
                raw_res = {"ok": False, "error": "Expert returned malformed response"}
            if raw_res.get("error"):
                job.status = "failed"
                job.result = {**raw_res, "ok": False, "status": "failed"}
            else:
                ans = str(raw_res.get("answer") or "").strip()
                if not ans:
                    job.status = "failed"
                    job.result = {"ok": False, "status": "empty", "error": "Expert returned an empty answer."}
                else:
                    job.status = "completed"
                    job.result = {**raw_res, "ok": True, "status": "completed", "answer": ans[:1500]}
        except asyncio.TimeoutError:
            job.finished_at = time.monotonic()
            if not job.cancelled:
                job.status = "timeout"
                job.result = {
                    "ok": False,
                    "status": "timeout",
                    "error": f"Expert timed out after {job.deadline_s:.0f}s.",
                }
        except asyncio.CancelledError:
            job.finished_at = time.monotonic()
            job.status = "cancelled"
            if not job.cancelled:
                job.cancelled = True
                job.cancel_reason = job.cancel_reason or "cancelled"
            raise
        except Exception as exc:
            job.finished_at = time.monotonic()
            if not job.cancelled:
                job.status = "failed"
                job.result = {"ok": False, "status": "failed", "error": f"Expert error: {exc}"}
        finally:
            self._release_job_lease(job)
            if self._pending_dedup.get(job.dedup_key) == job.call_id:
                self._pending_dedup.pop(job.dedup_key, None)
            if self._is_deliverable(job) and job.status in ("completed", "failed", "timeout"):
                self._ready_queue.append(job)
            if self._on_event and not self._closed:
                try:
                    await self._on_event({"type": "expert.status", "expert": self.pending_summary()})
                except Exception:
                    pass

    def pop_next_delivery(self) -> ExpertJob | None:
        """Called ONLY by the live loop at a safe pause; marks job dequeued once."""
        while self._ready_queue:
            job = self._ready_queue.popleft()
            if not self._is_deliverable(job):
                continue
            self._delivered_ids.add(job.call_id)
            job.dequeued_at = time.monotonic()
            return job
        return None

    def mark_first_audio(self, job: ExpertJob, *, at_mono: float | None = None) -> None:
        if job.first_matching_audio_at is None:
            job.first_matching_audio_at = at_mono if at_mono is not None else time.monotonic()

    def format_spoken_prompt(self, job: ExpertJob) -> str:
        """Format the expert result safely as data for MiniCPM to speak once with topic context."""
        q_short = job.question.replace("\n", " ").strip()[:160]
        if job.status == "completed":
            ans_short = str(job.result.get("answer") or "").replace("\n", " ").strip()[:700]
            return (
                f"[Expert answer ready for earlier question: {json.dumps(q_short)}]\n"
                f"Expert result: {json.dumps(ans_short)}\n"
                "Briefly tell the user this answer now in 1-2 natural spoken sentences, "
                "explicitly naming what earlier question it answers."
            )
        err = str(job.result.get("error") or "The expert could not answer.").replace("\n", " ").strip()[:240]
        return (
            f"[Expert call {job.status} for earlier question: {json.dumps(q_short)}]\n"
            f"Note: {json.dumps(err)}\n"
            "Briefly let the user know in one short spoken sentence."
        )

    def cancel_call(self, call_id: str, reason: str = "user_cancel") -> bool:
        job = self._jobs.get(call_id)
        if not job or job.cancelled or job.call_id in self._delivered_ids:
            return False
        job.cancelled = True
        job.cancel_reason = reason
        job.status = "cancelled"
        if self._pending_dedup.get(job.dedup_key) == job.call_id:
            self._pending_dedup.pop(job.dedup_key, None)
        # Release queued or never-started reservations synchronously so pre-start cancel
        # never strands a slot; for an executing job, let _run_job's finally release only
        # after the underlying request/stream cleanup has finished closing.
        if not job.has_started_execution:
            self._release_job_lease(job)
        if job.task and not job.task.done():
            job.task.cancel()
        return True

    def invalidate_generation(self, *, reason: str = "session_reset", new_profile: str | None = None) -> int:
        """Bump session generation, cancel all pending work, release leases, discard queued deliveries."""
        self.session_gen += 1
        if new_profile is not None:
            self.profile = new_profile.strip() or self.profile
        cancelled_n = 0
        for cid, job in list(self._jobs.items()):
            if job.session_gen < self.session_gen and not job.cancelled and cid not in self._delivered_ids:
                job.cancelled = True
                job.cancel_reason = reason
                if job.status in ("queued", "running"):
                    job.status = "cancelled"
                    cancelled_n += 1
                if not job.has_started_execution:
                    self._release_job_lease(job)
                if job.task and not job.task.done():
                    job.task.cancel()
        self._pending_dedup.clear()
        self._ready_queue.clear()
        return cancelled_n

    async def aclose(self) -> None:
        self._closed = True
        self.invalidate_generation(reason="disconnect")
        tasks = [j.task for j in self._jobs.values() if j.task and not j.task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
