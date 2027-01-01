"""Optional shared local control block for cooperative GPU scheduling (disabled by default)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class CoopControlPublisher:
    """Publishes live voice urgency, backlog, and deadline atomically to `FAF_COOP_CTRL_PATH`.

    Disabled completely unless `FAF_COOP_CTRL_PATH` is set.
    """

    def __init__(self, path: str | None = None) -> None:
        raw = (path if path is not None else os.environ.get("FAF_COOP_CTRL_PATH", "")).strip()
        self.path = Path(raw) if raw else None
        self._last_write_mono = 0.0

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def publish(
        self,
        *,
        live_active: bool,
        step_in_flight: bool = False,
        pending_audio_ms: float = 0.0,
        next_deadline_ms_from_now: float = 0.0,
        step_est_ms: float = 0.0,
        user_speaking: bool = False,
        assistant_speaking: bool = False,
        force: bool = False,
    ) -> None:
        if self.path is None:
            return
        now_m = time.monotonic()
        if not force and (now_m - self._last_write_mono) < 0.05:
            return
        self._last_write_mono = now_m
        now_unix_ms = int(time.time() * 1000)
        rem_ms = max(0.0, float(next_deadline_ms_from_now))
        payload = json.dumps({
            "version": 2,
            "live_active": bool(live_active),
            "step_in_flight": bool(step_in_flight),
            "pending_audio_ms": round(float(pending_audio_ms), 1),
            "next_deadline_unix_ms": now_unix_ms + int(rem_ms) if (live_active or pending_audio_ms > 0) else 0,
            "step_est_ms": round(float(step_est_ms), 1),
            "heartbeat_unix_ms": now_unix_ms,
            "user_speaking": bool(user_speaking),
            "assistant_speaking": bool(assistant_speaking),
        })
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass
