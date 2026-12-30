#!/usr/bin/env python3
"""
Decoupled Token2Wav companion voice sidecar for MiniCPM-o 5.5 running on Cheblan/faf.

Architecture split:
  - Cheblan/faf (`faf-server`, pure C++20/HIP): LLM + vision.faf + audio.faf + tts.faf
    -> emits text, tool calls, and 25 Hz discrete speech tokens over /v1/realtime.
  - This sidecar: caches reference voice prompts (pre-baked `.safetensors` or on-the-fly
    16 kHz WAV uploads) and synthesizes streaming 24 kHz PCM16 audio.

Backends:
  - `python-10step`: OpenBMB PyTorch Token2Wav causal vocoder (10-step DiT)
  - `cpp-5step`:     External pure-C++ `token2wav-gguf` runner (5-step DiT, zero ONNX at runtime)
  - `mock`:          Metadata/protocol smoke mode (no model weights required)

Fail-closed guard: refuses to load a prompt cache whose `n_timesteps` does not match the
configured vocoder backend (prevents silent garbled audio from 5-step vs 10-step mismatch).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field


class TokensToWavRequest(BaseModel):
    voice: str = Field(..., description="Voice slug from /voices")
    tokens: list[int] = Field(..., min_length=1, description="25 Hz discrete speech token IDs from faf tts.faf")
    sample_rate: int = Field(default=24000, description="Output PCM sample rate (24000 Hz)")


class VocoderBackend(ABC):
    name: str
    n_timesteps: int

    @abstractmethod
    def load_voice_cache(self, slug: str, cache_dir: Path, wav_path: Path | None) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def synthesize_pcm(self, slug: str, tokens: list[int]) -> tuple[np.ndarray, int]:
        raise NotImplementedError


class MockBackend(VocoderBackend):
    name = "mock"

    def __init__(self, n_timesteps: int = 10):
        self.n_timesteps = n_timesteps

    def load_voice_cache(self, slug: str, cache_dir: Path, wav_path: Path | None) -> dict[str, Any]:
        return {"slug": slug, "mode": "mock", "wav": str(wav_path) if wav_path else None}

    def synthesize_pcm(self, slug: str, tokens: list[int]) -> tuple[np.ndarray, int]:
        # 25 Hz speech tokens -> 960 samples per token @ 24 kHz silence
        return np.zeros(len(tokens) * 960, dtype=np.float32), 24000


class PythonToken2WavBackend(VocoderBackend):
    """OpenBMB 10-step causal DiT Token2Wav backend using pre-baked safetensors or raw WAV."""

    name = "python-10step"

    def __init__(self, model_dir: str, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.n_timesteps = 10
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            attn_implementation="sdpa",
            dtype=torch.bfloat16,
            init_vision=False,
            init_audio=False,
            init_tts=True,
        ).eval()
        if self.device == "cuda":
            self.model.to("cuda")
        proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        if hasattr(self.model, "prepare_processor"):
            self.model.prepare_processor(processor=proc)
        self.model.init_tts()
        self.t2w = self.model.tts.audio_tokenizer
        self.n_timesteps = int(getattr(self.t2w, "n_timesteps", 10))
        self._caches: dict[str, tuple[Any, Any]] = {}

    def _rehydrate(self, node: Any, tensors: dict[str, Any]):
        if isinstance(node, dict):
            if "__tensor__" in node:
                return tensors[node["__tensor__"]].to(self.device)
            if "__seq__" in node:
                items = [self._rehydrate(x, tensors) for x in node["items"]]
                return tuple(items) if node["__seq__"] == "tuple" else items
            return {k: self._rehydrate(v, tensors) for k, v in node.items()}
        return node

    def load_voice_cache(self, slug: str, cache_dir: Path, wav_path: Path | None) -> dict[str, Any]:
        from safetensors.torch import load_file

        js_path = cache_dir / f"{slug}.prompt_cache.json"
        st_path = cache_dir / f"{slug}.prompt_cache.safetensors"
        if js_path.exists() and st_path.exists():
            meta = json.loads(js_path.read_text())
            cache_steps = int(meta.get("n_timesteps", -1))
            if cache_steps != self.n_timesteps:
                raise ValueError(
                    f"Prompt cache step mismatch for '{slug}': cache={cache_steps}, backend={self.n_timesteps}"
                )
            tensors = load_file(str(st_path))
            flow_base = self._rehydrate(meta["structure"]["flow_cache_base"], tensors)
            hift_base = self._rehydrate(meta["structure"]["hift_cache_base"], tensors)
            self._caches[slug] = (flow_base, hift_base)
            return {"slug": slug, "source": "prebaked", "n_timesteps": cache_steps}
        if wav_path and wav_path.exists():
            self.t2w.cache = None
            flow_base, hift_base = self.t2w.set_stream_cache(str(wav_path))
            self._caches[slug] = (flow_base, hift_base)
            return {"slug": slug, "source": "wav", "n_timesteps": self.n_timesteps}
        raise FileNotFoundError(f"No pre-baked cache or WAV found for voice '{slug}'")

    def synthesize_pcm(self, slug: str, tokens: list[int]) -> tuple[np.ndarray, int]:
        if slug not in self._caches:
            raise KeyError(f"Voice '{slug}' not loaded")
        flow_base, hift_base = self._caches[slug]
        self.t2w.cache = {"flow_cache": flow_base, "hift_cache": hift_base}
        wav = self.t2w.decode(tokens) if hasattr(self.t2w, "decode") else None
        if wav is None:
            raise RuntimeError("Token2Wav backend did not return audio waveform")
        if hasattr(wav, "detach"):
            wav = wav.detach().float().cpu().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), 24000


def pcm_f32_to_wav_bytes(pcm: np.ndarray, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())
    return buf.getvalue()


def _make_cf_session_cookie(token: str, expires_at: int) -> str:
    import hashlib
    import hmac

    sig = hmac.new(token.encode("utf-8"), f"faf-live:{expires_at}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{expires_at}.{sig}"


def _verify_cf_session_cookie(cookie_val: str, token: str, now: float) -> bool:
    import hashlib
    import hmac

    if not cookie_val or "." not in cookie_val:
        return False
    exp_s, sig = cookie_val.split(".", 1)
    try:
        exp = int(exp_s)
    except ValueError:
        return False
    if exp > 0 and now > exp:
        return False
    expected = hmac.new(token.encode("utf-8"), f"faf-live:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


class _CloudflareInviteGateMiddleware:
    """Gates external Cloudflare Tunnel traffic behind a revocable invite token + HttpOnly cookie.

    Localhost and Tailscale traffic without Cloudflare headers pass through untouched.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        stype = scope.get("type")
        if stype not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        public_host = os.environ.get("FAF_LIVE_PUBLIC_HOST", "").strip().lower()
        req_host = headers.get("host", "").split(":", 1)[0].strip().lower()
        is_cf = bool(headers.get("cf-connecting-ip")) or (bool(public_host) and req_host == public_host)
        if not is_cf:
            await self.app(scope, receive, send)
            return

        import hmac
        import time
        from urllib.parse import parse_qs

        token = os.environ.get("FAF_LIVE_INVITE_TOKEN", "").strip()
        try:
            expires_at = int(os.environ.get("FAF_LIVE_INVITE_EXPIRES_AT", "0") or "0")
        except ValueError:
            expires_at = 0
        now = time.time()

        # Fail closed if token is missing or expired
        token_active = bool(token) and (expires_at == 0 or now < expires_at)

        # Parse cookies
        cookie_val = ""
        raw_cookie = headers.get("cookie", "")
        for part in raw_cookie.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "faf_live_session":
                cookie_val = v
                break

        path = scope.get("path", "/")
        qs = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        invite_param = (qs.get("invite") or [""])[0]

        if stype == "http":
            if token_active and invite_param and hmac.compare_digest(invite_param, token):
                signed = _make_cf_session_cookie(token, expires_at)
                max_age = max(60, int(expires_at - now)) if expires_at > 0 else 86400 * 3
                cookie_hdr = (
                    f"faf_live_session={signed}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age={max_age}"
                )
                await send({
                    "type": "http.response.start",
                    "status": 302,
                    "headers": [
                        (b"location", b"/"),
                        (b"set-cookie", cookie_hdr.encode("latin-1")),
                        (b"cache-control", b"no-store"),
                    ],
                })
                await send({"type": "http.response.body", "body": b""})
                return

            if not token_active or not _verify_cf_session_cookie(cookie_val, token, now):
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8"), (b"cache-control", b"no-store")],
                })
                await send({"type": "http.response.body", "body": b"Invite link required or expired.\n"})
                return

            # Guest safety rail: block file uploads from external Cloudflare visitors
            if path in ("/api/voices/upload", "/v1/voices/clone"):
                await send({
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({"type": "http.response.body", "body": b'{"detail":"Voice uploads disabled on guest preview"}'})
                return

            await self.app(scope, receive, send)
            return

        # WebSocket authentication
        if not token_active or not _verify_cf_session_cookie(cookie_val, token, now):
            await send({"type": "websocket.close", "code": 4401})
            return

        await self.app(scope, receive, send)


def create_app(
    voices_dir: Path,
    cache_dir: Path,
    backend: VocoderBackend,
) -> FastAPI:
    app = FastAPI(title="openbmb-omni-faf-live", version="0.2.0")
    app.add_middleware(_CloudflareInviteGateMiddleware)
    voices_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    custom_dir = cache_dir / "_custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, dict[str, Any]] = {}

    def scan_voices() -> list[dict[str, Any]]:
        out = []
        seen = set()
        for p in sorted(cache_dir.glob("*.prompt_cache.json")):
            slug = p.name.replace(".prompt_cache.json", "")
            meta = json.loads(p.read_text())
            seen.add(slug)
            out.append({
                "slug": slug,
                "prebaked": True,
                "n_timesteps": meta.get("n_timesteps"),
                "wav_present": (voices_dir / f"{slug}.wav").exists(),
                "loaded": slug in loaded,
            })
        for wp in sorted(voices_dir.glob("*.wav")):
            if wp.name.startswith("._") or wp.stem in seen:
                continue
            out.append({
                "slug": wp.stem,
                "prebaked": False,
                "n_timesteps": backend.n_timesteps,
                "wav_present": True,
                "loaded": wp.stem in loaded,
            })
        return out

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "backend": backend.name,
            "n_timesteps": backend.n_timesteps,
            "voices_available": len(scan_voices()),
            "voices_loaded": len(loaded),
        }

    @app.get("/voices")
    def list_voices():
        return {"backend": backend.name, "n_timesteps": backend.n_timesteps, "voices": scan_voices()}

    @app.post("/v1/voices/clone")
    async def clone_voice(slug: str = Query(..., pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$"), file: UploadFile = File(...)):
        raw = await file.read()
        try:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {e}") from e
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise HTTPException(status_code=400, detail=f"Reference audio must be 16000 Hz mono WAV (got {sr} Hz)")
        if len(audio) < 16000 * 2 or len(audio) > 16000 * 30:
            raise HTTPException(status_code=400, detail="Reference audio duration must be between 2 s and 30 s")
        dst = custom_dir / f"{slug}.wav"
        sf.write(str(dst), audio, 16000, subtype="PCM_16")
        try:
            info = backend.load_voice_cache(slug, cache_dir, dst)
        except ValueError as ve:
            raise HTTPException(status_code=409, detail=str(ve)) from ve
        loaded[slug] = info
        return {"ok": True, **info}

    @app.post("/v1/audio/tokens-to-wav")
    def tokens_to_wav(req: TokensToWavRequest):
        if req.voice not in loaded:
            wav_p = voices_dir / f"{req.voice}.wav"
            if not wav_p.exists():
                wav_p = custom_dir / f"{req.voice}.wav"
            try:
                loaded[req.voice] = backend.load_voice_cache(req.voice, cache_dir, wav_p if wav_p.exists() else None)
            except FileNotFoundError as fnf:
                raise HTTPException(status_code=404, detail=str(fnf)) from fnf
            except ValueError as ve:
                raise HTTPException(status_code=409, detail=str(ve)) from ve
        pcm, sr = backend.synthesize_pcm(req.voice, req.tokens)
        return Response(content=pcm_f32_to_wav_bytes(pcm, sr), media_type="audio/wav")

    @app.websocket("/v1/realtime/audio")
    async def realtime_audio(ws: WebSocket):
        await ws.accept()
        active_voice: str | None = None
        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type")
                if mtype == "voice.select":
                    slug = str(msg["voice"])
                    wav_p = voices_dir / f"{slug}.wav"
                    if not wav_p.exists():
                        wav_p = custom_dir / f"{slug}.wav"
                    loaded[slug] = backend.load_voice_cache(slug, cache_dir, wav_p if wav_p.exists() else None)
                    active_voice = slug
                    await ws.send_json({"type": "voice.ready", "voice": slug, "n_timesteps": backend.n_timesteps})
                elif mtype == "speech.tokens":
                    if not active_voice:
                        await ws.send_json({"type": "error", "message": "Select a voice first with voice.select"})
                        continue
                    toks = [int(t) for t in msg.get("tokens", [])]
                    if not toks:
                        continue
                    pcm, sr = backend.synthesize_pcm(active_voice, toks)
                    i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
                    await ws.send_bytes(i16.tobytes())
                elif mtype == "ping":
                    await ws.send_json({"type": "pong"})
                else:
                    await ws.send_json({"type": "error", "message": f"Unknown message type: {mtype}"})
        except WebSocketDisconnect:
            return

    # Mount faf live browser UI & duplex WS bridge (shares voices_dir & cache_dir)
    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.is_dir():
        from sidecar.live import mount_faf_live

        mount_faf_live(app, voices_dir, cache_dir, ui_dir, vocoder_backend_name=backend.name)

    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description="MiniCPM-o 5.5 Token2Wav sidecar for Cheblan/faf")
    ap.add_argument("--backend", choices=["mock", "python-10step"], default=os.environ.get("SIDECAR_BACKEND", "mock"))
    ap.add_argument("--model-dir", default=os.environ.get("MINICPMO_MODEL_DIR", ""))
    ap.add_argument("--voices-dir", default=os.environ.get("SIDECAR_VOICES_DIR", "voices/starter"))
    ap.add_argument("--cache-dir", default=os.environ.get("SIDECAR_CACHE_DIR", "voices/prebaked-t2w-10step"))
    ap.add_argument("--device", default=os.environ.get("SIDECAR_DEVICE", "cuda"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()

    if args.backend == "python-10step":
        if not args.model_dir:
            raise SystemExit("--model-dir is required for --backend python-10step")
        backend: VocoderBackend = PythonToken2WavBackend(args.model_dir, device=args.device)
    else:
        backend = MockBackend(n_timesteps=10)

    app = create_app(Path(args.voices_dir), Path(args.cache_dir), backend)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
