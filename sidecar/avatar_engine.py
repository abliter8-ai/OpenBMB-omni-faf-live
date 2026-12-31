"""
Optional real-time photorealistic talking-head engine for faf live (bob-f / bob-m).

Backed by SoulX-FlashHead-1_3B Model_Lite (Apache 2.0, 4-step Wan 1.3B + LTX-Video VAE + wav2vec2).
Disabled by default (FAF_AVATAR_ENGINE=off); when enabled (FAF_AVATAR_ENGINE=flashhead),
renders 512x512 JPEG frames straight from outgoing 24 kHz PCM chunks without touching faf-server.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np


def _install_single_gpu_stubs() -> None:
    """Stub optional multi-GPU / face-crop imports unused on pre-cropped single-GPU portraits."""
    if "xfuser" not in sys.modules:
        xf = types.ModuleType("xfuser")
        xf_core = types.ModuleType("xfuser.core")
        xf_dist = types.ModuleType("xfuser.core.distributed")
        xf_lca = types.ModuleType("xfuser.core.long_ctx_attention")

        xf_dist.get_sequence_parallel_rank = lambda: 0
        xf_dist.get_sequence_parallel_world_size = lambda: 1
        xf_dist.get_sp_group = lambda: None

        class _DummyLCA:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("xfuser multi-GPU sequence parallel is disabled")

        xf_lca.xFuserLongContextAttention = _DummyLCA
        xf.core = xf_core
        xf_core.distributed = xf_dist
        xf_core.long_ctx_attention = xf_lca
        sys.modules["xfuser"] = xf
        sys.modules["xfuser.core"] = xf_core
        sys.modules["xfuser.core.distributed"] = xf_dist
        sys.modules["xfuser.core.long_ctx_attention"] = xf_lca

    if "mediapipe" not in sys.modules:
        mp = types.ModuleType("mediapipe")
        mp.solutions = types.SimpleNamespace()
        sys.modules["mediapipe"] = mp


class FlashHeadAvatarEngine:
    """Single-GPU streaming portrait animator over SoulX-FlashHead Model_Lite."""

    def __init__(
        self,
        repo_dir: str,
        ckpt_dir: str,
        wav2vec_dir: str,
        avatars_dir: Path,
        device: str = "cuda",
        jpeg_quality: int = 84,
    ) -> None:
        self.name = "SoulX-FlashHead-Lite"
        self.repo_dir = Path(repo_dir)
        self.ckpt_dir = ckpt_dir
        self.wav2vec_dir = wav2vec_dir
        self.avatars_dir = Path(avatars_dir)
        self.device = device
        self.jpeg_quality = jpeg_quality
        self.ready = False
        self.active_avatar: str | None = None
        self.last_ms = 0.0
        self.last_fps = 0.0
        self._lock = threading.Lock()
        self._pipeline: Any = None
        self._infer_params: dict[str, Any] = {}
        self._audio_ring: np.ndarray = np.zeros(0, dtype=np.float32)

    def load(self) -> None:
        import torch
        import yaml

        _install_single_gpu_stubs()
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        import flash_head.src.pipeline.flash_head_pipeline as fhp
        import flash_head.src.modules.flash_head_model as fhm

        # AMD Strix Halo gfx1151 / non-CUDA portability
        is_rocm = bool(getattr(torch.version, "hip", None))
        use_fp8 = (not is_rocm) and os.environ.get("FAF_AVATAR_FP8", "0") == "1"
        fhp.USE_FP8_GEMM = use_fp8
        fhp.COMPILE_MODEL = os.environ.get("FAF_AVATAR_COMPILE", "0") == "1"
        fhp.COMPILE_VAE = os.environ.get("FAF_AVATAR_COMPILE", "0") == "1"
        fhp.USE_PARALLEL_VAE = False
        fhp.USE_FP16_VAE_ACCUM = (not is_rocm)
        fhm.USE_FUSED_RMSNORM_ROPE = False

        # Force MATH SDPA ONLY on wav2vec2 (avoids hipErrorInvalidImage on ROCm gfx1151),
        # leaving Wan DiT + LTX VAE on fastest available ROCm SDPA kernels.
        force_math_all = is_rocm and os.environ.get("FAF_AVATAR_MATH_SDPA", "0") == "1"
        if force_math_all:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        params_path = self.repo_dir / "flash_head" / "configs" / "infer_params.yaml"
        with params_path.open("r", encoding="utf-8") as f:
            self._infer_params = yaml.safe_load(f)

        t0 = time.perf_counter()
        self._pipeline = fhp.FlashHeadPipeline(
            checkpoint_dir=self.ckpt_dir,
            model_type="lite",
            wav2vec_dir=self.wav2vec_dir,
            device=torch.device(self.device),
            use_usp=False,
        )
        # transformers 5.x Wav2Vec2Encoder may omit hidden_states unless captured directly.
        enc = self._pipeline.audio_encoder
        enc.config.output_hidden_states = True
        orig_enc_fwd = enc.encoder.forward

        def _capture_hidden_states(*args: Any, **kwargs: Any) -> Any:
            from transformers.modeling_outputs import BaseModelOutput
            captured: list[Any] = []
            hs0 = args[0] if args else kwargs.get("hidden_states")
            captured.append(hs0)
            hooks = [
                lyr.register_forward_hook(
                    lambda _m, _i, o: captured.append(o[0] if isinstance(o, tuple) else o)
                )
                for lyr in enc.encoder.layers
            ]
            try:
                if is_rocm:
                    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                        out = orig_enc_fwd(*args, **kwargs)
                else:
                    out = orig_enc_fwd(*args, **kwargs)
            finally:
                for h in hooks:
                    h.remove()
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return BaseModelOutput(last_hidden_state=last, hidden_states=tuple(captured))

        enc.encoder.forward = _capture_hidden_states
        ml = int(self._infer_params["motion_frames_latent_num"])
        self._infer_params["motion_frames_num"] = (ml - 1) * self._pipeline.config.vae_stride[0] + 1
        default_steps = "3" if is_rocm else "4"
        self._infer_params["sample_steps"] = int(os.environ.get("FAF_AVATAR_STEPS", default_steps))
        self._infer_params["color_correction_strength"] = float(
            os.environ.get("FAF_AVATAR_COLOR_CORR", "0.0" if is_rocm else "1.0")
        )
        self.ready = True
        print(
            f"[avatar] loaded {self.name} (rocm={is_rocm}, steps={self._infer_params['sample_steps']}) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def _avatar_image_path(self, avatar_id: str) -> Path:
        if avatar_id == "bob-f":
            return self.avatars_dir / "bob-f.jpg"
        if avatar_id == "bob-m":
            return self.avatars_dir / "bob-m.jpg"
        raise ValueError(f"Unsupported photorealistic avatar_id: {avatar_id}")

    def prepare_avatar(self, avatar_id: str) -> None:
        if not self.ready:
            return
        with self._lock:
            if self.active_avatar == avatar_id:
                return
            img_path = self._avatar_image_path(avatar_id)
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing avatar image: {img_path}")
            self._pipeline.prepare_params(
                cond_image_path_or_dir=str(img_path),
                target_size=(int(self._infer_params["height"]), int(self._infer_params["width"])),
                frame_num=int(self._infer_params["frame_num"]),
                motion_frames_num=int(self._infer_params["motion_frames_num"]),
                sampling_steps=int(self._infer_params["sample_steps"]),
                seed=42,
                shift=int(self._infer_params["sample_shift"]),
                color_correction_strength=float(self._infer_params["color_correction_strength"]),
                use_face_crop=False,
            )
            self.active_avatar = avatar_id
            sr = int(self._infer_params["sample_rate"])
            dur = int(self._infer_params["cached_audio_duration"])
            self._audio_ring = np.zeros(sr * dur, dtype=np.float32)

    def render_chunk_24k(self, avatar_id: str, pcm24_bytes: bytes) -> list[bytes]:
        import cv2
        import soxr
        import torch

        if not self.ready:
            return []
        self.prepare_avatar(avatar_id)

        i16 = np.frombuffer(pcm24_bytes, dtype=np.int16)
        if i16.size == 0:
            return []
        f32_24k = i16.astype(np.float32) / 32768.0
        sr = int(self._infer_params["sample_rate"])
        f32_16k = soxr.resample(f32_24k, 24000, sr).astype(np.float32)
        fps = int(self._infer_params["tgt_fps"])
        frame_num = int(self._infer_params["frame_num"])
        motion_num = int(self._infer_params["motion_frames_num"])

        t0 = time.perf_counter()
        with self._lock:
            n = f32_16k.shape[0]
            if n >= self._audio_ring.shape[0]:
                self._audio_ring[:] = f32_16k[-self._audio_ring.shape[0]:]
            else:
                self._audio_ring = np.roll(self._audio_ring, -n)
                self._audio_ring[-n:] = f32_16k

            # Match SoulX-FlashHead's centered 5-frame audio window indexing
            audio_emb = self._pipeline.preprocess_audio(self._audio_ring, sr=sr, fps=fps)
            end_idx = audio_emb.shape[0]
            start_idx = max(0, end_idx - frame_num)
            indices = (torch.arange(5) - 2).unsqueeze(0) + torch.arange(start_idx, end_idx).unsqueeze(1)
            indices = torch.clamp(indices, 0, audio_emb.shape[0] - 1)
            win = audio_emb[indices].unsqueeze(0).to(self._pipeline.device)

            with torch.inference_mode():
                video = self._pipeline.generate(win)

            # Convert [T, H, W, C] or [C, T, H, W] uint8/float to JPEG bytes (skip overlap motion frames)
            if isinstance(video, torch.Tensor):
                arr = video.detach().cpu()
                if arr.ndim == 4 and arr.shape[0] == 3:
                    arr = arr.permute(1, 2, 3, 0)
                arr = arr.float().numpy()
                if arr.max() <= 1.5:
                    arr = np.clip((arr + 1.0) * 127.5 if arr.min() < -0.1 else arr * 255.0, 0, 255)
                arr = arr.astype(np.uint8)
            else:
                arr = np.asarray(video, dtype=np.uint8)

            out_frames: list[bytes] = []
            slice_arr = arr[motion_num:] if arr.shape[0] > motion_num else arr
            for fr in slice_arr:
                bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    out_frames.append(enc.tobytes())

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = dt_ms
        self.last_fps = (len(out_frames) / (dt_ms / 1000.0)) if dt_ms > 0 else 0.0
        return out_frames
