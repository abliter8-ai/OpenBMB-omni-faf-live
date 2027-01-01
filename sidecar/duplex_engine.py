"""
Real-time MiniCPM-o 5.5 Full-Duplex Engine backed by `faf_omni_bridge` + real Token2Wav.

Architecture (zero BF16 LLM loaded in Python):
  - `faf_omni_bridge` (C++20/HIP on AMD Strix Halo / ROCm) runs the 40-layer quantized
    Qwen3.5-MoE `.faf` pack (23.5 GiB, 0 spills, 45 tok/s) via binary BF16 embedding RPC.
  - This module loads ONLY the lightweight modality towers (~5.2 GB total on ROCm GPU):
      * SigLIP + Perceiver Resampler (`vpm`, `resampler`) — ~31 ms/frame
      * Streaming Whisper + Audio Projection (`apm`, `audio_projection_layer`) — ~12 ms/sec
      * TTS + Token2Wav (CosyVoice2 10-step flow matching) — real 24 kHz cloned voice PCM
      * `embed_tokens` + `lm_head` + `FafLlmRunner` plugged directly into `MiniCPMODuplex`
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class FafLlmRunner:
    """Implements MiniCPM-o 5.5's `_llm_runner` protocol against `faf_omni_bridge`."""

    def __init__(self, url: str) -> None:
        import requests

        self.url = url.rstrip("/")
        self.sess = requests.Session()
        self.pos = 0
        self.cache = None
        self.last_ms = 0.0
        flag = os.environ.get("FAF_UNCENSOR", "off").strip().lower()
        self.uncensor = flag in {"1", "on", "true", "yes"}

    def reset(self) -> None:
        r = self.sess.post(f"{self.url}/v1/omni/reset", timeout=30)
        r.raise_for_status()
        self.pos = 0

    def health(self) -> dict[str, Any]:
        r = self.sess.get(f"{self.url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def encode_vision(self, pv: Any, grid_h: int, grid_w: int, device: Any) -> Any:
        import torch

        raw = (
            pv.to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        r = self.sess.post(
            f"{self.url}/v1/omni/encode_vision?h={grid_h}&w={grid_w}",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        rows = int(r.headers["X-Out-Rows"])
        dim = int(r.headers["X-Out-Dim"])
        arr = np.frombuffer(r.content, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).view(rows, dim).to(device)

    def encode_audio(
        self,
        mel: Any,
        *,
        prefix_trim: int = 0,
        suffix_trim: int = 0,
        reset: bool = False,
        device: Any = "cuda",
    ) -> Any:
        import torch

        raw = (
            mel.to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        t_mel = int(mel.shape[-1])
        rst = 1 if reset else 0
        r = self.sess.post(
            f"{self.url}/v1/omni/encode_audio?t_mel={t_mel}&prefix_trim={prefix_trim}&suffix_trim={suffix_trim}&reset={rst}",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        rows = int(r.headers["X-Out-Rows"])
        dim = int(r.headers["X-Out-Dim"])
        arr = np.frombuffer(r.content, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).view(rows, dim).to(device)

    def token2wav_setup(self, prompt_token: Any, prompt_feat: Any, spk_emb: Any) -> dict[str, Any]:
        import struct

        pt = np.asarray(prompt_token.detach().cpu() if hasattr(prompt_token, "detach") else prompt_token, dtype=np.int32).reshape(-1)
        pf = np.asarray(prompt_feat.detach().cpu() if hasattr(prompt_feat, "detach") else prompt_feat, dtype=np.float32).reshape(-1, 80)
        spk = np.asarray(spk_emb.detach().cpu() if hasattr(spk_emb, "detach") else spk_emb, dtype=np.float32).reshape(192)
        payload = struct.pack("<ii", int(pt.shape[0]), int(pf.shape[0])) + pt.tobytes() + pf.tobytes() + spk.tobytes()
        r = self.sess.post(
            f"{self.url}/v1/omni/token2wav_setup",
            data=payload,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()

    def token2wav_chunk(self, tokens: list[int], last_chunk: bool = False) -> bytes:
        arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
        r = self.sess.post(
            f"{self.url}/v1/omni/token2wav_chunk?last_chunk={1 if last_chunk else 0}",
            data=arr.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        return r.content

    def tts_hidden(self, embeds: Any, reset: bool = False) -> tuple[Any, int]:
        import torch

        t_new = int(embeds.shape[1])
        raw = (
            embeds.squeeze(0)
            .to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        r = self.sess.post(
            f"{self.url}/v1/omni/tts_hidden?reset={1 if reset else 0}",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        pos = int(r.headers.get("X-Tts-Pos", t_new))
        arr = np.frombuffer(r.content, dtype=np.uint16).copy()
        hs = torch.from_numpy(arr).view(torch.bfloat16).view(1, t_new, -1).to(embeds.device)
        return hs, pos

    def tts_generate_chunk(
        self,
        embeds: Any,
        *,
        reset: bool = False,
        max_new: int = 26,
        min_new: int = 0,
        eos_id: int = 6561,
        temp: float = 0.8,
        rep_pen: float = 1.05,
        force_no_stop: bool = False,
    ) -> tuple[Any, int]:
        import torch

        raw = (
            embeds.squeeze(0)
            .to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        q = (
            f"reset={1 if reset else 0}&max_new={int(max_new)}&min_new={int(min_new)}"
            f"&eos={int(eos_id)}&temp={float(temp):.4f}&rep_pen={float(rep_pen):.4f}"
            f"&force_no_stop={1 if force_no_stop else 0}"
        )
        r = self.sess.post(
            f"{self.url}/v1/omni/tts_generate_chunk?{q}",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        pos = int(r.headers.get("X-Tts-Pos", 0))
        arr = np.frombuffer(r.content, dtype=np.int32).copy()
        toks = torch.from_numpy(arr).to(device=embeds.device, dtype=torch.long).view(1, -1, 1)
        return toks, pos

    def get_seq_length(self) -> int:
        return self.pos

    def _run(self, embeds: Any) -> Any:
        import torch

        raw = (
            embeds.squeeze(0)
            .to(dtype=torch.bfloat16, device="cpu")
            .contiguous()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        t0 = time.perf_counter()
        r = self.sess.post(
            f"{self.url}/v1/omni/hidden?last_only=1&uncensor={1 if self.uncensor else 0}",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60,
        )
        r.raise_for_status()
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.pos = int(r.headers.get("X-Faf-Pos", self.pos + embeds.shape[1]))
        arr = np.frombuffer(r.content, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).view(1, 1, -1).to(embeds.device)

    def prefill(self, embeds: Any, position_ids: Any = None) -> Any:
        return self._run(embeds)

    def decode(self, embeds: Any, position_ids: Any = None) -> Any:
        return self._run(embeds)


class FafNativeToken2Wav:
    """Drop-in Token2wav adapter backed by faf_omni_bridge native HIP Flow + HiFT."""

    class _FlowMeta:
        pre_lookahead_len: int = 3

    def __init__(self, runner: FafLlmRunner, prebaked_dir: Path) -> None:
        self._runner = runner
        self._prebaked_dir = prebaked_dir
        self._profiles: dict[str, dict[str, Any]] = {}
        self._default_voice = "british-male"
        self.flow = self._FlowMeta()
        self.cache: Any = None
        self.prefix_wave_notch: Any = None
        self.prefix_mel_floor_frames: int = 0
        self._stream_cache: Any = None
        self.hift_cache_dict: dict[str, Any] = {}
        self._turn_dirty: bool = False
        self._needs_reset: bool = False

    @property
    def stream_cache(self) -> Any:
        return self._stream_cache

    @stream_cache.setter
    def stream_cache(self, val: Any) -> None:
        self._stream_cache = val
        if self._turn_dirty and val is not None:
            self._needs_reset = True

    def _load_profile(self, prompt_wav: str) -> dict[str, Any]:
        from safetensors.torch import load_file

        stem = Path(prompt_wav).stem.replace("_6s", "")
        if stem in self._profiles:
            return self._profiles[stem]
        cand = self._prebaked_dir / f"{stem}.safetensors"
        if not cand.exists():
            cand = self._prebaked_dir / f"{self._default_voice}.safetensors"
        if not cand.exists():
            pts = sorted(self._prebaked_dir.glob("*.safetensors"))
            if not pts:
                raise FileNotFoundError(f"No pre-baked voice profiles in {self._prebaked_dir}")
            cand = pts[0]
        prof = load_file(str(cand))
        self._profiles[stem] = prof
        return prof

    def set_stream_cache(self, prompt_wav: str) -> tuple[Any, dict[str, Any]]:
        prof = self._load_profile(str(prompt_wav))
        self._runner.token2wav_setup(
            prof["prompt_token"], prof["prompt_feat"], prof["embedding"]
        )
        # torch_clone_recursive() only accepts dicts/lists/tuples/tensors/None
        self._stream_cache = {}
        self.hift_cache_dict = {}
        self._turn_dirty = False
        self._needs_reset = False
        return self._stream_cache, self.hift_cache_dict

    def stream(self, tokens: Any, prompt_wav: str, last_chunk: bool = False) -> bytes:
        tok_list = [int(t) for t in tokens]
        if not tok_list:
            return b""
        if self._stream_cache is None or self._needs_reset:
            self.set_stream_cache(prompt_wav)
        self._turn_dirty = True
        return self._runner.token2wav_chunk(tok_list, last_chunk=bool(last_chunk))


class MiniCPMODuplexEngine:
    """Thread-safe live omni-modal duplex engine (SigLIP + Whisper + faf + Token2Wav)."""

    def __init__(
        self,
        model_dir: str,
        faf_omni_url: str = "http://127.0.0.1:8736",
        max_ref_seconds: float = 6.0,
        n_timesteps: int | None = None,
        enable_float16: bool | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.faf_omni_url = faf_omni_url.rstrip("/")
        self.max_ref_seconds = max_ref_seconds
        self.n_timesteps = int(os.environ.get("FAF_T2W_STEPS", "10")) if n_timesteps is None else n_timesteps
        self.enable_float16 = (os.environ.get("FAF_T2W_FP16", "0") == "1") if enable_float16 is None else enable_float16

        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: str | None = None
        self._gpu_gb: float = 0.0

        self._model: Any = None
        self._duplex: Any = None
        self._runner: FafLlmRunner | None = None
        self._vision_native: bool = False
        self._audio_native: bool = False
        self._active_ref_wav: str | None = None
        self._trimmed_cache: dict[str, str] = {}
        self._trim_dir = Path(tempfile.mkdtemp(prefix="faf_live_refs_"))
        self._session_ready = False

    @property
    def ready(self) -> bool:
        return self._loaded and self._duplex is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def gpu_gb(self) -> float:
        return self._gpu_gb

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            try:
                import torch
                from safetensors import safe_open
                from transformers import AutoConfig, AutoProcessor, AutoTokenizer
                from transformers.dynamic_module_utils import get_class_from_dynamic_module

                MiniCPMO = get_class_from_dynamic_module("modeling_minicpmo.MiniCPMO", self.model_dir)
                MiniCPMODuplex = get_class_from_dynamic_module("cap_duplex.MiniCPMODuplex", self.model_dir)

                runner = FafLlmRunner(self.faf_omni_url)
                bridge_health = {}
                try:
                    bridge_health = runner.health()
                except Exception:
                    bridge_health = {}
                self._vision_native = bool(bridge_health.get("vision_native", False))
                self._audio_native = bool(bridge_health.get("audio_native", False))
                self._tts_native = bool(bridge_health.get("tts_native", False))
                self._token2wav_native = bool(bridge_health.get("token2wav_native", False))

                # Only disable Flash/MemEfficient SDPA when Python runs Whisper (avoids AOTriton errors on gfx1151)
                if not self._audio_native:
                    torch.backends.cuda.enable_flash_sdp(False)
                    torch.backends.cuda.enable_mem_efficient_sdp(False)
                    torch.backends.cuda.enable_math_sdp(True)

                config = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=True)
                config.init_tts = True
                saved_layers = config.num_hidden_layers
                saved_init_vision = getattr(config, "init_vision", True)
                saved_init_audio = getattr(config, "init_audio", True)
                saved_tts_layers = getattr(config.tts_config, "num_hidden_layers", 20) if hasattr(config, "tts_config") else 20
                config.num_hidden_layers = 0
                config.layer_types = []
                if self._vision_native:
                    config.init_vision = False
                if self._audio_native:
                    config.init_audio = False
                if self._tts_native and hasattr(config, "tts_config"):
                    config.tts_config.num_hidden_layers = 0

                # Instantiate directly (NOT meta+to_empty) so non-persistent RoPE inv_freq
                # buffers inside model.tts are properly initialized! (num_hidden_layers=0 keeps LLM unallocated.)
                model = MiniCPMO(config)

                idx = json.load(open(f"{self.model_dir}/model.safetensors.index.json"))
                targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}
                by_shard: dict[str, list[str]] = {}
                for k, shard in idx["weight_map"].items():
                    if k in targets:
                        by_shard.setdefault(shard, []).append(k)

                with torch.no_grad():
                    for shard, keys in sorted(by_shard.items()):
                        with safe_open(f"{self.model_dir}/{shard}", framework="pt", device="cpu") as f:
                            for k in keys:
                                t = f.get_tensor(k)
                                targets[k].copy_(t.to(dtype=targets[k].dtype))

                model.to(device="cuda", dtype=torch.bfloat16)
                model.eval()
                model.config.num_hidden_layers = saved_layers
                model.config.init_vision = saved_init_vision
                model.config.init_audio = saved_init_audio
                if hasattr(model.config, "tts_config"):
                    model.config.tts_config.num_hidden_layers = saved_tts_layers
                model.llm._llm_runner = runner
                model.audio_past_key_values = None

                if self._tts_native and hasattr(model, "tts") and hasattr(model.tts, "model"):
                    from transformers.modeling_outputs import BaseModelOutputWithPast

                    class _FafTtsCacheProxy:
                        def __init__(self, pos: int = 0) -> None:
                            self.pos = pos
                        def get_seq_length(self, layer_idx: int = 0) -> int:
                            return self.pos

                    class _FafTtsLlamaProxy(torch.nn.Module):
                        def __init__(self, orig_cfg: Any) -> None:
                            super().__init__()
                            self.config = orig_cfg
                        def forward(self, inputs_embeds=None, cache=None, past_key_values=None, **kwargs):
                            c = cache if cache is not None else past_key_values
                            do_reset = (c is None) or (hasattr(c, "get_seq_length") and c.get_seq_length() == 0)
                            hs, pos = runner.tts_hidden(inputs_embeds, reset=do_reset)
                            return BaseModelOutputWithPast(
                                last_hidden_state=hs,
                                past_key_values=_FafTtsCacheProxy(pos),
                            )

                    orig_tts_cfg = model.tts.model.config
                    orig_tts_cfg.num_hidden_layers = saved_tts_layers
                    model.tts.model = _FafTtsLlamaProxy(orig_tts_cfg)

                    class _FafTtsRunner:
                        def generate_chunk(
                            self,
                            tts_module: Any,
                            *,
                            inputs_embeds: Any,
                            temperature: Any,
                            repetition_penalty: float = 1.05,
                            eos_token: Any = 6561,
                            force_no_stop: bool = False,
                            max_new_token: int = 26,
                            min_new_tokens: int = 0,
                            past_key_values: Any = None,
                            logits_processors: Any = None,
                            text_start_pos: Any = None,
                        ) -> tuple[Any, Any]:
                            do_reset = (
                                past_key_values is None
                                or (hasattr(past_key_values, "get_seq_length") and past_key_values.get_seq_length() == 0)
                            )
                            t_val = float(temperature.reshape(-1)[0].item()) if hasattr(temperature, "item") else float(temperature)
                            eos_val = int(eos_token.reshape(-1)[0].item()) if hasattr(eos_token, "item") else int(eos_token)
                            toks, pos = runner.tts_generate_chunk(
                                inputs_embeds,
                                reset=do_reset,
                                max_new=int(max_new_token),
                                min_new=int(min_new_tokens),
                                eos_id=eos_val,
                                temp=t_val,
                                rep_pen=float(repetition_penalty),
                                force_no_stop=bool(force_no_stop),
                            )
                            return toks, _FafTtsCacheProxy(pos)

                    model.tts._tts_runner = _FafTtsRunner()

                if self._vision_native:
                    def native_get_vision_embedding(data):
                        if "vision_hidden_states" in data:
                            return data["vision_hidden_states"]
                        device = model.llm.model.embed_tokens.weight.device
                        tgt_sizes_list = data["tgt_sizes"]
                        pixel_values_list = data["pixel_values"]
                        vision_hidden_states = []
                        for pvs, ts in zip(pixel_values_list, tgt_sizes_list):
                            if not pvs:
                                vision_hidden_states.append([])
                                continue
                            ts_cpu = ts.cpu() if hasattr(ts, "cpu") else torch.tensor(ts)
                            if ts_cpu.ndim == 1:
                                ts_cpu = ts_cpu.unsqueeze(0)
                            outs = []
                            for pv, hw in zip(pvs, ts_cpu):
                                gh, gw = int(hw[0].item()), int(hw[1].item())
                                outs.append(runner.encode_vision(pv, gh, gw, device))
                            vision_hidden_states.append(outs)
                        return vision_hidden_states

                    model.get_vision_embedding = native_get_vision_embedding

                if self._audio_native:
                    def native_get_audio_embedding_streaming(
                        data,
                        use_extra_context=False,
                        prefix_extra_frames=1,
                        suffix_extra_frames=1,
                        cnn_min_length=None,
                    ):
                        wavforms = data.get("audio_features", [])
                        if len(wavforms) == 0:
                            return [[]]
                        device = model.llm.model.embed_tokens.weight.device
                        mel = wavforms[0]
                        prefix_trim = (prefix_extra_frames + 1) // 2 if (use_extra_context and prefix_extra_frames > 0) else 0
                        suffix_trim = (suffix_extra_frames + 1) // 2 if (use_extra_context and suffix_extra_frames > 0) else 0
                        do_reset = model.audio_past_key_values is None
                        emb = runner.encode_audio(
                            mel,
                            prefix_trim=prefix_trim,
                            suffix_trim=suffix_trim,
                            reset=do_reset,
                            device=device,
                        )
                        model.audio_past_key_values = True
                        return [[emb]]

                    model.get_audio_embedding_streaming = native_get_audio_embedding_streaming

                    def native_get_audio_embedding(data, chunk_length=-1, dummy=True):
                        wavforms = data.get("audio_features", [])
                        if len(wavforms) == 0:
                            return [[]]
                        device = model.llm.model.embed_tokens.weight.device
                        lens_raw = data.get("audio_feature_lens", [])
                        out_batch = []
                        for bi, mel in enumerate(wavforms):
                            t_valid = int(lens_raw[bi][0]) if (bi < len(lens_raw) and len(lens_raw[bi]) > 0) else int(mel.shape[-1])
                            mel_slice = mel[:, :t_valid]
                            emb = runner.encode_audio(mel_slice, prefix_trim=0, suffix_trim=0, reset=True, device=device)
                            out_batch.append([emb])
                        model.audio_past_key_values = None
                        return out_batch

                    model.get_audio_embedding = native_get_audio_embedding

                tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
                processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)

                prebaked_dir = Path(__file__).resolve().parent.parent / "voices" / "prebaked"
                if self._token2wav_native and prebaked_dir.is_dir() and any(prebaked_dir.glob("*.safetensors")):
                    model.tts.audio_tokenizer = FafNativeToken2Wav(runner, prebaked_dir)
                    # Prevent MiniCPMODuplex.from_existing_model() from overwriting with PyTorch Token2wav
                    model.init_tts = lambda *a, **kw: None
                else:
                    self._token2wav_native = False
                    t2w_dir = str(Path(self.model_dir) / "assets" / "token2wav_causal_vocoder")
                    if not Path(t2w_dir).is_dir():
                        t2w_dir = self.model_dir
                    model.init_tts(
                        model_dir=t2w_dir,
                        enable_float16=self.enable_float16,
                        n_timesteps=self.n_timesteps,
                    )
                duplex = MiniCPMODuplex.from_existing_model(model, processor=processor, tokenizer=tokenizer)
                # Flush first audio chunk as soon as >=3 real speech tokens arrive (3 prefix + 3 speech = 6 > 3 lookahead)
                duplex.t2w_first_flush_min = 6
                if self._token2wav_native and hasattr(model.tts, "audio_tokenizer"):
                    try:
                        # Pre-warm default voice GPU Flow snapshot so the very first call starts in ~1ms
                        model.tts.audio_tokenizer.set_stream_cache("british-male.wav")
                    except Exception:
                        pass

                # Coalesce consecutive return_logits=False feed() calls (<unit>, <image>, vision,
                # </image>, <|audio_start|>, audio) into ONE single batched faf_omni_bridge pass
                # even when canvas_enabled is True (-180ms/sec on camera calls!).
                orig_feed = duplex.decoder.feed
                pending_embeds: list[Any] = []
                pending_pos: list[Any] = []

                def coalesced_feed(embeds, return_logits=False, canvas_position_ids=None):
                    if not return_logits:
                        pending_embeds.append(embeds)
                        if canvas_position_ids is not None:
                            pending_pos.append(canvas_position_ids)
                        return None
                    if pending_embeds:
                        pending_embeds.append(embeds)
                        merged = torch.cat(pending_embeds, dim=0)
                        pending_embeds.clear()
                        merged_pos = None
                        if pending_pos or canvas_position_ids is not None:
                            if canvas_position_ids is not None:
                                pending_pos.append(canvas_position_ids)
                            try:
                                merged_pos = torch.cat(pending_pos, dim=-1) if pending_pos else None
                            except Exception:
                                merged_pos = canvas_position_ids
                            pending_pos.clear()
                        return orig_feed(merged, return_logits=return_logits, canvas_position_ids=merged_pos)
                    return orig_feed(embeds, return_logits=return_logits, canvas_position_ids=canvas_position_ids)

                duplex.decoder.feed = coalesced_feed
                orig_reset = duplex.decoder.reset

                def coalesced_reset():
                    pending_embeds.clear()
                    pending_pos.clear()
                    model.audio_past_key_values = None
                    return orig_reset()

                duplex.decoder.reset = coalesced_reset

                self._model = model
                self._runner = runner
                self._duplex = duplex
                self._warmup_token2wav()
                self._gpu_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
                self._loaded = True
                self._load_error = None
                print(
                    f"[duplex] ready: vision_native={self._vision_native} audio_native={self._audio_native} "
                    f"tts_native={self._tts_native} token2wav_native={self._token2wav_native} "
                    f"t2w_cls={type(model.tts.audio_tokenizer).__name__} gpu={self._gpu_gb}GB",
                    flush=True,
                )
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise

    def _warmup_token2wav(self) -> None:
        """Warm MIOpen conv1d kernels for PyTorch Token2Wav (no-op when native HIP Token2Wav is active)."""
        if getattr(self, "_token2wav_native", False):
            return
        try:
            import soundfile as sf

            t2w = getattr(getattr(self._model, "tts", None), "audio_tokenizer", None)
            if t2w is None:
                return
            warm_wav = str(self._trim_dir / "_warmup_ref_2s.wav")
            if not Path(warm_wav).exists():
                t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
                sf.write(warm_wav, (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), 16000)
            t2w.set_stream_cache(warm_wav)
            dummy_toks = [100 + (i * 17) % 4000 for i in range(25)]
            t2w.stream(dummy_toks, warm_wav, last_chunk=False)
            t2w.stream(dummy_toks, warm_wav, last_chunk=False)
            # Warm common variable tail lengths so final sentence words never stall MIOpen
            for tail_len in (12, 18, 23, 25):
                t2w.set_stream_cache(warm_wav)
                t2w.stream(dummy_toks[:tail_len], warm_wav, last_chunk=True)
        except Exception as exc:
            print(f"[faf live] Token2Wav warmup skipped: {exc}", flush=True)

    def _trim_voice_ref(self, wav_path: Path) -> str:
        key = str(wav_path.resolve())
        if key in self._trimmed_cache and Path(self._trimmed_cache[key]).exists():
            return self._trimmed_cache[key]

        import soundfile as sf

        audio, sr = sf.read(key, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        max_n = int(self.max_ref_seconds * sr)
        if len(audio) > max_n:
            audio = audio[:max_n]
        out_path = self._trim_dir / f"{wav_path.stem}_{int(self.max_ref_seconds)}s.wav"
        sf.write(str(out_path), audio, sr)
        self._trimmed_cache[key] = str(out_path)
        return str(out_path)

    def _load_ref_pcm16k(self, wav_path: str) -> np.ndarray:
        import soundfile as sf

        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return np.asarray(audio, dtype=np.float32)

    def start_session(self, voice_wav_path: Path | None, system_prompt: str) -> None:
        with self._lock:
            if not self._loaded:
                raise RuntimeError("Duplex engine not loaded")
            ref_path = self._trim_voice_ref(voice_wav_path) if (voice_wav_path and voice_wav_path.exists()) else None
            # Only inject the voice reference clip into the LLM prompt when explicitly opted in;
            # passing prompt_wav_path alone keeps Token2Wav voice cloning active without making
            # MiniCPM-o recite the reference clip's opening words or switch into its language.
            prime_ref = os.environ.get("FAF_PRIME_LLM_REF_AUDIO", "0") == "1"
            ref_audio_np = self._load_ref_pcm16k(ref_path) if (ref_path and prime_ref) else None
            self._active_ref_wav = ref_path
            self._duplex.clear_session_stop()
            self._duplex.clear_break_event()
            self._duplex.prepare(
                prefix_system_prompt=system_prompt,
                ref_audio=ref_audio_np,
                prompt_wav_path=ref_path,
            )
            self._session_ready = True

    def select_voice(self, voice_wav_path: Path) -> None:
        with self._lock:
            if not self._loaded or not voice_wav_path.exists():
                return
            self._active_ref_wav = self._trim_voice_ref(voice_wav_path)
            try:
                self._duplex._init_token2wav_cache(self._active_ref_wav)
            except Exception as exc:
                print(f"[faf live] voice cache switch warning: {exc}", flush=True)

    def barge_in(self) -> None:
        if self._duplex is not None:
            self._duplex.set_break_event()

    def stop_session(self) -> None:
        with self._lock:
            self._session_ready = False
            if self._duplex is not None:
                self._duplex.set_session_stop()
            if self._runner is not None:
                try:
                    self._runner.reset()
                except Exception:
                    pass

    def step_1s(
        self,
        audio_f32_16k: np.ndarray,
        jpeg_bytes: bytes | None = None,
        text_override: str | None = None,
        max_new_speak_tokens: int = 20,
    ) -> dict[str, Any]:
        """Run one 1-second duplex cycle (vision + audio -> faf -> text + real 24kHz Token2Wav PCM)."""
        from PIL import Image

        with self._lock:
            if not self._loaded or not self._session_ready:
                raise RuntimeError("Duplex session not started")
            self._duplex.clear_break_event()

            frame_list = None
            if jpeg_bytes:
                img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                frame_list = [img]

            t0 = time.perf_counter()
            pre = self._duplex.streaming_prefill(
                audio_waveform=audio_f32_16k,
                frame_list=frame_list,
                text_list=[text_override] if text_override else None,
                max_slice_nums=1,
                batch_vision_feed=True,
            )
            gen = self._duplex.streaming_generate(
                prompt_wav_path=self._active_ref_wav,
                max_new_speak_tokens_per_chunk=max_new_speak_tokens,
                decode_mode="greedy",
                temperature=0.0,
            )
            tot_ms = (time.perf_counter() - t0) * 1000.0

            is_listen = bool(gen.get("is_listen", True))
            raw_text = gen.get("text") or ""
            text = raw_text.strip()
            pcm24_bytes: bytes | None = None
            aw = gen.get("audio_waveform")
            if not is_listen and aw is not None and len(aw) > 0:
                arr = np.clip(np.asarray(aw, dtype=np.float32), -1.0, 1.0)
                pcm24_bytes = (arr * 32767.0).astype(np.int16).tobytes()

            return {
                "is_listen": is_listen,
                "text": text,
                "raw_text": raw_text,
                "pcm24_bytes": pcm24_bytes,
                "end_of_turn": bool(gen.get("end_of_turn", False)),
                "p_speak": gen.get("p_speak"),
                "ls_decision": gen.get("ls_decision"),
                "pos": self._runner.pos if self._runner else 0,
                "timings": {
                    "vis_proc_ms": round(pre.get("cost_vision_process", 0.0) * 1000.0, 1),
                    "vision_ms": round(pre.get("cost_vision_embed", 0.0) * 1000.0, 1),
                    "aud_proc_ms": round(pre.get("cost_audio_process", 0.0) * 1000.0, 1),
                    "audio_ms": round(pre.get("cost_audio_embed", 0.0) * 1000.0, 1),
                    "faf_prefill_ms": round((pre.get("cost_vision_feed", 0.0) + pre.get("cost_audio_feed", 0.0)) * 1000.0, 1),
                    "pre_all_ms": round(pre.get("cost_all", 0.0) * 1000.0, 1),
                    "llm_ms": round(gen.get("cost_llm", 0.0) * 1000.0, 1),
                    "tts_prep_ms": round(gen.get("cost_tts_prep", 0.0) * 1000.0, 1),
                    "tts_ms": round(gen.get("cost_tts", 0.0) * 1000.0, 1),
                    "t2w_ms": round(gen.get("cost_token2wav", 0.0) * 1000.0, 1),
                    "gen_all_ms": round(gen.get("cost_all", 0.0) * 1000.0, 1),
                    "n_tokens": int(gen.get("n_tokens", 0) or 0),
                    "n_tts_tokens": int(gen.get("n_tts_tokens", 0) or 0),
                    "total_ms": round(tot_ms, 1),
                },
            }
