#!/usr/bin/env python3
"""
Pre-bake MiniCPM-o 5.5 Token2Wav (10-step causal DiT) voice prompt caches from
normalized 16 kHz mono WAV reference clips into safe, pickle-free `.safetensors`
files plus a JSON structural manifest.

Usage:
  python3 scripts/prebake_voices.py \
      --model /path/to/MiniCPM-o-5_5 \
      --voices-dir voices/starter \
      --out voices/prebaked-t2w-10step
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def flatten_cache(obj: Any, prefix: str, tensors: dict[str, torch.Tensor], meta: dict[str, Any]) -> Any:
    """Recursively separate tensors (for safetensors) from JSON-safe structure."""
    if isinstance(obj, torch.Tensor):
        key = prefix
        t = obj.detach().cpu().contiguous()
        if t.dtype in (torch.float64,):
            t = t.float()
        tensors[key] = t
        return {"__tensor__": key, "dtype": str(t.dtype), "shape": list(t.shape)}
    if isinstance(obj, np.ndarray):
        key = prefix
        t = torch.from_numpy(np.ascontiguousarray(obj))
        tensors[key] = t
        return {"__tensor__": key, "dtype": str(t.dtype), "shape": list(t.shape)}
    if isinstance(obj, dict):
        out = {}
        for k, v in sorted(obj.items(), key=lambda kv: str(kv[0])):
            sk = str(k)
            out[sk] = flatten_cache(v, f"{prefix}.{sk}" if prefix else sk, tensors, meta)
        return out
    if isinstance(obj, (list, tuple)):
        tag = "list" if isinstance(obj, list) else "tuple"
        return {
            "__seq__": tag,
            "items": [flatten_cache(v, f"{prefix}.{i}", tensors, meta) for i, v in enumerate(obj)],
        }
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return {"__repr__": repr(obj)}


def load_token2wav_standalone(model_dir: Path, device: str):
    """Load MiniCPM-o 5.5 Token2Wav causal vocoder (10-step DiT) cleanly."""
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        init_vision=False,
        init_audio=False,
        init_tts=True,
    ).eval()
    if device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    if hasattr(model, "prepare_processor"):
        model.prepare_processor(processor=processor)
    model.init_tts()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to openbmb/MiniCPM-o-5_5 BF16 checkpoint")
    ap.add_argument("--voices-dir", default="voices/starter", help="Directory containing normalized 16 kHz mono WAVs")
    ap.add_argument("--out", default="voices/prebaked-t2w-10step", help="Output directory for pre-baked prompt caches")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--smoke-decode", action="store_true", help="Run a short Token2Wav smoke decode on the first voice")
    args = ap.parse_args()

    voices_dir = Path(args.voices_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(p for p in voices_dir.glob("*.wav") if not p.name.startswith("._"))
    if not wavs:
        raise RuntimeError(f"No WAV files found in {voices_dir}")

    t0 = time.time()
    print(f"[PREBAKE] Loading Token2Wav from {args.model} ({args.device})...", flush=True)
    model = load_token2wav_standalone(Path(args.model), args.device)
    t2w = getattr(model.tts, "audio_tokenizer", None)
    if t2w is None or not hasattr(t2w, "set_stream_cache"):
        raise RuntimeError("Loaded model does not expose tts.audio_tokenizer.set_stream_cache")

    n_steps = int(getattr(t2w, "n_timesteps", 10))
    manifest_entries = []
    for i, wp in enumerate(wavs):
        slug = wp.stem
        tw0 = time.time()
        wav, sr = sf.read(str(wp), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"{wp.name} sample rate is {sr}, expected 16000 Hz mono")

        t2w.cache = None
        flow_cache_base, hift_cache_base = t2w.set_stream_cache(str(wp))

        tensors: dict[str, torch.Tensor] = {}
        struct = {
            "flow_cache_base": flatten_cache(flow_cache_base, "flow", tensors, {}),
            "hift_cache_base": flatten_cache(hift_cache_base, "hift", tensors, {}),
        }
        st_path = out_dir / f"{slug}.prompt_cache.safetensors"
        js_path = out_dir / f"{slug}.prompt_cache.json"
        if tensors:
            save_file(tensors, str(st_path), metadata={"voice": slug, "n_timesteps": str(n_steps), "format": "t2w-10step-v1"})
        js_path.write_text(json.dumps({"slug": slug, "n_timesteps": n_steps, "structure": struct}, indent=2))

        entry = {
            "slug": slug,
            "source_wav": wp.name,
            "source_wav_sha256": sha256_file(wp),
            "duration_s": round(len(wav) / 16000.0, 3),
            "n_timesteps": n_steps,
            "safetensors_file": st_path.name if tensors else None,
            "safetensors_bytes": st_path.stat().st_size if st_path.exists() else 0,
            "safetensors_sha256": sha256_file(st_path) if st_path.exists() else None,
            "structure_file": js_path.name,
            "tensor_count": len(tensors),
            "bake_s": round(time.time() - tw0, 2),
        }
        manifest_entries.append(entry)
        print(f"  [{i+1:2d}/{len(wavs)}] {slug:16s} tensors={len(tensors):3d} size={entry['safetensors_bytes']/1024:7.1f} KB t={entry['bake_s']:.2f}s", flush=True)

        if args.smoke_decode and i == 0:
            try:
                dummy_toks = [100, 120, 140, 160, 180, 200, 220, 240] * 4
                if hasattr(t2w, "decode"):
                    out_pcm = t2w.decode(dummy_toks)
                    print(f"  [SMOKE] decode ok type={type(out_pcm).__name__}", flush=True)
                else:
                    print("  [SMOKE] cache prepared cleanly (no direct t2w.decode helper exposed)", flush=True)
            except Exception as se:
                print(f"  [SMOKE warn] {repr(se)}", flush=True)

    manifest = {
        "schema": "openbmb-omni-faf-voicesidecar/prebaked-v1",
        "backend": "token2wav-causal-py",
        "n_timesteps": n_steps,
        "count": len(manifest_entries),
        "elapsed_s": round(time.time() - t0, 1),
        "voices": manifest_entries,
    }
    (out_dir / "starter_pack_manifest.json").write_text(json.dumps(manifest, indent=2))

    sums = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{sha256_file(p)}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"[PREBAKE DONE] {len(manifest_entries)} voices baked in {manifest['elapsed_s']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
