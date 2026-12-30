# openbmb-omni-faf-voicesidecar

Decoupled **Token2Wav** companion voice sidecar and starter voice pack for running **`openbmb/MiniCPM-o-5_5`** on **`Cheblan/faf`**.

## Why a separate sidecar?

`Cheblan/faf` keeps `faf-server` pure C++20/HIP with zero Python, PyTorch, or ONNX runtime dependencies:

| Component | Where it runs | Responsibility |
| --- | --- | --- |
| LLM backbone (`weights.faf`) | `faf-server` (native C++/HIP) | Text, reasoning, tool calling, TDM full-duplex state |
| Vision tower (`vision.faf`) | `faf-server` (native C++/HIP) | Camera / screen frame encoding |
| Audio encoder (`audio.faf`) | `faf-server` (native C++/HIP) | 16 kHz microphone Whisper encoding |
| Speech-token decoder (`tts.faf`) | `faf-server` (native C++/HIP) | Text tokens → 25 Hz speaker-agnostic speech tokens |
| **Token2Wav vocoder** | **This sidecar** | Zero-shot voice cloning + 25 Hz speech tokens → 24 kHz PCM audio |

Because MiniCPM-o 5.5 sets `disable_spk_emb=true` on `tts`, voice identity lives 100% inside `Token2Wav`. That means you can swap starter voices or clone a custom 3–10 s voice clip with zero restart or changes to `faf-server`.

## Starter Voice Pack (`voices/starter/`)

16 normalized **16 kHz mono PCM16 WAV** reference clips (18.0–20.5 s clean speech each, SHA-256 verified via `voices/starter/SHA256SUMS`):

| Slug | Duration | RMS | Peak |
| --- | ---: | ---: | ---: |
| `antoine-fr` | 19.23 s | 0.065 | 0.644 |
| `anya-ru` | 20.51 s | 0.043 | 0.448 |
| `british-male` | 18.52 s | 0.063 | 0.715 |
| `british-male2` | 18.76 s | 0.041 | 0.590 |
| `chloe-fr` | 18.05 s | 0.035 | 0.284 |
| `dimitri-ru` | 20.11 s | 0.055 | 0.577 |
| `farvis-male` | 19.49 s | 0.084 | 0.832 |
| `javier-es` | 18.68 s | 0.044 | 0.734 |
| `marco-it` | 20.11 s | 0.043 | 0.457 |
| `patricio-pt` | 19.64 s | 0.061 | 0.745 |
| `sean-ie` | 18.29 s | 0.090 | 0.801 |
| `stefan-de` | 19.57 s | 0.058 | 0.627 |
| `system-b` | 20.19 s | 0.126 | 0.970 |
| `systems` | 19.88 s | 0.119 | 0.962 |
| `usmale` | 19.72 s | 0.065 | 0.637 |
| `usmale2` | 18.76 s | 0.042 | 0.380 |

## Endpoints

- `GET /health` — Backend status, DiT step count (`10` vs `5`), loaded voices
- `GET /voices` — List starter, pre-baked, and custom cloned voices
- `POST /v1/voices/clone?slug=<name>` — Upload a 16 kHz mono WAV (2–30 s) to register a custom voice
- `POST /v1/audio/tokens-to-wav` — Convert a batch of 25 Hz speech tokens to `audio/wav` (24 kHz)
- `WS /v1/realtime/audio` — Streaming bridge (`voice.select` → `speech.tokens` → binary PCM16 frames)

> **Safety guard:** Prompt caches carry `n_timesteps` in metadata and the sidecar fails closed on mismatch (`409 Conflict`) so a 5-step C++ cache can never be fed into a 10-step DiT model (or vice versa).

## Pre-baking Prompt Caches

```bash
python3 scripts/prebake_voices.py \
  --model /path/to/MiniCPM-o-5_5 \
  --voices-dir voices/starter \
  --out voices/prebaked-t2w-10step \
  --smoke-decode
```

Caches are written as pickle-free `.safetensors` + JSON structure manifests + `SHA256SUMS`.

## Running

```bash
# Protocol smoke mode (no GPU/weights required)
python3 -m sidecar.server --backend mock --port 8780

# Live OpenBMB 10-step causal Token2Wav mode
python3 -m sidecar.server --backend python-10step --model-dir /path/to/MiniCPM-o-5_5 --port 8780
```
