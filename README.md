# openbmb-omni-faf-voicesidecar

Decoupled **Token2Wav** companion voice sidecar and starter voice pack for running **`openbmb/MiniCPM-o-5_5`** on **`Cheblan/faf`**.

## Why a separate sidecar?

`Cheblan/faf` keeps `faf-server` pure C++20/HIP with zero Python, PyTorch, or ONNX runtime dependencies:

| Component | Where it runs | Responsibility |
| --- | --- | --- |
| LLM backbone (`weights.faf`) | `faf_omni_bridge` / `faf-server` (native C++/HIP) | Text, reasoning, tool calling, TDM full-duplex state |
| Vision tower (`vision.faf`) | `faf_omni_bridge` (native C++/HIP) | Camera / screen frame SigLIP + Resampler encoding |
| Audio encoder (`audio.faf`) | `faf_omni_bridge` (native C++/HIP) | 16 kHz microphone streaming Whisper encoding |
| Speech-token decoder (`tts.faf`) | `faf_omni_bridge` (native C++/HIP) | Text tokens → 25 Hz speaker-agnostic speech tokens |
| Token2Wav vocoder (`flow` + `hift`) | `faf_omni_bridge` (native C++/HIP) | Zero-shot voice cloning + 25 Hz speech tokens → 24 kHz PCM |
| **`faf live` UI & duplex session** | **This sidecar** | WebSocket bridge, DuFlex session state, pre-baked voice profiles, browser UI |

Because MiniCPM-o 5.5 sets `disable_spk_emb=true` on `tts`, voice identity lives 100% inside `Token2Wav` (prompt token/mel/speaker profiles in `voices/prebaked/*.safetensors`). That means you can swap starter voices or clone a custom 3–10 s voice clip with zero restart or changes to `faf`.

## `faf live` — Full-Duplex Browser UI

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/faf-live-home.jpg" alt="faf live start screen" width="260" /><br /><sub><b>Start Live</b> — Voice, Camera &amp; Screen</sub></td>
    <td align="center"><img src="docs/screenshots/faf-live-voices.jpg" alt="faf live 16 pre-cached voices" width="260" /><br /><sub><b>Voices</b> — 16 pre-cached + custom clone</sub></td>
    <td align="center"><img src="docs/screenshots/faf-live-controls.jpg" alt="faf live DuFlex controls" width="260" /><br /><sub><b>DuFlex Controls</b> — Persona, barge-in &amp; telemetry</sub></td>
  </tr>
</table>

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
python3 -m sidecar.server --backend mock --port 8765

# Live full-duplex faf live (AMD Strix Halo gfx1151 ROCm + faf_omni_bridge + real Token2Wav)
./scripts/run-faf-live-rocm.sh
```

## faf live — Full-Duplex Browser UI (`ui/`, `sidecar/live.py`, `sidecar/duplex_engine.py`)

`faf live` is mounted directly on the sidecar at `/` (intended to be exposed over Tailscale HTTPS via `tailscale serve --bg 8765` so mobile and desktop browsers can grant camera/mic permissions):

- **Full-bleed WebGL aurora UI** styled in `faf`'s rose-pink, obsidian-plum, and orchid-lavender palette with the Laf owl mark.
- **One-tap Voice, Camera (1 FPS), or Screen Share** launch with live AudioWorklet 16 kHz PCM capture, barge-in interruption, floating captions, and 16 auditionable starter voices + custom voice clip upload.
- **Progressive backend modes:**
  - `realtime`: `FAF_ENABLE_DUPLEX=1` runs all five MiniCPM-o 5.5 neural networks natively in C++/HIP on `faf_omni_bridge` (`:8736`, 0 register spills across 2,788 kernels; ~2.49 GB sidecar GPU footprint for embeddings/session state): **508–670 ms/tick** voice-only and **588–697 ms/tick** camera + voice (comfortably inside the 1,000 ms real-time full-duplex budget).
  - `chat_bridge`: proxies live streaming text + OpenAI tool calls (`set_timer`, `get_current_time`, `get_fleet_status_summary`) to `faf-server` (`:8735`).
  - `preview`: camera/screen preview, aurora mic reactivity, and voice audition work even with no LLM running.
- **Systemd templates:** ready-to-install user units in `deploy/systemd/faf-omni-bridge.service` and `deploy/systemd/faf-live-rocm.service`.
