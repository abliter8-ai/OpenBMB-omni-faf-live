![faf live on AMD Strix Halo ROCm. Cheblan/faf runs all five MiniCPM-o 5.5 neural networks natively in C++/HIP while faf live streams full-duplex voice and 1 FPS camera in the browser.](./docs/abliter8/hero.png)

# OpenBMB-omni-faf-live

[Project data](./docs/abliter8/repo.json)

Live full-duplex voice, 1 FPS camera, and screen-share browser UI and voice sidecar for running **`openbmb/MiniCPM-o-5_5`** (35B-A3B omni-modal) on **`Cheblan/faf`** (`feat/qwen35moe`).

All five neural networks — 35B-A3B LLM, SigLIP vision, streaming Whisper audio, 20-layer Llama TTS, and CosyVoice2 Flow + HiFT vocoder — run natively in C++20/HIP inside `faf_omni_bridge` with zero register spills across 2,788 compiled kernels. This repository provides the **`faf live`** web UI, DuFlex WebSocket bridge, 16 pre-baked voice profiles, and custom voice-cloning endpoints.

## `faf live` in action

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/faf-live-home.jpg" alt="faf live start screen" width="260" /><br /><sub><b>Start Live</b> — Voice, Camera &amp; Screen</sub></td>
    <td align="center"><img src="docs/screenshots/faf-live-voices.jpg" alt="faf live 16 pre-cached voices" width="260" /><br /><sub><b>Voices</b> — 16 pre-cached + custom clone</sub></td>
    <td align="center"><img src="docs/screenshots/faf-live-controls.jpg" alt="faf live DuFlex controls" width="260" /><br /><sub><b>DuFlex Controls</b> — Persona, barge-in &amp; telemetry</sub></td>
  </tr>
</table>

## Live duplex latency on AMD Strix Halo

![All five neural networks ported to native HIP with Split-KV attention and GPU Flow prompt caching keep every 1-second voice and camera duplex tick between 588 and 697 ms, down from 856 to 1,097 ms.](./docs/abliter8/results.png)

Measured end-to-end across 10–12 second continuous monologues on AMD Ryzen AI Max+ 395 (Strix Halo `gfx1151`, 128 GB unified memory, ROCm) through `/ws/live`. Every speaking tick must finish under **1,000 ms** to sustain continuous real-time speech without playback underruns.

| Stage / Workload | Native HIP (ms) | Earlier PyTorch hybrid (ms) | Key change |
| --- | ---: | ---: | --- |
| Camera + voice (peak tick) | **697** | 1,097 | Zero 1 s budget overruns |
| Camera + voice (typical) | **642** | 969 | 300–412 ms real-time headroom (`588–697 ms` range) |
| Voice-only (typical) | **589** | 856 | `508–670 ms` range |
| Token2Wav first chunk | **164** | 470 | 1 ms GPU prompt cache snapshot |
| TTS 26-token chunk (`t = 10 s`) | **77** | 229 | 8-wave Split-KV attention + fused HIP decode loop |
| Streaming Whisper audio (`t = 10 s`) | **30** | 58 | 8-wave Split-KV attention |

## Architecture — why a separate companion repo?

`Cheblan/faf` keeps its core C++20/HIP binaries free of Python, PyTorch, and ONNX runtime dependencies:

| Component | Where it runs | Responsibility |
| --- | --- | --- |
| LLM backbone (`weights.faf`) | `faf_omni_bridge` / `faf-server` (native C++/HIP) | Text, reasoning, tool calling, TDM full-duplex state |
| Vision tower (`vision.faf`) | `faf_omni_bridge` (native C++/HIP) | Camera / screen frame SigLIP + Resampler encoding |
| Audio encoder (`audio.faf`) | `faf_omni_bridge` (native C++/HIP) | 16 kHz microphone streaming Whisper encoding |
| Speech-token decoder (`tts.faf`) | `faf_omni_bridge` (native C++/HIP) | Text tokens → 25 Hz speaker-agnostic speech tokens |
| Token2Wav vocoder (`flow` + `hift`) | `faf_omni_bridge` (native C++/HIP) | Zero-shot voice cloning + 25 Hz speech tokens → 24 kHz PCM |
| **`faf live` UI & duplex session** | **This repository** | WebSocket bridge, DuFlex session state, pre-baked voice profiles, browser UI |

Because MiniCPM-o 5.5 sets `disable_spk_emb=true` on `tts`, voice identity lives 100% inside `Token2Wav` (prompt token, mel, and speaker profiles in `voices/prebaked/*.safetensors`). Swapping voices or cloning a new 3–10 s voice clip requires no restart or change to `faf`.

## Starter Voice Pack (`voices/starter/`)

16 normalised **16 kHz mono PCM16 WAV** reference clips (18.0–20.5 s clean speech each, SHA-256 verified via `voices/starter/SHA256SUMS`), with matching pre-baked `.safetensors` prompt profiles in `voices/prebaked/`:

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

- `GET /` — `faf live` full-duplex browser UI (expose over HTTPS via `tailscale serve --bg 8765` for mobile/desktop mic and camera permissions)
- `WS /ws/live` — Live duplex WebSocket (`session.start`, `audio.pcm16`, `frame.jpeg`, `audio.pcm24`, `transcript.delta`, `barge_in`)
- `GET /api/status` — Backend health, active mode, GPU footprint, pre-baked voice count
- `GET /voices` / `GET /api/voices` — List starter, pre-baked, and custom cloned voices
- `POST /v1/voices/clone?slug=<name>` — Upload a 16 kHz mono WAV (2–30 s) to register a custom voice
- `POST /v1/audio/tokens-to-wav` — Convert a batch of 25 Hz speech tokens to `audio/wav` (24 kHz)
- `WS /v1/realtime/audio` — Streaming Token2Wav bridge (`voice.select` → `speech.tokens` → binary PCM16 frames)

> **Safety guard:** Prompt caches carry `n_timesteps` in metadata and the sidecar fails closed on mismatch (`409 Conflict`) so a 5-step cache can never be fed into a 10-step DiT model (or vice versa).

## Running

```bash
# Protocol smoke mode (no GPU or weights required — verified)
python3 -m sidecar.server --backend mock --port 8765

# Live full-duplex faf live on AMD Strix Halo (gfx1151 ROCm + faf_omni_bridge on :8736)
./scripts/run-faf-live-rocm.sh
```

### Progressive backend modes

- `realtime`: `FAF_ENABLE_DUPLEX=1` connects to `faf_omni_bridge` (`:8736`) where all five neural networks run natively in C++/HIP (~2.49 GB sidecar GPU footprint for embeddings and session state, 16 s cold boot).
- `chat_bridge`: proxies live streaming text and OpenAI tool calls (`set_timer`, `get_current_time`, `get_fleet_status_summary`) to `faf-server` (`:8735`).
- `preview`: camera/screen preview, aurora mic reactivity, and voice audition work even with no LLM running.

Ready-to-install user systemd units live in `deploy/systemd/faf-omni-bridge.service` and `deploy/systemd/faf-live-rocm.service`.

## Pre-baking Prompt Caches

```bash
python3 scripts/prebake_voices.py \
  --model /path/to/MiniCPM-o-5_5 \
  --voices-dir voices/starter \
  --out voices/prebaked \
  --smoke-decode
```

Caches are written as pickle-free `.safetensors` + JSON manifests + `SHA256SUMS`.
