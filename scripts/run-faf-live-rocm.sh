#!/usr/bin/env bash
# Launch faf live with full ROCm MiniCPM-o 5.5 modality towers + real Token2Wav on AMD Strix Halo (gfx1151).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/abliter8/openbmb-omni-faf-voicesidecar}"
MODELS_DIR="${MODELS_DIR:-/home/abliter8/models}"
PYDEPS_DIR="${PYDEPS_DIR:-/home/abliter8/ip650-minicpm-o/pydeps}"
AVATAR_DIR="${AVATAR_DIR:-/home/abliter8/ip652-avatar}"
IMAGE="${IMAGE:-docker.io/kyuz0/vllm-therock-gfx1151:latest}"
PORT="${PORT:-8765}"
FAF_SERVER_URL="${FAF_SERVER_URL:-http://127.0.0.1:8735}"
FAF_OMNI_URL="${FAF_OMNI_URL:-http://127.0.0.1:8736}"
MINICPMO_MODEL_DIR="${MINICPMO_MODEL_DIR:-/models/MiniCPM-o-5_5}"
FAF_AVATAR_ENGINE="${FAF_AVATAR_ENGINE:-off}"

INVITE_ENV_FILE="${INVITE_ENV_FILE:-${HOME}/.config/faflive/invite.env}"
ENV_FILE_ARGS=()
if [[ -f "${INVITE_ENV_FILE}" ]]; then
  ENV_FILE_ARGS=(--env-file "${INVITE_ENV_FILE}")
fi

AVATAR_ARGS=()
EXTRA_PY=""
if [[ "${FAF_AVATAR_ENGINE}" != "off" && -d "${AVATAR_DIR}/SoulX-FlashHead" ]]; then
  EXTRA_PY=":/avatar-pydeps"
  AVATAR_ARGS=(
    -e FAF_AVATAR_ENGINE="${FAF_AVATAR_ENGINE}"
    -e FAF_AVATAR_STEPS="${FAF_AVATAR_STEPS:-3}"
    -e FAF_AVATAR_COLOR_CORR="${FAF_AVATAR_COLOR_CORR:-0.0}"
    -v "${AVATAR_DIR}/SoulX-FlashHead:/opt/SoulX-FlashHead:ro,z"
    -v "${AVATAR_DIR}/pydeps:/avatar-pydeps:ro,z"
  )
fi

exec podman run --rm --name faf-live-rocm --network host --user 0:0 \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --security-opt label=disable \
  "${ENV_FILE_ARGS[@]}" \
  "${AVATAR_ARGS[@]}" \
  -e PYTHONPATH="/sidecar:/pydeps${EXTRA_PY}" \
  -e PYTORCH_HIP_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128" \
  -e MIOPEN_FIND_MODE="FAST" \
  -e FAF_SERVER_URL="${FAF_SERVER_URL}" \
  -e FAF_OMNI_URL="${FAF_OMNI_URL}" \
  -e MINICPMO_MODEL_DIR="${MINICPMO_MODEL_DIR}" \
  -e FAF_ENABLE_DUPLEX="1" \
  -e FAF_T2W_STEPS="${FAF_T2W_STEPS:-10}" \
  -e FAF_T2W_FP16="${FAF_T2W_FP16:-0}" \
  -e FAF_UNCENSOR="${FAF_UNCENSOR:-off}" \
  -v "${REPO_DIR}:/sidecar:z" \
  -v "${MODELS_DIR}:/models:ro,z" \
  -v "${PYDEPS_DIR}:/pydeps:ro,z" \
  -w /sidecar \
  "${IMAGE}" \
  python3 -m sidecar.server --backend mock --host 127.0.0.1 --port "${PORT}"
