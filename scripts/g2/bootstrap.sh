#!/usr/bin/env bash
# Install G2 runtime dependencies, optionally include dev tools and pi05_base.
#   bash scripts/g2/bootstrap.sh [--download-base] [--dev]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
cd "${G2_OPENPI_PROJECT_ROOT}"

download_base=0
install_dev=0
for arg do
  case "${arg}" in
    --download-base) download_base=1 ;;
    --dev) install_dev=1 ;;
    -h|--help) echo "Usage: bash scripts/g2/bootstrap.sh [--download-base] [--dev]"; exit 0 ;;
    *) echo "Unknown arg: ${arg}" >&2; exit 1 ;;
  esac
done

command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found. Install: https://docs.astral.sh/uv/" >&2; exit 1; }

sync_args=(--extra g2)
if [[ ${install_dev} -eq 1 ]]; then
  sync_args+=(--group dev)
else
  sync_args+=(--no-dev)
fi
if [[ -n "${G2_PROTOCOL_WHEELS:-}" ]]; then
  sync_args+=(--no-sources-package g2-policy-protocol --find-links "${G2_PROTOCOL_WHEELS}")
fi
# Both OpenCV distributions own cv2 files; restore headless when removing the GUI build.
if [[ -x .venv/bin/python ]] && .venv/bin/python -c \
  'from importlib.metadata import distribution; distribution("opencv-python")' >/dev/null 2>&1; then
  sync_args+=(--reinstall-package opencv-python-headless)
fi

echo "[bootstrap] GIT_LFS_SKIP_SMUDGE=1 uv sync ${sync_args[*]}"
GIT_LFS_SKIP_SMUDGE=1 uv sync "${sync_args[@]}"
mkdir -p "${HF_LEROBOT_HOME}"
echo "[bootstrap] HF_LEROBOT_HOME=${HF_LEROBOT_HOME}"

if [[ ${download_base} -eq 1 ]]; then
  echo "[bootstrap] downloading pi05_base ..."
  uv run --no-sync --extra g2 python -c \
    "from openpi.shared import download; print('pi05_base ->', download.maybe_download('gs://openpi-assets/checkpoints/pi05_base'))"
fi

echo "[bootstrap] done. Next: rsync lerobot v2.1 -> \${HF_LEROBOT_HOME}/<data.path>/, then compute_norm_stats.sh -> train_smoke.sh"
