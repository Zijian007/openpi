#!/usr/bin/env bash
# --config PATH selects the deployment YAML; CLI flags override its settings.
# CUDA is set in serve_policy.py before JAX loads.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
# Allocate GPU memory on demand instead of reserving JAX's default 75%.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "${G2_OPENPI_PROJECT_ROOT}"
# This server always uses OpenPI's project environment, even from the robot venv.
# Dependencies are managed by bootstrap.sh; starting a service must not resync them.
exec env -u VIRTUAL_ENV uv run --no-sync --extra g2 scripts/g2/deploy/serve_policy.py "$@"
