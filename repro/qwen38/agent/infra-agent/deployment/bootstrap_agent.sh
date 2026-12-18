#!/usr/bin/env bash
set -Eeuo pipefail
AGENT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${1:?Usage: bootstrap_agent.sh /absolute/venv [optional-wheelhouse]}
python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
if [[ ${INSTALL_SSH:-0} == 1 ]]; then
  if [[ $# -lt 2 ]]; then echo 'SSH installation requires an explicit offline wheelhouse'; exit 2; fi
  python -m pip install --no-index --find-links="$2" -r "$AGENT_DIR/requirements.txt"
fi
python -m compileall -q "$AGENT_DIR"
echo 'AGENT_ENV_READY: local HTTP planner uses the Python standard library; engine dependencies are checked separately.'
