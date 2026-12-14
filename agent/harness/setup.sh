#!/usr/bin/env bash
# Creates the harness environment in build/harness-env (override with CARDIOCITE_HARNESS_ENV).
# Nothing is installed outside that directory. Requires: uv, node >= 22 with npm, bubblewrap.
# The codex binary (Astra, Inkling) is expected at /usr/bin/codex and is not installed here.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
env_dir="${CARDIOCITE_HARNESS_ENV:-$repo/build/harness-env}"
locked="${1:-}"

for tool in uv node npm bwrap; do
  command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
mkdir -p "$env_dir/node" "$env_dir/tmp"

[ -x "$env_dir/venv/bin/python" ] || uv venv --python 3.12 "$env_dir/venv"
if [ "$locked" = "--locked" ]; then
  uv pip install --python "$env_dir/venv/bin/python" -r "$here/requirements.lock.txt"
else
  uv pip install --python "$env_dir/venv/bin/python" -r "$here/requirements.txt"
fi

[ -x "$env_dir/sandbox-venv/bin/python" ] || uv venv --python 3.12 "$env_dir/sandbox-venv"
uv pip install --python "$env_dir/sandbox-venv/bin/python" -r "$here/requirements-sandbox.txt"

cp "$here/package.json" "$here/package-lock.json" "$env_dir/node/"
(cd "$env_dir/node" && npm ci --no-audit --no-fund)

echo "harness environment ready: $env_dir"
echo "offline tests: $env_dir/venv/bin/python -m pytest agent/harness/tests -q   (from $repo)"
