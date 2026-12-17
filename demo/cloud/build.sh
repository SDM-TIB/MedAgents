#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
app="${APP_DIR:-$here/../app}"
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
mkdir "$context/app" "$context/cloud"
cp -r "$app/runtime" "$app/web" "$app/requirements.lock.txt" "$app/modal_bridge.py" "$context/app"
cp "$here/"*.py "$context/cloud"
find "$context" -type d -name __pycache__ -prune -exec rm -r {} +
test -z "$(find "$context" \( -type l -o -name '.env*' -o -name '*.pem' -o -name '*.sqlite' \) -print -quit)"
docker build --file "$here/Dockerfile" --tag "${IMAGE:?Provide an Artifact Registry image name}" "$context"
