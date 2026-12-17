#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
app="$here/../app"
core="$here/../../harness"
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT

# Stage only runtime sources. Never pass the checkout or local credentials to Docker.
stage() {
    local src=$1 dest=$2 file
    shift 2
    for file in "$@"; do
        test -f "$src/$file" && test "$(realpath "$src/$file")" = "$(realpath "$src")/$file" || {
            echo "Missing or linked build input: $file" >&2
            exit 1
        }
        mkdir -p "$context/$dest/$(dirname "$file")"
        cp "$src/$file" "$context/$dest/$file"
    done
}
stage "$core" app/runtime \
    AGENTS.md agent_prompt.py {chat_history,claim_stream,conversation,format_retry,guideline_policy,measured,passages,research}.py \
    agent/harness/{__init__,config,corpus,images,loop,prompts,retrieval,sandbox,skills,tracer}.py \
    agent/harness/adapters/{__init__,base,qwen,qwen_runner}.py \
    agent/harness/budget.yaml agent/models/compatible.yaml \
    agent/tools/{__init__,bash,client,read_page,render,search_corpus,service}.py \
    .agents/skills/writing-for-{experts,patients}/SKILL.md
stage "$app" app requirements.lock.txt modal_bridge.py \
    runtime/{activation,call_contract,ipguard,page_focus,server,video_call}.py \
    web/{AI-Elements-LICENSE.txt,app.css,app.js,app.js.LEGAL.txt,cardiocite.svg,index.html,mark.svg,sky.svg,style.css}
stage "$here" cloud {boot,overlay,routes,vertex,vertex_adapter}.py
docker build --file "$here/Dockerfile" --tag "${IMAGE:?Provide an image name}" "$context"
