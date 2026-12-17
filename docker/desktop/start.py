"""One-command Docker Desktop launcher. Requires only the Python standard library."""
import argparse
import getpass
import json
import os
import platform
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:3842"
OLLAMA = "http://127.0.0.1:11434"
COMPOSE = ["docker", "compose", "-f", "compose.yaml"]


def recommend(system, machine, gib):
    apple = system == "Darwin" and machine.lower() in ("arm64", "aarch64")
    if gib >= 48:
        return "qwen4:35b-a3b-dflash2-nvfp4" if apple else "qwen4:35b-a3b-q4_K_M"
    return "qwen3.5:9b" if gib >= 16 else "qwen3.5:4b"


def memory():
    if platform.system() == "Windows":
        size = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
    elif platform.system() == "Darwin":
        size = subprocess.check_output(["sysctl", "-n", "hw.memsize"])
    else:
        size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return round(int(size) / 2**30)


def wait(url, seconds):
    for _ in range(seconds):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.load(response)
        except OSError:
            time.sleep(1)
    raise SystemExit(f"Cannot reach {url}. Check Docker Desktop and Ollama.")


def pull(model):
    # Keep inference on the host for Apple Silicon and Windows GPU support.
    exe = shutil.which("ollama")
    if not exe:
        raise SystemExit("Install Ollama from https://ollama.com/download and reopen the terminal.")
    try:
        urllib.request.urlopen(OLLAMA + "/api/version", timeout=2).close()
    except OSError:
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait(OLLAMA + "/api/version", 25)
    req = urllib.request.Request(OLLAMA + "/api/show", json.dumps({"model": model}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10).close()
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        subprocess.run([exe, "pull", model], check=True, env=dict(os.environ, OLLAMA_HOST=OLLAMA))
    with urllib.request.urlopen(req, timeout=30) as reply:
        capabilities = set(json.load(reply).get("capabilities", []))
    if not {"vision", "tools"} <= capabilities:
        raise SystemExit("Choose an Ollama model with vision and tool calling.")


ROUTER = "https://openrouter.ai/api/v1"


def api_options(endpoint, model):
    """Keep router credentials scoped to its exact endpoint."""
    endpoint = (endpoint or ROUTER).rstrip("/")
    url = urlsplit(endpoint)
    local = url.hostname in ("localhost", "127.0.0.1", "host.docker.internal")
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise SystemExit("Use an HTTPS API base URL or a local HTTP server without embedded credentials.")
    if not model and endpoint != ROUTER:
        raise SystemExit("Supply --model or CC_MODEL for your endpoint.")
    if url.hostname in ("localhost", "127.0.0.1"):
        port = f":{url.port}" if url.port else ""
        endpoint = url._replace(netloc="host.docker.internal" + port).geturl()
    key_name = "OPENROUTER_API_KEY" if endpoint == ROUTER else "CC_API_KEY"
    return endpoint, model or "qwen/qwen4-35b-a3b", key_name, local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["local", "api", "stop"])
    parser.add_argument("--model")
    parser.add_argument("--base-url", help="Chat Completions base URL, including /v1")
    args = parser.parse_args()
    if args.base_url and args.mode != "api":
        parser.error("--base-url requires api mode")
    os.chdir(HERE)
    if not shutil.which("docker"):
        raise SystemExit("Install and start Docker Desktop first.")
    subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL)
    if args.mode == "stop":
        subprocess.run(COMPOSE + ["down"], check=True)
        for name in ("router", "access"):
            Path(".local", name).unlink(missing_ok=True)
        return
    gib = memory()
    system = platform.system()
    model = recommend(system, platform.machine(), gib)
    print(f"{system} · {gib} GiB RAM · Suggested local model {model}")
    corpus = Path("../../build/corpus/corpus.sqlite").is_file()
    if corpus and not any(Path("../../data/images").iterdir() if Path("../../data/images").exists() else []):
        raise SystemExit("Supply the matching page images under data/images first.")
    print("Local study corpus" if corpus else "Demo · two lines of an open abstract only")
    mode = args.mode or input("Enter for local download, or type api for OpenRouter or another compatible service > ").strip().lower() or "local"
    if mode == "local":
        model = args.model or model
        if not args.mode and not args.model:
            model = input(f"Model [{model}] > ").strip() or model
        if model.endswith("cloud") or "/" in model:
            raise SystemExit("Use a local Ollama library tag.")
        pull(model)
        endpoint = "http://host.docker.internal:11434/v1"
        key = secrets.token_hex(24)
    elif mode == "api":
        endpoint, model, key_name, local = api_options(
            args.base_url or os.getenv("CC_ENDPOINT"), args.model or os.getenv("CC_MODEL"))
        print(f"{endpoint} receives questions, text and images. Charges may apply.")
        key = os.getenv(key_name) or getpass.getpass(f"{key_name} (blank for unauthenticated local server) > ").strip()
        if not key and not local:
            raise SystemExit("Missing API key.")
        key = key or "local"
    else:
        raise SystemExit("Choose local or api.")
    Path(".local").mkdir(mode=0o700, exist_ok=True)
    code = secrets.token_urlsafe(32)
    for name, value in (("access", code), ("router", key)):
        path = Path(".local", name)
        path.unlink(missing_ok=True)
        with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            stream.write(value)
    env = dict(os.environ, CC_MODEL=model, CC_ENDPOINT=endpoint)
    if system == "Linux":
        env["CC_USER"] = f"{os.getuid()}:{os.getgid()}"
    subprocess.run(COMPOSE + ["up", "--build", "--force-recreate", "-d"], env=env, check=True)
    status = wait(URL + "/health", 120)
    if not status["ready"] or status["model"] != model:
        raise SystemExit("Check docker compose logs.")
    print(f"{URL} · {model} · If prompted, use the code from docker/desktop/.local/access")
    webbrowser.open(URL + "/#" + code)


if __name__ == "__main__":
    main()
