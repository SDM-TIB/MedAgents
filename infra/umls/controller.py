"""One private Vast worker, export by explicit path list. Release on every exit path."""

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from infra import vast

from .common import (
    BASE,
    MODELS,
    PROTOCOL,
    PROTOCOL_SHA256,
    SEED,
    TMP,
    WORK,
    A,
    I,
    digest,
    load,
    now,
    require,
    save,
    stage,
)

RAW = (
    "pilot.json",
    "ner.jsonl",
    "terms.jsonl",
    "mentions.f16.npy",
    "top_ids.npy",
    "top_scores.npy",
    "kb.f16.npy",
)
MATRIX = RAW[-1]
LIMIT = 5400


@contextmanager
def process(args, **kw):
    p = subprocess.Popen(args, **kw)
    try:
        yield p
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def make_job(run):
    require(digest(PROTOCOL) == PROTOCOL_SHA256, "protocol")
    require(
        digest(Path(vast.__file__)) == "39d1ea12b70d3c57acbef40383fe527fb56475b123369d5af46017f199c94117",
        "lease controller version",
    )
    files = {n: BASE / n for n in ("setup.sh", "worker.py", "embeddings.py", "recognize.py")}
    files.update(
        {
            "uv": Path(shutil.which("uv")).resolve(),
            "kb.npy": TMP / "kb.npy",
            "windows.jsonl": TMP / "windows.jsonl",
        }
    )
    for folder in ("liquid", "bioelx"):
        names = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]
        if folder == "liquid":
            names += [
                "configuration_medextractor.py",
                "modeling_lfm2_bidirectional.py",
                "modeling_medextractor.py",
                "special_tokens_map.json",
            ]
        for f in names:
            files[f"{folder}/{f}"] = I / folder / f
    require(all(p.is_file() and not p.is_symlink() for p in files.values()), "payload")
    hashes = {n: digest(p) for n, p in files.items()}
    manifest = load(A / "source-manifest.json")
    packed = load(TMP / "kb.json")
    require(
        hashes["kb.npy"] == packed["sha256"]
        and hashes["windows.jsonl"] == manifest["hashes"]["windows.jsonl"],
        "prepared inputs",
    )
    require(
        hashes["bioelx/model.safetensors"]
        == "2a44ef52ae02aa8beef86ea7efaffaba26f6e39f5dbc16dd302144daebfac713"
        and hashes["liquid/model.safetensors"]
        == "8353df7a52778d96170a90f0f14520bc3c08c7814c2ad477db8aed51da4708cc",
        "models",
    )
    cfg = {
        "hashes": hashes,
        "seed": SEED,
        "revisions": MODELS,
        "aliases": packed["rows"],
        "windows": manifest["counts"]["unique_windows"],
        "protocol": digest(PROTOCOL),
    }
    save(run / "job.json", cfg)
    files["job.json"] = run / "job.json"
    return cfg, files


def push(ssh, cd, files, err):
    with process(ssh + [cd + "tar -xf -"], stdin=subprocess.PIPE, stdout=err, stderr=err) as p:
        with p.stdin as pipe, tarfile.open(fileobj=pipe, mode="w|", bufsize=1024**2) as tar:
            for name, path in files.items():
                with path.open("rb") as f:
                    info = tarfile.TarInfo(name)
                    info.mode = 0o700 if name == "uv" else 0o600
                    info.size = path.stat().st_size
                    tar.addfile(info, fileobj=f)
        require(p.wait(timeout=45) == 0, "transfer")


def fetch(ssh, cd, cmd, path, err, limit=600):
    with path.open("xb") as f:
        p = subprocess.run(
            ssh + [cd + cmd], stdin=subprocess.DEVNULL, stderr=err, stdout=f, timeout=limit, check=False
        )
        require(p.returncode == 0, "SSH read")


def fetch_matrix(ssh, cd, result, err, nbytes):
    dst = result / MATRIX
    with dst.open("xb") as f:
        f.truncate(nbytes)

    def part(pair):
        pos, length = pair
        with dst.open("r+b") as out:
            for iteration in range(3):
                out.seek(pos)
                command = f"dd if=output/kb.f16.npy bs=4M iflag=skip_bytes,count_bytes skip={pos} count={length} status=none"
                p = subprocess.run(
                    ssh + [cd + command],
                    stdin=subprocess.DEVNULL,
                    stderr=err,
                    stdout=out,
                    timeout=900,
                    check=False,
                )
                if p.returncode == 0 and out.tell() == pos + length:
                    return
            raise RuntimeError("Matrix transfer failed")

    block = 512 * 1024**2
    pieces = [(i, min(block, nbytes - i)) for i in range(0, nbytes, block)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(part, pieces), 1):
            if i % 4 == 0 or i == len(pieces):
                print("Vector parts", i, "/", len(pieces), flush=True)


def receive(ssh, cd, run, cfg, err):
    dest = run / "result"
    dest.mkdir(mode=0o700)
    env = ssh + [cd + "bash setup.sh run"]
    job = None
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        (run / "progress.jsonl").open("x") as out,
        process(env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True) as worker,
    ):
        for line in worker.stdout:
            out.write(line)
            out.flush()
            evt = json.loads(line)
            print(line.strip(), flush=True)
            if evt.get("stage") == "vectors_saved":
                size = int(evt["size"])
                require(
                    cfg["aliases"] * 2048 < size < cfg["aliases"] * 2048 + 2048 and job is None,
                    "matrix size",
                )
                job = pool.submit(fetch_matrix, ssh, cd, dest, err, size)
        code = worker.wait(timeout=40)
        fetch(ssh, cd, "cat output/worker.json", dest / "worker.json", err)
        meta = load(dest / "worker.json")
        require(
            code == 0 and meta["abort"] is None and meta["input"] == cfg and job is not None,
            "worker failed",
        )
        require(set(meta["outputs"]) == set(RAW), "artifact list")
        sizes = meta["outputs"]
        cmd = "cat " + " ".join("output/" + name for name in RAW[:-1])
        fetch(ssh, cd, cmd, run / "payload.bin", err)
        with (run / "payload.bin").open("rb") as f:
            for name in RAW[:-1]:
                size = sizes[name]["bytes"]
                require(0 < size < 2048 * 1024**2, "file length")
                data = f.read(size)
                require(
                    len(data) == size and hashlib.sha256(data).hexdigest() == sizes[name]["sha256"],
                    "transport verification " + name,
                )
                with (dest / name).open("xb") as o:
                    o.write(data)
            require(not f.read(1), "end of SSH stream")
        job.result()
        if digest(dest / MATRIX) != sizes[MATRIX]["sha256"]:
            (dest / MATRIX).rename(run / "first-copy-mismatch.npy")
            fetch_matrix(ssh, cd, dest, err, sizes[MATRIX]["bytes"])
            require(digest(dest / MATRIX) == sizes[MATRIX]["sha256"], "matrix checksum")
    return meta


def execute(run, cfg, files, log):
    # Exclude concurrent leases, including the primary experiment.
    skip = {z["machine_id"] for z in vast.instances()}
    skip.update(load(p.parent / "intent.json")["machine"] for p in WORK.glob("lease-*/unreachable.json"))
    skip.update(o["machine_id"] for o in vast.get_offers() if min(o["inet_up"], o["inet_down"]) < 1300)
    print("Starting limited lease", run.name, flush=True)
    tag = "umls-" + secrets.token_hex(10)
    path = "/workspace/" + tag
    cd = "umask 077; cd " + path + " && "
    with (
        (run / "transport.log").open("xb", buffering=0) as err,
        vast.lease(run, "bioelx", seconds=LIMIT, disk=90, mem=45000, skip=skip) as ssh,
    ):
        ident = load(run / "rented.json")
        z = next(
            x for x in vast.instances() if x["id"] == ident["instance_id"] and x["label"] == ident["label"]
        )
        save(
            run / "rates.json",
            {
                k: z.get(k)
                for k in (
                    "dph_total",
                    "inet_up_cost",
                    "inet_down_cost",
                    "gpu_name",
                    "geolocation",
                    "cpu_ram",
                    "gpu_ram",
                    "cuda_max_good",
                )
            },
        )
        subprocess.run(
            ssh + ["umask 077; mkdir -m 700 " + path],
            stdin=subprocess.DEVNULL,
            stdout=err,
            stderr=err,
            timeout=30,
            check=True,
        )
        push(ssh, cd, {k: files.pop(k) for k in ["uv", "setup.sh"]}, err)
        with (
            (run / "packages.log").open("xb") as fp,
            process(
                ssh + [cd + "bash setup.sh setup"], stdin=subprocess.DEVNULL, stdout=fp, stderr=fp
            ) as setup,
        ):
            print("Isolated installation and input transfer", now(), flush=True)
            push(ssh, cd, files, err)
            print("Inputs uploaded", now(), flush=True)
            require(setup.wait(timeout=900) == 0, "setup")
        print("Starting pilot", now(), flush=True)
        meta = receive(ssh, cd, run, cfg, err)
        require(load(run / "result/pilot.json")["passed"] is True, "pilot")
        log["outputs"] = {name: x["sha256"] for name, x in meta["outputs"].items()}
        print("Worker checksums verified", now(), flush=True)


def cost(run, log):
    if (run / "rates.json").exists() and (run / "released.json").exists():
        rates = load(run / "rates.json")
        seconds = (
            datetime.fromisoformat(load(run / "released.json")["at"])
            - datetime.fromisoformat(load(run / "rented.json")["at"])
        ).total_seconds()
        ins = log["payload_bytes"] if (run / "connected.json").exists() else 0
        outs = sum(p.stat().st_size for p in (run / "result").glob("*"))
        usd = seconds * float(rates["dph_total"]) / 3600
        transfer = (ins * rates["inet_down_cost"] + outs * rates["inet_up_cost"]) / 10**9
        bill = {
            "seconds": seconds,
            "compute_estimate_usd": usd,
            "measured_payload_bytes": [ins, outs],
            "payload_estimate_usd": transfer,
            "estimate_usd": usd + transfer,
            "excluded": [
                "package downloads",
                "image",
                "transport overhead",
                "provider rounding",
                "retries",
            ],
        }
        save(run / "cost-estimate.json", bill)
        log.update(rented_gpu_cost_usd=usd + transfer, cost_kind="estimate")


def main():
    os.umask(0o077)
    run = WORK / time.strftime("lease-%Y%m%dT%H%M%SZ", time.gmtime())
    run.mkdir(mode=0o700)
    with stage(
        "gpu",
        {"run": run.name, "limit": LIMIT, "device_count": 1, "vast_helper": digest(Path(vast.__file__))},
    ) as log:
        cfg, files = make_job(run)
        log["inputs"].update(cfg["hashes"])
        log["payload_bytes"] = sum(p.stat().st_size for p in files.values())
        if "--prepare-only" in sys.argv:
            return
        require(
            sys.argv[1:] == ["--run"] and not (WORK / "gpu.json").exists(), "explicit finite run required"
        )
        try:
            execute(run, cfg, files, log)
        finally:
            cost(run, log)
        require(load(run / "released.json")["verified"], "lease")
        save(WORK / "gpu.json", {"lease": run.name, "manifest": digest(run / "result/worker.json")})


if __name__ == "__main__":
    main()
