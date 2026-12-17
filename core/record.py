"""Immutable local run records. Only explicit inputs and whitelisted platform data."""
import hashlib, json, os, platform, secrets, subprocess,time,sys
from datetime import datetime,timezone
from pathlib import Path
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def write(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2);f.write('\n')
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def hashes(paths):return {os.path.relpath(f,ROOT):sha(f)for f in paths}
@contextmanager
def run(tag,inputs,params,models=None,seed=20261213):
    if not tag.replace('-','').isalnum():raise ValueError(tag)
    folder=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+tag+'-'+secrets.token_hex(5))
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    print(folder.relative_to(ROOT),flush=True)
    t=time.monotonic()
    meta=dict(version='cc-1',run_id=folder.name,started=now(),commit=git('rev-parse','HEAD'),
              platform=platform.platform(),python=platform.python_version(),seed=seed,models=models or {},
              parameters=params,inputs_sha256=hashes([Path(__file__),*inputs]),abort=None)
    write(folder/'start.json',meta)
    try:yield folder
    except BaseException as e:
        meta['abort']=type(e).__name__
        raise
    finally:
        meta.update(finished=now(),seconds=time.monotonic()-t,outputs_sha256={str(x.relative_to(folder)):sha(x)for x in sorted(folder.rglob('*'))if x.is_file()and not x.is_symlink()})
        write(folder/'manifest.json',meta)
