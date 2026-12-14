"""Run one channel on all distinct images, with bounded lease and verified resume."""
from pathlib import Path
import shutil,argparse,base64,json,re,subprocess,sys,tarfile,os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from infra.record import run,sha,write
from infra.vast import lease
HERE=Path(__file__).resolve().parent
models=json.loads((HERE/'models.json').read_text())

def inventory():
    inputs={}
    for p in sorted((ROOT/'data/images').glob('*.webp')):inputs.setdefault(sha(p),p)
    if len(inputs)!=2392:raise ValueError(f'Unexpected image count {len(inputs)}')
    return inputs
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('channel',choices=['miner','paddle','chandra'])
    parser.add_argument('--limit',type=int)
    parser.add_argument('--seconds',type=int,default=10800)
    parser.add_argument('--skip',type=int,nargs='*',default=[])
    args=parser.parse_args()
    files=inventory()
    storage=ROOT/'build/ocr'/args.channel
    storage.mkdir(mode=0o700,parents=True,exist_ok=True)
    todo={k:files[k]for k in sorted(files) if not (storage/(k+'.json')).exists()}
    if args.limit:todo=dict(list(todo.items())[:args.limit])
    if not todo: print('Nothing pending');return
    send=[HERE/x for x in ('setup_ocr.sh','gpu_ocr.py','models.json')]
    send.append(Path(shutil.which("uv")).resolve())
    params=vars(args)
    with run('ocr-'+args.channel,[__file__,ROOT/'infra/vast.py',*send],params,{k:models[k]for k in [args.channel]+(['layout']if args.channel=='paddle' else [])}) as folder:
        write(folder/'images.json',{k:p.name for k,p in todo.items()})
        with lease(folder,'ocr-'+args.channel,args.seconds,skip=args.skip) as ssh:
            with (folder/'worker.log').open('xb') as log:
                with subprocess.Popen(ssh+['umask 077; mkdir -p /workspace/cc/images && cd /workspace/cc && tar -xf -'],stdin=subprocess.PIPE,stdout=log,stderr=log) as proc:
                    with tarfile.open(fileobj=proc.stdin,mode='w|') as arch:
                        for f in send:arch.add(f,arcname="uv" if f==send[-1] else f.name)
                        for k,p in todo.items():arch.add(p,arcname='images/'+k+'.webp')
                    proc.stdin.close()
                    if proc.wait():raise RuntimeError('upload failed')
                print('Sent',len(todo),'images',flush=True)
                cmd='cd /workspace/cc && bash setup_ocr.sh '+args.channel
                proc=subprocess.Popen(ssh+[cmd],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                try:
                    with (folder/'raw.jsonl').open('xb') as raw:
                        for line in proc.stdout:
                            if not line.startswith(b'CC_ROW '):
                                log.write(line);log.flush()
                                if line.startswith((b'CC batch',b'CC device')):print(line.decode().strip(),flush=True)
                                continue
                            data=base64.b64decode(line.split()[1],validate=True)
                            row=json.loads(data)
                            k=row['image_sha256']
                            if row['model']!=args.channel or k not in todo:raise ValueError('unexpected worker row')
                            raw.write(data+b'\n');raw.flush()
                            row.update(run_id=folder.name,revision=models[args.channel][1])
                            write(storage/(k+'.json'),row)
                            del todo[k]
                    if proc.wait()or todo:raise RuntimeError(f'{len(todo)} missing results, see worker.log')
                finally:
                    if proc.poll() is None:proc.kill();proc.wait()
if __name__=='__main__':main()
