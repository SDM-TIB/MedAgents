"""Finite GPU leases. Do not copy the host environment to a worker."""
from pathlib import Path
import ipaddress, json, os, re, secrets, signal, socket, subprocess, tempfile, time
from contextlib import contextmanager
import requests

ROOT = Path(__file__).resolve().parents[1]
def token():
    p = ROOT.parent/'.env'
    if p.stat().st_mode & 0o077: raise PermissionError("private environment needed")
    return next(s.partition('=')[2].strip().strip('"\'') for s in p.read_text().splitlines() if s.startswith('VAST_API_KEY='))
def api(verb,path,**options):
    r=requests.request(verb,'https://console.vast.ai/api/v0/'+path,headers={'Authorization':'Bearer '+token()},timeout=(6,22),allow_redirects=False,**options)
    if not r.ok: raise RuntimeError(f"Vast {verb} {path}: HTTP {r.status_code}")
    return r.json()
def get_offers(disk=80,mem=45000,driver=13.0):
    query={'type':'on-demand','order':[['dlperf_per_dphtotal','desc']],'limit':300,'allocated_storage':disk,
           **{k:{'eq':v} for k,v in dict(verified=True,rentable=True,rented=False,num_gpus=1,hosting_type=1).items()},
           **{k:{'gte':v} for k,v in dict(compute_cap=800,reliability=.975,cpu_cores_effective=5,cpu_ram=32000,
             inet_down=450,inet_up=120,direct_port_count=1,gpu_ram=mem,cuda_max_good=driver,disk_space=disk).items()}}
    return [o for o in api('POST','bundles/',json=query)['offers'] if o['inet_down_cost']<=.015 and o['inet_up_cost']<=.015]
def instances():return api('GET','instances/')['instances']

def mark(folder,name,**v):
    obj={'at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v}
    with (folder/(name+'.json')).open('x') as out:json.dump(obj,out,indent=2)

def release(run,label,number):
    for attempt in range(12):
        try:
            active=[z for z in instances() if z.get('label')==label]
            if not active:
                if number is None and attempt<3:time.sleep(4);continue
                mark(run,'released',instance_id=number,verified=True)
                print('Release verified',number,flush=True)
                return
            if len(active)!=1 or number not in (None,active[0]['id']):raise ValueError('lease mismatch')
            number=int(active[0]['id'])
            api('DELETE',f'instances/{number}/')
        except (requests.RequestException,RuntimeError):pass
        time.sleep(3+attempt)
    raise RuntimeError('Release NOT verified')

def connect(run,key,number,label):
    start=time.monotonic()
    last=None
    while time.monotonic()-start<600:
        try:r=api('GET',f'instances/{number}/')['instances']
        except (RuntimeError,requests.RequestException):time.sleep(5);continue
        if not r:time.sleep(3);continue
        if r['label']!=label or r['id']!=number:raise ValueError('lease mismatch')
        status=r.get('actual_status')
        if last!=status:
            print('Instance',number,status,flush=True);last=status
        if status in ('exited','offline','destroyed'):raise ValueError('instance failed')
        if status=='running':
            routes=[]
            ports=(r.get('ports')or {}).get('22/tcp')
            if ports and r.get('public_ipaddr'):routes.append((r['public_ipaddr'],int(ports[0]['HostPort'])))
            if r.get('ssh_port') and re.fullmatch(r'ssh[0-9]+\.vast\.ai',r.get('ssh_host')or ''):
                routes.append((socket.gethostbyname(r['ssh_host']),int(r['ssh_port'])))
            for host,port in routes:
                if not ipaddress.ip_address(host).is_global or not 1<=port<=65535:continue
                ssh=['ssh','-T','-F','/dev/null','-p',str(port),'-i',str(key)]
                for opt in ['IdentitiesOnly=yes','IdentityAgent=none','ForwardAgent=no','ForwardX11=no','ClearAllForwardings=yes','BatchMode=yes','ConnectTimeout=7','ServerAliveInterval=20','ServerAliveCountMax=4','StrictHostKeyChecking=accept-new','UserKnownHostsFile='+str(key.parent/'known_hosts'),'LogLevel=ERROR']:ssh+=['-o',opt]
                ssh+=['root@'+host]
                try:
                    p=subprocess.run(ssh+['printf CC_READY'],capture_output=True,timeout=12,stdin=subprocess.DEVNULL)
                    if p.returncode==0 and p.stdout.endswith(b'CC_READY'):
                        mark(run,'connected',gpu=r['gpu_name'],seconds=time.monotonic()-start)
                        return ssh
                except subprocess.TimeoutExpired:pass
        time.sleep(4)
    raise RuntimeError('startup timeout')

def expire(signum, _):raise TimeoutError('worker signal '+signal.Signals(signum).name)

@contextmanager
def lease(run,job,seconds=10800,disk=90,mem=45000,skip=()):
    if not 60<=seconds<=21600 or not re.fullmatch('[a-z0-9-]+',job):raise ValueError('job scope')
    label='cc-'+job+'-'+secrets.token_hex(6)
    credit=float(api('GET','users/current/')['credit'])
    offers=[o for o in get_offers(disk,mem) if o['machine_id'] not in skip and o['dph_total']<1.6
            and o['geolocation'].split(', ')[-1] in 'AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split()
            and o['dph_total']*seconds/3600+35*o['inet_down_cost']+5*o['inet_up_cost']<credit]
    if not offers:raise RuntimeError('no eligible single-GPU offer')
    o=max(offers,key=lambda v:v['dlperf_per_dphtotal'])
    image='pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime'
    mark(run,'intent',label=label,offer=o['id'],machine=o['machine_id'],gpu=o['gpu_name'],image=image,limit_seconds=seconds,disk_gb=disk)
    with tempfile.TemporaryDirectory(prefix='cc-key-') as tmp:
        key=Path(tmp)/'key'
        subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-C','cc-ephemeral','-f',str(key)],check=True)
        pub=key.with_suffix('.pub').read_text().strip()
        spec=dict(client_id='me',image=image,disk=disk,label=label,runtype='ssh_direc ssh_proxy',target_state='running',cancel_unavail=True,env={},
                  onstart="mkdir -p /root/.ssh && chmod 700 /root/.ssh && echo '"+pub+"' >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys")
        cid=None
        old={s:signal.signal(s,expire)for s in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT,signal.SIGHUP)}
        signal.alarm(seconds)
        try:
            res=api('PUT',f"asks/{int(o['id'])}/",json=spec)
            if not res.get('success') or type(res.get('new_contract'))!=int:raise RuntimeError('lease not accepted')
            cid=res['new_contract']
            mark(run,'rented',instance_id=cid,label=label)
            try:api('POST',f'instances/{cid}/ssh/',json={'ssh_key':pub})
            except (RuntimeError,requests.RequestException):pass
            yield connect(run,key,cid,label)
        finally:
            signal.alarm(0)
            for s in old:signal.signal(s,signal.SIG_IGN)
            try:release(run,label,cid)
            finally:
                for s,f in old.items():signal.signal(s,f)
