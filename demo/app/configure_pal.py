"""Provision a standalone CardioCite PAL. Only non-secret resource IDs are persisted."""
import json, os, requests, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime'))
from call_contract import TOOLS,PROMPT
os.umask(0o077)
cfg=os.environ
def request(path,data=None):
    r=requests.request("GET" if data is None else "POST","https://tavusapi.com/v2/"+path,headers={"x-api-key":cfg["TAVUS_API_KEY"]},json=data,timeout=25)
    if not r.ok:
        print(path.split('/')[0],r.status_code);sys.exit(1)
    return r.json() if r.content else {}
file=Path('.local/cardiocite-pal.json')
file.parent.mkdir(exist_ok=True)
ids=json.loads(file.read_text()) if file.exists() else {}
def save(k,v):
    ids[k]=v
    file.write_text(json.dumps(ids))
for spec in TOOLS:
    if spec['name'] not in ids:
        save(spec['name'],request('tools',spec)['tool_id'])
    tool=request('tools/'+ids[spec['name']])
    print(spec['name'],tool.get('on_resolve'),tool.get('delivery'))
    assert tool['on_resolve']==spec['on_resolve']
if 'pal' not in ids:
    face=request('pals/'+cfg['TAVUS_ECHO_PAL_ID'])['default_face_id']
    save('pal',request('pals',dict(pal_name='Luna by TIB - CardioCite',default_face_id=face,pipeline_mode='full',system_prompt=PROMPT,languages=['en','de']))['pal_id'])
path='pals/'+ids['pal']
tools=[ids[s['name']] for s in TOOLS]
pal=request(path)
if not set(tools)<=set(pal.get('tool_ids') or []):
    request(path+'/tools',{'tool_ids':tools})
pal=request(path)
print(pal['pipeline_mode'],len(pal.get('tool_ids') or []),pal['system_prompt']==PROMPT)
assert pal['pipeline_mode']=='full' and set(tools)==set(pal['tool_ids']) and pal['system_prompt']==PROMPT
