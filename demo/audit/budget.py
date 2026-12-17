"""Citation sensitivity v1.1. Same inputs and validation as citations.py."""
import citations as c
from math import comb
from statistics import median
import json
from pathlib import Path
out={}
for arm in c.arms:
 answers=c.index(c.rows(Path('step5/published')/arm/'responses.jsonl'))
 lengths=[];curves=[]
 for i in c.records:
  g={x['image_sha256'] for x in c.q[i]['evidence']}
  h=list(dict.fromkeys(c.images[p] for claim in answers[i]['claims'] for p in claim['pages']))
  n=len(h);t=len(g);lengths.append(n)
  curves.append([(comb(min(b,n),t)/comb(n,t) if g<=set(h) else 0,int(g<=set(h[:b]))) for b in range(1,11)])
 a=[[sum(x[j][k] for x in curves) for j in range(10)] for k in range(2)]
 out[arm]=dict(pages=dict(c.Counter(lengths)),median=median(lengths),expected=a[0],prefix=a[1])
print(json.dumps(out,indent=2))
if len(c.sys.argv)>2:
 d=Path(c.sys.argv[2])
 (d/'budget.json').write_text(json.dumps(out))
 (d/'budget-run.json').write_text(json.dumps(dict(parent='run.json',script=c.hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=c.time.time()-c.start,version='1.1',selection='exact enumeration by combination ratio',seed=None)))
