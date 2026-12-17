"""Exploratory paired intervals for the complete citation-budget curves."""
import citations as c
from math import comb
from random import Random
from pathlib import Path
import json
a=[c.index(c.rows(Path('step5/published')/name/'responses.jsonl')) for name in c.arms]
families=c.fams
r=Random(20261213)
draws=[[r.randrange(len(families)) for _ in families] for i in range(10000)]
def value(i,arm,b,mode):
 g={x['image_sha256'] for x in c.q[i]['evidence']}
 cited=list(dict.fromkeys(c.images[p] for claim in a[arm][i]['claims'] for p in claim['pages']))
 if not g<=set(cited):return 0
 if mode=='prefix':return int(g<=set(cited[:b]))
 return comb(min(b,len(cited)),len(g))/comb(len(cited),len(g))
out=[]
for mode in ('prefix','expected'):
 for b in range(1,11):
  per=[[value(i,1,b,mode)-value(i,0,b,mode) for i in c.records if c.q[i]['family_id']==f] for f in families]
  totals=list(map(sum,per));sizes=list(map(len,per))
  def diff(index):return 100*sum(totals[j] for j in index)/sum(sizes[j] for j in index)
  ci=sorted(map(diff,draws))
  loo=[diff([j for j in range(len(per)) if j!=h]) for h in range(len(per))]
  row=dict(mode=mode,b=b,delta=diff(range(len(per))),lo=ci[249],hi=ci[9750],loo_min=min(loo),loo_max=max(loo))
  out.append(row);print(mode,b,*[round(x,2) for x in list(row.values())[2:]])
d=Path(c.sys.argv[2])
(d/'intervals.json').write_text(json.dumps(out,indent=2))
(d/'intervals-run.json').write_text(json.dumps(dict(parent='run.json',script=c.hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=c.time.time()-c.start,version='1.2',seed=20261213)))
