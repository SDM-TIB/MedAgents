"""Public paired reader analysis v3. Adds equal family weights and both-wording coverage."""
from pathlib import Path
import json, csv, random, hashlib, time
from collections import defaultdict
import citations as c
root=Path(c.sys.argv[2])
answers={a:c.index(c.rows(Path('step5/published')/a/'responses.jsonl')) for a in c.arms}
rank={};groups=defaultdict(list)
for i in c.records:
 q=c.q[i];g={x['image_sha256'] for x in q['evidence']}
 groups[q['seed_id']].append(i)
 for a in c.arms:
  h=list(dict.fromkeys(c.images[p] for claim in answers[a][i]['claims'] for p in claim['pages']))
  rank[i,a]=max((h.index(t)+1 if t in h else 11 for t in g))
for i,j in groups.values():
 assert c.q[i]['family_id']==c.q[j]['family_id'] and c.q[i]['audience']!=c.q[j]['audience']
 assert {x['image_sha256'] for x in c.q[i]['evidence']}=={x['image_sha256'] for x in c.q[j]['evidence']}
assert len(groups)==46
families=[[i for i in c.records if c.q[i]['family_id']==f] for f in c.fams]
print('family sizes',list(map(len,families)))
rng=random.Random(20261213)
draws=[[rng.randrange(len(families)) for _ in families] for j in range(10000)]
out=[]
for k in range(1,11):
 for unit in ['wording','pair','family']:
  rates=[]
  for fam in families:
   successes=[sum(all(rank[i,a]<=k for i in g) for g in groups.values() if g[0] in fam) if unit=='pair' else sum(rank[i,a]<=k for i in fam) for a in c.arms]
   n=len(fam)//2 if unit=='pair' else len(fam)
   rates.append([*(x/n for x in successes),1] if unit=='family' else [*successes,n])
  def estimate(d):
   A,B,N=map(sum,zip(*(rates[j] for j in d)))
   return [100*A/N,100*B/N,100*(B-A)/N]
  x=estimate(range(len(families)))
  ds=sorted(estimate(d)[2] for d in draws)
  row=dict(k=k,unit=unit,A=x[0],B=x[1],delta_B_A=x[2],lo=ds[249],hi=ds[9750])
  if k in (1,2,3,10):print(k,unit,*[round(v,2) for v in x+[ds[249],ds[9750]]])
  out.append(row)
with (root/'weighting.csv').open('x') as h:
 w=csv.DictWriter(h,fieldnames=out[0]);w.writeheader();w.writerows(out)
(root/'weighting-run.json').write_text(json.dumps(dict(parent='run.json',version=3,seed=20261213,replicates=10000,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.time()-c.start)))
# Keep the entire set, ordered by family size, family identifier, then seed.
cells=[]
for fam in sorted(families,key=lambda x:(-len(x),c.q[x[0]]['family_id'])):
 for seed,ids in sorted(groups.items()):
  if ids[0] not in fam:continue
  r=dict(family=c.q[ids[0]]['family_id'],seed=seed)
  for m,a in zip('AB',c.arms):
   for i in ids:r[m+'_'+c.q[i]['audience']]=int(rank[i,a]<=2)
  cells.append(r)
assert len(cells)==46
for m in 'AB':
 vals=[r[m+'_expert']+r[m+'_patient'] for r in cells]
 assert sum(vals)==round(out[3][m]*.92) and vals.count(2)==round(out[4][m]*.46)
 print(m,'both / one / neither',*[vals.count(n) for n in [2,1,0]])
with (root/'heatmap.csv').open('x') as h:
 w=csv.DictWriter(h,fieldnames=cells[0]);w.writeheader();w.writerows(cells)
