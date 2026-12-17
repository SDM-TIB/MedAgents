"""Family and audience matched citation reassignment, deterministic expectation."""
import citations as c
from pathlib import Path
from statistics import mean
import json,random
arms={m:c.index(c.rows(Path('step5/published')/m/'responses.jsonl')) for m in c.arms}
rows=[]
for i in c.records:
 q=c.q[i];g={x['image_sha256'] for x in q['evidence']}
 others=[j for j in c.records if c.q[j]['family_id']==q['family_id'] and c.q[j]['audience']==q['audience'] and c.q[j]['seed_id']!=q['seed_id']]
 if not others:continue
 r=dict(id=i,family=q['family_id'],n=len(others))
 for m,ans in arms.items():
  def test(j):return int(g<=c.ids(c.pages(ans[j])))
  r[m]=[test(i),mean(test(j) for j in others)]
 rows.append(r)
families=sorted({x['family'] for x in rows})
by=[[x for x in rows if x['family']==f] for f in families]
print('n, families, donations',len(rows),len(by),sum(x['n'] for x in rows))
summary={}
for m in c.arms:
 rng=random.Random(20261213)
 def stats(group):
  a,b=[sum(t[m][i] for t in group)/len(group) for i in [0,1]]
  return a,b,a-b
 s=sorted(stats(sum([rng.choice(by) for _ in by],[]))[2] for i in range(10000))
 summary[m]=dict(original_matched_difference=stats(rows),ci=[s[249],s[9750]])
print(summary)
d=Path(c.sys.argv[2])
(d/'control.json').write_text(json.dumps(dict(summary=summary,items=rows),indent=2))
(d/'control-run.json').write_text(json.dumps(dict(parent='run.json',script=c.hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=c.time.time()-c.start,version='1.3',seed=20261213)))
