"""Recompute paired coverage from the public MedAgents checkout. Python >=3.10, standard library."""
from collections import defaultdict, Counter
from pathlib import Path
import json, csv, hashlib, random, platform, sys, time
start=time.time()
root=Path(sys.argv[1])
hashes={}
if not __debug__:raise SystemExit('Run Python without -O so validation remains enabled.')
pinned=json.loads(Path(__file__).with_name('inputs.json').read_text())
def verify(p,b):
 key=str(p.relative_to(root))
 if key not in pinned or hashlib.sha256(b).hexdigest()!=pinned[key]:
  raise ValueError('Input differs from eef883f: '+key)
def read(path):
 b=path.read_bytes();verify(path,b)
 hashes[str(path.relative_to(root))]=hashlib.sha256(b).hexdigest()
 return b.decode().splitlines()
def rows(p):return list(map(json.loads,read(p)))
qdir=root/'step1/s6_question_set'
dev=rows(qdir/'dev.jsonl')
q={x['question_id']:x for x in dev if x['answerable']}
groups=defaultdict(dict)
for i,x in q.items():groups[x['seed_id']][x['audience']]=i
assert len(dev)==102 and len(q)==82 and len(groups)==41
regions=defaultdict(set)
for x in csv.DictReader(read(qdir/'evidence.tsv'),delimiter='\t'):
 if x['question_id'] in q:regions[x['question_id']].add((x['image_sha256'],x['page_id'],x['box'],x['kind']))
keys=sorted(groups)
for s in keys:
 e,p=[groups[s][a] for a in ('expert','patient')]
 assert regions[e] and regions[e]==regions[p] and q[e]['family_id']==q[p]['family_id']
gold={i:{x[0] for x in regions[i]} for i in q}
methods=['bm25_page','dense_page','dense_image','late_chunk','late_page','late_image']
ranks={}
for x in rows(root/'step2/published/search-evaluate-20261214T030037Z-ec0caf13/responses.jsonl'):
 i,m=x['question_id'],x['method']
 if i not in q or m not in methods:continue
 assert (i,m) not in ranks
 hits=[h['image_sha256'] for h in x['hits'][:10]]
 assert len(set(hits))==10
 ranks[i,m]=[hits.index(h)+1 if h in hits else 11 for h in sorted(gold[i])]
 assert sorted(ranks[i,m])==sorted(min(11,n or 11) for n in x['metrics']['all']['ranks'])
assert len(ranks)==82*6
families=sorted({x['family_id'] for x in q.values()})
assert len(families)==8
data=[]
for s in keys:
 e,p=[groups[s][a] for a in ('expert','patient')]
 data.append(dict(pair=s,family=families.index(q[e]['family_id'])+1,r={m:[ranks[e,m],ranks[p,m]] for m in methods}))
def counts(m,k,subset):
 return Counter(tuple(max(x)<=k for x in t['r'][m]) for t in subset)
out={}
for m in methods:
 out[m]={}
 for k in range(1,11):
  ct=counts(m,k,data)
  out[m][k]=[ct[b] for b in [(1,1),(1,0),(0,1),(0,0)]]
print(json.dumps({m:out[m][10] for m in methods}))
print('by depth',out['late_image'])
print('regions',sum(len(regions[g['expert']]) for g in groups.values()),'unique images',len(set.union(*gold.values())))
def stats(sub):
 good=lambda t,m:all(max(r)<=10 for r in t['r'][m])
 c=counts('late_image',10,sub)
 return [100*v/len(sub) for v in (c[1,1],c[1,0]-c[0,1],sum(good(t,'late_image')-good(t,'late_page') for t in sub))]
rng=random.Random(20261213)
by=[[t for t in data if t['family']==i] for i in range(1,9)]
samples=[stats(sum([rng.choice(by) for _ in by],[])) for _ in range(10000)]
ci=[(sorted(a)[249],sorted(a)[9750]) for a in zip(*samples)]
print('both %, expert minus patient pp, image minus text pp',stats(data),ci)
print('leave-one-family-out',[round(stats([t for t in data if t['family']!=i])[0],2) for i in range(1,9)])
print('discordant',[(t['pair'],t['family'],t['r']['late_image']) for t in data if max(sum(t['r']['late_image'],[]))>10])
print('all regions',sum(len(r) for r in regions.values()))
print('transitions',Counter((all(max(r)<=10 for r in t['r']['late_page']),all(max(r)<=10 for r in t['r']['late_image'])) for t in data))
print('pair sizes',Counter(len(gold[g['expert']]) for g in groups.values()))
if len(sys.argv)>2:
 d=Path(sys.argv[2]);d.mkdir(exist_ok=False)
 (d/'pairs.json').write_text(json.dumps(data))
 (d/'counts.json').write_text(json.dumps(out))
 (d/'run.json').write_text(json.dumps(dict(version='2.0',inputs=hashes,seconds=time.time()-start,model=None,cost=0,aborts=0,seed=20261213,replicates=10000,hardware=platform.machine(),python=sys.version,ci=ci,commit='eef883fe8c3f48c6068ef7821c21bb0b78f38c06',script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
