"""Public citation audit. Run with Python 3.10+ and a MedAgents checkout. No network."""
from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib,time,platform,random
start=time.time();root=Path(sys.argv[1]); hashes={}
if not __debug__:raise SystemExit('Run Python without -O so validation remains enabled.')
pinned=json.loads(Path(__file__).with_name('inputs.json').read_text())
def verify(p,b):
 key=str(p.relative_to(root))
 if key not in pinned or hashlib.sha256(b).hexdigest()!=pinned[key]:
  raise ValueError('Input differs from eef883f: '+key)
def read(path):
 b=(root/path).read_bytes()
 if not str(path).startswith('step5/s2_generation/records/'):verify(root/path,b)
 hashes[str(path)]=hashlib.sha256(b).hexdigest();return b.decode().splitlines()
def rows(p):return list(map(json.loads,read(p)))
def index(items):
 x={q['question_id']:q for q in items};assert len(x)==len(items);return x
images={r['page_id']:r['image_sha256'] for r in csv.DictReader(read('step1/s1_split_dedup/pages.tsv'),delimiter='\t')}
test=index(rows('step1/s6_question_set/test.jsonl'))
excluded=json.loads(''.join(read('step5/s1_inputs/audit.json')))['excluded']
q={i:r for i,r in test.items() if i not in excluded}
assert len(q)==112 and len(excluded)==2 and len(test)==114
def pages(record):return {p for x in record['claims'] for p in x['pages']}
def ids(p):return {images[a] for a in p}
arms=['qwen4','astra'];records={}; initial={}
private='--private' in sys.argv
for arm in arms:
 path=Path('step5/published')/arm
 ans=index(rows(path/'responses.jsonl'));score=index(rows(path/'correctness.jsonl'))
 assert ans.keys()==score.keys()==q.keys()
 if private:
  base=Path('step5/s2_generation/records')/arm
  full=index(rows(base/'responses.jsonl'));assert full.keys()==q.keys()
 for i,r in q.items():
  p=pages(ans[i]);hit=ids(p);passed=score[i]['correct']
  if private:
   assert [k['pages'] for k in full[i]['claims']]==[k['pages'] for k in ans[i]['claims']]
   events=rows(base/'traces'/(i+'.jsonl'))
   first=next(e for e in events if e['type']=='tool_result' and e['name']=='search_corpus')
   assert first['query']==r['question'] and len(first['page_ids'])==10
   assert initial.setdefault(i,first['page_ids'])==first['page_ids']
  if not r['answerable']:continue
  gold={x['page_id'] for x in r['evidence']};g=ids(gold)
  assert g and g=={x['image_sha256'] for x in r['evidence']}
  v=dict(passed=passed,coverage=g<=hit,joint=passed and g<=hit,exact=g==hit,placement=gold<=p,partial=bool(g&hit) and not g<=hit,miss=not(g&hit))
  if private:
   for k in (3,10):
    v['initial'+str(k)]=g<=ids(initial[i][:k])
   v['recovered']=not v['initial10'] and v['coverage']
   v['lost']=v['initial10'] and not v['coverage']
  records.setdefault(i,{'family':r['family_id']})[arm]=v
 print(arm,'gaps passed',sum(score[i]['correct'] for i in q if not q[i]['answerable']))
 print({k:sum(t[arm][k] for t in records.values()) for k in v})
assert len(records)==92
fams=sorted({x['family'] for x in records.values()});print('families',len(fams))
by=[[x for x in records.values() if x['family']==f] for f in fams]
def stats(rs):
 a,b=[sum(t[arm]['joint'] for t in rs) for arm in arms]
 return [100*x/len(rs) for x in (a,b,b-a)]
rng=random.Random(20261213)
vals=[stats(sum([rng.choice(by) for _ in by],[])) for _ in range(10000)]
ci=[(sorted(col)[249],sorted(col)[9750]) for col in zip(*vals)]
print('A, B, B–A',stats(list(records.values())),ci)
print('paired',Counter(tuple(t[a]['joint'] for a in arms) for t in records.values()))
if len(sys.argv)>2 and not sys.argv[2].startswith('--'):
 d=Path(sys.argv[2]);d.mkdir(exist_ok=False)
 (d/'records.json').write_text(json.dumps(records))
 (d/'run.json').write_text(json.dumps(dict(version='1.0',inputs=hashes,seconds=time.time()-start,model=None,cost=0,aborts=0,seed=20261213,replicates=10000,hardware=platform.machine(),python=sys.version,ci=ci,private=private,commit='eef883fe8c3f48c6068ef7821c21bb0b78f38c06',script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
