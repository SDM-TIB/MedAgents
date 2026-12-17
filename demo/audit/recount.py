"""Recount Figure 1 and the alternative-page sensitivity analysis."""
from pathlib import Path
import csv,sys
def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
p=Path(__file__).parent
a=read(p/'BRINK-3017.csv')
assert len(a)==10 and len(set((v['audience'],v['config']) for v in a))==10
for v in a:print(v['audience'],v['config'],sum(int(v[k]) for k in ['blood_creatinine','eGFR','electrolytes','ACR']))
x={r['seed']:r for r in read(sys.argv[1])};assert len(x)==46
def count():
 for m in 'AB':
  y=[int(v[m+'_expert'])+int(v[m+'_patient']) for v in x.values()]
  print(m,'prompts',sum(y),'pairs',y.count(2))
count()
for r in read(p/'alternatives.csv'):
 k=r['config']+'_'+r['audience'];s=r['seed'];assert x[s][k]==r['strict']
 x[s][k]=r['either']
count()
