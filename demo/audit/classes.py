"""Recount the derived binary indicators supplied with the audit kit."""
from pathlib import Path
import csv
rows=list(csv.DictReader(Path(__file__).with_name('classes.csv').open()))
if len(rows)!=55 or len({(r['seed'],r['condition']) for r in rows})!=55:raise ValueError('Incomplete table')
keys={r['seed'] for r in rows}
for m in ['L1','L2','L3','A','B']:
 sub=[r for r in rows if r['condition']==m]
 if len(keys)!=11 or {r['seed'] for r in sub}!=keys:raise ValueError('Missing questions')
 flags=[(int(r['first_matches']),int(r['no_other_class_and_matches'])) for r in sub]
 if not set(flags)<={(1,1),(1,0),(0,0)}:raise ValueError('Invalid flags')
 print(m,'first class, no other class',*map(sum,zip(*flags)))
