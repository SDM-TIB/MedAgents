"""Descriptive, deterministic audit of accepted editor pages; no model calls."""
from __future__ import annotations
import argparse, collections, hashlib, json, re, sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.record import run, sha, write

VERSION = '1.0'
SEED = '20261213'
CONDITIONS = ('neon_local_medium', 'neon_flex_medium', 'neon_flex_low', 'terra_cli_medium')
CATEGORIES = ('figure', 'table', 'neither')

class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.depth = 0; self.complete = 0; self.malformed = False
    def handle_starttag(self, tag, attrs):
        if tag.lower() == 'table':
            if self.depth: self.malformed = True
            self.depth += 1
    def handle_endtag(self, tag):
        if tag.lower() == 'table':
            if self.depth == 1: self.complete += 1
            elif not self.depth: self.malformed = True
            self.depth = max(0, self.depth - 1)

def table_counts(content):
    parser = Tables(); parser.feed(content); parser.close()
    return parser.complete, parser.malformed or parser.depth != 0

def condition(runtime):
    c = runtime.get('configuration', {}); model = c.get('model', '').lower()
    effort = c.get('thought_level', c.get('reasoning_effort', c.get('effort', ''))).lower()
    profile = runtime.get('profile')
    if model == 'gemini-4-neon' and effort == 'medium' and profile in ('A', 'B') and runtime.get('agent', {}).get('name') == 'Antigravity ACP Server': return CONDITIONS[0]
    if model == 'gemini-4-neon' and profile == 'hosted' and runtime.get('requested_upstream') == 'google-ai-studio/flex' and runtime.get('reported_provider') == 'Google AI Studio' and effort in ('medium', 'low'): return 'neon_flex_' + effort
    if model == 'gpt-6.1-terra' and effort == 'medium' and profile == 'terra' and runtime.get('cli_version'): return CONDITIONS[3]
    return None

def rank(seed, condition_name, category, image):
    return hashlib.sha256(f'{seed}\0{condition_name}\0{category}\0{image}'.encode()).hexdigest()

def collect(root):
    rows=[]; inputs=[]; errors=[]
    for path in sorted((root / 'build/page_ocr').glob('*.json')):
        inputs.append(path)
        try:
            page=json.loads(path.read_text()); key=page['image_sha256']
            if path.stem != key or not re.fullmatch('[0-9a-f]{64}', key): raise ValueError('image identity')
            run_id=page['run_id']
            if Path(run_id).name != run_id: raise ValueError('run identity')
            base=root/'runs'/run_id/key; rp=base/'runtime.json'; dp=base/'decision.json'
            inputs.extend([rp,dp]); runtime=json.loads(rp.read_text()); decision=json.loads(dp.read_text())
            kind=condition(runtime)
            if not kind: raise ValueError('unrecognized runtime')
            full, malformed=table_counts(page['content_md']); figures=page['figures']
            row=dict(image_sha256=key, page_file=str(path.relative_to(root)), runtime_file=str(rp.relative_to(root)), decision_file=str(dp.relative_to(root)), condition=kind, flags=page['flags'], source_warnings=page['source_warnings'], fallback_order=not bool(decision['order']), repaired=page.get('repaired',False), full_html_tables=full, malformed_table=malformed, figure_crops=len(figures), has_figure=bool(figures), has_table=bool(full), figures=figures)
            rows.append(row)
        except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as e:
            errors.append(dict(page_file=str(path.relative_to(root)), error=str(e)))
    return rows, inputs, errors

def summarize(rows, seed=SEED):
    result={}
    for name in CONDITIONS:
        subset=[r for r in rows if r['condition']==name]
        flag=collections.Counter(str(v) for r in subset for v in r['flags'])
        warnings=collections.Counter(str(v) for r in subset for v in r['source_warnings'])
        pools={'figure':[r for r in subset if r['has_figure']], 'table':[r for r in subset if r['has_table']], 'neither':[r for r in subset if not r['has_figure'] and not r['has_table']]}
        # Categories may overlap. Distinct pages are enforced in the stated order.
        used=set(); selections={}
        for category in CATEGORIES:
            eligible=sorted(pools[category],key=lambda r:(rank(seed,name,category,r['image_sha256']),r['image_sha256']))
            chosen=[r for r in eligible if r['image_sha256'] not in used][:2]
            used.update(r['image_sha256'] for r in chosen)
            selections[category]=dict(pool_count=len(eligible), selected=[dict(image_sha256=r['image_sha256'], rank_sha256=rank(seed,name,category,r['image_sha256'])) for r in chosen], shortage=max(0,2-len(chosen)))
        result[name]=dict(pages=len(subset),pages_with_flags=sum(bool(r['flags']) for r in subset),flag_occurrences=sum(flag.values()),flags=dict(sorted(flag.items())),fallback_order_pages=sum(r['fallback_order'] for r in subset),repaired_pages=sum(r['repaired'] for r in subset),full_html_tables=sum(r['full_html_tables'] for r in subset),pages_with_full_html_table=sum(r['has_table'] for r in subset),malformed_table_pages=sum(r['malformed_table'] for r in subset),ocr_warning_pages=sum(bool(r['source_warnings']) for r in subset),ocr_warning_occurrences=sum(warnings.values()),ocr_warnings=dict(sorted(warnings.items())),figure_crops=sum(r['figure_crops'] for r in subset),pages_with_figure_crops=sum(r['has_figure'] for r in subset),sample=selections)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--seed',default=SEED); args=parser.parse_args()
    rows, inputs, errors=collect(ROOT)
    inputs=[p for p in inputs if p.is_file()]
    with run('editor-audit', [Path(__file__), ROOT/'protocols/P1-editor-audit.md', *inputs], {'version':VERSION,'sampling_seed':args.seed,'sample_per_category':2,'category_order':list(CATEGORIES)}, models={'audit':'none'}, seed=args.seed) as folder:
        write(folder/'inventory.json',dict(rows=rows, errors=errors))
        write(folder/'summary.json',summarize(rows,args.seed))
        if errors: raise SystemExit(f'{len(errors)} pages have missing, invalid or unknown provenance; see inventory.json')
if __name__ == '__main__': main()
