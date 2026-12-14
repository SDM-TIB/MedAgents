"""Create a static, local print companion to a generated review instrument."""
import argparse
import base64
import html
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from . import FIELDS, render

ID = re.compile(r'[0-9a-f]{24}\Z')
LABEL = re.compile(r'P[1-9][0-9]*\Z')
ATOM = re.compile(r'C[1-9][0-9]*\.[1-9][0-9]*\Z')
# Conservative screening cannot detect all indirect disclosures in source text or images.
IDENTITY = re.compile(r'(?i)\b(?:qwen|inkling|lfm[0-9]|gpt[- ]?\d|gemini|gemma|openai|anthropic|model[_ -]?(?:id|family|revision)|generator|harness|restricted[_-](?:key|cases))\b|(?:https?://|file://|(?:^|\s)/(?:home|opt|tmp|data|runs|build)/|[A-Za-z]:\\\\)')


def fail(message):
    raise ValueError(message)


def text(value):
    if not isinstance(value, str) or IDENTITY.search(value):
        fail('Invalid text or possible identity/path disclosure')
    return html.escape(value, quote=True).replace('\n', '<br>')


def keys(obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        fail('Unexpected packet fields')


def render_print(data):
    keys(data, ('packet', 'mode', 'cases', 'images', 'fields'))
    if not isinstance(data['packet'], str) or not ID.fullmatch(data['packet']) or data['fields'] != FIELDS:
        fail('Invalid packet identity or fields')
    if data['mode'] not in ('clinical', 'expert', 'patient') or not isinstance(data['cases'], list) or not data['cases']:
        fail('Invalid packet mode or cases')
    if not isinstance(data['images'], dict):
        fail('Invalid images')
    images = {}
    for key, value in data['images'].items():
        if not isinstance(key, str) or not ID.fullmatch(key) or not isinstance(value, str):
            fail('Invalid image')
        match = re.fullmatch(r'data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)', value)
        if not match:
            fail('Invalid embedded image')
        try:
            raw = base64.b64decode(match[2], validate=True)
        except ValueError:
            fail('Invalid image encoding')
        if not raw or hashlib.sha256(raw).hexdigest()[:24] != key:
            fail('Image digest mismatch')
        images[key] = value
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src &apos;none&apos;; img-src data:; style-src &apos;unsafe-inline&apos;; base-uri &apos;none&apos;"><title>Independent clinical review</title><style>body{font:11pt/1.5 -apple-system,BlinkMacSystemFont,Arial,sans-serif;color:#17212b;max-width:900px;margin:2em auto}h1,h2{line-height:1.2}section.case{break-before:page}img{max-width:100%;height:auto}figure{margin:1em 0;break-inside:avoid}p{overflow-wrap:anywhere}@media print{body{margin:0}figure{break-inside:avoid}}</style></head><body><h1>Independent review</h1><p>Research only. Use this print companion with the matching offline review form to record and export ratings. Review independently. Do not infer the source system. Do not use for clinical decisions.</p><p>Check whether the reference and decision fit the question and original images. Assess accuracy, omissions, potential harm and suitability for the intended reader. Check each proposition only against its cited pages, including headings, units, populations, footnotes, colors and arrows. Record uncertainty and missing or unreadable evidence in the form. For supported or contradicted propositions, mark the relevant original image regions in the form. A reference region alone does not establish support.</p><p>For paired responses, assess clarity and suitability for the stated reader; choose a tie or unassessable where appropriate. Distribution requires institutional ethics, consent, data protection and image rights clearance.</p>']
    seen = set()
    used = set()
    for n, c in enumerate(data['cases'], 1):
        expected = ('id','question','audience','reference','criteria','pages','status','claims','atoms','answer') if data['mode'] == 'clinical' else ('id','question','audience','A','B')
        keys(c, expected)
        if not isinstance(c['id'], str) or not ID.fullmatch(c['id']) or c['id'] in seen or c['audience'] not in ('expert','patient'):
            fail('Invalid case identity')
        seen.add(c['id'])
        out.append(f'<section class="case"><h2>Case {n}</h2><p><strong>Question:</strong> {text(c["question"])}</p><p><strong>Intended reader:</strong> {text(c["audience"])}</p>')
        if data['mode'] != 'clinical':
            for k in ('A','B'):
                out.append(f'<h3>Response {k}</h3><p>{text(c[k])}</p>')
        else:
            if c['status'] not in ('answered','insufficient','unavailable') or not isinstance(c['criteria'], list) or not isinstance(c['pages'], list):
                fail('Invalid clinical case')
            out.append(f'<p><strong>Status:</strong> {text(c["status"])}</p><h3>Response</h3><p>{text(c["answer"]) if c["answer"] is not None else "Unavailable"}</p><h3>Reference and criteria</h3><p>{text(c["reference"]) if c["reference"] is not None else "No substantive answer expected."}</p>')
            out.extend('<p>• '+text(v)+'</p>' for v in c['criteria'])
            labels = set()
            for page in c['pages']:
                keys(page, ('label','asset','width','height','reference_boxes'))
                label, asset = page['label'], page['asset']
                if not isinstance(label,str) or not LABEL.fullmatch(label) or label in labels or asset not in images or type(page['width']) is not int or type(page['height']) is not int or min(page['width'],page['height']) <= 0 or not isinstance(page['reference_boxes'],list):
                    fail('Invalid page')
                labels.add(label); used.add(asset)
                for box in page['reference_boxes']:
                    if not isinstance(box,list) or len(box)!=4 or any(type(x) is not int for x in box) or not (0 <= box[0] < box[2] <= page['width'] and 0 <= box[1] < box[3] <= page['height']):
                        fail('Invalid reference box')
                out.append(f'<figure><figcaption>Original page {label} · {page["width"]} × {page["height"]} pixels</figcaption><img src="{images[asset]}" alt="Original page {label}"></figure>')
            for group in ('claims','atoms'):
                if not isinstance(c[group],list): fail('Invalid statements')
                out.append('<h3>'+('Submitted statements' if group=='claims' else 'Atomic propositions')+'</h3>')
                for i,item in enumerate(c[group],1):
                    keys(item, ('text','pages','unknown_pages','id') if group=='atoms' else ('text','pages','unknown_pages'))
                    if not isinstance(item['pages'],list) or any(p not in labels for p in item['pages']) or type(item['unknown_pages']) is not int or item['unknown_pages'] < 0: fail('Invalid citations')
                    ident = item['id'] if group=='atoms' else f'C{i}'
                    if group=='atoms' and (not isinstance(ident,str) or not ATOM.fullmatch(ident)): fail('Invalid proposition ID')
                    out.append(f'<p><strong>{ident}</strong> {text(item["text"])}<br>Cited pages: {", ".join(item["pages"]) or "none"}; unavailable citations: {item["unknown_pages"]}</p>')
        out.append('</section>')
    if used != set(images): fail('Unexpected embedded images')
    return ''.join(out)+'</body></html>'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('instrument', type=Path, help='Private packet review.html')
    args=p.parse_args()
    path=args.instrument
    if path.name != 'review.html' or path.is_symlink() or not path.is_file() or path.parent.is_symlink(): fail('Expected a local review.html in a private directory')
    directory=path.parent.resolve()
    s=directory.stat()
    if s.st_uid != os.getuid() or stat.S_IMODE(s.st_mode) & 0o077: fail('Packet directory must be owner-only')
    source=path.read_text(encoding='utf-8')
    marker='<script type="application/json" id="packet">'
    if source.count(marker)!=1: fail('Invalid instrument')
    payload=source.split(marker,1)[1].split('</script>',1)[0]
    data=json.loads(payload)
    if render(data)!=source: fail('Instrument differs from the current generated template')
    result=render_print(data)
    target=directory/'print.html'
    fd=os.open(target, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(result)
    print(target)

if __name__ == '__main__': main()
