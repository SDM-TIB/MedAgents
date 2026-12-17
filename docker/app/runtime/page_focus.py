"""Conservative image alignment for exact, already verified page quotations."""
from functools import lru_cache
import re
import subprocess, hashlib, zipfile, json
from pathlib import Path
from PIL import Image

def words(text):
    return re.findall(r"\w+|[<>≤≥±%]", text.casefold())

@lru_cache(maxsize=32)
def read_page(path):
    with Image.open(path) as image:
        width, height = image.size
    result = subprocess.run(["tesseract", str(path), "stdout", "-l", "eng", "tsv"],
                            capture_output=True, timeout=9, check=True)
    tokens = []
    for line in result.stdout.decode().splitlines()[1:]:
        cols = line.split("\t", 11)
        if len(cols) != 12 or cols[0] != "5":
            continue
        x,y,w,h = map(int,cols[6:10])
        for token in words(cols[11]):
            tokens.append((token,cols[2:5],x/width,y/height,(x+w)/width,(y+h)/height))
    return tokens

def locate(path, quote):
    if not quote:
        return None
    import html
    # Recommendation tables often OCR the class and evidence in a different
    # order. Locate the statement cell only, leaving adjacent grades unmarked.
    cells = re.findall(r"<td[^>]*>(.*?)</td>",quote,re.I|re.S)
    prose = [v for v in cells if len(words(v))>=6]
    if len(prose)==1:
        quote = prose[0]
    quote = re.sub(r"<sup>[0-9, .–-]+</sup>", "", quote)
    quote = html.unescape(re.sub(r"</?[a-zA-Z][^>]*>", " ", quote))
    target = words(quote)
    if not 5 <= len(target) <= 90:
        return None
    index = Path("/app/build/locations.zip")
    if index.exists():
        try:
            with zipfile.ZipFile(index) as archive:
                tokens = json.loads(archive.read(hashlib.sha256(path.read_bytes()).hexdigest()))
            keys = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in target]
            region = align(tokens, keys, target, exact=True) or align(tokens, keys, target)
            if region:
                return region
        except (KeyError, OSError, ValueError, zipfile.BadZipFile):
            pass
    try:
        return align(read_page(path), target)
    except (OSError,ValueError,subprocess.SubprocessError):
        return None

def align(tokens, target, original=None, *, exact=False):
    text = [t[0] for t in tokens]
    hits = [i for i,t in enumerate(text) if t==target[0] and text[i:i+len(target)]==target]
    if not exact and not hits and len(target)>=9:
        # A unique verbatim anchor localizes the passage despite OCR errors
        # elsewhere in the row. Reject ambiguous or disjoint matches.
        anchors=[]
        span = 8
        for i in range(len(target)-span+1):
            segment=target[i:i+span]
            found=[j for j,t in enumerate(text) if t==segment[0] and text[j:j+span]==segment]
            if len(found)==1:
                anchors.append(found[0])
        if not anchors or max(anchors)-min(anchors)>len(target)+5:
            return None
        # Mark only a contiguous matching run, never intervening words.
        runs = []
        for j in sorted(set(anchors)):
            if not runs or runs[-1][1] != j+span-1:
                runs.append([j,j+span])
            else:
                runs[-1][1] += 1
        a,b = max(runs,key=lambda pair: pair[1]-pair[0])
        # Do not lose a qualifier, threshold or class at a broken line.
        literal = original or target
        if b-a < .60*len(target):
            return None
        starts = [i for i in range(len(target)-(b-a)+1) if target[i:i+b-a]==text[a:b]]
        if len(starts)!=1:
            return None
        start = starts[0]
        outside = literal[:start]+literal[start+b-a:]
        critical = set("not no never neither nor must should may can cannot recommended indicated without except unless avoid only less more before after contraindicated class level ii iii iia iib nicht kein keine ohne nur darf muss soll".split())
        if any(t in critical or re.search(r"[0-9<>≤≥±%]",t) for t in outside):
            return None
        if a and text[a-1] in critical | {hashlib.sha256(t.encode()).hexdigest()[:16] for t in critical}:
            return None
        hits=[a]
        target=text[a:b]
    if len(hits)!=1:
        return None
    match=tokens[hits[0]:hits[0]+len(target)]
    if not all(t[1][:-1]==match[0][1][:-1] for t in match):
        if not exact:
            return None
        # A superscript can split the last line into a new PDF block.
        # Only accept a direct continuation inside the same column.
        for prev,cur in zip(match,match[1:]):
            if prev[1][:-1]!=cur[1][:-1]:
                if abs(cur[2]-match[0][2])>.025 or not 0 < cur[3]-prev[3] < .035:
                    return None
    left,top,right,bottom = (fn(t[k] for t in match) for k,fn in enumerate((min,min,max,max),2))
    if not (0<=left<right<=1 and 0<=top<bottom<=1 and bottom-top<.32):
        return None
    lines = {}
    for _,line,x,y,r,b in match:
        box = lines.setdefault(tuple(line),[x,y,r,b])
        box[:] = min(box[0],x),min(box[1],y),max(box[2],r),max(box[3],b)
    return [[x,y,r-x,b-y] for x,y,r,b in lines.values()]

def repeated_quote(path, quotes):
    """Check all words again on this image. Never transfer another page's coordinates."""
    try:
        with zipfile.ZipFile('/app/build/locations.zip') as archive:
            tokens = json.loads(archive.read(hashlib.sha256(path.read_bytes()).hexdigest()))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None
    matches = []
    for quote in set(quotes):
        if not quote or "<" in quote or "|" in quote:
            continue
        literal = words(quote)
        if not 10 <= len(literal) <= 90:
            continue
        keys = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in literal]
        boxes = align(tokens, keys, literal, exact=True)
        if boxes:
            matches.append(boxes)
    return matches[0] if len(matches)==1 else None


def focus_spec(path, note, target, alternatives=()):
    """Only allow focus on a named region detected on this exact image."""
    regions = []
    try:
        with zipfile.ZipFile('/app/build/regions.zip') as archive:
            regions = json.loads(archive.read(hashlib.sha256(path.read_bytes()).hexdigest()))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        pass
    chosen = [i for i,r in enumerate(regions) if r['label'].casefold()==target.get('label','').casefold()]
    index = chosen[0] if len(chosen)==1 else None
    col = target.get('column')
    if index is None or type(col)!=int or not 1<=col<=len(regions[index]['columns']):
        col = None
    return dict(marks=locate(path,note.get('quote')) or (repeated_quote(path, alternatives) if alternatives else None) or [], regions=regions,
                selected=index, column=col)
