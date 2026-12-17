"""Pack only the approved guideline slice for private bucket storage."""
import argparse, hashlib, json, sqlite3, tarfile, tempfile
from pathlib import Path

def package(root, index, out):
    with tempfile.TemporaryDirectory() as work, tarfile.open(out, "x:gz", compresslevel=1) as archive:
        db = Path(work)/"corpus.sqlite"
        source = sqlite3.connect((root/"build/corpus/corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        target = sqlite3.connect(db)
        source.backup(target)
        source.close()
        target.execute("DELETE FROM page_ocr WHERE page_id NOT IN (SELECT page_id FROM pages JOIN documents USING(doc_id) WHERE type='guideline')")
        target.execute("DELETE FROM pages WHERE doc_id NOT IN (SELECT doc_id FROM documents WHERE type='guideline')")
        target.execute("DELETE FROM documents WHERE type <> 'guideline' OR type IS NULL")
        target.execute("DELETE FROM families WHERE family_id NOT IN (SELECT family_id FROM documents)")
        target.commit()
        target.execute("VACUUM")
        assets = set()
        for name, digest in target.execute("SELECT image_relpath,image_sha256 FROM pages"):
            path = (root/name).resolve()
            if not path.is_relative_to((root/"data/images").resolve()) or not path.suffix==".webp":
                raise ValueError("Unexpected image")
            if name in assets:
                continue
            archive.add(path,arcname=name)
            assets.add(name)
        target.close()
        archive.add(db,arcname="build/corpus/corpus.sqlite")
        manifest = Path(work)/"index.json"
        manifest.write_text(json.dumps({row["page_id"]:row["image_sha256"] for row in json.loads(index.read_text()).values()}))
        archive.add(manifest,arcname="build/index.json")
    print("Private pages",len(assets),"SHA-256",hashlib.file_digest(out.open("rb"),"sha256").hexdigest())

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("root","index","out"):
        parser.add_argument(arg,type=Path)
    package(**vars(parser.parse_args()))
