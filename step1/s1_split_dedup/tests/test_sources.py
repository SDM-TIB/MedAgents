"""Registry and recovery checks. All private examples and HTTPS responses are synthetic."""

import gzip
import hashlib
import io
import json
import socket
import ssl
import stat
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from step1.s1_split_dedup.lib import sources as src


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj).encode() + b"\n"


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "input"
    pdf = b"%PDF-synthetic"
    doc = sha(pdf)
    pid = doc + "_p0001"
    key = "example_" + doc[:12]
    artifact = f"3_page_transcriptions/data/{key}/page_0001.md"
    transcript = b""
    manifest = {
        "pages": [
            {
                "document_id": doc,
                "document_key": key,
                "page_number": 1,
                "page_id": pid,
                "artifact_path": artifact,
                "artifact_sha256": sha(transcript),
                "input_bytes": 0,
            }
        ]
    }
    contents = {
        "pdf:" + doc: pdf,
        "webp:" + pid: b"synthetic-webp",
        "transcript:" + pid: transcript,
        "ocr:manifest": encoded(manifest),
        "ocr:index": encoded({"id": pid, "doc": doc, "page": 1}),
        "ocr:gzip": gzip.compress(
            encoded({"pageId": pid, "document": {"key": doc}, "pageNumber": 1}), mtime=0
        ),
        "aux:diagram-script": b"raise AssertionError()",
    }
    entries = {k: src.Asset(k, len(v), sha(v)) for k, v in contents.items()}
    files = {}
    for k, item in entries.items():
        path = root / ("ocr/" + artifact if item.kind == "transcript" else item.relative({}))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents[k])
        files[k] = path
    return SimpleNamespace(root=root, entries=entries, files=files, pid=pid, doc=doc)


def test_public_registry_and_catalog():
    entries = src.registry()
    result = src.catalog_check(entries)
    assert result["source_counts"] == {
        "pdf": 204,
        "webp": 2780,
        "transcript": 2780,
        "svg": 77,
        "ocr": 3,
        "aux": 4,
    }
    assert result["target_documents"] == result["target_documents_blocked"] == 230
    assert (result["target_pages"], result["unique_webp"], result["families"]) == (2415, 2392, 40)
    assert result["empty_transcripts"] == 14
    assert result["source_files"] == 5848 and result["source_bytes"] == 822644209
    assert "/" not in src.REGISTRY.read_text()
    assert all(r.sha == r.name for r in entries.values() if r.kind == "pdf")


def test_registry_edit_refused(tmp_path, monkeypatch):
    draft = tmp_path / "sources.tsv"
    draft.write_bytes(src.REGISTRY.read_bytes().replace(b"blocked", b"released", 1))
    monkeypatch.setattr(src, "REGISTRY", draft)
    with pytest.raises(src.CheckError, match="Unrecognized"):
        src.registry()


def test_catalog_identity_mismatch(monkeypatch):
    old_rows = src._rows

    def changed(name):
        rows = old_rows(name)
        if name == "pages.tsv":
            rows[0]["image_sha256"] = "0" * 64
        return rows

    monkeypatch.setattr(src, "_rows", changed)
    with pytest.raises(src.CheckError, match="page or image"):
        src.catalog_check(src.registry())


def test_complete_local_round_trip(tmp_path, bundle):
    dest = tmp_path / "recovered"
    link = tmp_path / "operator-link"
    link.symlink_to(bundle.root, target_is_directory=True)
    assert src.restore(dest, bundle.entries, local=link) == {"verified": 7, "recovered_by": {"local": 7}}
    assert src.verify(dest, bundle.entries) == 7
    assert stat.S_IMODE(dest.stat().st_mode) == 0o700
    for original in bundle.files.values():
        copied = dest / original.relative_to(bundle.root)
        assert not copied.samefile(original)
        assert copied.read_bytes() == original.read_bytes()
        assert stat.S_IMODE(copied.stat().st_mode) == 0o600
    (dest / "unexpected").touch()
    with pytest.raises(src.CheckError, match="Unexpected"):
        src.verify(dest, bundle.entries)


@pytest.mark.parametrize("kind", ["pdf", "webp", "transcript", "ocr"])
def test_corrupt_content_aborts_and_cleans(tmp_path, bundle, kind):
    key = next(k for k in bundle.files if k.startswith(kind + ":"))
    file = bundle.files[key]
    file.write_bytes(b"X" * max(1, file.stat().st_size))
    dest = tmp_path / "failed"
    with pytest.raises(src.CheckError, match=key):
        src.restore(dest, bundle.entries, bundle.root)
    assert not dest.exists()
    assert file.read_bytes().startswith(b"X")


def test_fresh_destination_and_symlinks(tmp_path, bundle):
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "keep").touch()
    for dest in (prior, bundle.root / "new"):
        with pytest.raises(src.CheckError):
            src.restore(dest, bundle.entries, bundle.root)
    assert (prior / "keep").exists()
    file = bundle.files["pdf:" + bundle.doc]
    backed = tmp_path / "elsewhere"
    file.rename(backed)
    file.symlink_to(backed)
    with pytest.raises(src.CheckError):
        src.verify(bundle.root, bundle.entries)


def test_manifest_cannot_escape(tmp_path, bundle):
    file = bundle.files["ocr:manifest"]
    obj = json.loads(file.read_bytes())
    obj["pages"][0]["artifact_path"] = "../other"
    file.write_bytes(encoded(obj))
    bundle.entries["ocr:manifest"] = src.Asset("ocr:manifest", file.stat().st_size, src.digest(file))
    with pytest.raises(src.CheckError, match="path"):
        src.restore(tmp_path / "out", bundle.entries, bundle.root)


def test_private_local_map_and_fallback(tmp_path, bundle):
    mapping = tmp_path / "operator.tsv"
    key = "webp:" + bundle.pid
    bundle.files[key].rename(tmp_path / "local-image")
    mapping.write_text(f"asset_id\tlocation\n{key}\tlocal-image\n")
    mapping.chmod(0o644)
    with pytest.raises(src.CheckError, match="private"):
        src.read_map(mapping, bundle.entries)
    mapping.chmod(0o600)
    locations = src.read_map(mapping, bundle.entries)
    with pytest.raises(src.CheckError, match="Missing source"):
        src.restore(tmp_path / "no-source", bundle.entries, locations=locations)
    assert src.restore(tmp_path / "from-map", bundle.entries, bundle.root, locations)["verified"] == 7
    mapping.write_text(f"asset_id\tlocation\n{key}\tlocal-image\n{key}\tother\n")
    with pytest.raises(src.CheckError, match="repeated"):
        src.read_map(mapping, bundle.entries)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/data",
        Path("/example").as_uri(),
        "ftp://example.org/data",
        "https://user@example.org/path",
        "https://example.org/#fragment",
        "https://example.org/\nvalue",
        "https://example.org\\@another.example.org/",
    ],
)
def test_url_policy(url):
    with pytest.raises(src.CheckError):
        src.parse_https(url)


@pytest.mark.parametrize(
    "address", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "fc00::1", "224.0.0.1"]
)
def test_non_public_or_mixed_dns_rejected(monkeypatch, address):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [(0, 0, 0, "", ("1.1.1.1", 443)), (0, 0, 0, "", (address, 443))],
    )
    with pytest.raises(src.CheckError, match="global unicast"):
        src.public_address("fixture.invalid", 443)


def test_connect_pins_address_and_checks_hostname(monkeypatch):
    monkeypatch.setattr(src, "public_address", lambda host, port: "1.1.1.1")
    fake = MagicMock()
    monkeypatch.setattr(socket, "create_connection", fake)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    connection = src._PinnedHTTPS("fixture.invalid", 443, context=ctx, timeout=30)
    wrapper = MagicMock()
    monkeypatch.setattr(ctx, "wrap_socket", wrapper)
    connection.connect()
    fake.assert_called_once_with(("1.1.1.1", 443), timeout=30)
    wrapper.assert_called_once_with(fake.return_value, server_hostname="fixture.invalid")
    assert ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize(
    ("http_status", "length", "encoding", "allowed"),
    [
        (200, "4", "identity", True),
        (302, "4", "identity", False),
        (206, "4", "identity", False),
        (200, "5", "identity", False),
        (200, "4", "gzip", False),
    ],
)
def test_https_identity_only(monkeypatch, http_status, length, encoding, allowed):
    client = MagicMock()
    conn = client.return_value
    response = conn.getresponse.return_value.__enter__.return_value
    response.status = http_status
    response.getheader.side_effect = lambda n, *_: {"Content-Length": length, "Content-Encoding": encoding}[
        n
    ]
    monkeypatch.setattr(src, "_PinnedHTTPS", client)

    def fetch():
        with src.https_file("https://fixture.invalid/page?version=1", 4) as result:
            assert result is response

    if allowed:
        fetch()
    else:
        with pytest.raises(src.CheckError):
            fetch()
    conn.request.assert_called_once_with(
        "GET", "/page?version=1", headers={"Accept-Encoding": "identity", "Connection": "close"}
    )
    conn.close.assert_called_once()


def test_explicit_download_and_error_redaction(monkeypatch, tmp_path, bundle):
    key = "webp:" + bundle.pid
    location = "https://fixture.invalid/image?private=do-not-log"
    map_file = tmp_path / "locations"
    map_file.write_text("asset_id\tlocation\n" + key + "\t" + location + "\n")
    map_file.chmod(0o600)
    locations = src.read_map(map_file, bundle.entries)

    @contextmanager
    def success(url, size):
        assert url == location
        yield io.BytesIO(bundle.files[key].read_bytes())

    monkeypatch.setattr(src, "https_file", success)
    result = src.restore(tmp_path / "copied", bundle.entries, bundle.root, locations)
    assert result["recovered_by"] == {"https": 1, "local": 6}

    @contextmanager
    def fail(url, size):
        raise OSError(url)
        yield

    monkeypatch.setattr(src, "https_file", fail)
    with pytest.raises(src.CheckError) as failed:
        src.restore(tmp_path / "rejected", bundle.entries, bundle.root, locations)
    assert key in str(failed.value) and "do-not-log" not in str(failed.value)
    assert not (tmp_path / "rejected").exists()


def test_complete_https_mapping_without_local_tree(tmp_path, bundle, monkeypatch):
    # Every remote object has a different opaque address. The private manifest
    # itself is fetched and verified before any per-page paths are constructed.
    urls = {key: f"https://fixture.invalid/{i}" for i, key in enumerate(bundle.entries)}
    by_url = {location: bundle.files[key].read_bytes() for key, location in urls.items()}
    mapping = tmp_path / "permitted"
    mapping.write_text("asset_id\tlocation\n" + "".join(f"{key}\t{url}\n" for key, url in urls.items()))
    mapping.chmod(0o600)
    fetched = []

    @contextmanager
    def download(location, size):
        assert len(by_url[location]) == size
        fetched.append(location)
        yield io.BytesIO(by_url[location])

    monkeypatch.setattr(src, "https_file", download)
    dest = tmp_path / "fresh"
    result = src.restore(dest, bundle.entries, locations=src.read_map(mapping, bundle.entries))
    assert fetched[0] == urls["ocr:manifest"] and len(fetched) == len(by_url)
    assert result == {"recovered_by": {"https": 7}, "verified": 7}
    assert src.verify(dest, bundle.entries) == 7


def test_private_location_absent_from_console_and_records(tmp_path, monkeypatch, capsys):
    # Exercise the actual CLI failure boundary in a disposable copy of the
    # structural metadata. Neither a private address nor an OS path may appear.
    fake = tmp_path / "project"
    inputs = [src.REGISTRY, src.Path(src.__file__), *(src.ROOT / src.CATALOG_REL[k] for k in src.CATALOG)]
    for path in inputs:
        copy = fake / path.relative_to(src.ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    monkeypatch.setattr(src, "ROOT", fake)
    monkeypatch.setattr(src, "REGISTRY", fake / "step1/s1_split_dedup/sources.tsv")
    monkeypatch.setattr(src, "__file__", str(fake / "step1/s1_split_dedup/lib/sources.py"))
    marker = "never-include-this-value"
    private_map = tmp_path / marker
    private_map.write_text(f"asset_id\tlocation\nocr:manifest\thttps://fixture.invalid/?private={marker}\n")
    private_map.chmod(0o600)

    @contextmanager
    def failed(location, size):
        raise TimeoutError(location)
        yield

    monkeypatch.setattr(src, "https_file", failed)
    args = SimpleNamespace(
        action="restore", dest=tmp_path / "copy", local=tmp_path / "input", map=private_map
    )
    args.local.mkdir()
    assert src._run(args) == 1
    out, err = capsys.readouterr()
    [run] = (fake / "runs").iterdir()
    public = out + err + "".join(p.read_text() for p in run.iterdir())
    assert marker not in public and str(tmp_path) not in public
    assert "ocr:manifest" in public and "TimeoutError" in public
    assert not args.dest.exists()
