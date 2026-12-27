"""scripts/fetch_standards.py: manifest, URL policy and hash checks with a mocked ``urllib`` (no network).

PT-BR: scripts/fetch_standards.py: manifesto, política de URL e conferência de hash com ``urllib`` simulado (sem
rede).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("fetch_standards", ROOT / "scripts" / "fetch_standards.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fetch_standards"] = mod
    spec.loader.exec_module(mod)
    return mod


fs = _load()


class _Resp(io.BytesIO):
    """Fake HTTP response: bytes plus ``geturl()``.

    PT-BR: Resposta HTTP falsa: bytes mais ``geturl()``.
    """

    def __init__(self, data: bytes, url: str):
        super().__init__(data)
        self._url = url

    def geturl(self) -> str:
        return self._url


@pytest.fixture
def mock_net(monkeypatch):
    """Replace ``urllib.request.build_opener`` with a fake opener serving ``served[url]``.

    PT-BR: Troca ``urllib.request.build_opener`` por um opener falso que serve ``served[url]``.
    """
    served: dict[str, bytes] = {}
    calls: list[str] = []
    final: dict[str, str] = {}

    class _Opener:
        def open(self, req, timeout=None):
            assert timeout is not None and timeout > 0
            calls.append(req.full_url)
            return _Resp(served[req.full_url], final.get(req.full_url, req.full_url))

    monkeypatch.setattr(fs.urllib.request, "build_opener", lambda *h: _Opener())
    return served, calls, final


def _no_network(*args, **kwargs):
    raise AssertionError("network access attempted")


def test_manifest_ids_urls_and_hashes():
    """Unique ids; direct URLs are HTTPS on 3GPP and end in the file name; ITU entries are manual.

    PT-BR: Ids únicos; URLs diretas são HTTPS na 3GPP e terminam no nome do arquivo; entradas da ITU são manuais.
    """
    ids = [e.id for e in fs.MANIFEST]
    assert len(ids) == len(set(ids))
    for e in fs.MANIFEST:
        assert e.landing and e.landing.startswith("https://")
        if e.url is None:
            assert e.manual and e.filename is None
            continue
        fs.check_url(e.url)
        assert urllib.parse.urlsplit(e.url).path.endswith("/" + e.filename)
        assert e.sha256 is None or (len(e.sha256) == 64 and int(e.sha256, 16) >= 0)
    itu = [e for e in fs.MANIFEST if e.id.startswith("itu-")]
    assert {e.id for e in itu} == {"itu-r-m2410-0", "itu-r-m2412-0"}
    assert all(e.url is None and "itu.int" in e.landing for e in itu)
    known = {e.id for e in fs.MANIFEST if e.sha256}
    assert known == {"tr38900-v14.0.0", "tr38821-v16.2.0"}


@pytest.mark.parametrize(
    ("version", "code"), [("17.0.0", "h00"), ("17.5.0", "h50"), ("16.2.0", "g20"), ("14.0.0", "e00"), ("9.0.0", "900")]
)
def test_version_code(version, code):
    """3GPP archive version codes.

    PT-BR: Códigos de versão do arquivo da 3GPP.
    """
    assert fs.version_code(version) == code


@pytest.mark.parametrize(
    "url",
    [
        "http://www.3gpp.org/ftp/x.zip",
        "https://example.com/x.zip",
        "ftp://www.3gpp.org/x.zip",
        "https://user:pw@www.3gpp.org/x.zip",
        "https://www.3gpp.org:8443/x.zip",
    ],
)
def test_check_url_refuses(url):
    """Anything but HTTPS on www.3gpp.org is refused.

    PT-BR: Tudo que não seja HTTPS em www.3gpp.org é recusado.
    """
    with pytest.raises(fs.FetchError):
        fs.check_url(url)


def test_list_and_dry_run_do_not_touch_network(monkeypatch, tmp_path, capsys):
    """``--list`` and ``--dry-run`` print every entry, open no connection and create no folder.

    PT-BR: ``--list`` e ``--dry-run`` imprimem toda entrada, não abrem conexão e não criam pasta.
    """
    monkeypatch.setattr(fs.urllib.request, "build_opener", _no_network)
    monkeypatch.setattr(fs.urllib.request, "urlopen", _no_network)
    dest = tmp_path / "cache"
    assert fs.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(e.id in out for e in fs.MANIFEST)
    assert fs.main(["--dry-run", "--dest", str(dest)]) == 0
    out = capsys.readouterr().out
    assert out.count("[dry]") == sum(e.url is not None for e in fs.MANIFEST)
    assert "https://www.itu.int/pub/R-REP-M.2412-2017" in out and "[manual]" in out
    assert not dest.exists()


def test_unknown_id_is_an_error(capsys):
    """``--only`` with an unknown id exits with an argparse error.

    PT-BR: ``--only`` com id desconhecido sai com erro do argparse.
    """
    with pytest.raises(SystemExit) as exc:
        fs.main(["--only", "nope", "--dry-run"])
    assert exc.value.code == 2


def test_known_hash_verified(mock_net, tmp_path):
    """An entry with a manifest SHA-256 is stored only if the bytes match it.

    PT-BR: Uma entrada com SHA-256 no manifesto é gravada apenas se os bytes corresponderem a ele.
    """
    served, calls, _ = mock_net
    data = b"PK\x03\x04 official archive bytes"
    e = fs.Entry(
        "x", "t", "V1.0.0", "https://www.3gpp.org/ftp/a/x-100.zip", "x-100.zip", hashlib.sha256(data).hexdigest()
    )
    served[e.url] = data
    out = fs.fetch(e, tmp_path, log=lambda *_: None)
    assert out.read_bytes() == data and calls == [e.url]
    assert not (tmp_path / fs.LOCK_NAME).exists()  # known hash: nothing recorded / PT: hash conhecido: nada gravado
    fs.fetch(e, tmp_path, log=lambda *_: None)  # already present: no second request / PT: já presente: sem 2º pedido
    assert calls == [e.url]


def test_known_hash_mismatch_keeps_nothing(mock_net, tmp_path):
    """A SHA-256 mismatch raises and leaves neither the file nor a ``.part``.

    PT-BR: Um SHA-256 divergente gera erro e não deixa nem o arquivo nem um ``.part``.
    """
    served, _, _ = mock_net
    e = fs.Entry("x", "t", "V1.0.0", "https://www.3gpp.org/ftp/a/x.zip", "x.zip", "0" * 64)
    served[e.url] = b"tampered"
    with pytest.raises(fs.FetchError, match="mismatch"):
        fs.fetch(e, tmp_path, log=lambda *_: None)
    assert list(tmp_path.iterdir()) == []


def test_trust_on_first_use(mock_net, tmp_path):
    """No known hash: the first download records it (with a warning); a later different file is refused.

    PT-BR: Sem hash conhecido: o primeiro download o grava (com aviso); um arquivo diferente depois é recusado.
    """
    served, _, _ = mock_net
    e = fs.Entry("y", "t", "V1.0.0", "https://www.3gpp.org/ftp/a/y.zip", "y.zip", None)
    served[e.url] = b"first"
    logs: list[str] = []
    fs.fetch(e, tmp_path, log=logs.append)
    assert any("[warn]" in m and "trust on first use" in m for m in logs)
    lock = json.loads((tmp_path / fs.LOCK_NAME).read_text(encoding="utf-8"))
    assert lock["y"]["sha256"] == hashlib.sha256(b"first").hexdigest() and lock["y"]["url"] == e.url
    (tmp_path / "y.zip").unlink()
    served[e.url] = b"changed"
    with pytest.raises(fs.FetchError, match="lock"):
        fs.fetch(e, tmp_path, log=lambda *_: None)
    assert not (tmp_path / "y.zip").exists()


def test_redirect_to_other_host_refused(mock_net, tmp_path):
    """A response whose final URL is off the allowed host is refused.

    PT-BR: Uma resposta cuja URL final está fora do host permitido é recusada.
    """
    served, _, final = mock_net
    e = fs.Entry("z", "t", "V1.0.0", "https://www.3gpp.org/ftp/a/z.zip", "z.zip", None)
    served[e.url] = b"data"
    final[e.url] = "https://mirror.example.org/z.zip"
    with pytest.raises(fs.FetchError, match="refused"):
        fs.fetch(e, tmp_path, log=lambda *_: None)
    assert list(tmp_path.iterdir()) == []


def test_redirect_handler_checks_new_url():
    """The redirect handler refuses a non-HTTPS target before following it.

    PT-BR: O handler de redirecionamento recusa um destino não HTTPS antes de segui-lo.
    """
    h = fs._SafeRedirect()
    req = fs.urllib.request.Request("https://www.3gpp.org/ftp/a.zip")
    with pytest.raises(fs.FetchError):
        h.redirect_request(req, None, 302, "Found", {}, "http://www.3gpp.org/ftp/a.zip")


def test_size_limit(mock_net, tmp_path, monkeypatch):
    """Downloads above ``MAX_BYTES`` are aborted and removed.

    PT-BR: Downloads acima de ``MAX_BYTES`` são abortados e removidos.
    """
    served, _, _ = mock_net
    monkeypatch.setattr(fs, "MAX_BYTES", 10)
    e = fs.Entry("w", "t", "V1.0.0", "https://www.3gpp.org/ftp/a/w.zip", "w.zip", None)
    served[e.url] = b"x" * 11
    with pytest.raises(fs.FetchError, match="larger"):
        fs.fetch(e, tmp_path, log=lambda *_: None)
    assert list(tmp_path.iterdir()) == []


def test_manual_entry_cannot_be_fetched(tmp_path):
    """ITU entries have no direct URL; ``fetch`` refuses them.

    PT-BR: Entradas da ITU não têm URL direta; ``fetch`` as recusa.
    """
    e = next(e for e in fs.MANIFEST if e.id == "itu-r-m2410-0")
    with pytest.raises(fs.FetchError, match="manual"):
        fs.fetch(e, tmp_path)


def test_cache_is_git_ignored():
    """``standards_cache/`` is in .gitignore.

    PT-BR: ``standards_cache/`` está no .gitignore.
    """
    assert "standards_cache/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
