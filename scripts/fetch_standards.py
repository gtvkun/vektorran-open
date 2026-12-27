"""Download the standards used by VektorRAN's calibration and evaluation from their official sites.

The documents are © their owners (the 3GPP Organizational Partners, ITU) and are **not** part of this
repository. This script fetches them, for your own reading and verification, from the official 3GPP
FTP archive into a local ``standards_cache/`` folder (git-ignored). It never extracts, opens or runs
what it downloads: the files are stored as published (``.zip``).

* HTTPS only, and only from ``www.3gpp.org`` (redirects to any other host are refused).
* Integrity: a known SHA-256 is checked where the manifest has one. Otherwise the hash seen on the
  first download is recorded in ``standards_cache/manifest.lock.json`` and later downloads must match
  it (trust on first use; a warning is printed when a hash is recorded).
* ITU-R documents and 3GPP documents whose exact version is not fixed by the code have no direct URL
  here: the script prints the official landing page and what to download, and does not scrape it.

Usage::

    python scripts/fetch_standards.py --list
    python scripts/fetch_standards.py --dry-run
    python scripts/fetch_standards.py --only tr38901-v17.0.0 --only r1-165974
    python scripts/fetch_standards.py --dest /path/to/cache

See ``docs/standards.md`` for what each document is used for.

PT-BR: Baixa dos sites oficiais as normas usadas na calibração e na avaliação do VektorRAN.

Os documentos são © dos seus donos (os Parceiros Organizacionais da 3GPP, a ITU) e **não** fazem parte deste
repositório. Este script os baixa, para leitura e conferência próprias, do arquivo FTP oficial da 3GPP para uma
pasta local ``standards_cache/`` (ignorada pelo git). Ele nunca extrai, abre ou executa o que baixa: os arquivos
ficam como publicados (``.zip``). Apenas HTTPS, e apenas de ``www.3gpp.org`` (redirecionamentos para qualquer outro host
são recusados). Integridade: um SHA-256 conhecido é conferido quando o manifesto tem um; senão, o hash visto no
primeiro download é gravado em ``standards_cache/manifest.lock.json`` e os downloads seguintes devem corresponder a ele
(confiança no primeiro uso; um aviso é impresso quando um hash é gravado). Documentos da ITU-R e documentos da
3GPP cuja versão exata não é fixada pelo código não têm URL direta aqui: o script imprime a página oficial e o que
baixar, sem raspá-la. Uso: ver os comandos acima. Ver ``docs/standards.pt.md`` para o uso de cada documento.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "standards_cache"
LOCK_NAME = "manifest.lock.json"
ALLOWED_HOSTS = frozenset({"www.3gpp.org"})
TIMEOUT_S = 60.0
MAX_BYTES = 200 * 1024 * 1024  # largest expected archive is ~25 MB / PT: o maior arquivo esperado tem ~25 MB
CHUNK = 1 << 16
USER_AGENT = "vektorran-fetch-standards/1.0"

_SPECS = "https://www.3gpp.org/ftp/Specs/archive"
_RAN1 = "https://www.3gpp.org/ftp/tsg_ran/WG1_RL1"


@dataclass(frozen=True)
class Entry:
    """One manifest entry: a direct official download (``url``) or a manual one (``landing`` only).

    PT-BR: Uma entrada do manifesto: um download oficial direto (``url``) ou um manual (apenas ``landing``).
    """

    id: str
    title: str
    version: str
    url: str | None
    filename: str | None
    sha256: str | None = None
    landing: str | None = None
    manual: str | None = None


def version_code(version: str) -> str:
    """3GPP archive version code: ``17.5.0`` → ``h50`` (major ≥ 10 as a letter, a = 10).

    PT-BR: Código de versão do arquivo da 3GPP: ``17.5.0`` → ``h50`` (major ≥ 10 como letra, a = 10).
    """
    parts = [int(x) for x in version.split(".")]
    if len(parts) != 3 or any(not 0 <= p < 36 for p in parts):
        raise ValueError(f"bad 3GPP version {version!r}")
    return "".join("0123456789abcdefghijklmnopqrstuvwxyz"[p] for p in parts)


def _spec(id_: str, number: str, version: str, title: str, sha256: str | None = None) -> Entry:
    """Entry for a 3GPP TS/TR in the official ``Specs/archive`` tree.

    PT-BR: Entrada de uma TS/TR da 3GPP na árvore oficial ``Specs/archive``.
    """
    series = number.split(".")[0]
    fname = f"{number.replace('.', '')}-{version_code(version)}.zip"
    folder = f"{_SPECS}/{series}_series/{number}/"
    return Entry(id_, title, f"V{version}", folder + fname, fname, sha256, landing=folder)


def _spec_manual(id_: str, number: str, version: str, title: str) -> Entry:
    """Entry for a 3GPP TS/TR whose exact version is not fixed by the code (choose it in the folder).

    PT-BR: Entrada de uma TS/TR da 3GPP cuja versão exata não é fixada pelo código (escolha-a na pasta).
    """
    series = number.split(".")[0]
    folder = f"{_SPECS}/{series}_series/{number}/"
    return Entry(
        id_,
        title,
        version,
        None,
        None,
        landing=folder,
        manual=f"pick the {version} archive (file names end in the version code, e.g. -h50 = V17.5.0)",
    )


def _tdoc(id_: str, tdoc: str, meeting_path: str, title: str) -> Entry:
    """Entry for a 3GPP TSG RAN WG1 contribution (TDoc) in the official meeting folder.

    PT-BR: Entrada de uma contribuição (TDoc) do 3GPP TSG RAN WG1 na pasta oficial da reunião.
    """
    folder = f"{_RAN1}/{meeting_path}/Docs/"
    return Entry(id_, title, "as submitted", folder + f"{tdoc}.zip", f"{tdoc}.zip", None, landing=folder)


#: Documents used by the calibration (TR 38.901 §7.8, TR 38.821 §6.1), the IMT-2020 evaluation and the models.
# PT: Documentos usados pela calibração (TR 38.901 §7.8, TR 38.821 §6.1), pela avaliação IMT-2020 e pelos modelos.
MANIFEST: tuple[Entry, ...] = (
    _spec("tr38901-v17.0.0", "38.901", "17.0.0", "Study on channel model for frequencies from 0.5 to 100 GHz"),
    _spec("tr38901-v16.0.0", "38.901", "16.0.0", "Study on channel model for frequencies from 0.5 to 100 GHz"),
    _spec(
        "tr38900-v14.0.0",
        "38.900",
        "14.0.0",
        "Study on channel model for frequency spectrum above 6 GHz",
        "d19fc7d792e7698b70372a3d44888f99b3aa32639243bf9143135c486fe12fb9",
    ),
    _spec("tr25996-v19.0.0", "25.996", "19.0.0", "Spatial channel model for MIMO simulations"),
    _spec("tr36873-v12.7.0", "36.873", "12.7.0", "Study on 3D channel model for LTE"),
    _spec("tr36814-v9.0.0", "36.814", "9.0.0", "Further advancements for E-UTRA physical layer aspects"),
    _spec("ts38211-v17.4.0", "38.211", "17.4.0", "NR; Physical channels and modulation"),
    _spec_manual("ts38212-rel17", "38.212", "Rel-17 (V17.x.x)", "NR; Multiplexing and channel coding"),
    _spec_manual("ts38213-rel17", "38.213", "Rel-17 (V17.x.x)", "NR; Physical layer procedures for control"),
    _spec("ts38214-v17.5.0", "38.214", "17.5.0", "NR; Physical layer procedures for data"),
    _spec_manual(
        "tr38802-rel14", "38.802", "Rel-14 (V14.x.x)", "Study on New Radio access technology; physical layer aspects"
    ),
    _spec("tr38811-v15.4.0", "38.811", "15.4.0", "Study on New Radio (NR) to support non-terrestrial networks"),
    _spec(
        "tr38821-v16.2.0",
        "38.821",
        "16.2.0",
        "Solutions for NR to support non-terrestrial networks (NTN)",
        "7b3a2528b88fd1446d79c937040972b5da39618b5c2522583f8d13f97f12de85",
    ),
    _spec("tr37910-v16.1.0", "37.910", "16.1.0", "Study on self evaluation towards IMT-2020 submission"),
    _tdoc("r1-165974", "R1-165974", "TSGR1_85", "E-mail discussion summary of the large scale calibration"),
    _tdoc("r1-165975", "R1-165975", "TSGR1_85", "E-mail discussion summary of the full scale calibration"),
    _tdoc(
        "r1-1700990",
        "R1-1700990",
        "TSGR1_AH/NR_AH_1701",
        "E-mail discussion summary [87-35] on additional feature calibration",
    ),
    Entry(
        "itu-r-m2410-0",
        "Report ITU-R M.2410-0: Minimum requirements related to technical performance for IMT-2020 radio interface(s)",
        "M.2410-0 (11/2017)",
        None,
        None,
        landing="https://www.itu.int/pub/R-REP-M.2410-2017",
        manual="download the PDF of the 11/2017 edition from the landing page (free of charge)",
    ),
    Entry(
        "itu-r-m2412-0",
        "Report ITU-R M.2412-0: Guidelines for evaluation of radio interface technologies for IMT-2020",
        "M.2412-0 (10/2017)",
        None,
        None,
        landing="https://www.itu.int/pub/R-REP-M.2412-2017",
        manual="download the PDF of the 10/2017 edition from the landing page (free of charge)",
    ),
)


class FetchError(RuntimeError):
    """A download failed or did not verify (nothing is kept in that case).

    PT-BR: Um download falhou ou não foi verificado (nada é mantido nesse caso).
    """


def check_url(url: str) -> None:
    """Refuse anything but ``https://`` on an allowed official host.

    PT-BR: Recusa tudo que não seja ``https://`` num host oficial permitido.
    """
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.hostname not in ALLOWED_HOSTS or u.username or u.password or u.port not in (None, 443):
        raise FetchError(f"refused URL (HTTPS on {sorted(ALLOWED_HOSTS)} only): {url}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only if the new URL passes :func:`check_url`.

    PT-BR: Segue um redirecionamento apenas se a nova URL passar em :func:`check_url`.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, timeout: float):
    """Open ``url`` with the safe-redirect opener and a generic User-Agent.

    PT-BR: Abre ``url`` com o opener de redirecionamento seguro e um User-Agent genérico.
    """
    check_url(url)
    opener = urllib.request.build_opener(_SafeRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return opener.open(req, timeout=timeout)


def _sha256(path: Path) -> str:
    """SHA-256 (hex) of a file, read in chunks.

    PT-BR: SHA-256 (hex) de um arquivo, lido em blocos.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def load_lock(dest: Path) -> dict:
    """Read ``manifest.lock.json`` (hashes recorded on first download); empty if absent.

    PT-BR: Lê ``manifest.lock.json`` (hashes gravados no primeiro download); vazio se não existir.
    """
    p = dest / LOCK_NAME
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_lock(dest: Path, lock: dict) -> None:
    """Write ``manifest.lock.json`` atomically.

    PT-BR: Grava ``manifest.lock.json`` de forma atômica.
    """
    tmp = dest / (LOCK_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2, sort_keys=True)
    os.replace(tmp, dest / LOCK_NAME)


def expected_hash(entry: Entry, lock: dict) -> tuple[str | None, str]:
    """(expected SHA-256 or None, where it comes from: ``manifest``, ``lock`` or ``none``).

    PT-BR: (SHA-256 esperado ou None, de onde vem: ``manifest``, ``lock`` ou ``none``).
    """
    if entry.sha256:
        return entry.sha256, "manifest"
    rec = lock.get(entry.id)
    if rec and rec.get("url") == entry.url:
        return rec["sha256"], "lock"
    return None, "none"


def fetch(entry: Entry, dest: Path, *, timeout: float = TIMEOUT_S, log=print) -> Path:
    """Download one direct entry into ``dest`` and verify it; return the stored path.

    The bytes go to ``<file>.part`` first and are renamed only after the size limit and the hash
    check pass. An existing file that verifies is kept (no download).

    PT-BR: Baixa uma entrada direta para ``dest`` e a verifica; retorna o caminho gravado. Os bytes vão primeiro
    para ``<arquivo>.part`` e são renomeados apenas depois de passar no limite de tamanho e na conferência do hash. Um
    arquivo existente que confere é mantido (sem download).
    """
    if entry.url is None or entry.filename is None:
        raise FetchError(f"{entry.id}: no direct URL (manual download, see --list)")
    check_url(entry.url)
    url_name = os.path.basename(urllib.parse.urlsplit(entry.url).path)
    bare = Path(entry.filename).name == entry.filename and ".." not in entry.filename
    if url_name != entry.filename or not bare:
        raise FetchError(f"{entry.id}: file name does not match the URL")
    dest.mkdir(parents=True, exist_ok=True)
    lock = load_lock(dest)
    want, source = expected_hash(entry, lock)
    out = dest / entry.filename
    if out.is_file() and want is not None and _sha256(out) == want:
        log(f"[ok]   {entry.id}: already present and verified ({source})")
        return out
    part = dest / (entry.filename + ".part")
    h = hashlib.sha256()
    size = 0
    try:
        with _open(entry.url, timeout) as resp:
            final = resp.geturl() if hasattr(resp, "geturl") else entry.url
            check_url(final)
            with open(part, "wb") as f:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    size += len(block)
                    if size > MAX_BYTES:
                        raise FetchError(f"{entry.id}: larger than {MAX_BYTES} bytes, aborted")
                    h.update(block)
                    f.write(block)
        got = h.hexdigest()
        if want is not None and got != want:
            raise FetchError(f"{entry.id}: SHA-256 mismatch ({source}): expected {want}, got {got}")
        os.replace(part, out)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    if want is None:
        lock[entry.id] = {
            "url": entry.url,
            "filename": entry.filename,
            "sha256": got,
            "size": size,
            "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_lock(dest, lock)
        log(
            f"[warn] {entry.id}: no known SHA-256; recorded {got} on first download (trust on first use). "
            f"Later downloads must match it; delete its entry in {LOCK_NAME} only if 3GPP republished the file."
        )
    else:
        log(f"[ok]   {entry.id}: downloaded {size} bytes, SHA-256 verified ({source})")
    return out


def select(ids: list[str] | None) -> list[Entry]:
    """Manifest entries with the given ids (all if ``ids`` is empty); unknown ids raise ``KeyError``.

    PT-BR: Entradas do manifesto com os ids dados (todas se ``ids`` for vazio); ids desconhecidos geram ``KeyError``.
    """
    if not ids:
        return list(MANIFEST)
    by_id = {e.id: e for e in MANIFEST}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"unknown id(s) {missing}; see --list")
    return [by_id[i] for i in ids]


def _manual_text(e: Entry) -> str:
    """Instructions for an entry without a direct URL.

    PT-BR: Instruções para uma entrada sem URL direta.
    """
    return f"[manual] {e.id}: {e.title} {e.version}\n         open {e.landing}\n         and {e.manual}"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    PT-BR: Ponto de entrada de linha de comando.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="list the manifest and exit")
    ap.add_argument("--only", action="append", metavar="ID", help="fetch only this id (repeatable)")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="target folder (default: standards_cache/)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be fetched, without network access")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="per-request timeout in seconds")
    a = ap.parse_args(argv)
    try:
        entries = select(a.only)
    except KeyError as exc:
        ap.error(str(exc.args[0]))
    if a.list:
        for e in entries:
            where = e.url or f"{e.landing} (manual)"
            sha = "sha256 known" if e.sha256 else "sha256 on first use" if e.url else "-"
            print(f"{e.id:18s} {e.version:20s} {sha:20s} {where}")
        return 0
    lock = load_lock(a.dest)
    failed = 0
    for e in entries:
        if e.url is None:
            print(_manual_text(e))
            continue
        if a.dry_run:
            _, source = expected_hash(e, lock)
            print(f"[dry]  {e.id}: {e.url} -> {a.dest / e.filename} (hash: {source})")
            continue
        try:
            fetch(e, a.dest, timeout=a.timeout)
        except (FetchError, OSError) as exc:
            failed += 1
            print(f"[fail] {e.id}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
