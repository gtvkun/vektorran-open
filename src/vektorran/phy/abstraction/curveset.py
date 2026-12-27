"""BLER curveset files: format, writer, verified loader and robust lookup
(``docs/specs/link_abstraction.md`` §5.2, §6.3).

A curveset is a directory with ``curveset.json`` (metadata, ``format_version`` 1, the
``sha256`` of ``curves.npz``, the modcod list and optional EESM β per modcod) and
``curves.npz`` (``snr_db[S]``, ``bler[M,K,S]``, ``errors``/``trials[M,K,S]`` int64,
``n_re[M,K]``, ``tbs[M,K]``, ``fit_mu_db``/``fit_sigma_db[M,K]``).

Lookup rules (robust by construction — never NaN):
* curves are cleaned on load: NaN points left of the first simulated point → 1, right of the
  last → 0, interior NaN interpolated; then forced non-increasing and clipped to [0, 1];
* interpolation is linear in γ_dB of log10(BLER) (floored at 1e−12 — taking log10(0) at the
  curve edge would turn the interpolation into NaN); outside the grid the edge value is held
  (curves span BLER≈1 … ≈0); results below ``zero_below`` (default 1e−5) are 0;
* NaN SINR → BLER 1 (no information); block size: reference curve with the largest
  N_RE ≤ the actual one (conservative), or log-N_RE interpolation (``size_interp``).

PT-BR: Arquivos de curveset de BLER: formato, escritor, carregador verificado e consulta robusta
(``docs/specs/link_abstraction.md`` §5.2, §6.3).

Um curveset é um diretório com ``curveset.json`` (metadados, ``format_version`` 1, o ``sha256`` de
``curves.npz``, a lista de modcods e o β do EESM opcional por modcod) e ``curves.npz`` (``snr_db[S]``,
``bler[M,K,S]``, ``errors``/``trials[M,K,S]`` int64, ``n_re[M,K]``, ``tbs[M,K]``,
``fit_mu_db``/``fit_sigma_db[M,K]``).

Regras de consulta (robustas por construção — nunca NaN):

* as curvas são limpas no carregamento: pontos NaN à esquerda do primeiro ponto simulado → 1, à direita do
  último → 0, NaN interiores interpolados; depois forçadas a não crescentes e cortadas em [0, 1];
* a interpolação é linear em γ_dB de log10(BLER) (com piso em 1e−12 — tomar log10(0) na borda da curva
  transformaria a interpolação em NaN); fora da grade o valor da borda é mantido (as curvas vão de BLER≈1 a
  ≈0); resultados abaixo de ``zero_below`` (padrão 1e−5) se tornam 0;
* SINR NaN → BLER 1 (sem informação); tamanho do bloco: curva de referência com o maior N_RE ≤ o real
  (conservador), ou interpolação em log-N_RE (``size_interp``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import ndtr, ndtri

from vektorran.phy._fastnp import uclip
from vektorran.phy.tables import MODCODS

__all__ = [
    "DATA_DIR",
    "DEFAULT_CURVESET",
    "FORMAT_VERSION",
    "CurveSet",
    "CurvesetError",
    "load_curveset",
    "sha256_file",
    "write_curveset",
]

FORMAT_VERSION = 1
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CURVESET = "analytic-v1"
LOG_FLOOR = -12.0
Interp = Literal["log", "probit"]
_ARRAYS = ("snr_db", "bler", "errors", "trials", "n_re", "tbs", "fit_mu_db", "fit_sigma_db")


class CurvesetError(ValueError):
    pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_curveset(directory: str | Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> Path:
    """Write ``curves.npz`` + ``curveset.json`` (adds ``format_version`` and ``sha256``).

    PT-BR: Escreve ``curves.npz`` + ``curveset.json`` (adiciona ``format_version`` e ``sha256``).
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    missing = [k for k in _ARRAYS if k not in arrays]
    if missing:
        raise CurvesetError(f"missing arrays: {missing}")
    npz = d / "curves.npz"
    payload: dict[str, Any] = {k: np.asarray(arrays[k]) for k in _ARRAYS}
    np.savez_compressed(npz, **payload)
    meta = dict(meta)
    meta["format_version"] = FORMAT_VERSION
    meta["sha256"] = sha256_file(npz)
    (d / "curveset.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return d


def _clean_curve(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).copy()
    fin = np.isfinite(b)
    if not fin.any():
        raise CurvesetError("curve without any finite point")
    i0, i1 = np.flatnonzero(fin)[[0, -1]]
    b[:i0] = 1.0
    b[i1 + 1 :] = 0.0
    inner = ~np.isfinite(b)
    if inner.any():
        x = np.arange(b.size)
        lb = np.log10(np.maximum(b[~inner], 10**LOG_FLOOR))
        b[inner] = 10 ** np.interp(x[inner], x[~inner], lb)
    b = np.clip(b, 0.0, 1.0)
    return np.minimum.accumulate(b)


@dataclass
class CurveSet:
    """Loaded, cleaned curveset with vectorized lookups (indices are *unified* modcod ids of
    :data:`vektorran.phy.tables.MODCODS`).

    PT-BR: Curveset carregado e limpo, com consultas vetorizadas (os índices são ids de modcod *unificados* de
    :data:`vektorran.phy.tables.MODCODS`).
    """

    name: str
    meta: dict[str, Any]
    snr_db: np.ndarray  # [S]
    bler: np.ndarray  # [M',K,S] cleaned / PT: [M',K,S] limpas
    n_re_ref: np.ndarray  # [K]
    tbs: np.ndarray  # [M',K]
    curve_of_modcod: np.ndarray  # [M] unified modcod id -> curve row / PT: [M] id de modcod unificado -> linha da curva
    eesm_beta: np.ndarray | None  # [M] per unified modcod (NaN if unknown)
    # PT: [M] por modcod unificado (NaN se desconhecido)
    path: Path | None = None
    _dom: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _th_cache: dict[tuple[float, str], np.ndarray] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        lg = np.log10(np.maximum(self.bler, 10**LOG_FLOOR))
        pc = np.clip(self.bler, 10**LOG_FLOOR, 1.0 - 10**LOG_FLOOR)
        z = -ndtri(pc)  # probit: BLER = Φ(−z), z non-decreasing in SNR
        # PT: probit: BLER = Φ(−z), z não decrescente em SNR
        for a in (lg, z):
            a.flags.writeable = False
        self._dom = {"log": lg, "probit": z}
        # near-uniform SNR grid: the interval index comes from arithmetic + an exact correction
        # (same index as searchsorted, without the binary search)
        # PT: grade de SNR quase uniforme: o índice do intervalo vem de aritmética + uma correção exata
        # (mesmo índice do searchsorted, sem a busca binária)
        sg = self.snr_db
        d = np.diff(sg)
        self._step = float((sg[-1] - sg[0]) / (sg.size - 1)) if sg.size > 1 else 1.0
        self._uniform = bool(sg.size > 2 and np.all(np.abs(d - self._step) <= 1e-6 * self._step))

    @staticmethod
    def _to_dom(p: float, interp: Interp) -> float:
        p = min(max(p, 10**LOG_FLOOR), 1.0 - 10**LOG_FLOOR)
        return float(np.log10(p)) if interp == "log" else float(-ndtri(p))

    @staticmethod
    def _from_dom(v: np.ndarray, interp: Interp) -> np.ndarray:
        return 10.0**v if interp == "log" else ndtr(-v)

    # ------------------------------------------------------------------ helpers / auxiliares
    def _rows(self, modcod: np.ndarray) -> np.ndarray:
        m = np.asarray(modcod, dtype=np.int64)
        if np.any((m < 0) | (m >= self.curve_of_modcod.size)):
            raise ValueError("modcod id out of range (resolve -1 before calling the curveset)")
        return self.curve_of_modcod[m]

    def _size(self, n_re: np.ndarray, interp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(k0, k1, weight of k1) of the reference block sizes for ``n_re``.

        PT-BR: (k0, k1, peso de k1) dos tamanhos de bloco de referência para ``n_re``.
        """
        ref = self.n_re_ref
        n = np.maximum(np.nan_to_num(np.asarray(n_re, dtype=np.float64), nan=ref[0]), 1.0)
        k0 = uclip(np.searchsorted(ref, n, side="right") - 1, 0, ref.size - 1)
        if not interp or ref.size == 1:
            return k0, k0, np.zeros(n.shape)
        k0 = np.minimum(k0, ref.size - 2)
        k1 = k0 + 1
        w = (np.log(n) - np.log(ref[k0])) / (np.log(ref[k1]) - np.log(ref[k0]))
        return k0, k1, uclip(w, 0.0, 1.0)

    def _interval(self, xc: np.ndarray) -> np.ndarray:
        """``clip(searchsorted(snr_db, xc, "right") − 1, 0, S − 2)`` for ``xc`` already clipped to
        the grid. On a uniform grid: a guess from (x − s₀)/Δ, then corrected against the grid
        itself (so the index is exactly the searchsorted one).

        PT-BR: ``clip(searchsorted(snr_db, xc, "right") − 1, 0, S − 2)`` para ``xc`` já cortado na grade. Numa grade
        uniforme: um palpite a partir de (x − s₀)/Δ, depois corrigido contra a própria grade (de modo que o índice é
        exatamente o do searchsorted).
        """
        s = self.snr_db
        top = s.size - 2
        if not self._uniform:
            return np.clip(np.searchsorted(s, xc, side="right") - 1, 0, top)
        i0 = uclip(((xc - s[0]) / self._step).astype(np.int64), 0, top)
        for _ in range(2):  # the guess is off by at most one / PT: o palpite erra por no máximo um
            i0 = i0 + ((i0 < top) & (s[np.minimum(i0 + 1, top + 1)] <= xc))
            i0 = i0 - ((i0 > 0) & (s[i0] > xc))
        return i0

    def _at(self, tab: np.ndarray, rows: np.ndarray, k: np.ndarray, x: np.ndarray) -> np.ndarray:
        s = self.snr_db
        # fmax/fmin: NaN -> lower edge, +-inf -> edges (as nan_to_num + clip, in two passes instead of five)
        # PT: fmax/fmin: NaN -> borda inferior, +-inf -> bordas (como nan_to_num + clip, em duas passadas e não cinco)
        xc = np.fmin(np.fmax(x, s[0]), s[-1])
        i0 = self._interval(xc)
        f = (xc - s[i0]) / (s[i0 + 1] - s[i0])
        return tab[rows, k, i0] * (1.0 - f) + tab[rows, k, i0 + 1] * f

    # ------------------------------------------------------------------ public / público
    def bler_db(
        self,
        snr_db: np.ndarray,
        modcod: np.ndarray,
        n_re: np.ndarray,
        *,
        size_interp: bool = False,
        zero_below: float = 1e-5,
        interp: Interp = "log",
    ) -> np.ndarray:
        """BLER ∈ [0,1] (broadcasting over the three inputs; never NaN). ``interp``: domain of
        the linear interpolation in SNR — ``log`` (log10 BLER, spec default) or ``probit``
        (Φ^{-1}(BLER), nearly linear for steep waterfall curves).

        PT-BR: BLER ∈ [0,1] (broadcasting sobre as três entradas; nunca NaN). ``interp``: domínio da interpolação linear
        em SNR — ``log`` (log10 BLER, padrão da especificação) ou ``probit`` (Φ^{-1}(BLER), quase linear para curvas de
        cascata íngremes).
        """
        x = np.asarray(snr_db, dtype=np.float64)
        m0, n0 = np.asarray(modcod), np.asarray(n_re)
        shape = np.broadcast_shapes(x.shape, m0.shape, n0.shape)
        x = np.broadcast_to(x, shape)
        # curve row and block size are element-wise in (modcod, n_re): evaluated before broadcasting
        # PT: a linha da curva e o tamanho de bloco são elemento a elemento em (modcod, n_re): avaliados antes do
        # broadcasting
        rows = np.broadcast_to(self._rows(m0), shape)
        k0, k1, w = (np.broadcast_to(v, shape) for v in self._size(n0, size_interp))
        tab = self._dom[interp]
        lv = self._at(tab, rows, k0, x)
        if size_interp:
            lv = lv * (1.0 - w) + self._at(tab, rows, k1, x) * w
        p = self._from_dom(lv, interp)
        p = np.where(p < zero_below, 0.0, p)
        return np.where(np.isnan(x), 1.0, uclip(p, 0.0, 1.0))

    def threshold_table(self, target: float, interp: Interp = "log") -> np.ndarray:
        """[M',K] SNR [dB] at which each curve reaches ``target`` (edge value if never).

        PT-BR: [M',K] SNR [dB] na qual cada curva atinge ``target`` (valor da borda se nunca).
        """
        key = (float(target), interp)
        if key not in self._th_cache:
            sign = 1.0 if interp == "log" else -1.0  # make the domain non-increasing in SNR
            # PT: torna o domínio não crescente em SNR
            lt = sign * self._to_dom(target, interp)
            lg = sign * self._dom[interp]
            below = lg <= lt
            j = np.argmax(below, axis=-1)  # first index at/below target / PT: primeiro índice no alvo ou abaixo dele
            none = ~below.any(axis=-1)
            jm = np.maximum(j - 1, 0)
            r, k = np.indices(j.shape)
            y0, y1 = lg[r, k, jm], lg[r, k, j]
            s = self.snr_db
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(y0 != y1, (y0 - lt) / (y0 - y1), 1.0)
            th = s[jm] + np.clip(f, 0.0, 1.0) * (s[j] - s[jm])
            th = np.where(j == 0, s[0], th)
            th = np.where(none, s[-1], th)
            self._th_cache[key] = th
        return self._th_cache[key]

    def snr_at_bler(
        self,
        modcod: np.ndarray,
        n_re: np.ndarray | int,
        target: float = 0.1,
        *,
        size_interp: bool = False,
        interp: Interp = "log",
    ) -> np.ndarray:
        """γ_th [dB]: SNR at which the curve of (modcod, block size) reaches ``target``.

        PT-BR: γ_th [dB]: SNR na qual a curva de (modcod, tamanho de bloco) atinge ``target``.
        """
        m, n = np.broadcast_arrays(np.asarray(modcod), np.asarray(n_re))
        th = self.threshold_table(target, interp)
        rows = self._rows(m)
        k0, k1, w = self._size(n, size_interp)
        out = th[rows, k0]
        if size_interp:
            out = out * (1.0 - w) + th[rows, k1] * w
        return out


def _map_modcods(mc: list[dict[str, Any]]) -> np.ndarray:
    q = np.array([float(e["qm"]) for e in mc])
    r = np.array([float(e["r1024"]) for e in mc])
    out = np.empty(MODCODS.shape[0], dtype=np.int64)
    for i, (qm, r1024, eff) in enumerate(MODCODS):
        exact = np.flatnonzero((q == qm) & np.isclose(r, r1024))
        if exact.size:
            out[i] = exact[0]
            continue
        same_q = np.flatnonzero(q == qm)
        cand = same_q if same_q.size else np.arange(q.size)
        out[i] = cand[np.argmin(np.abs(q[cand] * r[cand] / 1024.0 - eff))]
    return out


def _resolve(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if (p / "curveset.json").is_file():
        return p.resolve()
    q = DATA_DIR / str(name_or_path)
    if (q / "curveset.json").is_file():
        return q.resolve()
    avail = sorted(x.name for x in DATA_DIR.iterdir() if (x / "curveset.json").is_file()) if DATA_DIR.is_dir() else []
    raise CurvesetError(f"curveset {name_or_path!r} not found; embedded: {avail}")


@lru_cache(maxsize=16)
def _load(path_str: str, verify: bool, stamp: tuple[int, ...] = ()) -> CurveSet:
    d = Path(path_str)
    meta = json.loads((d / "curveset.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise CurvesetError(f"{d}: unsupported format_version {meta.get('format_version')!r}")
    npz = d / "curves.npz"
    if verify:
        digest = sha256_file(npz)
        if digest != meta.get("sha256"):
            raise CurvesetError(f"{d}: SHA-256 mismatch for curves.npz ({digest} != {meta.get('sha256')})")
    with np.load(npz, allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    snr = np.asarray(arr["snr_db"], dtype=np.float64)
    if snr.ndim != 1 or snr.size < 2 or np.any(np.diff(snr) <= 0):
        raise CurvesetError("snr_db must be strictly increasing")
    raw = np.asarray(arr["bler"], dtype=np.float64)
    m, k, s = raw.shape
    if s != snr.size or len(meta["modcods"]) != m:
        raise CurvesetError("bler shape inconsistent with snr_db / modcods")
    n_re = np.asarray(arr["n_re"], dtype=np.int64)
    if not np.all(n_re == n_re[:1]):
        raise CurvesetError("all modcods must share the reference block sizes")
    clean = np.stack([np.stack([_clean_curve(raw[i, j]) for j in range(k)]) for i in range(m)])
    curve_of = _map_modcods(meta["modcods"])
    beta = None
    if meta.get("eesm_beta") is not None:
        b = np.array([np.nan if v is None else float(v) for v in meta["eesm_beta"]])
        beta = b[curve_of]
    return CurveSet(
        name=str(meta.get("name", d.name)),
        meta=meta,
        snr_db=snr,
        bler=clean,
        n_re_ref=n_re[0].astype(np.float64),
        tbs=np.asarray(arr["tbs"], dtype=np.int64),
        curve_of_modcod=curve_of,
        eesm_beta=beta,
        path=d,
    )


def load_curveset(name_or_path: str | Path = DEFAULT_CURVESET, *, verify: bool = True) -> CurveSet:
    """Load (cached) an embedded curveset by name or a curveset directory; verifies
    ``format_version`` and the SHA-256 of ``curves.npz``.

    PT-BR: Carrega (com cache) um curveset embutido pelo nome ou um diretório de curveset; verifica ``format_version`` e
    o SHA-256 de ``curves.npz``.
    """
    d = _resolve(name_or_path)
    stamp = tuple(
        int(x) for f in ("curveset.json", "curves.npz") for x in ((d / f).stat().st_mtime_ns, (d / f).stat().st_size)
    )
    return _load(str(d), verify, stamp)
