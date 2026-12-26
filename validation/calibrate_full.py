"""TR 38.901 §7.8.2 full calibration (Tab. 7.8-2) of the stochastic cluster channel
(``fading/stochastic_38901`` + ``shadowing/lsp_coupled``); spec: docs/specs/calibration.md §4;
results and investigation: docs/validation.md §2.

Per drop the large scale comes from the engine; the small scale is evaluated *offline* from the
rays of the fading component at t = 0 (the same RaySet the engine uses), with the antenna
configurations of Tab. 7.8-2 built explicitly:

* config 1: BS M=4, N=4, P=2, M_g=1, N_g=2, d=0.5λ, d_g=2.5λ, ±45° X-pol; port 0 = the 16
  +45° elements of panel 0 with the column-tilt weights of eq. 7.3-1 (downtilt of Tab. 7.8-1:
  102° UMa/UMi, 110° InH) and no horizontal panning.
* config 2: BS M=N=2, P=1 (vertical), every element one port.
* UE: 1 element pair, X-pol 0°/90°, isotropic, orientation Ω_UT,α ~ U[0,360) (layout),
  Ω_UT,β = 90° (``--ue-beta``, Tab. 7.8-2 read literally in the §7.1.3 rotation), Ω_UT,γ = 0°.
  Only this script applies Ω_UT,β; the engine keeps β = 0.

Metrics (calibration.md §4.2): (1) coupling gain of the serving cell, from the RSRP of port 0
(|H|² averaged over the RBs and the two UE antennas, eq. C-1 with fading); serving cell =
max RSRP; (2) wideband SIR (all cells at full power; the ``top_k`` strongest links per UE are
evaluated with fading, the rest with their large-scale gain); (3) DS and circular ASD/ASA/ZSD/
ZSA of the serving link (TR 25.996 Annex A, as Tab. 7.8-2 requires; ray powers incl. the LOS
ray, no antenna weighting; the eq. A-1 circular std is kept as ``*_circ_*``); (4)
config 2: largest/smallest eigenvalue of H^H H per PRB (= squared singular values, dB, small
scale + antenna only, no pathloss) and their ratio.

Outputs ``validation/results/full_calibration/<campaign>.csv`` (percentiles 0..100 of every
metric) and ``summary_<campaign>.csv``: comparison with the 3GPP R1-165975 reference
(``tests/calibration/r1_165975_full.csv``, scripts/calibrate_extract_r1_165975.py) by the C-3
rule; ``--merge`` joins the per-campaign summaries of one UE downtilt into ``summary.csv``
(campaigns can run in separate processes); ``--report VARIANT`` prints the pass/fail matrix.

    python validation/calibrate_full.py                # all 24 campaigns: uma/umi/inh x 6/30/60/70 GHz x configs 1, 2
    python validation/calibrate_full.py uma:6:1 --drops 3
    python validation/calibrate_full.py --merge
    python validation/calibrate_full.py --report v17
    python validation/calibrate_full.py uma:30:1 umi:30:1 --drops 10 --jobs 4   # parallel + merge

Finished drops are cached in ``results/full_calibration/cache/<campaign>/`` (not versioned), so
an interrupted run continues where it stopped when re-run with the same arguments.

PT-BR: Calibração completa da TR 38.901 §7.8.2 (Tab. 7.8-2) do canal estocástico por clusters
(``fading/stochastic_38901`` + ``shadowing/lsp_coupled``); especificação: docs/specs/calibration.md
§4; resultados e investigação: docs/validation.md §2. Em cada drop a grande escala vem do motor e a
pequena escala é avaliada *offline* a partir dos raios do componente de desvanecimento em t = 0, com
as antenas da Tab. 7.8-2 montadas explicitamente (configuração 1: painel 4×4×2 X-pol ±45°, 2
painéis, porta 0 = os 16 elementos +45° do painel 0 com os pesos de tilt de coluna; configuração 2:
2×2 vertical, uma porta por elemento; UE: par X-pol 0°/90° isotrópico, Ω_UT,α aleatório,
Ω_UT,β = 90° (``--ue-beta``; só este script aplica, o motor mantém β = 0), Ω_UT,γ = 0°). Métricas:
ganho de acoplamento pelo RSRP da porta 0, SIR de banda larga, DS e ASD/ASA/ZSD/ZSA do enlace
servidor (Anexo A da TR 25.996) e, na configuração 2, os autovalores de HᴴH por PRB. Gera os CSVs
por campanha e os resumos comparados com o R1-165975 pela regra C-3; ``--merge`` junta os resumos
de um downtilt do UE em ``summary.csv`` e ``--report VARIANTE`` imprime a matriz de aprovação. Sem
argumentos roda as 24 campanhas. Os drops concluídos ficam em cache, então uma rodada interrompida
continua de onde parou.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "full_calibration"
REF_FULL = ROOT / "tests" / "calibration" / "r1_165975_full.csv"
_spec = importlib.util.spec_from_file_location("vektorran_calibrate", ROOT / "scripts" / "calibrate.py")
assert _spec is not None and _spec.loader is not None
cal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)

METRICS_1 = ("coupling_gain_db", "sir_db", "ds_log10_s", "asd_log10_deg", "asa_log10_deg", "zsd_log10_deg",
             "zsa_log10_deg")  # fmt: skip
METRICS_2 = ("coupling_gain_db", "sir_db", "eig_max_db", "eig_min_db", "eig_ratio_db")
CAMPAIGNS = tuple(f"{s}:{f}:{c}" for s in ("uma", "umi", "inh") for f in (6, 30, 60, 70) for c in (1, 2))
#: UE array downtilt Ω_UT,β of Tab. 7.8-2 (degrees).
# PT: downtilt Ω_UT,β do arranjo do UE da Tab. 7.8-2 (graus).
UE_BETA_DEG = 90.0


# ============================================================================ antennas
class PortArray:
    """Array model (``channel.fading.rays.ArrayModel``) whose 'elements' are ports: the
    element fields of ``panel`` combined with the weight matrix ``w`` [E, P] (steering included).
    Elements with zero weight on every port are dropped before the field evaluation (same
    positions and slants, so the result is unchanged; config 1 evaluates 16 of 32 elements).

    PT-BR: Modelo de arranjo cujos 'elementos' são portas: os campos dos elementos de ``panel``
    combinados com a matriz de pesos ``w`` [E, P] (steering incluído). Elementos com peso nulo em
    todas as portas são descartados antes do cálculo dos campos (mesmas posições e slants, então o
    resultado não muda; a config 1 avalia 16 de 32 elementos)."""

    def __init__(self, panel, w: np.ndarray):  # type: ignore[no-untyped-def]
        w = np.asarray(w, dtype=complex)
        nz = np.flatnonzero(np.any(np.abs(w) > 0, axis=1))
        if nz.size < w.shape[0]:
            sub = copy.copy(panel)
            sub.element_pos = panel.element_pos[nz]
            sub.element_pol = panel.element_pol[nz]
            sub.element_slant = panel.element_slant[nz]
            sub.n_elements = int(nz.size)
            sub.weights = panel.weights[
                nz
            ]  # large-scale weights, unused here / PT: pesos de grande escala, não usados aqui
            panel, w = sub, w[nz]
        self.panel = panel
        self.w = w
        self.n_elements = self.w.shape[1]
        # all kept elements with the same slant: identical element fields, so the port field is
        # one element field times the array factor (a @ w)
        # PT: todos os elementos mantidos com o mesmo slant: campos de elemento idênticos, então o
        # campo da porta é o campo de um elemento vezes o fator de arranjo (a @ w)
        self._one = None
        if panel.n_elements > 1 and np.all(panel.element_slant == panel.element_slant[0]):
            one = copy.copy(panel)
            one.element_pos, one.element_pol = panel.element_pos[:1], panel.element_pol[:1]
            one.element_slant, one.n_elements = panel.element_slant[:1], 1
            self._one = one

    def field(self, theta, phi, orient):  # type: ignore[no-untyped-def]
        a = self.panel.steering(theta, phi, orient)  # [...,E]
        if self._one is not None:
            ft, fp = self._one.field_gcs(theta, phi, orient)  # [...,1]
            af = a @ self.w
            return ft * af, fp * af
        ft, fp = self.panel.field_gcs(theta, phi, orient)  # [...,E]
        return (ft * a) @ self.w, (fp * a) @ self.w

    def phase(self, theta, phi, orient):  # type: ignore[no-untyped-def]
        return None

    def ref_gain_lin(self, theta, phi, orient):  # type: ignore[no-untyped-def]  # pragma: no cover
        return np.ones(np.shape(theta))


def bs_array(config: int, tilt_deg: float) -> PortArray:
    from vektorran.antenna.tr38901 import Tr38901Panel, column_tilt_weights

    if config == 1:
        panel = Tr38901Panel(m=4, n=4, p=2, m_g=1, n_g=2, d_h=0.5, d_v=0.5, d_gh=2.5, d_gv=2.5, weighting="element")
        e = panel.n_elements
        # element index = ((((p*M_g + m_g)*N_g + n_g)*N + n)*M + m) (panel_element_positions)
        w = np.zeros((e, 1), dtype=complex)
        wv = column_tilt_weights(4, 0.5, tilt_deg)
        for n in range(4):
            for m in range(4):
                w[n * 4 + m, 0] = wv[m] / 2.0  # pol 0, panel (0,0); ||w|| = 1
        return PortArray(panel, w)
    panel = Tr38901Panel(m=2, n=2, p=1, d_h=0.5, d_v=0.5, pol_slants_deg=[0.0], weighting="element")
    return PortArray(panel, np.eye(panel.n_elements))


def ue_array() -> PortArray:
    from vektorran.antenna.tr38901 import Tr38901Panel

    panel = Tr38901Panel(element="isotropic", m=1, n=1, p=2, pol_slants_deg=[0.0, 90.0], weighting="element")
    return PortArray(panel, np.eye(2))


# ============================================================================ metrics
def circular_as_deg(power: np.ndarray, ang_deg: np.ndarray) -> np.ndarray:
    """Circular std of TR 38.901 eq. A-1: sqrt(-2 ln|Σ P e^{jφ}/Σ P|), degrees; rows (diagnostic).

    PT-BR: Desvio-padrão circular da eq. A-1 da TR 38.901, em graus, por linha (diagnóstico)."""
    z = np.sum(power * np.exp(1j * np.radians(ang_deg)), axis=1) / np.sum(power, axis=1)
    return np.degrees(np.sqrt(-2.0 * np.log(np.clip(np.abs(z), 1e-12, 1.0))))


def _annex_a_eval(p: np.ndarray, ang_deg: np.ndarray, shift: np.ndarray) -> np.ndarray:
    # rms of the wrapped angles around their power-weighted mean for a rotation ``shift`` [K,1]
    # PT: rms dos ângulos (com wrap) em torno da média ponderada para uma rotação ``shift`` [K,1]
    a = (ang_deg + shift + 180.0) % 360.0 - 180.0
    mu = (p * a).sum(axis=1, keepdims=True)
    t = (a - mu + 180.0) % 360.0 - 180.0
    return np.sqrt((p * t**2).sum(axis=1))


def annex_a_as_deg(
    power: np.ndarray, ang_deg: np.ndarray, step_deg: float = 0.5, coarse_deg: float = 5.0
) -> np.ndarray:
    """TR 25.996 Annex A angle spread: power-weighted rms of the wrapped angles around their
    mean, minimized over a common rotation Δ; degrees; rows. Δ is searched on a ``coarse_deg``
    grid over [0, 360) and then refined with ``step_deg`` within ±``coarse_deg`` of the best
    coarse value (per row).

    PT-BR: Espalhamento angular do Anexo A da TR 25.996: rms ponderado por potência dos ângulos
    (com wrap) em torno da média, minimizado sobre uma rotação comum Δ; graus; por linha. Δ é
    buscado numa grade de ``coarse_deg`` em [0, 360) e refinado com passo ``step_deg`` em
    ±``coarse_deg`` em torno do melhor valor grosso (por linha)."""
    p = power / power.sum(axis=1, keepdims=True)
    k = power.shape[0]
    best = np.full(k, np.inf)
    best_d = np.zeros(k)
    for d in np.arange(0.0, 360.0, coarse_deg):
        v = _annex_a_eval(p, ang_deg, np.full((k, 1), d))
        better = v < best
        best = np.where(better, v, best)
        best_d = np.where(better, d, best_d)
    for dd in np.arange(-coarse_deg, coarse_deg + 0.5 * step_deg, step_deg):
        best = np.minimum(best, _annex_a_eval(p, ang_deg, (best_d + dd)[:, None]))
    return best


def rms_ds_s(power: np.ndarray, tau: np.ndarray) -> np.ndarray:
    p = power / power.sum(axis=1, keepdims=True)
    m = (p * tau).sum(axis=1)
    return np.sqrt(np.maximum((p * tau**2).sum(axis=1) - m**2, 0.0))


def prb_eigs(H: np.ndarray) -> np.ndarray:
    """H [K,F,R,T] -> eigenvalues of H^H H per (link, PRB) [K,F,min(R,T)] (descending)."""
    g = (
        np.einsum("kfrt,kfrs->kfts", H.conj(), H)
        if H.shape[3] <= H.shape[2]
        else np.einsum("kfrt,kfst->kfrs", H, H.conj())
    )
    ev = np.linalg.eigvalsh(g)[..., ::-1]
    return np.maximum(ev.real, 1e-30)


#: Model variants (docs/validation.md §2.1): ``v17`` (default: TR 38.901 V17 tables, SF of the
#: coupling gain = SF of the correlated LSP vector), ``2016`` (TR 38.900 V14.0.0 tables of the 2016
#: campaigns: UMa/UMi O2I column and the whole InH-Office column), ``*_sf_indep`` (coupling-gain SF
#: drawn independently of DS/AS, as by a separate shadowing model), ``*_cnlos`` (probe: C_θ^NLOS
#: also for LOS links, i.e. without the K-factor correction of eq. 7.5-15; §2.1 item 11).
#: PT: Variantes do modelo (docs/validation.md §2.1): ``v17`` (padrão: tabelas da TR 38.901 V17, SF do
#: ganho de acoplamento = SF do vetor de LSPs correlacionados), ``2016`` (tabelas da TR 38.900 V14.0.0
#: das campanhas de 2016: coluna O2I de UMa/UMi e toda a coluna InH-Office), ``*_sf_indep`` (SF do
#: ganho de acoplamento sorteado independente de DS/AS, como num modelo de sombreamento separado),
#: ``*_cnlos`` (sonda: C_θ^NLOS também para enlaces LOS, i.e. sem a correção de fator K da eq. 7.5-15;
#: §2.1 item 11).
VARIANTS = ("v17", "v17_sf_indep", "2016", "2016_sf_indep", "2016_sf_indep_cnlos")


def _campaign_overrides(scen: str, fc: float, top_k: int, variant: str = "v17") -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    tv = "2016" if variant.startswith("2016") else "v17"
    camp = cal.Campaign(scen, fc)
    ov = camp.overrides()
    if "sf_indep" in variant:
        ov["channel.shadowing"] = {"name": "spatial", "params": {}}
    else:
        ov["channel.shadowing"] = {"name": "lsp_coupled", "params": {"table_version": tv}}
    ov["channel.fading"] = {
        "name": "stochastic_38901",
        "params": {
            "top_k_cells": top_k,
            "antenna_normalization": "none",
            "table_version": tv,
            "los_zenith_scaling": not variant.endswith("_cnlos"),
        },
    }
    return ov


def run_drop(  # type: ignore[no-untyped-def]
    sim, config: int, tilt: float, max_chunk: int = 256, ue_beta_deg: float = UE_BETA_DEG
) -> dict[str, np.ndarray]:
    from vektorran.channel.fading.rays import freq_kernel, ray_coefficients, rb_frequencies

    fad = sim.fading
    # link selection + per-pair cluster parameters, as the first ``fad.channel`` call does (same
    # hash-seed draw) but without building the unused SISO coefficients
    # PT: seleção de enlaces + parâmetros de cluster por par, como a primeira chamada de
    # ``fad.channel`` (mesmo sorteio da semente de hash), mas sem construir os coeficientes SISO não usados
    if fad._seed is None:
        fad._seed = int(sim.rng["fading"].integers(0, 2**63 - 1))
    fad._refresh(sim.links, 0.0)
    geo = fad._geo
    rs_all = fad._rays(geo, 0.0)
    info = sim.info
    n_c, n_u = info.n_cells, info.n_ues
    tx, rx = bs_array(config, tilt), ue_array()
    # UE array orientation of Tab. 7.8-2: Ω_UT,α = random bearing (layout), Ω_UT,β = 90°, Ω_UT,γ = 0°
    # PT: orientação do arranjo do UE da Tab. 7.8-2: Ω_UT,α = azimute aleatório (layout), Ω_UT,β = 90°, Ω_UT,γ = 0°
    ue_orient = np.array(geo.ue_orient, dtype=float, copy=True)
    ue_orient[:, 1] = ue_beta_deg
    ue_orient[:, 2] = 0.0
    f = rb_frequencies(info.n_rb, info.scs_hz, 1)
    k_all = geo.cells.size
    starts = rs_all.path_starts
    rsrp = np.empty(k_all)
    H_keep: dict[int, np.ndarray] = {}
    links = sim.links
    cg_ls = np.asarray(links.coupling_db, dtype=float)
    g_ant = np.asarray(links.antenna_gain_db, dtype=float)
    base = cg_ls - g_ant  # -PL - O2I + SF [C,U]
    for lo in range(0, k_all, max_chunk):
        sl = slice(lo, min(lo + max_chunk, k_all))
        rs = type(rs_all)(*(getattr(rs_all, fld)[sl] if fld not in ("los", "path_starts") else getattr(rs_all, fld)
                            for fld in rs_all.__dataclass_fields__))  # fmt: skip
        c = ray_coefficients(rs, tx, rx, geo.bs_orient[sl], ue_orient[sl])  # [k,Rr,R,T]
        cp = np.add.reduceat(c, starts, axis=1)  # [k,P,R,T]
        E = freq_kernel(rs.tau_s, f)  # [k,P,F]
        H = np.einsum("kprt,kpf->kfrt", cp, E)  # [k,F,R,T]
        rsrp[sl] = np.mean(np.abs(H[..., 0]) ** 2, axis=(1, 2))
        if config == 2:
            for j, kk in enumerate(range(sl.start, sl.stop)):
                H_keep[kk] = H[j]
    cg = base.copy()
    det = np.zeros((n_c, n_u), dtype=bool)
    cg[geo.cells, geo.ues] = base[geo.cells, geo.ues] + 10.0 * np.log10(np.maximum(rsrp, 1e-30))
    det[geo.cells, geo.ues] = True
    # non-detailed links keep their large-scale gain (antenna gain in the LOS direction)
    cg = np.where(det, cg, cg_ls)
    u = np.arange(n_u)
    serv = np.argmax(np.where(det, cg, -np.inf), axis=0)
    p = 10.0 ** (cg / 10.0)
    s = p[serv, u]
    out = {"coupling_gain_db": cg[serv, u], "sir_db": 10.0 * np.log10(s / (p.sum(axis=0) - s))}
    row = np.full((n_c, n_u), -1, dtype=np.int64)
    row[geo.cells, geo.ues] = np.arange(k_all)
    ks = row[serv, u]
    pw = rs_all.power[ks]
    path_p = np.add.reduceat(pw, starts, axis=1)
    out["ds_log10_s"] = np.log10(np.maximum(rms_ds_s(path_p, rs_all.tau_s[ks]), 1e-12))
    for name, ang in (("asd", rs_all.aod), ("asa", rs_all.aoa), ("zsd", rs_all.zod), ("zsa", rs_all.zoa)):
        # Tab. 7.8-2 metric 3: "circular angle spread definition of TR 25.996" (Annex A: rms of the
        # wrapped angles minimized over a common shift); the circular std of TR 38.901 eq. A-1 is kept
        # as a diagnostic (``*_circ_*``)
        # PT: Tab. 7.8-2 métrica 3: "definição circular de espalhamento angular da TR 25.996" (Anexo A: rms
        # dos ângulos com wrap minimizado sobre um deslocamento comum); o desvio circular da eq. A-1 da
        # TR 38.901 fica como diagnóstico (``*_circ_*``)
        out[f"{name}_log10_deg"] = np.log10(np.maximum(annex_a_as_deg(pw, ang[ks]), 1e-6))
        out[f"{name}_circ_log10_deg"] = np.log10(np.maximum(circular_as_deg(pw, ang[ks]), 1e-6))
    if config == 2:
        H = np.stack([H_keep[int(k)] for k in ks])  # [U,F,2,4]
        ev = prb_eigs(H)  # [U,F,2]
        out["eig_max_db"] = 10.0 * np.log10(ev[..., 0]).ravel()
        out["eig_min_db"] = 10.0 * np.log10(ev[..., -1]).ravel()
        out["eig_ratio_db"] = (10.0 * np.log10(ev[..., 0] / ev[..., -1])).ravel()
    return out


def run_campaign(
    scen: str,
    fc: float,
    config: int,
    drops: int = 10,
    seed: int = 1,
    top_k: int = 20,
    cache: Path | None = None,
    variant: str = "v17",
    ue_beta_deg: float = UE_BETA_DEG,
) -> dict:
    """Run ``drops`` drops (drop d uses seed + d; ``Simulator.reset`` rebuilds everything, so a
    drop does not depend on the previous ones). With ``cache``, every finished drop is stored
    as ``<cache>/drop_<seed+d>_k<top_k>_b<ue_beta_deg>_m4.npz`` and reused: an interrupted
    campaign resumes. ``ue_beta_deg``: UE array downtilt Ω_UT,β (Tab. 7.8-2: 90°).

    PT-BR: Roda ``drops`` drops (o drop d usa seed + d; ``Simulator.reset`` reconstrói tudo, então um
    drop não depende dos anteriores). Com ``cache``, cada drop concluído é salvo e reaproveitado: uma
    campanha interrompida continua de onde parou. ``ue_beta_deg``: downtilt Ω_UT,β do arranjo do UE
    (Tab. 7.8-2: 90°)."""
    from vektorran.core.engine import Simulator

    tilt = 110.0 if scen == "inh" else 102.0
    sim = None
    acc: dict[str, list[np.ndarray]] = {}
    for d in range(drops):
        f = None if cache is None else cache / f"drop_{seed + d}_k{top_k}_b{ue_beta_deg:g}_m4.npz"
        if f is not None and f.exists():
            with np.load(f) as z:
                res = {k: z[k] for k in z.files}
        else:
            if sim is None:
                sim = Simulator("3gpp_uma", seed=seed + d, overrides=_campaign_overrides(scen, fc, top_k, variant))
            else:
                sim.reset(seed + d)
            res = run_drop(sim, config, tilt, ue_beta_deg=ue_beta_deg)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f.stem + ".tmp.npz")
                np.savez_compressed(tmp, **res)
                tmp.replace(f)  # atomic: a killed run never leaves a truncated drop
        for k, v in res.items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def load_full_reference(path: Path = REF_FULL) -> dict | None:
    """{(scenario, fc_ghz, config, metric): {"p","mean","std"}} or None (same CSV layout as R1-165974)."""
    if not path.exists():
        return None
    rows: dict[tuple, list[dict[str, str]]] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(line for line in fh if not line.startswith("#")):
            rows.setdefault((r["scenario"], float(r["fc_ghz"]), int(r["config"]), r["metric"]), []).append(r)
    return {
        k: {c: np.array([float(r[c if c != "p" else "percentile"]) for r in v]) for c in ("p", "mean", "std")}
        for k, v in rows.items()
    }


def compare_metric(metric: str, samples: np.ndarray, ref: dict) -> dict:
    """C-3 comparison (calibration.md §4.3): |Δ(p)| ≤ max(1 dB, 2s) for dB metrics and
    max(0.05, 2s) for the log10 DS/AS metrics; KS distance to the mean reference CDF.

    PT-BR: Comparação C-3: |Δ(p)| ≤ max(1 dB, 2s) para métricas em dB e max(0,05, 2s) para DS/AS em
    log10; distância KS até a CDF média de referência."""
    c = cal.compare(samples, {**ref, "min": None, "max": None})
    if "log10" in metric:
        c["tol"] = np.maximum(0.05, 2.0 * np.interp(c["p"], ref["p"], ref["std"]))
        c["pass"] = np.abs(c["delta"]) <= c["tol"]
    return c


def summarize(rows: list[dict], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()})


_SHORT = {"coupling_gain_db": "CG", "sir_db": "SIR", "ds_log10_s": "DS", "asd_log10_deg": "ASD",
          "asa_log10_deg": "ASA", "zsd_log10_deg": "ZSD", "zsa_log10_deg": "ZSA", "eig_max_db": "σ1",
          "eig_min_db": "σ2", "eig_ratio_db": "σ1/σ2"}  # fmt: skip


def row_beta(r: dict) -> float:
    """UE downtilt of a summary row (rows written before the column existed used β = 0).

    PT-BR: Downtilt do UE de uma linha de resumo (linhas anteriores à coluna usavam β = 0)."""
    v = r.get("ue_beta_deg")
    return 0.0 if v in (None, "") else float(v)


def report(rows: list[dict], variant: str = "v17", ue_beta_deg: float = UE_BETA_DEG) -> str:
    """Markdown pass/fail matrix (campaign × metric) of the summary rows of ``variant`` and UE
    downtilt ``ue_beta_deg``: ✓ = C-3 pass, otherwise ✗ with the worst |Δ|/tol over p5..p95 and
    the KS distance ("ks" when only KS fails).

    PT-BR: Matriz markdown de aprovação (campanha × métrica) das linhas de resumo de ``variant`` e
    downtilt do UE ``ue_beta_deg``: ✓ = passa C-3, senão ✗ com o pior |Δ|/tol em p5..p95 e a
    distância KS ("ks" quando só o KS falha)."""
    order = {s: i for i, s in enumerate(("uma", "umi", "inh"))}
    camps: dict[str, dict[str, str]] = {}
    for r in rows:
        if r.get("variant", "v17") != variant or r["metric"] not in _SHORT or not r.get("ks"):
            continue
        if row_beta(r) != ue_beta_deg:
            continue
        worst = max(abs(float(r[f"d_p{p}"])) / float(r[f"tol_p{p}"]) for p in (5, 10, 50, 90, 95))
        ks = float(r["ks"])
        if worst <= 1.0 and ks <= 0.05:
            cell = "✓"
        elif worst <= 1.0:
            cell = f"✗ ks {ks:.3f}"
        else:
            cell = f"✗ {worst:.2f} / {ks:.3f}"
        camps.setdefault(r["campaign"], {})[_SHORT[r["metric"]]] = cell
    cols = list(_SHORT.values())
    out = ["| campaign | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for c in sorted(camps, key=lambda c: (order.get(c.split(":")[0], 9), int(c.split(":")[2]), float(c.split(":")[1]))):
        out.append(f"| {c} | " + " | ".join(camps[c].get(k, "") for k in cols) + " |")
    return "\n".join(out)


def ks_one_sigma(ref: dict) -> float:
    """KS distance of a CDF shifted by one across-company standard deviation (taken at the median)
    from the mean reference CDF: s(p50) · 0.8 / (x̄(p90) − x̄(p10)). It is the KS that a company one
    standard deviation away from the mean would get, used to express a KS miss in units of the
    spread between the reference companies (docs/validation.md §2.1 item 11).
    0.8 / (x̄(p90) − x̄(p10)) is the mean CDF density between p10 and p90, not its peak (about 22 %
    lower for a Gaussian), so the result is an under-estimate and KS / ks_one_sigma is
    conservative (over-stated). It ignores the sampling noise of our own run (10 drops: KS ±0.01)
    and the small number of companies (5 at InH 60 GHz), and is not meaningful when the companies
    agree more closely than that noise.

    PT-BR: Distância KS de uma CDF deslocada de um desvio-padrão entre empresas (tomado na mediana)
    em relação à CDF média de referência: s(p50) · 0,8 / (x̄(p90) − x̄(p10)). É o KS que uma empresa a
    um desvio-padrão da média teria; serve para exprimir uma falha de KS em unidades da dispersão
    entre as empresas de referência (docs/validation.md §2.1 item 11). 0,8 / (x̄(p90) − x̄(p10)) é a
    densidade média da CDF entre p10 e p90, não o seu pico (cerca de 22 % menor para uma
    gaussiana), então o resultado é subestimado e KS / ks_one_sigma é conservador (superestimado).
    Ignora o ruído de amostragem da nossa rodada (10 drops: KS ±0,01) e o número pequeno de
    empresas (5 em InH 60 GHz), e não tem sentido quando as empresas concordam mais do que esse
    ruído."""
    m = lambda q: float(np.interp(q, ref["p"], ref["mean"]))  # noqa: E731
    return float(np.interp(50.0, ref["p"], ref["std"])) * 0.8 / abs(m(90.0) - m(10.0))


def sigma_report(rows: list[dict], variant: str, ue_beta_deg: float = UE_BETA_DEG) -> str:
    """Markdown table of the summary rows of ``variant`` that miss only the KS criterion or fail:
    KS, ``ks_one_sigma`` of the reference and their ratio (the KS miss in company standard
    deviations).

    PT-BR: Tabela markdown das linhas de resumo de ``variant`` que falham (ou só no KS): KS,
    ``ks_one_sigma`` da referência e a razão entre eles (a falha de KS em desvios-padrão entre
    empresas)."""
    ref = load_full_reference() or {}
    out = ["| campaign | metric | KS | KS of 1 company σ | ratio |", "|---|---|---|---|---|"]
    for r in rows:
        if r.get("variant", "v17") != variant or r["metric"] not in _SHORT or not r.get("ks"):
            continue
        if row_beta(r) != ue_beta_deg or float(r["ks"]) <= 0.05:
            continue
        s, f, cfg = r["campaign"].split(":")
        key = (s, float(f), int(cfg), r["metric"])
        if key not in ref:
            continue
        k1 = ks_one_sigma(ref[key])
        ks = float(r["ks"])
        out.append(f"| {r['campaign']} | {_SHORT[r['metric']]} | {ks:.3f} | {k1:.3f} | {ks / k1:.2f} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaigns", nargs="*", default=list(CAMPAIGNS), help="scenario:fc_ghz:config")
    ap.add_argument("--drops", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--merge", action="store_true", help="only merge the per-campaign summaries into summary.csv")
    ap.add_argument("--report", metavar="VARIANT", help="print the markdown pass/fail matrix of summary.csv")
    ap.add_argument("--sigma-report", metavar="VARIANT",
                    help="print the KS misses of summary.csv in units of the across-company spread")  # fmt: skip
    ap.add_argument("--jobs", type=int, default=1, help="campaigns run in parallel processes (then merged)")
    ap.add_argument("--no-cache", action="store_true", help="do not store/reuse finished drops")
    ap.add_argument("--variant", default="v17", choices=VARIANTS, help="model variant (see VARIANTS)")
    ap.add_argument("--ue-beta", type=float, default=UE_BETA_DEG, help="UE array downtilt Ω_UT,β (Tab. 7.8-2: 90)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.jobs > 1 and not a.merge:
        import subprocess
        import time

        base = [sys.executable, str(Path(__file__).resolve()), "--drops", str(a.drops), "--seed", str(a.seed),
                "--top-k", str(a.top_k), "--variant", a.variant, "--ue-beta", str(a.ue_beta)]  # fmt: skip
        base += ["--no-cache"] if a.no_cache else []
        todo, running, rc = list(a.campaigns), [], 0
        while todo or running:
            while todo and len(running) < a.jobs:
                running.append(subprocess.Popen([*base, todo.pop(0)]))
            time.sleep(2.0)
            for pr in [pr for pr in running if pr.poll() is not None]:
                rc |= pr.returncode
                running.remove(pr)
        main(["--merge", "--ue-beta", str(a.ue_beta)])
        return rc
    if a.merge:
        # only the rows of the selected UE downtilt (``--ue-beta``), so runs with another β
        # (``*_b<β>`` files) never mix into or overwrite the cells of the default runs
        # PT: só as linhas do downtilt do UE selecionado (``--ue-beta``), para que rodadas com outro β
        # (arquivos ``*_b<β>``) nunca se misturem nem sobrescrevam as células das rodadas padrão
        rows: list[dict] = []
        for f in sorted(OUT.glob("summary_*.csv")):
            with open(f, encoding="utf-8") as fh:
                rows += [r for r in csv.DictReader(fh) if row_beta(r) == a.ue_beta]
        summarize(rows, OUT / "summary.csv")
        return 0
    if a.sigma_report:
        with open(OUT / "summary.csv", encoding="utf-8") as fh:
            txt = sigma_report(list(csv.DictReader(fh)), a.sigma_report, a.ue_beta)
        sys.stdout.buffer.write((txt + "\n").encode("utf-8"))
        return 0
    if a.report:
        with open(OUT / "summary.csv", encoding="utf-8") as fh:
            txt = report(list(csv.DictReader(fh)), a.report, a.ue_beta)
        sys.stdout.buffer.write((txt + "\n").encode("utf-8"))
        return 0
    ref = load_full_reference()
    pct = np.arange(101)
    for c in a.campaigns:
        s, f, cfg = c.split(":")
        tag = f"{s}_{f}ghz_cfg{cfg}" + ("" if a.variant == "v17" else f"_{a.variant}")
        tag += "" if a.ue_beta == UE_BETA_DEG else f"_b{a.ue_beta:g}"
        cache = None if a.no_cache else OUT / "cache" / tag
        res = run_campaign(s, float(f), int(cfg), a.drops, a.seed, a.top_k, cache, a.variant, a.ue_beta)
        with open(OUT / f"{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["percentile", *res])
            q = {k: np.percentile(v, pct) for k, v in res.items()}
            for i, p in enumerate(pct):
                w.writerow([int(p)] + [f"{q[k][i]:.4f}" for k in res])
        summary = []
        for k, v in res.items():
            line: dict = {"campaign": c, "variant": a.variant, "ue_beta_deg": a.ue_beta, "metric": k, "n": v.size,
                          "drops": a.drops}  # fmt: skip
            key = (s, float(f), int(cfg), k.replace("_circ", ""))
            if ref is not None and key in ref:
                cmp_ = compare_metric(k, v, ref[key])
                for p, o, r_, d, t in zip(
                    cmp_["p"], cmp_["ours"], cmp_["ref"], cmp_["delta"], cmp_["tol"], strict=True
                ):
                    line[f"p{int(p)}"] = float(o)
                    line[f"ref_p{int(p)}"] = float(r_)
                    line[f"d_p{int(p)}"] = float(d)
                    line[f"tol_p{int(p)}"] = float(t)
                line["ks"] = cmp_["ks"]
                line["pass"] = bool(cmp_["pass"].all()) and cmp_["ks"] <= 0.05
            else:
                for p, o in zip((5, 10, 50, 90, 95), np.percentile(v, (5, 10, 50, 90, 95)), strict=True):
                    line[f"p{p}"] = float(o)
            summary.append(line)
            print(f"{c:<10} {k:<18} p50={line['p50']:9.3f} pass={line.get('pass', '-')}", flush=True)
        summarize(summary, OUT / f"summary_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
