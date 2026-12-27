"""Validation tooling (docs/validation.md): explicit wrap-around, the black-box comparison
(re-run against reference CSVs when ``VEKTORRAN_REFERENCE_DATA`` points to them; reference data
is private and not distributed) and the full-calibration (TR 38.901 §7.8.2) metrics."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "validation"
# private reference data (generic CSV format of validation/compare_reference.py); tests skip without it
REF = Path(os.environ["VEKTORRAN_REFERENCE_DATA"]) if os.environ.get("VEKTORRAN_REFERENCE_DATA") else None


def _ref_dir(setup: str) -> Path | None:
    d = REF / setup if REF is not None else None
    return d if d is not None and (d / "links.csv").exists() else None


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(f"vektorran_validation_{name}", VAL / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ct = _load("compare_reference")
cf = _load("calibrate_full")


# ----------------------------------------------------------------------------- explicit wrap-around
def test_explicit_wrap_offsets() -> None:
    from vektorran.core.engine import Simulator

    over = {
        "deployment": {
            "name": "explicit",
            "params": {
                "cell_pos_m": [[-450.0, 0.0, 25.0], [0.0, 0.0, 25.0]],
                "cell_azimuth_deg": [0.0, 0.0],
                "ue_pos_m": [[450.0, 0.0, 1.5]],
                "wrap_offsets_m": ct.torus_offsets(1000.0),
            },
        },
        "antenna": {"name": "omni", "params": {}},
        "channel.pathloss": {"name": "free_space", "params": {}},
        "results.record": False,
    }
    sim = Simulator("minimal", seed=1, overrides=over)
    d3d = np.asarray(sim.links.d3d_m)[:, 0]
    # cell 0 at x = -450 has its image at +550: 100 m from the UE (not 900 m)
    assert d3d[0] == pytest.approx(np.hypot(100.0, 23.5), rel=1e-9)
    assert d3d[1] == pytest.approx(np.hypot(450.0, 23.5), rel=1e-9)
    assert int(sim.ues.serving_cell[0]) == 0
    from vektorran.deployment.explicit import Explicit

    with pytest.raises(ValueError):
        Explicit.Params(wrap_offsets_m=[[0.0, 0.0, 0.0]])


# ----------------------------------------------------------------------------- comparison helpers
def test_stats_and_ks() -> None:
    x = np.arange(101.0)
    s = ct.stats(x)
    assert s["p50"] == 50.0 and s["mean"] == 50.0
    assert ct.ks(x, x) == 0.0
    assert ct.ks(x, x + 1000.0) == 1.0
    assert len(ct.torus_offsets(10.0)) == 9 and ct.torus_offsets(10.0)[0] == [0.0, 0.0]


@pytest.mark.skipif(_ref_dir("s2_hex21_geometry") is None, reason="private reference data absent")
def test_cached_geometry_comparison_exact() -> None:
    """Same geometry, free space, AWGN, sector antennas, torus wrap: every link and every UE's
    wideband SINR must agree with the reference (constant 0.002 dB = free-space constant)."""
    cfg = ct.SETUPS["s2_hex21_geometry"]
    ref_dir = _ref_dir("s2_hex21_geometry")
    assert ref_dir is not None
    bs, ue = ct.read_csv(ref_dir / "bs.csv"), ct.read_csv(ref_dir / "ue.csv")
    links = ct.read_csv(ref_dir / "links.csv")
    ours = ct.run_ours({**cfg, "n_slots": 1}, bs, ue, "round_robin")
    ref_cg = ct.reference_coupling(links, bs["x_m"].size, ue["x_m"].size)
    assert np.max(np.abs(ours["_coupling_all"] - ref_cg)) < 0.01
    ref = ct.read_csv(ref_dir / "ue_results_round_robin.csv")
    assert np.max(np.abs(ours["wideband_sinr_db"] - ref["wideband_sinr_db"])) < 0.01


@pytest.mark.skipif(
    not (VAL / "results" / "s1_awgn_single_cell" / "se_vs_snr.csv").exists(), reason="no cached comparison"
)
def test_cached_awgn_se_matches_with_matched_overhead() -> None:
    rows = ct.read_csv(VAL / "results" / "s1_awgn_single_cell" / "se_vs_snr.csv")
    m = rows["snr_db"] >= 5.0
    rel = np.abs(rows["se_ours_matched_overhead"][m] / rows["se_ref"][m] - 1.0)
    assert np.max(rel) < 0.10 and np.median(rel) < 0.05


# ----------------------------------------------------------------------------- full-calibration metrics
def test_circular_as_t4() -> None:
    p = np.array([[1.0, 1.0]])
    assert cf.circular_as_deg(p, np.array([[-10.0, 10.0]]))[0] == pytest.approx(10.026, abs=1e-3)
    assert cf.circular_as_deg(np.array([[1.0]]), np.array([[33.0]]))[0] == pytest.approx(0.0, abs=1e-4)
    # wrap-around invariance (the reason for the circular definition)
    assert cf.circular_as_deg(p, np.array([[175.0, -175.0]]))[0] == pytest.approx(
        cf.circular_as_deg(p, np.array([[-5.0, 5.0]]))[0], abs=1e-9
    )


def test_ds_t5() -> None:
    assert cf.rms_ds_s(np.array([[1.0, 1.0]]), np.array([[0.0, 100e-9]]))[0] == pytest.approx(50e-9)


def test_annex_a_as_matches_circular_for_small_spreads() -> None:
    """TR 25.996 Annex A spread: equals the plain rms for a compact cluster anywhere on the
    circle (Δ removes the ±180° wrap) and ~ the eq. A-1 circular std for small spreads.

    PT-BR: Espalhamento do Anexo A da TR 25.996: igual ao rms simples para um cluster compacto em
    qualquer ponto do círculo e ≈ o desvio circular da eq. A-1 para espalhamentos pequenos."""
    rng = np.random.default_rng(1)
    ang = rng.normal(0.0, 5.0, (3, 400)) + np.array([[0.0], [179.0], [-90.0]])
    pw = rng.uniform(0.5, 1.5, ang.shape)
    a1 = cf.annex_a_as_deg(pw, ang, step_deg=0.5)
    p = pw / pw.sum(axis=1, keepdims=True)
    rel = ang - ang[:, :1]
    rms = np.sqrt((p * rel**2).sum(1) - (p * rel).sum(1) ** 2)
    np.testing.assert_allclose(a1, rms, rtol=1e-3)
    np.testing.assert_allclose(a1, cf.circular_as_deg(pw, ang), rtol=0.01)


def test_prb_eigs_t8() -> None:
    H = np.zeros((2, 1, 2, 4), dtype=complex)
    H[0, 0, :, :2] = np.eye(2)
    H[1, 0, :, :2] = np.diag([2.0, 1.0])
    ev = 10.0 * np.log10(cf.prb_eigs(H))
    assert ev[0, 0] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert ev[1, 0] == pytest.approx([6.0206, 0.0], abs=1e-4)


def test_config1_port_gain() -> None:
    """Port 0 of config 1 (16 elements, column tilt 102°): boresight gain at the tilt direction
    = element gain at 12° off boresight + array 10log10(16) = 19.63 dBi; config 2 has 4 single-pol ports."""
    arr = cf.bs_array(1, 102.0)
    assert np.linalg.norm(arr.w) == pytest.approx(1.0)
    orient = np.zeros((1, 3))
    ft, fp = arr.field(np.array([[102.0]]), np.array([[0.0]]), orient)
    g = 10.0 * np.log10(np.abs(ft[0, 0, 0]) ** 2 + np.abs(fp[0, 0, 0]) ** 2)
    elem = 8.0 - 12.0 * (12.0 / 65.0) ** 2  # element pattern 12° below its boresight (Tab. 7.3-1)
    assert g == pytest.approx(elem + 10.0 * np.log10(16.0), abs=0.01)
    assert cf.bs_array(2, 102.0).n_elements == 4 and cf.ue_array().n_elements == 2


def test_ue_orientation_tab_7_8_2() -> None:
    """Tab. 7.8-2 UE orientation Ω_UT,β = 90°: a θ-polarized wave arriving from the GCS y axis
    couples to the 0° (vertical) element when β = 0 and to the 90° element when β = 90°; the
    X-pol pair always captures the whole transverse field.

    PT-BR: Orientação do UE da Tab. 7.8-2 (Ω_UT,β = 90°): uma onda polarizada em θ chegando pelo
    eixo y do GCS acopla no elemento de 0° (vertical) com β = 0 e no elemento de 90° com β = 90°; o
    par X-pol sempre capta todo o campo transversal."""
    assert cf.UE_BETA_DEG == 90.0
    rx = cf.ue_array()
    th, ph = np.array([[90.0]]), np.array([[90.0]])
    for beta, on in ((0.0, 0), (90.0, 1)):
        ft, fp = rx.field(th, ph, np.array([[0.0, beta, 0.0]]))
        assert abs(ft[0, 0, on]) == pytest.approx(1.0, abs=1e-9)
        assert abs(ft[0, 0, 1 - on]) == pytest.approx(0.0, abs=1e-9)
        assert np.sum(np.abs(ft) ** 2 + np.abs(fp) ** 2) == pytest.approx(2.0, abs=1e-9)


def test_config1_port_array_uses_port0_elements_only() -> None:
    """Config 1 keeps only the 16 +45° elements of panel 0 (zero-weight elements dropped) and
    gives the same port field as the full 32-element weighting.

    PT-BR: A configuração 1 mantém apenas os 16 elementos +45° do painel 0 (elementos de peso nulo
    descartados) e dá o mesmo campo de porta que a ponderação completa de 32 elementos."""
    from vektorran.antenna.tr38901 import Tr38901Panel

    arr = cf.bs_array(1, 102.0)
    assert arr.panel.n_elements == 16 and arr.w.shape == (16, 1)
    full = Tr38901Panel(m=4, n=4, p=2, m_g=1, n_g=2, d_h=0.5, d_v=0.5, d_gh=2.5, d_gv=2.5, weighting="element")
    w = np.zeros((full.n_elements, 1), dtype=complex)
    w[:16] = arr.w
    th = np.array([[95.0, 110.0, 130.0]])
    ph = np.array([[-40.0, 0.0, 25.0]])
    o = np.array([[30.0, 0.0, 0.0]])
    ft, fp = full.field_gcs(th, ph, o)
    a = full.steering(th, ph, o)
    ft2, fp2 = arr.field(th, ph, o)
    np.testing.assert_allclose(ft2, (ft * a) @ w, atol=1e-12)
    np.testing.assert_allclose(fp2, (fp * a) @ w, atol=1e-12)


def test_report_matrix() -> None:
    """Pass/fail matrix of ``--report``: ✓, KS-only failure and percentile failure.

    PT-BR: Matriz de aprovação do ``--report``: ✓, falha apenas no KS e falha de percentil."""

    def row(metric: str, d: float, ks: float) -> dict:
        r = {"campaign": "uma:6:1", "variant": "v17", "metric": metric, "ks": str(ks), "ue_beta_deg": "90"}
        for p in (5, 10, 50, 90, 95):
            r[f"d_p{p}"], r[f"tol_p{p}"] = str(d), "1.0"
        return r

    txt = cf.report([row("sir_db", 0.5, 0.01), row("ds_log10_s", 0.5, 0.1), row("zsa_log10_deg", 2.0, 0.2),
                     {**row("sir_db", 0.0, 0.0), "variant": "2016"}])  # fmt: skip
    line = txt.splitlines()[2]
    assert line.startswith("| uma:6:1 |")
    assert "✓" in line and "✗ ks 0.100" in line and "✗ 2.00 / 0.200" in line
    assert len(txt.splitlines()) == 3


def test_report_filters_ue_beta() -> None:
    """``report`` only uses the rows of the selected UE downtilt (rows without the column = β 0),
    so runs with another β never overwrite the cells of the default runs.

    PT-BR: ``report`` usa apenas as linhas do downtilt do UE selecionado (linhas sem a coluna = β 0),
    então execuções com outro β nunca sobrescrevem as células das execuções padrão."""

    def row(d: float, beta: str | None) -> dict:
        r = {"campaign": "uma:6:2", "variant": "v17", "metric": "sir_db", "ks": "0.01"}
        if beta is not None:
            r["ue_beta_deg"] = beta
        for p in (5, 10, 50, 90, 95):
            r[f"d_p{p}"], r[f"tol_p{p}"] = str(d), "1.0"
        return r

    rows = [row(0.5, "90.0"), row(3.0, "0.0"), row(4.0, None)]
    assert "✓" in cf.report(rows).splitlines()[2]
    b0 = cf.report(rows, ue_beta_deg=0.0).splitlines()
    assert len(b0) == 3 and "✗ 4.00" in b0[2]  # last β = 0 row wins, β = 90 ignored
    assert len(cf.report(rows, ue_beta_deg=45.0).splitlines()) == 2  # header only


def _annex_a_exact(power: np.ndarray, ang_deg: np.ndarray) -> np.ndarray:
    # exact Annex A minimum: the spread is piecewise constant in Δ and only changes where a ray
    # crosses ±180°, so evaluating one Δ inside every interval between breakpoints is exhaustive
    # PT: mínimo exato do Anexo A: o espalhamento é constante por partes em Δ e muda apenas quando um raio
    # cruza ±180°, então avaliar um Δ dentro de cada intervalo entre pontos de quebra é exaustivo
    p = power / power.sum(axis=1, keepdims=True)
    out = np.empty(p.shape[0])
    for i in range(p.shape[0]):
        b = np.sort((180.0 - ang_deg[i]) % 360.0)
        mid = 0.5 * (b + np.append(b[1:], b[0] + 360.0))
        n = mid.size
        out[i] = cf._annex_a_eval(
            np.repeat(p[i : i + 1], n, 0), np.repeat(ang_deg[i : i + 1], n, 0), mid[:, None]
        ).min()
    return out


def test_annex_a_search_matches_exact_breakpoint_search() -> None:
    """The coarse/fine Δ search of ``annex_a_as_deg`` reaches the exact minimum (breakpoint-midpoint
    search) on random multi-cluster ray sets, including near-uniform ones, to 1e-3 relative.

    PT-BR: A busca grossa/fina de Δ do ``annex_a_as_deg`` atinge o mínimo exato (busca nos pontos
    médios entre quebras) em conjuntos aleatórios de raios com vários clusters, inclusive quase
    uniformes, a 1e-3 relativo."""
    rng = np.random.default_rng(7)
    for trial in range(24):
        nc = int(rng.integers(1, 20))
        cen = rng.uniform(-180.0, 180.0, (6, nc))
        if trial % 3 == 0:  # near-uniform cluster centres / PT: centros de cluster quase uniformes
            cen = np.linspace(-180.0, 180.0, nc, endpoint=False)[None, :] + rng.normal(0.0, 3.0, (6, nc))
        spr = rng.uniform(1.0, 40.0, (6, 1))
        ang = (np.repeat(cen, 20, axis=1) + spr * rng.normal(0.0, 1.0, (6, nc * 20)) + 180.0) % 360.0 - 180.0
        pw = rng.exponential(1.0, ang.shape)
        ex = _annex_a_exact(pw, ang)
        got = cf.annex_a_as_deg(pw, ang)
        assert np.all(got >= ex - 1e-9)
        np.testing.assert_allclose(got, ex, rtol=1e-3)


@pytest.mark.slow
def test_run_drop_refresh_matches_channel_path() -> None:
    """``run_drop`` builds the cluster parameters with ``_refresh`` (no SISO coefficients); the
    result is bit-identical to calling ``fad.channel`` first (the earlier path).

    PT-BR: ``run_drop`` monta os parâmetros de cluster com ``_refresh`` (sem coeficientes SISO); o
    resultado é idêntico bit a bit a chamar ``fad.channel`` antes (o caminho anterior)."""
    from vektorran.core.engine import Simulator

    ov = cf._campaign_overrides("inh", 6.0, 20)
    a = Simulator("3gpp_uma", seed=3, overrides=ov)
    ra = cf.run_drop(a, 2, 110.0)
    b = Simulator("3gpp_uma", seed=3, overrides=ov)
    b.fading.channel(b.links, 0.0, b.rng["fading"])
    rb = cf.run_drop(b, 2, 110.0)
    assert sorted(ra) == sorted(rb)
    for k in ra:
        np.testing.assert_array_equal(ra[k], rb[k], err_msg=k)


@pytest.mark.slow
def test_full_calibration_uma6_cfg1_properties() -> None:
    """Self-consistency of the §7.8.2 campaign (no reference curves shipped yet): SIR
    distribution of the right shape, serving-link DS median near the
    O2I/NLOS medians of Tab. 7.5-6, AS capped by the circular definition."""
    r = cf.run_campaign("uma", 6.0, 1, drops=2, seed=1)
    assert -5.0 < np.percentile(r["sir_db"], 5) < 1.0
    assert 2.0 < np.median(r["sir_db"]) < 10.0
    # UMa NLOS/O2I µlgDS at 6 GHz ≈ -6.28 - 0.204 log10(6) ≈ -6.44; LOS -6.955 - 0.0963 log10(6) ≈ -7.03
    assert -7.1 < np.median(r["ds_log10_s"]) < -6.2
    assert np.all(r["asa_log10_deg"] <= np.log10(np.degrees(np.sqrt(-2 * np.log(1e-12)))) + 1e-9)


def test_full_reference_csv() -> None:
    """R1-165975 reference (scripts/calibrate_extract_r1_165975.py): 6 GHz UMa/UMi campaigns of
    both configs, 101 percentiles, monotone mean CDFs, ≥ 15 companies at the median."""
    ref = cf.load_full_reference()
    assert ref is not None
    for s in ("uma", "umi"):
        for cfg, metrics in ((1, cf.METRICS_1), (2, cf.METRICS_2)):
            for m in metrics:
                r = ref[(s, 6.0, cfg, m)]
                assert r["p"].size == 101 and np.all(np.diff(r["mean"]) >= -1e-9), (s, cfg, m)
    # spot values (UMa 6 GHz config 1, median): coupling gain -118.0 dB, SIR 4.42 dB
    assert ref[("uma", 6.0, 1, "coupling_gain_db")]["mean"][50] == pytest.approx(-118.0016, abs=1e-3)
    assert ref[("uma", 6.0, 1, "sir_db")]["mean"][50] == pytest.approx(4.4194, abs=1e-3)


def test_compare_metric_log_tolerance() -> None:
    """C-3 for log10 DS/AS: tolerance max(0.05, 2s) instead of max(1 dB, 2s)."""
    p = np.arange(101.0)
    ref = {"p": p, "mean": np.linspace(-1, 1, 101), "std": np.full(101, 0.01)}
    x = np.random.default_rng(0).uniform(-1, 1, 200_000)
    assert cf.compare_metric("ds_log10_s", x, ref)["pass"].all()
    assert not cf.compare_metric("ds_log10_s", x + 0.1, ref)["pass"].any()
    assert cf.compare_metric("sir_db", x + 0.1, ref)["pass"].all()


def test_run_campaign_resumes_from_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finished drops are cached and reused; only the missing drops are simulated."""
    import vektorran.core.engine as eng

    calls: list[int] = []

    class FakeSim:
        def __init__(self, scenario: str, seed: int, overrides: dict) -> None:
            self.seed = seed

        def reset(self, seed: int) -> None:
            self.seed = seed

    monkeypatch.setattr(eng, "Simulator", FakeSim)
    monkeypatch.setattr(
        cf, "run_drop", lambda sim, cfg, tilt, **kw: calls.append(sim.seed) or {"x": np.array([float(sim.seed)])}
    )
    r1 = cf.run_campaign("uma", 6.0, 1, drops=2, seed=5, cache=tmp_path)
    r2 = cf.run_campaign("uma", 6.0, 1, drops=4, seed=5, cache=tmp_path)
    assert calls == [5, 6, 7, 8]
    np.testing.assert_array_equal(r1["x"], [5.0, 6.0])
    np.testing.assert_array_equal(r2["x"], [5.0, 6.0, 7.0, 8.0])


def test_run_campaign_cache_key_includes_ue_beta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The drop cache is keyed by the UE downtilt: a run with another β does not reuse it, and
    files of older formats (``*_m3.npz``) are ignored.

    PT-BR: O cache de realizações tem o downtilt do UE na chave: uma execução com outro β não o reaproveita, e
    arquivos de formatos antigos (``*_m3.npz``) são ignorados."""
    import vektorran.core.engine as eng

    calls: list[tuple[int, float]] = []

    class FakeSim:
        def __init__(self, scenario: str, seed: int, overrides: dict) -> None:
            self.seed = seed

        def reset(self, seed: int) -> None:
            self.seed = seed

    def fake_drop(sim, cfg, tilt, ue_beta_deg=cf.UE_BETA_DEG, **kw):  # type: ignore[no-untyped-def]
        calls.append((sim.seed, ue_beta_deg))
        return {"x": np.array([ue_beta_deg])}

    monkeypatch.setattr(eng, "Simulator", FakeSim)
    monkeypatch.setattr(cf, "run_drop", fake_drop)
    np.savez(tmp_path / "drop_5_k20_m3.npz", x=np.array([-1.0]))  # old format / PT: formato antigo
    r90 = cf.run_campaign("uma", 6.0, 1, drops=1, seed=5, cache=tmp_path)
    r0 = cf.run_campaign("uma", 6.0, 1, drops=1, seed=5, cache=tmp_path, ue_beta_deg=0.0)
    r90b = cf.run_campaign("uma", 6.0, 1, drops=1, seed=5, cache=tmp_path)
    assert calls == [(5, 90.0), (5, 0.0)]
    np.testing.assert_array_equal(r90["x"], [90.0])
    np.testing.assert_array_equal(r0["x"], [0.0])
    np.testing.assert_array_equal(r90b["x"], [90.0])


# metrics that pass C-3 (5 percentiles) in the UMa/UMi runs of every frequency (docs/validation.md §2);
# the ASA/ZSA lower tails and the DS KS distance do not and are tracked there
# PT: métricas que passam na C-3 (5 percentis) nas execuções UMa/UMi de todas as frequências
# (docs/validation.md §2); as caudas inferiores de ASA/ZSA e o KS do DS não passam e são acompanhados lá
_FULL_PASS = {
    1: ("coupling_gain_db", "sir_db", "ds_log10_s", "asd_log10_deg", "zsd_log10_deg"),
    2: ("coupling_gain_db", "sir_db", "eig_max_db", "eig_min_db", "eig_ratio_db"),
}


@pytest.mark.slow
@pytest.mark.parametrize("scen,cfg", [("uma", 1), ("uma", 2), ("umi", 1), ("umi", 2)])
def test_full_calibration_6ghz_vs_r1_165975(scen: str, cfg: int) -> None:
    """§7.8.2 at 6 GHz against the 3GPP R1-165975 curves: C-3 percentile rule with a 1.5x
    margin for the sampling noise of 3 drops (the 10-drop runs pass without margin,
    docs/validation.md §2).

    PT-BR: §7.8.2 a 6 GHz contra as curvas do 3GPP R1-165975: regra de percentis da C-3 com margem
    de 1,5x para o ruído de amostragem de 3 realizações (as execuções de 10 realizações passam sem margem,
    docs/validation.md §2)."""
    ref = cf.load_full_reference()
    assert ref is not None
    r = cf.run_campaign(scen, 6.0, cfg, drops=3, seed=1)
    for m in _FULL_PASS[cfg]:
        c = cf.compare_metric(m, r[m], ref[(scen, 6.0, cfg, m)])
        assert np.all(np.abs(c["delta"]) <= 1.5 * c["tol"]), (m, c["delta"], c["tol"])


@pytest.mark.slow
@pytest.mark.parametrize("scen,fc,cfg", [("uma", 70.0, 1), ("umi", 60.0, 2)])
def test_full_calibration_high_freq_vs_r1_165975(scen: str, fc: float, cfg: int) -> None:
    """§7.8.2 at 60/70 GHz (Tab. 7.8-2: 100 MHz, 35 dBm) against R1-165975: the metrics that pass
    at 6 GHz also pass here (C-3 percentile rule, 1.5x margin for 3 drops).

    PT-BR: §7.8.2 a 60/70 GHz contra o R1-165975: as métricas que passam a 6 GHz também passam
    aqui (regra C-3 dos percentis, margem 1,5x para 3 realizações)."""
    ref = cf.load_full_reference()
    assert ref is not None
    r = cf.run_campaign(scen, fc, cfg, drops=3, seed=1)
    for m in _FULL_PASS[cfg]:
        c = cf.compare_metric(m, r[m], ref[(scen, fc, cfg, m)])
        assert np.all(np.abs(c["delta"]) <= 1.5 * c["tol"]), (m, c["delta"], c["tol"])


@pytest.mark.slow
def test_full_calibration_inh_coupling_gain() -> None:
    """InH (open office, 6 GHz, config 2): coupling gain against R1-165975 (C-3 percentiles,
    1.5x margin for 3 drops); the InH angle spreads do not pass (docs/validation.md §2.1).

    PT-BR: InH (escritório aberto, 6 GHz, configuração 2): ganho de acoplamento contra o
    R1-165975 (percentis da C-3, margem 1,5x para 3 realizações); os espalhamentos angulares de InH não
    passam (docs/validation.md §2.1)."""
    ref = cf.load_full_reference()
    assert ref is not None
    r = cf.run_campaign("inh", 6.0, 2, drops=3, seed=1)
    c = cf.compare_metric("coupling_gain_db", r["coupling_gain_db"], ref[("inh", 6.0, 2, "coupling_gain_db")])
    assert np.all(np.abs(c["delta"]) <= 1.5 * c["tol"]), (c["delta"], c["tol"])


@pytest.mark.slow
@pytest.mark.parametrize("scen", ["uma", "umi"])
def test_full_calibration_6ghz_2016_variant_spreads(scen: str) -> None:
    """With the parameter set of the 2016 campaigns (TR 38.900 V14.0.0 O2I column) and a
    coupling-gain SF independent of the LSPs, DS/ASA/ZSA also meet the C-3 percentile rule
    (1.5x margin for 3 drops; docs/validation.md §2.1).

    PT-BR: Com o conjunto de parâmetros das campanhas de 2016 e SF do ganho de acoplamento
    independente dos LSPs, DS/ASA/ZSA também cumprem a regra C-3 (margem 1,5x para 3 realizações)."""
    ref = cf.load_full_reference()
    assert ref is not None
    r = cf.run_campaign(scen, 6.0, 1, drops=3, seed=1, variant="2016_sf_indep")
    for m in ("ds_log10_s", "asa_log10_deg", "zsa_log10_deg", "asd_log10_deg", "zsd_log10_deg"):
        c = cf.compare_metric(m, r[m], ref[(scen, 6.0, 1, m)])
        assert np.all(np.abs(c["delta"]) <= 1.5 * c["tol"]), (m, c["delta"], c["tol"])


def test_stochastic_inh_2016_plumbing(monkeypatch: pytest.MonkeyPatch) -> None:
    """``stochastic_38901`` with ``table_version="2016"`` in InH uses the TR 38.900 V14.0.0 cluster
    counts (N = 8 LOS / 10 NLOS) in C_φ/C_θ and the 3 m ZSA/ZSD LSP correlation distance.

    PT-BR: ``stochastic_38901`` com ``table_version="2016"`` em InH usa os números de clusters da
    TR 38.900 V14.0.0 (N = 8 LOS / 10 NLOS) em C_φ/C_θ e a distância de correlação de 3 m de ZSA/ZSD."""
    import vektorran.channel.fading.stochastic as sto
    import vektorran.channel.shadowing.lsp as lsp
    from vektorran.core.engine import Simulator

    seen_n: set[int] = set()
    seen_d: dict[str, set[float]] = {}
    real_phi, real_th, real_d = sto.c_phi, sto.c_theta, lsp.lsp_dcor_m

    def spy_phi(n: int, los: bool, k: float = 0.0):  # type: ignore[no-untyped-def]
        seen_n.add(n)
        return real_phi(n, los, k)

    def spy_th(n: int, los: bool, k: float = 0.0):  # type: ignore[no-untyped-def]
        seen_n.add(n)
        return real_th(n, los, k)

    def spy_d(scenario: str, state: str, name: str, version: str = "v17") -> float:
        v = real_d(scenario, state, name, version)
        seen_d.setdefault(name, set()).add(v)
        return v

    monkeypatch.setattr(sto, "c_phi", spy_phi)
    monkeypatch.setattr(sto, "c_theta", spy_th)
    monkeypatch.setattr(lsp, "lsp_dcor_m", spy_d)
    sim = Simulator("3gpp_uma", seed=1, overrides=cf._campaign_overrides("inh", 6.0, 3, "2016"))
    fad = sim.fading
    fad._seed = int(sim.rng["fading"].integers(0, 2**63 - 1))
    fad._refresh(sim.links, 0.0)
    assert fad._n_max == 10
    assert seen_n <= {8, 10} and 8 in seen_n
    assert seen_d["ZSA"] == {3.0} and seen_d["ZSD"] == {3.0}


@pytest.mark.slow
def test_full_calibration_inh_2016_variant_spreads() -> None:
    """InH 6 GHz config 1 with the TR 38.900 V14.0.0 InH-Office column and an independent
    coupling-gain SF: DS/ASD/ASA/ZSD/ZSA meet the C-3 percentile rule (1.5x margin for 3 drops;
    ZSA misses only KS, docs/validation.md §2.1 item 7).

    PT-BR: InH 6 GHz configuração 1 com a coluna InH-Office da TR 38.900 V14.0.0 e SF do ganho de
    acoplamento independente: DS/ASD/ASA/ZSD/ZSA cumprem a regra de percentis da C-3 (margem 1,5x
    para 3 realizações; ZSA falha apenas no KS, docs/validation.md §2.1 item 7)."""
    ref = cf.load_full_reference()
    assert ref is not None
    r = cf.run_campaign("inh", 6.0, 1, drops=3, seed=1, variant="2016_sf_indep")
    for m in ("ds_log10_s", "asd_log10_deg", "asa_log10_deg", "zsd_log10_deg", "zsa_log10_deg"):
        c = cf.compare_metric(m, r[m], ref[("inh", 6.0, 1, m)])
        assert np.all(np.abs(c["delta"]) <= 1.5 * c["tol"]), (m, c["delta"], c["tol"])


@pytest.mark.skipif(_ref_dir("s3_hex21_uma_fullbuffer") is None, reason="private reference data absent")
def test_cached_uma_pathloss_same_state_exact() -> None:
    """UMa (TR 38.901) pathloss: on every link where both simulators drew the same LOS state the
    coupling gain agrees with the reference to 0.01 dB (independent implementations)."""
    cfg = ct.SETUPS["s3_hex21_uma_fullbuffer"]
    ref_dir = _ref_dir("s3_hex21_uma_fullbuffer")
    assert ref_dir is not None
    bs, ue = ct.read_csv(ref_dir / "bs.csv"), ct.read_csv(ref_dir / "ue.csv")
    links = ct.read_csv(ref_dir / "links.csv")
    ours = ct.run_ours({**cfg, "n_slots": 1}, bs, ue, "round_robin")
    b, u = links["bs"].astype(int), links["ue"].astype(int)
    same = links["los"].astype(bool) == ours["_los_all"][b, u]
    d = ours["_coupling_all"][b, u] - ct.reference_coupling(links, bs["x_m"].size, ue["x_m"].size)[b, u]
    assert same.mean() > 0.8
    assert np.max(np.abs(d[same])) < 0.01


def test_reference_format_roundtrip(tmp_path: Path) -> None:
    """Generic reference format: setup export and the links.csv -> coupling matrix helper."""
    ct.export_setups(tmp_path)
    assert sorted(p.stem for p in tmp_path.glob("*.json")) == sorted(ct.SETUPS)
    links = {"bs": np.array([0.0, 1.0]), "ue": np.array([1.0, 0.0]), "coupling_gain_db": np.array([-80.0, -90.0])}
    cg = ct.reference_coupling(links, 2, 2)
    assert cg[0, 1] == -80.0 and cg[1, 0] == -90.0 and np.isnan(cg[0, 0])
    with pytest.raises(SystemExit):
        ct.compare_setup("s2_hex21_geometry", ct.SETUPS["s2_hex21_geometry"], tmp_path / "missing")
