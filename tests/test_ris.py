"""RIS (interfaces v1.8, ``docs/specs/ris.md``): model, policies, engine integration and bit-exactness.

PT-BR: RIS (interfaces v1.8, ``docs/specs/ris.md``): modelo, políticas, integração com o motor e exatidão bit a bit.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.ris.control import best_beams, dft_beam_phases
from vektorran.ris.geometry import make_panel, quantize_phases, synthetic_view
from vektorran.ris.model import array_factor_power
from vektorran.testing import assert_contracts

BS = [0.0, 0.0, 25.0]
UES = [[300.0, -50.0, 1.5], [350.0, 40.0, 1.5], [280.0, 10.0, 1.5], [-100.0, 0.0, 1.5]]
PANEL = {"position_m": [200.0, 150.0, 10.0], "azimuth_deg": -100.0, "cell": 0}


def _scenario(ris: dict | None = None, **extra: object) -> dict:
    d: dict = {
        "name": "ris_test",
        "extends": "minimal",
        "simulation": {"n_slots": 5},
        "deployment": {
            "name": "explicit",
            "params": {"cell_pos_m": [BS], "cell_azimuth_deg": [0.0], "ue_pos_m": UES},
        },
        "antenna": "omni",
        "results": {"record": False},
    }
    if ris is not None:
        d["ris"] = ris
    d.update(extra)
    return d


def _sim(ris: dict | None, seed: int = 1, **extra: object) -> Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # near-field notes of small test geometries / PT: avisos de campo próximo
        return Simulator(_scenario(ris, **extra), seed=seed)


# ============================================================================ config / configuração
def test_no_ris_section_is_the_default_path():
    cfg = load_scenario("minimal")
    assert cfg.ris is None
    assert "ris" not in cfg.resolved()
    assert all(path != "ris.control" for path, _, _ in cfg.components())
    assert Simulator("minimal", seed=1).ris is None


def test_ris_section_needs_a_panel():
    with pytest.raises(ValueError, match="at least one panel"):
        load_scenario(_scenario({"control": "aligned"}))


# ============================================================================ model / modelo
@pytest.mark.parametrize("side", [8, 16, 32])
def test_aligned_matches_plate_scattering_closed_form(side):
    """q = 1, G = 4πd_xd_y/λ², A = 1, coherent: G_t S² cosθ_i cosθ_o / (16π² d_1² d_2²) (ris.md §3.2).

    PT-BR: q = 1, G = 4πd_xd_y/λ², A = 1, coerente: G_t S² cosθ_i cosθ_o / (16π² d_1² d_2²) (ris.md §3.2).
    """
    sim = _sim({"panels": [{**PANEL, "n_h": side, "n_v": side}], "control": "aligned"})
    R = sim.ris
    pn = R.panels[0]
    lam = R.lam_m
    s_area = side * side * (lam / 2) ** 2
    g_t = 10 ** (sim.antenna.gain_db(np.array([[90.0]]), np.array([[0.0]]), sim.cell_orientation_deg[:1])[0, 0] / 10)
    c = pn.center_m
    to_bs = np.array(BS) - c
    d1 = np.linalg.norm(to_bs)
    cos_i = to_bs @ pn.normal / d1
    for u, pos in enumerate(UES[:3]):
        to_ue = np.array(pos) - c
        d2 = np.linalg.norm(to_ue)
        cos_o = to_ue @ pn.normal / d2
        expected = g_t * s_area**2 * cos_i * cos_o / (16 * np.pi**2 * d1**2 * d2**2)
        assert R.ris_lin[0, u] == pytest.approx(expected, rel=1e-9)


def test_coherent_gain_grows_as_n_squared():
    """Far field, fixed element spacing: |AF|² = N², so the RIS power grows ×16 each time the panel side doubles
    (N ×4), and the SNR gain over the direct link grows with N (ris.md §7.2).

    PT-BR: Campo distante, espaçamento fixo: |AF|² = N², então a potência da RIS cresce ×16 a cada vez que o lado
    do painel dobra (N ×4), e o ganho de SNR sobre o enlace direto cresce com N (ris.md §7.2).
    """
    ris_p, snr = [], []
    for side in (8, 16, 32):
        sim = _sim({"panels": [{**PANEL, "n_h": side, "n_v": side}], "control": "aligned"})
        ris_p.append(sim.ris.ris_lin[0, :3].copy())
        d = sim.ris.direct_lin[0, :3]
        snr.append(10 * np.log10((d + sim.ris.ris_lin[0, :3]) / d))
    for a, b in itertools.pairwise(ris_p):
        np.testing.assert_allclose(b / a, 16.0, rtol=1e-9)  # (N₂/N₁)² = 4² / PT: (N₂/N₁)² = 4²
    assert np.all(np.diff(np.array(snr), axis=0) > 0), "SNR gain must grow with N"


def test_random_phases_give_about_n():
    """E|AF|² = N for i.i.d. uniform phases (ris.md §3.2), averaged over many draws.

    PT-BR: E|AF|² = N para fases uniformes i.i.d. (ris.md §3.2), média sobre muitos sorteios.
    """
    rng = np.random.default_rng(0)
    pn = make_panel(np.zeros(3), 0.0, 0.0, 16, 16, 0.05, 0.05)
    a = np.exp(1j * rng.uniform(0, 2 * np.pi, (1, pn.n_elements)))
    b = np.exp(1j * rng.uniform(0, 2 * np.pi, (1, pn.n_elements)))
    p = [array_factor_power(a, b, np.exp(1j * rng.uniform(0, 2 * np.pi, pn.n_elements)))[0, 0] for _ in range(400)]
    assert np.mean(p) == pytest.approx(pn.n_elements, rel=0.15)
    aligned = array_factor_power(a, b, np.exp(-1j * np.angle(a[0] * b[0])))[0, 0]
    assert aligned == pytest.approx(pn.n_elements**2, rel=1e-12)


def test_one_bit_quantization_loss():
    """b-bit uniform quantization of coherent phases: loss ≈ sinc²(π/2^b) → 1 bit ≈ (2/π)², −3.9 dB.

    PT-BR: Quantização uniforme de b bits de fases coerentes: perda ≈ sinc²(π/2^b) → 1 bit ≈ (2/π)², −3,9 dB.
    """
    rng = np.random.default_rng(1)
    n = 4096
    x = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    th = quantize_phases(-np.angle(x), 1)
    loss = np.abs(np.sum(x * np.exp(1j * th))) ** 2 / n**2
    assert 10 * np.log10(loss) == pytest.approx(10 * np.log10((2 / np.pi) ** 2), abs=0.3)


def test_codebook_best_beam_is_the_argmax_and_below_aligned():
    view = synthetic_view(n_cells=3, n_ues=10, seed=2, n_panels=1, n_h=4, n_v=4)
    ues = np.arange(10)
    for o in (1, 2):
        best = best_beams(view, 0, ues, o)
        x = view.cascade(0, ues)
        nb = o * o * 16
        book = np.exp(1j * np.stack([dft_beam_phases(view.panels[0], i, o) for i in range(nb)]))  # [B,N] / PT: [B,N]
        pw = np.abs(x @ book.T) ** 2  # [U,B] / PT: [U,B]
        np.testing.assert_array_equal(best, np.argmax(pw, axis=1))
        assert np.all(pw.max(axis=1) <= 16**2 + 1e-9)


# ============================================================================ engine / motor
def test_invisible_ris_is_bit_exact():
    """A panel that no cell or UE can see (normal pointing down, under everything) adds nothing: the whole run
    is bit-exact with the run without a ``ris:`` section (ris.md §7.3).

    PT-BR: Um painel que nenhuma célula ou UE vê (normal para baixo, sob tudo) não soma nada: a execução inteira é
    idêntica bit a bit à execução sem seção ``ris:`` (ris.md §7.3).
    """
    hidden = {"panels": [{"position_m": [0.0, 0.0, 0.5], "tilt_deg": 90.0, "n_h": 4, "n_v": 4}], "control": "aligned"}
    for base in ("minimal", "drl_small"):
        ov = {"simulation.n_slots": 12, "results.record": False}
        a = Simulator(base, seed=3, overrides=ov)
        b = Simulator(base, seed=3, overrides={**ov, "ris": hidden})
        assert b.ris is not None and not b.ris.ris_lin.any()
        for _ in range(12):
            ra, rb = a.step(), b.step()
            for k in ("served_bits", "sinr_eff_db", "wideband_sinr_db", "serving_cell"):
                np.testing.assert_array_equal(np.asarray(ra.ue[k]), np.asarray(rb.ue[k]), err_msg=k)
        np.testing.assert_array_equal(a.links.rx_rb_mw, b.links.rx_rb_mw)
        assert a.summary() == b.summary()


def test_ris_raises_the_serving_sinr():
    on = _sim({"panels": [{**PANEL, "n_h": 32, "n_v": 32}], "control": "aligned"})
    off = _sim(None)
    g = on.ris.serving_gain_db()
    assert np.all(g[:3] > 0.0)
    assert np.all(on.wideband_sinr_db >= off.wideband_sinr_db - 1e-12)
    on.run(5)
    off.run(5)
    assert on.summary()["mean_effective_sinr_db"] > off.summary()["mean_effective_sinr_db"]


def test_policies_order_aligned_codebook_random():
    def gain(control: dict | str) -> float:
        sim = _sim({"panels": [{**PANEL, "n_h": 16, "n_v": 16}], "control": control})
        return float(sim.ris.ris_lin[0, :3].sum())

    aligned, cb, rnd = gain("aligned"), gain({"name": "codebook", "params": {"oversampling": 2}}), gain("random")
    assert aligned >= cb > rnd


def test_external_control_applies_at_next_slot_and_reverts():
    sim = _sim({"panels": [{**PANEL, "n_h": 8, "n_v": 8}], "control": "external"})
    ctl = sim.ris.control
    sim.step()
    before = sim.links.rx_rb_mw.copy()
    v0 = sim.links.version
    view = sim.ris.view()
    ctl.set_phases(0, -np.angle(view.cascade(0, np.array([0])))[0])  # align on UE 0 / PT: alinha no UE 0
    assert np.array_equal(sim.links.rx_rb_mw, before), "a command must not act before the next slot"
    sim.step()
    assert sim.links.version > v0
    assert sim.links.rx_rb_mw[0, 0] > before[0, 0]
    assert sim.ris.reconfigurations == 2
    ctl.set_phases(0, np.zeros(64))
    sim.step()
    np.testing.assert_array_equal(sim.links.rx_rb_mw, before)
    with pytest.raises(ValueError):
        ctl.set_phases(0, np.zeros(3))


def test_codebook_sweep_changes_with_time():
    sim = _sim(
        {"panels": [{**PANEL, "n_h": 4, "n_v": 4}], "control": {"name": "codebook", "params": {"mode": "sweep"}}}
    )
    seen = []
    for _ in range(4):
        sim.step()
        seen.append(sim.ris.ris_lin[0, 0])
    assert len(set(np.round(seen, 30))) > 1


def test_small_scale_mixing_keeps_mean_and_reduces_spread():
    sim = _sim({"panels": [{**PANEL, "n_h": 32, "n_v": 32}], "control": "aligned"})
    from vektorran.core.interfaces import FadingOutput

    rng = np.random.default_rng(0)
    g = rng.exponential(1.0, (1, 4, 2000))
    out = sim.ris.fading(FadingOutput(gain=g)).gain
    s = sim.ris._share()[0]
    assert np.all(s[:3] > 0)
    np.testing.assert_allclose(out.mean(axis=2), g.mean(axis=2) * (1 - s) + s, rtol=1e-12)
    assert np.all(out.std(axis=2)[:3] < g.std(axis=2)[:3])
    shared = _sim({"panels": [{**PANEL}], "small_scale": "shared"})
    fo = FadingOutput(gain=g)
    assert shared.ris.fading(fo) is fo


def test_indoor_ues_need_a_penetration_loss():
    sc = _scenario({"panels": [{**PANEL, "n_h": 8, "n_v": 8}]})
    sc["deployment"]["params"]["ue_indoor"] = [True, False, False, False]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = Simulator(sc, seed=1)
        sc["ris"]["indoor_loss_db"] = 20.0
        on = Simulator(sc, seed=1)
    assert off.ris.ris_lin[0, 0] == 0.0 and on.ris.ris_lin[0, 0] > 0.0
    ratio = on.ris.ris_lin[0, 1] / off.ris.ris_lin[0, 1]
    assert ratio == pytest.approx(1.0)


def test_auto_placement_and_catalog_scenario():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulator("6g_ris_uma", seed=1, overrides={"simulation.n_slots": 3})
    R = sim.ris
    assert len(R.panels) == sim.info.n_cells
    np.testing.assert_array_equal(R.controller, np.arange(sim.info.n_cells))
    for p, pn in enumerate(R.panels):  # BS in front of its panel / PT: BS na frente do seu painel
        assert R.cell_dir[p][pn.cell] @ pn.normal > 0
    assert np.percentile(R.serving_gain_db(), 90) > 1.0
    sim.run(3)


@pytest.mark.parametrize("name", ["random", "aligned", "codebook", "external"])
def test_ris_control_contracts(name):
    assert_contracts("ris_control", name)
