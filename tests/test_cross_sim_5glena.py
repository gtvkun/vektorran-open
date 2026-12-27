"""Cross-simulator comparison with 5G-LENA (scripts/cross_sim_5glena.py) and the options it relies on:
the ``sector_hexagon`` UE drop, the ``ground_floor_outdoor`` O2I rule, the ``dropped_cell`` association and the
``beam_management.enforce_ssb_l_max`` switch.

PT-BR: Comparação entre simuladores com o 5G-LENA (scripts/cross_sim_5glena.py) e as opções de que ela depende: o
sorteio de UEs ``sector_hexagon``, a regra O2I ``ground_floor_outdoor``, a associação ``dropped_cell`` e a chave
``beam_management.enforce_ssb_l_max``.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from vektorran.deployment.geometry import SQRT3
from vektorran.deployment.tr38901 import Hex38901
from vektorran.rrm.association import DroppedCell

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("cross_sim_5glena", ROOT / "scripts" / "cross_sim_5glena.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cross_sim_5glena"] = mod
    spec.loader.exec_module(mod)
    return mod


cs = _load()


def test_sector_hexagon_drop_inside_its_hexagon():
    """Every UE lies in the hexagon (radius ISD/3, centre ISD/3 along the boresight) of its cell, at >= min_d2d.

    PT-BR: Todo UE fica no hexágono (raio ISD/3, centro a ISD/3 no apontamento) de sua célula, a >= min_d2d.
    """
    isd = 200.0
    lay = Hex38901(
        n_rings=1, isd_m=isd, ue_per_cell=200, ue_drop="sector_hexagon", min_d2d_m=10.0, wrap_around=False
    ).place(np.random.default_rng(0))
    c = np.asarray(lay.ue_cell_hint)
    site = lay.cell_pos_m[c, :2]
    a = np.radians(lay.cell_azimuth_deg[c])
    centre = site + isd / 3.0 * np.column_stack([np.cos(a), np.sin(a)])
    rel = lay.ue_pos_m[:, :2] - centre
    r = isd / 3.0
    # hexagon with vertices at az + 60 k: its edge normals point at az + 30 + 60 k, apothem r sqrt(3)/2
    # PT: hexágono com vértices em az + 60 k: normais das arestas em az + 30 + 60 k, apótema r sqrt(3)/2
    for k in range(6):
        n = a + np.radians(30.0 + 60.0 * k)
        assert np.all(rel[:, 0] * np.cos(n) + rel[:, 1] * np.sin(n) <= r * SQRT3 / 2 + 1e-9)
    assert np.hypot(*(lay.ue_pos_m[:, :2] - site).T).min() >= 10.0
    # uniform: the mean position is the hexagon centre (up to the small min_d2d hole at the site vertex)
    # PT: uniforme: a posição média é o centro do hexágono (a menos do pequeno furo de min_d2d no vértice do sítio)
    assert np.hypot(*rel.mean(axis=0)) < 3.0


def _sector_centres(lay, isd):
    a = np.radians(lay.cell_azimuth_deg)
    return lay.cell_pos_m[:, :2] + isd / 3.0 * np.column_stack([np.cos(a), np.sin(a)])


@pytest.mark.parametrize("n_rings", [1, 2])
def test_sector_hexagons_tile_on_the_cloverleaf_lattice(n_rings):
    """With site_rotation_deg = 30 the sector hexagons tile the plane: every UE is nearest (Voronoi, wrap-around
    included) to the centre of its own drop cell, and the centres are ISD/√3 apart. On the default lattice they do
    not (some UEs are nearer another sector's centre).

    PT-BR: Com site_rotation_deg = 30 os hexágonos dos setores ladrilham o plano: todo UE está mais perto (Voronoi,
    incluindo wrap-around) do centro de sua própria célula sorteada, e os centros distam ISD/√3. Na rede padrão não
    (alguns UEs ficam mais perto do centro de outro setor).
    """
    isd = 200.0
    kw = {"n_rings": n_rings, "isd_m": isd, "ue_per_cell": 100, "ue_drop": "sector_hexagon", "min_d2d_m": 10.0}
    for rot, tiles in ((30.0, True), (0.0, False)):
        lay = Hex38901(**kw, site_rotation_deg=rot).place(np.random.default_rng(3))
        cen = _sector_centres(lay, isd)
        allc = (cen[None, :, :] + np.asarray(lay.wrap_offsets_m)[:, None, :]).reshape(-1, 2)
        d = np.hypot(*(lay.ue_pos_m[:, None, :2] - allc[None, :, :]).transpose(2, 0, 1))
        nearest = d.argmin(axis=1) % cen.shape[0]
        hit = nearest == np.asarray(lay.ue_cell_hint)
        dc = np.hypot(*(allc[:, None, :] - allc[None, :, :]).transpose(2, 0, 1))
        spacing = dc[dc > 1e-6].min()
        if tiles:
            assert hit.all()
            assert spacing == pytest.approx(isd / SQRT3)
        else:
            assert hit.mean() < 0.95 and spacing < 0.8 * isd / SQRT3
    # the rotation is rigid: ring-1 sites at 30 + 60 k, boresights kept
    # PT: a rotação é rígida: sítios do anel 1 em 30 + 60 k, apontamentos mantidos
    lay = Hex38901(n_rings=1, isd_m=isd, site_rotation_deg=30.0, ue_per_cell=1).place(np.random.default_rng(0))
    ang = np.degrees(np.arctan2(lay.site_pos_m[1:, 1], lay.site_pos_m[1:, 0])) % 360.0
    np.testing.assert_allclose(np.sort(ang), 30.0 + 60.0 * np.arange(6), atol=1e-9)
    np.testing.assert_allclose(np.hypot(*lay.site_pos_m[1:, :2].T), isd)
    np.testing.assert_array_equal(lay.cell_azimuth_deg[:3], [30.0, 150.0, 270.0])


@pytest.mark.parametrize("drop", ["per_cell", "uniform_area"])
def test_rotated_lattice_keeps_ues_in_the_area(drop):
    """Other drops on the rotated lattice: UEs stay in the rotated site hexagons, at >= min_d2d from every site.

    PT-BR: Outras realizações na rede girada: os UEs ficam nos hexágonos girados dos sítios, a >= min_d2d de todo sítio.
    """
    from vektorran.deployment.geometry import in_hex_cluster

    lay = Hex38901(n_rings=1, ue_per_cell=50, ue_drop=drop, site_rotation_deg=30.0).place(np.random.default_rng(4))
    c, s = np.cos(np.radians(-30.0)), np.sin(np.radians(-30.0))
    xy = lay.ue_pos_m[:, :2] @ np.array([[c, s], [-s, c]])  # undo the rotation / PT: desfaz a rotação
    assert in_hex_cluster(xy, 1, 500.0).all()
    d = np.hypot(*(lay.ue_pos_m[:, None, :2] - lay.site_pos_m[None, :, :2]).transpose(2, 0, 1))
    assert d.min() >= 35.0 - 1e-9


def test_ground_floor_outdoor_needs_floors():
    """ground_floor_outdoor without the floor model would make every UE outdoor: rejected.

    PT-BR: ground_floor_outdoor sem o modelo de andares tornaria todos os UEs outdoor: rejeitado.
    """
    with pytest.raises(ValueError, match="ground_floor_outdoor"):
        Hex38901(ground_floor_outdoor=True, ue_height_model="fixed")


def test_ground_floor_outdoor_links_o2i_to_height():
    """With ground_floor_outdoor the O2I UEs are exactly those above h_UT; same positions and heights.

    PT-BR: Com ground_floor_outdoor os UEs O2I são exatamente os acima de h_UT; mesmas posições e alturas.
    """
    kw = {"n_rings": 1, "ue_per_cell": 50, "wrap_around": False}
    a = Hex38901(**kw).place(np.random.default_rng(1))
    b = Hex38901(**kw, ground_floor_outdoor=True).place(np.random.default_rng(1))
    np.testing.assert_array_equal(a.ue_pos_m, b.ue_pos_m)
    np.testing.assert_array_equal(b.ue_indoor, b.ue_pos_m[:, 2] > 1.5)
    assert np.all(a.ue_indoor >= b.ue_indoor) and a.ue_indoor.sum() > b.ue_indoor.sum()
    assert np.all(b.ue_d2d_in_m[~b.ue_indoor] == 0.0) and not b.ue_o2i_high_loss[~b.ue_indoor].any()


def test_channel_site_sector_gives_each_sector_its_own_channel_key():
    """channel_site='sector' only sets Layout.cell_channel_site (one per cell); cell_site stays physical.

    PT-BR: channel_site='sector' apenas define Layout.cell_channel_site (um por célula); cell_site continua físico.
    """
    kw = {"n_rings": 1, "ue_per_cell": 5, "wrap_around": False}
    a = Hex38901(**kw).place(np.random.default_rng(3))
    b = Hex38901(**kw, channel_site="sector").place(np.random.default_rng(3))
    np.testing.assert_array_equal(a.cell_site, np.repeat(np.arange(7), 3))
    np.testing.assert_array_equal(b.cell_site, a.cell_site)
    assert a.cell_channel_site is None
    np.testing.assert_array_equal(a.channel_site(), a.cell_site)
    np.testing.assert_array_equal(b.channel_site(), np.arange(21))
    np.testing.assert_array_equal(a.cell_pos_m, b.cell_pos_m)
    np.testing.assert_array_equal(a.ue_pos_m, b.ue_pos_m)
    np.testing.assert_array_equal(a.site_pos_m, b.site_pos_m)


def test_channel_site_engine_level():
    """Engine: explicit 'site' is bit-exact with the default; 'sector' decorrelates co-sited cells 0 and 1 but
    keeps cell_site, n_sites and the O-RAN per-gNB nodes physical.

    PT-BR: Motor: 'site' explícito é idêntico bit a bit ao padrão; 'sector' descorrelaciona as células
    co-localizadas 0 e 1, mas mantém físicos cell_site, n_sites e os nós O-RAN por gNB.
    """
    from vektorran.core.engine import Simulator
    from vektorran.oran.e2node import E2Node

    def sim(site=None):
        params = {"ue_per_cell": 4}
        if site is not None:
            params["channel_site"] = site
        return Simulator("3gpp_uma", seed=5, overrides={"results.record": False, "deployment": {"params": params}})

    ref, exp, sec = sim(), sim("site"), sim("sector")
    np.testing.assert_array_equal(ref.links.coupling_db, exp.links.coupling_db)
    assert ref.cells.site[0] == ref.cells.site[1]  # cells 0 and 1 are co-sited / PT: co-localizadas
    l_ref, l_sec = ref.links, sec.links
    # shared draws: identical LOS and shadowing on co-sited cells; per sector: they differ
    # PT: sorteios compartilhados: LOS e sombreamento idênticos em células co-localizadas; por setor: diferem
    np.testing.assert_array_equal(l_ref.los[0], l_ref.los[1])
    np.testing.assert_array_equal(l_ref.shadowing_db[0], l_ref.shadowing_db[1])
    assert not np.array_equal(l_sec.shadowing_db[0], l_sec.shadowing_db[1]) or not np.array_equal(
        l_sec.los[0], l_sec.los[1]
    )
    np.testing.assert_array_equal(sec.cells.site, ref.cells.site)
    assert sec.info.n_sites == ref.info.n_sites
    nodes = [E2Node(x, node_scope="per_gnb").describe().node_ids for x in (ref, sec)]
    assert nodes[0] == nodes[1]


def test_o2i_loss_tr36873_option():
    """--o2i-loss tr36873 (default): 20 dB + 0.5 d2D-in on the O2I links, nothing on the others.

    PT-BR: --o2i-loss tr36873 (padrão): 20 dB + 0,5 d2D-in nos enlaces O2I, nada nos demais.
    """
    from vektorran.core.engine import Simulator

    ov = cs.overrides(smoke=True)
    assert ov["deployment"]["params"]["o2i_model"] == "tr36873"
    assert ov["channel.pathloss"] == {"name": "tr38901", "params": {"o2i_model": "tr36873"}}
    assert cs.overrides(o2i_loss="38901")["deployment"]["params"]["o2i_model"] == "38901"
    sim = Simulator("3gpp_uma", seed=1, overrides=ov)
    lay, links = sim.layout, sim.links
    ind = np.asarray(lay.ue_indoor, dtype=bool)
    d_in = np.asarray(lay.ue_d2d_in_m)
    assert ind.any() and (~ind).any() and d_in[ind].max() <= 25.0
    cells = sim.cells
    h_ut = np.asarray(lay.ue_pos_m)[:, 2]
    args = (np.asarray(links.d2d_m), np.asarray(links.d3d_m), cells.height_m, h_ut, sim.info.fc_ghz, links.los)
    kw = {"ue_idx": np.arange(h_ut.size), "cell_site": lay.channel_site()}  # same random h_E keys / PT: mesmas chaves
    pl_out = sim.pathloss.compute(*args, **kw)
    pl_in = sim.pathloss.compute(*args, indoor=ind, d2d_in_m=d_in, o2i_high_loss=lay.ue_o2i_high_loss, **kw)
    exp = np.broadcast_to(np.where(ind, 20.0 + 0.5 * d_in, 0.0), pl_out.shape)
    np.testing.assert_allclose(pl_in - pl_out, exp, atol=1e-9)
    with pytest.raises(ValueError, match="o2i loss"):
        cs.overrides(o2i_loss="x")


def test_lena_large_scale_options():
    """channel_site / sf_sigma map to the deployment and shadowing parameters (defaults: the ns-3 choices).

    PT-BR: channel_site / sf_sigma são mapeados nos parâmetros de implantação e de sombreamento (padrões: as
    escolhas do ns-3).
    """
    ov = cs.overrides(beamforming="cellscan")
    assert ov["deployment"]["params"]["channel_site"] == "sector"
    assert ov["channel.shadowing"] == {"name": "lsp_coupled", "params": {"sigma_los_db": 7.0, "sigma_nlos_db": 7.0}}
    assert cs.overrides()["channel.shadowing"]["name"] == "spatial"
    ov = cs.overrides(beamforming="cellscan", channel_site="site", sf_sigma="38901")
    assert ov["deployment"]["params"]["channel_site"] == "site" and ov["channel.shadowing"] == "lsp_coupled"
    assert "channel.shadowing" not in cs.overrides(sf_sigma="38901")
    with pytest.raises(ValueError, match="channel_site"):
        cs.overrides(channel_site="node")
    with pytest.raises(ValueError, match="sf_sigma"):
        cs.overrides(sf_sigma="x")


def test_o2i_draw_link_deployment():
    """o2i_draw='link': one d2D-in per channel-draw key and UE (Layout.link_d2d_in_m [C,U]); everything else of the
    drop (positions, per-UE attributes) unchanged; 'ue' (default) leaves link_d2d_in_m unset.

    PT-BR: o2i_draw='link': um d2D-in por chave de sorteio do canal e UE (Layout.link_d2d_in_m [C,U]); todo o resto
    da realização (posições, atributos por UE) não muda; 'ue' (padrão) deixa link_d2d_in_m vazio.
    """
    kw = {"n_rings": 1, "ue_per_cell": 6, "wrap_around": False, "o2i_model": "tr36873", "isd_m": 200.0}
    ref = Hex38901(**kw).place(np.random.default_rng(4))
    exp = Hex38901(**kw, o2i_draw="ue").place(np.random.default_rng(4))
    site = Hex38901(**kw, o2i_draw="link").place(np.random.default_rng(4))
    sec = Hex38901(**kw, o2i_draw="link", channel_site="sector").place(np.random.default_rng(4))
    assert ref.link_d2d_in_m is None and exp.link_d2d_in_m is None
    np.testing.assert_array_equal(ref.d2d_in_m(), ref.ue_d2d_in_m)
    for lay in (site, sec):
        for f in ("ue_pos_m", "ue_indoor", "ue_floor", "ue_d2d_in_m", "ue_o2i_high_loss", "cell_pos_m"):
            np.testing.assert_array_equal(getattr(lay, f), getattr(ref, f))
        d = lay.d2d_in_m()
        ind = np.asarray(lay.ue_indoor, dtype=bool)
        assert d.shape == (21, lay.n_ues)
        assert np.all(d[:, ~ind] == 0.0) and np.all((d[:, ind] >= 0.0) & (d[:, ind] <= 25.0))
        np.testing.assert_array_equal(lay.d2d_in_m(np.array([0, 2])), d[:, [0, 2]])
    ind = np.asarray(ref.ue_indoor, dtype=bool)
    # per site: co-sited cells share the draw, sites differ; per sector: co-sited cells differ
    # PT: por sítio: células co-localizadas compartilham o sorteio, sítios diferem; por setor: co-localizadas diferem
    np.testing.assert_array_equal(site.link_d2d_in_m[0], site.link_d2d_in_m[2])
    assert not np.array_equal(site.link_d2d_in_m[0, ind], site.link_d2d_in_m[3, ind])
    assert not np.array_equal(sec.link_d2d_in_m[0, ind], sec.link_d2d_in_m[1, ind])
    assert not np.array_equal(sec.link_d2d_in_m[0, ind], ref.ue_d2d_in_m[ind])


def test_o2i_loss_per_link_depth():
    """o2i_loss_db with a [C,U] d2D-in gives [C,U]; each row equals the per-UE call with that row's depth.

    PT-BR: o2i_loss_db com d2D-in [C,U] dá [C,U]; cada linha é igual à chamada por UE com a profundidade dessa linha.
    """
    from vektorran.channel.pathloss.o2i import o2i_loss_db

    rng = np.random.default_rng(0)
    ind = np.array([True, False, True, True])
    high = np.array([False, False, True, False])
    d = rng.random((3, 4)) * 25.0
    z = rng.standard_normal(4)
    for model in ("tr36873", "38901"):
        both = o2i_loss_db(4.0, d, high, None, ind, None, model=model, z=z)
        assert both.shape == (3, 4)
        for c in range(3):
            np.testing.assert_array_equal(both[c], o2i_loss_db(4.0, d[c], high, None, ind, None, model=model, z=z))


def test_link_d2d_in_shape_is_checked():
    """The engine rejects a Layout whose link_d2d_in_m is not [C,U].

    PT-BR: O motor rejeita um Layout cujo link_d2d_in_m não é [C,U].
    """
    from vektorran.core.engine import _check_layout

    lay = Hex38901(n_rings=0, ue_per_cell=2, wrap_around=False, o2i_draw="link").place(np.random.default_rng(1))
    _check_layout(lay)
    with pytest.raises(ValueError, match="link_d2d_in_m"):
        _check_layout(dataclasses.replace(lay, link_d2d_in_m=lay.link_d2d_in_m[:, :-1]))


def test_o2i_draw_link_and_plos_distance_engine_level():
    """Engine: explicit 'ue' / 'd2d_out' are bit-exact with the defaults. o2i_draw='link' changes only the O2I loss
    (pathloss of indoor UEs, by 0.5·(d2D-in per link − d2D-in per UE) for tr36873) and the LOS state through d2D-out;
    indoor_plos_distance='d2d' changes only the LOS probability of indoor UEs.

    PT-BR: Motor: 'ue' / 'd2d_out' explícitos são idênticos bit a bit aos padrões. o2i_draw='link' muda apenas a perda
    O2I (perda de percurso de UEs indoor, em 0,5·(d2D-in por enlace − d2D-in por UE) para tr36873) e o estado LOS via
    d2D-out; indoor_plos_distance='d2d' muda apenas a probabilidade de LOS de UEs indoor.
    """
    from vektorran.core.engine import Simulator

    def sim(draw=None, dist=None, los_name="tr38901"):
        dep = {"ue_per_cell": 4, "o2i_model": "tr36873", "channel_site": "sector"}
        if draw is not None:
            dep["o2i_draw"] = draw
        los = {"name": los_name, "params": {} if dist is None else {"indoor_plos_distance": dist}}
        ov = {
            "results.record": False,
            "deployment": {"params": dep},
            "channel.pathloss": {"name": "tr38901", "params": {"o2i_model": "tr36873"}},
            "channel.los": los,
        }
        return Simulator("3gpp_uma", seed=5, overrides=ov)

    ref = sim()
    for other in (sim("ue"), sim(dist="d2d_out")):
        np.testing.assert_array_equal(ref.links.coupling_db, other.links.coupling_db)
        np.testing.assert_array_equal(ref.links.los, other.links.los)
    ind = np.asarray(ref.layout.ue_indoor, dtype=bool)
    # P_LOS from the full d2D: outdoor UEs untouched, some indoor links change their state
    # PT: P_LOS pelo d2D inteiro: UEs outdoor intactos, alguns enlaces indoor mudam de estado
    full = sim(dist="d2d")
    np.testing.assert_array_equal(full.links.los[:, ~ind], ref.links.los[:, ~ind])
    np.testing.assert_array_equal(full.links.coupling_db[:, ~ind], ref.links.coupling_db[:, ~ind])
    assert (full.links.los[:, ind] != ref.links.los[:, ind]).any()
    assert full.links.los[:, ind].sum() < ref.links.los[:, ind].sum()  # d2D >= d2D-out / PT: d2D >= d2D-out
    # same with the plain UMa LOS component (the option lives in the shared LosParams)
    # PT: o mesmo com o componente LOS UMa simples (a opção está nos LosParams compartilhados)
    np.testing.assert_array_equal(sim(dist="d2d", los_name="uma").links.los, full.links.los)
    # d2D-in per link with the P_LOS on d2D: LOS identical (the depth does not enter), pathloss differs by
    # 0.5 * (d_link - d_ue) on indoor links only
    # PT: d2D-in por enlace com P_LOS no d2D: LOS idêntico (a profundidade não entra), a perda de percurso difere
    # PT: em 0,5 * (d_link - d_ue) apenas nos enlaces indoor
    link = sim("link", "d2d")
    np.testing.assert_array_equal(link.links.los, full.links.los)
    np.testing.assert_array_equal(link.links.shadowing_db, full.links.shadowing_db)
    d_link = link.layout.d2d_in_m()
    d_ue = np.asarray(full.layout.ue_d2d_in_m)
    exp = 0.5 * (d_link - d_ue[None, :])
    np.testing.assert_allclose(link.links.pathloss_db - full.links.pathloss_db, exp, atol=1e-9)
    assert np.abs(exp[:, ind]).max() > 1.0 and np.all(exp[:, ~ind] == 0.0)


def test_lena_plos_o2i_draw_cqi0_options():
    """--plos-distance / --o2i-draw / --cqi0 map to the LOS, deployment and link-adaptation parameters (defaults:
    the ns-3 / 5G-LENA choices); invalid values raise.

    PT-BR: --plos-distance / --o2i-draw / --cqi0 são mapeados nos parâmetros de LOS, implantação e adaptação de
    enlace (padrões: as escolhas do ns-3 / 5G-LENA); valores inválidos levantam erro.
    """
    ov = cs.overrides(beamforming="cellscan")
    assert ov["channel.los"] == {"name": "tr38901", "params": {"indoor_plos_distance": "d2d"}}
    assert ov["deployment"]["params"]["o2i_draw"] == "link"
    assert ov["phy.link_adaptation"] == {"name": "olla", "params": {"bler_target": 0.1, "cqi0_policy": "lowest_mcs"}}
    ov = cs.overrides(plos_distance="d2d_out", o2i_draw="ue", cqi0="ineligible")
    assert ov["channel.los"]["params"]["indoor_plos_distance"] == "d2d_out"
    assert ov["deployment"]["params"]["o2i_draw"] == "ue"
    assert ov["phy.link_adaptation"]["params"]["cqi0_policy"] == "ineligible"
    for kw, msg in (
        ({"plos_distance": "x"}, "plos_distance"),
        ({"o2i_draw": "x"}, "o2i_draw"),
        ({"cqi0": "x"}, "cqi0"),
    ):
        with pytest.raises(ValueError, match=msg):
            cs.overrides(**kw)


def test_dropped_cell_association_uses_the_hint():
    """dropped_cell returns the drop cell whatever the RSRP, and argmax(RSRP) without a hint.

    PT-BR: dropped_cell retorna a célula sorteada qualquer que seja o RSRP, e argmax(RSRP) sem dica.
    """
    lay = Hex38901(n_rings=1, ue_per_cell=3).place(np.random.default_rng(2))
    rng = np.random.default_rng(0)
    rsrp = rng.normal(size=(lay.cell_pos_m.shape[0], lay.ue_pos_m.shape[0]))
    a = DroppedCell()
    a.bind(lay)
    np.testing.assert_array_equal(a.associate(rsrp, None, np.zeros(rsrp.shape[0]), rng), lay.ue_cell_hint)
    a.bind(dataclasses.replace(lay, ue_cell_hint=None))
    np.testing.assert_array_equal(a.associate(rsrp, None, np.zeros(rsrp.shape[0]), rng), rsrp.argmax(axis=0))
    bad = np.asarray(lay.ue_cell_hint).copy()
    bad[[0, 5]] = [-1, rsrp.shape[0]]  # negative / out-of-range hints fall back to argmax(RSRP)
    # PT: dicas negativas / fora do intervalo recaem em argmax(RSRP)
    a.bind(dataclasses.replace(lay, ue_cell_hint=bad))
    got = a.associate(rsrp, None, np.zeros(rsrp.shape[0]), rng)
    exp = np.where((bad >= 0) & (bad < rsrp.shape[0]), bad, rsrp.argmax(axis=0))
    np.testing.assert_array_equal(got, exp)
    assert got[0] == rsrp[:, 0].argmax() and got[5] == rsrp[:, 5].argmax()
    a.bind(dataclasses.replace(lay, ue_cell_hint=bad[:-1]))
    with pytest.raises(ValueError, match="shape"):
        a.associate(rsrp, None, np.zeros(rsrp.shape[0]), rng)


def test_overrides_build_densea():
    """The overrides resolve to DenseA: 21 cells, 210 UEs, 52 PRB, 54 beams at 4 GHz (SSB limit off).

    PT-BR: As sobrescritas resolvem para o DenseA: 21 células, 210 UEs, 52 PRB, 54 feixes em 4 GHz (limite de SSB
    desligado).
    """
    from vektorran.core.engine import Simulator

    sim = Simulator("3gpp_uma", seed=1, overrides=cs.overrides())
    assert (sim.info.n_cells, sim.info.n_ues, sim.info.n_rb) == (21, 210, 52)
    assert sim.bm is not None and sim.bm.n_beams == 54
    np.testing.assert_array_equal(sim.ues.serving_cell, sim.layout.ue_cell_hint)
    ov = cs.overrides()
    ov["beam_management"] = {**ov["beam_management"], "enforce_ssb_l_max": True}
    with pytest.raises(ValueError, match="L_max"):
        Simulator("3gpp_uma", seed=1, overrides=ov)


def test_smoke_run_and_compare(tmp_path):
    """Smoke run (2 UEs per sector) writes the CSV; compare works on it and on a synthetic 5G-LENA CSV.

    PT-BR: A execução rápida (2 UEs por setor) grava o CSV; compare funciona nele e num CSV sintético do 5G-LENA.
    """
    out = tmp_path / "vr.csv"
    assert cs.main(["run", "--smoke", "--drops", "2", "--slots", "12", "--warmup", "2", "--out", str(out)]) == 0
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 42
    for col in ("drop", "ue", "cell", "indoor", "height_m", "mean_dl_sinr_db", "throughput_mbps"):
        assert col in rows[0]
    assert all(r["cell"] == r["drop_cell"] for r in rows)
    lena = tmp_path / "lena.csv"
    rng = np.random.default_rng(0)
    with lena.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "cell", "rnti", "mean_dl_sinr_db", "throughput_mbps"])
        for i, v in enumerate(rng.normal(10.0, 8.0, 300)):
            w.writerow([i // 210, i % 21, i % 210 + 1, f"{v:.3f}", "5.0"])
    png = tmp_path / "cdf.png"
    pytest.importorskip("matplotlib")
    assert cs.main(["compare", "--lena", str(lena), "--vr", str(out), "--plot", str(png)]) == 0
    assert png.stat().st_size > 0


def test_compare_statistics():
    """Percentile differences and the KS statistic on known samples.

    PT-BR: Diferenças de percentis e a estatística KS em amostras conhecidas.
    """
    a = np.arange(100.0)
    r = cs.compare(a, a + 1.0)
    assert all(abs(d - 1.0) < 1e-9 for _, _, d in r["pct"].values())
    assert r["ks"] == pytest.approx(0.01)
    assert cs.ks_statistic(a, a + 1000.0) == 1.0
    assert cs.compare(a, a)["ks_pvalue"] == pytest.approx(1.0)
    b = np.random.default_rng(1).normal(size=400)
    c = np.random.default_rng(2).normal(size=400)
    assert cs.ks_pvalue(cs.ks_statistic(b, c), 400, 400) > 0.01


def test_single_pol_ports_and_dft_grid():
    """n_pol=1 port layout, unit-norm DFT grid and best-beam search on a pure DFT channel.

    PT-BR: Layout de portas n_pol=1, grade DFT de norma unitária e busca do melhor feixe num canal DFT puro.
    """
    from vektorran.antenna.codebook import dft_grid, port_layout
    from vektorran.phy.precoding.components import best_dft_beam

    lay = port_layout(32, 8, 4, 2, 2, n_pol=1)
    assert (lay.n1, lay.n2, lay.n_pol, lay.n_ports) == (8, 4, 1, 32)
    with pytest.raises(ValueError):
        port_layout(32, 8, 2, n_pol=1)
    g = dft_grid(lay)
    assert g.shape == (32, 128)
    np.testing.assert_allclose(np.linalg.norm(g, axis=0), 1.0)
    target = np.array([3, 77, 120])
    H = np.conj(g[:, target]).T[:, None, None, :] * np.ones((1, 4, 1, 1))  # [K,B,R,T] matched to the beams
    np.testing.assert_array_equal(best_dft_beam(H, g), target)


def test_dual_pol_grids_are_co_phased():
    """Dual-pol grids: [v; j^p v]/√2, unit norm, best beam found on a co-phased channel.

    PT-BR: Grades de dupla polarização: [v; j^p v]/√2, norma unitária, melhor feixe achado num canal co-fasado.
    """
    from vektorran.antenna.codebook import cellscan_grid, dft_grid, port_layout
    from vektorran.phy.precoding.components import best_dft_beam

    g1 = dft_grid(port_layout(8, 4, 2, 2, 2, n_pol=1))
    g2 = dft_grid(port_layout(16, 4, 2, 2, 2))
    assert g2.shape == (16, 4 * g1.shape[1])
    np.testing.assert_allclose(np.linalg.norm(g2, axis=0), 1.0)
    np.testing.assert_allclose(g2[8:, 2 * g1.shape[1] + 5], -g2[:8, 2 * g1.shape[1] + 5])
    c = cellscan_grid(4, 2, 0.5, 0.8, 2)
    assert c.shape == (16, 32) and np.allclose(c[:8, 8 + 3], cellscan_grid(4, 2, 0.5, 0.8)[:, 3] / np.sqrt(2))
    H = np.conj(g2[:, [7, 100]]).T[:, None, None, :]
    np.testing.assert_array_equal(best_dft_beam(H, g2), [7, 100])


def test_dft_grid_port_order_matches_the_panel():
    """DFT beam (l, m) has the full array gain T on the panel's array response at the direction where
    d_h·sinθ·sinφ ≡ −l/(N1O1) and d_v·cosθ ≡ −m/(N2O2), and is the best beam there: the port order
    t = i1·N2 + i2 of the grid is the panel's element order (vertical index fastest).

    PT-BR: O feixe DFT (l, m) tem o ganho pleno T do arranjo na resposta do painel na direção em que
    d_h·senθ·senφ ≡ −l/(N1O1) e d_v·cosθ ≡ −m/(N2O2), e é o melhor feixe ali: a ordem de portas t = i1·N2 + i2 da
    grade é a ordem dos elementos do painel (índice vertical mais rápido).
    """
    from vektorran.antenna.codebook import dft_grid, port_layout
    from vektorran.antenna.tr38901 import Tr38901Panel
    from vektorran.phy.precoding.components import best_dft_beam

    g = dft_grid(port_layout(32, 8, 4, 2, 2, n_pol=1))
    pan = Tr38901Panel(element="isotropic", m=4, n=8, p=1, d_h=0.5, d_v=0.8, pol_slants_deg=[0.0], weighting="element")
    lm = [(0, 0), (1, 0), (0, 1), (3, 2), (13, 6), (5, 7), (15, 1)]
    th, ph = [], []
    for l1, m1 in lm:
        u1 = (-l1 / 16 + 0.5) % 1.0 - 0.5
        u2 = (-m1 / 8 + 0.5) % 1.0 - 0.5
        t = np.arccos(u2 / 0.8)
        th.append(np.degrees(t))
        ph.append(np.degrees(np.arcsin(u1 / (0.5 * np.sin(t)))))
    a = pan.steering(np.array(th), np.array(ph), np.zeros((len(lm), 3)))  # [N,T]
    idx = np.array([l1 * 8 + m1 for l1, m1 in lm])
    gain = np.abs(a @ g) ** 2
    np.testing.assert_allclose(gain[np.arange(len(lm)), idx], 32.0, rtol=1e-9)
    np.testing.assert_array_equal(gain.argmax(axis=1), idx)
    np.testing.assert_array_equal(best_dft_beam(a[:, None, None, :], g), idx)


def test_beam_cqi_reports_the_best_beam_sinr():
    """beam_cqi: the per-RB SINR is that of the best beam of the grid on h_white (T times the SISO-equivalent SINR
    for a channel matched to a beam), for both grids; without h_white it equals cqi.

    PT-BR: beam_cqi: a SINR por RB é a do melhor feixe da grade sobre h_white (T vezes a SINR SISO equivalente para
    um canal casado com um feixe), para as duas grades; sem h_white é igual ao cqi.
    """
    from vektorran.antenna.codebook import cellscan_grid, dft_grid, port_layout
    from vektorran.core.interfaces import SinrMeasurement
    from vektorran.phy.csi_3gpp import BeamCqiCsi, CqiCsi
    from vektorran.testing.fixtures import make_info

    ports = port_layout(32, 8, 4, 2, 2, n_pol=1)
    info = dataclasses.replace(make_info(n_ues=3, n_rb=8), ports=ports)
    snr = np.array([0.5, 2.0, 8.0])
    for beams, g, idx in (
        ("dft", dft_grid(ports), [3, 70, 127]),
        ("cellscan", cellscan_grid(8, 4, 0.5, 0.8), [0, 13, 31]),
    ):
        csi = BeamCqiCsi(mode="perfect", include_sinr=True, beams=beams, d_v=0.8)
        csi.reset(info)
        h = np.conj(g[:, idx]).T[:, None, None, :] * np.sqrt(snr)[:, None, None, None]
        h = np.broadcast_to(h, (3, 8, 1, 32)).copy()  # [U,B,R,T]
        base = np.repeat((np.sum(np.abs(h) ** 2, axis=(2, 3)) / 32)[:, :1], 8, axis=1)
        csi.measure(0, SinrMeasurement(slot=0, sinr_rb_lin=base, h_white=h))
        r = csi.available(0)
        np.testing.assert_allclose(r.sinr_rb_lin, np.repeat(snr[:, None], 8, axis=1), rtol=1e-9)
        np.testing.assert_allclose(r.sinr_rb_lin, 32.0 * base, rtol=1e-9)
    plain, beam = CqiCsi(mode="perfect", include_sinr=True), BeamCqiCsi(mode="perfect", include_sinr=True)
    for c in (plain, beam):
        c.reset(info)
        c.measure(0, SinrMeasurement(slot=0, sinr_rb_lin=np.full((3, 8), 4.0)))
    np.testing.assert_array_equal(plain.available(0).sinr_rb_lin, beam.available(0).sinr_rb_lin)
    np.testing.assert_array_equal(plain.available(0).cqi_wb, beam.available(0).cqi_wb)


def test_mimo_dft_smoke_run():
    """mimo_dft variant: 32 single-pol ports through the TR 38.901 cluster channel, finite per-UE SINR.

    PT-BR: Variante mimo_dft: 32 portas de polarização única pelo canal por clusters da TR 38.901, SINR por UE
    finita.
    """
    rows, s = cs.run(drops=1, slots=6, warmup=1, beamforming="mimo_dft", smoke=True)
    assert len(rows) == 42 and s["beamforming"] == "mimo_dft"
    v = np.array([r["mean_dl_sinr_db"] for r in rows if r["n_tb"] > 0])
    assert v.size > 10 and np.all(np.isfinite(v))
    assert all(np.isfinite(r["geometry_sinr_db"]) for r in rows)


def test_cellscan_grid_points_its_beams():
    """Each cell-scan beam has the full array gain T at its own (θ_k, φ_s) on the panel's array response, and is
    the best beam there; the angles are the 5G-LENA-style set.

    PT-BR: Cada feixe de varredura de célula tem o ganho pleno T do arranjo na sua própria direção (θ_k, φ_s) na
    resposta do painel e é o melhor feixe ali; os ângulos são o conjunto no estilo do 5G-LENA.
    """
    from vektorran.antenna.codebook import cellscan_grid
    from vektorran.antenna.tr38901 import Tr38901Panel

    g = cellscan_grid(8, 4, 0.5, 0.8)
    assert g.shape == (32, 32)
    pan = Tr38901Panel(element="isotropic", m=4, n=8, p=1, d_h=0.5, d_v=0.8, pol_slants_deg=[0.0], weighting="element")
    th = np.repeat([22.5, 67.5, 112.5, 157.5], 8)
    ph = np.tile(np.arange(-90.0, 90.0, 22.5), 4)
    gain = np.abs(pan.steering(th, ph, np.zeros((32, 3))) @ g) ** 2
    np.testing.assert_allclose(np.diag(gain), 32.0)
    np.testing.assert_array_equal(gain.argmax(axis=1), np.arange(32))


def test_cellscan_precoder_holds_the_beam_per_period():
    """The beam of a UE is chosen at its first use in a period and held until the next period.

    PT-BR: O feixe de um UE é escolhido no primeiro uso de um período e mantido até o período seguinte.
    """
    from types import SimpleNamespace

    from vektorran.antenna.codebook import cellscan_grid, port_layout
    from vektorran.phy.precoding.components import CellScanPrecoder

    pre = CellScanPrecoder(d_v=0.8, period_slots=10)
    pre.reset(SimpleNamespace(n_ues=2, ports=port_layout(32, 8, 4, n_pol=1)))
    g = cellscan_grid(8, 4, 0.5, 0.8)

    def chan(b):
        return np.conj(g[:, b])[None, None, None, :]

    def beam(w):
        return int(np.argmax(np.abs(np.conj(g).T @ w[0, 0, :, 0])))

    assert beam(pre.weights(chan(5), None, ues=[1])) == 5
    pre.observe(SimpleNamespace(slot=8))  # slot 9: same period / PT: slot 9: mesmo período
    assert beam(pre.weights(chan(20), None, ues=[1])) == 5
    pre.observe(SimpleNamespace(slot=9))  # slot 10: new period / PT: slot 10: novo período
    assert beam(pre.weights(chan(20), None, ues=[1])) == 20


def test_cellscan_smoke_run_short_window():
    """cellscan variant runs; the 20-slot mean column is present.

    PT-BR: A variante cellscan é executada; a coluna da média de 20 slots está presente.
    """
    rows, s = cs.run(drops=1, slots=8, warmup=1, beamforming="cellscan", smoke=True)
    assert len(rows) == 42 and s["beamforming"] == "cellscan"
    assert "mean_dl_sinr_20ms_db" in rows[0]
    v = np.array([r["mean_dl_sinr_db"] for r in rows if r["n_tb"] > 0])
    assert v.size > 10 and np.all(np.isfinite(v))


def test_export_sinr_from_sqlite(tmp_path):
    """scripts/5glena/export_sinr.py: per (run, cell, RNTI) of BWP 0, the TB count and the linear mean in dB.

    PT-BR: scripts/5glena/export_sinr.py: por (run, célula, RNTI) da BWP 0, o número de TBs e a média linear em dB.
    """
    import sqlite3

    spec = importlib.util.spec_from_file_location("export_sinr", ROOT / "scripts" / "5glena" / "export_sinr.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    db = tmp_path / "s.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE sinr (CellId INTEGER, BwpId INTEGER, Rnti INTEGER, AvgSinr DOUBLE, Seed INTEGER, Run INTEGER)"
    )
    con.executemany(
        "INSERT INTO sinr VALUES (?,?,?,?,?,?)",
        [(1, 0, 1, 1.0, 1, 3), (1, 0, 1, 99.0, 1, 3), (2, 0, 4, 10.0, 1, 3), (2, 1, 4, 1e6, 1, 3)],
    )
    con.commit()
    con.close()
    out = tmp_path / "lena.csv"
    assert ex.export([str(db)], str(out)) == 2
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["run"], r["cell"], r["rnti"], r["n_tb"]) for r in rows] == [("3", "1", "1", "2"), ("3", "2", "4", "1")]
    assert float(rows[0]["mean_dl_sinr_db"]) == pytest.approx(10 * np.log10(50.0), abs=1e-4)
    assert float(rows[1]["mean_dl_sinr_db"]) == pytest.approx(10.0, abs=1e-4)
    np.testing.assert_allclose(cs.read_column(out), [10 * np.log10(50.0), 10.0], atol=1e-4)
