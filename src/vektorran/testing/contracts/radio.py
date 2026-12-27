"""Contracts of the generic card checks and of the radio kinds: deployment, mobility, LOS, pathloss,
shadowing, fading, precoder, antenna and CSI.

PT-BR: Contratos das verificações genéricas da ficha e dos kinds de rádio: implantação, mobilidade, LOS,
perda de percurso, sombreamento, desvanecimento, pré-codificador, antena e CSI.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vektorran.core.component import Component
from vektorran.core.interfaces import (
    CsiReport,
    FadingOutput,
    Layout,
    SinrMeasurement,
    required_methods,
)
from vektorran.testing.contracts.base import ContractEnv, _close, contract
from vektorran.testing.fixtures import (
    make_links,
    make_positions,
)


# ============================================================================ generic / genéricos
@contract("*")
def card_and_params(env: ContractEnv) -> None:
    card = getattr(env.cls, "card", None)
    assert card is not None, "class is not registered (no card)"
    assert card.summary, "card.summary is empty"
    assert card.status in ("validated", "tested", "experimental")
    env.cls.Params.model_json_schema()  # serializable schema / PT: schema serializável
    inst = env.make()
    assert isinstance(inst, Component), "components must subclass vektorran.core.component.Component"
    for m in required_methods(card.kind):
        assert callable(getattr(inst, m, None)), f"missing method {m}"


# ============================================================================ deployment
@contract("deployment")
def deployment_shapes(env: ContractEnv) -> None:
    lay = env.make().place(env.rng(1))
    assert isinstance(lay, Layout)
    c, u = lay.n_cells, lay.n_ues
    assert c > 0
    assert lay.cell_pos_m.shape == (c, 3) and lay.ue_pos_m.shape == (u, 3)
    assert lay.cell_azimuth_deg.shape == (c,) and lay.cell_site.shape == (c,)
    assert lay.ue_indoor.shape == (u,) and lay.ue_indoor.dtype == bool
    assert np.all(np.isfinite(lay.cell_pos_m)) and np.all(np.isfinite(lay.ue_pos_m))
    assert np.all(lay.cell_pos_m[:, 2] > 0) and np.all(lay.ue_pos_m[:, 2] > 0), "heights must be > 0"


@contract("deployment")
def deployment_deterministic(env: ContractEnv) -> None:
    a = env.make().place(env.rng(7))
    b = env.make().place(env.rng(7))
    assert _close(a.ue_pos_m, b.ue_pos_m) and _close(a.cell_pos_m, b.cell_pos_m)


# ============================================================================ mobility
@contract("mobility")
def mobility_shapes_deterministic(env: ContractEnv) -> None:
    _, _, pos = make_positions(env.info, env.rng(0))
    outs = []
    for _ in range(2):
        m, rng = env.make(), env.rng(3)
        vel = m.init_velocity(pos, rng)
        assert vel.shape == pos.shape
        p, v = pos, vel
        for _ in range(5):
            p, v = m.update(p, v, 1e-3, rng)
            assert p.shape == pos.shape and v.shape == pos.shape
            assert np.all(np.isfinite(p)) and np.all(np.isfinite(v))
        outs.append(p)
    assert _close(outs[0], outs[1]), "same seed must give same trajectory"


# ============================================================================ los
@contract("los")
def los_probability_range(env: ContractEnv) -> None:
    d = np.tile(np.linspace(10, 5000, 50), (3, 1))
    p = np.asarray(env.make().p_los(d, np.full(3, 25.0), np.full(50, 1.5), np.zeros(50, bool)))
    assert p.shape == d.shape, f"shape {p.shape} != {d.shape}"
    assert np.all((p >= 0) & (p <= 1)), "probabilities must be in [0,1]"


@contract("los", "recommended")
def los_nonincreasing_with_distance(env: ContractEnv) -> None:
    d = np.tile(np.linspace(10, 5000, 50), (3, 1))
    p = np.asarray(env.make().p_los(d, np.full(3, 25.0), np.full(50, 1.5), np.zeros(50, bool)))
    assert np.all(np.diff(p, axis=1) <= 1e-12)


# ============================================================================ pathloss
def _pl(env: ContractEnv, los: bool, fc: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    d2d = np.tile(np.linspace(10, 5000, 200), (3, 1))
    h_bs, h_ut = np.full(3, 25.0), np.full(200, 1.5)
    d3d = np.sqrt(d2d**2 + (h_bs[:, None] - h_ut[None, :]) ** 2)
    lmask = np.full(d2d.shape, los)
    return np.asarray(env.make().compute(d2d, d3d, h_bs, h_ut, fc, lmask), dtype=float), d2d


@contract("pathloss")
def pathloss_shape_finite_positive(env: ContractEnv) -> None:
    for los in (True, False):
        pl, d = _pl(env, los)
        assert pl.shape == d.shape, f"shape {pl.shape} != {d.shape}"
        assert np.all(np.isfinite(pl)) and np.all(pl > 0)


@contract("pathloss")
def pathloss_monotonic_in_distance(env: ContractEnv) -> None:
    for los in (True, False):
        pl, _ = _pl(env, los)
        assert np.all(np.diff(pl, axis=1) >= -1e-9), "pathloss must not decrease with distance"


@contract("pathloss", "recommended")
def pathloss_nlos_not_below_los(env: ContractEnv) -> None:
    assert np.all(_pl(env, False)[0] >= _pl(env, True)[0] - 1e-9)


@contract("pathloss", "recommended")
def pathloss_increases_with_frequency(env: ContractEnv) -> None:
    assert np.all(_pl(env, True, 28.0)[0] >= _pl(env, True, 3.5)[0] - 1e-9)


# ============================================================================ shadowing
@contract("shadowing")
def shadowing_shape_deterministic(env: ContractEnv) -> None:
    _, _, up = make_positions(env.info, env.rng(0))
    los = np.ones((env.info.n_cells, up.shape[0]), dtype=bool)
    idx = np.arange(up.shape[0])
    a = np.asarray(env.make().sample(up, los, env.rng(5), ue_idx=idx))
    b = np.asarray(env.make().sample(up, los, env.rng(5), ue_idx=idx))
    assert a.shape == los.shape and np.all(np.isfinite(a))
    assert _close(a, b)
    sub = np.asarray(env.make().sample(up[:3], los[:, :3], env.rng(5), ue_idx=idx[:3]))
    assert sub.shape == (env.info.n_cells, 3), "partial (column) updates must be supported"


# ============================================================================ fading
def _gain(out: Any, info: Any) -> np.ndarray:
    assert isinstance(out, FadingOutput), "channel() must return FadingOutput"
    assert (out.gain is None) != (out.H is None), "exactly one of gain/H must be set"
    if out.is_sparse:
        assert out.gain is not None and out.ues is not None, "sparse FadingOutput needs gain, cells and ues"
        g, c, u = np.asarray(out.gain), np.asarray(out.cells), np.asarray(out.ues)
        assert g.ndim == 2 and c.shape == u.shape == (g.shape[0],), "sparse gain must be [K,B] with cells/ues [K]"
        assert g.shape[1] in (1, info.n_rb)
        assert np.all((c >= 0) & (c < info.n_cells) & (u >= 0) & (u < info.n_ues))
        assert np.unique(c * info.n_ues + u).size == c.size, "sparse links must be unique"
        return out.dense(info.n_cells, info.n_ues, info.n_rb)
    if out.gain is not None:
        g = np.asarray(out.gain)
        assert g.ndim == 3, "gain must be 3-D (broadcastable to [C,U,B])"
        np.broadcast_shapes(g.shape, (info.n_cells, info.n_ues, info.n_rb))
        return g
    H = np.asarray(out.H)
    assert H.ndim == 5 and H.shape[0] == info.n_cells and H.shape[1] == info.n_ues
    assert H.shape[-1] == info.n_rb
    return np.mean(np.abs(H) ** 2, axis=(2, 3))


@contract("fading")
def fading_shape_nonnegative_deterministic(env: ContractEnv) -> None:
    info = env.info
    links = make_links(info, env.rng(0))
    outs = []
    for _ in range(2):
        f, rng = env.make(), env.rng(11)
        seq = [_gain(f.channel(links, s * info.slot_duration_s, rng), info) for s in range(5)]
        for g in seq:
            assert np.all(np.isfinite(g)) and np.all(g >= 0)
        outs.append(seq)
    assert all(_close(x, y) for x, y in zip(*outs, strict=True))


@contract("fading", "recommended")
def fading_unit_mean_power(env: ContractEnv) -> None:
    info = env.info
    links, f, rng = make_links(info, env.rng(0)), env.make(), env.rng(2)
    acc = [
        np.broadcast_to(_gain(f.channel(links, s * 1e-3, rng), info), (info.n_cells, info.n_ues, info.n_rb)).mean()
        for s in range(0, 2000, 10)
    ]
    assert 0.5 < float(np.mean(acc)) < 2.0, f"mean power {np.mean(acc):.3f}"


@contract("fading")
def fading_matrix_shapes(env: ContractEnv) -> None:
    """v1.2 optional ``matrix``: H [K,R,T,B'] with unique links incl. every serving link.

    PT-BR: ``matrix`` opcional da v1.2: H [K,R,T,B'] com enlaces únicos, incluindo todo enlace servidor.
    """
    if not callable(getattr(env.cls, "matrix", None)):
        return
    import dataclasses

    from vektorran.antenna.codebook import port_layout
    from vektorran.core.interfaces import ChannelMatrix

    info = dataclasses.replace(env.info, n_tx=4, n_rx=2, max_layers=2, ports=port_layout(4), mimo=True)
    links = make_links(info, env.rng(0))
    f = env.make(info)
    cm = f.matrix(links, 0.0, env.rng(3))
    assert isinstance(cm, ChannelMatrix), "matrix() must return ChannelMatrix"
    H, c, u = np.asarray(cm.H), np.asarray(cm.cells), np.asarray(cm.ues)
    assert H.ndim == 4 and H.shape[1:3] == (2, 4) and H.shape[-1] in (1, info.n_rb), H.shape
    assert c.shape == u.shape == (H.shape[0],)
    assert np.unique(c * info.n_ues + u).size == c.size, "links must be unique"
    have = set(zip(c.tolist(), u.tolist(), strict=True))
    serv = np.asarray(links.serving_cell)
    assert all((int(serv[k]), k) in have for k in range(info.n_ues)), "serving links missing"
    assert np.all(np.isfinite(H))


# ============================================================================ precoder
def _mimo_info(env: ContractEnv) -> Any:
    import dataclasses

    from vektorran.antenna.codebook import port_layout

    return dataclasses.replace(env.info, n_tx=4, n_rx=2, max_layers=2, ports=port_layout(4), mimo=True)


@contract("precoder")
def precoder_unit_columns(env: ContractEnv) -> None:
    """SU call ``weights(H[K,B,R,T], csi, ues=, layers=)`` (or MU call on [G,N,T]): unit-norm
    columns for the requested layers, zero beyond.

    PT-BR: Chamada SU ``weights(H[K,B,R,T], csi, ues=, layers=)`` (ou chamada MU sobre [G,N,T]): colunas de norma
    unitária para as camadas pedidas, zero além delas.
    """
    info = _mimo_info(env)
    pre = env.make(info)
    rng = env.rng(4)
    k = 5
    H = (rng.standard_normal((k, info.n_rb, 2, 4)) + 1j * rng.standard_normal((k, info.n_rb, 2, 4))) / np.sqrt(2)
    csi = CsiReport(
        ri=np.full(info.n_ues, 2), age_slots=np.zeros(info.n_ues, np.int64), valid=np.ones(info.n_ues, bool),
        pmi=np.arange(info.n_ues) % 8,
    )  # fmt: skip
    ues, layers = np.arange(k), np.array([1, 2, 1, 2, 2])
    try:
        W = np.asarray(pre.weights(H, csi, ues=ues, layers=layers))
    except TypeError:  # MU precoder: stacked effective channels / PT: precoder MU: canais efetivos empilhados
        Heff = H[:, 0, :, :]  # [G,N=2,T]
        W = np.asarray(pre.weights(Heff, None))
        assert W.shape == (k, 4, 2)
        assert np.allclose(np.linalg.norm(W, axis=1), 1.0)
        return
    assert W.ndim == 4 and W.shape[0] == k and W.shape[2] == 4 and W.shape[1] in (1, info.n_rb), W.shape
    nrm = np.linalg.norm(W, axis=2)  # [K,B',L]
    for i in range(k):
        assert np.allclose(nrm[i, :, : layers[i]], 1.0), "requested layers must have unit-norm columns"
        assert np.allclose(nrm[i, :, layers[i] :], 0.0), "columns beyond the layers must be zero"


# ============================================================================ antenna
@contract("antenna")
def antenna_shape_and_boresight(env: ContractEnv) -> None:
    alpha = np.array([0.0, 120.0])
    orient = np.column_stack([alpha, np.zeros(2), np.zeros(2)])
    phi = np.tile(np.linspace(-180, 179, 73), (2, 1))
    theta = np.full_like(phi, 92.0)
    g = np.asarray(env.make().gain_db(theta, phi, orient))
    assert g.shape == phi.shape and np.all(np.isfinite(g))
    o1 = orient[:1]
    g0 = np.asarray(env.make().gain_db(np.full((1, 1), 92.0), np.zeros((1, 1)), o1)).item()
    g180 = np.asarray(env.make().gain_db(np.full((1, 1), 92.0), np.full((1, 1), 180.0), o1)).item()
    assert g0 >= g180 - 1e-9, "boresight gain below back-lobe gain"


# ============================================================================ csi
@contract("csi")
def csi_report_shapes_deterministic(env: ContractEnv) -> None:
    info = env.info
    outs = []
    for _ in range(2):
        c, data = env.make(), env.rng(9)
        seq = []
        for s in range(12):
            truth = 10 ** (data.uniform(-5, 25, (info.n_ues, info.n_rb)) / 10)
            c.measure(s, SinrMeasurement(slot=s, sinr_rb_lin=truth))
            r = c.available(s)
            assert isinstance(r, CsiReport)
            for f in ("ri", "age_slots", "valid"):
                assert np.asarray(getattr(r, f)).shape == (info.n_ues,), f
            assert np.all(np.asarray(r.ri) >= 1)
            if r.cqi_wb is not None:
                assert np.all((r.cqi_wb >= 0) & (r.cqi_wb <= 15))
            if r.sinr_rb_lin is not None:
                assert np.shape(r.sinr_rb_lin) == (info.n_ues, info.n_rb) and np.all(np.asarray(r.sinr_rb_lin) >= 0)
            v = np.asarray(r.valid)
            assert np.all(np.asarray(r.age_slots)[v] >= 0)
            seq.append(np.array(r.sinr_rb_lin if r.sinr_rb_lin is not None else r.cqi_wb, dtype=float))
        assert np.asarray(r.valid).any(), "no valid report after 12 slots"
        outs.append(seq)
    assert all(_close(x, y) for x, y in zip(*outs, strict=True))
