"""Contract tests: invariants every component of a kind must satisfy.

A *contract* is a function ``check(env) -> None`` that raises ``AssertionError`` on
violation. ``env`` is a :class:`ContractEnv` that builds fresh, reset instances of the
component under test. Contracts are registered per kind with :func:`contract`;
``severity="required"`` failures fail :func:`assert_contracts`, ``"recommended"`` ones
are reported only.

Usage::

    from vektorran.testing import assert_contracts, run_contracts
    assert_contracts("scheduler", "proportional_fair")      # raises on failure
    for r in run_contracts("pathloss", MyPathloss): print(r)

Every parameter set in ``card.examples`` is tested in addition to the defaults.

PT-BR: Testes de contrato: invariantes que todo componente de um kind deve satisfazer.

Um *contrato* é uma função ``check(env) -> None`` que levanta ``AssertionError`` em caso de violação. ``env`` é
um :class:`ContractEnv` que constrói instâncias novas e reiniciadas do componente sob teste. Os contratos são
registrados por kind com :func:`contract`; falhas com ``severity="required"`` fazem :func:`assert_contracts`
falhar, as ``"recommended"`` são só reportadas.

Uso: ver o exemplo acima. Todo conjunto de parâmetros em ``card.examples`` é testado além dos defaults.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from vektorran.core import registry
from vektorran.core.component import Component
from vektorran.core.interfaces import (
    Allocation,
    CsiReport,
    FadingOutput,
    HarqEvents,
    HoEvents,
    LaDecision,
    Layout,
    QosArrays,
    RbEstimate,
    RetxList,
    SinrMeasurement,
    required_methods,
)
from vektorran.testing.fixtures import (
    fake_report,
    make_context,
    make_csi,
    make_info,
    make_layout,
    make_links,
    make_positions,
    make_retx,
)

if TYPE_CHECKING:  # pragma: no cover
    from vektorran.mac.base import MetricScheduler

Severity = Literal["required", "recommended"]


@dataclass
class ContractResult:
    kind: str
    name: str
    check: str
    passed: bool
    severity: Severity
    message: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        mark = "PASS" if self.passed else ("FAIL" if self.severity == "required" else "WARN")
        p = f" params={self.params}" if self.params else ""
        msg = f" - {self.message}" if self.message and not self.passed else ""
        return f"[{mark}] {self.kind}/{self.name}::{self.check}{p}{msg}"


class ContractEnv:
    """Builds fresh instances of the component under test (reset to ``info``).

    PT-BR: Constrói instâncias novas do componente sob teste (reiniciadas para ``info``).
    """

    def __init__(self, cls: type[Component], params: dict[str, Any] | None = None):
        self.cls = cls
        self.params = dict(params or {})
        self.info = make_info()

    def make(self, info: Any = None) -> Any:
        info = info or self.info
        inst = self.cls(self.params)
        inst.bind(make_layout(info, np.random.default_rng(12345)))
        inst.reset(info)
        return inst

    @staticmethod
    def rng(seed: int = 0) -> np.random.Generator:
        return np.random.default_rng(seed)


Check = Callable[[ContractEnv], None]
_CONTRACTS: dict[str, list[tuple[str, Severity, Check]]] = {}


def contract(kind: str, severity: Severity = "required") -> Callable[[Check], Check]:
    """Register a contract check for ``kind`` (``"*"`` = every kind).

    PT-BR: Registra uma verificação de contrato para ``kind`` (``"*"`` = todo kind).
    """

    def deco(fn: Check) -> Check:
        _CONTRACTS.setdefault(kind, []).append((fn.__name__, severity, fn))
        return fn

    return deco


def contracts_for(kind: str) -> list[tuple[str, Severity, Check]]:
    return list(_CONTRACTS.get("*", [])) + list(_CONTRACTS.get(kind, []))


def run_contracts(
    kind: str, component: str | type[Component], params: dict[str, Any] | None = None
) -> list[ContractResult]:
    """Run all contracts of ``kind`` on a registered name or a class.

    PT-BR: Roda todos os contratos de ``kind`` sobre um nome registrado ou uma classe.
    """
    cls = registry.get(kind, component) if isinstance(component, str) else component
    name = getattr(cls, "name", "") or cls.__name__
    card = getattr(cls, "card", None)
    if params is not None:
        param_sets = [params]
    else:
        param_sets = [{}, *(dict(e) for e in (card.examples if card else []))]
    results: list[ContractResult] = []
    for ps in param_sets:
        env = ContractEnv(cls, ps)
        for check_name, sev, fn in contracts_for(kind):
            try:
                fn(env)
                results.append(ContractResult(kind, name, check_name, True, sev, params=ps))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, AssertionError):
                    msg += "\n" + traceback.format_exc(limit=3)
                results.append(ContractResult(kind, name, check_name, False, sev, msg, ps))
    return results


def assert_contracts(
    kind: str, component: str | type[Component], params: dict[str, Any] | None = None
) -> list[ContractResult]:
    """Run contracts and raise ``AssertionError`` listing every *required* failure.

    PT-BR: Roda os contratos e levanta ``AssertionError`` listando toda falha *obrigatória*.
    """
    res = run_contracts(kind, component, params)
    failed = [r for r in res if not r.passed and r.severity == "required"]
    if failed:
        raise AssertionError("contract violations:\n" + "\n".join(str(r) for r in failed))
    return res


def _close(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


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
    unitária
    para as camadas pedidas, zero além delas.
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


def scheduler_fixture(name: str, params: dict[str, Any] | None = None) -> MetricScheduler:
    """Catalog scheduler used as a test fixture (a :class:`~vektorran.mac.base.MetricScheduler`).

    PT-BR: Escalonador do catálogo usado como fixture de teste (um :class:`~vektorran.mac.base.MetricScheduler`).
    """
    return cast("MetricScheduler", registry.create("scheduler", name, params))


# ============================================================================ link abstraction / abstração de enlace
def _alloc_from_ctx(env: ContractEnv, seed: int = 0) -> tuple[Any, Allocation, np.ndarray]:
    ctx = make_context(env.info, seed=seed, p_empty=0.0)
    sched = scheduler_fixture("round_robin", {"buffer_aware": False})
    sched.reset(env.info)
    alloc = sched.allocate(ctx)
    return ctx, alloc, alloc.ue_rb_mask(ctx.serving_cell)


@contract("link_abstraction")
def effective_sinr_bounds(env: ContractEnv) -> None:
    link = env.make()
    rng = env.rng(1)
    n_u, n_b = env.info.n_ues, env.info.n_rb
    sinr = 10 ** (rng.uniform(-10, 30, (n_u, n_b, 1)) / 10)
    mask = rng.random((n_u, n_b, 1)) < 0.5
    mask[0] = False
    eff = np.asarray(link.effective_sinr(sinr, mask, np.full(n_u, 5)))
    assert eff.shape == (n_u,)
    assert np.isnan(eff[0]), "UE without RBs must get nan"
    has = mask.reshape(n_u, -1).any(axis=1)
    lo = 10 * np.log10(np.where(mask, sinr, np.inf).reshape(n_u, -1).min(axis=1)[has])
    hi = 10 * np.log10(np.where(mask, sinr, 0).reshape(n_u, -1).max(axis=1)[has])
    assert np.all(eff[has] >= lo - 1e-9) and np.all(eff[has] <= hi + 1e-9)


@contract("link_abstraction")
def bler_range_monotonic_and_decode(env: ContractEnv) -> None:
    link = env.make()
    _, alloc, mask = _alloc_from_ctx(env)
    k = np.flatnonzero(alloc.layers > 0)
    n_re = mask[k].sum(axis=1) * env.info.n_re_per_rb
    assert alloc.tbs_bits is not None and alloc.modcod is not None
    prev = None
    for s_db in np.linspace(-10, 40, 11):
        b = np.asarray(
            link.bler(np.full(k.size, s_db), alloc.modcod[k], n_re, tbs_bits=alloc.tbs_bits[k], layers=alloc.layers[k])
        )
        assert b.shape == (k.size,) and np.all((b >= 0) & (b <= 1))
        if prev is not None:
            assert np.all(b <= prev + 1e-12), "BLER must not increase with SINR"
        prev = b
    p = np.linspace(0, 1, 50)
    a1, a2 = link.decode(p, env.rng(3)), link.decode(p, env.rng(3))
    assert np.asarray(a1).dtype == bool and _close(a1, a2)
    assert np.all(np.asarray(link.decode(np.zeros(20), env.rng(4))))
    assert not np.any(np.asarray(link.decode(np.ones(20), env.rng(4))))


# ============================================================================ link adaptation / adaptação de enlace
@contract("link_adaptation")
def la_outputs(env: ContractEnv) -> None:
    la = env.make()
    info = env.info
    n_u, n_b = info.n_ues, info.n_rb
    rng = env.rng(0)
    mask = rng.random((n_u, n_b)) < 0.5
    mask[0] = False
    layers = mask.any(axis=1).astype(np.int8)
    prev = None
    for s_db in np.linspace(-10, 40, 11):
        csi = make_csi(info, np.full((n_u, n_b), 10 ** (s_db / 10)))
        est = la.rb_estimates(csi, np.ones(n_u, dtype=np.int8))
        assert isinstance(est, RbEstimate)
        for f in est:
            assert np.shape(f) == (n_u, n_b)
        assert np.all(np.asarray(est.bits) >= 0)
        dec = la.decide(csi, mask, layers)
        assert isinstance(dec, LaDecision)
        mcs, tbs = np.asarray(dec.mcs), np.asarray(dec.tbs_bits)
        assert mcs.shape == (n_u,) and tbs.shape == (n_u,) and np.asarray(dec.modcod).shape == (n_u,)
        assert np.issubdtype(mcs.dtype, np.integer) and np.issubdtype(tbs.dtype, np.integer)
        assert np.all(tbs >= 0) and tbs[0] == 0 and mcs[0] == -1, "UE without RBs: mcs=-1, tbs=0"
        if prev is not None:
            assert np.all(tbs >= prev), "TBS must not decrease with SINR"
        prev = tbs
        assert np.asarray(la.sinr_estimate_db(csi, mask)).shape == (n_u,)
    assert np.asarray(la.offset_db).shape == (n_u,)
    la.update(np.arange(3), np.array([True, False, True]), np.ones(3, dtype=bool))


# ============================================================================ harq
@contract("harq")
def harq_process_flow(env: ContractEnv) -> None:
    info = env.info
    h = env.make()
    lost = delivered = registered = 0.0
    for s in range(30):
        free = np.asarray(h.free_process(s))
        assert free.shape == (info.n_ues,) and free.dtype == bool
        retx = h.pending_retx(s)
        assert isinstance(retx, RetxList) and retx.rbs.shape[1] == info.n_rb
        ue = np.flatnonzero(free)[:4]
        rk = retx.ue[: max(0, 4 - ue.size)]
        all_ue = np.concatenate([ue, rk]).astype(np.int64)
        if np.unique(all_ue).size != all_ue.size:
            all_ue, rk = ue, rk[:0]
        is_new = np.r_[np.ones(ue.size, bool), np.zeros(rk.size, bool)]
        k = all_ue.size
        rbs = np.zeros((k, info.n_rb), dtype=bool)
        rbs[:, :2] = True
        tb = np.r_[np.arange(ue.size) + 100 * s, retx.tb_id[: rk.size]]
        tbs = np.r_[np.full(ue.size, 800), retx.tbs_bits[: rk.size]]
        proc = np.r_[np.full(ue.size, -1), retx.proc[: rk.size]]
        procs = np.asarray(
            h.register_tx(s, all_ue, proc, tb, tbs, tbs.astype(float), np.zeros(k), rbs, np.ones(k), is_new)
        )
        assert procs.shape == (k,)
        registered += float(tbs[is_new].sum())
        e = np.asarray(h.combine(all_ue, procs, np.zeros(k)))
        assert e.shape == (k,) and np.all(e >= -1e-9), "combining must not reduce SINR"
        ev = h.feedback(s, all_ue, procs, np.arange(k) % 2 == 0)
        assert isinstance(ev, HarqEvents)
        assert np.all(np.asarray(ev.acked_bits) >= 0)
        delivered += float(np.sum(ev.acked_bits))
        lost += float(np.sum(ev.failed_bits)) + float(np.sum(ev.requeue_bits))
    assert delivered + lost <= registered + 1e-6, "HARQ delivered/lost more bits than registered"


# ============================================================================ scheduler / escalonador
def _sched_run(env: ContractEnv, seed: int, n_slots: int = 4, **ctx_kw: Any) -> list[Allocation]:
    s = env.make()
    out = []
    for slot in range(n_slots):
        ctx = make_context(env.info, seed=seed + slot, slot=slot, **ctx_kw)
        a = s.allocate(ctx)
        s.observe(fake_report(ctx, a))
        out.append(a)
    return out


@contract("scheduler")
def scheduler_shapes(env: ContractEnv) -> None:
    info = env.info
    for a in _sched_run(env, 0):
        assert isinstance(a, Allocation)
        assert a.rb_owner.shape == (info.n_cells, info.n_rb)
        assert np.issubdtype(a.rb_owner.dtype, np.integer)
        for f in ("mcs", "layers", "tbs_bits", "is_retx", "modcod", "harq_proc", "tb_id"):
            assert np.shape(getattr(a, f)) == (info.n_ues,), f"{f} must be [U]"
        assert a.rb_owner.min() >= -1 and a.rb_owner.max() < info.n_ues


@contract("scheduler")
def scheduler_owner_served_by_cell(env: ContractEnv) -> None:
    for slot in range(4):
        ctx = make_context(env.info, seed=slot, slot=slot)
        a = env.make().allocate(ctx)
        c, b = np.nonzero(a.rb_owner >= 0)
        assert np.all(ctx.serving_cell[a.rb_owner[c, b]] == c), "RB given to a UE of another cell"


@contract("scheduler")
def scheduler_only_eligible_ues(env: ContractEnv) -> None:
    for slot in range(4):
        rng = env.rng(slot)
        busy = rng.random(env.info.n_ues) < 0.3
        ctx = make_context(env.info, seed=10 + slot, slot=slot, p_empty=0.5, harq_free=~busy)
        ctx.eligible_base[rng.random(env.info.n_ues) < 0.2] = False
        a = env.make().allocate(ctx)
        owners = np.unique(a.rb_owner[a.rb_owner >= 0])
        assert np.all(ctx.eligible()[owners]), "UE without data / free HARQ process / base eligibility got RBs"
        sched = a.n_rb() > 0
        assert np.all(a.tbs_bits[~sched] == 0) and np.all(a.layers[~sched] == 0)
        assert np.all(a.layers[sched] > 0) and np.all(a.tbs_bits[sched] > 0)


@contract("scheduler")
def scheduler_idle_without_data(env: ContractEnv) -> None:
    ctx = make_context(env.info, seed=3, buffer_bits=np.zeros(env.info.n_ues))
    a = env.make().allocate(ctx)
    assert np.all(a.rb_owner == -1)


@contract("scheduler")
def scheduler_retx_served_first(env: ContractEnv) -> None:
    info = env.info
    base = make_context(info, seed=7, p_empty=0.0)
    retx = make_retx(base, [0, 1], n_rb=2)
    ctx = make_context(info, seed=7, p_empty=0.0, retx=retx, harq_free=np.ones(info.n_ues, bool))
    a = env.make().allocate(ctx)
    for k, u in enumerate(retx.ue):
        assert a.is_retx[u] and a.n_rb()[u] == retx.n_rb[k], "pending retransmission not placed"
        assert a.tbs_bits[u] == retx.tbs_bits[k] and a.tb_id[u] == retx.tb_id[k]


@contract("scheduler", "recommended")
def scheduler_buffer_aware(env: ContractEnv) -> None:
    info = env.info
    buf = np.full(info.n_ues, 50.0)  # tiny buffers: one RB is plenty / PT: buffers minúsculos: um RB basta
    ctx = make_context(info, seed=4, buffer_bits=buf, sinr_db_range=(10.0, 20.0))
    sched = env.make()
    if getattr(getattr(sched, "params", None), "buffer_aware", True) is False:
        return  # explicitly configured as buffer-unaware
        # PT: configurado explicitamente como sem consciência de buffer
    a = sched.allocate(ctx)
    n = a.n_rb()
    assert np.all(n <= 1), f"buffer of 50 bits got {n.max()} RBs"


@contract("scheduler")
def scheduler_deterministic(env: ContractEnv) -> None:
    a, b = _sched_run(env, 21, 6), _sched_run(env, 21, 6)
    for x, y in zip(a, b, strict=True):
        assert _close(x.rb_owner, y.rb_owner) and _close(x.tbs_bits, y.tbs_bits)


@contract("scheduler", "recommended")
def scheduler_work_conserving(env: ContractEnv) -> None:
    ctx = make_context(env.info, seed=5, p_empty=0.0)
    a = env.make().allocate(ctx)
    assert np.all((a.rb_owner >= 0).any(axis=1)), "a cell with backlogged UEs stayed idle"


# ============================================================================ traffic / tráfego
@contract("traffic")
def traffic_queue_invariants(env: ContractEnv) -> None:
    t, rng, info = env.make(), env.rng(0), env.info
    T = info.slot_duration_s
    req_rng = env.rng(1)
    tb = 0
    for s in range(200):
        t.arrive(s, s * T, T, rng)
        buf = np.asarray(t.buffer_bits(), dtype=float).copy()
        assert buf.shape == (info.n_ues,) and np.all(buf >= 0)
        hol = np.asarray(t.hol_delay_s(s * T))
        assert hol.shape == (info.n_ues,) and np.all(hol >= 0)
        assert np.asarray(t.deadline_remaining_s(s * T)).shape == (info.n_ues,)
        assert isinstance(t.qos(), QosArrays)
        req = req_rng.uniform(0, 2e4, info.n_ues)
        ids = np.arange(tb, tb + info.n_ues)
        tb += info.n_ues
        out = np.asarray(t.pull(req, s, ids), dtype=float)
        assert np.all(out >= 0) and np.all(out <= req + 1e-9) and np.all(out <= buf + 1e-9)
        ue = np.flatnonzero(out > 0)
        ok = ue[ue % 3 != 0]
        ko = ue[ue % 3 == 0]
        t.delivered(ok, ids[ok], out[ok], s)
        t.requeue(ko, ids[ko], out[ko], s)
    st = t.stats()
    for k in ("arrived_bits", "delivered_bits", "dropped_bits", "in_flight_bits"):
        assert k in st and np.asarray(st[k]).shape == (info.n_ues,), k
    arr = np.asarray(st["arrived_bits"], dtype=float)
    fin = np.isfinite(arr)
    lhs = (
        np.asarray(st["delivered_bits"])
        + np.asarray(st["dropped_bits"])
        + np.asarray(t.buffer_bits())
        + np.asarray(st["in_flight_bits"])
    )[fin]
    assert np.allclose(arr[fin], lhs, rtol=1e-9, atol=1e-6), "bits not conserved"
    assert np.allclose(np.asarray(st["in_flight_bits"]), 0.0, atol=1e-6), "nothing should remain in flight"


# ======================================================================= association / handover / associação / handover
@contract("association")
def association_valid(env: ContractEnv) -> None:
    info = env.info
    rx = env.rng(0).uniform(-120, -60, (info.n_cells, info.n_ues))
    s = np.asarray(env.make().associate(rx, None, np.zeros(info.n_cells), env.rng(1)))
    assert s.shape == (info.n_ues,) and np.issubdtype(s.dtype, np.integer)
    assert np.all((s >= 0) & (s < info.n_cells))


@contract("association", "recommended")
def association_picks_dominant_cell(env: ContractEnv) -> None:
    info = env.info
    rx = np.full((info.n_cells, info.n_ues), -120.0)
    target = np.arange(info.n_ues) % info.n_cells
    rx[target, np.arange(info.n_ues)] = -60.0
    got = np.asarray(env.make().associate(rx, None, np.zeros(info.n_cells), env.rng(0)))
    assert np.array_equal(got, target)


@contract("handover")
def handover_state(env: ContractEnv) -> None:
    info = env.info
    rng = env.rng(0)
    rsrp = rng.uniform(-120, -60, (info.n_cells, info.n_ues))
    h = env.make()
    h.start(np.argmax(rsrp, axis=0).astype(np.int32), rsrp)
    for s in range(50):
        rsrp = rsrp + rng.normal(0, 1, rsrp.shape)
        ev = h.step(s, rsrp, np.zeros(info.n_ues))
        assert isinstance(ev, HoEvents)
        serv = np.asarray(h.serving)
        assert serv.shape == (info.n_ues,) and np.all((serv >= 0) & (serv < info.n_cells))
        assert np.asarray(h.interrupted).shape == (info.n_ues,)


# ============================================================================ metric / métrica
@contract("metric")
def metric_summary(env: ContractEnv) -> None:
    m = env.make()
    sched = scheduler_fixture("round_robin")
    sched.reset(env.info)
    for slot in range(5):
        ctx = make_context(env.info, seed=slot, slot=slot)
        m.on_slot(fake_report(ctx, sched.allocate(ctx)))
    s = m.summary()
    assert isinstance(s, dict) and s, "summary must be a non-empty dict"
    for k, v in s.items():
        assert isinstance(k, str) and isinstance(v, float), f"{k}: {type(v)}"


# ============================================================================ uplink (v1.4)
@contract("ul_power_control")
def ul_power_capped_monotone(env: ContractEnv) -> None:
    """P ≤ P_CMAX, non-decreasing in M_RB and in PL; NaN without PUSCH; PH = P_CMAX − requested.

    PT-BR: P ≤ P_CMAX, não decrescente em M_RB e em PL; NaN sem PUSCH; PH = P_CMAX − pedido.
    """
    pc = env.make()
    n_u = env.info.n_ues
    pl = np.linspace(70.0, 160.0, n_u)
    p1 = np.asarray(pc.tx_power_dbm(pl, np.ones(n_u)))
    p_cmax = float(np.nanmax(np.asarray(pc.tx_power_dbm(np.full(n_u, 400.0), np.full(n_u, 1000)))))
    assert p1.shape == (n_u,) and np.all(np.isfinite(p1))
    assert np.all(np.diff(p1) >= -1e-9), "tx power must not decrease with the pathloss"
    for n in (2, 10, 50):
        pn = np.asarray(pc.tx_power_dbm(pl, np.full(n_u, n)))
        assert np.all(pn >= p1 - 1e-9) and np.all(pn <= p_cmax + 1e-9), "power not monotone in M_RB / above P_CMAX"
        ph = np.asarray(pc.headroom_db(pl, np.full(n_u, n)))
        req = np.asarray(pc.psd_dbm(pl)) + 10.0 * np.log10(n)
        assert np.allclose(ph, p_cmax - req), "type-1 PH must be P_CMAX minus the requested power"
    p0 = np.asarray(pc.tx_power_dbm(pl, np.zeros(n_u)))
    assert np.all(np.isnan(p0)), "no PUSCH (M_RB = 0) -> NaN power"
    pc.tpc(np.arange(n_u), np.full(n_u, -50.0))
    assert np.all(np.isfinite(np.asarray(pc.psd_dbm(pl)))), "TPC must keep the PSD finite"


@contract("duplex")
def duplex_flags_consistent(env: ContractEnv) -> None:
    """Slot types D/U/S/F with matching activity flags; the pattern is periodic and deterministic.

    PT-BR: Tipos de slot D/U/S/F com flags de atividade coerentes; o padrão é periódico e determinístico.
    """
    d = env.make()
    d2 = env.make()
    for slot in range(64):
        t = d.slot_type(slot)
        assert t in ("D", "U", "S", "F"), f"unknown slot type {t!r}"
        dl, ul = bool(d.dl_active(slot)), bool(d.ul_active(slot))
        assert (t, dl, ul) == (d2.slot_type(slot), bool(d2.dl_active(slot)), bool(d2.ul_active(slot)))
        if t == "D":
            assert dl and not ul
        elif t == "U":
            assert ul and not dl
        elif t == "F":
            assert dl and ul
        else:
            assert not (dl and ul), "a special slot belongs to at most one link"


@contract("bsr")
def bsr_known_buffer(env: ContractEnv) -> None:
    """Known buffer [U] ≥ 0, eventually non-zero for UEs with data, decremented by grants.

    PT-BR: Buffer conhecido [U] ≥ 0, em algum momento não nulo para UEs com dados, decrementado pelos grants.
    """
    b = env.make()
    n_u = env.info.n_ues
    rng = env.rng(1)
    buf = rng.integers(0, 50_000, n_u).astype(float)
    buf[0] = 0.0
    seen = np.zeros(n_u, dtype=bool)
    for slot in range(400):
        b.update(slot, buf)
        k = np.array(b.known_bits(slot), dtype=float)
        assert k.shape == (n_u,) and np.all(k >= 0), "known buffer must be [U] and non-negative"
        seen |= k > 0
    assert seen[buf > 0].all(), "UEs with data must become known within 400 slots"
    before = np.array(b.known_bits(400), dtype=float)
    ue = np.flatnonzero(np.isfinite(before) & (before > 8))[:3]
    if ue.size:
        b.granted(ue, np.full(ue.size, 8.0))
        after = np.array(b.known_bits(400), dtype=float)
        assert np.all(after[ue] <= before[ue] - 8.0 + 1e-9), "a grant must decrement the known buffer"


# ============================================================================ RL (v1.3)
def _rl_ctx(env: ContractEnv) -> Any:
    return make_context(env.info, seed=3)


@contract("observation")
def observation_in_space(env: ContractEnv) -> None:
    o = env.make()
    space = o.space(env.info)
    for s in range(3):
        x = o.observe(make_context(env.info, seed=s, slot=s), None)
        assert space.contains(x), "observation outside its space"


@contract("action")
def action_materializes(env: ContractEnv) -> None:
    from vektorran.rl.materialize import Decision, Materializer

    a = env.make()
    ctx = _rl_ctx(env)
    space = a.space(env.info)
    assert space.contains(a.neutral()), "neutral action outside space"
    m = a.mask(ctx)
    if m is not None:
        assert np.asarray(m).dtype == bool
    mat = Materializer()
    mat.reset(env.info)
    space.seed(0)
    for act in (a.neutral(), space.sample(), space.sample()):
        d = a.to_scheduler(act, ctx)
        assert isinstance(d, Decision)
        alloc = mat.allocate_decisions(ctx, [d])
        assert isinstance(alloc, Allocation)
        owner = alloc.rb_owner
        ok = owner < 0
        ok |= np.asarray(ctx.serving_cell)[np.maximum(owner, 0)] == np.arange(env.info.n_cells)[:, None]
        assert ok.all(), "RB given to a UE of another cell"


@contract("reward")
def reward_is_finite(env: ContractEnv) -> None:
    r = env.make()
    sched = scheduler_fixture("proportional_fair")
    sched.reset(env.info)
    prev = None
    for slot in range(3):
        ctx = make_context(env.info, seed=slot, slot=slot)
        rep = fake_report(ctx, sched.allocate(ctx))
        v = r.reward(rep, prev, ctx)
        assert isinstance(v, float) and np.isfinite(v), f"reward {v!r} is not a finite float"
        prev = rep


# ============================================================================ csi_predictor / preditor de CSI
def _ar1_reports(n_ues: int, n: int, n_f: int, seed: int, period: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic report sequences [n,U,F] (AR(1) around a per-UE level, dB-like) and slots [n].

    PT-BR: Sequências sintéticas de reports [n,U,F] (AR(1) em torno de um nível por UE, tipo dB) e slots [n].
    """
    rng = np.random.default_rng(seed)
    level = rng.uniform(0, 20, (n_ues, n_f))
    z = np.zeros((n_ues, n_f))
    out = np.empty((n, n_ues, n_f))
    for k in range(n):
        z = 0.8 * z + rng.normal(0, 1.5, z.shape)
        out[k] = level + z
    return out, np.arange(n) * period


@contract("csi_predictor")
def csi_predictor_shapes_deterministic(env: ContractEnv) -> None:
    info = env.info
    xs, ts = _ar1_reports(info.n_ues, 30, 3, seed=4)
    ue = np.arange(info.n_ues)
    outs = []
    for _ in range(2):
        p = env.make()
        seq = []
        for k in range(xs.shape[0]):
            half = ue[(ue + k) % 2 == 0] if k < 3 else ue  # partial deliveries / PT: entregas parciais
            p.update(half, np.full(half.size, ts[k]), xs[k][half])
            y = np.asarray(p.predict(ue, np.full(ue.size, ts[k] + 7)))
            assert y.shape == (info.n_ues, 3), f"predict shape {y.shape}"
            seen = np.asarray(p.predict(half, ts[k] + 7))
            assert np.all(np.isfinite(seen)), "non-finite forecast"
            seq.append(y)
        outs.append(seq)
    assert all(_close(a, b) for a, b in zip(*outs, strict=True)), "not deterministic"


@contract("csi_predictor")
def csi_predictor_forget_and_scalar_target(env: ContractEnv) -> None:
    info = env.info
    xs, ts = _ar1_reports(info.n_ues, 12, 1, seed=5)
    p = env.make()
    ue = np.arange(info.n_ues)
    for k in range(xs.shape[0]):
        p.update(ue, np.full(ue.size, ts[k]), xs[k])
    a = np.asarray(p.predict(ue, int(ts[-1]) + 3))  # scalar target / PT: alvo escalar
    assert a.shape == (info.n_ues, 1)
    p.forget(ue[:2])
    p.update(ue[:2], np.full(2, ts[-1] + 5), np.full((2, 1), 7.0))
    b = np.asarray(p.predict(ue[:2], np.full(2, ts[-1] + 5)))
    assert b.shape == (2, 1) and np.all(np.isfinite(b))


@contract("csi_predictor", "recommended")
def csi_predictor_constant_and_fresh(env: ContractEnv) -> None:
    """A constant sequence is predicted as that constant; at horizon 0 the forecast is close
    to the last report.

    PT-BR: Uma sequência constante é prevista como essa constante; no horizonte 0 a previsão fica próxima do último
    report.
    """
    info = env.info
    p = env.make()
    ue = np.arange(info.n_ues)
    for k in range(20):
        p.update(ue, np.full(ue.size, 5 * k), np.full((ue.size, 2), 9.0))
    y = np.asarray(p.predict(ue, np.full(ue.size, 5 * 19 + 6)))
    assert np.allclose(y, 9.0, atol=0.5), f"constant 9 predicted as {y.ravel()[:4]}"
    xs, ts = _ar1_reports(info.n_ues, 20, 2, seed=6)
    q = env.make()
    for k in range(xs.shape[0]):
        q.update(ue, np.full(ue.size, ts[k]), xs[k])
    y0 = np.asarray(q.predict(ue, np.full(ue.size, ts[-1])))
    assert np.sqrt(np.mean((y0 - xs[-1]) ** 2)) < 1.5, "horizon-0 forecast far from the last report"
