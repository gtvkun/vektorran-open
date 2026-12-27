"""Property-based tests (``hypothesis``): invariants that must hold for *any* valid input.

Covered: TBS monotonicity (TS 38.214 §5.1.3.2), BLER monotonic in SINR for every link abstraction,
the allocation contract of every built-in scheduler (``validate_allocation``, one owner per PRB,
distinct co-scheduled UEs, bits taken from a queue <= its buffer), TR 38.901 pathloss monotonic in
distance (LOS and NLOS, NLOS >= LOS), the HARQ transmission limit, determinism and common random
numbers (independent RNG streams), and the config round trip YAML -> model -> YAML.

Every test draws few, small examples (a 3-cell deployment, a handful of slots), so the whole
module runs in well under a minute; ``derandomize=True`` makes the examples the same on every run
and every machine (a regression net, not a fuzzer — run ``pytest --hypothesis-seed=<n>`` with
``derandomize`` off locally to explore further).

PT-BR: Testes baseados em propriedades (``hypothesis``): invariantes que valem para *qualquer*
entrada válida.

Cobertos: monotonicidade do TBS (TS 38.214 §5.1.3.2), BLER monotônica na SINR para toda abstração
de enlace, o contrato de alocação de todo escalonador embutido (``validate_allocation``, um dono por
PRB, UEs co-escalonados distintos, bits tirados de uma fila <= o seu buffer), perda de percurso da TR 38.901
monotônico na distância (LOS e NLOS, NLOS >= LOS), o limite de transmissões do HARQ, determinismo e
números aleatórios comuns (streams de RNG independentes) e o round trip de config YAML -> modelo ->
YAML.

Todo teste sorteia poucos exemplos pequenos (implantação de 3 células, poucos slots), então o módulo
inteiro é executado em bem menos de um minuto; ``derandomize=True`` torna os exemplos iguais em toda execução
e toda máquina (uma rede contra regressões, não um fuzzer — execute ``pytest --hypothesis-seed=<n>``
com ``derandomize`` desligado localmente para explorar mais).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
import yaml

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from vektorran.core import registry  # noqa: E402
from vektorran.core.config import list_scenarios, load_scenario  # noqa: E402
from vektorran.core.engine import Simulator, validate_allocation  # noqa: E402
from vektorran.core.rng import PURPOSES, RngStreams  # noqa: E402
from vektorran.phy.tables import MODCODS, mcs_params, tbs  # noqa: E402

# Few, reproducible examples: the simulator examples cost ~0.1 s each.
# PT: Poucos exemplos, reprodutíveis: os exemplos com o simulador custam ~0,1 s cada.
FAST = settings(
    max_examples=4,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
PURE = settings(max_examples=60, deadline=None, derandomize=True, database=None)

# Small but complete scenario: 1 site x 3 sectors, 4 UEs per sector, 10 MHz @ 15 kHz (52 PRB), the
# real PHY chain (MIESM, OLLA, NR HARQ), finite-buffer FTP traffic so that buffers matter.
# PT: Cenário pequeno mas completo: 1 site x 3 setores, 4 UEs por setor, 10 MHz @ 15 kHz (52 PRB), a
# cadeia de PHY real (MIESM, OLLA, HARQ NR), tráfego FTP de buffer finito para que os buffers importem.
SMALL: dict[str, Any] = {
    "extends": "minimal",
    "simulation": {"n_slots": 10, "seed": 1},
    "deployment": {"params": {"n_rings": 0, "ue_per_cell": 4}},
    "phy": {"csi": "ideal", "link_abstraction": "miesm", "link_adaptation": "olla", "harq": "nr"},
    "traffic": {"name": "ftp3", "params": {"file_size_bytes": 20000, "lambda_per_s": 20.0}},
    "results": {"record": False},
}
MIMO: dict[str, Any] = {
    "carrier.n_tx": 4,
    "carrier.n_rx": 2,
    "phy.max_layers": 2,
    "phy.csi": {"name": "mimo", "params": {"period_slots": 2, "delay_slots": 1}},
}
TRAFFIC: dict[str, Any] = {
    "full_buffer": "full_buffer",
    "ftp3_light": {"name": "ftp3", "params": {"file_size_bytes": 5000, "lambda_per_s": 10.0}},
    "ftp3_heavy": {"name": "ftp3", "params": {"file_size_bytes": 50000, "lambda_per_s": 100.0}},
}
# ``optim_milp_slot`` solves a MILP per cell and slot (seconds per run): tested once, below.
# PT: ``optim_milp_slot`` resolve um MILP por célula e slot (segundos por execução): testado uma vez, abaixo.
# ``onnx`` needs a trained policy file, so it is exercised by the RL tests instead; schedulers whose
# optional extra is not installed are left out.
# PT: ``onnx`` precisa de um arquivo de política treinada e é exercitado pelos testes de RL; escalonadores
# cuja extra opcional não está instalada ficam de fora.
_NEEDS_MODEL = ("onnx",)
_SCHED_CARDS = [c for c in registry.catalog("scheduler") if c.available and c.name not in _NEEDS_MODEL]
SLOW_SCHEDULERS = tuple(c.name for c in _SCHED_CARDS if c.name == "optim_milp_slot")
SCHEDULERS = tuple(c.name for c in _SCHED_CARDS if c.name != "optim_milp_slot")


# ============================================================================ TBS (TS 38.214 §5.1.3.2)
_MCS_TABLES = {1: 29, 2: 28, 3: 29}  # table -> number of non-reserved MCS / PT: tabela -> nº de MCS não reservados


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    table=st.sampled_from(sorted(_MCS_TABLES)),
    n_symb_sh=st.integers(2, 14),
    n_dmrs=st.sampled_from([6, 12, 18, 24]),
    n_oh=st.sampled_from([0, 6, 12, 18]),
)
def test_tbs_monotonic_in_prb_layers_and_spectral_efficiency(table, n_symb_sh, n_dmrs, n_oh):
    """TBS is non-decreasing in the PRB count, in the number of layers and in the spectral efficiency
    Qm·R of the MCS (over the whole grid: every MCS x 1..275 PRB x 1..8 layers).

    PT-BR: O TBS é não decrescente no número de PRBs, no número de camadas e na eficiência espectral
    Qm·R do MCS (na grade toda: todo MCS x 1..275 PRB x 1..8 camadas).
    """
    n_mcs = _MCS_TABLES[table]
    mcs = np.arange(n_mcs)
    t = tbs(np.arange(1, 276)[None, :, None], mcs[:, None, None], np.arange(1, 9)[None, None, :], table,
            n_symb_sh, n_dmrs, n_oh)  # fmt: skip
    assert (t >= 0).all()
    assert (np.diff(t, axis=1) >= 0).all(), "TBS decreases with more PRBs"
    assert (np.diff(t, axis=2) >= 0).all(), "TBS decreases with more layers"
    qm, r = mcs_params(mcs, table)
    order = np.argsort(qm * r, kind="stable")
    assert (np.diff(t[order], axis=0) >= 0).all(), "TBS decreases with a higher spectral efficiency"
    # reserved MCS (retransmission only) carry no new TBS / PT: MCS reservados (só retx) não levam TBS novo
    assert (tbs(10, np.arange(n_mcs, 32), 1, table) == 0).all()


def test_tbs_monotonic_in_mcs_index_except_spec_inversion():
    """TBS grows with the MCS *index* too, except where the spec table itself inverts Qm·R: Table
    5.1.3.1-1 MCS 16 (16QAM, R 658/1024, SE 2.5703) -> MCS 17 (64QAM, R 438/1024, SE 2.5664).

    PT-BR: O TBS cresce com o *índice* de MCS também, exceto onde a própria tabela da especificação inverte
    Qm·R: Tabela 5.1.3.1-1 MCS 16 (16QAM, R 658/1024, SE 2,5703) -> MCS 17 (64QAM, R 438/1024, SE 2,5664).
    """
    for table, n_mcs in _MCS_TABLES.items():
        qm, r = mcs_params(np.arange(n_mcs), table)
        se = qm * r
        inversions = set(np.flatnonzero(np.diff(se) < 0).tolist())
        assert inversions == ({16} if table == 1 else set()), f"table {table}: SE inversions at {inversions}"
        t = tbs(np.arange(1, 276)[None, :], np.arange(n_mcs)[:, None], 1, table)
        dec = set(np.flatnonzero((np.diff(t, axis=0) < 0).any(axis=1)).tolist())
        assert dec <= inversions, f"table {table}: TBS decreases at MCS {sorted(dec - inversions)}"


# ============================================================================ BLER vs SINR / BLER vs SINR
_ABSTRACTIONS: list[tuple[str, dict[str, Any]]] = [
    ("miesm", {}),
    ("miesm", {"bler_mode": "analytic"}),
    ("miesm", {"bler_mode": "threshold"}),
    ("miesm", {"size_interp": True}),
    ("miesm", {"bler_interp": "log"}),
    ("eesm", {}),
    ("shannon", {}),
]
_ABS_CACHE: dict[int, Any] = {}


def _abstraction(i: int) -> Any:
    if i not in _ABS_CACHE:
        name, params = _ABSTRACTIONS[i]
        _ABS_CACHE[i] = registry.create("link_abstraction", name, params)
    return _ABS_CACHE[i]


@PURE
@given(
    which=st.integers(0, len(_ABSTRACTIONS) - 1),
    modcod=st.integers(0, MODCODS.shape[0] - 1),
    n_prb=st.integers(1, 273),
    nre_prb=st.integers(72, 156),
    layers=st.integers(1, 4),
    with_tbs=st.booleans(),
)
def test_bler_non_increasing_in_sinr(which, modcod, n_prb, nre_prb, layers, with_tbs):
    """For a fixed block (modcod, size, layers, TBS) the BLER never increases with the SINR, stays in
    [0, 1] and reaches 0 at high SINR. Blocks are at least one PRB (>= 72 RE per PRB).

    PT-BR: Para um bloco fixo (modcod, tamanho, camadas, TBS) a BLER nunca aumenta com a SINR, fica em
    [0, 1] e chega a 0 em SINR alta. Os blocos têm ao menos um PRB (>= 72 RE por PRB).
    """
    la = _abstraction(which)
    x = np.linspace(-20.0, 45.0, 1301)
    n = x.size
    n_re = n_prb * nre_prb
    tb = None
    if with_tbs:
        q, r = MODCODS[modcod, 0], MODCODS[modcod, 1] / 1024.0
        tb = np.full(n, int(max(24, 0.9 * n_re * layers * q * r)), dtype=np.int64)
    b = la.bler(x, np.full(n, modcod), np.full(n, n_re), tbs_bits=tb, layers=np.full(n, layers))
    assert np.all((b >= 0) & (b <= 1))
    assert np.all(np.diff(b) <= 1e-9), f"BLER increases with SINR at {x[1:][np.diff(b) > 1e-9][:3]} dB"
    assert b[-1] <= 1e-3


@pytest.mark.xfail(
    strict=False,
    reason="known (WP9): analytic normal approximation rises towards 1 with SINR for blocks smaller than "
    "one PRB whose TBS cannot fit (k > n_s*Qm); see the WP9 report",
)
def test_bler_analytic_sub_prb_block_monotonic():
    """Edge case found by the property test: ``miesm`` with ``bler_mode='analytic'`` on a 12-RE block.

    PT-BR: Caso de borda achado pelo teste de propriedade: ``miesm`` com ``bler_mode='analytic'`` num
    bloco de 12 RE.
    """
    la = registry.create("link_abstraction", "miesm", {"bler_mode": "analytic", "zero_below": 0.0})
    x = np.linspace(15.0, 30.0, 3001)
    b = la.bler(x, np.full(x.size, 35), np.full(x.size, 12))
    assert np.all(np.diff(b) <= 0.0)


# ============================================================================ schedulers / escalonadores
def _check_rbs(alloc: Any, info: Any) -> None:
    """One owner per (cell, PRB) and, with MU-MIMO, distinct UEs per (cell, PRB) led by the owner.

    PT-BR: Um dono por (célula, PRB) e, com MU-MIMO, UEs distintos por (célula, PRB) liderados pelo dono.
    """
    ro = np.asarray(alloc.rb_owner)
    assert ro.shape == (info.n_cells, info.n_rb)
    if alloc.rb_users is None:
        return
    ru = np.asarray(alloc.rb_users)
    assert np.array_equal(ru[..., 0], ro), "rb_users[..., 0] != rb_owner"
    s = np.sort(ru, axis=2)
    assert not np.any((s[..., 1:] == s[..., :-1]) & (s[..., 1:] >= 0)), "a UE is listed twice on one PRB"


def _run_contract(sim: Simulator, n_slots: int) -> None:
    """Drive ``n_slots`` slots by hand and check the scheduler's allocation contract in each one.

    PT-BR: Conduz ``n_slots`` slots à mão e verifica o contrato de alocação do escalonador em cada um.
    """
    pulled = np.zeros(sim.info.n_ues)
    served = np.zeros(sim.info.n_ues)
    orig_pull = sim.traffic.pull

    def pull(bits: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        buf = np.asarray(sim.traffic.buffer_bits(), dtype=float).copy()
        got = np.asarray(orig_pull(bits, slot, tb_id), dtype=float)
        assert np.all(got <= np.asarray(bits, dtype=float) + 1e-6), "queue gave more bits than the TB asked"
        assert np.all(got <= buf + 1e-6), "queue gave more bits than it buffered"
        pulled[:] += got
        return got

    sim.traffic.pull = pull  # type: ignore[method-assign]
    for _ in range(n_slots):
        ctx = sim.begin_slot()
        alloc = sim.scheduler.allocate(ctx)  # type: ignore[attr-defined]
        checked, _ = validate_allocation(alloc, sim.info, ctx.serving_cell, sim.la, ctx.csi, ctx.retx, "strict")
        _check_rbs(checked, sim.info)
        rep = sim.end_slot(alloc)
        assert np.all(rep.cell["rb_used"] <= sim.info.n_rb)
        assert np.all(rep.ue["served_bits"] >= 0)
        served += rep.ue["served_bits"]
        # data is delivered at most once: cumulative served <= cumulative taken from the queues
        # PT: dado é entregue no máximo uma vez: servido acumulado <= tirado das filas acumulado
        assert np.all(served <= pulled + 1e-6), "served more bits than ever left the queues"


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@FAST
@given(
    seed=st.integers(0, 2**16),
    traffic=st.sampled_from(sorted(TRAFFIC)),
    harq=st.sampled_from(["none", "nr"]),
    mimo=st.booleans(),
)
def test_scheduler_allocation_contract(scheduler, seed, traffic, harq, mimo):
    """Every built-in scheduler, on any seed / load / HARQ / SU-MU-MIMO mix, produces allocations that
    pass ``validate_allocation`` in strict mode, give each PRB of a cell to at most one owner (MU-MIMO:
    distinct co-scheduled UEs) and never take from a queue more than it buffers.

    PT-BR: Todo escalonador embutido, em qualquer semente / carga / HARQ / SU-MU-MIMO, produz alocações que
    passam em ``validate_allocation`` no modo estrito, dão cada PRB de uma célula a no máximo um dono
    (MU-MIMO: UEs co-escalonados distintos) e nunca tiram de uma fila mais do que ela tem.
    """
    ov: dict[str, Any] = {"mac.scheduler": scheduler, "traffic": TRAFFIC[traffic], "phy.harq": harq}
    if mimo:
        ov.update(MIMO)
    _run_contract(Simulator(SMALL, seed=seed, overrides=ov), 6)


@pytest.mark.parametrize("scheduler", SLOW_SCHEDULERS)
def test_slow_scheduler_allocation_contract(scheduler):
    """Same contract for the schedulers too slow for many examples (one short run).

    PT-BR: O mesmo contrato para os escalonadores lentos demais para muitos exemplos (uma execução curta).
    """
    _run_contract(Simulator(SMALL, seed=7, overrides={"mac.scheduler": scheduler}), 2)


# ============================================================================ pathloss (TR 38.901 §7.4.1)
# scenario -> (h_BS, h_UT range, d2D range [m], fc range [GHz]) inside the validity range of Tab. 7.4.1-1
# PT: cenário -> (h_BS, faixa de h_UT, faixa de d2D [m], faixa de fc [GHz]) dentro da validade da Tab. 7.4.1-1
_PL_SCEN: dict[str, tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]] = {
    "uma": (25.0, (1.5, 22.5), (10.0, 5000.0), (0.5, 100.0)),
    "uma_optional": (25.0, (1.5, 22.5), (10.0, 5000.0), (0.5, 100.0)),
    "umi": (10.0, (1.5, 22.5), (10.0, 5000.0), (0.5, 100.0)),
    "umi_optional": (10.0, (1.5, 22.5), (10.0, 5000.0), (0.5, 100.0)),
    "rma": (35.0, (1.0, 10.0), (10.0, 10000.0), (0.5, 30.0)),
    "inh_office": (3.0, (1.0, 2.5), (1.0, 150.0), (0.5, 100.0)),
    "inh_office_optional": (3.0, (1.0, 2.5), (1.0, 150.0), (0.5, 100.0)),
}


@st.composite
def _pl_case(draw: Any) -> tuple[str, float, float, float, np.ndarray]:
    name = draw(st.sampled_from(sorted(_PL_SCEN)))
    h_bs, (h0, h1), (d0, d1), (f0, f1) = _PL_SCEN[name]
    h_ut = draw(st.floats(h0, h1))
    fc = draw(st.floats(f0, f1))
    d = np.sort(np.asarray(draw(st.lists(st.floats(d0, d1), min_size=2, max_size=40)), dtype=float))
    return name, h_bs, h_ut, fc, d


@PURE
@given(case=_pl_case())
def test_pathloss_monotonic_in_distance(case):
    """TR 38.901 pathloss (mean, no random h_E) is non-decreasing in distance, for LOS and NLOS, and
    NLOS >= LOS (PL_NLOS = max(PL_LOS, PL'_NLOS)).

    PT-BR: A perda de percurso da TR 38.901 (média, sem h_E aleatório) é não decrescente na distância, para LOS e
    NLOS, e NLOS >= LOS (PL_NLOS = max(PL_LOS, PL'_NLOS)).
    """
    name, h_bs, h_ut, fc, d = case
    pl = registry.create("pathloss", name, {})
    d2d = np.concatenate([d, np.linspace(d[0], d[-1], 200)])
    d2d = np.sort(d2d)[None, :]
    h = np.full(d2d.shape[1], h_ut)
    d3d = np.sqrt(d2d**2 + (h_bs - h_ut) ** 2)
    out = {}
    for los in (True, False):
        p = np.asarray(pl.compute(d2d, d3d, np.array([h_bs]), h, fc, np.full(d2d.shape, los)))[0]
        assert np.all(np.isfinite(p))
        assert np.all(np.diff(p) >= -1e-9), f"{name} los={los}: PL decreases at d2D={d2d[0, 1:][np.diff(p) < -1e-9]}"
        out[los] = p
    assert np.all(out[False] >= out[True] - 1e-9), f"{name}: NLOS < LOS"


# ============================================================================ HARQ
@pytest.mark.parametrize("p_ack", [0.0, 0.5])
@FAST
@given(
    max_tx=st.integers(1, 4),
    combining=st.sampled_from(["ir", "chase", "none"]),
    on_fail=st.sampled_from(["drop", "requeue"]),
    seed=st.integers(0, 2**16),
)
def test_harq_never_exceeds_max_tx(max_tx, p_ack, combining, on_fail, seed):
    """With forced ACK probabilities (0 = every transmission fails), no TB is ever transmitted more
    than ``max_tx`` times, and with ``p_ack = 0`` every TB that reaches the end is given up after
    exactly ``max_tx`` transmissions.

    PT-BR: Com probabilidades de ACK forçadas (0 = toda transmissão falha), nenhum TB é transmitido mais
    de ``max_tx`` vezes e, com ``p_ack = 0``, todo TB que chega ao fim é abandonado depois de exatamente
    ``max_tx`` transmissões.
    """
    harq = {
        "name": "nr",
        "params": {"max_tx": max_tx, "k1_slots": 1, "gnb_proc_slots": 0, "combining": combining,
                   "on_max_tx_failure": on_fail},
    }  # fmt: skip
    sim = Simulator(SMALL, seed=seed, overrides={"phy.harq": harq, "traffic": "full_buffer"})
    h = sim.harq
    draws = np.random.default_rng(seed)
    count: dict[tuple[int, int], int] = {}
    finished: list[int] = []
    orig_tx, orig_fb = h.register_tx, h.feedback  # type: ignore[attr-defined]

    def register_tx(slot, ue, proc, tb_id, tbs_bits, payload, mcs, rbs, layers, is_new, **kw):  # type: ignore[no-untyped-def]
        procs = np.asarray(orig_tx(slot, ue, proc, tb_id, tbs_bits, payload, mcs, rbs, layers, is_new, **kw))
        for u, p, new in zip(np.asarray(ue).tolist(), procs.tolist(), np.asarray(is_new).tolist(), strict=True):
            count[(u, p)] = 1 if new else count.get((u, p), 0) + 1
            assert count[(u, p)] <= max_tx, f"UE {u} process {p}: transmission {count[(u, p)]} > max_tx={max_tx}"
        assert int(np.max(h.n_tx, initial=0)) <= max_tx
        return procs

    def feedback(slot, ue, proc, ack):  # type: ignore[no-untyped-def]
        ev = orig_fb(slot, ue, proc, ack)
        gave_up = ev.failed_ue if on_fail == "drop" else ev.requeue_ue
        finished.extend(gave_up.tolist())
        return ev

    h.register_tx = register_tx  # type: ignore[method-assign]
    h.feedback = feedback  # type: ignore[method-assign]
    sim.link.decode = lambda p, rng: draws.random(np.shape(p)) < p_ack  # type: ignore[attr-defined,method-assign]
    for _ in range(4 * max_tx + 4):
        sim.step()
    if p_ack == 0.0:
        assert finished, "no TB ever reached max_tx with every transmission failing"
        # a TB is given up only after max_tx transmissions / PT: um TB só é abandonado depois de max_tx tx
        assert all(c <= max_tx for c in count.values())
        assert max(count.values()) == max_tx


# ============================================================================ determinism / determinismo
def _trace(sim: Simulator, n: int) -> list[dict[str, np.ndarray]]:
    keys = ("served_bits", "mcs", "tbs_bits", "sinr_eff_db", "ack", "n_rb")
    return [{k: np.asarray(r.ue[k]).copy() for k in keys} for r in (sim.step() for _ in range(n))]


def _same(x: Any, y: Any) -> bool:
    """Bit-exact equality of two arrays (NaN == NaN for floats).

    PT-BR: Igualdade exata bit a bit de dois arrays (NaN == NaN para floats).
    """
    x, y = np.asarray(x), np.asarray(y)
    return np.array_equal(x, y, equal_nan=x.dtype.kind in "fc" and y.dtype.kind in "fc")


def _same_trace(a: list[dict[str, np.ndarray]], b: list[dict[str, np.ndarray]]) -> bool:
    return len(a) == len(b) and all(_same(x[k], y[k]) for x, y in zip(a, b, strict=False) for k in x)


# drl_small (UMa, TDL fading, CQI/OLLA/HARQ) on one site, full buffer so that every slot schedules
# PT: drl_small (UMa, desvanecimento TDL, CQI/OLLA/HARQ) em um site, buffer cheio para todo slot escalonar
_TDL = {
    "extends": "drl_small",
    "deployment": {"params": {"n_rings": 0}},
    "traffic": "full_buffer",
    "results": {"record": False},
}


@settings(max_examples=4, deadline=None, derandomize=True, database=None)
@given(seed=st.integers(0, 2**31 - 1), scenario=st.sampled_from(["small", "tdl"]))
def test_same_seed_same_run(seed, scenario):
    """Same config + seed -> bit-identical slot reports and summary; another seed -> another run.

    PT-BR: Mesma config + semente -> relatórios de slot e resumo idênticos bit a bit; outra semente -> outra
    execução.
    """
    cfg = SMALL if scenario == "small" else _TDL
    a, b = Simulator(cfg, seed=seed), Simulator(cfg, seed=seed)
    ta, tb = _trace(a, 8), _trace(b, 8)
    assert _same_trace(ta, tb)
    sa, sb = a.summary(), b.summary()
    assert sa.keys() == sb.keys()
    assert all(_same(sa[k], sb[k]) for k in sa), "summaries differ"
    c = Simulator(cfg, seed=seed + 1)
    assert not _same_trace(ta, _trace(c, 8))


def _fading_trace(cfg: Any, seed: int, overrides: dict[str, Any], n: int) -> list[Any]:
    """Fading outputs of ``n`` slots (copies), recorded around ``fading.channel``.

    PT-BR: Saídas do desvanecimento de ``n`` slots (cópias), gravadas em torno de ``fading.channel``.
    """
    sim = Simulator(cfg, seed=seed, overrides=overrides)
    out: list[Any] = []
    orig = sim.fading.channel

    def channel(*a: Any, **k: Any) -> Any:
        fo = orig(*a, **k)
        out.append({f.name: np.array(getattr(fo, f.name), copy=True) for f in dataclasses.fields(fo)})
        return fo

    sim.fading.channel = channel  # type: ignore[method-assign]
    for _ in range(n):
        sim.step()
    out.append({"ue_pos": sim.ues.pos_m.copy(), "serving": sim.ues.serving_cell.copy()})
    return out


@settings(max_examples=3, deadline=None, derandomize=True, database=None)
@given(seed=st.integers(0, 2**31 - 1))
def test_common_random_numbers_across_traffic_and_scheduler(seed):
    """The traffic and the scheduler draw from their own RNG streams: changing the traffic model (and
    so the number of traffic draws) or the scheduler leaves the deployment and every fading
    realisation bit-identical.

    PT-BR: O tráfego e o escalonador sorteiam dos seus próprios streams de RNG: trocar o modelo de tráfego
    (e portanto o número de sorteios de tráfego) ou o escalonador deixa a implantação e toda realização
    do desvanecimento idênticas bit a bit.
    """
    ref = _fading_trace(_TDL, seed, {}, 6)
    for ov in (
        {"traffic": TRAFFIC["ftp3_light"]},
        {"traffic": TRAFFIC["ftp3_heavy"]},
        {"mac.scheduler": "round_robin"},
    ):
        other = _fading_trace(_TDL, seed, ov, 6)
        assert len(other) == len(ref)
        for x, y in zip(ref, other, strict=True):
            for k in x:
                assert _same(x[k], y[k]), f"{ov}: '{k}' changed"


@PURE
@given(
    seed=st.integers(0, 2**63 - 1),
    pair=st.permutations(PURPOSES).map(lambda p: p[:2]),
    n_other=st.integers(0, 500),
)
def test_rng_streams_independent(seed, pair, n_other):
    """Drawing any amount from one purpose never changes the numbers of another purpose.

    PT-BR: Sortear qualquer quantidade de uma finalidade nunca muda os números de outra finalidade.
    """
    a, b = pair
    r1, r2 = RngStreams(seed), RngStreams(seed)
    r1[a].random(n_other)
    assert np.array_equal(r1[b].random(16), r2[b].random(16))
    assert not np.array_equal(RngStreams(seed).fresh(a).random(16), RngStreams(seed).fresh(b).random(16))


# ============================================================================ config round trip / ida e volta
def _roundtrip(cfg: Any) -> None:
    text = cfg.to_yaml()
    again = load_scenario(yaml.safe_load(text))
    assert again.resolved() == cfg.resolved()
    assert again.to_yaml() == text


@pytest.mark.parametrize("name", list_scenarios())
def test_catalog_config_roundtrip(name):
    """Every catalog scenario survives YAML -> model -> YAML unchanged.

    PT-BR: Todo cenário do catálogo sobrevive a YAML -> modelo -> YAML sem mudança.
    """
    _roundtrip(load_scenario(name))


@PURE
@given(
    base=st.sampled_from(["minimal", "3gpp_uma", "drl_small", "3gpp_uma_tdd"]),
    seed=st.integers(0, 2**31 - 1),
    n_slots=st.integers(1, 10**6),
    scheduler=st.sampled_from(SCHEDULERS),
    power=st.floats(0.0, 60.0, allow_nan=False),
    fc=st.floats(0.5, 100.0, allow_nan=False),
    tc=st.integers(1, 10_000),
)
def test_config_roundtrip_with_overrides(base, seed, n_slots, scheduler, power, fc, tc):
    """Arbitrary (valid) overrides survive YAML -> model -> YAML, floats bit-exact.

    PT-BR: Overrides (válidos) arbitrários sobrevivem a YAML -> modelo -> YAML, floats exatos bit a bit.
    """
    cfg = load_scenario(base).with_overrides(
        {
            "simulation.seed": seed,
            "simulation.n_slots": n_slots,
            "mac.scheduler": scheduler,
            "carrier.bs_tx_power_dbm": power,
            "carrier.fc_ghz": fc,
            "mac.tc_slots": tc,
        }
    )
    assert cfg.carrier.fc_ghz == fc and cfg.carrier.bs_tx_power_dbm == power
    _roundtrip(cfg)
