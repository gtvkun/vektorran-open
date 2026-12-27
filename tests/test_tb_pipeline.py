"""WP11: shared TB pipeline, layering of ``core`` and the deprecated module shims (interfaces v1.6).

PT-BR: WP11: pipeline de TB compartilhado, camadas do ``core`` e os shims de módulo obsoletos (interfaces v1.6).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

from vektorran import Simulator
from vektorran.core.interfaces import SlotContext, UlInfo
from vektorran.core.tb_pipeline import TbPipeline, ewma_throughput, pending_retx, qos_group


def _small(**over):
    ov = {"deployment": {"name": "hex_simple", "params": {"n_rings": 0, "ue_per_cell": 3}}, "simulation": {"seed": 3}}
    ov.update(over)
    return Simulator("minimal", overrides=ov)


@pytest.mark.parametrize(
    ("old", "new", "names"),
    [
        ("vektorran.core.mimo", "vektorran.phy.mimo_path", ("MimoPath", "SpatialFallback", "LinkChannels", "is_mimo")),
        ("vektorran.core.uplink", "vektorran.uplink.path", ("UplinkPath", "UlGain", "quantize_phr", "PHR_RANGE_DB")),
    ],
)
def test_old_module_paths_are_deprecated_shims(old, new, names):
    sys.modules.pop(old, None)
    with pytest.warns(DeprecationWarning, match=new.replace(".", r"\.")):
        mod = importlib.import_module(old)
    target = importlib.import_module(new)
    for n in names:
        assert getattr(mod, n) is getattr(target, n)


def test_engine_accepts_is_the_shared_helper():
    from vektorran.core.component import accepts
    from vektorran.core.engine import accepts as engine_accepts

    assert engine_accepts is accepts
    assert accepts(lambda a, *, rng=None: a, "rng") and accepts(lambda **kw: 0, "x") and not accepts(len, "x")


def test_siso_import_does_not_load_mimo_or_uplink_physics():
    code = (
        "import sys, vektorran; from vektorran import Simulator; "
        "Simulator('minimal', overrides={'simulation': {'n_slots': 1}}).step(); "
        "bad = [m for m in ('vektorran.phy.mimo_path', 'vektorran.uplink.path', 'vektorran.core.mimo', "
        "'vektorran.core.uplink') if m in sys.modules]; print(bad); assert not bad"
    )
    subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-c", code], check=True)


def test_dl_and_ul_use_one_pipeline_class():
    sim = _small(link="both", uplink={"duplex": "fdd"})
    assert isinstance(sim._tb, TbPipeline) and isinstance(sim.ul.tb, TbPipeline)
    assert sim._tb.harq is sim.harq and sim.ul.tb.harq is sim.ul.harq and sim._tb is not sim.ul.tb
    for _ in range(5):
        r = sim.step()
    assert sim._tb.next_tb > 0 and sim.ul.tb.next_tb > 0
    ul = r.extra["ul_report"]
    for rep in (r, ul):  # shared report fields / PT: campos compartilhados do relatório
        assert {"serving_cell", "n_rb", "ack", "served_bits", "sinr_eff_db", "group", "interrupted"} <= set(rep.ue)


def test_ul_context_groups_ul_fields():
    sim = _small(link="ul", uplink={"duplex": "fdd"})
    ctx = sim.begin_slot()
    assert ctx.link == "ul" and isinstance(ctx.ul, UlInfo)
    assert ctx.ul.phr_db is ctx.phr_db and ctx.ul.bsr_bits is ctx.bsr_bits
    sim.end_slot(sim.ul.allocate())
    dl = _small().begin_slot()
    assert dl.ul is None and dl.phr_db is None


def test_slot_context_flat_ul_fields_fill_ul_info():
    ctx = _small().begin_slot()
    kw = {f: getattr(ctx, f) for f in ctx.__dataclass_fields__ if f not in ("ul", "phr_db", "bsr_bits")}
    phr = np.zeros(ctx.n_ues)
    c2 = SlotContext(**kw, phr_db=phr)
    assert c2.ul is not None and c2.ul.phr_db is phr and c2.ul.bsr_bits is None


def test_helpers():
    class Mac:
        average_on, tc_slots = "scheduled", 4

    avg = ewma_throughput(np.ones(2), np.array([4, 0]), np.zeros(2), Mac, 1.0)
    assert np.allclose(avg, [1.75, 0.75])
    assert qos_group(None, 3).dtype == np.int32 and not qos_group(None, 3).any()
    sim = _small(phy={"harq": "nr"})
    r = pending_retx(sim.harq, 0, np.zeros(sim.info.n_ues, dtype=bool))
    assert r.size == 0


def test_los_redraw_warning_under_mobility():
    ov = {
        "mobility": {"name": "random_direction", "params": {"speed_kmh": 120.0}},
        "channel": {"los": {"name": "tr38901", "params": {"draw": "rng"}}, "pathloss": "tr38901"},
        "simulation": {"seed": 3, "ls_update_distance_m": 0.1},
    }
    sim = _small(**ov)
    with pytest.warns(UserWarning, match="re-drawn independently"):
        for _ in range(20):
            sim.step()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim2 = _small(**{**ov, "channel": {"los": "tr38901", "pathloss": "tr38901"}})  # draw: hash (default)
        for _ in range(20):
            sim2.step()
