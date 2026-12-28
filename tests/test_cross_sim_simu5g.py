"""Cross-simulator comparison with Simu5G (scripts/cross_sim_simu5g.py): the VektorRAN side (``run --smoke``), the
Simu5G case writer (``gen``), the scalar parser (``parse``) and the statistics (``compare``) on synthetic files.
None of these tests needs OMNeT++ / Simu5G.

PT-BR: Comparação entre simuladores com o Simu5G (scripts/cross_sim_simu5g.py): o lado VektorRAN (``run --smoke``), o
gerador do caso do Simu5G (``gen``), o leitor de escalares (``parse``) e a estatística (``compare``) em arquivos
sintéticos. Nenhum destes testes precisa do OMNeT++ / Simu5G.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("cross_sim_simu5g", ROOT / "scripts" / "cross_sim_simu5g.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cross_sim_simu5g"] = mod
    spec.loader.exec_module(mod)
    return mod


cs = _load()


@pytest.fixture
def fading_registered():
    """Register the script-local fading component and remove it afterwards (keeps the registry clean).

    PT-BR: Registra o componente de desvanecimento local do script e o remove depois (mantém o registry limpo).
    """
    from vektorran.core.registry import unregister

    cs._register_fading()
    yield
    unregister("fading", cs.FADING_NAME)


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_run_smoke_writes_per_ue_rows(tmp_path, fading_registered):
    """``run --smoke``: one row per UE (21 sectors x 1 UE) with finite SINR / throughput and 52 RBs.

    PT-BR: ``run --smoke``: uma linha por UE (21 setores x 1 UE) com SINR / vazão finitas e 52 RBs.
    """
    out = tmp_path / "vr.csv"
    assert cs.main(["run", "--smoke", "--out", str(out), "--summary", str(tmp_path / "s.json")]) == 0
    rows = _csv(out)
    assert len(rows) == 21
    for k in ("wb_sinr_db", "rx_sinr_db", "throughput_mbps", "geometry_sinr_db"):
        v = np.array([float(r[k]) for r in rows])
        assert np.isfinite(v).all(), k
    assert all(0 <= int(r["cell"]) < 21 for r in rows)
    s = json.loads((tmp_path / "s.json").read_text("utf-8"))
    assert s["n_rb"] == 52 and s["n_cells"] == 21


def test_flat_fading_wideband_sinr_is_geometry():
    """Without fast fading and with every cell on every RB, the wideband SINR equals the geometry SINR.

    PT-BR: Sem desvanecimento rápido e com toda célula em todo RB, a SINR de banda larga é igual à SINR de geometria.
    """
    rows, _ = cs.run(drops=1, slots=30, warmup=5, fading="none", smoke=True)
    wb = np.array([r["wb_sinr_db"] for r in rows])
    geo = np.array([r["geometry_sinr_db"] for r in rows])
    np.testing.assert_allclose(wb, geo, atol=1e-3)


def test_serving_fading_mean_and_sparsity(fading_registered):
    """The script-local fading: mean power 1, only the serving link per UE is faded, static in time.

    PT-BR: O desvanecimento local do script: potência média 1, só o enlace servidor de cada UE sofre desvanecimento,
    estático no tempo.
    """
    from vektorran.core.registry import get

    sim = cs.build(seed=3, smoke=True)
    fad = get("fading", cs.FADING_NAME)
    comp = fad({"dist": "jakes6"})
    comp.reset(sim.info)
    rng = np.random.default_rng(0)
    o1 = comp.channel(sim.links, 0.0, rng)
    o2 = comp.channel(sim.links, 0.5, rng)
    assert o1.is_sparse and np.array_equal(np.asarray(o1.cells), np.asarray(sim.ues.serving_cell))
    np.testing.assert_array_equal(np.asarray(o1.gain), np.asarray(o2.gain))
    big = comp._draw((200, 52), np.random.default_rng(1))
    assert abs(float(big.mean()) - 1.0) < 0.03
    assert float(big.max()) <= 6.0 + 1e-5  # |sum of 6 unit phasors|^2 / 6 / PT: no máximo 6


def test_gen_writes_case_with_shared_positions(tmp_path):
    """``gen``: NED, IPv4 config, runner, one ini per drop with every gNB / UE position of the layout CSV.

    PT-BR: ``gen``: NED, configuração IPv4, executor e um ini por realização com toda posição de gNB / UE do CSV de
    layout.
    """
    files = cs.gen(tmp_path, drops=2, ue_per_cell=1, sim_time_s=0.5, warmup_s=0.1)
    assert [p.name for p in files] == ["drop0.ini", "drop1.ini"]
    for name in ("VrHexNetwork.ned", "run_cases.sh", "case.json"):
        assert (tmp_path / name).exists(), name
    txt = files[0].read_text("utf-8")
    assert not re.search(r"@[A-Z_]+@", txt)
    assert "numResourceBlocks = 52" in txt and "[Config PF_FLAT]" in txt and "\r" not in txt
    gxy, az, _site, uxy, _ = cs.read_layout(tmp_path / "layout_drop0.csv")
    assert gxy.shape == (21, 2) and uxy.shape == (21, 2)
    for u in (0, 20):
        x = float(re.search(rf"\*\.ue\[{u}\]\.mobility\.initialX = ([-\d.]+)m", txt).group(1))
        assert x == pytest.approx(uxy[u, 0] + cs.OFFSET_M, abs=1e-3)
    assert f"*.gnb[5].cellularNic.antenna.txAngle = {az[5] % 360:g}deg" in txt
    # the drops differ / PT: as realizações diferem
    _, _, _, uxy1, _ = cs.read_layout(tmp_path / "layout_drop1.csv")
    assert not np.allclose(uxy, uxy1)


def test_run_uses_the_gen_positions(tmp_path):
    """The VektorRAN run of a drop sees the UE positions written by ``gen`` for it (whatever the fading).

    PT-BR: A execução do VektorRAN de uma realização vê as posições de UE gravadas por ``gen`` para ela (qualquer que
    seja o desvanecimento).
    """
    cs.gen(tmp_path, drops=2, ue_per_cell=1)
    rows, _ = cs.run(drops=2, slots=12, warmup=2, fading="none", ue_per_cell=1)
    for d in (0, 1):
        _, _, _, uxy, vr_cell = cs.read_layout(tmp_path / f"layout_drop{d}.csv")
        mine = [r for r in rows if r["drop"] == d]
        np.testing.assert_allclose([[r["x_m"], r["y_m"]] for r in mine], uxy, atol=1e-2)
        assert [r["cell"] for r in mine] == list(vr_cell)


def test_infer_serving_cell_from_distance_and_boresight():
    """Site from the 3D distance, sector from the closest boresight.

    PT-BR: Sítio pela distância 3D, setor pelo apontamento mais próximo.
    """
    gxy = np.array([[0.0, 0.0]] * 3 + [[500.0, 0.0]] * 3)
    az = np.array([30.0, 150.0, 270.0] * 2)
    ue = np.array([[100.0, 60.0], [-80.0, 50.0], [500.0, -120.0]])
    d = np.sqrt(np.array([np.hypot(100, 60), np.hypot(80, 50), 120.0]) ** 2 + 23.5**2)
    cell, err = cs.infer_serving_cell(d, gxy, az, ue)
    assert list(cell) == [0, 1, 5]
    assert np.all(err < 1e-6)


def _fake_case(tmp_path: Path) -> tuple[Path, Path]:
    """Two-cell, three-UE case dir and a CSV-R scalar export (as ``opp_scavetool export -F CSV-R`` writes it).

    PT-BR: Diretório de caso com duas células e três UEs e uma exportação de escalares CSV-R (como
    ``opp_scavetool export -F CSV-R`` a grava).
    """
    case = tmp_path / "case"
    case.mkdir()
    vals = {
        "SIM_TIME": "1.2",
        "WARMUP": "0.2",
        "PKT_BYTES": 4000,
        "PKT_INTERVAL_S": "0.001",
        "PKT_INTERVAL_MAXCI_S": "0.0005",
    }
    (case / "case.json").write_text(json.dumps({"drops": 1, "seed": 1, "values": vals}), "utf-8")
    with (case / "layout_drop0.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "index", "site", "x_m", "y_m", "azimuth_deg", "vr_cell"])
        w.writerow(["gnb", 0, 0, "0", "0", "30", 0])
        w.writerow(["gnb", 1, 0, "0", "0", "150", 1])
        for u, (x, y, c) in enumerate([(100.0, 50.0, 0), (-100.0, 60.0, 1), (90.0, 40.0, 1)]):
            w.writerow(["ue", u, "", x, y, "", c])
    sc = tmp_path / "sca"
    sc.mkdir()
    net = "VrHexNetwork"
    with (sc / "drop0_PF.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "type", "module", "name", "attrname", "attrvalue", "value"])
        w.writerow(["PF-0", "runattr", "", "", "configname", "PF", ""])
        for u, (x, y) in enumerate([(100.0, 50.0), (-100.0, 60.0), (90.0, 40.0)]):
            dist = math.sqrt(x * x + y * y + 23.5**2)
            ue = f"{net}.ue[{u}].cellularNic"
            w.writerow(["PF-0", "scalar", f"{ue}.nrPhy", "distance:mean", "", "", dist])
            w.writerow(["PF-0", "scalar", f"{ue}.nrPhy", "averageCqiDl:mean", "", "", 7 + u])
            w.writerow(["PF-0", "scalar", f"{ue}.nrRadio.receiver", "measuredSinrDl:mean", "", "", 5.0 + u])
            w.writerow(["PF-0", "scalar", f"{ue}.nrRadio.receiver", "rcvdSinrDl:mean", "", "", 6.0 + u])
            w.writerow(
                ["PF-0", "scalar", f"{ue}.nrMac", "sentPacketToUpperLayer:sum(packetBytes)", "", "", 125000 * (u + 1)]
            )
            w.writerow(["PF-0", "scalar", f"{ue}.nrMac", "harqErrorRate_1st_Dl:mean", "", "", 0.1])
            w.writerow(["PF-0", "scalar", f"{net}.ue[{u}].app[0]", "cbrReceivedBytes:sum", "", "", 120000 * (u + 1)])
    return case, sc


def test_parse_synthetic_scalars(tmp_path):
    """``parse``: per-UE rows with the Simu5G SINR statistics, MAC throughput over the measured time and the cell.

    PT-BR: ``parse``: linhas por UE com as estatísticas de SINR do Simu5G, vazão de MAC sobre o tempo medido e a célula.
    """
    case, sc = _fake_case(tmp_path)
    rows, s = cs.parse(case, sc, config="PF")
    assert [r["cell"] for r in rows] == [0, 1, 0]
    assert s["cells_differing_from_vektorran"] == 1 and s["ambiguous_cells"] == 0
    assert rows[1]["wb_sinr_db"] == pytest.approx(6.0) and rows[1]["rx_sinr_db"] == pytest.approx(7.0)
    # 125000 B in 1.0 s -> 1 Mbit/s / PT: 125000 B em 1,0 s -> 1 Mbit/s
    assert rows[0]["throughput_mbps"] == pytest.approx(1.0)
    assert rows[2]["app_throughput_mbps"] == pytest.approx(2.88)
    assert s["offered_mbps_per_ue"] == pytest.approx(32.0)
    out = tmp_path / "s5g.csv"
    assert cs.main(["parse", "--case", str(case), "--scalars", str(sc), "--config", "PF", "--out", str(out)]) == 0
    assert len(_csv(out)) == 3


def test_compare_identical_and_shifted(tmp_path, capsys):
    """``compare``: KS 0 and zero differences for identical files; a +3 dB shift moves every percentile by +3 dB.

    PT-BR: ``compare``: KS 0 e diferenças nulas para arquivos idênticos; um deslocamento de +3 dB move todo percentil
    em +3 dB.
    """
    rng = np.random.default_rng(0)
    base = [
        {"drop": 0, "ue": u, "cell": u % 3, "wb_sinr_db": x, "rx_sinr_db": x + 1, "throughput_mbps": abs(x) / 5}
        for u, x in enumerate(rng.normal(5, 6, 300))
    ]
    shifted = [{**r, "wb_sinr_db": r["wb_sinr_db"] + 3.0} for r in base]
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    cs.write_csv(base, a)
    cs.write_csv(base, b)
    cs.write_csv(shifted, c)
    res = {r["metric"]: r for r in cs.compare_files(a, b)}
    assert set(res) == {"wb_sinr_db", "rx_sinr_db", "throughput_mbps", "cell_throughput_mbps"}
    assert all(r["ks"] == 0.0 for r in res.values())
    wb = {r["metric"]: r for r in cs.compare_files(a, c)}["wb_sinr_db"]
    assert all(d == pytest.approx(3.0, abs=1e-9) for _, _, d in wb["pct"].values())
    assert wb["ks"] > 0.1
    np.testing.assert_allclose(
        sorted(cs.cell_throughput(cs.read_rows(a), n_cells=3)),
        sorted([sum(r["throughput_mbps"] for r in base if r["cell"] == k) for k in range(3)]),
    )
    assert cs.main(["compare", "--simu5g", str(a), "--vr", str(c), "--json", str(tmp_path / "r.json")]) == 0
    assert "KS statistic" in capsys.readouterr().out


def test_ks_pvalue_limits():
    """Asymptotic KS p-value: 1 for D = 0, tiny for a large D with many samples.

    PT-BR: p-valor KS assintótico: 1 para D = 0, minúsculo para um D grande com muitas amostras.
    """
    assert cs.ks_pvalue(0.0, 100, 100) == 1.0
    assert cs.ks_pvalue(0.5, 500, 500) < 1e-20


def test_paired_and_export_config(tmp_path):
    """``paired``: per-UE differences only over the UEs on the same cell; ``read_export`` reads the run's time limits.

    PT-BR: ``paired``: diferenças por UE só sobre os UEs na mesma célula; ``read_export`` lê os limites de tempo da
    execução.
    """
    s5g = [{"drop": "0", "ue": str(u), "cell": str(u % 2), "wb_sinr_db": str(float(u))} for u in range(4)]
    vr = [{**r, "wb_sinr_db": str(float(r["wb_sinr_db"]) + 0.5)} for r in s5g]
    vr[3]["cell"] = "0"
    p = cs.paired(s5g, vr, "wb_sinr_db")
    assert p["n_pairs"] == 4 and p["n_same_cell"] == 3
    assert p["mean_diff"] == pytest.approx(0.5) and p["max_abs_diff"] == pytest.approx(0.5)
    f = tmp_path / "x.csv"
    f.write_text(
        "run,type,module,name,attrname,attrvalue,value\n"
        "r,config,,,sim-time-limit,0.5s,\n"
        "r,config,,,warmup-period,100ms,\n"
        "r,scalar,N.ue[0].cellularNic.nrMac,harqErrorRate_1st_Dl:mean,,,0.25\n",
        "utf-8",
    )
    sc, ini = cs.read_export(f)
    assert sc[("N.ue[0].cellularNic.nrMac", "harqErrorRate_1st_Dl:mean")] == 0.25
    assert cs._seconds(ini["sim-time-limit"], 9.0) == 0.5 and cs._seconds(ini["warmup-period"], 9.0) == 0.1
    assert cs._seconds(None, 2.0) == 2.0


def test_cell_throughput_counts_empty_cells():
    """Every cell of the case enters the per-cell sample, also those without UEs (as 0).

    PT-BR: Toda célula do caso entra na amostra por célula, também as sem UE (como 0).
    """
    rows = [{"drop": "0", "cell": "2", "throughput_mbps": "1.5"}, {"drop": "1", "cell": "0", "throughput_mbps": "2"}]
    v = cs.cell_throughput(rows)
    assert v.size == 2 * cs.n_cells_of_case() == 42
    assert sorted(v)[-2:] == [1.5, 2.0] and np.count_nonzero(v) == 2
    assert cs.cell_throughput(rows, n_cells=4).size == 8


def test_overrides_deterministic_and_subband():
    """``deterministic`` forces all-LOS, no shadowing and flat fading; ``subband`` turns on sub-band CQI reports.

    PT-BR: ``deterministic`` força tudo LOS, sem sombreamento e desvanecimento plano; ``subband`` liga os relatórios de
    CQI por sub-banda.
    """
    o = cs.overrides(deterministic=True)
    assert o["channel.los"] == "always_los" and o["channel.shadowing"] == "none" and o["channel.fading"] == "flat"
    o = cs.overrides(subband=True, fading="none")
    csi = o["phy.csi"]
    params = csi["params"] if isinstance(csi, dict) and "params" in csi else csi
    assert params["report_subband"] is True
    assert "channel.los" not in o


def test_seconds_units():
    """``_seconds`` reads OMNeT++ times in s and ms and rejects other text.

    PT-BR: ``_seconds`` lê tempos do OMNeT++ em s e ms e rejeita outro texto.
    """
    assert cs._seconds("250ms", 0.0) == pytest.approx(0.25)
    assert cs._seconds("2s", 0.0) == 2.0 and cs._seconds("1.5", 0.0) == 1.5
    with pytest.raises(ValueError):
        cs._seconds("2 min", 0.0)


def test_compare_cli_paired_and_plot(tmp_path, capsys):
    """``compare --paired --plot``: prints the paired differences and writes the CDF figure and the JSON.

    PT-BR: ``compare --paired --plot``: imprime as diferenças pareadas e grava a figura das CDFs e o JSON.
    """
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(1)
    base = [
        {"drop": 0, "ue": u, "cell": u % 21, "wb_sinr_db": x, "rx_sinr_db": x, "throughput_mbps": abs(x)}
        for u, x in enumerate(rng.normal(5, 6, 105))
    ]
    other = [{**r, "wb_sinr_db": r["wb_sinr_db"] + 1.0} for r in base]
    a, b = tmp_path / "s5g.csv", tmp_path / "vr.csv"
    cs.write_csv(base, a)
    cs.write_csv(other, b)
    png, js = tmp_path / "cdf.png", tmp_path / "c.json"
    assert (
        cs.main(["compare", "--simu5g", str(a), "--vr", str(b), "--paired", "--plot", str(png), "--json", str(js)]) == 0
    )
    out = capsys.readouterr().out
    assert "paired wb_sinr_db: 105/105 UEs on the same cell; VR - Simu5G mean +1.000" in out
    assert png.stat().st_size > 1000
    res = json.loads(js.read_text("utf-8"))
    assert any("paired" in x and x["paired"]["metric"] == "wb_sinr_db" for x in res)
