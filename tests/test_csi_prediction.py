"""CSI prediction: predictor contracts, AR / Kalman correctness, bit-exact default, pipeline,
RL hook, CLI and a slow end-to-end dataset → training → evaluation run.

PT-BR: Predição de CSI: contratos dos preditores, correção do AR / Kalman, padrão idêntico bit a bit, pipeline,
gancho de RL, CLI e um teste lento ponta a ponta conjunto de dados → treinamento → avaliação.
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.core import registry
from vektorran.core.config import load_scenario
from vektorran.core.engine import Simulator
from vektorran.testing import assert_contracts, make_info

CLASSICAL = ["none", "last_value", "linear", "ar", "wiener", "kalman"]

SMALL = {
    "deployment.params.n_rings": 0,
    "deployment.params.ue_per_cell": 4,
    "simulation.n_slots": 240,
    "channel.fading.params.speed_kmh": 30.0,
}


def _run(csi: dict | None, extra: dict | None = None) -> tuple[dict, Simulator]:
    ov = dict(SMALL)
    if csi is not None:
        ov["phy.csi"] = csi
    ov.update(extra or {})
    sim = Simulator(load_scenario("3gpp_uma", ov))
    sim.reset()
    return sim.run().summary, sim


@pytest.mark.parametrize("name", CLASSICAL)
def test_classical_predictor_contracts(name):
    res = assert_contracts("csi_predictor", name)
    assert all(r.passed for r in res), [str(r) for r in res if not r.passed]


def test_csi_predictor_kind_registered():
    names = {c.name for c in registry.catalog("csi_predictor")}
    assert set(CLASSICAL) | {"nn"} <= names
    assert_contracts("csi", "predictive")


# ---------------------------------------------------------------------------- AR / Kalman
def _ar_series(a: list[float], n_ues: int, n: int, seed: int, sigma: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = len(a)
    x = np.zeros((n + 200, n_ues))
    e = rng.normal(0, sigma, x.shape)
    for t in range(p, x.shape[0]):
        x[t] = sum(a[k] * x[t - 1 - k] for k in range(p)) + e[t]
    return x[200:]


@pytest.mark.parametrize("method", ["ls", "yw"])
def test_ar_recovers_coefficients(method):
    a_true = [0.75, -0.5]
    n_ues, n = 16, 400
    x = _ar_series(a_true, n_ues, n, seed=3)
    pred = registry.create("csi_predictor", "ar", {"order": 2, "history": 400, "pooling": "all", "method": method})
    pred.reset(make_info(n_ues=n_ues))
    ue = np.arange(n_ues)
    for t in range(n):
        pred.update(ue, np.full(n_ues, 10 * t), x[t][:, None])
    a, _ = pred.coefficients(ue)
    assert np.allclose(a[0], a_true, atol=0.04), a[0]
    # per-UE fit is noisier but unbiased on average / PT: ajuste por UE é mais ruidoso, mas sem viés na média
    pu = registry.create("csi_predictor", "ar", {"order": 2, "history": 400, "method": method})
    pu.reset(make_info(n_ues=n_ues))
    for t in range(n):
        pu.update(ue, np.full(n_ues, 10 * t), x[t][:, None])
    a_u, _ = pu.coefficients(ue)
    assert np.allclose(a_u.mean(axis=0), a_true, atol=0.05)


def test_ar_one_step_forecast_is_conditional_mean():
    a_true = [0.9]
    x = _ar_series(a_true, 8, 300, seed=1)
    pred = registry.create("csi_predictor", "ar", {"order": 1, "history": 300, "pooling": "all", "demean": "none"})
    pred.reset(make_info(n_ues=8))
    ue = np.arange(8)
    for t in range(300):
        pred.update(ue, np.full(8, 5 * t), x[t][:, None])
    a, _ = pred.coefficients(ue)
    y1 = pred.predict(ue, np.full(8, 5 * 299 + 5))[:, 0]
    assert np.allclose(y1, a[:, 0] * x[-1], rtol=1e-9)
    y_half = pred.predict(ue, np.full(8, 5 * 299 + 2))[:, 0]  # 0.4 step: interpolation
    assert np.allclose(y_half, x[-1] + 0.4 * (y1 - x[-1]))


def test_kalman_matches_known_model():
    """Simulated local-level + AR(1) model with the filter's own parameters: the one-step
    prediction error variance equals the filter's innovation variance and beats last value.

    PT-BR: Modelo nível local + AR(1) simulado com os próprios parâmetros do filtro: a variância do erro de predição
    de um passo é igual à variância de inovação do filtro e supera o último valor.
    """
    rho, vz, ql, r, dt = 0.9, 4.0, 0.002, 0.3, 5
    n_ues, n = 64, 600
    rng = np.random.default_rng(7)
    m = rng.uniform(0, 20, n_ues)
    z = rng.normal(0, np.sqrt(vz), n_ues)
    a = rho**dt
    kal = registry.create("csi_predictor", "kalman", {"rho": rho, "var_fast": vz, "q_level": ql, "r_meas": r})
    kal.reset(make_info(n_ues=n_ues))
    ue = np.arange(n_ues)
    err_k, err_last, s_pred = [], [], []
    last = None
    for t in range(n):
        m = m + rng.normal(0, np.sqrt(ql * dt), n_ues)
        z = a * z + rng.normal(0, np.sqrt(vz * (1 - a * a)), n_ues)
        y = m + z + rng.normal(0, np.sqrt(r), n_ues)
        if t > 50:
            yhat = kal.predict(ue, np.full(n_ues, t * dt))[:, 0]
            err_k.append(y - yhat)
            err_last.append(y - last)
            s_pred.append(kal.innovation_var(ue, dt))
        kal.update(ue, np.full(n_ues, t * dt), y[:, None])
        last = y
    ek = np.concatenate(err_k)
    assert abs(np.var(ek) / np.mean(s_pred) - 1.0) < 0.06
    assert abs(np.mean(ek)) < 0.05
    assert np.var(ek) < 0.8 * np.var(np.concatenate(err_last))


def test_ls_ar_beats_last_value_on_jakes_coefficients():
    from vektorran.phy.prediction.evaluation import coefficient_nmse

    rows = coefficient_nmse({"none": "none", "ar": "ar"}, [30.0], [5], n_links=32, n_reports=120)
    nm = {r["predictor"]: r["nmse_db"] for r in rows}
    assert nm["ar"] < nm["none"] - 3.0, nm


# ---------------------------------------------------------------------------- pipeline / pipeline
def test_default_none_is_bit_exact():
    base = {"name": "cqi", "params": {"period_slots": 10}}
    s0, sim0 = _run(base)
    s1, sim1 = _run({"name": "predictive", "params": {"base": base}})
    assert s0 == s1
    assert np.array_equal(sim0.avg_tput_bps, sim1.avg_tput_bps)
    # the engine default CSI is unchanged / PT: a CSI default do motor não mudou
    from vektorran.core.config import PhyConfig

    assert PhyConfig().csi.name == "ideal"


def test_last_value_through_pipeline_matches_base():
    base = {"name": "cqi", "params": {"period_slots": 10}}
    s0, _ = _run(base)
    s1, sim = _run({"name": "predictive", "params": {"base": base, "predictor": {"name": "last_value"}}})
    assert s0 == s1
    rep = sim.csi.available(sim.slot)
    assert rep.reported is not None and rep.horizon_slots is not None


def test_track_truth_and_prediction_improves_nmse():
    base = {"name": "cqi", "params": {"period_slots": 10}}
    _, sim = _run(
        {"name": "predictive", "params": {"base": base, "predictor": {"name": "ar"}, "track_truth": True}},
        {"simulation.n_slots": 600, "channel.fading.params.speed_kmh": 120.0},
    )
    st = sim.csi.stats()
    assert {"nmse_cqi_wb_rep", "nmse_cqi_wb_pred", "cqi_acc_rep", "cqi_over_pred"} <= set(st)
    # at 120 km/h the aged report is uncorrelated (NMSE ≈ 2); AR shrinks towards the mean
    # PT: a 120 km/h o relatório envelhecido é descorrelacionado (NMSE ≈ 2); o AR encolhe para a média
    assert st["nmse_cqi_wb_rep"] > 1.5
    assert st["nmse_cqi_wb_pred"] < st["nmse_cqi_wb_rep"] - 0.3


def test_ideal_base_sinr_domain_and_record():
    _, sim = _run(
        {
            "name": "predictive",
            "params": {
                "base": {"name": "ideal", "params": {"delay_slots": 4, "period_slots": 5}},
                "predictor": {"name": "kalman"},
                "record": True,
                "track_truth": True,
            },
        },
        {"phy.link_adaptation": {"name": "olla", "params": {}}},
    )
    rec = sim.csi.export_record()
    assert rec["features"][0] == "sinr_rb_db[0]"
    assert rec["truth"].shape[1:] == (sim.info.n_ues, sim.info.n_rb)
    assert rec["ev_x"].shape[1] == sim.info.n_rb
    assert np.isfinite(sim.csi.stats()["nmse_sinr_rb_db_pred"])


def test_rl_observation_columns():
    pytest.importorskip("gymnasium")
    from vektorran.rl.csi_pred_obs import CSI_PRED_FEATURES, UeFeaturesCsi

    assert_contracts("observation", "ue_features_csi")
    o = UeFeaturesCsi({"u_max": 8})
    assert o.features[-3:] == CSI_PRED_FEATURES


def test_cli_csi_group():
    from typer.testing import CliRunner

    from vektorran.cli.main import app

    r = CliRunner().invoke(app, ["csi", "evaluate", "--jakes", "--speeds", "30", "--horizons", "5",
                                 "-p", "none", "-p", "ar", "--out", "csi_eval_tmp_test"])  # fmt: skip
    import shutil

    shutil.rmtree("csi_eval_tmp_test", ignore_errors=True)
    assert r.exit_code == 0, r.output
    assert "nmse_jakes" in r.output


# ---------------------------------------------------------------------------- end to end (slow)
@pytest.mark.slow
def test_end_to_end_dataset_train_evaluate(tmp_path):
    from vektorran.phy.prediction.dataset import generate_dataset, load_csi_dataset
    from vektorran.phy.prediction.evaluation import offline_nmse, system_eval

    ov = {"deployment.params.n_rings": 0, "deployment.params.ue_per_cell": 4}
    files = generate_dataset("3gpp_uma", [30.0, 120.0], tmp_path / "ds", seeds=[1, 2], n_slots=300, overrides=ov)
    assert all(f.exists() for f in files)
    again = generate_dataset("3gpp_uma", [30.0], tmp_path / "ds", seeds=[1], n_slots=300, overrides=ov)
    assert again[0].stat().st_mtime == files[0].stat().st_mtime  # resumable / PT: retomável
    runs = load_csi_dataset(tmp_path / "ds")
    assert runs[0].features[0] == "cqi_wb"
    preds: dict = {"none": "none", "ar": "ar", "kalman": "kalman"}
    if registry.missing_extra("ml") == []:
        from vektorran.phy.prediction.learned import load_model, make_tokens
        from vektorran.phy.prediction.training import train_predictor

        meta = train_predictor(tmp_path / "ds", tmp_path / "m" / "gru", epochs=2, max_samples=20_000, threads=1)
        assert (tmp_path / "m" / "gru.npz").exists() and (tmp_path / "m" / "gru.onnx").exists()
        assert np.isfinite(meta["val_mse"])
        preds["gru"] = {"name": "nn", "params": {"model": str(tmp_path / "m" / "gru.npz")}}
        net, m = load_model(tmp_path / "m" / "gru.npz")
        rng = np.random.default_rng(0)
        tok = make_tokens(rng.normal(0, 2, (5, 8)), np.arange(8)[None].repeat(5, 0) * 10.0, rng.normal(0, 1, 5),
                          np.full(5, 12.0), m["scale"], m["t_scale"])  # fmt: skip
        if registry.missing_extra("onnx") == []:
            onnx_net, _ = load_model(tmp_path / "m" / "gru.onnx")
            assert np.allclose(net(tok), onnx_net(tok), atol=1e-4)
        # resume: a second call with the same epochs does not train again
        # PT: retomar: uma segunda chamada com as mesmas épocas não treina de novo
        meta2 = train_predictor(tmp_path / "ds", tmp_path / "m" / "gru", epochs=2, max_samples=20_000, threads=1)
        assert meta2["val_mse"] == pytest.approx(meta["val_mse"])
    rows = offline_nmse(runs, preds, [8, 16])
    by = {(r["predictor"], r["speed_kmh"], r["horizon_slots"]): r for r in rows}
    assert by[("ar", 120.0, 16)]["nmse"] < by[("none", 120.0, 16)]["nmse"]
    sys_rows = system_eval("3gpp_uma", {"none": "none", "ar": "ar"}, [120.0], tmp_path / "sys.jsonl",
                           olla=[False], n_slots=200, overrides=ov)  # fmt: skip
    assert len(sys_rows) == 2 and all(np.isfinite(r["initial_bler"]) for r in sys_rows)
    again = system_eval("3gpp_uma", {"none": "none", "ar": "ar"}, [120.0], tmp_path / "sys.jsonl",
                        olla=[False], n_slots=200, overrides=ov)  # fmt: skip
    assert len((tmp_path / "sys.jsonl").read_text().splitlines()) == 2 and len(again) == 2
