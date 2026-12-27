"""Tab. 7.5-6 table versions: ``v17`` (default) vs ``2016`` (TR 38.900 V14.0.0, calibration only).

PT-BR: Versões da Tab. 7.5-6: ``v17`` (padrão) vs ``2016`` (TR 38.900 V14.0.0, apenas para calibração).
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.channel.fading.cluster_tables import cluster_params
from vektorran.channel.shadowing.lsp import LspGenerator, lsp_dcor_m
from vektorran.channel.shadowing.lsp_tables import (
    LSP_ORDER,
    TABLE_VERSIONS,
    cholesky_factor,
    correlation_matrix,
    k_factor_db,
    lognormal_params,
    min_eigenvalue,
    zsd_params,
)


def _c(scen: str, state: str, version: str, a: str, b: str) -> float:
    return float(correlation_matrix(scen, state, version)[LSP_ORDER.index(a), LSP_ORDER.index(b)])


@pytest.mark.parametrize("scen", ["uma", "umi"])
def test_2016_o2i_values(scen: str) -> None:
    # TR 38.900 V14.0.0 Tab. 7.5-6 O2I column
    # PT: coluna O2I da Tab. 7.5-6 da TR 38.900 V14.0.0
    for a, b, v in (("ASA", "SF", 0.53), ("ZSA", "SF", 0.4), ("ZSA", "DS", -0.53), ("ZSA", "ASD", 0.42),
                    ("ASA", "DS", 0.0), ("ASD", "SF", 0.0), ("ZSD", "ZSA", 0.0), ("DS", "SF", -0.5)):  # fmt: skip
        assert _c(scen, "O2I", "2016", a, b) == v
    assert min_eigenvalue(scen, "O2I", "2016") > 0.0
    p16, p17 = cluster_params(scen, "O2I", 6.0, "2016"), cluster_params(scen, "O2I", 6.0)
    assert (p16.c_asa_deg, p16.c_zsa_deg) == (20.0, 6.0)
    assert (p17.c_asa_deg, p17.c_zsa_deg) == (8.0, 3.0)
    assert p16.r_tau == p17.r_tau and p16.n_clusters == p17.n_clusters and p16.c_ds_ns == p17.c_ds_ns


@pytest.mark.parametrize("state", ["LOS", "NLOS"])
def test_2016_equals_v17_outside_o2i(state: str) -> None:
    for scen in ("uma", "umi"):
        np.testing.assert_array_equal(correlation_matrix(scen, state, "2016"), correlation_matrix(scen, state))
        assert cluster_params(scen, state, 6.0, "2016") == cluster_params(scen, state, 6.0)


def test_unknown_version_rejected() -> None:
    with pytest.raises(ValueError):
        correlation_matrix("uma", "O2I", "v15")
    with pytest.raises(ValueError):
        cluster_params("uma", "O2I", 6.0, "v15")


def test_generator_uses_version() -> None:
    xy = np.random.default_rng(0).uniform(-500, 500, (4000, 2))
    g16 = LspGenerator("uma", 3, table_version="2016").normals(0, 2, 0, xy)
    g17 = LspGenerator("uma", 3).normals(0, 2, 0, xy)
    i_sf, i_asa = LSP_ORDER.index("SF"), LSP_ORDER.index("ASA")
    assert np.corrcoef(g16[i_sf], g16[i_asa])[0, 1] == pytest.approx(0.53, abs=0.05)
    assert np.corrcoef(g17[i_sf], g17[i_asa])[0, 1] == pytest.approx(0.0, abs=0.05)


def test_2016_inh_values() -> None:
    """InH-Office column of TR 38.900 V14.0.0 Tab. 7.5-6 Part-2 / 7.5-10 (spot values at 30 GHz).

    PT-BR: Coluna InH-Office da TR 38.900 V14.0.0 Tab. 7.5-6 Parte 2 / 7.5-10 (valores pontuais em 30 GHz).
    """
    L = np.log10(31.0)
    ln = lognormal_params("inh_office", "LOS", 30.0, "2016")
    assert ln["DS"] == pytest.approx((-0.01 * L - 7.79, -0.16 * L + 0.50))
    assert ln["ASA"] == pytest.approx((-0.19 * L + 1.86, 0.12 * L))
    assert ln["ZSA"] == pytest.approx((-0.26 * L + 1.21, -0.04 * L + 0.17))
    assert lognormal_params("inh_office", "NLOS", 30.0, "2016")["ASD"] == (1.49, 0.17)
    assert k_factor_db("inh_office", 30.0, "2016") == pytest.approx((0.84 * L + 2.12, -0.58 * L + 6.19))
    assert k_factor_db("inh_office", 30.0) == (7.0, 4.0)
    mu, sg, off = zsd_params("inh_office", np.array([True, False]), 10.0, 1.0, 3.0, 30.0, version="2016")
    np.testing.assert_allclose(mu, [-1.43 * L + 2.25, 1.37])
    np.testing.assert_allclose(sg, [0.13 * L + 0.15, 0.38])
    assert not off.any()
    p = cluster_params("inh_office", "LOS", 30.0, "2016")
    assert (p.n_clusters, p.r_tau, p.xpr_mu_db, p.xpr_sigma_db, p.c_asd_deg) == (8, 2.15, 15.0, 3.0, 7.0)
    assert (p.c_asa_deg, p.c_zsa_deg) == pytest.approx((-6.2 * L + 16.72, -3.85 * L + 10.28))
    q = cluster_params("inh_office", "NLOS", 30.0, "2016")
    assert (q.n_clusters, q.r_tau, q.xpr_mu_db, q.xpr_sigma_db, q.c_asd_deg) == (10, 1.84, 12.0, 7.0, 3.0)
    assert (q.c_asa_deg, q.c_zsa_deg) == pytest.approx((-13.0 * L + 30.53, -3.72 * L + 10.25))
    for a, b, v in (("DS", "SF", -0.8), ("ASA", "SF", -0.5), ("ASD", "SF", -0.4), ("ZSA", "SF", -0.1),
                    ("ZSD", "ZSA", 0.2), ("ZSA", "ASA", 0.3), ("ZSD", "ASD", 0.2), ("DS", "K", -0.5)):  # fmt: skip
        assert _c("inh_office", "LOS", "2016", a, b) == v
    for a, b, v in (("DS", "SF", -0.5), ("ASA", "SF", -0.4), ("ASD", "SF", 0.0), ("ZSD", "ZSA", 0.4),
                    ("ZSA", "ASA", 0.0), ("ZSD", "DS", -0.1)):  # fmt: skip
        assert _c("inh_office", "NLOS", "2016", a, b) == v
    assert lsp_dcor_m("inh_office", "LOS", "ZSA", "2016") == 3.0 and lsp_dcor_m("inh_office", "LOS", "ZSA") == 4.0


@pytest.mark.parametrize("version", TABLE_VERSIONS)
@pytest.mark.parametrize("scen", ["uma", "umi", "rma", "inh_office"])
@pytest.mark.parametrize("state", ["LOS", "NLOS", "O2I"])
def test_every_shipped_matrix_pd_and_signs(version: str, scen: str, state: str) -> None:
    """Every shipped cross-correlation matrix is positive definite (no regularization anywhere),
    its Cholesky factor reproduces it, and DS–SF is never positive (SF > 0 = more power, lower DS).

    PT-BR: Toda matriz de correlação cruzada fornecida é positiva definida (sem regularização), o seu
    fator de Cholesky a reproduz e DS–SF nunca é positivo (SF > 0 = mais potência, DS menor).
    """
    assert min_eigenvalue(scen, state, version) > 0.0
    c = correlation_matrix(scen, state, version)
    lc = cholesky_factor(scen, state, version)
    act = [i for i in range(7) if state == "LOS" or i != 1]
    np.testing.assert_allclose((lc @ lc.T)[np.ix_(act, act)], c[np.ix_(act, act)], atol=1e-12)
    assert _c(scen, state, version, "DS", "SF") <= 0.0


def test_unknown_version_rejected_everywhere() -> None:
    """Every versioned table function rejects an unknown version.

    PT-BR: Toda função de tabela com versão rejeita uma versão desconhecida.
    """
    with pytest.raises(ValueError):
        k_factor_db("inh_office", 6.0, "v14")
    with pytest.raises(ValueError):
        lognormal_params("inh_office", "LOS", 6.0, "v14")
    with pytest.raises(ValueError):
        zsd_params("inh_office", np.array([True]), 5.0, 1.0, 3.0, 6.0, version="v14")


def test_v17_inh_unchanged() -> None:
    """Default (v17) InH tables keep the TR 38.901 V17 values.

    PT-BR: As tabelas InH padrão (v17) mantêm os valores da TR 38.901 V17.
    """
    p = cluster_params("inh_office", "LOS", 30.0)
    assert (p.n_clusters, p.r_tau, p.c_asa_deg, p.c_zsa_deg) == (15, 3.6, 8.0, 9.0)
    assert lognormal_params("inh_office", "NLOS", 30.0)["ASD"] == (1.62, 0.25)
