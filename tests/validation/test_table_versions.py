"""Tab. 7.5-6 table versions: ``v17`` (default) vs ``2016`` (TR 38.900 V14.0.0, calibration only).

PT-BR: Versões da Tab. 7.5-6: ``v17`` (padrão) vs ``2016`` (TR 38.900 V14.0.0, só para calibração).
"""

from __future__ import annotations

import numpy as np
import pytest

from vektorran.channel.fading.cluster_tables import cluster_params
from vektorran.channel.shadowing.lsp import LspGenerator
from vektorran.channel.shadowing.lsp_tables import LSP_ORDER, correlation_matrix, min_eigenvalue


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
