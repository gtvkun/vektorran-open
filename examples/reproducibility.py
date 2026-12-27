"""How-to — reproducibility: seeds, common random numbers (CRN) and provenance.

Checks, on a small scenario:

1. same scenario + same seed -> bit-identical results;
2. CRN: two schedulers with the same seed see the same deployment and channel (identical UE
   positions and wideband SINR in the first slot), so their difference is the scheduler's;
3. a run can be rebuilt from its saved ``provenance.json`` (the resolved config is stored).

    python examples/reproducibility.py

PT-BR: How-to — reprodutibilidade: sementes, números aleatórios comuns (CRN) e proveniência.

Verifica, num cenário pequeno:

1. mesmo cenário + mesma semente -> resultados idênticos bit a bit;
2. CRN: dois escalonadores com a mesma semente veem a mesma implantação e o mesmo canal (posições dos UEs e SINR
   de banda larga idênticas no primeiro slot), então a diferença entre eles é do escalonador;
3. uma execução pode ser reconstruída a partir do seu ``provenance.json`` salvo (a config resolvida é guardada).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from vektorran import Simulator, load_scenario


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="minimal_dense")
    ap.add_argument("--slots", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    n = min(a.slots, 30) if a.quick else a.slots
    rec = {"results.record": True}

    # 1. Same seed -> identical
    # PT: 1. Mesma semente -> idêntico
    r1 = Simulator(a.scenario, seed=7, overrides=rec).run(n)
    r2 = Simulator(a.scenario, seed=7, overrides=rec).run(n)
    same = all(np.array_equal(r1.dataset[v].values, r2.dataset[v].values, equal_nan=True) for v in r1.dataset)
    print(f"1. same seed, identical datasets: {same}")
    assert same

    # 2. Common random numbers across schedulers
    # PT: 2. Números aleatórios comuns entre escalonadores
    rr = Simulator(a.scenario, seed=7, overrides={**rec, "mac.scheduler": "round_robin"})
    pf = Simulator(a.scenario, seed=7, overrides={**rec, "mac.scheduler": "proportional_fair"})
    same_pos = np.array_equal(rr.ues.pos_m, pf.ues.pos_m)
    rep_rr, rep_pf = rr.step(), pf.step()
    same_sinr = np.allclose(rep_rr.ue["wideband_sinr_db"], rep_pf.ue["wideband_sinr_db"])
    print(f"2. CRN: same UE positions {same_pos}, same first-slot wideband SINR {same_sinr}")
    assert same_pos and same_sinr

    # 3. Rebuild from provenance
    # PT: 3. Reconstrução a partir da proveniência
    with tempfile.TemporaryDirectory() as tmp:
        r1.save(tmp)
        prov = json.loads((Path(tmp) / "provenance.json").read_text(encoding="utf-8"))
    print(f"3. provenance keys: {sorted(prov)}")
    print(f"   version {prov['vektorran_version']}, git {prov['git']}, seed {prov['rng']['master_seed']}")
    resolved = prov["config"]  # the fully resolved configuration (every parameter, lineage)
    # PT: a configuração totalmente resolvida (todo parâmetro, linhagem)
    cfg = load_scenario(resolved)
    r3 = Simulator(cfg, seed=prov["rng"]["master_seed"], overrides=rec).run(n)
    rebuilt = np.array_equal(r3.dataset["ue_served_bits"].values, r1.dataset["ue_served_bits"].values)
    print(f"   rerun from provenance identical: {rebuilt}")
    assert rebuilt


if __name__ == "__main__":
    main()
