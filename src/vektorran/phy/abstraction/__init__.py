"""Link abstraction: effective SINR mappings (MIESM/EESM), BLER curvesets and the
registered ``link_abstraction`` components (``docs/specs/link_abstraction.md``).

The components live in :mod:`vektorran.phy.abstraction.component` (import it to register
``link_abstraction/miesm`` and ``link_abstraction/eesm``).

PT-BR: Abstração de enlace: mapeamentos de SINR efetiva (MIESM/EESM), curvesets de BLER e os componentes
``link_abstraction`` registrados (``docs/specs/link_abstraction.md``).

Os componentes ficam em :mod:`vektorran.phy.abstraction.component` (importe-o para registrar
``link_abstraction/miesm`` e ``link_abstraction/eesm``).
"""

from vektorran.phy.abstraction.analytic import bler_normal_approx
from vektorran.phy.abstraction.curveset import DEFAULT_CURVESET, CurveSet, CurvesetError, load_curveset
from vektorran.phy.abstraction.esm import esm_masked, esm_rows

__all__ = [
    "DEFAULT_CURVESET",
    "CurveSet",
    "CurvesetError",
    "bler_normal_approx",
    "esm_masked",
    "esm_rows",
    "load_curveset",
]
