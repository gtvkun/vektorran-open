"""Small-scale fading models (kind `fading`).

Importing the package registers the ray-based models (``cdl``, ``stochastic_38901``) and the
coupled LSP shadowing (``shadowing/lsp_coupled``) they rely on.
"""

from vektorran.channel.fading import cdl as _cdl  # noqa: F401  (registers fading/cdl)
from vektorran.channel.fading import stochastic as _stochastic  # noqa: F401  (registers fading/stochastic_38901)
