"""Small-scale fading models (kind `fading`).

Importing the package registers the ray-based models (``cdl``, ``stochastic_38901``) and the
coupled LSP shadowing (``shadowing/lsp_coupled``) they rely on.

PT-BR: Modelos de desvanecimento de pequena escala (kind `fading`).

Importar o pacote registra os modelos baseados em raios (``cdl``, ``stochastic_38901``) e o sombreamento LSP
acoplado (``shadowing/lsp_coupled``) do qual eles dependem.
"""

from vektorran.channel.fading import cdl as _cdl  # noqa: F401  (registers fading/cdl)
from vektorran.channel.fading import stochastic as _stochastic  # noqa: F401  (registers fading/stochastic_38901)
