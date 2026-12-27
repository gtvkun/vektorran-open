"""CSI / channel prediction (``docs/specs/csi_prediction.md``): the ``csi_predictor`` kind.

Classical predictors (:mod:`.classical`), learned predictors (:mod:`.learned`, training in
:mod:`.training`), datasets (:mod:`.dataset`) and evaluation (:mod:`.evaluation`). The
``csi/predictive`` CSI model (:mod:`vektorran.phy.csi_predict`) plugs a predictor between the
report and its use by the link adaptation. Write your own predictor by subclassing
:class:`CsiPredictorBase` and checking it with ``assert_contracts("csi_predictor", MyClass)``.

PT-BR: Predição de CSI / canal (``docs/specs/csi_prediction.md``): o kind ``csi_predictor``.

Preditores clássicos (:mod:`.classical`), preditores aprendidos (:mod:`.learned`, treinamento em :mod:`.training`),
conjuntos de dados (:mod:`.dataset`) e avaliação (:mod:`.evaluation`). O modelo de CSI ``csi/predictive``
(:mod:`vektorran.phy.csi_predict`) encaixa um preditor entre o relatório e o seu uso pela adaptação de enlace.
Escreva o seu próprio preditor herdando de :class:`CsiPredictorBase` e verifique-o com
``assert_contracts("csi_predictor", MinhaClasse)``.
"""

from vektorran.phy.prediction.base import CsiPredictorBase, solve_toeplitz

__all__ = ["CsiPredictorBase", "solve_toeplitz"]
