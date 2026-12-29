"""Block fading (``fading.md`` §6.4) — the fastest frequency-selective model.

The power gain of each link is constant over blocks of ``block_time_s`` × ``block_rbs``
and independent between blocks: ``g ~ Exp(1)`` (Rayleigh) or, for LOS links when
``los_k_db`` is set, ``|√(K/(K+1)) e^{jφ} + √(1/(K+1)) CN(0,1)|²`` (Rice, mean 1).

Automatic block sizes (Rappaport 2002, §5.4): coherence time ``T_c = 0.423 / f_D``
(eq. 5.40.c) per UE, with ``f_D = v f_c / c`` (static UE -> one block for the whole run),
and coherence bandwidth ``B_c ≈ 1/(5 DS)`` (eq. 5.39, correlation 0.5) ->
``block_rbs = max(1, round(B_c / (12·SCS)))``. Time blocks are aligned to ``t = 0``
(``floor(t / T_c)``), so UEs with the same speed renew their gains in the same slot.

PT-BR: Desvanecimento em blocos (``fading.md`` §6.4) — o modelo seletivo em frequência mais rápido.

O ganho de potência de cada enlace é constante em blocos de ``block_time_s`` × ``block_rbs`` e independente
entre blocos: ``g ~ Exp(1)`` (Rayleigh) ou, para enlaces LOS quando ``los_k_db`` é definido,
``|√(K/(K+1)) e^{jφ} + √(1/(K+1)) CN(0,1)|²`` (Rice, média 1).

Tamanhos automáticos de bloco (Rappaport 2002, §5.4): tempo de coerência ``T_c = 0.423 / f_D`` (eq. 5.40.c)
por UE, com ``f_D = v f_c / c`` (UE estático -> um bloco para a execução inteira), e banda de coerência
``B_c ≈ 1/(5 DS)`` (eq. 5.39, correlação 0.5) -> ``block_rbs = max(1, round(B_c / (12·SCS)))``. Os blocos de
tempo são alinhados a ``t = 0`` (``floor(t / T_c)``), então UEs com a mesma velocidade renovam seus ganhos no
mesmo slot.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import Field

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import FadingOutput
from vektorran.core.registry import register

SPEED_OF_LIGHT = 299_792_458.0


@register(
    "fading",
    "block",
    summary="Block fading: i.i.d. Rayleigh (or Rice for LOS) power gains constant over coherence-time × "
    "coherence-bandwidth blocks.",
    summary_pt=(
        "Desvanecimento em blocos: ganhos de potência Rayleigh i.i.d. (ou Rice para LOS) "
        "constantes em blocos de tempo de coerência × banda de coerência."
    ),
    description=(
        "Fastest frequency-selective model for large-scale DRL studies. Block time = 0.423/f_D per UE "
        "(Rappaport eq. 5.40.c, never shorter than a slot), block width = 1/(5 DS) in RBs (eq. 5.39), or "
        "fixed values. Gains are drawn from the fading stream only when a block is renewed."
    ),
    references=[
        "3GPP TR 38.901 V17.0.0 §7.7.2 (Rayleigh/Rice taps, K-factor)",
        "T. S. Rappaport, Wireless Communications: Principles and Practice, 2nd ed., 2002, §5.4 "
        "(eq. 5.39 coherence bandwidth, eq. 5.40.c coherence time)",
    ],
    status="tested",
    version="1.0.0",
    author="VektorRAN contributors",
    examples=[
        {"speed_kmh": 30.0},
        {"block_time_s": 0.002, "block_rbs": 2, "los_k_db": 9.0},
    ],
)
class BlockFading(Component):
    """Rayleigh/Rice block fading (per link, per time × RB block).

    PT-BR: Desvanecimento em blocos Rayleigh/Rice (por enlace, por bloco tempo × RB).
    """

    class Params(ParamsModel):
        block_time_s: float | None = Field(
            None,
            gt=0,
            description="Block duration (None = coherence time 0.423/f_D per UE).",
            json_schema_extra={
                "unit": "s",
                "description_pt": "Duração do bloco (None = tempo de coerência 0.423/f_D por UE).",
            },
        )
        block_rbs: int | None = Field(
            None,
            ge=1,
            description="Block width in RBs (None = 1/(5 DS)).",
            json_schema_extra={"description_pt": "Largura do bloco em RBs (None = 1/(5 DS))."},
        )
        ds_ns: float = Field(
            100.0,
            gt=0,
            description="DS used for the automatic block width.",
            json_schema_extra={"unit": "ns", "description_pt": "DS usado para a largura automática do bloco."},
        )
        speed_kmh: float | None = Field(
            None,
            ge=0,
            description="Speed override for every UE (None = UE velocity).",
            json_schema_extra={
                "unit": "km/h",
                "description_pt": "Velocidade imposta a todos os UEs (None = velocidade do UE).",
            },
        )
        los_k_db: float | None = Field(
            None,
            description="Rice K-factor for LOS links (None = Rayleigh everywhere).",
            json_schema_extra={
                "unit": "dB",
                "description_pt": "Fator K de Rice para enlaces LOS (None = Rayleigh em todos os enlaces).",
            },
        )

    params: Params

    def reset(self, info) -> None:
        super().reset(info)
        self._g: np.ndarray | None = None
        self._blk: np.ndarray | None = None
        self._out: np.ndarray | None = None

    # ------------------------------------------------------------------ sizes / tamanhos
    def rbs_per_block(self) -> int:
        info = self.info
        assert info is not None
        if self.params.block_rbs is not None:
            return int(self.params.block_rbs)
        bc = 1.0 / (5.0 * self.params.ds_ns * 1e-9)
        return max(1, round(bc / (12.0 * info.scs_hz)))

    def block_time_per_ue(self, links: Any, n_u: int) -> np.ndarray:
        info = self.info
        assert info is not None
        if self.params.block_time_s is not None:
            return np.full(n_u, max(self.params.block_time_s, info.slot_duration_s))
        if self.params.speed_kmh is not None:
            v = np.full(n_u, self.params.speed_kmh / 3.6)
        elif getattr(links, "ue_vel_mps", None) is not None:
            v = np.linalg.norm(np.asarray(links.ue_vel_mps, dtype=float), axis=1)
        else:
            v = np.zeros(n_u)
        fd = v * info.fc_hz / SPEED_OF_LIGHT
        with np.errstate(divide="ignore"):
            tc = np.where(fd > 0, 0.423 / np.where(fd > 0, fd, 1.0), np.inf)
        return np.maximum(tc, info.slot_duration_s)

    # ------------------------------------------------------------------ draws / sorteios
    def _draw(self, los: np.ndarray, n_blk: int, rng: np.random.Generator) -> np.ndarray:
        """Gains [C, U', n_blk] for links with LOS flags ``los`` [C, U'].

        PT-BR: Ganhos [C, U', n_blk] para enlaces com flags LOS ``los`` [C, U'].
        """
        shape = (*los.shape, n_blk)
        k_db = self.params.los_k_db
        if k_db is None or not los.any():
            return rng.standard_exponential(shape).astype(np.float32)
        k = 10.0 ** (k_db / 10.0)
        w = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * math.sqrt(0.5 / (k + 1.0))
        spec = math.sqrt(k / (k + 1.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))
        rice = np.abs(spec + w) ** 2
        ray = np.abs(w) ** 2 * (k + 1.0)
        return np.where(los[:, :, None], rice, ray).astype(np.float32)

    def channel(self, links: Any, t_s: float, rng: np.random.Generator) -> FadingOutput:
        info = self.info
        assert info is not None, "reset(info) must be called first"
        n_c, n_u = np.shape(links.rx_rb_mw)
        n_b = info.n_rb
        w = self.rbs_per_block()
        n_blk = -(-n_b // w)
        tb = self.block_time_per_ue(links, n_u)
        with np.errstate(invalid="ignore"):
            blk = np.where(np.isfinite(tb), np.floor(float(t_s) / tb + 1e-9), 0.0).astype(np.int64)
        los = np.asarray(links.los, dtype=bool)
        if self._g is None or self._g.shape != (n_c, n_u, n_blk):
            self._g = self._draw(los, n_blk, rng)
        else:
            assert self._blk is not None
            ch = np.flatnonzero(blk != self._blk)
            if ch.size == 0 and self._out is not None:
                self._blk = blk
                return FadingOutput(gain=self._out)
            if ch.size:
                self._g[:, ch, :] = self._draw(los[:, ch], n_blk, rng)
        self._blk = blk
        out = np.repeat(self._g, w, axis=2)[:, :, :n_b] if w > 1 else self._g.copy()
        out.flags.writeable = False
        self._out = out
        return FadingOutput(gain=out, includes_antenna_gain=False, normalized=True)
