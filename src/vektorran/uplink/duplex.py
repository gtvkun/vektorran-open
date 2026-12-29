"""Duplexing (kind ``duplex``, ``docs/specs/uplink.md`` §8): which link uses each slot.

* ``fdd``: paired spectrum, DL and UL carriers in every slot (TS 38.104 §5.4, FDD bands).
* ``tdd``: one carrier, a periodic slot pattern such as ``DDDSU`` (TS 38.213 §11.1,
  ``tdd-UL-DL-ConfigurationCommon`` of TS 38.331). A special slot ``S`` (DL symbols, guard
  period, UL symbols) is counted as one link or as a guard slot (``special``): the engine has
  slot granularity, so a 10:2:2 special slot is approximated by a full DL slot (default) — see
  the spec for the resulting accounting.

Every duplex also exposes ``is_fdd`` (an explicit flag instead of the ``"F"`` slot-type
sentinel) and ``period()`` (slots after which the pattern repeats). :class:`SlotTiming` turns
any duplex into vectorized "next valid slot" lookups for the TDD-aware HARQ and CSI timing
(``uplink.md`` §8.2, ``csi_harq_la.md`` §4.3); :func:`attach_duplex` hands a duplex to every
component that accepts one (``set_duplex(duplex, link=...)``).

PT-BR: Duplexação (kind ``duplex``, ``docs/specs/uplink.md`` §8): qual enlace usa cada slot.

* ``fdd``: espectro pareado, portadoras de DL e de UL em todo slot (TS 38.104 §5.4, bandas FDD).
* ``tdd``: uma portadora, um padrão periódico de slots como ``DDDSU`` (TS 38.213 §11.1,
  ``tdd-UL-DL-ConfigurationCommon`` da TS 38.331). Um slot especial ``S`` (símbolos de DL, período de guarda,
  símbolos de UL) é contado como um dos enlaces ou como slot de guarda (``special``): o motor tem granularidade
  de slot, então um slot especial 10:2:2 é aproximado por um slot DL inteiro (padrão) — ver a especificação para a
  contabilidade resultante.

Todo duplex também expõe ``is_fdd`` (um flag explícito em vez do sentinela ``"F"`` de tipo de slot) e ``period()``
(slots após os quais o padrão se repete). :class:`SlotTiming` transforma qualquer duplex em consultas vetorizadas
de "próximo slot válido" para a temporização de HARQ e CSI ciente do TDD (``uplink.md`` §8.2, ``csi_harq_la.md``
§4.3); :func:`attach_duplex` entrega um duplex a todo componente que aceite um (``set_duplex(duplex, link=...)``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from vektorran.core.component import Component, ParamsModel
from vektorran.core.interfaces import SystemInfo
from vektorran.core.registry import register


@register(
    "duplex",
    "fdd",
    summary="FDD: separate DL and UL carriers, both links active in every slot.",
    summary_pt="FDD: portadoras DL e UL separadas, ambos os enlaces ativos em todo slot.",
    references=["3GPP TS 38.104 §5.4 (FDD operating bands)", "3GPP TR 38.913 §7 (UL/DL evaluation)"],
    status="tested",
    author="VektorRAN contributors",
)
class Fdd(Component):
    """Both links in every slot.

    PT-BR: Os dois enlaces em todo slot.
    """

    is_fdd = True

    def period(self) -> int:
        return 1

    def slot_type(self, slot: int) -> str:
        return "F"

    def dl_active(self, slot: int) -> bool:
        return True

    def ul_active(self, slot: int) -> bool:
        return True

    def fractions(self) -> tuple[float, float]:
        """(DL, UL) fraction of slots of each link.

        PT-BR: Fração (DL, UL) de slots de cada enlace.
        """
        return 1.0, 1.0


@register(
    "duplex",
    "tdd",
    summary="TDD slot pattern (e.g. DDDSU): each slot is DL, UL or special; S counted as DL, UL or guard.",
    summary_pt="Padrão de slots TDD (ex.: DDDSU): cada slot é DL, UL ou especial; S contado como DL, UL ou guarda.",
    description=(
        "pattern: string of D/U/S repeated with period len(pattern) slots, aligned at slot 0. special: link that "
        "uses an S slot (slot-level approximation of the DL:GP:UL symbol split)."
    ),
    references=[
        "3GPP TS 38.213 V17 §11.1 (slot configuration, tdd-UL-DL-ConfigurationCommon)",
        "3GPP TS 38.331 TDD-UL-DL-ConfigCommon",
        "ITU-R M.2412-0 §8.4 (evaluation configurations; DDDSU-type TDD frame structures)",
    ],
    status="tested",
    author="VektorRAN contributors",
    examples=[{"pattern": "DDDSU"}, {"pattern": "DDSUU", "special": "guard"}, {"pattern": "DSUUU", "special": "ul"}],
)
class Tdd(Component):
    """Periodic D/U/S pattern.

    PT-BR: Padrão periódico D/U/S.
    """

    is_fdd = False

    class Params(ParamsModel):
        pattern: str = Field(
            "DDDSU",
            min_length=1,
            max_length=80,
            description="Slot pattern of D, U and S.",
            json_schema_extra={"description_pt": "Padrão de slots com D, U e S."},
        )
        special: Literal["dl", "ul", "guard"] = Field(
            "dl", description="Link of an S slot.", json_schema_extra={"description_pt": "Enlace de um slot S."}
        )

        @field_validator("pattern")
        @classmethod
        def _chars(cls, v: str) -> str:
            v = v.upper().replace(" ", "")
            if not v or set(v) - set("DUS"):
                raise ValueError("pattern must contain only D, U and S")
            return v

    params: Params

    def reset(self, info: SystemInfo) -> None:
        super().reset(info)
        pat = self.params.pattern
        sp = self.params.special
        self._dl = np.array([c == "D" or (c == "S" and sp == "dl") for c in pat], dtype=bool)
        self._ul = np.array([c == "U" or (c == "S" and sp == "ul") for c in pat], dtype=bool)

    def period(self) -> int:
        return len(self.params.pattern)

    def slot_type(self, slot: int) -> str:
        pat = self.params.pattern
        return pat[int(slot) % len(pat)]

    def dl_active(self, slot: int) -> bool:
        return bool(self._dl[int(slot) % self._dl.size])

    def ul_active(self, slot: int) -> bool:
        return bool(self._ul[int(slot) % self._ul.size])

    def fractions(self) -> tuple[float, float]:
        return float(self._dl.mean()), float(self._ul.mean())


# ---------------------------------------------------------------------------------------- timing
def is_fdd(duplex: Any) -> bool:
    """True for ``None`` (no duplex = FDD), for a duplex with ``is_fdd = True`` and, for plugins
    without the flag, when the DL and the UL are both active in every slot of one period (or of
    the first 80 slots).

    PT-BR: True para ``None`` (sem duplex = FDD), para um duplex com ``is_fdd = True`` e, para plugins sem o flag,
    quando o DL e o UL estão ambos ativos em todo slot de um período (ou dos primeiros 80 slots).
    """
    if duplex is None:
        return True
    flag = getattr(duplex, "is_fdd", None)
    if flag is not None:
        return bool(flag)
    n = _period(duplex) or 80
    return all(bool(duplex.dl_active(s)) and bool(duplex.ul_active(s)) for s in range(n))


def _period(duplex: Any) -> int | None:
    fn = getattr(duplex, "period", None)
    if not callable(fn):
        return None
    p = int(fn())
    return p if p >= 1 else None


class SlotTiming:
    """Vectorized slot lookups of a duplex: ``next_dl(s)`` / ``next_ul(s)`` = first slot ≥ ``s``
    in which the DL / UL is active (TS 38.213 §9.2.3: K1 must point to a slot with PUCCH;
    TS 38.214 §6.1.2.1: K2 must point to an UL slot), and ``dl_run_start(s)`` = first slot of the
    run of non-DL slots that ends right before ``s`` (used to move a CSI-RS occasion that falls in
    a non-DL slot to the next DL slot). A periodic duplex (``period()``) is tabulated once; a
    duplex without ``period()`` is scanned slot by slot (at most ``max_scan`` slots ahead).

    PT-BR: Consultas vetorizadas de slots de um duplex: ``next_dl(s)`` / ``next_ul(s)`` = primeiro slot ≥ ``s`` em
    que o DL / UL está ativo (TS 38.213 §9.2.3: K1 tem de apontar para um slot com PUCCH; TS 38.214 §6.1.2.1: K2
    tem de apontar para um slot UL), e ``dl_run_start(s)`` = primeiro slot da sequência de slots sem DL que termina
    logo antes de ``s`` (usado para mover uma ocasião de CSI-RS que cai num slot sem DL para o próximo slot DL). Um
    duplex periódico (``period()``) é tabelado uma vez; um duplex sem ``period()`` é varrido slot a slot (no
    máximo ``max_scan`` slots à frente).
    """

    def __init__(self, duplex: Any, max_scan: int = 640):
        self.duplex = duplex
        self.fdd = is_fdd(duplex)
        self.max_scan = int(max_scan)
        self.P = 1 if self.fdd else _period(duplex)
        if self.P is None:
            return
        P = self.P
        dl = np.array([self.fdd or bool(duplex.dl_active(s)) for s in range(P)], dtype=bool)
        ul = np.array([self.fdd or bool(duplex.ul_active(s)) for s in range(P)], dtype=bool)
        if not dl.any() or not ul.any():
            raise ValueError("duplex pattern needs at least one DL and one UL slot for HARQ/CSI timing")
        self.dl, self.ul = dl, ul
        self._nxt_dl = self._next_offsets(dl)
        self._nxt_ul = self._next_offsets(ul)
        # number of consecutive non-DL slots right before each residue
        # PT: número de slots consecutivos sem DL logo antes de cada resíduo
        back = np.zeros(P, dtype=np.int64)
        for r in range(P):
            k = 0
            while k < P and not dl[(r - 1 - k) % P]:
                k += 1
            back[r] = k
        self._back_dl = back

    @staticmethod
    def _next_offsets(ok: np.ndarray) -> np.ndarray:
        P = ok.size
        out = np.zeros(P, dtype=np.int64)
        for r in range(P):
            d = 0
            while not ok[(r + d) % P]:
                d += 1
            out[r] = d
        return out

    def _scan(self, s: np.ndarray, fn: Any) -> np.ndarray:
        out = np.empty(s.shape, dtype=np.int64)
        for i, v in np.ndenumerate(s):
            t = int(v)
            for _ in range(self.max_scan):
                if fn(t):
                    break
                t += 1
            else:
                raise ValueError(f"no valid slot within {self.max_scan} slots after slot {int(v)}")
            out[i] = t
        return out

    def next_dl(self, s: Any) -> np.ndarray:
        """First DL-active slot ≥ ``s`` (element-wise).

        PT-BR: Primeiro slot com DL ativo ≥ ``s`` (elemento a elemento).
        """
        s = np.asarray(s, dtype=np.int64)
        if self.fdd:
            return s.copy()
        if self.P is None:
            return self._scan(s, self.duplex.dl_active)
        return s + self._nxt_dl[s % self.P]

    def next_ul(self, s: Any) -> np.ndarray:
        """First UL-active slot ≥ ``s`` (element-wise).

        PT-BR: Primeiro slot com UL ativo ≥ ``s`` (elemento a elemento).
        """
        s = np.asarray(s, dtype=np.int64)
        if self.fdd:
            return s.copy()
        if self.P is None:
            return self._scan(s, self.duplex.ul_active)
        return s + self._nxt_ul[s % self.P]

    def dl_active(self, slot: int) -> bool:
        if self.fdd:
            return True
        if self.P is None:
            return bool(self.duplex.dl_active(slot))
        return bool(self.dl[int(slot) % self.P])

    def dl_run_start(self, slot: int) -> int:
        """First slot of the run of non-DL slots right before ``slot`` (``slot`` itself if the
        previous slot is a DL slot).

        PT-BR: Primeiro slot da sequência de slots sem DL logo antes de ``slot`` (o próprio ``slot`` se o slot anterior
        for de DL).
        """
        slot = int(slot)
        if self.fdd:
            return slot
        if self.P is None:
            t = slot
            while t > 0 and t > slot - self.max_scan and not self.duplex.dl_active(t - 1):
                t -= 1
            return t
        return slot - int(self._back_dl[slot % self.P])


def attach_duplex(components: Iterable[Any], duplex: Any, link: Literal["dl", "ul"] = "dl") -> None:
    """Hand ``duplex`` to every component that implements ``set_duplex(duplex, link=...)``
    (HARQ and CSI models with TDD-aware timing). Call after ``reset``: ``reset`` restores the
    duplex-free (FDD) timing.

    PT-BR: Entrega ``duplex`` a todo componente que implemente ``set_duplex(duplex, link=...)`` (modelos de HARQ e de
    CSI com temporização ciente do TDD). Chamar após o ``reset``: o ``reset`` restaura a temporização sem duplex
    (FDD).
    """
    seen: set[int] = set()
    for c in components:
        if c is None or id(c) in seen:
            continue
        seen.add(id(c))
        fn = getattr(c, "set_duplex", None)
        if callable(fn):
            fn(duplex, link=link)
