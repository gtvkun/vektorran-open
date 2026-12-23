"""Per-UE FIFO packet queue in struct-of-arrays form (``traffic_qos.md`` §2).

Layout
------
Ring buffers ``[U, Q]`` (Q grows ×2 when needed) hold one entry per packet:
``size`` (bits), ``rem`` (bits not yet handed to a TB), ``infl`` (bits in flight in HARQ),
``dlv`` (bits ACKed), ``arr_slot``, ``arr_t``, ``ddl_slot`` (discard deadline, ``-1`` none),
``tag`` (e.g. FTP file / video frame), ``done``, ``lost`` (+ loss reason). ``head[U]`` is the
oldest unfinished entry and ``count[U]`` the number of entries from it. Entries are finalized
out of order (a later TB may be ACKed before a retransmitted earlier one) and released when the
ring head passes them.

Data handed to a TB (``pull``) is recorded as *segments* ``(tb, ue, entry, bits)`` in flat
growable arrays — RLC segmentation, TS 38.322: a TB may carry the tail of one packet and the
head of the next. ``delivered`` / ``lost`` / ``requeue`` act on all segments of the given TB
ids. Requeued bits return to their original entries, i.e. to the head of the FIFO with their
original arrival time (the next data to send is always the first entry with ``rem > 0``).

Accounting (bits): ``arrived = delivered + dropped + queued + in_flight`` at all times.
Packet delay = ``(slot_delivered − arr_slot + 1)·slot_s`` (the "+1" counts the end of the slot).
Deadline drops (PDCP discard timer, TS 38.323 §5.2.2.2, modelled at the gNB) remove only packets
that are entirely in the queue (never partially sent).
Full-buffer UEs (flag) have infinite backlog and no delay statistics.

ARQ (RLC AM, TS 38.322 §5.3.2) — used by the ``rlc_am`` wrapper: :meth:`PacketQueue.arq_hold`
keeps the segments of HARQ-failed TBs (instead of dropping them) as *held* segments (``rdy``
= slot from which they may be resent, ``nrtx`` = RLC retransmissions so far). From that slot
they are offered first by :meth:`PacketQueue.pull` (retransmissions before new data, TS 38.322
§5.3.1) and count in :meth:`buffer_bits` / HOL delay; until then they count as in flight.
A segment whose data would exceed ``max_retx`` retransmissions is lost (reason ``"rlc"``).

PT-BR: Fila FIFO de pacotes por UE em forma struct-of-arrays (``traffic_qos.md`` §2).

Layout: ring buffers ``[U, Q]`` (Q cresce ×2 quando necessário) guardam uma entrada por pacote: ``size``
(bits), ``rem`` (bits ainda não entregues a um TB), ``infl`` (bits em trânsito no HARQ), ``dlv`` (bits com ACK),
``arr_slot``, ``arr_t``, ``ddl_slot`` (prazo de descarte, ``-1`` nenhum), ``tag`` (p.ex. arquivo FTP / quadro
de vídeo), ``done``, ``lost`` (+ motivo da perda). ``head[U]`` é a entrada não finalizada mais antiga e
``count[U]`` o número de entradas a partir dela. As entradas são finalizadas fora de ordem (um TB posterior pode
receber ACK antes de um anterior retransmitido) e liberadas quando a cabeça do anel passa por elas.

Os dados entregues a um TB (``pull``) são registrados como *segmentos* ``(tb, ue, entry, bits)`` em arrays
planos expansíveis — segmentação RLC, TS 38.322: um TB pode carregar o fim de um pacote e o começo do próximo.
``delivered`` / ``lost`` / ``requeue`` agem sobre todos os segmentos dos ids de TB dados. Os bits reenfileirados
voltam às suas entradas originais, isto é, para a cabeça da FIFO com o seu instante de chegada original (o
próximo dado a enviar é sempre a primeira entrada com ``rem > 0``).

Contabilidade (bits): ``arrived = delivered + dropped + queued + in_flight`` o tempo todo. Atraso de pacote =
``(slot_delivered − arr_slot + 1)·slot_s`` (o "+1" conta o fim do slot). Descartes por prazo (discard timer do
PDCP, TS 38.323 §5.2.2.2, modelado no gNB) removem só pacotes que estão inteiramente na fila (nunca enviados
parcialmente). UEs full-buffer (flag) têm backlog infinito e nenhuma estatística de atraso.

ARQ (RLC AM, TS 38.322 §5.3.2) — usado pelo wrapper ``rlc_am``: :meth:`PacketQueue.arq_hold` guarda os
segmentos de TBs que falharam no HARQ (em vez de descartá-los) como segmentos *retidos* (``rdy`` = slot a partir
do qual podem ser reenviados, ``nrtx`` = retransmissões RLC até agora). A partir desse slot eles são oferecidos
primeiro por :meth:`PacketQueue.pull` (retransmissões antes de dados novos, TS 38.322 §5.3.1) e contam em
:meth:`buffer_bits` / atraso HOL; até lá contam como em trânsito. Um segmento cujos dados excederiam
``max_retx`` retransmissões é perdido (motivo ``"rlc"``).
"""

from __future__ import annotations

import numpy as np

REASONS: tuple[str, ...] = ("deadline", "overflow", "harq", "rlc", "other")
_R = {r: i for i, r in enumerate(REASONS)}


class _Grow:
    """Flat growable column store.

    PT-BR: Armazenamento plano e expansível por colunas.
    """

    def __init__(self, dtypes: dict[str, type], cap: int = 256):
        self.n = 0
        self.cols: dict[str, np.ndarray] = {k: np.zeros(cap, dtype=d) for k, d in dtypes.items()}

    def append(self, **vals: np.ndarray) -> None:
        m = len(next(iter(vals.values())))
        if self.n + m > len(next(iter(self.cols.values()))):
            new = max(2 * (self.n + m), 256)
            for k, a in self.cols.items():
                b = np.zeros(new, dtype=a.dtype)
                b[: self.n] = a[: self.n]
                self.cols[k] = b
        for k, v in vals.items():
            self.cols[k][self.n : self.n + m] = v
        self.n += m

    def __getitem__(self, k: str) -> np.ndarray:
        return self.cols[k][: self.n]

    def keep(self, mask: np.ndarray) -> None:
        m = int(mask.sum())
        for a in self.cols.values():
            a[:m] = a[: self.n][mask]
        self.n = m


class PacketQueue:
    """FIFO packet queues of ``n_ue`` UEs (see module docstring).

    PT-BR: Filas FIFO de pacotes de ``n_ue`` UEs (ver a docstring do módulo).
    """

    def __init__(
        self,
        n_ue: int,
        slot_s: float,
        capacity: int = 64,
        pdb_s: np.ndarray | None = None,
        full_buffer: np.ndarray | None = None,
        n_hist_bins: int = 64,
        hist_range_s: tuple[float, float] = (1e-4, 10.0),
    ):
        self.n_ue, self.slot_s = int(n_ue), float(slot_s)
        self.cap = int(capacity)
        sh = (self.n_ue, self.cap)
        self.size = np.zeros(sh)
        self.rem = np.zeros(sh)
        self.infl = np.zeros(sh)
        self.dlv = np.zeros(sh)
        self.arr_slot = np.zeros(sh, dtype=np.int64)
        self.arr_t = np.zeros(sh)
        self.ddl_slot = np.full(sh, -1, dtype=np.int64)
        self.tag = np.zeros(sh, dtype=np.int64)
        self.done = np.zeros(sh, dtype=bool)
        self.lost = np.zeros(sh, dtype=bool)
        self.lost_reason = np.zeros(sh, dtype=np.int8)
        self.head = np.zeros(self.n_ue, dtype=np.int64)
        self.count = np.zeros(self.n_ue, dtype=np.int64)
        self.full_buffer = np.zeros(self.n_ue, bool) if full_buffer is None else np.asarray(full_buffer, bool)
        self.pdb_s = np.full(self.n_ue, np.inf) if pdb_s is None else np.asarray(pdb_s, dtype=float)
        # segments in flight
        # ``rdy`` = -1: attached to TB ``tb``; >= 0: held for ARQ, ready from slot ``rdy`` (``tb`` = -1)
        # PT: segmentos em trânsito; ``rdy`` = -1: ligado ao TB ``tb``; >= 0: retido para ARQ, pronto a partir do slot
        # ``rdy`` (``tb`` = -1)
        self.seg = _Grow(
            {
                "tb": np.int64,
                "ue": np.int64,
                "q": np.int64,
                "bits": np.float64,
                "slot": np.int64,
                "rdy": np.int64,
                "nrtx": np.int64,
            }
        )
        # ARQ (RLC AM) state
        # PT: estado do ARQ (RLC AM)
        self.now = 0
        self.held_bits = np.zeros(self.n_ue)  # bits of held segments (ready or not)
        # PT: bits dos segmentos retidos (prontos ou não)
        self.held_ready_bits = np.zeros(self.n_ue)  # ... of which ready at slot ``now``
        # PT: ... dos quais prontos no slot ``now``
        self.rlc_retx_bits = np.zeros(self.n_ue)  # bits scheduled for RLC retransmission
        # PT: bits programados para retransmissão RLC
        self.rlc_retx_segments = np.zeros(self.n_ue, dtype=np.int64)
        # cumulative counters [U]
        # PT: contadores acumulados [U]
        z = np.zeros(self.n_ue)
        self.arrived_bits = np.where(self.full_buffer, np.inf, 0.0)
        self.delivered_bits = z.copy()
        self.dropped_bits = np.zeros((self.n_ue, len(REASONS)))
        self.queued_bits = np.where(self.full_buffer, np.inf, 0.0)
        self.inflight_bits = z.copy()
        self.arrived_pkts = np.zeros(self.n_ue, dtype=np.int64)
        self.delivered_pkts = np.zeros(self.n_ue, dtype=np.int64)
        self.dropped_pkts = np.zeros((self.n_ue, len(REASONS)), dtype=np.int64)
        self.delay_sum_s = z.copy()
        self.delay_sumsq_s = z.copy()
        self.pdb_violations = np.zeros(self.n_ue, dtype=np.int64)
        self.bits_within_pdb = z.copy()
        self.hist_edges_s = np.geomspace(hist_range_s[0], hist_range_s[1], n_hist_bins + 1)
        self.delay_hist = np.zeros((self.n_ue, n_hist_bins), dtype=np.int64)
        # per delivered packet records
        # PT: registros por pacote entregue
        self.rec = _Grow(
            {"ue": np.int64, "delay_s": np.float64, "bits": np.float64, "arr_t": np.float64, "tag": np.int64}
        )

    # ------------------------------------------------------------------ ring helpers / auxiliares do anel
    def _window(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ring indices [R, W] in FIFO order and validity mask for the given UE rows.

        PT-BR: Índices do anel [R, W] em ordem FIFO e máscara de validade para as linhas de UE dadas.
        """
        w = int(self.count[rows].max()) if rows.size else 0
        j = np.arange(w)
        idx = (self.head[rows, None] + j[None, :]) % self.cap
        return idx, j[None, :] < self.count[rows, None]

    def _grow(self, need: int) -> None:
        new = self.cap
        while new < need:
            new *= 2
        if new == self.cap:
            return
        rows = np.arange(self.n_ue)
        idx = (self.head[:, None] + np.arange(self.cap)[None, :]) % self.cap
        for name in (
            "size",
            "rem",
            "infl",
            "dlv",
            "arr_slot",
            "arr_t",
            "ddl_slot",
            "tag",
            "done",
            "lost",
            "lost_reason",
        ):
            old = getattr(self, name)
            fill = -1 if name == "ddl_slot" else 0
            arr = np.full((self.n_ue, new), fill, dtype=old.dtype)
            arr[:, : self.cap] = old[rows[:, None], idx]
            setattr(self, name, arr)
        q = self.seg["q"]
        ue = self.seg["ue"]
        ok = q >= 0
        q[ok] = (q[ok] - self.head[ue[ok]]) % self.cap
        self.head[:] = 0
        self.cap = new

    def _advance(self, rows: np.ndarray) -> None:
        rows = rows[self.count[rows] > 0]
        if rows.size == 0:
            return
        idx, valid = self._window(rows)
        d = self.done[rows[:, None], idx] & valid
        n = np.cumprod(d, axis=1).sum(axis=1)
        self.head[rows] = (self.head[rows] + n) % self.cap
        self.count[rows] -= n

    # ------------------------------------------------------------------ arrivals / drops / chegadas / descartes
    def push(
        self,
        ue: np.ndarray,
        t_s: np.ndarray,
        size_bits: np.ndarray,
        ddl_slot: np.ndarray,
        tag: np.ndarray | None = None,
        max_queue_bits: np.ndarray | None = None,
    ) -> None:
        """Append packets (any order; sorted by (ue, t) here). Tail-drop on overflow.

        PT-BR: Acrescenta pacotes (em qualquer ordem; ordenados aqui por (ue, t)). Descarte na cauda em overflow.
        """
        ue = np.asarray(ue, dtype=np.int64)
        if ue.size == 0:
            return
        t_s = np.asarray(t_s, dtype=float)
        o = np.lexsort((t_s, ue))
        ue, t_s = ue[o], t_s[o]
        size = np.asarray(size_bits, dtype=float)[o]
        ddl = np.broadcast_to(np.asarray(ddl_slot, dtype=np.int64), o.shape)[o]
        tg = np.zeros(ue.size, np.int64) if tag is None else np.asarray(tag, dtype=np.int64)[o]
        fb = self.full_buffer[ue]
        if fb.any():  # full-buffer UEs ignore arrivals / PT: UEs full-buffer ignoram chegadas
            keep = ~fb
            ue, t_s, size, ddl, tg = ue[keep], t_s[keep], size[keep], ddl[keep], tg[keep]
            if ue.size == 0:
                return
        np.add.at(self.arrived_bits, ue, size)
        np.add.at(self.arrived_pkts, ue, 1)
        first = np.r_[True, ue[1:] != ue[:-1]]
        start = np.flatnonzero(first)
        grp = np.cumsum(first) - 1
        if max_queue_bits is not None:
            mq = np.asarray(max_queue_bits, dtype=float)[ue]
            cs = np.cumsum(size)
            base = (cs - size)[start][grp]
            fits = self.queued_bits[ue] + (cs - base) <= mq + 1e-9
            if not fits.all():
                bad = ~fits
                np.add.at(self.dropped_bits[:, _R["overflow"]], ue[bad], size[bad])
                np.add.at(self.dropped_pkts[:, _R["overflow"]], ue[bad], 1)
                ue, t_s, size, ddl, tg = ue[fits], t_s[fits], size[fits], ddl[fits], tg[fits]
                if ue.size == 0:
                    return
                first = np.r_[True, ue[1:] != ue[:-1]]
                start = np.flatnonzero(first)
                grp = np.cumsum(first) - 1
        rank = np.arange(ue.size) - start[grp]
        n_new = np.bincount(ue, minlength=self.n_ue)
        need = int(np.max(self.count + n_new))
        if need > self.cap:
            self._grow(need)
        pos = (self.head[ue] + self.count[ue] + rank) % self.cap
        self.size[ue, pos] = size
        self.rem[ue, pos] = size
        self.infl[ue, pos] = 0.0
        self.dlv[ue, pos] = 0.0
        self.arr_t[ue, pos] = t_s
        self.arr_slot[ue, pos] = np.floor(t_s / self.slot_s + 1e-9).astype(np.int64)
        self.ddl_slot[ue, pos] = ddl
        self.tag[ue, pos] = tg
        self.done[ue, pos] = False
        self.lost[ue, pos] = False
        self.lost_reason[ue, pos] = 0
        self.count += n_new
        np.add.at(self.queued_bits, ue, size)

    def drop_expired(self, slot: int) -> int:
        """Discard packets entirely in the queue whose deadline passed (``slot > ddl_slot``).
        Also advances the ARQ clock (:meth:`tick`).

        PT-BR: Descarta pacotes inteiramente na fila cujo prazo passou (``slot > ddl_slot``). Também avança o relógio do
        ARQ
        (:meth:`tick`).
        """
        self.tick(slot)
        rows = np.flatnonzero((self.count > 0) & ~self.full_buffer)
        if rows.size == 0:
            return 0
        idx, valid = self._window(rows)
        r = rows[:, None]
        m = (
            valid
            & ~self.done[r, idx]
            & (self.ddl_slot[r, idx] >= 0)
            & (self.ddl_slot[r, idx] < slot)
            & (self.infl[r, idx] == 0)
            & (self.dlv[r, idx] == 0)
            & (self.rem[r, idx] >= self.size[r, idx])
        )
        if not m.any():
            return 0
        i, j = np.nonzero(m)
        u, q = rows[i], idx[i, j]
        b = self.size[u, q]
        self.done[u, q] = True
        self.lost[u, q] = True
        self.lost_reason[u, q] = _R["deadline"]
        self.rem[u, q] = 0.0
        np.add.at(self.queued_bits, u, -b)
        np.add.at(self.dropped_bits[:, _R["deadline"]], u, b)
        np.add.at(self.dropped_pkts[:, _R["deadline"]], u, 1)
        np.add.at(self.pdb_violations, u, 1)
        self._advance(np.unique(u))
        return int(u.size)

    # ------------------------------------------------------------------ views / visões
    def buffer_bits(self) -> np.ndarray:
        """Bits ready to be sent: new data + held ARQ data that is ready.

        PT-BR: Bits prontos para envio: dados novos + dados ARQ retidos que estão prontos.
        """
        if self.held_bits.any():
            return self.queued_bits + self.held_ready_bits
        return self.queued_bits

    def _head_arrival(self) -> tuple[np.ndarray, np.ndarray]:
        """[U] arrival slot of the first entry with unsent bits, and whether one exists.

        PT-BR: [U] slot de chegada da primeira entrada com bits não enviados, e se ela existe.
        """
        has = np.zeros(self.n_ue, dtype=bool)
        arr = np.zeros(self.n_ue, dtype=np.int64)
        rows = np.flatnonzero((self.count > 0) & ~self.full_buffer & (self.queued_bits > 0))
        if rows.size:
            idx, valid = self._window(rows)
            pend = (self.rem[rows[:, None], idx] > 0) & valid
            h = pend.any(axis=1)
            first = np.argmax(pend, axis=1)
            has[rows] = h
            arr[rows] = self.arr_slot[rows, idx[np.arange(rows.size), first]]
        if self.held_ready_bits.any():  # ready ARQ data is older than (or as old as) the new data
            # PT: dados ARQ prontos são mais antigos que (ou tão antigos quanto) os dados novos
            h = self._held_ready()
            if h.size:
                u, q = self.seg["ue"][h], self.seg["q"][h]
                a = self.arr_slot[u, q]
                big = np.iinfo(np.int64).max
                m = np.full(self.n_ue, big)
                np.minimum.at(m, u, a)
                m = np.where(has, np.minimum(m, arr), m)
                hh = m < big
                arr = np.where(hh, m, arr)
                has = has | hh
        return arr, has

    def hol_delay_s(self, slot: int) -> np.ndarray:
        arr, has = self._head_arrival()
        return np.where(has, np.maximum(slot - arr, 0) * self.slot_s, 0.0)

    def deadline_remaining_s(self, slot: int) -> np.ndarray:
        arr, has = self._head_arrival()
        hol = np.maximum(slot - arr, 0) * self.slot_s
        return np.where(has, self.pdb_s - hol, np.inf)

    # ------------------------------------------------------------------ TB interaction / interação com TBs
    def pull(self, bits: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        """Move up to ``bits`` [U] from each queue head into TB ``tb_id`` [U]; return bits taken.

        PT-BR: Move até ``bits`` [U] da cabeça de cada fila para o TB ``tb_id`` [U]; devolve os bits levados.
        """
        # whole bits only: keeps every counter an exact integer (no floating-point drift)
        # PT: só bits inteiros: mantém todo contador como inteiro exato (sem deriva de ponto flutuante)
        req = np.floor(np.maximum(np.nan_to_num(np.asarray(bits, dtype=float), posinf=0.0), 0.0))
        tb_id = np.asarray(tb_id, dtype=np.int64)
        out = np.zeros(self.n_ue)
        if self.held_ready_bits.any():
            got = self._pull_held(req, slot, tb_id)
            out += got
            req = req - got
        fb = np.flatnonzero((req > 0) & self.full_buffer)
        if fb.size:
            out[fb] = req[fb]
            self.inflight_bits[fb] += req[fb]
            self.seg.append(
                tb=tb_id[fb],
                ue=fb,
                q=np.full(fb.size, -1),
                bits=req[fb],
                slot=np.full(fb.size, slot),
                rdy=np.full(fb.size, -1),
                nrtx=np.zeros(fb.size, np.int64),
            )
        rows = np.flatnonzero((req > 0) & ~self.full_buffer & (self.queued_bits > 0))
        if rows.size == 0:
            return out
        idx, valid = self._window(rows)
        r = rows[:, None]
        rem = np.where(valid, self.rem[r, idx], 0.0)
        before = np.cumsum(rem, axis=1) - rem
        take = np.clip(req[rows, None] - before, 0.0, rem)
        i, j = np.nonzero(take > 0)
        if i.size == 0:
            return out
        u, q, b = rows[i], idx[i, j], take[i, j]
        self.rem[u, q] -= b
        self.infl[u, q] += b
        got = np.bincount(i, weights=b, minlength=rows.size)
        out[rows] += got
        self.queued_bits[rows] -= got
        self.inflight_bits[rows] += got
        self.seg.append(
            tb=tb_id[u],
            ue=u,
            q=q,
            bits=b,
            slot=np.full(u.size, slot),
            rdy=np.full(u.size, -1),
            nrtx=np.zeros(u.size, np.int64),
        )
        return out

    def _segments(self, ue: np.ndarray, tb_id: np.ndarray) -> np.ndarray:
        if self.seg.n == 0 or np.size(tb_id) == 0:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(np.isin(self.seg["tb"], np.asarray(tb_id, dtype=np.int64)))

    def _finish(self, sel: np.ndarray, slot: int, seg_slot: np.ndarray | None = None) -> None:
        """Finalize packets touched by segments ``sel``; drop the segments. ``seg_slot`` [len(sel)]
        optional completion slot per segment (a packet ends at the latest of its segments).

        PT-BR: Finaliza os pacotes tocados pelos segmentos ``sel``; descarta os segmentos. ``seg_slot`` [len(sel)] slot
        de
        conclusão opcional por segmento (um pacote termina no mais tardio dos seus segmentos).
        """
        ue, q = self.seg["ue"][sel], self.seg["q"][sel]
        end_slot = None if seg_slot is None else np.asarray(seg_slot, dtype=np.int64)[q >= 0]
        keep = np.ones(self.seg.n, dtype=bool)
        keep[sel] = False
        ok = q >= 0
        ue, q = ue[ok], q[ok]
        if ue.size:
            key, inv = np.unique(ue * self.cap + q, return_inverse=True)
            u, p = key // self.cap, key % self.cap
            pkt_end = None
            if end_slot is not None:
                pkt_end = np.full(key.size, np.iinfo(np.int64).min)
                np.maximum.at(pkt_end, inv.ravel(), end_slot)
            fin = ~self.done[u, p] & (self.rem[u, p] <= 0) & (self.infl[u, p] <= 1e-9)
            u, p = u[fin], p[fin]
            if pkt_end is not None:
                pkt_end = pkt_end[fin]
            if u.size:
                self.done[u, p] = True
                ls = self.lost[u, p]
                lu, lr = u[ls], self.lost_reason[u[ls], p[ls]]
                np.add.at(self.dropped_pkts, (lu, lr), 1)
                du, dp = u[~ls], p[~ls]
                if du.size:
                    done_slot = slot if pkt_end is None else pkt_end[~ls]
                    delay = (done_slot - self.arr_slot[du, dp] + 1) * self.slot_s
                    sz = self.size[du, dp]
                    np.add.at(self.delivered_pkts, du, 1)
                    np.add.at(self.delay_sum_s, du, delay)
                    np.add.at(self.delay_sumsq_s, du, delay * delay)
                    late = delay > self.pdb_s[du] + 1e-12
                    np.add.at(self.pdb_violations, du[late], 1)
                    np.add.at(self.bits_within_pdb, du[~late], sz[~late])
                    nb = self.delay_hist.shape[1]
                    b = np.clip(np.searchsorted(self.hist_edges_s, delay, side="right") - 1, 0, nb - 1)
                    np.add.at(self.delay_hist, (du, b), 1)
                    self.rec.append(ue=du, delay_s=delay, bits=sz, arr_t=self.arr_t[du, dp], tag=self.tag[du, dp])
                self._advance(np.unique(u))
        self.seg.keep(keep)

    def delivered(
        self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, tx_slot: np.ndarray | None = None
    ) -> None:
        """ACK of TBs ``tb_id`` [K]. With ``tx_slot`` [K] (slot of the successful transmission)
        the packet delay ends at that slot instead of the feedback slot ``slot``.

        PT-BR: ACK dos TBs ``tb_id`` [K]. Com ``tx_slot`` [K] (slot da transmissão bem-sucedida) o atraso do pacote
        termina
        nesse slot em vez do slot de feedback ``slot``.
        """
        sel = self._segments(ue, tb_id)
        if sel.size == 0:
            return
        seg_slot = None
        if tx_slot is not None:
            ts = np.asarray(tx_slot, dtype=np.int64)
            tb = np.asarray(tb_id, dtype=np.int64)
            order = np.argsort(tb, kind="stable")
            pos = np.searchsorted(tb[order], self.seg["tb"][sel])
            seg_slot = ts[order][np.minimum(pos, tb.size - 1)]
        u, q, b = self.seg["ue"][sel], self.seg["q"][sel], self.seg["bits"][sel]
        np.add.at(self.inflight_bits, u, -b)
        ok = q >= 0
        fbu = ~ok
        np.add.at(self.delivered_bits, u[fbu], b[fbu])
        u, q, b = u[ok], q[ok], b[ok]
        np.add.at(self.infl, (u, q), -b)
        ls = self.lost[u, q]
        # bits of an already-lost packet are useless: counted as dropped with the packet's reason
        # PT: bits de um pacote já perdido são inúteis: contados como descartados com o motivo do pacote
        np.add.at(self.dropped_bits, (u[ls], self.lost_reason[u[ls], q[ls]]), b[ls])
        np.add.at(self.dlv, (u[~ls], q[~ls]), b[~ls])
        np.add.at(self.delivered_bits, u[~ls], b[~ls])
        self._finish(sel, slot, seg_slot)

    def lost_tb(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int, reason: str) -> None:
        """Data of the TBs is lost; the rest of every affected packet is dropped as well.

        PT-BR: Os dados dos TBs são perdidos; o resto de todo pacote afetado também é descartado.
        """
        sel = self._segments(ue, tb_id)
        if sel.size == 0:
            return
        u, b = self.seg["ue"][sel], self.seg["bits"][sel]
        np.add.at(self.inflight_bits, u, -b)
        self._lose(sel, _R.get(reason, _R["other"]), slot)

    def _lose(self, sel: np.ndarray, code: int, slot: int) -> None:
        """Drop segments ``sel`` (already removed from the in-flight/held counters) and the
        unsent rest of their packets.

        PT-BR: Descarta os segmentos ``sel`` (já removidos dos contadores em trânsito/retidos) e o resto não enviado dos
        seus
        pacotes.
        """
        u, q, b = self.seg["ue"][sel], self.seg["q"][sel], self.seg["bits"][sel]
        np.add.at(self.dropped_bits[:, code], u, b)
        ok = q >= 0
        u, q, b = u[ok], q[ok], b[ok]
        np.add.at(self.infl, (u, q), -b)
        newly = ~self.lost[u, q]
        self.lost_reason[u[newly], q[newly]] = code
        self.lost[u, q] = True
        # discard the unsent remainder of the affected packets
        # PT: descarta o restante não enviado dos pacotes afetados
        key = np.unique(u * self.cap + q)
        pu, pq = key // self.cap, key % self.cap
        r = self.rem[pu, pq]
        np.add.at(self.queued_bits, pu, -r)
        np.add.at(self.dropped_bits, (pu, self.lost_reason[pu, pq]), r)
        self.rem[pu, pq] = 0.0
        self._finish(sel, slot)

    # ------------------------------------------------------------------ ARQ (RLC AM)
    def tick(self, slot: int) -> None:
        """Set the current slot (ready state of held ARQ segments).

        PT-BR: Define o slot atual (estado de prontidão dos segmentos ARQ retidos).
        """
        self.now = int(slot)
        self.held_ready_bits = np.zeros(self.n_ue)
        if self.held_bits.any():
            h = self._held_ready()
            np.add.at(self.held_ready_bits, self.seg["ue"][h], self.seg["bits"][h])

    def _held_ready(self) -> np.ndarray:
        rdy = self.seg["rdy"]
        return np.flatnonzero((rdy >= 0) & (rdy <= self.now))

    def arq_hold(
        self, ue: np.ndarray, tb_id: np.ndarray, slot: int, ready_slot: int, max_retx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """HARQ failure of TBs ``tb_id`` under RLC AM: their segments are held for retransmission
        from ``ready_slot``; segments already retransmitted ``max_retx`` times are lost (reason
        ``"rlc"``, the rest of the packet with them). Returns per-UE ``(held_bits, lost_bits)``.

        PT-BR: Falha de HARQ dos TBs ``tb_id`` sob RLC AM: seus segmentos ficam retidos para retransmissão a partir de
        ``ready_slot``; segmentos já retransmitidos ``max_retx`` vezes são perdidos (motivo ``"rlc"``, junto com o
        resto do pacote). Devolve por UE ``(held_bits, lost_bits)``.
        """
        held = np.zeros(self.n_ue)
        gone = np.zeros(self.n_ue)
        sel = self._segments(ue, tb_id)
        if sel.size == 0:
            return held, gone
        u, q, b = self.seg["ue"][sel], self.seg["q"][sel], self.seg["bits"][sel]
        np.add.at(self.inflight_bits, u, -b)
        n = self.seg["nrtx"][sel] + 1
        fb = q < 0  # full-buffer data is synthetic: nothing to retransmit
        # PT: dados full-buffer são sintéticos: nada a retransmitir
        out = (n > max_retx) | fb
        k = sel[~out]
        if k.size:
            self.seg.cols["tb"][k] = -1
            self.seg.cols["rdy"][k] = max(int(ready_slot), int(slot) + 1)
            self.seg.cols["nrtx"][k] = n[~out]
            np.add.at(held, u[~out], b[~out])
            self.held_bits += held
            self.rlc_retx_bits += held
            np.add.at(self.rlc_retx_segments, u[~out], 1)
        if out.any():
            np.add.at(gone, u[out], b[out])
            self._lose(sel[out], _R["rlc"], slot)
            if fb.any():  # full-buffer losses keep the HARQ reason / PT: perdas full-buffer mantêm o motivo HARQ
                np.add.at(self.dropped_bits[:, _R["rlc"]], u[fb], -b[fb])
                np.add.at(self.dropped_bits[:, _R["harq"]], u[fb], b[fb])
        return held, gone

    def _pull_held(self, req: np.ndarray, slot: int, tb_id: np.ndarray) -> np.ndarray:
        """Serve ready held segments first (FIFO by packet), re-tagging them to ``tb_id``.

        PT-BR: Serve primeiro os segmentos retidos prontos (FIFO por pacote), reetiquetando-os para ``tb_id``.
        """
        got = np.zeros(self.n_ue)
        h = self._held_ready()
        h = h[req[self.seg["ue"][h]] > 0]
        if h.size == 0:
            return got
        u, q = self.seg["ue"][h], self.seg["q"][h]
        pos = (q - self.head[u]) % self.cap
        o = np.lexsort((pos, u))
        h, u = h[o], u[o]
        b = self.seg["bits"][h]
        cs = np.cumsum(b)
        first = np.r_[True, u[1:] != u[:-1]]
        start = np.flatnonzero(first)
        grp = np.cumsum(first) - 1
        before = cs - b - (cs - b)[start][grp]
        take = np.clip(req[u] - before, 0.0, b)
        t = take > 0
        h, u, b, take = h[t], u[t], b[t], take[t]
        if h.size == 0:
            return got
        whole = take >= b
        c = self.seg.cols
        hw = h[whole]
        c["tb"][hw] = tb_id[u[whole]]
        c["rdy"][hw] = -1
        c["slot"][hw] = slot
        hp = h[~whole]
        if hp.size:  # split: the taken part goes into the TB, the rest stays held
            # PT: divisão: a parte levada vai para o TB, o resto continua retido
            up, tp = u[~whole], take[~whole]
            q_p, n_p = c["q"][hp].copy(), c["nrtx"][hp].copy()
            c["bits"][hp] -= tp
            self.seg.append(
                tb=tb_id[up], ue=up, q=q_p, bits=tp, slot=np.full(hp.size, slot), rdy=np.full(hp.size, -1), nrtx=n_p
            )
        np.add.at(got, u, take)
        self.held_bits -= got
        self.held_ready_bits -= got
        self.inflight_bits += got
        return got

    def requeue(self, ue: np.ndarray, tb_id: np.ndarray, bits: np.ndarray, slot: int) -> None:
        """Return the TBs' data to their packets (head of the FIFO, original arrival time).

        PT-BR: Devolve os dados dos TBs aos seus pacotes (cabeça da FIFO, instante de chegada original).
        """
        sel = self._segments(ue, tb_id)
        if sel.size == 0:
            return
        u, q, b = self.seg["ue"][sel], self.seg["q"][sel], self.seg["bits"][sel]
        np.add.at(self.inflight_bits, u, -b)
        ok = q >= 0
        u, q, b = u[ok], q[ok], b[ok]
        np.add.at(self.infl, (u, q), -b)
        lost = self.lost[u, q]
        # data of packets already lost is not resent
        # PT: dados de pacotes já perdidos não são reenviados
        np.add.at(self.dropped_bits, (u[lost], self.lost_reason[u[lost], q[lost]]), b[lost])
        np.add.at(self.rem, (u[~lost], q[~lost]), b[~lost])
        np.add.at(self.queued_bits, u[~lost], b[~lost])
        self._finish(sel, slot)

    # ------------------------------------------------------------------ statistics / estatísticas
    def delay_quantile_s(self, q: float, per_ue: bool = True) -> np.ndarray | float:
        """Exact delay quantile of delivered packets, per UE ([U], ``nan`` if none) or overall.

        PT-BR: Quantil exato do atraso dos pacotes entregues, por UE ([U], ``nan`` se nenhum) ou global.
        """
        d, u = self.rec["delay_s"], self.rec["ue"]
        if not per_ue:
            return float(np.quantile(d, q)) if d.size else float("nan")
        out = np.full(self.n_ue, np.nan)
        if d.size == 0:
            return out
        o = np.lexsort((d, u))
        d, u = d[o], u[o]
        cnt = np.bincount(u, minlength=self.n_ue)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        has = cnt > 0
        pos = start[has] + q * (cnt[has] - 1)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, start[has] + cnt[has] - 1)
        out[has] = d[lo] + (pos - lo) * (d[hi] - d[lo])
        return out

    def stats(self) -> dict[str, np.ndarray]:
        n_del = self.delivered_pkts
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n_del > 0, self.delay_sum_s / np.maximum(n_del, 1), np.nan)
            plr = np.where(
                self.arrived_pkts > 0, self.dropped_pkts.sum(axis=1) / np.maximum(self.arrived_pkts, 1), np.nan
            )
        out = {
            "arrived_bits": self.arrived_bits.copy(),
            "delivered_bits": self.delivered_bits.copy(),
            "dropped_bits": self.dropped_bits.sum(axis=1),
            "in_flight_bits": self.inflight_bits + self.held_bits - self.held_ready_bits,
            "queued_bits": self.queued_bits + self.held_ready_bits,
            "rlc_held_bits": self.held_bits.copy(),
            "rlc_retx_bits": self.rlc_retx_bits.copy(),
            "rlc_retx_segments": self.rlc_retx_segments.copy(),
            "arrived_pkts": self.arrived_pkts.copy(),
            "delivered_pkts": n_del.copy(),
            "dropped_pkts": self.dropped_pkts.sum(axis=1),
            "delay_count": n_del.copy(),
            "delay_mean_s": mean,
            "delay_sum_s": self.delay_sum_s.copy(),
            "delay_sumsq_s": self.delay_sumsq_s.copy(),
            "delay_p50_s": self.delay_quantile_s(0.5),
            "delay_p95_s": self.delay_quantile_s(0.95),
            "delay_p99_s": self.delay_quantile_s(0.99),
            "packet_loss_ratio": plr,
            "pdb_violations": self.pdb_violations.copy(),
            "bits_within_pdb": self.bits_within_pdb.copy(),
        }
        for r, i in _R.items():
            out[f"dropped_bits_{r}"] = self.dropped_bits[:, i].copy()
            out[f"dropped_pkts_{r}"] = self.dropped_pkts[:, i].copy()
        return out
