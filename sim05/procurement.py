"""sim05.procurement -- s9.0-9.1 runtime of direct sourcing for our firm (owner WP3).

State machines (all event-driven; nothing happens on a day without due events):
  inquiry  -> reply? (0.85 certified / 0.65 other, 0.4 below MOQ/5; delay LN(median 0.5 d, sd 1.0) <= 5 d) -> quote
  RFQ      -> min(Poisson(6), 10, pool size) quotes (each supplier at most once per RFQ, D78) over 0-3 days; <= 10 RFQs
              per calendar month (11th rejected)
  quote    -> tiers for one kind (spot / custom), valid U{7..14} days; same (supplier, tier, month) -> same numbers (D14);
              10 % of (supplier, template) raise 3-10 % after a sample
  counter  -> x >= quote: deal at quote; floor <= x < quote: new quote max(floor, (quote + x)/2); x < floor: unchanged;
              U{2..4} counters per 30 days per supplier, then 90 days of refusals (inquiries and orders)
  sample   -> price (spot max($3, 1-3 x unit) / printed $15-55 / custom toys $100-300), time (spot 1-5 d, custom 7-15 d +
              revisions (1 + Binomial(2, 0.4)) x 5-10 d), courier $25 + $10/kg, import MPF $2.77 + ~$30; credited w.p. 0.5
              against a later bulk order
  test     -> children's products (toys $600, baby apparel $300), 7 business days, 5 % fail -> rework + retest, every
              365 days; needs a sample in hand (D20)
  PO       -> supplier confirmation (reply delay); 30 % deposit (optional payment; fails if unaffordable); production
              LT = base (1 + 0.15 log10(q/MOQ)) LN(0, 0.25^2) (+ 7-15 d pre-production sample on a first custom order;
              delay w.p. 0.25 of U(3, 14) d); draws keyed by common.po_key(ci, j, n) (D60)
  fraud    -> (D91) kind 1 never ships (detected 30 days after the promised ready day) -> escrow full refund; kind 2 ships
              wrong goods: detected at inspection if booked (lot rejected as 'wrong goods', no rework) else at the 3PL
              receipt report; the lot is unsellable (inventory_loss), escrow refunds 100 % of FOB 30-60 days later
  amendment-> (D90, s9.1 "改单重新报价，已付定金按比例扣") Action.po_amendments {po_id: new qty} while the PO is
              'confirmed' or 'in_production': re-quoted at the tier of the new qty from the supplier's quote of the current
              month; qty up: deposit topped up to 30 % (optional payment); qty down: the deposit share of the removed units
              is forfeited (deposit_loss); production time re-drawn for the new qty from the same po_key
  inspection -> booked >= 2 days before ready; $298 x ceil(SKUs / 3) man-days; ISO 2859-1 plan; reject -> rework +14 d,
              defect rate halved; balance (70 %) due 7 days after pass (or at ready if not inspected); 30 days late ->
              cancelled, deposit forfeited (deposit_loss), 180-day ban
  shipment -> mode per PO or ShipmentBooking; freight at the booking day's rates; one booking = one customs entry,
              later bookings joined by D45 aggregation (audit S1); fees allocated by volume share; nominal ETA shown;
              duty at the entry day's tariff; arrival into the 3PL (fulfilment.receive_lot) at T2b, held at 2x storage
              before go-live; FREIGHT draws keyed by (booking day, min po_key of the shipment, mode) (D60); forwarder
              exceptions not modelled (NOT_IMPLEMENTED)
  escrow   -> quality claims within 30 days of delivery with an inspection or receipt report, only for lots whose
              defectives exceed the plan's acceptance number; refund 50-80 % of FOB of defective units 30-60 days later;
              Guaranteed spot listings: late > agreed date -> 10 % (<= $100) for orders <= $3,000
Ledger (s10 table): deposits / balances / inspection fees dr prepaid_supplier (inspection into transit cost) / cr bank;
shipment out dr inv_transit / cr prepaid_supplier, bank (freight, duty, fees); receipt dr inv_onhand (total landed /
good units) / cr inv_transit; cancellation dr deposit_loss / cr prepaid_supplier.

Stage flow of a PO: requested (deposit paid, awaiting confirmation) -> confirmed (pre-production sample) ->
in_production -> [inspecting] -> awaiting_balance -> ready (balance paid, at the factory) -> shipped -> at_customs ->
received; side exits cancelled (balance 30 days late) and refunded (fraud).  Payments go through FirmFinance
(pay_optional for deposits, balances, inspections, freight, samples, tests; pay_mandatory for duty and customs fees).
Escrow refunds are booked when paid (dr bank / cr inventory_loss or other): nothing is carried as a receivable.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import common as C
from . import logistics
from . import suppliers as SUP
from .constants import CAT_ID, SPEC
from .fulfilment import Lot

MODULE_INVENTED = {
    'reply_day_rule': ('a reply with delay d (days, LN(ln 0.5, 1.0^2) capped at 5) arrives at T2a of day t + floor(d)',
                       's9.0 gives the delay distribution, not the day mapping'),
    'quote_valid_through': ('a quote issued on day d with validity v = U{7..14} can be ordered through day d + v',
                            's9.0 silent on inclusivity'),
    'quote_validity_key': ('validity drawn per (supplier, kind, month) (Purpose.SUPPLIER_QUOTE)',
                           'D14 keys quotes by (supplier, tier, month)'),
    'counter_reference_tier': ('a counteroffer applies to the tier containing the quote\'s requested quantity (first '
                               'tier below the MOQ); the whole ladder is scaled by the same factor, each tier floored at '
                               'floor_frac x its standard price', 's9.0 counteroffers are per unit, the quote has tiers'),
    'counter_reply_delay': ('counter replies arrive after a reply delay (same LN law), keeping the quote id and its '
                            'validity', 's9.0 "还价回合" timing silent'),
    'raise_applies': ('after the first sample of a supplier arrives, its live and later quotes are raised by raise_frac',
                      's9.0 "10% 的报价在拿样后上调 3-10%"'),
    'sample_price_class': ({k: ('custom_toy' if (k.startswith('T') and k not in ('T3', 'T4')) else 'printed')
                            for cat in ('toys', 'apparel', 'accessories') for k in C.SUBS_OF[cat]},
                           'custom sample price class per subcategory (audit S8): printed $15-55 for T3 puzzles, T4 board '
                           'and card games (s9.0 groups 拼图 with 印刷 goods) and every apparel / accessory subcategory; '
                           'custom toy $100-300 for T1, T2, T5-T9 ("定制毛绒和玩具"; T9 fidget toys need moulds although '
                           'their lead class is printed).  Spot samples max($3, U(1, 3) x spot unit price at the spot MOQ). '
                           's9.0 gives the classes, not the mapping (replaces the per-category INVENTED sample_kind)'),
    'sample_paid_upfront': ('sample price, courier ($25 + $10/kg of one unit) and import (duty + $2.77 + $30) are paid '
                            'when ordered (dr samples / cr bank, optional)', 's9.0 silent on timing'),
    'sample_credit': ('credited sample price (w.p. 0.5, first bulk PO >= MOQ with the same supplier) counts toward the '
                      'deposit: dr prepaid_supplier / cr samples', 's9.0 "以概率 0.5 抵扣样品费"'),
    'test_retest': ('only the first test of a template can fail (5 %); the automatic retest (another fee, 7 business '
                    'days) passes', 's9.0 "首测 5% 不过要返工重测"'),
    'preprod_first_custom': ('the pre-production sample (7-15 d) applies to the first custom PO of a (supplier, '
                             'template) pair', 's9.0 "定制首单"'),
    'deposit_at_order': ('the 30 % deposit is paid at T0 of the order day (escrow); the supplier confirms after a reply '
                         'delay and production starts at confirmation', 's9.1 "下单付 30%"'),
    'payment_fees_capitalised': ('wire $35 per payment / card 2.99 % are capitalised into the PO cost',
                                 's10 table books supplier payments into prepaid_supplier'),
    'inspection_day': ('inspection on max(ready day, booking day + 2), report the next day; a re-inspection after '
                       'rework is booked automatically', 's9.1 "至少提前 2 天预约，次日出报告"'),
    'inspection_unaffordable': ('if the inspection fee cannot be paid, the lot is treated as not inspected (event)',
                                's10 optional payments fail without overdue'),
    'rework_from_report': ('rework adds 14 days from the failed report day', 's9.1 "交期 +14 天"'),
    'balance_auto': ('in auto mode the balance is attempted from the pass day (or ready day) every day until paid',
                     'Action.balance_payments default "auto"'),
    'customs_lead': ('customs day = arrival - 1 (express / air) or arrival - U{3..7} (inland, LCL / FCL)',
                     's9.1 gives door-to-door days only'),
    'express_cap_aggregate': ('an express booking is refused if the same supplier\'s express chargeable kg booked in the '
                              'last 7 days plus this booking exceed 300 kg', 's9.1 "快递的 300 kg 上限用同一口径"'),
    'customs_increment': ('an entry joined by a later shipment (D45) is re-priced on the aggregate; the increment over '
                          'the fees already paid is charged (never refunded) and allocated to the joining lines by volume '
                          'share (audit S4); entries merged by a booking that links them keep the fees already paid',
                          's9.1 aggregation without a payment rule'),
    'eta_shown': ('a booked shipment shows the carrier\'s nominal ETA = booking day + midpoint of the mode\'s door-to-door '
                  'range (rounded half up) and the window (booking + lo, booking + hi); the realised arrival and customs '
                  'days (Purpose.FREIGHT draw) are shown from the customs day on (audit F10)',
                  's9.1 gives the transit as ranges; s17 forwarder milestones (已订舱 ... 已到港、已清关)'),
    'customs_value': ('customs value of a line = FOB value of the PO', 's9.1 "货值"'),
    'escrow_claim_rule': ('a quality claim is approved when an ISO 2859-1 sample of the received lot (binomial at the lot '
                          'defect rate) exceeds the acceptance number; refund U(0.5, 0.8) x unit FOB x Binomial(q, '
                          'theta) defective units; every 3PL receipt counts as a receipt report',
                          's9.1 "只赔整批次品超过 AQL 接收数的批次"'),
    'escrow_settle': ('escrow refunds and Guaranteed compensation are paid U{30..60} days after the claim / detection',
                      's9.1 "结算后 30-60 天"'),
    'guarantee_late': ('Guaranteed: a spot PO whose actual ready day is after the promised ready day (LT without noise '
                       'and delay), claimed within 30 days of the promised day', 's9.1 Guaranteed terms'),
    'fraud_losses': ('fraud refunds return the FOB cash paid; payment fees, inspection fees and sample credits are lost '
                     '(other / inventory_loss)', 'D91 "full escrow refund" of the goods money'),
    'good_units': ('received lots count every unit as good (the 3PL does not inspect units); the lot keeps its defect '
                   'rate for after-sales; wrong-goods lots have 0 good units', 's10 "总到岸成本 / 合格件数"'),
    'min_lt': (1, 'production time >= 1 day'),
    'rfq_tag': (900000000, 'entity offset of RFQ reply draws (SUPPLIER_REPLY keyed by template, not supplier)'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.1 / s17: forwarder exceptions (missing documents, rolled containers, customs exams) are not modelled; lead-time '
    'noise stands in (architect NOT_IMPLEMENTED).',
    's9.1: forwarder quote validity / booking ahead: freight is priced on the booking day (architect NOT_IMPLEMENTED).',
    's9.0: suppliers never change their price ladder within a month and never refuse a PO from a live quote except '
    'under a ban.',
    's9.0: the LLM-written negotiation e-mail text is not modelled (rule state machine only).',
]
MODULE_SPEC_NOTES = [
    's9.1: escrow claims need "an inspection or receipt report": every lot received at the 3PL produces a receipt report, '
    'so the condition is always met once the lot arrived; approval follows the AQL rule (INVENTED escrow_claim_rule).',
    's9.1 / s9.3 vs D45 (audit S1): one booking is one customs entry whatever its suppliers (logistics SPEC_NOTE); the '
    'D45 same-supplier rule only joins a later booking to an open entry of the same mode (same PO, or a shared supplier '
    'within 7 days of the entry\'s anchor = its first customs day); fees of a joined entry are recomputed on the '
    'aggregate value (anti-splitting, R81) and only the increment is charged.',
    's9.1: customs_fees(...)[0] is taken as fees only (duty paid separately), as in v05_landed_cost_examples.customs.',
    'D20 / s13: children\'s-product tests need any sample of the template in hand (any supplier).',
    's9.0 "180 天内不接新单" (balance 30 days late): the ban refuses new POs only; the patience ban (90 days) refuses '
    'inquiries, counters, samples and POs.',
    's10: the continuous-bond premium ($442/yr) is billed by FirmFinance (fin.set_bond / settle); Procurement reads '
    'fin.bond for the per-entry bond premium and keeps its own choice (and, with bill_bond=True, bills the premium) only '
    'when the finance object has no bond attribute.',
    's9.1 / s10: approved escrow refunds (quality claims, wrong goods) are booked only when paid (dr bank / cr '
    'inventory_loss); until then they are not an asset of the liquidation equity (conservative); pending_refunds() '
    'reports the amount.',
    's9.1 / D45: logistics.form_entries is called on today\'s lines plus the lines of the entries of the same mode '
    'anchored within the last 7 days, passed with their entry ids (an existing entry is never split, so earlier '
    'history is not needed).',
    's9.1 / s17 vs audit S7 / F10: the realised RFQ quote count (Poisson draw) is not shown before the quotes arrive '
    '(rfqs.recent carries `received` only); a booked shipment shows a nominal ETA and its window, the realised transit '
    'from the customs day on (INVENTED eta_shown).  The escrow claim reason keeps the defective count: the approved '
    'refund (U(0.5, 0.8) x unit FOB x count) reveals it anyway and s9.1 settles a claim on the counted defectives.',
    's10 / D87 vs audit F9: pipeline(unshipped_zero=True) zeroes only the deposit (deposit_paid) of a PO not yet '
    'shipped; a balance already paid, payment fees and inspection fees keep their liquidation value.',
]

PO_STAGES = ('requested', 'confirmed', 'in_production', 'ready', 'inspecting', 'awaiting_balance', 'shipped',
             'at_customs', 'received', 'cancelled', 'refunded')
OPEN_STAGES = ('requested', 'confirmed', 'in_production', 'inspecting', 'awaiting_balance', 'ready', 'shipped',
               'at_customs')
MODES = ('express', 'air', 'lcl', 'fcl')
KINDS = ('custom', 'spot')
LB_KG = 0.45359237
IN3_CBM = 1.6387064e-5


@dataclass
class Quote:
    quote_id: int
    supplier_id: int
    c: str
    j: int
    kind: str
    tiers: list                       # [(min qty, unit price)]
    valid_until: int
    day: int
    counters_used: int = 0
    qty: int = 0                      # added by WP3: requested quantity (reference tier of counteroffers)
    base: list = None                 # added by WP3: standard unit prices of the tiers (floors = floor_frac x base)
    source: str = 'inquiry'           # added by WP3: 'inquiry' | 'rfq'
    raised: bool = False              # added by WP3: after-sample raise applied


@dataclass
class PORecord:
    po_id: int
    quote_id: int
    supplier_id: int
    c: str
    j: int
    qty: int
    unit_price: float
    kind: str
    mode: Optional[str]
    inspect: bool
    pay_method: str
    stage: str = 'requested'
    day: int = 0
    ready_day: Optional[int] = None
    eta: Optional[int] = None
    deposit_paid: float = 0.0
    balance_paid: float = 0.0
    defect_rate: float = float('nan')
    good_units: int = 0
    events: List[tuple] = field(default_factory=list)
    # ---- added by WP3 (book-keeping of the state machine)
    n: int = 0                        # n-th PO of item j (po_key)
    fob_total: float = 0.0
    fob_cash: float = 0.0             # FOB cash paid (deposit + balance cash)
    credit: float = 0.0               # sample credit counted toward the FOB
    fees: float = 0.0                 # payment fees (wire / card)
    inspection: float = 0.0           # inspection fees paid
    freight: float = 0.0
    duty: float = 0.0
    customs_fees: float = 0.0
    cap: float = 0.0                  # capitalised cost so far ($, prepaid_supplier then inv_transit)
    confirm_day: Optional[int] = None
    start_day: Optional[int] = None
    promised_ready: Optional[int] = None
    insp_day: Optional[int] = None
    report_day: Optional[int] = None
    insp_attempts: int = 0
    pass_day: Optional[int] = None
    due_day: Optional[int] = None
    shipment_id: Optional[int] = None
    customs_day: Optional[int] = None
    received_day: Optional[int] = None
    fraud_kind: int = 0
    preprod: bool = False
    claimed: bool = False
    auto_fail: bool = False
    eta_shown: Optional[int] = None   # audit F10: carrier's nominal ETA shown until the customs day (eta = actual day)
    eta_window: Optional[tuple] = None


class Procurement:
    """Our firm's sourcing book.  Owned by the Sim; `fin` is finance.FirmFinance (optional / mandatory payments),
    `ful` is fulfilment.ThreePL (receipts), `paths` the exogenous paths."""

    def __init__(self, world, run_seed, ledger, fin, ful, paths, payables=None, bill_bond=False):
        self.W, self.ws, self.rs = world, int(world.seed), int(run_seed)
        self.L, self.fin, self.ful, self.paths = ledger, fin, ful, paths
        self.payables = payables if payables is not None else getattr(fin, 'payables', None)
        self.bill_bond = bool(bill_bond)
        self.sup = {c: cw.suppliers for c, cw in world.cats.items()}
        self.tid = world.tid_index()
        self.cat_of_ci = {CAT_ID[c]: c for c in world.cats}
        self.pool = {}
        for c, tab in self.sup.items():
            if tab is None:
                continue
            for u in range(tab.U):
                self.pool.setdefault((c, int(tab.item[u])), []).append(u)
        self.quotes: Dict[int, Quote] = {}
        self.pos: Dict[int, PORecord] = {}
        self.inquiries, self.rfqs, self.claims, self.entries_log = [], [], [], []
        self.samples, self.tests, self.shipments, self.entries = {}, {}, {}, {}
        self.agenda = {}
        self.refunds = []
        self.customs_lines = []
        self.express_log = []
        self.events = []
        self.req_no, self.sample_no, self.po_count, self.test_no, self.rfq_no = {}, {}, {}, {}, {}
        self.counter_days, self.patience_ban, self.cancel_ban = {}, {}, {}
        self.sampled, self.has_sample, self.last_supplier, self.custom_done = {}, {}, {}, {}
        self.bond = 'single'
        self.bond_paid_until = None
        self.balance_mode = 'auto'
        self._next = dict(quote=1, po=1, sample=1, ship=1, rfq=1, entry=1, seq=0)
        self.stats = dict(quotes=0, pos=0, cancelled=0, fraud_never=0, fraud_wrong=0, insp_fail=0, insp_pass=0)

    # ------------------------------------------------------------------------------------------ helpers
    def _id(self, name):
        i = self._next[name]
        self._next[name] += 1
        return i

    def _ev(self, t, kind, **kw):
        e = dict(kind=kind, day=int(t), source='procurement')
        e.update({('%s_' % k if k in e else k): v for k, v in kw.items()})
        self.events.append(e)
        return e

    def _reject(self, t, what, reason, **kw):
        return self._ev(t, 'rejected', what=what, reason=reason, **kw)

    def _u(self, purpose, day, entity, n=1):
        key = C.stream_key(self.ws, self.rs, int(day), purpose, *[int(e) for e in entity])
        return C.uniforms(key, np.arange(n, dtype=np.uint64))

    def _sched(self, day, what, **payload):
        self._next['seq'] += 1
        self.agenda.setdefault(int(day), []).append((self._next['seq'], what, payload))

    def _sup(self, sid):
        """(c, u) of a supplier id or None."""
        try:
            ci, u = SUP.split_supplier_id(int(sid))
        except (TypeError, ValueError):
            return None
        c = self.cat_of_ci.get(ci)
        if c is None or self.sup.get(c) is None or not 0 <= u < self.sup[c].U:
            return None
        return c, u

    def _sid(self, c, u):
        return SUP.supplier_id(CAT_ID[c], u)

    def _moq(self, c, u, kind):
        tab = self.sup[c]
        return int(tab.custom_moq[u] if kind == 'custom' else tab.spot_moq[u])

    def _fraud_kind(self, c, u):
        tab = self.sup[c]
        fk = int(tab.fraud_kind[u]) if tab.fraud_kind is not None else 0
        if fk == 0 and bool(tab.fraud[u]):
            fk = 1
        return fk

    def _banned(self, sid, t, orders=False):
        if self.patience_ban.get(sid, -1) > t:
            return 'supplier refuses us after too many counteroffers (90 days)'
        if orders and self.cancel_ban.get(sid, -1) > t:
            return 'supplier refuses new orders after a cancelled PO (180 days)'
        return None

    def _reply_days(self, u):
        d = math.exp(math.log(SPEC['reply_delay_median']) + SPEC['reply_delay_sd'] * float(C._ndtri(np.array([u]))[0]))
        return int(min(d, SPEC['reply_delay_cap']))

    def _next_req(self, sid):
        n = self.req_no.get(sid, 0)
        self.req_no[sid] = n + 1
        return n

    def _rates(self, t):
        return self.paths.at(t)

    def _pay_fee(self, amount, method):
        return SPEC['wire_fee'] if method == 'wire' else SPEC['card_fee_supplier'] * amount

    def _po_key(self, po):
        return C.po_key(CAT_ID[po.c], po.j, po.n)

    # ------------------------------------------------------------------------------------------ quotes
    def _std_tiers(self, c, u, kind, d):
        """standard ladder of a supplier for one kind on day d: [(min qty, price)] (D14: tier price x fob index of the
        month's first day, x (1 + raise) after a sample)."""
        tab = self.sup[c]
        nt = int(tab.n_tiers[u])
        cq = [int(x) for x in tab.tier_q[u, :nt]]
        cp = [float(x) for x in tab.tier_price[u, :nt]]
        fob = float(self._rates(C.month_start(d))['fob_index'])
        sid = self._sid(c, u)
        sd = self.sampled.get(sid)
        mult = fob * ((1.0 + float(tab.raise_frac[u])) if (sd is not None and sd <= d) else 1.0)
        if kind == 'custom':
            qs, ps = cq, cp
        else:
            qs, ps = SUP.spot_tiers(cq, cp, int(tab.custom_moq[u]), int(tab.spot_moq[u]))
        return [(int(q), round(p * mult, 2)) for q, p in zip(qs, ps)]

    def _issue_quote(self, c, u, kind, qty, d, source='inquiry', rfq_id=None):
        sid = self._sid(c, u)
        tiers = self._std_tiers(c, u, kind, d)
        m = C.month_index(d)
        v = self._u(C.Purpose.SUPPLIER_QUOTE, 0, (sid, KINDS.index(kind), m))[0]
        lo, hi = SPEC['quote_valid']
        valid = lo + min(int(v * (hi - lo + 1)), hi - lo)
        qid = self._id('quote')
        q = Quote(quote_id=qid, supplier_id=sid, c=c, j=int(self.sup[c].item[u]), kind=kind, tiers=tiers,
                  valid_until=int(d) + valid, day=int(d), qty=int(qty), base=[p for _, p in tiers], source=source,
                  raised=self.sampled.get(sid) is not None and self.sup[c].raise_frac[u] > 0)
        self.quotes[qid] = q
        self.stats['quotes'] += 1
        self._ev(d, 'quote', quote_id=qid, supplier_id=sid, tid=str(self.W.cats[c].items.tid[q.j]), quote_kind=kind,
                 tiers=list(tiers), valid_until=q.valid_until, via=source, rfq_id=rfq_id)
        return q

    @staticmethod
    def _tier_price(tiers, qty):
        p = None
        for mq, pr in tiers:
            if qty >= mq:
                p = pr
        return p

    @staticmethod
    def _ref_tier(tiers, qty):
        li = 0
        for i, (mq, _) in enumerate(tiers):
            if qty >= mq:
                li = i
        return li

    # ------------------------------------------------------------------------------------------ T0
    def submit(self, action, t):
        """T0: inquiries, rfqs, samples, counters, purchase_orders, bookings, test_requests, escrow_claims, manual
        balance payments, bond choice.  Invalid requests -> events of kind 'rejected' with the reason.
        Also po_amendments (D90).  Returns the events of the call."""
        n0 = len(self.events)
        g = lambda name, d=None: getattr(action, name, d)   # noqa: E731
        if g('bond') is not None and getattr(self.fin, 'bond', None) not in ('single', 'continuous'):
            self._set_bond(g('bond'), t)          # FirmFinance owns the choice when it has one (fin.bond)
        if g('balance_payments') is not None:
            if g('balance_payments') in ('auto', 'manual'):
                self.balance_mode = g('balance_payments')
            else:
                self._reject(t, 'balance_payments', 'unknown mode %r' % (g('balance_payments'),))
        for x in g('inquiries') or []:
            self._inquiry(x, t)
        for x in g('rfqs') or []:
            self._rfq(x, t)
        for x in g('samples') or []:
            self._sample(x, t)
        for x in g('counters') or []:
            self._counter(x, t)
        for x in g('purchase_orders') or []:
            self._purchase(x, t)
        am = g('po_amendments') or {}
        for pid in sorted(am):
            self._amend(pid, am[pid], t)
        for x in g('bookings') or []:
            self._booking(list(getattr(x, 'po_ids', []) or []), getattr(x, 'mode', None), t)
        for tid in g('test_requests') or []:
            self._test(tid, t)
        for pid in g('escrow_claims') or []:
            self._claim(pid, t)
        for pid in g('pay_balances') or []:
            self._manual_balance(pid, t)
        return self.events[n0:]

    def current_bond(self):
        """customs bond in force: FirmFinance's choice (fin.bond, which also bills the $442 premium) when present."""
        b = getattr(self.fin, 'bond', None)
        return b if b in ('single', 'continuous') else self.bond

    def _set_bond(self, b, t):
        if b not in ('single', 'continuous'):
            return self._reject(t, 'bond', 'unknown bond %r' % (b,))
        if b == self.bond:
            return None
        if b == 'continuous' and self.bill_bond and (self.bond_paid_until is None or self.bond_paid_until <= t):
            self.fin.pay_mandatory(SPEC['bond_continuous'], 'other', t, 'customs', memo='continuous bond premium')
            self.bond_paid_until = int(t) + 365
        self.bond = b
        return self._ev(t, 'bond', bond=b)

    def _inquiry(self, x, t):
        sid = getattr(x, 'supplier_id', None)
        cu = self._sup(sid)
        kind = getattr(x, 'kind', 'custom')
        try:
            qty = int(getattr(x, 'qty', 0))
        except (TypeError, ValueError):
            qty = 0
        if cu is None:
            return self._reject(t, 'inquiry', 'unknown supplier %r' % (sid,))
        if kind not in KINDS or qty <= 0:
            return self._reject(t, 'inquiry', 'kind must be custom/spot and qty > 0', supplier_id=sid)
        why = self._banned(int(sid), t)
        if why:
            return self._reject(t, 'inquiry', why, supplier_id=sid)
        c, u = cu
        n = self._next_req(int(sid))
        ur, ud = self._u(C.Purpose.SUPPLIER_REPLY, t, (int(sid), n), 2)
        p = float(self.sup[c].reply_p[u])
        if qty < SPEC['small_frac'] * self._moq(c, u, kind):
            p = SPEC['reply_p_small']
        rec = dict(supplier_id=int(sid), tid=str(self.W.cats[c].items.tid[int(self.sup[c].item[u])]), qty=qty, kind=kind,
                   day=int(t), status='pending', answer_by=int(t) + int(SPEC['reply_delay_cap']))
        self.inquiries.append(rec)
        if ur < p:
            d = int(t) + self._reply_days(ud)
            rec['_reply_day'] = d
            self._sched(d, 'quote', c=c, u=u, kind=kind, qty=qty, source='inquiry', rec=len(self.inquiries) - 1)
        return self._ev(t, 'inquiry_sent', supplier_id=int(sid), quote_kind=kind, qty=qty)

    def _rfq(self, x, t):
        tid, kind = str(getattr(x, 'tid', '')), getattr(x, 'kind', 'custom')
        try:
            qty = int(getattr(x, 'qty', 0))
        except (TypeError, ValueError):
            qty = 0
        cj = self.tid.get(tid)
        if cj is None or cj not in self.pool:
            return self._reject(t, 'rfq', 'template %s has no supplier pool open to us' % tid)
        if kind not in KINDS or qty <= 0:
            return self._reject(t, 'rfq', 'kind must be custom/spot and qty > 0', tid=tid)
        m = C.month_index(t)
        used = sum(1 for r in self.rfqs if r['month'] == m)
        if used >= SPEC['rfq_per_month']:
            return self._reject(t, 'rfq', 'monthly RFQ limit (%d) reached' % SPEC['rfq_per_month'], tid=tid)
        c, j = cj
        k = self.rfq_no.get(cj, 0)
        self.rfq_no[cj] = k + 1
        rows = self.pool[cj]
        tag = MODULE_INVENTED['rfq_tag'][0] + CAT_ID[c] * 100000 + j
        ucnt = self._u(C.Purpose.SUPPLIER_REPLY, t, (tag, k), 1)[0]
        cnt = int(C._poisson_ppf(np.array([ucnt]), SPEC['rfq_quotes'])[0])
        elig = [u for u in rows if not self._banned(self._sid(c, u), t)]
        nq = min(cnt, SPEC['rfq_max_quotes'], len(elig))
        uo = self._u(C.Purpose.SUPPLIER_REPLY, t, (tag, k, 1), len(rows))
        ua = self._u(C.Purpose.SUPPLIER_REPLY, t, (tag, k, 2), len(rows))
        order = sorted(elig, key=lambda u: (uo[rows.index(u)], u))[:nq]
        rid = self._id('rfq')
        lo, hi = SPEC['rfq_days']
        for u in order:
            d = int(t) + lo + min(int(ua[rows.index(u)] * (hi - lo + 1)), hi - lo)
            self._sched(d, 'quote', c=c, u=u, kind=kind, qty=qty, source='rfq', rfq_id=rid)
        self.rfqs.append(dict(rfq_id=rid, tid=tid, qty=qty, kind=kind, day=int(t), month=m, n_quotes=nq, received=0))
        return self._ev(t, 'rfq_sent', rfq_id=rid, tid=tid, quote_kind=kind, qty=qty)

    def _sample(self, x, t):
        sid, tid = getattr(x, 'supplier_id', None), str(getattr(x, 'tid', ''))
        kind = getattr(x, 'kind', 'custom')
        cu = self._sup(sid)
        if cu is None:
            return self._reject(t, 'sample', 'unknown supplier %r' % (sid,))
        c, u = cu
        j = int(self.sup[c].item[u])
        it = self.W.cats[c].items
        if str(it.tid[j]) != tid:
            return self._reject(t, 'sample', 'supplier %d does not sell %s' % (int(sid), tid))
        if kind not in KINDS:
            return self._reject(t, 'sample', 'kind must be custom/spot')
        why = self._banned(int(sid), t)
        if why:
            return self._reject(t, 'sample', why, supplier_id=int(sid))
        n = self.sample_no.get(int(sid), 0)
        uu = self._u(C.Purpose.SAMPLE, 0, (int(sid), n), 8)
        if kind == 'spot':
            unit = self._std_tiers(c, u, 'spot', t)[0][1]
            price = max(SPEC['sample_spot_min'], (SPEC['sample_spot_mult'][0] + uu[0] * (SPEC['sample_spot_mult'][1]
                                                                                   - SPEC['sample_spot_mult'][0])) * unit)
            lo, hi = SPEC['sample_days_spot']
            days = lo + min(int(uu[1] * (hi - lo + 1)), hi - lo)
        else:
            cls = MODULE_INVENTED['sample_price_class'][0][C.SUBS_OF[c][int(it.sub[j])]]
            lo_p, hi_p = SPEC['sample_custom_toy'] if cls == 'custom_toy' else SPEC['sample_printed']
            price = lo_p + uu[0] * (hi_p - lo_p)
            lo, hi = SPEC['sample_days_custom']
            days = lo + min(int(uu[1] * (hi - lo + 1)), hi - lo)
            rounds = 1 + int(uu[2] < SPEC['sample_rev_p']) + int(uu[3] < SPEC['sample_rev_p'])
            rlo, rhi = SPEC['sample_rev_days']
            for r in range(rounds):
                days += rlo + min(int(uu[4 + r] * (rhi - rlo + 1)), rhi - rlo)
        price = round(float(price), 2)
        kg = float(it.weight_lb[j]) * LB_KG
        courier = SPEC['sample_courier'][0] + SPEC['sample_courier'][1] * kg
        duty = price * float(self.paths.tariff(it.hts[j], float(it.duty0[j]), t))
        imp = duty + SPEC['sample_import'][0] + SPEC['sample_import'][1]
        total = price + courier + imp
        if not self.fin.pay_optional(total, 'samples', t, creditor='supplier', memo='sample', cat=c):
            return self._reject(t, 'sample', 'sample cost %.2f unaffordable' % total, supplier_id=int(sid))
        self.sample_no[int(sid)] = n + 1
        smp_id = self._id('sample')
        self.samples[smp_id] = dict(sample_id=smp_id, supplier_id=int(sid), c=c, j=j, tid=tid, kind=kind, price=price,
                                    cost=total, day=int(t), arrive_day=int(t) + int(days), status='ordered',
                                    credit_ok=bool(uu[7] < SPEC['sample_credit_p']), credited=False)
        self._sched(int(t) + int(days), 'sample', sample_id=smp_id)
        return self._ev(t, 'sample_ordered', sample_id=smp_id, supplier_id=int(sid), tid=tid, quote_kind=kind, cost=total)

    def _counter(self, x, t):
        qid = getattr(x, 'quote_id', None)
        q = self.quotes.get(qid)
        try:
            price = float(getattr(x, 'price', float('nan')))
        except (TypeError, ValueError):
            price = float('nan')
        if q is None or t > q.valid_until:
            return self._reject(t, 'counter', 'quote %r not live' % (qid,))
        if not (price > 0):
            return self._reject(t, 'counter', 'price must be > 0', quote_id=qid)
        why = self._banned(q.supplier_id, t)
        if why:
            return self._reject(t, 'counter', why, quote_id=qid)
        c, u = self._sup(q.supplier_id)
        days = [d for d in self.counter_days.get(q.supplier_id, []) if d > t - SPEC['patience_window']]
        if len(days) >= int(self.sup[c].patience[u]):
            self.patience_ban[q.supplier_id] = int(t) + SPEC['patience_ban']
            self.counter_days[q.supplier_id] = days
            return self._ev(t, 'counter_refused', quote_id=qid, supplier_id=q.supplier_id,
                            reason='supplier stops dealing with us for %d days' % SPEC['patience_ban'])
        self.counter_days[q.supplier_id] = days + [int(t)]
        n = self._next_req(q.supplier_id)
        ud = self._u(C.Purpose.SUPPLIER_REPLY, t, (q.supplier_id, n), 2)[1]
        self._sched(int(t) + self._reply_days(ud), 'counter', quote_id=qid, price=price)
        return self._ev(t, 'counter_sent', quote_id=qid, price=price)

    def _purchase(self, x, t):
        qid = getattr(x, 'quote_id', None)
        q = self.quotes.get(qid)
        try:
            qty = int(getattr(x, 'qty', 0))
        except (TypeError, ValueError):
            qty = 0
        mode, inspect = getattr(x, 'mode', None), bool(getattr(x, 'inspect', False))
        pay = getattr(x, 'pay_method', 'wire')
        if q is None or t > q.valid_until:
            return self._reject(t, 'purchase_order', 'quote %r not live' % (qid,))
        if qty < q.tiers[0][0]:
            return self._reject(t, 'purchase_order', 'qty %d below the MOQ %d' % (qty, q.tiers[0][0]), quote_id=qid)
        if mode is not None and mode not in MODES:
            return self._reject(t, 'purchase_order', 'unknown mode %r' % (mode,), quote_id=qid)
        if pay not in ('wire', 'card'):
            return self._reject(t, 'purchase_order', 'unknown pay_method %r' % (pay,), quote_id=qid)
        why = self._banned(q.supplier_id, t, orders=True)
        if why:
            return self._reject(t, 'purchase_order', why, quote_id=qid)
        if not getattr(self.ful, 'chosen', False):
            return self._reject(t, 'purchase_order', 'no 3PL chosen (POs ship to the 3PL)', quote_id=qid)
        c, u = self._sup(q.supplier_id)
        price = self._tier_price(q.tiers, qty)
        fob = round(price * qty, 2)
        dep = SPEC['deposit'] * fob
        credit_s = None
        for sm in sorted(self.samples):
            s = self.samples[sm]
            if (s['supplier_id'] == q.supplier_id and s['status'] == 'in_hand' and s['credit_ok']
                    and not s['credited']):
                credit_s = s
                break
        credit = min(credit_s['price'], fob) if credit_s else 0.0
        cash = max(0.0, dep - credit)
        fee = self._pay_fee(cash, pay) if cash > 0 else 0.0
        if cash + fee > 0 and not self.fin.pay_optional(cash + fee, 'prepaid_supplier', t, creditor='supplier',
                                                        memo='PO deposit', cat=c):
            return self._reject(t, 'purchase_order', 'deposit %.2f unaffordable' % (cash + fee), quote_id=qid)
        if credit > 0:
            self.L.post('prepaid_supplier', 'samples', credit, cat=c, memo='sample credited against PO')
            credit_s['credited'] = True
        n = self.po_count.get((c, q.j), 0)
        self.po_count[(c, q.j)] = n + 1
        pid = self._id('po')
        first_custom = q.kind == 'custom' and not self.custom_done.get(q.supplier_id, False)
        if q.kind == 'custom':
            self.custom_done[q.supplier_id] = True
        po = PORecord(po_id=pid, quote_id=qid, supplier_id=q.supplier_id, c=c, j=q.j, qty=qty, unit_price=price,
                      kind=q.kind, mode=mode, inspect=inspect, pay_method=pay, stage='requested', day=int(t),
                      deposit_paid=cash + credit, n=n, fob_total=fob, fob_cash=cash, credit=credit, fees=fee,
                      cap=cash + credit + fee, fraud_kind=self._fraud_kind(c, u), preprod=first_custom)
        ukey = self._u(C.Purpose.LOT_QUALITY, 0, C.po_key(CAT_ID[c], q.j, n) + (0,), 1)[0]
        po.defect_rate = float(min(float(self.sup[c].theta_u[u]) * math.exp(
            SPEC['theta_batch_sd'] * float(C._ndtri(np.array([ukey]))[0])), 1.0))
        r = self._next_req(q.supplier_id)
        ud = self._u(C.Purpose.SUPPLIER_REPLY, t, (q.supplier_id, r), 2)[1]
        po.confirm_day = int(t) + self._reply_days(ud)
        self.pos[pid] = po
        self.last_supplier[(c, q.j)] = q.supplier_id
        self.stats['pos'] += 1
        return self._ev(t, 'po_placed', po_id=pid, supplier_id=q.supplier_id, tid=str(self.W.cats[c].items.tid[q.j]),
                        qty=qty, unit_price=price, fob=fob, deposit=cash + credit, sample_credit=credit, fee=fee)

    def _production(self, po, start):
        """ready day and promised ready day from start (po_key draws, D60)."""
        c, u = self._sup(po.supplier_id)
        tab = self.sup[c]
        base = float(tab.lead_custom[u] if po.kind == 'custom' else tab.lead_spot[u])
        moq = self._moq(c, u, po.kind)
        uu = self._u(C.Purpose.PRODUCTION, 0, self._po_key(po), 4)
        f = base * (1.0 + SPEC['lt_log_coef'] * math.log10(max(po.qty, moq) / moq))
        lt = max(MODULE_INVENTED['min_lt'][0], int(round(f * math.exp(SPEC['lt_sd'] * float(C._ndtri(uu[:1])[0])))))
        delay = 0
        if uu[1] < SPEC['delay_p']:
            delay = int(round(SPEC['delay_days'][0] + uu[2] * (SPEC['delay_days'][1] - SPEC['delay_days'][0])))
        po.promised_ready = int(start) + max(1, int(round(f)))
        po.ready_day = int(start) + lt + delay

    def _preprod_days(self, po):
        uu = self._u(C.Purpose.PRODUCTION, 0, self._po_key(po), 4)
        lo, hi = SPEC['preprod_days']
        return lo + min(int(uu[3] * (hi - lo + 1)), hi - lo)

    def _amend(self, pid, new_qty, t):
        po = self.pos.get(pid)
        try:
            new_qty = int(new_qty)
        except (TypeError, ValueError):
            new_qty = 0
        if po is None:
            return self._reject(t, 'po_amendment', 'unknown PO %r' % (pid,))
        if po.stage not in ('confirmed', 'in_production'):
            return self._reject(t, 'po_amendment', 'PO %d is %s (amendments only while confirmed / in production)'
                                % (pid, po.stage), po_id=pid)
        c, u = self._sup(po.supplier_id)
        moq = self._moq(c, u, po.kind)
        if new_qty < moq or new_qty == po.qty:
            return self._reject(t, 'po_amendment', 'new qty must be >= MOQ %d and differ from %d' % (moq, po.qty),
                                po_id=pid)
        price = self._tier_price(self._std_tiers(c, u, po.kind, t), new_qty)
        fob = round(price * new_qty, 2)
        need = SPEC['deposit'] * fob
        old = po.qty
        if new_qty > old:
            top = max(0.0, need - po.deposit_paid)
            fee = self._pay_fee(top, po.pay_method) if top > 0 else 0.0
            if top > 0 and not self.fin.pay_optional(top + fee, 'prepaid_supplier', t, creditor='supplier',
                                                     memo='PO amendment deposit', cat=c):
                return self._reject(t, 'po_amendment', 'deposit top-up %.2f unaffordable' % (top + fee), po_id=pid)
            po.deposit_paid += top
            po.fob_cash += top
            po.fees += fee
            po.cap += top + fee
            forfeit = 0.0
        else:
            forfeit = po.deposit_paid * (old - new_qty) / old
            self.L.post('deposit_loss', 'prepaid_supplier', forfeit, cat=c, memo='PO amendment: deposit share forfeited')
            po.deposit_paid -= forfeit
            frac = forfeit / (po.fob_cash + po.credit) if (po.fob_cash + po.credit) > 0 else 0.0
            po.fob_cash -= frac * po.fob_cash
            po.credit -= frac * po.credit
            po.cap -= forfeit
        po.qty, po.unit_price, po.fob_total = new_qty, price, fob
        if po.start_day is not None:
            self._production(po, po.start_day)              # same po_key uniforms, new quantity (D90)
            if po.stage == 'in_production':
                po.ready_day = max(po.ready_day, int(t) + 1)
        return self._ev(t, 'po_amended', po_id=pid, qty=new_qty, old_qty=old, unit_price=price, forfeited=forfeit)

    def _test(self, tid, t):
        cj = self.tid.get(str(tid))
        if cj is None:
            return self._reject(t, 'test', 'unknown template %r' % (tid,))
        c, j = cj
        kind = self.W.cats[c].items.child_test[j]
        if kind not in SPEC['test_fee']:
            return self._reject(t, 'test', 'template %s needs no children\'s-product test' % tid)
        if not self.has_sample.get(cj):
            return self._reject(t, 'test', 'no sample of %s in hand (D20)' % tid)
        cur = self.tests.get(cj)
        if cur is not None and cur['status'] == 'pending':
            return self._reject(t, 'test', 'a test of %s is already running' % tid)
        fee = SPEC['test_fee'][kind]
        if not self.fin.pay_optional(fee, 'testing', t, creditor='lab', memo='children\'s product test', cat=c):
            return self._reject(t, 'test', 'test fee unaffordable', tid=tid)
        a = self.test_no.get(cj, 0)
        self.test_no[cj] = a + 1
        res = C.add_business_days(int(t), SPEC['test_bdays'])
        prev_pass = cur['pass_day'] if cur else None
        self.tests[cj] = dict(tid=str(tid), status='pending', day=int(t), result_day=int(res), attempt=a,
                              pass_day=prev_pass, valid_until=(prev_pass + SPEC['test_retest_days']) if prev_pass is not None
                              else None, fees=(cur['fees'] if cur else 0.0) + fee)
        self._sched(res, 'test', c=c, j=j)
        return self._ev(t, 'test_started', tid=str(tid), result_day=int(res), fee=fee)

    def _claim(self, pid, t):
        po = self.pos.get(pid)
        if po is None:
            return self._reject(t, 'escrow_claim', 'unknown PO %r' % (pid,))
        if po.claimed:
            return self._reject(t, 'escrow_claim', 'PO %d already claimed' % pid, po_id=pid)
        c, u = self._sup(po.supplier_id)
        tab = self.sup[c]
        quality_ok = po.stage == 'received' and t <= po.received_day + SPEC['escrow_claim_days']
        guar_ok = (po.kind == 'spot' and bool(tab.guaranteed[u]) and po.promised_ready is not None
                   and po.ready_day is not None and po.ready_day > po.promised_ready
                   and po.fob_total + po.freight <= SPEC['guaranteed_max_order']
                   and t <= po.promised_ready + SPEC['guaranteed_claim_days'])
        if not (quality_ok or guar_ok):
            return self._reject(t, 'escrow_claim', 'PO %d is not eligible (window, delivery or Guaranteed terms)' % pid,
                                po_id=pid)
        po.claimed = True
        uu = self._u(C.Purpose.LOT_QUALITY, 0, self._po_key(po) + (100,), 4)
        from scipy.stats import binom
        refund, why = 0.0, []
        if quality_ok:
            n_s, ac = C.iso_plan(po.qty)
            x = int(binom.ppf(uu[0], n_s, po.defect_rate))
            if x > ac:
                D = int(binom.ppf(uu[1], po.qty, po.defect_rate))
                frac = SPEC['escrow_refund'][0] + uu[2] * (SPEC['escrow_refund'][1] - SPEC['escrow_refund'][0])
                refund += frac * po.unit_price * D
                why.append('quality: sample %d defectives > Ac %d; %d defective units' % (x, ac, D))
            else:
                why.append('quality: sample within AQL (%d <= %d)' % (x, ac))
        if guar_ok:
            comp = min(SPEC['guaranteed_rate'] * (po.fob_total + po.freight), SPEC['guaranteed_cap'])
            refund += comp
            why.append('guaranteed late shipment')
        lo, hi = SPEC['escrow_settle_days']
        settle = int(t) + lo + min(int(uu[3] * (hi - lo + 1)), hi - lo)
        rec = dict(po_id=pid, day=int(t), status='approved' if refund > 0 else 'denied', refund=round(refund, 2),
                   settle_day=settle if refund > 0 else None, reason='; '.join(why))
        self.claims.append(rec)
        if refund > 0:
            self.refunds.append(dict(day=settle, amount=round(refund, 2), c=c, po_id=pid, line='inventory_loss',
                                     memo='escrow claim refund'))
        return self._ev(t, 'escrow_claim', **rec)

    def _manual_balance(self, pid, t):
        po = self.pos.get(pid)
        if po is None or po.stage != 'awaiting_balance':
            return self._reject(t, 'pay_balance', 'PO %r is not awaiting its balance' % (pid,))
        if not self._pay_balance(po, t):
            return self._reject(t, 'pay_balance', 'balance unaffordable', po_id=pid)
        return None

    # ------------------------------------------------------------------------------------------ payments
    def _pay_balance(self, po, t):
        amt = max(0.0, po.fob_total - po.fob_cash - po.credit)
        fee = self._pay_fee(amt, po.pay_method) if amt > 0 else 0.0
        if amt > 0 and not self.fin.pay_optional(amt + fee, 'prepaid_supplier', t, creditor='supplier',
                                                 memo='PO balance', cat=po.c):
            return False
        po.balance_paid += amt
        po.fob_cash += amt
        po.fees += fee
        po.cap += amt + fee
        po.stage = 'ready'
        self._ev(t, 'balance_paid', po_id=po.po_id, amount=amt, fee=fee)
        return True

    # ------------------------------------------------------------------------------------------ T2a
    def step(self, t):
        """T2a: replies, quotes, expiry, counters, samples, tests, inspections, production, balances, cancellations,
        escrow results.  Returns list of events."""
        n0 = len(self.events)
        for _seq, kind, p in sorted(self.agenda.pop(int(t), []), key=lambda x: x[0]):
            if kind == 'quote':
                q = self._issue_quote(p['c'], p['u'], p['kind'], p['qty'], t, source=p['source'], rfq_id=p.get('rfq_id'))
                if p['source'] == 'inquiry':
                    self.inquiries[p['rec']]['status'] = 'answered'
                    self.inquiries[p['rec']]['quote_id'] = q.quote_id
                else:
                    for r in self.rfqs:
                        if r['rfq_id'] == p['rfq_id']:
                            r['received'] += 1
            elif kind == 'counter':
                self._counter_reply(p['quote_id'], p['price'], t)
            elif kind == 'sample':
                self._sample_arrives(p['sample_id'], t)
            elif kind == 'test':
                self._test_result(p['c'], p['j'], t)
        for rec in self.inquiries:
            if rec['status'] == 'pending' and t >= rec['answer_by'] and '_reply_day' not in rec:
                rec['status'] = 'no_reply'
        for po in self._open():
            self._advance(po, t)
        # inspections of the day: one factory visit per supplier, ceil(SKUs / 3) man-days, report tomorrow
        due = [po for po in self._open() if po.stage == 'inspecting' and po.insp_day is not None
               and po.insp_day <= t and po.report_day is None]
        by_sup = {}
        for po in due:
            by_sup.setdefault(po.supplier_id, []).append(po)
        for sid in sorted(by_sup):
            grp = by_sup[sid]
            fee = SPEC['inspect_fee'] * math.ceil(len(grp) / SPEC['inspect_skus_per_day'])
            c = grp[0].c
            if self.fin.pay_optional(fee, 'prepaid_supplier', t, creditor='inspection', memo='inspection', cat=c):
                for po in grp:
                    po.inspection += fee / len(grp)
                    po.cap += fee / len(grp)
                    po.report_day = int(t) + 1
                self._ev(t, 'inspection_done', supplier_id=sid, po_ids=[po.po_id for po in grp], fee=fee,
                         report_day=int(t) + 1)
            else:
                for po in grp:
                    po.inspect = False
                    self._to_balance(po, t, inspected=False)
                    self._ev(t, 'inspection_skipped', po_id=po.po_id, reason='inspection fee unaffordable')
                    self._advance(po, t)
        keep = []
        for r in self.refunds:
            if r['day'] <= t:
                self.L.post('bank', r['line'], r['amount'], cat=r['c'], memo=r['memo'])
                self._ev(t, 'escrow_refund', po_id=r['po_id'], amount=r['amount'])
            else:
                keep.append(r)
        self.refunds = keep
        if self.bill_bond and self.bond == 'continuous' and self.bond_paid_until is not None and t >= self.bond_paid_until:
            self.fin.pay_mandatory(SPEC['bond_continuous'], 'other', t, 'customs', memo='continuous bond premium')
            self.bond_paid_until = int(t) + 365
        return self.events[n0:]

    def _open(self):
        return [self.pos[k] for k in sorted(self.pos) if self.pos[k].stage in OPEN_STAGES]

    def _counter_reply(self, qid, x, t):
        q = self.quotes[qid]
        c, u = self._sup(q.supplier_id)
        ff = float(self.sup[c].floor_frac[u])
        li = self._ref_tier(q.tiers, max(q.qty, q.tiers[0][0]))
        p = q.tiers[li][1]
        floor = ff * q.base[li]
        if x >= p:
            self._note_floor(q, ff)
            return self._ev(t, 'counter_reply', quote_id=qid, result='accepted_at_quote', tiers=list(q.tiers))
        if x < floor:
            return self._ev(t, 'counter_reply', quote_id=qid, result='unchanged', tiers=list(q.tiers))
        newp = max(floor, 0.5 * (p + x))
        r = newp / p
        # R80 (finalize_eplus F1): the floor is rounded UP to the next cent (round() of max(floor, p r) could land half
        # a cent below the latent floor ff x base, e.g. base $0.13 x 0.8718 = $0.11333 -> $0.11)
        q.tiers = [(mq, max(round(pr * r, 2), math.ceil(ff * b * 100.0 - 1e-9) / 100.0))
                   for (mq, pr), b in zip(q.tiers, q.base)]
        q.counters_used += 1
        self._note_floor(q, ff)
        return self._ev(t, 'counter_reply', quote_id=qid, result='new_quote', tiers=list(q.tiers))

    def _note_floor(self, q, ff):
        """R80 bookkeeping (integration): lowest tier price over its latent floor among counteroffer outcomes."""
        r = min((pr / (ff * b)) for (mq, pr), b in zip(q.tiers, q.base) if ff * b > 0) if q.base else None
        if r is not None:
            cur = getattr(self, 'neg_min_over_floor', None)
            self.neg_min_over_floor = r if cur is None else min(cur, r)

    def _sample_arrives(self, smp_id, t):
        s = self.samples[smp_id]
        s['status'] = 'in_hand'
        self.has_sample[(s['c'], s['j'])] = True
        sid = s['supplier_id']
        if self.sampled.get(sid) is None:
            self.sampled[sid] = int(t)
            c, u = self._sup(sid)
            rf = float(self.sup[c].raise_frac[u])
            if rf > 0:
                for qid in sorted(self.quotes):
                    q = self.quotes[qid]
                    if q.supplier_id == sid and t <= q.valid_until and not q.raised:
                        q.tiers = [(mq, round(pr * (1 + rf), 2)) for mq, pr in q.tiers]
                        q.base = [b * (1 + rf) for b in q.base]
                        q.raised = True
                        self._ev(t, 'quote_raised', quote_id=qid, tiers=list(q.tiers))
        self._ev(t, 'sample_arrived', sample_id=smp_id, supplier_id=sid, tid=s['tid'])

    def _test_result(self, c, j, t):
        rec = self.tests[(c, j)]
        u = self._u(C.Purpose.TEST, 0, (CAT_ID[c], j, rec['attempt']), 1)[0]
        fail = rec['attempt'] == 0 and u < SPEC['test_fail_p']
        if not fail:
            rec.update(status='passed', pass_day=int(t), valid_until=int(t) + SPEC['test_retest_days'])
            return self._ev(t, 'test_passed', tid=rec['tid'], valid_until=rec['valid_until'])
        self._ev(t, 'test_failed', tid=rec['tid'], retest='automatic after rework')
        fee = SPEC['test_fee'][self.W.cats[c].items.child_test[j]]
        if not self.fin.pay_optional(fee, 'testing', t, creditor='lab', memo='children\'s product retest', cat=c):
            rec['status'] = 'failed'
            return self._ev(t, 'test_retest_unaffordable', tid=rec['tid'])
        a = self.test_no.get((c, j), 0)
        self.test_no[(c, j)] = a + 1
        res = C.add_business_days(int(t), SPEC['test_bdays'])
        rec.update(status='pending', attempt=a, result_day=int(res), fees=rec['fees'] + fee)
        self._sched(res, 'test', c=c, j=j)
        return None

    def _to_balance(self, po, t, inspected):
        po.stage = 'awaiting_balance'
        po.pass_day = int(t) if inspected else None
        po.due_day = int(t) + SPEC['balance_due_days'] if inspected else int(t)

    def _advance(self, po, t):
        """move a PO through every stage transition due on day t."""
        for _ in range(8):
            st = po.stage
            if st == 'requested' and t >= po.confirm_day:
                if po.preprod:
                    po.stage = 'confirmed'
                    po.start_day = po.confirm_day + self._preprod_days(po)
                else:
                    po.stage = 'in_production'
                    po.start_day = po.confirm_day
                self._production(po, po.start_day)
                self._ev(t, 'po_confirmed', po_id=po.po_id, ready_day=po.promised_ready)
            elif st == 'confirmed' and t >= po.start_day:
                po.stage = 'in_production'
            elif st == 'in_production':
                if po.fraud_kind == 1:
                    if t >= po.promised_ready + 30:
                        self._fraud_refund(po, t)
                    return
                if t < po.ready_day:
                    return
                if po.inspect:
                    po.stage = 'inspecting'
                    po.insp_day = max(int(t), po.day + SPEC['inspect_lead_days']) if po.insp_attempts == 0 else int(t)
                    po.report_day = None
                    return    # the inspection itself is run by step() after the stage pass (grouped per factory)
                self._to_balance(po, t, inspected=False)
            elif st == 'inspecting':
                if po.report_day is None or t < po.report_day:
                    return
                self._report(po, t)
                if po.stage == 'inspecting':
                    return
            elif st == 'awaiting_balance':
                if self.balance_mode == 'auto' and self._pay_balance(po, t):
                    continue
                if t > po.due_day + SPEC['balance_cancel_days']:
                    self._cancel(po, t)
                return
            else:
                return
            if po.stage == st:
                return

    def _report(self, po, t):
        po.insp_attempts += 1
        if po.fraud_kind == 2:
            self.stats['fraud_wrong'] += 1
            self.L.post('inventory_loss', 'prepaid_supplier', po.cap, cat=po.c, memo='wrong goods found at inspection')
            self._schedule_fraud_refund(po, t, po.fob_cash)
            po.stage = 'refunded'
            return self._ev(t, 'inspection_failed', po_id=po.po_id, reason='wrong goods (supplier fraud); escrow refund '
                                                                           'of the FOB paid follows')
        from scipy.stats import binom
        n_s, ac = C.iso_plan(po.qty)
        u = self._u(C.Purpose.LOT_QUALITY, 0, self._po_key(po) + (po.insp_attempts,), 1)[0]
        x = int(binom.ppf(u, n_s, po.defect_rate))
        if x > ac:
            self.stats['insp_fail'] += 1
            po.defect_rate *= 0.5
            po.ready_day = int(t) + SPEC['rework_days']
            po.stage = 'in_production'
            po.insp_day = po.report_day = None
            return self._ev(t, 'inspection_failed', po_id=po.po_id, sample=n_s, defectives=x, accept=ac,
                            reason='rework', ready_day=po.ready_day)
        self.stats['insp_pass'] += 1
        self._to_balance(po, t, inspected=True)
        return self._ev(t, 'inspection_passed', po_id=po.po_id, sample=n_s, defectives=x, accept=ac,
                        balance_due=po.due_day)

    def _cancel(self, po, t):
        self.L.post('deposit_loss', 'prepaid_supplier', po.cap, cat=po.c, memo='PO cancelled: balance 30 days late')
        po.stage = 'cancelled'
        self.cancel_ban[po.supplier_id] = int(t) + SPEC['supplier_ban_days']
        self.stats['cancelled'] += 1
        self._ev(t, 'po_cancelled', po_id=po.po_id, deposit_lost=po.cap, ban_until=self.cancel_ban[po.supplier_id])

    def _fraud_refund(self, po, t):
        self.stats['fraud_never'] += 1
        if po.fob_cash > 0:
            self.L.post('bank', 'prepaid_supplier', po.fob_cash, cat=po.c, memo='escrow refund: supplier never shipped')
        rest = po.cap - po.fob_cash
        if rest > 1e-9:
            self.L.post('other', 'prepaid_supplier', rest, cat=po.c, memo='fees lost on a fraudulent PO')
        po.stage = 'refunded'
        self._ev(t, 'po_refunded', po_id=po.po_id, refund=po.fob_cash, reason='supplier never shipped (fraud)')

    def _schedule_fraud_refund(self, po, t, amount):
        u = self._u(C.Purpose.LOT_QUALITY, 0, self._po_key(po) + (200,), 1)[0]
        lo, hi = SPEC['escrow_settle_days']
        d = int(t) + lo + min(int(u * (hi - lo + 1)), hi - lo)
        if amount > 0:
            self.refunds.append(dict(day=d, amount=round(amount, 2), c=po.c, po_id=po.po_id, line='inventory_loss',
                                     memo='escrow refund: wrong goods'))

    # ------------------------------------------------------------------------------------------ T0 / T2b logistics
    def _booking(self, po_ids, mode, t, auto=False):
        what = 'auto_booking' if auto else 'booking'
        if mode not in MODES:
            return self._reject(t, what, 'unknown mode %r' % (mode,))
        pos = []
        for pid in po_ids:
            po = self.pos.get(pid)
            if po is None or po.stage != 'ready':
                return self._reject(t, what, 'PO %r is not ready goods at the factory' % (pid,))
            if po in pos:
                return self._reject(t, what, 'PO %r listed twice' % (pid,))
            pos.append(po)
        if not pos:
            return self._reject(t, what, 'no POs')
        kg = cbm = 0.0
        per = []
        for po in pos:
            it = self.W.cats[po.c].items
            k_, v_ = po.qty * float(it.weight_lb[po.j]) * LB_KG, po.qty * float(it.vol_in3[po.j]) * IN3_CBM
            kg += k_
            cbm += v_
            per.append((k_, v_))
        r = self._rates(t)
        fr = logistics.freight(mode, kg, cbm, fax=r['fax'], lcl=r['lcl'], fbx=r['fbx'])
        if fr is None:
            return self._reject(t, what, 'mode %s refuses this shipment (%.0f kg, %.2f CBM)' % (mode, kg, cbm))
        if mode == 'express':
            for sid in sorted(set(po.supplier_id for po in pos)):
                ch = sum(max(k_, v_ * SPEC['express_dim']) for po, (k_, v_) in zip(pos, per) if po.supplier_id == sid)
                prev = sum(x[2] for x in self.express_log if x[0] == sid and x[1] > t - SPEC['aggregate_days'])
                if ch + prev > SPEC['express_cap_kg'] + 1e-9:
                    return self._reject(t, what, 'express refuses: %.0f kg from supplier %d within 7 days (300 kg cap '
                                                 'on aggregated shipments)' % (ch + prev, sid))
        c0 = pos[0].c
        if fr > 0 and not self.fin.pay_optional(fr, 'inv_transit', t, creditor='forwarder', memo='freight', cat=c0):
            return self._reject(t, what, 'freight %.2f unaffordable' % fr)
        if mode == 'express':
            for po, (k_, v_) in zip(pos, per):
                self.express_log.append((po.supplier_id, int(t), max(k_, v_ * SPEC['express_dim'])))
            self.express_log = [x for x in self.express_log if x[1] > t - 30]
        minkey = min(self._po_key(po) for po in pos)
        uu = self._u(C.Purpose.FREIGHT, t, minkey + (MODES.index(mode),), 2)
        lo, hi = logistics.transit_days_range(mode, L_door=r['L_door'])
        lo, hi = int(round(lo)), int(round(hi))
        days = lo + min(int(uu[0] * (hi - lo + 1)), hi - lo)
        if mode in ('express', 'air'):
            lead = 1
        else:
            a, b = SPEC['inland_days']
            lead = a + min(int(uu[1] * (b - a + 1)), b - a)
        arrive = int(t) + int(days)
        cday = max(int(t) + 1, arrive - lead)
        eta_n = int(t) + int(math.floor((lo + hi) / 2.0 + 0.5))            # INVENTED eta_shown (audit F10)
        eta_w = (int(t) + lo, int(t) + hi)
        sh_id = self._id('ship')
        for po, (k_, v_) in zip(pos, per):
            share = fr * (v_ / cbm if cbm > 0 else 1.0 / len(pos))
            self.L.post('inv_transit', 'prepaid_supplier', po.cap, cat=po.c, memo='PO shipped from the factory')
            po.freight += share
            po.cap += share
            po.stage, po.shipment_id, po.customs_day, po.eta = 'shipped', sh_id, cday, arrive
            po.eta_shown, po.eta_window = eta_n, eta_w
            po.mode = mode
        self.shipments[sh_id] = dict(shipment_id=sh_id, po_ids=[po.po_id for po in pos], mode=mode, book_day=int(t),
                                     customs_day=cday, arrive_day=arrive, freight=fr, kg=kg, cbm=cbm, status='in_transit',
                                     eta=eta_n, eta_window=eta_w)
        return self._ev(t, 'shipment_booked', shipment_id=sh_id, po_ids=[po.po_id for po in pos], mode=mode,
                        freight=fr, eta=eta_n, eta_window=eta_w, auto=auto)

    def step_logistics(self, t):
        """T2b: bookings, customs entries (duty and fees posted), arrivals -> fulfilment.receive_lot.
        Returns list of events."""
        n0 = len(self.events)
        for po in self._open():
            if po.stage == 'ready' and po.mode is not None and po.shipment_id is None:
                n_ev = len(self.events)
                e = self._booking([po.po_id], po.mode, t, auto=True)
                if e is not None and e.get('kind') == 'rejected':
                    if 'unaffordable' in e['reason']:
                        if po.auto_fail:                      # retried daily; reported once
                            del self.events[n_ev:]
                        po.auto_fail = True
                    else:                                     # the mode refuses: wait for a manual booking
                        e['reason'] += '; PO now waits for a ShipmentBooking'
                        po.mode = None
        today = [self.shipments[k] for k in sorted(self.shipments) if self.shipments[k]['customs_day'] == t
                 and self.shipments[k]['status'] == 'in_transit']
        if today:
            self._customs(today, t)
        for po in self._open():
            if po.stage == 'at_customs' and t >= po.eta:
                self._receive(po, t)
        return self.events[n0:]

    def _customs(self, ships, t):
        new = []
        for sh in ships:
            for pid in sh['po_ids']:
                po = self.pos[pid]
                it = self.W.cats[po.c].items
                rate = float(self.paths.tariff(it.hts[po.j], float(it.duty0[po.j]), t))
                new.append(dict(supplier_id=po.supplier_id, po_id=pid, shipment_id=sh['shipment_id'], arrive_day=int(t),
                                value=po.fob_total, kg=po.qty * float(it.weight_lb[po.j]) * LB_KG,
                                cbm=po.qty * float(it.vol_in3[po.j]) * IN3_CBM, hts=it.hts[po.j], duty_rate=rate,
                                mode=sh['mode'], duty=po.fob_total * rate, fee_paid=0.0, entry=None))
            sh['status'] = 'cleared'
        # audit S1: one booking = one entry whatever its suppliers; D45 joins today's bookings to open entries of the same
        # mode (same PO, or a shared supplier within 7 days of the entry's anchor).  Lines of earlier entries are passed
        # with their entry id (form_entries never splits them), so only entries still inside the window are needed.
        W = SPEC['aggregate_days']
        modes = set(x['mode'] for x in new)
        pos_today = set(x['po_id'] for x in new)
        live = set(e for e, rec in self.entries.items() if rec['mode'] in modes and int(t) - int(rec['first_day']) <= W)
        hist = [x for x in self.customs_lines if x['entry'] in live or x['po_id'] in pos_today]
        window = hist + new
        groups = logistics.form_entries([{k: x[k] for k in ('supplier_id', 'po_id', 'shipment_id', 'arrive_day', 'value',
                                                            'kg', 'cbm', 'hts', 'duty_rate', 'mode', 'entry')}
                                         for x in window], aggregate_days=W)
        nold = len(hist)
        covered = set()
        for grp in groups:
            idx = sorted(int(i) for i in grp)
            today_i = [i for i in idx if i >= nold]
            if not today_i:
                continue
            covered.update(today_i)
            self._price_entry([window[i] for i in idx], [window[i] for i in today_i], t)
        for i in range(nold, len(window)):
            if i not in covered:
                self._price_entry([window[i]], [window[i]], t)
        for x in new:
            po = self.pos[x['po_id']]
            amount = x['duty'] + x['fee_paid']
            if amount > 0:
                self.fin.pay_mandatory(amount, 'inv_transit', t, 'customs', memo='duty and customs fees', cat=po.c)
            po.duty += x['duty']
            po.customs_fees += x['fee_paid']
            po.cap += amount
            po.stage = 'at_customs'
        self.customs_lines.extend(new)

    def _price_entry(self, lines, today, t):
        """price one entry (`lines` = its whole line set, `today` = the lines clearing today): fees of the aggregate, the
        increment over the fees already paid is charged (never refunded) and allocated to today's lines by volume share
        (s9.1 / s9.3 "按体积份额", audit S4; value share only if no line has volume).  Entries linked by today's
        bookings are merged into the oldest one."""
        old = [x for x in lines if all(x is not y for y in today)]
        value = sum(x['value'] for x in lines)
        duty = sum(x['duty'] for x in lines)
        n_hts = len(sorted(set(str(x['hts']) for x in lines)))
        mode = today[0]['mode']
        total, br, kind = logistics.customs_fees(mode, value, duty, n_hts=n_hts, bond=self.current_bond())
        inc = max(0.0, float(total) - sum(x['fee_paid'] for x in old))
        cb = sum(x['cbm'] for x in today)
        tv = sum(x['value'] for x in today)
        for x in today:
            w = x['cbm'] / cb if cb > 0 else (x['value'] / tv if tv > 0 else 1.0 / len(today))
            x['fee_paid'] = inc * w
        olds = sorted(set(x['entry'] for x in old if x['entry'] is not None))
        merged = []
        if not olds:
            ent = self._id('entry')
            self.entries[ent] = dict(entry_id=ent, first_day=int(t), kind=kind, value=value, duty=duty, fees=float(inc),
                                     supplier_ids=sorted(set(x['supplier_id'] for x in lines)), mode=mode,
                                     po_ids=sorted(set(x['po_id'] for x in lines)),
                                     shipment_ids=sorted(set(x['shipment_id'] for x in lines
                                                             if x.get('shipment_id') is not None)))
        else:
            ent = olds[0]
            e = self.entries[ent]
            for e2 in olds[1:]:
                r2 = self.entries.pop(e2, None)
                for x in self.customs_lines:
                    if x['entry'] == e2:
                        x['entry'] = ent
                if r2 is not None:
                    merged.append(e2)
                    e.update(first_day=min(int(e['first_day']), int(r2['first_day'])), fees=e['fees'] + r2['fees'],
                             kind='formal' if 'formal' in (e['kind'], r2['kind']) else e['kind'],
                             po_ids=sorted(set(e['po_ids']) | set(r2['po_ids'])),
                             supplier_ids=sorted(set(e['supplier_ids']) | set(r2['supplier_ids'])),
                             shipment_ids=sorted(set(e.get('shipment_ids', [])) | set(r2.get('shipment_ids', []))))
            e.update(kind='formal' if (kind == 'formal' or e['kind'] == 'formal') else kind, value=value, duty=duty,
                     fees=e['fees'] + float(inc), po_ids=sorted(set(e['po_ids']) | set(x['po_id'] for x in today)),
                     supplier_ids=sorted(set(e['supplier_ids']) | set(x['supplier_id'] for x in today)),
                     shipment_ids=sorted(set(e.get('shipment_ids', [])) | set(x['shipment_id'] for x in today
                                                                              if x.get('shipment_id') is not None)))
        for x in today:
            x['entry'] = ent
        self._ev(t, 'customs_entry', entry_id=ent, entry_kind=self.entries[ent]['kind'], value=value,
                 duty=sum(x['duty'] for x in today), fees=inc, po_ids=[x['po_id'] for x in today], merged=merged)

    def _receive(self, po, t):
        po.received_day = int(t)
        sh = self.shipments.get(po.shipment_id)
        if sh is not None and all(self.pos[p].stage in ('received', 'refunded') or p == po.po_id for p in sh['po_ids']):
            sh['status'] = 'delivered'
        if po.fraud_kind == 2:
            self.stats['fraud_wrong'] += 1
            self.L.post('inventory_loss', 'inv_transit', po.cap, cat=po.c, memo='wrong goods found at the 3PL receipt')
            self._schedule_fraud_refund(po, t, po.fob_cash)
            po.stage, po.good_units = 'refunded', 0
            return self._ev(t, 'po_received', po_id=po.po_id, good_units=0,
                            reason='wrong goods (supplier fraud): lot unsellable; escrow refund of the FOB follows')
        self.L.post('inv_onhand', 'inv_transit', po.cap, cat=po.c, memo='PO received at the 3PL')
        po.good_units = po.qty
        lot = Lot(c=po.c, j=po.j, qty=po.qty, unit_cost=po.cap / po.qty, channel='A', defect_rate=po.defect_rate,
                  arrive_day=int(t), lot_id=None, source='po:%d' % po.po_id)
        lot_id = self.ful.receive_lot(lot, t)
        po.stage = 'received'
        return self._ev(t, 'po_received', po_id=po.po_id, lot_id=lot_id, qty=po.qty, landed_unit_cost=po.cap / po.qty)

    # ------------------------------------------------------------------------------------------ queries
    def tested_ok(self, c, j, t):
        """children's-product test valid on day t (listing gate, s9.0 / s13)."""
        rec = self.tests.get((c, int(j)))
        return bool(rec and rec.get('pass_day') is not None and rec['pass_day'] <= t < rec['pass_day']
                    + SPEC['test_retest_days'])

    def needs_test(self, c, j):
        return self.W.cats[c].items.child_test[int(j)] in SPEC['test_fee']

    def pipeline(self, t, unshipped_zero=False):
        """for the liquidation equity: [(cash_paid, landed_per_unit, qty, 'A', c, j)] of prepaid / in-transit POs.
        unshipped_zero=True (bankruptcy L_b, s10 "破产时未发货订单的供应商定金计为 0", D87) counts the DEPOSIT of a PO
        not yet shipped as 0 (deposit_paid, incl. a sample credit); its other capitalised payments (a paid balance,
        payment fees, inspection) keep their value (audit F9)."""
        out = []
        for po in self._open():
            if po.cap <= 0:
                continue
            landed = (po.fob_total + po.cap - po.fob_cash - po.credit) / po.qty
            cash = po.cap
            if unshipped_zero and po.stage not in ('shipped', 'at_customs'):
                cash = max(0.0, po.cap - po.deposit_paid)
            out.append((cash, landed, int(po.qty), 'A', po.c, int(po.j)))
        return out

    def open_units(self, c):
        """units of confirmed, not cancelled, not yet received POs per template [n] (listing gate D93)."""
        out = np.zeros(self.W.cats[c].items.n, np.int64)
        for po in self._open():
            if po.c == c and po.stage != 'requested':
                out[po.j] += po.qty
        return out

    def shipped_units(self, c):
        """units on the water / in the air or at customs per template [n] (observation in_transit_A)."""
        out = np.zeros(self.W.cats[c].items.n, np.int64)
        for po in self._open():
            if po.c == c and po.stage in ('shipped', 'at_customs'):
                out[po.j] += po.qty
        return out

    def latest_supplier(self, c, j):
        """supplier of the most recent PO of item j (frozen tail rule of s10); None if item j never had a PO -- the
        frozen baseline then applies the s9.3 rule (inquire the 3 lowest-listed suppliers, cheapest valid quote; D82)."""
        return self.last_supplier.get((c, int(j)))

    def formal_entries_12m(self, t):
        return int(sum(1 for e in self.entries.values() if e['kind'] == 'formal' and e['first_day'] > t - 365))

    def pending_refunds(self):
        """escrow refunds approved but not yet paid ($; not booked until paid)."""
        return float(sum(r['amount'] for r in self.refunds))

    def view(self, t):
        """observation 'supply' part (quotes, inquiries, RFQ count this month, negotiations, samples, tests, POs, ready
        goods, shipments, entries, escrow claims).  No latent supplier traits."""
        tidof = lambda c, j: str(self.W.cats[c].items.tid[j])   # noqa: E731
        quotes = [dict(quote_id=q.quote_id, supplier_id=q.supplier_id, tid=tidof(q.c, q.j), kind=q.kind,
                       tiers=list(q.tiers), valid_until=q.valid_until, day=q.day, counters_used=q.counters_used,
                       via=q.source) for q in (self.quotes[k] for k in sorted(self.quotes)) if t <= q.valid_until]
        m = C.month_index(t)
        inq = [{k: v for k, v in r.items() if not k.startswith('_')} for r in self.inquiries if r['day'] > t - 60]
        neg = {}
        for sid in sorted(set(list(self.counter_days) + list(self.patience_ban) + list(self.cancel_ban))):
            neg[sid] = dict(counters_30d=sum(1 for d in self.counter_days.get(sid, []) if d > t - SPEC['patience_window']),
                            refused_until=max(self.patience_ban.get(sid, -1), self.cancel_ban.get(sid, -1)))
        pos = []
        for po in (self.pos[k] for k in sorted(self.pos)):
            if po.stage not in OPEN_STAGES and t - (po.received_day if po.received_day is not None else po.day) > 120:
                continue
            shown_ready = po.ready_day if (po.ready_day is not None and po.stage not in ('requested', 'confirmed',
                                                                                      'in_production')) \
                else po.promised_ready
            pos.append(dict(po_id=po.po_id, quote_id=po.quote_id, supplier_id=po.supplier_id, tid=tidof(po.c, po.j),
                            kind=po.kind, qty=po.qty,
                            unit_price=po.unit_price, fob=po.fob_total, stage=po.stage, day=po.day, ready_day=shown_ready,
                            eta=po.eta_shown if po.stage == 'shipped' else po.eta,
                            eta_window=po.eta_window, mode=po.mode, inspect=po.inspect, deposit_paid=po.deposit_paid,
                            balance_paid=po.balance_paid, balance_due=po.due_day, shipment_id=po.shipment_id,
                            landed_so_far=po.cap, good_units=po.good_units))
        return dict(quotes=quotes, inquiries=inq,
                    rfqs=dict(month_count=sum(1 for r in self.rfqs if r['month'] == m), limit=SPEC['rfq_per_month'],
                              recent=[{k: v for k, v in r.items() if k != 'n_quotes'}       # audit S7: the realised
                                      for r in self.rfqs if r['day'] > t - 60]),             # count is not public
                    negotiations=neg,
                    samples=[{k: v for k, v in s.items() if k not in ('credit_ok', 'c', 'j')}
                             for s in (self.samples[k] for k in sorted(self.samples))],
                    tests={r['tid']: dict(status=r['status'], result_day=r['result_day'], valid_until=r['valid_until'])
                           for r in (self.tests[k] for k in sorted(self.tests))},
                    pos=pos, ready_goods=[p['po_id'] for p in pos if p['stage'] == 'ready'],
                    shipments=[{k: v for k, v in s.items()                       # audit F10: the realised transit
                                if s['status'] != 'in_transit' or k not in ('customs_day', 'arrive_day')}   # draw shows
                               for s in (self.shipments[k] for k in sorted(self.shipments))     # at customs only
                               if s['status'] != 'delivered' or t - s['arrive_day'] <= 60],
                    entries=[dict(e) for e in (self.entries[k] for k in sorted(self.entries)) if e['first_day'] > t - 365],
                    escrow_claims=[dict(x) for x in self.claims if x['day'] > t - 120],
                    bond=self.current_bond(), balance_payments=self.balance_mode,
                    formal_entries_12m=self.formal_entries_12m(t))
