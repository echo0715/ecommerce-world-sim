"""sim05.aftersales -- s6 returns, refunds, chargebacks, satisfaction, stars, reviews, tickets (owner WP1).

Our shop only; rivals' after-sales are expected values inside rivals.py (return rate rho model, expected stars).

Per delivered order (Purpose.AFTERSALE uniforms keyed by the order's PURCHASE day and its uid, D60):
  defective ~ Bernoulli(lot defect rate of the shipped unit's lot)
  Pr(return) = logistic(rho0[c] + rho_late late + rho_def defective + rho_fast fast_promise + rho_pol leniency)
  return lag U(ret_lag); approved (rule) -> refund the full amount paid (p + shipfee), seller pays return postage at the
  return day's table (D42), 3PL returns fee; resellable unless defective, else 20 % of non-defects unsellable (u_nr ~ 0.3)
  refused -> chargeback w.p. pi_cb_refuse, satisfaction - tau_refuse, customer never repeats
  Pr(chargeback) = 1 - (1 - 1.6 bp)(1 - pi_cb_refuse 1[refused])(1 - pi_inr 1[late > 7 d])(1 - pi_ign 1[ticket ignored])
  satisfaction = q[j] - tau_late min(late, 10)/3 - tau_def defective + tau_cs 1[ticket solved] - tau_ign 1[ignored] + noise
  stars by thresholds star_thr; review w.p. q_rev[j], visible after rev_lag days (and from the next day at the earliest)
  seller cancellation = 10 days late (D43)

Timeline of one order (WP1, MODULE_INVENTED):
  return labels are posted dr fulfilment / cr ap(threepl) and billed once per day to the 3PL, due on the next first of
  a month (with the monthly 3PL bill).
  delivery day d  (T8): defect, ticket (answered / ignored by the ticket rule in force), return wish, lag, resale,
                  review and noise uniforms are drawn (8 streams of Purpose.AFTERSALE keyed (purchase day, slot), ids =
                  order uids); a late delivery multiplies the customer's lambda by speed_mult(late days).
  no return wish: review posted on d + rev_lag; chargeback (base / > 7 days late / ignored ticket) filed on d, debited
                  on d + cb_lag.
  return wish:    request on d + lag; decision by the return rule ('approve_all' | 'refuse_all' | 'manual': decided by
                  Action.return_decisions, undecided requests are approved after 7 days); approved -> refund of the
                  amount paid (Processor.refund), return label (dr fulfilment / cr ap threepl), 3PL return
                  (fulfilment.receive_return); refused -> customer never repeats (OurCustomers.no_repeat), chargeback
                  with pi_cb_refuse filed on the decision day, debited on max(d + cb_lag, decision + 1); the review is
                  posted on max(d + rev_lag, decision day) so it knows the outcome.
  reviews are written into the category MarketState at T8 (visible from the next day's T4): AfterSales.step keeps the
  review fields of OUR items (owner == -1): nrev_ring[t % 365], nrev365, nrev_total, rate_w, rate_ws (daily decay
  e^(-1/180) then today's reviews).  rivals.post_sales must only touch rival items (owner > 0).
Delivered.day is the PURCHASE day (draw key); the delivery day is Delivered.deliver_day if given (orders registered at
ship time), else the day on_delivered is called.  Delivered.amount is the total paid (p + shipfee).
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import inspect
import math

import numpy as np

from . import common as C
from .constants import CATS, SPEC, INVENTED

MODULE_INVENTED = {
    'aftersale_slots': (dict(DEFECT=0, TICKET=1, RETURN=2, LAG=3, RESALE=4, CB=5, REVIEW=6, NOISE=7),
                        'D60: one Purpose.AFTERSALE stream per quantity, keyed (purchase day, slot), ids = order uids'),
    'ticket_prob': ('p_ticket0 + p_ticket_late 1[late] + p_ticket_def 1[defective] (v04)', 's6 tickets [assumption]'),
    'default_rules': (dict(return_rule='approve_all', ticket_rule='answer'), 's6 / s9.5: the baseline approves every '
                                                                             'return and answers tickets'),
    'manual_return_timeout': (7, 's6 silent: a request undecided 7 days after it arrived is approved'),
    'review_day_return_orders': ('max(delivery + rev_lag, decision day)', 's6: the review of an order whose return '
                                 'was refused carries -tau_refuse, so it is written once the decision is known'),
    'chargeback_timing': ('filed on the delivery day (base, late, ignored) or the refusal day, debited cb_lag (30) days '
                          'after delivery and at least one day after filing; pending between filing and debit (s10 '
                          'liquidation "待处理拒付")', 'v04 cb_lag'),
    'no_cb_after_refund': ('an approved return never leads to a chargeback', 'v04'),
    'defect_resale': ('defectives are never resellable (also wholesale units); a returned defective of a wholesale (B) '
                      'lot is exchanged by the wholesaler (fulfilment b_defect_exchange, loss 0)',
                      's6 "次品不能再售"; s9.2 "次品可退换，次品损失按 0 计" (audit S3)'),
    'cancel_review': ('a seller-cancelled order is refunded at once (dr deferred_rev / cr processor), counts as 10 days '
                      'late for the review (w.p. q_rev) and for speed_mult; no return, no chargeback', 'D43'),
    'late_indicator': ('late = 1[late days > 0] in the return and ticket models', 's5 "late = days > promise"'),
    'expected_refund_prob': ('E over the lot defect rate: (1 - theta) logistic(z | 0) + theta logistic(z | 1) with the '
                             'order\'s known late / fast / leniency covariates', 'D80 "model probability"'),
}
MODULE_NOT_IMPLEMENTED = [
    'D42: return postage uses the parcel\'s postage at the return day\'s list only when AfterSales gets postage_fn and '
    'the order\'s region; otherwise Delivered.return_postage (the delivery day\'s list) is used, which differs only if a '
    'USPS list changes inside the 3-21-day return lag.',
    's6: tickets carry no cost and no response time; "answered" means solved on time (the full-benchmark agent time is '
    'not modelled).',
]
MODULE_SPEC_NOTES = [
    'D80 vs s10: s10 says expected refunds cover orders "shipped in the last 30 days and inside the return window", D80 '
    'says "delivered".  Orders registered at ship time (Delivered.deliver_day in the future) are counted from '
    'registration, so both readings are covered when WP7 registers at T7.',
    's6: "此后不再复购" read as applying to every refused return (not only those that end in a chargeback), as v04 did.',
]

SLOT = MODULE_INVENTED['aftersale_slots'][0]
RETURN_RULES = ('approve_all', 'refuse_all', 'manual')
TICKET_RULES = ('answer', 'ignore')


def _inv(inv):
    return INVENTED if inv is None else inv


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


_ERF = np.frompyfunc(math.erf, 1, 1)


def _ncdf(x):
    """vectorised standard normal CDF (common._phi is scalar-only)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _ERF(x / math.sqrt(2.0)).astype(float))


def return_prob(rho0, rho_pol, late, defective, fast_promise, leniency, inv=None):
    """s6 logistic return probability (vectorised).  inv: INVENTED dict (rho_late, rho_def, rho_fast)."""
    I = _inv(inv)
    z = (np.asarray(rho0, dtype=float) + I['rho_late'] * np.asarray(late, dtype=float)
         + I['rho_def'] * np.asarray(defective, dtype=float) + I['rho_fast'] * np.asarray(fast_promise, dtype=float)
         + np.asarray(rho_pol, dtype=float) * np.asarray(leniency, dtype=float))
    return _sigmoid(z)


def chargeback_prob(refused, late_days, ticket_ignored, pi_cb_refuse, inv=None):
    """s6 Pr(chargeback) (vectorised)."""
    I = _inv(inv)
    return 1.0 - ((1.0 - SPEC['cb_base']) * (1.0 - pi_cb_refuse * np.asarray(refused, dtype=float))
                  * (1.0 - I['pi_inr'] * (np.asarray(late_days, dtype=float) > 7))
                  * (1.0 - I['pi_ign'] * np.asarray(ticket_ignored, dtype=float)))


def stars_from_satisfaction(sat, thresholds):
    """1..5 stars by cutting satisfaction at the four thresholds (vectorised)."""
    s = np.asarray(sat, dtype=float)
    thr = np.asarray(thresholds, dtype=float)
    return 1 + (s[..., None] > thr).sum(-1)


def star_pmf(quality, p_late, late_days_mean, inv=None, theta_def=0.0, p_answer=1.0, refused_p=0.0):
    """pmf over 1..5 stars of one review (shape quality.shape + (5,)) under a service level: late w.p. p_late with
    min(late_days_mean, 10) days, defective w.p. theta_def, ticket w.p. p_ticket(late, def) answered w.p. p_answer,
    refused return w.p. refused_p; satisfaction noise N(0, sat_noise_sd^2) (added by WP1 for rivals' Poisson stars, D51)."""
    I = _inv(inv)
    q = np.asarray(quality, dtype=float)
    thr = np.asarray(I['star_thr'], dtype=float)
    sd = float(I.get('sat_noise_sd', 1.0))
    dl = min(float(late_days_mean), 10.0)
    ge = np.zeros(q.shape + (4,))                  # P(stars >= k + 2) = P(sat > thr_k)
    for late, pl in ((0, 1.0 - p_late), (1, p_late)):
        for de, pd in ((0, 1.0 - theta_def), (1, theta_def)):
            if pl * pd <= 0:
                continue
            pt = min(1.0, I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * de)
            base = -I['tau_late'] * dl / 3.0 * late - I['tau_def'] * de
            for tk, ptk in ((0, 1.0 - pt), (1, pt * p_answer), (2, pt * (1.0 - p_answer))):
                for rf, pr in ((0, 1.0 - refused_p), (1, refused_p)):
                    w = pl * pd * ptk * pr
                    if w <= 0:
                        continue
                    shift = base + (I['tau_cs'] if tk == 1 else -I['tau_ign'] if tk == 2 else 0.0) \
                        - I['tau_refuse'] * rf
                    ge += w * (1.0 - _ncdf((thr - (q[..., None] + shift)) / sd))
    pmf = np.empty(q.shape + (5,))
    pmf[..., 0] = 1.0 - ge[..., 0]
    for k in range(1, 4):
        pmf[..., k] = ge[..., k - 1] - ge[..., k]
    pmf[..., 4] = ge[..., 3]
    return pmf


def expected_stars(quality, p_late, late_days_mean, inv=None, theta_def=0.0, p_answer=1.0):
    """expected star value of a review for items of quality q under a service level (rivals, warm-up steady state)."""
    return star_pmf(quality, p_late, late_days_mean, inv, theta_def=theta_def, p_answer=p_answer) @ np.arange(1.0, 6.0)


def rating_update(rate_w, rate_ws, new_counts, new_star_sums, tau=180.0):
    """daily recursion of the exponentially weighted review sums: w <- w e^(-1/tau) + n_new; ws <- ws e^(-1/tau) + sum stars.
    Returns (rate_w, rate_ws).  rating_eff = (m 4 + ws) / (m + w) (s3)."""
    dec = math.exp(-1.0 / tau)
    return (np.asarray(rate_w, dtype=float) * dec + np.asarray(new_counts, dtype=float),
            np.asarray(rate_ws, dtype=float) * dec + np.asarray(new_star_sums, dtype=float))


def rating_eff(rate_w, rate_ws):
    """s3 shrunk rating (m = 10, prior 4.0) (added by WP1)."""
    m, p = SPEC['rating_m'], SPEC['rating_prior']
    return (m * p + np.asarray(rate_ws, dtype=float)) / (m + np.asarray(rate_w, dtype=float))


def speed_mult(late_days, k_speed=0.03):
    """s7 'actual delivery speed adjusts lambda_i': multiplier on lambda after a delivery (v04 rule)."""
    d = np.asarray(late_days, dtype=float)
    return np.where(d > 0, np.exp(-k_speed * np.minimum(d, 10.0)), 1.0)


@dataclass
class Delivered:
    """one delivered order: order_id, day, c, j, cust (index in OurCustomers or -1), amount, shipfee, late_days,
    fast_promise, lot_defect_rate, return_postage ($ at the delivery day's table).

    WP1: `day` is the PURCHASE day (key of the AFTERSALE draws); amount = total paid (p + shipfee).  Optional fields
    (added by WP1): region (0..3, for postage_fn), unit_cost (lot cost of the shipped unit, for fulfilment.receive_return),
    channel ('A' / 'B'), deliver_day (None = the day on_delivered is called), leniency (our leniency when the order was
    placed; None = AfterSales.leniency)."""
    order_id: int
    day: int
    c: str
    j: int
    cust: int
    amount: float
    shipfee: float
    late_days: float
    fast_promise: bool
    lot_defect_rate: float
    return_postage: float
    region: int = -1
    unit_cost: float = float('nan')
    channel: str = ''
    deliver_day: Optional[int] = None
    leniency: Optional[float] = None


class _Order:
    __slots__ = ('oid', 'pday', 'dday', 'c', 'j', 'cust', 'amount', 'late_days', 'fast', 'defect', 'ticket', 'lenv',
                 'wants', 'lag', 'resale', 'u_cb', 'review', 'noise', 'region', 'unit_cost', 'channel', 'postage',
                 'p_ret', 'answered', 'ignored', 'refused', 'status', 'rid', 'decision_day', 'req_day', 'cb', 'theta')

    def __init__(self):
        self.theta = 0.0
        self.answered = self.ignored = self.refused = False
        self.status = 'shipped'
        self.rid = -1
        self.decision_day = self.req_day = None
        self.cb = False


def _get(o, k, default=None):
    return getattr(o, k, default) if not isinstance(o, dict) else o.get(k, default)


def _takes_kw(fn, name):
    """True if callable fn accepts keyword `name` (or **kwargs)."""
    if fn is None:
        return False
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())


class AfterSales:
    """Queues of returns, refunds, reviews, tickets and chargebacks; step(t) runs T8 in the s12 order."""

    def __init__(self, world, run_seed, ledger, processor, fulfilment, finance, postage_fn=None, leniency=None):
        """postage_fn (added by WP1): f(c, j, region, t) -> $ outbound postage of item j to region at day t's list (D42);
        leniency: our starting leniency (default: ShopStatic.leniency[0] of the first category, else 0.5)."""
        self.world = world
        self.ws = int(world.seed)
        self.rs = int(run_seed)
        self.L = ledger
        self.proc = processor
        self.ful = fulfilment
        self.fin = finance
        self.postage_fn = postage_fn
        self._ret_kw = _takes_kw(getattr(fulfilment, 'receive_return', None), 'defective')
        self.I = INVENTED
        self.return_rule = MODULE_INVENTED['default_rules'][0]['return_rule']
        self.ticket_rule = MODULE_INVENTED['default_rules'][0]['ticket_rule']
        self.decisions = {}
        if leniency is None:
            leniency = 0.5
            for c in CATS:
                if c in world.cats:
                    v = float(world.cats[c].shops.leniency[0])
                    leniency = v if v == v else 0.5
                    break
        self.leniency = float(leniency)
        self.pcb = float((getattr(world, 'params', None) or {}).get('pi_cb_refuse', SPEC['pi_cb_cap']))
        self._cat = {}
        for c, cw in world.cats.items():
            it, par = cw.items, cw.params
            self._cat[c] = dict(rho0=float(par.rho0), rho_pol=float(par.rho_pol), quality=np.asarray(it.quality, float),
                                q_rev=np.asarray(it.q_rev, float), tid=it.tid, own=np.flatnonzero(it.owner == -1),
                                n=it.n)
        self.by_deliver = {}            # delivery day -> [_Order]
        self.ev_request = {}            # day -> [_Order]
        self.ev_review = {}             # day -> [_Order]
        self.ev_cb = {}                 # debit day -> [_Order]
        self.open_requests = {}         # return id -> _Order (manual rule)
        self.exp_bucket = {}            # delivery day -> $ sum p_ret x amount of orders without a request yet
        self.pending_cb = 0.0
        self.cust_queue = []            # (c, cust, mult, no_repeat) for the next step (cancellations)
        self.returns_log = []           # [return id, order id, purchase day, request day, c, tid, amount, status]
        self.reviews_log = []           # (day, c, tid, stars)
        self.tickets = deque()          # (day, order id, c, tid, status)
        self.next_rid = 0
        self._labels = 0.0              # return labels of the day, billed with the 3PL (due next first of a month)
        self.totals = dict(delivered=0, late=0, tickets=0, ignored=0, requests=0, refunds=0, refunded=0.0, refused=0,
                           chargebacks=0, cb_amount=0.0, reviews=0, stars=0.0, cancelled=0, cancel_refunded=0.0,
                           return_postage=0.0)

    # ------------------------------------------------------------------------------------------ rules
    def set_rules(self, return_rule=None, ticket_rule=None, decisions=None, leniency=None):
        if return_rule is not None:
            if return_rule not in RETURN_RULES:
                raise ValueError('return_rule must be one of %s' % (RETURN_RULES,))
            self.return_rule = return_rule
        if ticket_rule is not None:
            if ticket_rule not in TICKET_RULES:
                raise ValueError('ticket_rule must be one of %s' % (TICKET_RULES,))
            self.ticket_rule = ticket_rule
        if decisions:
            self.decisions.update({int(k): bool(v) for k, v in decisions.items()})
        if leniency is not None:
            self.leniency = float(leniency)

    # ------------------------------------------------------------------------------------------ draws
    def _uniforms(self, pday, uids):
        ids = np.asarray(uids, dtype=np.uint64)
        return {k: C.uniforms(C.stream_key(self.ws, self.rs, int(pday), C.Purpose.AFTERSALE, s), ids)
                for k, s in SLOT.items()}

    def draws(self, pday, uids, c, j, late_days, fast, lot_defect_rate, leniency):
        """vectorised outcomes of orders bought on `pday` (added by WP1; pure function of the keys, used by
        on_delivered and by tests): dict of arrays defect, ticket, wants, lag, resale, review, noise, u_cb, p_ret."""
        I = self.I
        cp = self._cat[c]
        U = self._uniforms(pday, uids)
        j = np.asarray(j, dtype=np.int64)
        late = (np.asarray(late_days, dtype=float) > 0).astype(float)
        theta = np.asarray(lot_defect_rate, dtype=float)
        defect = U['DEFECT'] < theta
        ticket = U['TICKET'] < I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * defect
        lenv = np.asarray(leniency, dtype=float)
        p = return_prob(cp['rho0'], cp['rho_pol'], late, defect, fast, lenv, I)
        wants = U['RETURN'] < p
        lo, hi = I['ret_lag']
        lag = lo + np.floor(U['LAG'] * (hi - lo + 1)).astype(np.int64)
        resale = (~defect) & (U['RESALE'] >= SPEC['noresale_share'])
        review = U['REVIEW'] < cp['q_rev'][j]
        noise = I['sat_noise_sd'] * C._ndtri(np.clip(U['NOISE'], 1e-12, 1 - 1e-12))
        p_ret = (1 - theta) * return_prob(cp['rho0'], cp['rho_pol'], late, 0.0, fast, lenv, I) \
            + theta * return_prob(cp['rho0'], cp['rho_pol'], late, 1.0, fast, lenv, I)
        return dict(defect=defect, ticket=ticket, wants=wants, lag=lag, resale=resale, review=review, noise=noise,
                    u_cb=U['CB'], p_ret=p_ret, p_return=p)

    # ------------------------------------------------------------------------------------------ T8 entry points
    def on_delivered(self, orders, t, leniency=None):
        """register delivered orders (list of Delivered); draws defect / return / ticket / review / chargeback outcomes
        from Purpose.AFTERSALE (decisions that depend on the agent's rules are taken when due).

        WP1: orders may also be dicts with the Delivered field names; leniency overrides the default for orders
        without their own.  Orders with a future deliver_day are queued until that day."""
        t = int(t)
        if not orders:
            return 0
        groups = {}
        for o in orders:
            groups.setdefault((int(_get(o, 'day')), _get(o, 'c')), []).append(o)
        lv_default = self.leniency if leniency is None else float(leniency)
        n = 0
        for (pday, c) in sorted(groups):
            g = groups[(pday, c)]
            uids = [int(_get(o, 'order_id')) for o in g]
            lenv = [lv_default if _get(o, 'leniency') is None else float(_get(o, 'leniency')) for o in g]
            D = self.draws(pday, uids, c, [_get(o, 'j') for o in g], [float(_get(o, 'late_days', 0.0)) for o in g],
                           [float(bool(_get(o, 'fast_promise', False))) for o in g],
                           [float(_get(o, 'lot_defect_rate', 0.0)) for o in g], lenv)
            for i, o in enumerate(g):
                r = _Order()
                r.oid, r.pday, r.c, r.j = uids[i], pday, c, int(_get(o, 'j'))
                dd = _get(o, 'deliver_day')
                r.dday = t if dd is None else int(dd)
                r.cust = int(_get(o, 'cust', -1))
                r.amount = float(_get(o, 'amount'))
                r.late_days = float(_get(o, 'late_days', 0.0))
                r.fast = bool(_get(o, 'fast_promise', False))
                r.lenv = lenv[i]
                r.defect, r.ticket, r.wants = bool(D['defect'][i]), bool(D['ticket'][i]), bool(D['wants'][i])
                r.lag, r.resale, r.review = int(D['lag'][i]), bool(D['resale'][i]), bool(D['review'][i])
                r.noise, r.u_cb, r.p_ret = float(D['noise'][i]), float(D['u_cb'][i]), float(D['p_ret'][i])
                r.region = int(_get(o, 'region', -1))
                r.unit_cost = float(_get(o, 'unit_cost', float('nan')))
                r.channel = _get(o, 'channel', '')
                r.theta = float(_get(o, 'lot_defect_rate', 0.0) or 0.0)
                r.postage = float(_get(o, 'return_postage', 0.0))
                self.by_deliver.setdefault(r.dday, []).append(r)
                self.exp_bucket[r.dday] = self.exp_bucket.get(r.dday, 0.0) + r.p_ret * r.amount
                n += 1
        return n

    def _file_cb(self, r, t):
        r.cb = True
        dd = max(r.dday + self.I['cb_lag'], int(t) + 1)
        self.ev_cb.setdefault(dd, []).append(r)
        self.pending_cb += r.amount + SPEC['cb_fee']

    def _approve(self, r, t, counts):
        r.status = 'refunded'
        r.decision_day = t
        self.proc.refund(r.oid, r.amount, t, r.c)
        lab = r.postage
        if self.postage_fn is not None and r.region >= 0:
            lab = float(self.postage_fn(r.c, r.j, r.region, t))
        if lab > 0:
            self.L.post('fulfilment', 'ap', lab, cat=r.c, creditor='threepl', memo='return label')
            self._labels += lab
        if self.ful is not None:
            ch = r.channel if r.channel in ('A', 'B') else None
            if ch is None:
                self.ful.receive_return(r.c, r.j, bool(r.resale), r.unit_cost, t)
            else:                                                 # WP3: the lot's channel of the shipped unit
                kw = dict(qty=1, channel=ch)
                if self._ret_kw:                                  # S3: B defectives are exchanged (fulfilment)
                    kw.update(defective=bool(r.defect), lot_defect_rate=float(r.theta), order_id=int(r.oid))
                self.ful.receive_return(r.c, r.j, bool(r.resale), r.unit_cost, t, **kw)
        self.totals['refunds'] += 1
        self.totals['refunded'] += r.amount
        self.totals['return_postage'] += lab
        counts['refunds'] += 1
        counts['refunded'] += r.amount
        if r.review:
            self.ev_review.setdefault(max(r.dday + self.I['rev_lag'], t), []).append(r)
        self._log_status(r)

    def _refuse(self, r, t, counts, market_by_cat):
        r.status = 'refused'
        r.refused = True
        r.decision_day = t
        self.totals['refused'] += 1
        counts['refused'] += 1
        self._customer(r.c, r.cust, 1.0, True, market_by_cat)
        if r.u_cb < float(chargeback_prob(True, r.late_days, r.ignored, self.pcb, self.I)):
            self._file_cb(r, t)
        if r.review:
            self.ev_review.setdefault(max(r.dday + self.I['rev_lag'], t), []).append(r)
        self._log_status(r)

    def _log_status(self, r):
        if r.rid >= 0:
            self.returns_log[r.rid][7] = r.status

    def _customer(self, c, cust, mult, no_repeat, market_by_cat):
        if cust is None or cust < 0:
            return
        m = (market_by_cat or {}).get(c)
        if m is None:
            if market_by_cat is None:
                self.cust_queue.append((c, cust, mult, no_repeat))
            return
        ours = m.ours
        if cust >= ours.n:
            return
        if mult != 1.0:
            ours.mult[cust] *= mult
        if no_repeat:
            ours.no_repeat[cust] = True

    def cancel(self, order_ids, t, orders=None):
        """seller cancellation of unshipped orders: refund, satisfaction as 10 days late.

        WP1: `orders` (list of Delivered-like records / dicts with order_id, day (purchase), c, j, cust, amount) gives
        the amounts; ids without a record are ignored.  Refund dr deferred_rev / cr processor (never shipped)."""
        t = int(t)
        recs = {int(_get(o, 'order_id')): o for o in (orders or [])}
        late = float(SPEC['cancel_as_late_days'])
        n = 0
        for oid in order_ids:
            o = recs.get(int(oid))
            if o is None:
                continue
            c, j, pday = _get(o, 'c'), int(_get(o, 'j')), int(_get(o, 'day'))
            amt = float(_get(o, 'amount'))
            self.proc.refund(int(oid), amt, t, c, dr='deferred_rev')
            U = self._uniforms(pday, [int(oid)])
            r = _Order()
            r.oid, r.pday, r.dday, r.c, r.j = int(oid), pday, t, c, j
            r.cust, r.amount, r.late_days, r.fast = int(_get(o, 'cust', -1)), amt, late, False
            r.defect = r.ticket = r.wants = r.resale = False
            r.lenv, r.lag, r.u_cb, r.p_ret = self.leniency, 0, 1.0, 0.0
            r.review = bool(U['REVIEW'][0] < self._cat[c]['q_rev'][j])
            r.noise = float(self.I['sat_noise_sd'] * C._ndtri(np.clip(U['NOISE'], 1e-12, 1 - 1e-12))[0])
            r.region, r.unit_cost, r.channel, r.postage = -1, float('nan'), '', 0.0
            r.status = 'cancelled'
            if r.review:
                self.ev_review.setdefault(t + self.I['rev_lag'], []).append(r)
            self.cust_queue.append((c, r.cust, float(speed_mult(late, self.I['k_speed'])), False))
            self.totals['cancelled'] += 1
            self.totals['cancel_refunded'] += amt
            n += 1
        return n

    def step(self, t, market_by_cat):
        """T8: returns and refunds -> reviews (written into market.items nrev_ring / rate sums, visible next day) ->
        chargebacks (Processor.chargeback; closure check) ; returns dict of the day's counts for records."""
        t = int(t)
        I = self.I
        counts = dict(delivered=0, late=0, tickets=0, ignored=0, requests=0, refunds=0, refunded=0.0, refused=0,
                      chargebacks=0, cb_amount=0.0, reviews=0, cancelled=0)
        if market_by_cat is not None and self.cust_queue:
            q, self.cust_queue = self.cust_queue, []
            for (c, cust, mult, nr) in q:
                self._customer(c, cust, mult, nr, market_by_cat)
        # 1. deliveries
        for r in self.by_deliver.pop(t, []):
            r.status = 'delivered'
            counts['delivered'] += 1
            late = r.late_days > 0
            if late:
                counts['late'] += 1
                self._customer(r.c, r.cust, float(speed_mult(r.late_days, I['k_speed'])), False, market_by_cat)
            if r.ticket:
                r.answered = self.ticket_rule == 'answer'
                r.ignored = not r.answered
                counts['tickets'] += 1
                counts['ignored'] += int(r.ignored)
                self.tickets.append((t, r.oid, r.c, str(self._cat[r.c]['tid'][r.j]),
                                     'answered' if r.answered else 'ignored'))
            if r.wants:
                self.ev_request.setdefault(t + r.lag, []).append(r)
            else:
                if r.review:
                    self.ev_review.setdefault(t + I['rev_lag'], []).append(r)
                if r.u_cb < float(chargeback_prob(False, r.late_days, r.ignored, self.pcb, I)):
                    self._file_cb(r, t)
        while self.tickets and self.tickets[0][0] < t - 30:
            self.tickets.popleft()
        # 2. return requests and decisions
        for r in self.ev_request.pop(t, []):
            counts['requests'] += 1
            self.totals['requests'] += 1
            r.req_day = t
            self.exp_bucket[r.dday] = self.exp_bucket.get(r.dday, 0.0) - r.p_ret * r.amount
            r.rid = self.next_rid
            self.next_rid += 1
            r.status = 'requested'
            self.returns_log.append([r.rid, r.oid, r.pday, t, r.c, str(self._cat[r.c]['tid'][r.j]), r.amount, r.status])
            if self.return_rule == 'approve_all':
                self._approve(r, t, counts)
            elif self.return_rule == 'refuse_all':
                self._refuse(r, t, counts, market_by_cat)
            else:
                self.open_requests[r.rid] = r
        if self.open_requests:
            for rid in sorted(self.open_requests):
                r = self.open_requests[rid]
                dec = self.decisions.pop(rid, None)
                if dec is None and t - r.req_day >= MODULE_INVENTED['manual_return_timeout'][0]:
                    dec = True
                if dec is None:
                    continue
                del self.open_requests[rid]
                if dec:
                    self._approve(r, t, counts)
                else:
                    self._refuse(r, t, counts, market_by_cat)
        self.decisions = {k: v for k, v in self.decisions.items() if k in self.open_requests}
        # 3. reviews posted today (visible tomorrow)
        rev = self.ev_review.pop(t, [])
        new = {}
        thr = I['star_thr']
        for r in rev:
            cp = self._cat[r.c]
            sat = (cp['quality'][r.j] - I['tau_late'] * min(r.late_days, 10.0) / 3.0 - I['tau_def'] * r.defect
                   + I['tau_cs'] * r.answered - I['tau_ign'] * r.ignored - I['tau_refuse'] * r.refused + r.noise)
            st = int(stars_from_satisfaction(sat, thr))
            a = new.get(r.c)
            if a is None:
                a = new[r.c] = (np.zeros(cp['n']), np.zeros(cp['n']))
            a[0][r.j] += 1.0
            a[1][r.j] += st
            self.reviews_log.append((t, r.c, str(cp['tid'][r.j]), st))
            counts['reviews'] += 1
            self.totals['reviews'] += 1
            self.totals['stars'] += st
        if market_by_cat is not None:
            tau = SPEC['rating_tau']
            slot = t % 365
            for c in CATS:
                m = market_by_cat.get(c)
                if m is None or c not in self._cat:
                    continue
                idx = self._cat[c]['own']
                if len(idx) == 0:
                    continue
                it = m.items
                nn, ss = new.get(c, (None, None))
                n_new = nn[idx] if nn is not None else np.zeros(len(idx))
                s_new = ss[idx] if ss is not None else np.zeros(len(idx))
                it.rate_w[idx], it.rate_ws[idx] = rating_update(it.rate_w[idx], it.rate_ws[idx], n_new, s_new, tau)
                it.nrev365[idx] += n_new - it.nrev_ring[slot, idx]
                it.nrev_ring[slot, idx] = n_new
                it.nrev_total[idx] += n_new
        # 4. chargebacks debited today
        for r in self.ev_cb.pop(t, []):
            self.proc.chargeback(r.oid, r.amount, t, r.c)
            self.pending_cb -= r.amount + SPEC['cb_fee']
            counts['chargebacks'] += 1
            counts['cb_amount'] += r.amount + SPEC['cb_fee']
            self.totals['chargebacks'] += 1
            self.totals['cb_amount'] += r.amount + SPEC['cb_fee']
        if not self.ev_cb and abs(self.pending_cb) < 1e-6:
            self.pending_cb = 0.0
        self._bill_labels(t)
        for d in [d for d in self.exp_bucket if d < t - 30]:
            del self.exp_bucket[d]
        self.totals['delivered'] += counts['delivered']
        self.totals['late'] += counts['late']
        self.totals['tickets'] += counts['tickets']
        self.totals['ignored'] += counts['ignored']
        return counts

    def _bill_labels(self, t):
        """one 3PL bill per day for the return labels posted today, due with the next monthly 3PL bill (first of the
        next month); 'threepl' is an explicit-bill creditor (finance contract)."""
        x, self._labels = self._labels, 0.0
        if x <= 0:
            return
        P = getattr(self.fin, 'payables', None)
        due = C.month_start(t) + C.days_in_month(t)
        if P is not None:
            P.bill('threepl', x, due, t, memo='return labels')
        elif self.fin is not None:
            self.fin.pay_mandatory(x, 'ap', t, 'threepl', memo='return labels')

    # ------------------------------------------------------------------------------------------ liquidation inputs
    def expected_refunds(self, t):
        """$ for the liquidation equity (s10, D80): scheduled refunds + sum over orders delivered within the last 30 days
        without a return yet of return_prob(order covariates) x amount paid (the model probability, never the pre-drawn
        outcome)."""
        t = int(t)
        x = sum(v for d, v in self.exp_bucket.items() if d >= t - 30)
        x += sum(r.amount for r in self.open_requests.values())
        return max(0.0, float(x))

    def pending_chargebacks(self, t):
        return max(0.0, float(self.pending_cb))

    def view(self, t):
        """observation 'sales' parts: returns, reviews, tickets."""
        return dict(returns=self.returns_log, open_returns=sorted(self.open_requests), reviews=self.reviews_log,
                    tickets=list(self.tickets), return_rule=self.return_rule, ticket_rule=self.ticket_rule,
                    leniency=self.leniency, totals=dict(self.totals))
