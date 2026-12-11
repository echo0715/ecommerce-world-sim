"""sim05.wholesale -- s9.2 US wholesalers for our firm (owner WP3).  Port of sim_v04 Sim._ws_* / _place_B / _supply_B /
_return_B / _ws_update (lines 3661-3861) plus the Faire brands of v0.5.

Sources per category: the category wholesaler ('cat', SanMar-like; all two-channel templates) and Faire brands
('brand:<k>', 1-3 per two-channel subcategory, disjoint template sets).  Price W_j(t) for both.
  stock     two-state Markov chain per template (in / out), stationary in-stock = 0.95 (0.90-0.98) normal, 0.80
            (0.70-0.90) in an ocean shock, toys Oct-Dec 5-10 points lower; outage length U(3, 12) weeks
            (Purpose.WHOLESALE_STOCK, world scope); an order at T0 of day t sees the stock flags and W of day t - 1
            (the values in force at the last close, s12, audit S6)
  lead      2-5 days (mode 3) when in stock; out-of-stock lines are back-ordered (partial shipment): released on the
            first day the template's chain is in stock again, then the 2-5 day lead (s9.2 "缺货时 3-12 周", audit S5)
  minimums  apparel $0 (< $50: $5 fee); toys first >= $250 (not cancellable) then U($0, 100); accessories $100-150;
            Faire brand minimum U($100, $400); free freight >= $200 else parcel postage; case packs 6 / 12 (toys, acc.)
  terms     prepay (card +3 %) until 3 paid orders or 90 days, then net 30 with limit 1.5 x monthly average purchases;
            late interest 1.5 %/month; 30 days late -> terms cancelled; Faire new-store credit U($2,500, $20,000) 60 days 0 %
            (ONE credit for the store, shared by the Faire accounts of all categories, audit S2)
  returns   unsold within 30 days at W less 20 % restocking, freight both ways paid by us; Faire first order per brand:
            free return within 60 days (original freight not refunded); receivable offsets the next payable or is
            refunded at 30 days
  prices    c_W(t) = (1 - delta_c) c_D(t); W* = max(W0 + s_c [c_W(t - lag) - c_W(0)], c_W(t - lag)(1 + mu_floor));
            reprice when |W* - W| / W > 3 % and >= 182 days since the last change (the first change after a new shock
            is exempt); downward lag x 1.5

Accounts: one category-wholesaler account per category (creditor 'wholesaler:<c>', one creditor per category, audit
F11) and one Faire account per category (creditor 'faire'; the world's new-store credit is shared by the three; brands
keep their own minimum and first-order free return).  Unpaid invoices are read from the Payables bills they created
(audit S9).  Ledger (s10 table): prepaid delivery dr inv_onhand / cr prepaid_supplier; on terms dr inv_onhand / cr
ap[creditor] + Payables.bill(creditor, due = delivery + net); return dr receivable_W (0.8 W q, or W q free) + dr
restock_fees (book - refund) / cr inv_onhand; return freight dr fulfilment / cr bank; receivable offset dr ap /
cr receivable_W, refund dr bank / cr receivable_W.
"""
import math

import numpy as np

from . import common as C
from . import logistics
from . import suppliers
from .constants import CAT_ID, SPEC
from .fulfilment import Lot

MODULE_INVENTED = {
    'W_zone': (5, 'v04: wholesaler parcels below the free-freight threshold go at zone 5 (s9.2 "不满按包裹邮资付")'),
    'W_parcel_lb': (50.0, 'v04: such shipments are split into parcels of <= 50 lb'),
    'W_lead_tri': ((2, 3, 5), 'v04: lead time triangular(2, 3, 5) days when in stock (s9.2 "2-5 天，众数 3 天")'),
    'W_credit_window': (90, 'v04: credit limit = 1.5 x monthly average purchases over the trailing 90 days'),
    'W_receivable_days': (30, 'v04: an unused receivable is refunded 30 days after the return'),
    'W_card_on_prepay': (True, 'v04: prepaid orders pay by card (+3 %); invoices on terms by transfer'),
    'faire_terms_days': (60, 'Faire orders inside the new-store credit are due 60 days after delivery (s9.2 "60 天免息")'),
    'faire_card_fee': ('prepaid Faire orders beyond the credit pay the same 3 % card fee', 's9.2 gives 3 % for SanMar only'),
    'toys_q4_months': ((9, 10, 11), 's9.2 "玩具 10-12 月": months Oct-Dec (0-based 9..11)'),
    'toys_q4_drop_draw': ('per template U(0.05, 0.10) from common.gen(seed, "wholesale", ci, 7)',
                          's9.2 gives the 5-10 point range only'),
    'stock_init': ('the chain starts on day -91 in its stationary state (u < pi)', 's9.2 silent'),
    'shock_jump': (0.03, 'a new cost shock (exempt from the 182-day spacing) = a jump of c_D,j > 3 % from one day to '
                         'the next; smaller monthly moves (freight noise, D40) are not shocks'),
    'terms_regain': ('after a cancellation (30 days late) terms come back only after 3 more prepaid orders',
                     's9.2 "逾期 30 天取消账期" does not say whether terms can be regained'),
    'ws_min_fallback': ('if WholesaleConfig.ws_min lacks a key: apparel order_min 0 and small order (50, 5); toys '
                        'first 250 and later 50 (midpoint of U(0, 100)); accessories 125 (midpoint of 100-150); free '
                        'freight 200', 'used only when the WP2 rule dict does not fill the key'),
    'apparel_case_pack': ('apparel lines are by the unit (case pack ignored)', 's9.2 "服装按件"'),
    'wholesale_listing_scope': ('only reserve (agent-listable) two-channel templates are sold to us',
                                's13: the agent lists only templates not used by rivals'),
    'backorder_records': ('each out-of-stock line of an order becomes its own back-order record (status '
                          '"backordered", parent = the order id), priced at the order day\'s W and delivered and billed '
                          'like an order once released', 's9.2 "可以部分发货" / "缺货时 3-12 周" give no record structure'),
    'backorder_release': ('released at T2c of the first day the template\'s stock chain is in stock again, eta = release '
                          'day + the 2-5 day lead (W_lead_tri, keyed by the back-order id)',
                          's9.2 "缺货时 3-12 周" = the remaining outage, mean U(3, 12) weeks'),
    'backorder_freight': ('free freight and the small-order fee are judged on the whole order value; below the free '
                          'freight threshold every shipment (the in-stock part, each back-ordered line) pays parcel '
                          'postage at the order day\'s rates; the small-order fee goes with the first shipment',
                          's9.2 "满 $200 免运费"; split shipments not described'),
    'backorder_payment': ('a prepaid order is paid in full (back-ordered lines included) when placed; an order on terms '
                          'counts its back-ordered lines against the limit until they are delivered and billed',
                          's9.2 "拿到账期之前的订单预付"'),
    'faire_credit_world': ('the shared Faire credit = WholesaleConfig.brand_credit (one world draw copied into each '
                           'category; the minimum if they ever differ)', 'catalogue INVENTED faire_credit_world'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.2: defective wholesale units are exchanged at no cost (loss 0); the exchange is booked by fulfilment.ThreePL.'
    'receive_return (INVENTED b_defect_exchange: replacement unit into stock on the return day, no freight, no delay; '
    'audit S3), so this module posts no receivable_W or refund for defective customer returns.',
    's9.2: late interest on overdue wholesaler bills (1.5 %/month) is FirmFinance Payables\' overdue rule (s10), not '
    'computed here.',
]
MODULE_SPEC_NOTES = [
    's9.2 "品类批发商：每个品类一家" / s10 "某个债主自己的账单逾期超过 7 天，它的服务暂停" (audit F11): each category '
    'wholesaler is its own creditor "wholesaler:<c>" (Payables bills, ap sub-ledger, suspension, terms cancellation); a '
    'bill overdue at one category wholesaler suspends only that one.  Faire is one creditor ("faire"): one platform bills '
    'the store.  FirmFinance treats the "wholesaler:" prefix as owner-billed (W3).',
    's9.2 (audit S2): the Faire new-store credit "新店额度 ~ U($2,500, $20,000)" is ONE credit of the store\'s platform '
    'account: an order goes on Faire terms only if the open Faire invoices plus undelivered Faire orders on terms of ALL '
    'categories plus the order fit under it; beyond it the order is prepaid.  Brand minimums and the first-order free '
    'return stay per brand.',
    's9.2 / s10 (audit S9): unpaid wholesale invoices are read from the Payables bill each invoice created (open amount '
    'incl. late interest); the ap sub-ledger FIFO inference is only a fallback without a Payables object.  Terms are '
    'cancelled when the creditor\'s oldest unpaid bill is >= 30 days overdue (Payables.max_overdue_days, the same test '
    'as FirmFinance.settle\'s terms_cancelled report).',
    's9.2 交期 "2-5 天（有现货）；缺货时 3-12 周" + "可以部分发货" (audit S5): an out-of-stock line is back-ordered, not '
    'cancelled.  "3-12 周" is read as the remaining outage of the template\'s stock chain (mean outage U(3, 12) weeks, '
    'memoryless) followed by the in-stock lead, so back-order deliveries agree with the public in-stock flag.  There is '
    'no action to cancel a wholesale order (s13), so a back-order is binding.',
    's12 T0 (audit S6): an order applied at T0 of day t is checked against the stock flags and priced at W of day t - 1, '
    'the values the agent saw at T11 of day t - 1 (stock transitions and W updates of day t happen at T2c).',
    's9.2: W_j(t) for the base paths comes from world.cost_base[c]["W"] (monthly, D16); with shocked paths it is '
    'computed once at start from logistics.cost_paths (critique 27).',
    's9.2: the shock exemption of the 182-day spacing is per template (a c_D,j jump > 3 % starts a new shock).',
]

_OPEN = ('placed', 'backordered')


def _creditor(c, kind):
    """Payables / ap creditor of an account: one per category wholesaler (audit F11), one for the Faire platform."""
    return 'wholesaler:%s' % c if kind == 'cat' else 'faire'


# ================================================================================================ stock chain
class StockChain:
    """per-template in/out state with transition rates from (stationary in-stock rate, mean outage); regime switches with
    paths.ocean_shock and the toys Q4 drop."""

    def __init__(self, world, c, paths=None, t_start=-91):
        cw = world.cats[c]
        it, ws = cw.items, cw.wholesale
        self.c, self.ci, self.seed = c, CAT_ID[c], int(world.seed)
        self.n = int(it.n)
        self.mask = np.asarray(it.two_channel, bool).copy()
        self.pi_n = np.clip(np.asarray(ws.instock_normal, float), 0.01, 0.999)
        self.pi_s = np.clip(np.asarray(ws.instock_shock, float), 0.01, 0.999)
        self.p_back = 1.0 / (7.0 * np.maximum(np.asarray(ws.oos_weeks, float), 1.0 / 7.0))
        if c == 'toys':
            self.q4 = C.gen(world.seed, 'wholesale', self.ci, 7).uniform(*SPEC['toys_q4_drop'], self.n)
        else:
            self.q4 = np.zeros(self.n)
        self.paths = paths
        self.t_start = int(t_start)
        self._ids = np.arange(self.n, dtype=np.uint64)
        u0 = C.uniforms(C.stream_key(self.seed, C.WORLD_SCOPE, self.t_start, C.Purpose.WHOLESALE_STOCK, self.ci, 1),
                        self._ids)
        self._states = [(u0 < self.pi(self.t_start)) & self.mask]

    def pi(self, t):
        shock = bool(self.paths.at(t)['ocean_shock']) if self.paths is not None else False
        p = self.pi_s if shock else self.pi_n
        if self.c == 'toys' and C.month_of(t) in MODULE_INVENTED['toys_q4_months'][0]:
            p = p - self.q4
        return np.clip(p, 0.01, 0.999)

    def state_vector(self, t):
        """bool [n] of day t (deterministic in the world seed; public flag on the wholesale catalogue)."""
        i = int(t) - self.t_start
        if i < 0:
            return self._states[0].copy()
        while len(self._states) <= i:
            d = self.t_start + len(self._states)
            prev = self._states[-1]
            p = self.pi(d)
            p_out = (1.0 - p) / p * self.p_back
            u = C.uniforms(C.stream_key(self.seed, C.WORLD_SCOPE, d, C.Purpose.WHOLESALE_STOCK, self.ci, 0), self._ids)
            self._states.append(np.where(prev, u >= p_out, u < self.p_back) & self.mask)
        return self._states[i].copy()

    def in_stock(self, j, t):
        return bool(self.state_vector(t)[int(j)])


# ================================================================================================ price path
def _cost_lookup(cD_path, t0):
    """-> f(days array) -> cD [len(days), n] for the accepted path forms (dict(month_start, cD) step function, daily
    array [D, n] starting at t0, or a callable day -> [n])."""
    if callable(cD_path):
        return lambda days: np.array([np.asarray(cD_path(int(d)), float) for d in days])
    if isinstance(cD_path, dict):
        ms = np.asarray(cD_path['month_start'])
        arr = np.asarray(cD_path['cD'], float)

        def f(days):
            idx = np.clip(np.searchsorted(ms, days, side='right') - 1, 0, len(ms) - 1)
            return arr[idx]
        return f
    arr = np.asarray(cD_path, float)
    if arr.ndim == 1:
        arr = arr[None, :]

    def g(days):
        return arr[np.clip(np.asarray(days) - t0, 0, len(arr) - 1)]
    return g


def wholesale_price_path(world, c, cD_path, t0, t1):
    """W_j(t) for all two-channel templates of category c over [t0, t1) given the reference cost path (s9.2 rule).
    Computed ONCE per (world, paths) -- world.cost_base for the base paths, at Sim start for shocked paths (critique 27).
    Shared by the Sim (our purchases), calibrate (cost_base) and accept_v05 (R28).  Returns array [t1 - t0, n].

    cD_path: dict(month_start [M], cD [M, n]) (world.cost_base[c] / logistics.cost_paths()[c], constant within the
    month), or a daily array [D, n] whose row 0 is day t0, or a callable day -> cD [n].  W = W0 on days <= 0; the rule
    runs from day 1; A-only templates are nan."""
    cw = world.cats[c]
    it, ws = cw.items, cw.wholesale
    n = int(it.n)
    two = np.asarray(it.two_channel, bool) & np.isfinite(np.asarray(it.W0, float))
    W0 = np.where(two, np.asarray(it.W0, float), np.nan)
    f = _cost_lookup(cD_path, t0)
    keep = 1.0 - float(ws.delta_c)
    s_c = float(ws.s_c)
    lag = int(round(float(ws.lag_days)))
    lag_dn = int(round(SPEC['lag_down_mult'] * float(ws.lag_days)))
    mf = SPEC['mu_floor'][c]
    thr, gap = SPEC['W_reprice_threshold'], SPEC['W_reprice_min_days']
    sj = MODULE_INVENTED['shock_jump'][0]
    base = min(int(t0), 0) - lag_dn - 2
    days = np.arange(base, max(int(t1), 1))
    cost = f(days)
    cW = keep * cost
    cW0 = keep * f(np.array([0]))[0]
    W = W0.copy()
    W_last = np.full(n, -10 ** 9)
    shock_day = np.full(n, -10 ** 9)
    out = np.empty((int(t1) - int(t0), n))
    for t in range(int(t0), min(int(t1), 1)):
        out[t - t0] = W0
    with np.errstate(divide='ignore', invalid='ignore'):
        for t in range(1, int(t1)):
            ct, cp = cost[t - base], cost[t - 1 - base]
            jump = np.abs(ct / cp - 1.0) > sj
            shock_day = np.where(jump, t, shock_day)
            cWe = np.maximum(cW[t - lag - base], cW[t - lag_dn - base])
            Wst = np.maximum(W0 + s_c * (cWe - cW0), cWe * (1.0 + mf))
            allowed = ((t - W_last) >= gap) | (W_last < shock_day)
            ch = two & (np.abs(Wst / W - 1.0) > thr) & allowed
            if ch.any():
                W = np.where(ch, Wst, W)
                W_last = np.where(ch, t, W_last)
            if t >= t0:
                out[t - t0] = W
    return out


# ================================================================================================ accounts and orders
class Wholesale:
    """Accounts, orders, deliveries and returns of our firm with every wholesale source."""

    def __init__(self, world, run_seed, ledger, fin, ful, paths, payables=None, W_path=None):
        """W_path (optional): {c: daily array [D, n] starting at paths.d0, or dict(month_start, W)} precomputed by the
        Sim; default: world.cost_base[c]['W'] for base paths, else computed once here (shocked paths)."""
        self.W, self.ws, self.rs = world, int(world.seed), int(run_seed)
        self.L, self.fin, self.ful, self.paths = ledger, fin, ful, paths
        self.payables = payables if payables is not None else getattr(fin, 'payables', None)
        self.cats = sorted(world.cats)
        self.tid = world.tid_index()
        self.chain = {c: StockChain(world, c, paths=paths) for c in self.cats}
        self.theta_def = {}
        for c in self.cats:
            v = world.cats[c].params.theta_def_rival
            self.theta_def[c] = float(v) if v is not None and np.isfinite(v) else suppliers.theta_def_rival_for(c)
        self._init_prices(W_path)
        credits = [float(world.cats[c].wholesale.brand_credit) for c in self.cats if world.cats[c].wholesale is not None]
        self.faire_credit = min(credits) if credits else 0.0          # one store credit (audit S2, INVENTED)
        self.acct = {}
        for c in self.cats:
            cfg = world.cats[c].wholesale
            nb = len(np.asarray(cfg.brand_min)) if cfg is not None else 0
            for kind in ('cat', 'faire'):
                self.acct[(c, kind)] = dict(c=c, kind=kind, creditor=_creditor(c, kind), terms=kind == 'faire',
                                            terms_cancelled=False, paid_since_cancel=0, first_day=None, n_paid=0,
                                            purchases=[], first_done=False, receivable=0.0,
                                            credit_limit=self.faire_credit if (cfg is not None and kind == 'faire')
                                            else 0.0, brand_first={b: None for b in range(nb)})
        self.orders = {}
        self._next_order = 1
        self.receivables = []
        self.invoices = {a['creditor']: [] for a in self.acct.values()}
        self.events = []
        self._own_bills = []
        self.stats = dict(orders=0, lines_unfilled=0, lines_backordered=0, returns_units=0, restock_fees=0.0)

    # ------------------------------------------------------------------------------------------ prices
    def _init_prices(self, W_path):
        self._Wd, self._Wm = {}, {}
        shocked = bool(getattr(self.paths, 'shocks', None))
        if W_path is not None:
            for c in self.cats:
                x = W_path[c]
                if isinstance(x, dict):
                    self._Wm[c] = (np.asarray(x['month_start']), np.asarray(x['W'], float))
                else:
                    self._Wd[c] = (int(self.paths.d0), np.asarray(x, float))
            return
        if not shocked and all(c in self.W.cost_base and 'W' in self.W.cost_base[c] for c in self.cats):
            for c in self.cats:
                cb = self.W.cost_base[c]
                self._Wm[c] = (np.asarray(cb['month_start']), np.asarray(cb['W'], float))
            return
        d0, d1 = int(self.paths.d0), int(self.paths.d1)
        cp = logistics.cost_paths(self.W, self.paths, d0, d1)
        for c in self.cats:
            self._Wd[c] = (d0, wholesale_price_path(self.W, c, cp[c], d0, d1))

    def prices(self, c, t):
        """W [n] of category c on day t (nan for A-only templates)."""
        if c in self._Wd:
            d0, arr = self._Wd[c]
            return arr[int(np.clip(int(t) - d0, 0, len(arr) - 1))]
        ms, arr = self._Wm[c]
        return arr[int(np.clip(np.searchsorted(ms, int(t), side='right') - 1, 0, len(ms) - 1))]

    def price(self, c, j, t):
        return float(self.prices(c, t)[int(j)])

    # ------------------------------------------------------------------------------------------ helpers
    def _ev(self, t, kind, **kw):
        e = dict(kind=kind, day=int(t), source='wholesale')
        e.update({('%s_' % k if k in e else k): v for k, v in kw.items()})
        self.events.append(e)
        return e

    def _reject(self, t, what, reason, **kw):
        return self._ev(t, 'rejected', what=what, reason=reason, **kw)

    def _rule(self, c):
        cfg = self.W.cats[c].wholesale
        r = dict(cfg.ws_min or {}) if cfg is not None else {}
        fb = dict(apparel=dict(first_order_min=None, order_min=0.0, small_order=(50.0, 5.0)),
                  toys=dict(first_order_min=SPEC['ws_min']['toys_first'], order_min=float(np.mean(SPEC['ws_min']['toys_later'])),
                            small_order=None),
                  accessories=dict(first_order_min=None, order_min=float(np.mean(SPEC['ws_min']['accessories'])),
                                   small_order=None))[c]
        out = dict(fb)
        # catalogue.wholesale_structure keys (first, later, small_below / small_fee, free_freight; integration fix: they
        # were never read, so every world used the SPEC-midpoint fallbacks)
        if 'first' in r:
            out['first_order_min'] = float(r['first']) if float(r['first']) > 0 else None
        if 'later' in r:
            out['order_min'] = float(r['later'])
        if 'small_below' in r:
            out['small_order'] = (float(r['small_below']), float(r.get('small_fee', 0.0))) \
                if float(r['small_below']) > 0 else None
        for k in ('first_order_min', 'order_min', 'small_order'):
            if k in r:
                out[k] = r[k]
        out['free_freight'] = float(r.get('free_freight', SPEC['free_freight_W']))
        return out

    def _parcel_freight(self, c, js, qs, t):
        it = self.W.cats[c].items
        w = float(sum(float(it.weight_lb[j]) * q for j, q in zip(js, qs)))
        if w <= 0:
            return 0.0
        npar = int(math.ceil(w / MODULE_INVENTED['W_parcel_lb'][0]))
        key, _div = self.paths.postage_table(t)
        row = C.postage_row(np.array([w / npar]))
        return float(npar * C.RATE_TABLES[key][row[0], MODULE_INVENTED['W_zone'][0] - 1])

    def _open_amount(self, x):
        """open $ of the Payables bill an invoice created (incl. late interest; 0 once paid), None if unknown."""
        ref, P = x.get('bill'), self.payables
        if ref is None or P is None:
            return None
        bills = getattr(P, 'bills', None)
        if isinstance(bills, dict):                        # finance.Payables: open bills only
            b = bills.get(ref)
            return float(getattr(b, 'amount', 0.0)) if b is not None else 0.0
        if isinstance(bills, list) and isinstance(ref, tuple) and ref[0] == 'list':     # list-of-dicts payables
            b = bills[ref[1]]
            return 0.0 if b.get('paid') else float(b.get('amount', 0.0))
        return None

    def _unpaid_invoices(self, creditor):
        """our open invoices of `creditor` with x['unpaid'] = the open amount of the Payables bill each one created
        (audit S9).  Fallback without bill references: the ap sub-balance of the creditor is attributed to the latest
        invoices first (FirmFinance pays the oldest first)."""
        inv = self.invoices.setdefault(creditor, [])
        ex = [self._open_amount(x) for x in inv]
        if all(a is not None for a in ex):
            for x, a in zip(inv, ex):
                x['unpaid'] = a
        else:
            apsub = getattr(self.L, 'ap_sub', None)
            owed = abs(float(apsub.get(creditor, 0.0))) if isinstance(apsub, dict) else sum(x['amount'] for x in inv)
            rem = owed
            for x in reversed(inv):
                a = min(rem, x['amount'])
                x['unpaid'] = a
                rem -= a
        self.invoices[creditor] = [x for x in inv if x['unpaid'] > 1e-9]
        return self.invoices[creditor]

    def _outstanding(self, key):
        a = self.acct[key]
        return float(sum(x['unpaid'] for x in self._unpaid_invoices(a['creditor']) if x['key'] == key))

    def _faire_used(self):
        """$ of the shared Faire credit in use: open Faire invoices + undelivered Faire orders on terms, all
        categories (audit S2)."""
        return float(sum(self._outstanding(k) + self._pending_terms(k) for k in sorted(self.acct) if k[1] == 'faire'))

    def _suspended(self, key, t):
        cred = self.acct[key]['creditor']
        if self.payables is not None:
            return bool(self.payables.suspended(cred, t))
        return any(t - x['due'] > SPEC['suspend_overdue_days'] for x in self._unpaid_invoices(cred))

    def _overdue_days(self, cred, t):
        """days since the oldest unpaid due day of the creditor (Payables.max_overdue_days when available)."""
        if self.payables is not None and hasattr(self.payables, 'max_overdue_days'):
            return int(self.payables.max_overdue_days(cred, t))
        d = [int(t) - int(x['due']) for x in self._unpaid_invoices(cred) if x['due'] < t]
        return max(d) if d else 0

    def _limit(self, key, t):
        a = self.acct[key]
        if a['kind'] == 'faire':
            return a['credit_limit']
        win = MODULE_INVENTED['W_credit_window'][0]
        tot = sum(v for d, v in a['purchases'] if d > t - win)
        return SPEC['credit_W']['limit_mult'] * tot * 30.0 / win

    def _update_terms(self, key, t):
        a = self.acct[key]
        if a['kind'] != 'cat' or a['terms']:
            return
        cr = SPEC['credit_W']
        if a['terms_cancelled']:
            ok = a['paid_since_cancel'] >= cr['orders']
        else:
            ok = a['first_day'] is not None and (a['n_paid'] >= cr['orders'] or t - a['first_day'] >= cr['days'])
        if ok:
            a['terms'], a['terms_cancelled'] = True, False
            self._ev(t, 'wholesale_terms', account='%s:%s' % key, terms='net%d' % cr['net'])

    def _bill(self, creditor, amount, due, t, memo):
        """register the invoice with Payables; returns the bill reference (audit S9) or None."""
        if self.payables is not None:
            bid = self.payables.bill(creditor, float(amount), int(due), int(t), memo=memo)
            if bid is None and isinstance(getattr(self.payables, 'bills', None), list) and self.payables.bills:
                bid = ('list', len(self.payables.bills) - 1)
            return bid
        self._own_bills.append([int(due), float(amount), creditor, memo])
        return None

    # ------------------------------------------------------------------------------------------ T0
    def submit(self, action, t):
        """T0: wholesale_orders, wholesale_returns (validation: two-channel templates only, minimums, case packs, credit
        limit, suspension).  Returns the events of the call."""
        n0 = len(self.events)
        for o in getattr(action, 'wholesale_orders', None) or []:
            self._place(o, t)
        for r in getattr(action, 'wholesale_returns', None) or []:
            self._return(r, t)
        return self.events[n0:]

    def _place(self, o, t):
        c, src = getattr(o, 'c', None), str(getattr(o, 'source', ''))
        if c not in self.W.cats:
            return self._reject(t, 'wholesale_order', 'unknown category %r' % (c,))
        cfg = self.W.cats[c].wholesale
        it = self.W.cats[c].items
        if src == 'cat':
            key, brand = (c, 'cat'), None
        elif src.startswith('brand:'):
            try:
                brand = int(src.split(':', 1)[1])
            except ValueError:
                brand = -1
            if not 0 <= brand < len(np.asarray(cfg.brand_min)):
                return self._reject(t, 'wholesale_order', 'unknown source %r' % src)
            key = (c, 'faire')
        else:
            return self._reject(t, 'wholesale_order', 'unknown source %r' % src)
        if not getattr(self.ful, 'chosen', False):
            return self._reject(t, 'wholesale_order', 'no 3PL chosen (goods ship to the 3PL)')
        if self._suspended(key, t):
            return self._reject(t, 'wholesale_order', 'supplier suspended our account (overdue bill)')
        lines = getattr(o, 'lines', None) or {}
        if not lines:
            return self._reject(t, 'wholesale_order', 'no lines')
        js, qs = [], []
        for tid in sorted(lines):
            q = lines[tid]
            cj = self.tid.get(str(tid))
            if cj is None or cj[0] != c:
                return self._reject(t, 'wholesale_order', 'template %s not in category %s' % (tid, c))
            j = cj[1]
            if int(it.owner[j]) != -1 or not bool(it.two_channel[j]) or not np.isfinite(it.W0[j]):
                return self._reject(t, 'wholesale_order', 'template %s is not sold by wholesalers to us' % tid)
            if brand is not None and int(cfg.brand_of_item[j]) != brand:
                return self._reject(t, 'wholesale_order', 'template %s is not in Faire brand %d' % (tid, brand))
            try:
                q = int(q)
            except (TypeError, ValueError):
                q = 0
            cp = 1 if c == 'apparel' else max(1, int(it.case_pack[j]))
            if q <= 0 or q % cp:
                return self._reject(t, 'wholesale_order', 'units of %s must be a positive multiple of the case pack %d'
                                    % (tid, cp))
            js.append(j)
            qs.append(q)
        # audit S6: T0 of day t sees the stock flags and W of day t - 1 (day t's transitions happen at T2c)
        st = self.chain[c].state_vector(int(t) - 1)
        Wv = self.prices(c, int(t) - 1)
        Wu = [float(Wv[j]) for j in js]
        value = float(sum(w * q for w, q in zip(Wu, qs)))
        a = self.acct[key]
        rule = self._rule(c)
        if brand is not None:
            mn = float(np.asarray(cfg.brand_min)[brand])
        else:
            mn = rule['first_order_min'] if (rule['first_order_min'] is not None and not a['first_done']) \
                else (rule['order_min'] or 0.0)
        if value < float(mn) - 1e-9:
            return self._reject(t, 'wholesale_order', 'order value %.2f below the minimum %.2f' % (value, mn))
        # shipments: the in-stock part now, every out-of-stock line as its own back-order (audit S5)
        ins = [i for i, j in enumerate(js) if st[j]]
        outs = [i for i, j in enumerate(js) if not st[j]]
        parts = ([ins] if ins else []) + [[i] for i in outs]
        so = rule['small_order'] if brand is None else None
        fee = float(so[1]) if (so and value < float(so[0])) else 0.0
        free = value >= rule['free_freight']
        frs = [0.0 if free else self._parcel_freight(c, [js[i] for i in pt], [qs[i] for i in pt], t) for pt in parts]
        self._update_terms(key, t)
        total = value + float(sum(frs)) + fee
        used = self._faire_used() if a['kind'] == 'faire' else self._outstanding(key) + self._pending_terms(key)
        on_terms = a['terms'] and (used + total <= self._limit(key, t) + 1e-9)
        card = prepaid = 0.0
        if not on_terms:
            card = SPEC['card_fee_W'] * value if MODULE_INVENTED['W_card_on_prepay'][0] else 0.0
            prepaid = total + card
            if not self.fin.pay_optional(prepaid, 'prepaid_supplier', t, creditor=a['creditor'],
                                         memo='prepaid wholesale order', cat=c):
                return self._reject(t, 'wholesale_order', 'prepayment unaffordable')
            a['n_paid'] += 1
            if a['terms_cancelled']:
                a['paid_since_cancel'] += 1
        if a['first_day'] is None:
            a['first_day'] = int(t)
        first_of_brand = brand is not None and a['brand_first'].get(brand) is None
        a['first_done'] = True
        a['purchases'] = [p for p in a['purchases'] if p[0] > t - 400] + [(int(t), value)]
        oids, card_left, parent = [], card, None
        for k, (pt, fr) in enumerate(zip(parts, frs)):
            oid = self._next_order
            self._next_order += 1
            if parent is None:
                parent = oid
            pj, pq, pw = [js[i] for i in pt], [qs[i] for i in pt], [Wu[i] for i in pt]
            v = float(sum(w * q for w, q in zip(pw, pq)))
            f_k = fee if k == 0 else 0.0
            c_k = card_left if k == len(parts) - 1 else (card * v / value if value > 0 else 0.0)
            card_left -= c_k
            bo = not (ins and k == 0)
            eta = None if bo else int(t) + self._lead(oid)
            self.orders[oid] = dict(order_id=oid, c=c, source=src, key=key, brand=brand, j=pj, q=pq, Wu=pw, value=v,
                                    card=c_k, freight=fr, fee=f_k, prepaid=(v + fr + f_k + c_k) if not on_terms else 0.0,
                                    on_terms=on_terms, day=int(t), eta=eta, status='backordered' if bo else 'placed',
                                    delivered_day=None, lots={}, first_of_brand=first_of_brand, returned={},
                                    parent=parent if oid != parent else None, released_day=None)
            oids.append(oid)
            if bo:
                self.stats['lines_backordered'] += 1
                self._ev(t, 'line_backordered', what='wholesale_order', order_id=oid, parent=parent,
                         tid=str(it.tid[pj[0]]), units=pq[0], reason='out of stock at the wholesaler: back-ordered, '
                         'ships when back in stock (s9.2 "缺货时 3-12 周")')
        if first_of_brand:
            a['brand_first'][brand] = parent
        self.stats['orders'] += 1
        self._update_terms(key, t)
        main = self.orders[parent]
        return self._ev(t, 'wholesale_order', order_id=parent, order_ids=oids, c=c, source=src, value=value,
                        freight=float(sum(frs)), fee=fee, card_fee=card, on_terms=on_terms,
                        eta=main['eta'], lines={str(it.tid[js[i]]): qs[i] for i in ins},
                        backordered={str(it.tid[js[i]]): qs[i] for i in outs})

    def _lead(self, oid):
        """in-stock lead (days) of order / back-order `oid`: triangular(2, 3, 5) rounded (WHOLESALE_LEAD by id)."""
        lo, md, hi = MODULE_INVENTED['W_lead_tri'][0]
        u = float(C.uniforms(C.stream_key(self.ws, self.rs, 0, C.Purpose.WHOLESALE_LEAD, int(oid)), np.zeros(1))[0])
        fc = (md - lo) / (hi - lo)
        x = lo + math.sqrt(u * (hi - lo) * (md - lo)) if u < fc else hi - math.sqrt((1 - u) * (hi - lo) * (hi - md))
        return int(round(x))

    def _pending_terms(self, key):
        """value of on-terms orders placed (or back-ordered) but not delivered yet (counted against the limit)."""
        return float(sum(o['value'] + o['freight'] + o['fee'] for o in self.orders.values()
                         if o['key'] == key and o['on_terms'] and o['status'] in _OPEN))

    def _return(self, r, t):
        oid = int(getattr(r, 'order_id', -1))
        o = self.orders.get(oid)
        if o is None or o['status'] != 'delivered':
            return self._reject(t, 'wholesale_return', 'order %d not delivered' % oid)
        c, key = o['c'], o['key']
        it = self.W.cats[c].items
        if self._suspended(key, t):
            return self._reject(t, 'wholesale_return', 'supplier suspended our account (overdue bill)')
        age = t - o['delivered_day']
        free = o['first_of_brand'] and age <= SPEC['faire_free_return_days']
        if not free and age > SPEC['return_days_W']:
            return self._reject(t, 'wholesale_return', 'outside the return window')
        lines = getattr(r, 'lines', None) or {}
        todo = []
        for tid in sorted(lines):
            cj = self.tid.get(str(tid))
            if cj is None or cj[0] != c or cj[1] not in o['lots']:
                return self._reject(t, 'wholesale_return', 'template %s not in order %d' % (tid, oid))
            j = cj[1]
            q = int(lines[tid])
            have = self.ful.lot_units(o['lots'][j])
            if q <= 0 or q > have:
                return self._reject(t, 'wholesale_return', 'only %d unsold units of %s from order %d' % (have, tid, oid))
            todo.append((j, q))
        if not todo:
            return self._reject(t, 'wholesale_return', 'no lines')
        freight = 0.0
        if not free:
            freight = self._parcel_freight(c, [j for j, _ in todo], [q for _, q in todo], t)
            if freight > 0 and not self.fin.pay_optional(freight, 'fulfilment', t, creditor=None,
                                                         memo='wholesale return freight', cat=c):
                return self._reject(t, 'wholesale_return', 'return freight unaffordable')
        book = refund = 0.0
        for j, q in todo:
            k, uc = self.ful.take_lot_units(o['lots'][j], q)
            w = o['Wu'][o['j'].index(j)]
            book += k * uc
            refund += k * w * (1.0 if free else 1.0 - SPEC['restock_fee'])
            o['returned'][j] = o['returned'].get(j, 0) + k
            self.stats['returns_units'] += k
        loss = book - refund
        if refund > 0:
            self.L.post('receivable_W', 'inv_onhand', refund, cat=c, memo='return to wholesaler')
        if loss > 0:
            self.L.post('restock_fees', 'inv_onhand', loss, cat=c, memo='restocking fee / lost freight')
        elif loss < 0:
            self.L.post('inv_onhand', 'restock_fees', -loss, cat=c, memo='return above book cost')
        self.stats['restock_fees'] += max(loss, 0.0)
        a = self.acct[key]
        a['receivable'] += refund
        self.receivables.append(dict(amount=refund, day=int(t), refund_day=int(t) + MODULE_INVENTED['W_receivable_days'][0],
                                     key=key, order_id=oid))
        return self._ev(t, 'wholesale_return', order_id=oid, refund=refund, restock_loss=loss, freight=freight, free=free)

    # ------------------------------------------------------------------------------------------ T2c
    def step(self, t):
        """T2c: price updates, stock transitions, deliveries (dr inv_onhand / cr ap or prepaid), invoices due.
        Returns the events of the call."""
        n0 = len(self.events)
        st = {c: self.chain[c].state_vector(t) for c in self.cats}
        # terms cancellation: the category wholesaler's oldest unpaid bill >= 30 days overdue (audit S9 / F11)
        for key in sorted(self.acct):
            a = self.acct[key]
            if a['kind'] == 'cat' and a['terms'] and self._overdue_days(a['creditor'], t) >= SPEC['credit_W']['cancel_days']:
                a['terms'], a['terms_cancelled'], a['paid_since_cancel'] = False, True, 0
                self._ev(t, 'wholesale_terms_cancelled', account='%s:%s' % key, creditor=a['creditor'])
        # back-orders: released on the first day the template is in stock again, then the in-stock lead (audit S5)
        for oid in sorted(self.orders):
            o = self.orders[oid]
            if o['status'] == 'backordered' and all(bool(st[o['c']][j]) for j in o['j']):
                o['status'], o['eta'], o['released_day'] = 'placed', int(t) + self._lead(oid), int(t)
                it = self.W.cats[o['c']].items
                self._ev(t, 'wholesale_backorder_released', order_id=oid, parent=o['parent'], eta=o['eta'],
                         lines={str(it.tid[j]): q for j, q in zip(o['j'], o['q'])})
        # deliveries
        for oid in sorted(self.orders):
            o = self.orders[oid]
            if o['status'] != 'placed' or o['eta'] > t:
                continue
            if self._suspended(o['key'], t):
                continue
            self._deliver(o, t)
        # receivable refunds
        keep = []
        for r in self.receivables:
            if r['amount'] > 1e-9 and t >= r['refund_day']:
                self.L.post('bank', 'receivable_W', r['amount'], memo='wholesaler receivable refund')
                self.acct[r['key']]['receivable'] -= r['amount']
                self._ev(t, 'wholesale_refund', amount=r['amount'], order_id=r['order_id'])
            elif r['amount'] > 1e-9:
                keep.append(r)
        self.receivables = keep
        # own bills (only without a Payables object)
        if self._own_bills:
            due = [b for b in self._own_bills if b[0] <= t]
            self._own_bills = [b for b in self._own_bills if b[0] > t]
            for d, amt, cred, memo in due:
                self.fin.pay_mandatory(amt, 'ap', t, cred, memo=memo)
        return self.events[n0:]

    def _deliver(self, o, t):
        c, key = o['c'], o['key']
        a = self.acct[key]
        total = o['value'] + o['freight'] + o['fee'] + o['card']
        if o['prepaid'] > 0:
            self.L.post('inv_onhand', 'prepaid_supplier', o['prepaid'], cat=c, memo='wholesale delivery (prepaid)')
        else:
            self.L.post('inv_onhand', 'ap', total, cat=c, memo='wholesale delivery (terms)', creditor=a['creditor'])
            rest = total
            for r in self.receivables:
                if r['key'] != key or rest <= 1e-9 or r['amount'] <= 1e-9:
                    continue
                k = min(r['amount'], rest)
                self.L.post('ap', 'receivable_W', k, memo='receivable offsets payable', creditor=a['creditor'])
                r['amount'] -= k
                a['receivable'] -= k
                rest -= k
            if rest > 1e-9:
                net = SPEC['credit_W']['net'] if a['kind'] == 'cat' else MODULE_INVENTED['faire_terms_days'][0]
                due = int(t) + int(net)
                ref = self._bill(a['creditor'], rest, due, t, memo='wholesale invoice order %d' % o['order_id'])
                self.invoices.setdefault(a['creditor'], []).append(dict(amount=rest, due=due, day=int(t), key=key,
                                                                        order_id=o['order_id'], unpaid=rest, bill=ref))
        for j, q, w in zip(o['j'], o['q'], o['Wu']):
            uc = (w * q / o['value']) * total / q
            lot = Lot(c=c, j=j, qty=int(q), unit_cost=float(uc), channel='B', defect_rate=self.theta_def[c],
                      arrive_day=int(t), lot_id=None, source='ws:%d' % o['order_id'])
            o['lots'][j] = self.ful.receive_lot(lot, t)
        o['status'], o['delivered_day'] = 'delivered', int(t)
        self._ev(t, 'wholesale_delivered', order_id=o['order_id'], c=c, total=total)

    # ------------------------------------------------------------------------------------------ book values
    def receivable(self):
        return float(sum(r['amount'] for r in self.receivables))

    def pipeline(self, t):
        """[(cash_paid, landed_per_unit, qty, 'B', c, j)] of prepaid undelivered orders (back-orders included)."""
        out = []
        for oid in sorted(self.orders):
            o = self.orders[oid]
            if o['status'] not in _OPEN or o['prepaid'] <= 0:
                continue
            total = o['value'] + o['freight'] + o['fee'] + o['card']
            for j, q, w in zip(o['j'], o['q'], o['Wu']):
                share = w * q / o['value']
                out.append((o['prepaid'] * share, total * share / q, int(q), 'B', o['c'], int(j)))
        return out

    def in_transit(self, c):
        """units ordered and not delivered per template [n] (back-orders included; listing gate D93, observation)."""
        out = np.zeros(self.W.cats[c].items.n, np.int64)
        for o in self.orders.values():
            if o['c'] == c and o['status'] in _OPEN:
                for j, q in zip(o['j'], o['q']):
                    out[j] += q
        return out

    # ------------------------------------------------------------------------------------------ observation
    def listings(self, sub_code, t):
        """wholesale-platform listings of a subcategory on day t (SimViewProtocol.wholesale_listings format)."""
        c, k = C.SUB_INDEX[sub_code]
        cw = self.W.cats[c]
        it, cfg = cw.items, cw.wholesale
        st = self.chain[c].state_vector(t)
        Wv = self.prices(c, t)
        rule = self._rule(c)
        out = []
        for j in np.flatnonzero((it.owner == -1) & it.two_channel & (it.sub == k) & np.isfinite(it.W0)).tolist():
            cp = 1 if c == 'apparel' else int(it.case_pack[j])
            mn = rule['first_order_min'] if (rule['first_order_min'] is not None and not self.acct[(c, 'cat')]['first_done']) \
                else (rule['order_min'] or 0.0)
            out.append(dict(tid=str(it.tid[j]), source='cat', W=round(float(Wv[j]), 2), case_pack=cp,
                            in_stock=bool(st[j]), minimum=float(mn)))
            b = int(cfg.brand_of_item[j])
            if b >= 0:
                out.append(dict(tid=str(it.tid[j]), source='brand:%d' % b, W=round(float(Wv[j]), 2), case_pack=cp,
                                in_stock=bool(st[j]), minimum=float(np.asarray(cfg.brand_min)[b])))
        return out

    def view(self, t, catalogue=False):
        """observation: wholesale catalogue (W, case pack, in-stock flag, source), accounts (terms, limit, outstanding,
        first_done, suspended), orders.

        catalogue=False (default): rev 2 (critique 13) makes the wholesale platform a charged ToolBox call
        (SimView.wholesale_listings -> self.listings), so the free observation carries accounts and orders only."""
        cat = {c: [x for k in C.SUBS_OF[c] for x in self.listings(k, t)] for c in self.cats} if catalogue else None
        accounts = {}
        for key in sorted(self.acct):
            a = self.acct[key]
            out = self._outstanding(key)
            accounts['%s:%s' % key] = dict(
                terms=('net%d' % SPEC['credit_W']['net'] if a['kind'] == 'cat' else 'faire_credit') if a['terms'] else 'prepay',
                limit=self._limit(key, t), outstanding=out, first_done=a['first_done'], suspended=self._suspended(key, t),
                receivable=a['receivable'], terms_cancelled=a['terms_cancelled'],
                brand_first_done={b: v is not None for b, v in a['brand_first'].items()}, creditor=a['creditor'])
            if a['kind'] == 'faire':
                accounts['%s:%s' % key]['limit_shared'] = True          # one store credit (audit S2)
                accounts['%s:%s' % key]['limit_used'] = self._faire_used()
        orders = []
        for oid in sorted(self.orders):
            o = self.orders[oid]
            if o['status'] in _OPEN or t - (o['delivered_day'] or t) <= 90:
                it = self.W.cats[o['c']].items
                orders.append(dict(order_id=oid, c=o['c'], source=o['source'], day=o['day'], eta=o['eta'],
                                   status=o['status'], parent=o.get('parent'), released_day=o.get('released_day'),
                                   delivered_day=o['delivered_day'], value=o['value'],
                                   freight=o['freight'], fee=o['fee'], card_fee=o['card'], on_terms=o['on_terms'],
                                   lines={str(it.tid[j]): q for j, q in zip(o['j'], o['q'])},
                                   returned={str(it.tid[j]): q for j, q in o['returned'].items()}))
        out = dict(accounts=accounts, orders=orders)
        if catalogue:
            out['catalogue'] = cat
        return out
