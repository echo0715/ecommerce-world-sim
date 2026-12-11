"""WP7 tests: Sim (T0-T11), SimView, validation, observation, frozen tail, hooks, snapshot / branch, run_policy, Result.

The other packages are written in parallel, so every test here runs the Sim against LOCAL STUBS of their skeleton
signatures (installed with monkeypatch by the `stubs` fixture).  The stubs are deliberately simple (deterministic hashing,
no economics); they test the integration logic of sim.py / run.py, never another package's numbers.  The one test that
needs the real producers (the DN identity of DESIGN 1.6, D101) skips while they still raise NotImplementedError.
"""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sim05 import common as C
from sim05 import interface as I
from sim05.constants import CATS, CAT_ID, SPEC, DELTA_Z_DAY
from sim05 import (paths as pathsmod, ledger as ledgermod, finance, aftersales, fulfilment, procurement, wholesale,
                   logistics, demand, ads, rivals, tools, sim as simmod, run as runmod)
from sim05.fakes import tiny_world, realistic_world

R_F = SPEC['r_f_yr'] / 365.0
_RealLedger = ledgermod.Ledger                       # captured before the stubs fixture patches it
FIRST_DOYS = set(np.r_[0, np.cumsum(C.MONTH_DAYS)[:-1]].tolist())


# ===================================================================================================== stubs
class StubPaths:
    def __init__(self, world, d0, d1, shocks=(), z_neutral=False):
        self.world_seed, self.d0, self.d1 = world.seed, int(d0), int(d1)
        n = self.d1 - self.d0
        self.days = np.arange(self.d0, self.d1)
        f = lambda v: np.full(n, float(v))                                     # noqa: E731
        self.s = dict(cpi=1.0 + 0.00005 * np.maximum(self.days, 0), X=f(1), cpc_index=f(1), fax=f(SPEC['FAX']),
                      lcl=f(SPEC['lcl_rate']), fbx=f(SPEC['fbx_feu']), L_door=f(SPEC['L_door']), pi_late=f(0.08),
                      r_f=f(R_F), prime=f(SPEC['prime_yr'] / 365), fob_index=f(1), postage_list=f(0),
                      dim_divisor=f(166), ocean_shock=f(0))
        self.cat = {c: dict(Z=f(1), demand_mult=f(1)) for c in CATS}
        self.tariff_extra = {}
        self.shocks = list(shocks)

    def ix(self, t):
        return int(min(max(int(t) - self.d0, 0), len(self.days) - 1))

    def at(self, t):
        i = self.ix(t)
        return {k: float(v[i]) for k, v in self.s.items()}

    def tariff(self, hts, duty0, t):
        return duty0

    def postage_table(self, t):
        return ('2023-07-09', 166.0)

    def compound_rf(self, a, b):
        return (1.0 + R_F) ** max(0, int(b) - int(a))


def stub_build_paths(world, d0, d1, shocks=(), z_neutral=False):
    return StubPaths(world, d0, d1, shocks, z_neutral)


class StubLedger:
    def __init__(self):
        self.bal = {a: 0.0 for a in ledgermod.ACCOUNTS}
        self.ap_sub, self.loan_sub = {}, {}
        self.pl_cat = {c: {} for c in CATS}
        self.keep_journal, self.journal = False, []

    @classmethod
    def open(cls, K0, keep_journal=False):
        L = cls()
        L.post('bank', 'equity', K0)
        return L

    cash_out_total = 0.0                             # real Ledger contract: gross bank outflow excl. principal (F5)

    def post(self, dr, cr, amount, cat=None, memo=None, creditor=None, product=None):
        amount = float(amount)
        if amount == 0:
            return
        assert amount > 0 and math.isfinite(amount), (dr, cr, amount)
        self.bal[dr] += amount
        self.bal[cr] -= amount
        if cr == 'bank' and dr != 'loan':
            self.cash_out_total += amount
        for side, sg in ((dr, 1.0), (cr, -1.0)):
            if side == 'ap':
                self.ap_sub[creditor or 'other'] = self.ap_sub.get(creditor or 'other', 0.0) + sg * amount
            if cat is not None and side in ledgermod.PNL:
                self.pl_cat[cat][side] = self.pl_cat[cat].get(side, 0.0) + sg * amount

    def check(self):
        return max(abs(sum(self.bal.values())), abs(self.bal['ap'] - sum(self.ap_sub.values())))

    def book_equity(self):
        return sum(self.bal[a] for a in ledgermod.ASSETS) + sum(self.bal[a] for a in ledgermod.LIABILITIES)

    def snapshot(self):
        return dict(bal=dict(self.bal), ap_sub=dict(self.ap_sub), loan_sub=dict(self.loan_sub))


def stub_liq(L, lots, pipeline, repl, recv, refunds, cb, h_liq=0.8):
    b = L.bal
    inv = sum(q * min(u, repl(ch, c, j)) for q, u, ch, c, j in lots)
    pipe = sum(cash * min(1.0, repl(ch, c, j) / landed) for cash, landed, q, ch, c, j in pipeline)
    return (b['bank'] + b['processor'] + b['reserve'] + h_liq * inv + recv + h_liq * pipe + b['ap'] + b['accrued']
            + b['deferred_rev'] + b['loan'] + b['tax_payable'] - refunds - cb)


class StubProcessor:
    def __init__(self, L):
        self.L, self.closed, self.pending = L, False, {}

    def charge(self, ch):
        fee = 0.029 * ch.amount + 0.30
        self.L.post('processor', 'deferred_rev', ch.amount - fee)
        self.L.post('payment_fees', 'deferred_rev', fee, cat=ch.c)
        self.pending[ch.day + 2] = self.pending.get(ch.day + 2, 0.0) + ch.amount - fee

    def step(self, t, promise_days, mca_take=None):
        amt = min(self.pending.pop(t, 0.0), max(0.0, self.L.bal['processor']))
        self.L.post('bank', 'processor', amt)
        return dict(payout=amt, reserve_change=0.0, closed=False)

    def note_fulfilled(self, n, t):
        pass


class StubSubs:
    def __init__(self):
        self.shopify_on, self.domain, self.misc = True, True, False

    def mark_first_listing(self, t):
        self.misc = True

    def due(self, t):
        # WP1 day0_deferral: state fee + agent on day 0; the cancellable day-0 items for month 0 on day 1
        canc = (39.0 if self.shopify_on else 0.0) + (1.0 if self.domain else 0.0) + \
            (100.0 if (self.misc and self.shopify_on) else 0.0)
        if t == 0:
            return 47.0
        if t == 1:
            return canc
        return 47.0 + canc if C.doy(t) in FIRST_DOYS else 0.0

    def view(self):
        return dict(plan='basic' if self.shopify_on else 'off', domain=self.domain)


class StubCredit:
    def step(self, t, rev12, net30):
        return None

    def mca_take(self, amount):
        return 0.0

    def revolving_available(self, t):
        return 0.0

    def view(self):
        return dict(applications=[])


class StubPayables:
    def __init__(self):
        self.bills = []

    def bill(self, creditor, amount, due_day, t, memo=None):
        self.bills.append([creditor, float(amount), int(due_day)])

    def suspended(self, creditor, t):
        return False


class StubFinance:
    def __init__(self, L, world, run_seed, K0, paths=None):
        self.L, self.processor, self.credit = L, StubProcessor(L), StubCredit()
        self.subs, self.payables = StubSubs(), StubPayables()
        self.neg = []
        self._bankrupt = None

    def apply_actions(self, a, t):
        if a.shopify_plan == 'off':
            self.subs.shopify_on = False
        for name in sorted(a.subscriptions):
            if name == 'domain':
                self.subs.domain = bool(a.subscriptions[name])
        return []

    def accrue(self, t):
        b = self.L.bal['bank']
        if b > 0:
            self.L.post('bank', 'interest_income', b * R_F)

    def settle(self, t, trailing):
        f = self.subs.due(t)
        if f:
            self.L.post('subscriptions', 'bank', f)
        keep = []
        for cr, amt, due in self.payables.bills:
            if due <= t:
                self.L.post('ap', 'bank', amt, creditor=cr)
            else:
                keep.append([cr, amt, due])
        self.payables.bills = keep
        liq = self.L.bal['bank']
        self.neg.append(liq < 0)
        if sum(self.neg[-60:]) >= 30 and self._bankrupt is None:
            self._bankrupt = t
        return dict(liquidity=liq, bankrupt=self._bankrupt is not None, suspended={}, overdue=0.0)

    def liquidity(self, t):
        return self.L.bal['bank']

    @property
    def bankrupt_day(self):
        return self._bankrupt

    def view(self, t):
        return dict(books=dict(bills=[]), finance=dict(applications=[]))

    def burn_cash(self, amount, t):
        x = min(float(amount), max(0.0, self.L.bal['bank']))
        self.L.post('other', 'bank', x)


class StubAfterSales:
    def __init__(self, world, run_seed, L, processor, ful, fin):
        self.n = 0
        self.rules = {}

    def on_delivered(self, orders, t):
        self.n += len(orders)
        self.last = [o.order_id for o in orders]

    def set_rules(self, return_rule=None, ticket_rule=None, decisions=None):
        self.rules = dict(return_rule=return_rule, ticket_rule=ticket_rule)

    def cancel(self, ids, t, orders=None):
        self.cancelled = list(ids)
        return []

    def step(self, t, mk):
        return dict(delivered_total=float(self.n), toys=dict(returns=0.0))

    def expected_refunds(self, t):
        return 0.0

    def pending_chargebacks(self, t):
        return 0.0

    def view(self, t):
        return dict(returns=[], reviews=[], tickets=[])


class StubInventory:
    def __init__(self, world):
        self.world = world
        self.lot = {}
        self.next_id = 1

    def add(self, lot):
        self.lot.setdefault((lot.c, lot.j), []).append(lot)

    def on_hand(self, c):
        a = np.zeros(self.world.cats[c].items.n, np.int64)
        for (cc, j), ls in self.lot.items():
            if cc == c:
                a[j] += sum(x.qty for x in ls)
        return a

    def take(self, c, j):
        ls = self.lot.get((c, j), [])
        while ls and ls[0].qty == 0:
            ls.pop(0)
        if not ls:
            return None
        ls[0].qty -= 1
        return ls[0]

    def lots(self, c=None):
        return [x for (cc, j), ls in sorted(self.lot.items()) for x in ls if (c is None or cc == c) and x.qty > 0]


class StubThreePL:
    def __init__(self, world, run_seed, L, fin, paths):
        self.L, self.world, self.rs = L, world, run_seed
        self.inventory = StubInventory(world)
        self.live_from, self._live = None, False
        self.provider = None
        self.backlog = []

    def choose(self, provider, start_day, t):
        self.provider = int(provider)
        self.live_from = int(start_day) + 7
        self.L.post('setup_fees', 'bank', 690.0)
        return []

    def cancel_orders(self, ids, t):
        ids = set(ids)
        done = [o['order_id'] for o in self.backlog if o['order_id'] in ids]
        self.backlog = [o for o in self.backlog if o['order_id'] not in ids]
        return done

    def step(self, t):
        self._live = self.live_from is not None and t >= self.live_from
        return None

    @property
    def live(self):
        return self._live

    def live_day(self):
        return self.live_from

    def receive_lot(self, lot, t=None):
        self.inventory.add(lot)

    def ship_orders(self, t, orders, mk):
        for od in orders:                                     # stock is taken at once (real ThreePL contract)
            lot = self.inventory.take(od['c'], od['j'])
            if lot is not None:
                self.backlog.append(dict(od, unit_cost=lot.unit_cost))
        if not self._live:
            return []
        todo, self.backlog = self.backlog, []
        out = []
        for od in todo:
            c = od['c']
            lot = SimpleNamespace(unit_cost=od['unit_cost'])
            self.L.post('deferred_rev', 'revenue', od['amount'], cat=c)
            self.L.post('cogs', 'inv_onhand', lot.unit_cost, cat=c)
            self.L.post('fulfilment', 'bank', 3.21, cat=c)
            u = C.uniforms(C.stream_key(self.world.seed, self.rs, od['day'], C.Purpose.SHIP), [od['order_id']])[0]
            late = 2.0 if u < 0.1 else 0.0
            out.append(dict(order_id=od['order_id'], ship_day=t, deliver_day=t + 3 + int(late), late_days=late,
                            lot_defect_rate=0.0, postage=5.0))
        return out

    def accrue_storage(self, t):
        pass

    def view(self, t):
        return dict(status='live' if self._live else ('onboarding' if self.live_from is not None else 'none'))


class StubWholesale:
    def __init__(self, world, run_seed, L, fin, ful, paths):
        self.world, self.L, self.ful = world, L, ful
        self.orders = []
        self.n = 0

    def submit(self, a, t):
        ev = []
        idx = self.world.tid_index()
        for wo in a.wholesale_orders:
            for tid in sorted(wo.lines):
                c, j = idx[tid]
                it = self.world.cats[c].items
                if not it.two_channel[j]:
                    ev.append(dict(kind='rejected', field='wholesale_orders', reason='A-only', tid=tid))
                    continue
                q = int(wo.lines[tid])
                cost = float(it.W0[j]) * q
                self.L.post('prepaid_supplier', 'bank', cost)
                self.n += 1
                self.orders.append(dict(order_id=self.n, c=c, j=j, qty=q, cost=cost, due=t + 3, status='placed',
                                        lines={tid: q}))
        return ev

    def step(self, t):
        for od in self.orders:
            if od['status'] == 'placed' and od['due'] == t:
                self.L.post('inv_onhand', 'prepaid_supplier', od['cost'])
                W0 = float(self.world.cats[od['c']].items.W0[od['j']])
                self.ful.receive_lot(fulfilment.Lot(c=od['c'], j=od['j'], qty=od['qty'], unit_cost=W0, channel='B',
                                                    defect_rate=0.0, arrive_day=t, lot_id=1000 + od['order_id']), t)
                od['status'] = 'delivered'
        return []

    def price(self, c, j, t):
        return float(self.world.cats[c].items.W0[j])

    def receivable(self):
        return 0.0

    def pipeline(self, t):
        return [(od['cost'], od['cost'] / od['qty'], od['qty'], 'B', od['c'], od['j']) for od in self.orders
                if od['status'] == 'placed']

    def view(self, t):
        return dict(accounts={}, orders=[dict(order_id=od['order_id'], c=od['c'], lines=od['lines'],
                                              status=od['status']) for od in self.orders])


class StubProcurement:
    def __init__(self, world, run_seed, L, fin, ful, paths):
        self.submitted = []

    def submit(self, a, t):
        if a.purchase_orders:
            self.submitted.append((t, len(a.purchase_orders)))
        return []

    def step(self, t):
        return []

    def step_logistics(self, t):
        return []

    def tested_ok(self, c, j, t):
        return True

    def pipeline(self, t):
        return []

    def latest_supplier(self, c, j):
        return None

    def formal_entries_12m(self, t):
        return 0

    def view(self, t):
        return dict(pos=[], quotes=[])


def stub_arrivals(world, cw, paths, run_seed, t, z_neutral=False):
    u = C.uniforms(C.stream_key(world.seed, run_seed, t, C.Purpose.NEW_COUNT, cw.ci), np.arange(36)).reshape(9, 4)
    mean = cw.params.M * 0.001
    N = np.floor(mean * (0.5 + u)).astype(np.int64)
    return dict(N=N, N_cand=N // 10, gamma=1.0, mean_N=float(cw.params.M))


def stub_prepare_state(world, cw, m, paths, t, run_seed, opts=None):
    nterm = len(m.ads.terms)
    return SimpleNamespace(searches_exp=np.full(nterm, 10.0), p_head=np.full(9, 0.5), p_brand=np.zeros((m.shops.S, 9)))


def stub_tables(world, cw, m, st, dayads, opts=None):
    return SimpleNamespace(st=st)


def stub_occasions(world, cw, m, paths, run_seed, t):
    mo = m.ours
    idx = np.flatnonzero(mo.alive[:mo.n])
    if not len(idx):
        return dict(cust=idx, cid=idx, occ_no=idx, k=idx, uid=idx)
    u = C.uniforms(C.stream_key(world.seed, run_seed, t, C.Purpose.OCCASION, 0), mo.cid[idx])
    sel = idx[u < 0.03]
    return dict(cust=sel, cid=mo.cid[sel], occ_no=np.zeros(len(sel), int), k=np.zeros(len(sel), int), uid=mo.cid[sel])


def stub_serve(world, cw, m, tables, dayads, paths, run_seed, t, N, occ, waiters, stock, attribution):
    it, dy = cw.items, m.items
    c = cw.c
    nterm = len(m.ads.terms)
    orders = []
    ou = np.flatnonzero((it.owner == -1) & dy.listed & dy.in_stock)
    if len(ou):
        u = C.uniforms(C.stream_key(world.seed, run_seed, t, C.Purpose.SHOPPER, 99), ou)
        for j, uj in zip(ou, u):
            k = int(uj < 0.7) + int(uj < 0.3)
            if dy.P[j] > 3.0 * it.P_ref[j]:
                k = 0
            for i in range(k):
                if stock[j] <= 0:
                    break
                stock[j] -= 1
                sid = int(C.shopper_ids(t, cw.ci, int(it.sub[j]), 0, 1)[0]) + int(j) * 8 + i
                orders.append(demand.Order(uid=int(C.order_uid('new', sid)), c=c, j=int(j), cust=-1, sid=sid, seg=1,
                                           region=i % 4, amount=float(dy.P[j]), shipfee=float(dy.shipfee[j]), day=t,
                                           kind='new', via='org', saw_ad=False))
        for n_, cu in enumerate(np.asarray(occ['cust'], int)):
            j = int(ou[0])
            if stock[j] > 0:
                stock[j] -= 1
                cid = int(m.ours.cid[cu])
                orders.append(demand.Order(uid=int(C.order_uid('repeat', cid, n_ % 200)), c=c, j=j, cust=int(cu), sid=cid,
                                           seg=1, region=int(m.ours.reg[cu]), amount=float(dy.P[j]),
                                           shipfee=float(dy.shipfee[j]), day=t, kind='repeat', via='repeat',
                                           saw_ad=False))
    for i in np.flatnonzero(m.ads.bid[:, 0] > 0):
        sp = min(float(m.ads.budget[i, 0]), 2.0 * float(m.ads.bid[i, 0]))
        dayads.spend[i, 0] += sp
        dayads.clicks[i, 0] += 2.0
    return demand.OursDay(orders=orders, considered_us=np.zeros((9, 4)), cand_out=None, to_rivals=np.zeros(it.n),
                          encounters=dict(own=0.0, rival=0.0, none=0.0, wait=0.0), new_waiters=[],
                          clicks=np.zeros(nterm), spend=np.zeros(nterm), impressions_sampled=np.zeros(nterm),
                          occasion_searches=np.zeros(nterm))


def stub_add_customers(world, cw, m, run_seed, t, orders):
    mo = m.ours
    new = [o for o in orders if o.cust < 0]
    if new and mo.n + len(new) > len(mo.cid):
        cap = 2 * (mo.n + len(new))
        for name in ('cid', 'lam', 'p', 'seg', 'reg', 'alive', 'lapse_day', 'mult', 'born_day', 'n_orders', 'no_repeat'):
            a = getattr(mo, name)
            b = np.zeros(cap, a.dtype)
            b[:len(a)] = a
            setattr(mo, name, b)
        for name in ('want_ring', 'oos_ring'):
            a = getattr(mo, name)
            b = np.zeros((a.shape[0], cap), a.dtype)
            b[:, :a.shape[1]] = a
            setattr(mo, name, b)
    idx = []
    for o in new:
        i = mo.n
        mo.cid[i], mo.alive[i], mo.born_day[i], mo.reg[i], mo.p[i] = o.sid, True, t, o.region, 0.3
        mo.n += 1
        o.cust = i
        idx.append(i)
    for o in orders:
        mo.n_orders[o.cust] += 1
    return np.asarray(idx, np.int64)


def stub_rival_expected(world, cw, m, tables, dayads, paths, t, N, ours=None):
    it = cw.items
    Sn, nterm = m.shops.S, len(m.ads.terms)
    riv = (it.owner > 0) & m.items.listed
    scale = float(np.asarray(N['N']).sum()) / (cw.params.M * 0.001 * 36)
    units = np.where(riv, it.units_ref * scale, 0.0)
    rev = np.bincount(np.maximum(it.owner, 0), weights=np.where(riv, units * np.nan_to_num(m.items.P), 0.0),
                      minlength=Sn)
    rev[0] = 0.0
    z = np.zeros((nterm, Sn))
    return demand.RivalDay(units=units, revenue_shop=rev, orders_shop=rev / 20.0, new_customers=np.zeros((Sn, 3)),
                           repeat=dict(searches=np.zeros(nterm)), buyers=np.zeros(9), conv_k=np.zeros(9),
                           visits=dict(visits=rev / 10.0), clicks=z, spend=z.copy(), impressions_w=z.copy())


def stub_prepare_ads(world, cw, m, paths, t, st, q, ads_off=False):
    nterm, Sn = len(m.ads.terms), m.shops.S
    return ads.DayAds(stats={}, throttle=np.ones((nterm, Sn)), searches_exp=np.asarray(st.searches_exp), bidders={},
                      spend=np.zeros((nterm, Sn)), clicks=np.zeros((nterm, Sn)), impressions_w=np.zeros((nterm, Sn)),
                      sampled_impressions=np.zeros(nterm))


def stub_accrue(cw, m, t, rev, dayads, mean_N, lam):
    m.shops.Zd[:] = (1 - DELTA_Z_DAY) * m.shops.Zd + rev


def stub_impressions(dayads, head):
    dayads.impressions_w[:9, :] = np.asarray(head)[:, None] * 0.01


class StubAttribution:
    def saw(self, ids, term_idx, t):
        pass

    def attribute(self, orders, t):
        return None


class StubRivalMarket:
    def __init__(self, world, cw, paths, cost_paths=None):
        self.world, self.cw = world, cw

    def reprice(self, m, t, cost_t, frozen_shops=(), price_mult=None):
        if t % 7:
            return
        it = self.cw.items
        riv = np.flatnonzero((it.owner > 0) & ~np.isin(it.owner, list(frozen_shops)))
        k = C.stream_key(self.world.seed, -1, t, C.Purpose.RIVAL_PRICE, self.cw.ci)
        u = C.uniforms(k, riv)
        ch = riv[u < 0.15]
        f = 1.0 + 0.3 * (C.uniforms(k + 1, ch) - 0.5)
        dy = m.items
        dy.p[ch] = np.round(dy.p[ch] * f, 2)
        dy.P[ch] = dy.p[ch] + dy.shipfee[ch]
        dy.regular_P[ch] = dy.P[ch]

    def entry_exit(self, m, t, shares, margin):
        assert len(shares) == m.shops.S and math.isfinite(margin)
        return []

    def post_sales(self, m, t, rday):
        m.items.units_ring[t % 28] = rday.units
        m.shops.revenue_ring[t % 180] = rday.revenue_shop

    def contribution_margin(self, m, t):
        return np.full(m.shops.S, 0.2)


class StubToolBox:
    def __init__(self, view, t):
        self.view, self.t = view, t


class StubStockChain:
    def __init__(self, world, c):
        self.n = world.cats[c].items.n

    def state_vector(self, t):
        return np.ones(self.n, bool)


def install_stubs(mp):
    cum = np.r_[0, np.cumsum(C.MONTH_DAYS)]
    mp.setattr(C, 'month_index', lambda t: (C.year_of(t) - 1) * 12 + C.month_of(t))
    mp.setattr(C, 'month_start', lambda t: (int(t) // 365) * 365 + int(cum[C.month_of(t)]))
    mp.setattr(C, 'federal_holidays', lambda year: set())
    mp.setattr(C, 'is_business_day', lambda t: C.weekday(t) < 5)
    mp.setattr(C, 'first_of_months', lambda d0, d1: [d for d in range(int(d0), int(d1)) if C.doy(d) in FIRST_DOYS])
    mp.setattr(pathsmod, 'build_paths', stub_build_paths)
    mp.setattr(ledgermod, 'Ledger', StubLedger)
    mp.setattr(ledgermod, 'liquidation_equity', stub_liq)
    mp.setattr(ledgermod, 'score', lambda liq, K0, comp: liq - K0 * comp)
    mp.setattr(ledgermod, 'bankrupt_score',
               lambda L_b, roll, dn, K0, comp, penalty=0.1: min(L_b * roll, dn) - K0 * comp - penalty * K0)
    mp.setattr(finance, 'FirmFinance', StubFinance)
    mp.setattr(aftersales, 'AfterSales', StubAfterSales)
    mp.setattr(fulfilment, 'ThreePL', StubThreePL)
    mp.setattr(wholesale, 'Wholesale', StubWholesale)
    mp.setattr(wholesale, 'StockChain', StubStockChain)
    mp.setattr(procurement, 'Procurement', StubProcurement)
    mp.setattr(logistics, 'outbound_postage', lambda w, v, reg, key, div: np.full(np.shape(w), 5.0))
    mp.setattr(logistics, 'fastest_transit', lambda g: 2)
    mp.setattr(demand, 'arrivals', stub_arrivals)
    mp.setattr(demand, 'prepare_state', stub_prepare_state)
    mp.setattr(demand, 'consideration_tables', stub_tables)
    mp.setattr(demand, 'our_occasions', stub_occasions)
    mp.setattr(demand, 'serve_ours', stub_serve)
    mp.setattr(demand, 'add_customers', stub_add_customers)
    mp.setattr(demand, 'rival_expected', stub_rival_expected)
    mp.setattr(ads, 'prepare_ads', stub_prepare_ads)
    mp.setattr(ads, 'shared_term_throttle', lambda d, term, shop, budget: None)
    mp.setattr(ads, 'our_quality', lambda ms, t: 0.8 + 0.2 * min(1.0, sum(float(m.shops.clicks_total[0])
                                                                          for m in ms.values()) / 1000.0))
    mp.setattr(ads, 'expected_charges', lambda d, s, shop=0: None)
    mp.setattr(ads, 'impressions_head', stub_impressions)
    mp.setattr(ads, 'accrue', stub_accrue)
    mp.setattr(ads, 'Attribution', StubAttribution)
    mp.setattr(rivals, 'RivalMarket', StubRivalMarket)
    mp.setattr(tools, 'ToolBox', StubToolBox)
    mp.setattr(tools, 'backcast_search', lambda world, c, k, days: np.full(len(days), 5.0))


@pytest.fixture
def stubs(monkeypatch):
    install_stubs(monkeypatch)
    return monkeypatch


@pytest.fixture(scope='module')
def world():
    return tiny_world(seed=3)


# ===================================================================================================== test policies
class DNPolicy:
    name = 'dn'

    def act(self, t, obs):
        if t == 0:
            return I.Action(shopify_plan='off', subscriptions={'domain': False})
        return I.Action()


def shop_items(w, c='accessories', n=3):
    it = w.cats[c].items
    js = [j for j in range(it.n) if it.owner[j] == -1 and it.offered[j] and it.two_channel[j]][:n]
    return [str(it.tid[j]) for j in js], js


class ShopPolicy:
    """stateless: decides from (t, obs) only, so a fresh instance can take over a branch."""
    name = 'shop'

    def __init__(self, w, c='accessories', threepl=True, bid=0.6):
        self.c, self.threepl, self.bid = c, threepl, bid
        self.tids, js = shop_items(w, c)
        it = w.cats[c].items
        self.p = {t_: round(float(it.p_ref[j]), 2) for t_, j in zip(self.tids, js)}
        self.f = {t_: round(float(it.ship_ref[j]), 2) for t_, j in zip(self.tids, js)}
        self.sub = C.SUBS_OF[c][int(it.sub[js[0]])]

    def act(self, t, obs):
        a = I.Action()
        if t == 0:
            if self.threepl:
                a.threepl = I.ThreePLChoice(provider=0)
            a.ad_account = True
            return a
        if t == 1:
            a.wholesale_orders = [I.WholesaleOrder(c=self.c, source='cat', lines={x: 60 for x in self.tids})]
            a.prices, a.shipfees = dict(self.p), dict(self.f)
        if t == 2:
            a.list_items = list(self.tids)
            a.bids = {('head', self.sub): self.bid}
            a.budgets = {('head', self.sub): 20.0}
            a.promise_days = 5
        if t >= 2 and t % 10 == 0:
            low = [x for x, v in sorted(obs.shop['listed'].items()) if v['on_hand'] + v['in_transit_B'] < 30]
            if low:
                a.wholesale_orders = [I.WholesaleOrder(c=self.c, source='cat', lines={x: 40 for x in low})]
        return a


class StopPolicy:
    """branch arm: delist everything and stop ads."""
    name = 'stop'

    def act(self, t, obs):
        return I.Action(delist_items=sorted(obs.shop['listed']), bids={('head', 'T1'): 0.0})


class Switch:
    """fresh-run twin of a branch: `a` for decisions of days < d - 1, `b` from day d - 1 on."""
    name = 'switch'

    def __init__(self, a, b, d):
        self.a, self.b, self.d = a, b, d

    def act(self, t, obs):
        return (self.a if t < self.d - 1 else self.b).act(t, obs)


class NullTail:
    name = 'tail'

    def __init__(self, world=None, tail_prices=None):
        self.tail_prices = tail_prices

    def act(self, t, obs):
        return I.Action()


# ===================================================================================================== tests
def test_import_and_registries():
    for mod in (simmod, runmod):
        assert isinstance(mod.MODULE_INVENTED, dict) and isinstance(mod.MODULE_NOT_IMPLEMENTED, list)
        assert isinstance(mod.MODULE_SPEC_NOTES, list)
    assert len(simmod.MODULE_INVENTED) >= 10 and len(simmod.MODULE_SPEC_NOTES) >= 5
    for k, v in simmod.MODULE_INVENTED.items():
        assert isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], str), k
    import inspect
    src = inspect.getsource(simmod) + inspect.getsource(runmod)
    assert 'NotImplementedError(' not in src


def test_draw_T_range_and_determinism(world):
    Ts = [runmod.draw_T(world, s) for s in range(200)]
    lo, hi = SPEC['T_range']
    assert min(Ts) >= lo and max(Ts) <= hi and len(set(Ts)) > 100
    assert Ts == [runmod.draw_T(world, s) for s in range(200)]


def test_do_nothing_closed_form(stubs, world):
    T = 912
    res = runmod.run_policy(world, DNPolicy(), 0, fixed_T=T, tail_policy=NullTail)
    assert res.days_run == T + 183 and res.bankrupt_day is None
    dn = runmod.do_nothing_score(world, T)
    assert abs(res.score - dn) < 1.0, (res.score, dn)
    E = T + 182
    months = len([d for d in range(E + 1) if C.doy(d) in FIRST_DOYS])
    fv = sum(47.0 * (1 + R_F) ** (E - d) for d in range(E + 1) if C.doy(d) in FIRST_DOYS)
    assert abs(res.score + fv) < 1.0 and months == 36
    assert res.data['ledger_max_gap'] < 0.01


def test_ledger_balanced_and_orders(stubs, world):
    res = runmod.run_policy(world, ShopPolicy(world), 0, horizon=120, record_daily=True)
    d = res.data
    assert d['ledger_max_gap'] < 0.01
    assert d['threepl_live_day'] == 8 and d['first_listing_day'] == 3 and d['first_order_day'] == 8
    assert d['daily']['orders'].sum() > 50 and d['first_ad_day'] is not None
    assert sum(len(v['born_day']) for v in d['customers'].values()) > 30
    assert d['ads']['head:E1']['spend'].sum() > 0
    assert d['lots'] and d['lots'][0]['channel'] == 'B'
    assert np.isfinite(d['liq_series']).all()
    json.dumps(res.to_json())


def test_rerun_identical_and_length_independent(stubs, world):
    a = runmod.run_policy(world, ShopPolicy(world), 0, horizon=150)
    b = runmod.run_policy(world, ShopPolicy(world), 0, horizon=150)
    c = runmod.run_policy(world, ShopPolicy(world), 0, horizon=100)
    assert a.score == b.score and a.data['series_hash'] == b.data['series_hash']
    assert a.data['series_hash_at'][100] == c.data['series_hash_at'][100] == c.data['series_hash']
    d = runmod.run_policy(world, ShopPolicy(world), 1, horizon=100)
    assert d.data['series_hash'] != c.data['series_hash']


def test_no_threepl_no_orders(stubs, world):
    res = runmod.run_policy(world, ShopPolicy(world, threepl=False), 0, horizon=60, record_daily=True)
    assert res.data['daily']['orders'].sum() == 0 and res.data['first_listing_day'] is None
    assert res.data['first_order_day'] is None and res.data['threepl_live_day'] is None


def test_actions_take_effect_next_day(stubs, world):
    tid = shop_items(world)[0][0]
    c, j = world.tid_index()[tid]

    class Pricer(ShopPolicy):
        def act(self, t, obs):
            a = super().act(t, obs)
            if t == 20:
                a.prices = {tid: 33.33}
            return a
    seen = {}

    def hook(sim, t):
        seen[t] = float(sim.mk[c].items.p[j])
        return dict(p=seen[t])
    res = runmod.run_policy(world, Pricer(world), 0, horizon=25, hooks=[(20, 'p20', hook), (21, 'p21', hook)])
    assert seen[20] != 33.33 and seen[21] == 33.33
    assert res.data['hooks']['p21'][21]['p'] == 33.33


def test_validation_rejections(stubs, world):
    tids, js = shop_items(world)
    rival = str(world.cats['toys'].items.tid[0])
    got = []

    class Bad(ShopPolicy):
        def act(self, t, obs):
            a = super().act(t, obs)
            if t == 0:
                a.list_items = [tids[0]]                       # stock only in transit after T0 -> accepted
            if t == 4:
                a.prices = {tids[1]: -1.0}
                a.bids = {('head', 'T1'): 30.0, ('head', 'XX'): 1.0}
                a.promise_days = 2
                a.list_items = [rival, 'nope']
                a.leniency = 1.5
            if t == 5:
                got.extend(obs.events)
            return a
    runmod.run_policy(world, Bad(world), 0, horizon=8)
    reasons = sorted((e['field'], e['reason'].split(':')[0]) for e in got if e['kind'] == 'rejected')
    fields = [f for f, _ in reasons]
    for f in ('prices', 'bids', 'promise_days', 'list_items', 'leniency'):
        assert f in fields, (f, reasons)
    assert fields.count('bids') == 2 and fields.count('list_items') == 2


def test_listing_gate_and_price_required(stubs, world):
    tids, js = shop_items(world)
    got = []

    class P(ShopPolicy):
        def act(self, t, obs):
            a = I.Action()
            if t == 0:
                a.threepl = I.ThreePLChoice(provider=0)
                a.list_items = [tids[0]]                       # no price, no stock -> rejected (no price first)
            if t == 1:
                a.prices = {tids[0]: 10.0}
                a.list_items = [tids[0]]                       # priced, no stock -> rejected (D93)
            if t == 2:
                a.wholesale_orders = [I.WholesaleOrder(c='accessories', source='cat', lines={tids[0]: 6})]
                a.list_items = [tids[0]]                       # B order placed at T0 the same day -> listed
            got.append((t, [e['reason'] for e in obs.events if e['kind'] == 'rejected']))
            return a
    res = runmod.run_policy(world, P(world), 0, horizon=5)
    ev = dict(got)
    assert ev[1] == ['no price'] and ev[2] == ['no stock on hand or in transit (D93)'] and ev[3] == []
    assert res.data['first_listing_day'] == 3


def test_branch_equals_fresh_run(stubs, world):
    d = 40
    br = runmod.branch_run(world, ShopPolicy(world), d, dict(same=dict(policy=ShopPolicy(world)),
                                                             stop=dict(policy=StopPolicy(), liq_days=(60,))),
                           0, horizon=90)
    fresh_same = runmod.run_policy(world, ShopPolicy(world), 0, horizon=90)
    fresh_stop = runmod.run_policy(world, Switch(ShopPolicy(world), StopPolicy(), d), 0, horizon=90, liq_days=(60,))
    assert br['same'].score == fresh_same.score
    assert br['same'].data['series_hash'] == fresh_same.data['series_hash']
    assert br['stop'].score == fresh_stop.score
    assert br['stop'].data['series_hash'] == fresh_stop.data['series_hash']
    assert br['stop'].data['liq_at'][60] == fresh_stop.data['liq_at'][60]
    assert br['stop'].score != br['same'].score
    b = br['_base']
    assert b['d'] == d and b['L_d'] >= b['L_b'] and b['fixed_fees_fv'] > 0


def test_branch_burn_cash(stubs, world):
    d = 30
    br = runmod.branch_run(world, ShopPolicy(world), d, dict(burn=dict(policy=ShopPolicy(world),
                                                                       burn_cash=[(d - 1, 100000.0)]),
                                                             keep=dict(policy=ShopPolicy(world))), 0, horizon=60)
    assert abs(br['burn'].data['burned'] - 100000.0) < 1e-6
    assert br['keep'].score - br['burn'].score > 99000.0


def test_hooks_do_not_change_state(stubs, world):
    hashes = {}

    def hook(sim, t):
        before = sim.state_hash()
        out = dict(L=sim.liquidation_equity(t), n=len(sim.view.rival_listing(sim.view.rival_shops('toys')[0], t)),
                   s=float(sim.view.expected_searches('toys', ('head', 'T1'), t - 5, t + 1).sum()))
        hashes[t] = (before, sim.state_hash())
        return out
    a = runmod.run_policy(world, ShopPolicy(world), 0, horizon=60, hooks=[(10, 'h', hook), (40, 'h', hook)])
    b = runmod.run_policy(world, ShopPolicy(world), 0, horizon=60)
    assert all(x == y for x, y in hashes.values()) and len(hashes) == 2
    assert a.data['series_hash'] == b.data['series_hash'] and a.score == b.score
    assert set(a.data['hooks']['h']) == {10, 40}


def test_frozen_tail(stubs, world):
    T = 60
    tids, js = shop_items(world)

    class Changer(ShopPolicy):
        def act(self, t, obs):
            a = super().act(t, obs)
            if t == 30:
                a.prices = {tids[0]: self.p[tids[0]] * 1.2}
            return a
    seen = {}

    def hook(sim, t):
        seen[t] = {x: float(sim.mk['accessories'].items.P[j]) for x, j in zip(tids, js)}
        return {}
    res = runmod.run_policy(world, Changer(world), 0, fixed_T=T, tail_policy=NullTail, record_daily=True,
                            hooks=[(T - 1, 'a', hook), (T, 'b', hook), (T + 100, 'c', hook)])
    assert res.T == T and res.days_run == T + 183
    sim = simmod.Sim(world, Changer(world), 0, dict(fixed_T=T, tail_policy=NullTail))
    sim.run(until=T)
    tp = sim.frozen_tail_prices(T)
    j0 = js[0]
    r = sim.item_rec[('accessories', j0)]
    U, P = r['units'][0:T], r['P'][0:T]
    ok = U > 0
    want = round(float((U[ok] * P[ok]).sum() / U[ok].sum()), 2)
    assert abs(tp[('accessories', j0)]['P'] - want) < 1e-9
    for x, j in zip(tids, js):
        assert abs(seen[T][x] - tp[('accessories', j)]['P']) < 1e-9 and seen[T + 100][x] == seen[T][x]
    assert tp[('accessories', j0)]['shipfee'] <= tp[('accessories', j0)]['P'] - 0.01 + 1e-12


def test_bankruptcy_score(stubs, world):
    class Burner(DNPolicy):
        pass
    res = runmod.run_policy(world, Burner(), 0, fixed_T=912, burn_cash=[(10, 1e9)], tail_policy=NullTail)
    assert res.bankrupt_day is not None and res.days_run == res.bankrupt_day + 1
    E = 912 + 182
    roll = (1 + R_F) ** (E - res.bankrupt_day)
    dn = runmod.do_nothing_liq(world, 912)
    want = min(res.score_raw * roll, dn) - SPEC['K0'] * (1 + R_F) ** (E + 1) - 0.1 * SPEC['K0']
    assert abs(res.score - want) < 1e-6 and res.score_raw < 0


def test_observation_public_only(stubs, world):
    seen = []

    class Look(ShopPolicy):
        def act(self, t, obs):
            if t in (0, 30):
                seen.append(obs)
            return super().act(t, obs)
    runmod.run_policy(world, Look(world), 0, horizon=40)
    bad = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str) and k in I.LATENT_NAMES:
                    bad.append(path + [k])
                walk(v, path + [str(k)])
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, path + [str(i)])
        elif hasattr(x, '__dataclass_fields__'):
            for k in x.__dataclass_fields__:
                if k in I.LATENT_NAMES:
                    bad.append(path + [k])
                walk(getattr(x, k), path + [k])
    for o in seen:
        walk({k: getattr(o, k) for k in o.__dataclass_fields__ if k != 'tools'}, [])
    assert not bad, bad
    o = seen[1]
    assert o.public is seen[0].public                                  # static part shared, never copied
    tid = sorted(o.shop['listed'])[0]
    assert o.sales['units'][tid].base is not None and len(o.sales['units'][tid]) == 31   # views [0:t+1]
    assert o.calendar.day == 30 and isinstance(o.tools, StubToolBox) and o.tools.t == 30
    assert ('head', 'E1') in o.ads and 'account' in o.ads
    assert all(v['hidden'] is False for v in o.shop['listed'].values())


def test_simview_protocol(stubs, world):
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(horizon=40))
    sim.run(until=40)
    v = sim.view
    v.day = 39
    for name in [m for m in dir(I.SimViewProtocol) if not m.startswith('_') and callable(getattr(I.SimViewProtocol, m))]:
        assert callable(getattr(v, name, None)), name
    shop = v.rival_shops('toys')[0]
    page = v.rival_listing(shop, 39)
    assert page and {'pid', 'tid', 'sub', 'price', 'ship_fee', 'strike_price', 'in_stock', 'rating', 'n_reviews',
                     'leniency', 'promise_days'} <= set(page[0])
    assert v.rival_listing(shop, -5)[0]['price'] == float(world.warm_history['toys'].p[86, 0])
    h = v.rival_history(page[0]['pid'], -100, 40)
    assert h['days'][0] == -91 and h['days'][-1] == 39 and len(h['p']) == 131
    s = v.expected_searches('toys', ('head', 'T1'), -100, 40)
    assert len(s) == 140 and s[0] == 5.0 and s[-1] == 10.0
    with pytest.raises(ValueError):
        v.expected_searches('toys', ('head', 'T1'), 0, 41)
    assert len(v.all_searches(-3, 3)) == 6
    assert v.index_series('fax', -10, 40).shape == (50,)
    fr = v.freight_rates(39)
    assert fr['postage_list'] == '2023-07-09' and fr['fax'] == SPEC['FAX']
    pl = v.platform_listings('T1')
    assert pl and all(I.supplier_row(s_['supplier_id'])[0] == 0 for d in pl for s_ in d['suppliers'])
    for code in ('A1', 'E1'):
        assert all(I.supplier_row(s_['supplier_id'])[0] == CAT_ID[C.SUB_INDEX[code][0]] and s_['supplier_id'] >= 10 ** 6
                   for d in v.platform_listings(code) for s_ in d['suppliers'])
    assert pl is v.platform_listings('T1')
    wl = v.wholesale_listings('E1', 39)
    assert wl and {'tid', 'source', 'W', 'case_pack', 'in_stock', 'minimum'} <= set(wl[0])
    mv = v.shop_visits_month(shop, 0)
    assert mv['visits'] > 0 and abs(mv['uniques'] - 0.61 * mv['visits']) < 1e-9
    acc = v.our_ad_account()
    assert acc['payment_method'] is True and acc['spend_30d'] > 0
    assert isinstance(v.term_bidders('toys', ('head', 'T1'), 39), int)
    assert isinstance(v.first_slot_cpcs('toys', ('head', 'T1'), 30, 40), np.ndarray)


def test_snapshot_is_independent(stubs, world):
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(horizon=50))
    sim.run(until=20)
    snap = sim.snapshot()
    assert snap.world is sim.world and snap.paths is sim.paths and snap.public is sim.public
    assert snap.mk['toys'] is not sim.mk['toys'] and snap.view.sim is snap
    h = snap.state_hash()
    sim.run()
    assert snap.state_hash() == h


def test_rival_events_recorded(stubs, world):
    res = runmod.run_policy(world, DNPolicy(), 0, horizon=70)
    ev = res.data['rival_events']['by_cat']['toys']
    assert ev['item_weeks'] == 10 * 12 and 0 < ev['item_weeks_changed'] < ev['item_weeks']
    assert len(ev['sizes']) >= ev['item_weeks_changed'] and 0 < ev['median_size'] < 0.2
    pooled = res.data['rival_events']
    assert pooled['item_weeks'] == 3 * 10 * 12 and abs(pooled['prob'] - pooled['item_weeks_changed'] / 360) < 1e-12


def test_result_fields_read_by_acceptance(stubs, world):
    """the Result.data layout accept_v05.summarize_run parses (R18 throttle rows, R19 cohort, R22 returns, R25 pooled
    rival events, R44 buyers, R68 lots) -- checked through accept_v05's own parser when it is importable."""
    res = runmod.run_policy(world, ShopPolicy(world), 0, horizon=120, record_daily=True)
    d = res.data
    assert set(d['budget_throttle']) >= {'spend', 'budget', 'throttle', 'by_term'}
    assert len(d['budget_throttle']['spend']) == len(d['budget_throttle']['budget']) > 0
    assert all('realised' in v and 'n' in v for v in d['repeat_cohort'].values())
    assert all('rate' in v and 'count' in v for v in d['returns'].values())
    assert d['lots'] and {'channel', 'unit_cost', 'cD', 'tid'} <= set(d['lots'][0])
    assert set(d['buyers_by_year']) == set(CATS) and d['buyers_by_year']['accessories'][0] > 0
    assert d['listed_tids'] == sorted(shop_items(world)[0]) and d['threepl']['provider'] == 0
    assert set(d['cat_stats']['toys']) >= {'conv_y1', 'org_share_y1'}
    for c in CATS:
        assert len(d['revenue_day'][c]) == 120 and len(d['orders_day'][c]) == 120
    import accept_v05 as A
    summ = A.summarize_run(res)
    assert summ['r18'] is not None and summ['r18']['days'] >= 0
    assert summ['rival_events']['item_weeks'] > 0 and summ['returns'] is not None and summ['cohort'] is not None
    assert summ['first']['listing'] == 3 and summ['orders'] == d['daily']['orders'].sum()
    assert summ['buyers_y'] is not None and summ['listed'] == d['listed_tids']


def test_tail_filters_controls(stubs, world):
    T = 40

    class Greedy(NullTail):
        def act(self, t, obs):
            return I.Action(list_items=sorted(obs.shop['listed']) + ['x'], shopify_plan='off', prices={'x': 1.0},
                            leniency=0.25)
    res = runmod.run_policy(world, ShopPolicy(world), 0, fixed_T=T, tail_policy=Greedy, record_daily=True)
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(fixed_T=T, tail_policy=Greedy))
    sim.run(until=T + 5)
    assert sim.subs.shopify_on and sim.leniency == 0.25 and sim.tail
    assert res.data['daily']['orders'][T + 10:].sum() > 0


def _real_or_skip(fn):
    """integration: every producer exists, so a NotImplementedError is a failure (no skip)."""
    return fn()


def test_dn_identity_real_modules():
    """DESIGN 1.6 / D101 (WP2 + WP7): a 365-day do-nothing Sim and rivals.rival_only_run(arrivals='realised', run_seed=0)
    give the same rival revenues to 1e-9; and the do-nothing liquidation equity equals the closed form (R36 / D50) to $1.
    Real producers on fakes.tiny_world; skipped while any of them is a skeleton."""
    w = tiny_world(seed=1)
    from sim05.policies.base import DoNothingPolicy
    res = _real_or_skip(lambda: runmod.run_policy(w, DoNothingPolicy(w), 0, horizon=365, record_daily=True))
    ro = _real_or_skip(lambda: rivals.rival_only_run(w, 'toys', 365, arrivals='realised', run_seed=0))
    a = np.asarray(ro['revenue_shop'], float)
    b = np.asarray(res.data['daily']['rival_revenue_shop']['toys'], float)
    assert a.shape == b.shape and a[:, 1:].sum() > 0
    assert np.max(np.abs(a[:, 1:] - b[:, 1:])) <= 1e-9 * max(1.0, np.abs(a).max()), np.max(np.abs(a - b))
    dn = runmod.do_nothing_liq(w, 364 - SPEC['tail_days'], end=364)
    assert abs(res.score - dn) < 1.0, (res.score, dn)
    assert res.data['ledger_max_gap'] < 0.01


def test_real_rerun_length_and_hooks():
    """real producers, rule baseline on tiny_world: rerun identical (with hooks that read state and call SimView /
    ToolBox-facing methods), state hash unchanged by hooks, first 50 days independent of the run length."""
    w = tiny_world(seed=1)
    from sim05.policies import make_policy
    hashes = []

    def hook(sim, t):
        h0 = sim.state_hash()
        v = sim.view
        shop = v.rival_shops('toys')[0]
        out = dict(L=sim.liquidation_equity(t), n=len(v.rival_listing(shop, t)),
                   s=float(v.expected_searches('toys', ('head', 'T1'), t - 3, t + 1).sum()),
                   cpc=len(v.first_slot_cpcs('toys', ('head', 'T1'), t - 5, t + 1)))
        hashes.append((h0, sim.state_hash()))
        return out
    a = _real_or_skip(lambda: runmod.run_policy(w, make_policy('baseline', w), 0, horizon=70,
                                                hooks=[(20, 'h', hook), (45, 'h', hook)]))
    b = runmod.run_policy(w, make_policy('baseline', w), 0, horizon=70)
    c = runmod.run_policy(w, make_policy('baseline', w), 0, horizon=50)
    assert all(x == y for x, y in hashes) and len(hashes) == 2
    assert a.score == b.score and a.data['series_hash'] == b.data['series_hash']
    assert a.data['series_hash_at'][50] == c.data['series_hash']
    assert a.data['ledger_max_gap'] < 0.01 and a.data['first_listing_day'] is not None


def test_real_platform_ids_decode_in_procurement():
    """SimView.platform_listings publishes supplier ids that procurement decodes back to the right category / row
    (the id scheme is WP3's; a mismatch would send every inquiry to the wrong supplier)."""
    w = tiny_world(seed=1)
    from sim05.policies.base import DoNothingPolicy
    sim = _real_or_skip(lambda: simmod.Sim(w, DoNothingPolicy(w), 0, dict(horizon=5)))
    sim.run(until=2)
    for code in ('T1', 'A2', 'E3'):
        c, k = C.SUB_INDEX[code]
        pl = sim.view.platform_listings(code)
        assert pl
        for d in pl:
            for s_ in d['suppliers']:
                cu = sim.proc._sup(s_['supplier_id']) if hasattr(sim.proc, '_sup') else None
                assert cu is not None and cu[0] == c, (code, s_['supplier_id'], cu)
                assert str(w.cats[c].items.tid[int(w.cats[c].suppliers.item[cu[1]])]) == d['tid']
                assert I.supplier_uid(*I.supplier_row(s_['supplier_id'])) == s_['supplier_id']


def test_real_branch_from_snapshot():
    """real producers: branch_run at d = 30 with an arm continuing the snapshot's own base policy equals the
    uninterrupted run (deep copy of every module's state)."""
    w = tiny_world(seed=2)
    from sim05.policies import make_policy
    br = _real_or_skip(lambda: runmod.branch_run(w, make_policy('baseline', w), 30, dict(cont=dict(policy=None)), 0,
                                                 horizon=60))
    ref = runmod.run_policy(w, make_policy('baseline', w), 0, horizon=60)
    assert br['cont'].score == ref.score and br['cont'].data['series_hash'] == ref.data['series_hash']
    assert br['_base']['L_d'] >= br['_base']['L_b']


def test_timing_realistic_world_with_stubs(stubs):
    """not a gate: the Sim's own per-day overhead on realistic_world with stubbed producers (reported, WP7 6.5 gate
    needs the real world 1)."""
    w = realistic_world()
    t0 = time.perf_counter()
    res = runmod.run_policy(w, ShopPolicy(w), 0, horizon=120)
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / 120
    prof = res.data['step_ms_per_day']
    print('\nrealistic_world, stubbed producers: %.2f ms/day total (init %.2f s); per step %s'
          % (ms, res.data['init_s'], {k: round(v, 3) for k, v in prof.items()}))
    assert ms < 60.0


# ===================================================================================================== audit fixes (W3)
def test_tail_takes_over_every_ad_control_and_promise(stubs, world):
    """audit F1 / H3: s10 "接管全部控制量" -- bids and budgets the agent set on its brand term and on head terms the frozen
    baseline does not name stop at T; the baseline's terms are the complete set every tail day; fast_promise is reset;
    balance payments are forced to auto."""
    T = 40
    agent = ShopPolicy(world)
    sub = agent.sub
    extra = (('brand', 'us'), ('head', 'T9'))

    class Agent(ShopPolicy):
        def act(self, t, obs):
            a = super().act(t, obs)
            if t == T - 1:
                a.bids = {('brand', 'us'): 3.0, ('head', 'T9'): 5.0, ('head', sub): 0.6}
                a.budgets = {('brand', 'us'): 400.0, ('head', 'T9'): 300.0, ('head', sub): 20.0}
                a.fast_promise = True
                a.balance_payments = 'manual'
            return a
    seen = []

    class TailBids(NullTail):
        def act(self, t, obs):
            seen.append(t)
            return I.Action(bids={('head', sub): 0.3}, budgets={('head', sub): 10.0},
                            balance_payments='manual')
    sim = simmod.Sim(world, Agent(world), 0, dict(fixed_T=T, tail_policy=TailBids))
    modes = []
    sub0 = sim.proc.submit
    sim.proc.submit = lambda a, t: (modes.append((t, a.balance_payments)), sub0(a, t))[1]
    sim.run(until=T + 6)
    for term in extra:
        assert sim.our_bids[term] == 0.0 and sim.our_budgets[term] == 0.0, term
    assert sim.our_bids[('head', sub)] == 0.3 and sim.our_budgets[('head', sub)] == 10.0
    assert sim.fast_promise is False and all(not bool(sim.mk[c].shops.fast_promise[0]) for c in CATS)
    for c in CATS:
        ab = sim.mk[c].ads
        for term in extra:
            i = sim.term_ix[c].get(term)
            if i is not None:
                assert ab.bid[i, 0] == 0.0 and ab.budget[i, 0] == 0.0, (c, term)
    last = {}
    for t, m in modes:                                 # at T0 of T the agent's last action comes first, then the tail's
        last[t] = m
    assert modes.count((T, 'manual')) == 1 and all(m == 'auto' for t, m in last.items() if t >= T)
    assert len([t for t in last if t >= T]) >= 6
    assert seen and min(seen) == T - 1
    # without the takeover (no tail yet) the agent's bids, budgets and fast promise would have stayed in force
    sim1 = simmod.Sim(world, Agent(world), 0, dict(fixed_T=T + 20, tail_policy=TailBids))
    sim1.run(until=T + 6)
    assert sim1.our_bids[('brand', 'us')] == 3.0 and sim1.our_budgets[('head', 'T9')] == 300.0 and sim1.fast_promise
    # with a frozen policy that names no term at all, every bid of ours is 0 in the tail
    sim2 = simmod.Sim(world, Agent(world), 0, dict(fixed_T=T, tail_policy=NullTail))
    sim2.run(until=T + 3)
    assert all(v == 0.0 for v in sim2.our_bids.values()) and all(v == 0.0 for v in sim2.our_budgets.values())


def test_index_series_public_only(stubs, world):
    """audit F2: SimView.index_series serves only public indices (interface: fax, lcl, fbx, cpi, r_f, prime + the
    freight_rates fields); latent series (cpc_index, pi_late, ocean_shock, X, fob_index) raise KeyError."""
    sim = simmod.Sim(world, DNPolicy(), 0, dict(horizon=10))
    sim.run(until=5)
    v = sim.view
    v.day = 4
    for name in ('fax', 'lcl', 'fbx', 'cpi', 'r_f', 'prime', 'L_door'):
        assert v.index_series(name, -3, 5).shape == (8,), name
    for name in ('cpc_index', 'pi_late', 'ocean_shock', 'X', 'fob_index'):
        with pytest.raises(KeyError):
            v.index_series(name, -3, 5)


def test_shopify_suspension_closes_store(stubs, world):
    """audit F8: a Shopify bill more than 7 days overdue suspends Shopify's service, i.e. the store (s10)."""
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(horizon=40))
    sim.run(until=20)
    assert sim._store_open(19)
    sim.payables.suspended = lambda cr, t: cr == 'shopify'
    assert not sim._store_open(19)
    sim.payables.suspended = lambda cr, t: cr == 'ads'
    assert sim._store_open(19)


def test_bankrupt_valuation_keeps_prepaid_wholesale(stubs, world):
    """audit F9: s10 / D87 zero only the deposits of unshipped factory orders in L_b; a prepaid wholesale order is a
    full prepayment and keeps its pipeline value; the A pipeline is asked with unshipped_zero=True."""
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(horizon=20))
    sim.run(until=3)                                           # B order placed at T0 of day 2, delivered day 5
    assert sim.ws.pipeline(2)
    assert sim.liquidation_equity(2, bankrupt=True) == pytest.approx(sim.liquidation_equity(2))
    calls = []
    c, j = 'accessories', shop_items(world)[1][0]

    def pipe(t, unshipped_zero=False):
        calls.append(unshipped_zero)
        return [(0.0 if unshipped_zero else 700.0, 10.0, 100, 'A', c, j)]
    sim.proc.pipeline = pipe
    Lb, L = sim.liquidation_equity(2, bankrupt=True), sim.liquidation_equity(2)
    assert calls == [True, False] and L - Lb == pytest.approx(SPEC['h_liq'] * 700.0 * min(
        1.0, float(sim.cD_at(c, 2)[j]) / 10.0))


def test_credit_menu_bank_line_apr(stubs, world):
    """audit M1: the public credit menu gives the bank line its APR (prime + 4.5 %), as it does for the card."""
    sim = simmod.Sim(world, DNPolicy(), 0, dict(horizon=3))
    bl = sim.public['credit_menu']['bank_line']
    assert bl['apr'] == pytest.approx(SPEC['prime_yr'] + SPEC['line_spread']) and bl['apr'] == pytest.approx(0.115)
    assert sim.public['credit_menu']['card']['apr'] == SPEC['card_apr']


def _shop_with_late_3pl(w, start, c='accessories', n=3, q=60):
    """a policy that signs the cheapest-minimum 3PL with a late start day and buys wholesale stock at once."""
    it = w.cats[c].items
    js = [j for j in range(it.n) if it.owner[j] == -1 and it.offered[j] and it.two_channel[j]][:n]
    tids = [str(it.tid[j]) for j in js]

    class P:
        name = 'late3pl'

        def act(self, t, obs):
            a = I.Action()
            if t == 0:
                a.threepl = I.ThreePLChoice(provider=0, start_day=start)
            if t == 1:
                lines = {x: int(q * max(1, int(it.case_pack[j]))) for x, j in zip(tids, js)}
                a.wholesale_orders = [I.WholesaleOrder(c=c, source='cat', lines=lines)]
                a.prices = {x: round(float(it.p_ref[j]), 2) for x, j in zip(tids, js)}
                a.shipfees = {x: round(float(it.ship_ref[j]), 2) for x, j in zip(tids, js)}
            if t == 25:
                a.list_items = list(tids)
            return a
    return P(), tids, js


def test_real_held_lots_in_equity_and_gate():
    """audit F6 / S10 (real producers): wholesale stock delivered before the 3PL goes live sits in ThreePL.held but is
    ours (inv_onhand): the liquidation equity values it at h_liq x min(cost, W) and the D93 gate lets it be listed."""
    w = tiny_world(seed=1)
    pol, tids, js = _shop_with_late_3pl(w, start=60)
    sim = _real_or_skip(lambda: simmod.Sim(w, pol, 0, dict(horizon=90)))
    sim.run(until=27)
    assert not sim.ful.live and sim.ful.held, ([e for e in sim.events_today], sim.ws.view(26))
    assert not sim.inventory.lots('accessories')
    t = 26
    lots = sim._valuation_lots()
    assert sum(q for q, *_ in lots) == sum(x.qty for x in sim.ful.held) > 0
    L1 = sim.liquidation_equity(t)
    keep = sim.ful.valuation_lots
    sim.ful.valuation_lots = lambda c=None: []
    L0 = sim.liquidation_equity(t)
    sim.ful.valuation_lots = keep
    Wt = sim.W_at('accessories', t)
    want = SPEC['h_liq'] * sum(q * min(u, float(Wt[j])) for q, u, ch, c, j in lots)
    assert L1 - L0 == pytest.approx(want, rel=1e-9) and want > 0
    listed = sim.mk['accessories'].items.listed
    assert all(bool(listed[j]) for j in js)                    # D93: held stock counts (listed on day 26)


def test_real_tail_3pl_not_live_never_opens():
    """audit F7 (real producers): s10 "T 时没有上线的 3PL，尾段也不开" -- a 3PL signed before T whose go-live falls after
    T stays closed in the tail."""
    w = tiny_world(seed=1)
    T = 30
    pol, tids, js = _shop_with_late_3pl(w, start=T - 2)
    sim = _real_or_skip(lambda: simmod.Sim(w, pol, 0, dict(fixed_T=T)))
    planned = None
    sim.run(until=T)
    planned = sim.ful.live_day()
    assert planned is not None and planned > T and not sim.ful.live
    sim.run(until=planned + 10)
    assert sim.tail and not sim.ful.live and sim.ful.live_day() is None and sim.ful.frozen
    assert not sim._store_open(planned + 9) and sim.ful.stats['top_up'] == 0.0
    fee = SPEC['subs']['state_fee'] + SPEC['subs']['agent']          # R84 helper: no 3PL minimum for a frozen 3PL
    want = sum(fee * float(sim.paths.compound_rf(m, sim.E)) for m in C.first_of_months(T, sim.E + 1))
    assert sim.fixed_fees_fv(T) == pytest.approx(want)


def test_contrib_margin_matches_rival_terms(stubs, world):
    """audit F4: our category margin (s8 entry input) = trailing-28-day (revenue - refunds - cogs - payment fees -
    fulfilment - unsellable-return write-off) / revenue, from the real Ledger's natural-sign category lines; procurement
    write-offs on inventory_loss (fraud, escrow refunds) stay out."""
    sim = simmod.Sim(world, DNPolicy(), 0, dict(horizon=80))
    real = _RealLedger.open(0.0)                      # the real Ledger (natural-sign category P&L)
    sim.ledger = real
    rl = {}
    sim.ful.return_loss = rl
    c = 'toys'
    exp_num, exp_rev = np.zeros(80), np.zeros(80)
    for t in range(80):
        if t % 3 == 0:
            real.post('deferred_rev', 'revenue', 100.0, cat=c)
            real.post('cogs', 'inv_onhand', 40.0, cat=c)
            real.post('fulfilment', 'ap', 9.0, cat=c, creditor='threepl')
            real.post('payment_fees', 'deferred_rev', 3.2, cat=c)
            exp_num[t] += 100 - 40 - 9 - 3.2
            exp_rev[t] += 100
        if t % 5 == 0 and t > 0:                       # refund; one unit back to stock, one written off
            real.post('sales_returns', 'processor', 30.0, cat=c)
            real.post('inv_onhand', 'cogs', 12.0, cat=c)
            real.post('inventory_loss', 'cogs', 12.0, cat=c)
            rl[c] = rl.get(c, 0.0) + 12.0
            exp_num[t] += -30 + 12 + 12 - 12
        if t == 40:                                    # fraud write-off of a PO: not unit contribution
            real.post('inventory_loss', 'prepaid_supplier', 5000.0, cat=c)
        got = sim._contrib_update(c, t)
        a = max(0, t - 27)
        want = exp_num[a:t + 1].sum() / exp_rev[a:t + 1].sum() if exp_rev[a:t + 1].sum() > 0 else 0.0
        assert got == pytest.approx(want, abs=1e-12), t
        assert sim.crec[c]['contrib'][t] == got
    assert 0.0 < got < 0.5


def test_cash_out_is_gross_outflow_of_the_day(stubs, world):
    """audit F5: rec['cash_out'][t] is the ledger's gross non-principal bank outflow of day t (inflows such as payouts
    and deposit interest do not net it down); the tail prepay rule's cash_out_60d sums it."""
    marks = {}

    def hook(sim, t):
        marks[t] = float(sim.ledger.cash_out_total)
        return {}
    sim = simmod.Sim(world, ShopPolicy(world), 0, dict(horizon=60, burn_cash=[(30, 1000.0)],
                                                       hooks=[(d, 'h', hook) for d in range(60)]))
    sim.run()
    co = sim.rec['cash_out']
    assert co[0] == pytest.approx(marks[0])
    for t in range(1, 60):
        assert co[t] == pytest.approx(marks[t] - marks[t - 1], abs=1e-9)
    assert co[30] >= 1000.0
    pay = sim.rec['payout']
    t = int(np.flatnonzero(pay > 0)[0])
    bank = sim.rec['bank']
    assert co[t] > max(0.0, bank[t - 1] + pay[t] - bank[t]) - 1e-9   # the old net formula undercounts
    assert sim._trail('cash_out', 59, 60) == pytest.approx(co.sum())


def test_reported_impressions_are_ads_shown(stubs, world):
    """audit DA-6 (checker rev 3): our ads report counts the impressions SHOWN (dayads.extra['impressions_shown'],
    brand terms included), not the D63 G weight impressions_w (head terms only, position-weighted)."""
    sim = simmod.Sim(world, DNPolicy(), 0, dict(horizon=3))
    c = 'toys'
    m = sim.mk[c]
    terms = [tuple(x) for x in m.ads.terms]
    nterm, S = len(terms), m.shops.S
    head = [i for i, x in enumerate(terms) if x[0] == 'head'][0]
    brand = terms.index(('brand', 'us'))
    m.ads.bid[head, 0] = 0.5
    m.ads.bid[brand, 0] = 0.3
    shown = np.zeros((nterm, S))
    shown[head, 0], shown[brand, 0] = 40.0, 7.0
    gw = np.zeros((nterm, S))
    gw[head, 0] = 3.0                                       # G weight differs; brand row of impressions_w stays 0
    da = SimpleNamespace(spend=np.zeros((nterm, S)), clicks=np.zeros((nterm, S)), throttle=np.ones((nterm, S)),
                         impressions_w=gw, extra=dict(impressions_shown=shown))
    sim._post_ads(c, 0, da, None)
    assert sim.term_rec[terms[head]]['impressions'][0] == pytest.approx(40.0)
    assert sim.term_rec[terms[brand]]['impressions'][0] == pytest.approx(7.0)


def test_lots_log_carries_the_po_behind_each_lot():
    """R81 (finalize_eplus F2): a PO lot record carries order_day, supplier, quote_id and mode (bookkeeping only)."""
    from sim05.fakes import tiny_world as _tw
    from sim05 import run as _RN
    from sim05.policies import make_policy as _mk
    w = _tw()
    res = _RN.run_policy(w, _mk('baseline', w), run_seed=0, horizon=60, compute_do_nothing=False)
    po = [r for r in res.data['lots'] if r['source'].startswith('po:')]
    assert po
    for r in po:
        assert isinstance(r['order_day'], int) and r['order_day'] < r['day']
        assert isinstance(r['supplier'], int) and isinstance(r['quote_id'], int) and isinstance(r['mode'], str)



def test_r19_accumulators_match_our_rates_and_acceptance(monkeypatch):
    """R19 (finalize_eplus F4): market.extra['r19_acc'] (Sim markets only) -- rate_int / days = the mean _our_rates rate
    of a customer over its days 1..364 after birth (our_occasions' call only), days = the number of those days it was
    an alive repeat candidate; acc_sum / acc_n in [0, 1]; the warm state never gets the key."""
    from sim05 import demand as _D
    from sim05.fakes import tiny_world as _tw
    from sim05.policies import make_policy as _mk
    from sim05.sim import Sim as _Sim
    w = _tw(M=20000.0)                                          # enough shoppers for repeat occasions in 200 days
    rec = {}
    real = _D._our_rates

    def wrap(*a, **k):
        ia, rate = real(*a, **k)
        if len(a) == 3 and not k:                               # demand.our_occasions (prepare_state passes season)
            cw, market, t = a
            b = market.ours.born_day[ia]
            m = (int(t) > b) & (int(t) - b <= 364)
            for i, r in zip(ia[m].tolist(), rate[m].tolist()):
                rec.setdefault((cw.c, int(i)), []).append(float(r))
        return ia, rate
    monkeypatch.setattr(_D, '_our_rates', wrap)
    sim = _Sim(w, _mk('baseline', w), 0, dict(horizon=200, compute_do_nothing=False))
    sim.run()
    n_checked = n_acc = 0
    for c in sim.mk:
        acc = sim.mk[c].extra['r19_acc']
        assert set(acc) == {'rate_int', 'days', 'acc_sum', 'acc_n'}
        assert 'r19_acc' not in (w.warm[c].extra or {})
        n = sim.mk[c].ours.n
        assert all(len(acc[k]) >= n for k in acc)
        for i in range(n):
            xs = rec.get((c, i), [])
            assert acc['days'][i] == len(xs)
            if xs:
                assert abs(acc['rate_int'][i] / acc['days'][i] - float(np.mean(xs))) < 1e-12
                n_checked += 1
        m = acc['acc_n'][:n] > 0
        r = acc['acc_sum'][:n][m] / acc['acc_n'][:n][m]
        assert np.all((r >= 0.0) & (r <= 1.0))
        n_acc += int(acc['acc_n'][:n].sum())
    assert n_checked > 0 and n_acc > 0
