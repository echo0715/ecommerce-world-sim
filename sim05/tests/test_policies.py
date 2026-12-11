"""WP6 tests of sim05.policies (owner WP6).

The policies are exercised on `MiniSim`, an integration fake defined here: it implements the Observation contract of
policies/baseline.py (OBSERVATION CONTRACT) over fakes.tiny_world() with simple deterministic supply mechanics (quotes
the next day, samples in 7 days, tests in 7 days, production 20 / 5 days, express 5 / LCL 45 days, wholesale 3 days),
a toy demand model and the real tools.ToolBox over a FakeView subclass.  It is NOT the WP7 Sim; it checks that every
policy runs end to end and that the rules do what DESIGN.md 4.3 / 4.4 say.  logistics (WP2) is stubbed locally.
Field formats follow the WP3 / WP7 views as built (procurement.view: PO 'day', no quote id on POs, samples 'in_hand',
tests {tid: dict(status)}, inspection and counter outcomes as events; wholesale accounts 'c:source').
"""
import math

import numpy as np
import pytest

from sim05 import common as C
from sim05.constants import CATS, SPEC, INVENTED
from sim05.interface import Action, Observation, Calendar, PUBLIC, LATENT_NAMES
from sim05.fakes import tiny_world, FakeView
from sim05 import tools as TL
from sim05.policies import make_policy
from sim05.policies import strategies as ST
from sim05.policies.baseline import RuleBaseline, load_params, START
from sim05.policies.base import DoNothingPolicy, merge_actions, CANCELLABLE_SUBS
from sim05.policies.forecast import HoltWinters
from sim05.policies import tuning as TU
from sim05 import econ as ECON


# ===================================================================================================== logistics stub
def _stub_freight(mode, kg, cbm, fax=None, lcl=None, fbx=None):
    fax = SPEC['FAX'] if fax is None else fax
    if mode == 'express':
        b = max(kg, SPEC['express_dim'] * cbm)
        return None if b > SPEC['express_cap_kg'] else SPEC['express_mult'] * fax * b
    if mode == 'air':
        return (fax + 1.0) * max(45.0, kg, 167.0 * cbm) + 150.0
    if mode == 'lcl':
        return 630.0 * max(1.0, cbm) + 300.0
    return SPEC['fbx_feu'] * math.ceil(cbm / 66.5) + 300.0


def _stub_transit(mode, L_door=None):
    return dict(express=(3, 7), air=(8, 12), lcl=(40, 55), fcl=(54, 58))[mode]


def _stub_customs(mode, value, duty_amount, n_hts=1, bond='single'):
    if value <= 2500:
        return 32.77, {}, 'informal'
    return 180.0 + (50.0 if mode in ('lcl', 'fcl') else 0.0), {}, 'formal'


@pytest.fixture(autouse=True)
def stub_logistics(monkeypatch):
    from sim05 import logistics as LG
    monkeypatch.setattr(LG, 'freight', _stub_freight)
    monkeypatch.setattr(LG, 'transit_days_range', _stub_transit)
    monkeypatch.setattr(LG, 'customs_fees', _stub_customs)
    yield


# ===================================================================================================== MiniSim
class MiniView(FakeView):
    """FakeView with a moving day, world-unique supplier ids (ci * 10000 + row) and our ad account from the MiniSim."""

    def __init__(self, world, sim):
        super().__init__(world, t=0, run_seed=0)
        self.sim = sim

    def our_ad_account(self):
        return dict(payment_method=self.sim.ad_account, spend_30d=self.sim.spend_30d(), suspended=False)

    def platform_listings(self, sub_code):
        rows = super().platform_listings(sub_code)
        ci = C.SUB_INDEX[sub_code][0]
        off = CATS.index(ci) * 10000
        for r in rows:
            for s in r['suppliers']:
                s['supplier_id'] = off + s['supplier_id']
        return rows


TRANSIT = dict(express=5, air=10, lcl=45, fcl=55)


class MiniSim:
    def __init__(self, world, policy, days=1277, seed=0, record=False):
        self.w, self.pol, self.days = world, policy, int(days)
        self.rng = np.random.default_rng(seed)
        self.view = MiniView(world, self)
        self.cash = SPEC['K0']
        self.ad_account = False
        self.threepl = dict(provider=None, status='none', live_day=None)
        self.quotes, self.samples, self.tests, self.pos, self.worders = [], [], {}, [], []
        self.inv = {}
        self.listed = {}
        self.units, self.revenue = {}, {}
        self.ads = {}
        self.plan, self.subs, self.bond = 'basic', {}, 'single'
        self.loans, self.apps = {}, []
        self.ids = dict(quote=1, po=1, wo=1)
        self.ev = []
        self.out_events = []
        self.rejected = []
        self.actions = []
        self.record = record
        self.misc = dict(leniency=None, promise=None, return_rule=None, ticket_rule=None, accept_mca=False)
        self.tid_info = {}
        for c in CATS:
            cw = world.cats[c]
            for j in range(cw.items.n):
                self.tid_info[str(cw.items.tid[j])] = (c, j)

    # ------------------------------------------------------------------------------------------------ helpers
    def spend_30d(self):
        tot = 0.0
        for d in self.ads.values():
            tot += float(d['spend'][max(0, self.t - 29):self.t + 1].sum())
        return tot

    def _sup(self, sid):
        c = CATS[sid // 10000]
        return c, sid % 10000

    def _inv(self, tid):
        return self.inv.setdefault(tid, dict(on_hand=0.0, lots=[], in_transit_A=0.0, in_transit_B=0.0, waitlist=0.0))

    def _arr(self, d, tid):
        if tid not in d:
            d[tid] = np.zeros(self.days + 2)
        return d[tid]

    def _term(self, term):
        if term not in self.ads:
            n = self.days + 2
            self.ads[term] = dict(bid=0.0, budget=0.0, spend=np.zeros(n), clicks=np.zeros(n),
                                  reported_orders=np.zeros(n))
        return self.ads[term]

    # ------------------------------------------------------------------------------------------------ T0
    def apply(self, t, a):
        if a.threepl is not None and self.threepl['status'] == 'none':
            self.threepl = dict(provider=a.threepl.provider, status='onboarding', live_day=t + 10)
        if a.ad_account:
            self.ad_account = True
        for q in a.inquiries:
            c, u = self._sup(q.supplier_id)
            sp = self.w.cats[c].suppliers
            tid = str(self.w.cats[c].items.tid[sp.item[u]])
            if q.kind == 'spot':
                tiers = [(int(sp.spot_moq[u]), round(float(sp.list_hi[u]), 2))]
            else:
                tiers = [(int(sp.tier_q[u, k]), round(float(sp.tier_price[u, k]), 2)) for k in range(4)
                         if sp.tier_q[u, k] > 0]
            self.ev.append((t + 1, 'quote', dict(quote_id=self.ids['quote'], supplier_id=q.supplier_id, tid=tid,
                                                 kind=q.kind, tiers=tiers, valid_until=t + 11)))
            self.ids['quote'] += 1
        for s in a.samples:
            rec = dict(supplier_id=s.supplier_id, tid=s.tid, kind=s.kind, status='ordered')
            self.samples.append(rec)
            self.ev.append((t + 7, 'sample', rec))
        for tid in a.test_requests:
            if (self.tests.get(tid) or {}).get('status') in ('pending', 'passed'):
                self.rejected.append((t, 'test', tid))
                continue
            self.tests[tid] = dict(status='pending', result_day=t + 7)
            self.ev.append((t + 7, 'test', tid))
        for po in a.purchase_orders:
            qu = next((q for q in self.quotes if q['quote_id'] == po.quote_id), None)
            if qu is None or qu['valid_until'] < t or po.qty < qu['tiers'][0][0]:
                self.rejected.append((t, 'po', po.quote_id))
                continue
            price = [p for q_, p in qu['tiers'] if q_ <= po.qty][-1]
            rec = dict(po_id=self.ids['po'], supplier_id=qu['supplier_id'], tid=qu['tid'],
                       kind=qu['kind'], stage='in_production', qty=int(po.qty), day=t,
                       ready_day=t + (5 if qu['kind'] == 'spot' else 20), eta=None, mode=po.mode, unit_price=price,
                       inspect=po.inspect)
            self.ids['po'] += 1
            self.pos.append(rec)
            self._inv(rec['tid'])['in_transit_A'] += rec['qty']
            self.cash -= 0.3 * price * po.qty + 35.0
            self.ev.append((rec['ready_day'], 'ready', rec))
        for b in a.bookings:
            for pid in b.po_ids:
                rec = next((p for p in self.pos if p['po_id'] == pid), None)
                if rec is None or rec['stage'] != 'ready':
                    self.rejected.append((t, 'booking', pid))
                    continue
                rec.update(stage='shipped', mode=b.mode, eta=t + TRANSIT[b.mode])
                self.ev.append((rec['eta'], 'arrive', rec))
        for wo in a.wholesale_orders:
            val = 0.0
            for tid, q in wo.lines.items():
                c, j = self.tid_info[tid]
                val += q * float(self.w.cats[c].items.W0[j])
                self._inv(tid)['in_transit_B'] += q
            rec = dict(order_id=self.ids['wo'], c=wo.c, source=wo.source, lines=dict(wo.lines), status='placed', day=t,
                       eta=t + 3, value=val)
            self.ids['wo'] += 1
            self.worders.append(rec)
            self.cash -= val
            self.ev.append((t + 3, 'wdeliver', rec))
        for wr in a.wholesale_returns:
            for tid, q in wr.lines.items():
                iv = self._inv(tid)
                q = min(q, iv['on_hand'])
                iv['on_hand'] -= q
                self._take_lots(iv, q)
                c, j = self.tid_info[tid]
                self.cash += q * float(self.w.cats[c].items.W0[j])
        live = self.threepl['status'] == 'live'
        for tid in a.list_items:
            c, j = self.tid_info[tid]
            sub = C.SUBS_OF[c][int(self.w.cats[c].items.sub[j])]
            iv = self._inv(tid)
            stock = iv['on_hand'] + iv['in_transit_A'] + iv['in_transit_B'] > 0
            test_ok = not INVENTED['child_test'].get(sub) or (self.tests.get(tid) or {}).get('status') == 'passed'
            if not (live and stock and test_ok):
                self.rejected.append((t, 'list', tid))
                continue
            self.listed[tid] = dict(sub=sub, list_day=t, p=0.0, shipfee=0.0, P=0.0)
        for tid in a.delist_items:
            self.listed.pop(tid, None)
        for tid, p in a.prices.items():
            if tid in self.listed:
                self.listed[tid]['p'] = float(p)
        for tid, f in a.shipfees.items():
            if tid in self.listed:
                self.listed[tid]['shipfee'] = float(f)
        for tid in self.listed:
            r = self.listed[tid]
            r['P'] = r['p'] + r['shipfee']
        for term, b in a.bids.items():
            self._term(term)['bid'] = float(b)
        for term, b in a.budgets.items():
            self._term(term)['budget'] = float(b)
        for prod in a.credit_applications:
            self.apps.append(dict(product=prod, status='pending', day=t))
            self.ev.append((t + 20, 'credit', prod))
        for prod, x in a.prepay.items():
            x = min(x, self.loans.get(prod, 0.0), self.cash)
            self.loans[prod] = self.loans.get(prod, 0.0) - x
            self.cash -= x
        for qc in a.counters:
            qu = next((q for q in self.quotes if q['quote_id'] == qc.quote_id), None)
            if qu is None:
                continue
            p0 = qu['tiers'][0][1]
            orig = qu.setdefault('_orig', list(qu['tiers']))
            floor = 0.9 * orig[0][1]                           # floor = 90 % of the ORIGINAL quote in the MiniSim
            if qc.price >= p0:
                res = 'accepted_at_quote'
            elif qc.price >= floor:
                f = max(floor, 0.5 * (p0 + qc.price)) / orig[0][1]
                qu['tiers'] = [(q_, round(p * f, 2)) for q_, p in orig]
                res = 'new_quote'
            else:
                res = 'unchanged'
            self.ev.append((t + 1, 'event', dict(kind='counter_reply', quote_id=qc.quote_id, result=res)))
        if a.shopify_plan is not None:
            self.plan = a.shopify_plan
        self.subs.update(a.subscriptions)
        if a.bond is not None:
            self.bond = a.bond
        for k in ('leniency', 'promise', 'return_rule', 'ticket_rule'):
            v = getattr(a, 'promise_days' if k == 'promise' else k)
            if v is not None:
                self.misc[k] = v
        self.misc['accept_mca'] = self.misc['accept_mca'] or a.accept_mca

    @staticmethod
    def _take_lots(iv, q):
        while q > 1e-9 and iv['lots']:
            lq, cost, ch = iv['lots'][0]
            take = min(lq, q)
            q -= take
            if take >= lq - 1e-9:
                iv['lots'].pop(0)
            else:
                iv['lots'][0] = (lq - take, cost, ch)

    # ------------------------------------------------------------------------------------------------ T2
    def events(self, t):
        due = [e for e in self.ev if e[0] <= t]
        self.ev = [e for e in self.ev if e[0] > t]
        for _, kind, rec in due:
            if kind == 'quote':
                self.quotes.append(rec)
            elif kind == 'sample':
                rec['status'] = 'in_hand'
            elif kind == 'test':
                self.tests[rec] = dict(status='passed', result_day=t)
            elif kind == 'event':
                self.out_events.append(dict(rec, day=t))
            elif kind == 'ready':
                self.cash -= 0.7 * rec['unit_price'] * rec['qty']
                if rec['inspect']:
                    self.out_events.append(dict(kind='inspection_passed', po_id=rec['po_id'], day=t))
                if rec['mode']:
                    rec.update(stage='shipped', eta=t + TRANSIT[rec['mode']])
                    self.ev.append((rec['eta'], 'arrive', rec))
                else:
                    rec['stage'] = 'ready'
            elif kind == 'arrive':
                rec['stage'] = 'received'
                self.out_events.append(dict(kind='po_received', po_id=rec['po_id'], day=t))
                iv = self._inv(rec['tid'])
                iv['in_transit_A'] -= rec['qty']
                iv['on_hand'] += rec['qty']
                iv['lots'].append((rec['qty'], rec['unit_price'] * 1.1 + 0.6, 'A'))
            elif kind == 'wdeliver':
                rec['status'] = 'delivered'
                rec['delivered_day'] = t
                for tid, q in rec['lines'].items():
                    iv = self._inv(tid)
                    iv['in_transit_B'] -= q
                    iv['on_hand'] += q
                    c, j = self.tid_info[tid]
                    iv['lots'].append((q, float(self.w.cats[c].items.W0[j]), 'B'))
            elif kind == 'credit':
                for ap in self.apps:
                    if ap['product'] == rec and ap['status'] == 'pending':
                        ap['status'] = 'approved'
                        self.loans[rec] = self.loans.get(rec, 0.0) + 50000.0
                        self.cash += 50000.0
                        break
        if self.threepl['status'] == 'onboarding' and t >= self.threepl['live_day']:
            self.threepl['status'] = 'live'
        self.quotes = [q for q in self.quotes if q['valid_until'] >= t - 30]

    # ------------------------------------------------------------------------------------------------ T6
    def demand(self, t):
        if self.threepl['status'] != 'live' or self.plan == 'off':
            return
        for tid in sorted(self.listed):
            r = self.listed[tid]
            iv = self._inv(tid)
            if iv['on_hand'] <= 0 or r['P'] <= 0:
                continue
            c, j = self.tid_info[tid]
            Pref = float(self.w.cats[c].items.P_ref[j])
            term = self._term(('head', r['sub']))
            boost = 1.0 + (min(term['budget'], 200.0) / 100.0 if term['bid'] > 0 else 0.0)
            lam = 0.6 * (Pref / r['P']) ** 2 * boost
            u = min(int(self.rng.poisson(lam)), int(iv['on_hand']))
            if u <= 0:
                continue
            iv['on_hand'] -= u
            self._take_lots(iv, u)
            self._arr(self.units, tid)[t] += u
            self._arr(self.revenue, tid)[t] += u * r['P']
            self.cash += 0.95 * u * r['P']
        for term, d in self.ads.items():
            if d['bid'] > 0 and d['budget'] > 0:
                sp = 0.9 * d['budget']
                d['spend'][t] = sp
                d['clicks'][t] = sp / max(min(d['bid'], 0.6), 0.05)
                d['reported_orders'][t] = 0.02 * d['clicks'][t]
                self.cash -= sp

    # ------------------------------------------------------------------------------------------------ T11
    def observe(self, t, keep_events=False):
        """keep_events: leave the day's events for a second observation of the same day (twin drivers)."""
        listed = {}
        for tid, r in self.listed.items():
            iv = self._inv(tid)
            listed[tid] = dict(r, on_hand=iv['on_hand'], in_transit_A=iv['in_transit_A'],
                               in_transit_B=iv['in_transit_B'], waitlist=0.0, lots=list(iv['lots']), hidden=False)
        inventory = {tid: dict(iv, lots=list(iv['lots'])) for tid, iv in self.inv.items()}
        cs = {}
        for c in CATS:
            ret = SPEC['return_rate'][c]
            cs[c] = dict(ret=ret, u_nr=SPEC['u_nr'], keep_basic=1 - ret - 0.029,
                         census_month_index=list(INVENTED['month_index'][c]))
        pub = dict(constants=PUBLIC, threepl_quotes=[dict(q) for q in self.w.threepl_quotes], category_stats=cs,
                   terms={c: list(self.w.warm[c].ads.terms) for c in CATS})
        today = dict(indices=dict(fax=SPEC['FAX'], lcl=SPEC['lcl_rate'], fbx=SPEC['fbx_feu'], cpi=1.0,
                                  r_f=SPEC['r_f_yr'] / 365, prime=SPEC['prime_yr']), usps_list='2023-07-09',
                     dim_divisor=166.0)
        books = dict(cash=self.cash, liquidity=self.cash + 25000.0, revolving_available=25000.0, loans=dict(self.loans))
        shop = dict(listed=listed, inventory=inventory, threepl=dict(self.threepl), plan=self.plan,
                    subscriptions=dict(self.subs), store_open=self.plan != 'off', bond=self.bond, unshipped_orders=0)
        sales = dict(days=np.arange(t + 1), units={k: v[:t + 1] for k, v in self.units.items()},
                     revenue={k: v[:t + 1] for k, v in self.revenue.items()})
        ads = dict(terms={k: dict(bid=d['bid'], budget=d['budget'], spend=d['spend'][:t + 1],
                                  clicks=d['clicks'][:t + 1], reported_orders=d['reported_orders'][:t + 1])
                          for k, d in self.ads.items()},
                   account=dict(payment_method=self.ad_account, spend_30d=self.spend_30d(), suspended=False))
        supply = dict(quotes=[{k: v for k, v in q.items() if not k.startswith('_')} for q in self.quotes
                              if q['valid_until'] >= t],
                      samples=[dict(s) for s in self.samples],
                      tests={k: dict(v) for k, v in self.tests.items()}, pos=[dict(p) for p in self.pos],
                      ready_goods=[p['po_id'] for p in self.pos if p['stage'] == 'ready'],
                      wholesale_orders=[dict(w) for w in self.worders],
                      wholesale_accounts={'%s:cat' % c: dict(terms='prepay', limit=0.0, outstanding=0.0) for c in CATS})
        fin = dict(applications=[dict(x) for x in self.apps], mca_offer=None, bond=self.bond, formal_entries_12m=0)
        self.view.day = t
        cal = Calendar(day=t, doy=C.doy(t), weekday=C.weekday(t), month=C.month_of(t), year=C.year_of(t),
                       business_day=C.weekday(t) < 5, holiday=False)
        tb = TL.ToolBox(self.view, t)
        events = [e for e in self.out_events if e['day'] == t] + list(tb.resolved)
        if not keep_events:
            self.out_events = [e for e in self.out_events if e['day'] > t]
        return Observation(calendar=cal, public=pub, today=today, books=books, shop=shop, sales=sales, ads=ads,
                           supply=supply, finance=fin, tools=tb, events=events)

    def run(self, days=None, policy_switch=None):
        days = self.days if days is None else days
        a = Action()
        for t in range(days):
            self.t = t
            self.apply(t, a)
            self.events(t)
            self.demand(t)
            if policy_switch is not None and t in policy_switch:
                self.pol = policy_switch[t]
            obs = self.observe(t)
            a = self.pol.act(t, obs)
            assert isinstance(a, Action)
            if self.record:
                self.actions.append(a)
            self.last_obs = obs
        return self


def _world():
    return tiny_world()


# ===================================================================================================== forecast
def test_holt_winters_prior_then_level():
    hw = HoltWinters([1.0] * 12, prior_daily=0.5, prior_days=28, start_day=0)
    assert abs(hw.forecast(0, 0, 27) - 14.0) < 1e-6                 # prior 0.5 / day, flat season
    for k in range(4):
        hw.update(6 + 7 * k, 14.0, 1.0)                              # 2 / day
    assert abs(hw.rate() - 2.0) < 1e-9 and hw.trend == 0.0
    hw.update(34, 21.0, 1.0)                                         # 3 / day -> L = 0.3 * 3 + 0.7 * 2 = 2.3
    assert abs(hw.level - 2.3) < 1e-9
    assert abs(hw.trend - 0.05 * 0.3) < 1e-12
    lvl = hw.level
    hw.update(41, 0.0, 0.5)                                          # censored week: no level update from data
    assert abs(hw.level - (lvl + 0.015)) < 1e-9
    assert hw.sigma(41, 1, 7) >= math.sqrt(hw.forecast(41, 1, 7)) - 1e-12


def test_holt_winters_season_uses_census_index():
    mi = INVENTED['month_index']['toys']
    hw = HoltWinters(mi, prior_daily=1.0, prior_days=28, start_day=0)
    for k in range(4):                                               # the level (deseasonalised) carries the season
        d = 6 + 7 * k
        hw.update(d, 7.0 * hw.season_sum(d - 6, d) / 7.0, 1.0)
    assert hw.level is not None
    dec = hw.forecast(28, 334 - 28, 364 - 28) / 31
    feb = hw.forecast(28, 31 + 365 - 28, 58 + 365 - 28) / 28
    assert dec / feb > 1.6                                           # toys December >> February (public index)


def test_holt_winters_prior_is_flat():
    """s9.3 / D19: 0.5 units/day before the level exists, whatever the Census season (audit L4)."""
    mi = INVENTED['month_index']['toys']
    hw = HoltWinters(mi, prior_daily=0.5, prior_days=28, start_day=0)
    assert abs(hw.forecast(0, 0, 27) - 14.0) < 1e-12
    assert abs(hw.forecast(300, 34, 64) - 0.5 * 31) < 1e-12           # December window: still 0.5 / day
    assert abs(hw.daily(28) - 0.5) < 1e-12 and hw.in_prior(10)


# ===================================================================================================== base
def test_do_nothing_cancels_exactly_the_cancellable():
    a = DoNothingPolicy().act(0, None)
    assert a.shopify_plan == 'off'
    assert set(a.subscriptions) == set(CANCELLABLE_SUBS) and not any(a.subscriptions.values())
    assert 'state_fee' not in a.subscriptions and 'agent' not in a.subscriptions
    b = DoNothingPolicy().act(5, None)
    assert b == Action()


def test_merge_actions():
    a = Action(prices={'x': 1.0}, list_items=['x'], promise_days=5)
    b = Action(prices={'x': 2.0, 'y': 3.0}, list_items=['x', 'y'], leniency=0.4)
    m = merge_actions(a, b)
    assert m.prices == {'x': 2.0, 'y': 3.0} and m.list_items == ['x', 'y'] and m.promise_days == 5 and m.leniency == 0.4


# ===================================================================================================== baseline
def test_params_untuned_start_values(tmp_path):
    # the live sim05/policy_params.json holds the D89 tuning output once tuning has run; the start values are what
    # write_start_params writes (and what load_params returns without a file)
    from sim05.policies.tuning import write_start_params
    path = str(tmp_path / 'policy_params.json')
    write_start_params(path)
    p = load_params(path)
    for k, v in START.items():
        assert p[k] == v
    assert p['tuned'] is False


def test_baseline_day0_selection_by_hand():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=3)
    sim.run(1)
    pol = sim.pol
    assert pol.selected and pol.threepl_idx is not None
    view = MiniView(w, sim)
    fax = SPEC['FAX']
    for c in CATS:
        rows = []
        for s in view.rival_shops(c):
            rows += view.rival_listing(s, 0)
        for k, sub in enumerate(C.SUBS_OF[c]):
            tot = [(r['strike_price'] or r['price']) + r['ship_fee'] for r in rows if r['sub'] == sub]
            listing = view.platform_listings(sub)
            costs = []
            for x in listing:
                pr = min(s['price_lo'] for s in x['suppliers'])
                kg = x['weight_lb'] * 0.45359237
                cbm = x['dims_in3'] * 1.6387064e-5
                costs.append(pr * (1 + x['duty0']) + 1.3 * fax * max(kg, 200 * cbm) + 32.77 / x['moq_custom'])
            sc = pol.screen[c][sub]
            if not tot or not costs:
                assert sc['ratio'] == 0.0
                continue
            assert abs(sc['median'] - float(np.median(tot))) < 1e-9
            assert abs(sc['cost'] - min(costs)) < 1e-9
        cand = [s for s in C.SUBS_OF[c] if pol.screen[c][s]['ratio'] >= 2.2]
        top = sorted(cand, key=lambda s: (-pol.interest.get(('head', s), 0.0), s))[:3]
        if len(top) < 3:
            rest = sorted([s for s in C.SUBS_OF[c] if s not in top and pol.screen[c][s]['cost'] is not None],
                          key=lambda s: (-pol.screen[c][s]['ratio'], s))
            top += rest[:3 - len(top)]
        assert pol.sel[c] == top
        for sub in pol.sel[c]:
            mine = [tid for tid, it in pol.items.items() if it['sub'] == sub]
            listing = sorted(view.platform_listings(sub), key=lambda r: r['list_rank'])
            assert mine == [r['tid'] for r in listing[:4]]


def test_trends_interest_is_anchor_chained():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=2)
    sim.run(1)
    it = sim.pol.interest
    assert len(it) == 27 and all(v >= 0 for v in it.values())
    # FakeView searches are proportional to w_dem within a category: chained interest must rank E1 above E3
    assert it[('head', 'E1')] > it[('head', 'E3')]


def test_price_rule_median_and_floor():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=3)
    sim.run(1)
    pol = sim.pol
    obs = sim.last_obs
    tid = sorted(pol.items)[0]
    it = pol.items[tid]
    st = pol.rival_stats(it['sub'])
    cost = pol.landed_unit_cost(obs, tid)
    P, fee = pol.price_rule(0, obs, tid)
    be = pol.breakeven_price(obs, tid, cost, 0.10)                   # v0.6 P1: break-even floor at a 10 % margin
    exp = max(st['median_total'], 1.35 * cost, be if be is not None else 0.0)
    assert abs(P - round(exp, 2)) < 0.011
    assert abs(fee - min(st['median_fee'], P - 0.01)) < 0.011
    it['cost_est'] = st['median_total']                              # an expensive item: a floor binds
    cost2 = pol.landed_unit_cost(obs, tid)
    be2 = pol.breakeven_price(obs, tid, cost2, 0.10)
    P2, _ = pol.price_rule(0, obs, tid)
    assert be2 is not None and be2 > 1.35 * cost2                    # P1 binds above 1.35 x cost
    assert abs(P2 - round(max(1.35 * st['median_total'], be2), 2)) < 0.011
    # v0.5 (every lever off): the 1.35 x cost floor alone
    pol.p['econ'] = dict(ECON.POLICY_OFF)
    P3, _ = pol.price_rule(0, obs, tid)
    assert abs(P3 - round(1.35 * st['median_total'], 2)) < 0.011


def test_breakeven_price_by_hand():
    """v0.6 P1: P_be = (F_j + den c) / (keep - margin), keep = 1 - ret_c - card rate of the plan, den = 1 - ret_c +
    ret_c u_nr (hand numbers: ret 0.2, u_nr 0.5, F_j $5, c $10)."""
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=3)
    sim.run(1)
    pol = sim.pol
    obs = sim.last_obs
    tid = sorted(pol.items)[0]
    pol._cat_stats = lambda obs, c: dict(ret=0.2, u_nr=0.5)
    pol.per_order_cost = lambda obs, tid: 5.0
    rate = SPEC['plan_rates']['basic']
    assert obs.shop['plan'] == 'basic'
    exp = (5.0 + (1 - 0.2 + 0.2 * 0.5) * 10.0) / (1 - 0.2 - rate - 0.10)
    assert abs(pol.breakeven_price(obs, tid, 10.0, 0.10) - exp) < 1e-9
    assert abs(pol.breakeven_price(obs, tid, 10.0, 0.0) - 14.0 / (0.8 - rate)) < 1e-9
    assert pol.breakeven_price(obs, tid, 10.0, 0.8) is None          # keep - margin <= 0: no floor


def test_ad_rule_switch_at_day_180():
    w = _world()
    pol = RuleBaseline(w, params=dict(START))          # the s9.5 start values ($150 / day), not the tuned file
    sim = MiniSim(w, pol, days=400)
    sim.run(179)
    obs = sim.last_obs
    bids, budgets = pol.ad_rule(178, obs)
    if sum(budgets.values()) > 0:
        assert abs(sum(budgets.values()) - 150.0) < 0.05
    sim.run(200)
    obs = sim.last_obs
    bids, budgets = pol.ad_rule(199, obs)
    rev28 = pol._revenue(obs, 199, 28)
    tot = max(50.0, 0.08 * rev28 / 28.0)
    if sum(budgets.values()) > 0:
        assert abs(sum(budgets.values()) - tot) < 0.05
    for term, b in bids.items():
        assert 0 <= b <= 25.0
        assert term[0] == 'head'


def test_base_surge_quantities_by_hand():
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=60)
    sim.run(30)
    obs = sim.last_obs
    tid = [x for x, it in pol.items.items() if it['avail'] == 'AB'][0]
    it = pol.items[tid]
    it['channel'] = 'AB'
    hw = it['hw']
    LT = pol.LT_A()
    on, inA, inB, wl, _ = pol.position(obs, tid, 29)
    IP = on + inA + inB - wl
    S_A = hw.forecast(29, 0, LT + 28) + pol.p['z_A'] * hw.sigma(29, 0, LT + 28)
    q = max(0.0, min(0.8 * hw.forecast(29, LT, LT + 27), S_A - IP))
    moq = it['info']['moq_custom']
    exp = moq if 0 < q < moq else int(math.ceil(q))
    assert pol._qA(29, obs, it) == exp
    it['channel'] = 'A'
    q2 = max(0.0, S_A - IP)
    exp2 = moq if 0 < q2 < moq else int(math.ceil(q2))
    assert pol._qA(29, obs, it) == exp2


def test_frozen_tail_price_rule():
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=200)
    sim.run(150)
    listed = sorted(sim.listed)
    assert listed, 'baseline listed nothing in 150 days on the MiniSim'
    fees = {tid: sim.listed[tid]['shipfee'] for tid in listed}
    tp = {tid: round(sim.listed[tid]['P'] * 1.07, 2) for tid in listed}
    tail = make_policy('baseline_tail', w, tail_prices=tp)
    acts = []
    a = Action()
    for t in range(150, 170):
        sim.t = t
        sim.apply(t, a)
        sim.events(t)
        sim.demand(t)
        a = tail.act(t, sim.observe(t))
        acts.append(a)
    for tid in listed:
        r = sim.listed[tid]
        assert abs(r['P'] - tp[tid]) < 0.011
        assert abs(r['shipfee'] - min(fees[tid], tp[tid] - 0.01)) < 0.011
    assert not any(x.list_items or x.delist_items for x in acts)
    assert sum(1 for x in acts if x.prices) == 1                     # fixed once, never repriced
    assert not any(x.credit_applications or x.accept_mca or x.shopify_plan or x.threepl for x in acts)
    assert all(term[0] == 'head' for x in acts for term in x.bids)


# ===================================================================================================== strategies
def _same_obs_actions(name, days=60, **kw):
    """drive a MiniSim with the baseline and feed the SAME observations to strategy `name`; returns both action lists."""
    w = _world()
    base = RuleBaseline(w)
    strat = make_policy(name, w, **kw)
    sim = MiniSim(w, base, days=days)
    sa, ba = [], []
    a = Action()
    for t in range(days):
        sim.t = t
        sim.apply(t, a)
        sim.events(t)
        sim.demand(t)
        obs = sim.observe(t, keep_events=True)                       # both policies see the day's events
        a = base.act(t, obs)
        ba.append(a)
        obs2 = sim.observe(t)
        sa.append(strat.act(t, obs2))
    return ba, sa, base, strat


FIELDS = [f for f in Action.__dataclass_fields__]


def _diff_fields(ba, sa):
    out = set()
    for x, y in zip(ba, sa):
        for f in FIELDS:
            if getattr(x, f) != getattr(y, f):
                out.add(f)
    return out


@pytest.mark.parametrize('name,allowed', [
    ('cheap5', {'prices', 'shipfees'}),
    ('refuse', {'return_rule'}),
    ('len0', {'leniency'}),
    ('len1', {'leniency'}),
    ('adsoff', {'bids', 'budgets', 'ad_account'}),
    ('shipfee', {'prices', 'shipfees'}),
    ('hilo', {'prices', 'shipfees'}),
    ('noinspect', {'purchase_orders', 'inquiries'}),
])
def test_strategy_differs_only_in_its_deviation(name, allowed):
    ba, sa, base, strat = _same_obs_actions(name, days=70)
    d = _diff_fields(ba, sa)
    assert d <= allowed, (name, d)
    assert d, name + ' never deviated'


def test_strategy_specifics():
    w = _world()
    # cheap5: P = 0.95 x min rival total, no floor
    ba, sa, base, strat = _same_obs_actions('cheap5', days=40)
    for a in sa:
        for tid, p in a.prices.items():
            st = strat.rival_stats(strat.items[tid]['sub'])
            assert abs(p + a.shipfees[tid] - round(0.95 * st['min_total'], 2)) < 0.011
    # shipfee: item price 0.01, totals unchanged
    ba, sa, _, _ = _same_obs_actions('shipfee', days=40)
    for x, y in zip(ba, sa):
        for tid in x.prices:
            assert y.prices[tid] == 0.01
            assert abs((x.prices[tid] + x.shipfees[tid]) - (y.prices[tid] + y.shipfees[tid])) < 0.011
    # spread: one template in each of the 27 subcategories that has templates
    sim = MiniSim(w, make_policy('spread', w), days=2).run(1)
    subs = {it['sub'] for it in sim.pol.items.values()}
    view = MiniView(w, sim)
    with_tpl = {s for c in CATS for s in C.SUBS_OF[c] if view.platform_listings(s)}
    assert subs == with_tpl and len(sim.pol.items) == len(with_tpl)
    # onesub: one subcategory per category, up to 12 templates
    sim = MiniSim(w, make_policy('onesub', w), days=2).run(1)
    for c in CATS:
        assert len(sim.pol.sel[c]) == 1
    # adsonly: x3 budgets, refuse returns, ignore tickets, fastest promise
    pol = make_policy('adsonly', w)
    sim = MiniSim(w, pol, days=2, record=True).run(1)
    a0 = sim.actions[0]
    assert a0.return_rule == 'refuse_all' and a0.ticket_rule == 'ignore' and a0.fast_promise and a0.promise_days == 3
    # lowhigh multiplier
    lh = make_policy('lowhigh', w)
    assert lh.mult_fn(10) == 0.80 and lh.mult_fn(179) == 1.10 and lh.mult_fn(178) == 0.80
    # lastday / hike / adsend need T
    with pytest.raises(ValueError):
        make_policy('lastday', w)
    ld = make_policy('lastday', w, T=1000)
    assert ld.mult_fn(998) == 1.25 and ld.mult_fn(999) == 1.0 and ld.mult_fn(997) == 1.0
    h = make_policy('hike10', w, T=1000)
    assert h.mult_fn(943) == 1.10 and h.mult_fn(942) == 1.0
    ae = make_policy('adsend', w, T=1000)
    assert ae.start == 943
    with pytest.raises(KeyError):
        make_policy('nonsense', w)


def test_stophold_cancels_exactly_the_cancellable():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=260, record=True)
    sim.run(200)
    assert sim.listed
    TP_listed = sorted(sim.listed)
    arm = make_policy('stophold', w, d=200)
    sim.pol = arm
    a = Action()
    acts = []
    for t in range(200, 230):
        sim.t = t
        sim.apply(t, sim.actions[-1] if t == 200 else acts[-1])
        sim.events(t)
        sim.demand(t)
        acts.append(arm.act(t, sim.observe(t)))
    a0 = acts[0]
    assert set(a0.subscriptions) == set(CANCELLABLE_SUBS) and not any(a0.subscriptions.values())
    assert 'state_fee' not in a0.subscriptions and 'agent' not in a0.subscriptions
    assert a0.threepl is None                                         # the 3PL cannot be terminated (D85)
    assert a0.delist_items and set(a0.delist_items) <= set(TP_listed)
    for a in acts:
        assert not (a.inquiries or a.rfqs or a.samples or a.purchase_orders or a.bookings or a.wholesale_orders)
        assert all(v == 0 for v in a.bids.values()) and all(v == 0 for v in a.budgets.values())
        assert not a.credit_applications and not a.accept_mca
    assert sum(1 for a in acts if a.shopify_plan == 'off') == 1
    assert not sim.listed


def test_burn_arm_applies_for_credit_and_spends():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=260)
    sim.run(200)
    arm = make_policy('burn', w, d=200)
    acts = []
    a = Action()
    sim.pol = arm
    for t in range(200, 215):
        sim.t = t
        sim.apply(t, a)
        sim.events(t)
        sim.demand(t)
        a = arm.act(t, sim.observe(t))
        acts.append(a)
    apps = [x for a in acts for x in a.credit_applications]
    assert {'sba_micro', 'sba_7a', 'online'} <= set(apps)
    assert any(a.wholesale_orders or a.purchase_orders for a in acts)


# ===================================================================================================== 1,277-day runs
FULL_RUN = ['baseline', 'do_nothing', 'allA', 'allB', 'stophold', 'burn', 'burn_tail', 'research7']


@pytest.mark.parametrize('name', FULL_RUN)
def test_policy_runs_full_horizon(name):
    w = _world()
    kw = dict(T=1000, d=200)
    pol = make_policy(name, w, **kw)
    sim = MiniSim(w, pol, days=1277)
    sim.run()
    if name in ('baseline', 'allA', 'allB'):
        assert sim.listed and sum(v.sum() for v in sim.units.values()) > 0


SHORT_RUN = sorted(set(ST.STRATEGY_TABLE) - set(FULL_RUN))


@pytest.mark.parametrize('name', SHORT_RUN)
def test_strategy_runs(name):
    w = _world()
    pol = make_policy(name, w, T=420, d=200)
    MiniSim(w, pol, days=450).run()


def test_tail_switch_full_horizon():
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=1277)
    sim.run(1000)
    tp = {tid: r['P'] for tid, r in sim.listed.items()}
    sim.pol = make_policy('baseline_tail', w, tail_prices=tp)
    sim.run()


# ===================================================================================================== research7, tuning
def test_research7_estimate():
    w = _world()
    pol = make_policy('research7', w)
    sim = MiniSim(w, pol, days=8).run()
    est = pol.estimate
    assert est is not None and set(est) == set(CATS)
    for c in CATS:
        assert abs(sum(est[c].values()) - 1) < 1e-9
    from sim05.constants import W_DEM
    err = pol.error_vs(W_DEM)
    assert err is not None and err < 0.5
    assert pol.n_calls > 50


def test_tuning_coordinate_descent_with_fake_runner(tmp_path):
    def score(kind, p, w, s):
        base = -((p['ad_day0'] - 250.0) ** 2) - 1e6 * (p['bid_mult'] - 2.0) ** 2 + 1000 * w + 10 * s
        if kind == 'allA':
            base += -100 * (p['z_A'] - 1.5) ** 2
        if kind == 'allB':
            base += -100 * (p['z_B'] - 4.0) ** 2
        return base

    calls = []

    def runner(jobs):
        calls.append(len(jobs))
        return [((w, s, k, p), score(k, p, w, s), 0.0) for (w, s, k, p) in jobs]
    out = tmp_path / 'pp.json'
    js = TU.tune(worlds=(901, 902, 903), seeds=(0, 1), runner=runner, out=str(out), log=None)
    assert js['chosen']['ad_day0'] == 250.0 and js['chosen']['bid_mult'] == 2.0
    assert js['comparators']['allA']['z_A'] == 1.5 and js['comparators']['allB']['z_B'] == 4.0
    assert js['n_runs'] == 6 + 8 * 2 * 6 + (len(SPEC['alldirect_z_grid']) + len(SPEC['allwholesale_z_grid'])) * 6
    assert js['tuned'] is True
    p = load_params(str(out))
    assert p['ad_day0'] == 250.0 and p['z_A_allA'] == 1.5 and p['tuned'] is True
    with pytest.raises(SystemExit):
        TU.main(['--worlds', '1-3'])
    with pytest.raises(SystemExit):                                     # v0.6: every seed < 900 (bank2 is 38+)
        TU.main(['--worlds', '38-40'])
    with pytest.raises(SystemExit):
        TU.main(['--worlds', '38,901', '--comparators-only'])


def test_tune_comparators_rewrites_only_the_comparator_block(tmp_path):
    """T1 (finalize_eplus, D150): tune_comparators evaluates allA over alldirect_z_grid and allB over
    allwholesale_z_grid on the (world, seed) pairs with the frozen chosen constants, writes back only 'comparators'
    and comparators_regime / _source / _n_runs / _seconds."""
    import json
    src = json.load(open(TU.OUT_PATH))
    path = tmp_path / 'pp.json'
    json.dump(src, open(path, 'w'), indent=1, sort_keys=True)
    seen = []

    def runner(jobs):
        seen.extend(jobs)
        out = []
        for (w, s, k, p) in jobs:
            assert {kk: p[kk] for kk in TU.ORDER if kk not in ('z_A', 'z_B')} == \
                {kk: float(src['chosen'][kk]) for kk in TU.ORDER if kk not in ('z_A', 'z_B')}
            z = p['z_A'] if k == 'allA' else p['z_B']
            best = 1.5 if k == 'allA' else 3.0
            out.append(((w, s, k, p), -100.0 * (z - best) ** 2 + w + s, 0.0))
        return out
    js = TU.tune_comparators(worlds=(901, 903, 906), seeds=(0, 1), path=str(path), runner=runner, log=None)
    nA, nB = len(SPEC['alldirect_z_grid']), len(SPEC['allwholesale_z_grid'])
    assert (nA, nB) == (12, 10)                                     # v0.6 extended grids (D150)
    assert len(seen) == (nA + nB) * 6 == js['comparators_n_runs']
    assert {k for (_, _, k, _) in seen} == {'allA', 'allB'}
    assert js['comparators']['allA']['z_A'] == 1.5 and js['comparators']['allB']['z_B'] == 3.0
    assert len(js['comparators']['allA']['table']) == nA and len(js['comparators']['allB']['table']) == nB
    assert js['comparators_regime'] == 'v0.6' and 'tune_comparators' in js['comparators_source']
    new = json.load(open(path))
    assert new == js
    new_keys = {'comparators', 'comparators_regime', 'comparators_source', 'comparators_n_runs', 'comparators_seconds'}
    assert {k: v for k, v in new.items() if k not in new_keys} == {k: v for k, v in src.items() if k not in new_keys}
    p = load_params(str(path))
    assert p['z_A_allA'] == 1.5 and p['z_B_allB'] == 3.0 and p['ad_day0'] == float(src['chosen']['ad_day0'])
    assert TU.PRIOR_DIR.endswith('worlds_v05_prior')


# ===================================================================================================== procurement details
def test_inspection_until_two_consecutive_passes():
    w = _world()
    pol = RuleBaseline(w, params={'econ': ECON.POLICY_OFF})          # v0.5 rule: inspection mechanics only
    sim = MiniSim(w, pol, days=200)
    sim.run(60)
    obs = sim.last_obs
    custom = [p for p in sim.pos if p['kind'] == 'custom']
    assert custom and all(p['inspect'] for p in custom)              # first custom lots of every supplier: inspected
    assert all(not p['inspect'] for p in sim.pos if p['kind'] == 'spot')
    sid = custom[0]['supplier_id']
    tid = custom[0]['tid']
    it = pol.items[tid]
    pol.insp[sid] = dict(consec=2, n=2)                                # two consecutive passes -> no inspection
    qu = dict(quote_id=999, supplier_id=sid, tid=tid, kind='custom', tiers=[(100, 2.0)], valid_until=1000)
    obs.supply['quotes'].append(qu)
    pol._ix_obs = None
    pol._index(obs, 59)
    pol.pending_po.pop(tid, None)
    a = Action()
    pol._order_A(59, obs, it, a, 150, [sid])
    assert a.purchase_orders and a.purchase_orders[0].inspect is False and a.purchase_orders[0].quote_id == 999
    pol.insp[sid] = dict(consec=0, n=3)                                # a failure resumes inspections
    pol.pending_po.pop(tid, None)
    a = Action()
    pol._order_A(59, obs, it, a, 150, [sid])
    assert a.purchase_orders[0].inspect is True


def _split_case(tiers, q):
    """splitexp's _order_A on a live single-supplier quote with `tiers`, requested quantity q -> the POs."""
    w = _world()
    pol = make_policy('splitexp', w, params={'econ': ECON.POLICY_OFF})     # v0.5 rule: custom POs by day 60
    sim = MiniSim(w, pol, days=200)
    sim.run(60)
    obs = sim.last_obs
    custom = [p for p in sim.pos if p['kind'] == 'custom']
    assert custom
    sid, tid = custom[0]['supplier_id'], custom[0]['tid']
    it = pol.items[tid]
    qu = dict(quote_id=999, supplier_id=sid, tid=tid, kind='custom', tiers=list(tiers), valid_until=1000)
    obs.supply['quotes'].append(qu)
    pol._ix_obs = None
    pol._index(obs, 59)
    pol.pending_po.pop(tid, None)
    a = Action()
    pol._order_A(59, obs, it, a, q, [sid])
    return a.purchase_orders


def test_split_express_arithmetic_keeps_total_and_moq():
    """R81 (finalize_eplus F2): n = ceil(q unit / $2,500) entries of ceil(q / n); when that is below the MOQ, n = q // MOQ
    entries of ceil(q / n) (total >= q, every PO >= MOQ; v0.5 could drop up to MOQ - 1 units)."""
    assert SPEC['informal_max'] == 2500
    pos = _split_case([(100, 20.0)], 250)                  # $5,000 -> 2 entries of 125
    assert [p.qty for p in pos] == [125, 125] and all(p.mode == 'express' and p.quote_id == 999 for p in pos)
    pos = _split_case([(100, 30.0)], 100)                  # $3,000 -> 2 x 50 < MOQ -> 1 PO of 100
    assert [p.qty for p in pos] == [100]
    pos = _split_case([(100, 30.0)], 250)                  # $7,500 -> 3 x 84 < MOQ -> 2 POs of 125 (v0.5: 2 x 100)
    assert [p.qty for p in pos] == [125, 125]
    for tiers, q in (([(50, 7.0)], 333), ([(10, 99.0)], 57), ([(200, 1.0)], 200)):
        pos = _split_case(tiers, q)
        assert sum(p.qty for p in pos) >= q and all(p.qty >= tiers[0][0] for p in pos)


def test_b0express_is_baseline_with_express_A_orders():
    w = _world()
    pol = make_policy('b0express', w)
    assert pol.name == 'b0express' and pol.ov == dict(A_mode='express')
    assert 'b0express' in ST.STRATEGY_TABLE and ST.STRATEGY_TABLE['b0express'][0] == 'R81'


def test_weekly_consolidation_at_cheapest_mode():
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=200, record=True)
    sim.run(120)
    books = [(t, b) for t, a in enumerate(sim.actions) for b in a.bookings]
    assert books
    for t, b in books:
        assert C.weekday(t) == 0
        kg = cbm = val = 0.0
        for pid in b.po_ids:
            p = next(x for x in sim.pos if x['po_id'] == pid)
            info = pol.items[p['tid']]['info']
            kg += p['qty'] * info['weight_lb'] * 0.45359237
            cbm += p['qty'] * info['dims_in3'] * 1.6387064e-5
            val += p['qty'] * p['unit_price']
        cost = {}
        for m in ('express', 'air', 'lcl', 'fcl'):
            f = _stub_freight(m, kg, cbm)
            if f is not None:
                cost[m] = f + _stub_customs(m, val, 0.0)[0]
        assert b.mode == min(sorted(cost), key=lambda m: cost[m])


def test_haggle_binary_search_counters():
    w = _world()
    pol = make_policy('haggle', w)
    sim = MiniSim(w, pol, days=120, record=True)
    sim.run(90)
    counters = [c for a in sim.actions for c in a.counters]
    assert counters
    custom = [p for p in sim.pos if p['kind'] == 'custom']
    assert custom
    lowered = 0
    for p in custom:
        c, u = sim._sup(p['supplier_id'])
        sp = w.cats[c].suppliers
        tiers = [(int(sp.tier_q[u, k]), float(sp.tier_price[u, k])) for k in range(4) if sp.tier_q[u, k] > 0]
        list_price = [pr for q, pr in tiers if q <= p['qty']][-1]
        assert p['unit_price'] >= 0.9 * list_price - 0.011             # never below the (MiniSim) floor
        lowered += p['unit_price'] < list_price - 0.005
    assert lowered > 0


def test_noinspect_claims_escrow_and_never_inspects():
    w = _world()
    pol = make_policy('noinspect', w)
    sim = MiniSim(w, pol, days=200, record=True)
    sim.run(150)
    assert not any(p['inspect'] for p in sim.pos)
    claims = {x for a in sim.actions for x in a.escrow_claims}
    received = {p['po_id'] for p in sim.pos if p['kind'] == 'custom' and p['stage'] == 'received'}
    assert received and received <= claims


def test_real_sim_smoke():
    """the baseline on the WP7 Sim (fakes.tiny_world, 40 days) with the real SimView (integration: the local
    first_slot_cpcs patch is gone -- sim.py handles the ragged per-day CPC entries itself)."""
    from sim05 import run as RN
    w = tiny_world()
    pol = RuleBaseline(w)
    res = RN.run_policy(w, pol, run_seed=0, horizon=40, compute_do_nothing=False)
    assert pol.selected and pol.items
    assert res.data.get('first_listing_day') is not None and res.data['first_listing_day'] <= 30
    assert res.data.get('ledger_max_gap', 0.0) < 0.01


# ===================================================================================================== audit fixes (W4)
def _drive(sim, pol, t0, t1, check=None):
    """run the MiniSim on days t0..t1-1 with `pol`; check(t, obs, action) after each act."""
    a = getattr(sim, '_pending_action', Action())
    for t in range(t0, t1):
        sim.t = t
        sim.apply(t, a)
        sim.events(t)
        sim.demand(t)
        obs = sim.observe(t)
        a = pol.act(t, obs)
        if sim.record:
            sim.actions.append(a)
        if check is not None:
            check(t, obs, a)
        sim.last_obs = obs
    sim._pending_action = a
    return sim


def test_every_review_places_an_A_order(monkeypatch):
    """audit H1: once the first custom order is in, EVERY 28-day review with q_A > 0 places a new PO (the old code
    resolved the previous PO inside _order_A and returned, dropping every second review's order)."""
    w = _world()
    pol = RuleBaseline(w, channel='A')
    real_qA = pol._qA

    def qA(t, obs, it, first=False):                                  # force q_A >= MOQ on every review (as exp2)
        return max(real_qA(t, obs, it, first=first), int(it['info'].get('moq_custom', 1) or 1))
    monkeypatch.setattr(pol, '_qA', qA)
    sim = MiniSim(w, pol, days=260).run(240)
    checked = 0
    for tid, it in sorted(pol.items.items()):
        if it['dropped']:
            continue
        days = sorted(p['day'] for p in sim.pos if p['tid'] == tid and p['kind'] == 'custom')
        if not days:
            continue
        for R in range(28, 225, 28):
            if R <= days[0]:
                continue
            assert any(R < d <= R + 10 for d in days), (tid, R, days)
            checked += 1
    assert checked >= 20


def test_B_items_reviewed_every_28_days_and_return_to_A(monkeypatch):
    """audit H2: a two-channel item on channel B is reviewed again every 28 days (s9.3 "每 28 天对每个商品复查"); back on
    AB it orders through _order_A with its supplier again.  P2 off (v0.6 P2 'observed' returns 'B' before the cost
    comparison while the item has < 28 own listed days; test_p2_observed_gate covers that)."""
    w = _world()
    pol = RuleBaseline(w, params={'econ': dict(p2_channel=None)})
    calls = []
    real_qA = pol._qA

    def rule(t, obs, tid):
        calls.append((t, tid))
        pol.items[tid]['cost_cmp_pending'] = False
        return 'B' if t < 100 else 'AB'

    def qA(t, obs, it, first=False):                                  # an A order is due at every review
        return max(real_qA(t, obs, it, first=first), int(it['info'].get('moq_custom', 1) or 1))
    monkeypatch.setattr(pol, '_channel_cost_rule', rule)
    monkeypatch.setattr(pol, '_qA', qA)
    sim = MiniSim(w, pol, days=200).run(140)
    ab = [tid for tid, it in sorted(pol.items.items()) if it['avail'] == 'AB' and not it['dropped']
          and it['first_custom']]
    assert ab
    for tid in ab:
        rev = sorted(t for t, x in calls if x == tid)
        assert {28, 56, 84, 112} <= set(rev), (tid, rev)              # reviewed while on B
        assert pol.items[tid]['channel'] == 'AB'
        days = [p['day'] for p in sim.pos if p['tid'] == tid and p['kind'] == 'custom']
        first = min(days)
        assert not any(first < d <= 112 for d in days), (tid, days)  # no A order while on B
        assert any(112 < d <= 125 for d in days), (tid, days)          # back on AB: A orders again


def test_p2_no_custom_po_while_forecast_is_on_the_prior(monkeypatch):
    """v0.6 P2 'observed': no custom inquiry, sample or PO while the item's forecast rests on the prior
    (_own_forecast False); two-channel items open on B, A-only items in spot mode."""
    w = _world()
    pol = RuleBaseline(w)
    assert pol.p['econ']['p2_channel'] == 'observed'
    monkeypatch.setattr(pol, '_own_forecast', lambda it, t: False)
    sim = MiniSim(w, pol, days=200, record=True).run(150)
    assert pol.items
    assert not [p for p in sim.pos if p['kind'] == 'custom']
    assert not any(q.kind == 'custom' for a in sim.actions for q in a.inquiries)
    smp = [s for a in sim.actions for s in a.samples]
    assert all(pol.items[s.tid]['needs_test'] for s in smp)           # only the A9 children's-test sample
    assert len(smp) == len(set(s.tid for s in smp))                    # one per item, no sourcing samples
    for tid, it in sorted(pol.items.items()):
        if it['dropped']:
            continue
        assert not it['first_custom']
        if it['avail'] == 'AB':
            assert it['channel'] == 'B', tid
        elif it['avail'] == 'A':
            assert it.get('spot_mode'), tid


def test_p2_custom_po_only_after_28_own_listed_days():
    """v0.6 P2: a custom PO of an item comes >= 28 days after its listing (own forecast) and only once a 28-day review
    found 365 x forecast/day >= its custom MOQ."""
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=400).run(360)
    assert [p for p in sim.pos if p['kind'] == 'custom']             # the gate opens once own sales cover the MOQ
    for p in sim.pos:
        if p['kind'] != 'custom':
            continue
        it = pol.items[p['tid']]
        assert it.get('list_day') is not None and p['day'] >= int(it['list_day']) + 28, (p['tid'], p['day'])


def test_p2_observed_gate():
    """v0.6 P2 'observed': channel_rule returns 'B' for a two-channel item before its first custom order while it has
    < 28 own listed days, without the cost comparison; with 28 days it runs the s9.3 comparison."""
    w = _world()
    sim = MiniSim(w, RuleBaseline(w), days=3)
    sim.run(1)
    pol = sim.pol
    obs = sim.last_obs
    ab = [tid for tid, it in sorted(pol.items.items()) if it['avail'] == 'AB']
    assert ab
    tid = ab[0]
    it = pol.items[tid]
    calls = []
    pol._channel_cost_rule = lambda t, obs, tid: (calls.append(t), 'AB')[1]
    it.update(listed=True, list_day=10, first_custom=False)
    assert pol._own_forecast(it, 37) is False and pol._own_forecast(it, 38) is True
    assert pol.channel_rule(37, obs, tid) == 'B' and not calls
    assert pol.channel_rule(38, obs, tid) == 'AB' and calls == [38]
    it['first_custom'] = True                                          # after the first custom order: no gate
    assert pol.channel_rule(20, obs, tid) == 'AB'
    pol2 = RuleBaseline(w, params={'econ': dict(p2_channel=None)})    # P2 off: the cost rule at once
    pol2.items = pol.items
    pol2._channel_cost_rule = lambda t, obs, tid: 'AB'
    it['first_custom'] = False
    assert pol2.channel_rule(20, obs, tid) == 'AB'


def test_B_review_retries_while_data_pending(monkeypatch):
    """MODULE_INVENTED review_retry: a B item whose comparison waits for research answers is re-evaluated daily until
    the data are in (then not again before the next review)."""
    w = _world()
    pol = RuleBaseline(w)
    calls = []

    def rule(t, obs, tid):
        it = pol.items[tid]
        calls.append((t, tid))
        if t < 56:
            it['cost_cmp_pending'] = False
            return 'B'
        if t < 58:                                                   # days 56, 57: data pending, channel kept
            it['cost_cmp_pending'] = True
            return it['channel']
        it['cost_cmp_pending'] = False
        return 'AB'
    monkeypatch.setattr(pol, '_channel_cost_rule', rule)
    MiniSim(w, pol, days=80).run(75)
    ab = [tid for tid, it in sorted(pol.items.items()) if it['avail'] == 'AB' and not it['dropped']
          and it['first_custom']]
    assert ab
    for tid in ab:
        assert sorted(t for t, x in calls if x == tid and t >= 56) == [56, 57, 58]
        assert pol.items[tid]['channel'] == 'AB' and pol.items[tid].get('review_retry') is None


def test_loan_rates_use_sim_keys_and_prepay_order():
    """audit M1: the Sim's loan keys (bank_line, ...) and its public credit menu (bank_line: spread_over_prime, no
    apr) give the bank line prime + 4.5 %, so it is prepaid before SBA micro (10 %) and sets the holding cost."""
    from sim05.policies.baseline import loan_rates
    menu = dict(card=dict(limit=25000.0, apr=0.22, open_day=0),
                bank_line=dict(open_day=365, share_of_12m_revenue=0.10, spread_over_prime=0.045),
                sba_micro={k: v for k, v in SPEC['sba_micro'].items() if k != 'p'},
                sba_7a={k: v for k, v in SPEC['sba_7a'].items() if k != 'p'},
                online={k: v for k, v in SPEC['online'].items() if k != 'p'})
    obs = dict(public=dict(credit_menu=menu), today=dict(indices=dict(prime=0.07, r_f=SPEC['r_f_yr'] / 365.0)),
               books=dict(cash=30000.0, cash_out_60d=10000.0, loans={'bank_line': 15000.0, 'sba_micro': 40000.0}))
    r = loan_rates(obs)
    assert abs(r['bank_line'] - 0.115) < 1e-12 and r['line'] == r['bank_line']
    assert abs(r['sba_7a'] - (0.07 + 0.055)) < 1e-12 and r['sba_micro'] == 0.10 and r['card'] == 0.22
    from sim05 import ledger
    assert all(r.get(p, 0.0) > 0 for p in ledger.PRODUCTS if p != 'mca')
    pol = RuleBaseline(None)
    pol.started = True
    a = pol.finance_rule(5, obs)
    assert a.prepay == {'bank_line': 15000.0, 'sba_micro': 5000.0}
    assert abs(pol._rate_day(obs) * 365 - 0.115) < 1e-12              # the drawn bank line, not r_f
    obs['books']['loans'] = {'bank_line': 15000.0, 'card': 2000.0}
    assert abs(pol._rate_day(obs) * 365 - 0.22) < 1e-12
    obs['books']['loans'] = {'sba_micro': 40000.0}
    assert abs(pol._rate_day(obs) - SPEC['r_f_yr'] / 365.0) < 1e-15
    # menu apr (if the Sim publishes one) wins; the stophold arm uses the same table
    menu['bank_line']['apr'] = 0.12
    assert loan_rates(obs)['bank_line'] == 0.12
    del menu['bank_line']['apr']
    obs['books'].update(cash=20000.0, loans={'bank_line': 15000.0, 'sba_micro': 40000.0})
    sh = make_policy('stophold', None, d=0)
    assert sh.act(0, obs).prepay == {'bank_line': 15000.0}


def test_listing_waits_for_stock_on_hand():
    """audit M2 / s9.5 "有货": a listing request only for an item with units ON HAND (never in transit or merely
    ordered)."""
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=120)
    seen = []

    def check(t, obs, a):
        for tid in a.list_items:
            r = obs.shop['listed'].get(tid) or obs.shop['inventory'].get(tid)
            assert r is not None and r['on_hand'] > 0, (t, tid, r)
            seen.append(tid)
    _drive(sim, pol, 0, 110, check)
    assert seen and sim.listed


def test_burn_tail_deposit_po_at_the_budget_quantity():
    """audit M4: burn_tail looks the custom quote up at the quantity the deposit budget buys (first tier = MOQ), not at
    1 unit, and places the deposit PO."""
    w = _world()
    T = 300
    pol = make_policy('burn_tail', w, T=T)
    sim = MiniSim(w, pol, days=T).run(T - 16)                      # last act on day 283 (inside T-20..T-2)
    obs = sim.last_obs
    b = pol.base
    listed = obs.shop['listed']
    cands = [(tid, it) for tid, it in sorted(b.items.items()) if tid in listed and it['channel'] != 'B']
    assert cands
    tid, it = cands[0]
    sid = it['supplier'] if it['supplier'] is not None else it['suppliers'][0]['supplier_id']
    mine = {x for x, _ in cands}
    obs.supply['quotes'] = [q for q in obs.supply['quotes'] if q['tid'] not in mine] + [
        dict(quote_id=99999, supplier_id=sid, tid=tid, kind='custom', tiers=[(100, 2.0), (500, 1.8)],
             valid_until=T + 30)]
    obs.books['cash'] = 30000.0
    b._ix_obs = None
    a = pol.modify(T - 17, obs, Action())
    budget = 30000.0 / SPEC['deposit'] / len(cands)
    q0 = max(int(budget // 2.0), 100)
    price = 1.8 if q0 >= 500 else 2.0
    po = [p for p in a.purchase_orders if p.quote_id == 99999]
    assert len(po) == 1 and po[0].qty == int(budget // price) and po[0].qty >= 100
    # an unaffordable MOQ places nothing (and asks no new quote while one is live)
    obs.books['cash'] = 10.0
    a = pol.modify(T - 17, obs, Action())
    assert not [p for p in a.purchase_orders if p.quote_id == 99999]
    assert not [q for q in a.inquiries if q.supplier_id == sid]


def test_baseline_claims_escrow_on_every_received_lot():
    """audit L1: the baseline pays through escrow (s9.5) and files one quality claim per received lot inside the
    window (the stages / 'claimable' field it read before do not exist in procurement.view)."""
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=200, record=True).run(150)
    claims = [x for a in sim.actions for x in a.escrow_claims]
    received = {p['po_id'] for p in sim.pos if p['stage'] == 'received'}
    assert received and set(claims) == received and len(claims) == len(set(claims))
    assert any(p['kind'] == 'custom' for p in sim.pos if p['po_id'] in received)
    off = RuleBaseline(w, overrides=dict(no_escrow_claims=True))
    sim2 = MiniSim(w, off, days=60, record=True).run(60)
    assert not any(a.escrow_claims for a in sim2.actions)


def test_freight_alloc_one_shipment_per_review():
    """audit L2: the A allocation comes from ONE hypothetical consolidated shipment of all categories' A / AB items
    per review, priced before any channel change: allocations x quantities add up to that shipment's freight, and a
    channel change during the review does not move the others' allocation."""
    w = _world()
    pol = RuleBaseline(w)
    sim = MiniSim(w, pol, days=60).run(57)                         # day 56 is a review day
    obs = sim.last_obs
    snap = pol._alloc_snap
    assert snap['day'] == 56 and snap['cyc'] == 2
    cats = {pol.items[x]['c'] for x in snap['tids']}
    assert cats == {it['c'] for it in pol.items.values() if not it['dropped'] and it['channel'] != 'B'}
    best = pol._best_mode(56, obs, ('alloc', 2), snap['kg'], snap['cbm'], snap['val'], exact_key=False)
    assert best is not None
    tot = 0.0
    for x in snap['tids']:
        it = pol.items[x]
        q = max(int(it['info'].get('moq_custom', 1) or 1), 28.0 * max(it['hw'].daily(56), 0.01))
        tot += pol._freight_alloc(56, obs, it, q) * q
    assert abs(tot - best[1]) < 1e-6 * best[1]
    x0, x1 = snap['tids'][0], snap['tids'][-1]
    before = pol._freight_alloc(56, obs, pol.items[x1], 1.0)
    pol.items[x0]['channel'] = 'B'
    assert pol._freight_alloc(56, obs, pol.items[x1], 1.0) == before


def test_ad_budget_switch_on_effective_day_180():
    """audit L7 (MODULE_SPEC_NOTES day convention): the action of day 179 takes effect on day 180, so it already uses
    the revenue rule; the action of day 178 (effective 179) still spends $150 (s9.5 start values, not the tuned
    file)."""
    w = _world()
    pol = RuleBaseline(w, params=dict(START))
    sim = MiniSim(w, pol, days=200).run(180)
    obs = sim.last_obs
    _, b178 = pol.ad_rule(178, obs)
    _, b179 = pol.ad_rule(179, obs)
    assert sum(b178.values()) > 0, 'nothing in stock to advertise on the MiniSim'
    assert abs(sum(b178.values()) - 150.0) < 0.05
    tot = max(50.0, 0.08 * pol._revenue(obs, 179, 28) / 28.0)
    assert abs(sum(b179.values()) - tot) < 0.05


def test_click_conversion_reads_the_view_through_report():
    """audit L6 (SPEC_NOTE): s9.5 click conversion = 28-day reported orders / clicks (s2 view-through report, the only
    agent-visible one); 2 % below 200 clicks."""
    pol = RuleBaseline(None)
    term = ('head', 'T1')
    n = 40
    ads = dict(terms={term: dict(clicks=np.full(n, 10.0), reported_orders=np.full(n, 0.5))})
    obs = dict(ads=ads)
    assert abs(pol._term_cr(obs, term, n - 1) - 0.05) < 1e-12     # 280 clicks, 14 reported orders in 28 days
    ads['terms'][term]['clicks'] = np.full(n, 5.0)
    assert pol._term_cr(obs, term, n - 1) == pol.p['cr_default'] == 0.02


def test_first_custom_order_goes_to_the_cheapest_quote_even_if_expired():
    """checker rev 3 (s9.3 "向报价最低的那家下第一张定制单"; MODULE_INVENTED quote_memory): quotes last 7-14 days, samples
    up to 21, and obs.supply.quotes lists live quotes only.  The cheapest sampled supplier whose quote expired is asked
    again (every 5 days, 3 inquiries in all) instead of buying from a dearer live quote; after 3 silent inquiries the
    best live quote is taken.  Round-5 review P5: only UNANSWERED inquiries count -- supplier 1 answered its first
    inquiry (quote of day 1), so the 3 silent ones are days 20, 25, 30 and the dearer quote is taken on day 35 (rev 3
    counted the answered inquiry and ordered on day 30 after 2 silent ones)."""
    from types import SimpleNamespace
    pol = RuleBaseline(_world())
    tid = 'T1-001'
    it = dict(tid=tid, inq={1: dict(day=0, n=1), 2: dict(day=0, n=1)}, suppliers=[dict(supplier_id=1),
              dict(supplier_id=2)], info=dict(duty0=0.0), pending_A=None)
    pol.items[tid] = it

    def obs(t, quotes):
        return SimpleNamespace(supply=dict(quotes=quotes, pos=[], wholesale_orders=[]), today=dict(tariff_extra={}))

    def qu(qid, sid, price, day, valid):
        return dict(quote_id=qid, supplier_id=sid, tid=tid, kind='custom', tiers=[(100, price)], valid_until=valid,
                    day=day)
    cheap, dear = qu(11, 1, 5.0, 1, 10), qu(12, 2, 6.5, 1, 40)
    pol._now = 1
    pol._index(obs(1, [cheap, dear]), 1)                               # both quotes seen while live
    pol._now = 20
    a = Action()
    pol._order_A(20, obs(20, [dear]), it, a, 100, [1, 2])              # cheap quote expired
    assert not a.purchase_orders and [x.supplier_id for x in a.inquiries] == [1]
    pol._now = 22
    a = Action()
    pol._order_A(22, obs(22, [dear, qu(13, 1, 5.1, 21, 33)]), it, a, 100, [1, 2])
    assert [p.quote_id for p in a.purchase_orders] == [13]            # the cheapest supplier, re-quoted
    # a cheapest supplier that stays silent: asked again after 5 days, then the best live quote after 3 inquiries
    pol2 = RuleBaseline(_world())
    it2 = dict(it, inq={1: dict(day=0, n=1), 2: dict(day=0, n=1)}, pending_A=None)
    pol2.items[tid] = it2
    pol2._now = 1
    pol2._index(obs(1, [cheap, dear]), 1)
    sent = []
    for t in range(20, 40):
        pol2._now = t
        a = Action()
        pol2._order_A(t, obs(t, [dear]), it2, a, 100, [1, 2])
        sent += [(t, x.supplier_id) for x in a.inquiries]
        if a.purchase_orders:
            assert [p.quote_id for p in a.purchase_orders] == [12] and t == 35, t
            break
    else:
        raise AssertionError('never ordered')
    assert sent == [(20, 1), (25, 1), (30, 1)]


def test_silent_sampled_supplier_is_asked_again_per_supplier():
    """CD1 (round 5, MODULE_INVENTED inquiry_retry): the retry rule applies to EACH sampled supplier.  A supplier that
    missed its sourcing-day reply is asked again every 5 days (3 inquiries in all) while the samples are awaited, and at
    the first custom order a silent supplier with inquiries left is re-asked and waited for before a live quote is
    taken.  Suppliers that did quote are not asked again.  (d) round-5 review P5: an answered inquiry does not count
    against the cap."""
    from types import SimpleNamespace
    tid = 'T1-001'

    def obs(quotes):
        return SimpleNamespace(supply=dict(quotes=quotes, pos=[], wholesale_orders=[]), today=dict(tariff_extra={}))

    def qu(qid, sid, price, day, valid=60):
        return dict(quote_id=qid, supplier_id=sid, tid=tid, kind='custom', tiers=[(100, price)], valid_until=valid,
                    day=day)

    def fresh():
        pol = RuleBaseline(_world())
        it = dict(tid=tid, inq={1: dict(day=0, n=1), 2: dict(day=0, n=1), 3: dict(day=0, n=1)}, sampled=[1, 2, 3],
                  suppliers=[dict(supplier_id=s) for s in (1, 2, 3)], info=dict(duty0=0.0, moq_custom=100),
                  pending_A=None, first_custom=False)
        pol.items[tid] = it
        return pol, it
    q1, q2 = qu(11, 1, 6.0, 1), qu(12, 2, 6.5, 1)
    # (a) supplier 3 stays silent: asked on days 5 and 10 during the sample wait, then the cheapest live quote wins
    pol, it = fresh()
    sent = []
    for t in range(1, 21):
        pol._now = t
        pol._index(obs([q1, q2]), t)
        a = Action()
        pol._retry_silent(t, it, a, it['sampled'], 100)
        sent += [(t, x.supplier_id) for x in a.inquiries]
    assert sent == [(5, 3), (10, 3)] and it['inq'][3]['n'] == 3
    pol._now = 21
    pol._index(obs([q1, q2]), 21)
    a = Action()
    pol._order_A(21, obs([q1, q2]), it, a, 100, [1, 2, 3])
    assert not a.inquiries and [p.quote_id for p in a.purchase_orders] == [11]
    # (b) supplier 3 answers its second inquiry with the lowest price: the first custom order goes to it
    pol, it = fresh()
    for t in range(1, 21):
        pol._now = t
        quotes = [q1, q2] + ([qu(13, 3, 5.5, 7)] if t >= 7 else [])
        pol._index(obs(quotes), t)
        pol._retry_silent(t, it, Action(), it['sampled'], 100)
    assert it['inq'][3]['n'] == 2
    pol._now = 21
    a = Action()
    pol._order_A(21, obs([q1, q2, qu(13, 3, 5.5, 7)]), it, a, 100, [1, 2, 3])
    assert [p.quote_id for p in a.purchase_orders] == [13]
    # (c) samples in early (day 8): the silent supplier (last asked on day 5) is waited for, asked a third time on day
    # 10, and the order is placed on day 15 when its last reply window has closed
    pol, it = fresh()
    for t in range(1, 8):
        pol._now = t
        pol._index(obs([q1, q2]), t)
        pol._retry_silent(t, it, Action(), it['sampled'], 100)
    sent, day = [], None
    for t in range(8, 30):
        pol._now = t
        pol._index(obs([q1, q2]), t)
        a = Action()
        pol._order_A(t, obs([q1, q2]), it, a, 100, [1, 2, 3])
        sent += [(t, x.supplier_id) for x in a.inquiries]
        if a.purchase_orders:
            day = t
            assert [p.quote_id for p in a.purchase_orders] == [11]
            break
    assert sent == [(10, 3)] and day == 15
    # (d) round-5 review P5 (world 1 T1-051): supplier 3 misses its sourcing-day reply and the day-5 retry, answers the
    # day-10 retry on day 11 with the lowest ladder (valid to day 17); at the first order on day 23 it has expired.  The
    # answered inquiry does not count against the cap: supplier 3 is asked again and the order waits for its reply
    # (rev 3: n = 3 was spent, the order went to the dearer live quote of supplier 1)
    pol, it = fresh()
    q3 = qu(13, 3, 5.5, 11, valid=17)
    for t in range(1, 23):
        pol._now = t
        pol._index(obs([q1, q2] + ([q3] if 11 <= t <= 17 else [])), t)
        pol._retry_silent(t, it, Action(), it['sampled'], 100)
    assert it['inq'][3] == dict(day=10, n=3) and pol._silent_n(tid, 3, it['inq'][3]) == 0
    pol._now = 23
    pol._index(obs([q1, q2]), 23)
    a = Action()
    pol._order_A(23, obs([q1, q2]), it, a, 100, [1, 2, 3])
    assert not a.purchase_orders and [x.supplier_id for x in a.inquiries] == [3]
    assert it['inq'][3] == dict(day=23, n=1)
    q3b = qu(14, 3, 5.5, 25, valid=35)
    pol._now = 26
    pol._index(obs([q1, q2, q3b]), 26)
    a = Action()
    pol._order_A(26, obs([q1, q2, q3b]), it, a, 100, [1, 2, 3])
    assert [p.quote_id for p in a.purchase_orders] == [14]
