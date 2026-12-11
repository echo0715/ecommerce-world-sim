"""WP3 tests of sim05.fulfilment (3PL, inventory, outbound).  Also holds the local stubs every WP3 test file uses:
ledger, FirmFinance with Payables, Paths, the WP1 calendar functions and the WP2 logistics pricing functions (they are
still NotImplementedError in other packages; the stubs follow the frozen signatures and the spec formulas)."""
import math

import numpy as np
import pytest

from sim05 import common as C
from sim05 import logistics
from sim05.constants import INVENTED, SPEC


# ============================================================================================ shared WP3 stubs
class StubLedger:
    """double entry with the WP1 sign convention (assets +, liabilities / equity / income -); ap_sub by creditor."""

    def __init__(self, K0=500000.0):
        self.bal, self.ap_sub, self.journal, self.pl_cat = {}, {}, [], {}
        self.post('bank', 'equity', K0, memo='K0')

    def post(self, dr, cr, amount, cat=None, memo=None, creditor=None, product=None):
        amount = float(amount)
        assert math.isfinite(amount) and amount >= -1e-9, (dr, cr, amount, memo)
        if amount == 0:
            return
        if 'ap' in (dr, cr):
            assert creditor, ('ap posting without creditor', dr, cr, memo)
            self.ap_sub[creditor] = self.ap_sub.get(creditor, 0.0) + (amount if dr == 'ap' else -amount)
        self.bal[dr] = self.bal.get(dr, 0.0) + amount
        self.bal[cr] = self.bal.get(cr, 0.0) - amount
        for acc, sgn in ((dr, 1), (cr, -1)):
            if cat is not None:
                self.pl_cat.setdefault(cat, {})
                self.pl_cat[cat][acc] = self.pl_cat[cat].get(acc, 0.0) + sgn * amount
        self.journal.append((dr, cr, amount, cat, memo, creditor))

    def b(self, acc):
        return self.bal.get(acc, 0.0)

    def check(self):
        return max(abs(sum(self.bal.values())), abs(self.b('ap') - sum(self.ap_sub.values())))


class StubPayables:
    def __init__(self, L):
        self.L, self.bills, self.pay = L, [], True

    def bill(self, creditor, amount, due_day, t, memo=None):
        self.bills.append(dict(creditor=creditor, amount=float(amount), due=int(due_day), day=int(t), memo=memo,
                               paid=False))

    def settle(self, t):
        if not self.pay:
            return
        for b in self.bills:
            if not b['paid'] and b['due'] <= t:
                self.L.post('ap', 'bank', b['amount'], creditor=b['creditor'], memo='bill paid')
                b['paid'] = True

    def suspended(self, creditor, t):
        return any(not b['paid'] and b['creditor'] == creditor and t - b['due'] > SPEC['suspend_overdue_days']
                   for b in self.bills)


class StubFin:
    def __init__(self, L):
        self.L, self.payables, self.refuse = L, StubPayables(L), False

    def pay_optional(self, amount, dr, t, creditor=None, memo=None, cat=None):
        if self.refuse or self.L.b('bank') + 1e-9 < amount:
            return False
        self.L.post(dr, 'bank', amount, cat=cat, memo=memo, creditor=creditor if dr == 'ap' else None)
        return True

    def pay_mandatory(self, amount, dr, t, creditor, memo=None, cat=None):
        self.L.post(dr, 'bank', amount, cat=cat, memo=memo, creditor=creditor if dr == 'ap' else None)


class StubPaths:
    def __init__(self, d0=-200, d1=1500, tariff_step=None, fob=1.0, pi_late=0.08, ocean=None):
        self.d0, self.d1, self.shocks = d0, d1, []
        self.tariff_step, self.fob, self.pi_late, self.ocean = tariff_step, fob, pi_late, ocean

    def at(self, t):
        return dict(fax=SPEC['FAX'], lcl=SPEC['lcl_rate'], fbx=SPEC['fbx_feu'], L_door=SPEC['L_door'],
                    pi_late=self.pi_late, fob_index=self.fob(t) if callable(self.fob) else self.fob,
                    ocean_shock=bool(self.ocean(t)) if self.ocean else False, cpi=1.0)

    def tariff(self, hts, duty0, t):
        add = 0.0
        if self.tariff_step and t >= self.tariff_step[0]:
            add = self.tariff_step[1]
        return float(duty0) + add

    def postage_table(self, t):
        return ('2023-07-09', SPEC['dim_divisor_2023'])


_MSTART = np.r_[0, np.cumsum(C.MONTH_DAYS)][:12]


def stub_month_start(t):
    return (int(t) // 365) * 365 + int(_MSTART[C.month_of(t)])


def stub_month_index(t):
    return (C.year_of(t) - 1) * 12 + C.month_of(t)


def stub_add_business_days(t, n):
    d, left = int(t), int(n)
    while left > 0:
        d += 1
        if C.weekday(d) < 5:
            left -= 1
    return d


def stub_freight(mode, kg, cbm, fax=None, lcl=None, fbx=None):
    fax = SPEC['FAX'] if fax is None else fax
    if mode == 'express':
        ch = max(kg, cbm * SPEC['express_dim'])
        return None if ch > SPEC['express_cap_kg'] else SPEC['express_mult'] * fax * ch
    if mode == 'air':
        return (fax + SPEC['air_add']) * max(SPEC['air_min_kg'], kg, cbm * SPEC['air_dim']) + SPEC['air_fixed']
    if mode == 'lcl':
        return (SPEC['lcl_rate'] if lcl is None else lcl) * max(1.0, cbm) + SPEC['lcl_origin'] + SPEC['lcl_dest']
    if mode == 'fcl':
        return (SPEC['fbx_feu'] if fbx is None else fbx) * math.ceil(cbm / INVENTED['fcl_feu_cbm']) + INVENTED['fcl_drayage']
    raise ValueError(mode)


def stub_transit(mode, L_door=None):
    return dict(express=SPEC['express_days'], air=SPEC['air_days'], lcl=SPEC['lcl_door_days'],
                fcl=((L_door or SPEC['L_door']) + 3, (L_door or SPEC['L_door']) + 7))[mode]


def stub_customs(mode, value, duty_amount, n_hts=1, bond='single'):
    ocean = mode in ('lcl', 'fcl')
    formal = value > SPEC['informal_max']
    b = {}
    if formal:
        lo_r, lo, hi = SPEC['mpf_formal']
        b['MPF'] = min(max(lo_r * value, lo), hi)
        b['broker'] = SPEC['broker_formal']['ocean' if ocean else mode]
    else:
        b['MPF'] = SPEC['mpf_informal']
        b['broker'] = SPEC['broker_informal']['ocean' if ocean else mode]
    if n_hts > 3:
        b['extra_hts'] = SPEC['extra_hts_fee'] * (n_hts - 3)
    if formal or ocean:
        b['handling'] = SPEC['handling_fee']
        if bond == 'single':
            b['bond'] = max(SPEC['bond_single'][0], SPEC['bond_single'][1] * (value + duty_amount
                                                                             + (SPEC['bond_ocean_add'] if ocean else 0)))
    if ocean:
        b['ISF'] = SPEC['isf_fee']
        b['HMF'] = SPEC['hmf_rate'] * value
    return sum(b.values()), b, 'formal' if formal else 'informal'


def stub_postage(weight_lb, vol_in3, region, list_key, divisor):
    zones = np.array(INVENTED['zone_by_region'])[np.asarray(region, int)]
    w = np.atleast_1d(np.asarray(weight_lb, float))
    v = np.atleast_1d(np.asarray(vol_in3, float))
    tab = C.RATE_TABLES[list_key]
    row = C.postage_row(C.billable_lb(w, v, divisor))
    return tab[row, np.atleast_1d(zones) - 1]


def install_stubs(mp):
    """monkeypatch the not-yet-implemented WP1 calendar and WP2 logistics functions (always, for determinism)."""
    mp.setattr(C, 'month_start', stub_month_start)
    mp.setattr(C, 'month_index', stub_month_index)
    mp.setattr(C, 'add_business_days', stub_add_business_days)
    mp.setattr(logistics, 'freight', stub_freight)
    mp.setattr(logistics, 'transit_days_range', stub_transit)
    mp.setattr(logistics, 'customs_fees', stub_customs)
    # logistics.form_entries is pure: the real s9.3 / D45 entry formation (audit S1) is used, not a stub (checker rev 3)
    mp.setattr(logistics, 'outbound_postage', stub_postage)


@pytest.fixture
def stubs(monkeypatch):
    install_stubs(monkeypatch)
    return monkeypatch


def make_firm(world=None, run_seed=0, K0=500000.0, paths=None):
    from sim05.fakes import tiny_world
    from sim05.fulfilment import ThreePL
    w = world or tiny_world()
    L = StubLedger(K0)
    fin = StubFin(L)
    p = paths or StubPaths()
    ful = ThreePL(w, run_seed, L, fin, p)
    return w, L, fin, p, ful


# ============================================================================================ fulfilment tests
from sim05.fulfilment import Inventory, Lot, ThreePL   # noqa: E402


def _lot(c, j, q, cost, day, ch='A', dr=0.03):
    return Lot(c=c, j=j, qty=q, unit_cost=cost, channel=ch, defect_rate=dr, arrive_day=day, lot_id=None)


def test_fifo_cost_and_put_back():
    from sim05.fakes import tiny_world
    w = tiny_world()
    inv = Inventory(w)
    inv.add(_lot('toys', 3, 5, 2.0, 0))
    inv.add(_lot('toys', 3, 10, 3.0, 4))
    assert inv.on_hand('toys')[3] == 15
    got = inv.take('toys', 3, 7)
    assert [(lot.unit_cost, k) for lot, k in got] == [(2.0, 5), (3.0, 2)]
    assert inv.on_hand('toys')[3] == 8 and abs(inv.mean_cost('toys', 3) - 3.0) < 1e-12
    inv.put_back('toys', 3, 1, 2.0, 9)
    got = inv.take('toys', 3, 9)
    assert [lot.unit_cost for lot, _ in got] == [3.0, 2.0] and inv.on_hand('toys')[3] == 0
    assert inv.lots('toys') == [] and np.isnan(inv.mean_cost('toys', 3))


def test_onboarding_7_to_14_days(stubs):
    seen = set()
    for rs in range(40):
        w, L, fin, p, ful = make_firm(run_seed=rs)
        ev = ful.choose(rs % 3, None, 5)
        assert ev[0]['kind'] == 'threepl_signed'
        d = ful.live_day() - 5
        assert 7 <= d <= 14
        seen.add(d)
        q = w.threepl_quotes[rs % 3]
        assert abs(L.b('setup_fees') - (q['setup'] + q['integration'])) < 1e-9
        assert ful.choose(0, None, 6)[0]['kind'] == 'rejected'        # v1: no change of provider
    assert len(seen) >= 5
    # deterministic in (world, run seed, provider)
    a = make_firm(run_seed=3)[4]
    b = make_firm(run_seed=3)[4]
    a.choose(1, 10, 2)
    b.choose(1, 10, 2)
    assert a.live_day() == b.live_day()


def test_prelive_double_storage_and_go_live(stubs):
    w, L, fin, p, ful = make_firm()
    ful.choose(0, 0, 0)
    live = ful.live_day()
    c, j = 'toys', 2
    lot = _lot(c, j, 200, 1.5, 1)
    L.post('inv_onhand', 'inv_transit', 300.0)          # caller's receipt entry (procurement / wholesale)
    L.post('inv_transit', 'bank', 300.0)
    ful.receive_lot(lot, 1)
    assert ful.inventory.on_hand(c)[j] == 0 and ful.held_on_hand(c)[j] == 200
    q = w.threepl_quotes[0]
    cuft = 200 * w.cats[c].items.vol_in3[j] / 1728.0
    daily = cuft * q['storage_pallet_mo'] / 60.0 / 30.0
    s0 = L.b('storage')
    ful.accrue_storage(2)
    assert abs((L.b('storage') - s0) - 2.0 * daily) < 1e-9                   # pre-live: 2x the rate
    for t in range(3, live + 1):
        ful.step(t)
    assert ful.live and ful.inventory.on_hand(c)[j] == 200 and ful.held_on_hand(c)[j] == 0
    fee = min(math.ceil(cuft / 1.5 - 1e-12) * q['inbound_carton'], math.ceil(cuft / 60.0 - 1e-12) * q['inbound_pallet'])
    assert abs(L.b('fulfilment') - fee) < 1e-9                              # inbound fee charged at go-live
    s1 = L.b('storage')
    ful.accrue_storage(live + 1)
    assert abs((L.b('storage') - s1) - daily) < 1e-9                       # live: 1x
    assert L.check() < 1e-6


def test_minimum_top_up_and_monthly_bill(stubs):
    w, L, fin, p, ful = make_firm()
    ful.choose(1, 10, 10)
    live = ful.live_day()
    for t in range(10, 63):
        ful.step(t)
        ful.accrue_storage(t)
        fin.payables.settle(t)
    q = w.threepl_quotes[1]
    feb1 = stub_month_start(40)
    mar1 = stub_month_start(70)
    assert feb1 == 31 and mar1 == 59
    bills = [b for b in fin.payables.bills if b['creditor'] == 'threepl']
    # bill of January on Feb 1: prorated minimum (live days / 31) with no activity
    jan = [b for b in bills if b['day'] == feb1][0]
    exp = q['monthly_min'] * (31 - live) / 31.0
    assert abs(jan['amount'] - exp) < 1e-6 and jan['due'] == feb1 and jan['paid']
    feb = [b for b in bills if b['day'] == mar1][0]
    assert abs(feb['amount'] - q['monthly_min']) < 1e-6                    # full month, no activity -> the minimum
    assert abs(L.ap_sub.get('threepl', 0.0)) < 1e-6 and L.check() < 1e-6
    # with activity above the minimum, no top-up
    w, L, fin, p, ful = make_firm()
    ful.choose(1, 0, 0)
    for t in range(0, 15):
        ful.step(t)
    lot = _lot('toys', 0, 5000, 1.0, 15)
    ful.receive_lot(lot, 15)
    orders = [dict(order_id=1000 + i, c='toys', j=0, cust=-1, region=i % 4, amount=20.0, shipfee=5.0, promise_days=6)
              for i in range(400)]
    L.post('processor', 'deferred_rev', 20.0 * 400)
    ful.ship_orders(16, orders, None)
    for t in range(16, 32):
        ful.accrue_storage(t)
    b = [x for x in ful.bills if x['day'] == 31][0]
    assert b['top_up'] == 0.0 and b['activity'] > q['monthly_min']


def test_ship_orders_transit_late_and_ledger(stubs):
    w, L, fin, p, ful = make_firm(paths=StubPaths(pi_late=0.3))
    ful.choose(0, 0, 0)
    for t in range(0, 15):
        ful.step(t)
    c, j = 'apparel', 1
    ful.receive_lot(_lot(c, j, 3000, 4.0, 15, dr=0.05), 15)
    n = 2000
    orders = [dict(order_id=int(C.order_uid('new', 10 ** 6 + i)), c=c, j=j, cust=-1, region=i % 4, amount=30.0,
                    shipfee=6.0, promise_days=6) for i in range(n)]
    L.post('processor', 'deferred_rev', 30.0 * n)
    out = ful.ship_orders(20, orders, None)
    assert len(out) == n
    reg = np.array([o['region'] for o in orders])
    days = np.array([o['deliver_day'] - 20 for o in out])
    tr = np.array(INVENTED['transit'])[np.array(INVENTED['zone_by_region'])[reg] - 1]
    base = 1 + tr[:, 0]
    assert np.all(days >= base)
    late = days > base + 1
    assert abs(late.mean() - 0.3) < 0.04                     # Bernoulli(pi_late) x Exp(2.5) (ceil >= 1 day)
    on = days[~late] - base[~late]
    p1 = (tr[~late, 1] < 1).astype(float) * (1 - tr[~late, 1])
    assert abs(on.mean() - p1.mean()) < 0.04                  # one extra transit day w.p. 1 - c1
    assert abs(L.b('revenue') + 30.0 * n) < 1e-6 and abs(L.b('deferred_rev')) < 1e-6
    assert abs(L.b('cogs') - 4.0 * n) < 1e-6
    q = w.threepl_quotes[0]
    post = sum(o['postage'] for o in out)
    assert abs(L.b('fulfilment') - (n * (q['pick_order'] + q['pick_item']) + post + ful.stats['inbound'])) < 1e-6
    assert all(o['lot_defect_rate'] == 0.05 for o in out) and L.check() < 1e-6
    # uid-keyed draws: an extra order does not change any other order's delivery
    w2, L2, fin2, p2, ful2 = make_firm(paths=StubPaths(pi_late=0.3))
    ful2.choose(0, 0, 0)
    for t in range(0, 15):
        ful2.step(t)
    ful2.receive_lot(_lot(c, j, 3000, 4.0, 15), 15)
    extra = [dict(order_id=int(C.order_uid('new', 5)), c=c, j=j, cust=-1, region=2, amount=30.0, shipfee=6.0,
                  promise_days=6)]
    out2 = ful2.ship_orders(20, extra + orders[::-1], None)
    m2 = {o['order_id']: o['deliver_day'] for o in out2}
    assert all(m2[o['order_id']] == o['deliver_day'] for o in out)


def test_suspension_backlog_and_returns(stubs):
    w, L, fin, p, ful = make_firm()
    ful.choose(0, 0, 0)
    for t in range(0, 15):
        ful.step(t)
    c, j = 'toys', 4
    ful.receive_lot(_lot(c, j, 10, 2.5, 15), 15)
    fin.payables.bill('threepl', 100.0, 5, 5)                     # an old unpaid bill -> suspended after 7 days
    L.post('fulfilment', 'ap', 100.0, creditor='threepl')
    od = [dict(order_id=77, c=c, j=j, cust=-1, region=0, amount=12.0, shipfee=4.0, promise_days=5, day=16)]
    L.post('processor', 'deferred_rev', 12.0)
    assert ful.ship_orders(16, od, None) == [] and len(ful.backlog) == 1
    assert ful.inventory.on_hand(c)[j] == 9                      # stock already taken
    fin.payables.settle(16)
    out = ful.ship_orders(17, [], None)
    assert len(out) == 1 and out[0]['purchase_day'] == 16 and out[0]['ship_day'] == 17
    # returns: resellable back to stock at unit cost, unsellable to inventory_loss
    ful.receive_return(c, j, True, 2.5, 30, order_id=77)
    assert ful.inventory.on_hand(c)[j] == 10 and abs(L.b('cogs') - 0.0) < 1e-9
    ful.receive_return(c, j, False, 2.5, 31)
    assert abs(L.b('inventory_loss') - 2.5) < 1e-9 and abs(L.b('cogs') + 2.5) < 1e-9
    assert abs(ful.stats['returns_fee'] - 2 * w.threepl_quotes[0]['returns_item']) < 1e-9
    assert L.check() < 1e-6
    v = ful.view(31)
    assert v['status'] == 'live' and v['stock'][str(w.cats[c].items.tid[j])] == 10


def test_b_defective_return_is_exchanged_not_lost(stubs):
    """audit S3: s9.2 "次品可退换，次品损失按 0 计" -- a defective unit of a wholesale (B) lot comes back as a replacement
    unit (lot cost, lot defect rate), with no inventory_loss; A defectives and non-defective unsellable units are still
    written off."""
    w, L, fin, p, ful = make_firm()
    ful.choose(0, 0, 0)
    for t in range(0, 15):
        ful.step(t)
    c, j = 'apparel', 2
    ful.receive_lot(_lot(c, j, 3, 6.0, 15, ch='B', dr=0.04), 15)
    ful.receive_lot(_lot(c, j + 1, 3, 2.0, 15, ch='A', dr=0.04), 15)
    L.post('inv_onhand', 'bank', 3 * 6.0 + 3 * 2.0)
    ods = [dict(order_id=500 + i, c=c, j=jj, cust=-1, region=0, amount=20.0, shipfee=0.0, promise_days=6)
           for i, jj in enumerate((j, j, j + 1))]
    L.post('processor', 'deferred_rev', 60.0)
    out = ful.ship_orders(16, ods, None)
    assert [o['channel'] for o in out] == ['B', 'B', 'A']
    oh0, loss0, cogs0 = ful.inventory.on_hand(c)[j], L.b('inventory_loss'), L.b('cogs')
    r = ful.receive_return(c, j, False, 6.0, 30, qty=1, order_id=500, channel='B', defective=True,
                           lot_defect_rate=0.04)
    assert r == 'exchanged' and ful.inventory.on_hand(c)[j] == oh0 + 1
    assert abs(L.b('inventory_loss') - loss0) < 1e-12 and abs(L.b('cogs') - (cogs0 - 6.0)) < 1e-9
    new = [x for x in ful.inventory.lots(c) if x.j == j and x.source == 'return'][-1]
    assert new.channel == 'B' and new.unit_cost == 6.0 and new.defect_rate == 0.04 and new.arrive_day == 30
    # defect rate looked up from the shipped order when not passed
    assert ful.receive_return(c, j, False, 6.0, 31, order_id=501, channel='B', defective=True) == 'exchanged'
    assert [x for x in ful.inventory.lots(c) if x.j == j][-1].defect_rate == 0.04
    # non-defective unsellable B unit (u_nr share) and a defective A unit: written off
    assert ful.receive_return(c, j, False, 6.0, 32, order_id=501, channel='B', defective=False) == 'lost'
    assert ful.receive_return(c, j + 1, False, 2.0, 32, order_id=502, channel='A', defective=True) == 'lost'
    assert abs(L.b('inventory_loss') - (loss0 + 6.0 + 2.0)) < 1e-9
    assert ful.stats['b_exchanged'] == 2 and L.check() < 1e-6


def test_valuation_lots_include_held_and_backlog(stubs):
    """audit F6 / S10: lots received before go-live (already in inv_onhand) and units picked into the backlog are part
    of the stock we own; valuation_lots / stock_units expose them (liquidation equity, D93 gate)."""
    w, L, fin, p, ful = make_firm()
    ful.choose(0, 5, 0)
    c, j = 'toys', 1
    ful.receive_lot(_lot(c, j, 40, 3.0, 2, ch='B'), 2)
    assert not ful.live and ful.inventory.on_hand(c)[j] == 0
    assert ful.stock_units(c)[j] == 40
    assert ful.valuation_lots(c) == [(40, 3.0, 'B', c, j)]
    for t in range(3, ful.live_day() + 1):
        ful.step(t)
    assert ful.live and ful.valuation_lots(c) == [(40, 3.0, 'B', c, j)] and ful.stock_units(c)[j] == 40
    # suspended 3PL: the picked units wait in the backlog, out of the lots, still ours
    t0 = ful.live_day() + 1
    fin.payables.bill('threepl', 50.0, t0 - 9, t0 - 9)
    L.post('fulfilment', 'ap', 50.0, creditor='threepl')
    od = [dict(order_id=9, c=c, j=j, cust=-1, region=0, amount=12.0, shipfee=0.0, promise_days=5, day=t0)]
    assert ful.ship_orders(t0, od, None) == [] and ful.inventory.on_hand(c)[j] == 39
    vl = ful.valuation_lots()
    assert sum(q for q, *_ in vl) == 40 and (1, 3.0, 'B', c, j) in vl


def test_freeze_onboarding_keeps_3pl_closed(stubs):
    """audit F7: s10 "T 时没有上线的 3PL，尾段也不开" -- freeze_onboarding cancels the pending go-live; held lots stay held
    (2x storage), no monthly minimum is billed; a live 3PL is not affected."""
    w, L, fin, p, ful = make_firm()
    ful.choose(1, 20, 18)
    live = ful.live_day()
    assert live >= 27
    ful.receive_lot(_lot('toys', 0, 30, 2.0, 21), 21)
    ev = ful.freeze_onboarding(22)
    assert ev and ev[0]['kind'] == 'threepl_onboarding_frozen' and ev[0]['planned_live_day'] == live
    for t in range(22, 70):
        ful.step(t)
        ful.accrue_storage(t)
    assert not ful.live and ful.live_day() is None and ful.held_on_hand('toys')[0] == 30
    assert ful.stats['top_up'] == 0.0 and ful.view(69)['status'] == 'frozen'
    assert L.b('storage') > 0 and L.check() < 1e-6
    w, L, fin, p, ful = make_firm()
    ful.choose(0, 0, 0)
    for t in range(0, 15):
        ful.step(t)
    assert ful.live and ful.freeze_onboarding(15) == [] and ful.live
