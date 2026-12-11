"""WP3 tests of sim05.wholesale (s9.2): stock chain, terms, returns, Faire, the W pass-through rule; stubs from
test_fulfilment."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fulfilment import StubPaths, make_firm, stubs   # noqa: E402,F401

from sim05 import interface as I                     # noqa: E402
from sim05.constants import SPEC                     # noqa: E402
from sim05.fakes import realistic_world, tiny_world  # noqa: E402
from sim05.wholesale import StockChain, Wholesale, wholesale_price_path   # noqa: E402


def firm(w=None, paths=None):
    w = w or tiny_world()
    w, L, fin, p, ful = make_firm(world=w, paths=paths)
    ful.choose(0, 0, 0)
    for t in range(15):                       # the 3PL is live from day 14 at the latest
        ful.step(t)
    ws = Wholesale(w, 0, L, fin, ful, p)
    return w, L, fin, p, ful, ws


def day(ws, ful, fin, L, t, action=None):
    ev = []
    if action is not None:
        ev += ws.submit(action, t)
    ev += ws.step(t)
    ful.step(t)
    ful.accrue_storage(t)
    fin.payables.settle(t)
    assert L.check() < 1e-6
    return ev


def order(c, source, lines):
    return I.Action(wholesale_orders=[I.WholesaleOrder(c=c, source=source, lines=lines)])


def in_stock_tid(w, ws, c, t, k=0):
    """k-th reserve two-channel template in stock for an order at T0 of day t (state of day t - 1, audit S6)."""
    it = w.cats[c].items
    st = ws.chain[c].state_vector(t - 1)
    js = [j for j in np.flatnonzero((it.owner == -1) & it.two_channel) if st[j]]
    return js[k], str(it.tid[js[k]])


# ------------------------------------------------------------------------------------------------ stock chain
def test_stationary_instock_share_and_outage_length():
    w = realistic_world()
    c = 'apparel'
    cfg = w.cats[c].wholesale
    cfg.instock_normal[:] = 0.90
    cfg.oos_weeks[:] = 4.0
    ch = StockChain(w, c)
    two = w.cats[c].items.two_channel
    S = np.array([ch.state_vector(t)[two] for t in range(-91, 1400)])
    assert abs(S.mean() - 0.90) < 0.015
    runs = []
    for col in S.T:
        d = np.diff(np.r_[1, col.astype(int), 1])
        runs += (np.flatnonzero(d == 1) - np.flatnonzero(d == -1)).tolist()
    assert abs(np.mean(runs) - 28.0) / 28.0 < 0.12                 # mean outage = 4 weeks
    # deterministic in the world seed only
    assert np.array_equal(StockChain(w, c).state_vector(500), ch.state_vector(500))
    # ocean-shock regime: stationary 0.80 inside a long shock window
    cfg.instock_shock[:] = 0.70
    ch2 = StockChain(w, c, paths=StubPaths(ocean=lambda t: 200 <= t < 1200))
    S2 = np.array([ch2.state_vector(t)[two] for t in range(400, 1200)])
    assert abs(S2.mean() - 0.70) < 0.03


def test_toys_q4_drop():
    w = realistic_world()
    c = 'toys'
    w.cats[c].wholesale.instock_normal[:] = 0.95
    ch = StockChain(w, c)
    two = w.cats[c].items.two_channel
    q4 = [t for t in range(0, 1095) if t % 365 >= 304]
    rest = [t for t in range(0, 1095) if 60 <= t % 365 < 270]
    a = np.mean([ch.state_vector(t)[two].mean() for t in q4[20::3]])
    b = np.mean([ch.state_vector(t)[two].mean() for t in rest[::3]])
    assert 0.03 < b - a < 0.12


# ------------------------------------------------------------------------------------------------ orders and terms
def test_prepay_then_net30_and_limit(stubs):
    w, L, fin, p, ful, ws = firm()
    c = 'apparel'
    j, tid = in_stock_tid(w, ws, c, 0)
    W = ws.price(c, j, 0)
    for k in range(3):
        t = 10 * k
        ev = day(ws, ful, fin, L, t, order(c, 'cat', {tid: 20}))
        o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
        assert not o['on_terms'] and abs(o['card_fee'] - 0.03 * W * 20) < 1e-9
        for d in range(t + 1, t + 10):
            day(ws, ful, fin, L, d)
    assert ws.acct[(c, 'cat')]['n_paid'] == 3 and ws.acct[(c, 'cat')]['terms']
    assert abs(L.b('prepaid_supplier')) < 1e-9
    lim = ws._limit((c, 'cat'), 30)
    assert abs(lim - 1.5 * 3 * W * 20 * 30 / 90) < 1e-6
    ev = day(ws, ful, fin, L, 30, order(c, 'cat', {tid: 20}))
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert o['on_terms'] and o['card_fee'] == 0
    t = 31
    while not any(e['kind'] == 'wholesale_delivered' for e in day(ws, ful, fin, L, t)):
        t += 1
    inv = [b for b in fin.payables.bills if b['creditor'] == 'wholesaler:apparel']        # one creditor per category
    assert len(inv) == 1 and inv[0]['due'] == t + SPEC['credit_W']['net'] and abs(inv[0]['amount'] - W * 20) < 1e-6
    assert abs(L.ap_sub['wholesaler:apparel'] + W * 20) < 1e-6
    assert ws.view(t)['accounts']['%s:cat' % c]['outstanding'] > 0
    for d in range(t + 1, t + 31):
        day(ws, ful, fin, L, d)
    assert inv[0]['paid'] and abs(L.ap_sub['wholesaler:apparel']) < 1e-9
    # an order above the limit is prepaid again
    big = int(lim / W) + 40
    ev = day(ws, ful, fin, L, t + 31, order(c, 'cat', {tid: big}))
    assert not [e for e in ev if e['kind'] == 'wholesale_order'][0]['on_terms']
    # 90 days after the first order also grants terms
    w, L, fin, p, ful, ws = firm()
    day(ws, ful, fin, L, 0, order(c, 'cat', {tid: 20}))
    ws._update_terms((c, 'cat'), 89)
    assert not ws.acct[(c, 'cat')]['terms']
    ws._update_terms((c, 'cat'), 90)
    assert ws.acct[(c, 'cat')]['terms']


def test_validation_minimums_case_packs_partial(stubs):
    w = tiny_world(n_subs=6, n_reserve=12)
    w, L, fin, p, ful, ws = firm(w=w)
    c = 'toys'
    it = w.cats[c].items
    ok = np.all([ws.chain[c].state_vector(d) for d in range(-1, 4)], axis=0)     # orders of days 0..3 see day t - 1
    js = [x for x in np.flatnonzero((it.owner == -1) & it.two_channel) if ok[x]]
    j = min(js, key=lambda x: ws.price(c, x, 0) * int(it.case_pack[x]))
    tid = str(it.tid[j])
    cp = int(it.case_pack[j])
    W = ws.price(c, j, 0)
    assert W * cp < 250
    small = cp
    ev = day(ws, ful, fin, L, 0, order(c, 'cat', {tid: small}))
    assert any(e['kind'] == 'rejected' and 'minimum' in e['reason'] for e in ev)      # toys first order >= $250
    ev = day(ws, ful, fin, L, 1, order(c, 'cat', {tid: cp + 1}))
    assert any(e['kind'] == 'rejected' and 'case pack' in e['reason'] for e in ev)
    a_only = str(it.tid[np.flatnonzero((it.owner == -1) & ~it.two_channel)[0]])
    ev = day(ws, ful, fin, L, 2, order(c, 'cat', {a_only: cp}))
    assert any(e['kind'] == 'rejected' for e in ev)
    big = cp * (int(260 / (W * cp)) + 1)
    # partial shipment: one line out of stock on day 2 (what an order at T0 of day 3 sees) -> back-ordered (audit S5)
    j2 = [x for x in js if x != j][0]
    tid2 = str(it.tid[j2])
    ws.chain[c].state_vector(3)
    ws.chain[c]._states[2 + 91][j2] = False
    ev = day(ws, ful, fin, L, 3, order(c, 'cat', {tid: big, tid2: int(it.case_pack[j2])}))
    bo = [e for e in ev if e['kind'] == 'line_backordered']
    assert len(bo) == 1 and bo[0]['tid'] == tid2
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert o['lines'] == {tid: big} and o['backordered'] == {tid2: int(it.case_pack[j2])}
    # the chain is in stock again on day 3 (T2c) -> released the same day with the in-stock lead
    assert ws.orders[bo[0]['order_id']]['status'] == 'placed' and ws.orders[bo[0]['order_id']]['released_day'] == 3
    # apparel: small-order fee below $50; no 3PL -> rejected
    w2, L2, fin2, p2, ful2 = make_firm()
    ws2 = Wholesale(w2, 0, L2, fin2, ful2, p2)
    ja, ta = in_stock_tid(w2, ws2, 'apparel', 0)
    ev = ws2.submit(order('apparel', 'cat', {ta: 1}), 0)
    assert ev[0]['kind'] == 'rejected' and '3PL' in ev[0]['reason']
    ful2.choose(0, 0, 0)
    ev = ws2.submit(order('apparel', 'cat', {ta: 1}), 0)
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert o['fee'] == (5.0 if ws2.price('apparel', ja, 0) < 50 else 0.0) and o['freight'] > 0


def test_return_restocking_fee_and_receivable(stubs):
    w, L, fin, p, ful, ws = firm()
    c = 'accessories'
    it = w.cats[c].items
    j, tid = in_stock_tid(w, ws, c, 0)
    cp = int(it.case_pack[j])
    W = ws.price(c, j, 0)
    n = cp * (int(400 / (W * cp)) + 2)
    ev = day(ws, ful, fin, L, 0, order(c, 'cat', {tid: n}))
    oid = [e for e in ev if e['kind'] == 'wholesale_order'][0]['order_id']
    t = 1
    while ws.orders[oid]['status'] != 'delivered':
        day(ws, ful, fin, L, t)
        t += 1
    o = ws.orders[oid]
    book_unit = ful.inventory.lot(o['lots'][j]).unit_cost
    k = cp * (n // cp // 2)
    ev = day(ws, ful, fin, L, t + 5, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oid, lines={tid: k})]))
    r = [e for e in ev if e['kind'] == 'wholesale_return'][0]
    assert not r['free'] and abs(r['refund'] - 0.8 * W * k) < 1e-6 and r['freight'] > 0
    assert abs(L.b('receivable_W') - 0.8 * W * k) < 1e-6
    assert abs(L.b('restock_fees') - (book_unit * k - 0.8 * W * k)) < 1e-6
    assert ful.inventory.on_hand(c)[j] == n - k
    bank = L.b('bank')
    for d in range(t + 6, t + 36):
        day(ws, ful, fin, L, d)
    bills = sum(b['amount'] for b in fin.payables.bills if b['paid'] and b['day'] > t + 5)
    assert abs(L.b('receivable_W')) < 1e-9 and abs(L.b('bank') + bills - bank - 0.8 * W * k) < 1e-6
    # outside 30 days -> rejected
    ev = day(ws, ful, fin, L, t + 40, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oid, lines={tid: cp})]))
    assert any(e['kind'] == 'rejected' and 'window' in e['reason'] for e in ev)


def test_receivable_offsets_next_invoice(stubs):
    w, L, fin, p, ful, ws = firm()
    c = 'apparel'
    j, tid = in_stock_tid(w, ws, c, 0)
    a = ws.acct[(c, 'cat')]
    a['terms'], a['first_done'], a['first_day'] = True, True, 0
    a['purchases'] = [(0, 5000.0)]
    ev = day(ws, ful, fin, L, 0, order(c, 'cat', {tid: 30}))
    oid = [e for e in ev if e['kind'] == 'wholesale_order'][0]['order_id']
    t = 1
    while ws.orders[oid]['status'] != 'delivered':
        day(ws, ful, fin, L, t)
        t += 1
    day(ws, ful, fin, L, t + 1, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oid, lines={tid: 10})]))
    rec = L.b('receivable_W')
    assert rec > 0
    ev = day(ws, ful, fin, L, t + 2, order(c, 'cat', {tid: 30}))
    oid2 = [e for e in ev if e['kind'] == 'wholesale_order'][0]['order_id']
    while ws.orders[oid2]['status'] != 'delivered':
        t += 1
        day(ws, ful, fin, L, t + 2)
    assert abs(L.b('receivable_W')) < 1e-9
    last = [b for b in fin.payables.bills if b['creditor'] == 'wholesaler:apparel'][-1]
    tot = ws.orders[oid2]['value'] + ws.orders[oid2]['freight'] + ws.orders[oid2]['fee']
    assert abs(last['amount'] - (tot - rec)) < 1e-6


def test_faire_first_order_free_return(stubs):
    w, L, fin, p, ful, ws = firm()
    c = 'accessories'
    it = w.cats[c].items
    cfg = w.cats[c].wholesale
    j, tid = in_stock_tid(w, ws, c, 0, 1)
    assert int(cfg.brand_of_item[j]) == 0
    cp = int(it.case_pack[j])
    W = ws.price(c, j, 0)
    n = cp * (int(float(cfg.brand_min[0]) / (W * cp)) + 2)
    oids = []
    for t0 in (0, 1):
        ev = day(ws, ful, fin, L, t0, order(c, 'brand:0', {tid: n}))
        o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
        assert o['on_terms']                                          # inside the Faire new-store credit
        oids.append(o['order_id'])
    t = 2
    while any(ws.orders[o]['status'] != 'delivered' for o in oids):
        day(ws, ful, fin, L, t)
        t += 1
    d0 = ws.orders[oids[0]]['delivered_day']
    inv = [b for b in fin.payables.bills if b['creditor'] == 'faire']
    assert inv[0]['due'] == d0 + 60
    ev = day(ws, ful, fin, L, d0 + 45, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oids[0], lines={tid: cp})]))
    r = [e for e in ev if e['kind'] == 'wholesale_return'][0]
    assert r['free'] and abs(r['refund'] - W * cp) < 1e-6 and r['freight'] == 0
    ev = day(ws, ful, fin, L, d0 + 46, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oids[1], lines={tid: cp})]))
    assert any(e['kind'] == 'rejected' and 'window' in e['reason'] for e in ev)   # 2nd order: 30-day rule
    ev = day(ws, ful, fin, L, d0 + 61, I.Action(wholesale_returns=[I.WholesaleReturn(order_id=oids[0], lines={tid: cp})]))
    assert any(e['kind'] == 'rejected' for e in ev)


def test_terms_cancelled_and_suspension(stubs):
    w, L, fin, p, ful, ws = firm()
    fin.payables.pay = False
    c = 'apparel'
    j, tid = in_stock_tid(w, ws, c, 0)
    a = ws.acct[(c, 'cat')]
    a['terms'], a['first_done'], a['first_day'] = True, True, 0
    a['purchases'] = [(0, 5000.0)]
    day(ws, ful, fin, L, 0, order(c, 'cat', {tid: 10}))
    t = 1
    while not fin.payables.bills:
        day(ws, ful, fin, L, t)
        t += 1
    due = fin.payables.bills[0]['due']
    ev = day(ws, ful, fin, L, due + 8, order(c, 'cat', {tid: 10}))
    assert any(e['kind'] == 'rejected' and 'suspended' in e['reason'] for e in ev)
    evs = []
    for d in range(due + 9, due + 33):
        evs += day(ws, ful, fin, L, d)
    assert any(e['kind'] == 'wholesale_terms_cancelled' for e in evs) and not a['terms']


# ------------------------------------------------------------------------------------------------ price path
def _path_world(c='accessories'):
    w = tiny_world()
    cfg = w.cats[c].wholesale
    cfg.lag_days, cfg.s_c, cfg.delta_c = 35.0, 0.85, 0.15
    return w, w.cats[c].items


def test_pass_through_lag_threshold_spacing_no_rollback():
    c = 'accessories'
    w, it = _path_world(c)
    two = it.two_channel
    t0, t1 = -100, 1100
    m = it.m.copy()
    D = t1 - t0
    # (a) +20 % cost step at day 100, removed at day 600
    cd = np.tile(m, (D, 1))
    cd[100 - t0:600 - t0] *= 1.20
    W = wholesale_price_path(w, c, cd, t0, t1)
    ix = lambda t: t - t0                                             # noqa: E731
    lag, lag_dn = 35, int(round(1.5 * 35))
    assert np.allclose(W[ix(0)][two], it.W0[two]) and np.all(np.isnan(W[ix(0)][~two]))
    assert np.allclose(W[ix(100 + lag - 1)][two], it.W0[two])      # nothing before the lag
    up = W[ix(100 + lag)][two]
    exp = np.maximum(it.W0[two] + 0.85 * 0.85 * (0.2 * m[two]), 0.85 * 1.2 * m[two] * (1 + SPEC['mu_floor'][c]))
    big = np.abs(exp / it.W0[two] - 1) > 0.03
    assert np.allclose(up[big], exp[big]) and np.allclose(up[~big], it.W0[two][~big])
    dW = np.diff(W[:, two], axis=0)
    assert np.all(dW[ix(100):ix(600)] >= -1e-12)                       # no roll-back while costs are up
    assert np.allclose(W[ix(600 + lag)][two], up)                      # the cut waits 1.5 x lag
    assert np.allclose(W[ix(600 + lag_dn)][two][big], it.W0[two][big])
    # (b) threshold: a 2 % cost change never moves W
    cd = np.tile(m, (D, 1))
    cd[200 - t0:] *= 1.02
    W = wholesale_price_path(w, c, cd, t0, t1)
    small = np.abs(0.85 * 0.85 * 0.02 * m[two] / it.W0[two]) <= 0.03
    assert np.allclose(W[-1][two][small], it.W0[two][small])
    # (c) spacing: a slow drift (no shock) reprices at most every 182 days after the first change
    drift = np.exp(0.002 * np.clip(np.arange(t0, t1), 0, None))
    cd = m[None, :] * drift[:, None]
    W = wholesale_price_path(w, c, cd, t0, t1)
    for jj in np.flatnonzero(two):
        ch = np.flatnonzero(np.abs(np.diff(W[:, jj])) > 1e-12) + 1 + t0
        assert len(ch) >= 2 and np.all(np.diff(ch) >= SPEC['W_reprice_min_days'])
    # (d) the monthly dict form (world.cost_base) gives the same result as the equivalent daily array
    cb = w.cost_base[c]
    Wm = wholesale_price_path(w, c, cb, 0, 400)
    assert np.allclose(Wm[:, two], it.W0[two][None, :])


def test_pipeline_and_view(stubs):
    from sim05.interface import LATENT_NAMES
    w, L, fin, p, ful, ws = firm()
    c = 'apparel'
    j, tid = in_stock_tid(w, ws, c, 0)
    day(ws, ful, fin, L, 0, order(c, 'cat', {tid: 12}))
    pl = ws.pipeline(0)
    assert len(pl) == 1 and pl[0][2] == 12 and pl[0][3] == 'B' and abs(pl[0][0] - L.b('prepaid_supplier')) < 1e-9
    assert ws.in_transit(c)[j] == 12
    v = ws.view(0)

    def walk(x):
        if isinstance(x, dict):
            for k, val in x.items():
                assert not (isinstance(k, str) and k in LATENT_NAMES), k
                walk(val)
        elif isinstance(x, (list, tuple)):
            for val in x:
                walk(val)
    walk(v)
    walk(ws.view(0, catalogue=True))
    rows = ws.listings('A1', 0)
    assert rows and {'tid', 'source', 'W', 'case_pack', 'in_stock', 'minimum'} <= set(rows[0])


# ------------------------------------------------------------------------------------------------ audit fixes (W2)
def _force(ws, c, j, days, value):
    """set template j's stock flag on `days` (the chain is materialised first, later days stay as computed)."""
    ch = ws.chain[c]
    ch.state_vector(max(days))
    for d in days:
        ch._states[d - ch.t_start][j] = value


def test_faire_credit_is_one_store_credit(stubs):
    """audit S2: the Faire new-store credit is ONE credit of the store's platform account, shared by every category."""
    w, L, fin, p, ful, ws = firm()
    credit = float(w.cats['apparel'].wholesale.brand_credit)
    assert credit == 5000.0 and all(ws._limit((c, 'faire'), 0) == credit for c in ('apparel', 'accessories'))
    got = {}
    for c in ('apparel', 'accessories'):
        it = w.cats[c].items
        j, tid = in_stock_tid(w, ws, c, 0)
        cp = 1 if c == 'apparel' else int(it.case_pack[j])
        W = ws.price(c, j, -1)
        n = cp * int(math.ceil(0.6 * credit / (W * cp)))           # each order 60 % of the credit
        ev = day(ws, ful, fin, L, 0, order(c, 'brand:0', {tid: n}))
        got[c] = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert got['apparel']['on_terms'] and not got['accessories']['on_terms']    # the second one exceeds the shared credit
    assert got['accessories']['card_fee'] > 0 and L.b('prepaid_supplier') > 0
    assert ws.faire_credit == credit
    v = ws.view(0)['accounts']
    assert v['apparel:faire']['limit_shared'] and abs(v['accessories:faire']['limit_used'] - got['apparel']['value']) < 1e-6


def test_backorder_released_when_back_in_stock(stubs):
    """audit S5: an out-of-stock line is back-ordered (not cancelled), released on the first day the template is in
    stock again, delivered after the 2-5 day lead and billed on delivery; it counts in the pipeline and in transit."""
    w, L, fin, p, ful, ws = firm()
    c = 'accessories'
    it = w.cats[c].items
    j, tid = in_stock_tid(w, ws, c, 20)
    j2 = [x for x in np.flatnonzero((it.owner == -1) & it.two_channel) if x != j][0]
    tid2 = str(it.tid[j2])
    _force(ws, c, j, range(19, 80), True)
    _force(ws, c, j2, range(19, 40), False)                         # out from day 19 to day 39, back on day 40
    _force(ws, c, j2, range(40, 80), True)
    cp, cp2 = int(it.case_pack[j]), int(it.case_pack[j2])
    n = cp * (int(300 / (ws.price(c, j, 19) * cp)) + 1)
    ev = day(ws, ful, fin, L, 20, order(c, 'cat', {tid: n, tid2: cp2}))
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    bo = [e for e in ev if e['kind'] == 'line_backordered']
    assert not o['on_terms'] and o['lines'] == {tid: n} and o['backordered'] == {tid2: cp2} and len(bo) == 1
    b = ws.orders[bo[0]['order_id']]
    assert b['status'] == 'backordered' and b['eta'] is None and b['parent'] == o['order_id']
    paid = L.b('prepaid_supplier')
    assert abs(paid - (o['value'] + o['freight'] + o['fee'] + o['card_fee'])) < 1e-6      # paid in full at placement
    assert ws.in_transit(c)[j2] == cp2 and any(x[5] == j2 for x in ws.pipeline(21))
    assert abs(sum(x[0] for x in ws.pipeline(21)) - paid) < 1e-6
    rel = None
    for t in range(21, 60):
        for e in day(ws, ful, fin, L, t):
            if e['kind'] == 'wholesale_backorder_released':
                rel = (t, e)
    assert rel is not None and rel[0] == 40 and 42 <= rel[1]['eta'] <= 45
    assert b['status'] == 'delivered' and b['delivered_day'] == b['eta'] and ful.lot_units(b['lots'][j2]) == cp2
    assert abs(L.b('prepaid_supplier')) < 1e-6 and ws.in_transit(c)[j2] == 0
    v = {x['order_id']: x for x in ws.view(60)['orders']}
    assert v[b['order_id']]['parent'] == o['order_id'] and v[b['order_id']]['released_day'] == 40
    # an order whose every line is out of stock is a back-order too; on terms it is billed on delivery
    w, L, fin, p, ful, ws = firm()
    a = ws.acct[(c, 'cat')]
    a['terms'], a['first_done'], a['first_day'] = True, True, 0
    a['purchases'] = [(0, 5000.0)]
    _force(ws, c, j2, range(4, 30), False)
    _force(ws, c, j2, range(30, 60), True)
    ev = day(ws, ful, fin, L, 5, order(c, 'cat', {tid2: cp2 * 5}))
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert o['on_terms'] and o['lines'] == {} and ws.orders[o['order_id']]['status'] == 'backordered'
    assert ws._pending_terms((c, 'cat')) > 0 and not fin.payables.bills
    t = 6
    while ws.orders[o['order_id']]['status'] != 'delivered':
        day(ws, ful, fin, L, t)
        t += 1
    inv = [x for x in fin.payables.bills if x['creditor'] == 'wholesaler:accessories']
    assert len(inv) == 1 and inv[0]['day'] == ws.orders[o['order_id']]['delivered_day'] >= 32


def test_order_at_t0_sees_previous_close(stubs):
    """audit S6: an order at T0 of day t sees the stock flags and W of day t - 1 (day t's updates happen at T2c)."""
    w = tiny_world()
    c = 'apparel'
    it = w.cats[c].items
    two = np.flatnonzero((it.owner == -1) & it.two_channel)
    d0, D = -200, 1700
    Wd = {cc: np.tile(np.where(np.isfinite(w.cats[cc].items.W0), w.cats[cc].items.W0, np.nan), (D, 1))
          for cc in w.cats}
    Wd[c][31 - d0:, :] *= 1.10                                       # W steps up on day 31 (a month start)
    w, L, fin, p, ful = make_firm(world=w)
    ful.choose(0, 0, 0)
    for t in range(15):
        ful.step(t)
    ws = Wholesale(w, 0, L, fin, ful, p, W_path=Wd)
    j, tid = int(two[0]), str(it.tid[two[0]])
    _force(ws, c, j, range(25, 40), True)
    ev = day(ws, ful, fin, L, 31, order(c, 'cat', {tid: 10}))
    o = [e for e in ev if e['kind'] == 'wholesale_order'][0]
    assert abs(o['value'] - 10 * ws.price(c, j, 30)) < 1e-9 and ws.price(c, j, 31) > ws.price(c, j, 30)
    # in stock yesterday, out today: filled; out yesterday, in today: back-ordered (released at T2c the same day)
    _force(ws, c, j, [32], True)
    _force(ws, c, j, [33], False)
    ev = day(ws, ful, fin, L, 33, order(c, 'cat', {tid: 10}))
    assert [e for e in ev if e['kind'] == 'wholesale_order'][0]['lines'] == {tid: 10}
    _force(ws, c, j, [34], False)
    _force(ws, c, j, [35], True)
    ev = day(ws, ful, fin, L, 35, order(c, 'cat', {tid: 10}))
    assert [e for e in ev if e['kind'] == 'wholesale_order'][0]['backordered'] == {tid: 10}
    assert any(e['kind'] == 'wholesale_backorder_released' for e in ev)


def test_suspension_is_per_category_wholesaler(stubs):
    """audit F11: each category wholesaler is its own creditor; an apparel bill > 7 days overdue suspends the apparel
    wholesaler only (s10 "某个债主自己的账单逾期超过 7 天，它的服务暂停")."""
    w, L, fin, p, ful, ws = firm()
    fin.payables.pay = False
    for c in ('apparel', 'accessories'):
        a = ws.acct[(c, 'cat')]
        a['terms'], a['first_done'], a['first_day'] = True, True, 0
        a['purchases'] = [(0, 5000.0)]
    assert ws.acct[('apparel', 'cat')]['creditor'] == 'wholesaler:apparel'
    j, tid = in_stock_tid(w, ws, 'apparel', 0)
    day(ws, ful, fin, L, 0, order('apparel', 'cat', {tid: 10}))
    t = 1
    while not fin.payables.bills:
        day(ws, ful, fin, L, t)
        t += 1
    due = fin.payables.bills[0]['due']
    assert fin.payables.bills[0]['creditor'] == 'wholesaler:apparel'
    ja, tida = in_stock_tid(w, ws, 'accessories', due + 8)
    _force(ws, 'apparel', j, [due + 7], True)
    _force(ws, 'accessories', ja, [due + 7], True)
    cpa = int(w.cats['accessories'].items.case_pack[ja])
    ev = day(ws, ful, fin, L, due + 8, I.Action(wholesale_orders=[
        I.WholesaleOrder(c='apparel', source='cat', lines={tid: 10}),
        I.WholesaleOrder(c='accessories', source='cat', lines={tida: cpa * 20})]))
    rej = [e for e in ev if e['kind'] == 'rejected']
    assert len(rej) == 1 and 'suspended' in rej[0]['reason']
    assert [e['c'] for e in ev if e['kind'] == 'wholesale_order'] == ['accessories']
    v = ws.view(due + 8)['accounts']
    assert v['apparel:cat']['suspended'] and not v['accessories:cat']['suspended']


def test_invoice_status_from_payables_bills():
    """audit S9: late interest on one invoice does not make an older, paid invoice look unpaid; terms are cancelled when
    the oldest unpaid bill is 30 days overdue, not earlier.  Real finance.Payables and FirmFinance.accrue."""
    from sim05 import finance as F, ledger as LG, paths as P
    from sim05.fulfilment import ThreePL
    w = tiny_world()
    p = P.build_paths(w, -91, 200)
    L = LG.Ledger.open(SPEC['K0'])
    fin = F.FirmFinance(L, w, 0, SPEC['K0'], paths=p)
    ful = ThreePL(w, 0, L, fin, p)
    ful.choose(0, 0, 0)
    ws = Wholesale(w, 0, L, fin, ful, p)
    c = 'apparel'
    key = (c, 'cat')
    a = ws.acct[key]
    a['terms'], a['first_done'], a['first_day'] = True, True, 0
    a['purchases'] = [(0, 50000.0)]
    cred = a['creditor']
    PB = fin.payables
    # two invoices of $1,000 due on days 30 and 40 (as delivered on days 0 and 10)
    for d, due in ((0, 30), (10, 40)):
        L.post('inv_onhand', 'ap', 1000.0, cat=c, memo='test invoice', creditor=cred)
        bid = PB.bill(cred, 1000.0, due, d, memo='test')                 # as Wholesale._deliver bills an invoice
        ws.invoices.setdefault(cred, []).append(dict(amount=1000.0, due=due, day=d, key=key, order_id=d, unpaid=1000.0,
                                                     bill=bid))
    bidA, bidB = ws.invoices[cred][0]['bill'], ws.invoices[cred][1]['bill']
    cancelled = None
    for t in range(1, 75):
        fin.accrue(t)                                   # T9: late interest on overdue bills (B from day 41)
        if t == 45:                                     # A is paid late (15 days), B stays unpaid
            amt = PB.bills[bidA].amount
            L.post('ap', 'bank', amt, creditor=cred, memo='pay A')
            PB.close(bidA)
        PB.through = t                                  # T10 settled through day t (no automatic payment here)
        if t >= 45:
            assert ws._outstanding(key) == pytest.approx(PB.bills[bidB].amount)
            assert [x['bill'] for x in ws._unpaid_invoices(cred)] == [bidB]
        for e in ws.step(t + 1):
            if e['kind'] == 'wholesale_terms_cancelled' and cancelled is None:
                cancelled = t + 1
    assert PB.bills[bidB].amount > 1000.0               # B carries late interest
    # B (due 40) is 30 days overdue on day 70; A had been 15 days overdue at most
    assert cancelled == 70
