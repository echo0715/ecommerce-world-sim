"""WP3 tests of sim05.procurement (s9.0-9.1 runtime state machines) on fakes.tiny_world with generated supplier pools
and the local stubs of test_fulfilment (ledger, finance, paths, WP1 calendar, WP2 logistics)."""
import math
import os
import sys

import numpy as np
import pytest
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fulfilment import (StubPaths, install_stubs, make_firm, stub_customs, stub_freight)   # noqa: E402,F401

from sim05 import common as C                       # noqa: E402
from sim05 import logistics as LOGI                 # noqa: E402
from sim05 import interface as I                    # noqa: E402
from sim05 import suppliers as SUP                  # noqa: E402
from sim05.constants import CAT_ID, SPEC            # noqa: E402
from sim05.procurement import Procurement, PORecord  # noqa: E402
from sim05.fakes import tiny_world                  # noqa: E402


_REAL_FORM_ENTRIES = LOGI.form_entries            # captured before any monkeypatch


@pytest.fixture
def stubs(monkeypatch):
    """the WP3 stubs of test_fulfilment, but with the REAL logistics.form_entries (WP2's D45 / s9.3 entry formation,
    audit S1): the stub groups by (supplier, mode) and would hide a consolidated booking's single entry."""
    install_stubs(monkeypatch)
    monkeypatch.setattr(LOGI, 'form_entries', _REAL_FORM_ENTRIES)
    return monkeypatch


def world_with_pools(no_fraud=True):
    w = tiny_world()
    for c, cw in w.cats.items():
        cw.suppliers = SUP.generate_pools(1, c, cw.items)
        if no_fraud:
            cw.suppliers.fraud[:] = False
            cw.suppliers.fraud_kind[:] = 0
    return w


def firm(w=None, run_seed=0, paths=None, K0=500000.0):
    w = w or world_with_pools()
    w, L, fin, p, ful = make_firm(world=w, run_seed=run_seed, paths=paths, K0=K0)
    ful.choose(0, 0, 0)
    proc = Procurement(w, run_seed, L, fin, ful, p)
    return w, L, fin, p, ful, proc


def day(proc, ful, fin, L, t, action=None):
    ev = []
    if action is not None:
        ev += proc.submit(action, t)
    ev += proc.step(t)
    ev += proc.step_logistics(t)
    ful.step(t)
    ful.accrue_storage(t)
    fin.payables.settle(t)
    assert L.check() < 1e-6
    return ev


def pool_of(w, c, k=0):
    """(j, [supplier ids]) of the k-th reserve template with a pool."""
    sp = w.cats[c].suppliers
    items = sorted(set(sp.item.tolist()))
    j = items[k]
    return j, [SUP.supplier_id(CAT_ID[c], u) for u in np.flatnonzero(sp.item == j)]


def get_quote(proc, ful, fin, L, sid, qty, kind='custom', t=0, tmax=12):
    """inquire until a supplier answers; returns (quote, day)."""
    a = I.Action(inquiries=[I.Inquiry(supplier_id=sid, qty=qty, kind=kind)])
    for d in range(t, t + tmax):
        ev = day(proc, ful, fin, L, d, a if d == t else None)
        q = [e for e in ev if e['kind'] == 'quote' and e['supplier_id'] == sid]
        if q:
            return proc.quotes[q[-1]['quote_id']], d
    return None, t + tmax


def first_quote(proc, ful, fin, L, sids, qty, kind='custom', t=0):
    for sid in sids:
        q, d = get_quote(proc, ful, fin, L, sid, qty, kind, t)
        if q is not None:
            return q, d
        t = d
    raise AssertionError('no supplier answered')


def run_until(proc, ful, fin, L, t, pred, tmax=400, actions=None):
    for d in range(t, t + tmax):
        day(proc, ful, fin, L, d, (actions or {}).get(d))
        if pred(d):
            return d
    raise AssertionError('condition not reached by day %d' % (t + tmax))


# ------------------------------------------------------------------------------------------------ quotes and RFQs
def test_deterministic_quotes_and_world_scope(stubs):
    fob = lambda t: 1.0 + 0.05 * (C.month_of(t) % 2)          # noqa: E731  (fob index moves by month)
    w = world_with_pools()
    c = 'toys'
    j, sids = pool_of(w, c)
    res = []
    for rs in (0, 7):
        _, L, fin, p, ful, proc = firm(w=w, run_seed=rs, paths=StubPaths(fob=fob))
        got = {}
        for i, sid in enumerate(sids):
            q, d = get_quote(proc, ful, fin, L, sid, 500, 'custom', t=2 * i)
            if q is not None:
                got[sid] = (q.tiers, d)
        res.append(got)
    assert res[0] == res[1] and len(res[0]) >= 2                  # world-scope replies: same in every run
    _, L, fin, p, ful, proc = firm(w=w, paths=StubPaths(fob=fob))
    sid = sorted(res[0])[0]
    ci, u = SUP.split_supplier_id(sid)
    sp = w.cats[c].suppliers
    nt = int(sp.n_tiers[u])
    q1 = proc._std_tiers(c, u, 'custom', 3)
    q2 = proc._std_tiers(c, u, 'custom', 20)
    q3 = proc._std_tiers(c, u, 'custom', 40)                      # next month: fob x 1.05
    assert q1 == q2 == [(int(a), round(float(b), 2)) for a, b in zip(sp.tier_q[u, :nt], sp.tier_price[u, :nt])]
    assert all(abs(b3 - round(float(raw) * 1.05, 2)) < 1e-9 for (_, b3), raw in zip(q3, sp.tier_price[u, :nt]))
    sp_t = proc._std_tiers(c, u, 'spot', 3)
    assert sp_t[0][0] == int(sp.spot_moq[u]) and abs(sp_t[0][1] - round(1.2 * float(sp.tier_price[u, 0]), 2)) < 1e-9


def test_rfq_caps(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'apparel'
    j, sids = pool_of(w, c)
    tid = str(w.cats[c].items.tid[j])
    a = I.Action(rfqs=[I.RFQ(tid=tid, qty=300) for _ in range(11)])
    ev = day(proc, ful, fin, L, 0, a)
    assert sum(e['kind'] == 'rfq_sent' for e in ev) == 10
    rej = [e for e in ev if e['kind'] == 'rejected' and e['what'] == 'rfq']
    assert len(rej) == 1 and 'monthly' in rej[0]['reason']
    quotes = list(ev)
    for d in range(1, 5):
        quotes += day(proc, ful, fin, L, d)
    for r in proc.rfqs:
        qs = [e for e in quotes if e['kind'] == 'quote' and e.get('rfq_id') == r['rfq_id']]
        assert len(qs) == r['n_quotes'] <= min(SPEC['rfq_max_quotes'], len(sids))
        assert len(set(e['supplier_id'] for e in qs)) == len(qs)           # each supplier once per RFQ
        assert all(e['day'] - r['day'] <= 3 for e in qs)
    assert any(r['n_quotes'] == len(sids) for r in proc.rfqs)             # capped at the pool size (D78)
    ev = day(proc, ful, fin, L, 31, I.Action(rfqs=[I.RFQ(tid=tid, qty=300)]))   # new calendar month
    assert sum(e['kind'] == 'rfq_sent' for e in ev) == 1


def test_negotiation_never_below_floor(stubs):
    w, L, fin, p, ful, proc = firm()
    rng = np.random.default_rng(5)
    n_new = n_same = 0
    for c in ('toys', 'apparel', 'accessories'):
        sp = w.cats[c].suppliers
        for k in range(3):
            j, sids = pool_of(w, c, k)
            for sid in sids[:4]:
                q, d = get_quote(proc, ful, fin, L, sid, int(sp.custom_moq[0]) * 2, t=0)
                if q is None:
                    continue
                ci, u = SUP.split_supplier_id(sid)
                ff = float(sp.floor_frac[u])
                li = proc._ref_tier(q.tiers, max(q.qty, q.tiers[0][0]))
                p0 = q.tiers[li][1]
                x = float(p0 * rng.uniform(0.7, 1.05))
                before = list(q.tiers)
                ev = day(proc, ful, fin, L, d + 1, I.Action(counters=[I.Counter(quote_id=q.quote_id, price=x)]))
                for dd in range(d + 2, d + 8):
                    ev += day(proc, ful, fin, L, dd)
                rep = [e for e in ev if e['kind'] == 'counter_reply' and e['quote_id'] == q.quote_id]
                assert rep
                floor = ff * q.base[li]
                if x >= p0 or x < floor:
                    assert q.tiers == before
                    n_same += 1
                else:
                    assert abs(q.tiers[li][1] - round(max(floor, 0.5 * (p0 + x)), 2)) < 0.011
                    n_new += 1
                for (mq, pr), b in zip(q.tiers, q.base):
                    assert pr >= ff * b - 1e-9                               # never below the floor (F1: not even
                                                                             # by half a cent)
    assert n_new > 3 and n_same > 0


def test_counter_floor_rounded_up_to_the_cent(stubs):
    """R80 (finalize_eplus F1): base $0.13 x floor_frac 0.8718 = $0.11333; round(max(floor, p r), 2) could give $0.11
    < floor -- the floor tier becomes $0.12 and no tier is ever below its floor."""
    from sim05.procurement import Quote
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 0)
    sid = sids[0]
    ci, u = SUP.split_supplier_id(sid)
    proc.sup[c].floor_frac[u] = 0.8718
    # tier 1 was countered before (0.121 < its base 0.13); a counter at the reference tier's floor scales it by
    # r = (1.00 + 0.8718) / 2 = 0.9359: 0.121 r = 0.11324 -> round 0.11 < floor 0.11333
    q = Quote(quote_id=777001, supplier_id=sid, c=c, j=int(j), kind='custom', tiers=[(100, 1.00), (500, 0.121)],
              valid_until=50, day=0, qty=100, base=[1.00, 0.13])
    proc.quotes[q.quote_id] = q
    ev = proc._counter_reply(q.quote_id, 0.8718, 1)
    assert ev['result'] == 'new_quote'
    assert round(0.121 * 0.9359, 2) == 0.11 < 0.8718 * 0.13            # the v0.5 rounding fell below the floor
    assert q.tiers == [(100, 0.94), (500, 0.12)]
    for (mq, pr), b in zip(q.tiers, q.base):
        assert pr >= 0.8718 * b - 1e-12, (q.tiers, b)
    assert proc.neg_min_over_floor >= 1.0


def test_patience_and_ban(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 1)
    q, d = first_quote(proc, ful, fin, L, sids, 400)
    ci, u = SUP.split_supplier_id(q.supplier_id)
    pat = int(w.cats[c].suppliers.patience[u])
    t = d + 1
    for i in range(pat):
        ev = day(proc, ful, fin, L, t + i, I.Action(counters=[I.Counter(quote_id=q.quote_id, price=0.01)]))
        assert any(e['kind'] == 'counter_sent' for e in ev)
    t2 = t + pat
    ev = day(proc, ful, fin, L, t2, I.Action(counters=[I.Counter(quote_id=q.quote_id, price=0.01)]))
    assert any(e['kind'] == 'counter_refused' for e in ev)
    ev = day(proc, ful, fin, L, t2 + 1, I.Action(inquiries=[I.Inquiry(supplier_id=q.supplier_id, qty=400)],
                                                 purchase_orders=[I.PurchaseOrder(quote_id=q.quote_id, qty=q.tiers[0][0])]))
    rej = [e for e in ev if e['kind'] == 'rejected']
    assert {e['what'] for e in rej} >= {'inquiry', 'purchase_order'}
    ev = day(proc, ful, fin, L, t2 + SPEC['patience_ban'], I.Action(inquiries=[I.Inquiry(supplier_id=q.supplier_id,
                                                                                       qty=400)]))
    assert any(e['kind'] == 'inquiry_sent' for e in ev)


# ------------------------------------------------------------------------------------------------ POs and payments
def _place(proc, ful, fin, L, q, d, qty, **kw):
    ev = day(proc, ful, fin, L, d, I.Action(purchase_orders=[I.PurchaseOrder(quote_id=q.quote_id, qty=qty, **kw)]))
    placed = [e for e in ev if e['kind'] == 'po_placed']
    assert placed, ev
    return proc.pos[placed[0]['po_id']]


def test_payments_30_70_chain_and_landed_cost(stubs):
    """DoD chain: PO -> production -> inspection -> shipment -> customs -> 3PL receipt -> sale; balanced ledger and the
    landed unit cost equals the hand calculation."""
    w, L, fin, p, ful, proc = firm()
    c = 'accessories'
    j, sids = pool_of(w, c, 2)
    it = w.cats[c].items
    qty = 1000
    q, d = first_quote(proc, ful, fin, L, sids, qty)
    bank0 = L.b('bank')
    po = _place(proc, ful, fin, L, q, d + 1, qty, mode='lcl', inspect=True, pay_method='wire')
    price = proc._tier_price(q.tiers, qty)
    fob = round(price * qty, 2)
    assert abs(po.deposit_paid - 0.3 * fob) < 1e-9 and abs(bank0 - L.b('bank') - (0.3 * fob + 35)) < 1e-6
    t = run_until(proc, ful, fin, L, d + 2, lambda t: po.stage == 'received')
    assert abs(po.balance_paid - 0.7 * fob) < 1e-6 and po.insp_attempts >= 1
    assert po.pass_day is not None and po.due_day == po.pass_day + SPEC['balance_due_days']
    kg = qty * float(it.weight_lb[j]) * 0.45359237
    cbm = qty * float(it.vol_in3[j]) * 1.6387064e-5
    fr = stub_freight('lcl', kg, cbm)
    duty = fob * float(it.duty0[j])
    fees = stub_customs('lcl', fob, duty, 1, 'single')[0]
    insp = SPEC['inspect_fee'] * po.insp_attempts
    hand = (fob + 2 * SPEC['wire_fee'] + insp + fr + duty + fees) / qty
    lot = [x for x in ful.inventory.lots(c) if x.source == 'po:%d' % po.po_id]
    if not lot:
        lot = [x for x in ful.held if x.source == 'po:%d' % po.po_id]
    assert len(lot) == 1 and abs(lot[0].unit_cost - hand) < 1e-9
    assert abs(L.b('prepaid_supplier')) < 1e-6 and abs(L.b('inv_transit')) < 1e-6
    bills = sum(b['amount'] for b in fin.payables.bills if b['paid'] and b['day'] > d)
    assert abs(bank0 - L.b('bank') - bills - hand * qty) < 1e-4            # every dollar paid is in the lot
    # sell 10 units
    for dd in range(t + 1, t + 20):
        day(proc, ful, fin, L, dd)
    orders = [dict(order_id=int(C.order_uid('new', 900 + i)), c=c, j=j, cust=-1, region=i % 4, amount=25.0,
                   shipfee=5.0, promise_days=6) for i in range(10)]
    L.post('processor', 'deferred_rev', 250.0)
    out = ful.ship_orders(t + 20, orders, None)
    assert len(out) == 10 and abs(L.b('cogs') - 10 * hand) < 1e-6
    assert abs(L.b('inv_onhand') - (qty - 10) * hand) < 1e-4 and L.check() < 1e-6


def test_balance_due_and_cancellation(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 0)
    q, d = first_quote(proc, ful, fin, L, sids, 300, kind='spot')
    day(proc, ful, fin, L, d + 1, I.Action(balance_payments='manual'))
    po = _place(proc, ful, fin, L, q, d + 2, max(q.tiers[0][0], 50))
    t = run_until(proc, ful, fin, L, d + 3, lambda t: po.stage == 'awaiting_balance')
    assert po.due_day == t                                            # not inspected: balance due at ready
    cap = po.cap
    t2 = run_until(proc, ful, fin, L, t + 1, lambda tt: po.stage == 'cancelled')
    assert t2 == po.due_day + SPEC['balance_cancel_days'] + 1
    assert abs(L.b('deposit_loss') - cap) < 1e-9 and abs(L.b('prepaid_supplier')) < 1e-9
    q2, d2 = get_quote(proc, ful, fin, L, q.supplier_id, 300, 'spot', t=t2 + 1)
    if q2 is not None:
        ev = day(proc, ful, fin, L, d2 + 1, I.Action(purchase_orders=[I.PurchaseOrder(quote_id=q2.quote_id,
                                                                                      qty=q2.tiers[0][0])]))
        assert any(e['kind'] == 'rejected' and '180' in e['reason'] for e in ev)
    # manual payment on time works
    w, L, fin, p, ful, proc = firm()
    q, d = first_quote(proc, ful, fin, L, sids, 300, kind='spot')
    day(proc, ful, fin, L, d + 1, I.Action(balance_payments='manual'))
    po = _place(proc, ful, fin, L, q, d + 2, max(q.tiers[0][0], 50))
    t = run_until(proc, ful, fin, L, d + 3, lambda t: po.stage == 'awaiting_balance')
    ev = day(proc, ful, fin, L, t + 3, I.Action(pay_balances=[po.po_id]))
    assert po.stage == 'ready' and any(e['kind'] == 'balance_paid' for e in ev)


def test_inspection_acceptance_is_binomial(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 0)
    ci, u = SUP.split_supplier_id(sids[0])
    for theta, lot in ((0.04, 500), (0.08, 1000), (0.02, 2000)):
        n_s, ac = C.iso_plan(lot)
        acc = 0
        N = 1500
        for n in range(N):
            po = PORecord(po_id=10 ** 6 + n, quote_id=0, supplier_id=sids[0], c=c, j=j, qty=lot, unit_price=1.0,
                          kind='custom', mode=None, inspect=True, pay_method='wire', stage='inspecting', n=n + int(theta * 1e4),
                          defect_rate=theta, cap=0.0)
            proc._report(po, 50)
            acc += po.stage == 'awaiting_balance'
        pa = binom.cdf(ac, n_s, theta)
        assert abs(acc / N - pa) < 3.5 * math.sqrt(pa * (1 - pa) / N) + 1e-3


def test_escrow_quality_and_guarantee(stubs):
    w = world_with_pools()
    c = 'apparel'
    sp = w.cats[c].suppliers
    sp.theta_u[:] = 0.25                                             # very bad lots: claims approved
    w2, L, fin, p, ful, proc = firm(w=w)
    j, sids = pool_of(w, c, 0)
    q, d = first_quote(proc, ful, fin, L, sids, 600)
    po = _place(proc, ful, fin, L, q, d + 1, max(600, q.tiers[0][0]), mode='express', inspect=False)
    t = run_until(proc, ful, fin, L, d + 2, lambda t: po.stage == 'received', tmax=200)
    ev = day(proc, ful, fin, L, t + 5, I.Action(escrow_claims=[po.po_id]))
    cl = [e for e in ev if e['kind'] == 'escrow_claim'][0]
    assert cl['status'] == 'approved' and 30 <= cl['settle_day'] - (t + 5) <= 60
    assert cl['refund'] <= 0.8 * po.unit_price * po.qty + 1e-6 and cl['refund'] > 0
    loss = L.b('inventory_loss')
    run_until(proc, ful, fin, L, t + 6, lambda tt: tt >= cl['settle_day'])
    paid = [e for e in proc.events if e['kind'] == 'escrow_refund' and e['po_id'] == po.po_id]
    assert len(paid) == 1 and paid[0]['day'] == cl['settle_day'] and abs(paid[0]['amount'] - cl['refund']) < 1e-9
    assert abs((loss - L.b('inventory_loss')) - cl['refund']) < 1e-9        # dr bank / cr inventory_loss
    ev = day(proc, ful, fin, L, cl['settle_day'] + 1, I.Action(escrow_claims=[po.po_id]))
    assert any(e['kind'] == 'rejected' and e['what'] == 'escrow_claim' for e in ev)
    # window: a claim later than 30 days after delivery is refused; a good lot is denied
    w = world_with_pools()
    w.cats[c].suppliers.theta_u[:] = 1e-4
    w2, L, fin, p, ful, proc = firm(w=w)
    q, d = first_quote(proc, ful, fin, L, sids, 600)
    po1 = _place(proc, ful, fin, L, q, d + 1, max(600, q.tiers[0][0]), mode='express')
    t = run_until(proc, ful, fin, L, d + 2, lambda tt: po1.stage == 'received', tmax=200)
    ev = day(proc, ful, fin, L, t + 1, I.Action(escrow_claims=[po1.po_id]))
    assert [e for e in ev if e['kind'] == 'escrow_claim'][0]['status'] == 'denied'
    # Guaranteed spot order shipped late -> 10 % (<= $100)
    w = world_with_pools()
    sp = w.cats[c].suppliers
    sp.guaranteed[:] = True
    w2, L, fin, p, ful, proc = firm(w=w)
    for k in range(6):
        j, sids = pool_of(w, c, k)
        q, d = first_quote(proc, ful, fin, L, sids, 50, kind='spot')
        po = _place(proc, ful, fin, L, q, d + 1, q.tiers[0][0], mode='express')
        run_until(proc, ful, fin, L, d + 2, lambda tt: po.stage not in ('requested', 'confirmed', 'in_production'))
        if po.ready_day > po.promised_ready:
            ev = day(proc, ful, fin, L, po.ready_day + 1, I.Action(escrow_claims=[po.po_id]))
            e = [x for x in ev if x['kind'] == 'escrow_claim'][0]
            assert abs(e['refund'] - round(min(0.1 * (po.fob_total + po.freight), 100.0), 2)) < 0.011
            break
    else:
        pytest.skip('no late Guaranteed order in 6 tries')


def test_fraud_never_ships(stubs):
    w = world_with_pools()
    c = 'toys'
    j, sids = pool_of(w, c, 3)
    for sid in sids:
        ci, u = SUP.split_supplier_id(sid)
        w.cats[c].suppliers.fraud[u] = True
        w.cats[c].suppliers.fraud_kind[u] = 1
    w2, L, fin, p, ful, proc = firm(w=w)
    q, d = first_quote(proc, ful, fin, L, sids, 500)
    bank0 = L.b('bank')
    po = _place(proc, ful, fin, L, q, d + 1, max(500, q.tiers[0][0]), mode='lcl', inspect=True)
    t = run_until(proc, ful, fin, L, d + 2, lambda tt: po.stage == 'refunded')
    assert t == po.promised_ready + 30 and po.shipment_id is None
    bills = sum(b['amount'] for b in fin.payables.bills if b['paid'] and b['day'] > d)
    assert abs((bank0 - L.b('bank')) - bills - SPEC['wire_fee']) < 1e-6  # deposit back, the wire fee lost
    assert abs(L.b('prepaid_supplier')) < 1e-9 and L.b('inspection') == 0


@pytest.mark.parametrize('inspect', [True, False])
def test_fraud_wrong_goods(stubs, inspect):
    w = world_with_pools()
    c = 'accessories'
    j, sids = pool_of(w, c, 1)
    for sid in sids:
        ci, u = SUP.split_supplier_id(sid)
        w.cats[c].suppliers.fraud[u] = True
        w.cats[c].suppliers.fraud_kind[u] = 2
    w2, L, fin, p, ful, proc = firm(w=w)
    q, d = first_quote(proc, ful, fin, L, sids, 500)
    po = _place(proc, ful, fin, L, q, d + 1, max(500, q.tiers[0][0]), mode='air', inspect=inspect)
    t = run_until(proc, ful, fin, L, d + 2, lambda tt: po.stage == 'refunded')
    if inspect:
        assert po.shipment_id is None and po.balance_paid == 0
        refund = po.fob_cash
        assert abs(refund - po.deposit_paid) < 1e-9
    else:
        assert po.received_day == t and po.good_units == 0 and po.balance_paid > 0
        assert ful.inventory.on_hand(c)[j] == 0 and ful.held_on_hand(c)[j] == 0
        refund = po.fob_cash
        assert abs(L.b('inventory_loss') - po.cap) < 1e-6
    loss0 = L.b('inventory_loss')
    t2 = run_until(proc, ful, fin, L, t + 1, lambda tt: not proc.refunds)
    assert 30 <= t2 - t <= 60
    assert abs((loss0 - L.b('inventory_loss')) - round(refund, 2)) < 1e-6
    assert abs(L.b('prepaid_supplier')) < 1e-9 and abs(L.b('inv_transit')) < 1e-9


def test_amendment_up_and_down(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'apparel'
    j, sids = pool_of(w, c, 2)
    q, d = first_quote(proc, ful, fin, L, sids, 300)
    q0 = max(300, q.tiers[0][0])
    po = _place(proc, ful, fin, L, q, d + 1, q0, inspect=False)
    run_until(proc, ful, fin, L, d + 2, lambda tt: po.stage == 'in_production', tmax=40)
    t = max(d + 3, po.start_day)
    ci, u = SUP.split_supplier_id(po.supplier_id)
    up = 10 * q0
    dep0 = po.deposit_paid
    ev = day(proc, ful, fin, L, t, I.Action(po_amendments={po.po_id: up}))
    assert any(e['kind'] == 'po_amended' for e in ev)
    pr = proc._tier_price(proc._std_tiers(c, u, 'custom', t), up)
    assert po.unit_price == pr and abs(po.deposit_paid - 0.3 * round(pr * up, 2)) < 1e-6 and po.deposit_paid > dep0
    # production time redrawn for the new qty from the same po_key
    uu = proc._u(C.Purpose.PRODUCTION, 0, proc._po_key(po), 4)
    base = float(w.cats[c].suppliers.lead_custom[u])
    f = base * (1 + 0.15 * math.log10(up / int(w.cats[c].suppliers.custom_moq[u])))
    lt = max(1, int(round(f * math.exp(0.25 * float(C._ndtri(uu[:1])[0])))))
    dl = int(round(3 + uu[2] * 11)) if uu[1] < 0.25 else 0
    assert po.ready_day == max(po.start_day + lt + dl, t + 1)
    # down: the deposit share of the removed units is forfeited
    dn = q0
    dep1 = po.deposit_paid
    ev = day(proc, ful, fin, L, t + 1, I.Action(po_amendments={po.po_id: dn}))
    if po.stage != 'in_production':
        pytest.skip('production finished before the second amendment')
    assert abs(L.b('deposit_loss') - dep1 * (up - dn) / up) < 1e-6
    assert abs(po.deposit_paid - dep1 * dn / up) < 1e-6
    ev = day(proc, ful, fin, L, t + 2, I.Action(po_amendments={po.po_id: 1}))
    assert any(e['kind'] == 'rejected' and e['what'] == 'po_amendment' for e in ev)
    run_until(proc, ful, fin, L, t + 2, lambda tt: po.stage == 'ready')
    assert abs(po.fob_cash - po.fob_total) < 1e-6                       # balance tops the FOB up exactly


def test_split_express_entries_do_not_save(stubs):
    """R81: two express shipments of one supplier within 7 days pay the customs of the aggregated (formal) entry."""
    costs = []
    for split in (False, True):
        w, L, fin, p, ful, proc = firm()
        c = 'accessories'
        j, sids = pool_of(w, c, 0)
        it = w.cats[c].items
        q, d = first_quote(proc, ful, fin, L, sids, 100, kind='spot')
        price = q.tiers[-1][1]
        qty = max(q.tiers[0][0], int(1600 / max(price, 0.01)))
        # keep each half below the express cap
        while qty * float(it.weight_lb[j]) * 0.4536 > 140 and qty > q.tiers[0][0]:
            qty = int(qty * 0.8)
        a = I.Action(purchase_orders=[I.PurchaseOrder(quote_id=q.quote_id, qty=qty),
                                      I.PurchaseOrder(quote_id=q.quote_id, qty=qty)])
        ev = day(proc, ful, fin, L, d + 1, a)
        pids = [e['po_id'] for e in ev if e['kind'] == 'po_placed']
        assert len(pids) == 2
        t = run_until(proc, ful, fin, L, d + 2, lambda tt: all(proc.pos[x].stage == 'ready' for x in pids))
        value = sum(proc.pos[x].fob_total for x in pids)
        if split:
            day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=[pids[0]], mode='express')]))
            day(proc, ful, fin, L, t + 2, I.Action(bookings=[I.ShipmentBooking(po_ids=[pids[1]], mode='express')]))
        else:
            day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=pids, mode='express')]))
        run_until(proc, ful, fin, L, t + 3, lambda tt: all(proc.pos[x].stage == 'received' for x in pids))
        costs.append((sum(proc.pos[x].customs_fees for x in pids), sum(proc.pos[x].freight for x in pids), value,
                      [e['kind'] for e in proc.entries.values()]))
    (cu0, fr0, v0, k0), (cu1, fr1, v1, k1) = costs
    if v0 > SPEC['informal_max']:
        assert k0 == ['formal'] and k1 == ['formal']
    assert cu1 >= cu0 - 1e-9 and fr1 + cu1 >= fr0 + cu0 - 1e-6


def test_samples_tests_and_raise(stubs):
    w = world_with_pools()
    c = 'toys'
    j, sids = pool_of(w, c, 4)
    for sid in sids:
        ci, u = SUP.split_supplier_id(sid)
        w.cats[c].suppliers.raise_frac[u] = 0.05
    w2, L, fin, p, ful, proc = firm(w=w)
    tid = str(w.cats[c].items.tid[j])
    ev = day(proc, ful, fin, L, 0, I.Action(test_requests=[tid]))
    assert any(e['kind'] == 'rejected' and e['what'] == 'test' for e in ev)    # no sample in hand (D20)
    q, d = first_quote(proc, ful, fin, L, sids, 500, t=1)
    before = list(q.tiers)
    ev = day(proc, ful, fin, L, d + 1, I.Action(samples=[I.SampleOrder(supplier_id=q.supplier_id, tid=tid)]))
    so = [e for e in ev if e['kind'] == 'sample_ordered'][0]
    smp = proc.samples[so['sample_id']]
    assert 100.0 <= smp['price'] <= 300.0 and L.b('samples') > smp['price']
    assert 12 <= smp['arrive_day'] - (d + 1) <= 15 + 3 * 10
    t = run_until(proc, ful, fin, L, d + 2, lambda tt: smp['status'] == 'in_hand')
    if t <= q.valid_until:
        assert all(abs(b - round(a * 1.05, 2)) < 1e-9 for (_, a), (_, b) in zip(before, q.tiers))
    ci, u = SUP.split_supplier_id(q.supplier_id)
    assert proc._std_tiers(c, u, 'custom', t)[0][1] == round(round(float(w.cats[c].suppliers.tier_price[u, 0]), 2) * 1.05, 2)
    ev = day(proc, ful, fin, L, t + 1, I.Action(test_requests=[tid]))
    st = [e for e in ev if e['kind'] == 'test_started'][0]
    assert st['result_day'] == 0 + _bdays(t + 1, 7)
    t2 = run_until(proc, ful, fin, L, t + 2, lambda tt: proc.tested_ok(c, j, tt), tmax=40)
    assert not proc.tested_ok(c, j, t2 + 365) and proc.tested_ok(c, j, t2 + 364)
    assert L.b('testing') in (600.0, 1200.0)


def _bdays(t, n):
    d, left = t, n
    while left:
        d += 1
        if C.weekday(d) < 5:
            left -= 1
    return d


def test_view_has_no_latent_names_and_pipeline(stubs):
    from sim05.interface import LATENT_NAMES
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 5)
    q, d = first_quote(proc, ful, fin, L, sids, 400)
    po = _place(proc, ful, fin, L, q, d + 1, max(400, q.tiers[0][0]), mode='lcl', inspect=True)
    run_until(proc, ful, fin, L, d + 2, lambda tt: po.stage == 'shipped')
    v = proc.view(d + 60)

    def walk(x):
        if isinstance(x, dict):
            for k, val in x.items():
                assert not (isinstance(k, str) and k in LATENT_NAMES), k
                walk(val)
        elif isinstance(x, (list, tuple)):
            for val in x:
                walk(val)
    walk(v)
    pl = proc.pipeline(d + 60)
    assert len(pl) == 1 and abs(pl[0][0] - po.cap) < 1e-9 and pl[0][2] == po.qty and pl[0][3] == 'A'
    assert proc.pipeline(d + 60, unshipped_zero=True)[0][0] == po.cap       # shipped: counts
    assert proc.latest_supplier(c, j) == q.supplier_id and proc.open_units(c)[j] == po.qty



def test_auto_booking_refused_mode_waits_for_manual_booking(stubs):
    w, L, fin, p, ful, proc = firm()
    c = 'toys'
    j, sids = pool_of(w, c, 0)
    it = w.cats[c].items
    q, d = first_quote(proc, ful, fin, L, sids, 2000)
    qty = max(q.tiers[0][0], int(400 / (float(it.weight_lb[j]) * 0.4536)) + 1)      # > 300 kg: express refuses
    po = _place(proc, ful, fin, L, q, d + 1, qty, mode='express')
    evs = []
    t = d + 2
    while po.stage != 'ready':
        evs += day(proc, ful, fin, L, t)
        t += 1
    for k in range(5):
        evs += day(proc, ful, fin, L, t + k)
    rej = [e for e in evs if e['kind'] == 'rejected' and e['what'] == 'auto_booking']
    assert len(rej) == 1 and po.mode is None and po.stage == 'ready'
    ev = day(proc, ful, fin, L, t + 5, I.Action(bookings=[I.ShipmentBooking(po_ids=[po.po_id], mode='lcl')]))
    assert any(e['kind'] == 'shipment_booked' for e in ev) and po.stage == 'shipped' and po.mode == 'lcl'

# ------------------------------------------------------------------------------------------------ integration (real WP1/WP2)
def test_integration_with_real_ledger_finance_paths_logistics():
    """the scripted chain (custom PO -> inspection -> LCL -> customs -> 3PL -> sales) plus a wholesale order, with the
    REAL Ledger, FirmFinance (T10 settlement of the 3PL and wholesale bills), Paths and logistics: the ledger balances
    every day and the landed unit cost equals the hand calculation with the real freight / customs functions."""
    from sim05 import finance as F, ledger as LG, logistics as LOG, paths as P
    from sim05.fulfilment import ThreePL
    from sim05.wholesale import Wholesale
    w = world_with_pools()
    p = P.build_paths(w, -91, 420)
    L = LG.Ledger.open(SPEC['K0'])
    fin = F.FirmFinance(L, w, 0, SPEC['K0'], paths=p)
    ful = ThreePL(w, 0, L, fin, p)
    proc = Procurement(w, 0, L, fin, ful, p)
    ws = Wholesale(w, 0, L, fin, ful, p)
    c = 'accessories'
    j, sids = pool_of(w, c, 2)
    it = w.cats[c].items
    tid = str(it.tid[j])
    ja = int(np.flatnonzero((w.cats['apparel'].items.owner == -1) & w.cats['apparel'].items.two_channel)[0])
    tida = str(w.cats['apparel'].items.tid[ja])
    qty, po, oid = 1000, None, 0
    trailing = dict(revenue_12m=0.0, net_sales_30d=0.0, cash_out_60d=0.0)
    actions = {0: I.Action(threepl=I.ThreePLChoice(provider=1), rfqs=[I.RFQ(tid=tid, qty=qty)]),
               20: I.Action(wholesale_orders=[I.WholesaleOrder(c='apparel', source='cat', lines={tida: 40})])}
    sold = 0
    for t in range(0, 400):
        a = actions.get(t, I.Action())
        if a.threepl is not None:
            ful.choose(a.threepl.provider, a.threepl.start_day, t)
        fin.apply_actions(a, t)
        proc.submit(a, t)
        ws.submit(a, t)
        ev = proc.step(t)
        if po is None:
            qs = [e for e in ev if e['kind'] == 'quote']
            if qs:
                actions[t + 1] = I.Action(purchase_orders=[I.PurchaseOrder(quote_id=qs[0]['quote_id'], qty=qty,
                                                                           mode='lcl', inspect=True)])
                po = 'pending'
        if po == 'pending' and proc.pos:
            po = proc.pos[min(proc.pos)]
        proc.step_logistics(t)
        ws.step(t)
        ful.step(t)
        fin.credit.step(t, trailing['revenue_12m'], trailing['net_sales_30d'])
        if ful.live and ful.inventory.on_hand(c)[j] >= 5:
            orders = []
            for k in range(5):
                oid += 1
                uid = int(C.order_uid('new', 10 ** 7 + oid))
                fin.processor.charge(F.Charge(order_id=uid, day=t, amount=30.0, c=c))
                orders.append(dict(order_id=uid, c=c, j=j, cust=-1, region=k % 4, amount=30.0, shipfee=6.0,
                                   promise_days=6))
            out = ful.ship_orders(t, orders, None)
            fin.processor.note_fulfilled(len(out), t)
            sold += len(out)
        fin.processor.step(t, 6, mca_take=fin.credit.mca_take)
        ful.accrue_storage(t)
        fin.accrue(t)
        r = fin.settle(t, trailing)
        assert r['ledger_gap'] < 0.01 and L.check() < 0.01, (t, r['ledger_gap'])
    assert isinstance(po, PORecord) and po.stage == 'received' and sold > 100
    sh = proc.shipments[po.shipment_id]
    kg = qty * float(it.weight_lb[j]) * 0.45359237
    cbm = qty * float(it.vol_in3[j]) * 1.6387064e-5
    rb = p.at(sh['book_day'])
    fr = LOG.freight('lcl', kg, cbm, fax=rb['fax'], lcl=rb['lcl'], fbx=rb['fbx'])
    duty = po.fob_total * p.tariff(it.hts[j], float(it.duty0[j]), sh['customs_day'])
    fees = LOG.customs_fees('lcl', po.fob_total, duty, n_hts=1, bond='single')[0]
    hand = (po.fob_total + 2 * SPEC['wire_fee'] + SPEC['inspect_fee'] * po.insp_attempts + fr + duty + fees) / qty
    assert abs(po.cap / qty - hand) < 1e-9
    assert ws.orders[1]['status'] == 'delivered'
    assert fin.payables.overdue_total() < 1e-6 and not fin.suspended('threepl', 399)
    assert any(b['top_up'] >= 0 and b['total'] > 0 for b in ful.bills)
    assert abs(L.bal['prepaid_supplier']) < 1e-6 and abs(L.bal['inv_transit']) < 1e-6
    assert abs(L.bal['inv_onhand'] - ful.inventory.value()) < 1e-4


# ------------------------------------------------------------------------------------------------ audit fixes (W2)
def _ready_pos(proc, ful, fin, L, w, specs, t=0):
    """place one custom PO per (c, k, qty) spec with no mode (manual booking later); run until all are ready."""
    pos = []
    for c, k, qty in specs:
        j, sids = pool_of(w, c, k)
        q, d = first_quote(proc, ful, fin, L, sids, qty, t=t)
        pos.append(_place(proc, ful, fin, L, q, d + 1, max(qty, q.tiers[0][0]), inspect=False))
        t = d + 2
    t = run_until(proc, ful, fin, L, t, lambda tt: all(po.stage == 'ready' for po in pos))
    return pos, t


def test_consolidated_booking_is_one_customs_entry(stubs):
    """audit S1 / S4: a booking carrying POs of several suppliers clears as ONE customs entry (s9.3 "合成一票，不论供应商"):
    the per-entry fees are paid once on the aggregate value and allocated to the POs by volume share."""
    w, L, fin, p, ful, proc = firm()
    pos, t = _ready_pos(proc, ful, fin, L, w, [('toys', 0, 300), ('toys', 1, 300), ('apparel', 0, 300)])
    assert len(set(po.supplier_id for po in pos)) == 3
    ev = day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=[po.po_id for po in pos], mode='lcl')]))
    assert any(e['kind'] == 'shipment_booked' for e in ev)
    run_until(proc, ful, fin, L, t + 2, lambda tt: all(po.stage == 'received' for po in pos), tmax=120)
    assert len(proc.entries) == 1
    e = list(proc.entries.values())[0]
    assert sorted(e['supplier_ids']) == sorted(po.supplier_id for po in pos) and len(e['shipment_ids']) == 1
    value = sum(po.fob_total for po in pos)
    duty = sum(po.duty for po in pos)
    nh = len(set(str(w.cats[po.c].items.hts[po.j]) for po in pos))
    one = stub_customs('lcl', value, duty, nh, 'single')[0]
    paid = sum(po.customs_fees for po in pos)
    assert abs(paid - one) < 1e-9 and abs(e['fees'] - one) < 1e-9
    # one entry per supplier (the rev-1 reading) would have paid every per-entry fee three times
    split = sum(stub_customs('lcl', po.fob_total, po.duty, 1, 'single')[0] for po in pos)
    assert split > 2 * one
    # S4: fees by volume share
    cbm = np.array([po.qty * float(w.cats[po.c].items.vol_in3[po.j]) for po in pos])
    assert np.allclose([po.customs_fees for po in pos], one * cbm / cbm.sum(), atol=1e-9)


def test_later_booking_joins_entry_of_shared_supplier(stubs):
    """D45 after audit S1: a later booking of a supplier already in an open entry (within 7 days of its anchor) joins
    that consolidated entry and pays only the fee increment; a booking of another supplier opens its own entry."""
    w, L, fin, p, ful, proc = firm()
    j, sids = pool_of(w, 'toys', 0)
    q, d = first_quote(proc, ful, fin, L, sids, 300)
    ev = day(proc, ful, fin, L, d + 1, I.Action(purchase_orders=[I.PurchaseOrder(quote_id=q.quote_id, qty=max(300, q.tiers[0][0])),
                                                               I.PurchaseOrder(quote_id=q.quote_id, qty=max(300, q.tiers[0][0]))]))
    a, a2 = [proc.pos[e['po_id']] for e in ev if e['kind'] == 'po_placed']
    more, t = _ready_pos(proc, ful, fin, L, w, [('apparel', 0, 300), ('accessories', 0, 300)], t=d + 2)
    b, other = more
    t = run_until(proc, ful, fin, L, t, lambda tt: a.stage == 'ready' and a2.stage == 'ready')
    day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=[a.po_id, b.po_id], mode='air')]))
    day(proc, ful, fin, L, t + 2, I.Action(bookings=[I.ShipmentBooking(po_ids=[a2.po_id], mode='air'),
                                                    I.ShipmentBooking(po_ids=[other.po_id], mode='air')]))
    allp = (a, b, a2, other)
    run_until(proc, ful, fin, L, t + 3, lambda tt: all(po.stage == 'received' for po in allp), tmax=60)
    ent = {po.po_id: next(k for k, e in proc.entries.items() if po.po_id in e['po_ids']) for po in allp}
    assert ent[a2.po_id] == ent[a.po_id] == ent[b.po_id] and ent[other.po_id] != ent[a.po_id]
    assert len(proc.entries) == 2
    hts = lambda xs: len(set(str(w.cats[po.c].items.hts[po.j]) for po in xs))        # noqa: E731
    f_ab = stub_customs('air', a.fob_total + b.fob_total, a.duty + b.duty, hts((a, b)), 'single')[0]
    f_all = stub_customs('air', a.fob_total + b.fob_total + a2.fob_total, a.duty + b.duty + a2.duty,
                         hts((a, b, a2)), 'single')[0]
    c1, c2 = proc.shipments[a.shipment_id]['customs_day'], proc.shipments[a2.shipment_id]['customs_day']
    if c1 <= c2:                                            # the first booking cleared first (or the same day)
        assert abs(a.customs_fees + b.customs_fees - f_ab) < 1e-9
        assert abs(a2.customs_fees - max(0.0, f_all - f_ab)) < 1e-9
    assert abs(a.customs_fees + b.customs_fees + a2.customs_fees - f_all) < 1e-9       # joined: paid once in all
    assert abs(other.customs_fees - stub_customs('air', other.fob_total, other.duty, 1, 'single')[0]) < 1e-9


def test_observation_hides_realised_transit_and_rfq_count(stubs):
    """audit F10 / S7: a booked shipment shows a nominal ETA and its window, not the realised Purpose.FREIGHT draw,
    until the customs day; the realised RFQ quote count is not public."""
    w, L, fin, p, ful, proc = firm()
    pos, t = _ready_pos(proc, ful, fin, L, w, [('toys', 0, 300)])
    po = pos[0]
    ev = day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=[po.po_id], mode='lcl')]))
    bk = [e for e in ev if e['kind'] == 'shipment_booked'][0]
    lo, hi = SPEC['lcl_door_days']
    assert bk['eta'] == t + 1 + int(math.floor((lo + hi) / 2 + 0.5)) and bk['eta_window'] == (t + 1 + lo, t + 1 + hi)
    sh = proc.shipments[po.shipment_id]
    assert bk['eta_window'][0] <= sh['arrive_day'] <= bk['eta_window'][1]
    v = proc.view(t + 2)
    vp = [x for x in v['pos'] if x['po_id'] == po.po_id][0]
    vs = [x for x in v['shipments'] if x['shipment_id'] == po.shipment_id][0]
    assert vp['eta'] == bk['eta'] and vp['eta_window'] == bk['eta_window']
    assert 'arrive_day' not in vs and 'customs_day' not in vs and vs['eta'] == bk['eta']
    run_until(proc, ful, fin, L, t + 2, lambda tt: po.stage == 'at_customs', tmax=80)
    v = proc.view(sh['customs_day'])
    vp = [x for x in v['pos'] if x['po_id'] == po.po_id][0]
    vs = [x for x in v['shipments'] if x['shipment_id'] == po.shipment_id][0]
    assert vp['eta'] == sh['arrive_day'] and vs['arrive_day'] == sh['arrive_day'] and vs['customs_day'] == sh['customs_day']
    # RFQ: the realised Poisson count is internal only
    j, sids = pool_of(w, 'apparel')
    day(proc, ful, fin, L, 400, I.Action(rfqs=[I.RFQ(tid=str(w.cats['apparel'].items.tid[j]), qty=300)]))
    rec = proc.view(400)['rfqs']['recent']
    assert rec and all('n_quotes' not in r and 'received' in r for r in rec) and 'n_quotes' in proc.rfqs[-1]


def test_custom_sample_price_class_by_subcategory(stubs):
    """audit S8: custom samples of T3 puzzles / T4 board games are printed goods ($15-55); other toys $100-300."""
    w = world_with_pools()
    c = 'toys'
    sp = w.cats[c].suppliers
    it = w.cats[c].items
    codes = C.SUBS_OF[c]
    seen = {}
    for sub, rng_ in (('T3', SPEC['sample_printed']), ('T4', SPEC['sample_printed']), ('T1', SPEC['sample_custom_toy'])):
        k = codes.index(sub)
        js = [j for j in sorted(set(sp.item.tolist())) if int(it.sub[j]) == k]
        if not js:
            it.sub[sorted(set(sp.item.tolist()))[len(seen)]] = k             # force a pool template into the subcategory
            js = [j for j in sorted(set(sp.item.tolist())) if int(it.sub[j]) == k]
        j = js[0]
        u = int(np.flatnonzero(sp.item == j)[0])
        w2, L, fin, p, ful, proc = firm(w=w)
        ev = day(proc, ful, fin, L, 0, I.Action(samples=[I.SampleOrder(supplier_id=SUP.supplier_id(CAT_ID[c], u),
                                                                       tid=str(it.tid[j]))]))
        so = [e for e in ev if e['kind'] == 'sample_ordered']
        assert so, ev
        price = proc.samples[so[0]['sample_id']]['price']
        assert rng_[0] <= price <= rng_[1], (sub, price)
        seen[sub] = price
    assert set(seen) == {'T3', 'T4', 'T1'}


def test_bankruptcy_pipeline_zeroes_only_the_deposit(stubs):
    """audit F9 (s10 "破产时未发货订单的供应商定金计为 0", D87): an unshipped PO counts its capitalised cost minus the
    deposit; a shipped PO counts in full."""
    w, L, fin, p, ful, proc = firm()
    pos, t = _ready_pos(proc, ful, fin, L, w, [('toys', 0, 300), ('apparel', 0, 300)])
    a, b = pos
    assert a.balance_paid > 0 and a.stage == 'ready'
    pl = {x[4]: x for x in proc.pipeline(t, unshipped_zero=True)}
    assert abs(pl['toys'][0] - (a.cap - a.deposit_paid)) < 1e-9 and pl['toys'][0] >= a.balance_paid
    assert abs(proc.pipeline(t)[0][0] - a.cap) < 1e-9
    day(proc, ful, fin, L, t + 1, I.Action(bookings=[I.ShipmentBooking(po_ids=[b.po_id], mode='lcl')]))
    pl = {x[4]: x for x in proc.pipeline(t + 1, unshipped_zero=True)}
    assert abs(pl['apparel'][0] - b.cap) < 1e-9                              # shipped: in full
    # a PO awaiting confirmation: only the deposit's payment fee is left
    j, sids = pool_of(w, 'accessories')
    q, d = first_quote(proc, ful, fin, L, sids, 300, t=t + 2)
    po = _place(proc, ful, fin, L, q, d + 1, max(300, q.tiers[0][0]), inspect=False)
    if po.stage == 'requested':
        x = [e for e in proc.pipeline(d + 1, unshipped_zero=True) if e[4] == 'accessories'][0]
        assert abs(x[0] - po.fees) < 1e-9
