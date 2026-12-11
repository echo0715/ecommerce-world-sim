"""WP1 tests: aftersales (returns, refunds, chargebacks, stars, reviews, tickets, uid-keyed draws)."""
import copy
import math

import numpy as np
import pytest

from sim05 import aftersales as A
from sim05 import common as C
from sim05 import finance as F
from sim05 import ledger as Lg
from sim05.constants import SPEC, INVENTED
from sim05.fakes import tiny_world

W = tiny_world()
K0 = 500000.0


class StubFulfilment:
    """records receive_return calls (fulfilment.ThreePL is WP3's)."""

    def __init__(self):
        self.calls = []

    def receive_return(self, c, j, resellable, unit_cost, t, qty=1, order_id=None, channel=None):
        """same signature as fulfilment.ThreePL.receive_return (AfterSales passes the lot's channel when known)."""
        self.calls.append((c, j, resellable, unit_cost, t))


def setup(run_seed=0, **kw):
    L = Lg.Ledger.open(K0)
    fin = F.FirmFinance(L, W, run_seed, K0)
    ful = StubFulfilment()
    a = A.AfterSales(W, run_seed, L, fin.processor, ful, fin, **kw)
    m = {c: copy.deepcopy(W.warm[c]) for c in W.cats}
    for c in m:
        m[c].ours.n = 64
    return L, fin, ful, a, m


def own(c):
    return np.flatnonzero(W.cats[c].items.owner == -1)


def orders(t, n, c='toys', ci=0, k=0, late=0.0, theta=0.03, cust=True, amount=None, fast=False, dd=None, **kw):
    js = own(c)[np.arange(n) % len(own(c))]
    uid = C.order_uid('new', C.shopper_ids(t, ci, k, 0, n))
    P = W.cats[c].items.P_ref
    return [A.Delivered(order_id=int(uid[i]), day=t, c=c, j=int(js[i]), cust=(i % 64) if cust else -1,
                        amount=float(P[js[i]] if amount is None else amount), shipfee=0.0,
                        late_days=float(late[i] if np.ndim(late) else late), fast_promise=fast, lot_defect_rate=theta,
                        return_postage=5.0, deliver_day=dd, **kw) for i in range(n)]


def charge(fin, ods):
    for o in ods:
        fin.processor.charge(F.Charge(o.order_id, o.day, o.amount, o.c))
        fin.L.post('deferred_rev', 'revenue', o.amount, cat=o.c)


def run(fin, a, m, t0, t1):
    out = []
    for t in range(t0, t1):
        out.append(a.step(t, m))
        fin.processor.step(t, 5, fin.credit.mca_take)
        fin.accrue(t)
        r = fin.settle(t, {})
        assert r['ledger_gap'] < 1e-6
    return out


# ------------------------------------------------------------------------------------------------ formulas
def test_formulas():
    I = INVENTED
    z = -1.5 + I['rho_late'] * 1 + I['rho_def'] * 0 + I['rho_fast'] * 1 + 0.3 * 0.6
    assert A.return_prob(-1.5, 0.3, 1, 0, 1, 0.6) == pytest.approx(1 / (1 + math.exp(-z)))
    assert np.allclose(A.return_prob(-1.5, 0.3, [0, 1], [1, 0], 0, 0.5),
                       1 / (1 + np.exp(-(np.array([-1.5 + 2.5, -1.5 + 0.5]) + 0.15))))
    pcb = 0.8
    want = 1 - (1 - 1.6e-4) * (1 - 0.8) * (1 - I['pi_inr']) * (1 - I['pi_ign'])
    assert A.chargeback_prob(True, 8, True, pcb) == pytest.approx(want)
    assert A.chargeback_prob(False, 7, False, pcb) == pytest.approx(1.6e-4)
    assert A.chargeback_prob(False, 7.5, False, pcb) == pytest.approx(1 - (1 - 1.6e-4) * (1 - I['pi_inr']))
    thr = I['star_thr']
    assert list(A.stars_from_satisfaction([-3, -2.0, -1.5, -0.5, 0.0, 5], thr)) == [1, 2, 3, 4, 5, 5]
    assert A.speed_mult(0) == 1.0 and A.speed_mult(3) == pytest.approx(math.exp(-0.09))
    assert A.speed_mult(25) == pytest.approx(math.exp(-0.3))
    # star pmf sums to one and expected stars agree with Monte Carlo of the satisfaction rule
    q = np.array([-0.5, 0.0, 0.6])
    pmf = A.star_pmf(q, 0.1, 2.5, theta_def=0.05)
    assert np.allclose(pmf.sum(-1), 1.0) and np.all(pmf >= -1e-12)
    rng = np.random.default_rng(1)
    n = 400000
    late = rng.random(n) < 0.1
    de = rng.random(n) < 0.05
    pt = np.minimum(1, I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * de)
    tk = rng.random(n) < pt
    for i, qq in enumerate(q):
        sat = qq - I['tau_late'] * 2.5 / 3 * late - I['tau_def'] * de + I['tau_cs'] * tk + rng.standard_normal(n)
        assert A.stars_from_satisfaction(sat, thr).mean() == pytest.approx(
            A.expected_stars(q, 0.1, 2.5, theta_def=0.05)[i], abs=0.01)


def test_rating_recursion_equals_direct_sum():
    rng = np.random.default_rng(5)
    T, n = 400, 7
    counts = rng.poisson(0.3, (T, n)).astype(float)
    stars = counts * rng.integers(1, 6, (T, n))
    w, ws = np.zeros(n), np.zeros(n)
    for t in range(T):
        w, ws = A.rating_update(w, ws, counts[t], stars[t])
    age = (T - 1 - np.arange(T))[:, None]
    dw = (counts * np.exp(-age / 180.0)).sum(0)
    dws = (stars * np.exp(-age / 180.0)).sum(0)
    assert np.allclose(w, dw, rtol=1e-12) and np.allclose(ws, dws, rtol=1e-12)
    assert A.rating_eff(0.0, 0.0) == pytest.approx(4.0)
    assert A.rating_eff(10.0, 50.0) == pytest.approx((40 + 50) / 20)


# ------------------------------------------------------------------------------------------------ uid-keyed draws
def test_extra_order_does_not_change_other_draws():
    L, fin, ful, a, m = setup()
    base = orders(10, 200)
    extra = orders(10, 201)                                             # one more shopper (local index 200)
    D1 = a.draws(10, [o.order_id for o in base], 'toys', [o.j for o in base], [0.0] * 200, [0.0] * 200, [0.03] * 200,
                 [0.5] * 200)
    ids2 = [o.order_id for o in extra][::-1]                            # also reorder the batch
    D2 = a.draws(10, ids2, 'toys', [o.j for o in extra][::-1], [0.0] * 201, [0.0] * 201, [0.03] * 201, [0.5] * 201)
    pos = {u: i for i, u in enumerate(ids2)}
    for k in D1:
        assert np.array_equal(np.asarray(D1[k]), np.asarray(D2[k])[[pos[o.order_id] for o in base]]), k
    # a different purchase day with the same uid gets different draws; another run seed too
    D3 = a.draws(11, [o.order_id for o in base], 'toys', [o.j for o in base], [0.0] * 200, [0.0] * 200, [0.03] * 200,
                 [0.5] * 200)
    assert not np.array_equal(D1['noise'], D3['noise'])
    L, fin, ful, b, m = setup(run_seed=1)
    D4 = b.draws(10, [o.order_id for o in base], 'toys', [o.j for o in base], [0.0] * 200, [0.0] * 200, [0.03] * 200,
                 [0.5] * 200)
    assert not np.array_equal(D1['noise'], D4['noise'])
    # end to end: the outcome of every common order is identical with and without the extra order
    res = []
    for ods in (base, extra):
        L, fin, ful, a, m = setup()
        charge(fin, ods)
        a.on_delivered(ods, 12)
        run(fin, a, m, 12, 60)
        res.append({r[1]: (r[3], r[7]) for r in a.returns_log})
    assert all(res[1][k] == v for k, v in res[0].items())


# ------------------------------------------------------------------------------------------------ flows
def test_refund_is_amount_paid_and_logistic_return_rate():
    L, fin, ful, a, m = setup()
    n = 4000
    ods = orders(20, n, late=np.where(np.arange(n) % 4 == 0, 3.0, 0.0), theta=0.05)
    charge(fin, ods)
    proc0 = fin.processor.totals['refunded']
    sr0 = L.bal['sales_returns']
    a.on_delivered(ods, 25)
    out = run(fin, a, m, 25, 70)
    refunded = sum(o['refunded'] for o in out)
    req = a.totals['requests']
    log = a.returns_log
    assert req == len(log) == a.totals['refunds'] and all(r[7] == 'refunded' for r in log)
    amt = {o.order_id: o.amount for o in ods}
    assert refunded == pytest.approx(sum(amt[r[1]] for r in log))     # full amount paid (p + shipfee)
    assert L.bal['sales_returns'] - sr0 == pytest.approx(refunded)
    assert fin.processor.totals['refunded'] - proc0 == pytest.approx(refunded)
    assert L.bal['payment_fees'] == pytest.approx(sum(0.029 * o.amount + 0.30 for o in ods))   # fees not refunded
    # empirical return share = mean model probability (binomial s.e.)
    cp = W.cats['toys'].params
    lt = np.array([o.late_days > 0 for o in ods], float)
    p = (0.95 * A.return_prob(cp.rho0, cp.rho_pol, lt, 0, 0, 0.5) + 0.05 * A.return_prob(cp.rho0, cp.rho_pol, lt, 1, 0, 0.5))
    se = math.sqrt((p * (1 - p)).sum()) / n
    assert abs(req / n - p.mean()) < 4 * se
    # lags inside ret_lag, labels and 3PL returns booked
    assert all(INVENTED['ret_lag'][0] <= r[3] - 25 <= INVENTED['ret_lag'][1] for r in log)
    assert len(ful.calls) == req and L.pl_cat['toys']['fulfilment'] == pytest.approx(5.0 * req)
    # return labels are billed to the 3PL (one bill per day, due on the next first of a month) and paid then
    assert L.owed('ap', 'threepl') == pytest.approx(fin.payables.billed('threepl'))
    assert all(b.due in C.first_of_months(0, 200) for b in fin.payables.bills.values() if b.creditor == 'threepl')
    assert fin.payables.totals['paid'] >= 5.0 * sum(1 for r in log if r[3] < 59) - 1e-6
    res = np.array([c[2] for c in ful.calls])
    p1 = A.return_prob(cp.rho0, cp.rho_pol, lt, 1, 0, 0.5)
    p0 = A.return_prob(cp.rho0, cp.rho_pol, lt, 0, 0, 0.5)
    def_share = (0.05 * p1).sum() / (0.05 * p1 + 0.95 * p0).sum()       # defectives return more often (rho_def)
    want = (1 - def_share) * (1 - SPEC['noresale_share'])
    assert abs(res.mean() - want) < 4 * math.sqrt(want * (1 - want) / len(res))


def test_refuse_no_repeats_and_chargebacks():
    L, fin, ful, a, m = setup()
    a.set_rules(return_rule='refuse_all', ticket_rule='ignore')
    n = 3000
    ods = orders(30, n, late=np.where(np.arange(n) % 2 == 0, 9.0, 0.0))
    charge(fin, ods)
    a.on_delivered(ods, 35)
    out = run(fin, a, m, 35, 100)
    refused = [r for r in a.returns_log if r[7] == 'refused']
    assert refused and len(refused) == a.totals['refused'] and a.totals['refunds'] == 0
    cust = {o.order_id: o.cust for o in ods}
    nr = m['toys'].ours.no_repeat
    assert all(nr[cust[r[1]]] for r in refused)                        # refused -> never repeats
    # chargeback share of refused orders ~ the s6 formula with pi_cb_refuse (late half and ignored tickets mixed)
    cbs = a.totals['chargebacks']
    assert cbs == sum(o['chargebacks'] for o in out)
    assert fin.processor.totals['chargebacks'] == cbs
    assert L.bal['chargebacks'] == pytest.approx(a.totals['cb_amount'])
    assert fin.processor.totals['cb_loss'] == pytest.approx(a.totals['cb_amount'])
    lo_amt, hi_amt = min(o.amount for o in ods), max(o.amount for o in ods)
    per = (a.totals['cb_amount'] - SPEC['cb_fee'] * cbs) / cbs           # each chargeback = amount paid + $15
    assert lo_amt - 1e-9 <= per <= hi_amt + 1e-9
    pr = len(refused)
    lo = pr * A.chargeback_prob(True, 0, False, 0.8)
    assert cbs >= 0.95 * lo                                             # every refused order has p >= 0.8
    assert a.pending_chargebacks(99) == pytest.approx(0.0, abs=1e-6)
    # liquidity side: pending chargebacks are counted between filing and debit
    L, fin, ful, b, m = setup()
    b.set_rules(return_rule='refuse_all')
    charge(fin, ods[:500])
    b.on_delivered(ods[:500], 35)
    run(fin, b, m, 35, 58)
    assert b.pending_chargebacks(57) > 0


def test_reviews_written_into_market_and_ring():
    L, fin, ful, a, m = setup()
    it = m['toys'].items
    total = 0
    for t in range(0, 400):
        if t < 380:
            ods = orders(t, 60, k=t % 9)
            charge(fin, ods)
            a.on_delivered(ods, t)
        before = it.nrev_total.copy()
        cnt = a.step(t, m)
        total += cnt['reviews']
        idx = own('toys')
        assert np.allclose(it.nrev365[idx], it.nrev_ring[:, idx].sum(0))
        assert np.all(it.nrev_total[idx] >= before[idx])
        riv = W.cats['toys'].items.owner > 0
        assert np.array_equal(it.nrev_total[riv], W.warm['toys'].items.nrev_total[riv])   # rivals untouched
    idx = own('toys')
    assert total == a.totals['reviews'] == int(it.nrev_total[idx].sum()) > 0
    assert int(it.nrev365[idx].sum()) == sum(1 for r in a.reviews_log if r[0] > 399 - 365)
    # rate sums equal the direct exponentially weighted sums over the review log
    tid = list(W.cats['toys'].items.tid)
    w = np.zeros(it.n)
    ws = np.zeros(it.n)
    for (d, c, t_, st) in a.reviews_log:
        j = tid.index(t_)
        w[j] += math.exp(-(399 - d) / 180.0)
        ws[j] += st * math.exp(-(399 - d) / 180.0)
    assert np.allclose(it.rate_w[idx], w[idx], rtol=1e-10) and np.allclose(it.rate_ws[idx], ws[idx], rtol=1e-10)
    # review share ~ q_rev of the reviewed items
    assert 0.5 < total / (380 * 60) / W.cats['toys'].items.q_rev[idx].mean() < 1.6


def test_expected_refunds_model_probability_and_manual_rule():
    L, fin, ful, a, m = setup()
    a.set_rules(return_rule='manual')
    ods = orders(40, 500, late=2.0, theta=0.04, fast=True)
    charge(fin, ods)
    a.on_delivered(ods, 40, leniency=0.7)
    cp = W.cats['toys'].params
    p = 0.96 * A.return_prob(cp.rho0, cp.rho_pol, 1, 0, 1, 0.7) + 0.04 * A.return_prob(cp.rho0, cp.rho_pol, 1, 1, 1, 0.7)
    assert a.expected_refunds(40) == pytest.approx(p * sum(o.amount for o in ods))
    assert a.expected_refunds(71) == 0.0                                 # delivered more than 30 days ago
    run(fin, a, m, 40, 45)
    opened = sorted(a.open_requests)
    if opened:
        assert a.expected_refunds(44) == pytest.approx(
            p * sum(o.amount for o in ods) - p * sum(a.open_requests[r].amount for r in opened)
            + sum(a.open_requests[r].amount for r in opened))
    run(fin, a, m, 45, 50)
    rid = sorted(a.open_requests)
    a.set_rules(decisions={rid[0]: False, rid[1]: True})
    run(fin, a, m, 50, 51)
    st = {r[0]: r[7] for r in a.returns_log}
    assert st[rid[0]] == 'refused' and st[rid[1]] == 'refunded'
    run(fin, a, m, 51, 75)                                               # undecided requests approved after 7 days
    assert not a.open_requests and all(r[7] in ('refunded', 'refused') for r in a.returns_log)
    assert sum(1 for r in a.returns_log if r[7] == 'refused') == 1


def test_cancel_late_and_queued_delivery():
    L, fin, ful, a, m = setup()
    ods = orders(50, 40)
    charge(fin, ods)
    d0 = L.bal['deferred_rev']
    a.cancel([o.order_id for o in ods[:10]], 51, orders=ods[:10])
    assert L.bal['deferred_rev'] - d0 == pytest.approx(sum(o.amount for o in ods[:10]))
    assert a.totals['cancelled'] == 10
    mult0 = m['toys'].ours.mult.copy()
    a.step(51, m)
    c0 = ods[0].cust
    assert m['toys'].ours.mult[c0] == pytest.approx(mult0[c0] * math.exp(-0.03 * 10))
    # orders registered at ship time are delivered on their deliver_day; late deliveries slow the customer
    late = orders(52, 20, k=1, late=3.0, dd=56)
    a.on_delivered(late, 52)
    assert a.expected_refunds(52) > 0                                    # counted from shipment
    for t in range(52, 56):
        assert a.step(t, m)['delivered'] == 0
    mult1 = m['toys'].ours.mult.copy()
    cnt = a.step(56, m)
    assert cnt['delivered'] == 20 and cnt['late'] == 20
    cu = sorted(set(o.cust for o in late))
    k = {c: sum(1 for o in late if o.cust == c) for c in cu}
    assert all(m['toys'].ours.mult[c] == pytest.approx(mult1[c] * math.exp(-0.09) ** k[c]) for c in cu)
    v = a.view(56)
    assert set(v) >= {'returns', 'reviews', 'tickets', 'return_rule'}


def test_view_carries_no_latent_names():
    from sim05 import interface as I
    L, fin, ful, a, m = setup()
    ods = orders(5, 300)
    charge(fin, ods)
    a.on_delivered(ods, 5)
    run(fin, a, m, 5, 40)
    keys = set()
    v = a.view(39)
    for k, x in v.items():
        keys.add(k)
        if isinstance(x, dict):
            keys |= set(x)
    assert not (keys & I.LATENT_NAMES)


class KwFulfilment:
    """records the keyword arguments of receive_return (fulfilment.ThreePL signature incl. the S3 defect flag)."""

    def __init__(self):
        self.calls = []

    def receive_return(self, c, j, resellable, unit_cost, t, qty=1, order_id=None, channel=None, defective=False,
                       lot_defect_rate=None):
        self.calls.append(dict(c=c, j=j, resellable=resellable, unit_cost=unit_cost, t=t, order_id=order_id,
                               channel=channel, defective=defective, lot_defect_rate=lot_defect_rate))


def test_defect_flag_and_lot_rate_reach_fulfilment():
    """audit S3: AfterSales tells fulfilment whether a returned unit was defective (and the shipped lot's defect rate),
    so wholesale defectives can be exchanged at no loss (s9.2); defectives are never resellable."""
    L = Lg.Ledger.open(K0)
    fin = F.FirmFinance(L, W, 0, K0)
    ful = KwFulfilment()
    a = A.AfterSales(W, 0, L, fin.processor, ful, fin)
    m = {c: copy.deepcopy(W.warm[c]) for c in W.cats}
    for c in m:
        m[c].ours.n = 64
    ods = orders(20, 3000, theta=0.3, unit_cost=4.0, channel='B')
    charge(fin, ods)
    a.on_delivered(ods, 25)
    run(fin, a, m, 25, 70)
    assert ful.calls and len(ful.calls) == a.totals['refunds']
    by = {o.order_id: o for o in ods}
    dfl = [x for x in ful.calls if x['defective']]
    assert dfl and all(not x['resellable'] for x in dfl)
    assert all(x['channel'] == 'B' and x['lot_defect_rate'] == 0.3 and x['order_id'] in by for x in ful.calls)
    # defectives return more often (rho_def): their share among returns exceeds the lot defect rate
    assert len(dfl) / len(ful.calls) > 0.3


def test_b_defectives_cost_nothing_end_to_end():
    """audit S3 with the real ThreePL: approved returns of B units book no inventory_loss for defectives; A units do."""
    from sim05.fulfilment import ThreePL, Lot
    losses = {}
    for ch in ('A', 'B'):
        L = Lg.Ledger.open(K0)
        fin = F.FirmFinance(L, W, 0, K0)
        ful = ThreePL(W, 0, L, fin, None, payables=fin.payables)
        a = A.AfterSales(W, 0, L, fin.processor, ful, fin)
        m = {c: copy.deepcopy(W.warm[c]) for c in W.cats}
        for c in m:
            m[c].ours.n = 64
        ods = orders(20, 2000, theta=1.0, unit_cost=4.0, channel=ch)
        L.post('inv_onhand', 'bank', 4.0 * 2000)
        L.post('cogs', 'inv_onhand', 4.0 * 2000, cat='toys')               # the units were shipped (COGS at lot cost)
        charge(fin, ods)
        a.on_delivered(ods, 25)
        run(fin, a, m, 25, 70)
        n = a.totals['refunds']
        assert n > 100
        losses[ch] = L.bal['inventory_loss']
        if ch == 'B':
            assert losses[ch] == pytest.approx(0.0) and ful.stats['b_exchanged'] == n
            assert ful.inventory.on_hand('toys').sum() == n
            assert all(x.channel == 'B' and x.defect_rate == 1.0 for x in ful.inventory.lots('toys'))
        else:
            assert losses[ch] == pytest.approx(4.0 * n) and ful.inventory.on_hand('toys').sum() == 0
        assert L.check() < 1e-6
