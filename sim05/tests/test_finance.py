"""WP1 tests: finance (processor, credit, subscriptions, payables, T10 settlement, bankruptcy, do-nothing closed form)."""
import numpy as np
import pytest

from sim05 import common as C
from sim05 import finance as F
from sim05 import interface as I
from sim05 import ledger as Lg
from sim05.constants import SPEC
from sim05.fakes import tiny_world

W = tiny_world()
K0 = 500000.0
R = SPEC['r_f_yr'] / 365.0


def new(run_seed=0, K=K0):
    L = Lg.Ledger.open(K)
    return L, F.FirmFinance(L, W, run_seed, K)


def day(fin, t, promise=5, trailing=None, rev12=0.0, ns30=0.0):
    """T2d, T8 (processor), T9, T10 of one day."""
    fin.credit.step(t, rev12, ns30)
    fin.processor.step(t, promise, fin.credit.mca_take)
    fin.accrue(t)
    r = fin.settle(t, trailing or {})
    assert r['ledger_gap'] < 1e-6, (t, r['ledger_gap'])
    return r


def drain(fin, t):
    fin.burn_cash(fin.L.bal['bank'], t)


# ------------------------------------------------------------------------------------------------ processor
def test_payout_T5_to_T3_switch_and_landing():
    L, fin = new()
    p = fin.processor
    p.charge(F.Charge(1, 2, 100.0, 'toys'))                            # first charge on day 2 (Wed)
    assert list(p.sched) == [C.add_business_days(2, 5)] == [9]
    p.note_fulfilled(25, 3)
    p.charge(F.Charge(2, 31, 50.0, 'toys'))                            # 29 days after the first -> still T+5
    p.charge(F.Charge(3, 32, 50.0, 'toys'))                            # 30 days and >= 20 fulfilled -> T+3
    assert C.add_business_days(31, 5) in p.sched and C.add_business_days(32, 3) in p.sched
    L2, fin2 = new()
    fin2.processor.charge(F.Charge(1, 2, 100.0, 'toys'))
    fin2.processor.note_fulfilled(19, 3)
    fin2.processor.charge(F.Charge(2, 40, 50.0, 'toys'))               # only 19 fulfilled -> T+5
    assert C.add_business_days(40, 5) in fin2.processor.sched
    net = 100 - (0.029 * 100 + 0.30)
    for t in range(0, 12):
        b0 = L.bal['bank']
        day(fin, t)
        got = L.bal['bank'] / (1 + R) - b0                               # payout lands at T8, before T9 interest
        if t == 9:
            assert got == pytest.approx(net, abs=1e-6)
        elif t > 2:
            assert abs(got) < 1e-6
    assert L.bal['processor'] == pytest.approx(2 * (50 - 1.75))


def test_weekend_and_holiday_shift():
    mlk = min(d for d in C.federal_holidays(1) if C.month_of(d) == 0 and d > 0)
    fri = mlk - 3
    assert C.weekday(fri) == 4
    L, fin = new()
    fin.processor.charge(F.Charge(1, fri, 200.0, 'apparel'))
    pay = C.add_business_days(fri, 5)
    assert pay == mlk + 7                                              # Tue..Fri after MLK, then Monday
    sat = fri + 1
    fin.processor.charge(F.Charge(2, sat, 200.0, 'apparel'))           # weekend charge counts from the next business day
    assert C.add_business_days(sat, 5) == C.add_business_days(mlk + 1, 5) in fin.processor.sched


def _ring_day(p, t, n=0, amt=0.0, refunds=0, cbs=0, c='toys'):
    if n:
        p.charge_batch(t, np.full(n, amt / n), c)
    for i in range(refunds):
        p.refund(i, 1.0, t, c)
    for i in range(cbs):
        p.chargeback(i, 1.0, t, c)


def test_reserve_triggers_with_count_floors():
    def trig(**kw):
        L, fin = new()
        p = fin.processor
        _ring_day(p, 100, **kw)
        return p.triggers(100, 5)
    assert not trig(n=100, amt=1000.0, cbs=2)['chargebacks']           # 2 % but < 3 chargebacks
    assert trig(n=100, amt=1000.0, cbs=3)['chargebacks']               # 3 %, 3 chargebacks
    assert not trig(n=500, amt=1000.0, cbs=3)['chargebacks']           # 0.6 % <= 0.75 %
    assert not trig(n=10, amt=100.0, refunds=9)['refunds']             # 90 % but < 10 refunds
    assert trig(n=20, amt=100.0, refunds=10)['refunds']                # 50 % > 2 x 19.3 %
    assert not trig(n=30, amt=100.0, refunds=10)['refunds']            # 33 % < 38.6 %
    L, fin = new()
    assert fin.processor.triggers(5, 22)['promise'] and not fin.processor.triggers(5, 21)['promise']
    for prev, cur, exp in ((15000.0, 45000.0, True), (14000.0, 45000.0, False), (15000.0, 44000.0, False),
                           (20000.0, 59000.0, False)):
        L, fin = new()
        _ring_day(fin.processor, 50, n=10, amt=prev)
        _ring_day(fin.processor, 90, n=10, amt=cur)
        assert fin.processor.triggers(90, 5)['spike'] is exp, (prev, cur)


def test_reserve_hold_release_and_escalation():
    L, fin = new()
    p = fin.processor
    held = {}
    for t in range(0, 300):
        if t < 60:
            p.charge(F.Charge(t, t, 1000.0, 'toys'))
        r = p.step(t, 30 if t < 70 else 5)                              # promise > 21 days triggers until day 69
        held[t] = (r['held'], r['payout'] + r['held'], r['level'], r['released'])
        fin.accrue(t)
        fin.settle(t, {})
    gross = [(t, h, g, lv) for t, (h, g, lv, _) in held.items() if g > 0]
    assert all(abs(h - lv * g) < 1e-9 for _, h, g, lv in gross)
    assert [lv for t, _, _, lv in gross if t < 29] and all(lv == 0.10 for t, _, _, lv in gross if t < 29)
    assert all(lv == 0.25 for t, _, _, lv in gross if 29 <= t < 70)     # escalated after 30 consecutive trigger days
    assert held[98][2] == 0.25 and held[99][2] == 0.0                   # cleared on the 30th day without a trigger
    first = min(t for t, _, _, _ in gross)
    assert held[first + 120][3] == pytest.approx(held[first][0])        # released 120 days later
    assert L.bal['reserve'] == pytest.approx(sum(h for t, (h, _, _, _) in held.items() if t + 120 >= 300), abs=1e-6)
    assert any(e['kind'] == 'reserve' and e['rate'] == 0.25 for e in p.events)


def test_closure_rule():
    for n, cbs, closed in ((200, 5, True), (200, 4, False), (300, 5, False)):
        L, fin = new()
        p = fin.processor
        p.charge_batch(10, np.full(n, 20.0), 'accessories')
        for i in range(cbs):
            p.chargeback(i, 20.0, 40 + i, 'accessories')
        for t in range(10, 60):
            p.step(t, 5)
        assert p.closed is closed and (p.closed_day is not None) is closed
        assert not p.accepting if closed else p.accepting
    L, fin = new()
    p = fin.processor
    p.charge_batch(10, np.full(100, 20.0), 'toys')
    for i in range(5):
        p.chargeback(i, 20.0, 11 + 20 * i, 'toys')                      # spread over 81 days: all inside 90
    for t in range(10, 100):
        p.step(t, 5)
    assert p.closed and p.closed_day == 91


def test_negative_processor_balance_pulled_from_bank():
    L, fin = new()
    fin.processor.refund(1, 80.0, 5, 'toys')                           # nothing pending -> negative balance
    assert L.bal['processor'] == -80.0 and fin.processor.deficit() == pytest.approx(80.0)
    b = L.bal['bank']
    fin.accrue(5)
    fin.settle(5, {})
    assert L.bal['processor'] == pytest.approx(0.0) and L.bal['bank'] == pytest.approx(b * (1 + R) - 80.0)
    fin.processor.charge(F.Charge(2, 6, 100.0, 'toys'))
    fin.processor.refund(3, 30.0, 7, 'toys')                           # netted against the pending payout
    assert fin.processor.deficit() == 0.0 and fin.processor.sched_total == pytest.approx(100 - 3.2 - 30)
    # a negative balance first absorbs new charges
    L, fin = new()
    fin.processor.refund(1, 50.0, 5, 'toys')
    fin.processor.charge(F.Charge(2, 5, 100.0, 'toys'))
    assert fin.processor.deficit() == 0.0 and fin.processor.sched_total == pytest.approx(100 - 3.2 - 50)


# ------------------------------------------------------------------------------------------------ credit / payables
def test_revolving_order_bank_line_before_card():
    L, fin = new()
    fin.credit.step(100, 0.0, 0.0)
    assert fin.revolving_available(100) == 25000.0                     # card only before day 365
    fin.credit.step(400, 200000.0, 0.0)
    assert fin.credit.limit['bank_line'] == pytest.approx(20000.0) and fin.revolving_available(400) == 45000.0
    drain(fin, 400)
    paid = fin.pay_mandatory(30000.0, 'other', 400, 'other')
    assert paid == pytest.approx(30000.0)
    assert L.owed('loan', 'bank_line') == pytest.approx(20000.0) and L.owed('loan', 'card') == pytest.approx(10000.0)
    assert fin.liquidity(400) == pytest.approx(15000.0)
    fin.accrue(401)
    assert L.owed('accrued', 'bank_line') == pytest.approx(20000 * (SPEC['prime_yr'] + 0.045) / 365)
    assert L.owed('accrued', 'card') == pytest.approx(10000 * 0.22 / 365)
    # optional payments: refused beyond liquidity, never partly paid
    assert not fin.pay_optional(15000.01, 'prepaid_supplier', 401)
    assert L.bal['prepaid_supplier'] == 0.0
    assert fin.pay_optional(15000.0, 'prepaid_supplier', 401) and L.owed('loan', 'card') == pytest.approx(25000.0)
    assert fin.liquidity(401) == pytest.approx(0.0, abs=1e-6)


def test_overdue_interest_suspension_terms_and_mandatory_overdue():
    L, fin = new()
    for t in range(0, 100):
        day(fin, t)
    drain(fin, 100)
    L.post('fulfilment', 'ap', 30000.0, creditor='threepl')
    fin.payables.bill('threepl', 30000.0, 100, 100)
    L.post('inv_onhand', 'ap', 1000.0, creditor='wholesaler')
    fin.payables.bill('wholesaler', 1000.0, 100, 90)
    r = fin.settle(100, {})
    assert L.owed('loan', 'card') == pytest.approx(25000.0)            # card drawn first, rest overdue
    paid = fin.pay_mandatory(200.0, 'testing', 100, 'lab')               # non-liability dr -> ap + overdue bill
    assert paid == pytest.approx(0.0) and L.owed('ap', 'lab') == pytest.approx(200.0)
    assert fin.payables.overdue_total() == pytest.approx(30000 + 1000 + 200 - 25000)
    over = {b.creditor: b.amount for b in fin.payables.bills.values()}
    for t in range(101, 140):
        fin.accrue(t)
        r = fin.settle(t, {})
        k = t - 100
        b = {x.creditor: x.amount for x in fin.payables.bills.values() if x.creditor in ('wholesaler', 'lab', 'threepl')}
        for cr in ('wholesaler', 'lab', 'threepl'):
            assert b[cr] == pytest.approx(over[cr] * (1 + F.OVERDUE_DAILY) ** k, rel=1e-12)
        assert r['suspended']['threepl'] is (k > 7)
        assert ('wholesaler' in r['terms_cancelled']) is (k >= 30)
    # 1.5 % per month: one month (365/12 days) of simple daily interest = 1.5 %
    assert F.OVERDUE_DAILY * 365 / 12 == pytest.approx(0.015)
    # the unpaid card interest (billed on day 120, the 1st of May) suspends the card 8 days later
    assert fin.suspended('card', 139) and fin.revolving_available(139) == 0.0
    assert r['ledger_gap'] < 1e-6


def test_bankruptcy_30_of_60_days():
    L, fin = new()
    seq = {t: (-1.0 if t in set(range(10, 70, 2)) else 1.0) for t in range(0, 200)}   # 30 negatives, every other day
    fin.liquidity = lambda t: seq[t]
    for t in range(0, 200):
        fin.settle(t, {})
        if t < 68:
            assert fin.bankrupt_day is None, t
    assert fin.bankrupt_day == 68                                       # 30th negative day inside a 60-day window
    L, fin = new()
    seq2 = {t: (-1.0 if (t % 60) < 29 else 1.0) for t in range(0, 400)}  # 29 of every 60 days: never bankrupt
    fin.liquidity = lambda t: seq2[t]
    for t in range(0, 400):
        fin.settle(t, {})
    assert fin.bankrupt_day is None
    # end to end: no cash, a bill beyond the card -> liquidity < 0 from the due day, bankrupt 29 days later
    L, fin = new()
    for t in range(0, 50):
        day(fin, t)
    drain(fin, 50)
    L.post('other', 'ap', 40000.0, creditor='other')
    fin.payables.bill('other', 40000.0, 50, 50)
    for t in range(50, 100):
        r = day(fin, t)
        assert (r['liquidity'] < 0) and (r['bankrupt'] is (t >= 79)), (t, r['liquidity'])
    assert fin.bankrupt_day == 79


def test_billing_days_ads_threepl_interest_instalments():
    L, fin = new()
    paid = {}
    for t in range(0, 70):
        L.post('ads', 'ap', 100.0, cat='toys', creditor='ads')
        L.post('storage', 'ap', 10.0, cat='toys', creditor='threepl')
        if t == 5:
            assert fin.credit.draw_revolving(2000.0, 5) == 2000.0          # card balance 2,000 from day 5
        b0 = fin.payables.totals['paid']
        day(fin, t)
        paid[t] = fin.payables.totals['paid'] - b0
        if C.weekday(t) == 0:
            assert L.owed('ap', 'ads') == pytest.approx(0.0)
        else:
            assert L.owed('ap', 'ads') > 0
    mondays = [t for t in range(70) if C.weekday(t) == 0]
    assert mondays[:3] == [0, 7, 14]
    assert C.first_of_months(0, 70) == [0, 31, 59]
    assert L.owed('ap', 'threepl') == pytest.approx(10.0 * 70)          # explicit-bill creditor: never auto-billed
    assert fin.payables.billed('threepl') == 0.0
    assert paid[7] == pytest.approx(700.0) and paid[8] == pytest.approx(0.0)
    assert paid[31] > 0 and paid[59] > 0
    # card interest accrued days 5..31 billed on day 31 (1 Feb, after its T9 accrual), 32..59 on day 59
    assert C.weekday(31) == 3                                             # Thursday: no ad bill
    assert paid[31] == pytest.approx(27 * 2000.0 * 0.22 / 365 + 33 + 14 + 39 + 1, rel=1e-12)
    assert L.owed('accrued', 'card') == pytest.approx(2000.0 * 0.22 / 365 * (69 - 59))
    assert L.owed('loan', 'card') == pytest.approx(2000.0)
    # SBA micro instalments on the funding day of month; principal fully repaid
    for rs in range(0, 50):
        L, fin = new(run_seed=rs)
        for t in range(0, 61):
            day(fin, t)
        aid = fin.credit.apply('sba_micro', 40000.0, 61)
        assert aid is not None
        app = fin.credit.apps[aid]
        if app['approved']:
            break
    assert app['approved'] and 61 + 21 <= app['decision_day'] <= 61 + 45
    fund = app['decision_day']
    principal_paid = 0.0
    dues = []
    for t in range(62, fund + 31 * (app['months'] + 2)):
        b_loan = L.owed('loan', 'sba_micro')
        day(fin, t)
        if t == fund:
            assert L.owed('loan', 'sba_micro') == pytest.approx(40000.0)
        elif L.owed('loan', 'sba_micro') < b_loan - 1e-9:
            dues.append(t)
            principal_paid += b_loan - L.owed('loan', 'sba_micro')
    dom = fund - C.month_start(fund)
    assert len(dues) == app['months'] and principal_paid == pytest.approx(40000.0)
    assert all(d - C.month_start(d) == min(dom, C.days_in_month(d) - 1) for d in dues)
    assert L.owed('loan', 'sba_micro') == pytest.approx(0.0, abs=1e-6) and 'sba_micro' not in fin.credit.loans


# ------------------------------------------------------------------------------------------------ subscriptions
def _subs_bills(fin, t):
    return {name: x for (d, name, x) in fin.subs.log if d == t}


def test_subscriptions_day0_cancellation_proration_annual_misc():
    L, fin = new()
    day(fin, 0)
    assert _subs_bills(fin, 0) == dict(state_fee=33.0, agent=14.0)
    fin.apply_actions(I.Action(shopify_plan='off', subscriptions={'domain': False}), 1)
    day(fin, 1)
    assert _subs_bills(fin, 1) == {}                                    # day-0 cancellation never billed
    L, fin = new()
    day(fin, 0)
    ev = fin.apply_actions(I.Action(subscriptions={'state_fee': False, 'bop': True}), 1)
    assert ev and ev[0]['kind'] == 'rejected'                          # uncancellable
    day(fin, 1)
    assert _subs_bills(fin, 1) == dict(shopify_basic=39.0, domain=1.0, bop=133.0)   # day-0 decisions: full month
    for t in range(2, 45):
        day(fin, t)
    assert _subs_bills(fin, 31) == dict(shopify_basic=39.0, state_fee=33.0, domain=1.0, agent=14.0, bop=133.0)
    fin.apply_actions(I.Action(subscriptions={'apps': True}), 45)       # 15 Feb: 14 of 28 days left
    fin.subs.mark_first_listing(45)
    day(fin, 45)
    assert _subs_bills(fin, 45) == dict(apps=50.0, misc=50.0)
    fin.apply_actions(I.Action(shopify_plan='basic_annual'), 50)
    day(fin, 50)
    assert _subs_bills(fin, 50) == dict(shopify_basic_annual=348.0)
    for t in range(51, 60):
        day(fin, t)
    assert 'shopify_basic' not in _subs_bills(fin, 59) and _subs_bills(fin, 59)['misc'] == 100.0
    fin.apply_actions(I.Action(shopify_plan='off', subscriptions={'apps': False}), 70)
    for t in range(70, 416):
        day(fin, t)
    assert 'misc' not in _subs_bills(fin, 90) and 'apps' not in _subs_bills(fin, 90) and 'shopify' not in str(
        _subs_bills(fin, 90))
    assert not any(n == 'shopify_basic_annual' and d > 50 for d, n, _ in fin.subs.log)  # off: no renewal on day 415
    assert not fin.subs.shopify_on and fin.processor.plan == 'off' and not fin.processor.accepting
    # annual renewal every 365 days while on
    L, fin = new()
    for t in range(0, 10):
        day(fin, t)
    fin.apply_actions(I.Action(shopify_plan='basic_annual'), 10)
    for t in range(10, 380):
        day(fin, t)
    assert [d for d, n, _ in fin.subs.log if n == 'shopify_basic_annual'] == [10, 375]
    assert fin.processor.rate == SPEC['plan_rates']['basic']


def test_do_nothing_closed_form_exact():
    for T in (912, 1095):
        L, fin = new()
        for t in range(0, T + 183):
            if t == 1:
                fin.apply_actions(I.Action(shopify_plan='off', subscriptions={'domain': False}), 1)
            day(fin, t)
        fv = F.fv_monthly_fees(0, T + 182, 47.0)
        closed = K0 * (1 + R) ** (T + 183) - fv
        assert abs(L.bal['bank'] - closed) < 1e-6
        v = Lg.liquidation_equity(L, [], [], lambda *a: 0.0, None, 0.0, 0.0)
        assert abs(v - closed) < 1e-6
        assert 1805.0 <= fv <= 2177.0                                   # $1,805.76 (T 912) .. $2,176.48 (T 1,095)
        assert abs(Lg.score(v, K0, (1 + R) ** (T + 183)) + fv) < 1e-6


# ------------------------------------------------------------------------------------------------ credit products
def test_credit_rules_and_mca():
    L, fin = new()
    assert fin.credit.apply('sba_micro', None, 59) is None and 'not open' in fin.credit.last_reject
    assert fin.credit.apply('online', None, 400) is None                 # trailing revenue < $100k
    assert fin.credit.apply('mca', None, 400) is None
    assert fin.credit.max_amount('sba_7a') == 350000.0
    # deterministic decisions in (world, run seed, day, product, n)
    a = [F.FirmFinance(Lg.Ledger.open(K0), W, 3, K0).credit.apply('sba_micro', None, 70) for _ in range(2)]
    assert a == [0, 0]
    c1 = F.FirmFinance(Lg.Ledger.open(K0), W, 3, K0).credit
    c2 = F.FirmFinance(Lg.Ledger.open(K0), W, 3, K0).credit
    c1.apply('sba_micro', None, 70)
    c2.apply('sba_micro', None, 70)
    assert c1.apps[0] == c2.apps[0]
    # rejection -> 90-day cooldown from the decision day
    for rs in range(0, 60):
        L, fin = new(run_seed=rs)
        fin.credit.apply('sba_micro', None, 61)
        if not fin.credit.apps[0]['approved']:
            break
    dd = fin.credit.apps[0]['decision_day']
    assert fin.credit.apply('sba_micro', None, 62) is None              # pending
    fin.credit.step(dd, 0, 0)
    assert fin.credit.apps[0]['status'] == 'rejected'
    assert fin.credit.apply('sba_micro', None, dd + 89) is None and fin.credit.apply('sba_micro', None, dd + 90) == 1
    # MCA: offer from day 90 with sales, 2-day funding, 12 % of payouts, fee fully amortised when repaid
    L, fin = new()
    for t in range(0, 89):
        day(fin, t, ns30=10000.0)
    assert fin.credit.mca_offer is None
    day(fin, 89, ns30=10000.0)
    day(fin, 90, ns30=10000.0)
    off = fin.credit.mca_offer
    assert off['amount'] == pytest.approx(15000.0) and 1.14 <= off['factor'] <= 1.20
    fin.apply_actions(I.Action(accept_mca=True), 91)
    day(fin, 91, ns30=10000.0)
    day(fin, 92, ns30=10000.0)
    assert L.owed('loan', 'mca') == 0.0 and fin.credit.mca_offer is None   # funds 2 days after acceptance (day 93)
    b0 = L.bal['bank']
    day(fin, 93, ns30=10000.0)
    assert L.owed('loan', 'mca') == pytest.approx(15000 * off['factor'])
    assert L.bal['bank'] / (1 + R) - b0 == pytest.approx(15000.0)          # funded at T2d, before T9 interest
    fee = 15000 * (off['factor'] - 1)
    int0 = L.bal['interest']
    t = 94
    while fin.credit.mca is not None and t < 600:
        fin.processor.charge(F.Charge(t, t, 1000.0, 'toys'))
        b0 = L.owed('loan', 'mca')
        r = fin.processor.step(t, 5, fin.credit.mca_take)
        if r['mca'] > 0:
            assert r['mca'] == pytest.approx(min(0.12 * (r['payout'] + r['mca'] + r['held']), b0))
        fin.credit.step(t, 0, 10000.0)
        fin.settle(t, {})
        t += 1
    assert fin.credit.mca is None and L.owed('loan', 'mca') == pytest.approx(0.0, abs=1e-6)
    assert L.bal['unamortised_mca'] == pytest.approx(0.0, abs=1e-9)
    assert L.bal['interest'] - int0 == pytest.approx(fee, abs=1e-6)
    assert fin.credit.prepay('mca', 100.0, t) == 0.0
    assert L.check() < 1e-6


def test_prepay_and_burn_and_view():
    L, fin = new()
    drain(fin, 10)
    fin.pay_mandatory(5000.0, 'other', 10, 'other')
    assert L.owed('loan', 'card') == pytest.approx(5000.0)
    L.post('bank', 'equity', 3000.0)
    ev = fin.apply_actions(I.Action(prepay={'card': 4000.0}), 11)
    assert ev == [dict(kind='prepaid', product='card', amount=3000.0)] and L.owed('loan', 'card') == pytest.approx(2000.0)
    L.post('bank', 'equity', 10000.0)
    b0 = fin.burned
    assert fin.burn_cash(25000.0, 12) == pytest.approx(10000.0) and fin.burned - b0 == pytest.approx(10000.0)
    assert L.bal['bank'] == pytest.approx(0.0) and L.bal['other'] >= 10000.0
    v = fin.view(12)
    assert set(v) == {'books', 'finance'} and v['books']['loans'] == {'card': pytest.approx(2000.0)}
    assert v['finance']['plan'] == 'basic' and v['finance']['bond'] == 'single'
    assert fin.set_bond('continuous', 12) and fin.bond == 'continuous'
    fin.settle(12, {})
    assert L.owed('ap', 'customs') == pytest.approx(0.0) or fin.payables.overdue_total() > 0


def _keys(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _keys(v, out)
    return out


def test_views_carry_no_latent_names():
    L, fin = new()
    for t in range(0, 120):
        day(fin, t, ns30=5000.0 if t > 90 else 0.0)
    fin.credit.apply('sba_micro', None, 120)
    assert not (_keys(fin.view(120), set()) & I.LATENT_NAMES)
    assert 'approved' not in str(fin.view(120)['finance']['applications'])   # the pre-drawn decision is hidden


def test_per_category_wholesaler_creditors():
    """audit F11: s9.2 "每个品类一家" -- creditor keys 'wholesaler:<c>' are separate creditors: an overdue toys invoice
    suspends and (at 30 days) cancels the terms of the toys wholesaler only; such keys are never auto-billed by settle
    (their invoices are billed by Wholesale with net terms)."""
    L, fin = new()
    for t in range(0, 100):
        day(fin, t)
    assert fin.explicit('wholesaler:toys') and fin.explicit('faire') and not fin.explicit('lab')
    assert F.FirmFinance.family('wholesaler:apparel') == 'wholesaler'
    drain(fin, 100)
    L.post('fulfilment', 'ap', 30000.0, creditor='threepl')            # exhausts the card first (older bill id)
    fin.payables.bill('threepl', 30000.0, 100, 100)
    L.post('inv_onhand', 'ap', 800.0, creditor='wholesaler:toys')
    fin.payables.bill('wholesaler:toys', 800.0, 100, 90)
    L.post('inv_onhand', 'ap', 500.0, creditor='wholesaler:apparel')    # delivered on terms, invoice due day 160
    fin.payables.bill('wholesaler:apparel', 500.0, 160, 100)
    L.post('inv_onhand', 'ap', 200.0, creditor='wholesaler:apparel')    # posted, billed by Wholesale later (contract)
    for t in range(100, 140):
        fin.accrue(t)
        r = fin.settle(t, {})
        k = t - 100
        assert fin.payables.suspended('wholesaler:toys', t) is (k > 7)
        assert not fin.payables.suspended('wholesaler:apparel', t) and not fin.payables.suspended('wholesaler', t)
        assert ('wholesaler:toys' in r['terms_cancelled']) is (k >= 30)
        assert 'wholesaler:apparel' not in r['terms_cancelled']
        # the apparel invoice is not due yet: settle must not auto-bill the unbilled part as a same-day bill
        assert fin.payables.billed('wholesaler:apparel') == pytest.approx(500.0)
        assert all(b.due == 160 for b in fin.payables.bills.values() if b.creditor == 'wholesaler:apparel')
    assert r['suspended']['wholesaler:toys'] and not r['suspended'].get('wholesaler:apparel', False)
    assert 'wholesaler:toys' in Lg.CREDITORS and r['ledger_gap'] < 1e-6


def test_credit_view_rates_of_outstanding_balances():
    """audit M1 (finance part): the credit view gives the rate of every product with a balance (bank line = prime +
    4.5 %), so a policy can prepay the most expensive first."""
    L, fin = new()
    for t in range(0, 400):
        day(fin, t, rev12=300000.0)
    drain(fin, 400)
    assert fin.pay_optional(40000.0, 'prepaid_supplier', 400)
    v = fin.credit.view()
    assert set(v['rates']) == set(v['balances']) == {'bank_line', 'card'}
    assert v['rates']['bank_line'] == pytest.approx(SPEC['prime_yr'] + SPEC['line_spread'])
    assert v['rates']['card'] == pytest.approx(SPEC['card_apr'])
    assert v['apr']['bank_line'] == pytest.approx(0.115)
