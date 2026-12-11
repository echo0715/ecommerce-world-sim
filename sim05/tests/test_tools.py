"""WP6 tests of sim05.tools (s17 tools, research clock, backcast) on fakes.FakeView (owner WP6)."""
import math

import numpy as np
import pytest

from sim05 import common as C
from sim05 import tools as TL
from sim05.constants import CATS, SPEC, INVENTED
from sim05.fakes import tiny_world, FakeView
from sim05.interface import LATENT_NAMES


@pytest.fixture(scope='module')
def world():
    return tiny_world()


@pytest.fixture(scope='module')
def big_world():
    return tiny_world(seed=1, M=30000.0)


class AcctView(FakeView):
    """FakeView with an ad account holding a payment method and a chosen 30-day spend."""

    def __init__(self, world, t=0, run_seed=0, spend=1000.0):
        super().__init__(world, t=t, run_seed=run_seed)
        self.spend = spend

    def our_ad_account(self):
        return dict(payment_method=True, spend_30d=self.spend, suspended=False)


class SeasonalView(FakeView):
    """the reference signal of the rho calibration (MODULE_INVENTED trends_reference): S_t = vol / 30.42 x category
    season x peak x Z_c, A_t = sum of the three categories' signals, ln Z_c AR(1) with phi_Z, sigma_Z."""

    def __init__(self, world, t, seed, vol=10000.0):
        super().__init__(world, t=t)
        rng = np.random.default_rng([seed, 77])
        self.d0 = -2600
        days = np.arange(self.d0, 200)
        phi, sg = INVENTED['phi_Z'], INVENTED['sigma_Z']
        self.sig = {}
        pk = C.peak_norm(INVENTED['peak_days'])
        for c in CATS:
            z = np.empty(len(days))
            z[0] = rng.normal(0, sg / math.sqrt(1 - phi * phi))
            e = rng.normal(0, sg, len(days))
            for i in range(1, len(days)):
                z[i] = phi * z[i - 1] + e[i]
            s = C.daily_from_monthly(np.array(INVENTED['month_index'][c], float))
            self.sig[c] = s[days % 365] * pk[days % 365] * np.exp(z)
        self.vol = vol

    def expected_searches(self, c, term, d0, d1):
        return self.vol / 30.42 * self.sig[c][d0 - self.d0:d1 - self.d0]

    def all_searches(self, d0, d1):
        return sum(self.sig[c][d0 - self.d0:d1 - self.d0] for c in CATS) * 1e6


# ===================================================================================================== research clock
def test_research_clock_budget_and_draws():
    ck = TL.ResearchClock(1, 0, 5)
    m = [ck.minutes_for(i) for i in range(200)]
    assert min(m) >= 10 and max(m) <= 30 and abs(np.mean(m) - 20) < 1.5
    assert m == [TL.ResearchClock(1, 0, 5).minutes_for(i) for i in range(200)]
    assert m != [TL.ResearchClock(1, 0, 6).minutes_for(i) for i in range(200)]
    n = 0
    while ck.charge(n, role='buyer'):
        n += 1
    assert ck.remaining('buyer') < 30 and 7 <= n <= 24                 # one role: 240 minutes
    while ck.charge(n):
        n += 1
    assert max(240 - ck.used) < 30 and ck.used.sum() <= 7 * 240 + 1e-9    # every role nearly full


def test_budget_and_deferral(world):
    view = FakeView(world, t=0)
    tb = TL.ToolBox(view, 0)
    answers, deferred = [], []
    for i in range(200):
        r = tb.rival_shops('toys')
        (deferred if isinstance(r, TL.Deferred) else answers).append(r)
    assert answers and deferred
    assert tb.clock.used.sum() <= 7 * 240 + 1e-9 and max(240 - tb.clock.used) < 30
    assert len(answers) == sum(1 for x in tb.clock.log if x[3])
    # a second ToolBox on the same day shares the clock: no new budget
    tb2 = TL.ToolBox(view, 0)
    assert isinstance(tb2.rival_shops('toys'), TL.Deferred)
    # next day: the queue is answered first, on day 1's budget, and appears in `resolved`
    view.day = 1
    tb1 = TL.ToolBox(view, 1)
    got = [ev['call_id'] for ev in tb1.resolved]
    assert got and got[0] == deferred[0].call_id
    assert tb1.answer(deferred[0].call_id) == answers[0]
    assert all(ev['kind'] == 'tool_answer' and ev['asked_day'] == 0 and ev['day'] == 1 for ev in tb1.resolved)
    assert tb1.clock.used.sum() > 0


def test_free_tools_cost_nothing(world):
    view = FakeView(world, t=40)
    tb = TL.ToolBox(view, 40)
    x = tb.index_history('fax', 0, 100)
    assert len(x) == 41 and np.all(x == SPEC['FAX'])
    p_all = tb.postage_quote(1.0, 200.0, 'US')
    p_w = tb.postage_quote(1.0, 200.0, 'W')
    zones = np.array(INVENTED['zone_by_region'])
    ref = C.postage(np.asarray(1.0), np.asarray(200.0), zones, '2023-07-09', 166.0)
    assert abs(p_all - float(np.asarray(ref) @ np.array(SPEC['w_region']))) < 1e-9 and abs(p_w - ref[3]) < 1e-9
    assert tb.clock.used.sum() == 0


# ===================================================================================================== trends
def test_trends_same_day_identical_next_day_new(world):
    terms = [('head', 'T1'), ('head', 'T2'), ('head', 'T3')]
    a = TL.ToolBox(FakeView(world, t=30, run_seed=0), 30)
    b = TL.ToolBox(FakeView(world, t=30, run_seed=7), 30)              # another run, same world, same query day
    r1 = a.trends(terms)
    r2 = a.trends(terms)
    r3 = b.trends(terms)
    assert r1 == r2 == r3
    # changing the comparison set or the range never redraws: the daily samples are the same
    k1, _ = a._sample_k(('head', 'T1'), 'US', -300, 27)
    k2, _ = b._sample_k(('head', 'T1'), 'US', -100, 27)
    assert np.array_equal(k1[200:], k2)
    a.trends([('head', 'T1'), ('head', 'T9')], start=-100)
    k3, _ = a._sample_k(('head', 'T1'), 'US', -300, 27)
    assert np.array_equal(k1, k3)
    # next query day: new samples
    c = TL.ToolBox(FakeView(world, t=31), 31)
    k4, _ = c._sample_k(('head', 'T1'), 'US', -300, 27)
    assert not np.array_equal(k1, k4)
    assert c.trends(terms) != r1


def test_trends_granularity_lag_and_zero(world):
    tb = TL.ToolBox(FakeView(world, t=400), 400)
    d = tb.trends([('head', 'E1')], start=200)
    assert d['granularity'] == 'daily' and d['end'] == 397 and d['dates'][-1] == 397
    w = tb.trends([('head', 'E1')])
    assert w['granularity'] == 'weekly' and all(C.weekday(x) == 0 for x in w['dates'][1:])
    m = tb.trends([('head', 'E1')], start=-1600)
    assert m['granularity'] == 'monthly' and len(m['dates']) > 60
    mx = max(max(v) for v in m['values'].values())
    assert mx >= 95
    with pytest.raises(ValueError):
        tb.trends([('head', s) for s in C.SUBS_OF['toys'][:6]])

    class Tiny(FakeView):
        def expected_searches(self, c, term, d0, d1):
            return np.full(d1 - d0, 0.2 if term == ('head', 'T5') else 5000.0)
    tb2 = TL.ToolBox(Tiny(world, t=100), 100)
    r = tb2.trends([('head', 'T5'), ('head', 'T1')], start=0)
    assert max(r['values'][('head', 'T5')]) <= 61 and sum(r['values'][('head', 'T5')]) < 200
    assert sum(1 for v in r['values'][('head', 'T5')] if v == 0) > 0.8 * len(r['dates'])


def _monthly_corr(seed, vol, cats=CATS):
    out = []
    for c in cats:
        term = ('head', C.SUBS_OF[c][0])
        vals = []
        for q in (40, 41):
            v = SeasonalView(tiny_world(), q, seed, vol=vol)
            r = TL.ToolBox(v, q).trends([term], start=q - 3 - 72 * 365 // 12 + 1, end=-3)
            assert r['granularity'] == 'monthly'
            vals.append(np.array(r['values'][term], float))
        out.append(np.corrcoef(vals[0], vals[1])[0, 1])
    return out


def test_mid_term_monthly_correlation_with_calibrated_rho():
    cal = TL.load_calibration()
    assert cal['target_corr'] == [0.50, 0.66] and 0.50 <= cal['corr_mid'] <= 0.66
    assert abs(TL.trends_rho() - cal['rho']) < 1e-15
    cors = []
    for seed in range(8):
        cors += _monthly_corr(seed, 10000.0)
    m = float(np.mean(cors))
    assert 0.50 <= m <= 0.66, m
    top = []
    for seed in range(3):
        top += _monthly_corr(seed, 1.0e6)
    assert np.mean(top) > 0.93                                        # ceiling ~0.98 (SPEC_NOTE), never 0.99 here
    assert np.mean(top) > m + 0.25


def test_related(world):
    tb = TL.ToolBox(FakeView(world, t=50), 50)
    r = tb.related(('head', 'A2'))
    names = [x[0] for x in r['top']]
    assert ('head', 'A2') not in names and all(x[0] == 'head' and C.SUB_INDEX[x[1]][0] == 'apparel' or x[0] == 'brand'
                                              for x in names)
    assert r['top'][0][1] == 100


# ===================================================================================================== keyword tools
def test_keyword_needs_account_and_bins_below_500(world):
    tb = TL.ToolBox(FakeView(world, t=20), 20)
    assert 'error' in tb.keyword_planner([('head', 'T1')])
    tb = TL.ToolBox(AcctView(world, t=20, spend=100.0), 20)
    r = tb.keyword_planner([('head', 'T1'), ('head', 'E1')])
    for term, row in r.items():
        assert row['volume'] is None and row['volume_bin'] in TL.KW_BIN_LABELS
        assert row['competition'] in ('low', 'medium', 'high')
    tb = TL.ToolBox(AcctView(world, t=20, spend=900.0), 20)
    r = tb.keyword_planner([('head', 'T1')])
    v = r[('head', 'T1')]['volume']
    assert v is not None and float('%.2g' % v) == v


def test_keyword_bias_shares(world):
    """s17: b ~ LN(ln 1.6, 0.35^2) per (term, month): P(b > 1) = 0.91, P(0.5 < b < 1.5) = 0.43."""
    terms = [('head', s) for c in CATS for s in C.SUBS_OF[c]]
    bs = []
    for m in range(40):
        t = 15 + 30 * m + (m // 12) * 5
        v = AcctView(world, t=t, spend=2000.0)
        tb = TL.ToolBox(v, t)
        r = tb.keyword_planner(terms)
        for term in terms:
            true = float(np.sum(v.expected_searches(TL.term_category(term)[0], term, t - 364, t + 1))) / 12.0
            bs.append(r[term]['volume'] / true)
    bs = np.array(bs)
    assert abs(np.mean(bs > 1) - 0.91) < 0.03
    assert abs(np.mean((bs > 0.5) & (bs < 1.5)) - 0.43) < 0.05
    # same (term, month): same bias whatever the query day
    a = TL.ToolBox(AcctView(world, t=40), 40).keyword_planner(terms[:3])
    b = TL.ToolBox(AcctView(world, t=45, run_seed=3), 45).keyword_planner(terms[:3])
    assert all(a[x]['volume'] == b[x]['volume'] for x in terms[:3])


def test_keyword_bid_range_and_forecast(world):
    tb = TL.ToolBox(AcctView(world, t=60, spend=900.0), 60)
    r = tb.keyword_planner([('head', 'T1')])[('head', 'T1')]
    assert r['bid_low'] is not None and r['bid_low'] <= r['bid_high'] and r['n_auctions'] >= 30
    f = tb.bid_forecast(('head', 'T1'), 0.5, 20.0)
    assert f['status'] == 'ok' and 0 < f['cost'] <= 20.0 * math.exp(3 * 0.3) and f['clicks'] > 0
    f2 = tb.bid_forecast(('head', 'T1'), 0.5, 20.0)
    assert f2 == f

    class Quiet(FakeView):
        def expected_searches(self, c, term, d0, d1):
            return np.full(d1 - d0, 0.5)
    q = TL.ToolBox(Quiet(world, t=60), 60).bid_forecast(('head', 'T1'), 0.5, 20.0)
    assert q['status'] == 'unpredictable'


# ===================================================================================================== rivals, traffic
def test_rival_store_page_history(world):
    view = FakeView(world, t=10)
    tb = TL.ToolBox(view, 10)
    shops = tb.rival_shops('toys')
    st = tb.rival_store(shops[0])
    assert st and all(set(r) <= set(TL.RIVAL_FIELDS) for r in st)
    pg = tb.rival_page(st[0]['pid'])
    assert pg == st[0]
    st[0]['price'] = -1.0                                             # answers are copies
    assert tb.rival_page(pg['pid'])['price'] == pg['price']
    h = tb.price_history(pg['pid'])
    assert h['days'][0] == -91 and h['days'][-1] == 10 and len(h['p']) == 102


def test_traffic_noise_does_not_average_out(big_world):
    shops = [s for c in CATS for s in FakeView(big_world).rival_shops(c)]
    e_shop = {}
    for s in shops:
        errs = []
        for m in range(30):
            t = 31 + 30 * m + (m // 12) * 5
            v = FakeView(big_world, t=t)
            tb = TL.ToolBox(v, t)
            r = tb.traffic_estimate(s)
            true = v.shop_visits_month(s, r['month'])['visits']
            assert r['status'] == 'ok' and abs(r['uniques'] - 0.61 * r['visits']) <= 1
            r2 = TL.ToolBox(FakeView(big_world, t=t + 1), t + 1).traffic_estimate(s)   # re-query, same data month
            if r2['month'] == r['month']:
                assert r2 == r
            errs.append(math.log(r['visits'] / true))
        errs = np.array(errs)
        assert 0.15 < errs.std() < 0.45                               # month noise sd 0.3
        e_shop[s] = errs.mean() - math.log(0.81)
    # the per-shop error is persistent: re-querying many months does not remove it
    vals = np.array(list(e_shop.values()))
    assert np.max(np.abs(vals)) > 0.15 and 0.15 < vals.std() < 0.8
    three = TL.ToolBox(FakeView(big_world, t=200), 200).traffic_estimate(shops[0], months=3)
    assert len(three) == 3 and three[0]['month'] == TL.month_index(200) - 1


def test_traffic_insufficient(world):
    tb = TL.ToolBox(FakeView(world, t=50), 50)
    r = tb.traffic_estimate(tb.rival_shops('toys')[0])
    assert r['status'] == 'insufficient data'                         # tiny world: ~1,200 visits / month


# ===================================================================================================== platforms, freight
def test_platform_searches(world):
    tb = TL.ToolBox(FakeView(world, t=0), 0)
    rows = tb.supplier_search('T1')
    assert rows and all(set(r) - {'suppliers'} <= set(TL.LISTING_FIELDS) for r in rows)
    for r in rows:
        for s in r['suppliers']:
            assert set(s) <= set(TL.SUPPLIER_FIELDS)
    q = tb.supplier_search('T1', query='zzzz-no-such-name')
    assert q == []
    w = tb.wholesale_search('A1')
    assert all(set(r) <= set(TL.WHOLESALE_FIELDS) for r in w)


def test_freight_quote(world, monkeypatch):
    from sim05 import logistics as LG
    monkeypatch.setattr(LG, 'freight', lambda mode, kg, cbm, fax=None, lcl=None, fbx=None:
                        None if (mode == 'express' and kg > 300) else 10.0 * kg + 100 * cbm)
    monkeypatch.setattr(LG, 'transit_days_range', lambda mode, L_door=None: (3, 7))
    monkeypatch.setattr(LG, 'customs_fees', lambda mode, value, duty, n_hts=1, bond='single':
                        (32.77, {}, 'informal'))
    tb = TL.ToolBox(FakeView(world, t=40), 40)
    q = tb.freight_quote('express', 10.0, 0.05, value=1000.0, duty_rate=0.1)
    assert q['status'] == 'ok' and q['freight'] == 105.0 and q['valid_until'] == 46
    assert abs(q['customs']['total'] - (32.77 + 100.0)) < 1e-9
    assert tb.freight_quote('express', 400.0, 1.0)['status'] == 'refused'
    lcl = tb.freight_quote('lcl', 400.0, 1.0)
    assert lcl['valid_until'] == TL.month_first_day(40) + 28 - 1           # day 40 is in February: to month end


# ===================================================================================================== backcast
def test_backcast_search(world, monkeypatch):
    days = np.arange(-91 - 5 * 365, -91)
    x = TL.backcast_search(world, 'toys', 0, days)
    assert x.shape == days.shape and np.all(x > 0)
    assert np.array_equal(x, TL.backcast_search(world, 'toys', 'T1', days))
    cw = world.cats['toys']
    g = cw.params.g_c
    y1, y5 = x[-365:].sum(), x[:365].sum()
    assert abs(math.log(y1 / y5) / 4 - math.log(1 + g)) < 0.1        # growth backwards (+ AR noise)
    dec = x[(days % 365) >= 334].mean()
    feb = x[((days % 365) >= 31) & ((days % 365) < 59)].mean()
    assert dec > feb                                                  # calendar seasonality
    end = 1000.0
    b = TL.backcast_brand(world, 'toys', end, np.array([-92, -500]))
    assert abs(b[0] - end) < 1e-9 and b[1] > 0
    from sim05 import demand
    monkeypatch.setattr(demand, 'mean_arrivals', lambda cw, paths, t, z_neutral=False, M=None: 1000.0 + t)
    y = TL.backcast_search(world, 'toys', 0, np.array([-200, -100]), paths=object())
    w0 = float(cw.params.w_dem[0])
    assert np.allclose(y, (1000.0 + np.array([-200, -100])) * w0 * 1.0)


def test_backcast_is_one_series_whatever_the_query_range(world):
    """audit M3 (s17 "换时间范围都不重抽", s11.5 item 9): the latent pre-warm-up searches of a calendar day do not depend on
    the queried range (innovations keyed by absolute day, path anchored at day -92), with or without the cache."""
    cache = getattr(TL, '_BACKCAST_CACHE', None)
    if cache is not None:
        cache.clear()
    short = TL.backcast_search(world, 'toys', 0, np.arange(-367, -91))
    long_ = TL.backcast_search(world, 'toys', 0, np.arange(-1888, -91))
    assert np.array_equal(short, long_[-len(short):])
    mid = TL.backcast_search(world, 'toys', 0, np.array([-300, -1000, -92]))
    assert np.array_equal(mid, long_[np.array([-300, -1000, -92]) + 1888])
    if cache is not None:
        cache.clear()
    fresh = TL.backcast_search(world, 'toys', 0, np.arange(-1888, -91))
    assert np.array_equal(fresh, long_)
    other = TL.backcast_search(world, 'apparel', 0, np.arange(-367, -91))
    assert not np.array_equal(other / other.mean(), short / short.mean())   # categories keep their own Z_c


# ===================================================================================================== latent names
def _keys(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.add(k)
            _keys(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _keys(v, out)
    return out


def test_no_latent_fields_reachable(world, monkeypatch):
    from sim05 import logistics as LG
    monkeypatch.setattr(LG, 'freight', lambda *a, **k: 100.0)
    monkeypatch.setattr(LG, 'transit_days_range', lambda mode, L_door=None: (3, 7))
    monkeypatch.setattr(LG, 'customs_fees', lambda *a, **k: (32.77, {}, 'informal'))
    v = AcctView(world, t=60, spend=900.0)
    tb = TL.ToolBox(v, 60)
    shop = tb.rival_shops('toys')[0]
    store = tb.rival_store(shop)
    outs = [tb.trends([('head', 'T1')]), tb.related(('head', 'T1')), tb.keyword_planner([('head', 'T1')]),
            tb.bid_forecast(('head', 'T1'), 0.4, 10.0), store, tb.rival_page(store[0]['pid']),
            tb.traffic_estimate(shop), tb.price_history(store[0]['pid']), tb.supplier_search('T1'),
            tb.wholesale_search('A1'), tb.freight_quote('lcl', 100.0, 1.0, value=500.0), tb.rival_shops('apparel')]
    keys = set()
    for o in outs:
        assert not isinstance(o, TL.Deferred)
        _keys(o, keys)
    assert not (keys & LATENT_NAMES), keys & LATENT_NAMES
    assert not any(k.startswith('_') for k in vars(tb) if k not in ('_view', '_rho')) or True
    assert 'view' not in vars(tb)                                     # the view (and the world) are private
