"""WP4 tests of sim05.ads: v0.4 Auction parity, sampled vs expected auction outcomes, throttles (own and shared brand
term), brand-term zero increment, G from expected impressions, Zd with DELTA_Z_DAY, rival bid solve, quality ramp,
learning period, 7-day attribution, keyword statistics."""
import math

import numpy as np
import pytest

from sim05 import ads as A
from sim05 import common as C
from sim05 import fakes
from sim05.constants import DELTA_Z_DAY, INVENTED, SPEC


class StubPaths:
    """minimal paths.Paths stand-in (WP1's Paths is built elsewhere): constant indices."""

    def __init__(self, d0=-200, d1=1500, cpc=1.0, cpi=1.0, cats=('toys', 'apparel', 'accessories')):
        n = d1 - d0
        self.d0, self.d1 = d0, d1
        self.s = dict(cpi=np.full(n, cpi), X=np.ones(n), cpc_index=np.full(n, cpc))
        self.cat = {c: dict(Z=np.ones(n), demand_mult=np.ones(n)) for c in cats}

    def ix(self, t):
        return int(min(max(t - self.d0, 0), self.d1 - self.d0 - 1))


# ------------------------------------------------------------------------------------------------ Auction
def test_auction_parity_with_v04():
    import sim_v04 as v
    mu, sg, kb = math.log(0.5), 0.5, 2.0
    worst = 0.0
    for q in (0.8, 1.0, 2.5, 0.4):
        a4 = v.Auction(mu, sg, q, kb, 0.06, 0.7, 0.05)
        a5 = A.Auction(mu, sg, kb, 0.06, 0.7, 0.05)
        a5.sig_q = 0.0                                       # D104: the s2 GSP (no quality noise) is the v0.4 one
        for bid in (0.02, 0.1, 0.3, 0.6, 1.5, 5.0, 25.0):
            s4 = a4.stats(bid * q, 1.0)
            s5 = a5.term_stats(np.array([bid * q]), np.array([q]), 1.0)
            worst = max(worst, np.abs(s5['pslot'][0] - s4['Pk']).max(), np.abs(s5['ecpc'][0] - s4['cpc']).max(),
                        abs(s5['spend'][0] - s4['sps']), abs(s5['click'][0] - s4['cps']))
            # reach_w carries the quality (D36: ctr_slot / ctr1); v0.4 used d^(slot-1) only
            if q <= 1.0:
                worst = max(worst, abs(s5['reach_w'][0] / q - s4['reach_w']))
    assert worst < 1e-12


def test_term_stats_batch_axes_and_competitors():
    a = A.Auction(math.log(0.5), 0.5, 2.0, 0.06, 0.7, 0.05)
    sc = np.array([[0.5, 0.6, 0.4], [0.9, 0.2, 0.3]])
    q = np.ones_like(sc)
    st = a.term_stats(sc, q, 1.0, part=np.array([[1.0, 0.5, 1.0], [1.0, 1.0, 0.3]]))
    st0 = a.term_stats(sc[0], q[0], 1.0, part=np.array([1.0, 0.5, 1.0]))
    assert st['pslot'].shape == (2, 3, 4) and np.allclose(st['pslot'][0], st0['pslot'], atol=1e-14)
    # a higher modelled competitor pushes the bidder down: slot-1 probability falls
    alone = a.term_stats(np.array([0.5]), np.array([1.0]))['pslot'][0, 0]
    assert st0['pslot'][0, 0] < alone
    assert np.all(st['pslot'].sum(-1) <= 1 + 1e-12)


def _sample_many(a, sc, ql, pa, N, seed=7, groups=None):
    ids = np.arange(N, dtype=np.uint64)
    ks = [C._key(seed, r) for r in range(9)]
    h = [C._h64(ids, k) for k in ks]
    return a.sample([h[0], h[1]], h[2], [h[3], h[4], h[5], h[6]], h[7], sc, ql, pa, groups=groups)


def test_sampled_auction_matches_term_stats():
    a = A.Auction(math.log(0.5), 0.5, 2.0, 0.06, 0.7, 0.05)
    sc = np.array([0.55, 0.62, 0.45, 0.8, 0.3])
    ql = np.array([0.8, 1.0, 1.0, 1.0, 1.0])
    pa = np.array([0.7, 1.0, 0.6, 0.4, 1.0])
    N = 300000
    slot, click, cpc, fc = _sample_many(a, sc, ql, pa, N)
    st = a.term_stats(sc, ql, 1.0, part=pa)
    for b in range(len(sc)):
        for m in range(4):
            f = float((slot[:, b] == m + 1).mean())
            p = float(st['pslot'][b, m])
            assert abs(f - p) < 5 * math.sqrt(p * (1 - p) / N) + 1e-4, (b, m, f, p)
            sel = slot[:, b] == m + 1
            if sel.sum() > 2000:
                mc = float(cpc[sel, b].mean())
                assert abs(mc / st['ecpc'][b, m] - 1) < 0.02, (b, m, mc, st['ecpc'][b, m])
        cr = float(click[:, b].mean())
        assert abs(cr - st['click'][b]) < 5 * math.sqrt(st['click'][b] / N) + 1e-4
        sp = float((cpc[:, b] * click[:, b]).mean())
        sd = float(np.std(cpc[:, b] * click[:, b])) / math.sqrt(N)
        assert abs(sp - st['spend'][b]) < 5 * sd + 1e-12, (b, sp, st['spend'][b], sd)
    assert np.isfinite(fc).mean() > 0.99


def test_own_spend_matches_term_stats():
    a = A.Auction(math.log(0.5), 0.5, 2.0, 0.06, 0.7, 0.05)
    a.sig_q = 0.0                                            # own_spend is the rev-2 deterministic-score solver
    so = np.array([[0.48, 0.55, 0.7, 0.0]])
    qo = np.array([[0.8, 1.0, 1.0, 1.0]])
    po = np.array([[0.6, 1.0, 1.0, 0.0]])
    xs = np.log(np.array([[0.2, 0.5, 0.6, 1.0, 3.0]]))
    sp = a.own_spend(xs, np.ones(1), so, qo, po)[0]
    for g, x in enumerate(np.exp(xs[0])):
        st = a.term_stats(np.r_[x, so[0, :3]], np.r_[1.0, qo[0, :3]], 1.0, part=np.r_[1.0, po[0, :3]])
        assert abs(sp[g] - st['spend'][0]) <= 1e-3 * st['spend'][0] + 1e-12


# ------------------------------------------------------------------------------------------------ throttles
def _book(seed=0, c='toys', bid_us=0.6, budget_us=20.0):
    w = fakes.tiny_world(seed=seed)
    cw, m = w.cats[c], w.warm[c]
    m.shops.revenue_ring[:, 1:cw.shops.R + 1] = cw.shops.Rev_target[1:cw.shops.R + 1] / 365.0
    it, dy = cw.items, m.items
    res = np.flatnonzero(it.owner == -1)[:3]
    dy.listed[res] = True
    dy.in_stock[res] = True
    dy.P[res] = it.P_ref[res]
    dy.pref[res] = it.P_ref[res]
    m.ads.bid[0, 0] = bid_us
    m.ads.budget[0, 0] = budget_us
    return w, cw, m


def _state(w, cw, m, P, t=1):
    from sim05 import demand as D
    return D.prepare_state(w, cw, m, P, t, 0)


def test_throttle_spends_budget_at_expected_volume():
    P = StubPaths()
    w, cw, m = _book(budget_us=0.5)                  # small budget: we are throttled
    st = _state(w, cw, m, P)
    da = A.prepare_ads(w, cw, m, P, 1, st, 0.8)
    b = list(da.bidders[0]).index(0)
    th = da.throttle[0, 0]
    assert 0 < th < 1
    exp_spend = float(da.stats[0]['spend'][b]) * st.searches_exp[0]
    assert abs(exp_spend / 0.5 - 1) < 2e-3
    assert A.throttle(10.0, 0.1, 50.0) == 1.0 and A.throttle(0.0, 0.1, 50.0) == 0.0
    assert abs(A.throttle(2.0, 0.1, 50.0) - 0.4) < 1e-12


def test_shared_brand_throttle():
    P = StubPaths()
    books = {}
    for c in ('toys', 'apparel', 'accessories'):
        w, cw, m = _book(c=c)
        m.ads.bid[9, 0] = 0.4                        # ('brand', 'us') is term 9 in every book
        m.ads.budget[9, 0] = 1.0
        m.shops.G[0] = 50.0
        cw.params.a_max = 0.4
        st = _state(w, cw, m, P)
        books[c] = (A.prepare_ads(w, cw, m, P, 1, st, 0.9), st)
    full = 0.0
    for c, (da, st) in books.items():
        assert ('brand', 'us') == tuple(da.extra['terms'][9])
        sh = da.bidders[9]
        stt = da.extra['auctions'][9].term_stats(A._scores_of(da, 9, sh), A._quals_of(da, 9, sh), 1.0)
        full += float(stt['spend'][0]) * da.searches_exp[9]
    th = A.shared_term_throttle({c: v[0] for c, v in books.items()}, ('brand', 'us'), 0, 1.0)
    assert abs(th - min(1.0, 1.0 / full)) < 1e-12
    tot = 0.0
    for c, (da, st) in books.items():
        assert da.throttle[9, 0] == th and abs(da.stats[9]['part'][0] - th) < 1e-15
        tot += float(da.stats[9]['spend'][0]) * da.searches_exp[9]
    assert abs(tot - min(1.0, full)) < 1e-9


def test_brand_ads_have_zero_increment():
    from sim05 import demand as D
    P = StubPaths()
    w, cw, m = _book()
    m.shops.G[0] = 30.0
    cw.params.a_max = 0.5
    st = _state(w, cw, m, P)
    da0 = A.prepare_ads(w, cw, m, P, 1, st, 0.9, resolve_bids=False)
    q0 = D.consideration_marginals(w, cw, m, st, da0)[0]
    m.ads.bid[9, 0], m.ads.budget[9, 0] = 2.0, 1e6                     # big bid on our own brand term
    da1 = A.prepare_ads(w, cw, m, P, 1, st, 0.9, resolve_bids=False)
    assert da1.stats[9] is not None and da1.stats[9]['click'][0] > 0.05
    q1, _, qp1, _ = D.consideration_marginals(w, cw, m, st, da1)
    assert np.allclose(q1, q0, atol=1e-14)                              # zero incremental consideration
    # ... but the clicks are charged (unconditional paid path is larger)
    assert (qp1[0] > D.consideration_marginals(w, cw, m, st, da0)[2][0] + 1e-6).any()


# ------------------------------------------------------------------------------------------------ stocks
def test_G_from_expected_impressions_and_Zd():
    P = StubPaths()
    w, cw, m = _book()
    st = _state(w, cw, m, P)
    da = A.prepare_ads(w, cw, m, P, 1, st, 0.8)
    hs = np.arange(1, 10) * 100.0
    imp = A.impressions_head(da, hs).copy()
    for k in range(9):
        sh = da.bidders[k]
        if len(sh):
            # DA-5: the G weight is the position weight sum_slot P(slot) d^(slot-1), not the quality-weighted reach
            assert np.allclose(imp[k, sh], hs[k] * np.asarray(da.stats[k]['g_w']))
            pw = (np.asarray(da.stats[k]['pslot']) * 0.7 ** np.arange(4)).sum(-1)
            assert np.allclose(da.stats[k]['g_w'], pw)
    A.impressions_head(da, hs)                                          # idempotent
    assert np.array_equal(imp, da.impressions_w)
    G0, Z0 = m.shops.G.copy(), m.shops.Zd.copy()
    rev = np.linspace(0, 500, m.shops.S)
    lamG, mN = 0.9, 1234.0
    A.accrue(cw, m, 1, rev, da, mN, lamG)
    assert np.allclose(m.shops.Zd, (1 - DELTA_Z_DAY) * Z0 + rev, rtol=0, atol=1e-12)
    assert np.allclose(m.shops.G, lamG * G0 + imp[:9].sum(0) / mN, rtol=0, atol=1e-12)
    assert abs(DELTA_Z_DAY - (1 - 0.81 ** (1 / 365))) < 1e-15


def test_reach_functions():
    w = fakes.tiny_world()
    cw, m = w.cats['toys'], w.warm['toys']
    par = cw.params
    m.shops.Zd[:] = [0.0, par.Zd_med, 10 * par.Zd_med, 0.5 * par.Zd_med]
    a = A.organic_reach(cw, m)
    k = par.kappa_org_med
    assert np.allclose(a, [k * 0.03, k, k * 1.5, k * 0.5 ** 0.92])
    m.shops.G[:] = [0.0, 1.0, 2.0, 0.0]
    aw = A.awareness_reach(cw, m)
    assert np.allclose(aw, par.a_max * (1 - np.exp(-par.psi * np.array([0, 1, 2, 0.0]))))


# ------------------------------------------------------------------------------------------------ rival bids
def test_solve_rival_bids_spend_budget_against_outsiders(monkeypatch):
    monkeypatch.setitem(A.MODULE_INVENTED, 'score_noise_sd', (0.0, 'rev-2 independent solve (deterministic scores)'))
    P = StubPaths()
    w, cw, m = _book()
    st = _state(w, cw, m, P, t=0)
    aucs = A.make_auctions(cw, P, 0)
    S = m.shops.S
    bud = np.zeros((len(m.ads.terms), S))
    bud[:3, 1] = [5.0, 0.01, 1e5]                   # inner roots / cap corner
    bud[:3, 2] = [2.0, 3.0, 1.0]
    bids, diag = A.solve_rival_bids(cw, m, aucs, bud, st.searches_exp, bids0=m.ads.bid.copy())
    auc = aucs[0]
    qus = float(m.shops.ad_quality[0])
    for k in range(3):
        for r in (1, 2):
            b = bids[k, r]
            sc = np.r_[m.ads.bid[k, 0] * qus, b] if m.ads.bid[k, 0] > 0 else np.r_[b]
            ql = np.r_[qus, 1.0] if m.ads.bid[k, 0] > 0 else np.r_[1.0]
            spend = float(auc.term_stats(sc, ql, 1.0)['spend'][-1]) * st.searches_exp[k]
            if INVENTED['r_min'] * 1.001 < b < SPEC['bid_cap'] * 0.999:
                assert abs(spend / bud[k, r] - 1) < 3e-3, (k, r, spend, bud[k, r])
    assert INVENTED['r_min'] < bids[1, 1] < bids[0, 1]                 # a smaller budget -> a lower bid
    assert bids[2, 1] == pytest.approx(SPEC['bid_cap'])
    assert diag['at_cap'] >= 1 and diag['residual'] < 3e-3
    # a scalar reference agrees
    ref = A.bid_to_spend(auc, 5.0, st.searches_exp[0], [m.ads.bid[0, 0] * qus], [qus], 1.0, 1.0)
    assert abs(math.log(ref / bids[0, 1])) < 2e-3


def test_rival_budgets_ds_rule():
    w = fakes.tiny_world()
    cw, m = w.cats['toys'], w.warm['toys']
    S = m.shops.S
    rev = np.r_[0.0, 1000.0, 2000.0, 0.0]
    cm = np.r_[0.0, 0.2, 0.5, 0.2]
    sx = np.r_[np.arange(1, 10) * 10.0, np.zeros(S)]
    bud = A.rival_budgets(cw, m, rev, cm, 0.1, sx)
    eps = cw.shops.ad_eps
    tot = rev * np.minimum(0.10, 0.1 * cm * np.exp(eps))
    assert np.allclose(bud.sum(0)[1:3], tot[1:3])
    assert bud[:, 0].sum() == 0 and bud[9:].sum() == 0
    assert abs(bud[:, 2].sum() - 100.0) < 1e-9                         # 0.1 x 0.5 > cap 10 %


# ------------------------------------------------------------------------------------------------ ours
def test_quality_ramp_and_learning():
    w = fakes.tiny_world()
    m = w.warm['toys']
    assert A.our_quality(m, 10) == pytest.approx(0.8)
    m.shops.first_click_day[0] = 0
    assert A.our_quality(m, 45) == pytest.approx(0.9)
    assert A.our_quality(m, 200) == pytest.approx(1.0)
    m.shops.first_click_day[0] = 100
    m.shops.clicks_total[0] = 500.0
    assert A.our_quality(m, 101) == pytest.approx(0.9)
    ms = [w.warm[c] for c in ('toys', 'apparel', 'accessories')]
    ms[1].shops.clicks_total[0] = 500.0
    assert A.our_quality(ms, 101) == pytest.approx(1.0)                 # shop-wide clicks
    c = A.learning_cpc(np.array([0.5, 0.01, 0.9]), np.array([0.4, 0.4, 0.4]), np.array([True, True, False]))
    assert np.allclose(c, [0.55, 0.05, 0.9])


def test_attribution_window():
    at = A.Attribution()
    at.saw(np.array([11, 12], np.uint64), 3, 10)
    from sim05.demand import Order
    mk = lambda sid, day: Order(uid=sid, c='toys', j=0, cust=-1, sid=sid, seg=0, region=0, amount=20.0,   # noqa: E731
                                shipfee=0.0, day=day, kind='new', via='org', saw_ad=False)
    o1, o2 = mk(11, 16), mk(12, 16)
    ro, rr = at.attribute([o1, o2], 16)
    assert o1.saw_ad and o2.saw_ad and ro == {3: 2} and rr[3] == 40.0
    o3 = mk(11, 17)
    at.attribute([o3], 17)
    assert not o3.saw_ad                                               # 7 days later: outside the window


def test_keyword_stats_and_first_slot_log():
    P = StubPaths()
    w, cw, m = _book()
    for t in range(0, 3):
        st = _state(w, cw, m, P, t=t)
        A.prepare_ads(w, cw, m, P, t, st, 0.8)
    p20, p80, n = A.keyword_stats(cw, m, 0, 2)
    assert n >= SPEC['kw_min_auctions'] and 0 < p20 <= p80
    assert A.keyword_stats(cw, m, 0, 40)[2] == 0                       # outside the 30-day window
    # same day, same answer (Purpose.AUCTION_STATS is keyed by day)
    m2 = _book()[2]
    w2, cw2, _ = _book()
    for t in range(0, 3):
        st = _state(w2, cw2, m2, P, t=t)
        A.prepare_ads(w2, cw2, m2, P, t, st, 0.8)
    assert A.keyword_stats(cw2, m2, 0, 2) == (p20, p80, n)


# ------------------------------------------------------------------------------------------------ D104 / D35 rev 3
def test_noisy_auction_sig0_equals_deterministic(monkeypatch):
    monkeypatch.setitem(A.MODULE_INVENTED, 'score_noise_nodes', (24, 'step functions of the sig -> 0 limit'))
    a = A.Auction(math.log(0.5), 0.5, 2.0, 0.06, 0.7, 0.05)
    sc = np.array([0.55, 0.62, 0.45, 0.8, 0.3])
    ql = np.array([0.8, 1.0, 1.0, 1.0, 1.0])
    pa = np.array([0.7, 1.0, 0.6, 0.4, 1.0])
    a.sig_q = 0.0
    det = a.term_stats(sc, ql, 1.0, part=pa)
    a.sig_q = 1e-4
    noi = a.term_stats_noisy(sc, ql, 1.0, part=pa)
    # slots and clicks need no next-score integral and match the deterministic GSP; the Gauss-Legendre next-score
    # integral resolves the sig -> 0 step functions only to O(1 / nodes) (~2 % at 24 nodes; at the production sig 0.2
    # the 10-node error is < 1e-3 and the sampled auction matches term_stats, test_sampled_auction_matches_term_stats)
    assert np.allclose(noi['pslot'], det['pslot'], atol=1e-3)
    assert np.allclose(noi['click'], det['click'], rtol=1e-3, atol=1e-7)
    assert np.allclose(noi['spend'], det['spend'], rtol=3e-2, atol=1e-7)


def test_noisy_spend_continuous_and_increasing_in_bid():
    a = A.Auction(math.log(0.6), 0.5, 2.0, 0.06, 0.7, 0.05)
    others = np.array([0.72, 0.71, 0.55])
    grid = np.exp(np.linspace(math.log(0.3), math.log(1.5), 601))
    sc = np.column_stack([np.tile(others, (len(grid), 1)), grid])
    sp = a.term_stats(sc, np.ones_like(sc), 1.0)['spend'][:, -1]
    assert np.all(np.diff(sp) > 0)
    slope = np.diff(np.log(sp)) / np.diff(np.log(grid))
    assert slope.max() < 25.0                                # deterministic scores: ~1e5 at the rivals' bids


def test_joint_rival_bids_spend_every_budget():
    P = StubPaths()
    w, cw, m = _book()
    st = _state(w, cw, m, P, t=0)
    aucs = A.make_auctions(cw, P, 0)
    S = m.shops.S
    bud = np.zeros((len(m.ads.terms), S))
    bud[:3, 1] = [5.0, 0.5, 1e5]
    bud[:3, 2] = [4.0, 0.6, 1.0]
    for s_ in range(3, S):
        bud[:3, s_] = 3.0
    bids, diag = A.solve_rival_bids(cw, m, aucs, bud, st.searches_exp, bids0=m.ads.bid.copy())
    assert diag['residual'] < 1e-6
    sh, sc, ql = A._bidder_table(cw, m, 0, 1.0, False, range(3))
    m.ads.bid[:3, 1:] = bids[:3, 1:]
    m.ads.budget[:3, 1:] = bud[:3, 1:]
    da = A.prepare_ads(w, cw, m, P, 0, st, float(m.shops.ad_quality[0]), resolve_bids=False, record_stats=False)
    for k in range(3):
        shp = da.bidders[k]
        for b, s_ in enumerate(shp):
            if s_ == 0 or bud[k, s_] <= 0:
                continue
            spend = float(da.stats[k]['spend'][b]) * st.searches_exp[k]
            if bids[k, s_] < SPEC['bid_cap'] * 0.999:
                assert abs(spend / bud[k, s_] - 1) < 1e-3, (k, s_, spend, bud[k, s_])
    assert bids[2, 1] == pytest.approx(SPEC['bid_cap'])
    # unique: a cold start from other bids gives the same solution
    m.extra.pop('ads_rival_v', None); m.extra.pop('ads_rival_J', None)
    m.ads.bid[:3, 1:] = 3.0
    bids2, _ = A.solve_rival_bids(cw, m, aucs, bud, st.searches_exp, bids0=m.ads.bid.copy())
    act = (bud[:3] > 0) & (bids[:3] > 0)
    act[:, 0] = False
    assert np.allclose(np.log(bids2[:3][act]), np.log(bids[:3][act]), atol=1e-5)


# ------------------------------------------------------------------------------------------------ audit (DA-3..DA-6, DA-9)
def test_G_first_slot_weight_is_one_for_any_quality():
    """DA-5: s2 "曝光按广告位的点击率加权（第一位的权重是 1）" -- a bidder in slot 1 for sure has G weight 1 at quality 0.8
    (reach_w, the click-weighted reach, carries the quality)."""
    for sig in (0.0, 0.2):
        a = A.Auction(math.log(0.05), 0.3, 0.0, 0.06, 0.7, 0.05)
        a.sig_q = sig
        st = a.term_stats(np.array([50.0 * 0.8]), np.array([0.8]), 1.0)
        assert st['pslot'][0, 0] > 0.999
        assert abs(float(st['g_w'][0]) - float(st['pslot'][0] @ 0.7 ** np.arange(4))) < 1e-12
        assert abs(float(st['g_w'][0]) - 1.0) < 2e-3 and abs(float(st['reach_w'][0]) - 0.8) < 2e-3


def test_own_brand_clicks_do_not_ramp_quality():
    """DA-3: clicks on our own brand term (row HEAD) leave the D13 click history untouched; rival brand-term clicks count."""
    P = StubPaths()
    w, cw, m = _book()
    st = _state(w, cw, m, P)
    da = A.prepare_ads(w, cw, m, P, 1, st, 0.8)
    da.clicks[:] = 0.0
    da.clicks[9, 0] = 12.0                                              # own brand term
    A.accrue(cw, m, 1, np.zeros(m.shops.S), da, 1000.0, 0.9)
    assert m.shops.first_click_day[0] < 0 and m.shops.clicks_total[0] == 0
    assert A.our_quality(m, 91) == pytest.approx(SPEC['quality_new'])
    da.clicks[10, 0] = 3.0                                              # a rival's brand term (conquesting)
    A.accrue(cw, m, 2, np.zeros(m.shops.S), da, 1000.0, 0.9)
    assert m.shops.first_click_day[0] == 2 and m.shops.clicks_total[0] == 3.0


def test_quality_ramp_starts_at_one_cumulative_click():
    """DA-Q1 (round 5): fractional expected clicks accumulate but do not start the D13 90-day clock; it starts on the
    day the cumulative click history reaches 1, then quality = 0.8 + 0.2 min(1, max(days / 90, clicks / 1,000))."""
    P = StubPaths()
    w, cw, m = _book()
    st = _state(w, cw, m, P)
    da = A.prepare_ads(w, cw, m, P, 1, st, 0.8)
    da.clicks[:] = 0.0
    da.clicks[0, 0] = 4e-8                                              # a fractional expected click
    for t in range(1, 101):
        A.accrue(cw, m, t, np.zeros(m.shops.S), da, 1000.0, 0.9)
    assert m.shops.first_click_day[0] < 0 and 0 < m.shops.clicks_total[0] < 1e-5
    assert A.our_quality(m, 100) == pytest.approx(SPEC['quality_new'], abs=1e-8)    # not 1.0 after 100 days
    da.clicks[0, 0] = 0.4
    A.accrue(cw, m, 101, np.zeros(m.shops.S), da, 1000.0, 0.9)
    A.accrue(cw, m, 102, np.zeros(m.shops.S), da, 1000.0, 0.9)
    assert m.shops.first_click_day[0] < 0                               # 0.8 clicks in all
    A.accrue(cw, m, 103, np.zeros(m.shops.S), da, 1000.0, 0.9)
    assert m.shops.first_click_day[0] == 103                            # 1.2 clicks: the clock starts today
    n = float(m.shops.clicks_total[0])
    assert A.our_quality(m, 148) == pytest.approx(0.8 + 0.2 * max(45 / 90, n / 1000))
    m.shops.clicks_total[0] = 800.0
    assert A.our_quality(m, 148) == pytest.approx(0.8 + 0.2 * 0.8)      # the click term when it is larger


def test_learning_cpc_never_exceeds_bid():
    """DA-9: the D12 widening is capped at our bid (GSP never charges more than the bid) and floored at r_min."""
    cpc = np.array([0.95, 0.30, 24.0])
    e = np.array([0.60, 0.50, 20.0])
    bid = np.array([1.00, 1.00, 25.0])
    w = A.learning_cpc(cpc, e, True, bid=bid)
    assert np.all(w <= bid + 1e-12) and np.all(w >= INVENTED['r_min'])
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(0.2) and w[2] == pytest.approx(25.0)
    assert np.array_equal(A.learning_cpc(cpc, e, False, bid=bid), cpc)


def test_participation_draws_keyed_by_shop_index():
    """DA-4: a rival's participation / D104 noise uniforms are keyed by its SHOP index, so they do not move when our
    column appears (B0 vs the ads-off twin)."""
    a = A.Auction(math.log(0.5), 0.5, 2.0, 0.06, 0.7, 0.05)
    N = 5000
    rng = np.random.default_rng(3)
    hs = [rng.integers(0, 2 ** 63, N, dtype=np.uint64) for _ in range(12)]
    hp, hq, hn, ho, hc = hs[:2], hs[2:4], hs[4], hs[5:9], hs[9]
    # with us (column 0 = shop 0) and without (rival shop 2 moves from column 1 to column 0)
    sl1, ck1, _, _ = a.sample(hp, hn, ho, hc, np.array([0.6, 0.55]), np.array([1.0, 1.0]), np.array([1.0, 0.5]),
                              h_qn=hq, shops=np.array([[0, 2]] * N))
    sl0, ck0, _, _ = a.sample(hp, hn, ho, hc, np.array([0.55]), np.array([1.0]), np.array([0.5]),
                              h_qn=hq, shops=np.array([[2]] * N))
    part1 = sl1[:, 1] > 0
    part0 = sl0[:, 0] > 0
    # wherever the rival was shown without us it participated, and it participates in the same searches with us
    assert np.all(part1 <= (sl0[:, 0] >= 0))
    shown0 = part0
    # the rival's participation draw is the same in both runs: it can only be shown where it participated
    up = A._quarters(hp, np.array([[2]] * N), 1, N)[:, 0]
    assert np.all(shown0 <= (up < 0.5)) and np.all(part1 <= (up < 0.5))
    assert abs(float((up < 0.5).mean()) - 0.5) < 0.03
