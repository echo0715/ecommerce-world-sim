"""WP2 tests of sim05.rivals.

demand.* (WP4) still raises NotImplementedError for the rival path, so the step_day / rival_only_run tests install a
LOCAL stub engine (`StubEngine`: a within-subcategory logit of the rival items with fixed conversion, repeat purchases
from the customer grid) for demand.prepare_state / consideration_tables / arrivals / mean_arrivals / rival_expected and
ads.prepare_ads / impressions_head / accrue / our_quality / make_auctions / solve_rival_bids.  Paths are the real
paths.build_paths (WP1, implemented): CPI trend and freight AR(1) noise of D40 are on."""
import copy
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from sim05 import rivals as RV
from sim05 import common as C
from sim05 import demand, ads, logistics
from sim05 import paths as P
from sim05 import state as S
from sim05.common import Purpose
from sim05.constants import CATS, SPEC, INVENTED, DELTA_Z_DAY
from sim05.fakes import tiny_world, realistic_world


# ============================================================================================ stub engine (WP4 stand-in)
class StubEngine:
    """minimal rival demand: new shoppers N[k] x conv buy among the active listed rival items of k with logit shares
    exp(-E_j P / pbar) (own elasticity ~ E_j); repeat purchases = grid mass x rate / day, spread over the shop's items by
    the same shares; ads do nothing except the Zd recursion."""

    def __init__(self, conv=0.04, rep_rate=0.004):
        self.conv, self.rep_rate = conv, rep_rate
        self.calls = []

    def install(self, mp):
        mp.setattr(demand, 'mean_arrivals', self.mean_arrivals)
        mp.setattr(demand, 'arrivals', self.arrivals)
        mp.setattr(demand, 'prepare_state', self.prepare_state)
        mp.setattr(demand, 'consideration_tables', self.consideration_tables)
        mp.setattr(demand, 'rival_expected', self.rival_expected)
        mp.setattr(ads, 'prepare_ads', self.prepare_ads)
        mp.setattr(ads, 'impressions_head', self.impressions_head)
        mp.setattr(ads, 'accrue', self.accrue)
        mp.setattr(ads, 'our_quality', lambda market, t: 0.8)
        mp.setattr(ads, 'make_auctions', lambda cw, paths, t: None)
        mp.setattr(ads, 'solve_rival_bids', self.solve_rival_bids)

    def mean_arrivals(self, cw, paths, t, z_neutral=False, M=None):
        d = C.doy(t)
        return float(M or cw.params.M) * float(cw.params.season[d]) * float(cw.params.peak[d])

    def arrivals(self, world, cw, paths, run_seed, t, z_neutral=False):
        mN = self.mean_arrivals(cw, paths, t)
        lam = mN * np.asarray(cw.params.w_dem)[:, None] * np.asarray(SPEC['w_region'])[None, :]
        u = C.uniforms(C.stream_key(world.seed, run_seed, t, Purpose.NEW_COUNT, cw.ci), np.arange(36))
        N = C._poisson_ppf(u, lam.ravel()).reshape(9, 4)
        return dict(N=N, N_cand=np.zeros_like(N), gamma=1.0, mean_N=mN)

    def prepare_state(self, world, cw, market, paths, t, run_seed, opts=None):
        self.calls.append(('prepare_state', t))
        return SimpleNamespace(p_head=np.full(9, 0.5), searches_exp=np.ones(len(market.ads.terms)), extra={},
                               season=None if opts is None else opts.season)

    def prepare_ads(self, world, cw, market, paths, t, st, our_quality, ads_off=False, resolve_bids=True, rival_cm=None,
                    record_stats=True, run_seed=None):
        self.calls.append(('prepare_ads', t, None if rival_cm is None else np.asarray(rival_cm).copy(), resolve_bids))
        nt, Sn = len(market.ads.terms), market.shops.S
        return SimpleNamespace(clicks=np.zeros((nt, Sn)), spend=np.zeros((nt, Sn)), impressions_w=np.zeros((nt, Sn)),
                               stats={}, bidders={}, extra={}, throttle=np.ones((nt, Sn)),
                               budget_seen=market.ads.budget.copy())

    def solve_rival_bids(self, cw, market, auctions, budgets, searches_exp, bids0=None, tol=1e-4, max_iter=30, **kw):
        self.calls.append(('solve_rival_bids', np.asarray(budgets).copy()))
        return np.asarray(budgets) * 0.01, {}

    def consideration_tables(self, world, cw, market, st, dayads, opts=None):
        return SimpleNamespace(st=st)

    def impressions_head(self, dayads, head_searches):
        dayads.extra['head'] = np.asarray(head_searches).copy()

    def accrue(self, cw, market, t, revenue_today, dayads, mean_N_today, lambda_G):
        sd = market.shops
        sd.Zd[:] = (1 - DELTA_Z_DAY) * sd.Zd + np.nan_to_num(np.asarray(revenue_today, float))

    def _shares(self, cw, market, paths, t):
        it, dy = cw.items, market.items
        own = np.asarray(it.owner, int)
        cpi = float(paths.s['cpi'][paths.ix(t)])
        act = (own >= 1) & dy.listed & market.shops.active[np.maximum(own, 0)]
        v = np.where(act, -it.E * dy.P / (it.P_ref * cpi) + 0.3 * it.zeta, -np.inf)
        sh = np.zeros(it.n)
        for k in range(9):
            m = act & (it.sub == k)
            if m.any():
                e = np.exp(v[m] - v[m].max())
                sh[m] = e / e.sum()
        return sh, act

    def rival_expected(self, world, cw, market, tables, dayads, paths, t, N, ours=None):
        it, dy = cw.items, market.items
        own = np.asarray(it.owner, int)
        Sn = cw.shops.S
        sh, act = self._shares(cw, market, paths, t)
        Nk = np.asarray(N['N'], float).reshape(9, -1).sum(1)
        new = Nk[it.sub] * self.conv * sh
        g = market.rcust
        pur = g.mass * self.rep_rate
        rep_s = pur.sum((1, 2))
        # spread each shop's repeat purchases over its items by within-shop shares
        rep = np.zeros(it.n)
        for s in range(1, Sn):
            m = act & (own == s)
            if m.any() and rep_s[s] > 0:
                rep[m] = rep_s[s] * sh[m] / sh[m].sum()
        units = new + rep
        O = RV._onehot(cw)
        rev = (units * np.nan_to_num(dy.P)) @ O
        orders = units @ O
        newc = (new @ O)[:, None] * np.array([0.3, 0.4, 0.3])[None, :]
        return demand.RivalDay(units=units, revenue_shop=rev, orders_shop=orders, new_customers=newc,
                               repeat=dict(purchases_by_cell=pur, searches=np.zeros(len(market.ads.terms))),
                               buyers=np.zeros(9), conv_k=np.zeros(9), visits=dict(visits=np.zeros(Sn)),
                               clicks=np.zeros((len(market.ads.terms), Sn)), spend=np.zeros((len(market.ads.terms), Sn)),
                               impressions_w=np.zeros((len(market.ads.terms), Sn)))


def _prep_world(w, cats=CATS):
    """fake world made consistent for rival runs: cost paths on the real base paths, cost anchors at c_D(0), grid nodes
    and a stationary customer mass."""
    pth = P.build_paths(w, -400, 800)
    for c in cats:
        cw = w.cats[c]
        it = cw.items
        par = cw.params
        par.rho0, par.rho_pol, par.theta_def_rival = -1.6, 0.3, 0.03
        par.Zd_med = 1000.0
        lam, p, wt = RV.grid_nodes(par.bg_r, par.a_rate, par.bg_a, par.bg_b, INVENTED['grid_nL'], INVENTED['grid_nP'])
        m = w.warm[c]
        m.rcust.lam[:], m.rcust.p[:], m.rcust.w[:] = lam, p, wt
        # c0 so that c_D(0) = m (consistent warm costs) -- one rival shipment per shop at 30 x units_ref
        for s in range(1, cw.shops.S):
            js = np.flatnonzero(it.owner == s)
            if not len(js):
                continue
            c0, _, _ = logistics.invert_c0_shipment(it.m[js], it.weight_lb[js] * logistics.LB_KG,
                                                    it.vol_in3[js] * logistics.IN3_CBM, 30 * it.units_ref[js],
                                                    it.duty0[js], [it.hts[j] for j in js], iters=40)
            it.c0[js] = c0
    cp = logistics.cost_paths(w, pth, -91, 800)
    for c in cats:
        w.cost_base[c] = dict(month_start=cp[c]['month_start'], cD=cp[c]['cD'], W=np.zeros_like(cp[c]['cD']))
        m = w.warm[c]
        c0d = cp[c]['cD'][np.searchsorted(cp[c]['month_start'], -1, side='right') - 1]
        m.items.cost_last[:] = c0d
        m.items.cost0[:] = c0d
        m.rival_cost = c0d.copy()
    return pth


@pytest.fixture
def eng(monkeypatch):
    e = StubEngine()
    e.install(monkeypatch)
    return e


# ============================================================================================ grid functions
def test_grid_nodes_preserve_means():
    r, a_rate, a, b = 0.243, 4.4, 0.793, 2.426
    lam, p, w = RV.grid_nodes(r, a_rate, a, b, 24, 12)
    assert lam.shape == (24,) and p.shape == (12,) and w.shape == (24, 12)
    assert abs(w.sum() - 1) < 1e-12 and np.all(np.diff(lam) > 0) and np.all(np.diff(p) > 0)
    assert abs(lam.mean() - r / a_rate) < 1e-10 * r / a_rate
    assert abs(p.mean() - a / (a + b)) < 1e-10
    assert np.all((p > 0) & (p < 1))


def test_stationary_mass_equals_closed_form_and_daily_dynamics():
    w = tiny_world(1)
    cw = w.cats['toys']
    par = cw.params
    lam, p, wt = RV.grid_nodes(par.bg_r, par.a_rate, par.bg_a, par.bg_b, 24, 12)
    g = S.CustomerGrid.alloc(cw.shops.S, 24, 12)
    g.lam[:], g.p[:], g.w[:] = lam, p, wt
    acc = np.array([0.0, 0.5, 0.45, 0.0])
    rate = 2 * acc[:, None] * lam[None, :] / 7.0                       # purchases / customer / day [S, nL]
    inflow = np.array([0.0, 30.0, 12.0, 0.0])
    ms = RV.stationary_mass(inflow, g, par.lapse_daily, rate)
    assert ms.shape == (cw.shops.S, 24, 12)
    expect = inflow[:, None, None] * wt[None] / (par.lapse_daily + p[None, None, :] * rate[:, :, None])
    assert np.allclose(ms, expect, rtol=1e-14)
    # the post_sales recursion (lapse, dropout p x purchases, inflow) is stationary at that mass
    m = copy.deepcopy(w.warm['toys'])
    m.rcust = g
    g.mass[:] = ms
    rm = RV.RivalMarket(w, cw, P.build_paths(w, -10, 10))
    par.rho0, par.rho_pol = -1.6, 0.3
    for t in range(3):
        pur = g.mass * rate[:, :, None]
        rday = SimpleNamespace(units=np.zeros(cw.items.n), revenue_shop=np.zeros(cw.shops.S),
                               orders_shop=np.zeros(cw.shops.S), new_customers=inflow[:, None] * np.ones((1, 3)) / 3,
                               repeat=dict(purchases_by_cell=pur))
        rm.post_sales(m, t, rday)
    assert np.allclose(g.mass[1:3], ms[1:3], rtol=1e-12)
    # and converges to it from zero
    g.mass[:] = 0.0
    for t in range(4000):
        pur = g.mass * rate[:, :, None]
        rday.repeat = dict(purchases_by_cell=pur)
        rm.post_sales(m, t, rday)
    big = ms[1:3] > 1e-6 * ms[1:3].max()
    assert np.max(np.abs(g.mass[1:3][big] / ms[1:3][big] - 1)) < 0.05


def test_repeat52_closed_form():
    r, a_rate, a, b = 0.243, 4.4, 0.793, 2.426
    lapse = math.log(2) / (365 * 2.0)
    g = RV.grid_nodes(r, a_rate, a, b, 24, 12)
    v = RV.repeat52(g, lapse, 0.5)
    # fine quadrature of the same closed form (v0.4 _repeat_setup with 4000 quantiles)
    from scipy.special import gammaincinv
    q = gammaincinv(r, (np.arange(20000) + 0.5) / 20000) / a_rate
    mu = 7 * lapse
    fine = float(np.mean(q / (q + mu) * (1 - np.exp(-(q + mu) * 52))))
    assert abs(v - fine) < 0.02
    assert 0 < v < 1 and RV.repeat52(g, lapse, 0.25) < v


# ============================================================================================ returns, contribution
def test_return_rate_mixture_and_contribution_identity():
    w = tiny_world(2)
    cw = w.cats['apparel']
    par, sh, it = cw.params, cw.shops, cw.items
    par.rho0, par.rho_pol, par.theta_def_rival = -1.4, 0.4, 0.03
    r = RV.rival_return_rate(cw, 1)
    s = 1
    pl, th = 1 - sh.ontime[s], 0.03
    z = par.rho0 + par.rho_pol * sh.leniency[s]
    lg = lambda x: 1 / (1 + math.exp(-x))
    hand = ((1 - pl) * (1 - th) * lg(z) + pl * (1 - th) * lg(z + 0.5) + (1 - pl) * th * lg(z + 2.5)
            + pl * th * lg(z + 3.0))
    assert np.allclose(r[it.owner == 1], hand) and np.all(np.isnan(r[it.owner != 1]))
    # batch leniency, monotone in leniency
    L = np.tile(sh.leniency, (3, 1))
    L[1, 1:] += 0.1
    L[2, 1:] -= 0.1
    rb = RV.rival_return_rate(cw, None, L)
    assert rb.shape == (3, it.n)
    riv = it.owner >= 1
    assert np.all(rb[1, riv] > rb[0, riv]) and np.all(rb[2, riv] < rb[0, riv])
    # contribution at r = ret equals keep P - F - den c (s11.1)
    m = w.warm['apparel']
    ret = par.ret
    cu = RV._unit_contribution(cw, m.items.P, m.items.shipfee, it.m, ret)
    F = 2.73 + 0.48 + 0.30 + m.items.shipfee * (1 + ret)
    assert np.allclose(cu, par.keep * m.items.P - F - par.den * it.m)
    units = np.where(riv, 2.0, 0.0)
    con = RV.rival_contribution(cw, m, units, it.m)
    rr = RV.rival_return_rate(cw, None, m.shops.leniency)
    cu2 = RV._unit_contribution(cw, m.items.P, m.items.shipfee, it.m, rr)
    for s_ in range(1, sh.S):
        assert abs(con[s_] - np.nansum(2.0 * cu2[it.owner == s_])) < 1e-9
    assert con[0] == 0.0
    # batch units
    assert RV.rival_contribution(cw, m, np.stack([units, 2 * units]), it.m).shape == (2, sh.S)
    with pytest.raises(ValueError):
        par.theta_def_rival = np.nan
        RV.rival_return_rate(cw, 1)


# ============================================================================================ reviews
def test_star_pmf_and_poisson_reviews():
    w = tiny_world(3)
    cw = w.cats['toys']
    cw.params.theta_def_rival = 0.03
    pmf = RV.star_pmf(cw)
    assert pmf.shape == (cw.items.n, 5) and np.allclose(pmf.sum(1), 1) and np.all(pmf >= 0)
    es = pmf @ np.arange(1, 6)
    for s in range(1, cw.shops.S):                                          # same service: better quality, more stars
        js = np.flatnonzero(cw.items.owner == s)
        if len(js) > 1:
            o = js[np.argsort(cw.items.quality[js])]
            assert np.all(np.diff(es[o]) >= -1e-12)
    # late deliveries lower the stars (our service row: always on time)
    j = int(np.flatnonzero(cw.items.owner == 1)[0])
    q0 = cw.items.owner[j]
    cw.items.owner[j] = -1
    assert (RV.star_pmf(cw)[j] @ np.arange(1, 6)) > es[j]
    cw.items.owner[j] = q0
    m = w.warm['toys']
    riv = cw.items.owner >= 1
    units = np.where(riv, 40.0, 0.0)
    tot, stars, tot2 = np.zeros(cw.items.n), np.zeros(cw.items.n), np.zeros(cw.items.n)
    D = 400
    for t in range(D):
        k, sst = RV.review_arrivals(w, cw, m, t, units)
        k2, _ = RV.review_arrivals(w, cw, m, t, 2 * units)
        assert k.dtype.kind == 'i' and np.all(k2 >= k) and np.all(k[~riv] == 0)
        tot += k
        tot2 += k2
        stars += sst
    lam = cw.items.q_rev * 40.0
    z = (tot[riv].sum() - D * lam[riv].sum()) / math.sqrt(D * lam[riv].sum())
    assert abs(z) < 4.0                                                     # Poisson mean q_rev x units
    assert abs(stars[riv].sum() / tot[riv].sum() - np.sum(es[riv] * lam[riv]) / lam[riv].sum()) < 0.1
    # world-keyed: same counts in another "run"
    a1, _ = RV.review_arrivals(w, cw, m, 5, units)
    a2, _ = RV.review_arrivals(w, cw, copy.deepcopy(m), 5, units)
    assert np.array_equal(a1, a2)


# ============================================================================================ repricing
def _market_for(w, c, pth, t0=-1):
    rm = RV.RivalMarket(w, w.cats[c], pth)
    return rm, w.warm[c]


def test_cent_grid_and_hysteresis_cost_plus(eng):
    w = tiny_world(4)
    pth = _prep_world(w, ('toys',))
    cw = w.cats['toys']
    cw.shops.algo[:] = False
    cw.shops.hazard[1:] = 1.0                                               # fire every day
    cw.shops.promo_p[1:] = 1e-9
    cw.shops.rho_cp[:] = 1.0
    rm, m = _market_for(w, 'toys', pth)
    riv = np.flatnonzero(cw.items.owner >= 1)
    base = rm.cost_at(0).copy()
    m.items.cost_last[:] = base                                             # December -> January freight noise removed
    p0 = m.items.p.copy()
    rm.reprice(m, 0, base)
    assert np.allclose(m.items.p[riv], p0[riv])                             # no cost change -> no change
    # +0.5 % cost: suppressed (< 1 %), cost_last kept
    c1 = base * 1.005
    rm.reprice(m, 1, c1)
    ex = m.extra['rivals']
    assert np.allclose(m.items.p[riv], p0[riv]) and np.allclose(m.items.cost_last[riv], base[riv])
    # cumulated +1.5 %: posted, on the cent grid, cost_last updated
    c2 = base * 1.015
    rm.reprice(m, 2, c2)
    assert np.all(np.abs(m.items.p[riv] / p0[riv] - 1.015) < 0.002)
    assert np.allclose(np.round(m.items.p[riv] * 100), m.items.p[riv] * 100)
    assert np.allclose(m.items.cost_last[riv], c2[riv])
    assert np.allclose(m.items.P[riv], m.items.p[riv] + m.items.shipfee[riv])
    assert np.allclose(m.items.regular_P[riv], ex['reg_p'][riv] + m.items.shipfee[riv])


def test_algorithmic_fixed_point_and_hysteresis(eng):
    w = tiny_world(5)
    pth = _prep_world(w, ('apparel',))
    cw = w.cats['apparel']
    cw.shops.algo[1:] = True
    cw.shops.tau_s[:] = 1
    cw.shops.promo_p[1:] = 1e-9
    rm, m = _market_for(w, 'apparel', pth)
    riv = np.flatnonzero(cw.items.owner >= 1)
    rm._state(m, 0)
    m.items.anchor0[:] = m.items.P / rm._cpi(-1)                           # anchors in pbar units at the start
    # 1) the rule's fixed point by iteration (no grid, no hysteresis) ...
    X = rm.fixed_point(m, 0)
    # ... is a fixed point: one more application changes nothing
    m2 = copy.deepcopy(m)
    m2.extra['rivals']['ratio_ring'][:] = (X / rm.pbar(0))[None, :]
    ref = rm._ref(m2, 1, riv)
    with np.errstate(divide='ignore', invalid='ignore'):
        anchor = m2.items.anchor0 * (rm.cost_at(0) / m2.items.cost0) ** np.nan_to_num(rm.rho_a)
    tgt = anchor + rm.b * (ref * rm.pbar(0) - anchor)
    tgt = np.clip(tgt, rm.floor_at(0, rm.cost_at(0)), 2 * anchor)
    assert np.allclose(tgt[riv], X[riv], rtol=1e-9)
    # 2) a perturbed start converges to the same point (contraction, b < 0.8)
    m3 = copy.deepcopy(m)
    m3.items.regular_P[riv] *= np.exp(np.random.default_rng(0).normal(0, 0.05, len(riv)))
    m3.items.P[riv] = m3.items.regular_P[riv]
    X3 = rm.fixed_point(m3, 0)
    assert np.allclose(X3[riv], X[riv], rtol=1e-6)
    # 3) at the fixed point (cent grid), the daily rule posts no change (hysteresis absorbs sub-1 % drift)
    ex = m.extra['rivals']
    ex['reg_p'][riv] = np.round((X[riv] - m.items.shipfee[riv]) * 100) / 100
    m.items.regular_P[riv] = ex['reg_p'][riv] + m.items.shipfee[riv]
    m.items.P[riv] = m.items.regular_P[riv]
    m.items.p[riv] = ex['reg_p'][riv]
    ex['ratio_ring'][:] = (m.items.regular_P / rm.pbar(-1))[None, :]
    p_before = m.items.p.copy()
    for t in range(0, 20):
        rm.reprice(m, t, rm.cost_at(t))
        ex['ratio_ring'][t % 7] = m.items.regular_P / rm.pbar(t)
    assert np.allclose(m.items.p[riv], p_before[riv])


def test_promotions_per_shop_and_injected(eng):
    w = tiny_world(6)
    pth = _prep_world(w, ('accessories',))
    cw = w.cats['accessories']
    rm, m = _market_for(w, 'accessories', pth)
    D = 2500
    on = np.zeros((D, cw.shops.S), bool)
    riv = cw.items.owner >= 1
    n_start, n_off = 0, 0
    for t in range(D):
        before = m.extra['rivals']['shop_promo_until'].copy() if 'rivals' in m.extra else None
        off = None if before is None else (before < t)
        rm.reprice(m, t, rm.cost_at(t))
        spu = m.extra['rivals']['shop_promo_until']
        if before is not None:
            n_start += int(((spu != before) & (spu >= t))[1:cw.shops.R + 1].sum())
            n_off += int(off[1:cw.shops.R + 1].sum())
        promo = (m.items.promo_until >= t) & riv
        for s in range(1, cw.shops.R + 1):
            ps = promo[cw.items.owner == s]
            assert ps.all() or not ps.any()                                 # whole-shop promotions (D56)
            on[t, s] = ps.any()
    # starts per non-promotion day = 1 - (1 - promo_p)^(1/7) (weekly start probability promo_p), lengths 5-14 days
    p_day = 1 - (1 - cw.shops.promo_p[1]) ** (1 / 7)
    z = (n_start - n_off * p_day) / math.sqrt(n_off * p_day * (1 - p_day))
    assert abs(z) < 3.5, (n_start, n_off * p_day)
    for s in range(1, cw.shops.R + 1):
        x = on[:, s]
        starts = np.flatnonzero(x[1:] & ~x[:-1]) + 1
        ends = np.flatnonzero(~x[1:] & x[:-1]) + 1
        lens = [e - st for st, e in zip(starts, ends[ends > starts[0]])] if len(starts) else []
        assert all(5 <= L_ <= 28 for L_ in lens)                            # back-to-back promotions can merge
        assert sum(1 for L_ in lens if L_ <= 14) >= 0.8 * len(lens)
    # promoted price = regular total x (1 - depth), floored, on the cent grid
    t = int(np.flatnonzero(on[:, 1])[-1])
    # injected single-item week on a shop with no natural promotion in the window
    m2 = copy.deepcopy(m)
    t0 = D
    cand = [s for s in range(1, cw.shops.R + 1) if not rm._natural_promo_days(m2, s, t0, t0 + 7)]
    busy = [s for s in range(1, cw.shops.R + 1) if rm._natural_promo_days(m2, s, t0, t0 + 7)]
    if cand:
        j = int(np.flatnonzero(cw.items.owner == cand[0])[0])
        assert rm.inject_promo(m2, t0, [j]) == []
        regs = []
        for d in range(t0, t0 + 9):
            rm.reprice(m2, d, rm.cost_at(d))
            regs.append((m2.items.p[j], m2.items.regular_P[j] - m2.items.shipfee[j]))
            others = (cw.items.owner == cand[0]) & (np.arange(cw.items.n) != j)
            if d < t0 + 7:
                assert m2.items.promo_until[j] >= d and not (m2.items.promo_until[others] >= d).any()
                exp_ = max(m2.items.regular_P[j] * (1 - 0.195), m2.extra['rivals']['floor'][j]) - m2.items.shipfee[j]
                assert abs(m2.items.p[j] - exp_) < 0.006
        assert regs[-1][0] == regs[-1][1]                                   # back to the regular price
    if busy:
        j = int(np.flatnonzero(cw.items.owner == busy[0])[0])
        assert rm.inject_promo(copy.deepcopy(m), t0, [j]) == [j]


def test_weekly_repricing_probability_and_size_in_band(eng):
    """R25 / R26 on a 365-day RO run (realistic sizes) with the D40 CPI trend and freight noise on: share of item-weeks
    with a change in 0.10-0.20, median |d ln p| in 0.11-0.20 (pooled over the three categories)."""
    w = realistic_world(0)
    _prep_world(w)
    for c in CATS:
        w.cats[c].shops.hazard[1:] = np.linspace(1 / 270, 1 / 110, w.cats[c].shops.S - 1)
        w.cats[c].shops.rho_cp[1:] = 0.3
        w.cats[c].shops.rho_a[1:] = 0.3
        w.cats[c].shops.tau_s[1:] = np.arange(1, w.cats[c].shops.S) % 7 + 1
        w.cats[c].shops.promo_p[1:] = np.linspace(0.05, 0.10, w.cats[c].shops.S - 1)
    probs, sizes, allp = [], [], []
    for c in CATS:
        res = RV.rival_only_run(w, c, 365, record=('p',))
        riv = np.flatnonzero(w.cats[c].items.owner >= 1)
        pr, md = RV.weekly_reprice_stats(res['p'][:, riv])
        probs.append(pr)
        sizes.append(md)
        allp.append(res['p'][:, riv])
        # cent grid everywhere
        x = res['p'][:, riv]
        assert np.allclose(np.round(x * 100), x * 100)
    pr, md = RV.weekly_reprice_stats(np.concatenate(allp, axis=1))
    assert 0.10 <= pr <= 0.20, (pr, probs)
    assert 0.11 <= md <= 0.20, (md, sizes)


def test_hysteresis_prevents_sub_percent_drift(eng):
    """without D62 the CPI trend and freight noise would post sub-1 % changes; with it no posted regular change is < 1 %
    (except floor lifts)."""
    w = tiny_world(7)
    _prep_world(w, ('toys',))
    cw = w.cats['toys']
    cw.shops.algo[1:] = True
    cw.shops.tau_s[1:] = 1
    cw.shops.promo_p[1:] = 1e-9
    res = RV.rival_only_run(w, 'toys', 200, record=('p', 'P'))
    riv = np.flatnonzero(cw.items.owner >= 1)
    rm = RV.RivalMarket(w, cw, P.build_paths(w, -91, 201))
    p = res['p'][:, riv]
    d = np.abs(np.diff(p, axis=0))
    rel = d / p[:-1]
    ch = d >= 0.005
    assert ch.any()
    floor = np.array([rm.floor_at(t, rm.cost_at(t))[riv] for t in range(1, 200)])
    lifted = res['P'][1:, riv] <= floor * 1.0001 + 0.011
    assert np.all((rel >= 0.0099) | lifted | ~ch), rel[ch & ~lifted & (rel < 0.0099)]


# ============================================================================================ entry / exit
def test_exit_after_180_low_share_days(eng):
    w = tiny_world(8)
    pth = _prep_world(w, ('toys',))
    cw = w.cats['toys']
    cw.shops.algo[:] = False
    rm, m = _market_for(w, 'toys', pth)
    S_ = cw.shops.S
    shares = np.zeros(S_)
    shares[1], shares[2] = 0.995, 0.005                                     # rival 2 below 1 %
    for t in range(179):
        rm.reprice(m, t, rm.cost_at(t))
        ev = rm.entry_exit(m, t, shares, 0.18)
        assert ev == [] and m.shops.active[2]
    rm.reprice(m, 179, rm.cost_at(179))
    ev = rm.entry_exit(m, 179, shares, 0.18)
    assert [e['kind'] for e in ev] == ['exit'] and not m.shops.active[2] and m.shops.exited_day[2] == 179
    assert not m.items.listed[cw.items.owner == 2].any()
    # the last active rival never exits
    shares2 = np.zeros(S_)
    shares2[1] = 0.001
    shares2[0] = 0.999
    for t in range(180, 400):
        assert rm.entry_exit(m, t, shares2, 0.18) == []
    assert m.shops.active[1]
    # an algorithmic shop with a low share but not at its floor does not exit
    w2 = tiny_world(8)
    pth2 = _prep_world(w2, ('toys',))
    w2.cats['toys'].shops.algo[:] = True
    rm2, m2 = _market_for(w2, 'toys', pth2)
    for t in range(200):
        rm2.reprice(m2, t, rm2.cost_at(t))
        assert rm2.entry_exit(m2, t, shares, 0.18) == []


def test_entry_after_60_high_margin_days(eng):
    w = tiny_world(9)
    pth = _prep_world(w, ('apparel',))
    cw = w.cats['apparel']
    rm, m = _market_for(w, 'apparel', pth)
    e = cw.shops.S - 1
    m.items.listed[cw.items.owner == e] = False
    # give the entrant items (the fake world has none): take two reserve templates of k 0 / 1
    res = np.flatnonzero(cw.items.owner == -1)[:2]
    cw.items.owner[res] = e
    rm = RV.RivalMarket(w, cw, pth)
    shares = np.zeros(cw.shops.S)
    shares[1:cw.shops.R + 1] = 1.0 / cw.shops.R
    rm.entry_exit(m, -1, shares, 0.10)                                      # warm end: cm0 = 0.10
    for t in range(59):
        assert rm.entry_exit(m, t, shares, 0.16) == []
    ev = rm.entry_exit(m, 59, shares, 0.16)
    assert [x['kind'] for x in ev] == ['entry'] and m.shops.active[e] and m.shops.entered_day[e] == 59
    js = np.flatnonzero(cw.items.owner == e)
    assert m.items.listed[js].all() and np.all(m.items.nrev365[js] == np.round(m.items.nrev365[js]))
    assert np.all(m.items.nrev_ring[:, js].sum(0) == m.items.nrev365[js])
    assert np.allclose(m.items.P[js], np.round(rm.pbar(59)[js] * 100) / 100, atol=0.011)
    assert m.shops.G[e] == 0 and m.shops.orders_total[e] == 0 and m.rcust.mass[e].sum() == 0
    # margin below 1.5 x cm0 resets the counter
    assert m.shops.high_margin_days[0] == 0


# ============================================================================================ composition and twins
def _sim_stub_day(rm, w, c, m, pth, t, run_seed):
    """the WP7 Sim's T3-T9 sequence for one category with our shop absent (sim.Sim.step, ours=None)."""
    cw = w.cats[c]
    cost = rm.cost_at(t)
    m.rival_cost = cost
    rm.reprice(m, t, cost, frozen_shops=())
    shares, margin = rm.entry_inputs(m, t)
    rm.entry_exit(m, t, shares, margin)
    st = demand.prepare_state(w, cw, m, pth, t, run_seed)
    dayads = ads.prepare_ads(w, cw, m, pth, t, st, 0.8, ads_off=False, rival_cm=rm.contribution_margin(m, t))
    tables = demand.consideration_tables(w, cw, m, st, dayads)
    N = demand.arrivals(w, cw, pth, run_seed, t, z_neutral=False)
    rday = demand.rival_expected(w, cw, m, tables, dayads, pth, t, N, None)
    Nk = np.asarray(N['N'], float).reshape(9, -1).sum(1)
    ads.impressions_head(dayads, Nk * st.p_head + rday.repeat['searches'][:9])
    ads.accrue(cw, m, t, rday.revenue_shop, dayads, N['mean_N'], w.targets['lambda_G'])
    rm.post_sales(m, t, rday)
    return rday


def test_dn_identity_against_sim_stub(eng):
    """D101 with a stub Sim (WP7's Sim needs WP4's demand): rival_only_run(arrivals='realised', run_seed=0) and the
    Sim's composition with ours=None give the same rival revenues to 1e-9 over 365 days."""
    w = tiny_world(10)
    _prep_world(w, ('toys',))
    res = RV.rival_only_run(w, 'toys', 365, arrivals='realised', run_seed=0, record=('revenue_shop', 'P'))
    m = copy.deepcopy(w.warm['toys'])
    m.shops.active[0] = False
    m.shops.store_open[0] = False
    pth = P.build_paths(w, -400, 400)
    rm = RV.RivalMarket(w, w.cats['toys'], pth)
    rev = []
    for t in range(365):
        rday = _sim_stub_day(rm, w, 'toys', m, pth, t, 0)
        rev.append(np.asarray(rday.revenue_shop).copy())
    rev = np.array(rev)
    assert np.max(np.abs(rev - res['revenue_shop'])) <= 1e-9 * max(1.0, np.abs(rev).max())
    assert rev[:, 1:].sum() > 0
    # 'expected' and 'realised' arrivals differ (Poisson noise) but agree on average
    res_e = RV.rival_only_run(w, 'toys', 365, arrivals='expected', record=('revenue_shop',))
    a, b = res_e['revenue_shop'][:, 1:].sum(), res['revenue_shop'][:, 1:].sum()
    assert a != b and abs(a / b - 1) < 0.05


def test_rival_only_run_perturbations(eng):
    w = tiny_world(11)
    _prep_world(w, ('apparel',))
    base = RV.rival_only_run(w, 'apparel', 70, record=('P', 'contribution_shop', 'units'))
    # R04: price_mult on shop 1 during days 28-59 only
    pm = RV.rival_only_run(w, 'apparel', 70, price_mult={1: 1.05}, price_days=range(28, 60), frozen_shops=(2,),
                           record=('P', 'contribution_shop', 'units'))
    own = w.cats['apparel'].items.owner
    j1 = own == 1
    j2 = own == 2
    assert np.allclose(pm['P'][:28, j1], base['P'][:28, j1])
    ratio = pm['P'][28:60, j1] / base['P'][28:60, j1]
    assert np.all(np.abs(ratio - 1.05) < 0.02)
    assert np.all(pm['P'][:, j2] == pm['P'][0, j2][None, :])                # frozen shop keeps its prices
    # RO-len: leniency +0.1 on shop 1 raises its return rate -> lower contribution per unit at equal units
    ln = RV.rival_only_run(w, 'apparel', 10, leniency_delta={1: 0.1}, record=('contribution_shop', 'units'))
    b10 = RV.rival_only_run(w, 'apparel', 10, record=('contribution_shop', 'units'))
    assert ln['market'].shops.leniency[1] == pytest.approx(w.cats['apparel'].shops.leniency[1] + 0.1)
    assert np.all(ln['contribution_shop'][:, 1] < b10['contribution_shop'][:, 1])
    # RO-ad: budgets x 2 for shop 1 from day 0 and after every weekly re-solve, bids re-solved
    eng.calls.clear()
    ad = RV.rival_only_run(w, 'apparel', 15, budget_mult={1: 2.0}, record=('units',))
    solves = [x for x in eng.calls if x[0] == 'solve_rival_bids']
    assert len(solves) == 1 + sum(1 for d in range(1, 15) if C.weekday(d) == 0)
    b0 = w.warm['apparel'].ads.budget
    assert np.allclose(solves[0][1][:9, 1], 2 * b0[:9, 1]) and np.allclose(solves[0][1][:9, 2], b0[:9, 2])
    # the second prepare_ads call of a re-solve day keeps the solved bids (resolve_bids=False) and gets rival_cm
    pa = [x for x in eng.calls if x[0] == 'prepare_ads']
    assert any(x[3] is False for x in pa) and all(x[2] is not None for x in pa)
    # RO-promo: injected single-item weeks, skipped list reported
    j = int(np.flatnonzero(own == 1)[0])
    pr = RV.rival_only_run(w, 'apparel', 20, inject_promos=[(3, [j])], record=('P', 'units'))
    if (3, j) not in pr['promo_skipped']:
        assert np.all(pr['P'][3:10, j] < base['P'][3:10, j] * 0.9)
        assert pr['units'][3:10, j].sum() > base['units'][3:10, j].sum()


def _twin_digest(w, j, **kw):
    import hashlib
    h = hashlib.sha256()
    for extra in (dict(), dict(inject_promos=[(3, [j])])):
        r = RV.rival_only_run(w, 'apparel', 30, record=('P', 'units', 'contribution_shop', 'regular_P'), **extra, **kw)
        for k in ('P', 'units', 'contribution_shop', 'regular_P'):
            h.update(np.ascontiguousarray(r[k]).tobytes())
        h.update(repr(r['promo_skipped']).encode())
    return h.hexdigest()


# digest of the twin outputs computed with the code BEFORE finalize_eplus F3 (natural_promos / clean_start did not exist)
F3_PRE_DIGEST = '9652d85ab571b224f6cf4586f4979699c1bd7990e792400378e5fe5f32486613'


def test_rival_only_run_defaults_unchanged_by_twin_options(eng):
    """finalize_eplus F3: with the defaults (natural_promos=True, clean_start=False) the twin outputs equal those before
    the change, bit for bit."""
    w = tiny_world(11)
    _prep_world(w, ('apparel',))
    j = int(np.flatnonzero(w.cats['apparel'].items.owner == 1)[0])
    d = _twin_digest(w, j)
    assert d == F3_PRE_DIGEST
    assert _twin_digest(w, j, natural_promos=True, clean_start=False) == d


def _warm_in_promotion(w, c, s, until=5, depth=0.2):
    """put shop s of the warm state in a running natural promotion (P < regular_P, deal history, shop state)."""
    m = w.warm[c]
    dy = m.items
    js = np.flatnonzero(w.cats[c].items.owner == s)
    dy.promo_until[js] = until
    dy.promo_depth[js] = depth
    dy.P[js] = np.round(dy.regular_P[js] * (1 - depth) * 100) / 100
    dy.p[js] = dy.P[js] - dy.shipfee[js]
    dy.deal_ring[:, js] = 1
    ex = m.extra.get('rivals')
    if ex is not None:
        ex['shop_promo_until'][s] = until
        ex['shop_promo_depth'][s] = depth
    return js


def test_clean_twin_has_no_promotion_and_injection_gets_its_week(eng):
    """finalize_eplus F3: natural_promos=False, clean_start=True and no injection -> no rival item has P < regular_P on
    any day (a running warm-end promotion is cleared); an injected item gets its 7-day promotion (realised depth <=
    0.195; smaller where the s8 floor binds -- the floor is not changed)."""
    w = tiny_world(11)
    _prep_world(w, ('apparel',))
    own = w.cats['apparel'].items.owner
    riv = own >= 1
    js = _warm_in_promotion(w, 'apparel', 1)
    dirty = RV.rival_only_run(w, 'apparel', 40, record=('P', 'regular_P'))
    assert (dirty['P'][0, js] < dirty['regular_P'][0, js] - 1e-9).any()          # the default twin keeps it
    cl = RV.rival_only_run(w, 'apparel', 40, record=('P', 'regular_P'), natural_promos=False, clean_start=True)
    assert not (cl['P'][:, riv] < cl['regular_P'][:, riv] - 1e-9).any()
    m0 = cl['market']
    assert m0.extra['rivals']['shop_promo_until'].max() < 0
    # the warm state itself is not touched (deep copy)
    assert (w.warm['apparel'].items.promo_until[js] == 5).all()
    j = int(js[0])
    inj = RV.rival_only_run(w, 'apparel', 40, record=('P', 'regular_P'), natural_promos=False, clean_start=True,
                            inject_promos=[(7, [j])])
    assert inj['promo_skipped'] == []
    P, R = inj['P'][:, j], inj['regular_P'][:, j]
    depth = 1 - P[7:14] / R[7:14]
    assert np.all(depth > 0) and np.all(depth <= 0.195 + 0.006)
    assert np.all(P[:7] == R[:7]) and np.all(P[14:] == R[14:])
    others = riv & (np.arange(len(own)) != j)
    assert not (inj['P'][:, others] < inj['regular_P'][:, others] - 1e-9).any()


def test_step_day_records_and_season_option(eng):
    w = tiny_world(12)
    pth = _prep_world(w, ('toys',))
    rm = RV.RivalMarket(w, w.cats['toys'], pth)
    m = copy.deepcopy(w.warm['toys'])
    m.shops.active[0] = False
    rec = rm.step_day(m, 0, options=dict(season=1.0))
    for k in ('units', 'revenue_shop', 'orders_shop', 'contribution_shop', 'P', 'p', 'promo', 'clicks', 'spend',
              'events', 'price_changes', 'visits'):
        assert k in rec
    cw = w.cats['toys']
    d = C.doy(0)
    mN = cw.params.M * 1.0                                                  # season override: S_day H_norm replaced by 1
    assert rec['mean_N'] == pytest.approx(mN)
    assert m.day == 0 and np.all(m.items.units_ring[0, cw.items.owner >= 1] == rec['units'][cw.items.owner >= 1])
    assert np.allclose(m.shops.revenue_ring[0, 1:], rec['revenue_shop'][1:])


def test_rival_only_day_timing_realistic(eng):
    """DESIGN 6.5 gate (one rival-only day <= 25 ms on realistic_world).  demand / ads are stubs here (WP4's rival path
    is not implemented), so this measures the WP2 share: reprice + entry/exit + contribution margin + post_sales +
    composition overhead.  The full gate needs WP4's prepare_state / consideration_tables / rival_expected."""
    w = realistic_world(0)
    _prep_world(w)
    rm = RV.RivalMarket(w, w.cats['toys'], P.build_paths(w, -400, 400))
    m = copy.deepcopy(w.warm['toys'])
    m.shops.active[0] = False
    for t in range(5):
        rm.step_day(m, t)
    t0 = time.perf_counter()
    nd = 60
    for t in range(5, 5 + nd):
        rm.step_day(m, t)
    per = (time.perf_counter() - t0) / nd
    t0 = time.perf_counter()
    for t in range(5 + nd, 5 + 2 * nd):
        rm.reprice(m, t, rm.cost_at(t))
    rp = (time.perf_counter() - t0) / nd
    print('\nWP2 rival-only day (stub engine): %.2f ms per day, reprice %.2f ms' % (1e3 * per, 1e3 * rp))
    assert per < 0.025


def test_ro_tariff_twin_uses_shocked_cost_paths(eng):
    """RO-tariff (R27 / R28 input): a +20-point tariff from day 40 enters c_D,j(t) from the next month start through
    logistics.cost_paths on the shocked paths (computed once at the twin's start); cost-plus rivals pass part of it on."""
    w = tiny_world(13)
    _prep_world(w, ('toys',))
    cw = w.cats['toys']
    cw.shops.algo[:] = False
    cw.shops.hazard[1:] = 0.2
    cw.shops.rho_cp[1:] = 0.5
    cw.shops.promo_p[1:] = 1e-9
    sh = [dict(series='tariff_extra', day=40, add=0.20)]
    base = RV.rival_only_run(w, 'toys', 120, record=('cost', 'p'))
    shock = RV.rival_only_run(w, 'toys', 120, shocks=sh, record=('cost', 'p'))
    ms = np.array(C.first_of_months(0, 120))
    first = int(ms[ms >= 40][0])
    d = shock['cost'] - base['cost']
    assert np.allclose(d[:first], 0.0)
    riv = cw.items.owner >= 1
    assert np.all(d[first:, riv] >= 0.2 * cw.items.c0[riv] - 1e-9)
    # pass-through on average (item paths differ by the hysteresis timing, so not item by item)
    assert np.mean(np.log(shock['p'][-1, riv] / base['p'][-1, riv])) > 0.01
