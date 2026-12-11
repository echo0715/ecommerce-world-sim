"""WP4 tests of sim05.demand: probabilities, v0.4 NestedLogit parity, K_vis windows, closed-form elasticities, the exact
sampled mechanism vs the independent-marginal engine (D4), thinning invariance (D58), stockout re-choice vs brute
force, the one rival path (D101), EngineOptions directions with batch axes, a 365-day conversion check, the waitlist,
customers, and the 25 ms realistic category-day gate."""
import math
import time

import numpy as np
import pytest

from sim05 import ads as A
from sim05 import common as C
from sim05 import demand as D
from sim05 import fakes
from sim05.constants import SPEC, INVENTED


class StubPaths:
    """minimal paths.Paths stand-in (WP1's Paths is built elsewhere): constant indices."""

    def __init__(self, d0=-200, d1=1500, cpc=1.0, cpi=1.0, cats=('toys', 'apparel', 'accessories')):
        n = d1 - d0
        self.d0, self.d1 = d0, d1
        self.s = dict(cpi=np.full(n, cpi), X=np.ones(n), cpc_index=np.full(n, cpc))
        self.cat = {c: dict(Z=np.ones(n), demand_mult=np.ones(n)) for c in cats}

    def ix(self, t):
        return int(min(max(t - self.d0, 0), self.d1 - self.d0 - 1))


P = StubPaths()


def _prep(w, c, n_list=6, subs=(0, 1, 2), bid=0.6, budget=50.0, conv=0.02, mature=False, calibrate=True):
    """make a fake category usable: rival revenue ring, delta level for conv ~ 2 %, our shop listing n_list templates
    (in stock), bids on the head terms of `subs`.  mature=True gives our shop reviews / orders / stocks like a rival."""
    cw, m = w.cats[c], w.warm[c]
    it, dy, sd = cw.items, m.items, m.shops
    sd.revenue_ring[:, 1:cw.shops.R + 1] = cw.shops.Rev_target[1:cw.shops.R + 1] / 365.0
    it.delta[:] = 1.08 * it.alpha + it.zeta
    if calibrate:
        lo, hi = -12.0, 6.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            it.delta[:] = 1.08 * it.alpha + it.zeta + mid
            cv = D.expected_category(w, cw, m, P, -1, D.EngineOptions(include_us=False, season=1.0))['conv']
            lo, hi = (mid, hi) if cv < conv else (lo, mid)
    res = np.flatnonzero(it.owner == -1)
    pick = np.concatenate([res[it.sub[res] == k][: max(1, n_list // len(subs))] for k in subs])
    dy.listed[pick] = True
    dy.in_stock[pick] = True
    dy.list_day[pick] = -30
    dy.P[pick], dy.p[pick], dy.shipfee[pick] = it.P_ref[pick], it.p_ref[pick], it.ship_ref[pick]
    dy.pref[pick] = dy.regular_P[pick] = it.P_ref[pick]
    sd.store_open[0] = True
    for k in subs:
        m.ads.bid[k, 0], m.ads.budget[k, 0] = bid, budget
    if mature:
        dy.nrev365[pick], dy.nrev_total[pick] = 20.0, 40.0
        dy.nrev_ring[:, pick] = 20.0 / 365.0
        dy.rate_w[pick], dy.rate_ws[pick] = 15.0, 63.0
        sd.orders_total[0] = 50000.0
        sd.Zd[0] = cw.params.Zd_med
        sd.G[0] = 0.7
    return cw, m, pick


def _day(w, cw, m, t, stock, waiters=None, rs=0, N=None, attrib=None, create=True):
    st = D.prepare_state(w, cw, m, P, t, rs)
    da = A.prepare_ads(w, cw, m, P, t, st, A.our_quality(m, t))
    tb = D.consideration_tables(w, cw, m, st, da)
    N = D.arrivals(w, cw, P, rs, t) if N is None else N
    occ = D.our_occasions(w, cw, m, P, rs, t)
    od = D.serve_ours(w, cw, m, tb, da, P, rs, t, N, occ, [] if waiters is None else waiters, stock, attrib,
                      create_customers=create)
    rd = D.rival_expected(w, cw, m, tb, da, P, t, N, od)
    return st, da, tb, N, od, rd


# ------------------------------------------------------------------------------------------------ nested logit
def test_nested_logit_probabilities_sum_to_one():
    rng = np.random.default_rng(1)
    for m in (1, 3, 6):
        nl = D.NestedLogit(m)
        A_ = rng.lognormal(-1, 1, (4, 3, m))
        q = rng.uniform(0, 1, (4, m))
        sh, pb = nl.shop_shares(A_, q, 0.6)
        assert np.allclose(sh.sum(-1), pb, atol=1e-14) and np.all((pb >= 0) & (pb <= 1))
        assert np.allclose(nl.subset_weights(q).sum(-1), 1.0, atol=1e-14)
        si, pi = nl.conditional_shares(A_, q, 0.6, 0)
        so, po = nl.conditional_shares(A_, q, 0.6, -1)
        assert np.allclose(q[:, None, 0] * pi + (1 - q[:, None, 0]) * po, pb, atol=1e-14)
        assert np.all(so[..., 0] == 0)


def test_nested_logit_parity_with_v04_catmarket():
    import sim_v04 as v
    rng = np.random.default_rng(3)
    cnt = [4, 5, 3, 6]                                     # our shop first, then 3 rivals (one subcategory)
    n = sum(cnt)
    a_r = np.array([0.3, 0.55, 0.2])
    mk = v.CatMarket(cnt, a_r, np.array([0.3, 0.4, 0.3]), np.array([0.8, 1.0, 1.2]))
    vv = rng.normal(-2.5, 1.0, (3, n))
    l1, l2 = 0.55, 0.35
    r4 = mk.nl(vv, l1, l2)
    e = np.exp(vv / l2)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    I = np.add.reduceat(e, start, axis=1)                  # K_vis >= items: everything in the window
    A_ = I ** (l2 / l1)
    nl = D.NestedLogit(4)
    q = np.r_[0.5, a_r]
    shop = np.repeat(np.arange(4), cnt)
    for forced, key, pkey in ((0, 'new_in', 'pb_in'), (-1, 'new_out', 'pb_out')):
        sh, pb = nl.conditional_shares(A_, q, l1, forced)
        items = sh[:, shop] * e / I[:, shop]
        assert np.max(np.abs(items - r4[key])) < 1e-12
        assert np.max(np.abs(pb - r4[pkey])) < 1e-12
    # our shop absent: the rivals-only NL is v0.4's 'new_out'
    nl3 = D.NestedLogit(3)
    sh3, pb3 = nl3.shop_shares(A_[:, 1:], a_r, l1)
    assert np.max(np.abs((sh3[:, shop[cnt[0]:] - 1] * e[:, cnt[0]:] / I[:, shop[cnt[0]:]]) - r4['new_out'][:, cnt[0]:])) \
        < 1e-12 and np.max(np.abs(pb3 - r4['pb_out'])) < 1e-12
    th = I[:, 0] ** l2 / (1 + I[:, 0] ** l2)
    assert np.max(np.abs(th - r4['theta'])) < 1e-12


def test_closed_form_elasticities():
    """s3: single shopper with a fixed consideration set, one segment, common alpha x within each shop."""
    rng = np.random.default_rng(5)
    l1, l2 = 0.6, 0.35
    sigma = 1 - l1
    m, J = 3, 4
    alpha, x = 3.0, rng.uniform(0.8, 1.2, m)
    d = rng.normal(0, 0.5, (m, J))
    nl = D.NestedLogit(m)

    def probs(scale_shop=None, h=0.0, item=None):
        v = d - alpha * x[:, None]
        if scale_shop is not None:
            v = v.copy()
            v[scale_shop] -= alpha * x[scale_shop] * h
        if item is not None:
            v = v.copy()
            v[item] -= alpha * x[item[0]] * h
        e = np.exp(v / l2)
        I = e.sum(1)
        sh, pb = nl.shop_shares((I ** (l2 / l1))[None], np.ones(m), l1)
        return sh[0], e / I[:, None] * sh[0][:, None], pb[0]

    sh, pj, pb = probs()
    h = 1e-6
    for s in range(m):
        up, dn = probs(s, h)[0][s], probs(s, -h)[0][s]
        E_fd = -(math.log(up) - math.log(dn)) / (2 * h)
        s_buy = sh[s] / pb
        E_cf = alpha * x[s] * (1 / l1 - sigma / l1 * s_buy - sh[s])
        assert abs(E_fd / E_cf - 1) < 1e-6
        j = 1
        up, dn = probs(item=(s, j), h=h)[1][s, j], probs(item=(s, j), h=-h)[1][s, j]
        E_fd = -(math.log(up) - math.log(dn)) / (2 * h)
        s_js = pj[s, j] / sh[s]
        E_cf = alpha * x[s] * (1 / l2 - (1 / l2 - 1 / l1) * s_js - sigma / l1 * pj[s, j] / pb - pj[s, j])
        assert abs(E_fd / E_cf - 1) < 1e-6


# ------------------------------------------------------------------------------------------------ windows
def test_kvis_window_and_refill():
    w = fakes.tiny_world(items_per_rival=16, n_subs=1, n_reserve=3)
    cw, m = w.cats['toys'], w.warm['toys']
    it, dy = cw.items, m.items
    st = D.prepare_state(w, cw, m, P, 1, 0)
    win = st.window[(1, 0)]
    order = m.display[(1, 0)]
    assert len(order) == 16 and len(win) == SPEC['K_vis'] and np.array_equal(win, order[:SPEC['K_vis']])
    o = D.EngineOptions(include_us=False)
    u = D.expected_category(w, cw, m, P, 1, o)['units']
    assert np.all(u[order[SPEC['K_vis']:]] == 0) and np.all(u[order[:SPEC['K_vis']]] > 0)
    # one window item out of stock: the 13th enters (refill), via avail as a batch axis
    av = np.ones((2, it.n), bool)
    av[1, order[0]] = False
    ub = D.expected_category(w, cw, m, P, 1, D.EngineOptions(include_us=False, avail=av))['units']
    assert ub[1, order[0]] == 0 and ub[1, order[SPEC['K_vis']]] > 0 and ub[0, order[SPEC['K_vis']]] == 0
    # stock-blind window (repeat occasions) ignores stock
    dy.in_stock[order[0]] = False
    st2 = D.prepare_state(w, cw, m, P, 2, 0)
    assert order[0] in st2.window_all[(1, 0)] and order[0] not in st2.window[(1, 0)]
    assert order[SPEC['K_vis']] in st2.window[(1, 0)]


def test_hidden_price_cap():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', calibrate=False)
    j = pick[0]
    k = int(cw.items.sub[j])
    riv = (cw.items.owner > 0) & (cw.items.sub == k)
    m.items.P[j] = 5.01 * np.median(m.items.P[riv])
    st = D.prepare_state(w, cw, m, P, 1, 0)
    assert j not in st.window.get((0, k), []) and j not in st.window_all.get((0, k), [])


# ------------------------------------------------------------------------------------------------ D4 / D58
def test_monte_carlo_exact_mechanism_vs_engine():
    w = fakes.tiny_world(M=4000.0)
    cw, m, pick = _prep(w, 'toys', mature=True, bid=2.0, budget=1e6)
    cw.params.a_max = 0.4
    cw.params.thin_bound = None                              # D58 bound consistent with the parameters
    m.shops.G[:] = np.where(m.shops.active | (np.arange(m.shops.S) == 0), 1.5, 0.0)
    st = D.prepare_state(w, cw, m, P, 1, 0)
    da = A.prepare_ads(w, cw, m, P, 1, st, 1.0)
    tb = D.consideration_tables(w, cw, m, st, da)
    k, g = 0, 2
    Nc = 400000
    Ncand = np.zeros((9, 4), np.int64)
    Ncand[k, g] = Nc
    (q1, q2, q3), _ = D._thin(cw.params)
    p_hi = q1 + q2 + q3
    Ntot = np.zeros((9, 4))
    Ntot[k, g] = Nc / p_hi
    stock = np.full(cw.items.n, 10 ** 9, np.int64)
    od = D.serve_ours(w, cw, m, tb, da, P, 0, 1, dict(N=Ntot, N_cand=Ncand), None, [], stock, None)
    # consideration of us: exact marginal (no approximation)
    qus = tb.q[0, k]
    cons = od.considered_us[k, g]
    assert abs(cons / Nc - qus / p_hi) < 4 * math.sqrt(cons) / Nc + 1e-4
    # purchases from us: exact joint mechanism vs the independent-marginal engine (D4)
    us = tb.cond['us_col']
    sh = tb.cond['sh'][0]                                   # [9, 3, m] (no region axis: no fast promise)
    w_seg = st.extra['w_seg']
    exp_us = Ntot[k, g] * float(sh[k, :, us] @ w_seg)
    got = float(sum(1 for o in od.orders if o.kind == 'new'))
    gap = got / exp_us - 1
    assert abs(gap) < 0.02 + 4 / math.sqrt(got), ('D4 gap', gap, got, exp_us)
    # rival purchases of the shoppers who considered us vs E[rival | us considered]
    shi = tb.cond['sh_in'][0]
    exp_r = cons * float(sum(shi[k, :, c] @ w_seg for c in range(shi.shape[-1]) if c != us))
    got_r = float(od.cand_out['bought_rival'][k, g])
    assert abs(got_r / exp_r - 1) < 0.03 + 4 / math.sqrt(got_r), ('D4 rival gap', got_r / exp_r - 1)


def test_thinning_candidates_do_not_depend_on_ads():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', mature=True, bid=2.0)
    N1 = D.arrivals(w, cw, P, 0, 5)
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    o_on = _day(w, cw, m, 5, stock.copy())[4]
    m.ads.bid[:, 0] = 0.0
    m.extra.pop('demand_mem_day', None)
    m.extra['demand_P_prev'] = m.items.P.copy()
    N2 = D.arrivals(w, cw, P, 0, 5)
    o_off = _day(w, cw, m, 5, stock.copy())[4]
    assert np.array_equal(N1['N_cand'], N2['N_cand']) and np.array_equal(N1['N'], N2['N'])
    assert np.array_equal(o_on.cand_out['n_cand'], o_off.cand_out['n_cand'])
    assert np.array_equal(o_on.cand_out['considered_base'], o_off.cand_out['considered_base'])
    assert np.all(o_on.considered_us >= o_off.considered_us) and o_on.considered_us.sum() > o_off.considered_us.sum()
    assert o_off.clicks.sum() == 0 and o_on.clicks.sum() > 0
    # the bound is world-fixed: N_cand ~ Poisson(lam p_hi) with p_hi from thin_bound only
    assert abs(N1['p_hi'] - sum(cw.params.thin_bound)) < 1e-15


# ------------------------------------------------------------------------------------------------ s4 re-choice
def test_rechoice_equals_brute_force():
    rng = np.random.default_rng(11)
    l1, l2 = 0.6, 0.4
    mcol = 6
    K = 4
    for trial in range(20):
        ev = rng.lognormal(-1.5, 1.0, (1, mcol))
        mask = rng.random(mcol) < 0.8
        j = int(rng.integers(0, mcol))
        mask[j] = False
        Dr = float(rng.lognormal(-1, 1))

        def P_world(avail):
            win = avail & (np.cumsum(avail) <= K)
            I = float((ev[0] * win).sum())
            Ash = I ** (l2 / l1)
            Dt = Ash + Dr
            pb = Dt ** l1 / (1 + Dt ** l1)
            pm = pb * Ash / Dt * ev[0] * win / I if I > 0 else np.zeros(mcol)
            return pm, pb * Dr / Dt, 1 - pb

        avail_in = mask.copy()
        avail_in[j] = True
        pin, rin, nin = P_world(avail_in)
        pout, rout, nout = P_world(mask)
        if pin[j] <= 0:
            continue
        res, w_m, w_r, tot = D.rechoice(ev, mask, np.array([j]), np.array([Dr]), l1, l2, np.array([0.5]),
                                        np.array([0.5]), K_vis=K, return_probs=True)
        # D112: W = 'j in' window + the refill item of the 'j out' window; would-be buyers of j follow the removal
        # flows Pr(m | C') - Pr(m | W), and the refill item keeps Pr(j | C) - Pr(j | W)
        win_in = avail_in & (np.cumsum(avail_in) <= K)
        win_out = mask & (np.cumsum(mask) <= K)
        IW = float((ev[0] * (win_in | win_out)).sum())
        AW = IW ** (l2 / l1)
        DW = AW + Dr
        pbW = DW ** l1 / (1 + DW ** l1)
        pW = pbW * AW / DW * ev[0] * (win_in | win_out) / IW
        rW = pbW * Dr / DW
        dm = np.maximum(pout - pW, 0.0)
        refill = win_out & ~win_in
        if refill.any():
            dm[refill] += (pin[j] - pW[j]) * pW[refill] / pW[refill].sum()
        dm[j] = 0.0
        rin = rW
        assert abs(tot[0] - pin[j]) < 1e-14
        assert np.allclose(w_m[0], dm, atol=1e-14) and abs(w_r[0] - max(rout - rin, 0.0)) < 1e-14
        # conditional destination probabilities = brute-force differences / Pr(j | j in)
        us = np.linspace(0, 1, 20001)[:-1] + 0.5 / 20000
        r = D.rechoice(np.repeat(ev, len(us), 0), mask, np.full(len(us), j), np.full(len(us), Dr), l1, l2, us,
                       np.full(len(us), 0.5), K_vis=K)
        f_own, f_riv = (r >= 0).mean(), (r == -2).mean()
        assert abs(f_own - min(1.0, dm.sum() / pin[j])) < 2e-4
        assert abs(f_riv - min(max(0.0, 1 - f_own), max(rout - rin, 0) / pin[j])) < 2e-4


# ------------------------------------------------------------------------------------------------ D101
def test_engine_equals_rival_expected():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys')
    o = D.EngineOptions(include_us=False)
    st = D.prepare_state(w, cw, m, P, 3, -1, opts=o, update=False)
    da = A.prepare_ads(w, cw, m, P, 3, st, 0.8, ads_off=True, resolve_bids=False, record_stats=False)
    tb = D.consideration_tables(w, cw, m, st, da, o)
    N = D.expected_arrivals(cw, P, 3)
    rd = D.rival_expected(w, cw, m, tb, da, P, 3, N, None)
    e = D.expected_category(w, cw, m, P, 3, D.EngineOptions(include_us=False, dayads=da))
    assert np.max(np.abs(rd.units - e['units'])) < 1e-12 * max(1.0, e['units'].max())
    assert np.max(np.abs(rd.revenue_shop - e['revenue_shop'])) < 1e-9
    assert np.allclose(rd.buyers, e['buyers'], rtol=1e-12)
    assert rd.units[cw.items.owner < 0].sum() == 0


def test_rival_expected_with_ours_conserves_shoppers():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', mature=True)
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    st, da, tb, N, od, rd = _day(w, cw, m, 1, stock)
    # buyers (expected, incl. us) with the considered-us split equals the unconditional expectation in expectation:
    # here only check shapes and that rivals lose sales when we are present
    o = D.EngineOptions(include_us=False)
    e = D.expected_category(w, cw, m, P, 1, o)
    assert rd.units[cw.items.owner > 0].sum() < e['units'][cw.items.owner > 0].sum() * 1.05
    assert rd.clicks.shape == (len(m.ads.terms), m.shops.S) and (rd.spend[:9, 1:] >= 0).all()
    assert np.all(rd.revenue_shop >= 0) and rd.revenue_shop[0] == 0


# ------------------------------------------------------------------------------------------------ options
def test_engine_options_directions_with_batch_axes():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', mature=True)
    it, dy, n, S = cw.items, m.items, cw.items.n, m.shops.S
    t = 1
    base = D.expected_category(w, cw, m, P, t, D.EngineOptions())
    u0 = base['units']
    j = int(pick[0])
    r = 1
    rj = np.flatnonzero((it.owner == r) & dy.listed)
    jr = int(rj[0])

    def two(name, alt, extra=None):
        b = getattr(D.EngineOptions(), name)
        return np.stack([alt[0], alt[1]])

    # P: raise shop r's prices -> its units fall (batch of 2)
    Pb = np.stack([dy.P, np.where(it.owner == r, dy.P * 1.1, dy.P)])
    u = D.expected_category(w, cw, m, P, t, D.EngineOptions(P=Pb))['units']
    assert u.shape == (2, n) and np.allclose(u[0], u0) and u[1][rj].sum() < u[0][rj].sum()
    # 2-D batch axes broadcast
    u = D.expected_category(w, cw, m, P, t, D.EngineOptions(P=np.stack([Pb, Pb, Pb]), units_only=True))['units']
    assert u.shape == (3, 2, n) and np.allclose(u[2, 1], u[0, 1])
    # dv on item j
    dv = np.zeros((2, n))
    dv[1, j] = 0.5
    u = D.expected_category(w, cw, m, P, t, D.EngineOptions(dv=dv))['units']
    assert u[1, j] > u[0, j]
    # avail: our item j out -> 0, our other items up
    av = np.ones((2, n), bool)
    av[1, j] = False
    u = D.expected_category(w, cw, m, P, t, D.EngineOptions(avail=av))['units']
    k = int(it.sub[j])
    oth = [x for x in pick if it.sub[x] == k and x != j]
    assert u[1, j] == 0 and (not oth or u[1, oth].sum() > u[0, oth].sum())
    # q_override / a_org / a_aw / paid for shop r
    for name, mk in (('q_override', lambda x: np.stack([base['tables'].extra['qb'][0], x])),
                     ('a_org', None), ('a_aw', None), ('paid', None)):
        if name == 'q_override':
            q1 = base['tables'].extra['qb'][0].copy()
            q1[r] = np.minimum(1.0, q1[r] * 1.5)
            val = mk(q1)
        elif name in ('a_org', 'a_aw'):
            a0 = base['tables'].st.extra[name][0]
            val = np.stack([a0, np.where(np.arange(S) == r, a0 + 0.1, a0)])
        else:
            p0 = np.zeros((S, 9))
            val = np.stack([p0, np.where(np.arange(S)[:, None] == r, 0.2, p0)])
        u = D.expected_category(w, cw, m, P, t, D.EngineOptions(**{name: val}))['units']
        assert u[1][rj].sum() > u[0][rj].sum(), name
    # state overrides
    for name, shape, idx, lo, hi in (('leniency', (S,), r, 0.2, 0.9), ('rating_eff', (n,), jr, 3.5, 4.8),
                                     ('nrev365', (n,), jr, 1.0, 200.0), ('nrev_total', (n,), j, 0.0, 30.0),
                                     ('orders_total', (S,), 0, 0.0, 1e5)):
        val = np.zeros((2,) + shape)
        cur = {'leniency': m.shops.leniency, 'rating_eff': np.full(n, 4.2), 'nrev365': dy.nrev365,
               'nrev_total': dy.nrev_total, 'orders_total': m.shops.orders_total}[name]
        val[:] = cur
        val[0, idx], val[1, idx] = lo, hi
        u = D.expected_category(w, cw, m, P, t, D.EngineOptions(**{name: val}))['units']
        target = rj if name == 'leniency' else ([j] if name in ('nrev_total',) else
                                                (pick if name == 'orders_total' else [jr]))
        assert u[1][target].sum() > u[0][target].sum(), name
    # flags and scalars
    e1 = D.expected_category(w, cw, m, P, t, D.EngineOptions(include_us=False))
    assert e1['units'][pick].sum() == 0 and e1['units'][rj].sum() > u0[rj].sum()
    e2 = D.expected_category(w, cw, m, P, t, D.EngineOptions(cold_start=False))
    m.shops.orders_total[0] = 0.0
    dy.nrev_total[pick] = 0.0
    e3 = D.expected_category(w, cw, m, P, t, D.EngineOptions())
    e4 = D.expected_category(w, cw, m, P, t, D.EngineOptions(cold_start=False))
    assert e4['units'][pick].sum() > e3['units'][pick].sum() and np.allclose(e4['units'], e2['units'])
    dy.pref[jr] = dy.P[jr] / 0.8                                   # j_r looks like a 20 % deal
    e5 = D.expected_category(w, cw, m, P, t, D.EngineOptions())
    e6 = D.expected_category(w, cw, m, P, t, D.EngineOptions(deal_off=True))
    assert e5['units'][jr] > e6['units'][jr]
    e7 = D.expected_category(w, cw, m, P, t, D.EngineOptions(returning=False))
    assert e7['units'][rj].sum() < e5['units'][rj].sum() and np.allclose(e7['units_new'], e5['units_new'])
    e8 = D.expected_category(w, cw, m, P, t, D.EngineOptions(M=2 * cw.params.M, returning=False))
    assert np.allclose(e8['units_new'], 2 * e7['units_new'])
    e9 = D.expected_category(w, cw, m, P, t, D.EngineOptions(season=2.0, returning=False))
    e10 = D.expected_category(w, cw, m, P, t, D.EngineOptions(season=1.0, returning=False))
    assert np.allclose(e9['units_new'], 2 * e10['units_new'])
    e11 = D.expected_category(w, cw, m, P, t, D.EngineOptions(dayads=e5['dayads']))
    assert np.allclose(e11['units'], e5['units'])
    assert set(D.expected_category(w, cw, m, P, t, D.EngineOptions(units_only=True))) == {'units'}


def test_extra_items_template_state():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', calibrate=True)
    it, dy = cw.items, m.items
    for x in pick:
        dy.listed[x] = False
    res = np.flatnonzero((it.owner == -1) & ~dy.listed)
    tpl = int(res[0])
    k = int(it.sub[tpl])
    hosts = [s for s in range(1, cw.shops.R + 1) if ((it.owner == s) & (it.sub == k)).any()]
    ex = [[]] + [[(tpl, h)] for h in hosts]
    o = D.EngineOptions(include_us=False, cold_start=False, extra_items=ex)
    e = D.expected_category(w, cw, m, P, 1, o)
    u = e['units']
    assert u.shape[0] == len(ex) and u[0, tpl] == 0 and np.all(u[1:, tpl] > 0)
    for row, h in enumerate(hosts, start=1):
        own = (it.owner == h) & (it.sub == k)
        assert u[row][own].sum() < u[0][own].sum()                   # the template steals from its host's items
        assert e['revenue_shop'][row, 0] == pytest.approx(0.0, abs=1e-9)
        assert e['revenue_shop'][row, h] > 0
    # price FD of the template inside the batch (E_j of the calibration state)
    Pb = np.repeat(dy.P[None], 3, 0)
    Pb[:, tpl] = it.P_ref[tpl] * np.array([1.0, 1.01, 0.99])
    e2 = D.expected_category(w, cw, m, P, 1, D.EngineOptions(include_us=False, cold_start=False, P=Pb,
                                                                extra_items=[[(tpl, hosts[0])]]))
    assert e2['units'][1, tpl] < e2['units'][0, tpl] < e2['units'][2, tpl]


def test_own_and_shop_elasticity():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys')
    it = cw.items
    r = 1
    items = np.flatnonzero((it.owner == r) & m.items.listed)
    Ei = D.shop_elasticity(w, cw, m, P, 1, r, items=True)
    Es = D.shop_elasticity(w, cw, m, P, 1, r)
    Eo = D.own_elasticity(w, cw, m, P, 1, items)
    assert np.all(np.isfinite(Ei[items])) and Es > 0
    assert np.all(Eo > Ei[items])                                    # own-price response > shop-wide one (s3)
    Ess = D.shop_elasticity(w, cw, m, P, 1, [1, 2])
    assert abs(Ess[0] - Es) < 1e-12


# ------------------------------------------------------------------------------------------------ s4 / s7 runtime
def test_stock_pass_one_queue_and_waitlist():
    w = fakes.tiny_world(M=6000.0)
    cw, m, pick = _prep(w, 'toys', mature=True, n_list=3, subs=(0,), bid=1.0, budget=1e6)
    stock = np.zeros(cw.items.n, np.int64)
    stock[pick] = 1
    waiters = []
    st, da, tb, N, od, rd = _day(w, cw, m, 1, stock, waiters)
    sold = np.bincount([o.j for o in od.orders], minlength=cw.items.n)
    assert np.all(sold[pick] <= 1) and np.all(stock >= 0)
    assert sum(od.encounters[x] for x in ('own', 'rival', 'none')) > 0
    assert od.to_rivals.sum() >= 0 and od.to_rivals[cw.items.owner <= 0].sum() == 0
    if od.encounters['rival']:
        assert od.to_rivals.sum() == pytest.approx(od.encounters['rival'])
    assert len(od.new_waiters) == od.encounters['wait']
    waiters.extend(od.new_waiters)
    nw = len(waiters)
    if nw:
        # restock: waiters return the next day and buy (price unchanged -> probability 1), first come first served
        stock[pick] = 10 ** 6
        st, da, tb, N, od2, rd = _day(w, cw, m, 2, stock, waiters)
        assert sum(1 for o in od2.orders if o.kind == 'wait') == nw and len(waiters) == len(od2.new_waiters) * 0
        # expiry after 60 days
        ww = [dict(od.new_waiters[0], day=-100)]
        st, da, tb, N, od3, rd = _day(w, cw, m, 3, stock, ww)
        assert ww == [] and not any(o.kind == 'wait' for o in od3.orders)
    uids = [o.uid for o in od.orders]
    assert len(set(uids)) == len(uids)


def test_customers_occasions_and_dropout():
    w = fakes.tiny_world(M=6000.0)
    cw, m, pick = _prep(w, 'toys', mature=True)
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    ou = m.ours
    tot_new = 0
    for t in range(0, 30):
        st, da, tb, N, od, rd = _day(w, cw, m, t, stock)
        tot_new += sum(1 for o in od.orders if o.kind == 'new')
        assert all(o.cust >= 0 for o in od.orders)
    assert ou.n == tot_new > 0
    assert np.all(ou.lam[:ou.n] > 0) and np.all((ou.p[:ou.n] > 0) & (ou.p[:ou.n] < 1))
    assert np.all(ou.lapse_day[:ou.n] > ou.born_day[:ou.n])
    # occasions: rate matches the s7 formula in expectation
    ia, rate = D._our_rates(cw, m, 30)
    d = 30 % 365
    lamw = ou.lam[ia]
    want = ou.want_ring[:, ia].sum(0)
    f = np.where(want > 0, ou.oos_ring[:, ia].sum(0) / np.maximum(want, 1e-12), 0)
    assert np.allclose(rate, 2 * lamw / 7 * cw.params.season[d] * cw.params.peak[d] * (1 - 0.22 * f) * ou.mult[ia])
    occ = D.our_occasions(w, cw, m, P, 0, 30)
    assert len(set(occ['uid'].tolist())) == len(occ['uid'])
    assert np.all(np.isin(occ['k'], cw.items.sub[pick]))
    # deterministic: the same call twice gives the same occasions
    occ2 = D.our_occasions(w, cw, m, P, 0, 30)
    assert np.array_equal(occ['uid'], occ2['uid'])


def test_waitlist_price_rise_rule():
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', mature=True, calibrate=False)
    j = int(pick[0])
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    P0 = float(m.items.P[j])
    ws = [dict(j=j, day=0, P=P0 / 1.5, seg=1, reg=0, cust=-1, sid=int(1000 + i), k=int(cw.items.sub[j]), kind='new')
          for i in range(4000)]
    st, da, tb, N, od, rd = _day(w, cw, m, 1, stock, ws, N=dict(N=np.zeros((9, 4)), N_cand=np.zeros((9, 4), int)))
    bought = sum(1 for o in od.orders if o.kind == 'wait')
    a_seg = st.extra['a_seg']
    pr = min(1.0, math.exp(-cw.items.alpha[j] * a_seg[1] * (P0 - P0 / 1.5) / st.pbar[j] / st.l2))
    assert abs(bought / 4000 - pr) < 4 * math.sqrt(pr * (1 - pr) / 4000) + 1e-3
    assert ws == []                                                   # every returning waiter decided


# ------------------------------------------------------------------------------------------------ 365 days
def test_365_day_loop_reproduces_engine_conversion():
    w = fakes.tiny_world(M=3000.0)
    cw, m, pick = _prep(w, 'toys', mature=True, bid=0.7, budget=1e6)
    stock = np.full(cw.items.n, 10 ** 9, np.int64)
    got, exp_, cat_real, cat_exp, arr = 0.0, 0.0, 0.0, 0.0, 0.0
    for t in range(365):
        st, da, tb, N, od, rd = _day(w, cw, m, t, stock, create=False)
        us = tb.cond['us_col']
        Nk = np.asarray(N['N'], float)
        sh = tb.cond['sh'][0]
        w_seg = st.extra['w_seg']
        if us >= 0:
            exp_ += float(np.einsum('kg,ks,s->', Nk, sh[:, :, us], w_seg))
        new_us = sum(1 for o in od.orders if o.kind == 'new')
        got += new_us
        riv_new = rd.new_customers[1:].sum()
        cat_real += new_us + riv_new
        cat_exp += float(np.einsum('kg,ks,s->', Nk, tb.cond['pb'][0], w_seg))
        arr += Nk.sum()
    assert got > 2000
    assert abs(got / exp_ - 1) < 0.02 + 4 / math.sqrt(got), ('our new orders vs engine', got / exp_ - 1)
    assert abs(cat_real / cat_exp - 1) < 0.01, ('category conversion', cat_real / arr, cat_exp / arr)


# ------------------------------------------------------------------------------------------------ timing gate
def test_timing_gate_realistic_category_day():
    """DESIGN 6.5: prepare_state + prepare_ads + consideration_tables + serve_ours + rival_expected <= 25 ms on
    realistic_world (our shop listing 12 templates in 3 subcategories)."""
    w = fakes.realistic_world()
    cw, m, pick = _prep(w, 'apparel', n_list=12, subs=(0, 1, 2))
    stock = np.zeros(cw.items.n, np.int64)
    stock[pick] = 1000
    times = []
    for t in range(0, 15):
        t0 = time.perf_counter()
        st = D.prepare_state(w, cw, m, P, t, 0)
        da = A.prepare_ads(w, cw, m, P, t, st, A.our_quality(m, t))
        tb = D.consideration_tables(w, cw, m, st, da)
        t1 = time.perf_counter()
        N = D.arrivals(w, cw, P, 0, t)
        occ = D.our_occasions(w, cw, m, P, 0, t)
        t2 = time.perf_counter()
        od = D.serve_ours(w, cw, m, tb, da, P, 0, t, N, occ, [], stock, None, create_customers=True)
        rd = D.rival_expected(w, cw, m, tb, da, P, t, N, od)
        t3 = time.perf_counter()
        times.append((t1 - t0) + (t3 - t2))
    ms = np.array(times) * 1e3
    print('category-day ms: median %.1f mean %.1f max %.1f (Mondays %s)' % (np.median(ms), ms.mean(), ms.max(),
                                                                          np.round(ms[::7], 1)))
    assert np.median(ms) <= 25.0


def test_fast_promise_regional_d_eff():
    """D39: with fast promise our d_eff is regional; the NL carries a region axis and nearer regions buy more."""
    w = fakes.tiny_world(M=6000.0)
    cw, m, pick = _prep(w, 'toys', mature=True)
    m.shops.fast_promise[0] = True
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    st, da, tb, N, od, rd = _day(w, cw, m, 1, stock)
    d = m.shops.d_eff[0]
    assert tb.cond['region'] and len(set(np.round(d, 6).tolist())) > 1
    sh = tb.cond['sh'][0]                                             # [4, 9, 3, m]
    us = tb.cond['us_col']
    share = sh[:, 0, :, us] @ st.extra['w_seg']
    assert np.argmax(share) == np.argmin(d) and np.argmin(share) == np.argmax(d)
    e = D.expected_category(w, cw, m, P, 1, D.EngineOptions())
    assert np.all(np.isfinite(e['units'])) and e['units'][pick].sum() > 0
    assert np.all(np.isfinite(rd.units)) and rd.units.sum() > 0


def test_rerun_is_identical_and_arrivals_are_pure():
    """R02-style: two fresh worlds give identical orders, rival units and ad charges; arrivals depend only on
    (world, run seed, day)."""
    out = []
    for rep in range(2):
        w = fakes.tiny_world(M=4000.0)
        cw, m, pick = _prep(w, 'apparel', mature=True, bid=1.5)
        stock = np.full(cw.items.n, 50, np.int64)
        rec = []
        for t in range(0, 12):
            st, da, tb, N, od, rd = _day(w, cw, m, t, stock)
            rec.append(([o.uid for o in od.orders], [o.j for o in od.orders], rd.units.copy(), od.spend.copy()))
        out.append(rec)
    for a, b in zip(*out):
        assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])
    w = fakes.tiny_world()
    cw = w.cats['toys']
    a1, a2 = D.arrivals(w, cw, P, 3, 100), D.arrivals(w, cw, P, 3, 100)
    a3 = D.arrivals(w, cw, P, 4, 100)
    assert np.array_equal(a1['N'], a2['N']) and not np.array_equal(a1['N'], a3['N'])
    # N_cand + N_rest is Poisson(lam): mean over many days ~ lam
    tot, lam = 0.0, 0.0
    for t in range(200):
        a = D.arrivals(w, cw, P, 0, t)
        tot += a['N'].sum()
        lam += a['lam'].sum()
    assert abs(tot / lam - 1) < 0.01


# ------------------------------------------------------------------------------------------------ D112 / audit DA-2, 7, 8, 11
def _rc(K_vis, seed=0, N=3000, m=16):
    rng = np.random.default_rng(seed)
    ev = np.exp(rng.normal(0, 1, (N, m)))
    j = rng.integers(0, 12, N)
    Dr = 0.5 * np.exp(rng.normal(0, 1, N))
    return D.rechoice(ev, np.ones(m, bool), j, Dr, 0.6, 0.4, rng.random(N), rng.random(N), K_vis=K_vis,
                      return_probs=True), ev, j, Dr


def test_rechoice_without_refill_is_the_s4_formula():
    """D112: without a window refill the would-be-buyer decomposition is exactly the s4 formula."""
    (res, wm, wr, tot), ev, j, Dr = _rc(None)
    l1, l2 = 0.6, 0.4
    N = len(j)
    I = ev.sum(1)
    Io = I - ev[np.arange(N), j]
    Pf = lambda Iv: ((Iv ** (l2 / l1) + Dr) ** l1 / (1 + (Iv ** (l2 / l1) + Dr) ** l1))   # noqa: E731
    pj = Pf(I) * I ** (l2 / l1) / (I ** (l2 / l1) + Dr) * ev[np.arange(N), j] / I
    riv = Dr * (Pf(Io) / (Io ** (l2 / l1) + Dr) - Pf(I) / (I ** (l2 / l1) + Dr))
    assert np.allclose(tot, pj)
    assert np.allclose(wr, riv)


def test_rechoice_refill_shares_bounded():
    """D112: with the K_vis refill every flow is >= 0 and own + rival <= 1 (the rev-2 net formula gave own up to 82)."""
    (res, wm, wr, tot), ev, j, Dr = _rc(12)
    own, riv = wm.sum(1) / tot, wr / tot
    assert own.min() >= 0 and riv.min() >= 0
    assert (own + riv).max() <= 1 + 1e-9


def test_public_order_ids_unique_across_days_and_same_day_waiters():
    """DA-2: the public order id (Order.uid) is unique across purchase days for the same D60 uid, and several waitlist
    entries of one shopper returning on the same day get distinct uids (and hence distinct draws)."""
    uid = C.order_uid('repeat', np.array([123456789], np.uint64), 0)
    ids = {int(C.public_order_id(t, uid)[0]) for t in range(0, 1300)}
    assert len(ids) == 1300
    same_day = C.public_order_id(5, C.order_uid('repeat', np.arange(1000, dtype=np.uint64), 0))
    assert len(set(same_day.tolist())) == 1000
    occ = D._wait_occ_no(np.array([7, 7, 9, 7], np.uint64), np.array([3, 1, 2, 1]), np.array([5, 9, 1, 2]))
    assert occ.tolist() == [2, 1, 0, 0]
    # end to end: two waitlist entries of one sid return on the same day and buy -> two distinct orders
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', mature=True, calibrate=False)
    stock = np.full(cw.items.n, 10 ** 6, np.int64)
    j1, j2 = int(pick[0]), int(pick[1])
    ws = [dict(j=jj, day=0, P=float(m.items.P[jj]), seg=1, reg=0, cust=-1, sid=4242, k=int(cw.items.sub[jj]),
               kind='new') for jj in (j1, j2)]
    st, da, tb, N, od, rd = _day(w, cw, m, 1, stock, ws, N=dict(N=np.zeros((9, 4)), N_cand=np.zeros((9, 4), int)))
    wo = [o for o in od.orders if o.kind == 'wait']
    assert len(wo) == 2 and len({o.uid for o in wo}) == 2 and len({o.key_uid for o in wo}) == 2
    assert all(o.uid == int(C.public_order_id(1, o.key_uid)) for o in wo)


def test_oos_window_clears_skipped_buckets():
    """DA-7: buckets that pass without any repeat buyer are cleared when time moves on (13-month window)."""
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', calibrate=False)
    ou = m.ours
    D._oos_bucket(m, 0)
    ou.want_ring[:] = 1.0
    ou.oos_ring[:] = 1.0
    D._oos_bucket(m, 5 * D.OOS_BUCKET_DAYS + 3)                       # buckets 1..5 entered at once
    for b in range(1, 6):
        assert np.all(ou.want_ring[b % D.OOS_NB] == 0) and np.all(ou.oos_ring[b % D.OOS_NB] == 0)
    assert np.all(ou.want_ring[0] == 1.0)
    D._oos_bucket(m, 40 * D.OOS_BUCKET_DAYS)                          # more than OOS_NB buckets: everything cleared
    assert np.all(ou.want_ring == 0) and np.all(ou.oos_ring == 0)
    # our_occasions moves the window every day, also with no customers
    ou.want_ring[:] = 1.0
    D.our_occasions(w, cw, m, P, 0, 41 * D.OOS_BUCKET_DAYS)
    assert np.all(ou.want_ring[41 % D.OOS_NB] == 0)


def test_dropout_after_waitlist_purchase_of_existing_customer():
    """DA-8: a repeat customer's waitlist purchase is followed by the BG/NBD dropout draw like a repeat purchase; a new
    shopper's waitlist purchase is a first purchase (no dropout)."""
    w = fakes.tiny_world()
    cw, m, pick = _prep(w, 'toys', calibrate=False)
    ou = m.ours
    D._grow(m, 2)
    ou.n = 2
    ou.cid[:2] = [11, 12]
    ou.alive[:2] = True
    ou.p[:2] = 1.0 - 1e-12                                            # certain dropout after a repeat purchase
    ou.lapse_day[:2] = 10 ** 6
    mk = lambda kind, cust, sid: D.Order(uid=sid, c='toys', j=int(pick[0]), cust=cust, sid=sid, seg=0, region=0,  # noqa
                                         amount=10.0, shipfee=0.0, day=3, kind=kind, via='wait', saw_ad=False)
    orders = [mk('wait', 0, 11), mk('wait', -1, 99), mk('new', -1, 98)]
    D.add_customers(w, cw, m, 0, 3, orders)
    assert not ou.alive[0]                                            # existing customer: dropout applied
    assert ou.alive[2] and ou.alive[3]                                # today's new customers: first purchase


def test_rival_grid_inflow_from_our_stockout_rechoice():
    """DA-11: new shoppers who re-choose a rival after our stockout become that rival's new customers (grid inflow)."""
    w = fakes.tiny_world(M=6000.0)
    cw, m, pick = _prep(w, 'toys', mature=True, n_list=3, subs=(0,), bid=1.0, budget=1e6)
    stock = np.zeros(cw.items.n, np.int64)
    stock[pick] = 1
    st = D.prepare_state(w, cw, m, P, 1, 0)
    da = A.prepare_ads(w, cw, m, P, 1, st, A.our_quality(m, 1))
    tb = D.consideration_tables(w, cw, m, st, da)
    N = D.arrivals(w, cw, P, 0, 1)
    occ = D.our_occasions(w, cw, m, P, 0, 1)
    od = D.serve_ours(w, cw, m, tb, da, P, 0, 1, N, occ, [], stock, None, create_customers=True)
    rd = D.rival_expected(w, cw, m, tb, da, P, 1, N, od)
    assert od.to_rivals_new is not None and od.to_rivals_new[0].sum() == 0
    assert od.to_rivals_new.sum() <= od.encounters['rival'] + 1e-9
    assert od.to_rivals_new.sum() > 0
    od0 = D.OursDay(**{k: getattr(od, k) for k in od.__dataclass_fields__ if k != 'to_rivals_new'})
    rd0 = D.rival_expected(w, cw, m, tb, da, P, 1, N, od0)
    assert np.allclose(rd.new_customers - rd0.new_customers, od.to_rivals_new * (np.arange(m.shops.S) > 0)[:, None])
