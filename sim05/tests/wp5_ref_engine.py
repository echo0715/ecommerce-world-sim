"""WP5 test helper (owned by WP5, not collected by pytest): a small, self-contained REFERENCE implementation of the
frozen WP2 / WP4 / WP3 / WP1 contracts that calibrate.py calls, so the s11.3 solvers can be tested before (and
independently of) the real producers.  install(monkeypatch) patches sim05.demand / ads / rivals / logistics /
suppliers / wholesale / paths / catalogue attributes for one test.

It follows the spec's formulas (s2 consideration with independent shops and exact subset mixture, s3 utility and the
three-level nested logit with K_vis windows, s7 repeat purchases on the customer grid, D67 returns and contribution) but
is deliberately simple elsewhere: a monotone toy auction (click = ctr1 x/(1+x), cpc ~ e^mu sqrt(x)), no repricing
events except the cost pass-through rule, expected reviews.  It is NOT the WP4 engine; numbers are not acceptance numbers.
"""
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
from scipy import stats as sps

from sim05 import common as C
from sim05 import state as S
from sim05.constants import CATS, SPEC, INVENTED, DELTA_Z_DAY
from sim05 import fakes

HEAD = 9


# ===================================================================================================== paths (WP1)
class RefPaths:
    def __init__(self, world, d0, d1, shocks=()):
        self.world_seed, self.d0, self.d1 = world.seed, int(d0), int(d1)
        self.days = np.arange(d0, d1)
        n = d1 - d0
        self.s = dict(cpi=np.ones(n), cpc_index=np.ones(n), fax=np.full(n, SPEC['FAX']), lcl=np.full(n, SPEC['lcl_rate']),
                      fbx=np.full(n, SPEC['fbx_feu']), fob_index=np.ones(n), X=np.ones(n), L_door=np.full(n, 51.0))
        self.cat = {c: dict(Z=np.ones(n), demand_mult=np.ones(n)) for c in CATS}
        self.tariff_extra = {}
        self.shocks = list(shocks)
        for sh in shocks:
            if sh.get('series') == 'tariff_extra':
                a = self.tariff_extra.setdefault('*', np.zeros(n))
                a[max(0, sh['day'] - d0):] += sh['add']

    def ix(self, t):
        return min(max(int(t) - self.d0, 0), self.d1 - self.d0 - 1)

    def at(self, t):
        i = self.ix(t)
        return {k: float(v[i]) for k, v in self.s.items()}

    def tariff(self, hts, duty0, t):
        a = self.tariff_extra.get('*')
        return duty0 + (a[self.ix(t)] if a is not None else 0.0)


def build_paths(world, d0, d1, shocks=(), z_neutral=False):
    return RefPaths(world, d0, d1, shocks)


# ===================================================================================================== demand (WP4)
@dataclass
class RefDayState:
    searches_exp: np.ndarray
    p_head: np.ndarray
    a_org: np.ndarray
    a_aw: np.ndarray
    extra: Dict[str, Any] = field(default_factory=dict)


def _season(cw, t, opts):
    if opts is not None and opts.season is not None:
        return float(opts.season)
    d = int(t) % 365
    return float(cw.params.season[d] * cw.params.peak[d])


def mean_arrivals(cw, paths, t, z_neutral=False, M=None):
    par = cw.params
    d = int(t) % 365
    return float((par.M if M is None else M) * par.season[d] * par.peak[d])


def _a_seg(world):
    a = world.params.get('a_seg_norm')
    return np.asarray(a if a is not None else SPEC['a_seg'], float)


def _w_seg(world):
    return np.asarray(world.targets['w_seg'], float)


def _reach(cw, Zd, G):
    par = cw.params
    zm = par.Zd_med if np.isfinite(par.Zd_med) and par.Zd_med > 0 else 1.0
    a_org = par.kappa_org_med * np.maximum(SPEC['floor_org'], np.minimum(SPEC['org_cap'], (np.maximum(Zd, 0) / zm) ** 0.92))
    psi = par.psi if np.isfinite(par.psi) else 0.0
    a_aw = par.a_max * (1 - np.exp(-psi * np.maximum(G, 0)))
    return a_org, a_aw


def _bshape(opts, n, Sn):
    B = None
    for name in ('P', 'dv', 'avail', 'rating_eff', 'nrev365', 'nrev_total'):
        v = getattr(opts, name)
        if v is not None and np.ndim(v) == 2:
            B = max(B or 1, np.shape(v)[0])
    for name in ('a_org', 'a_aw', 'leniency', 'orders_total'):
        v = getattr(opts, name)
        if v is not None and np.ndim(v) == 2:
            B = max(B or 1, np.shape(v)[0])
    for name in ('q_override', 'paid'):
        v = getattr(opts, name)
        if v is not None and np.ndim(v) == 3:
            B = max(B or 1, np.shape(v)[0])
    if opts.extra_items is not None:
        B = max(B or 1, len(opts.extra_items))
    return B


def _rows(v, B, shape_tail, default):
    if v is None:
        return np.broadcast_to(default, (B,) + shape_tail)
    v = np.asarray(v)
    if v.ndim == len(shape_tail):
        v = v[None]
    return np.broadcast_to(v, (B,) + shape_tail)


def _engine(world, cw, market, paths, t, opts, dayads=None):
    it, sh, par = cw.items, cw.shops, cw.params
    n, Sn = it.n, sh.S
    dy, sd = market.items, market.shops
    B0 = _bshape(opts, n, Sn)
    B = B0 or 1
    l1, l2 = 1 - par.sigma, 1 - par.sigma_b
    a_seg, w_seg = _a_seg(world), _w_seg(world)
    season = _season(cw, t, opts)
    M = par.M if opts.M is None else opts.M
    Nk = M * season * np.asarray(par.w_dem, float)
    P = _rows(opts.P, B, (n,), dy.P).astype(float)
    pbar = np.asarray(it.P_ref, float)
    rat0 = (SPEC['rating_m'] * SPEC['rating_prior'] + dy.rate_ws) / (SPEC['rating_m'] + dy.rate_w)
    rat = _rows(opts.rating_eff, B, (n,), rat0)
    n365 = _rows(opts.nrev365, B, (n,), dy.nrev365)
    ntot = _rows(opts.nrev_total, B, (n,), dy.nrev_total)
    L = _rows(opts.leniency, B, (Sn,), sd.leniency)
    orders = _rows(opts.orders_total, B, (Sn,), sd.orders_total)
    dv = _rows(opts.dv, B, (n,), np.zeros(n))
    av = _rows(opts.avail, B, (n,), np.ones(n, bool))
    owner = np.asarray(it.owner, int)
    sub = np.asarray(it.sub, int)
    riv_list = (owner >= 1) & dy.listed
    # nmed per k (base state)
    nmed = np.zeros(S.NSUB)
    allmed = float(np.median(dy.nrev365[riv_list])) if riv_list.any() else 0.0
    for k in range(S.NSUB):
        m = riv_list & (sub == k)
        nmed[k] = float(np.median(dy.nrev365[m])) if m.sum() >= 3 else allmed
    # owner per row (inserted items move to their host)
    own_b = np.tile(owner, (B, 1))
    listed_b = np.tile(dy.listed & dy.in_stock, (B, 1))
    ins = [[] for _ in range(B)]
    if opts.extra_items is not None:
        ex = opts.extra_items
        for b in range(B):
            rowx = ex[b] if len(ex) == B else ex[0]
            for (j, h) in rowx:
                own_b[b, j] = h
                listed_b[b, j] = True
                ins[b].append((j, h))
    deff = sd.d_eff.mean(1)
    o = np.maximum(own_b, 0)
    x = P / pbar[None, :]
    cold = 1.0 if opts.cold_start else 0.0
    alpha = np.asarray(it.alpha, float)
    v = (np.asarray(it.delta, float)[None, :] + dv
         + par.beta_r * np.log(rat / 4.0) + par.beta_n * np.log((1 + n365) / (1 + nmed[sub][None, :]))
         - par.beta_d * deff[o] + par.beta_len * np.take_along_axis(L, o, 1)
         - cold * par.beta_0 * np.exp(-ntot / 2.0))
    v = v[:, None, :] - (a_seg[None, :, None] * (alpha * x)[:, None, :]) * (
        1 + cold * SPEC['new_store'] * np.exp(-np.take_along_axis(orders, o, 1) / SPEC['new_store_scale']))[:, None, :]
    vl = v / l2
    # windows
    K = int(SPEC['K_vis'])
    W = np.zeros((B, n), bool)
    okb = listed_b & av
    for b in range(B):
        if b > 0 and not ins[b] and opts.avail is None and not ins[0]:
            W[b] = W[0]
            continue
        hk = {}
        for (j, h) in ins[b]:
            hk.setdefault((h, int(sub[j])), []).append(j)
        keys = set(market.display.keys()) | set(hk.keys())
        for (s, k) in keys:
            seq = hk.get((s, k), []) + [j for j in market.display.get((s, k), []) if own_b[b, j] == s]
            seq = [j for j in seq if okb[b, j]]
            W[b, seq[:K]] = True
    SK = Sn * S.NSUB
    sk = own_b * S.NSUB + sub[None, :]
    sk = np.where(own_b >= 0, sk, 0)
    Wf = W & (own_b >= 1)
    # log-space inclusive values: logI[b, g, s, k]
    vm = np.where(Wf[:, None, :], vl, -np.inf)
    mx = np.full((B, 3, SK), -np.inf)
    bidx = np.repeat(np.arange(B), n).reshape(B, n)
    flat = (bidx * SK + sk).ravel()
    for g in range(3):
        m_ = np.full(B * SK, -np.inf)
        np.maximum.at(m_, flat, vm[:, g, :].ravel())
        mx[:, g] = m_.reshape(B, SK)
    mxj = np.take_along_axis(mx, np.broadcast_to(sk[:, None, :], (B, 3, n)), 2)
    with np.errstate(invalid='ignore', over='ignore'):
        ez = np.where(Wf[:, None, :], np.exp(vl - np.where(np.isfinite(mxj), mxj, 0.0)), 0.0)
    Ssum = np.zeros((B, 3, SK))
    for g in range(3):
        Ssum[:, g] = np.bincount(flat, weights=ez[:, g, :].ravel(), minlength=B * SK).reshape(B, SK)
    with np.errstate(divide='ignore', invalid='ignore'):
        logI = np.where(Ssum > 0, mx + np.log(np.where(Ssum > 0, Ssum, 1.0)), -np.inf).reshape(B, 3, Sn, S.NSUB)
    logA = (l2 / l1) * logI
    elig = np.isfinite(logI[:, 0])                                           # [B, S, 9]
    # reach
    if opts.a_org is not None:
        a_org = _rows(opts.a_org, B, (Sn,), 0.0)
    else:
        a_org = np.broadcast_to(_reach(cw, sd.Zd, sd.G)[0], (B, Sn))
    if opts.a_aw is not None:
        a_aw = _rows(opts.a_aw, B, (Sn,), 0.0)
    else:
        a_aw = np.broadcast_to(_reach(cw, sd.Zd, sd.G)[1], (B, Sn))
    act = np.asarray(sd.active, bool).copy()
    act[0] = bool(opts.include_us) and bool(sd.store_open[0])
    eligA = elig & act[None, :, None]
    aw_el = np.where(eligA, a_aw[:, :, None], 0.0)
    p_head = 1 - SPEC['pi_brand'] * (1 - np.prod(1 - aw_el, axis=1))     # [B, 9]
    if dayads is None:
        from sim05 import ads as _ads
        st0 = RefDayState(searches_exp=np.asarray(market.ads.searches_exp, float), p_head=np.zeros(9), a_org=None,
                          a_aw=None, extra=dict(run_seed=-1))
        dayads = _ads.prepare_ads(world, cw, market, paths, t, st0, 1.0, False, resolve_bids=False, record_stats=False)
    click = np.zeros((Sn, S.NSUB))
    spend1 = np.zeros((Sn, S.NSUB))
    for k in range(HEAD):
        bs = dayads.bidders.get(k)
        st = dayads.stats.get(k)
        if bs is None or st is None or not len(bs):
            continue
        click[bs, k] = st['click']
        spend1[bs, k] = st['spend']
    if opts.paid is not None:
        paid = _rows(opts.paid, B, (Sn, S.NSUB), 0.0)
    else:
        paid = p_head[:, None, :] * click[None, :, :]
    if opts.q_override is not None:
        q = _rows(opts.q_override, B, (Sn, S.NSUB), 0.0) * eligA
    else:
        q = (1 - (1 - a_org[:, :, None]) * (1 - paid) * (1 - a_aw[:, :, None])) * eligA
    shop_sh = np.zeros((B, 3, Sn, S.NSUB))
    pbuy = np.zeros((B, 3, S.NSUB))
    sig = lambda z: 0.5 * (1 + np.tanh(0.5 * z))
    for k in range(S.NSUB):
        sh_k = np.flatnonzero(eligA[:, :, k].any(0))
        m = len(sh_k)
        if m == 0:
            continue
        Bm = ((np.arange(2 ** m)[:, None] >> np.arange(m)[None, :]) & 1).astype(bool)
        qk = q[:, sh_k, k]
        piR = np.prod(np.where(Bm[None], qk[:, None, :], 1 - qk[:, None, :]), axis=2)          # [B, 2^m]
        lA = logA[:, :, sh_k, k]                                                                    # [B, 3, m]
        lAs = np.where(Bm[None, None], lA[:, :, None, :], -np.inf)                                  # [B, 3, 2^m, m]
        mxs = np.max(lAs, axis=3)
        with np.errstate(invalid='ignore'):
            lD = np.where(np.isfinite(mxs), mxs + np.log(np.sum(np.exp(lAs - np.where(np.isfinite(mxs), mxs, 0)[..., None]),
                                                                    axis=3)), -np.inf)
            Pb = np.where(np.isfinite(lD), sig(l1 * lD), 0.0)
            frac = np.where(np.isfinite(lD)[..., None], np.exp(lAs - np.where(np.isfinite(lD), lD, 0)[..., None]), 0.0)
        shop_sh[:, :, sh_k, k] = np.einsum('bs,bgs,bgsm->bgm', piR, Pb, frac)
        pbuy[:, :, k] = np.einsum('bs,bgs->bg', piR, Pb)
    logIj = logI[np.arange(B)[:, None, None], np.arange(3)[None, :, None], own_b[:, None, :], sub[None, None, :]]
    with np.errstate(invalid='ignore', over='ignore'):
        within = np.where(Wf[:, None, :], np.exp(vl - np.where(np.isfinite(logIj), logIj, 0.0)), 0.0)
    shj = shop_sh[np.arange(B)[:, None, None], np.arange(3)[None, :, None], own_b[:, None, :], sub[None, None, :]]
    units_new = np.einsum('g,bgn,n->bn', w_seg, shj * within, Nk[sub])
    units_new = np.where(Wf, units_new, 0.0)
    theta = np.where(np.isfinite(logI), sig(l2 * logI), 0.0)            # [B, 3, S, 9]
    units_rep = np.zeros((B, n))
    occ_s = np.zeros(Sn)
    if opts.returning:
        g = market.rcust
        occ_s = (g.mass * (SPEC['occ_mult'] * g.lam[None, :, None] / 7.0 * season)).sum((1, 2))
        tr = par.theta_ref_shop
        w_dem = np.asarray(par.w_dem, float)
        for s in range(1, Sn):
            if not act[s] or occ_s[s] <= 0:
                continue
            ks = np.unique(sub[dy.listed & (owner == s)])
            if not len(ks):
                continue
            wk = w_dem[ks] / w_dem[ks].sum()
            if tr is None:
                acc = np.full((B, 3, len(ks)), 0.5)
            else:
                with np.errstate(divide='ignore', invalid='ignore'):
                    acc = np.minimum(1.0, theta[:, :, s, ks] / (SPEC['occ_mult'] * np.asarray(tr)[s, ks, :].T[None]))
                acc = np.where(np.isfinite(acc), acc, 0.0)
            sw = g.seg_w[s]
            for a_, k in enumerate(ks):
                m = Wf & (own_b == s) & (sub[None, :] == k)
                fac = occ_s[s] * wk[a_] * np.einsum('g,bg->b', sw, acc[:, :, a_])     # [B]
                wsh = np.einsum('g,bgn->bn', sw * 1.0, within * acc[:, :, a_][:, :, None]) / np.maximum(
                    np.einsum('g,bg->b', sw, acc[:, :, a_])[:, None], 1e-300)
                units_rep += np.where(m, fac[:, None] * wsh, 0.0)
    units = units_new + units_rep
    out = dict(units=units)
    if opts.units_only:
        return _squeeze(out, B0)
    rev = np.zeros((B, Sn))
    ords = np.zeros((B, Sn))
    for b in range(B):
        rev[b] = np.bincount(np.maximum(own_b[b], 0), weights=units[b] * P[b] * (own_b[b] >= 1), minlength=Sn)
        ords[b] = np.bincount(np.maximum(own_b[b], 0), weights=units[b] * (own_b[b] >= 1), minlength=Sn)
    newc = np.einsum('g,bgsk,k->bsg', w_seg, shop_sh, Nk)
    buyers = np.einsum('g,bgk,k->bk', w_seg, pbuy, Nk)
    visits = np.einsum('bsk,k->bs', q, Nk)
    v_org = np.einsum('bsk,k->bs', a_org[:, :, None] * eligA, Nk)
    v_aw = np.einsum('bsk,k->bs', a_aw[:, :, None] * eligA, Nk)
    v_paid = np.einsum('bsk,k->bs', paid * eligA, Nk)
    nterm = len(market.ads.terms)
    sx = np.zeros(nterm)
    sx[:HEAD] = Nk * p_head[0] + (1 - SPEC['pi_brand']) * np.bincount(sub[dy.listed & (owner >= 1)],
                                                                         minlength=S.NSUB) * 0.0
    for s in range(1, Sn):
        sx[HEAD + s] = float(np.sum(Nk * SPEC['pi_brand'] * a_aw[0, s] * eligA[0, s])) + SPEC['pi_brand'] * occ_s[s]
    if opts.returning:
        w_dem = np.asarray(par.w_dem, float)
        for s in range(1, Sn):
            ks = np.unique(sub[dy.listed & (owner == s)])
            if len(ks) and occ_s[s] > 0:
                sx[ks] += (1 - SPEC['pi_brand']) * occ_s[s] * w_dem[ks] / w_dem[ks].sum()
    clicks = np.zeros((nterm, Sn))
    spend = np.zeros((nterm, Sn))
    clicks[:HEAD] = (click * sx[:HEAD][None, :]).T
    spend[:HEAD] = (spend1 * sx[:HEAD][None, :]).T
    with np.errstate(divide='ignore', invalid='ignore'):
        conv_k = np.where(Nk > 0, buyers / Nk, 0.0)
    out.update(units_new=units_new, units_rep=units_rep, buyers=buyers, conv=buyers.sum(1) / Nk.sum(), conv_k=conv_k,
               revenue_shop=rev, orders_shop=ords, new_customers=newc, visits_org=v_org, visits_paid=v_paid,
               visits_aw=v_aw, visits=visits, theta=theta, no_buy=Nk[None] - buyers)
    out = _squeeze(out, B0)
    out.update(arrivals=Nk, searches_exp=sx, clicks=clicks, spend=spend)
    return out


def _squeeze(out, B0):
    if B0 is None:
        return {k: v[0] for k, v in out.items()}
    return out


def expected_category(world, cw, market, paths, t, opts=None):
    from sim05.demand import EngineOptions
    opts = opts or EngineOptions()
    return _engine(world, cw, market, paths, t, opts, opts.dayads)


def own_elasticity(world, cw, market, paths, t, items, step=0.01, opts=None):
    from sim05.demand import EngineOptions
    import dataclasses
    opts = opts or EngineOptions(season=1.0, deal_off=True, include_us=False)
    items = np.asarray(items, int)
    n = cw.items.n
    P0 = np.asarray(opts.P if opts.P is not None else market.items.P, float).reshape(-1)
    P = np.tile(P0, (2 * len(items), 1))
    P[2 * np.arange(len(items)), items] *= 1 + step
    P[2 * np.arange(len(items)) + 1, items] *= 1 - step
    o = dataclasses.replace(opts, P=P, units_only=True)
    u = _engine(world, cw, market, paths, t, o)['units']
    den = math.log(1 + step) - math.log(1 - step)
    return -(np.log(u[2 * np.arange(len(items)), items]) - np.log(u[2 * np.arange(len(items)) + 1, items])) / den


def prepare_state(world, cw, market, paths, t, run_seed, opts=None):
    from sim05.demand import EngineOptions
    import dataclasses
    opts = opts or EngineOptions()
    o = dataclasses.replace(opts, units_only=False, dayads=None)
    r = _engine(world, cw, market, paths, t, o, None)
    a_org, a_aw = _reach(cw, market.shops.Zd, market.shops.G)
    return RefDayState(searches_exp=np.asarray(r['searches_exp']), p_head=np.zeros(9), a_org=a_org, a_aw=a_aw,
                       extra=dict(run_seed=run_seed))


# ===================================================================================================== ads (WP4)
class RefAuction:
    """toy GSP against log-normal outsiders (v0.4-like, one slot): win w.p. Phi(z), z = ln(bid / e^mu) / sd; the price
    per click is the outsider's score given that it is below the bid (truncated log-normal mean)."""
    SD = 0.5

    def __init__(self, mu):
        self.mu = float(mu)

    def stats(self, bids, part):
        from scipy.special import ndtr
        b = np.maximum(np.asarray(bids, float), 1e-12)
        sd = self.SD
        z = np.log(b / math.exp(self.mu)) / sd
        pw = ndtr(z)
        with np.errstate(divide='ignore', invalid='ignore'):
            cpc = math.exp(self.mu + 0.5 * sd * sd) * np.where(pw > 1e-300, ndtr(z - sd) / np.maximum(pw, 1e-300), 0.0)
        cpc = np.maximum(np.minimum(cpc, b), INVENTED['r_min'])
        click = INVENTED['ctr1'] * pw * part
        return dict(click=click, spend=click * cpc, reach_w=pw * part, cpc=cpc)


def make_auctions(cw, paths, t):
    cidx = float(paths.s['cpc_index'][paths.ix(t)]) if hasattr(paths, 's') else 1.0
    a = RefAuction(float(cw.params.mu_bid) + math.log(cidx))
    return [a] * (HEAD + cw.shops.S)


@dataclass
class RefDayAds:
    stats: Dict[int, Any]
    throttle: np.ndarray
    searches_exp: np.ndarray
    bidders: Dict[int, np.ndarray]
    spend: np.ndarray
    clicks: np.ndarray
    impressions_w: np.ndarray
    sampled_impressions: np.ndarray
    extra: Dict[str, Any] = field(default_factory=dict)


def _bidders(market, k):
    sd, ab = market.shops, market.ads
    s = np.flatnonzero((ab.bid[k] > 0) & (ab.budget[k] > 0) & sd.active)
    return s[s >= 1]


def prepare_ads(world, cw, market, paths, t, st, our_quality, ads_off=False, resolve_bids=True, rival_cm=None,
                record_stats=True, run_seed=None):
    ab = market.ads
    nterm, Sn = len(ab.terms), market.shops.S
    aucs = make_auctions(cw, paths, t)
    sexp = np.asarray(st.searches_exp, float) if st is not None else np.asarray(ab.searches_exp, float)
    if resolve_bids and C.weekday(t) == 0 and st is not None:
        rev28 = market.shops.revenue_ring[(int(t) - 1 - np.arange(28)) % 180].mean(0)
        cm = np.full(Sn, 0.18) if rival_cm is None else np.asarray(rival_cm, float)
        bud = rival_budgets(cw, market, rev28, cm, float(world.targets['e_LR']), sexp)
        bids, _ = solve_rival_bids(cw, market, aucs, bud, sexp, ab.bid.copy())
        ab.budget[:HEAD, 1:] = bud[:HEAD, 1:]
        ab.bid[:HEAD, 1:] = bids[:HEAD, 1:]
    thr = np.zeros((nterm, Sn))
    stats, bidders = {}, {}
    for k in range(HEAD):
        bs = _bidders(market, k)
        bidders[k] = bs
        if not len(bs):
            stats[k] = None
            continue
        st1 = aucs[k].stats(ab.bid[k, bs], np.ones(len(bs)))
        need = st1['spend'] * max(sexp[k], 1e-300)
        th = np.minimum(1.0, ab.budget[k, bs] / np.maximum(need, 1e-300))
        thr[k, bs] = th
        stats[k] = aucs[k].stats(ab.bid[k, bs], th)
    for i in range(HEAD, nterm):
        bidders[i] = np.zeros(0, int)
        stats[i] = None
    return RefDayAds(stats=stats, throttle=thr, searches_exp=sexp.copy(), bidders=bidders, spend=np.zeros((nterm, Sn)),
                     clicks=np.zeros((nterm, Sn)), impressions_w=np.zeros((nterm, Sn)), sampled_impressions=np.zeros(nterm),
                     extra=dict(auctions=aucs))


def rival_budgets(cw, market, revenue_28d_daily, contribution_margin, e_LR, searches_exp):
    sd, it, dy = market.shops, cw.items, market.items
    Sn = sd.S
    nterm = len(market.ads.terms)
    eps = np.nan_to_num(np.asarray(cw.shops.ad_eps, float))
    share = np.minimum(SPEC['rival_ad_cap'], np.maximum(e_LR * np.asarray(contribution_margin) * np.exp(eps), 0))
    tot = np.where(sd.active, np.asarray(revenue_28d_daily) * share, 0.0)
    tot[0] = 0.0
    lists = np.zeros((Sn, HEAD), bool)
    m = (it.owner > 0) & dy.listed
    np.logical_or.at(lists, (it.owner[m].astype(int), it.sub[m].astype(int)), True)
    w = lists * np.maximum(np.asarray(searches_exp)[:HEAD], 0)[None, :]
    ws = w.sum(1)
    out = np.zeros((nterm, Sn))
    frac = np.where(ws[:, None] > 0, w / np.where(ws[:, None] > 0, ws[:, None], 1), 0)
    out[:HEAD] = (frac * tot[:, None]).T
    return out


def solve_rival_bids(cw, market, auctions, budgets, searches_exp, bids0=None, tol=1e-4, max_iter=30, **kw):
    """lowest bids spending each rival's term budget at the expected volume (vectorised bisection on ln bid)."""
    sd = market.shops
    Sn = sd.S
    nterm = len(market.ads.terms)
    out = np.zeros((nterm, Sn))
    bud = np.asarray(budgets, float)
    sexp = np.asarray(searches_exp, float)
    for k in range(HEAD):
        bs = np.flatnonzero((bud[k] > 0) & sd.active)
        bs = bs[bs >= 1]
        if not len(bs) or sexp[k] <= 0:
            continue
        lo = np.full(len(bs), math.log(INVENTED['r_min']))
        hi = np.full(len(bs), math.log(SPEC['bid_cap']))
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            sp = auctions[k].stats(np.exp(mid), np.ones(len(bs)))['spend'] * sexp[k]
            hi = np.where(sp > bud[k, bs], mid, hi)
            lo = np.where(sp <= bud[k, bs], mid, lo)
        out[k, bs] = np.exp(0.5 * (lo + hi))
    return out, dict(iterations=1)


def impressions_head(dayads, head_searches):
    hs = np.asarray(head_searches, float)
    dayads.impressions_w[:HEAD] = 0.0
    for k in range(HEAD):
        bs = dayads.bidders.get(k)
        if bs is None or not len(bs) or dayads.stats.get(k) is None:
            continue
        dayads.impressions_w[k, bs] = hs[k] * dayads.stats[k]['reach_w']
    return dayads.impressions_w


# ===================================================================================================== rivals (WP2)
def grid_nodes(bg_r, a_rate, bg_a, bg_b, nL, nP):
    lam = sps.gamma.ppf((np.arange(nL) + 0.5) / nL, bg_r, scale=1.0 / a_rate)
    p = sps.beta.ppf((np.arange(nP) + 0.5) / nP, bg_a, bg_b)
    return lam, p, np.full((nL, nP), 1.0 / (nL * nP))


def stationary_mass(inflow, grid, lapse_daily, repeat_rate):
    rate = np.asarray(repeat_rate, float)                                  # [S, nL] purchases / alive / day
    return np.asarray(inflow, float)[:, None, None] * grid.w[None] / (lapse_daily + grid.p[None, None, :] * rate[:, :, None])


def repeat52(grid, lapse_daily, acceptance=0.5):
    r = SPEC['occ_mult'] * acceptance * grid.lam                           # per week
    mu = lapse_daily * 7.0
    pr = r / (r + mu) * (1 - np.exp(-(r + mu) * 52.0))
    return float((grid.w.sum(1) * pr).sum())


def _rr(cw, s, len_s):
    par, sh = cw.params, cw.shops
    pl = 1 - sh.ontime[s]
    z0 = par.rho0 + INVENTED['rho_def'] * par.theta_def_rival + par.rho_pol * len_s
    sig = lambda z: 1 / (1 + np.exp(-z))
    return (1 - pl) * sig(z0) + pl * sig(z0 + INVENTED['rho_late'])


def rival_return_rate(cw, shop_idx, leniency=None):
    n = cw.items.n
    out = np.full(n, np.nan)
    m = cw.items.owner == shop_idx
    L = cw.shops.leniency[shop_idx] if leniency is None else leniency
    out[m] = _rr(cw, shop_idx, L)
    return out


def rival_contribution(cw, market, units, cost, leniency=None):
    it, sh = cw.items, cw.shops
    u = np.asarray(units, float)
    Sn = sh.S
    L = np.asarray(market.shops.leniency if leniency is None else leniency, float)
    lead = u.shape[:-1]
    L = np.broadcast_to(L, lead + (Sn,))
    own = np.maximum(it.owner, 0)
    pl = 1 - sh.ontime[own]
    par = cw.params
    z0 = par.rho0 + INVENTED['rho_def'] * par.theta_def_rival + par.rho_pol * np.take_along_axis(
        L, np.broadcast_to(own, lead + (it.n,)), -1)
    sig = lambda z: 1 / (1 + np.exp(-z))
    r = (1 - pl) * sig(z0) + pl * sig(z0 + INVENTED['rho_late'])
    P = market.items.P
    sv = SPEC['threepl_survey']
    per = (P * (1 - r) - 0.029 * P - 0.30 - (sv['pick_order'] + sv['pick_item']) - it.ship_ref - r * it.ship_ref
           - np.asarray(cost) * (1 - r + r * SPEC['u_nr']))
    val = np.nan_to_num(u * per) * (it.owner >= 1)
    flat = val.reshape(-1, it.n)
    out = np.stack([np.bincount(own, weights=row, minlength=Sn) for row in flat]).reshape(lead + (Sn,))
    return out


class RivalMarket:
    def __init__(self, world, cw, paths, cost_paths=None):
        self.world, self.cw, self.paths = world, cw, paths
        self.cp = cost_paths if cost_paths is not None else world.cost_base[cw.c]

    def _cost(self, t):
        ms = np.asarray(self.cp['month_start'])
        i = max(int(np.searchsorted(ms, t, side='right')) - 1, 0)
        return np.asarray(self.cp['cD'])[i]

    def step_day(self, market, t, arrivals='expected', run_seed=-1, frozen_shops=(), options=None):
        from sim05.demand import EngineOptions
        world, cw = self.world, self.cw
        it, sh, par = cw.items, cw.shops, cw.params
        dy, sd = market.items, market.shops
        # cost pass-through repricing (deterministic toy rule)
        cost = self._cost(t)
        market.rival_cost = cost
        riv = (it.owner >= 1) & dy.listed
        own = np.maximum(it.owner, 0)
        rho = np.where(sh.algo[own], sh.rho_a[own], sh.rho_cp[own])
        with np.errstate(divide='ignore', invalid='ignore'):
            newP = dy.anchor0 * (cost / dy.cost0) ** rho
        dy.regular_P[:] = np.where(riv, newP, dy.regular_P)
        dy.P[:] = np.where(riv, dy.regular_P, dy.P)
        o = EngineOptions(season=None, P=dy.P.copy(), deal_off=True, include_us=False, returning=True)
        st = prepare_state(world, cw, market, self.paths, t, run_seed, o)
        from sim05 import ads as _ads
        da = _ads.prepare_ads(world, cw, market, self.paths, t, st, 1.0, False, rival_cm=self.contribution_margin(market, t))
        import dataclasses
        res = _engine(world, cw, market, self.paths, t, dataclasses.replace(o, dayads=da), da)
        _ads.impressions_head(da, res['searches_exp'][:HEAD])
        units = res['units']
        rev = res['revenue_shop']
        mN = float(np.sum(res['arrivals']))
        sd.Zd[:] = (1 - DELTA_Z_DAY) * sd.Zd + rev
        sd.G[:] = float(world.targets['lambda_G']) * sd.G + da.impressions_w[:HEAD].sum(0) / mN
        dy.units_ring[t % 28] = units
        dy.units_yday[:] = units
        sd.revenue_ring[t % 180] = rev
        sd.orders_total[:] += res['orders_shop']
        # expected reviews
        qr = np.nan_to_num(it.q_rev)
        new = qr * units * riv
        dy.nrev_ring[t % 365] = new
        dy.nrev365[:] = dy.nrev_ring.sum(0)
        dy.nrev_total[:] += new
        dec = math.exp(-1.0 / SPEC['rating_tau'])
        dy.rate_w[:] = dy.rate_w * dec + new
        dy.rate_ws[:] = dy.rate_ws * dec + new * 4.2
        # customer grid
        g = market.rcust
        season = _season(cw, t, o)
        inflow = res['new_customers'].sum(1)
        rate = SPEC['occ_mult'] * 0.5 * g.lam[None, :, None] / 7.0 * season
        g.mass[:] = g.mass + inflow[:, None, None] * g.w[None] - (par.lapse_daily + g.p[None, None, :] * rate) * g.mass
        market.ads.searches_exp[:] = res['searches_exp']
        market.day = int(t)
        return dict(units=units, revenue_shop=rev, visits=res['visits'])

    def contribution_margin(self, market, t):
        """D67 contribution / revenue per shop at the trailing 28-day units."""
        from sim05 import rivals as _rv
        it, dy = self.cw.items, market.items
        u = dy.units_ring.mean(0)
        cost = market.rival_cost if market.rival_cost is not None else it.m
        con = np.asarray(_rv.rival_contribution(self.cw, market, u, cost), float)
        rev = np.bincount(np.maximum(it.owner, 0), weights=np.nan_to_num(u * dy.P) * (it.owner >= 1), minlength=self.cw.shops.S)
        return np.where(rev > 0, con / np.where(rev > 0, rev, 1.0), 0.0)


# ===================================================================================================== logistics (WP2)
LB_KG = 0.45359237
IN3_CBM = 1.6387064e-5


def _ship_cost(kg, cbm, value, duty):
    return 2.0 * kg + 40.0 + 0.003 * value + 0.0005 * duty


def reference_landed_cost(items_kg, items_cbm, qty, unit_price, duty, hts, rates, modes=None, full=False):
    kg_u, cbm_u, q, up, du = (np.asarray(a, float) for a in (items_kg, items_cbm, qty, unit_price, duty))
    kg, cbm = float((q * kg_u).sum()), float((q * cbm_u).sum())
    val = float((q * up).sum())
    cost = _ship_cost(kg, cbm, val, float((q * up * du).sum()))
    alloc = cost * cbm_u / cbm if cbm > 0 else np.zeros_like(cbm_u)
    return up * (1 + du) + alloc, alloc


def invert_c0(m, alloc_per_unit, duty):
    return (np.asarray(m, float) - np.asarray(alloc_per_unit, float)) / (1.0 + np.asarray(duty, float))


def _median_rival(sh):
    riv = [s for s in range(1, sh.S) if sh.kind[s] == 'rival' and np.isfinite(sh.Rev_target[s])]
    riv.sort(key=lambda s: (float(sh.Rev_target[s]), s))
    return riv[(len(riv) - 1) // 2] if riv else None


def cost_paths(world, paths, d0, d1, items_by_cat=None):
    from sim05.calibrate import _month_starts
    ms = _month_starts(d0, d1)
    out = {}
    for c in CATS:
        cw = world.cats[c]
        it, sh = cw.items, cw.shops
        n = it.n
        kg = it.weight_lb * LB_KG
        cbm = it.vol_in3 * IN3_CBM
        q30 = 30.0 * np.asarray(it.units_ref, float)
        own = np.asarray(it.owner, int)
        cD = np.full((len(ms), n), np.nan)
        for a, t in enumerate(ms):
            tar = np.array([paths.tariff(it.hts[j], it.duty0[j], t) for j in range(n)])
            up = np.asarray(it.c0, float)
            for s in range(1, sh.S):
                js = np.flatnonzero(own == s)
                if len(js) and np.all(np.isfinite(q30[js])) and q30[js].sum() > 0:
                    cD[a, js] = reference_landed_cost(kg[js], cbm[js], q30[js], up[js], tar[js], None, None)[0]
            sm = _median_rival(sh)
            base = np.flatnonzero(own == sm)
            for j in np.flatnonzero(np.isnan(cD[a])):
                qj = q30[j] if np.isfinite(q30[j]) and q30[j] > 0 else max(1.0, it.custom_moq[j])
                idx = np.r_[base, j]
                cD[a, j] = reference_landed_cost(kg[idx], cbm[idx], np.r_[q30[base], qj], up[idx], tar[idx], None,
                                                 None)[0][-1]
        out[c] = dict(month_start=ms, cD=cD)
    return out


# ===================================================================================================== WP3 / WP1 / WP2 rest
def wholesale_price_path(world, c, cD_path, t0, t1):
    W0 = np.asarray(world.cats[c].items.W0, float)
    return np.tile(W0, (t1 - t0, 1))


def generate_pools(seed, c, items, offline=None):
    js = np.flatnonzero((items.owner == -1) & items.offered)
    sup = S.SupplierTable.alloc(3 * len(js))
    sup.item[:] = np.repeat(js, 3)
    sup.c0_u[:] = np.repeat(items.c0[js], 3)
    return sup


def generate_block_A(seed, overrides=None, n_rivals=2, items_per_rival=6, n_reserve=6, n_subs=3, M=2000.0):
    """a fake block-A world: fakes.tiny_world with every calibrated field reset to its block-A state."""
    w = fakes.tiny_world(seed=seed, n_rivals=n_rivals, items_per_rival=items_per_rival, n_reserve=n_reserve,
                         n_subs=n_subs, M=M)
    nan = float('nan')
    for c, cw in w.cats.items():
        it, sh, par = cw.items, cw.shops, cw.params
        for f in ('alpha', 'delta', 'units_ref', 'c0', 'q_r'):
            getattr(it, f)[:] = nan
        it.theta_ref[:] = nan
        it.offered[:] = False
        sh.u_s[:] = 0.0
        sh.rho_cp[:] = nan
        sh.rho_a[:] = nan
        sh.ad_eps[:] = 0.0
        for f in ('M', 'd_level', 'sigma', 'sigma_b', 'beta_r', 'beta_n', 'beta_0', 'beta_deal', 'lambda_loss',
                  'beta_len', 'rho0', 'rho_pol', 'a_rate', 'mu_bid', 'psi', 'a_max', 'kappa_org_med', 'Zd_med', 'AOV',
                  'rep'):
            setattr(par, f, nan)
        par.theta_ref_shop = None
        par.thin_bound = None
        par.rep_shop = None
        par.e_LR_own = None
        par.theta_def_rival = 0.03
        cw.suppliers = None
        cw.targets.update(gruen_own=SPEC['gruen_own'], gruen_rival=SPEC['gruen_rival'])
        cw.diag = {}
    w.warm, w.warm_history, w.cost_base, w.backcast = {}, {}, {}, {}
    w.diag = dict(A={}, timing={})
    w.version = 'fake-blockA'
    if overrides:
        for k, v in (overrides.get('world') or {}).items():
            w.targets[k] = v
        for c, d in (overrides.get('cat') or {}).items():
            w.cats[c].targets.update(d)
    return w


def catalogue_shocks(world_seed, d0=0, d1=1277, rate_yr=None):
    return [dict(name='tariff_2025', series='tariff_extra', day=100 + int(world_seed) % 50, add=0.1)]


def install(monkeypatch, real=()):
    """patch every dependency of calibrate / world with the reference implementation (modules named in `real` keep
    their own functions)."""
    from sim05 import demand, ads, rivals, logistics, suppliers, wholesale, paths, catalogue
    patch = {
        demand: dict(expected_category=expected_category, own_elasticity=own_elasticity, prepare_state=prepare_state,
                     mean_arrivals=mean_arrivals),
        ads: dict(make_auctions=make_auctions, prepare_ads=prepare_ads, rival_budgets=rival_budgets,
                  solve_rival_bids=solve_rival_bids, impressions_head=impressions_head),
        rivals: dict(grid_nodes=grid_nodes, stationary_mass=stationary_mass, repeat52=repeat52,
                     rival_return_rate=rival_return_rate, rival_contribution=rival_contribution, RivalMarket=RivalMarket),
        logistics: dict(reference_landed_cost=reference_landed_cost, invert_c0=invert_c0, cost_paths=cost_paths,
                        LB_KG=LB_KG, IN3_CBM=IN3_CBM),
        suppliers: dict(generate_pools=generate_pools),
        wholesale: dict(wholesale_price_path=wholesale_price_path),
        paths: dict(build_paths=build_paths, catalogue_shocks=catalogue_shocks),
        catalogue: dict(generate_block_A=generate_block_A),
    }
    for mod, d in patch.items():
        if mod.__name__.split('.')[-1] in real:
            continue
        for k, v in d.items():
            monkeypatch.setattr(mod, k, v)


def install_global(real=()):
    """same as install() without pytest (fresh-process determinism test)."""
    class _MP:
        def setattr(self, mod, k, v):
            setattr(mod, k, v)
    install(_MP(), real)
