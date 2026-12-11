"""sim05.rivals -- s8 rival behaviour and the rival-only day (owner WP2 in rev 2; was WP5).  Interfaces frozen (rev 2).

Used three ways: (1) the 13-week warm-up inside calibrate (rival-only days -91..-1), (2) every Sim day (repricing, entry
/ exit, post-sales updates around our sampled shoppers), (3) rival-only deterministic twins for acceptance (RO-* runs).
ONE demand path (D101): the rival demand of a day is always demand.rival_expected (+ demand.grid_repeat).  step_day is
only the composition reprice -> demand.prepare_state -> ads.prepare_ads -> demand.consideration_tables -> arrivals ->
demand.rival_expected(ours=None) -> ads.impressions_head / ads.accrue -> post_sales, and the Sim composes the same
functions with ours != None.  Test (WP2): a 365-day do-nothing Sim and rival_only_run(arrivals='realised', run_seed=0)
give identical rival revenues to 1e-9.

Pricing (s8, read yesterday's prices; world-keyed events, D52):
  cost-plus:   daily w.p. h_s: candidate p_new = p (cost_new / cost_last)^rho_cp
  algorithmic: anchor = anchor0 (cost / cost0)^rho_a; ref = 7-day sales-weighted median of the other sellers' (incl.
               ours) in-stock regular-total / pbar ratios in the SAME subcategory k (D72); target total = clip(anchor +
               b_s (ref pbar - anchor), floor, cap), floor = (F + (1 - ret + ret u_nr) cost) / keep (1 + mmin),
               cap = 2 anchor (INVENTED); every tau_s days; posted item price p = target - ship fee
  hysteresis (D62): prices are on the cent grid; a new regular price is posted only if |p_new / p_posted - 1| >= 1 %
               (cost-plus keeps cost_last unchanged when the change is suppressed, so accumulated cost changes pass later)
  promotions:  PER SHOP (D56, v0.4 [verified]): weekly start w.p. promo_p; depth LN(ln d_c, 0.3); 5-14 days; all items of
               the shop; then back to the regular price.  Injected single-item promotion weeks only in RO twins (D55).
  ship fee:    population-weighted table postage, follows postage-list changes (s5)
  pbar:        P_ref CPI_t / CPI_0 for every item (D73); the warm-end regular total of a rival item = its fixed point.
Entry / exit: exit after 180 days with category sales share < 1 % (algorithmic: and at the floor); entry of the dormant
shop when the category's sales-weighted mean contribution margin (incl. ours) > 1.5 x its warm-end value for 60 days (D22).
Reviews (D51 rev 2): Poisson arrivals with mean q_rev_j x expected units_j(t), inverse CDF with world-keyed uniforms
(Purpose.RIVAL_REVIEW, monotone in the mean); stars of each review by inverse CDF of the shop's expected star pmf.
Returns and contribution (D67): r_j(len_s) = logistic(rho0 + rho_late p_late_s + rho_def theta_def_rival + rho_pol len_s)
averaged over the shop's late distribution; per-unit contribution = P (1 - r) - 0.029 P - 0.30 - pick_pack - ship_ref
- r ship_ref (return postage) - c_D (1 - r + r u_nr); at r = ret_c this equals keep P - F - den c_D (s11.1).
Customers: CustomerGrid per category: inflow = expected new customers per shop and segment; purchases from
demand.grid_repeat; dropout p after each purchase; lapse hazard ln2 / (365 H_lapse).
Costs: c_D,j(t) monthly from world.cost_base (or the Sim's precomputed cost paths with shocks; D16, critique 27).

Implementation notes (WP2):
* Module-private dynamic state lives in market.extra['rivals'] (regular item prices, shop promotion state, the 7-day
  ring of regular-total / pbar ratios for the algorithmic reference, the last price floors, the warm-end entry margin
  cm0).  It is created lazily from the MarketState fields, so a warm state built by calibrate works unchanged.
* Pass-through exponents: the shop-level ShopStatic.rho_cp / rho_a (calibrate.solve_passthrough stores per-shop values)
  broadcast to the shop's items; if an ItemStatic carries per-item arrays `rho_cp_j` / `rho_a_j` (not a frozen field;
  only read with getattr) those are used instead.
* Entry inputs (shares, margin) follow sim.Sim._entry_inputs exactly (yesterday's revenue shares; revenue-weighted
  mean of the shops' contribution margins) so the D101 identity also holds for entry and exit.
"""
import copy
import math

import numpy as np
from scipy.special import ndtr, ndtri, gammainc, gammaincinv, betainc, betaincinv

from . import common as C
from .common import Purpose
from .constants import SPEC, INVENTED, CATS, CAT_ID

MODULE_INVENTED = {
    'grid_nodes': ('equal-probability bins, conditional-mean nodes', 's7 / DESIGN 1.3: the customer grid uses nL x nP '
                   'equal-probability quantile bins of Gamma(r, a_rate) and Beta(a, b); each node is the conditional '
                   'mean of its bin (preserves E[lambda] and E[p] exactly), weights 1 / (nL nP)'),
    'grid_time_step': ('linear daily step', 'mass(t+1) = mass (1 - lapse) - p x purchases + inflow w, whose fixed point is '
                       'exactly stationary_mass (inflow w / (lapse + p rate))'),
    'grid_segment_mix': ('pooled', 'CustomerGrid.seg_w is updated as the mass-weighted mixture of the old base and the '
                         'day\'s inflow (lapse and dropout do not depend on the segment)'),
    'promo_daily_hazard': ('1 - (1 - promo_p)^(1/7)', 'v04 [verified]: weekly start probability as a daily hazard'),
    'promo_depth_cap': (0.6, 'v04: promotion depth LN(ln d_c, 0.3) capped at 60 %'),
    'promo_on_total': (True, 'v04: the promotion depth applies to the total price P (regular total x (1 - depth), item '
                             'price = that - ship fee), floored at the price floor'),
    'floor_all_rivals': (True, 'v04: the s8 floor applies to the regular and promotion prices of every rival (cost-plus '
                               'too); a regular price below the floor is lifted to it even when the change is < 1 % '
                               '(the D62 hysteresis never keeps a price under the floor)'),
    'algo_no_ref': ('keep the price', 'v04: an algorithmic item whose subcategory has no other in-stock seller with '
                                      'sales in the last 7 days keeps its regular price'),
    'exit_at_floor': ('any item at the floor', 'v04: an algorithmic shop is "at the floor" when any of its regular totals '
                                               'is within 0.01 % of its floor'),
    'exit_keep_one': (True, 'v04: the last active rival of a category never exits'),
    'entry_state': ('u_s 0, median reviews per k, Zd_med, G 0, no customers, orders_total 0, P = pbar', 'D22: the '
                    'entrant\'s items list at the regular total pbar_j(t) = P_ref CPI_t, review state = the median of the '
                    'active rivals\' items in the same subcategory, orders_total 0 (new seller identity, s3 Resnick)'),
    'entry_reference': ('cm0 = margin of the last warm-up day', 's8 "warm-end value" of the entry margin; updated every '
                        'day t < 0 and frozen from day 0'),
    'star_quadrature': (16, 's6 late days ~ Exponential(late_mean): 16 equal-probability nodes for the expected star pmf'),
    'rival_tickets': ('answered on time', 's6: rivals answer every ticket on time (+tau_cs), refuse no returns'),
    'review_ids': ('counts: ids j, stream (ci, 0); stars: ids j << 16 | r, stream (ci, 1)', 'D51 Purpose.RIVAL_REVIEW'),
    'review_cap': (60, 'inverse-CDF cap of daily Poisson review counts per item'),
    'promo_streams': ('(ci, 0) start, (ci, 1) depth, (ci, 2) duration; ids = shop index', 'Purpose.RIVAL_PROMO'),
    'price_stream': ('(ci, 0), ids = item index', 'Purpose.RIVAL_PRICE: the cost-plus daily hazard'),
    'entry_margin_weights': ('revenue-weighted shop margins', 's8 entry rule "sales-weighted mean contribution margin": '
                             'sum_s share_s cm_s with yesterday\'s revenue shares (= category contribution / revenue), as '
                             'sim.Sim._entry_inputs; v04 weighted item margins by units'),
}
MODULE_NOT_IMPLEMENTED = [
    's8: rivals never stock out; rival inventory and procurement are not simulated (D5); rival costs follow c_D,j(t).',
    's8: injected single-item promotion weeks (RO-promo, D55) are skipped for items whose shop has a natural promotion on '
    'any day of the window (look-ahead of the world-keyed promotion chain); rescheduling is left to the caller.',
    's7: the rival customer grid carries one pooled segment mix per shop (seg_w), not a mix per (lambda, p) cell; region '
    'mixes (reg_w) are not updated.',
]
MODULE_SPEC_NOTES = [
    'D67: written with probabilities inside the logistic; implemented as the exact expectation over the 0/1 late and '
    'defect indicators (P(late) = 1 - ontime_s, P(defect) = theta_def_rival), the same form as our shop\'s s6 return draw.',
    'D51: the star pmf of a rival review is per ITEM (s6 satisfaction uses the item quality q[j]) under its shop\'s service '
    'distribution (late probability, Exponential late days, defect rate, answered tickets); the docstring said "shop\'s pmf".',
    's8 promotions: per shop (D56); the price floor of s8 also caps promotion depth (v04 behaviour) -- deep draws (> ~21 % '
    'at L ~ 4) are cut at the floor.',
    's8 R04 price_mult: applied to the posted total of the perturbed shop on top of its rule and promotions; regular_P '
    '(strike / reference for others) stays the rule value.',
    'D72: our listed templates (owner -1, listed) count as "other sellers" in the algorithmic reference of every rival.',
]

_PRIV = 'rivals'
_PICK = SPEC['threepl_survey']['pick_order'] + SPEC['threepl_survey']['pick_item']
_HEAD = 9


# ===================================================================================================== customer grid
def grid_nodes(bg_r, a_rate, bg_a, bg_b, nL, nP):
    """quantile nodes: lam [nL] of Gamma(r, rate a_rate) per week, p [nP] of Beta(a, b), weights [nL, nP] (product)."""
    nL, nP = int(nL), int(nP)
    qe = np.linspace(0.0, 1.0, nL + 1)
    x = gammaincinv(bg_r, qe)
    x[0], x[-1] = 0.0, np.inf
    F1 = gammainc(bg_r + 1.0, x)
    F1[-1] = 1.0
    lam = bg_r * np.diff(F1) * nL / float(a_rate)
    pe = betaincinv(bg_a, bg_b, np.linspace(0.0, 1.0, nP + 1))
    pe[0], pe[-1] = 0.0, 1.0
    G1 = betainc(bg_a + 1.0, bg_b, pe)
    p = bg_a / (bg_a + bg_b) * np.diff(G1) * nP
    w = np.full((nL, nP), 1.0 / (nL * nP))
    return lam, p, w


def _grid_parts(grid):
    if isinstance(grid, (tuple, list)):
        return np.asarray(grid[0], float), np.asarray(grid[1], float), np.asarray(grid[2], float)
    return np.asarray(grid.lam, float), np.asarray(grid.p, float), np.asarray(grid.w, float)


def stationary_mass(inflow, grid, lapse_daily, repeat_rate):
    """analytic stationary alive mass per cell: inflow w_cell / (lapse + p x purchase rate) (warm-up steady state).

    grid: CustomerGrid or (lam, p, w); repeat_rate: purchase rate per customer per DAY, [..., nL] (per lambda node; e.g.
    2 acceptance lam / 7) or [..., nL, nP]; inflow: new customers per day, scalar or [...] (leading axes broadcast, e.g.
    [S] with repeat_rate [S, nL]).  Returns mass [..., nL, nP]."""
    lam, p, w = _grid_parts(grid)
    nL, nP = len(lam), len(p)
    rr = np.asarray(repeat_rate, float)
    if not (rr.ndim >= 2 and rr.shape[-2:] == (nL, nP)):
        rr = rr[..., None]
    den = float(lapse_daily) + p * rr
    inf = np.asarray(inflow, float)
    return inf[..., None, None] * w / den


def repeat52(grid, lapse_daily, acceptance=0.5):
    """share of new customers with >= 1 repeat within 52 weeks (s7 target; v0.4 closed form with lapse).

    Purchase rate 2 acceptance lam per week (occasions 2 lam / 7 per day); dropout only after a repeat, so the first
    repeat competes with the lapse hazard only."""
    lam, p, w = _grid_parts(grid)
    rho = 2.0 * float(acceptance) * lam
    mu = 7.0 * float(lapse_daily)
    k = rho + mu
    val = rho / k * (1.0 - np.exp(-k * 52.0))
    return float((w.sum(1) * val).sum() / w.sum())


# ===================================================================================================== returns (D67)
def _shop_return_rate(cw, leniency=None):
    par, sh = cw.params, cw.shops
    th = float(par.theta_def_rival)
    if not np.isfinite(th):
        raise ValueError('theta_def_rival not set (suppliers offline calibration, D67)')
    len_ = np.asarray(sh.leniency if leniency is None else leniency, float)
    pl = 1.0 - np.asarray(sh.ontime, float)
    z = float(par.rho0) + float(par.rho_pol) * len_
    r = 0.0
    for late, wl in ((0, 1.0 - pl), (1, pl)):
        for de, wd in ((0, 1.0 - th), (1, th)):
            r = r + wl * wd / (1.0 + np.exp(-(z + INVENTED['rho_late'] * late + INVENTED['rho_def'] * de)))
    return r


def rival_return_rate(cw, shop_idx, leniency=None):
    """D67: expected return probability per order of each item of shop(s) at leniency (default the shop's).

    shop_idx: int, iterable of shop indices, or None (every rival / entrant shop).  leniency: [..., S] override (leading
    batch axes allowed).  Returns [..., n] over all items of the category; items of other shops (and reserve templates)
    are nan."""
    it, sh = cw.items, cw.shops
    own = np.asarray(it.owner, int)
    rs = _shop_return_rate(cw, leniency)
    shops = np.arange(1, sh.S) if shop_idx is None else np.atleast_1d(np.asarray(shop_idx, int))
    sel = np.isin(own, shops) & (own >= 1)
    out = np.take(rs, np.maximum(own, 0), axis=-1)
    return np.where(sel, out, np.nan)


def _unit_contribution(cw, P, post, cost, r):
    u_nr = SPEC['u_nr']
    return P * (1.0 - r) - SPEC['rival_pay'] * P - SPEC['pay_fix'] - _PICK - post - r * post - cost * (1.0 - r + r * u_nr)


def _onehot(cw):
    own = np.asarray(cw.items.owner, int)
    O = np.zeros((len(own), cw.shops.S))
    m = own >= 1
    O[np.flatnonzero(m), own[m]] = 1.0
    return O


def rival_contribution(cw, market, units, cost, leniency=None):
    """D67: per-shop contribution ($/day) of rival units [.., n] at the shop's return rate r(len); [.., S].

    P = market.items.P (posted totals), postage = market.items.shipfee (rivals' fee = the parcel's population postage on
    the list in force), cost = c_D,j(t) [n]; leniency [.., S] default market.shops.leniency.  Our shop's column is 0."""
    len_ = market.shops.leniency if leniency is None else leniency
    r = rival_return_rate(cw, None, len_)
    P = np.asarray(market.items.P, float)
    post = np.asarray(market.items.shipfee, float)
    cu = _unit_contribution(cw, P, post, np.asarray(cost, float), r)
    x = np.nan_to_num(np.asarray(units, float) * cu)
    return x @ _onehot(cw)


# ===================================================================================================== reviews (D51)
def star_pmf(cw, items=None):
    """s6 expected star pmf [n, 5] of a review of each item under its shop's service: late w.p. 1 - ontime with
    Exponential(late_mean) late days (16 quantile nodes), defect w.p. theta_def_rival, tickets answered on time;
    satisfaction q_j - tau_late min(late days, 10)/3 - tau_def defect + tau_cs ticket + N(0, sat_noise_sd^2) cut at
    INVENTED star_thr.  Reserve templates use our shop's (index 0) service row."""
    it, sh, par = cw.items, cw.shops, cw.params
    I = INVENTED
    own = np.maximum(np.asarray(it.owner, int), 0)
    q = np.nan_to_num(np.asarray(it.quality, float))
    if items is not None:
        q, own = q[items], own[items]
    th = float(par.theta_def_rival) if np.isfinite(par.theta_def_rival) else 0.0
    pl = 1.0 - np.asarray(sh.ontime, float)[own]
    lm = np.asarray(sh.late_mean, float)[own]
    K = MODULE_INVENTED['star_quadrature'][0]
    nodes = -np.log(1.0 - (np.arange(K) + 0.5) / K)                        # Exp(1) quantile nodes
    thr = np.array(I['star_thr'], float)
    sd = float(I['sat_noise_sd'])
    pmf = np.zeros(q.shape + (5,))

    def add(mu, wgt):
        cdf = ndtr((thr[None, :] - mu[:, None]) / sd)                        # P(sat <= thr_k)
        p = np.diff(np.concatenate([np.zeros((len(mu), 1)), cdf, np.ones((len(mu), 1))], axis=1), axis=1)
        return wgt[:, None] * p
    for late in (0, 1):
        wl = pl if late else 1.0 - pl
        for de in (0, 1):
            wd = th if de else 1.0 - th
            pt = min(1.0, I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * de)
            for tk, wt in ((0, 1.0 - pt), (1, pt)):
                base = q - I['tau_def'] * de + (I['tau_cs'] if tk else 0.0)
                w0 = wl * wd * wt
                if late:
                    for x in nodes:
                        pmf += add(base - I['tau_late'] * np.minimum(lm * x, 10.0) / 3.0, w0 / K)
                else:
                    pmf += add(base, w0)
    return pmf


def review_arrivals(world, cw, market, t, expected_units, star_cdf=None):
    """D51: integer review counts [n] and star sums [n] of day t for rival items (Purpose.RIVAL_REVIEW, world scope).

    counts_j = Poisson^-1(u_j; q_rev_j x units_j) (monotone in the mean for the fixed uniform); each review's stars by
    inverse CDF of the item's star pmf.  star_cdf [n, 5] (cumulative star_pmf) may be passed to skip recomputing it."""
    it = cw.items
    own = np.asarray(it.owner, int)
    riv = np.flatnonzero(own >= 1)
    n = it.n
    counts = np.zeros(n, np.int64)
    ssum = np.zeros(n)
    if not len(riv):
        return counts, ssum
    mean = np.maximum(np.nan_to_num(np.asarray(it.q_rev, float)[riv] * np.asarray(expected_units, float)[riv]), 0.0)
    ws = int(world.seed) if world is not None else 0
    u = C.uniforms(C.stream_key(ws, C.WORLD_SCOPE, t, Purpose.RIVAL_REVIEW, int(cw.ci), 0), riv)
    k = C._poisson_inv(mean, u, MODULE_INVENTED['review_cap'][0])
    counts[riv] = k
    hit = np.flatnonzero(k > 0)
    if len(hit):
        if star_cdf is None:
            star_cdf = np.cumsum(star_pmf(cw), axis=1)
        jj = np.repeat(riv[hit], k[hit])
        rr = np.concatenate([np.arange(x) for x in k[hit]])
        ids = (jj.astype(np.uint64) << np.uint64(16)) | rr.astype(np.uint64)
        u2 = C.uniforms(C.stream_key(ws, C.WORLD_SCOPE, t, Purpose.RIVAL_REVIEW, int(cw.ci), 1), ids)
        stars = 1 + (u2[:, None] > star_cdf[jj, :4]).sum(1)
        ssum += np.bincount(jj, weights=stars, minlength=n)
    return counts, ssum


# ===================================================================================================== helpers
def weekly_reprice_stats(p, listed=None, week=7):
    """R25 / R26 statistics of a posted item-price matrix p [D, n] (days x rival items): share of item-weeks with >= 1
    change >= $0.01 and the median |d ln p| of those changes (D62: promotion starts / ends count, ship fees do not)."""
    p = np.asarray(p, float)
    D = p.shape[0]
    ok = np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[1:] > 0) & (p[:-1] > 0)
    if listed is not None:
        lst = np.asarray(listed, bool)
        ok &= lst[1:] & lst[:-1]
    ch = ok & (np.abs(p[1:] - p[:-1]) >= 0.01 - 1e-9)
    sizes = np.abs(np.log(p[1:][ch] / p[:-1][ch]))
    nw = (D - 1) // week
    if nw == 0:
        return float('nan'), float(np.median(sizes)) if len(sizes) else float('nan')
    chw = ch[:nw * week].reshape(nw, week, -1).any(1)
    okw = ok[:nw * week].reshape(nw, week, -1).all(1)
    prob = float(chw[okw].mean()) if okw.any() else float('nan')
    return prob, (float(np.median(sizes)) if len(sizes) else float('nan'))


def _cent(x):
    return np.round(np.asarray(x, float) * 100.0) / 100.0


def _cent_up(x):
    return np.ceil(np.asarray(x, float) * 100.0 - 1e-6) / 100.0


class RivalMarket:
    """Rival rules for one category on top of a MarketState."""

    def __init__(self, world, cw, paths, cost_paths=None):
        """cost_paths: dict(month_start, cD) (default world.cost_base[c])."""
        self.world, self.cw, self.paths = world, cw, paths
        self.c, self.ci = cw.c, int(cw.ci)
        self.wseed = int(world.seed) if world is not None else 0
        cp = cost_paths if cost_paths is not None else world.cost_base[cw.c]
        self.cp_ms = np.asarray(cp['month_start'], np.int64)
        self.cp_cD = np.asarray(cp['cD'], float)
        it, sh, par = cw.items, cw.shops, cw.params
        self.n, self.S = it.n, sh.S
        self.owner = np.asarray(it.owner, int)
        self.riv = self.owner >= 1
        self.ishop = np.maximum(self.owner, 0)
        self.seller = np.where(self.owner >= 1, self.owner, 0)            # listed reserve templates are ours (shop 0)
        self.sub = np.asarray(it.sub, int)
        self.P_ref = np.asarray(it.P_ref, float)
        self.algo_item = np.asarray(sh.algo, bool)[self.ishop] & self.riv
        rcp = getattr(it, 'rho_cp_j', None)
        rca = getattr(it, 'rho_a_j', None)
        self.rho_cp = np.asarray(rcp, float) if rcp is not None else np.asarray(sh.rho_cp, float)[self.ishop]
        self.rho_a = np.asarray(rca, float) if rca is not None else np.asarray(sh.rho_a, float)[self.ishop]
        self.hazard = np.asarray(sh.hazard, float)[self.ishop]
        self.b = np.asarray(sh.b_s, float)[self.ishop]
        self.tau = np.maximum(np.asarray(sh.tau_s, int), 1)[self.ishop]
        self.phase = np.asarray(sh.phase, int)[self.ishop]
        ret = float(par.ret) if np.isfinite(par.ret) else SPEC['return_rate'][cw.c]
        self.ret = ret
        self.keep = 1.0 - ret - SPEC['pay_pct']
        self.den = 1.0 - ret + ret * SPEC['u_nr']
        self.p_day = 1.0 - (1.0 - np.asarray(sh.promo_p, float)) ** (1.0 / 7.0)
        self.p_day[0] = 0.0
        self.d_c = SPEC['promo_depth'][cw.c]
        self.star_cdf = np.cumsum(star_pmf(cw), axis=1)
        self._post = {}
        self.kind = list(sh.kind)

    # ----------------------------------------------------------------------------------------------- helpers
    def cost_at(self, t):
        """c_D,j(t) [n] from the monthly cost path (D16: first-of-month value, constant within the month)."""
        r = int(np.searchsorted(self.cp_ms, int(t), side='right')) - 1
        r = min(max(r, 0), len(self.cp_cD) - 1)
        c = self.cp_cD[r].copy()                                         # callers keep it as market.rival_cost
        if not np.all(np.isfinite(c)):
            c = np.where(np.isfinite(c), c, np.asarray(self.cw.items.m, float))
        return c

    def _cpi(self, t):
        s = getattr(self.paths, 's', None) or {}
        if 'cpi' in s:
            return float(s['cpi'][self.paths.ix(int(t))])
        return 1.0

    def pbar(self, t):
        """pbar_j(t) = P_ref,j CPI_t / CPI_0 (D73) for every item."""
        return self.P_ref * self._cpi(t)

    def postage_now(self, t):
        """population-weighted table postage of every item's parcel on the list in force on day t, rounded to the cent."""
        from . import logistics
        key, div = self.paths.postage_table(int(t))
        k = (str(key), float(div))
        if k not in self._post:
            it = self.cw.items
            self._post[k] = _cent(logistics.population_postage(it.weight_lb, it.vol_in3, key, div))
        return self._post[k]

    def _state(self, market, t):
        ex = market.extra.get(_PRIV)
        if ex is not None:
            return ex
        dy = market.items
        n, S = self.n, self.S
        reg = np.where(np.isfinite(dy.regular_P), dy.regular_P - dy.shipfee, dy.p)
        pb = self.pbar(t - 1)
        regP = np.where(np.isfinite(dy.regular_P), dy.regular_P, dy.P)
        spu = np.full(S, -1, np.int64)
        spd = np.zeros(S)
        for s in range(1, S):
            m = self.owner == s
            if m.any() and np.max(dy.promo_until[m]) >= t:
                spu[s] = int(np.max(dy.promo_until[m]))
                spd[s] = float(np.max(dy.promo_depth[m]))
        ex = dict(reg_p=reg.astype(float), shop_promo_until=spu, shop_promo_depth=spd, inj=np.zeros(n, bool),
                  ratio_ring=np.tile(np.where(np.isfinite(regP), regP / pb, np.nan), (7, 1)),
                  floor=np.full(n, np.nan), cm0=None, bm_applied=False, events=[])
        for name, val in (('anchor0', regP), ('cost0', self.cost_at(t)), ('cost_last', self.cost_at(t))):
            a = getattr(dy, name)
            bad = ~np.isfinite(a)
            if bad.any():
                a[bad] = np.asarray(val, float)[bad]
        market.extra[_PRIV] = ex
        return ex

    def floor_at(self, t, cost_t):
        """s8 price floor (totals) of every item on day t: (F_t + den cost) / keep (1 + mmin), F_t with today's postage."""
        post = self.postage_now(t)
        F_t = _PICK + SPEC['pay_fix'] + post * (1.0 + self.ret)
        return (F_t + self.den * np.asarray(cost_t, float)) / self.keep * (1.0 + INVENTED['mmin'])

    def _ref(self, market, t, due_items):
        """D72 algorithmic reference per due item: 7-day sales-weighted median of the other sellers' in-stock
        regular-total / pbar ratios in the item's subcategory (yesterday's state).  nan where no other seller sold."""
        ex = market.extra[_PRIV]
        dy = market.items
        idx = (int(t) - 1 - np.arange(7)) % dy.units_ring.shape[0]
        U = np.nan_to_num(dy.units_ring[idx])                              # [7, n]
        rr = ex['ratio_ring'][(int(t) - 1 - np.arange(7)) % 7]             # [7, n]
        W7 = U.sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            X7 = np.where(W7 > 0, np.nansum(np.nan_to_num(rr) * U, axis=0) / np.where(W7 > 0, W7, 1.0), np.nan)
        ok = (W7 > 0) & np.isfinite(X7) & dy.listed & dy.in_stock
        ok &= (self.owner == -1) | (self.riv & market.shops.active[self.ishop])
        ref = np.full(self.n, np.nan)
        due_items = np.asarray(due_items, int)
        for k in np.unique(self.sub[due_items]):
            cand = np.flatnonzero(ok & (self.sub == k))
            if not len(cand):
                continue
            o = cand[np.argsort(X7[cand], kind='stable')]
            x, w, sl = X7[o], W7[o], self.seller[o]
            js = due_items[self.sub[due_items] == k]
            for s in np.unique(self.seller[js]):
                cw_ = np.cumsum(w * (sl != s))
                if cw_[-1] <= 0:
                    continue
                pos = int(np.searchsorted(cw_, 0.5 * cw_[-1]))
                ref[js[self.seller[js] == s]] = x[min(pos, len(x) - 1)]
        return ref

    # ----------------------------------------------------------------------------------------------- T3
    def reprice(self, market, t, cost_t, frozen_shops=(), price_mult=None):
        """T3: algorithmic updates, cost-plus jumps (with the D62 hysteresis), promotion starts / ends, ship-fee updates.
        cost_t: c_D,j(t) [n]; frozen_shops keep yesterday's prices; price_mult {s: mult} applied on top (RO-el)."""
        t = int(t)
        ex = self._state(market, t)
        dy, sd = market.items, market.shops
        cost = np.asarray(cost_t, float)
        market.rival_cost = cost
        mov_shop = np.asarray(sd.active, bool).copy()
        mov_shop[0] = False
        for s in frozen_shops:
            mov_shop[int(s)] = False
        mov = self.riv & mov_shop[self.ishop]
        p_prev = dy.p.copy()
        post = self.postage_now(t)
        fee = np.where(mov, post, dy.shipfee)
        floor = self.floor_at(t, cost)
        ex['floor'] = floor
        reg = ex['reg_p']
        hy = INVENTED['price_hysteresis']
        cand = np.full(self.n, np.nan)
        fired = np.zeros(self.n, bool)
        # cost-plus: daily hazard (world-keyed)
        cpm = mov & ~self.algo_item
        if cpm.any():
            u = C.uniforms(C.stream_key(self.wseed, C.WORLD_SCOPE, t, Purpose.RIVAL_PRICE, self.ci, 0), np.arange(self.n))
            fire = cpm & (u < self.hazard)
            if fire.any():
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = np.where(dy.cost_last > 0, cost / dy.cost_last, 1.0)
                cand[fire] = reg[fire] * ratio[fire] ** np.nan_to_num(self.rho_cp[fire]) + fee[fire]
                fired |= fire
        # algorithmic: every tau_s days
        due = mov & self.algo_item & ((t + self.phase) % self.tau == 0)
        if due.any():
            di = np.flatnonzero(due)
            ref = self._ref(market, t, di)
            pb = self.pbar(t)
            with np.errstate(divide='ignore', invalid='ignore'):
                anchor = dy.anchor0 * np.where(dy.cost0 > 0, cost / dy.cost0, 1.0) ** np.nan_to_num(self.rho_a)
            tgt = anchor + self.b * (ref * pb - anchor)
            tgt = np.minimum(np.maximum(tgt, floor), INVENTED['rival_price_cap_mult'] * anchor)
            okr = due & np.isfinite(ref)
            cand[okr] = tgt[okr]
            fired |= okr
        base = np.where(fired, cand, reg + fee)
        below = mov & (base < floor - 1e-9)
        base = np.where(below, floor, base)
        new = np.where(below, _cent_up(base - fee), _cent(base - fee))
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.abs(new / reg - 1.0)
        post_it = mov & (fired | below) & (new != reg) & ((rel >= hy - 1e-12) | below)
        cp_posted = post_it & fired & ~self.algo_item
        dy.cost_last[cp_posted] = cost[cp_posted]
        reg[post_it] = new[post_it]
        # promotions (per shop, D56); injected single-item promotions (D55) are already in promo_until / promo_depth
        spu, spd = ex['shop_promo_until'], ex['shop_promo_depth']
        inj = ex['inj']
        inj &= dy.promo_until >= t
        k0 = C.stream_key(self.wseed, C.WORLD_SCOPE, t, Purpose.RIVAL_PROMO, self.ci, 0)
        u0 = C.uniforms(k0, np.arange(self.S))
        start = mov_shop & (spu < t) & (u0 < self.p_day)
        if start.any():
            u1 = C.uniforms(C.stream_key(self.wseed, C.WORLD_SCOPE, t, Purpose.RIVAL_PROMO, self.ci, 1), np.arange(self.S))
            u2 = C.uniforms(C.stream_key(self.wseed, C.WORLD_SCOPE, t, Purpose.RIVAL_PROMO, self.ci, 2), np.arange(self.S))
            depth = np.minimum(MODULE_INVENTED['promo_depth_cap'][0],
                               self.d_c * np.exp(SPEC['promo_depth_sd'] * ndtri(np.clip(u1, 1e-12, 1 - 1e-12))))
            lo, hi = SPEC['promo_len']
            dur = lo + np.floor(u2 * (hi - lo + 1)).astype(np.int64)
            for s in np.flatnonzero(start):
                spu[s] = t + int(dur[s]) - 1
                spd[s] = float(depth[s])
                m = (self.owner == s) & ~inj
                dy.promo_until[m] = spu[s]
                dy.promo_depth[m] = spd[s]
        on = mov & (dy.promo_until >= t)
        regP = reg + fee
        Ppost = np.where(on, np.maximum(regP * (1.0 - dy.promo_depth), floor), regP)
        if price_mult:
            for s, mlt in sorted(price_mult.items()):
                m = mov & (self.owner == int(s))
                Ppost[m] = Ppost[m] * float(mlt)
        pnew = _cent(Ppost - fee)
        dy.p[mov] = pnew[mov]
        dy.shipfee[mov] = fee[mov]
        dy.P[mov] = dy.p[mov] + dy.shipfee[mov]
        dy.regular_P[mov] = regP[mov]
        act_items = self.riv & np.asarray(sd.active, bool)[self.ishop]
        dy.in_stock[act_items] = dy.listed[act_items]
        ch = mov & np.isfinite(p_prev) & (np.abs(dy.p - p_prev) >= 0.01 - 1e-9)
        with np.errstate(divide='ignore', invalid='ignore'):
            ex['last_changes'] = (np.flatnonzero(ch), np.log(dy.p[ch] / p_prev[ch]))
        return ex['last_changes']

    def _natural_promo_days(self, market, s, t0, t1):
        """look-ahead of shop s's natural promotion chain (world-keyed): True if the shop is in a promotion on any day of
        [t0, t1) given its current state (no frozen days assumed)."""
        ex = self._state(market, t0)
        until = int(ex['shop_promo_until'][s])
        lo, hi = SPEC['promo_len']
        for d in range(int(t0), int(t1)):
            if until >= d:
                return True
            u0 = C.uniforms(C.stream_key(self.wseed, C.WORLD_SCOPE, d, Purpose.RIVAL_PROMO, self.ci, 0), np.array([s]))[0]
            if u0 < self.p_day[s]:
                u2 = C.uniforms(C.stream_key(self.wseed, C.WORLD_SCOPE, d, Purpose.RIVAL_PROMO, self.ci, 2),
                                np.array([s]))[0]
                until = d + int(lo + math.floor(u2 * (hi - lo + 1))) - 1
                return True
        return False

    def inject_promo(self, market, t, items, depth=0.195, days=7):
        """RO-promo (D55): single-item promotion on `items` from day t for `days` days at `depth` (items whose shop is in a
        natural promotion in that window are skipped and rescheduled by the caller).

        Call before reprice / step_day of day t.  Returns the list of skipped item indices."""
        ex = self._state(market, t)
        dy = market.items
        skipped = []
        cache = {}
        for j in np.atleast_1d(np.asarray(items, int)).tolist():
            s = int(self.owner[j])
            if s < 1 or not market.shops.active[s]:
                skipped.append(j)
                continue
            if s not in cache:
                cache[s] = self._natural_promo_days(market, s, t, t + int(days))
            if cache[s] or ex['inj'][j]:
                skipped.append(j)
                continue
            dy.promo_until[j] = int(t) + int(days) - 1
            dy.promo_depth[j] = float(depth)
            ex['inj'][j] = True
        return skipped

    def entry_inputs(self, market, t, our_margin=None):
        """(shares [S], margin) for entry_exit, as sim.Sim._entry_inputs: yesterday's revenue shares of every shop and
        the revenue-weighted mean of the shops' contribution margins (ours: our_margin, default 0)."""
        rr = np.asarray(market.shops.revenue_ring[(int(t) - 1) % market.shops.revenue_ring.shape[0]], float)
        tot = float(rr.sum())
        shares = rr / tot if tot > 0 else np.zeros_like(rr)
        mg = np.asarray(self.contribution_margin(market, t), float).copy()
        mg[0] = 0.0 if our_margin is None else float(our_margin)
        ok = np.isfinite(mg)
        margin = float((shares[ok] * mg[ok]).sum()) if tot > 0 else (float(np.nanmean(mg[1:])) if len(mg) > 1 else 0.0)
        return shares, margin

    def entry_exit(self, market, t, shares, margin):
        """T3: exits and entries; returns list of events."""
        t = int(t)
        ex = self._state(market, t)
        sd, dy = market.shops, market.items
        sh = self.cw.shops
        events = []
        shares = None if shares is None else np.asarray(shares, float)
        rival_shops = np.array([k in ('rival', 'entrant') for k in self.kind])
        act = np.asarray(sd.active, bool) & rival_shops
        if shares is not None and len(shares) == self.S and np.all(np.isfinite(shares)) and shares.sum() > 0:
            floor = ex['floor']
            regT = ex['reg_p'] + dy.shipfee
            atf = np.zeros(self.S, bool)
            fm = self.riv & dy.listed & np.isfinite(floor) & (regT <= floor * 1.0001)
            np.logical_or.at(atf, self.owner[fm], True)
            low = act & (shares < SPEC['exit_share'])
            cond = low & (~np.asarray(sh.algo, bool) | atf)
            sd.low_share_days[:] = np.where(act & cond, sd.low_share_days + 1, 0)
            for s in np.flatnonzero(act & (sd.low_share_days >= SPEC['exit_days'])):
                if int((np.asarray(sd.active, bool) & rival_shops).sum()) <= 1:
                    break
                self._exit(market, int(s), t)
                events.append(dict(kind='exit', shop=int(s), public_id=sh.public_id[s], day=t))
        mg = float(margin) if margin is not None and np.isfinite(margin) else None
        if t < 0 and mg is not None:
            ex['cm0'] = mg
        elif ex.get('cm0') is None and mg is not None:
            ex['cm0'] = mg
        cm0 = ex.get('cm0')
        if t >= 0 and mg is not None and cm0 is not None:
            sd.high_margin_days[0] = sd.high_margin_days[0] + 1 if mg > SPEC['entry_margin_mult'] * cm0 else 0
            if sd.high_margin_days[0] >= SPEC['entry_days']:
                dormant = [s for s in range(1, self.S) if self.kind[s] == 'entrant' and not sd.active[s]
                           and sd.exited_day[s] >= 10 ** 6 and sd.entered_day[s] < -10 ** 5]
                if dormant:
                    s = dormant[0]
                    self._enter(market, s, t)
                    events.append(dict(kind='entry', shop=int(s), public_id=sh.public_id[s], day=t))
                sd.high_margin_days[0] = 0
        ex['events'].extend(events)
        return events

    def _exit(self, market, s, t):
        sd, dy = market.shops, market.items
        sd.active[s] = False
        sd.exited_day[s] = t
        m = self.owner == s
        dy.listed[m] = False
        dy.in_stock[m] = False
        market.ads.budget[:, s] = 0.0
        market.ads.bid[:, s] = 0.0

    def _enter(self, market, s, t):
        """D22 entry of dormant shop s on day t."""
        sd, dy = market.shops, market.items
        par = self.cw.params
        ex = market.extra[_PRIV]
        m = self.owner == s
        js = np.flatnonzero(m)
        sd.active[s] = True
        sd.entered_day[s] = t
        sd.Zd[s] = float(par.Zd_med) if np.isfinite(par.Zd_med) else 0.0
        sd.G[s] = 0.0
        sd.orders_total[s] = 0.0
        sd.low_share_days[s] = 0
        sd.leniency[s] = self.cw.shops.leniency[s]
        sd.promise_days[s] = self.cw.shops.promise_days[s]
        market.rcust.mass[s] = 0.0
        cost = market.rival_cost if market.rival_cost is not None else self.cost_at(t)
        fee = self.postage_now(t)
        regT = _cent(self.pbar(t))
        ex['reg_p'][js] = _cent(regT[js] - fee[js])
        dy.shipfee[js] = fee[js]
        dy.regular_P[js] = ex['reg_p'][js] + fee[js]
        dy.p[js] = ex['reg_p'][js]
        dy.P[js] = dy.regular_P[js]
        dy.pref[js] = dy.P[js]
        dy.listed[js] = True
        dy.in_stock[js] = True
        dy.list_day[js] = t
        dy.promo_until[js] = -1
        dy.promo_depth[js] = 0.0
        dy.anchor0[js] = dy.regular_P[js]
        dy.cost0[js] = np.asarray(cost, float)[js]
        dy.cost_last[js] = np.asarray(cost, float)[js]
        ex['shop_promo_until'][s] = -1
        act_riv = self.riv & np.asarray(sd.active, bool)[self.ishop] & ~m & dy.listed
        for j in js:
            ref = act_riv & (self.sub == self.sub[j])
            if ref.sum() < 1:
                ref = act_riv
            for name in ('nrev365', 'nrev_total', 'rate_w', 'rate_ws'):
                getattr(dy, name)[j] = float(np.median(getattr(dy, name)[ref])) if ref.any() else 0.0
            n365 = int(round(dy.nrev365[j]))
            dy.nrev365[j] = n365
            dy.nrev_total[j] = max(float(round(dy.nrev_total[j])), n365)
            D = dy.nrev_ring.shape[0]
            d = np.arange(D)
            dy.nrev_ring[:, j] = np.floor((d + 1) * n365 / D) - np.floor(d * n365 / D)
        dy.units_ring[:, js] = 0.0
        dy.units_yday[js] = 0.0

    # ----------------------------------------------------------------------------------------------- T9
    def post_sales(self, market, t, rday):
        """after T6 (rday: demand.RivalDay): units ring, review arrivals (D51) and star sums, orders_total, grid inflow /
        dropout (rday.repeat['purchases_by_cell']) / lapse, revenue ring, price / promo event log for R25 / R26."""
        t = int(t)
        ex = self._state(market, t)
        dy, sd = market.items, market.shops
        riv = self.riv
        u = np.nan_to_num(np.asarray(rday.units, float))
        dy.units_ring[t % dy.units_ring.shape[0], riv] = u[riv]
        dy.units_yday[riv] = u[riv]
        counts, ssum = review_arrivals(self.world, self.cw, market, t, u, star_cdf=self.star_cdf)
        slot = t % dy.nrev_ring.shape[0]
        old = dy.nrev_ring[slot, riv].copy()
        dy.nrev_ring[slot, riv] = counts[riv]
        dy.nrev365[riv] = dy.nrev365[riv] + counts[riv] - old
        dy.nrev_total[riv] = dy.nrev_total[riv] + counts[riv]
        dec = math.exp(-1.0 / SPEC['rating_tau'])
        dy.rate_w[riv] = dy.rate_w[riv] * dec + counts[riv]
        dy.rate_ws[riv] = dy.rate_ws[riv] * dec + ssum[riv]
        orders = np.nan_to_num(np.asarray(rday.orders_shop, float))
        sd.orders_total[1:] = sd.orders_total[1:] + orders[1:]
        # customer grid
        g = market.rcust
        lapse = float(self.cw.params.lapse_daily) if np.isfinite(self.cw.params.lapse_daily) else 0.0
        mass = g.mass
        rep = rday.repeat if isinstance(rday.repeat, dict) else {}
        pur = rep.get('purchases_by_cell')
        newc = np.nan_to_num(np.asarray(rday.new_customers, float)).reshape(self.S, -1)
        inflow = newc.sum(1)
        keep_ = mass * (1.0 - lapse)
        if pur is not None:
            keep_ = keep_ - np.nan_to_num(np.asarray(pur, float)) * np.asarray(g.p, float)[None, None, :]
        tot_keep = np.maximum(keep_, 0.0).sum((1, 2))
        new_mass = np.maximum(keep_ + inflow[:, None, None] * g.w[None, :, :], 0.0)
        mass[1:] = new_mass[1:]
        if newc.shape[1] == g.seg_w.shape[1]:
            den = tot_keep + inflow
            with np.errstate(invalid='ignore', divide='ignore'):
                sw = (g.seg_w * tot_keep[:, None] + newc) / np.where(den > 0, den, 1.0)[:, None]
            okw = den > 0
            okw[0] = False
            g.seg_w[okw] = sw[okw]
        rev = np.nan_to_num(np.asarray(rday.revenue_shop, float))
        sd.revenue_ring[t % sd.revenue_ring.shape[0], 1:] = rev[1:]
        # ratio ring for the algorithmic reference (all sellers incl. ours)
        regP = np.where(np.isfinite(dy.regular_P), dy.regular_P, dy.P)
        ex['ratio_ring'][t % 7] = regP / self.pbar(t)
        return ex

    def contribution_margin(self, market, t):
        """per rival shop: sales-weighted contribution / revenue at the shop's r(len) (D67) (DS budgets, entry rule).

        Weights: units of the last 28 days (units ring); a shop without sales weighs its listed items equally.  [S];
        our shop's entry is 0."""
        dy = market.items
        cost = market.rival_cost if market.rival_cost is not None else self.cost_at(t)
        w = np.nan_to_num(dy.units_ring.sum(0)) * (self.riv & dy.listed)
        O = _onehot(self.cw)
        r = rival_return_rate(self.cw, None, market.shops.leniency)
        P = np.asarray(dy.P, float)
        cu = np.nan_to_num(_unit_contribution(self.cw, P, np.asarray(dy.shipfee, float), np.asarray(cost, float), r))
        num, den = (w * cu) @ O, (w * np.nan_to_num(P)) @ O
        eq = (self.riv & dy.listed).astype(float)
        num2, den2 = (eq * cu) @ O, (eq * np.nan_to_num(P)) @ O
        with np.errstate(invalid='ignore', divide='ignore'):
            out = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                           np.where(den2 > 0, num2 / np.where(den2 > 0, den2, 1.0), 0.0))
        out[0] = 0.0
        return out

    def fixed_point(self, market, t, cost_t=None, iters=500, tol=1e-12):
        """s8 warm-end rule: regular totals of the algorithmic items at the fixed point of their rule (no cent grid, no
        hysteresis, no promotions), others' prices and the current sales weights held fixed.  Returns the totals [n]
        (algorithmic items moved, others unchanged); the caller writes them (calibrate)."""
        ex = self._state(market, t)
        dy = market.items
        cost = self.cost_at(t) if cost_t is None else np.asarray(cost_t, float)
        floor = self.floor_at(t, cost)
        pb = self.pbar(t)
        with np.errstate(divide='ignore', invalid='ignore'):
            anchor = dy.anchor0 * np.where(dy.cost0 > 0, cost / dy.cost0, 1.0) ** np.nan_to_num(self.rho_a)
        X = np.where(np.isfinite(dy.regular_P), dy.regular_P, dy.P).astype(float).copy()
        algo = np.flatnonzero(self.algo_item & dy.listed & np.asarray(market.shops.active, bool)[self.ishop])
        saved = ex['ratio_ring'].copy()
        try:
            for _ in range(int(iters)):
                ex['ratio_ring'][:] = (X / pb)[None, :]
                ref = self._ref(market, t + 1, algo)
                tgt = anchor[algo] + self.b[algo] * (ref[algo] * pb[algo] - anchor[algo])
                tgt = np.minimum(np.maximum(tgt, floor[algo]), INVENTED['rival_price_cap_mult'] * anchor[algo])
                tgt = np.where(np.isfinite(ref[algo]), tgt, X[algo])
                d = np.max(np.abs(tgt - X[algo]), initial=0.0)
                X[algo] = tgt
                if d < tol:
                    break
        finally:
            ex['ratio_ring'][:] = saved
        return X

    # ----------------------------------------------------------------------------------------------- the day
    def step_day(self, market, t, arrivals='expected', run_seed=-1, frozen_shops=(), options=None):
        """one rival-only day (T3-T9 for rivals) as the composition in the module docstring.  arrivals 'expected' (mean_N
        x w_dem x w_g, no gamma / Poisson; warm-up and RO twins) or 'realised' (demand.arrivals with run_seed; the DN
        identity test).  options: z_neutral, price_mult, budget_mult {s: mult}, leniency_delta {s: d}, season override.
        Returns the day's records dict (units, revenue_shop, contribution_shop, prices, promo flags, clicks, spend)."""
        from . import demand, ads
        o = dict(options or {})
        world, cw, paths = self.world, self.cw, self.paths
        t = int(t)
        market.day = t
        cost_t = self.cost_at(t)
        market.rival_cost = cost_t
        if o.get('leniency_delta'):
            for s, d in sorted(o['leniency_delta'].items()):
                market.shops.leniency[int(s)] = float(np.clip(cw.shops.leniency[int(s)] + float(d), 0.0, 1.0))
        # T3
        changes = self.reprice(market, t, cost_t, frozen_shops=frozen_shops, price_mult=o.get('price_mult'))
        shares, margin = self.entry_inputs(market, t)
        events = self.entry_exit(market, t, shares, margin)
        # T4 (D95 order)
        eo = demand.EngineOptions(season=float(o['season'])) if o.get('season') is not None else None
        st = demand.prepare_state(world, cw, market, paths, t, run_seed, opts=eo)
        q = float(ads.our_quality(market, t))
        cm = self.contribution_margin(market, t)
        dayads = ads.prepare_ads(world, cw, market, paths, t, st, q, ads_off=False, rival_cm=cm)
        bm = o.get('budget_mult')
        ex = market.extra[_PRIV]
        if bm and (C.weekday(t) == INVENTED['rival_bid_resolve_weekday'] or not ex.get('bm_applied')):
            for s, mlt in sorted(bm.items()):
                market.ads.budget[:_HEAD, int(s)] *= float(mlt)
            aucs = ads.make_auctions(cw, paths, t)
            bids, _ = ads.solve_rival_bids(cw, market, aucs, market.ads.budget, st.searches_exp,
                                           bids0=market.ads.bid.copy())
            market.ads.bid[:_HEAD, 1:] = np.asarray(bids)[:_HEAD, 1:]
            dayads = ads.prepare_ads(world, cw, market, paths, t, st, q, ads_off=False, resolve_bids=False, rival_cm=cm)
            ex['bm_applied'] = True
        tables = demand.consideration_tables(world, cw, market, st, dayads, opts=eo)
        # T5
        if arrivals == 'expected':
            mN = float(demand.mean_arrivals(cw, paths, t, z_neutral=bool(o.get('z_neutral', False))))
            if o.get('season') is not None:
                dd = C.doy(t)
                sp = float(cw.params.season[dd]) * float(cw.params.peak[dd])
                mN = mN / sp * float(o['season']) if sp > 0 else mN
            Nf = mN * np.asarray(cw.params.w_dem, float)[:, None] * np.asarray(SPEC['w_region'], float)[None, :]
            N = dict(N=Nf, N_cand=np.zeros_like(Nf), N_rest=Nf.copy(), gamma=1.0, mean_N=mN)
        elif arrivals == 'realised':
            N = demand.arrivals(world, cw, paths, run_seed, t, z_neutral=bool(o.get('z_neutral', False)))
        else:
            raise ValueError("arrivals must be 'expected' or 'realised'")
        # T6
        rday = demand.rival_expected(world, cw, market, tables, dayads, paths, t, N, ours=None)
        # T9
        Nk = np.asarray(N['N'], float).reshape(_HEAD, -1).sum(axis=1)
        ph = getattr(st, 'p_head', None)
        head = Nk * (np.asarray(ph, float) if ph is not None else 1.0)
        rs = (rday.repeat or {}).get('searches') if isinstance(rday.repeat, dict) else None
        if rs is not None:
            head = head + np.asarray(rs, float)[:_HEAD]
        ads.impressions_head(dayads, head)
        lam_G = float(world.targets.get('lambda_G', 0.9))
        ads.accrue(cw, market, t, np.asarray(rday.revenue_shop, float), dayads, N['mean_N'], lam_G)
        self.post_sales(market, t, rday)
        dy = market.items
        contrib = rival_contribution(cw, market, rday.units, cost_t)
        return dict(day=t, units=np.asarray(rday.units, float).copy(), revenue_shop=np.asarray(rday.revenue_shop, float).copy(),
                    orders_shop=np.asarray(rday.orders_shop, float).copy(), contribution_shop=np.asarray(contrib).copy(),
                    P=dy.P.copy(), p=dy.p.copy(), regular_P=dy.regular_P.copy(), promo=(dy.promo_until >= t) & self.riv,
                    clicks=np.asarray(dayads.clicks, float).sum(0), spend=np.asarray(dayads.spend, float).sum(0),
                    new_customers=np.asarray(rday.new_customers, float).reshape(self.S, -1).sum(1),
                    visits=rday.visits, price_changes=changes, events=events, mean_N=N['mean_N'],
                    active=np.asarray(market.shops.active, bool).copy(), cost=cost_t)


def _clean_start(cw, market):
    """finalize_eplus F3: put a (copied) market in the D6 state of calibration -- every rival item (owner >= 1) at its
    regular total P = regular_P where finite (item price p = P - ship fee on the cent grid), pref = P, promo_until = -1, promo_depth = 0,
    deal_ring zero; the running promotion fields that RivalMarket.reprice / _natural_promo_days / inject_promo read
    (market.extra['rivals']: shop_promo_until -1, shop_promo_depth 0, inj False) cleared; demand's yesterday price
    (extra['demand_P_prev'], read by the pref recursion of demand.update_memory) set to the new P."""
    dy = market.items
    riv = np.asarray(cw.items.owner, int) >= 1
    chg = riv & np.isfinite(dy.regular_P) & (dy.P != dy.regular_P)     # items in a promotion (others untouched)
    dy.P[chg] = dy.regular_P[chg]
    dy.p[chg] = _cent(dy.regular_P[chg] - dy.shipfee[chg])
    dy.pref[riv] = dy.P[riv]
    dy.promo_until[riv] = -1
    dy.promo_depth[riv] = 0.0
    dy.deal_ring[:, riv] = 0
    ex = (market.extra or {}).get(_PRIV)
    if ex is not None:
        ex['shop_promo_until'][:] = -1
        ex['shop_promo_depth'][:] = 0.0
        ex['inj'][:] = False
    pp = (market.extra or {}).get('demand_P_prev')
    if pp is not None and len(pp) == len(dy.P):
        pp = np.array(pp, float)
        pp[riv] = dy.P[riv]
        market.extra['demand_P_prev'] = pp


def rival_only_run(world, c, days, start_state=None, arrivals='expected', run_seed=-1, shocks=(), z_neutral=False,
                   frozen_shops=(), price_mult=None, price_days=None, budget_mult=None, leniency_delta=None,
                   inject_promos=None, record=('revenue_shop', 'units', 'P', 'contribution_shop'),
                   natural_promos=True, clean_start=False):
    """Rival-only twin from the warm end (RO-* rows, D27, D55): `days` days of RivalMarket.step_day.
    price_mult {s: mult} on days price_days (R04 since round 2: from day 0, measured on days 28-59); budget_mult
    {s: mult} (RO-ad); leniency_delta {s: +-0.1} (RO-len); inject_promos: list of (day, items) single-item promotion
    weeks (RO-promo); shocks: paths shocks (RO-tariff).  Perturbations are applied to ONE rival per category per twin
    (all three categories in one run).  Returns dict of daily record arrays.
    natural_promos (finalize_eplus F3, R10 / R11 twins): False = no natural per-shop promotion starts (RivalMarket.p_day
    = 0), so an injected week is never skipped for a natural promotion and the base twin has none.
    clean_start (F3): True = the copied market starts in the D6 state of calibration (_clean_start: every rival item at
    its regular total, pref = P, no running promotion, deal history zero).  The defaults keep every output bit for bit.

    Days 0..days-1 from world.warm[c] (deep copy; our shop absent: inactive, store closed, nothing listed).  Paths from
    paths.build_paths(world, -91, days, shocks, z_neutral); cost paths world.cost_base[c], or logistics.cost_paths on the
    shocked paths.  Output: {name: array [days, ...]} for every name in `record` (any key of the step_day records),
    plus 'day', 'events' (list), 'promo_skipped' [(day, j)], 'price_changes' (list of (day, items, dlnp))."""
    from . import paths as pathsmod
    from . import logistics
    cw = world.cats[c]
    market = copy.deepcopy(world.warm[c] if start_state is None else start_state)
    market.shops.active[0] = False
    market.shops.store_open[0] = False
    ours = np.asarray(cw.items.owner, int) == -1
    market.items.listed[ours] = False
    market.items.in_stock[ours] = False
    if clean_start:
        _clean_start(cw, market)
    pth = pathsmod.build_paths(world, -int(SPEC['warmup_days']), int(days) + 1, shocks=list(shocks), z_neutral=z_neutral)
    if shocks:
        cp = logistics.cost_paths(world, pth, -int(SPEC['warmup_days']), int(days) + 1)[c]
    else:
        cp = world.cost_base[c]
    rm = RivalMarket(world, cw, pth, cost_paths=cp)
    if not natural_promos:
        rm.p_day[:] = 0.0                       # F3: no natural promotion starts (reprice / _natural_promo_days)
    pdays = None if price_days is None else set(int(d) for d in price_days)
    inj = {}
    for d, its in (inject_promos or ()):
        inj.setdefault(int(d), []).extend(np.atleast_1d(np.asarray(its, int)).tolist())
    out = {k: [] for k in record}
    out_day, events, skipped, changes = [], [], [], []
    for d in range(int(days)):
        if d in inj:
            skipped.extend((d, j) for j in rm.inject_promo(market, d, inj[d]))
        pm = price_mult if (price_mult and (pdays is None or d in pdays)) else None
        opt = dict(z_neutral=z_neutral, price_mult=pm, budget_mult=budget_mult, leniency_delta=leniency_delta)
        rec = rm.step_day(market, d, arrivals=arrivals, run_seed=run_seed, frozen_shops=frozen_shops, options=opt)
        out_day.append(d)
        for k in record:
            out[k].append(np.asarray(rec[k]))
        events.extend(rec['events'])
        ci, dl = rec['price_changes']
        changes.append((d, ci, dl))
    res = {k: np.stack(v) if len(v) else np.zeros(0) for k, v in out.items()}
    res.update(day=np.asarray(out_day), events=events, promo_skipped=skipped, price_changes=changes, market=market)
    return res
