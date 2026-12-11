"""sim05.demand -- arrivals, utility, nested logit with subcategories and K_vis, consideration, sampling of our
shoppers, stockout re-choice, repeat occasions, and the ONE rival-demand path (owner WP4).  Interfaces frozen (rev 2).

Spec: s1 (arrivals), s2 (consideration; the auction itself is ads.py), s3 (utility, choice), s4 (stockouts), s7 (repeat
occasions), s12 T4-T6.  Port and generalisation of sim_v04 CatMarket.nl / agg (764-830), Sim._init_draws (3401-3431),
_tables / _demand / _rechoice / _serve_waiters / _rival_expect (3953-4352).

Choice for a (c, k) shopper of segment seg (s3):
  v_j = delta_j - alpha_j a_seg P_j / pbar_j + beta_r ln(rating_eff / 4) + beta_n ln((n0 + nrev365) / (n0 + nmed_k))
        - beta_d d_eff + beta_deal deal exp(-f_deal deal_days_90) - lambda_loss max(0, (P - pref) / pbar)
        + beta_len leniency_s - beta_0 exp(-nrev_total / 2) - 0.081 alpha a_seg (P / pbar) exp(-orders_total_s / 150) + xi
  window V[s,k] = first K_vis in-stock, displayed (price <= cap, D84) listed items of shop s in k in display order
  I_s = sum_{V[s,k]} exp(v / l2), A_s = I_s^(l2 / l1), D = sum_{s in C} A_s, l1 = 1 - sigma, l2 = 1 - sigma_b
  Pr(buy) = D^l1 / (1 + D^l1), Pr(s | buy) = A_s / D, Pr(j | s) = exp(v_j / l2) / I_s
Expected engine: shops of (c, k) are considered independently with marginal q_s (D4); the mixture over subsets of the
eligible shops (<= 2^9) is vectorised exactly like v0.4 (Bm subset matrix, piR weights) with batch axes.

T4 CALL ORDER (rev 2, D95; WP7 follows it exactly, per category):
  1. st     = demand.prepare_state(world, cw, market, paths, t, run_seed)       memory, display, utility, windows,
                                                                                eligibility, a_org, a_aw, S_t per term
  2. dayads = ads.prepare_ads(world, cw, market, paths, t, st, our_quality, ads_off)   term stats, throttles, rival bids
     (our brand term: sim calls ads.shared_term_throttle over the three categories' DayAds, D76)
  3. tables = demand.consideration_tables(world, cw, market, st, dayads)       marginals q, NL tables, theta
T5-T6:
  4. N      = demand.arrivals(world, cw, paths, run_seed, t)                    N_cand / N_rest (D58)
  5. occ    = demand.our_occasions(world, cw, market, paths, run_seed, t)
  6. ours   = demand.serve_ours(world, cw, market, tables, dayads, paths, run_seed, t, N, occ, waiters, stock, attrib)
              ONE queue of new candidates, occasions and waitlist returns in Purpose.QUEUE order (D61)
  7. rday   = demand.rival_expected(world, cw, market, tables, dayads, paths, t, N, ours)
              (ours=None: our shop absent -- the SAME function serves warm-up, rival-only twins and DN runs, D101)

Sampled path (our candidates, D58/D59): N[c,k,g,t] = N_cand + N_rest, N_cand ~ Poisson(lam p_hi), N_rest ~
Poisson(lam (1 - p_hi)) by inverse CDF with fixed uniforms, p_hi = q1 + q2 + q3 = CatParams.thin_bound (world-fixed, so
every twin materialises the same candidates with the same uniforms).  Candidate i: component b in {org, aw, click} with
Pr q_b / p_hi (SLOT BOUND), uniform inside the component (BOUND_U), the other components' draws conditional on b (v0.4
method); i considers us via organic iff its organic uniform < a_org_us(t) <= q1, etc.  Clicks: term choice (brand of one
aware shop w.p. pi_brand, else the head term; awareness draws of other shops in slots SHOP_BASE + s), participation and
one auction sample (ads.Auction.sample, slots PART / NOUT / OUT_BASE + i / CLICK).  Non-candidates can never consider us
(their draws exceed every bound), so they enter only the rival expected values.

WP4 conventions for the callers (also in MODULE_SPEC_NOTES):
* our shop's items are the reserve templates (owner -1) that are listed; shop index of item j = max(owner_j, 0).
* our shop can take orders iff market.shops.store_open[0] (shops.active[0] is not used for us).
* prepare_state(update=True) mutates the market once per day (pref, deal ring, nrev365, display order, d_eff); the
  expected engine (expected_category and its elasticity helpers) never mutates it.
* serve_ours: `waiters` is a list of dicts (as in OursDay.new_waiters); served or expired entries are removed in place;
  the caller appends OursDay.new_waiters.  New customers: Order.cust = -1; call add_customers (or pass
  create_customers=True) to create them (s7 traits from Purpose.CUSTOMER_TRAITS) and apply the BG/NBD dropout of repeat
  orders.  If `attribution` is given, today's sampled impressions are recorded and the orders attributed (saw_ad).
* the Sim adds our expected charges of rival customers' occasion searches with
  ads.expected_charges(dayads, rday.repeat['searches']) (D94); serve_ours itself adds the expected charges of the
  new-shopper searches it does not sample (subcategories where we are not eligible).
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import common as C
from . import ads as ADS
from .constants import SPEC, INVENTED, CATS
from .state import NSUB, NREG, NSEG

K_VIS = int(SPEC['K_vis'])
_GLX, _GLW = np.polynomial.legendre.leggauss(16)
_GLX, _GLW = 0.5 * (_GLX + 1), 0.5 * _GLW
OOS_BUCKET_DAYS = 30
OOS_NB = int(round(SPEC['oos_window_days'] / OOS_BUCKET_DAYS)) + 1                 # 14 (13 complete + current)

MODULE_INVENTED = {
    'oos_buckets': ((OOS_BUCKET_DAYS, OOS_NB), 'v04: s4 13-month window of the out-of-stock share f in 30-day buckets '
                                               '(13 complete + the current one)'),
    'occ_cap': (50, 'v04: cap of the inverse-CDF Poisson count of one customer\'s occasions per day'),
    'rho_ref_fallback': (0.9, 'only if world.targets has no rho_ref (middle of the INVENTED U(0.85, 0.95))'),
    'pref_init': ('P on the listing day', 's3 pref[j,0] = P[j,0]: an item listed (or re-listed with no memory) '
                                          'starts with pref = P'),
    'new_customer_traits': ('lam ~ Gamma(r, a_rate) by inverse CDF, p = Ga / (Ga + Gb), lapse ~ Exp', 'v04 _ship: '
                            'Purpose.CUSTOMER_TRAITS keyed by cid, four 53-bit uniforms of one hash family'),
    'customer_capacity_growth': (2.0, 'OurCustomers arrays grow by doubling'),
}
MODULE_NOT_IMPLEMENTED = [
    's2 / D4: rival purchases (and the expected engine) use independent per-shop consideration with exact marginals; '
    'our candidates are sampled with the joint mechanism (term choice correlated with awareness, one auction per '
    'search).  The gap is measured by tests/test_demand.py (Monte Carlo vs engine; numbers in MODULE_SPEC_NOTES).',
    's4 / s7 (expected engine only): no expected version of the repeat customers\' stockout re-choice against a drawn '
    'rival set; an EngineOptions.avail-masked item is removed from both windows instead (see MODULE_SPEC_NOTES).',
    's4: re-choice of a sampled shopper whose item ran out sends the rival flow to rival items as an expected allocation '
    'over his own sampled rival set (OursDay.to_rivals), not as a sampled rival purchase (rival demand is expected).',
    's7: our customers\' occasion searches charge our ads (sampled auction) but a click on another shop\'s ad never '
    'changes the choice (s7); rivals\' charges from these searches are expected values in rival_expected.',
    'DA-10 (audit): the s2 / s14 cross-category spill-over sensitivity (omega = 0.2) is not implemented: prepare_state '
    'does not receive the other categories\' Zd / G and raises NotImplementedError for a world with omega != 0 (main '
    'runs use omega = 0).  The s2 cold-start strength sensitivity {0, 0.2, 0.4} (SPEC quality_sensitivity) is not '
    'implemented either: our quality always starts at SPEC quality_new = 0.8 (no run option).',
]
MODULE_SPEC_NOTES = [
    'D4 measured (tests/test_demand.py::test_monte_carlo_exact_mechanism_vs_engine, tiny_world, 400k candidates per '
    'cell, 2 seeds x 2 subcategories): the consideration probability of us matches the exact marginal (-0.02..+0.16 %, '
    'within sampling error); our purchases, exact joint mechanism vs independent marginals: +0.1, +0.5, +0.1, +2.4 % '
    '(sd 0.4-0.8 %); rival purchases of shoppers who considered us vs E[rival | us considered]: -1.6, -1.7, -2.3, '
    '-3.0 % (sd 0.8-1.1 %).  So the D4 approximation slightly under-states our share and over-states the rivals\' '
    'share among our considerers; one cell exceeds the 2 % target of DESIGN 7 (WP4).  Not fixed: recorded here.',
    's2: the consideration marginal of shop b uses the click probability CONDITIONAL on b not being drawn by awareness '
    '(q = 1 - (1 - a_org)(1 - a_aw)(1 - P(click | not aware))): a shopper searches b\'s brand term only if aware of b, '
    'so own-brand-term ads have zero incremental consideration by construction (s2, Blake 2015).  The unconditional '
    'P(click) is reported as q_paid.',
    's3: nmed is taken from the state (rival items of k), never from an EngineOptions nrev365 override, so an item-level '
    'FD on review counts holds the reference median fixed.',
    's3: d_eff of rivals uses the static service (ShopStatic.promise_days, ontime, late_mean, D32); ours uses the dynamic '
    'ShopDyn.promise_days / ontime_90 / late_mean_90.  Region-specific d_eff only for our fast promise (D39): effective '
    'promise per region = handling + fastest transit of the region\'s zone; the utility uses the smallest regional '
    'd_eff and the NL multiplies our inclusive value by exp(-beta_d (d_eff[g] - d_min) / l2) per region (v0.4 fr).',
    's3: lambda_loss is capped per item at 0.74 alpha_j inside the utility (CatParams.lambda_loss is the uncapped value).',
    's3 / D84: hidden prices apply to our items only (total P > 5 x median listed rival total in k); rival prices are '
    'never hidden (rival items in the category price band can exceed 5 x the k median by construction).',
    's7: rival customers\' repeat purchases (grid) choose over the stock-blind window of the shop; acceptance and item '
    'shares use the base-region inclusive value (rivals have no regional d_eff).',
    'D58: the bound components are recovered from thin_bound = (q1, q2, q3) as A = q1, B = q2 / (1 - q1), '
    'Cc = q3 / ((1 - q1)(1 - B)); if our a_org / a_aw exceed A / B (inconsistent parameters) they are clipped to the '
    'bound and the day\'s counter OursDay.cand_out["bound_clipped"] is set.',
    'D59: the SHOPPER slots of new candidates, OCCASION the same layout for repeat occasions (TERM hi = brand draw, '
    'lo = which aware shop for new shoppers / subcategory for occasions; BOUND under OCCASION keyed by cid = number of '
    'occasions today); waitlist returns and stockout re-choice use Purpose.RECHOICE (entity ci, sub-stream 0 = '
    'destination (hi) and item (lo), 2 = waitlist return) keyed by the arrival uid.  NEW_COUNT uses one key per (ci) and '
    'ids 2 (4 k + g) + {0: N_cand, 1: N_rest}.',
    's2 / D63: the head-term searches for G and for rivals\' expected charges are realised new-shopper counts x the '
    'expected term-choice probability + occasion searches (rivals expected, ours sampled).',
    'EngineOptions.paid overrides P(click | not aware) per (s, k) (the click path of q); q_override is multiplied by '
    'the eligibility mask.',
    'EngineOptions.avail removes an item from BOTH windows in the expected engine: new shoppers see the refilled K_vis '
    'window, repeat occasions choose among the available items and theta excludes it.  (The sampled path treats an '
    'out-of-stock item as in stock for theta, s7, and re-chooses by s4 against a drawn rival set; the engine has no '
    'expected version of that repeat re-choice, so repeat demand for a masked item is redistributed inside the shop '
    'by the NL, not partly lost to rivals.)',
    'The expected engine never writes the market: if market.display does not cover the listed items (e.g. an item '
    'listed since the last daily update) the display order is recomputed without writing it.',
    'D112 / D37 rev (rechoice): with a window refill (an item that the "j out" window shows and the "j in" window does '
    'not) the s4 net formula also counts shoppers the refill item takes from everyone (own share > 1 possible); the '
    'would-be buyers of j are followed exactly through W = C + refill: removal flows Pr(m | C\') - Pr(m | W) plus the '
    'refill item\'s share of Pr(j | C) - Pr(j | W); without a refill this is the s4 formula (synthetic K_vis = 12 set: '
    'own share mean 2.64 / max 82.3 before, 0.86 / 0.96 after, own + rival <= 0.97).',
    'DA-2 (audit) / D60: Order.uid is the public order id common.public_order_id(day, key_uid) (unique across days; '
    'the Sim keys its order dicts and the SHIP / AFTERSALE draws by it); key_uid = common.order_uid keys the shopper-level '
    'draws of serve_ours.  Several waitlist entries of one sid returning on the same day get distinct occasion numbers '
    '(rank by join day, then j), so their uids and draws differ.',
    'DA-7 (audit): the 13-month out-of-stock window clears every 30-day bucket entered since the last call, every day '
    '(rev 2 cleared only today\'s bucket and only on days with accepting repeat buyers).',
    'DA-8 (audit): the BG/NBD dropout (s7) applies after every purchase of an existing customer, waitlist returns of '
    'repeat customers included (kind \'wait\' with a customer index; v0.4 did the same); customers created today make their '
    'first purchase.',
    'DA-11 (audit): new shoppers (kind 0, or a new shopper\'s waitlist return) who re-choose a rival after our stockout '
    'make their first purchase there: OursDay.to_rivals_new [S, 3] adds them to the rival\'s new customers (grid '
    'inflow) in rival_expected; our diverted repeat customers add rival units only (D3, D21).',
]


# ================================================================================================= small helpers
def _ix(paths, t):
    return paths.ix(t)


def _ser(paths, name, t, default=1.0):
    if paths is None:
        return default
    try:
        arr = paths.s[name]
    except (KeyError, AttributeError, TypeError):
        return default
    return float(arr[_ix(paths, t)])


def _cser(paths, c, name, t, default=1.0):
    if paths is None:
        return default
    try:
        arr = paths.cat[c][name]
    except (KeyError, AttributeError, TypeError):
        return default
    return float(arr[_ix(paths, t)])


def _segs(world):
    """(w_seg [3], a_seg [3] normalised to w_seg . a_seg = 1)."""
    if world is not None and 'w_seg' in getattr(world, 'targets', {}):
        w = np.asarray(world.targets['w_seg'], float)
    else:
        w = np.full(3, 1.0 / 3.0)
    if world is not None and 'a_seg_norm' in getattr(world, 'params', {}):
        a = np.asarray(world.params['a_seg_norm'], float)
    else:
        a = np.asarray(SPEC['a_seg'], float)
        a = a / float(w @ a)
    return w, a


def _shop_of(cw):
    return np.where(cw.items.owner < 0, 0, cw.items.owner).astype(np.int64)


def _l12(par):
    return 1.0 - float(par.sigma), 1.0 - float(par.sigma_b)


def _rho_ref(world):
    if world is not None and 'rho_ref' in getattr(world, 'targets', {}):
        return float(world.targets['rho_ref'])
    return MODULE_INVENTED['rho_ref_fallback'][0]


def _wseed(world):
    return int(world.seed) if world is not None else 0


def _prom_min():
    tr = np.asarray(INVENTED['transit'])[np.asarray(INVENTED['zone_by_region']) - 1]
    return int(INVENTED['handling_days']) + tr[:, 0].astype(int)                         # [4]


def _thin(par):
    tb = par.thin_bound
    if tb is None:
        q1 = min(1.0, 1.5 * float(par.kappa_org_med))
        q2 = (1 - q1) * float(par.a_max)
        q3 = (1 - q1) * (1 - float(par.a_max)) * min(1.0, SPEC['brand_quality_own'] * INVENTED['ctr1'])
        tb = (q1, q2, q3)
    q1, q2, q3 = [float(x) for x in tb]
    A = q1
    B = q2 / (1 - q1) if q1 < 1 else 0.0
    Cc = q3 / ((1 - q1) * (1 - B)) if (q1 < 1 and B < 1) else 0.0
    return (q1, q2, q3), (A, B, Cc)


def _subsets(m):
    return ((np.arange(2 ** m)[:, None] >> np.arange(m)[None, :]) & 1).astype(np.float64)


_NL_CACHE = {}


def _nl(m):
    """cached NestedLogit(m) (subset matrices are immutable)."""
    o = _NL_CACHE.get(m)
    if o is None:
        o = _NL_CACHE[m] = NestedLogit(m)
    return o


# ================================================================================================= engine options
@dataclass
class EngineOptions:
    """FROZEN options of the expected engine (rev 2, critique 4).  Every array option may carry leading batch axes B
    (broadcast together); outputs then carry the same leading axes.  n = items of the category, S = shops.

    season       None: the day's S_day H_norm; a float (1.0 for calibration, D6)
    P            [B.., n] total-price override (FD on prices, single-item promotions, R43 P = pbar)
    dv           [B.., n] additive utility offset (FD on beta_r / beta_n / delta / promo terms, Gruen variants)
    avail        [B.., n] bool availability mask applied on top of listing / stock (stockout one item at a time, R72)
    force_win    [B.., n] bool items forced into both display windows beyond K_vis (if listed, displayed and, for the
                 in-stock window, in stock): the 'W = C + m' rows of the D112 Gruen decomposition
    q_override   [B.., S, 9] consideration marginals (skips the reach / auction computation)
    a_org, a_aw  [B.., S] reach overrides (kappa_org_med, a_max, e_LR solves)
    paid         [B.., S, 9] paid-click consideration override (bid / budget perturbations solved by the caller)
    leniency     [B.., S]; rating_eff, nrev365, nrev_total [B.., n]; orders_total [B.., S]  state overrides
    extra_items  list (length B or 1) of lists of (j, host s): templates inserted together into host shops, first in the
                 display order (template calibration state s11.1 step 8; R58; R72 inserts n = 1..48 items)
    include_us   our shop in the market (False: rivals only)
    cold_start   False drops the zero-review and new-store terms (template calibration state)
    deal_off     deal flags 0, pref = P (D6)
    returning    include repeat purchases of the customer grids (and ours if include_us)
    M            override of CatParams.M
    dayads       ads.DayAds to use (None: built from the state with ads.prepare_ads)
    units_only   return only units (fast path for bisections)"""
    season: Optional[float] = None
    P: Optional[np.ndarray] = None
    dv: Optional[np.ndarray] = None
    avail: Optional[np.ndarray] = None
    force_win: Optional[np.ndarray] = None
    q_override: Optional[np.ndarray] = None
    a_org: Optional[np.ndarray] = None
    a_aw: Optional[np.ndarray] = None
    paid: Optional[np.ndarray] = None
    leniency: Optional[np.ndarray] = None
    rating_eff: Optional[np.ndarray] = None
    nrev365: Optional[np.ndarray] = None
    nrev_total: Optional[np.ndarray] = None
    orders_total: Optional[np.ndarray] = None
    extra_items: Optional[list] = None
    include_us: bool = True
    cold_start: bool = True
    deal_off: bool = False
    returning: bool = True
    M: Optional[float] = None
    dayads: Any = None
    units_only: bool = False


def _batch_shape(o, n, S):
    """leading batch shape of all array options (broadcast)."""
    shapes = []
    for name, tail in (('P', 1), ('dv', 1), ('avail', 1), ('force_win', 1), ('rating_eff', 1), ('nrev365', 1), ('nrev_total', 1),
                       ('leniency', 1), ('orders_total', 1), ('a_org', 1), ('a_aw', 1), ('q_override', 2),
                       ('paid', 2)):
        a = getattr(o, name)
        if a is not None:
            shapes.append(np.shape(a)[:-tail] if np.ndim(a) > tail else ())
    if o.extra_items is not None and len(o.extra_items) > 1:
        shapes.append((len(o.extra_items),))
    return np.broadcast_shapes(*shapes) if shapes else ()


def _flat(a, bshape, tail_shape):
    """option array -> [B, *tail] with B = prod(bshape)."""
    a = np.asarray(a)
    full = np.broadcast_to(a, tuple(bshape) + tuple(tail_shape))
    return full.reshape((-1,) + tuple(tail_shape))


# ================================================================================================= arrivals (s1)
def mean_arrivals(cw, paths, t, z_neutral=False, M=None):
    """mean_N[c,t] = M S_day H_norm X^eta Z (1 + g_c)^(t/365) (shoppers / day, before gamma and Poisson).
    cw: state.CatWorld; paths: paths.Paths; M overrides cw.params.M (calibration)."""
    par = cw.params
    Mv = float(par.M if M is None else M)
    d = int(t) % 365
    S_day = float(par.season[d]) if par.season is not None else 1.0
    H = float(par.peak[d]) if par.peak is not None else 1.0
    eta = float(par.eta) if np.isfinite(par.eta) else float(INVENTED['eta'])
    X = _ser(paths, 'X', t, 1.0)
    Z = 1.0 if z_neutral else _cser(paths, cw.c, 'Z', t, 1.0)
    dm = _cser(paths, cw.c, 'demand_mult', t, 1.0)
    g = float(par.g_c) if np.isfinite(par.g_c) else 0.0
    return Mv * S_day * H * X ** eta * Z * dm * (1.0 + g) ** (t / 365.0)


def arrivals(world, cw, paths, run_seed, t, z_neutral=False):
    """s1 / D58: gamma from Purpose.GAMMA; for every (k, g): lam = mean_N w_dem[k] w_g gamma, N_cand = Poisson^-1(u1,
    lam p_hi), N_rest = Poisson^-1(u2, lam (1 - p_hi)) with fixed Purpose.NEW_COUNT uniforms per (ci, k, g, day).
    Returns dict(N [9, 4] int (= N_cand + N_rest), N_cand [9, 4], gamma, mean_N).  Pure function of (world, run seed, t,
    paths): R21 calls it directly for 5 seeds without a Sim (D70)."""
    par = cw.params
    ws = _wseed(world)
    ci = int(cw.ci)
    mN = mean_arrivals(cw, paths, t, z_neutral=z_neutral)
    kN = float(INVENTED['k_N'])
    ug = C.uniforms(C.stream_key(ws, run_seed, t, C.Purpose.GAMMA, ci), np.array([0], np.uint64))
    gam = float(C._gamma_q(ug, C._gamma_table_kN(kN))[0] / kN)
    (q1, q2, q3), _ = _thin(par)
    p_hi = min(1.0, q1 + q2 + q3)
    w_dem = np.asarray(par.w_dem, float)
    w_g = np.asarray(SPEC['w_region'], float)
    lam = mN * w_dem[:, None] * w_g[None, :] * gam                                    # [9, 4]
    ids = (2 * np.arange(NSUB * NREG)).astype(np.uint64)
    key = C.stream_key(ws, run_seed, t, C.Purpose.NEW_COUNT, ci)
    u1 = C.uniforms(key, ids).reshape(NSUB, NREG)
    u2 = C.uniforms(key, ids + np.uint64(1)).reshape(NSUB, NREG)
    Nc = C._poisson_ppf(u1, lam * p_hi) if p_hi > 0 else np.zeros((NSUB, NREG), np.int64)
    Nr = C._poisson_ppf(u2, lam * (1 - p_hi)) if p_hi < 1 else np.zeros((NSUB, NREG), np.int64)
    Nc = np.maximum(np.where(lam * p_hi > 0, Nc, 0), 0).astype(np.int64)
    Nr = np.maximum(np.where(lam * (1 - p_hi) > 0, Nr, 0), 0).astype(np.int64)
    return dict(N=Nc + Nr, N_cand=Nc, N_rest=Nr, gamma=gam, mean_N=mN, lam=lam, p_hi=p_hi)


def expected_arrivals(cw, paths, t, season=None, M=None, z_neutral=False):
    """noise-free arrivals dict (same keys as arrivals): mean_N w_dem w_g, no gamma, no Poisson (warm-up, RO twins,
    calibration).  season (float) replaces every day multiplier (D6: season 1, X = Z = growth = 1)."""
    par = cw.params
    if season is not None:
        mN = float(par.M if M is None else M) * float(season)
    else:
        mN = mean_arrivals(cw, paths, t, z_neutral=z_neutral, M=M)
    w_dem = np.asarray(par.w_dem, float)
    lam = mN * w_dem[:, None] * np.asarray(SPEC['w_region'], float)[None, :]
    return dict(N=lam, N_cand=np.zeros_like(lam), N_rest=lam.copy(), gamma=1.0, mean_N=mN, lam=lam, p_hi=0.0)


# ================================================================================================= T4 part a: state
@dataclass
class DayState:
    """T4a output for one category (rev 2, D95).

    v [3, n] utility per segment (nan for items that cannot be chosen today); ev [3, n] = exp(v / l2) (0 off-window);
    window {(s, k): item index array} (K_vis in-stock displayed window); window_all {(s, k): window ignoring stock
    (repeat occasions, s7)}; eligible [S, 9] bool; a_org [S], a_aw [S]; pbar [n]; nmed [9]; searches_exp [nterm] (S_t
    of the day: expected new-shopper head / brand searches + expected repeat-occasion searches, s17); term-choice
    probabilities of a new (c, k) shopper: p_brand [S, 9] (searches shop b's brand term), p_head [9] (searches the head
    term); l1, l2; extra (module-private caches)."""
    v: np.ndarray
    ev: np.ndarray
    window: Dict[Any, np.ndarray]
    window_all: Dict[Any, np.ndarray]
    eligible: np.ndarray
    a_org: np.ndarray
    a_aw: np.ndarray
    pbar: np.ndarray
    nmed: np.ndarray
    searches_exp: np.ndarray
    p_brand: np.ndarray
    p_head: np.ndarray
    l1: float
    l2: float
    extra: Dict[str, Any] = field(default_factory=dict)


def _nmed(cw, market):
    """D81: median nrev365 over all listed rival items of k (>= 3 items, else the category median)."""
    it, dy = cw.items, market.items
    riv = (it.owner > 0) & dy.listed
    vals = dy.nrev365
    allm = float(np.median(vals[riv])) if riv.any() else 0.0
    out = np.full(NSUB, allm)
    sub = it.sub
    for k in range(NSUB):
        m = riv & (sub == k)
        if m.sum() >= 3:
            out[k] = float(np.median(vals[m]))
    return out


def _d_eff(cw, market):
    """[S, 4] effective delivery days (s3; D39 regional only for our fast promise)."""
    sh, sd = cw.shops, market.shops
    S = sd.S
    prom = np.where(np.arange(S) == 0, sd.promise_days, sh.promise_days).astype(float)
    ont = np.where(np.arange(S) == 0, sd.ontime_90, sh.ontime).astype(float)
    late = np.where(np.arange(S) == 0, sd.late_mean_90, sh.late_mean).astype(float)
    late_term = (1.0 - np.nan_to_num(ont, nan=1.0)) * np.nan_to_num(late)
    d = np.clip(prom, 1, 30)[:, None] + late_term[:, None] + np.zeros((1, NREG))
    if bool(sd.fast_promise[0]):
        d[0] = np.clip(_prom_min(), 1, 30) + late_term[0]
    return d


def update_memory(cw, market, paths, t, world=None):
    """T4 part 1 (s3): pref recursion with w_ref = (1 - rho_ref) min(1, units[t-1] / units_ref) and the 1.3 cap, deal
    flags and the 90-day deal-day ring, nrev365 from the ring, rating_eff from the exponential sums (aftersales /
    rivals write the rings), nmed per k over ALL listed rival items of k (D81; >= 3 rival items else the category
    median), d_eff per shop and region.  Idempotent within a day (the second call on day t changes nothing)."""
    ex = market.extra
    if ex.get('demand_mem_day') == int(t):
        return
    it, dy = cw.items, market.items
    P = dy.P
    # pref (s3): yesterday's units and price
    P_prev = ex.get('demand_P_prev')
    if P_prev is None or len(P_prev) != it.n:
        P_prev = P.copy()
    rho = _rho_ref(world)
    with np.errstate(divide='ignore', invalid='ignore'):
        ur = np.where(it.units_ref > 0, np.nan_to_num(dy.units_yday) / it.units_ref, 0.0)
    w = (1 - rho) * np.minimum(1.0, np.nan_to_num(ur))
    fresh = dy.listed & ((dy.list_day == int(t)) | ~np.isfinite(dy.pref) | (dy.pref <= 0))
    ok = dy.listed & ~fresh & np.isfinite(P_prev) & (P_prev > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = (1 - w) * np.log(dy.pref) + w * np.log(np.minimum(P_prev, SPEC['pref_cap'] * dy.pref))
    dy.pref[:] = np.where(ok, np.exp(lp), dy.pref)
    dy.pref[:] = np.where(fresh, P, dy.pref)
    # deal flag of today (written after the 90-day count is taken; the count covers days t-90..t-1)
    ddays = dy.deal_ring.sum(0).astype(float)
    deal = _deal(P, dy.pref)
    dy.deal_ring[int(t) % 90] = (deal > 0) & dy.listed
    ex['demand_ddays'] = (int(t), ddays)
    # reviews
    dy.nrev365[:] = dy.nrev_ring.sum(0)
    ex['demand_nmed'] = (int(t), _nmed(cw, market))
    market.shops.d_eff[:] = _d_eff(cw, market)
    ex['demand_P_prev'] = P.copy()
    ex['demand_mem_day'] = int(t)


def _deal(P, pref):
    dmin, dref = INVENTED['d_min'], SPEC['d_ref']
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.maximum(0.0, 1.0 - P / pref)
    depth = np.nan_to_num(depth)
    return np.where(depth >= dmin - 1e-12, np.minimum(1.0, (depth - dmin) / (dref - dmin)), 0.0)


def _rival_median_P(cw, market):
    it, dy = cw.items, market.items
    riv = (it.owner > 0) & dy.listed
    out = np.full(NSUB, np.inf)
    for k in range(NSUB):
        m = riv & (it.sub == k)
        if m.any():
            out[k] = float(np.median(dy.P[m]))
    return out


def _display_order(cw, market, t, weekly_rivals=True):
    """the display lists {(s, k): item indices} and the hidden mask of day t WITHOUT writing the market (pure)."""
    it, dy, sd = cw.items, market.items, market.shops
    ex = market.extra
    shop = _shop_of(cw)
    units28 = dy.units_ring.sum(0)
    new = (int(t) - dy.list_day) < SPEC['new_item_days']
    riv_sig = (dy.listed & (it.owner > 0)).tobytes() + sd.active.tobytes()
    old = market.display
    rebuild = (not weekly_rivals) or C.weekday(t) == 0 or ex.get('demand_disp_sig') != riv_sig \
        or not any(s > 0 for (s, k) in old)
    disp = {key: v for key, v in old.items() if key[0] > 0} if not rebuild else {}

    def order(idx):
        # new items first (newest first), then 28-day units descending, ties by index
        return idx[np.lexsort((idx, -units28[idx], -np.where(new[idx], dy.list_day[idx], -10 ** 9), ~new[idx]))]

    if rebuild:
        riv = np.flatnonzero(dy.listed & (it.owner > 0))
        if len(riv):
            o = order(riv)
            cell = shop[o] * NSUB + it.sub[o]
            oo = o[np.argsort(cell, kind='stable')]
            cs = shop[oo] * NSUB + it.sub[oo]
            cuts = np.flatnonzero(np.diff(cs)) + 1
            for grp in np.split(oo, cuts):
                disp[(int(shop[grp[0]]), int(it.sub[grp[0]]))] = grp
    mine = np.flatnonzero(dy.listed & (it.owner < 0))
    if len(mine):
        tix = _tid_index(cw, market)
        for k in range(NSUB):
            idx = mine[it.sub[mine] == k]
            if not len(idx):
                continue
            base = order(idx)
            ag = market.our_order.get(k) if market.our_order else None
            if ag is None and market.our_order:
                ag = market.our_order.get(C.SUBS_OF[cw.c][k])
            if ag:
                ids = set(idx.tolist())
                first = [tix[x] for x in ag if x in tix and tix[x] in ids]
                seen = set(first)
                base = np.array(first + [j for j in base.tolist() if j not in seen], np.int64)
            disp[(0, k)] = base
    med = _rival_median_P(cw, market)
    hidden = np.zeros(it.n, bool)
    if len(mine):
        hidden[mine] = dy.P[mine] > SPEC['price_cap_mult'] * med[it.sub[mine]]
    return disp, hidden, riv_sig, rebuild


def display_windows(cw, market, t, weekly_rivals=True):
    """s3 / s13 display order: agent order for our shop if set, else (listed < 14 days first, newest first) then trailing
    28-day units descending; rivals weekly (D38).  Items priced above 5 x the median rival total in k are hidden (D84).
    Writes market.display; returns the K_vis in-stock windows and the stock-blind windows."""
    disp, hidden, sig, rebuilt = _display_order(cw, market, t, weekly_rivals)
    market.display.clear()
    market.display.update(disp)
    market.extra['demand_hidden'] = hidden
    if rebuilt:
        market.extra['demand_disp_sig'] = sig
    pool = _build_pool(cw, market, include_us=True)
    return pool['window'], pool['window_all']


def _display_current(cw, market):
    """True if market.display lists exactly the listed items of the active shops (no recomputation needed)."""
    it, dy = cw.items, market.items
    n_disp = sum(len(v) for v in market.display.values())
    return n_disp == int(dy.listed.sum()) and market.extra.get('demand_hidden') is not None


def _tid_index(cw, market):
    tix = market.extra.get('demand_tix')
    if tix is None or len(tix) != cw.items.n:
        tix = {str(x): j for j, x in enumerate(cw.items.tid)}
        market.extra['demand_tix'] = tix
    return tix


def _ranks(cw, market, display=None):
    """position of every displayed item in its (s, k) display list; -1 not displayed."""
    rank = np.full(cw.items.n, -1, np.int64)
    disp = market.display if display is None else display
    if disp:
        keys = list(disp.keys())
        arrs = [np.asarray(disp[k], np.int64) for k in keys]
        if arrs:
            idx = np.concatenate(arrs)
            pos = np.concatenate([np.arange(len(a)) for a in arrs])
            rank[idx] = pos
    return rank


def _build_pool(cw, market, include_us=True, rank=None, display=None, hidden=None, avail=None):
    """window candidates sorted by (cell = s 9 + k, display position): stock-blind pool with its K_vis window and the
    in-stock flags; plus the window dicts.  display / hidden override the market's (pure engine); avail [n] removes
    items from both windows."""
    it, dy, sd = cw.items, market.items, market.shops
    shop = _shop_of(cw)
    if rank is None:
        rank = _ranks(cw, market, display)
    if hidden is None:
        hidden = market.extra.get('demand_hidden')
    if hidden is None or len(hidden) != it.n:
        hidden = np.zeros(it.n, bool)
    open_ = np.where(np.arange(sd.S) == 0, bool(sd.store_open[0]) and include_us, sd.active)
    ok = (rank >= 0) & dy.listed & open_[shop] & ~hidden
    idx = np.flatnonzero(ok)
    cell = shop[idx] * NSUB + it.sub[idx].astype(np.int64)
    o = np.lexsort((rank[idx], cell))
    idx, cell = idx[o], cell[o]
    npool = len(idx)
    first = np.r_[True, cell[1:] != cell[:-1]] if npool else np.zeros(0, bool)
    start_of = np.maximum.accumulate(np.where(first, np.arange(npool), 0)) if npool else np.zeros(0, np.int64)
    pos_all = np.arange(npool) - start_of
    in_all = pos_all < K_VIS
    stock = dy.in_stock[idx].astype(bool)
    cs = np.cumsum(stock)
    prev = np.r_[0, cs[:-1]] if npool else np.zeros(0, np.int64)
    rc = cs - prev[start_of] if npool else np.zeros(0, np.int64)
    in_win = stock & (rc <= K_VIS)
    window, window_all = {}, {}
    if npool:
        bounds = np.flatnonzero(first)
        ends = np.r_[bounds[1:], npool]
        for a, b in zip(bounds.tolist(), ends.tolist()):
            c = int(cell[a])
            key = (c // NSUB, c % NSUB)
            seg = slice(a, b)
            wa = idx[seg][in_all[seg]]
            window_all[key] = wa
            wi = idx[seg][in_win[seg]]
            if len(wi):
                window[key] = wi
    return dict(idx=idx, cell=cell, start_of=start_of, in_all=in_all, stock=stock, in_win=in_win, window=window,
                window_all=window_all, rank=rank)


def _pool_win_rows(pool, avail_rows):
    """per-row stock-aware window membership [B, npool] under an availability mask [B, n]."""
    idx, start_of = pool['idx'], pool['start_of']
    a = avail_rows[:, idx] & pool['stock'][None, :]
    cs = np.cumsum(a, axis=1)
    prev = np.concatenate([np.zeros((a.shape[0], 1), cs.dtype), cs[:, :-1]], axis=1)
    rc = cs - prev[:, start_of]
    return a & (rc <= K_VIS)


def utility(cw, market, paths, t, run_seed, opts=None, world=None, xi=None):
    """v [B.., 3, n] for every item of the category (s3) under EngineOptions `opts` (P, dv, state overrides, cold_start,
    deal_off).  xi from Purpose.XI (run scope; the expected engine uses xi = 0).
    WP4 optional: world (a_seg, world seed; default: SPEC a_seg with equal weights); xi=False forces xi = 0 (default:
    xi on iff opts is None and run_seed >= 0)."""
    o = opts if opts is not None else EngineOptions()
    xi_on = (opts is None and run_seed is not None and run_seed >= 0) if xi is None else bool(xi)
    bshape = _batch_shape(o, cw.items.n, market.shops.S)
    v, _ = _utility(cw, market, paths, t, run_seed, o, world, xi_on=xi_on, bshape=bshape)
    return v[0] if bshape == () else v.reshape(tuple(bshape) + v.shape[1:])


def _utility(cw, market, paths, t, run_seed, o, world, xi_on=False, bshape=None):
    """internal: v [B, 3, n] (flat batch) and the parts dict."""
    it, dy, sd, sh, par = cw.items, market.items, market.shops, cw.shops, cw.params
    n, S = it.n, sd.S
    if bshape is None:
        bshape = _batch_shape(o, n, S)
    shop = _shop_of(cw)
    w_seg, a_seg = _segs(world)
    cpi = _ser(paths, 'cpi', t, 1.0)
    pbar = it.P_ref * cpi
    P = _flat(dy.P if o.P is None else o.P, bshape, (n,))
    x = P / pbar
    m_r, prior = SPEC['rating_m'], SPEC['rating_prior']
    if o.rating_eff is None:
        rating = (m_r * prior + dy.rate_ws) / (m_r + dy.rate_w)
        rating = np.where(np.isfinite(rating) & (rating > 0), rating, prior)
        rating = rating[None, :]
    else:
        rating = _flat(o.rating_eff, bshape, (n,))
    nrev = dy.nrev365[None, :] if o.nrev365 is None else _flat(o.nrev365, bshape, (n,))
    nrt = dy.nrev_total[None, :] if o.nrev_total is None else _flat(o.nrev_total, bshape, (n,))
    nm = market.extra.get('demand_nmed')
    nmed = nm[1] if (nm is not None and nm[0] == int(t)) else _nmed(cw, market)
    d_eff = sd.d_eff if np.all(np.isfinite(sd.d_eff)) and np.any(sd.d_eff > 0) else _d_eff(cw, market)
    d_base = d_eff.min(1)
    lenv = sd.leniency[None, :] if o.leniency is None else _flat(o.leniency, bshape, (S,))
    ordt = sd.orders_total[None, :] if o.orders_total is None else _flat(o.orders_total, bshape, (S,))
    n0 = SPEC['n0']
    with np.errstate(divide='ignore', invalid='ignore'):
        vb = (it.delta[None, :] + par.beta_r * np.log(rating / prior)
              + par.beta_n * np.log((n0 + nrev) / (n0 + nmed[it.sub][None, :]))
              - par.beta_d * d_base[shop][None, :] + par.beta_len * lenv[:, shop])
    price_mult = np.ones_like(ordt[:, shop])
    if o.cold_start:
        e = market.extra.get('econ_us')
        if e is None or (e['beta0_mult_us'] == 1.0 and e['new_store_mult_us'] == 1.0):
            vb = vb - par.beta_0 * np.exp(-nrt / SPEC['beta0_scale'])
            price_mult = 1.0 + SPEC['new_store'] * np.exp(-ordt[:, shop] / SPEC['new_store_scale'])
        else:                                       # round-5 what-if W3 (sim05.econ): our shop's cold-start terms
            us = (np.asarray(it.owner) < 0)[None, :]
            vb = vb - par.beta_0 * np.where(us, float(e['beta0_mult_us']), 1.0) * np.exp(-nrt / SPEC['beta0_scale'])
            price_mult = 1.0 + SPEC['new_store'] * np.where(us, float(e['new_store_mult_us']), 1.0) * \
                np.exp(-ordt[:, shop] / SPEC['new_store_scale'])
    if not o.deal_off:
        dd = market.extra.get('demand_ddays')
        ddays = dd[1] if (dd is not None and dd[0] == int(t)) else dy.deal_ring.sum(0).astype(float)
        deal = _deal(P, dy.pref[None, :])
        lam = np.minimum(par.lambda_loss, SPEC['lam_loss_cap'] * it.alpha)
        with np.errstate(invalid='ignore'):
            loss = np.maximum(0.0, (P - dy.pref[None, :]) / pbar)
        vb = vb + par.beta_deal * deal * np.exp(-INVENTED['f_deal'] * ddays) - lam * np.nan_to_num(loss)
    if xi_on:
        u = C.uniforms(C.stream_key(_wseed(world), run_seed, t, C.Purpose.XI, int(cw.ci)), np.arange(n, dtype=np.uint64))
        vb = vb + INVENTED['sig_xi'] * C._ndtri(np.clip(u, 1e-12, 1 - 1e-12))[None, :]
    if o.dv is not None:
        vb = vb + _flat(o.dv, bshape, (n,))
    ax = it.alpha[None, :] * x * price_mult
    v = vb[:, None, :] - a_seg[None, :, None] * ax[:, None, :]
    v = np.nan_to_num(v, nan=-np.inf)
    return v, dict(pbar=pbar, P=P, w_seg=w_seg, a_seg=a_seg, nmed=nmed, d_eff=d_eff, d_base=d_base, rating=rating,
                   nrev=nrev, bshape=bshape, cpi=cpi)


def _region_factor(cw, market, d_eff, l2):
    """fr [S, 4] = exp(-beta_d (d_eff[s, g] - min_g d_eff[s]) / l2) (ours with fast promise only differs from 1)."""
    par = cw.params
    return np.exp(-float(par.beta_d) * (d_eff - d_eff.min(1, keepdims=True)) / l2)


def _term_probs(aw, pi_brand):
    """aw [B, S, 9] (awareness x eligibility) -> p_brand [B, S, 9], p_head [B, 9], conditional (given b not aware):
    p_head_nb [B, S, 9], p_brand_nb [B, S(b), S(b'), 9]."""
    awc = np.clip(aw, 0.0, 1.0 - 1e-15)
    f = 1.0 - awc[..., None] + awc[..., None] * _GLX                                     # [B, S, 9, 16]
    lf = np.log(f)
    Lall = lf.sum(1)                                                                      # [B, 9, 16]
    Eb = np.exp(Lall[:, None] - lf) @ _GLW                                                # [B, S, 9]
    p_brand = pi_brand * awc * Eb
    l1m = np.log1p(-awc)                                                                  # [B, S, 9]
    sum_l1m = l1m.sum(1)                                                                  # [B, 9]
    p_head = 1.0 - pi_brand * (1.0 - np.exp(sum_l1m))
    none_ex = np.exp(sum_l1m[:, None, :] - l1m)
    p_head_nb = 1.0 - pi_brand * (1.0 - none_ex)
    S = aw.shape[1]
    pair = np.exp(Lall[:, None, None] - lf[:, :, None] - lf[:, None, :]) @ _GLW           # [B, S, S, 9]
    p_brand_nb = pi_brand * awc[:, None, :, :] * pair * (1.0 - np.eye(S))[None, :, :, None]
    return p_brand, p_head, p_head_nb, p_brand_nb


def _our_rates(cw, market, t, season=None):
    """expected occasion rate per alive customer today and the alive index (s7)."""
    ou, par = market.ours, cw.params
    n = ou.n
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    ia = np.flatnonzero(ou.alive[:n] & (ou.lapse_day[:n] > int(t)) & ~ou.no_repeat[:n])
    if not len(ia):
        return ia, np.zeros(0)
    want = ou.want_ring[:, ia].sum(0)
    f = np.where(want > 0, ou.oos_ring[:, ia].sum(0) / np.maximum(want, 1e-12), 0.0)
    d = int(t) % 365
    SH = float(season) if season is not None else float(par.season[d]) * float(par.peak[d])
    rate = SPEC['occ_mult'] * ou.lam[ia] / 7.0 * SH * (1.0 - SPEC['kappa_oos'] * f) * ou.mult[ia]
    return ia, rate


def _occ_k_weights(cw, listed_k):
    """w_dem renormalised over the listed subcategories [.., 9] (rows with nothing listed: 0)."""
    w = np.asarray(cw.params.w_dem, float) * listed_k
    s = w.sum(-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(s > 0, w / np.where(s > 0, s, 1.0), 0.0)


def prepare_state(world, cw, market, paths, t, run_seed, opts=None, update=True):
    """T4a: update_memory + display_windows + utility + eligibility + ads.organic_reach / ads.awareness_reach + term-choice
    probabilities + expected searches per term -> DayState.  Needs no ad statistics (breaks the rev-1 circularity).
    WP4 optional: update=False never mutates the market (expected engine)."""
    o = opts if opts is not None else EngineOptions()
    it, dy, sd, par = cw.items, market.items, market.shops, cw.params
    n, S = it.n, sd.S
    if update:
        update_memory(cw, market, paths, t, world=world)
        display_windows(cw, market, t)
    l1, l2 = _l12(par)
    bshape = _batch_shape(o, n, S)
    xi_on = (opts is None) and update and (run_seed is not None and run_seed >= 0)
    v, parts = _utility(cw, market, paths, t, run_seed, o, world, xi_on=xi_on, bshape=bshape)
    B = v.shape[0]
    if update or _display_current(cw, market):
        pool = _build_pool(cw, market, include_us=o.include_us)
    else:
        dsp, hid, _, _ = _display_order(cw, market, t)
        pool = _build_pool(cw, market, include_us=o.include_us, display=dsp, hidden=hid)
    idx, cell = pool['idx'], pool['cell']
    if o.avail is not None:
        av = _flat(o.avail, bshape, (n,)).astype(bool)
        in_win = _pool_win_rows(pool, av)
        in_all = _pool_win_rows(dict(pool, stock=np.ones(len(idx), bool)), av)
    else:
        in_win = np.broadcast_to(pool['in_win'], (B, len(idx)))
        in_all = np.broadcast_to(pool['in_all'], (B, len(idx)))
    if o.force_win is not None:
        fw = _flat(o.force_win, bshape, (n,)).astype(bool)[:, idx]
        in_win = np.broadcast_to(in_win, fw.shape) | (fw & pool['stock'][None, :])
        in_all = np.broadcast_to(in_all, fw.shape) | fw
    e_pool = np.exp(v[:, :, idx] / l2)                                                  # [B, 3, np]
    nc = S * NSUB
    I = np.zeros((B, NSEG, nc))
    I_all = np.zeros((B, NSEG, nc))
    if len(idx):
        I = _cell_sum(e_pool * in_win[:, None, :], cell, nc)
        I_all = _cell_sum(e_pool * in_all[:, None, :], cell, nc)
    ins = None
    if o.extra_items:
        ins = _insert_extra(cw, market, o, bshape, B, v, parts, pool, in_win, in_all, I, I_all, l2, world)
        in_win, in_all = ins['in_win'], ins['in_all']
    I = I.reshape(B, NSEG, S, NSUB)
    I_all = I_all.reshape(B, NSEG, S, NSUB)
    elig = I[:, 0] > 0                                                                    # [B, S, 9]
    # reach
    if world is not None and float((getattr(world, 'params', None) or {}).get('omega', 0.0) or 0.0) != 0.0:
        # DA-10 (audit): the s2 / s14 cross-category spill-over sensitivity (omega = 0.2) is NOT implemented -- the
        # other categories' Zd / G are not passed here; a world with omega != 0 would silently run the main model
        raise NotImplementedError('omega != 0 (s2 cross-category spill-over sensitivity) is not implemented in sim05')
    a_org = ADS.organic_reach(cw, market)[None, :] if o.a_org is None else _flat(o.a_org, bshape, (S,))
    a_aw = ADS.awareness_reach(cw, market)[None, :] if o.a_aw is None else _flat(o.a_aw, bshape, (S,))
    if update and opts is None:
        sd.a_org[:] = a_org[0]
        sd.a_aw[:] = a_aw[0]
    aw = a_aw[:, :, None] * elig
    same = (aw.shape[0] == 1) or bool(np.all(aw == aw[:1]))
    p_brand, p_head, p_head_nb, p_brand_nb = _term_probs(aw[:1] if same else aw, SPEC['pi_brand'])
    # expected searches S_t (s2 / s17)
    if o.season is not None:
        mN = float(par.M if o.M is None else o.M) * float(o.season)
    else:
        mN = mean_arrivals(cw, paths, t, M=o.M)
    wd = np.asarray(par.w_dem, float)
    nterm = len(market.ads.terms)
    sx = np.zeros(nterm)
    sx[:NSUB] = mN * wd * p_head[0]
    sx[NSUB:NSUB + S] = mN * (p_brand[0] * wd[None, :]).sum(1)
    occ_r = _grid_occasions(cw, market, t, o.season)
    listed_k = I_all[0, 0] > 0                                                            # [S, 9]
    wk = _occ_k_weights(cw, listed_k)
    pib = SPEC['pi_brand']
    sx[NSUB:NSUB + S] += pib * occ_r
    sx[:NSUB] += (1 - pib) * (occ_r[:, None] * wk).sum(0)
    ia, rate = _our_rates(cw, market, t, o.season)
    occ_us = float(rate.sum()) if (o.include_us and len(rate)) else 0.0
    if occ_us > 0 and listed_k[0].any():
        sx[NSUB] += pib * occ_us
        sx[:NSUB] += (1 - pib) * occ_us * wk[0]
    fr = _region_factor(cw, market, parts['d_eff'], l2)
    ev = np.zeros((B, NSEG, n))
    ev[:, :, idx] = e_pool * in_win[:, None, :len(idx)]
    vv = np.full((B, NSEG, n), np.nan)
    vv[:, :, idx[pool['in_all']]] = v[:, :, idx[pool['in_all']]]
    sq = (B == 1 and bshape == ())
    st = DayState(v=vv[0] if sq else vv, ev=ev[0] if sq else ev, window=pool['window'], window_all=pool['window_all'],
                  eligible=elig[0] if sq else elig, a_org=a_org[0] if a_org.shape[0] == 1 else a_org,
                  a_aw=a_aw[0] if a_aw.shape[0] == 1 else a_aw, pbar=parts['pbar'], nmed=parts['nmed'],
                  searches_exp=sx, p_brand=p_brand[0], p_head=p_head[0], l1=l1, l2=l2,
                  extra=dict(B=B, bshape=bshape, v_full=v, e_pool=e_pool, pool=pool, in_win=in_win, in_all=in_all,
                             I=I, I_all=I_all, elig=elig, a_org=a_org, a_aw=a_aw, aw=aw, p_brand=p_brand,
                             p_head=p_head, p_head_nb=p_head_nb, p_brand_nb=p_brand_nb, term_same=same, fr=fr,
                             w_seg=parts['w_seg'], a_seg=parts['a_seg'], P=parts['P'], mean_N=mN, occ_rival=occ_r,
                             occ_k=wk, occ_us=occ_us, our_rates=(ia, rate), run_seed=run_seed, t=int(t), ins=ins,
                             opts=o, include_us=o.include_us, d_eff=parts['d_eff'], cpi=parts['cpi']))
    return st


def _cell_sum(x, cell, nc):
    """sum over the last axis of x [..., np] grouped by sorted cell index -> [..., nc]."""
    out = np.zeros(x.shape[:-1] + (nc,))
    if x.shape[-1] == 0:
        return out
    first = np.r_[True, cell[1:] != cell[:-1]]
    starts = np.flatnonzero(first)
    out[..., cell[starts]] = np.add.reduceat(x, starts, axis=-1)
    return out


def _insert_extra(cw, market, o, bshape, B, v, parts, pool, in_win, in_all, I, I_all, l2, world):
    """EngineOptions.extra_items: templates inserted first into host shops' display lists (calibration state).
    Modifies I / I_all [B, 3, S*9] in place; returns per-insertion arrays and the per-row window masks."""
    it, dy, sd, par = cw.items, market.items, market.shops, cw.params
    lst = o.extra_items
    rows = []
    for r in range(B):
        items = lst[r] if len(lst) > 1 else lst[0]
        for pos, (j, host) in enumerate(items):
            rows.append((r, int(j), int(host)))
    if not rows:
        return None
    R = np.array(rows, np.int64)
    rr, jj, hh = R[:, 0], R[:, 1], R[:, 2]
    kk = it.sub[jj].astype(np.int64)
    cellx = hh * NSUB + kk
    # order of insertion within (row, cell)
    key = rr * (sd.S * NSUB) + cellx
    o_ = np.argsort(key, kind='stable')
    ks = key[o_]
    firstk = np.r_[True, ks[1:] != ks[:-1]]
    startk = np.maximum.accumulate(np.where(firstk, np.arange(len(ks)), 0))
    nth = np.empty(len(ks), np.int64)
    nth[o_] = np.arange(len(ks)) - startk
    nins = np.zeros((B, sd.S * NSUB), np.int64)
    np.add.at(nins, (rr, cellx), 1)
    # utility of inserted items: host medians of rating / reviews unless overridden at j, P = pbar unless P override,
    # cold-start terms iff opts.cold_start, deal 0
    shop = _shop_of(cw)
    rating = (SPEC['rating_m'] * SPEC['rating_prior'] + dy.rate_ws) / (SPEC['rating_m'] + dy.rate_w)
    rating = np.where(np.isfinite(rating) & (rating > 0), rating, SPEC['rating_prior'])
    med_r = np.full((sd.S, NSUB), SPEC['rating_prior'])
    med_n = np.zeros((sd.S, NSUB))
    med_t = np.zeros((sd.S, NSUB))
    for (s, k) in sorted(set(zip(hh.tolist(), kk.tolist()))):
        m = (shop == s) & (it.sub == k) & dy.listed & (it.owner > 0)
        if m.any():
            med_r[s, k] = float(np.median(rating[m]))
            med_n[s, k] = float(np.median(dy.nrev365[m]))
            med_t[s, k] = float(np.median(dy.nrev_total[m]))
    # state overrides at the template's own index apply to its inserted instance (WP5 contract; integration fix: they
    # were ignored, so the 5-vs-0-review ratio of calibrate's beta_0 solve was identically 1)
    def _ov(arr, default):
        if arr is None:
            return default
        a = _flat(arr, bshape, (it.n,))
        return a[np.minimum(rr, a.shape[0] - 1), jj]
    r_ins = _ov(o.rating_eff, med_r[hh, kk])
    n_ins = _ov(o.nrev365, med_n[hh, kk])
    t_ins = _ov(o.nrev_total, med_t[hh, kk])
    pbar = parts['pbar']
    a_seg = parts['a_seg']
    nmed = parts['nmed']
    if o.P is not None:
        Pr = _flat(o.P, bshape, (it.n,))[np.minimum(rr, _flat(o.P, bshape, (it.n,)).shape[0] - 1), jj]
    else:
        Pr = pbar[jj]
    d_base = parts['d_eff'].min(1)
    lrows = sd.leniency[None, :] if o.leniency is None else _flat(o.leniency, bshape, (sd.S,))
    lenv = lrows[np.minimum(rr, lrows.shape[0] - 1), hh]
    n0 = SPEC['n0']
    with np.errstate(divide='ignore', invalid='ignore'):
        vb = (it.delta[jj] + par.beta_r * np.log(r_ins / SPEC['rating_prior'])
              + par.beta_n * np.log((n0 + n_ins) / (n0 + nmed[kk])) - par.beta_d * d_base[hh]
              + par.beta_len * lenv)
    if o.dv is not None:
        dvf = _flat(o.dv, bshape, (it.n,))
        vb = vb + dvf[np.minimum(rr, dvf.shape[0] - 1), jj]
    pm = np.ones(len(jj))
    if o.cold_start:
        vb = vb - par.beta_0 * np.exp(-t_ins / SPEC['beta0_scale'])
        orows = sd.orders_total[None, :] if o.orders_total is None else _flat(o.orders_total, bshape, (sd.S,))
        pm = 1.0 + SPEC['new_store'] * np.exp(-orows[np.minimum(rr, orows.shape[0] - 1), hh] / SPEC['new_store_scale'])
    vx = vb[:, None] - a_seg[None, :] * (it.alpha[jj] * pm * Pr / pbar[jj])[:, None]      # [nins, 3]
    ex_ = np.exp(vx / l2)
    # truncate the hosts' base windows: base items of a modified cell keep the first K_vis - n_ins positions
    in_win = np.array(in_win, copy=True)
    in_all = np.array(in_all, copy=True)
    idx, cellp = pool['idx'], pool['cell']
    if len(idx):
        cap = K_VIS - nins[:, cellp]                                                      # [B, np]
        cs = np.cumsum(in_win, axis=1)
        prev = np.concatenate([np.zeros((B, 1), cs.dtype), cs[:, :-1]], axis=1)
        rc = cs - prev[:, pool['start_of']]
        in_win = in_win & (rc <= cap)
        csa = np.cumsum(in_all, axis=1)
        preva = np.concatenate([np.zeros((B, 1), csa.dtype), csa[:, :-1]], axis=1)
        rca = csa - preva[:, pool['start_of']]
        in_all = in_all & (rca <= cap)
        e_pool = np.exp(v[:, :, idx] / l2)
        nc = sd.S * NSUB
        I[:] = _cell_sum(e_pool * in_win[:, None, :], cellp, nc)
        I_all[:] = _cell_sum(e_pool * in_all[:, None, :], cellp, nc)
    okins = nth < K_VIS
    for s in range(NSEG):
        np.add.at(I[:, s], (rr[okins], cellx[okins]), ex_[okins, s])
        np.add.at(I_all[:, s], (rr[okins], cellx[okins]), ex_[okins, s])
    return dict(row=rr, j=jj, host=hh, k=kk, cell=cellx, e=ex_ * okins[:, None], in_win=in_win, in_all=in_all, P=Pr,
                ok=okins)


# ================================================================================================= T4 part b: tables
@dataclass
class DayTables:
    """T4b output: everything the day's choices need, for one category.

    st (DayState); I [3, S, 9] inclusive values; A [3, S, 9]; q [S, 9] consideration marginals and parts q_org, q_paid,
    q_aw [S, 9]; theta [3, S, 9] repeat-choice probabilities (s7, out-of-stock treated as in stock); nl {k: NestedLogit};
    cond {k: per-shop expected units of non-candidates / candidates (rival_expected inputs)}; extra."""
    st: DayState
    I: np.ndarray
    A: np.ndarray
    q: np.ndarray
    q_org: np.ndarray
    q_paid: np.ndarray
    q_aw: np.ndarray
    theta: np.ndarray
    nl: Dict[int, Any]
    cond: Dict[int, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


def _click_matrix(dayads, nterm, S):
    """CL [nterm, S]: per-search click probability of every shop (incl. its throttle)."""
    if dayads is None:
        return np.zeros((nterm, S))
    cl = dayads.extra.get('demand_CL') if dayads.extra is not None else None
    if cl is not None and cl.shape == (nterm, S) and dayads.extra.get('demand_CL_ok'):
        return cl
    cl = np.zeros((nterm, S))
    for i, sh in dayads.bidders.items():
        if sh is None or not len(sh) or dayads.stats.get(i) is None:
            continue
        cl[i, sh] = np.asarray(dayads.stats[i]['click'], float)
    dayads.extra['demand_CL'] = cl
    dayads.extra['demand_CL_ok'] = False             # stats may still change (shared throttle); recomputed each call
    return cl


def _marginals(st, dayads, opts, S, nterm, pi_brand=None):
    """(q, q_org, q_paid, q_aw) each [B', S, 9] (B' = 1 when no row varies)."""
    ex = st.extra
    if pi_brand is not None and pi_brand != SPEC['pi_brand']:
        ex = dict(ex)
        ex['p_brand'], ex['p_head'], ex['p_head_nb'], ex['p_brand_nb'] = _term_probs(ex['aw'], float(pi_brand))
        ex['term_same'] = ex['aw'].shape[0] == 1
    o = opts if opts is not None else ex['opts']
    elig = ex['elig']
    a_org, a_aw = ex['a_org'], ex['a_aw']
    same = ex['term_same'] and (a_org.shape[0] == 1) and (o.paid is None or np.ndim(o.paid) == 2) \
        and (o.q_override is None or np.ndim(o.q_override) == 2) and bool(np.all(elig == elig[:1]))
    el = elig[:1] if same else elig
    CL = _click_matrix(dayads, nterm, S)
    CLh = CL[:NSUB, :].T                                                                  # [S, 9]
    CLb = CL[NSUB:NSUB + S, :]                                                            # [S(b'), S(s)]
    pb, ph, phn, pbn = ex['p_brand'], ex['p_head'], ex['p_head_nb'], ex['p_brand_nb']
    if not same and pb.shape[0] == 1 and el.shape[0] > 1:
        pb, ph, phn, pbn = _term_probs(ex['aw'], SPEC['pi_brand'])
    if same:
        pb, ph, phn, pbn = pb[:1], ph[:1], phn[:1], pbn[:1]
    Pc_nb = phn * CLh[None] + np.einsum('xbpk,pb->xbk', pbn, CLb)                       # P(click_b | b not aware)
    Pc = ph[:, None, :] * CLh[None] + np.einsum('xpk,pb->xbk', pb, CLb)
    if o.paid is not None:
        bsh = ex['bshape']
        Pc_nb = _flat(o.paid, bsh, (S, NSUB)) if np.ndim(o.paid) > 2 else np.asarray(o.paid, float)[None]
        Pc = Pc_nb
    aorg = a_org[:1] if same else a_org
    aaw = a_aw[:1] if same else a_aw
    aw = aaw[:, :, None] * el
    q = el * (1.0 - (1.0 - aorg[:, :, None]) * (1.0 - aw) * (1.0 - Pc_nb))
    if o.q_override is not None:
        bsh = ex['bshape']
        qo = _flat(o.q_override, bsh, (S, NSUB)) if np.ndim(o.q_override) > 2 else np.asarray(o.q_override, float)[None]
        q = qo * el
    q_org = el * aorg[:, :, None]
    return q, q_org, el * Pc, aw


def consideration_marginals(world, cw, market, st, dayads, pi_brand=0.5):
    """s2 / D4 marginal consideration probability of every eligible shop in every k for a new shopper:
    q = 1 - (1 - a_org)(1 - P(click))(1 - a_aw), P(click) = P(head term) click|head + sum_b P(brand b) click|brand b,
    P(brand b) = pi_brand E[1[b aware] / #aware] over the independent awareness draws of the eligible shops.
    Returns (q, q_org, q_paid, q_aw), each [S, 9]; ineligible shops 0.
    (WP4: P(click) enters q conditional on the shop not being aware-drawn; see MODULE_SPEC_NOTES.)"""
    S, nterm = market.shops.S, len(market.ads.terms)
    q, qo, qp, qa = _marginals(st, dayads, None, S, nterm, pi_brand)
    sq = lambda a: a[0] if a.shape[0] == 1 else a                                    # noqa: E731
    return sq(q), sq(qo), sq(qp), sq(qa)


def consideration_tables(world, cw, market, st, dayads, opts=None):
    """T4b: consideration marginals (with the day's ads.DayAds) + inclusive values + NestedLogit per k + theta -> DayTables."""
    ex = st.extra
    S, nterm = market.shops.S, len(market.ads.terms)
    l1, l2 = st.l1, st.l2
    q, q_org, q_paid, q_aw = _marginals(st, dayads, opts, S, nterm)
    I, I_all = ex['I'], ex['I_all']                                                       # [B, 3, S, 9]
    with np.errstate(divide='ignore', invalid='ignore'):
        A = np.where(I > 0, I ** (l2 / l1), 0.0)
        Il = I_all ** l2
        theta = Il / (1.0 + Il)
    B = I.shape[0]
    elig_any = (ex['elig'].any(axis=(0, 2))) | (q.reshape(-1, S, NSUB).max(axis=(0, 2)) > 0)
    cols = np.flatnonzero(elig_any)
    m = len(cols)
    fr = ex['fr']
    region = bool(np.any(np.abs(fr[cols] - 1.0) > 1e-15)) if m else False
    nlS = _nl(m)
    Ak = np.moveaxis(A[:, :, cols, :], -1, 1)                                             # [B, 9, 3, m]
    qk = np.moveaxis(q[:, cols, :], -1, 1)                                                # [B', 9, m]
    if region:
        frp = (fr[cols] ** (l2 / l1)).T                                                   # [4, m]
        Ak = Ak[:, None] * frp[None, :, None, None, :]                                    # [B, 4, 9, 3, m]
        qk = qk[:, None]
    us = int(np.flatnonzero(cols == 0)[0]) if (m and cols[0] == 0) else -1
    sh_u, pb_u = nlS.shop_shares(Ak, qk, l1)
    cond = dict(cols=cols, region=region, us_col=us, sh=sh_u, pb=pb_u)
    if us >= 0:
        sh_in, pb_in = nlS.conditional_shares(Ak, qk, l1, us)
        sh_out, pb_out = nlS.conditional_shares(Ak, qk, l1, -1 - us)
        cond.update(sh_in=sh_in, pb_in=pb_in, sh_out=sh_out, pb_out=pb_out)
    else:
        cond.update(sh_in=sh_u, pb_in=pb_u, sh_out=sh_u, pb_out=pb_u)
    sq = (B == 1 and ex['bshape'] == ())
    s0 = (lambda a: a[0]) if sq else (lambda a: a)
    sqq = (lambda a: a[0]) if q.shape[0] == 1 else (lambda a: a)
    nl = {k: nlS for k in range(NSUB)}
    return DayTables(st=st, I=s0(I), A=s0(A), q=sqq(q), q_org=sqq(q_org), q_paid=sqq(q_paid), q_aw=sqq(q_aw),
                     theta=s0(theta), nl=nl, cond=cond,
                     extra=dict(Ib=I, Ab=A, Ib_all=I_all, thetab=theta, qb=q, cols=cols, region=region, l1=l1, l2=l2))


# ================================================================================================= nested logit
class NestedLogit:
    """Vectorised three-level nested logit over consideration subsets of the eligible shops of one (c, k).

    Built per (c, k, day) from the eligible shop list; the subset matrix Bm [2^m, m] is cached per m.  All methods take
    inclusive-value arrays with arbitrary leading batch axes [..., 3 (seg), m (shops)].
    (WP4: one cached instance per m; the category-level tables use m = shops eligible in some k, with q = 0 and A = 0
    for shops not eligible in a given k, so one batched call covers all nine subcategories.)"""

    def __init__(self, m):
        self.m = int(m)
        self.Bm = _subsets(self.m)                                                        # [2^m, m]
        self.BmT = self.Bm.T.copy()
        self.mask = self.Bm > 0
        for a in (self.Bm, self.BmT, self.mask):                                          # shared (cached): read-only
            a.setflags(write=False)

    def subset_weights(self, q):
        """piR [..., 2^m] = prod over shops of q or (1 - q) (independent consideration, D4)."""
        q = np.asarray(q, float)
        return np.prod(np.where(self.mask, q[..., None, :], 1.0 - q[..., None, :]), axis=-1)

    def _mix(self, A, piR, l1):
        D = A @ self.BmT                                                                  # [..., 3, 2^m]
        with np.errstate(divide='ignore', invalid='ignore'):
            Dl = D ** l1
            Pb = Dl / (1.0 + Dl)
            r = np.where(D > 0, piR[..., None, :] * Pb / np.where(D > 0, D, 1.0), 0.0)
        shares = (r @ self.Bm) * A
        pbuy = (piR[..., None, :] * Pb).sum(-1)
        return shares, pbuy

    def shop_shares(self, A, q, l1):
        """expected purchases per shop per shopper [..., 3, m] and Pr(buy) [..., 3] over the subset mixture."""
        return self._mix(np.asarray(A, float), self.subset_weights(q), l1)

    def conditional_shares(self, A, q, l1, forced):
        """same with shop `forced` always in the set (shoppers who consider us) / never (forced = -1 - index)."""
        q = np.array(q, float, copy=True)
        if forced >= 0:
            q[..., forced] = 1.0
        else:
            q[..., -1 - forced] = 0.0
        return self.shop_shares(A, q, l1)


# ================================================================================================= expected engine
def _item_units_new(st, tables, coef, rows_ins=None):
    """units [B, n] of new shoppers from per-(k, seg, col) coefficients coef [B, 9, 3, m] (purchases per shop / I).
    coef already contains N x shares x w_seg / I."""
    ex = st.extra
    pool = ex['pool']
    idx, cell = pool['idx'], pool['cell']
    cols = tables.cond['cols']
    S = tables.extra['Ib'].shape[2]
    colpos = np.full(S, -1, np.int64)
    colpos[cols] = np.arange(len(cols))
    B = ex['B']
    n = ex['v_full'].shape[-1]
    units = np.zeros((B, n))
    if len(idx):
        s_p = cell // NSUB
        k_p = cell % NSUB
        cp = colpos[s_p]
        okc = cp >= 0
        cf = np.moveaxis(coef, 2, 3)[:, k_p[okc], cp[okc], :]                              # [B', npok, 3]
        e = ex['e_pool'][:, :, okc] * ex['in_win'][:, None, okc]                          # [B, 3, npok]
        u = np.einsum('bps,bsp->bp', np.broadcast_to(cf, (B,) + cf.shape[1:]), e)
        units[:, idx[okc]] += u
    ins = ex.get('ins')
    if ins is not None:
        rr, hh, kk, e = ins['row'], ins['host'], ins['k'], ins['e']
        cp = colpos[hh]
        ok = cp >= 0
        cf = coef[np.minimum(rr[ok], coef.shape[0] - 1), kk[ok], :, cp[ok]]                # [nins, 3]
        ui = (cf * e[ok]).sum(-1)
        np.add.at(units, (rr[ok], ins['j'][ok]), ui)
    return units


def _ins_units_by_host(st, tables, coef, ins):
    """new-shopper units of every insertion (row, j, host) [nins] (repeat units of inserted items added pro rata)."""
    cols = tables.cond['cols']
    S = tables.extra['Ib'].shape[2]
    colpos = np.full(S, -1, np.int64)
    colpos[cols] = np.arange(len(cols))
    cp = colpos[ins['host']]
    ok = cp >= 0
    out = np.zeros(len(ins['row']))
    cf = coef[np.minimum(ins['row'][ok], coef.shape[0] - 1), ins['k'][ok], :, cp[ok]]
    out[ok] = (cf * ins['e'][ok]).sum(-1)
    return out


def _new_coef(st, tables, Nout, Ncons, which='uncond'):
    """coefficient [B, 9, 3, m]: expected purchases per shop of new shoppers x w_seg / I (Nout / Ncons [9, 4] or
    [B, 9, 4] counts of shoppers not considering us / considering us)."""
    ex = st.extra
    cond = tables.cond
    w_seg = ex['w_seg']
    cols = cond['cols']
    l2 = st.l2
    Ib = tables.extra['Ib'][:, :, cols, :]                                               # [B, 3, m, 9]
    Ibk = np.moveaxis(Ib, -1, 1)                                                          # [B, 9, 3, m]
    if which == 'uncond':
        sh_o, sh_i = cond['sh'], cond['sh']
    else:
        sh_o, sh_i = cond['sh_out'], cond['sh_in']
    Nout = np.asarray(Nout, float)
    Ncons = np.asarray(Ncons, float)
    if cond['region']:
        # sh [B, 4, 9, 3, m]; N [.., 9, 4]
        No = np.moveaxis(Nout, -1, -2)                                                    # [.., 4, 9]
        Nc = np.moveaxis(Ncons, -1, -2)
        tot = (No[..., None, None] * sh_o + Nc[..., None, None] * sh_i).sum(-4)           # [B, 9, 3, m]
        # region factor is inside A: item share within shop = e / (I fr) -> e / I x 1/fr cancels with A fr^(l2/l1)?
        # within-shop share is e fr / (I fr) = e / I, so dividing by the base I is exact.
    else:
        tot = Nout.sum(-1)[..., None, None] * sh_o + Ncons.sum(-1)[..., None, None] * sh_i  # [B, 9, 3, m]
    with np.errstate(divide='ignore', invalid='ignore'):
        coef = np.where(Ibk > 0, tot * w_seg[None, None, :, None] / np.where(Ibk > 0, Ibk, 1.0), 0.0)
    return coef, tot


_DAYADS_CACHE = {}


def _f8(x):
    return np.float64(x).tobytes()


def _pure_dayads(world, cw, market, paths, t, st, oq, ads_off):
    """speed (exact): ads.prepare_ads(..., resolve_bids=False, record_stats=False) is a pure function of the bids,
    budgets, bid-change days, store_open / active flags, the throttle warm start, the expected searches, our quality,
    the auction parameters (mu_bid, sigma_bid, kbar, cpc_index[t]) and t; the DayAds of an identical key is reused
    (read-only: the expected engine never writes into it except the per-call demand_CL scratch, which is recomputed).
    Bitwise-identical results; the cache holds the last 8 keys."""
    ab, sd, par = market.ads, market.shops, cw.params
    thp = market.extra.get('ads_th_prev')
    key = (cw.c, int(t), len(ab.terms), _f8(par.mu_bid), _f8(par.sigma_bid), _f8(par.kbar), _f8(ADS._cidx(paths, t)),
           _f8(oq), bool(ads_off), ab.bid.tobytes(), ab.budget.tobytes(), np.asarray(ab.bid_changed_day).tobytes(),
           np.asarray(sd.store_open).tobytes(), np.asarray(sd.active).tobytes(),
           np.asarray(st.searches_exp, float).tobytes(), None if thp is None else np.asarray(thp, float).tobytes())
    da = _DAYADS_CACHE.get(key)
    if da is None:
        da = ADS.prepare_ads(world, cw, market, paths, t, st, oq, ads_off=ads_off, resolve_bids=False,
                             record_stats=False)
        if len(_DAYADS_CACHE) >= 8:
            _DAYADS_CACHE.pop(next(iter(_DAYADS_CACHE)))
        _DAYADS_CACHE[key] = da
    return da


def expected_category(world, cw, market, paths, t, opts=None, _st=None):
    """Noise-free expected outcome of one day for one category (calibration, warm-up, rival twins, NF checks), under
    EngineOptions `opts` (default EngineOptions()).  Uses the same NestedLogit core and grid_repeat as rival_expected,
    so expected_category(include_us=False) at a state == rival_expected(ours=None, N = expected) at that state (test).
    Returns dict(units [B.., n] (new + repeat), units_new, units_rep, buyers [B.., 9], arrivals [9], conv, conv_k [9],
    revenue_shop [B.., S], orders_shop, new_customers [B.., S, 3], visits_org / visits_paid / visits_aw / visits [B.., S],
    theta [B.., 3, S, 9], searches_exp [nterm], clicks / spend [nterm, S], no_buy [B.., 9])."""
    o = opts if opts is not None else EngineOptions()
    it, sd = cw.items, market.shops
    n, S = it.n, sd.S
    st = _st if _st is not None else prepare_state(world, cw, market, paths, t, -1, opts=o, update=False)
    da = o.dayads
    if da is None:
        oq = ADS.our_quality(market, t)
        da = _pure_dayads(world, cw, market, paths, t, st, oq, not o.include_us)
    tb = consideration_tables(world, cw, market, st, da, o)
    Narr = expected_arrivals(cw, paths, t, season=o.season, M=o.M)
    Nkg = Narr['N']
    ex = st.extra
    B = ex['B']
    bshape = ex['bshape']
    coef, tot = _new_coef(st, tb, Nkg, np.zeros_like(Nkg), 'uncond')
    units_new = _item_units_new(st, tb, coef)
    units_rep = np.zeros_like(units_new)
    rep = None
    if o.returning:
        rep = _grid_core(world, cw, market, st, tb, t, o.season, include_us=o.include_us)
        units_rep = rep['units']
    units = units_new + units_rep
    unflat = lambda a: a.reshape(tuple(bshape) + a.shape[1:]) if bshape != () else a[0]   # noqa: E731
    if o.units_only:
        return dict(units=unflat(units))
    shop = _shop_of(cw)
    P = ex['P']
    ins = ex.get('ins')
    Pb_ = np.broadcast_to(P, (B, n))
    onehot = np.zeros((n, S))
    onehot[np.arange(n), shop] = 1.0
    revenue_shop = (units * Pb_) @ onehot
    orders_shop = units @ onehot
    if ins is not None:
        # inserted templates sell inside their host shops (their columns were booked to shop 0 above)
        rr, jj, hh = ins['row'], ins['j'], ins['host']
        key = np.unique(rr * n + jj)
        r1, j1 = key // n, key % n
        u1 = units[r1, j1]
        np.add.at(revenue_shop, (r1, 0), -u1 * Pb_[r1, j1])
        np.add.at(orders_shop, (r1, 0), -u1)
        # split each inserted column's units over its hosts in proportion to the host-specific units
        uh = _ins_units_by_host(st, tb, coef, ins)
        if rep is not None and rep.get('ins_units') is not None:
            uh = uh + rep['ins_units']
        np.add.at(revenue_shop, (rr, hh), uh * ins['P'])
        np.add.at(orders_shop, (rr, hh), uh)
    w_seg = ex['w_seg']
    pb = tb.cond['pb']                                                                    # [B, (4), 9, 3]
    if tb.cond['region']:
        buyers = np.einsum('bgks,kg,s->bk', pb, Nkg, w_seg)
    else:
        buyers = np.einsum('bks,k,s->bk', pb, Nkg.sum(1), w_seg)
    arr = Nkg.sum(1)
    conv_k = np.where(arr > 0, buyers / np.maximum(arr, 1e-300), 0.0)
    conv = buyers.sum(-1) / max(float(arr.sum()), 1e-300)
    cols = tb.cond['cols']
    ncs = np.zeros((B, S, NSEG))
    ncs[:, cols, :] = np.moveaxis(tot.sum(1), -1, 1) * w_seg[None, None, :]
    qb = tb.extra['qb']
    visits_org = np.einsum('xsk,k->xs', tb.q_org if tb.q_org.ndim == 3 else tb.q_org[None], arr)
    visits_paid = np.einsum('xsk,k->xs', tb.q_paid if tb.q_paid.ndim == 3 else tb.q_paid[None], arr)
    visits_aw = np.einsum('xsk,k->xs', tb.q_aw if tb.q_aw.ndim == 3 else tb.q_aw[None], arr)
    visits = np.einsum('xsk,k->xs', qb, arr)
    if rep is not None:
        visits = visits + rep['occasions_shop']
    # expected ad charges of every shop over the day's expected searches
    nterm = len(market.ads.terms)
    clicks = np.zeros((nterm, S))
    spend = np.zeros((nterm, S))
    for i, sh in da.bidders.items():
        if sh is None or not len(sh) or da.stats.get(i) is None:
            continue
        clicks[i, sh] = st.searches_exp[i] * np.asarray(da.stats[i]['click'])
        spend[i, sh] = st.searches_exp[i] * np.asarray(da.stats[i]['spend'])
    out = dict(units=unflat(units), units_new=unflat(units_new), units_rep=unflat(units_rep), buyers=unflat(buyers),
               arrivals=arr, conv=unflat(conv[:, None])[..., 0] if bshape != () else float(conv[0]),
               conv_k=unflat(conv_k), revenue_shop=unflat(revenue_shop), orders_shop=unflat(orders_shop),
               new_customers=unflat(ncs), visits_org=unflat(np.broadcast_to(visits_org, (B, S)).copy()),
               visits_paid=unflat(np.broadcast_to(visits_paid, (B, S)).copy()),
               visits_aw=unflat(np.broadcast_to(visits_aw, (B, S)).copy()),
               visits=unflat(np.broadcast_to(visits, (B, S)).copy()), theta=unflat(tb.extra['thetab']),
               searches_exp=st.searches_exp, clicks=clicks, spend=spend,
               no_buy=unflat(arr[None, :] - buyers), mean_N=Narr['mean_N'], tables=tb, dayads=da)
    if rep is not None:
        out['repeat'] = rep
    return out


def shop_elasticity(world, cw, market, paths, t, shop, step=0.01, side='both', items=False, opts=None):
    """shop-wide price elasticity of shop s (all its totals x (1 +- step)) on the expected engine; items=True returns the
    per-item responses (s3 'whole-shop' definition).  `shop` may be an int or a list of shops (one batch pair each)."""
    o = opts if opts is not None else EngineOptions()
    it, dy = cw.items, market.items
    shops = [int(shop)] if np.ndim(shop) == 0 else [int(s) for s in shop]
    so = _shop_of(cw)
    P0 = dy.P if o.P is None else np.asarray(o.P, float)
    rows = []
    sg = {'both': (1, -1), 'up': (1, 0), 'down': (0, -1)}[side]
    for s in shops:
        m = (so == s)
        for sgn in sg:
            rows.append(P0 * np.where(m, 1.0 + sgn * step, 1.0))
    oo = EngineOptions(**{**o.__dict__, 'P': np.array(rows), 'units_only': True})
    u = expected_category(world, cw, market, paths, t, oo)['units']                     # [2 ns, n]
    den = math.log(1 + sg[0] * step) - math.log(1 + sg[1] * step)
    res_items, res_shop = [], []
    for a, s in enumerate(shops):
        up, dn = u[2 * a], u[2 * a + 1]
        m = (so == s)
        with np.errstate(divide='ignore', invalid='ignore'):
            Ei = -(np.log(up) - np.log(dn)) / den
        res_items.append(np.where(m & (up > 0) & (dn > 0), Ei, np.nan))
        res_shop.append(-(math.log(max(up[m].sum(), 1e-300)) - math.log(max(dn[m].sum(), 1e-300))) / den)
    if np.ndim(shop) == 0:
        return res_items[0] if items else res_shop[0]
    return np.array(res_items) if items else np.array(res_shop)


def own_elasticity(world, cw, market, paths, t, items, step=0.01, opts=None):
    """E_own,j: elasticity of j's units (new + repeat) w.r.t. j's OWN price, all other items fixed, batched over `items`
    (one batch row per item).  D55: the promotion dummy is ln lift_j - E_own,j ln(1/0.805)."""
    o = opts if opts is not None else EngineOptions()
    items = np.atleast_1d(np.asarray(items, np.int64))
    P0 = market.items.P if o.P is None else np.asarray(o.P, float)
    nI = len(items)
    rows = np.repeat(P0[None, :], 2 * nI, axis=0)
    rows[np.arange(nI), items] *= (1 + step)
    rows[nI + np.arange(nI), items] *= (1 - step)
    oo = EngineOptions(**{**o.__dict__, 'P': rows, 'units_only': True})
    u = expected_category(world, cw, market, paths, t, oo)['units']
    up, dn = u[np.arange(nI), items], u[nI + np.arange(nI), items]
    den = math.log(1 + step) - math.log(1 - step)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -(np.log(up) - np.log(dn)) / den


# ================================================================================================= repeat (grids)
def _grid_occasions(cw, market, t, season=None):
    """expected occasions per rival shop today [S] (s7: mass x 2 lam / 7 x S H)."""
    g, par = market.rcust, cw.params
    if g is None or g.mass is None:
        return np.zeros(market.shops.S)
    d = int(t) % 365
    SH = float(season) if season is not None else float(par.season[d]) * float(par.peak[d])
    rate = SPEC['occ_mult'] * np.asarray(g.lam, float) / 7.0 * SH                          # [nL]
    occ = np.einsum('slp,l->s', g.mass, rate)
    occ = occ * market.shops.active
    occ[0] = 0.0
    return occ


def _grid_core(world, cw, market, st, tables, t, season=None, include_us=False):
    """rival customers' repeat purchases (and, in the expected engine with include_us, our customers' expected ones)."""
    ex = st.extra
    g, par, it, dy = market.rcust, cw.params, cw.items, market.items
    S = market.shops.S
    B = ex['B']
    n = it.n
    pib = SPEC['pi_brand']
    nterm = len(market.ads.terms)
    d = int(t) % 365
    SH = float(season) if season is not None else float(par.season[d]) * float(par.peak[d])
    I_all = tables.extra['Ib_all']                                                        # [B, 3, S, 9]
    theta = tables.extra['thetab']
    tref = par.theta_ref_shop                                                             # [S, 9, 3]
    if tref is None:
        # before calibrate's first steady state sets theta_ref_shop: acceptance 0.5 (theta = theta_ref, D64), the value
        # calibrate._acceptance and the WP5 reference engine use for a missing reference
        acc = np.full(np.shape(theta), 0.5)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            acc = np.minimum(1.0, theta / (SPEC['occ_mult'] * np.moveaxis(np.asarray(tref, float), -1, 0)[None]))
        acc = np.nan_to_num(acc)
    listed_k = I_all[:, 0] > 0                                                            # [B, S, 9]
    wk = _occ_k_weights(cw, listed_k)                                                     # [B, S, 9]
    rate = SPEC['occ_mult'] * np.asarray(g.lam, float) / 7.0 * SH
    occ_cell = g.mass * rate[None, :, None]                                               # [S, nL, nP]
    occ_s = occ_cell.sum((1, 2)) * market.shops.active
    occ_s[0] = 0.0
    seg_w = np.asarray(g.seg_w, float)                                                    # [S, 3]
    # purchases per (seg, s, k)
    pur = occ_s[None, None, :, None] * np.moveaxis(seg_w, -1, 0)[None, :, :, None] * wk[:, None] * acc   # [B,3,S,9]
    with np.errstate(divide='ignore', invalid='ignore'):
        coef = np.where(I_all > 0, pur / np.where(I_all > 0, I_all, 1.0), 0.0)           # [B, 3, S, 9]
    pool = ex['pool']
    idx, cell = pool['idx'], pool['cell']
    units = np.zeros((B, n))
    if len(idx):
        s_p, k_p = cell // NSUB, cell % NSUB
        cf = coef[:, :, s_p, k_p]                                                         # [B, 3, np]
        e = ex['e_pool'] * ex['in_all'][:, None, :]
        units[:, idx] += (cf * e).sum(1)
    ins = ex.get('ins')
    ins_units = None
    if ins is not None:
        cf = coef[np.minimum(ins['row'], B - 1), :, ins['host'], ins['k']]               # [nins, 3]
        ins_units = (cf * ins['e']).sum(-1)
        np.add.at(units, (ins['row'], ins['j']), ins_units)
    # ours (expected engine only; the sampled path uses our_occasions)
    if include_us:
        ia, r_us = ex['our_rates']
        if len(ia) and listed_k[:, 0].any():
            ou = market.ours
            segc = np.bincount(ou.seg[ia].astype(np.int64), weights=r_us, minlength=NSEG)   # occasions by seg
            tr_us = np.stack([our_theta_ref(cw, market, k) for k in range(NSUB)], axis=1)    # [3, 9]
            with np.errstate(divide='ignore', invalid='ignore'):
                acc0 = np.nan_to_num(np.minimum(1.0, theta[:, :, 0, :] / (SPEC['occ_mult'] * tr_us[None])))
            pur0 = segc[None, :, None] * wk[:, 0][:, None, :] * acc0                          # [B, 3, 9]
            with np.errstate(divide='ignore', invalid='ignore'):
                c0 = np.where(I_all[:, :, 0, :] > 0, pur0 / np.where(I_all[:, :, 0, :] > 0, I_all[:, :, 0, :], 1.0),
                              0.0)
            if len(idx):
                m0 = (cell // NSUB) == 0
                cf0 = c0[:, :, (cell % NSUB)[m0]]
                units[:, idx[m0]] += (cf0 * ex['e_pool'][:, :, m0] * ex['in_all'][:, None, m0]).sum(1)
    accbar = (np.moveaxis(seg_w, -1, 0)[None, :, :, None] * wk[:, None] * acc).sum((1, 3))  # [B, S]
    purchases_by_cell = occ_cell * accbar[0][:, None, None]
    searches = np.zeros(nterm)
    searches[NSUB:NSUB + S] = pib * occ_s
    searches[:NSUB] = (1 - pib) * (occ_s[:, None] * wk[0]).sum(0)
    P = ex['P']
    shop = _shop_of(cw)
    # speed (exact): one bincount over the flattened (row, shop) bins instead of a Python loop over rows; bincount
    # accumulates every bin in increasing item order in both forms, so the sums are bitwise identical
    bins = (np.arange(B)[:, None] * S + shop[None, :]).ravel()
    Pb = P if P.shape[0] == B else np.broadcast_to(P[:1], (B, P.shape[1]))
    rev = np.bincount(bins, weights=(units * Pb).ravel(), minlength=B * S).reshape(B, S)
    orders = np.bincount(bins, weights=units.ravel(), minlength=B * S).reshape(B, S)
    return dict(units=units, revenue_shop=rev, orders_shop=orders, occasions_shop=occ_s,
                purchases_by_cell=purchases_by_cell, searches=searches, acceptance=accbar, ins_units=ins_units,
                pur=pur)


def grid_repeat(world, cw, market, tables, t, season=None):
    """s7 rival customers' repeat purchases from the customer grids (single owner, rev 2 critique 5): occasions = mass x
    2 lam / 7 S H, subcategory among the shop's listed k (w_dem renormalised), acceptance min(1, theta_t[seg, s, k] /
    (2 theta_ref_shop[s, k, seg])), item by within-shop shares over window_all.  Returns dict(units [n], revenue_shop [S],
    orders_shop [S], occasions_shop [S], purchases_by_cell [S, nL, nP] (for rivals.post_sales dropout), searches [nterm]
    (occasion searches on head / brand terms))."""
    r = _grid_core(world, cw, market, tables.st, tables, t, season, include_us=False)
    sq = tables.st.extra['B'] == 1
    if sq:
        for k in ('units', 'revenue_shop', 'orders_shop', 'acceptance'):
            r[k] = r[k][0]
    return r


# ================================================================================================= sampled path (ours)
@dataclass
class Order:
    """one order of our shop (T6): uid (the PUBLIC order id common.public_order_id(day, key_uid), unique across days;
    DA-2), c, j, cust (index in OurCustomers, -1 = new customer to create), sid (shopper id or cid), seg, region, amount
    (P paid), shipfee, day, kind ('new' / 'repeat' / 'wait'), via ('org'/'paid'/'aw'/'repeat'/'wait'), saw_ad (bool,
    reports), key_uid (common.order_uid, D60: unique within the day; keys the shopper-level draws of serve_ours), ad_term
    (F5: term index credited by the awareness-route view-through draw, -1 none)."""
    uid: int
    c: str
    j: int
    cust: int
    sid: int
    seg: int
    region: int
    amount: float
    shipfee: float
    day: int
    kind: str
    via: str
    saw_ad: bool
    key_uid: int = 0
    ad_term: int = -1                 # finalize_eplus F5 (R15): head term credited by the awareness view-through draw


@dataclass
class OursDay:
    """T6 outcome of our shop in one category: orders [Order]; considered_us [9, 4] (candidates who considered us);
    cand_out [9, 4, ...] (what candidates who considered us did: per shop expected / sampled purchases for rival_expected);
    to_rivals [n] (units moved to rival items by re-choice); encounters dict(own, rival, none, wait); new_waiters (list);
    clicks / spend / impressions_sampled by term [nterm] (charges of sampled searches; impressions only for attribution,
    D63); occasion_searches [nterm]; to_rivals_new [S, 3] (DA-11: expected first purchases at each rival by segment of
    the NEW shoppers among the re-choice buyers -- the rival's grid inflow; None = none)."""
    orders: list
    considered_us: np.ndarray
    cand_out: Any
    to_rivals: np.ndarray
    encounters: dict
    new_waiters: list
    clicks: np.ndarray
    spend: np.ndarray
    impressions_sampled: np.ndarray
    occasion_searches: np.ndarray
    to_rivals_new: Optional[np.ndarray] = None


R19_KEYS = ('rate_int', 'days', 'acc_sum', 'acc_n')


def _r19_grow(acc, n):
    """R19 accumulators (finalize_eplus F4; market.extra['r19_acc'], Sim markets only), one entry per customer row of
    market.ours: zero-pad every array to length >= n (n = an int, or the OurCustomers object: its allocated capacity,
    so the arrays stay aligned with ou.born_day etc.)."""
    if not isinstance(n, (int, np.integer)):
        n = len(n.born_day)
    for k in R19_KEYS:
        a = acc.get(k)
        if a is None:
            a = np.zeros(0)
        if len(a) < int(n):
            a = np.concatenate([np.asarray(a, float), np.zeros(int(n) - len(a))])
        acc[k] = a


def our_occasions(world, cw, market, paths, run_seed, t):
    """s7 occasions of our alive customers today: rate 2 lam / 7 S_day H_norm (1 - 0.22 f) mult, lapse and BG/NBD state;
    subcategory among listed k (w_dem renormalised; none listed -> lost).  Purpose.OCCASION keyed by cid.
    Returns dict(cust idx, cid, occ_no, k, uid)."""
    ou = market.ours
    empty = dict(cust=np.zeros(0, np.int64), cid=np.zeros(0, np.uint64), occ_no=np.zeros(0, np.int64),
                 k=np.zeros(0, np.int64), uid=np.zeros(0, np.uint64), lost=0)
    n = ou.n
    _oos_bucket(market, t)                                  # DA-7: the 13-month window moves every day
    if n == 0:
        return empty
    lap = ou.alive[:n] & (ou.lapse_day[:n] <= int(t))
    if lap.any():
        ou.alive[:n][lap] = False
    ia, rate = _our_rates(cw, market, t)
    acc19 = market.extra.get('r19_acc')
    if acc19 is not None and len(ia):          # R19 (finalize_eplus F4): bookkeeping only, no draw and no state change
        _r19_grow(acc19, ou)
        b = ou.born_day[ia]
        w19 = (int(t) > b) & (int(t) - b <= 364)
        if w19.any():
            np.add.at(acc19['rate_int'], ia[w19], rate[w19])
            np.add.at(acc19['days'], ia[w19], 1.0)
    if not len(ia):
        return empty
    ws = _wseed(world)
    key = C.stream_key(ws, run_seed, t, C.Purpose.OCCASION, C.SLOT['BOUND'])
    u = C.uniforms(key, ou.cid[ia])
    nv = C._poisson_inv(np.minimum(rate, 50.0), u, MODULE_INVENTED['occ_cap'][0])
    sel = np.flatnonzero(nv)
    if not len(sel):
        return empty
    cnt = nv[sel]
    cust = np.repeat(ia[sel], cnt)
    first = np.cumsum(cnt) - cnt
    occ_no = np.arange(len(cust)) - np.repeat(first, cnt)
    cid = ou.cid[cust]
    uid = C.order_uid('repeat', cid, occ_no)
    # subcategory among the listed ones (stock-blind windows of our shop)
    lst = np.zeros(NSUB, bool)
    for (s, k), w in market.display.items():
        if s == 0 and len(w):
            lst[k] = True
    hid = market.extra.get('demand_hidden')
    if hid is not None and lst.any():
        it = cw.items
        lst = np.array([bool(np.any((it.owner < 0) & market.items.listed & ~hid & (it.sub == k))) for k in range(NSUB)])
    wk = _occ_k_weights(cw, lst)
    if wk.sum() <= 0:
        return dict(empty, lost=int(len(cust)))
    uk = C.uniforms(C.stream_key(ws, run_seed, t, C.Purpose.OCCASION, C.SLOT['SHOP']), uid)
    k = np.minimum(np.searchsorted(np.cumsum(wk), uk * wk.sum(), side='right'), NSUB - 1)
    return dict(cust=cust.astype(np.int64), cid=cid, occ_no=occ_no.astype(np.int64), k=k.astype(np.int64), uid=uid,
                lost=0)


def our_theta_ref(cw, market, k):
    """s7 / D64: [3] per segment, units_ref-weighted mean theta_ref_j[seg] of our listed templates in k (recomputed when
    the listed set changes)."""
    it, dy = cw.items, market.items
    mine = (it.owner < 0) & dy.listed & (it.sub == int(k))
    sig = (int(k), mine.tobytes())
    cache = market.extra.setdefault('demand_tref', {})
    hit = cache.get(int(k))
    if hit is not None and hit[0] == sig:
        return hit[1]
    if not mine.any():
        val = np.full(NSEG, np.nan)
    else:
        w = np.nan_to_num(it.units_ref[mine])
        th = it.theta_ref[mine]
        val = (w @ th) / w.sum() if w.sum() > 0 else np.nanmean(th, axis=0)
    cache[int(k)] = (sig, val)
    return val


def rechoice(ev_own, mask, j, D_rival, l1, l2, u1, u2, mask_in=None, K_vis=None, return_probs=False):
    """s4 conditional destination of shoppers whose chosen item j is out: Pr(m | j out) - Pr(m | j in) over
    Pr(j | j in) for our other items, a rival shop, none.  Vectorised (v0.4 _rechoice); returns item index, -2 (rival) or
    -1 (none).
    WP4 optional: ev_own [N, m] e-values of our display list of k in display order; mask [m] or [N, m] availability in
    the "j out" world; mask_in (default mask | j) in the "j in" world; K_vis truncates both to the first K_vis available
    columns (window refill, s4 "陈列顺序里的下一个补进前 K_vis 个"); return_probs -> (res, w_own [N, m], w_riv [N], tot [N])."""
    ev = np.asarray(ev_own, float)
    N, m = ev.shape
    j = np.asarray(j, np.int64)
    mo = np.broadcast_to(np.asarray(mask, bool), (N, m)).copy()
    mo[np.arange(N), j] = False
    if mask_in is None:
        mi = mo.copy()
        mi[np.arange(N), j] = True
    else:
        mi = np.broadcast_to(np.asarray(mask_in, bool), (N, m)).copy()
        mi[np.arange(N), j] = True
    if K_vis is not None:
        mo = mo & (np.cumsum(mo, axis=1) <= K_vis)
        mi = mi & (np.cumsum(mi, axis=1) <= K_vis)
    # D112: with a window refill (items in the 'j out' window that the 'j in' window does not show) the s4 net formula
    # also counts shoppers the refill item takes from everyone; the would-be buyers of j are followed exactly through
    # W = C + refill: removal flows Pr(m | C') - Pr(m | W) plus the refill item's share of Pr(j | C) - Pr(j | W).
    # Without a refill W = C and this is the s4 formula.
    mw = mi | mo
    refill = mo & ~mi
    Dr = np.asarray(D_rival, float)
    Io, Ii, Iw = (ev * mo).sum(1), (ev * mi).sum(1), (ev * mw).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Ao, Ai, Aw = Io ** (l2 / l1), Ii ** (l2 / l1), Iw ** (l2 / l1)
        Do, Di, Dw = Ao + Dr, Ai + Dr, Aw + Dr
        Po = np.where(Do > 0, Do ** l1 / (1 + Do ** l1), 0.0)
        Pi = np.where(Di > 0, Di ** l1 / (1 + Di ** l1), 0.0)
        Pw = np.where(Dw > 0, Dw ** l1 / (1 + Dw ** l1), 0.0)
        fo = np.where((Do > 0) & (Io > 0), Po * Ao / np.where(Do > 0, Do, 1) / np.where(Io > 0, Io, 1), 0.0)
        fi = np.where((Di > 0) & (Ii > 0), Pi * Ai / np.where(Di > 0, Di, 1) / np.where(Ii > 0, Ii, 1), 0.0)
        fw = np.where((Dw > 0) & (Iw > 0), Pw * Aw / np.where(Dw > 0, Dw, 1) / np.where(Iw > 0, Iw, 1), 0.0)
        w_m = ev * (mo * fo[:, None] - mw * fw[:, None])
        tot = ev[np.arange(N), j] * fi
        stay = np.maximum(tot - ev[np.arange(N), j] * fw, 0.0)                       # Pr(j | C) - Pr(j | W)
        rw = ev * refill * fw[:, None]
        rs = rw.sum(1)
        w_m = w_m + np.where(rs[:, None] > 0, rw / np.where(rs > 0, rs, 1)[:, None], 0.0) * stay[:, None]
        w_m[np.arange(N), j] = 0.0
        w_m = np.maximum(np.nan_to_num(w_m), 0.0)
        w_r = np.maximum(np.nan_to_num(Dr * (np.where(Do > 0, Po / np.where(Do > 0, Do, 1), 0.0)
                                             - np.where(Dw > 0, Pw / np.where(Dw > 0, Dw, 1), 0.0))), 0.0)
    wo = w_m.sum(1)
    uu = np.asarray(u1, float) * tot
    res = np.where(uu < wo, 0, np.where(uu < wo + w_r, -2, -1)).astype(np.int64)
    own = np.flatnonzero(res == 0)
    if len(own):
        cum = np.cumsum(w_m[own], axis=1)
        pick = (cum < (np.asarray(u2, float)[own] * cum[:, -1])[:, None]).sum(1)
        res[own] = np.minimum(pick, m - 1)
    if return_probs:
        return res, w_m, w_r, tot
    return res


def add_customers(world, cw, market, run_seed, t, orders):
    """s7 / D21: create OurCustomers records for the new-customer orders (cust == -1) of the day (lam ~ Gamma(r, a_rate)
    per week, p ~ Beta(a, b), lapse ~ Exp(lapse_daily), Purpose.CUSTOMER_TRAITS keyed by cid = shopper id) and apply the
    BG/NBD dropout (w.p. p after each repeat purchase).  Sets Order.cust in place; returns the new indices.
    (WP4 helper: call once per day after serve_ours, or pass create_customers=True to serve_ours.)"""
    ou, par = market.ours, cw.params
    ws = _wseed(world)
    new = [o for o in orders if o.cust < 0]
    idx_new = np.zeros(0, np.int64)
    if new:
        seen, reps = set(), []
        for o in new:
            if int(o.sid) not in seen:
                seen.add(int(o.sid))
                reps.append(o)
        cid = np.array([o.sid for o in reps], dtype=np.uint64)
        m = len(cid)
        _grow(market, m)
        base = ou.n
        idx_new = np.arange(base, base + m)
        u = [C.uniforms(C.stream_key(ws, run_seed, 0, C.Purpose.CUSTOMER_TRAITS, int(cw.ci), r), cid) for r in range(4)]
        r_, a_, b_ = float(par.bg_r), float(par.bg_a), float(par.bg_b)
        lam = C._gamma_q(u[0], _gt(r_)) / float(par.a_rate)
        ga, gb = C._gamma_q(u[1], _gt(a_)), C._gamma_q(u[2], _gt(b_))
        p = ga / (ga + gb)
        ld = float(par.lapse_daily) if np.isfinite(par.lapse_daily) else math.log(2) / (365 * 2.0)
        lapse = int(t) + np.floor(-np.log(1 - u[3] + 1e-15) / max(ld, 1e-300)).astype(np.int64) + 1
        ou.cid[idx_new] = cid
        ou.lam[idx_new] = lam
        ou.p[idx_new] = p
        ou.seg[idx_new] = [o.seg for o in reps]
        ou.reg[idx_new] = [o.region for o in reps]
        ou.alive[idx_new] = True
        ou.lapse_day[idx_new] = np.minimum(lapse, 10 ** 7)
        ou.mult[idx_new] = 1.0
        ou.born_day[idx_new] = int(t)
        ou.n_orders[idx_new] = 0
        ou.no_repeat[idx_new] = False
        ou.want_ring[:, idx_new] = 0
        ou.oos_ring[:, idx_new] = 0
        ou.n = base + m
        pos = {int(c): int(i) for c, i in zip(cid.tolist(), idx_new.tolist())}
        for o in new:
            o.cust = pos[int(o.sid)]
    # order counts and BG/NBD dropout after repeat purchases
    if orders:
        cu = np.array([o.cust for o in orders], np.int64)
        np.add.at(ou.n_orders, cu[cu >= 0], 1)
        # DA-8 (audit): s7 "每次复购之后以概率 p_i 永久流失" applies to every purchase of an EXISTING customer -- repeat
        # occasions and their waitlist returns (kind 'wait' with a customer index; v0.4 did the same); customers
        # created today (new-shopper orders, incl. a new shopper's waitlist return) make their first purchase
        newo = set(id(o) for o in new)
        rep = [o for o in orders if o.kind in ('repeat', 'wait') and o.cust >= 0 and id(o) not in newo]
        if rep:
            ru = np.array([o.uid for o in rep], dtype=np.uint64)
            rc = np.array([o.cust for o in rep], np.int64)
            ud = C.uniforms(C.stream_key(ws, run_seed, t, C.Purpose.CUSTOMER_TRAITS, int(cw.ci), 9), ru)
            dead = ud < ou.p[rc]
            ou.alive[rc[dead]] = False
    return idx_new


_GTAB = {}


def _gt(shape):
    """memoised (read-only) inverse-CDF table of Gamma(shape, 1); a pure function of shape."""
    t = _GTAB.get(shape)
    if t is None:
        t = C._gamma_qtable(shape)
        for a in t:
            a.setflags(write=False)
        _GTAB[shape] = t
    return t


def _grow(market, m):
    ou = market.ours
    cap = len(ou.cid)
    need = ou.n + m
    if need <= cap:
        return
    new = max(need, int(cap * MODULE_INVENTED['customer_capacity_growth'][0]), 64)
    for name in ('cid', 'lam', 'p', 'seg', 'reg', 'alive', 'lapse_day', 'mult', 'born_day', 'n_orders', 'no_repeat'):
        a = getattr(ou, name)
        b = np.zeros(new, a.dtype)
        if name == 'lapse_day':
            b[:] = 10 ** 7
        if name == 'mult':
            b[:] = 1.0
        b[:cap] = a
        setattr(ou, name, b)
    for name in ('want_ring', 'oos_ring'):
        a = getattr(ou, name)
        b = np.zeros((a.shape[0], new), a.dtype)
        b[:, :cap] = a
        setattr(ou, name, b)


def _hash(ws, rs, t, purpose, slot, ids, *extra):
    return C.hashes(C.stream_key(ws, rs, t, purpose, slot, *extra), ids)


def _uni(ws, rs, t, purpose, slot, ids, *extra):
    return C.uniforms(C.stream_key(ws, rs, t, purpose, slot, *extra), ids)


def _run_auctions(ws, rs, t, purpose, ids, term, need, dayads, market, u_click_us=None):
    """sample the auction of every search in `need` on its term (D59 slots); one batched Auction.sample call for the
    head terms and one for the brand terms (padded bidder tables).  Returns clicked [N, S] bool and our shown / clicked
    / cpc [N]."""
    S = market.shops.S
    N = len(ids)
    clicked = np.zeros((N, S), bool)
    shown_us = np.zeros(N, bool)
    click_us = np.zeros(N, bool)
    cpc_us = np.zeros(N)
    if not need.any():
        return clicked, shown_us, click_us, cpc_us
    for head in (True, False):
        sel = np.flatnonzero(need & ((term < NSUB) if head else (term >= NSUB)))
        if not len(sel):
            continue
        tt = term[sel]
        sc, ql, pa = ADS._padded_rows(dayads, tt)
        shp = ADS._padded_shops(dayads, tt)
        B = sc.shape[1]
        ids_n = ids[sel]
        ng = (S + 3) // 4                                  # DA-4: draws by shop index (shops < S)
        hp = [_hash(ws, rs, t, purpose, C.SLOT['PART'], ids_n, *(() if g == 0 else (g,))) for g in range(ng)]
        hn = _hash(ws, rs, t, purpose, C.SLOT['NOUT'], ids_n)
        auc = dayads.extra['auctions'][int(tt[0])]
        ho = [_hash(ws, rs, t, purpose, C.SLOT['OUT_BASE'] + r, ids_n) for r in range(auc.slots)]
        hc = _hash(ws, rs, t, purpose, C.SLOT['CLICK'], ids_n)
        hq = [_hash(ws, rs, t, purpose, C.SLOT['QNOISE'], ids_n, *(() if g == 0 else (g,))) for g in range(ng)]
        isus = shp == 0
        ob = np.where(isus.any(1), isus.argmax(1), -1)
        ov = u_click_us[sel] if u_click_us is not None else None
        slot, click, cpc, _ = auc.sample(hp, hn, ho, hc, sc, ql, pa, 1.0, u_click_override=ov, override_bidder=ob,
                                         groups=tt, h_qn=hq, shops=shp)
        valid = shp >= 0
        r_, c_ = np.nonzero(click & valid)
        clicked[sel[r_], shp[r_, c_]] = True
        has = ob >= 0
        if has.any():
            rr = np.flatnonzero(has)
            cb = ob[rr]
            sl = slot[rr, cb]
            ck = click[rr, cb]
            cp = cpc[rr, cb]
            shown_us[sel[rr]] = sl > 0
            click_us[sel[rr]] = ck
            lr = dayads.extra['learning'][tt[rr]] & ck
            if lr.any():
                # D12: E[cpc | slot] + 1.5 (cpc - E[cpc | slot]) during a learning period
                for i in np.unique(tt[rr][lr]).tolist():
                    mm = lr & (tt[rr] == i)
                    stt = dayads.stats[int(i)]
                    b0 = list(dayads.bidders[int(i)]).index(0)
                    es = np.asarray(stt['ecpc'])[b0][np.clip(sl[mm] - 1, 0, auc.slots - 1)]
                    cp[mm] = ADS.learning_cpc(cp[mm], es, True, bid=float(market.ads.bid[int(i), 0]))
            cpc_us[sel[rr]] = np.where(ck, cp, 0.0)
    return clicked, shown_us, click_us, cpc_us


def serve_ours(world, cw, market, tables, dayads, paths, run_seed, t, N, occ, waiters, stock, attribution,
               create_customers=False):
    """T5-T6 for our shop (rev 2, D61): new candidates (N['N_cand']), our customers' occasions and waitlist returns form
    ONE queue sorted by Purpose.QUEUE uniforms of their uids.  Choices are drawn vectorised assuming stock; then one
    sequential pass over our buyers in queue order decrements `stock` (int [n], in place); a buyer whose item ran out
    re-chooses by `rechoice` (s4); 'none' -> waitlist w.p. pi_wait.  Occasions: term -> auction and charges (choice
    unchanged) -> accept w.p. min(1, theta_t / (2 theta_ref_us[k, seg])) -> item over window_all -> out of stock:
    re-choice against a rival set drawn like a new shopper's.  Waitlist returns (D75): buy j w.p. min(1, exp(-alpha a_seg
    (P_now - P_then) / pbar / l2)).  Returns OursDay.  (WP4 conventions for waiters / customers: module docstring.)"""
    st = tables.st
    ex = st.extra
    it, dy, sd, par = cw.items, market.items, market.shops, cw.params
    n, S = it.n, sd.S
    nterm = len(market.ads.terms)
    ws, rs, ci = _wseed(world), run_seed, int(cw.ci)
    l1, l2 = st.l1, st.l2
    w_seg, a_seg = ex['w_seg'], ex['a_seg']
    cum_w = np.cumsum(w_seg)
    pib = SPEC['pi_brand']
    A3 = tables.extra['Ab'][0]                                                            # [3, S, 9]
    I3 = tables.extra['Ib'][0]
    Iall3 = tables.extra['Ib_all'][0]
    fr = ex['fr']
    frp = fr ** (l2 / l1)                                                                 # [S, 4]
    elig = ex['elig'][0]                                                                  # [S, 9]
    a_org, a_aw = ex['a_org'][0], ex['a_aw'][0]
    P, shipfee = dy.P, dy.shipfee
    e_full = np.zeros((NSEG, n))
    pool = ex['pool']
    e_full[:, pool['idx']] = ex['e_pool'][0]
    clicks = np.zeros(nterm)
    spend = np.zeros(nterm)
    impr = np.zeros(nterm)
    occ_searches = np.zeros(nterm)
    considered = np.zeros((NSUB, NREG))
    cand_out = dict(considered=considered, bought_us=np.zeros((NSUB, NREG)), bought_rival=np.zeros((NSUB, NREG)),
                    none=np.zeros((NSUB, NREG)), n_cand=np.zeros((NSUB, NREG)), considered_base=np.zeros((NSUB, NREG)),
                    bound_clipped=False)
    to_rivals = np.zeros(n)
    to_rivals_new = np.zeros((S, NSEG))
    enc = dict(own=0, rival=0, none=0, wait=0, waiter_out=0)
    new_waiters = []
    open_us = bool(sd.store_open[0]) and ex['include_us']
    our_win = {k: pool['window'].get((0, k), np.zeros(0, np.int64)) for k in range(NSUB)}
    our_all = {k: pool['window_all'].get((0, k), np.zeros(0, np.int64)) for k in range(NSUB)}
    # our display list per k (displayed, choosable, stock-blind, display order) for the re-choice refill
    our_list = {}
    for k in range(NSUB):
        sel = (pool['cell'] == k)                                                          # shop 0 -> cell = k
        our_list[k] = pool['idx'][sel]
    buyers = []                       # per-kind dict of arrays
    # ------------------------------------------------------------------ A. new candidates (D58)
    Ncand = np.asarray(N.get('N_cand', np.zeros((NSUB, NREG))), np.int64)
    elig_us = elig[0] if open_us else np.zeros(NSUB, bool)
    kg = [(k, g) for k in range(NSUB) for g in range(NREG) if elig_us[k] and Ncand[k, g] > 0]
    if kg:
        ids = np.concatenate([C.shopper_ids(t, ci, k, g, Ncand[k, g], 0) for k, g in kg])
        kk = np.concatenate([np.full(Ncand[k, g], k, np.int64) for k, g in kg])
        gg = np.concatenate([np.full(Ncand[k, g], g, np.int64) for k, g in kg])
        cand_out['n_cand'][[k for k, g in kg], [g for k, g in kg]] = [Ncand[k, g] for k, g in kg]
        Nc = len(ids)
        (q1, q2, q3), (Ab, Bb, Cb) = _thin(par)
        p_hi = q1 + q2 + q3
        ub = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['BOUND'], ids)
        vv = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['BOUND_U'], ids)
        uof = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['ORG_US'], ids)
        uaf = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['AW_US'], ids)
        x = ub * p_hi
        bcomp = np.where(x < q1, 0, np.where(x < q1 + q2, 1, 2))
        u_o = np.where(bcomp == 0, vv * Ab, Ab + uof * (1 - Ab))
        u_a = np.where(bcomp == 1, vv * Bb, np.where(bcomp == 0, uaf, Bb + uaf * (1 - Bb)))
        u_c = np.where(bcomp == 2, vv * Cb, np.nan)
        ao, aa = float(a_org[0]), float(a_aw[0])
        if ao > Ab + 1e-12 or aa > Bb + 1e-12:
            cand_out['bound_clipped'] = True
            ao, aa = min(ao, Ab), min(aa, Bb)
        org = np.zeros((Nc, S), bool)
        aw = np.zeros((Nc, S), bool)
        org[:, 0] = u_o < ao
        aw[:, 0] = u_a < aa
        riv_cols = [s for s in range(1, S) if elig[s].any()]
        for s in riv_cols:
            h = _hash(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['SHOP_BASE'] + s, ids)
            el = elig[s, kk]
            org[:, s] = el & (C._u32hi(h) < a_org[s])
            aw[:, s] = el & (C._u32lo(h) < a_aw[s])
        nW = aw.sum(1)
        hT = _hash(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['TERM'], ids)
        brand = (nW > 0) & (C._u32hi(hT) < pib)
        which = np.minimum(np.floor(C._u32lo(hT) * nW).astype(np.int64), np.maximum(nW - 1, 0))
        cw_ = np.cumsum(aw, axis=1)
        bshop = (cw_ <= which[:, None]).sum(1)
        term = np.where(brand, NSUB + bshop, kk)
        # who needs the auction: we bid on the term, or the shopper considers us anyway (rival clicks matter)
        we_bid = np.zeros(nterm, bool)
        for i, sh in dayads.bidders.items():
            if sh is not None and len(sh) and 0 in list(sh):
                we_bid[i] = True
        any_bid = np.array([dayads.bidders.get(i) is not None and len(dayads.bidders.get(i)) > 0 for i in range(nterm)])
        base_us = org[:, 0] | aw[:, 0]
        # exact pre-filter: a shopper who does not consider us organically / by awareness matters only if he can click
        # our ad, i.e. u_click(slot m) < ctr1 d^(m-1) q_us for some slot (or he is in the click component of the bound)
        qmax = np.full(nterm, float(dayads.extra.get('our_quality', 1.0)))
        qmax[NSUB] *= SPEC['brand_quality_own']
        qmax[NSUB + 1:] *= SPEC['brand_quality_other']
        hcl = _hash(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['CLICK'], ids)
        ctr1, dec = INVENTED['ctr1'], INVENTED['ctr_decay']
        can = bcomp == 2
        for mm in range(int(SPEC['slots'])):
            can |= C._u16(hcl, mm) < np.minimum(1.0, ctr1 * dec ** mm * qmax[term])
        need = any_bid[term] & ((we_bid[term] & can) | base_us)
        clicked, shown_us, click_us, cpc_us = _run_auctions(ws, rs, t, C.Purpose.SHOPPER, ids, term, need, dayads,
                                                            market, u_click_us=u_c)
        np.add.at(clicks, term[click_us], 1.0)
        np.add.at(spend, term[click_us], cpc_us[click_us])
        np.add.at(impr, term[shown_us], 1.0)
        if attribution is not None and shown_us.any():
            for i in np.unique(term[shown_us]).tolist():
                m_ = shown_us & (term == i)
                attribution.saw(ids[m_], i, t)
        cons = base_us | click_us
        np.add.at(considered, (kk[cons], gg[cons]), 1.0)
        np.add.at(cand_out['considered_base'], (kk[base_us], gg[base_us]), 1.0)
        ic = np.flatnonzero(cons)
        if len(ic):
            inC = (org[ic] | aw[ic] | clicked[ic]) & elig[:, kk[ic]].T
            inC[:, 0] = True
            idc = ids[ic]
            seg = np.minimum(np.searchsorted(cum_w, _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['SEG'], idc),
                                             side='right'), NSEG - 1)
            kc, gc = kk[ic], gg[ic]
            Ac = A3[seg, :, kc] * frp[:, gc].T * inC                                     # [nc, S]
            D = Ac.sum(1)
            with np.errstate(divide='ignore', invalid='ignore'):
                Pb = np.where(D > 0, D ** l1 / (1 + D ** l1), 0.0)
            buy = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['BUY'], idc) < Pb
            pick_us = buy & (_uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['SHOP'], idc) * D < Ac[:, 0])
            np.add.at(cand_out['bought_us'], (kc[pick_us], gc[pick_us]), 1.0)
            np.add.at(cand_out['bought_rival'], (kc[buy & ~pick_us], gc[buy & ~pick_us]), 1.0)
            np.add.at(cand_out['none'], (kc[~buy], gc[~buy]), 1.0)
            b_ = np.flatnonzero(pick_us)
            if len(b_):
                ui = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['ITEM'], idc[b_])
                jj = np.zeros(len(b_), np.int64)
                for k in np.unique(kc[b_]).tolist():
                    mk = kc[b_] == k
                    wv = our_win[k]
                    e = e_full[seg[b_][mk]][:, wv]
                    cum = np.cumsum(e, axis=1)
                    pos = (cum < (ui[mk] * cum[:, -1])[:, None]).sum(1)
                    jj[mk] = wv[np.minimum(pos, len(wv) - 1)]
                via = np.where(org[ic[b_], 0], 'org', np.where(aw[ic[b_], 0], 'aw', 'paid'))
                saw = shown_us[ic[b_]]
                vt_term = np.full(len(b_), -1, np.int64)
                vt = market.extra.get('vt7')
                if vt is not None and float(vt.get('s7', 0.0)) > 0:
                    # F5 (R15): an awareness-route buyer not shown our ad today is reported under the head term of his
                    # subcategory w.p. s7 (share of our awareness stock built by the last 7 days); no other effect
                    cand = (via == 'aw') & ~saw
                    if cand.any():
                        u_vt = _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['VT_CREDIT'], idc[b_][cand])
                        cr_ = np.flatnonzero(cand)[u_vt < float(vt['s7'])]
                        saw = saw.copy()
                        saw[cr_] = True
                        vt_term[cr_] = kc[b_][cr_]
                buyers.append(dict(kind=np.zeros(len(b_), np.int64), uid=C.order_uid('new', idc[b_]), sid=idc[b_],
                                   j=jj, seg=seg[b_], reg=gc[b_], k=kc[b_], cust=np.full(len(b_), -1, np.int64),
                                   Dr=D[b_] - Ac[b_, 0], via=via, saw=saw,
                                   rivA=Ac[b_].copy(), wait_ix=np.full(len(b_), -1, np.int64), vt_term=vt_term))
    # unsampled new-shopper searches (subcategories where we are not eligible): expected charges (D94)
    Nk = np.asarray(N['N'], float).sum(1)
    noel = ~elig_us
    if noel.any():
        sx = np.zeros(nterm)
        sx[:NSUB] = Nk * st.p_head * noel
        sx[NSUB:NSUB + S] = (st.p_brand * (Nk * noel)[None, :]).sum(1)
        ADS.expected_charges(dayads, sx, 0)
    # ------------------------------------------------------------------ B. occasions (s7)
    ou = market.ours
    if occ is not None and len(occ['uid']) and open_us:
        uid, cust, ko = occ['uid'], occ['cust'], occ['k']
        cid = occ['cid']
        No = len(uid)
        seg_o = ou.seg[cust].astype(np.int64)
        reg_o = ou.reg[cust].astype(np.int64)
        hT = _hash(ws, rs, t, C.Purpose.OCCASION, C.SLOT['TERM'], uid)
        brand = C._u32hi(hT) < pib
        term = np.where(brand, NSUB + 0, ko)
        np.add.at(occ_searches, term, 1.0)
        we_bid = np.array([dayads.bidders.get(i) is not None and 0 in list(dayads.bidders.get(i)) for i in range(nterm)])
        need = we_bid[term]
        _, shown, ck, cpc = _run_auctions(ws, rs, t, C.Purpose.OCCASION, uid, term, need, dayads, market)
        np.add.at(clicks, term[ck], 1.0)
        np.add.at(spend, term[ck], cpc[ck])
        np.add.at(impr, term[shown], 1.0)
        if attribution is not None and shown.any():
            for i in np.unique(term[shown]).tolist():
                m_ = shown & (term == i)
                attribution.saw(cid[m_], i, t)
        tr = np.stack([our_theta_ref(cw, market, k) for k in range(NSUB)], axis=0)          # [9, 3]
        Ig = Iall3[seg_o, 0, ko] * fr[0, reg_o]
        with np.errstate(divide='ignore', invalid='ignore'):
            th = Ig ** l2 / (1 + Ig ** l2)
            acc = np.nan_to_num(np.minimum(1.0, th / (SPEC['occ_mult'] * tr[ko, seg_o])))
        acc19 = market.extra.get('r19_acc')
        if acc19 is not None:                  # R19 (finalize_eplus F4): realised acceptance of the occasion
            _r19_grow(acc19, ou)
            b19 = ou.born_day[cust]
            w19 = (int(t) > b19) & (int(t) - b19 <= 364)
            if w19.any():
                np.add.at(acc19['acc_sum'], cust[w19], acc[w19])
                np.add.at(acc19['acc_n'], cust[w19], 1.0)
        ok = _uni(ws, rs, t, C.Purpose.OCCASION, C.SLOT['BUY'], uid) < acc
        b_ = np.flatnonzero(ok)
        if len(b_):
            ui = _uni(ws, rs, t, C.Purpose.OCCASION, C.SLOT['ITEM'], uid[b_])
            jj = np.zeros(len(b_), np.int64)
            okw = np.ones(len(b_), bool)
            for k in np.unique(ko[b_]).tolist():
                mk = ko[b_] == k
                wv = our_all[k]
                if not len(wv):
                    okw[mk] = False
                    continue
                e = e_full[seg_o[b_][mk]][:, wv]
                cum = np.cumsum(e, axis=1)
                pos = (cum < (ui[mk] * cum[:, -1])[:, None]).sum(1)
                jj[mk] = wv[np.minimum(pos, len(wv) - 1)]
            b_, jj = b_[okw], jj[okw]
            # rival set for a stockout re-choice, drawn like a new shopper's (independent marginals)
            qx = tables.extra['qb'][0]                                                    # [S, 9]
            rivA = np.zeros((len(b_), S))
            for s in range(1, S):
                if not elig[s].any():
                    continue
                us_ = C._u32hi(_hash(ws, rs, t, C.Purpose.OCCASION, C.SLOT['SHOP_BASE'] + s, uid[b_]))
                inr = us_ < qx[s, ko[b_]]
                rivA[:, s] = inr * A3[seg_o[b_], s, ko[b_]]
            buyers.append(dict(kind=np.ones(len(b_), np.int64), uid=uid[b_], sid=cid[b_], j=jj, seg=seg_o[b_],
                               reg=reg_o[b_], k=ko[b_], cust=cust[b_], Dr=rivA.sum(1),
                               via=np.full(len(b_), 'repeat'), saw=shown[b_], rivA=rivA,
                               wait_ix=np.full(len(b_), -1, np.int64), vt_term=np.full(len(b_), -1, np.int64)))
            _oos_bucket(market, t)
            np.add.at(ou.want_ring[(int(t) // OOS_BUCKET_DAYS) % OOS_NB], cust[b_], 1.0)
    # ------------------------------------------------------------------ C. waitlist returns (D75)
    drop = []
    if waiters:
        keep_open = open_us
        Wn = len(waiters)
        wj = np.array([w['j'] for w in waiters], np.int64)
        wday = np.array([w['day'] for w in waiters], np.int64)
        expired = (int(t) - wday) > INVENTED['wait_max_days']
        choosable = np.zeros(n, bool)
        for k in range(NSUB):
            choosable[our_all[k]] = True
        back = (~expired) & (int(t) > wday) & (np.asarray(stock)[wj] > 0) & choosable[wj] & keep_open
        drop = list(np.flatnonzero(expired))
        bi = np.flatnonzero(back)
        if len(bi):
            wsid = np.array([waiters[i]['sid'] for i in bi], dtype=np.uint64)
            # DA-2 (audit): several entries of one sid can return on the same day (one per restocked item); each gets
            # its own occasion number (rank by join day, then j), so their uids -- and RECHOICE / QUEUE / SHIP /
            # AFTERSALE draws -- differ
            wuid = C.order_uid('wait', wsid, _wait_occ_no(wsid, wday[bi], wj[bi]))
            Pthen = np.array([waiters[i]['P'] for i in bi])
            wseg = np.array([waiters[i]['seg'] for i in bi], np.int64)
            j_ = wj[bi]
            pr = np.minimum(1.0, np.exp(-it.alpha[j_] * a_seg[wseg] * (P[j_] - Pthen) / st.pbar[j_] / l2))
            ub_ = C.uniforms(C.stream_key(ws, rs, t, C.Purpose.RECHOICE, ci, 2), wuid)
            buyw = ub_ < pr
            drop += list(bi[~buyw])
            g_ = np.flatnonzero(buyw)
            if len(g_):
                bix = bi[g_]
                buyers.append(dict(kind=np.full(len(g_), 2, np.int64), uid=wuid[g_], sid=wsid[g_], j=j_[g_],
                                   seg=wseg[g_], reg=np.array([waiters[i]['reg'] for i in bix], np.int64),
                                   k=it.sub[j_[g_]].astype(np.int64),
                                   cust=np.array([waiters[i]['cust'] for i in bix], np.int64),
                                   Dr=np.zeros(len(g_)), via=np.full(len(g_), 'wait'), saw=np.zeros(len(g_), bool),
                                   rivA=np.zeros((len(g_), S)), wait_ix=bix, vt_term=np.full(len(g_), -1, np.int64)))
    # ------------------------------------------------------------------ D. one queue (D61) and the stock pass
    orders = []
    served_w = []
    if buyers:
        cat = {key: np.concatenate([b[key] for b in buyers]) for key in buyers[0]}
        nb = len(cat['uid'])
        uq = C.uniforms(C.stream_key(ws, rs, t, C.Purpose.QUEUE, ci), cat['uid'])
        order = np.argsort(uq, kind='stable')
        stk = np.asarray(stock)
        need_ = np.bincount(cat['j'], minlength=n)
        final = cat['j'].copy()
        outcome = np.zeros(nb, np.int64)        # 0 bought as chosen, 1 re-chose own, 2 rival, 3 none, 4 waiter out
        if (need_ > stk).any():
            final, outcome = _stock_pass(world, cw, market, st, tables, cat, order, stk, e_full, our_list, fr, ws, rs,
                                         t, ci)
        else:
            stk -= need_
        ok = final >= 0
        # re-choice flows to rivals (expected allocation over each buyer's own rival set)
        riv = np.flatnonzero(outcome == 2)
        if len(riv):
            _alloc_rivals(to_rivals, cat, riv, e_full, I3, pool, fr, newc=to_rivals_new)
        # waitlist joins (s4 pi_wait) for 'none' outcomes of new / repeat buyers
        nn = np.flatnonzero(outcome == 3)
        if len(nn):
            ids_n = cat['uid'][nn]
            isnew = cat['kind'][nn] == 0
            uw = np.where(isnew, _uni(ws, rs, t, C.Purpose.SHOPPER, C.SLOT['WAIT'], cat['sid'][nn]),
                          _uni(ws, rs, t, C.Purpose.OCCASION, C.SLOT['WAIT'], ids_n))
            jw = nn[uw < SPEC['pi_wait']]
            for p_ in jw.tolist():
                jo = int(cat['j'][p_])
                new_waiters.append(dict(j=jo, day=int(t), P=float(P[jo]), seg=int(cat['seg'][p_]),
                                        reg=int(cat['reg'][p_]), cust=int(cat['cust'][p_]), sid=int(cat['sid'][p_]),
                                        k=int(cat['k'][p_]), kind=('new', 'repeat', 'wait')[int(cat['kind'][p_])]))
            enc['wait'] += len(jw)
        enc['own'] += int((outcome == 1).sum())
        enc['rival'] += int((outcome == 2).sum())
        enc['none'] += int((outcome == 3).sum())
        enc['waiter_out'] += int((outcome == 4).sum())
        # stockout bookkeeping of our customers (s4 f)
        rep_enc = (cat['kind'] == 1) & (outcome > 0)
        if rep_enc.any():
            _oos_bucket(market, t)
            np.add.at(ou.oos_ring[(int(t) // OOS_BUCKET_DAYS) % OOS_NB], cat['cust'][rep_enc], 1.0)
        kinds = ('new', 'repeat', 'wait')
        for p_ in order.tolist():
            if not ok[p_]:
                continue
            j_ = int(final[p_])
            kd = int(cat['kind'][p_])
            ku = int(cat['uid'][p_])
            orders.append(Order(uid=int(C.public_order_id(t, ku)), c=cw.c, j=j_, cust=int(cat['cust'][p_]),
                                sid=int(cat['sid'][p_]), seg=int(cat['seg'][p_]), region=int(cat['reg'][p_]),
                                amount=float(P[j_]), shipfee=float(shipfee[j_]), day=int(t), kind=kinds[kd],
                                via=str(cat['via'][p_]), saw_ad=bool(cat['saw'][p_]), key_uid=ku,
                                ad_term=int(cat['vt_term'][p_])))
            if kd == 2:
                served_w.append(int(cat['wait_ix'][p_]))
        # waiters who returned but found no stock stay; those who bought are served
    if waiters is not None and isinstance(waiters, list):
        gone = set(int(x) for x in drop) | set(served_w)
        if gone:
            waiters[:] = [w for i, w in enumerate(waiters) if i not in gone]
    # ------------------------------------------------------------------ E. records
    dayads.spend[:, 0] += spend
    dayads.clicks[:, 0] += clicks
    dayads.sampled_impressions += impr
    if attribution is not None:
        attribution.attribute(orders, t)
    if create_customers:
        add_customers(world, cw, market, run_seed, t, orders)
    return OursDay(orders=orders, considered_us=considered, cand_out=cand_out, to_rivals=to_rivals,
                   to_rivals_new=to_rivals_new, encounters=enc,
                   new_waiters=new_waiters, clicks=clicks, spend=spend, impressions_sampled=impr,
                   occasion_searches=occ_searches)


def _wait_occ_no(sid, wday, wj):
    """DA-2: occasion number of each returning waitlist entry among the entries of the same sid returning today, ranked
    by join day, then item (0 for a sid with one returning entry; < 256 by the 8-bit field of common.order_uid)."""
    sid = np.asarray(sid, np.uint64)
    out = np.zeros(len(sid), np.int64)
    if len(sid) < 2:
        return out
    o = np.lexsort((np.asarray(wj, np.int64), np.asarray(wday, np.int64), sid))
    ss = sid[o]
    first = np.r_[True, ss[1:] != ss[:-1]]
    grp = np.cumsum(first) - 1
    start = np.flatnonzero(first)
    out[o] = np.arange(len(ss)) - start[grp]
    return np.minimum(out, 255)


def _oos_bucket(market, t):
    """clear the 30-day buckets entered since the last call (s4 13-month window).  DA-7 (audit): rev 2 cleared only
    today's bucket, and only on days with accepting repeat buyers, so a bucket that passed without any kept the counts
    of 14 buckets (420-449 days) earlier; every bucket in (last, today] is cleared now (at most OOS_NB), and
    our_occasions calls this every day."""
    b = int(t) // OOS_BUCKET_DAYS
    last = market.extra.get('demand_oos_bucket')
    if last != b:
        lo = b if last is None or last >= b else max(int(last) + 1, b - OOS_NB + 1)
        for bb in range(lo, b + 1):
            r = bb % OOS_NB
            market.ours.want_ring[r] = 0
            market.ours.oos_ring[r] = 0
        market.extra['demand_oos_bucket'] = b


def _stock_pass(world, cw, market, st, tables, cat, order, stk, e_full, our_list, fr, ws, rs, t, ci):
    """sequential stock decrement in queue order with s4 re-choice (window refill) for buyers whose item ran out."""
    l1, l2 = st.l1, st.l2
    nb = len(cat['uid'])
    final = cat['j'].copy()
    outcome = np.zeros(nb, np.int64)
    stock_l = stk.tolist()
    h = C.hashes(C.stream_key(ws, rs, t, C.Purpose.RECHOICE, ci, 0), cat['uid'])
    u1, u2 = C._u32hi(h), C._u32lo(h)
    kinds = cat['kind'].tolist()
    jl = cat['j'].tolist()
    kl = cat['k'].tolist()
    for p_ in order.tolist():
        j = jl[p_]
        if stock_l[j] > 0:
            stock_l[j] -= 1
            continue
        if kinds[p_] == 2:
            outcome[p_] = 4
            final[p_] = -3
            continue
        k = kl[p_]
        lst = our_list[k]
        col = np.flatnonzero(lst == j)
        avail = np.array([stock_l[x] > 0 for x in lst.tolist()], bool)
        seg, g = int(cat['seg'][p_]), int(cat['reg'][p_])
        ev = (e_full[seg, lst] * fr[0, g])[None, :]
        if not len(col):
            outcome[p_], final[p_] = 3, -1
            continue
        res = rechoice(ev, avail, col, np.array([cat['Dr'][p_]]), l1, l2, np.array([u1[p_]]), np.array([u2[p_]]),
                       mask_in=avail, K_vis=K_VIS)[0]
        if res >= 0:
            m = int(lst[res])
            if stock_l[m] > 0:
                stock_l[m] -= 1
                final[p_] = m
                outcome[p_] = 1
            else:
                final[p_], outcome[p_] = -1, 3
        elif res == -2:
            final[p_], outcome[p_] = -2, 2
        else:
            final[p_], outcome[p_] = -1, 3
    stk[:] = np.array(stock_l, dtype=stk.dtype)
    return final, outcome


def _alloc_rivals(to_rivals, cat, riv, e_full, I3, pool, fr, newc=None):
    """expected allocation of re-choice flows over each buyer's rival set: shop by A, item by e / I (window).
    newc [S, 3] (DA-11): expected purchases per (rival, segment) of the buyers who are NEW shoppers (kind 0, or a new
    shopper's waitlist return: kind 2 without a customer index) -- their first purchase makes them the rival's customers
    (s7 grid inflow); our diverted repeat customers (kind 1) stay ours (D3, D21) and add units only."""
    win = pool['window']
    for p_ in riv.tolist():
        A = cat['rivA'][p_].copy()
        A[0] = 0.0
        tot = A.sum()
        if tot <= 0:
            continue
        seg, k = int(cat['seg'][p_]), int(cat['k'][p_])
        kd = int(cat['kind'][p_])
        isnew = newc is not None and (kd == 0 or (kd == 2 and int(cat['cust'][p_]) < 0))
        for s in np.flatnonzero(A > 0).tolist():
            w = win.get((s, k))
            if w is None or not len(w):
                continue
            e = e_full[seg, w]
            to_rivals[w] += (A[s] / tot) * e / e.sum()
            if isnew:
                newc[s, seg] += A[s] / tot


# ================================================================================================= rivals (one path)
@dataclass
class RivalDay:
    """Rivals' expected outcome of one day in one category: units [n], revenue_shop [S], orders_shop [S],
    new_customers [S, 3] (by segment, grid inflow), repeat (grid_repeat output), buyers [9], conv_k [9], visits_org /
    visits_paid / visits_aw / visits [S], clicks / spend / impressions_w [nterm, S] (expected; G and billing)."""
    units: np.ndarray
    revenue_shop: np.ndarray
    orders_shop: np.ndarray
    new_customers: np.ndarray
    repeat: dict
    buyers: np.ndarray
    conv_k: np.ndarray
    visits: Dict[str, np.ndarray]
    clicks: np.ndarray
    spend: np.ndarray
    impressions_w: np.ndarray


def rival_expected(world, cw, market, tables, dayads, paths, t, N, ours=None):
    """THE rival demand computation (D101): new shoppers -- non-candidates N_rest x E[rival units | us not considered]
    plus candidates (N_cand) split by whether they considered us (ours.considered_us) with the conditional expectations
    and our sampled shoppers' re-choice flows (ours.to_rivals); ours=None (our shop absent: warm-up, rival-only twins,
    DN runs) uses N as given (realised or expected) and the unconditional shares; rival customers' repeat purchases from
    grid_repeat.  Returns RivalDay.
    (WP4: also adds the rivals' expected charges to dayads.spend / clicks and sets dayads.impressions_w via
    ads.impressions_head with the realised head-term searches; calling ads.impressions_head again is idempotent.)"""
    st = tables.st
    ex = st.extra
    it, sd = cw.items, market.shops
    n, S = it.n, sd.S
    nterm = len(market.ads.terms)
    Nkg = np.asarray(N['N'], float)
    cons = np.zeros_like(Nkg) if ours is None else np.asarray(ours.considered_us, float)
    Nout = Nkg - cons
    coef, tot = _new_coef(st, tables, Nout, cons, 'cond')
    units_all = _item_units_new(st, tables, coef)[0]
    shop = _shop_of(cw)
    rivm = it.owner > 0
    units = np.where(rivm, units_all, 0.0)
    if ours is not None:
        units = units + np.where(rivm, ours.to_rivals, 0.0)
    rep = grid_repeat(world, cw, market, tables, t, ex['opts'].season)
    units = units + np.where(rivm, rep['units'], 0.0)
    P = market.items.P
    revenue_shop = np.bincount(shop, weights=units * P, minlength=S)
    orders_shop = np.bincount(shop, weights=units, minlength=S)
    revenue_shop[0] = orders_shop[0] = 0.0
    w_seg = ex['w_seg']
    cols = tables.cond['cols']
    ncs = np.zeros((S, NSEG))
    ncs[cols, :] = (tot[0].sum(0) * w_seg[:, None]).T
    if ours is not None and getattr(ours, 'to_rivals_new', None) is not None:
        ncs = ncs + np.asarray(ours.to_rivals_new, float)              # DA-11: re-chosen first purchases (grid inflow)
    ncs[0] = 0.0
    cond = tables.cond
    if cond['region']:
        pbo, pbi = cond['pb_out'][0], cond['pb_in'][0]                                    # [4, 9, 3]
        buyers = np.einsum('gks,kg,s->k', pbo, Nout, w_seg) + np.einsum('gks,kg,s->k', pbi, cons, w_seg)
    else:
        pbo, pbi = cond['pb_out'][0], cond['pb_in'][0]                                    # [9, 3]
        buyers = (pbo @ w_seg) * Nout.sum(1) + (pbi @ w_seg) * cons.sum(1)
    Nk = Nkg.sum(1)
    conv_k = np.where(Nk > 0, buyers / np.maximum(Nk, 1e-300), 0.0)
    q = tables.extra['qb'][0]
    q_org = tables.q_org if tables.q_org.ndim == 2 else tables.q_org[0]
    q_paid = tables.q_paid if tables.q_paid.ndim == 2 else tables.q_paid[0]
    q_aw = tables.q_aw if tables.q_aw.ndim == 2 else tables.q_aw[0]
    visits = dict(visits_org=q_org @ Nk, visits_paid=q_paid @ Nk, visits_aw=q_aw @ Nk,
                  visits=q @ Nk + rep['occasions_shop'])
    # realised head-term searches (D63) and rivals' expected charges
    hs = Nk * st.p_head + rep['searches'][:NSUB]
    if ours is not None:
        hs = hs + ours.occasion_searches[:NSUB]
    clicks = np.zeros((nterm, S))
    spend = np.zeros((nterm, S))
    for k in range(NSUB):
        sh = dayads.bidders.get(k)
        if sh is None or not len(sh):
            continue
        stt = dayads.stats[k]
        rv = np.asarray(sh) > 0
        clicks[k, np.asarray(sh)[rv]] = hs[k] * np.asarray(stt['click'])[rv]
        spend[k, np.asarray(sh)[rv]] = hs[k] * np.asarray(stt['spend'])[rv]
    dayads.clicks += clicks
    dayads.spend += spend
    imp = ADS.impressions_head(dayads, hs).copy()
    # DA-6: impressions shown per term and shop (reports), brand terms included: head = hs, brand = rival customers'
    # brand-term occasions + our customers' occasion searches of the brand terms
    ts = np.zeros(nterm)
    ts[:NSUB] = hs
    rsx = np.asarray(rep['searches'], float)
    ts[NSUB:] += rsx[NSUB:nterm]
    if ours is not None and ours.occasion_searches is not None:
        ts[NSUB:] += np.asarray(ours.occasion_searches, float)[NSUB:nterm]
    ADS.impressions_shown(dayads, ts)
    return RivalDay(units=units, revenue_shop=revenue_shop, orders_shop=orders_shop, new_customers=ncs, repeat=rep,
                    buyers=buyers, conv_k=conv_k, visits=visits, clicks=clicks, spend=spend, impressions_w=imp)
