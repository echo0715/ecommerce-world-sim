"""sim05.tools -- s17 external tools (owner WP6).  The only window a policy has on the market besides its own books.
Interfaces frozen (rev 2).

ToolBox(view, t) is built by Sim._observe for day t; `view` implements interface.SimViewProtocol (sim.SimView in runs,
fakes.FakeView in WP6 tests).  rev 2 (critique 13): rival pages, rival stores, price histories, traffic estimates,
procurement- and wholesale-platform searches and freight quotes are ALL research calls -- nothing of this is in the
Observation for free.  Every call (except the free ones marked below) costs U(10, 30) research minutes (Purpose.
RESEARCH_TIME); 7 roles x 240 minutes per day (D46); beyond the budget the call returns Deferred(call id) and its answer
appears in the next day's observation.events (s12).

trends(terms <= 5, region='US', start, end) -> {'dates', 'values' {term: [0-100]}}:
    per point k_t ~ Binomial(S_t, rho) keyed (term, region, data day, query day) (Purpose.TRENDS); shared by every query of
    that day; index = round(100 (k_t / A_t) / max over the compared terms); + N(0, 1) noise; k_t < 20: 0.5 % spikes
    +20..60; k_t < 3 -> 0; daily <= 269 days, weekly <= 5 years, else monthly; last point t - 3.  rho is chosen (once,
    world-independent; cached in sim05/tools_calibration.json, owned by WP6) so that a term with ~10k monthly searches has
    monthly correlation 0.50-0.66 between two query days and the top terms >= 0.99.
related(term) -> Top / Rising among the category's head and brand terms (> 5,000 % = 'Breakout').
keyword_planner(terms) -> monthly volume = mean 12-month S_t x b, b ~ LN(ln 1.6, 0.35^2) per (term, month), 2 significant
    digits; bins only while our 30-day spend < $500; competition from the number of rival bidders; first-page bid range =
    20/80 % of first-slot CPCs (last 30 days, >= 30 auctions else empty).  Requires the ad account (Action.ad_account).
bid_forecast(term, bid, budget) -> clicks, cost from the last 7 days' statistics x LN(0, 0.3^2) (Purpose.TOOL_EST).
rival_store(shop) -> view.rival_listing (all listed items of the shop: price, strike price, in stock, rating 1 dp,
    review count, ship fee, return policy (leniency), promise) -- ONE call per shop; rival_page(pid) -> one item.
traffic_estimate(shop) -> monthly visits x exp(ln 0.81 + e_shop + e_month), e_shop ~ N(0, 0.4^2) per shop (persistent),
    e_month ~ N(0, 0.3^2) per (shop, data month) (D66: total ln-sd 0.5 as s17; re-querying never redraws); uniques x 0.61;
    'insufficient data' below ~5,000 visits / month.
price_history(pid) -> daily price, strike price, in-stock, rating, review count since day -91 (world.warm_history + the
    run's append-only history).
supplier_search(sub, query=None) / wholesale_search(sub) -> platform listings (no latent supplier traits).
freight_quote(mode, kg, cbm, ready_day, hts, value) -> logistics price at today's rates (locked at booking).
Free (no research minutes): index_history(name, d0, d1) for public indices (FAX, LCL, FBX, CPI, r_f, prime) and
postage_quote(weight_lb, vol_in3, region) on the USPS list in force -- these are published tables, not research.

Implementation notes (WP6):
* Deferred calls.  The tool state (research clock of the day, queue of deferred calls, answers by call id) lives in a
  ToolState object.  The Sim may pass it explicitly (`ToolBox(view, t, state=...)`); otherwise the ToolBox keeps it on
  the view (attribute `_wp6_tool_state`), so consecutive days chain without any Sim cooperation and a snapshot of the Sim
  (deep copy) carries it.  At construction for day t the queue of calls deferred on earlier days is answered first, on
  day t's data and day t's budget (first come first served); the answers are in `ToolBox.resolved` (list of event dicts
  kind 'tool_answer') -- the Sim appends them to obs.events -- and through `ToolBox.answer(call_id)`.
* Several ToolBox objects built for the same day share one clock (no budget doubling).
* Every answer is a fresh copy (dicts / arrays), so a policy cannot mutate the view, and rival rows are filtered to the
  public field allow-lists below (no latent name can leak through a tool).
"""
import json
import math
import os
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from . import common as C
from .constants import CATS, SPEC, INVENTED, REGIONS

MODULE_INVENTED = {
    'research_roles_pool': ('role=None charges the role with the most minutes left (= one pool of 7 x 240)',
                            's12 / s17 give 240 min per role; how anonymous calls are assigned is not said'),
    'research_minutes_draw': ('10 + 20 u, u = U[0,1) keyed (call no. of the day, day) under Purpose.RESEARCH_TIME',
                              's12 "10-30 simulated minutes" (uniform assumed, D46)'),
    'deferred_budget': ('deferred calls are answered first at the next T11 and use that day\'s minutes, on that day\'s '
                        'data (query day = answer day)', 's12 "排到第二天 T11 再返回" does not say whose minutes / which data'),
    'trends_default_range': (365, 'days: default trends range = past 12 months ending t - 3 (Google default); s17 silent'),
    'trends_week_start': ('Monday', 'weekly points start on Mondays (weekday 0); calendar months for monthly points'),
    'trends_region_code': (dict(US=0, NE=1, MW=2, S=3, W=4), 'region part of the TRENDS key; region S_t = S_t x w_region'),
    'trends_spike_size': ('U(20, 60) added to the index point', 's17 "+20 到 +60"; uniform assumed'),
    'trends_index_clip': ((0, 100), 'index points (incl. noise and spikes) are rounded and clipped to 0..100'),
    'trends_reference': ('rho calibrated on a reference mid term: daily S_t = 10,000/30.42 x category season x peak x Z_c, '
                         'A_t = sum over the three categories of the same (equal weights), Z_c AR(1) (phi_Z, sigma_Z of '
                         'INVENTED), 6-year range of monthly points ending day -3, two query days; target = mid of the '
                         's17 band (0.58), averaged over categories and 400 Monte Carlo paths',
                         's17 gives the target correlation only; the reference signal is not given'),
    'related_window': ('Top: sampled 12-month volume (0-100); Rising: growth of the last 12 months over the previous 12',
                       's17 "较上期的增长 %"; period length assumed'),
    'kw_competition_index': ('index = round(100 x n / 7), n = number of modelled rival bidders on the term; low < 34 <= '
                             'medium < 67 <= high', 's17 "按在这个词上出价的对手数" gives no mapping'),
    'kw_cpc_window': ('first-slot CPCs of days t-29..t', 's17 "past 30 days"'),
    'bid_forecast_min_searches': (1.0, 'searches / day (7-day mean) below which bid_forecast returns "unpredictable"'),
    'bid_forecast_noise': ('one LN(0, 0.3^2) factor per (term, day) applied to clicks and cost', 's17 gives the sd only'),
    'traffic_month': ('the last complete calendar month before the query day (up to `months` <= 3 months back)',
                      's17 "monthly visits"'),
    'traffic_uniques': ('uniques = estimated visits x 0.61', 's17 "独立访客 × 0.61" read on the estimate'),
    'traffic_min_on_estimate': ('"insufficient data" if the ESTIMATED visits < 5,000', 's17 "少于约 5,000 次访问"'),
    'freight_quote_validity': (dict(fcl=14, lcl='month end', air=7, express=7), 's17 FCL <= 2 weeks, LCL to month end, '
                               'air 7 days; express not given (= air)'),
    'backcast_XZ': ('ln X, ln Z_c over the backcast are AR(1) (X_phi / X_sigma of D40, phi_Z / sigma_Z) with innovations '
                    'from world-keyed uniforms (Purpose.TRENDS, entity BACKCAST_TAG, id = 2 (absolute day + DAY_OFFSET) '
                    '(+ 1 for X)), built backwards from 0 on day -92 when no Paths are given',
                    's11.5 item 9 "X、Z 按第 3 步 bootstrap" without historical series (D40)'),
    'BACKCAST_TAG': (987654, 'entity tag of the backcast innovation stream (no collision with term codes < 2^32)'),
    'term_code': ('zlib.crc32("<kind>|<name>") (deterministic, independent of PYTHONHASHSEED)', 'RNG entity of a term'),
}
MODULE_NOT_IMPLEMENTED = [
    's17 trends: "Breakout" in related() is relative to the previous 12 months of the same sampled series; no long-tail '
    'terms (v1 has head and brand terms only, as the spec says).',
    's17 forwarder: milestones, documents and exceptions (missing documents, rolled containers, exams) are not modelled; '
    'freight_quote returns the price, transit range, customs estimate and validity; the price is locked on the booking '
    'day by procurement.',
    's17 traffic: SimilarWeb is "optional (paid)"; its fee is INVENTED 0 (constants.INVENTED traffic_fee_mo).',
    's17 Shopify twin: store name, address, time zone, password page and variants are not modelled.',
]
MODULE_SPEC_NOTES = [
    's17 trends: the s17 statement "top terms >= 0.99" cannot hold for every top term once each point carries N(0, 1) '
    'privacy noise and integer rounding: a monthly series needs an index-signal sd >= ~10 points for 0.99 even with no '
    'sampling noise.  rho is calibrated on the mid-term target only; tools_calibration.json reports the implied top-term '
    'correlation at 1M searches / month for the same reference signal (R57 reports the realised values).',
    's17 trends: "换比较词、换时间范围都不重抽" is implemented by drawing k_t per DATA DAY (key term, region, data day, query '
    'day) and summing daily k_t into weekly / monthly points, so every granularity and every comparison set of one query '
    'day sees the same samples.',
    's12 / s17: a deferred call is answered at the next T11 with that day\'s data and charged to that day\'s minutes.',
    's11.5 item 9 / s17 backcast: the pre-warm-up latent series S_t is ONE fixed series per world (audit M3): its AR(1) '
    'innovations are keyed by absolute day and the path is anchored at day -92, so every query range (trends, '
    'keyword-planner windows that start before day -91) sees the same S_t on the days it covers.',
]

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools_calibration.json')
TOOL_IDS = dict(trends=1, related=2, keyword_planner=3, bid_forecast=4, rival_page=5, rival_store=6, rival_shops=7,
                traffic_estimate=8, price_history=9, supplier_search=10, wholesale_search=11, freight_quote=12)
REGION_CODE = dict(US=0, NE=1, MW=2, S=3, W=4)
BACKCAST_TAG = 987654
RIVAL_FIELDS = ('pid', 'tid', 'sub', 'name', 'price', 'ship_fee', 'strike_price', 'in_stock', 'rating', 'n_reviews',
                'leniency', 'promise_days')
LISTING_FIELDS = ('tid', 'name', 'weight_lb', 'dims_in3', 'hts', 'duty0', 'channel', 'list_rank', 'moq_spot',
                  'moq_custom', 'sub')
SUPPLIER_FIELDS = ('supplier_id', 'kind', 'certified', 'years', 'price_lo', 'price_hi', 'reply_tag', 'guaranteed')
WHOLESALE_FIELDS = ('tid', 'source', 'W', 'case_pack', 'in_stock', 'minimum', 'sub', 'name')
KW_BIN_LABELS = ('0', '1-100', '100-1K', '1K-10K', '10K-100K', '100K-1M', '1M+')


@dataclass
class Deferred:
    call_id: int
    tool: str


# ===================================================================================================== helpers
def term_code(term):
    """stable integer of a TermId for RNG entities (crc32, independent of PYTHONHASHSEED)."""
    kind, name = tuple(term)
    return zlib.crc32(('%s|%s' % (kind, name)).encode('utf-8')) & 0xFFFFFFFF


def shop_code(public_id):
    return zlib.crc32(('shop|%s' % public_id).encode('utf-8')) & 0xFFFFFFFF


def month_index(t):
    """running month number of day t: (year_of(t) - 1) * 12 + month_of(t) -- the formula of common.month_index's
    docstring, evaluated with the implemented common.year_of / month_of (warm-up December = -1)."""
    return (C.year_of(t) - 1) * 12 + C.month_of(t)


def month_first_day(t):
    """absolute first day of day t's calendar month (365-day calendar, D1)."""
    d = C.doy(t)
    m = int(C.MONTH_OF_DOY[d])
    start_doy = int(np.sum(C.MONTH_DAYS[:m]))
    return int(t) - (d - start_doy)


def term_category(term):
    """category name(s) of a term: head -> its category; rival brand 'toys-r3' -> 'toys'; our brand 'us' -> all three."""
    kind, name = tuple(term)
    if kind == 'head':
        return [C.SUB_INDEX[name][0]]
    if name == 'us':
        return list(CATS)
    pre = str(name).split('-')[0]
    if pre in CATS:
        return [pre]
    raise KeyError('cannot place brand term %r in a category' % (name,))


def sig2(x):
    """round to 2 significant digits."""
    x = float(x)
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x))
    return float(round(x, -int(e) + 1))


def kw_bin(v):
    edges = SPEC['kw_bins']
    if v < 1:
        return KW_BIN_LABELS[0]
    for i in range(1, len(edges) - 1):
        if v < edges[i + 1]:
            return KW_BIN_LABELS[i]
    return KW_BIN_LABELS[-1]


def _normal(key, ids):
    return C._ndtri(C.uniforms(key, ids))


def _binom_ppf(u, n, p):
    from scipy.stats import binom
    n = np.asarray(n, dtype=np.int64)
    out = binom.ppf(u, np.maximum(n, 0), p)
    out = np.where(n <= 0, 0.0, out)
    return np.nan_to_num(out, nan=0.0).astype(np.int64)


# ===================================================================================================== research clock
class ResearchClock:
    """minutes used today per role (role = optional caller tag; default spreads over the pool of 7 x 240)."""

    def __init__(self, world_seed, run_seed, t, roles=7, minutes=240):
        self.world_seed, self.run_seed, self.t = int(world_seed), int(run_seed), int(t)
        self.roles, self.minutes = int(roles), float(minutes)
        self.used = np.zeros(self.roles)
        self.n_calls = 0              # call numbers drawn today (charged or not)
        self.log = []                 # (call_no, role, minutes, ok)

    def minutes_for(self, call_no):
        key = C.stream_key(self.world_seed, self.run_seed, self.t, C.Purpose.RESEARCH_TIME, int(call_no))
        u = float(C.uniforms(key, np.array([0], dtype=np.uint64))[0])
        lo, hi = SPEC['research_min']
        return lo + (hi - lo) * u

    def role_index(self, role):
        if role is None:
            return int(np.argmin(self.used))
        if isinstance(role, (int, np.integer)):
            return int(role) % self.roles
        return zlib.crc32(str(role).encode('utf-8')) % self.roles

    def remaining(self, role=None):
        if role is None:
            return float(self.minutes * self.roles - self.used.sum())
        return float(self.minutes - self.used[self.role_index(role)])

    def charge(self, call_no, role=None):
        """True if the call fits in today's budget (minutes drawn per call)."""
        m = self.minutes_for(call_no)
        r = self.role_index(role)
        ok = self.used[r] + m <= self.minutes + 1e-9
        if ok:
            self.used[r] += m
        self.log.append((int(call_no), r, m, bool(ok)))
        return bool(ok)

    def next_call_no(self):
        n = self.n_calls
        self.n_calls += 1
        return n


class ToolState:
    """persistent tool state of one run (see module notes): clock of the current day, queue of deferred calls, answers."""

    def __init__(self):
        self.next_id = 1
        self.clock = None
        self.clock_day = None
        self.queue = []               # [dict(call_id, tool, args, kw, role, asked_day)]
        self.answers = {}             # call_id -> dict(kind='tool_answer', ...)
        self.resolved_by_day = {}     # day -> [call ids answered that day]
        self.n_charged = 0
        self.n_deferred = 0

    def new_id(self):
        i = self.next_id
        self.next_id += 1
        return i


# ===================================================================================================== trends rho
def _cal_draws(n_paths, seed=20261124, months=72):
    """fixed Monte Carlo inputs of the rho calibration (common random numbers across rho values): monthly signal shares
    sig_m [P, 3, nb] (sum of daily reference signal per month), A_m [P, nb], uniforms U [P, 3, 2, nb], noise Z [P, 3, 2,
    nb] for the two query days."""
    rng = np.random.default_rng([seed, 1])
    days = np.arange(-months * 365 // 12 - 3, -3)
    doy = days % 365
    mo = (days // 365) * 12 + C.MONTH_OF_DOY[doy]
    _, inv = np.unique(mo, return_inverse=True)
    nb = int(inv.max()) + 1
    mi = np.array([C.daily_from_monthly(np.array(INVENTED['month_index'][c], float))[doy] for c in CATS])
    pk = C.peak_norm(INVENTED['peak_days'])[doy]
    phi, sg = INVENTED['phi_Z'], INVENTED['sigma_Z']
    nd = len(days)
    e = rng.normal(0, sg, (n_paths, 3, nd))
    e[:, :, 0] = rng.normal(0, sg / math.sqrt(1 - phi * phi), (n_paths, 3))
    lnz = np.empty_like(e)
    lnz[:, :, 0] = e[:, :, 0]
    for i in range(1, nd):
        lnz[:, :, i] = phi * lnz[:, :, i - 1] + e[:, :, i]
    sig = mi[None] * pk[None, None] * np.exp(lnz)                     # [P, 3, nd]
    onehot = np.zeros((nd, nb))
    onehot[np.arange(nd), inv] = 1.0
    A_m = sig.sum(1) @ onehot                                         # [P, nb]
    return dict(sig=sig, onehot=onehot, A_m=A_m, U=rng.random((n_paths, 3, 2, nb)),
                Z=rng.normal(0, SPEC['trends_noise_sd'], (n_paths, 3, 2, nb)), nb=nb)


def _cal_corr(rho, draws, monthly):
    """mean correlation of the two query days' monthly index series for a reference term of `monthly` searches."""
    from scipy.stats import binom
    S_m = np.round(monthly / 30.42 * draws['sig']) @ draws['onehot']   # [P, 3, nb]
    S2 = np.repeat(S_m[:, :, None, :], 2, axis=2)
    k = np.nan_to_num(binom.ppf(draws['U'], S2, rho), nan=0.0)
    r = k / draws['A_m'][:, None, None, :]
    idx = 100.0 * r / np.maximum(r.max(axis=3, keepdims=True), 1e-300)
    v = np.clip(np.round(idx + draws['Z']), 0, 100)
    v[k < SPEC['trends_zero_k']] = 0
    a, b = v[:, :, 0, :], v[:, :, 1, :]
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    cor = np.where(den > 0, (a * b).sum(-1) / np.maximum(den, 1e-300), np.nan)
    return float(np.nanmean(cor))


def _cal_reference(rho, n_paths=400, mid_monthly=10000.0, seed=20261124, months=72, top_monthly=None, draws=None):
    """Monte Carlo correlation of two query days' monthly trends points for the reference term (MODULE_INVENTED
    'trends_reference'); monthly k ~ Binomial(S_month, rho) (the sum of daily binomials with the same rho).
    Returns (corr at mid_monthly, corr at top_monthly) (nan where not asked)."""
    draws = draws or _cal_draws(n_paths, seed, months)
    mid = _cal_corr(rho, draws, mid_monthly) if mid_monthly else float('nan')
    top = _cal_corr(rho, draws, top_monthly) if top_monthly else float('nan')
    return mid, top


def trends_rho(target_corr=(0.50, 0.66), mid_monthly=10000.0, recompute=False, write=True):
    """sampling rate rho of s17 (world-independent constant, computed once; cached in sim05/tools_calibration.json)."""
    target_corr = tuple(float(x) for x in target_corr)
    if not recompute and os.path.exists(CAL_FILE):
        try:
            with open(CAL_FILE) as f:
                cal = json.load(f)
            if tuple(cal.get('target_corr', ())) == target_corr and float(cal.get('mid_monthly')) == float(mid_monthly):
                return float(cal['rho'])
        except (ValueError, KeyError, TypeError):
            pass
    target = 0.5 * (target_corr[0] + target_corr[1])
    draws = _cal_draws(400)
    lo, hi = math.log(1e-5), math.log(0.9)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _cal_corr(math.exp(mid), draws, mid_monthly) < target:
            lo = mid
        else:
            hi = mid
    rho = math.exp(0.5 * (lo + hi))
    check = _cal_draws(400, seed=20261125)                           # independent paths for the reported values
    corr_mid, corr_top = _cal_reference(rho, mid_monthly=mid_monthly, top_monthly=1.0e6, draws=check)
    _, corr_top10 = _cal_reference(rho, mid_monthly=None, top_monthly=1.0e7, draws=check)
    _, corr_top_inf = _cal_reference(0.999, mid_monthly=None, top_monthly=1.0e7, draws=check)
    cal = dict(rho=rho, target_corr=list(target_corr), target=target, mid_monthly=mid_monthly,
               corr_mid=corr_mid, corr_top_1M=corr_top, corr_top_10M=corr_top10,
               corr_no_sampling_noise=corr_top_inf, n_paths=400,
               reference=MODULE_INVENTED['trends_reference'][0],
               note='generated by sim05.tools.trends_rho(recompute=True); world-independent (s17); corr_* are means '
                    'over independent check paths; corr_no_sampling_noise = rho ~ 1 at 10M / month (the ceiling set '
                    'by the N(0, 1) point noise and rounding)')
    if write:
        with open(CAL_FILE, 'w') as f:
            json.dump(cal, f, indent=1, sort_keys=True)
    return rho


def load_calibration():
    with open(CAL_FILE) as f:
        return json.load(f)


# ===================================================================================================== backcast
def _ar1_from_uniforms(u, phi, sigma, end_value=0.0):
    """AR(1) path ending at `end_value` on its last day, built backwards from innovations N(0, sigma^2) (reversible
    stationary AR(1)): x[i] = phi x[i+1] + e[i]."""
    e = C._ndtri(u) * sigma
    x = np.empty(len(u))
    x[-1] = end_value
    for i in range(len(u) - 2, -1, -1):
        x[i] = phi * x[i + 1] + e[i]
    return x


_BACKCAST_CACHE = {}
BACKCAST_END = -92                    # last backcast day (ln X = ln Z = 0 there); the warm-up starts on day -91


def _backcast_xz(world_seed, c, d_lo):
    """(start day, ln Z_c, ln X) over [start, -92] with start <= d_lo.  The innovation of calendar day d is keyed by the
    ABSOLUTE day (ids 2 (d + DAY_OFFSET) for Z, + 1 for X; audit M3: the keys used to be offsets from the query's first
    day, so a day's latent searches changed with the requested range), and the path is built backwards from 0 on day
    -92 (x[d] = phi x[d + 1] + e(d)): every range gives the same values on the days it shares with another.  Cached per
    (world seed, category) and extended when a query reaches further back (values unchanged: they depend only on the
    days in between and day -92)."""
    key0 = (int(world_seed), c)
    hit = _BACKCAST_CACHE.get(key0)
    if hit is not None and hit[0] <= d_lo:
        return hit
    lo = min(int(d_lo), BACKCAST_END)
    if hit is not None:
        lo = min(lo, hit[0] - 365)                    # extend by at least one year (fewer rebuilds)
    span = np.arange(lo, BACKCAST_END + 1, dtype=np.int64)
    ids = (span + C.DAY_OFFSET).astype(np.uint64) * np.uint64(2)
    key = C.stream_key(world_seed, C.WORLD_SCOPE, 0, C.Purpose.TRENDS, BACKCAST_TAG, CATS.index(c))
    uz = C.uniforms(key, ids)
    keyx = C.stream_key(world_seed, C.WORLD_SCOPE, 0, C.Purpose.TRENDS, BACKCAST_TAG, 99)
    ux = C.uniforms(keyx, ids + np.uint64(1))
    lnz = _ar1_from_uniforms(uz, INVENTED['phi_Z'], INVENTED['sigma_Z'])
    lnx = _ar1_from_uniforms(ux, INVENTED['X_phi'], INVENTED['X_sigma'])
    if len(_BACKCAST_CACHE) >= 64:
        _BACKCAST_CACHE.clear()
    out = (int(lo), lnz, lnx)
    _BACKCAST_CACHE[key0] = out
    return out


def backcast_search(world, c, k, days, paths=None):
    """s11.5 item 9: latent daily searches of head term (c, k) on days before the warm-up (5 years):
    mean_N[c,t] w_dem[k] h[c,k] with growth backwards, X and Z backcast, calendar seasonality and peaks, no shocks.

    days: array of absolute days (< -91 normally).  With `paths` (a paths.Paths covering the days), X and Z come from the
    paths and mean_N from demand.mean_arrivals; without, mean_N = M S_day H_norm X^eta Z (1 + g_c)^(t/365) with backcast
    AR(1) ln X and ln Z_c ending at 0 on day -92 (MODULE_INVENTED backcast_XZ).  Returns float array [len(days)]."""
    days = np.asarray(days, dtype=np.int64)
    cw = world.cats[c]
    par = cw.params
    if isinstance(k, str):
        k = C.SUB_INDEX[k][1]
    h = None
    bc = getattr(world, 'backcast', {}) or {}
    if c in bc and isinstance(bc[c], dict) and bc[c].get('h') is not None:
        h = float(np.asarray(bc[c]['h'])[k])
    if h is None and getattr(par, 'h_backcast', None) is not None:
        h = float(np.asarray(par.h_backcast)[k])
    if h is None:
        h = 1.0
    w = float(np.asarray(par.w_dem)[k])
    if paths is not None:
        from . import demand
        mN = np.array([demand.mean_arrivals(cw, paths, int(t)) for t in days], dtype=float)
        return mN * w * h
    if len(days) == 0:
        return np.zeros(0)
    d_lo, lnz, lnx = _backcast_xz(world.seed, c, int(days.min()))
    span_n = len(lnz)
    i = days - d_lo
    i = np.clip(i, 0, span_n - 1)
    d = days % 365
    season = np.asarray(par.season)[d] * np.asarray(par.peak)[d]
    eta = par.eta if np.isfinite(par.eta) else INVENTED['eta']
    g = par.g_c if np.isfinite(par.g_c) else 0.0
    mN = par.M * season * np.exp(eta * lnx[i]) * np.exp(lnz[i]) * (1.0 + g) ** (days / 365.0)
    return mN * w * h


def backcast_brand(world, c, end_searches, days, paths=None):
    """s11.5 item 9: rival brand term backcast = expected daily searches at the warm-up end (`end_searches`) x
    mean_N[c,t] / mean_N[c, warm end]."""
    days = np.asarray(days, dtype=np.int64)
    base = backcast_search(world, c, 0, np.r_[days, -92], paths=paths)
    return float(end_searches) * base[:-1] / max(base[-1], 1e-12)


# ===================================================================================================== ToolBox
class ToolBox:
    """All s17 tools for one policy on day t.  Methods documented in the module docstring.  Every charged method returns
    its answer or a Deferred."""

    def __init__(self, view, t, state=None, roles=None, minutes=None):
        self._view = view                # private: policies use the tool methods only (the view reaches the world)
        self.t = int(t)
        if state is None:
            state = getattr(view, '_wp6_tool_state', None)
            if state is None:
                state = ToolState()
                try:
                    setattr(view, '_wp6_tool_state', state)
                except AttributeError:
                    pass
        self.state = state
        if state.clock is None or state.clock_day != self.t:
            state.clock = ResearchClock(view.world_seed, view.run_seed, self.t,
                                        roles=roles or INVENTED['n_roles'], minutes=minutes or SPEC['research_role_min'])
            state.clock_day = self.t
            fresh = True
        else:
            fresh = False
        self.clock = state.clock
        self.resolved = []
        self._rho = None
        if fresh and state.queue:
            self._answer_queue()
        elif not fresh:
            self.resolved = [state.answers[i] for i in state.resolved_by_day.get(self.t, [])]

    # ------------------------------------------------------------------------------------------------ plumbing
    @property
    def rho(self):
        if self._rho is None:
            self._rho = trends_rho()
        return self._rho

    def _answer_queue(self):
        keep = []
        for q in self.state.queue:
            call_no = self.clock.next_call_no()
            if self.clock.charge(call_no, q['role']):
                ans = getattr(self, '_' + q['tool'])(*q['args'], **q['kw'])
                ev = dict(kind='tool_answer', call_id=q['call_id'], tool=q['tool'], args=q['args'], kw=q['kw'],
                          asked_day=q['asked_day'], day=self.t, answer=ans)
                self.state.answers[q['call_id']] = ev
                self.state.resolved_by_day.setdefault(self.t, []).append(q['call_id'])
                self.resolved.append(ev)
                self.state.n_charged += 1
            else:
                keep.append(q)
        self.state.queue = keep

    def _call(self, tool, args, kw, role):
        cid = self.state.new_id()
        call_no = self.clock.next_call_no()
        if self.clock.charge(call_no, role):
            self.state.n_charged += 1
            return getattr(self, '_' + tool)(*args, **kw)
        self.state.n_deferred += 1
        self.state.queue.append(dict(call_id=cid, tool=tool, args=args, kw=kw, role=role, asked_day=self.t))
        return Deferred(cid, tool)

    def answer(self, call_id):
        """answer of a deferred call once it has been resolved (None while still queued)."""
        ev = self.state.answers.get(int(call_id))
        return None if ev is None else ev['answer']

    def remaining_minutes(self, role=None):
        return self.clock.remaining(role)

    def pending(self):
        return [dict(call_id=q['call_id'], tool=q['tool'], asked_day=q['asked_day']) for q in self.state.queue]

    # ------------------------------------------------------------------------------------------------ searches
    def _searches(self, term, d0, d1):
        """expected daily searches S_t of a term over [d0, d1) (summed over categories for our brand)."""
        out = None
        for c in term_category(term):
            s = np.asarray(self._view.expected_searches(c, tuple(term), d0, d1), dtype=float)
            out = s if out is None else out + s
        return out

    def _region_factor(self, region):
        if region in (None, 'US'):
            return 1.0
        return float(SPEC['w_region'][REGIONS.index(region)])

    def _sample_k(self, term, region, d0, d1):
        """daily k_t ~ Binomial(round(S_t x w_region), rho) for data days [d0, d1), keyed (term, region, data day, query
        day) (Purpose.TRENDS, world scope): identical for every query of the same query day."""
        S = np.round(self._searches(term, d0, d1) * self._region_factor(region))
        key = C.stream_key(self._view.world_seed, C.WORLD_SCOPE, self.t, C.Purpose.TRENDS, term_code(term),
                           REGION_CODE[region or 'US'])
        ids = (np.arange(d0, d1) + C.DAY_OFFSET).astype(np.uint64)
        u = C.uniforms(key, ids)
        return _binom_ppf(u, S, self.rho), key

    def _buckets(self, d0, d1):
        """granularity and point index of every day in [d0, d1) (daily <= 269 days, weekly <= 5 years, else monthly)."""
        n = d1 - d0
        days = np.arange(d0, d1)
        if n <= SPEC['trends_daily_max']:
            return 'daily', np.arange(n), days
        if n <= SPEC['trends_weekly_max_days']:
            wk = (INVENTED['weekday0'] + days) % 7
            start = np.cumsum(wk == 0)
            start = start - start[0]
            firsts = days[np.r_[0, np.flatnonzero(np.diff(start)) + 1]]
            return 'weekly', start, firsts
        mo = (days // 365) * 12 + C.MONTH_OF_DOY[days % 365]
        _, inv = np.unique(mo, return_inverse=True)
        firsts = days[np.r_[0, np.flatnonzero(np.diff(inv)) + 1]]
        return 'monthly', inv, firsts

    def _trends(self, terms, region='US', start=None, end=None):
        terms = [tuple(x) for x in terms]
        if not 1 <= len(terms) <= 5:
            raise ValueError('trends compares 1 to 5 terms')
        last = self.t - SPEC['trends_lag']
        end = last if end is None else min(int(end), last)
        start = end - MODULE_INVENTED['trends_default_range'][0] + 1 if start is None else int(start)
        if start > end:
            raise ValueError('empty trends range')
        d0, d1 = start, end + 1
        gran, idx, firsts = self._buckets(d0, d1)
        nb = int(idx.max()) + 1
        A = np.asarray(self._view.all_searches(d0, d1), dtype=float) * self._region_factor(region)
        A_b = np.maximum(np.bincount(idx, A, nb), 1e-12)
        gcode = dict(daily=0, weekly=1, monthly=2)[gran]
        ratios, ks, keys = [], [], []
        for term in terms:
            k, key = self._sample_k(term, region, d0, d1)
            kb = np.bincount(idx, k, nb)
            ratios.append(kb / A_b)
            ks.append(kb)
            keys.append(key)
        mx = max(float(r.max()) for r in ratios)
        pid = (firsts + C.DAY_OFFSET).astype(np.uint64) | (np.uint64(gcode) << np.uint64(40))
        values = {}
        for term, r, kb, key in zip(terms, ratios, ks, keys):
            base = 100.0 * r / mx if mx > 0 else np.zeros(nb)
            noise = C._ndtri(C.uniforms(key, pid | (np.uint64(1) << np.uint64(44)))) * SPEC['trends_noise_sd']
            us = C.uniforms(key, pid | (np.uint64(1) << np.uint64(45)))
            uz = C.uniforms(key, pid | (np.uint64(1) << np.uint64(46)))
            lo, hi = SPEC['trends_spike']
            spike = np.where((kb < SPEC['trends_spike_k']) & (us < SPEC['trends_spike_p']), lo + (hi - lo) * uz, 0.0)
            v = np.clip(np.round(base + noise + spike), 0, 100)
            v[kb < SPEC['trends_zero_k']] = 0
            values[term] = [int(x) for x in v]
        return dict(dates=[int(x) for x in firsts], values=values, granularity=gran, start=start, end=end,
                    region=region or 'US', query_day=self.t)

    def trends(self, terms, region='US', start=None, end=None, role=None):
        terms = [tuple(x) for x in terms]
        if not 1 <= len(terms) <= 5:
            raise ValueError('trends compares 1 to 5 terms')
        return self._call('trends', (terms,), dict(region=region, start=start, end=end), role)

    def _category_terms(self, c):
        return [('head', s) for s in C.SUBS_OF[c]] + [('brand', p) for p in self._view.rival_shops(c)] + [('brand', 'us')]

    def _related(self, term):
        term = tuple(term)
        c = term_category(term)[0]
        end = self.t - SPEC['trends_lag'] + 1
        cand = [x for x in self._category_terms(c) if x != term]
        cur, prev = {}, {}
        for x in cand:
            k, _ = self._sample_k(x, 'US', end - 730, end)
            prev[x], cur[x] = float(k[:365].sum()), float(k[365:].sum())
        mx = max(cur.values()) if cur else 0.0
        top = sorted(((x, int(round(100 * cur[x] / mx)) if mx > 0 else 0) for x in cand), key=lambda z: (-z[1], z[0]))
        rising = []
        for x in cand:
            if cur[x] <= 0:
                continue
            if prev[x] <= 0:
                rising.append((x, 'Breakout'))
                continue
            g = 100.0 * (cur[x] / prev[x] - 1.0)
            rising.append((x, 'Breakout' if g > SPEC['trends_breakout'] * 100 else int(round(g))))
        rising = [r for r in rising if r[1] == 'Breakout' or r[1] > 0]
        rising.sort(key=lambda z: (-(1e9 if z[1] == 'Breakout' else z[1]), z[0]))
        return dict(top=top[:25], rising=rising[:25], query_day=self.t)

    def related(self, term, role=None):
        return self._call('related', (tuple(term),), {}, role)

    # ------------------------------------------------------------------------------------------------ keyword tools
    def _keyword_planner(self, terms):
        acct = dict(self._view.our_ad_account())
        spend = float(acct.get('spend_30d', 0.0))
        out = {}
        mi = month_index(self.t)
        for term in terms:
            term = tuple(term)
            S = self._searches(term, self.t - 364, self.t + 1)
            monthly = float(S.sum()) / 12.0
            key = C.stream_key(self._view.world_seed, C.WORLD_SCOPE, 0, C.Purpose.KEYWORD, term_code(term), mi)
            z = float(_normal(key, np.array([0], dtype=np.uint64))[0])
            mu, sd = SPEC['kw_bias']
            vol = monthly * math.exp(mu + sd * z)
            n_bid = 0
            cpcs = []
            for c in term_category(term):
                n_bid += int(self._view.term_bidders(c, term, self.t))
                cpcs.append(np.asarray(self._view.first_slot_cpcs(c, term, self.t - 29, self.t + 1), dtype=float))
            cpcs = np.concatenate(cpcs) if cpcs else np.zeros(0)
            ci = int(min(100, round(100.0 * n_bid / 7.0)))
            comp = 'low' if ci < 34 else ('medium' if ci < 67 else 'high')
            if len(cpcs) >= SPEC['kw_min_auctions']:
                lo, hi = (float(np.quantile(cpcs, q)) for q in SPEC['kw_bid_pct'])
                bids = (round(lo, 2), round(hi, 2))
            else:
                bids = None
            row = dict(competition=comp, competition_index=ci, bid_low=None if bids is None else bids[0],
                       bid_high=None if bids is None else bids[1], n_auctions=int(len(cpcs)))
            if spend < SPEC['kw_exact_spend']:
                row['volume'] = None
                row['volume_bin'] = kw_bin(vol)
            else:
                row['volume'] = sig2(vol)
                row['volume_bin'] = kw_bin(vol)
            out[term] = row
        return out

    def keyword_planner(self, terms, role=None):
        acct = dict(self._view.our_ad_account())
        if not acct.get('payment_method'):
            return dict(error='ad account has no payment method (Action.ad_account)')
        return self._call('keyword_planner', ([tuple(x) for x in terms],), {}, role)

    def _bid_forecast(self, term, bid, budget):
        term = tuple(term)
        clicks = cost = searches = 0.0
        for c in term_category(term):
            S = np.asarray(self._view.expected_searches(c, term, self.t - 6, self.t + 1), dtype=float)
            s = float(S.mean()) if len(S) else 0.0
            ev = self._view.term_day_stats(c, term, self.t)(float(bid))
            clicks += s * float(ev['click'])
            cost += s * float(ev['spend'])
            searches += s
        if searches < MODULE_INVENTED['bid_forecast_min_searches'][0]:
            return dict(status='unpredictable')
        if cost > budget > 0:
            clicks *= budget / cost
            cost = float(budget)
        elif budget <= 0:
            clicks = cost = 0.0
        key = C.stream_key(self._view.world_seed, self._view.run_seed, self.t, C.Purpose.TOOL_EST, TOOL_IDS['bid_forecast'],
                           term_code(term))
        f = math.exp(SPEC['kw_forecast_sd'] * float(_normal(key, np.array([0], dtype=np.uint64))[0]))
        return dict(status='ok', clicks=clicks * f, cost=cost * f, cpc=(cost / clicks) if clicks > 0 else None)

    def bid_forecast(self, term, bid, budget, role=None):
        return self._call('bid_forecast', (tuple(term), float(bid), float(budget)), {}, role)

    # ------------------------------------------------------------------------------------------------ rivals
    @staticmethod
    def _clean_row(row):
        return {k: row[k] for k in RIVAL_FIELDS if k in row}

    def _rival_store(self, shop_public_id):
        return [self._clean_row(r) for r in self._view.rival_listing(shop_public_id, self.t)]

    def rival_store(self, shop_public_id, role=None):
        return self._call('rival_store', (str(shop_public_id),), {}, role)

    def _rival_page(self, pid):
        shop = str(pid).split('/')[0]
        for r in self._view.rival_listing(shop, self.t):
            if r.get('pid') == pid:
                return self._clean_row(r)
        return None

    def rival_page(self, pid, role=None):
        return self._call('rival_page', (str(pid),), {}, role)

    def _rival_shops(self, c):
        return [str(x) for x in self._view.rival_shops(c)]

    def rival_shops(self, c, role=None):
        """public ids of the category's active rival shops (one call)."""
        return self._call('rival_shops', (str(c),), {}, role)

    def _traffic_estimate(self, shop_public_id, months=1):
        m_now = month_index(self.t)
        ws, rs = self._view.world_seed, self._view.run_seed
        sc = shop_code(shop_public_id)
        k_shop = C.stream_key(ws, rs, 0, C.Purpose.TOOL_EST, TOOL_IDS['traffic_estimate'], sc, 0)
        e_shop = INVENTED['traffic_sd_shop'] * float(_normal(k_shop, np.array([0], dtype=np.uint64))[0])
        out = []
        for back in range(1, max(1, min(3, int(months))) + 1):
            m = m_now - back
            true = dict(self._view.shop_visits_month(shop_public_id, m))
            k_m = C.stream_key(ws, rs, m, C.Purpose.TOOL_EST, TOOL_IDS['traffic_estimate'], sc, 1)
            e_m = INVENTED['traffic_sd_month'] * float(_normal(k_m, np.array([0], dtype=np.uint64))[0])
            est = float(true.get('visits', 0.0)) * math.exp(SPEC['traffic_bias'][0] + e_shop + e_m)
            if est < SPEC['traffic_min']:
                out.append(dict(month=m, status='insufficient data'))
            else:
                out.append(dict(month=m, status='ok', visits=int(round(est)),
                                uniques=int(round(est * SPEC['traffic_unique']))))
        return out[0] if months == 1 else out

    def traffic_estimate(self, shop_public_id, role=None, months=1):
        return self._call('traffic_estimate', (str(shop_public_id),), dict(months=int(months)), role)

    def _price_history(self, pid):
        h = self._view.rival_history(pid, -SPEC['warmup_days'], self.t + 1)
        return {k: np.array(v, copy=True) for k, v in dict(h).items()
                if k in ('days', 'p', 'ship_fee', 'strike', 'in_stock', 'rating', 'n_reviews')}

    def price_history(self, pid, role=None):
        return self._call('price_history', (str(pid),), {}, role)

    # ------------------------------------------------------------------------------------------------ platforms
    def _supplier_search(self, sub, query=None):
        out = []
        for row in self._view.platform_listings(sub):
            if query and str(query).lower() not in str(row.get('name', '')).lower():
                continue
            d = {k: row[k] for k in LISTING_FIELDS if k in row}
            d.setdefault('sub', sub)
            d['suppliers'] = [{k: s[k] for k in SUPPLIER_FIELDS if k in s} for s in row.get('suppliers', [])]
            out.append(d)
        return out

    def supplier_search(self, sub, query=None, role=None):
        return self._call('supplier_search', (str(sub),), dict(query=query), role)

    def _wholesale_search(self, sub):
        out = []
        for row in self._view.wholesale_listings(sub, self.t):
            d = {k: row[k] for k in WHOLESALE_FIELDS if k in row}
            d.setdefault('sub', sub)
            out.append(d)
        return out

    def wholesale_search(self, sub, role=None):
        return self._call('wholesale_search', (str(sub),), {}, role)

    def _freight_quote(self, mode, kg, cbm, ready_day=None, hts=None, value=None, duty_rate=None, bond='single'):
        from . import logistics as LG
        fr = dict(self._view.freight_rates(self.t))
        price = LG.freight(mode, float(kg), float(cbm), fax=fr.get('fax'), lcl=fr.get('lcl'), fbx=fr.get('fbx'))
        if price is None:
            return dict(mode=mode, status='refused')
        lohi = LG.transit_days_range(mode, L_door=fr.get('L_door'))
        customs = None
        if value is not None:
            duty = float(value) * float(duty_rate or 0.0)
            cf = LG.customs_fees(mode, float(value), duty, n_hts=1, bond=bond)
            customs = dict(total=float(cf[0]) + duty, fees=float(cf[0]), duty=duty, kind=cf[2])
        if mode == 'lcl':
            valid = month_first_day(self.t) + int(C.MONTH_DAYS[C.month_of(self.t)]) - 1
        else:
            valid = self.t + MODULE_INVENTED['freight_quote_validity'][0][mode] - 1
        ready = self.t if ready_day is None else int(ready_day)
        return dict(mode=mode, status='ok', freight=float(price), transit=tuple(int(x) for x in lohi), customs=customs,
                    valid_until=int(valid), eta=(ready + int(lohi[0]), ready + int(lohi[1])), hts=hts)

    def freight_quote(self, mode, kg, cbm, ready_day=None, hts=None, value=None, role=None, duty_rate=None,
                      bond='single'):
        return self._call('freight_quote', (str(mode), float(kg), float(cbm)),
                          dict(ready_day=ready_day, hts=hts, value=value, duty_rate=duty_rate, bond=bond), role)

    # ------------------------------------------------------------------------------------------------ free tools
    def index_history(self, name, d0, d1):
        """free: public index series up to today."""
        d1 = min(int(d1), self.t + 1)
        if d1 <= d0:
            return np.zeros(0)
        return np.array(self._view.index_series(str(name), int(d0), d1), dtype=float, copy=True)

    def postage_quote(self, weight_lb, vol_in3, region):
        """free: USPS Ground Advantage price on the list in force today."""
        fr = dict(self._view.freight_rates(self.t))
        lst = fr.get('postage_list', SPEC['postage_lists'][0])
        div = float(fr.get('dim_divisor', SPEC['dim_divisor_2023']))
        zones = np.array(INVENTED['zone_by_region'])
        p = C.postage(np.asarray(weight_lb, float), np.asarray(vol_in3, float), zones, lst, div)
        if region in (None, 'all', 'US'):
            return np.asarray(p, float) @ np.array(SPEC['w_region'])
        g = REGIONS.index(region) if isinstance(region, str) else int(region)
        return np.asarray(p, float)[..., g]
