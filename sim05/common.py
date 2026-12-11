"""sim05.common -- shared machinery (owner WP1).

* Re-exports from checks/sim_v04.py (imported, not copied: `import sim_v04` takes ~0.4 s, reads two json files and builds
  the fixed template catalogue; it writes nothing).  The v0.4 module constants these objects read implicitly equal the
  v0.5 values (tests/test_common.py checks: postage list 2023-07-09, divisor 166 above 1,728 in^3, category price
  log-normals and the 2.326-sd band, .99 shares, pack weights, apparel/E9 weight rules, densities, 120 templates per
  subcategory, case packs 6/12).
* The runtime RNG scheme (DESIGN.md 1.4): counter-based keys of (world_seed, run_seed, day, purpose, *entity).
* The calendar (D1): 365-day years, day 0 = Monday 1 January of simulated year 1, warm-up days -91..-1.
"""
import functools
import os
import sys
from enum import IntEnum

import numpy as np

_CHECKS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CHECKS not in sys.path:
    sys.path.insert(0, _CHECKS)
import sim_v04 as _v04                                                     # noqa: E402

from .constants import CATS, CAT_ID, SPEC, INVENTED                       # noqa: E402,F401

# ------------------------------------------------------------------------------------------------ re-exports (sim_v04)
_key = _v04._key                      # splitmix chain of integers -> 64-bit key
_h64 = _v04._h64                      # vectorised splitmix64 of (uint64 ids, key)
_u53 = _v04._u53                      # uint64 hash -> U[0, 1) with 53 bits
_u32hi = _v04._u32hi
_u32lo = _v04._u32lo
_u16 = _v04._u16                      # 16-bit uniform k (0..3) of a hash
_ndtri = _v04._ndtri                  # inverse normal CDF (vectorised)
_phi = _v04._phi
_logit = _v04._logit
_gamma_qtable = _v04._gamma_qtable
_gamma_q = _v04._gamma_q
_gamma_table_kN = _v04._gamma_table_kN
_poisson_ppf = _v04._poisson_ppf
_poisson_inv = _v04._poisson_inv
_bisect = _v04._bisect
_loguniform = _v04._loguniform
_wmedian = _v04._wmedian
_lfilter_ar1 = _v04._lfilter_ar1
daily_from_monthly = _v04.daily_from_monthly
peak_norm = _v04.peak_norm
MONTH_DAYS = _v04.MONTH_DAYS
MONTH_OF_DOY = _v04.MONTH_OF_DOY
ISO2859 = _v04.ISO2859
iso_plan = _v04.iso_plan
RATE_TABLES = _v04.RATE_TABLES        # {list key: array [74 weight rows, zones 1..9]} for the six USPS lists
postage_row = _v04.postage_row
billable_lb = _v04.billable_lb        # pass divisor explicitly (v0.5: 166 until the D2 switch day, then 139)
postage = _v04.postage
SUBCATS = _v04.SUBCATS                # {code: dict(cat, name, channel 'A'/'AB', hts=[(code, mfn, s301, now)])}
SUBS_OF = _v04.SUBS_OF                # {cat: [9 codes]}
TEMPLATES = _v04.TEMPLATES            # {code: [120 template dicts]} fixed catalogue shared by all worlds (s11.6)
TEMPLATE_BY_ID = _v04.TEMPLATE_BY_ID
draw_price = _v04.draw_price
draw_weight_density = _v04.draw_weight_density
band = _v04._band                     # category price band (exp(mu), exp(mu + 2.326 sd))
SIZE_TERCILES = _v04.SIZE_TERCILES
sub_price_params = _v04._sub_price_params
density_params = _v04._density_params
FIT = _v04._FIT                       # amz_fit_results.json

SUB_INDEX = {s: (c, k) for c in CATS for k, s in enumerate(SUBS_OF[c])}   # code -> (category, k 0..8)

MODULE_INVENTED = {
    'holiday_observed': ('Saturday -> Friday before, Sunday -> Monday after (New Year on a Saturday -> 31 Dec of the '
                         'previous simulated year)', 'D1 / s6: the spec says "federal holidays" only; OPM observed-day '
                         'rule applied on the 365-day calendar'),
    'business_day_base': ('a non-business start day counts from the next business day; n = 0 returns that base day',
                          'D25 / s6 "T+5 business days" from a weekend or holiday charge'),
    'wg_paths_family': (130, 'world-generation family for the s11.5 exogenous paths (paths.build_paths); a new '
                             'separate seed element, so no other family shifts (DESIGN 1.4)'),
}
MODULE_NOT_IMPLEMENTED = [
    's11.5 item 0 / D1: leap days are not modelled (365-day years); federal holidays follow their rules on this calendar, '
    'so their weekdays differ from the real 2024-2027 dates.',
]
MODULE_SPEC_NOTES = [
    'D60: order_uid is unique within a purchase day only (repeat / wait uids reuse the cid with a per-day occasion '
    'number); every order-level draw keys the purchase day, so draws are distinct.  DA-2 (audit): the public order id '
    '(demand.Order.uid, the key of the Sim\'s order dicts and of the SHIP / AFTERSALE draws) is public_order_id(day, '
    'uid), unique across days; the D60 uid stays in Order.key_uid and keys the shopper-level draws inside serve_ours.',
]

DAY_OFFSET = 100000                   # added to days before hashing (days can be negative in the warm-up)
WORLD_SCOPE = -1                      # run_seed used for purposes whose scope is the world (table below)


# ------------------------------------------------------------------------------------------------ RNG purposes
class Purpose(IntEnum):
    """Runtime purposes (DESIGN.md 1.4).  scope 'world' purposes are keyed with run_seed = WORLD_SCOPE."""
    NEW_COUNT = 1          # run   (ci, k, g)            uniform for Poisson N[c,k,g,t]
    GAMMA = 2              # run   (ci)                  common daily shock gamma[c,t]
    SHOPPER = 3            # run   (slot) ids = shopper ids   one stream per SLOT (layout table below, D59)
    CUSTOMER_TRAITS = 4    # run   customer id           lambda, p, lapse, mult
    OCCASION = 5           # run   (slot) ids = cid / occasion uid   occasions, subcategory, term, auction, accept, item
    RECHOICE = 6           # run   shopper/occasion id   stockout destination, waitlist
    XI = 7                 # run   item index            item-day shock
    SHIP = 8               # run   ids = order uid (purchase day in the key)   handling, transit, late (D60)
    AFTERSALE = 9          # run   ids = order uid (purchase day in the key)   defect, return, review, ticket, chargeback
    AUCTION_STATS = 10     # run   term                  outsider samples for bid-range reports
    RIVAL_PRICE = 11       # world (ci, s, j)            repricing hazard, update phase
    RIVAL_PROMO = 12       # world (ci, s)               promotion start, depth, duration
    SUPPLIER_REPLY = 13    # world (supplier, request)   reply, delay, RFQ quotes
    SUPPLIER_QUOTE = 14    # world (supplier, tier, month)  validity, after-sample raise
    SAMPLE = 15            # world (supplier, sample)    price, time, revisions
    PRODUCTION = 16        # run   po_key (ci, j, n)     lead-time noise, delay, pre-production sample (D60)
    LOT_QUALITY = 17       # run   po_key (ci, j, n)     lot defect rate, defectives, inspection sample
    TEST = 18              # run   (j, attempt)          children's product test
    FREIGHT = 19           # run   shipment id           transit days by mode
    WHOLESALE_STOCK = 20   # world (ci, j)               wholesaler stock chain
    WHOLESALE_LEAD = 21    # run   order id              lead time
    CREDIT = 22            # run   (product, n)          approval, funding delay, rate
    THREEPL = 23           # run   provider              onboarding days
    TRENDS = 24            # world (term, region, data day, query day)
    KEYWORD = 25           # world (term, month)         keyword-volume bias
    TOOL_EST = 26          # run   (tool, target, data month | day)   estimate noise (traffic: D66)
    RESEARCH_TIME = 27     # run   (call n, day)         minutes per call
    T_DRAW = 28            # run   ()                    scoring day T
    ENTRY = 29             # world (ci)                  entrant details
    POLICY = 30            # run   (any)                 randomness inside scripted policies
    QUEUE = 31             # run   (ci)  ids = arrival uids   T5 random order of all our arrivals (rev 2, D61)
    RIVAL_REVIEW = 32      # world (ci)  ids = item j / (j, r)  Poisson review arrivals and their stars (rev 2, D51)


WORLD_PURPOSES = frozenset({Purpose.RIVAL_PRICE, Purpose.RIVAL_PROMO, Purpose.SUPPLIER_REPLY, Purpose.SUPPLIER_QUOTE,
                            Purpose.SAMPLE, Purpose.WHOLESALE_STOCK, Purpose.TRENDS, Purpose.KEYWORD, Purpose.ENTRY,
                            Purpose.RIVAL_REVIEW})

# world-generation draw families: gen(world_seed, family, ci, ...) = np.random.default_rng([world_seed, WG[family], ci,
# ...]) -- ci (and any further part) is a SEPARATE list element, never added to WG[family] (so 'threepl' 80 and
# 'credit' 81 cannot collide).
WG = dict(world=1, cat=2, rivals=10, items=20, elasticity=30, rival_rules=40, quality=50, suppliers=60, wholesale=70,
          threepl=80, credit=81, list_order=90, warmup=100, shocks=110, moq=120,
          paths=130,   # added by WP1: s11.5 exogenous AR(1) paths (paths.build_paths); additive, shifts no other family
          swap=140,    # D114: c0 <= 0 template swaps of rival items (catalogue.swap_template); additive
          accept=900)  # added at integration (WP8 request): acceptance-side draws, accept_v05.RNG_ACCEPT

# ------------------------------------------------------------------------------------------------ shopper uniform layout
# (rev 2, D59).  Every per-shopper / per-occasion uniform is uniforms(stream_key(ws, rs, t, Purpose.SHOPPER, slot), ids)
# (or Purpose.OCCASION for repeat occasions) with ids = shopper ids (occasion uids).  One stream per SLOT, so a slot's
# draws never depend on how many shops are eligible or on their order: shop draws are indexed by the shop index s.
SLOT = dict(
    BOUND=0,          # which component of the world-fixed thinning bound (q1 organic / q2 awareness / q3 click), D58
    BOUND_U=1,        # conditional uniform inside the chosen bound component
    ORG_US=2, AW_US=3,  # our organic / awareness draws for the components not chosen by BOUND (conditional on BOUND)
    TERM=4,           # brand-search draw (pi_brand) and which aware shop (two 32-bit halves)
    PART=5,           # participation (throttle) draws of the modelled bidders: 16-bit quarter q of hash h = 4 bidders
    NOUT=6,           # n_out Poisson draw (inverse CDF)
    CLICK=7,          # slot clicks (16-bit quarters, slots 1..4)
    SEG=8, BUY=9, SHOP=10, ITEM=11, WAIT=12, RECHOICE=13,
    QNOISE=14,        # D104: per-search quality factors of the modelled bidders (16-bit quarter q of hash h = 4 bidders)
    VT_CREDIT=15,     # finalize_eplus F5 (R15): view-through credit draw of an unexposed awareness-route new buyer
    SHOP_BASE=32,     # slot SHOP_BASE + s: organic (hi 32 bits) and awareness (lo 32 bits) draws of shop s >= 1
    OUT_BASE=64,      # slot OUT_BASE + i: outsider i's ln-score normal (i < 32)
)

# order uids (rev 2, D60): every order-level draw (SHIP, AFTERSALE, RECHOICE) is keyed by the order's PURCHASE day and its
# uid, never by a daily counter, so one extra order in a twin does not shift any other order's draws.
ORDER_KIND = dict(new=0, repeat=1, wait=2)


def order_uid(kind, base_id, occ_no=0):
    """uint64 uid: kind (2 bits) << 61 | occ_no (8 bits) << 53 | base_id (< 2^53: a shopper id, or our customer's cid).
    kind 'new' (base = shopper id), 'repeat' (base = cid, occ_no = occasion number within the day), 'wait' (base =
    the waiting shopper id / cid).  Vectorised over base_id / occ_no arrays."""
    k = np.uint64(ORDER_KIND[kind] if isinstance(kind, str) else int(kind))
    return (k << np.uint64(61)) | (np.asarray(occ_no, dtype=np.uint64) << np.uint64(53)) \
        | (np.asarray(base_id, dtype=np.uint64) & np.uint64((1 << 53) - 1))


def public_order_id(day, uid):
    """DA-2 (audit) / D60: the PUBLIC order id of an order placed on `day` with D60 uid -- the splitmix hash of the uid
    keyed by the purchase day.  order_uid is unique within a purchase day only (repeat / wait uids reuse the cid with a
    per-day occasion number); the hash is a bijection of the uid for a fixed day (distinct ids within a day) and makes
    ids of different days distinct with probability 1 - O(n^2 2^-64).  Vectorised; returns uint64."""
    return _h64(np.asarray(uid, dtype=np.uint64), _key(0x0D60, int(day) + DAY_OFFSET))


def po_key(ci, j, n):
    """entity of PO-level draws (PRODUCTION, LOT_QUALITY): (ci, j, n-th PO of our firm for item j) -- stable across twins
    that place the same POs on an item (D60)."""
    return (int(ci), int(j), int(n))


def stream_key(world_seed, run_seed, day, purpose, *entity):
    """64-bit key of one runtime stream (frozen scheme).  Purposes of world scope ignore run_seed.

    world_seed, run_seed: int; day: int (may be negative); purpose: Purpose; entity: ints.  Returns int."""
    rs = WORLD_SCOPE if Purpose(purpose) in WORLD_PURPOSES else int(run_seed)
    return _key(int(world_seed), rs & 0xFFFFFFFF, int(day) + DAY_OFFSET, int(purpose), *[int(e) for e in entity])


def uniforms(key, ids):
    """U[0,1) per id for one stream key: _u53(_h64(ids, key)).  ids: uint64-castable array.  Returns float64 array."""
    return _u53(_h64(np.asarray(ids, dtype=np.uint64), key))


def hashes(key, ids):
    """raw uint64 hashes (use _u16(h, k) / _u32hi / _u32lo to get several uniforms per hash)."""
    return _h64(np.asarray(ids, dtype=np.uint64), key)


def gen(world_seed, family, *parts):
    """world-generation generator np.random.default_rng([world_seed, WG[family], *parts]) (parts, e.g. ci, are separate
    seed-sequence elements)."""
    return np.random.default_rng([int(world_seed), WG[family]] + [int(p) for p in parts])


def shopper_ids(t, ci, k, g, n, stream=0):
    """uint64 ids of the n new shoppers of (category ci, subcategory k, region g) on day t (DESIGN.md 1.4).
    stream 0 = thinning candidates (N_cand, D58), 1 = the rest (never materialised; reserved).  Local index < 2^27."""
    base = ((np.uint64(int(t) + DAY_OFFSET) * np.uint64(64) + np.uint64(ci * 16 + k)) << np.uint64(30)) \
        | (np.uint64(g) << np.uint64(28)) | (np.uint64(stream) << np.uint64(27))
    return base + np.arange(int(n), dtype=np.uint64)


# ------------------------------------------------------------------------------------------------ calendar (D1)
def doy(t):
    """day of year 0..364 of day t (t may be negative; warm-up day -1 is doy 364)."""
    return int(t) % 365


def year_of(t):
    """simulated year: day 0..364 -> 1, warm-up days -> 0."""
    return int(t) // 365 + 1


def weekday(t):
    """0 = Monday (INVENTED weekday0 = 0)."""
    return (INVENTED['weekday0'] + int(t)) % 7


def month_of(t):
    """calendar month 0..11 of day t."""
    return int(MONTH_OF_DOY[doy(t)])


MONTH_START_DOY = tuple(int(x) for x in np.r_[0, np.cumsum(np.asarray(MONTH_DAYS))[:-1]])   # doy of each month's 1st


def year_start(year):
    """absolute day of 1 January of simulated `year` (year 1 -> 0, year 0 (warm-up) -> -365)."""
    return (int(year) - 1) * 365


def days_in_month(t):
    """length of day t's calendar month (365-day calendar: February has 28 days)."""
    return int(MONTH_DAYS[month_of(t)])


def month_start(t):
    """first day (absolute) of day t's calendar month."""
    t = int(t)
    return t - (doy(t) - MONTH_START_DOY[month_of(t)])


def month_index(t):
    """running month number (year_of(t) - 1) * 12 + month_of(t); used for monthly keys (quotes, RFQ caps, bias)."""
    return (year_of(t) - 1) * 12 + month_of(t)


def is_first_of_month(t):
    return doy(t) in _FIRST_DOYS


_FIRST_DOYS = frozenset(MONTH_START_DOY)


def _nth_weekday(year, month, wd, n):
    """absolute day of the n-th weekday `wd` (0 = Monday) of `month` (0..11); n = -1: the last one."""
    if n > 0:
        d = year_start(year) + MONTH_START_DOY[month]
        return d + (wd - weekday(d)) % 7 + 7 * (n - 1)
    d = year_start(year) + MONTH_START_DOY[month] + int(MONTH_DAYS[month]) - 1
    return d - (weekday(d) - wd) % 7


def _fixed(year, month, dom):
    """observed day of a fixed-date holiday: Saturday -> Friday before, Sunday -> Monday after (MODULE_INVENTED)."""
    d = year_start(year) + MONTH_START_DOY[month] + dom - 1
    w = weekday(d)
    return d - 1 if w == 5 else d + 1 if w == 6 else d


_HOLIDAY_RULES = dict(
    new_year=lambda y: _fixed(y, 0, 1), mlk=lambda y: _nth_weekday(y, 0, 0, 3),
    presidents=lambda y: _nth_weekday(y, 1, 0, 3), memorial=lambda y: _nth_weekday(y, 4, 0, -1),
    juneteenth=lambda y: _fixed(y, 5, 19), independence=lambda y: _fixed(y, 6, 4),
    labor=lambda y: _nth_weekday(y, 8, 0, 1), columbus=lambda y: _nth_weekday(y, 9, 0, 2),
    veterans=lambda y: _fixed(y, 10, 11), thanksgiving=lambda y: _nth_weekday(y, 10, 3, 4),
    christmas=lambda y: _fixed(y, 11, 25))


@functools.lru_cache(maxsize=None)
def _holidays(year):
    return frozenset(int(_HOLIDAY_RULES[name](year)) for name in INVENTED['federal_holidays'])


def federal_holidays(year):
    """set of absolute days that are US federal holidays in simulated `year` (rules of INVENTED federal_holidays on the
    365-day calendar with weekday0; observed-day shifts for Saturday/Sunday holidays).  s6 payouts.

    Returns a frozenset (pure function of `year`, cached).  A New Year's Day on a Saturday is observed on 31 December of
    the previous simulated year, so that day is in federal_holidays(year) although it lies before year_start(year)."""
    return _holidays(int(year))


def is_business_day(t):
    """Monday-Friday and not a federal holiday."""
    t = int(t)
    if weekday(t) >= 5:
        return False
    y = year_of(t)
    return t not in _holidays(y) and t not in _holidays(y + 1)


def add_business_days(t, n):
    """the n-th business day after day t (a non-business t counts from the next business day, D25)."""
    d = int(t)
    while not is_business_day(d):
        d += 1
    for _ in range(int(n)):
        d += 1
        while not is_business_day(d):
            d += 1
    return d


def first_of_months(d0, d1):
    """absolute days in [d0, d1) that are the first day of a calendar month (subscription billing, D24)."""
    d0, d1 = int(d0), int(d1)
    if d1 <= d0:
        return []
    out = []
    for y in range(year_of(d0), year_of(d1 - 1) + 1):
        for s in MONTH_START_DOY:
            d = year_start(y) + s
            if d0 <= d < d1:
                out.append(d)
    return out
