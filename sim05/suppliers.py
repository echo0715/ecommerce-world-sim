"""sim05.suppliers -- s9.0 supplier pools (world generation), m_n, tier prices, offline theta_med / kappa_med
(owner WP3 in rev 2; was WP2).  Runtime behaviour (replies, quotes, negotiation, samples, production) is in
procurement.py (also WP3).  Interfaces frozen (rev 2).

Pool of one offered reserve template j (s9.0):
  n = 3 + Poisson(3); kind factory 0.6 / trader 0.4 (price x 1.15); certified 0.35; years U(1, 15); eps_u ~ N(0, 0.20^2)
  c0_u = (c0_j / m_n) exp(eps_u) (x 1.15 trader) = the custom quote at the tier containing the rival quantity q_r,j
  theta_u ~ LN(ln theta_med, 0.9^2) x 1.3 textile, ln theta -= 0.5 eps_u, x 0.8 certified
  tiers: 3 (p 0.6): Q = MOQ x {1, 5 or 10, U{20..100}}; 4: Q = MOQ x {1, 5, 10, U{20..100}} (D79); rounded to
         50/100/500/1,000; MOQ = the TEMPLATE's custom / spot MOQ (items.custom_moq / spot_moq, D71)
         P_l = P_1 max(0.4, 1 - kappa ln(Q_l / MOQ)), kappa ~ LN(ln kappa_med, 0.8^2) clipped to [0.01, 0.30]
  floor_frac U(0.85, 0.95); patience U{2..4}; fraud 2 % (half never ship, half ship wrong goods, D91); Guaranteed spot
  listing 20 %; after-sample raise 10 % x U(3, 10 %); c0_u sits on the tier containing q_r,j (D71)
  spot quote = 1.2 x custom tier price at the same quantity, spot MOQ / custom MOQ / lead bases from INVENTED (D15)

Supplier ids are world-unique: supplier_id(ci, u) = ci * SUPPLIER_ID_BASE + u (u = row of the category's SupplierTable);
platform_listings(world, sub_code) builds the public listing rows with these ids (for sim.SimView.platform_listings).

Offline constants (world-independent, DESIGN 3.4) are computed once by build_offline() and stored in OFFLINE_FILE;
load_offline() reads it (building it if missing).
"""
import functools
import json
import math
import os

import numpy as np

from . import common as C
from . import state as S
from .constants import CATS, CAT_ID, INVENTED, SPEC, W_DEM

MODULE_INVENTED = {
    'tier_round_rule': ('step 50 below 1,000 units, 100 below 5,000, 500 below 20,000, else 1,000; first break = MOQ '
                        'unrounded; a rounded break that does not exceed the previous one is moved up by one step',
                        's9.0 says "rounded to 50/100/500/1,000" without saying which step applies where'),
    'calib_moq_population': ('custom MOQs of the kappa_med calibration drawn LogU over INVENTED custom_moq of a '
                             'uniformly drawn subcategory, rounded to 10 (D71 rule)',
                             's9.0 calibrates the median first/last tier ratio but gives no MOQ population'),
    'calib_lot_mix': ('lots 500 / 1,000 / 2,000 weighted equally for theta_med and the accepted-lot mean',
                      's9.0 "500-2,000 件的批次" gives the range only'),
    'theta_batch_cap': (1.0, 'a lot defect rate theta_u x LN(0, 0.3^2) is capped at 1 (s9.0 silent)'),
    'lead_spot_base': ('every supplier uses SPEC lt_base spot = 7 days; custom base = lt_base[INVENTED lead_class[sub]]',
                       's9.0 gives one base per product class, no per-supplier variation'),
    'list_range': ('public listing range list_lo = last custom tier price, list_hi = spot price at the spot MOQ '
                   '(1.2 x P_1), both at fob_index 1',
                   's17 / D47 make the listing price range public but do not define it'),
    'spot_below_custom_moq': ('a spot quote for a quantity below the custom MOQ = 1.2 x the first custom tier price '
                              '(no extrapolation of the tier formula below the MOQ)',
                              's9.0 "1.2 x the custom price at the same quantity" is undefined below the custom MOQ'),
    'price_rounding': ('tier prices rounded to whole cents', 's9.0 silent'),
    'theta_def_rival_mix': ('category theta_def_rival = W_DEM-weighted mix of the non-textile and textile accepted-lot '
                            'means by the textile subcategories of the category (INVENTED textile_subs)',
                            'D67 defines one "random supplier" mean; textiles carry theta x 1.3'),
    'supplier_id_base': (1000000, 'world-unique supplier ids = ci * 1,000,000 + row (interface needs world-unique ids)'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.0: supplier traits do not vary with years on the platform or certification beyond the stated theta x 0.8 and '
    'reply probability (the spec gives no other effect).',
]
MODULE_SPEC_NOTES = [
    'D71 (audit S12): generate_pools requires items.custom_moq, spot_moq >= 1 and a finite q_r >= 1 for every offered '
    'template and raises otherwise (the rev-1 code silently used custom MOQ 100 / spot MOQ 1 / q_r = MOQ).',
    's9.0: m_n is simulated once for n = 1..30 with running minima over one draw of 30 columns (so m_n is monotone in '
    'n); values match the s9.0 reference 0.90 / 0.82 / 0.77 within 0.01.',
    's9.0 / D67: theta_accepted_mean in OFFLINE_FILE is the non-textile value; the textile value is stored next to it '
    '(theta_accepted_by_class) and theta_def_rival_for(c) mixes the two per category.',
    's9.0: theta_med is fitted by least squares over the two class gaps (toys / non-textile 30 %, textile 40 %) at '
    'fixed common random numbers; kappa_med by bisection on the median first/last tier ratio.',
]

OFFLINE_FILE = 'offline_calibration.json'     # in sim05/: {'theta_med', 'kappa_med', 'm_n': {n: value},
                                              #  'theta_accepted_mean' (D67), diag}
_HERE = os.path.dirname(os.path.abspath(__file__))
SUPPLIER_ID_BASE = 1000000
M_N_MAX = 30
LB_KG = 0.45359237


# ------------------------------------------------------------------------------------------------ ids and rows
def supplier_id(ci, u):
    """world-unique supplier id of row u of category ci's SupplierTable."""
    return int(ci) * SUPPLIER_ID_BASE + int(u)


def split_supplier_id(sid):
    """-> (ci, u)."""
    sid = int(sid)
    return sid // SUPPLIER_ID_BASE, sid % SUPPLIER_ID_BASE


def supplier_row(table, u):
    """plain dict of one supplier row (for price_at and the procurement runtime)."""
    nt = int(table.n_tiers[u])
    return dict(u=int(u), item=int(table.item[u]), n_tiers=nt, tier_q=[int(x) for x in table.tier_q[u, :nt]],
                tier_price=[float(x) for x in table.tier_price[u, :nt]], custom_moq=int(table.custom_moq[u]),
                spot_moq=int(table.spot_moq[u]), kappa=float(table.kappa[u]))


# ------------------------------------------------------------------------------------------------ m_n
def _m_n_table(nmax=M_N_MAX, n_sim=400000, seed=20261124, chunk=50000):
    """m_n for n = 1..nmax from one draw of nmax columns (running minimum): monotone in n."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(nmax)
    done = 0
    while done < n_sim:
        m = min(chunk, n_sim - done)
        e = rng.normal(0.0, SPEC['sd_eps_u'], (m, nmax))
        tr = rng.random((m, nmax)) < 1.0 - SPEC['p_factory']
        f = np.exp(e) * np.where(tr, SPEC['trader_mult'], 1.0)
        acc += np.minimum.accumulate(f, axis=1).sum(axis=0)
        done += m
    return acc / n_sim


def m_n(n, n_sim=400000, seed=20261124):
    """s9.0: E[min_u exp(eps_u) 1.15^trader] over a pool of n (simulated once, cached in OFFLINE_FILE for n = 1..30;
    spec reference 0.90 / 0.82 / 0.77 for n = 3 / 6 / 10)."""
    n = int(n)
    if n < 1:
        raise ValueError('pool size >= 1')
    if n_sim == 400000 and seed == 20261124 and n <= M_N_MAX:
        off = _offline_cached()
        if off is not None and str(n) in off.get('m_n', {}):
            return float(off['m_n'][str(n)])
        return float(_m_n_table_cached(M_N_MAX, n_sim, seed)[n - 1])
    return float(_m_n_table(max(n, 1), n_sim, seed)[n - 1])


@functools.lru_cache(maxsize=4)
def _m_n_table_cached(nmax, n_sim, seed):
    return tuple(_m_n_table(nmax, n_sim, seed).tolist())


# ------------------------------------------------------------------------------------------------ tiers
def _round_break(q):
    q = float(q)
    step = 50 if q < 1000 else 100 if q < 5000 else 500 if q < 20000 else 1000
    return max(step, int(round(q / step)) * step), step


def tier_breaks(moq, n_tiers, rng):
    """break quantities [n_tiers] (s9.0 rounding rule)."""
    moq = int(max(1, moq))
    if int(n_tiers) == 3:
        mult = [1, 5 if rng.random() < 0.5 else 10, int(rng.integers(20, 101))]
    else:
        mult = [1, 5, 10, int(rng.integers(20, 101))]
    out = [moq]
    for k in mult[1:]:
        q, step = _round_break(moq * k)
        if q <= out[-1]:
            q = out[-1] + step
        out.append(int(q))
    return np.array(out, dtype=np.int64)


def _tier_breaks_vec(moq, top_mult, mid_mult, four):
    """vectorised tier_breaks for the offline calibration: returns the LAST break [M]."""
    moq = np.asarray(moq, float)

    def rnd(q, prev):
        step = np.where(q < 1000, 50, np.where(q < 5000, 100, np.where(q < 20000, 500, 1000)))
        r = np.maximum(step, np.round(q / step) * step)
        return np.where(r <= prev, prev + step, r)

    b2 = rnd(moq * np.where(four, 5, mid_mult), moq)
    b3 = rnd(moq * np.where(four, 10, top_mult), b2)
    b4 = rnd(moq * top_mult, b3)
    return np.where(four, b4, b3)


def tier_prices(P1, breaks, moq, kappa):
    """P_l = P_1 max(0.4, 1 - kappa ln(Q_l / MOQ))."""
    b = np.asarray(breaks, float)
    return float(P1) * np.maximum(SPEC['tier_floor'], 1.0 - float(kappa) * np.log(b / float(moq)))


def tier_index(breaks, qty):
    """index of the tier containing qty (largest l with Q_l <= qty); -1 below the first break."""
    b = np.asarray(breaks)
    return int(np.searchsorted(b, qty, side='right')) - 1


def spot_tiers(custom_q, custom_p, custom_moq, spot_moq):
    """spot ladder (D15): breaks = spot MOQ + the custom breaks above it; price = 1.2 x custom tier price at the same
    quantity (1.2 x P_1 below the custom MOQ, INVENTED spot_below_custom_moq)."""
    m = SPEC['spot_price_mult']
    qs = [int(spot_moq)] + [int(q) for q in custom_q if q > spot_moq]
    ps = []
    for q in qs:
        li = tier_index(custom_q, max(q, custom_moq))
        ps.append(m * float(custom_p[max(li, 0)]))
    return qs, ps


def price_at(sup_row, qty, kind='custom', fob=1.0):
    """unit price of a supplier row for an order of qty (tier containing qty; spot = 1.2 x), None below the MOQ.

    sup_row: dict from supplier_row(table, u) (or any mapping with tier_q, tier_price, custom_moq, spot_moq);
    fob: FOB index multiplier (D14)."""
    qy = int(qty)
    cq, cp = list(sup_row['tier_q']), list(sup_row['tier_price'])
    if kind == 'custom':
        if qy < int(sup_row['custom_moq']):
            return None
        return float(cp[tier_index(cq, qy)]) * float(fob)
    if kind == 'spot':
        if qy < int(sup_row['spot_moq']):
            return None
        qs, ps = spot_tiers(cq, cp, int(sup_row['custom_moq']), int(sup_row['spot_moq']))
        return float(ps[tier_index(qs, qy)]) * float(fob)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ lot quality
def _binom_sf(ac, n, p):
    from scipy.stats import binom
    return binom.sf(ac, n, np.clip(p, 0.0, 1.0))


def lot_reject_rate(theta, lot, n_draws=None):
    """ISO 2859-1 level II AQL 2.5 rejection probability of a lot of size `lot` with defect rate theta (binomial
    acceptance on the plan of common.iso_plan).  n_draws: if given, a Monte-Carlo estimate with that many lots
    (fixed seed) instead of the exact binomial tail."""
    n, ac = C.iso_plan(int(lot))
    th = np.asarray(theta, float)
    if n_draws is None:
        r = _binom_sf(ac, n, th)
        return float(r) if np.ndim(r) == 0 else r
    rng = np.random.default_rng(12345)
    x = rng.binomial(n, np.clip(np.broadcast_to(th, (int(n_draws),) + th.shape), 0, 1))
    return (x > ac).mean(axis=0)


def _random_supplier_theta(theta_med, M, rng, textile):
    eps = rng.normal(0.0, SPEC['sd_eps_u'], M)
    z = rng.normal(size=M)
    cert = rng.random(M) < SPEC['p_certified']
    zb = rng.normal(size=M)
    th_u = np.exp(math.log(theta_med) + SPEC['theta_sd'] * z - SPEC['theta_eps'] * eps)
    if textile:
        th_u = th_u * SPEC['theta_textile']
    th_u = np.where(cert, th_u * SPEC['theta_cert'], th_u)
    return np.minimum(th_u * np.exp(SPEC['theta_batch_sd'] * zb), 1.0)


def _crn_theta_parts(M, rng):
    """common random numbers of the random-supplier batch defect rate: theta_batch = theta_med x exp(lnfac)."""
    eps = rng.normal(0.0, SPEC['sd_eps_u'], M)
    z = rng.normal(size=M)
    cert = rng.random(M) < SPEC['p_certified']
    zb = rng.normal(size=M)
    return SPEC['theta_sd'] * z - SPEC['theta_eps'] * eps + np.where(cert, math.log(SPEC['theta_cert']), 0.0) \
        + SPEC['theta_batch_sd'] * zb


def _reject_rates(theta_med, lnfac, lots):
    """(non-textile, textile) rejection rates averaged over the lot sizes (equal weights)."""
    out = []
    for mult in (1.0, SPEC['theta_textile']):
        th = np.minimum(theta_med * mult * np.exp(lnfac), 1.0)
        r = np.mean([_binom_sf(C.iso_plan(L)[1], C.iso_plan(L)[0], th).mean() for L in lots])
        out.append(float(r))
    return out


def calibrate_theta_med(targets=(0.30, 0.40), lots=(500, 1000, 2000), seed=1, M=200000, write=True):
    """s9.0 / s11.3: theta_med such that a random supplier's random lot is rejected 30 % (non-textile) / 40 % (textile);
    single parameter, least squares over the two gaps; writes OFFLINE_FILE (write=True: theta_med and the accepted-lot
    means that depend on it are updated together; build_offline() passes write=False and writes the whole file).
    Returns dict(theta_med, achieved)."""
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng([int(seed), 9001])
    lnfac = _crn_theta_parts(int(M), rng)

    def obj(lt):
        r = _reject_rates(math.exp(lt), lnfac, lots)
        return (r[0] - targets[0]) ** 2 + (r[1] - targets[1]) ** 2

    res = minimize_scalar(obj, bounds=(math.log(0.005), math.log(0.2)), method='bounded',
                          options=dict(xatol=1e-6, maxiter=200))
    th = float(math.exp(res.x))
    ach = _reject_rates(th, lnfac, lots)
    by_lot = {str(L): [float(_binom_sf(C.iso_plan(L)[1], C.iso_plan(L)[0],
                                       np.minimum(th * m * np.exp(lnfac), 1.0)).mean()) for m in (1.0, SPEC['theta_textile'])]
              for L in lots}
    out = dict(theta_med=th, achieved=dict(nontextile=ach[0], textile=ach[1]), by_lot=by_lot, targets=list(targets),
               evals=int(res.nfev))
    if write:
        off = load_offline(build_if_missing=False)
        if off is None:
            build_offline(write=True)
        else:
            acc = accepted_lot_mean_theta(th)
            off.update(theta_med=th, theta_accepted_mean=acc['nontextile'], theta_accepted_by_class=acc)
            off.setdefault('diag', {})['theta'] = out
            _write_offline(off)
    return out


def accepted_lot_mean_theta(theta_med, lots=(500, 1000, 2000), seed=3, M=200000):
    """D67: mean lot defect rate of ISO-accepted lots of a random supplier (non-textile and textile) -- the rivals'
    per-order defect probability theta_def_rival (written to OFFLINE_FILE by build_offline).
    Returns dict(nontextile, textile)."""
    rng = np.random.default_rng([int(seed), 9003])
    lnfac = _crn_theta_parts(int(M), rng)
    out = {}
    for name, mult in (('nontextile', 1.0), ('textile', SPEC['theta_textile'])):
        th = np.minimum(theta_med * mult * np.exp(lnfac), 1.0)
        num = den = 0.0
        for L in lots:
            n, ac = C.iso_plan(int(L))
            acc = 1.0 - _binom_sf(ac, n, th)
            num += float((th * acc).sum())
            den += float(acc.sum())
        out[name] = num / den
    return out


def calibrate_kappa_med(target=1.55, seed=2, M=200000):
    """kappa_med such that the median first-tier / last-tier ratio is 1.55 (centre of 1.4-1.7).
    Returns dict(kappa_med, achieved, share_in_accept)."""
    rng = np.random.default_rng([int(seed), 9002])
    codes = [s for c in CATS for s in C.SUBS_OF[c]]
    sub = rng.integers(0, len(codes), M)
    lo = np.array([INVENTED['custom_moq'][codes[i]][0] for i in sub], float)
    hi = np.array([INVENTED['custom_moq'][codes[i]][1] for i in sub], float)
    moq = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    moq = np.where(moq < 10, np.round(moq), np.round(moq / 10.0) * 10.0)
    moq = np.clip(moq, lo, hi)
    four = rng.random(M) >= SPEC['tiers_p3']
    mid = np.where(rng.random(M) < 0.5, 5, 10)
    top = rng.integers(SPEC['tier_top'][0], SPEC['tier_top'][1] + 1, M)
    last = _tier_breaks_vec(moq, top, mid, four)
    L = np.log(last / moq)
    z = rng.normal(size=M)
    lo_k, hi_k = SPEC['kappa_clip']

    def ratios(km):
        k = np.clip(np.exp(math.log(km) + SPEC['kappa_sd'] * z), lo_k, hi_k)
        return 1.0 / np.maximum(SPEC['tier_floor'], 1.0 - k * L)

    a, b = 0.005, 0.30
    for _ in range(80):
        mid_k = 0.5 * (a + b)
        if np.median(ratios(mid_k)) < target:
            a = mid_k
        else:
            b = mid_k
    km = 0.5 * (a + b)
    r = ratios(km)
    acc = SPEC['tier_ratio_accept']
    return dict(kappa_med=float(km), achieved=float(np.median(r)),
                share_in_accept=float(((r >= acc[0] - 1e-9) & (r <= acc[1] + 1e-9)).mean()))


# ------------------------------------------------------------------------------------------------ offline file
def _offline_path(path=None):
    return path or os.path.join(_HERE, OFFLINE_FILE)


def _write_offline(d, path=None):
    p = _offline_path(path)
    tmp = p + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=1, sort_keys=True)
    os.replace(tmp, p)
    _offline_cached.cache_clear()


def build_offline(write=True, path=None):
    """compute every world-independent constant of DESIGN 3.4 and (write=True) store them in OFFLINE_FILE.
    Deterministic (fixed seeds); takes about 3 s."""
    mn = _m_n_table(M_N_MAX)
    th = calibrate_theta_med(write=False)
    acc = accepted_lot_mean_theta(th['theta_med'])
    km = calibrate_kappa_med()
    d = dict(version='sim05-wp3-1', theta_med=th['theta_med'], kappa_med=km['kappa_med'],
             m_n={str(i + 1): float(v) for i, v in enumerate(mn)},
             theta_accepted_mean=acc['nontextile'], theta_accepted_by_class=acc,
             diag=dict(theta=th, kappa=km, m_n_spec={str(k): v for k, v in SPEC['m_n_spec'].items()}))
    if write:
        _write_offline(d, path)
    return d


def load_offline(path=None, build_if_missing=True):
    """dict of OFFLINE_FILE (m_n keys are strings '1'..'30').  Builds and writes it if missing (build_if_missing)."""
    p = _offline_path(path)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    if not build_if_missing:
        return None
    return build_offline(write=True, path=path)


@functools.lru_cache(maxsize=1)
def _offline_cached():
    p = _offline_path()
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def theta_def_rival_for(c, offline=None):
    """D67: the rivals' per-order defect probability of category c (W_DEM-weighted textile mix of the accepted-lot
    means)."""
    off = offline or load_offline()
    byc = off.get('theta_accepted_by_class') or dict(nontextile=off['theta_accepted_mean'],
                                                     textile=off['theta_accepted_mean'] * SPEC['theta_textile'])
    wt = sum(w for s, w in W_DEM[c].items() if s in INVENTED['textile_subs'])
    return float((1 - wt) * byc['nontextile'] + wt * byc['textile'])


# ------------------------------------------------------------------------------------------------ pools
def _check_d71(c, items, js):
    """audit S12: the D71 template fields must be filled for every offered template (catalogue.draw_template_moq,
    calibrate.solve_c0); a missing or unfilled field raises instead of being replaced by a silent default."""
    for name in ('custom_moq', 'spot_moq', 'q_r'):
        if getattr(items, name, None) is None:
            raise ValueError('generate_pools(%s): items.%s is missing (D71)' % (c, name))
    if not len(js):
        return
    cm = np.asarray(items.custom_moq)[js]
    sm = np.asarray(items.spot_moq)[js]
    qr = np.asarray(items.q_r, float)[js]
    bad = [(name, int(js[k])) for name, ok in (('custom_moq', cm >= 1), ('spot_moq', sm >= 1),
                                               ('q_r', np.isfinite(qr) & (qr >= 1)))
           for k in np.flatnonzero(~ok)[:1]]
    if bad:
        raise ValueError('generate_pools(%s): D71 field %s not filled for offered template %d' % ((c,) + bad[0]))


def generate_pools(seed, c, items, offline=None):
    """state.SupplierTable for the offered reserve templates of category c.

    items: state.ItemStatic with c0, q_r, custom_moq, spot_moq filled (q_r sets the tier that carries c0_u, D71);
    offline: dict from OFFLINE_FILE.  Every supplier of a template uses the template's MOQs.  Also fills public listing
    ranges (list_lo / list_hi), reply_p and the fraud kind (D91).

    One generator per template (common.gen(seed, 'suppliers', ci, j)), so a template's pool never depends on which other
    templates are offered."""
    off = offline or load_offline()
    ci = CAT_ID[c]
    theta_med = float(off['theta_med'])
    kappa_med = float(off['kappa_med'])
    mn_tab = {int(k): float(v) for k, v in off['m_n'].items()}
    codes = C.SUBS_OF[c]
    js = np.flatnonzero((np.asarray(items.owner) == -1) & np.asarray(items.offered, bool)
                        & np.isfinite(items.c0) & (np.asarray(items.c0) > 0))
    _check_d71(c, items, js)
    rows = []
    for j in js.tolist():
        rng = C.gen(seed, 'suppliers', ci, j)
        n = SPEC['pool_base'] + int(rng.poisson(SPEC['pool_poisson']))
        mn = mn_tab.get(n) if n in mn_tab else m_n(n)
        code = codes[int(items.sub[j])]
        cmoq, smoq, qr = int(items.custom_moq[j]), int(items.spot_moq[j]), float(items.q_r[j])
        qr = max(qr, cmoq)
        textile = bool(items.textile[j])
        lead_custom = float(SPEC['lt_base'][INVENTED['lead_class'][code]])
        for _ in range(n):
            trader = rng.random() < 1.0 - SPEC['p_factory']
            cert = rng.random() < SPEC['p_certified']
            years = rng.uniform(*SPEC['years'])
            eps = rng.normal(0.0, SPEC['sd_eps_u'])
            c0u = float(items.c0[j]) / mn * math.exp(eps) * (SPEC['trader_mult'] if trader else 1.0)
            th = math.exp(math.log(theta_med) + SPEC['theta_sd'] * rng.normal() - SPEC['theta_eps'] * eps)
            th *= SPEC['theta_textile'] if textile else 1.0
            th *= SPEC['theta_cert'] if cert else 1.0
            nt = 3 if rng.random() < SPEC['tiers_p3'] else 4
            br = tier_breaks(cmoq, nt, rng)
            kap = float(np.clip(math.exp(math.log(kappa_med) + SPEC['kappa_sd'] * rng.normal()), *SPEC['kappa_clip']))
            li = max(tier_index(br, qr), 0)
            fac = max(SPEC['tier_floor'], 1.0 - kap * math.log(br[li] / cmoq))
            pr = np.round(tier_prices(c0u / fac, br, cmoq, kap), 2)
            pr = np.maximum(pr, 0.01)
            floor_frac = rng.uniform(*SPEC['floor_frac'])
            patience = int(rng.integers(SPEC['patience'][0], SPEC['patience'][1] + 1))
            fraud = rng.random() < SPEC['fraud_p']
            fk = (1 if rng.random() < INVENTED['fraud_never_ship_share'] else 2) if fraud else 0
            guaranteed = rng.random() < SPEC['guaranteed_share']
            raise_frac = rng.uniform(*SPEC['raise_size']) if rng.random() < SPEC['raise_p'] else 0.0
            rows.append(dict(item=j, kind=int(trader), certified=cert, years=years, eps=eps, c0_u=c0u, n_tiers=nt,
                             tier_q=br, tier_price=pr, kappa=kap, theta_u=th, floor_frac=floor_frac, patience=patience,
                             fraud=fraud, fraud_kind=fk, spot_moq=smoq, custom_moq=cmoq,
                             lead_spot=float(SPEC['lt_base']['spot']), lead_custom=lead_custom, guaranteed=guaranteed,
                             raise_frac=raise_frac,
                             reply_p=SPEC['reply_p_cert'] if cert else SPEC['reply_p_other'],
                             list_lo=float(pr[-1]), list_hi=round(SPEC['spot_price_mult'] * float(pr[0]), 2)))
    U = len(rows)
    t = S.SupplierTable.alloc(U)
    for u, r in enumerate(rows):
        t.item[u] = r['item']
        t.kind[u] = r['kind']
        t.certified[u] = r['certified']
        t.years[u] = r['years']
        t.eps[u] = r['eps']
        t.c0_u[u] = r['c0_u']
        t.n_tiers[u] = r['n_tiers']
        t.tier_q[u, :r['n_tiers']] = r['tier_q']
        t.tier_price[u, :r['n_tiers']] = r['tier_price']
        t.kappa[u] = r['kappa']
        t.theta_u[u] = r['theta_u']
        t.floor_frac[u] = r['floor_frac']
        t.patience[u] = r['patience']
        t.fraud[u] = r['fraud']
        t.fraud_kind[u] = r['fraud_kind']
        t.spot_moq[u] = r['spot_moq']
        t.custom_moq[u] = r['custom_moq']
        t.lead_spot[u] = r['lead_spot']
        t.lead_custom[u] = r['lead_custom']
        t.guaranteed[u] = r['guaranteed']
        t.raise_frac[u] = r['raise_frac']
        t.reply_p[u] = r['reply_p']
        t.list_lo[u] = r['list_lo']
        t.list_hi[u] = r['list_hi']
    return t


# ------------------------------------------------------------------------------------------------ public listings
def reply_tag(p):
    """public reply-rate tag derived from reply_p (s17 platform page)."""
    return 'high' if p >= 0.8 else 'mid' if p >= 0.6 else 'low'


def platform_listings(world, sub_code):
    """procurement-platform listings of a subcategory in the SimViewProtocol.platform_listings format, with world-unique
    supplier ids; only offered reserve templates with a pool; sorted by list_rank (D54).  No latent trait."""
    c, k = C.SUB_INDEX[sub_code]
    cw = world.cats[c]
    it, sp = cw.items, cw.suppliers
    if sp is None:
        return []
    ci = CAT_ID[c]
    by_item = {}
    for u in range(sp.U):
        by_item.setdefault(int(sp.item[u]), []).append(u)
    out = []
    for j in np.flatnonzero((it.owner == -1) & it.offered & (it.sub == k)).tolist():
        rows = by_item.get(j, [])
        if not rows:
            continue
        out.append(dict(tid=str(it.tid[j]), name=it.name[j], weight_lb=float(it.weight_lb[j]),
                        dims_in3=float(it.vol_in3[j]), hts=it.hts[j], duty0=float(it.duty0[j]),
                        channel='AB' if it.two_channel[j] else 'A', list_rank=int(it.list_rank[j]),
                        moq_spot=int(it.spot_moq[j]) if it.spot_moq is not None else int(sp.spot_moq[rows[0]]),
                        moq_custom=int(it.custom_moq[j]) if it.custom_moq is not None else int(sp.custom_moq[rows[0]]),
                        suppliers=[dict(supplier_id=supplier_id(ci, u), kind=int(sp.kind[u]),
                                        certified=bool(sp.certified[u]), years=round(float(sp.years[u]), 1),
                                        price_lo=float(sp.list_lo[u]), price_hi=float(sp.list_hi[u]),
                                        reply_tag=reply_tag(float(sp.reply_p[u])), guaranteed=bool(sp.guaranteed[u]))
                                   for u in rows]))
    return sorted(out, key=lambda d: d['list_rank'])


# ------------------------------------------------------------------------------------------------ pool diagnostics
def pool_tier_ratios(table):
    """R65: first-tier / last-tier custom price ratio of every supplier."""
    nt = np.asarray(table.n_tiers, int)
    last = table.tier_price[np.arange(table.U), nt - 1]
    return table.tier_price[:, 0] / last


def pool_rejection_rates(table, items, lots=(500, 1000, 2000), seed=0, n_lots=20000):
    """R64: rejection rate of simulated lots (random supplier of the pool, random lot size, batch noise
    LN(0, 0.3^2)) at ISO 2859-1 II AQL 2.5, split non-textile / textile.  Returns dict(nontextile, textile, n)."""
    rng = np.random.default_rng([int(seed), 64])
    tex = np.asarray(items.textile, bool)[table.item]
    out = {}
    for name, mask in (('nontextile', ~tex), ('textile', tex)):
        idx = np.flatnonzero(mask)
        if not len(idx):
            out[name] = float('nan')
            continue
        u = idx[rng.integers(0, len(idx), n_lots)]
        th = np.minimum(table.theta_u[u] * np.exp(SPEC['theta_batch_sd'] * rng.normal(size=n_lots)), 1.0)
        L = np.asarray(lots)[rng.integers(0, len(lots), n_lots)]
        rej = np.zeros(n_lots)
        for lot in lots:
            m = L == lot
            n, ac = C.iso_plan(int(lot))
            rej[m] = _binom_sf(ac, n, th[m])
        out[name] = float(rej.mean())
    out['n'] = int(n_lots)
    return out
