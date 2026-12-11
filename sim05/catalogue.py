"""sim05.catalogue -- block A of s11.3: targets, rival shops, assortments, items, costs, elasticities (owner WP2).

Spec: s1 (Rev_s, R, conv, g_c, w_dem), s6 (q_rev, leniency, pi_cb_refuse), s8 (rival structure and traits), s9.2 (W_j),
s11.1 steps 1-7, s11.2, s11.6.  Port of sim_v04 World._attrs / _cost / _sku_fail / _new_slot / _screen_items / _block_A /
_set_E (lines 935-1185) with the v0.5 changes listed in DESIGN.md 1.2 and 3.1.

Output of generate_block_A(seed): a state.World whose cats[c] have `items` (rival items AND all reserve templates of
the category), `shops` (us, rivals, entrants), `targets`, `params` (the drawn / closed-form parts: ret, keep, den, g_c,
eta, w_dem, season, peak, month_index, cpc_ref, beta_d) and `wholesale` structure; world targets and params; 3PL quotes;
diag['A'] counters; template MOQs (draw_template_moq).  alpha, delta (d_level part), units_ref, theta_ref, q_r, c0,
suppliers, warm, warm_history, cost_base are filled later by calibrate.

Item order inside a category: rival items shop by shop (1..R, in draw order), then the dormant entrant's items, then
the reserve templates (subcategory order, template order).  Rival / entrant item dicts during block A are kept as a
structure of arrays (`_Items`), one row per item.

RNG families (common.gen, DESIGN 1.4): world -> A0; cat(ci) -> A1; rivals(ci) -> shop traits, (ci, 1) item counts;
items(ci) -> assortments, prices, weights, v_j, SKU redraws, (ci, 1) b_Wc redraws; elasticity(ci) -> E; quality(ci) ->
zeta, q_rev; wholesale(ci, 0) -> eps_W, (ci, 1) Faire brands and stock-chain parameters, wholesale() -> the world's Faire
new-store credit; moq(ci) -> template MOQs; list_order(ci) -> platform list order; rival_rules(ci, 0) -> A_j;
credit() -> SBA 7(a) opening day; threepl -> logistics.threepl_quotes.
"""
import math
import time

import numpy as np
from scipy.special import ndtr, ndtri

from . import common as C
from . import logistics
from . import state as S
from .constants import CATS, CAT_ID, SPEC, INVENTED, W_DEM

MODULE_INVENTED = {
    'share_algo': ((0.3, 0.7), 'v04 INVENTED share_algo: world-level share of algorithmic rivals U(0.3, 0.7) (s8 gives '
                               'the two types, no share)'),
    'b_s_lo': (INVENTED['b_s_lo'], 'architect INVENTED: b_s ~ U(0.05, 0.8) (s8 "b_s in (0, 0.8)")'),
    'promise_rival': (INVENTED['rival_promise'], 'D32 rival promise days U{4..8}'),
    'size_words': (dict(toys=('Mini', 'Medium', 'Large'), apparel=('Lightweight', 'Midweight', 'Heavyweight'),
                        accessories=('Compact', 'Standard', 'Large')),
                   'v04: s11.6 size word by weight tercile (words invented)'),
    'max_price_draws': (10000, 'v04 guard: joint (subcategory, price) redraws per slot'),
    'max_sku_redraws': (200, 'v04 guard: step-5 redraws of one item'),
    'max_cat_restarts': (50, 'v04 guard: step-6 category restarts before the category is flagged'),
    'max_ej_draws': (64, 'v04: candidate e_j draws per item for the step-7 screen; none passing -> the closest one'),
    'ship_ref_cents': (True, 's5 rival ship fee = population-weighted table postage, rounded to the cent (posted price, '
                             'D62 cent grid); v04 kept the unrounded mean'),
    'instock_triangular': ('triangular(lo, mode, hi)', 's9.2 gives the stationary in-stock rate as "0.95 (0.90-0.98)" '
                           'and "0.80 (0.70-0.90)": drawn per template from a triangular distribution with that mode'),
    'faire_assignment': ('uniform over n_b brands + "none"', 's9.2: each reserve two-channel template of a subcategory '
                         'belongs to one of the subcategory\'s n_b ~ U{1..3} Faire brands or to none, with equal '
                         'probability 1/(n_b + 1); rival templates are not on Faire (we cannot list them)'),
    'faire_credit_world': ('one draw per world', 's9.2 Faire new-store credit U($2,500, $20,000) belongs to the store\'s '
                           'platform account: drawn once per world, the same value in every category\'s config'),
    'ws_min_rules': ('see wholesale_structure', 's9.2 minimum ranges drawn once per category: toys later U($0, 100), '
                     'accessories U($100, 150) for every order; free freight >= $200 for all categories (spec: apparel '
                     'only, toys/accessories "照此"); the toys Q4 in-stock drop U(0.05, 0.10) is drawn PER TEMPLATE by '
                     'wholesale.StockChain (gen(seed, "wholesale", ci, 7)), not here (S12)'),
    'entrant_traits': ('drawn like rivals, age 0, Rev_target nan', 'D22: the dormant entrant gets rival traits, no '
                       'revenue target (it enters with u_s = 0), age 0 (no listing history; reviews set at entry)'),
    'reserve_q_rev': ('our shop rate', 's6: q_rev_j of a reserve template uses OUR shop factor q_rev[0, c] x item noise '
                      '(it is only ever sold by us)'),
    'list_rank_scope': ('reserve templates only', 'D54: platform list order = world-level random permutation per '
                        'subcategory over the templates open to the agent (reserve); rival items get -1'),
    'moq_rounding': ('to 10 at >= 10, to 1 below 10 (>= 1)', 'D71 template MOQ ~ LogU over INVENTED custom_moq / '
                     'spot_moq [sub], rounded'),
    'sba7a_open_day': ((60, 90), 's10 (c) / D31: SBA 7(a) opens on day U{60..90}, drawn in block A'),
    'weights_in_band_rule': ('residual within the fitted 1-99 % residual range (apparel / E9: |z| <= 2.326)',
                             's14 R30 "weights within data range"'),
}
MODULE_NOT_IMPLEMENTED = [
    's11.1 step 5 (c0 inversion), step 8 (template alpha / units_ref / theta_ref) and the q_r tier are post-convergence '
    'steps of calibrate (WP5); block A leaves c0, q_r, alpha, units_ref, theta_ref nan and offered = True for every '
    'reserve template (calibrate.solve_c0 switches off templates with c0 <= 0).',
    's8 rho_cp / rho_a (pass-through exponents) need c0 and are solved by calibrate.solve_passthrough; block A leaves '
    'ShopStatic.rho_cp / rho_a nan.',
    's11.6 coverage rule: applied to the active rivals; the dormant entrant\'s assortment is drawn the same way (Dirichlet, '
    'band, cap) but is not counted for coverage and not in the category margin screen (it sells nothing until it enters).',
]
MODULE_SPEC_NOTES = [
    's11.1 step 7: the e_j screen uses the UNFLOORED E (1 - 1/L + 1/(L exp(e_Wc + e_j)) in [0.80, 1.25], as the spec '
    'writes it); v04 screened with the floored E.  The floor 1.5 can only bind on draws the screen rejects at L ~ 4.',
    's11.1 step 1: the joint (subcategory, price) redraw of a rival slot is implemented as per-slot categorical draws '
    'from the shop\'s Dirichlet shares with rejection (equivalent to multinomial counts + joint redraws); the step-5 '
    'item redraw and reserve prices use the truncated normal by inverse CDF (equivalent to rejection in the band).',
    's11.1 step 6: b_Wc redraws re-run the step-5 SKU screen at the new L_c (items failing at the new L_c are redrawn), '
    'as v04 did; the spec does not say whether step 5 is repeated.',
    's6 pi_cb_refuse (D44): the max runs over every template of the world (rival and reserve) at P_ref and m = c_D,j(0); '
    'with ~3,200 templates the cap 0.98 is expected to bind often (v04 saw 28 % of worlds with ~105 items).',
    's9.2: the Faire new-store credit is per platform account (world), WholesaleConfig keeps it per category.',
]

_ZONES = np.array(INVENTED['zone_by_region'], int)
_WREG = np.array(SPEC['w_region'], float)
_LIST0 = SPEC['postage_lists'][0]
_DIV0 = SPEC['dim_divisor_2023']
_PICK = SPEC['threepl_survey']['pick_order'] + SPEC['threepl_survey']['pick_item']
_SIZE_WORDS = MODULE_INVENTED['size_words'][0]


def _loguniform(rng, lo, hi, n=None):
    if n is None:
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return np.exp(rng.uniform(math.log(lo), math.log(hi), n))


def _keep(ret):
    return 1.0 - ret - SPEC['pay_pct']


def _den(ret):
    return 1.0 - ret + ret * SPEC['u_nr']


# ===================================================================================================== A0 / A1 targets
def draw_world_targets(seed):
    """A0 (DESIGN.md 3.1): world-level draws -> dict (a_W, lambda_G, e_LR, beta_d, e_rating, e_nrev, H_lapse,
    passthrough, share_algo, rho_ref, lift_len, w_seg [3], a_seg_norm [3], omega, cat_share [3], cpc_trend, K0)."""
    rng = C.gen(seed, 'world')
    T = dict()
    T['a_W'] = float(rng.normal(0.0, SPEC['sd_aW']))
    T['lambda_G'] = float(rng.uniform(*SPEC['lambda_G']))
    T['e_LR'] = _loguniform(rng, *SPEC['e_LR'])
    T['beta_d'] = _loguniform(rng, *SPEC['beta_d'])
    T['e_rating'] = SPEC['e_rating'] * math.exp(rng.normal(0.0, INVENTED['sd_lit']))
    T['e_nrev'] = SPEC['e_nrev'] * math.exp(rng.normal(0.0, INVENTED['sd_lit']))
    T['H_lapse'] = float(rng.uniform(*SPEC['H_lapse']))
    T['passthrough'] = float(rng.uniform(*SPEC['passthrough']))
    T['share_algo'] = float(rng.uniform(*MODULE_INVENTED['share_algo'][0]))
    T['rho_ref'] = float(rng.uniform(*INVENTED['rho_ref']))
    T['lift_len'] = float(rng.uniform(*INVENTED['lift_len']))
    w_seg = rng.dirichlet(np.full(3, INVENTED['seg_conc']))
    T['w_seg'] = w_seg
    a = np.array(SPEC['a_seg'], float)
    T['a_seg_norm'] = a / float(w_seg @ a)
    T['omega'] = SPEC['omega']
    T['cat_share'] = rng.dirichlet(np.full(3, SPEC['cat_share_conc'] / 3.0))
    T['cpc_trend'] = float(rng.uniform(*SPEC['cpc_index_growth']))
    T['K0'] = SPEC['K0']
    return T


def draw_category_targets(seed, c, world_targets):
    """A1: per-category draws -> dict (b_Wc, e_Wc, conv, repeat52, dip, s_aw, share_org, R, g_c, eps_c, cpc_ref, q_rev_c,
    ret, s_c, delta_c, lag_days, promo_depth, instock params)."""
    ci = CAT_ID[c]
    rng = C.gen(seed, 'cat', ci)
    T = dict()
    T['b_Wc'] = float(rng.normal(0.0, SPEC['sd_bWc']))
    T['e_Wc'] = float(rng.normal(0.0, SPEC['sd_eWc']))
    T['conv'] = _loguniform(rng, *SPEC['conv'])
    T['repeat52'] = float(rng.uniform(*SPEC['repeat52'][c]))
    T['dip'] = float(rng.uniform(*SPEC['dip_target']))
    T['s_aw'] = float(rng.uniform(*SPEC['s_aw']))
    T['share_org'] = float(rng.uniform(*SPEC['share_org']))
    T['R'] = int(rng.integers(SPEC['n_rivals'][0], SPEC['n_rivals'][1] + 1))
    T['g_c'] = float(rng.uniform(*SPEC['g_c']))
    T['eps_c'] = float(rng.normal(0.0, SPEC['sd_eps_c']))
    T['cpc_ref'] = SPEC['cpc0'][c] * math.exp(T['eps_c'])
    T['q_rev_c'] = float(rng.uniform(*SPEC['q_rev_c']))
    T['ret'] = SPEC['return_rate'][c]
    T['s_c'] = float(rng.uniform(*SPEC['s_c']))
    T['delta_c'] = float(rng.uniform(*SPEC['delta_c']))
    T['lag_days'] = float(rng.uniform(*SPEC['lag_weeks'][c]) * 7.0)
    T['lag_down_days'] = T['lag_days'] * SPEC['lag_down_mult']
    T['promo_depth'] = SPEC['promo_depth'][c]
    T['instock'] = (SPEC['instock'][0], SPEC['instock_mode'], SPEC['instock'][1])
    T['instock_shock'] = (SPEC['instock_shock'][0], SPEC['instock_shock_mode'], SPEC['instock_shock'][1])
    T['share_algo'] = float(world_targets['share_algo'])
    T['gruen_own'], T['gruen_rival'] = SPEC['gruen_own'], SPEC['gruen_rival']
    return T


# ===================================================================================================== A2 shops
def draw_rival_revenues(rng, R):
    """s1: R annual revenues, ln Rev ~ N(ln 6,000, 2.8^2) truncated to [0.3M, 20M] (inverse CDF on the truncated range).
    Returns array [R] ($/yr).  Used by R55 with 100k draws per R."""
    mu, sd = SPEC['Rev_lnmean'], SPEC['Rev_lnsd']
    lo, hi = SPEC['Rev_trunc']
    a, b = ndtr((math.log(lo) - mu) / sd), ndtr((math.log(hi) - mu) / sd)
    u = rng.random(R)
    return np.exp(mu + sd * ndtri(a + (b - a) * u))


def draw_item_counts(seed, c, S_):
    """items per shop U{20..60} (s8, s11.6); index 0 (us) = 0.  gen(seed, 'rivals', ci, 1)."""
    rng = C.gen(seed, 'rivals', CAT_ID[c], 1)
    n = rng.integers(SPEC['rival_items'][0], SPEC['rival_items'][1] + 1, S_)
    n[0] = 0
    return n


def draw_shop_traits(seed, c, ct, R, n_entrants):
    """A2: state.ShopStatic with kinds, public ids, Rev_target, algo, hazard, b_s, tau_s, phase, promo_p, leniency
    U(0.3, 0.8), age U(2, 8), q_rev_sc = q_rev_c U(0.5, 1.5) (ours too), rival service (D32), ad_eps ~ N(0, 0.5^2)."""
    ci = CAT_ID[c]
    rng = C.gen(seed, 'rivals', ci)
    S_ = 1 + R + n_entrants
    sh = S.ShopStatic.alloc(S_, R)
    sh.public_id[:] = ['us'] + ['%s-r%d' % (c, s) for s in range(1, R + 1)] + \
        ['%s-e%d' % (c, e) for e in range(1, n_entrants + 1)]
    sh.Rev_target[1:R + 1] = draw_rival_revenues(rng, R)
    nr = S_ - 1
    sh.algo[1:] = rng.random(nr) < ct['share_algo']
    sh.hazard[0] = 0.0
    sh.hazard[1:] = rng.uniform(*SPEC['hazard'], nr)
    sh.b_s[0] = 0.0
    sh.b_s[1:] = rng.uniform(INVENTED['b_s_lo'], SPEC['b_s'][1], nr)
    sh.tau_s[1:] = rng.integers(INVENTED['tau_s'][0], INVENTED['tau_s'][1] + 1, nr)
    sh.phase[1:] = np.floor(rng.random(nr) * sh.tau_s[1:]).astype(np.int32)
    sh.promo_p[0] = 0.0
    sh.promo_p[1:] = rng.uniform(*SPEC['promo_start'], nr)
    sh.leniency[0] = 0.5
    sh.leniency[1:] = rng.uniform(*SPEC['rival_leniency'], nr)
    sh.age_years[0] = 0.0
    sh.age_years[1:] = rng.uniform(*SPEC['age_s'], nr)
    sh.age_years[R + 1:] = 0.0
    sh.q_rev_sc[:] = ct['q_rev_c'] * rng.uniform(*SPEC['q_rev_shop'], S_)
    sh.promise_days[0] = SPEC['baseline']['promise_days']
    sh.promise_days[1:] = rng.integers(INVENTED['rival_promise'][0], INVENTED['rival_promise'][1] + 1, nr)
    sh.ontime[0], sh.late_mean[0] = 1.0, 0.0
    sh.ontime[1:] = INVENTED['rival_ontime']
    sh.late_mean[1:] = INVENTED['rival_late_mean']
    sh.ad_eps[0] = 0.0
    sh.ad_eps[1:] = rng.normal(0.0, SPEC['rival_ad_sd'], nr)
    sh.u_s[:] = 0.0
    sh.rho_cp[:] = np.nan
    sh.rho_a[:] = np.nan
    return sh


def season_tables(c):
    """(S_day [365], H_norm [365], month_index [12]) from INVENTED month_index / peak_days via common.daily_from_monthly
    and common.peak_norm (s1)."""
    mi = np.array(INVENTED['month_index'][c], float)
    return C.daily_from_monthly(mi), C.peak_norm(INVENTED['peak_days']), mi


# ===================================================================================================== items
def _price_params(subs):
    p = [C.sub_price_params(s) for s in subs]
    return (np.array([x[0] for x in p]), np.array([x[1] for x in p]), np.array([x[2] for x in p]))


def _round99(x, u, s99):
    return np.where(u < s99, np.ceil(x - 0.99) + 0.99, np.round(x, 2))


def _trunc_price(s, n, rng, c=None, cnt=None):
    """s11.1 step 1 for reserve templates / step-5 redraws: ln p ~ N(mu_k, sd_k^2) truncated to the category band by
    inverse CDF, .99 rounding with the subcategory share, band re-checked after rounding."""
    c = c or C.SUBCATS[s]['cat']
    lo, hi = C.band(c)
    mu, sd, s99 = C.sub_price_params(s)
    a, b = ndtr((math.log(lo) - mu) / sd), ndtr((math.log(hi) - mu) / sd)
    out = np.empty(int(n))
    todo = np.arange(int(n))
    guard = 0
    while len(todo):
        u = rng.random(len(todo))
        x = np.exp(mu + sd * ndtri(a + (b - a) * u))
        p = _round99(x, rng.random(len(todo)), s99)
        ok = (p >= lo) & (p <= hi)
        out[todo[ok]] = p[ok]
        if cnt is not None:
            cnt['band_redraws'] = cnt.get('band_redraws', 0) + int((~ok).sum())
        todo = todo[~ok]
        guard += 1
        if guard > MODULE_INVENTED['max_price_draws'][0]:
            raise RuntimeError('truncated price draw did not land in the band (%s)' % s)
    return out


def item_attrs(c, s_code, p, rng, ret_c):
    """weight, density, vol_in3, post_by_region [4], ship_ref (population-weighted), bill_lb, F (s11.1 step 2 with the 3PL
    survey pick-pack 2.73 + 0.48), v_j ~ N(0, 0.15^2).  Returns dict.

    p: array of item prices of ONE subcategory s_code (vectorised).  Postage: the 2023-07-09 list with divisor 166 (s5,
    s11.1 base year); ship_ref rounded to the cent (posted fee)."""
    p = np.atleast_1d(np.asarray(p, float))
    w, dens = C.draw_weight_density(s_code, p, rng)
    vol = w / dens * SPEC['cube_in3']
    post = C.postage(w, vol, _ZONES, _LIST0, _DIV0)
    post = np.atleast_2d(post)
    ship = np.round(post @ _WREG, 2)
    bill = C.billable_lb(w, vol, _DIV0)
    F = _PICK + SPEC['pay_fix'] + ship + ret_c * ship
    v = rng.normal(0.0, SPEC['sd_vj'], len(p))
    return dict(w=w, dens=dens, vol_in3=vol, post=post, ship=ship, bill=bill, F=F, v=v)


def _weight_in_band(s, p, w):
    """R30 helper: is the weight residual inside the generator's data range (fitted 1-99 % residual quantiles, or
    |z| <= 2.326 for the category rule)."""
    c = C.SUBCATS[s]['cat']
    pack = SPEC['pack_lb'][c]
    f = C.FIT.get(s)
    x = np.log(np.maximum(np.asarray(w, float) - pack, 1e-12))
    if f and 'resid_q' in f:
        res = x - f['mean_lnw'] - f['b_direct'] * (np.log(p) - f['mean_lnp_pw'])
        q = np.asarray(f['resid_q'])
        return (res >= q[0] - 1e-9) & (res <= q[-1] + 1e-9)
    import sim_v04 as _v
    r = _v.SPEC['weight_rule']['E9' if s == 'E9' else 'apparel']
    b = r['rho'] ** 2 / r['beta']
    sdw = math.log(r['w75'] / r['w25']) / 1.349 * math.sqrt(1 - r['rho'] ** 2)
    z = (x - math.log(r['w50']) - b * np.log(np.asarray(p, float) / r['p50'])) / sdw
    return np.abs(z) <= SPEC['band_z']


def solve_cost(c, P, F, L, ret_c):
    """s11.1 step 5: m = [keep P (1 - 1/L) - F] / (1 - ret + ret u_nr).  Vectorised; returns m."""
    return (_keep(ret_c) * np.asarray(P, float) * (1.0 - 1.0 / np.asarray(L, float)) - np.asarray(F, float)) / _den(ret_c)


_CAUSES = (None, 'm_nonpositive', 'gm_below_0.20', 'gm_above_0.90')


def _fail_codes(p, m):
    p, m = np.asarray(p, float), np.asarray(m, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        gm = 1.0 - m / p
    lo, hi = SPEC['sku_gm']
    return np.where(m <= 0, 1, np.where(gm < lo, 2, np.where(gm > hi, 3, 0)))


def item_screen(p, m):
    """step-5 SKU screen: None if m > 0 and 1 - m/p in [0.20, 0.90], else the failure cause string."""
    code = _fail_codes(p, m)
    if np.ndim(code) == 0:
        return _CAUSES[int(code)]
    return np.array([_CAUSES[int(x)] for x in np.ravel(code)], dtype=object).reshape(np.shape(code))


class _Items:
    """structure of arrays of block-A items (rival, entrant or reserve)."""
    KEYS = ('p', 'w', 'dens', 'vol_in3', 'ship', 'bill', 'F', 'v', 'L', 'm')

    def __init__(self, rows, owner):
        n = len(rows)
        self.n = n
        self.sub = [r['sub'] for r in rows]
        self.tid = [r['tid'] for r in rows]
        self.owner = np.asarray(owner, int)
        for k in self.KEYS:
            setattr(self, k, np.full(n, np.nan))
        self.p[:] = [r['p'] for r in rows]
        self.post = np.full((n, S.NREG), np.nan)

    def groups(self, idx):
        """indices by subcategory code (sorted code order, ascending index inside)."""
        idx = np.asarray(idx, int)
        out = {}
        for i in idx.tolist():
            out.setdefault(self.sub[i], []).append(i)
        return [(s, np.array(out[s], int)) for s in sorted(out)]


def _attrs_into(items, idx, rng, c, ret_c):
    for s, g in items.groups(idx):
        a = item_attrs(c, s, items.p[g], rng, ret_c)
        items.w[g], items.dens[g], items.vol_in3[g] = a['w'], a['dens'], a['vol_in3']
        items.ship[g], items.bill[g], items.F[g], items.v[g] = a['ship'], a['bill'], a['F'], a['v']
        items.post[g] = a['post']


def _sku_screen(items, idx, L_c, rng, cnt, c, ret_c, tag='rival'):
    """s11.1 step 5 on rows idx: L_j = L_c e^(v_j), m_j; failing rows redraw price (same subcategory and template),
    weight and v_j until they pass (guard max_sku_redraws, then kept and counted)."""
    idx = np.asarray(idx, int)
    red = cnt.setdefault('item_redraws', {})
    for rnd in range(MODULE_INVENTED['max_sku_redraws'][0] + 1):
        if not len(idx):
            break
        items.L[idx] = L_c * np.exp(items.v[idx])
        items.m[idx] = solve_cost(c, items.p[idx] + items.ship[idx], items.F[idx], items.L[idx], ret_c)
        code = _fail_codes(items.p[idx], items.m[idx])
        bad = idx[code != 0]
        if not len(bad):
            break
        if rnd == MODULE_INVENTED['max_sku_redraws'][0]:
            cnt['sku_screen_gave_up'] = cnt.get('sku_screen_gave_up', 0) + len(bad)
            break
        for x in code[code != 0]:
            key = '%s_%s' % (tag, _CAUSES[int(x)])
            red[key] = red.get(key, 0) + 1
        for s, g in items.groups(bad):
            items.p[g] = _trunc_price(s, len(g), rng, c, cnt)
        _attrs_into(items, bad, rng, c, ret_c)
        idx = bad


def _draw_slots(c, wshop, n, rng, used, cnt):
    """s11.1 step 1 for n slots of one shop: subcategory from the shop's shares and price drawn jointly, redrawn
    together while the price is outside the category band or the subcategory has used its cap of 100 rival templates;
    then a template of the subcategory without replacement."""
    subs = C.SUBS_OF[c]
    lo, hi = C.band(c)
    mu, sd, s99 = _price_params(subs)
    cwt = np.cumsum(wshop)
    cwt[-1] = 1.0
    cap = SPEC['rival_cap_per_sub']
    res = []
    draws = 0
    while len(res) < n:
        K = 2 * (n - len(res)) + 8
        ks = np.minimum(np.searchsorted(cwt, rng.random(K), side='right'), len(subs) - 1)
        x = np.exp(mu[ks] + sd[ks] * rng.standard_normal(K))
        p = _round99(x, rng.random(K), s99[ks])
        for i in range(K):
            if len(res) == n:
                break
            draws += 1
            if draws > MODULE_INVENTED['max_price_draws'][0] * max(n, 1):
                raise RuntimeError('slot draws did not land in the band')
            if not (lo <= p[i] <= hi):
                cnt['band_redraws'] = cnt.get('band_redraws', 0) + 1
                continue
            s = subs[int(ks[i])]
            if len(used[s]) >= cap:
                cnt['cap_redraws'] = cnt.get('cap_redraws', 0) + 1
                continue
            free = [t['tid'] for t in C.TEMPLATES[s] if t['tid'] not in used[s]]
            if not free:
                cnt['templates_exhausted'] = cnt.get('templates_exhausted', 0) + 1
                continue
            tid = free[int(rng.integers(len(free)))]
            used[s].add(tid)
            res.append(dict(sub=s, tid=tid, p=float(p[i])))
    return res


def rival_assortments(seed, c, shops, w_dem, used, cnt, rng=None, n_items=None):
    """A3 (s11.6): per rival / entrant shop a Dirichlet(20 w_dem) share, multinomial counts, joint (subcategory, price)
    redraws against the band, templates without replacement, cap 100 rival templates per k (extra slots redraw the
    subcategory), coverage rule >= 2 rival shops per k (swap; count moves).  used: {code: set of tids}; cnt: counters.
    Returns list per shop of item dicts (sub, tid, p).

    rng (default gen(seed, 'items', ci)) lets block A continue one stream across category restarts; n_items [S]
    (default draw_item_counts).  Coverage counts active rivals only (kind 'rival'); the replacement item takes the
    shop's largest subcategory's slot (uniform among its items there) and a truncated-normal price of the new
    subcategory."""
    ci = CAT_ID[c]
    rng = C.gen(seed, 'items', ci) if rng is None else rng
    n_items = draw_item_counts(seed, c, shops.S) if n_items is None else np.asarray(n_items, int)
    subs = C.SUBS_OF[c]
    w_dem = np.asarray(w_dem, float)
    out = [[] for _ in range(shops.S)]
    for s in range(1, shops.S):
        wshop = rng.dirichlet(SPEC['sub_conc'] * w_dem)
        out[s] = _draw_slots(c, wshop, int(n_items[s]), rng, used, cnt)
    # coverage rule (>= 2 active rival shops per subcategory)
    active = [s for s in range(1, shops.S) if shops.kind[s] == 'rival']
    cnt.setdefault('coverage_moves', 0)
    for _guard in range(1000):
        sellers = {k: [s for s in active if any(it['sub'] == subs[k] for it in out[s])] for k in range(len(subs))}
        short = [k for k in range(len(subs)) if len(sellers[k]) < SPEC['min_rivals_per_sub']]
        if not short:
            break
        k = short[0]
        cand = [s for s in active if s not in sellers[k]]
        if not cand:
            break
        wts = np.array([len(out[s]) for s in cand], float)
        s = cand[int(np.searchsorted(np.cumsum(wts) / wts.sum(), rng.random(), side='right'))]
        counts = np.array([sum(1 for it in out[s] if it['sub'] == sc) for sc in subs])
        kbig = int(np.argmax(counts))
        pos = [i for i, it in enumerate(out[s]) if it['sub'] == subs[kbig]]
        i = pos[int(rng.integers(len(pos)))]
        used[subs[kbig]].discard(out[s][i]['tid'])
        free = [t['tid'] for t in C.TEMPLATES[subs[k]] if t['tid'] not in used[subs[k]]]
        tid = free[int(rng.integers(len(free)))]
        used[subs[k]].add(tid)
        out[s][i] = dict(sub=subs[k], tid=tid, p=float(_trunc_price(subs[k], 1, rng, c, cnt)[0]))
        cnt['coverage_moves'] += 1
    return out


def reserve_templates(c, used, rng):
    """all templates of category c not used by rivals (>= 20 per k by the cap rule): truncated-normal price draw (no
    subcategory change), .99 rounding.  Returns list of item dicts (sub, tid, p)."""
    out = []
    for s in C.SUBS_OF[c]:
        free = [t['tid'] for t in C.TEMPLATES[s] if t['tid'] not in used[s]]
        p = _trunc_price(s, len(free), rng, c)
        out.extend(dict(sub=s, tid=t, p=float(x)) for t, x in zip(free, p))
    return out


def screen_category(c, rival_items, L_c, rng, cnt, a_W=None, b_Wc=None, b_rng=None, ret_c=None, sku_idx=None,
                    gm_idx=None):
    """A4 step 6 on rival items: category gross margin in the band, else b_Wc redraws (<= 20) then a category restart
    (signalled by the return value).  Returns (accepted, b_Wc_used).

    rival_items: _Items (block-A structure of arrays; L, m filled in place).  The first attempt uses L_c; every b_Wc
    redraw (from b_rng, default rng) sets L_c = exp(ln 4 + a_W + b_Wc) and re-runs the step-5 screen on sku_idx
    (default all rows).  gm_idx: rows of the margin screen (default all; block A passes the active rivals' rows).
    The final L_c is stored as rival_items.L_c."""
    ret_c = SPEC['return_rate'][c] if ret_c is None else ret_c
    b_rng = rng if b_rng is None else b_rng
    b = 0.0 if b_Wc is None else float(b_Wc)
    aW = (math.log(L_c / SPEC['L_centre']) - b) if a_W is None else float(a_W)
    sku_idx = np.arange(rival_items.n) if sku_idx is None else np.asarray(sku_idx, int)
    gm_idx = np.arange(rival_items.n) if gm_idx is None else np.asarray(gm_idx, int)
    lo, hi = SPEC['cat_gm'][c]
    Lc = float(L_c)
    for att in range(SPEC['bWc_redraws'] + 1):
        if att > 0:
            b = float(b_rng.normal(0.0, SPEC['sd_bWc']))
            cnt['bWc_redraws'] = cnt.get('bWc_redraws', 0) + 1
            Lc = math.exp(math.log(SPEC['L_centre']) + aW + b)
        _sku_screen(rival_items, sku_idx, Lc, rng, cnt, c, ret_c)
        gm = 1.0 - float(rival_items.m[gm_idx].sum()) / float(rival_items.p[gm_idx].sum())
        rival_items.L_c, rival_items.gm_cat = Lc, gm
        if lo <= gm <= hi:
            return True, b
    return False, b


def draw_E(L, e_Wc, rng, return_diag=False):
    """s11.1 step 7: ln E = ln L + e_Wc + e_j, E >= 1.5, e_j redrawn while 1 - 1/L + 1/(L e^(e_Wc + e_j)) is outside
    [0.80, 1.25].  Vectorised over items; returns E."""
    L = np.asarray(L, float)
    n = len(L)
    K = MODULE_INVENTED['max_ej_draws'][0]
    e = rng.normal(0.0, SPEC['sd_ej'], (n, K))
    Eraw = L[:, None] * np.exp(e_Wc + e)
    mult = 1.0 - 1.0 / L[:, None] + 1.0 / Eraw
    lo, hi = SPEC['opt_mult']
    ok = (mult >= lo) & (mult <= hi)
    first = np.where(ok.any(1), ok.argmax(1), np.abs(np.clip(mult, lo, hi) - mult).argmin(1))
    idx = np.arange(n)
    Er = Eraw[idx, first]
    E = np.maximum(Er, SPEC['E_floor'])
    if return_diag:
        return E, dict(ej_redraws=int(first.sum()), ej_screen_failed=int((~ok.any(1)).sum()),
                       E_floor_binds=int((Er < SPEC['E_floor']).sum()), e_j=e[idx, first], opt_mult=mult[idx, first])
    return E


def wholesale_prices(c, p_ref, m, rng):
    """s9.2: W_j = r_j c_D,j, r_j = clip(p_j kW_c exp(eps_j) / c_D,j, 1 + mu_floor_c, 1 + mu_max_c), eps ~ N(0, 0.10^2).
    Returns (W, r, floor_binds, cap_binds)."""
    p_ref, m = np.asarray(p_ref, float), np.asarray(m, float)
    eps = rng.normal(0.0, SPEC['sd_eps_W'], len(p_ref))
    lo, hi = 1.0 + SPEC['mu_floor'][c], 1.0 + SPEC['mu_max'][c]
    raw = p_ref * SPEC['kW'][c] * np.exp(eps) / m
    r = np.clip(raw, lo, hi)
    return r * m, r, raw <= lo, raw >= hi


def _round_moq(v):
    v = np.asarray(v, float)
    return np.where(v < 10.0, np.maximum(1.0, np.round(v)), np.round(v / 10.0) * 10.0).astype(np.int32)


def draw_template_moq(seed, c, items):
    """D71 (rev 2): template-level custom and spot MOQs (public on the platform listing; every supplier of the template
    uses them): LogU over INVENTED custom_moq[sub] / spot_moq[sub], rounded to 10 (to 1 below 10); gen(seed, 'moq', ci).
    Writes items.custom_moq, items.spot_moq."""
    rng = C.gen(seed, 'moq', CAT_ID[c])
    n = items.n
    codes = [C.SUBS_OF[c][int(k)] for k in items.sub]
    u1 = rng.random(n)
    u2 = rng.random(n)
    out = []
    for key, u in (('custom_moq', u1), ('spot_moq', u2)):
        lo = np.array([INVENTED[key][s][0] for s in codes], float)
        hi = np.array([INVENTED[key][s][1] for s in codes], float)
        v = np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
        r = np.clip(_round_moq(v), lo, hi).astype(np.int32)
        setattr(items, key, r)
        out.append(r)
    return tuple(out)


def draw_quality(seed, c, items, shops):
    """zeta ~ N(0, 0.3^2), quality = 0.5 zeta / 0.3 (D33), q_rev_j = q_rev[owner or us, c] LN(0, 0.3^2)."""
    rng = C.gen(seed, 'quality', CAT_ID[c])
    n = items.n
    z = rng.normal(0.0, SPEC['sd_zeta'], n)
    items.zeta = z
    items.quality = INVENTED['quality_scale'] * z / SPEC['sd_zeta']
    own = np.asarray(items.owner, int)
    base = np.asarray(shops.q_rev_sc, float)[np.where(own >= 0, own, 0)]
    items.q_rev = base * np.exp(rng.normal(0.0, SPEC['q_rev_item_sd'], n))
    return items


def _triangular(rng, lmh, n):
    return rng.triangular(lmh[0], lmh[1], lmh[2], n)


def wholesale_structure(seed, c, items, ct):
    """state.WholesaleConfig: Faire brands (1-3 per two-channel subcategory, disjoint template sets), brand minimums,
    new-store credit, category wholesaler minimum rule, per-item in-stock rates and outage lengths (s9.2).

    ws_min keys (the category wholesaler's rules, s9.2): first (first-order minimum $), first_cancellable, later
    (minimum of later orders $), small_below / small_fee (apparel: orders below $50 pay $5), free_freight ($200),
    case_pack (toys / accessories order in case-pack multiples).  The toys Oct-Dec in-stock drop is per template in
    wholesale.StockChain (S12: the category-level ws_min['q4_drop'] of rev 2 had no reader and was removed)."""
    ci = CAT_ID[c]
    rng = C.gen(seed, 'wholesale', ci, 1)
    credit = float(C.gen(seed, 'wholesale').uniform(*SPEC['faire_credit']))
    n = items.n
    brand = np.full(n, -1, np.int32)
    mins = []
    own = np.asarray(items.owner, int)
    for k, code in enumerate(C.SUBS_OF[c]):
        if C.SUBCATS[code]['channel'] != 'AB':
            continue
        nb = int(rng.integers(SPEC['faire_brands'][0], SPEC['faire_brands'][1] + 1))
        js = np.flatnonzero((np.asarray(items.sub) == k) & (own == -1) & np.asarray(items.two_channel, bool))
        assign = rng.integers(0, nb + 1, len(js))
        for b in range(nb):
            B = len(mins)
            mins.append(float(rng.uniform(*SPEC['faire_min'])))
            brand[js[assign == b]] = B
    wm = SPEC['ws_min']
    if c == 'apparel':
        ws = dict(first=0.0, first_cancellable=True, later=0.0, small_below=wm['apparel'][1], small_fee=wm['apparel'][2],
                  free_freight=SPEC['free_freight_W'], case_pack=False)
    elif c == 'toys':
        ws = dict(first=wm['toys_first'], first_cancellable=False, later=float(rng.uniform(*wm['toys_later'])),
                  small_below=0.0, small_fee=0.0, free_freight=SPEC['free_freight_W'], case_pack=True)
    else:
        mn = float(rng.uniform(*wm['accessories']))
        ws = dict(first=mn, first_cancellable=True, later=mn, small_below=0.0, small_fee=0.0,
                  free_freight=SPEC['free_freight_W'], case_pack=True)
    inst = _triangular(rng, ct.get('instock', (SPEC['instock'][0], SPEC['instock_mode'], SPEC['instock'][1])), n)
    insh = _triangular(rng, ct.get('instock_shock', (SPEC['instock_shock'][0], SPEC['instock_shock_mode'],
                                                     SPEC['instock_shock'][1])), n)
    oos = rng.uniform(*SPEC['oos_weeks'], n)
    return S.WholesaleConfig(brand_of_item=brand, brand_min=np.array(mins, float), brand_credit=credit, ws_min=ws,
                             s_c=float(ct['s_c']), delta_c=float(ct['delta_c']), lag_days=float(ct['lag_days']),
                             instock_normal=inst, instock_shock=insh, oos_weeks=oos)


def pi_cb_refuse(world):
    """s6 / D44: max over every template of the world of (P_j + return postage_j - (1 - u_nr) c_D,j) / (P_j + 15) + 0.05,
    capped at 0.98."""
    vals = {}
    for c in CATS:
        if c not in world.cats:
            continue
        it = world.cats[c].items
        x = (it.P_ref + it.ship_ref - (1.0 - SPEC['u_nr']) * it.m) / (it.P_ref + SPEC['cb_fee'])
        vals[c] = float(np.nanmax(x))
    v = min(SPEC['pi_cb_cap'], max(vals.values()) + SPEC['pi_cb_margin'])
    world.diag['pi_cb_refuse'] = dict(by_category_max=vals, value=v,
                                      cap_binds=bool(max(vals.values()) + SPEC['pi_cb_margin'] > SPEC['pi_cb_cap']))
    return v


# ===================================================================================================== assembly
def _block_A_category(seed, c, wt, ct):
    """A2-A4 for one category -> (CatWorld, diag dict)."""
    t0 = time.time()
    ci = CAT_ID[c]
    subs = C.SUBS_OF[c]
    ret = float(ct['ret'])
    R = int(ct['R'])
    nE = INVENTED['n_entrants']
    shops = draw_shop_traits(seed, c, ct, R, nE)
    n_items = draw_item_counts(seed, c, shops.S)
    w_dem = np.array([W_DEM[c][s] for s in subs])
    rng = C.gen(seed, 'items', ci)
    b_rng = C.gen(seed, 'items', ci, 1)
    cnt = dict(item_redraws={}, cap_redraws=0, band_redraws=0, templates_exhausted=0, coverage_moves=0,
               bWc_redraws=0, category_restarts=0)
    b_Wc = float(ct['b_Wc'])
    a_W = float(wt['a_W'])
    accepted = False
    for restart in range(MODULE_INVENTED['max_cat_restarts'][0]):
        if restart > 0:
            cnt['category_restarts'] += 1
            b_Wc = float(b_rng.normal(0.0, SPEC['sd_bWc']))
        used = {s: set() for s in subs}
        assort = rival_assortments(seed, c, shops, w_dem, used, cnt, rng=rng, n_items=n_items)
        rows, owner = [], []
        for s in range(1, shops.S):
            rows.extend(assort[s])
            owner.extend([s] * len(assort[s]))
        riv = _Items(rows, owner)
        _attrs_into(riv, np.arange(riv.n), rng, c, ret)
        gm_idx = np.flatnonzero(np.isin(riv.owner, [s for s in range(1, shops.S) if shops.kind[s] == 'rival']))
        L_c = math.exp(math.log(SPEC['L_centre']) + a_W + b_Wc)
        accepted, b_Wc = screen_category(c, riv, L_c, rng, cnt, a_W=a_W, b_Wc=b_Wc, b_rng=b_rng, ret_c=ret,
                                         gm_idx=gm_idx)
        if accepted:
            break
    first_draw = bool(accepted and cnt['category_restarts'] == 0 and cnt['bWc_redraws'] == 0)
    L_c = riv.L_c
    # reserve templates (step 1 for the agent's templates, step 5 at the accepted L_c)
    res_rows = reserve_templates(c, used, rng)
    res = _Items(res_rows, [-1] * len(res_rows))
    _attrs_into(res, np.arange(res.n), rng, c, ret)
    _sku_screen(res, np.arange(res.n), L_c, rng, cnt, c, ret, tag='reserve')
    # ---- assemble ItemStatic
    n = riv.n + res.n
    it = S.ItemStatic.alloc(n)
    k_of = {s: k for k, s in enumerate(subs)}
    allsub = riv.sub + res.sub
    alltid = riv.tid + res.tid
    tm = [C.TEMPLATE_BY_ID[t] for t in alltid]
    it.tid[:] = alltid
    it.sub[:] = [k_of[s] for s in allsub]
    it.owner[:] = np.r_[riv.owner, res.owner]
    it.hts[:] = [t['hts'] for t in tm]
    it.duty0[:] = [t['duty_2023'] for t in tm]
    it.two_channel[:] = [t['channel'] == 'AB' for t in tm]
    it.case_pack[:] = [t['case_pack'] for t in tm]
    it.textile[:] = [s in INVENTED['textile_subs'] for s in allsub]
    it.child_test[:] = [INVENTED['child_test'].get(s, '') for s in allsub]
    for key, src in (('p_ref', 'p'), ('weight_lb', 'w'), ('vol_in3', 'vol_in3'), ('bill_lb', 'bill'), ('F', 'F'),
                     ('L', 'L'), ('m', 'm'), ('ship_ref', 'ship')):
        getattr(it, key)[:] = np.r_[getattr(riv, src), getattr(res, src)]
    it.post_by_region[:] = np.r_[riv.post, res.post]
    it.P_ref[:] = it.p_ref + it.ship_ref
    it.gm[:] = 1.0 - it.m / it.p_ref
    v_all = np.r_[riv.v, res.v]
    # step 7: elasticities
    E, ediag = draw_E(it.L, float(ct['e_Wc']), C.gen(seed, 'elasticity', ci), return_diag=True)
    it.E[:] = E
    # quality, review rates
    draw_quality(seed, c, it, shops)
    # wholesale price (two-channel templates)
    W, r, fb, cb = wholesale_prices(c, it.p_ref, it.m, C.gen(seed, 'wholesale', ci, 0))
    tc = np.asarray(it.two_channel, bool)
    it.W0[:] = np.where(tc, W, np.nan)
    # MOQs (D71)
    draw_template_moq(seed, c, it)
    # names
    sw = _SIZE_WORDS[c]
    it.size_word[:] = [sw[int(np.searchsorted(C.SIZE_TERCILES[s], w))] for s, w in zip(allsub, it.weight_lb)]
    it.name[:] = ['%s %s' % (a, t['base_name']) for a, t in zip(it.size_word, tm)]
    # platform list order (D54), rival listing ages (s8)
    lr = C.gen(seed, 'list_order', ci)
    it.list_rank[:] = -1
    for k in range(S.NSUB):
        js = np.flatnonzero((it.sub == k) & (it.owner == -1))
        it.list_rank[js] = lr.permutation(len(js))
    ar = C.gen(seed, 'rival_rules', ci, 0)
    it.A_years[:] = np.nan
    for s in range(1, shops.R + 1):
        js = np.flatnonzero(it.owner == s)
        hi = min(SPEC['A_j_hi_cap'], float(shops.age_years[s]))
        it.A_years[js] = ar.uniform(SPEC['A_j_lo'], max(hi, SPEC['A_j_lo']), len(js))
    it.offered[:] = it.owner == -1
    for s in range(shops.S):
        shops.sub_counts[s] = np.bincount(it.sub[it.owner == s], minlength=S.NSUB)
    # ---- parameters (drawn / closed-form parts)
    S_day, H_norm, mi = season_tables(c)
    keep, den = _keep(ret), _den(ret)
    par = S.CatParams(conv=float(ct['conv']), ret=ret, keep=keep, den=den, g_c=float(ct['g_c']), eta=INVENTED['eta'],
                      w_dem=w_dem, season=S_day, peak=H_norm, month_index=mi, cpc_ref=float(ct['cpc_ref']),
                      beta_d=float(wt['beta_d']), bg_r=SPEC['bgnbd']['r'], bg_a=SPEC['bgnbd']['a'],
                      bg_b=SPEC['bgnbd']['b'], lapse_daily=math.log(2.0) / (365.0 * float(wt['H_lapse'])),
                      sigma_bid=INVENTED['sigma_bid'], kbar=INVENTED['kbar'])
    ws = wholesale_structure(seed, c, it, ct)
    # ---- diagnostics
    rmask = np.isin(it.owner, [s for s in range(1, shops.S) if shops.kind[s] == 'rival'])
    pi = keep * it.P_ref - it.F - den * it.m
    win = np.ones(n, bool)
    for s in sorted(set(allsub)):
        js = np.flatnonzero(np.array([x == s for x in allsub]))
        win[js] = _weight_in_band(s, it.p_ref[js], it.weight_lb[js])
    diag = dict(first_draw_passed=first_draw, accepted=bool(accepted), bWc_redraws=int(cnt['bWc_redraws']),
                category_restarts=int(cnt['category_restarts']), item_redraws=dict(sorted(cnt['item_redraws'].items())),
                templates_exhausted=int(cnt['templates_exhausted']), coverage_moves=int(cnt['coverage_moves']),
                cap_redraws=int(cnt['cap_redraws']), band_redraws=int(cnt['band_redraws']),
                sku_screen_gave_up=int(cnt.get('sku_screen_gave_up', 0)),
                rival_counts_by_sub={s: int(((it.sub == k) & rmask).sum()) for k, s in enumerate(subs)},
                entrant_counts_by_sub={s: int(((it.sub == k) & (it.owner > shops.R)).sum()) for k, s in enumerate(subs)},
                reserve_counts_by_sub={s: int(((it.sub == k) & (it.owner == -1)).sum()) for k, s in enumerate(subs)},
                weights_in_band=float(win.mean()), gm=float(riv.gm_cat), gm_band=tuple(SPEC['cat_gm'][c]),
                L_c=float(L_c), b_Wc_first=float(ct['b_Wc']), b_Wc_used=float(b_Wc),
                contribution_margin=float(pi[rmask].sum() / (it.P_ref[rmask]).sum()),
                mean_P_rival=float(it.P_ref[rmask].mean()), dim_weight_share=float((it.bill_lb > it.weight_lb + 1e-9).mean()),
                E_redraws=ediag['ej_redraws'], E_screen_failed=ediag['ej_screen_failed'],
                E_floor_binds=ediag['E_floor_binds'], W_floor_binds=int((fb & tc).sum()), W_cap_binds=int((cb & tc).sum()),
                n_rival=int(rmask.sum()), n_entrant=int((it.owner > shops.R).sum()), n_reserve=int((it.owner == -1).sum()),
                timing_s=time.time() - t0)
    targets = dict(ct)
    targets.update(L_c=float(L_c), b_Wc_used=float(b_Wc), gm=float(riv.gm_cat), v_j=v_all, e_j=ediag['e_j'],
                   W_r=r, R=int(R))
    cw = S.CatWorld(c=c, ci=ci, items=it, shops=shops, params=par, wholesale=ws, targets=targets, diag=dict(A=diag))
    return cw, diag


def generate_block_A(seed, overrides=None):
    """Run A0-A5 for one world (DESIGN.md 3.1) and return a state.World ready for calibrate.calibrate_world.

    overrides: {'world': {...}, 'cat': {c: {...}}} target overrides (s11.4 held-out hook, sensitivity runs)."""
    t0 = time.time()
    ov = dict(overrides or {})
    wt = draw_world_targets(seed)
    for k, v in sorted(ov.get('world', {}).items()):
        wt[k] = v
    if 'w_seg' in ov.get('world', {}):
        a = np.array(SPEC['a_seg'], float)
        wt['w_seg'] = np.asarray(wt['w_seg'], float)
        wt['a_seg_norm'] = a / float(wt['w_seg'] @ a)
    cats, diagA, timing = {}, {}, {}
    for c in CATS:
        ct = draw_category_targets(seed, c, wt)
        for k, v in sorted(ov.get('cat', {}).get(c, {}).items()):
            ct[k] = v
        if 'eps_c' in ov.get('cat', {}).get(c, {}) and 'cpc_ref' not in ov['cat'][c]:
            ct['cpc_ref'] = SPEC['cpc0'][c] * math.exp(ct['eps_c'])
        cw, d = _block_A_category(seed, c, wt, ct)
        cats[c] = cw
        diagA[c] = d
        timing[c] = d['timing_s']
    params = dict(a_seg_norm=np.asarray(wt['a_seg_norm'], float), omega=float(wt['omega']),
                  sba7a_open_day=int(C.gen(seed, 'credit').integers(SPEC['sba_7a']['open_day'][0],
                                                                    SPEC['sba_7a']['open_day'][1] + 1)))
    w = S.World(seed=int(seed), version='0.5-blockA', cats=cats, targets=wt, params=params,
                threepl_quotes=logistics.threepl_quotes(seed),
                diag=dict(A=diagA, timing=dict(block_A=None, block_A_by_cat=timing), converged=None, discarded=False,
                          discard_causes=[], rounds=0))
    v = pi_cb_refuse(w)
    w.params['pi_cb_refuse'] = v
    for c in cats:
        cats[c].params.pi_cb_refuse = v
    w.diag['timing']['block_A'] = time.time() - t0
    return w


# =====================================================================================================================
# D114: s11.1 step 5 "c0_j <= 0: the rival's item is swapped for another template of the same subcategory, back to the
# loop".  The swap EXCHANGES the static rows of the failing rival item j and of a reserve template r of the same
# subcategory: row j (still owned by shop s) receives r's template and all of r's template-level draws (price, weight,
# volume, postage, F, L, m, E, zeta, quality, HTS, MOQs, alpha warm start); row r (reserve) receives the failing template,
# which is then judged by the reserve rule of step 5 (offered = False if its c0 <= 0 there).  Row-bound fields stay:
# owner, list_rank (D54 permutation slot of the reserve row), A_years (the rival slot's listing age); q_rev is re-based on
# the new owner's shop factor (item noise kept); solved / derived fields (c0, q_r, offered, units_ref, theta_ref, delta)
# are reset.  The candidate r is drawn uniformly (gen(seed, 'swap', ci, j, attempt)) among the subcategory's reserve
# templates whose PREDICTED c0 at the host's monthly shipment, (m_r - rate_s cbm_r) / (1 + duty_r) with rate_s = the
# shipment's freight + fees per CBM, is >= SWAP_MARGIN m_r, and that were never swapped out of a rival.
# =====================================================================================================================
SWAP_MARGIN = 0.10          # INVENTED (D114): predicted c0 >= 10 % of m_r, against mode / rate changes after the swap
_ROW_BOUND = ('owner', 'list_rank', 'A_years')
_RESET_NAN = ('c0', 'q_r', 'q_ship', 'units_ref', 'theta_ref', 'delta')


def _item_fields(it):
    out = []
    for name in it.__dataclass_fields__:
        if name == 'n':
            continue
        v = getattr(it, name)
        if v is None:
            continue
        if isinstance(v, list) and len(v) == it.n:
            out.append(name)
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == it.n:
            out.append(name)
    return out


def swap_candidates(cw, j, rate_per_cbm, tried=(), margin=SWAP_MARGIN):
    """reserve rows of j's subcategory whose predicted c0 at rate_per_cbm ($ per CBM of the host's monthly shipment) is
    >= margin x m (never-swapped templates only).  Returns (rows, predicted c0)."""
    it = cw.items
    k = int(it.sub[j])
    cand = np.flatnonzero((np.asarray(it.owner) == -1) & (np.asarray(it.sub) == k))
    cand = np.array([r for r in cand if str(it.tid[r]) not in set(tried)], int)
    if not len(cand):
        return cand, np.zeros(0)
    cbm = np.asarray(it.vol_in3, float)[cand] * logistics.IN3_CBM
    m = np.asarray(it.m, float)[cand]
    c0p = (m - float(rate_per_cbm) * cbm) / (1.0 + np.asarray(it.duty0, float)[cand])
    ok = c0p >= margin * m
    return cand[ok], c0p[ok]


def swap_template(world, c, j, r):
    """exchange the template content of rival row j and reserve row r (D114); returns (old tid, new tid)."""
    cw = world.cats[c]
    it, sh = cw.items, cw.shops
    s = int(it.owner[j])
    assert s >= 1 and int(it.owner[r]) == -1 and int(it.sub[j]) == int(it.sub[r])
    old, new = str(it.tid[j]), str(it.tid[r])
    noise_j = float(it.q_rev[j]) / float(sh.q_rev_sc[s])
    noise_r = float(it.q_rev[r]) / float(sh.q_rev_sc[0])
    for name in _item_fields(it):
        if name in _ROW_BOUND:
            continue
        a = getattr(it, name)
        if isinstance(a, list):
            a[j], a[r] = a[r], a[j]
        else:
            tmp = np.array(a[j], copy=True)
            a[j] = a[r]
            a[r] = tmp
    it.q_rev[j] = float(sh.q_rev_sc[s]) * noise_r
    it.q_rev[r] = float(sh.q_rev_sc[0]) * noise_j
    for name in _RESET_NAN:
        a = getattr(it, name, None)
        if a is not None:
            a[j] = np.nan
            a[r] = np.nan
    it.offered[j] = False
    it.offered[r] = True
    d = world.diag.setdefault('swaps', [])
    d.append(dict(c=c, row=int(j), shop=s, old=old, new=new))
    return old, new
