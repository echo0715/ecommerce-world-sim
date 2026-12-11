"""sim05.state -- the shared data model (FROZEN rev 2, architect; WP1 may add optional fields with defaults).

Static world data (built once by world.build_world, read-only at runtime) and the dynamic per-category market state
(rivals and our shop in the same arrays).  Conventions (DESIGN.md 1.3):

* per-category item arrays cover EVERY template the world uses in the category: rival items and all reserve templates;
  `owner[j]` is -1 for a reserve template (the agent may list it), else the shop index s.
* shop index s: 0 = our shop, 1..R active rivals, R+1..R+E dormant entrants.
* k is the subcategory 0..8 within the category (code common.SUBS_OF[c][k]); g region 0..3 (NE, MW, S, W); seg 0..2.
* money $, days int, weight lb, volume in^3, rates per day unless the field name says otherwise.

The `alloc` constructors give correctly typed zero / nan arrays; producers fill them.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

NSUB = 9
NREG = 4
NSEG = 3


def _f(n, v=np.nan):
    return np.full(n, v, dtype=np.float64)


def _i(n, v=0, dt=np.int32):
    return np.full(n, v, dtype=dt)


def _b(n, v=False):
    return np.full(n, v, dtype=bool)


# =====================================================================================================================
# static world
# =====================================================================================================================
@dataclass
class ItemStatic:
    """All templates of one category used in one world.  Shapes [n] unless stated.

    tid (str), sub (k 0..8), owner (-1 reserve / s), name (str), hts (str), duty0 (MFN + 301 list = scored-track day-0
    tariff), two_channel (bool, s9 channel 'AB'), case_pack (int), textile (bool, theta x 1.3), child_test ('' / 'toys' /
    'baby_apparel');
    p_ref ($ item price p_j, 2023 base), ship_ref ($ customer-paid table postage, population-weighted), P_ref (= p_ref +
    ship_ref = pbar[j,0]), weight_lb, vol_in3, bill_lb, post_by_region [n,4] ($ per region on the 2023-07-09 list),
    F ($ per order: pick-pack survey mean + 0.30 + ship + ret * ship, s11.1), L (book-implied elasticity), m (= c_D,j(0),
    reference landed unit cost), gm (1 - m/p), E (true shop-wide elasticity, latent), alpha (latent), zeta (latent item
    utility component), delta (latent: d_level + u_owner + zeta; reserve: d_level + zeta), quality (q[j], latent),
    q_rev (review probability per order, latent), units_ref (expected units/day in the calibration state, latent),
    theta_ref [n, 3] (repeat acceptance reference per alpha segment, latent; rev 2, D64), W0 ($ wholesale price at day 0,
    nan for A-only), c0 ($ reference FOB at the tier containing q_r), offered (reserve template open to the agent:
    c0 > 0), list_rank (procurement-platform default order within k, public), A_years (rival listing age in years; nan
    for reserve), size_word (str);
    rev 2 (D71): custom_moq, spot_moq (template-level MOQs, public on the platform listing; every supplier of the template
    uses them), q_r (units: rival-equivalent order quantity max(custom_moq, 30-day calibration-state units) whose tier
    carries c0 and c0_u, s9.1);
    round 5 (CD2, additive): q_ship (units per month of the item in its rival's s11.1 step-5 consolidated shipment of
    the calibration state: 30 x units_ref inside the shop's K_vis window, 0 outside; nan for reserve templates and
    dormant entrants, which are added alone to the median rival's shipment; None before calibrate.solve_c0)."""
    n: int
    tid: np.ndarray
    sub: np.ndarray
    owner: np.ndarray
    name: list
    hts: list
    duty0: np.ndarray
    two_channel: np.ndarray
    case_pack: np.ndarray
    textile: np.ndarray
    child_test: list
    p_ref: np.ndarray
    ship_ref: np.ndarray
    P_ref: np.ndarray
    weight_lb: np.ndarray
    vol_in3: np.ndarray
    bill_lb: np.ndarray
    post_by_region: np.ndarray
    F: np.ndarray
    L: np.ndarray
    m: np.ndarray
    gm: np.ndarray
    E: np.ndarray
    alpha: np.ndarray
    zeta: np.ndarray
    delta: np.ndarray
    quality: np.ndarray
    q_rev: np.ndarray
    units_ref: np.ndarray
    theta_ref: np.ndarray
    W0: np.ndarray
    c0: np.ndarray
    offered: np.ndarray
    list_rank: np.ndarray
    A_years: np.ndarray
    size_word: list
    custom_moq: np.ndarray = None
    spot_moq: np.ndarray = None
    q_r: np.ndarray = None
    q_ship: np.ndarray = None

    @classmethod
    def alloc(cls, n):
        return cls(n=n, tid=np.array([''] * n, dtype=object), sub=_i(n, 0, np.int8), owner=_i(n, -1, np.int16),
                   name=[''] * n, hts=[''] * n, duty0=_f(n, 0.0), two_channel=_b(n), case_pack=_i(n, 1),
                   textile=_b(n), child_test=[''] * n, p_ref=_f(n), ship_ref=_f(n), P_ref=_f(n), weight_lb=_f(n),
                   vol_in3=_f(n), bill_lb=_f(n), post_by_region=np.full((n, NREG), np.nan), F=_f(n), L=_f(n), m=_f(n),
                   gm=_f(n), E=_f(n), alpha=_f(n), zeta=_f(n), delta=_f(n), quality=_f(n), q_rev=_f(n),
                   units_ref=_f(n), theta_ref=np.full((n, NSEG), np.nan), W0=_f(n), c0=_f(n), offered=_b(n),
                   list_rank=_i(n, 0), A_years=_f(n), size_word=[''] * n, custom_moq=_i(n, 0), spot_moq=_i(n, 0),
                   q_r=_f(n))


@dataclass
class ShopStatic:
    """Shops of one category.  Shapes [S] (S = 1 + R + E).

    kind ('us' / 'rival' / 'entrant'), public_id (str, e.g. 'toys-r3'; ours 'us'), Rev_target ($/yr, latent), u_s (latent;
    ours 0), algo (algorithmic pricer), hazard (cost-plus daily repricing probability), b_s, tau_s (days between algorithmic
    updates), phase (update phase 0..tau_s-1), promo_p (weekly promo start probability), leniency (rivals fixed; ours set
    by the agent), age_years, q_rev_sc (shop review rate, latent), promise_days (rivals), ontime, late_mean,
    rho_cp, rho_a (cost pass-through exponents), ad_eps (eps_ad of the DS budget rule), sub_counts [S, 9] (items per k)."""
    S: int
    R: int
    kind: list
    public_id: list
    Rev_target: np.ndarray
    u_s: np.ndarray
    algo: np.ndarray
    hazard: np.ndarray
    b_s: np.ndarray
    tau_s: np.ndarray
    phase: np.ndarray
    promo_p: np.ndarray
    leniency: np.ndarray
    age_years: np.ndarray
    q_rev_sc: np.ndarray
    promise_days: np.ndarray
    ontime: np.ndarray
    late_mean: np.ndarray
    rho_cp: np.ndarray
    rho_a: np.ndarray
    ad_eps: np.ndarray
    sub_counts: np.ndarray

    @classmethod
    def alloc(cls, S, R):
        return cls(S=S, R=R, kind=['us'] + ['rival'] * R + ['entrant'] * (S - 1 - R),
                   public_id=['us'] + [''] * (S - 1), Rev_target=_f(S), u_s=_f(S, 0.0), algo=_b(S), hazard=_f(S),
                   b_s=_f(S), tau_s=_i(S, 1), phase=_i(S, 0), promo_p=_f(S), leniency=_f(S), age_years=_f(S),
                   q_rev_sc=_f(S), promise_days=_i(S, 5), ontime=_f(S, 1.0), late_mean=_f(S, 0.0), rho_cp=_f(S),
                   rho_a=_f(S), ad_eps=_f(S, 0.0), sub_counts=np.zeros((S, NSUB), np.int32))


@dataclass
class CatParams:
    """Solved / drawn parameters of one category (latent).  Scalars unless stated.

    M (new category shoppers per day at season 1), conv (target), d_level, sigma, sigma_b, beta_r, beta_n, beta_0,
    beta_deal, lambda_loss (per item cap applied), beta_len, beta_d (world value), rho0, rho_pol, a_rate, bg_r, bg_a, bg_b,
    lapse_daily, theta_ref_shop [S, 9, 3] (per shop, subcategory and alpha segment; rev 2, D64), cpc_ref, mu_bid,
    sigma_bid, kbar, psi, a_max, kappa_org_med, Zd_med, ret, keep (= 1 - ret - phi), den (= 1 - ret + ret u_nr), g_c, eta,
    AOV, rep, w_dem [9], season [365] (S_day), peak [365] (H_norm), month_index [12], h_backcast [9] (s11.5 item 9),
    pi_cb_refuse (world value copied);
    rev 2: theta_def_rival (rival per-order defect probability, D67), thin_bound (q1, q2, q3): world-fixed thinning bound
    components of our candidate stream (D58: q1 = min(1, 1.5 kappa_org_med), q2 = (1 - q1) a_max, q3 = (1 - q1)(1 - a_max)
    min(1, 2.5 ctr1); p_hi = q1 + q2 + q3), rep_shop [S] (steady-state repeat share of each rival's revenue, D65),
    e_LR_own [S] (achieved own long-run ad elasticities, D57)."""
    M: float = np.nan
    conv: float = np.nan
    d_level: float = np.nan
    sigma: float = np.nan
    sigma_b: float = np.nan
    beta_r: float = np.nan
    beta_n: float = np.nan
    beta_0: float = np.nan
    beta_deal: float = np.nan
    lambda_loss: float = np.nan
    beta_len: float = np.nan
    beta_d: float = np.nan
    rho0: float = np.nan
    rho_pol: float = np.nan
    a_rate: float = np.nan
    bg_r: float = np.nan
    bg_a: float = np.nan
    bg_b: float = np.nan
    lapse_daily: float = np.nan
    theta_ref_shop: Optional[np.ndarray] = None
    cpc_ref: float = np.nan
    mu_bid: float = np.nan
    sigma_bid: float = np.nan
    kbar: float = np.nan
    psi: float = np.nan
    a_max: float = np.nan
    kappa_org_med: float = np.nan
    Zd_med: float = np.nan
    ret: float = np.nan
    keep: float = np.nan
    den: float = np.nan
    g_c: float = np.nan
    eta: float = np.nan
    AOV: float = np.nan
    rep: float = np.nan
    w_dem: Optional[np.ndarray] = None
    season: Optional[np.ndarray] = None
    peak: Optional[np.ndarray] = None
    month_index: Optional[np.ndarray] = None
    h_backcast: Optional[np.ndarray] = None
    pi_cb_refuse: float = np.nan
    theta_def_rival: float = np.nan
    thin_bound: Optional[Tuple[float, float, float]] = None
    rep_shop: Optional[np.ndarray] = None
    e_LR_own: Optional[np.ndarray] = None


@dataclass
class SupplierTable:
    """Supplier pools of the offered reserve templates of one category (s9.0).  Shapes [U] or [U, 4].

    item (j), kind (0 factory / 1 trader), certified, years, eps (eps_u), c0_u ($ quote centre at the rival tier),
    n_tiers (3 or 4), tier_q [U,4] (break quantities, custom), tier_price [U,4] ($ custom unit price per tier),
    kappa, theta_u (latent defect rate), floor_frac (latent), patience (latent, counteroffers per 30 days), fraud (latent),
    spot_moq, custom_moq (= the template's MOQs, D71), lead_spot, lead_custom (base production days), guaranteed (spot
    listing carries "Guaranteed"),
    raise_frac (latent after-sample raise, 0 if none), reply_p (public tag is derived from it), list_lo, list_hi
    ($ public listing price range)."""
    U: int
    item: np.ndarray
    kind: np.ndarray
    certified: np.ndarray
    years: np.ndarray
    eps: np.ndarray
    c0_u: np.ndarray
    n_tiers: np.ndarray
    tier_q: np.ndarray
    tier_price: np.ndarray
    kappa: np.ndarray
    theta_u: np.ndarray
    floor_frac: np.ndarray
    patience: np.ndarray
    fraud: np.ndarray
    spot_moq: np.ndarray
    custom_moq: np.ndarray
    lead_spot: np.ndarray
    lead_custom: np.ndarray
    guaranteed: np.ndarray
    raise_frac: np.ndarray
    reply_p: np.ndarray
    list_lo: np.ndarray
    list_hi: np.ndarray
    fraud_kind: np.ndarray = None      # rev 2 (D91): 0 honest, 1 never ships, 2 ships wrong goods (latent)

    @classmethod
    def alloc(cls, U):
        return cls(U=U, item=_i(U, -1), kind=_i(U, 0, np.int8), certified=_b(U), years=_f(U), eps=_f(U), c0_u=_f(U),
                   n_tiers=_i(U, 3, np.int8), tier_q=np.zeros((U, 4)), tier_price=np.full((U, 4), np.nan),
                   kappa=_f(U), theta_u=_f(U), floor_frac=_f(U), patience=_i(U, 3, np.int8), fraud=_b(U),
                   spot_moq=_i(U, 1), custom_moq=_i(U, 100), lead_spot=_f(U, 7.0), lead_custom=_f(U, 25.0),
                   guaranteed=_b(U), raise_frac=_f(U, 0.0), reply_p=_f(U), list_lo=_f(U), list_hi=_f(U),
                   fraud_kind=_i(U, 0, np.int8))


@dataclass
class WholesaleConfig:
    """s9.2 structure of one category.  brand_of_item [n] (-1: category wholesaler only / not two-channel; else Faire
    brand index), brand_min [B] ($), brand_credit (new-store credit $), ws_min (category wholesaler minimum rule dict),
    s_c, delta_c, lag_days, instock_normal [n], instock_shock [n], oos_weeks [n] (latent per item)."""
    brand_of_item: np.ndarray
    brand_min: np.ndarray
    brand_credit: float
    ws_min: dict
    s_c: float
    delta_c: float
    lag_days: float
    instock_normal: np.ndarray
    instock_shock: np.ndarray
    oos_weeks: np.ndarray


@dataclass
class CatWorld:
    """One category of one world."""
    c: str
    ci: int
    items: ItemStatic
    shops: ShopStatic
    params: CatParams
    suppliers: Optional[SupplierTable] = None
    wholesale: Optional[WholesaleConfig] = None
    targets: Dict[str, Any] = field(default_factory=dict)   # drawn targets (conv, repeat52, dip, s_aw, share_org, ...)
    diag: Dict[str, Any] = field(default_factory=dict)      # block A counters, calibration rounds, post-steps


@dataclass
class WarmHistory:
    """Public-page history of one category over the warm-up days -91..-1 (rev 2, critique 14), for tools.price_history,
    trends and traffic estimates on day 0.  The Sim keeps the same structure, preallocated over the run (append-only;
    tools read views [0:t+1]).  Rival items only (rival_idx [nr] = item indices with owner > 0), float32 where noted.

    days [D]; rival_idx [nr]; p [D, nr] (posted item price), shipfee [D, nr], strike [D, nr] (regular price shown during a
    promotion, nan otherwise), in_stock [D, nr] bool, rating1 [D, nr] (displayed rating, 1 decimal), n_reviews [D, nr]
    (int, displayed count = nrev_total), searches [D, nterm] (S_t, expected searches of each term, rounded; s17),
    visits [D, S] (expected visits per shop: first visits of new shoppers + returning occasions; traffic tool truth),
    first_slot_cpc: list per term of 1-d arrays (sampled first-slot CPCs of the day's auctions, AUCTION_STATS; keyword tool),
    revenue [D, S] (LATENT: true revenue per shop, for acceptance only -- never reachable from a policy)."""
    days: np.ndarray
    rival_idx: np.ndarray
    p: np.ndarray
    shipfee: np.ndarray
    strike: np.ndarray
    in_stock: np.ndarray
    rating1: np.ndarray
    n_reviews: np.ndarray
    searches: np.ndarray
    visits: np.ndarray
    first_slot_cpc: list
    revenue: np.ndarray

    @classmethod
    def alloc(cls, days, rival_idx, nterm, S):
        D, nr = len(days), len(rival_idx)
        f = lambda *sh: np.full(sh, np.nan, dtype=np.float32)
        return cls(days=np.asarray(days), rival_idx=np.asarray(rival_idx), p=f(D, nr), shipfee=f(D, nr), strike=f(D, nr),
                   in_stock=np.zeros((D, nr), bool), rating1=f(D, nr), n_reviews=np.zeros((D, nr), np.int32),
                   searches=np.zeros((D, nterm), np.float32), visits=np.zeros((D, S), np.float32),
                   first_slot_cpc=[[] for _ in range(nterm)], revenue=np.zeros((D, S)))


@dataclass
class World:
    """One generated and calibrated world.

    targets: world-level draws (a_W, lambda_G, e_LR, beta_d, e_rating, e_nrev, H_lapse, passthrough, share_algo, rho_ref,
    lift_len, w_seg [3], cat_share [3], cpc_trend, K0); params: world-level derived values (a_seg_norm [3], omega,
    pi_cb_refuse, sba7a_open_day); threepl_quotes: list of 3 dicts (fees per item of constants SPEC threepl_survey + setup);
    warm: {c: MarketState} at the end of day -1; backcast: {c: {...}} search backcast parameters; diag: world-level
    diagnostics (timing, converged, discarded, discard_causes); provenance: merged registries;
    rev 2: warm_history {c: WarmHistory} (public-page history of the warm-up); cost_base {c: dict(month_start [M] (abs
    day), cD [M, n], W [M, n])}: c_D,j(t) and W_j(t) precomputed per calendar month on the BASE paths over [-91, 1460)
    (critique 27; a Sim with shocks recomputes them once at start, never inside the loop); shocks: list of shock dicts
    drawn from constants.SHOCK_CATALOGUE for the report-only shock track (D88)."""
    seed: int
    version: str
    cats: Dict[str, CatWorld]
    targets: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    threepl_quotes: List[dict] = field(default_factory=list)
    warm: Dict[str, Any] = field(default_factory=dict)
    backcast: Dict[str, Any] = field(default_factory=dict)
    diag: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    warm_history: Dict[str, Any] = field(default_factory=dict)
    cost_base: Dict[str, Any] = field(default_factory=dict)
    shocks: List[dict] = field(default_factory=list)

    def tid_index(self):
        """{tid: (c, j)} over all categories."""
        return {str(t): (c, j) for c, cw in self.cats.items() for j, t in enumerate(cw.items.tid)}


# =====================================================================================================================
# dynamic market state (one per category)
# =====================================================================================================================
@dataclass
class ItemDyn:
    """Dynamic item state, shapes [n] (same order as ItemStatic).

    p, shipfee, P (= p + shipfee) current; regular_P (rivals: regular total, shown as the strike price during a promo;
    ours = P); pref (memory price, total); promo_until (last promo day, -1 none); promo_depth; deal_ring [90, n] (uint8, 1 =
    deal day; index t % 90); units_ring [28, n] (expected units for rivals, realised for ours; index t % 28);
    units_yday (units of day t-1); nrev_ring [365, n] (reviews received per day, INTEGER-valued for every shop: rivals'
    are Poisson arrivals with world-keyed uniforms, D51 rev 2; index t % 365); nrev365; nrev_total;
    rate_w, rate_ws (sum of exp(-age/180) and of exp(-age/180) * stars over all reviews: rating_eff = (m 4 + rate_ws) /
    (m + rate_w)); listed; list_day; in_stock (rivals always True, D5; ours: on-hand > 0 at the 3PL and store open);
    cost_last (cost-plus: cost at the last repricing), anchor0, cost0 (algorithmic anchor and cost at day 0)."""
    n: int
    p: np.ndarray
    shipfee: np.ndarray
    P: np.ndarray
    regular_P: np.ndarray
    pref: np.ndarray
    promo_until: np.ndarray
    promo_depth: np.ndarray
    deal_ring: np.ndarray
    units_ring: np.ndarray
    units_yday: np.ndarray
    nrev_ring: np.ndarray
    nrev365: np.ndarray
    nrev_total: np.ndarray
    rate_w: np.ndarray
    rate_ws: np.ndarray
    listed: np.ndarray
    list_day: np.ndarray
    in_stock: np.ndarray
    cost_last: np.ndarray
    anchor0: np.ndarray
    cost0: np.ndarray

    @classmethod
    def alloc(cls, n):
        return cls(n=n, p=_f(n), shipfee=_f(n), P=_f(n), regular_P=_f(n), pref=_f(n), promo_until=_i(n, -1),
                   promo_depth=_f(n, 0.0), deal_ring=np.zeros((90, n), np.uint8), units_ring=np.zeros((28, n)),
                   units_yday=_f(n, 0.0), nrev_ring=np.zeros((365, n)), nrev365=_f(n, 0.0), nrev_total=_f(n, 0.0),
                   rate_w=_f(n, 0.0), rate_ws=_f(n, 0.0), listed=_b(n), list_day=_i(n, -10 ** 6), in_stock=_b(n),
                   cost_last=_f(n), anchor0=_f(n), cost0=_f(n))


@dataclass
class ShopDyn:
    """Dynamic shop state, shapes [S].

    active; Zd [S] (demand stock of the shop in this category, $), G (awareness stock), orders_total, a_org, a_aw (today's
    reach, set at T4), d_eff [S, 4] (effective delivery days per region), ontime_90, late_mean_90, leniency, promise_days,
    fast_promise, low_share_days, high_margin_days (category counter in [0]), entered_day, exited_day,
    revenue_ring [180, S] (daily revenue; index t % 180), ad_quality (ours ramps, rivals 1.0), first_click_day, clicks_total,
    store_open (ours: Shopify on, processor not closed, 3PL live and not suspended)."""
    S: int
    active: np.ndarray
    Zd: np.ndarray
    G: np.ndarray
    orders_total: np.ndarray
    a_org: np.ndarray
    a_aw: np.ndarray
    d_eff: np.ndarray
    ontime_90: np.ndarray
    late_mean_90: np.ndarray
    leniency: np.ndarray
    promise_days: np.ndarray
    fast_promise: np.ndarray
    low_share_days: np.ndarray
    high_margin_days: np.ndarray
    entered_day: np.ndarray
    exited_day: np.ndarray
    revenue_ring: np.ndarray
    ad_quality: np.ndarray
    first_click_day: np.ndarray
    clicks_total: np.ndarray
    store_open: np.ndarray

    @classmethod
    def alloc(cls, S):
        return cls(S=S, active=_b(S), Zd=_f(S, 0.0), G=_f(S, 0.0), orders_total=_f(S, 0.0), a_org=_f(S, 0.0),
                   a_aw=_f(S, 0.0), d_eff=np.zeros((S, NREG)), ontime_90=_f(S, 1.0), late_mean_90=_f(S, 0.0),
                   leniency=_f(S, 0.5), promise_days=_i(S, 5), fast_promise=_b(S), low_share_days=_i(S, 0),
                   high_margin_days=_i(S, 0), entered_day=_i(S, -10 ** 6), exited_day=_i(S, 10 ** 6),
                   revenue_ring=np.zeros((180, S)), ad_quality=_f(S, 1.0), first_click_day=_i(S, -1),
                   clicks_total=_f(S, 0.0), store_open=_b(S, True))


@dataclass
class AdBook:
    """Search terms of one category and every shop's bids and budgets on them.

    terms: list of TermId tuples -- the 9 head terms ('head', code) first, then ('brand', public_id) for every shop of the
    category (ours: ('brand', 'us'), shared id across categories, D9).  bid [nterm, S], budget [nterm, S] ($/day);
    spend, clicks, impressions_w (slot-CTR-weighted impressions, s2 G), searches_exp [nterm] (expected searches of the day,
    s17 S_t), first_slot_cpc (list of arrays per term, last 30 days, for the keyword tool), bid_changed_day [nterm] (ours,
    learning period start)."""
    terms: list
    bid: np.ndarray
    budget: np.ndarray
    spend: np.ndarray
    clicks: np.ndarray
    impressions_w: np.ndarray
    searches_exp: np.ndarray
    first_slot_cpc: list
    bid_changed_day: np.ndarray

    @classmethod
    def alloc(cls, terms, S):
        n = len(terms)
        return cls(terms=list(terms), bid=np.zeros((n, S)), budget=np.zeros((n, S)), spend=np.zeros((n, S)),
                   clicks=np.zeros((n, S)), impressions_w=np.zeros((n, S)), searches_exp=np.zeros(n),
                   first_slot_cpc=[[] for _ in range(n)], bid_changed_day=_i(n, -10 ** 6))


@dataclass
class CustomerGrid:
    """Rivals' customers as expected alive mass on a fixed (lambda, p) quantile grid (BG/NBD + lapse is memoryless given
    (lambda, p, alive), so this is exact in expectation).  lam [nL] (per week), p [nP], w [nL, nP] (cell weights of a new
    customer, sum 1), mass [S, nL, nP] (alive customers), seg_w [S, 3] (segment mix of the shop's base), reg_w [S, 4]."""
    lam: np.ndarray
    p: np.ndarray
    w: np.ndarray
    mass: np.ndarray
    seg_w: np.ndarray
    reg_w: np.ndarray

    @classmethod
    def alloc(cls, S, nL, nP):
        return cls(lam=np.zeros(nL), p=np.zeros(nP), w=np.full((nL, nP), 1.0 / (nL * nP)), mass=np.zeros((S, nL, nP)),
                   seg_w=np.full((S, NSEG), 1.0 / NSEG), reg_w=np.full((S, NREG), 0.25))


@dataclass
class OurCustomers:
    """Our customers of one category (sampled individuals), capacity-grown arrays, first `n` valid.

    cid (uint64), lam (per week), p, seg, reg, alive, lapse_day, mult (delivery-speed factor on lam), born_day, n_orders,
    no_repeat (refused-return chargeback: never buys again), want_ring [14, cap], oos_ring [14, cap] (13-month window in
    30-day buckets, s4)."""
    n: int
    cid: np.ndarray
    lam: np.ndarray
    p: np.ndarray
    seg: np.ndarray
    reg: np.ndarray
    alive: np.ndarray
    lapse_day: np.ndarray
    mult: np.ndarray
    born_day: np.ndarray
    n_orders: np.ndarray
    no_repeat: np.ndarray
    want_ring: np.ndarray
    oos_ring: np.ndarray

    @classmethod
    def alloc(cls, cap=1024):
        return cls(n=0, cid=np.zeros(cap, np.uint64), lam=_f(cap, 0.0), p=_f(cap, 0.0), seg=_i(cap, 0, np.int8),
                   reg=_i(cap, 0, np.int8), alive=_b(cap), lapse_day=_i(cap, 10 ** 7), mult=_f(cap, 1.0),
                   born_day=_i(cap, 0), n_orders=_i(cap, 0), no_repeat=_b(cap), want_ring=np.zeros((14, cap)),
                   oos_ring=np.zeros((14, cap)))


@dataclass
class MarketState:
    """Everything demand / ads / rivals need for one category on one day.

    display: {(s, k): np.ndarray of item indices in display order (all listed items of shop s in k; the K_vis window is
    taken over the in-stock ones at choice time)}; our_order: {k: list of tids} agent display order (None = default);
    rival_cost: [n] current c_D,j(t) of every item; extra: free dict for module-private caches (never read across modules)."""
    c: str
    day: int
    items: ItemDyn
    shops: ShopDyn
    ads: AdBook
    rcust: CustomerGrid
    ours: OurCustomers
    display: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    our_order: Dict[int, Any] = field(default_factory=dict)
    rival_cost: Optional[np.ndarray] = None
    extra: Dict[str, Any] = field(default_factory=dict)


# diag keys every producer must fill (read by accept_v05; see DESIGN.md 3.1-3.2 and section 5)
DIAG_KEYS = dict(
    world=('timing', 'converged', 'discarded', 'discard_causes', 'rounds', 'pi_cb_refuse'),
    cat_A=('first_draw_passed', 'bWc_redraws', 'category_restarts', 'item_redraws', 'templates_exhausted',
           'coverage_moves', 'cap_redraws', 'rival_counts_by_sub', 'reserve_counts_by_sub', 'weights_in_band'),
    cat_calib=('rounds', 'targets', 'achieved', 'rel_err', 'gruen_fallback_gap', 'a_max_feasible', 'converged',
               'template_failures', 'c0_failures', 'passthrough_achieved', 'passthrough_evals', 'e_LR_own',
               'rep_shop', 'timing', 'gruen_fallback', 'gruen_own_gap'),
)
