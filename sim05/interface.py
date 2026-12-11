"""sim05.interface -- what a policy sees and what it can do (FROZEN rev 2, architect; WP1 may add optional fields).

    action = policy.act(t, obs)       # called at T11 of day t; applied at T0 of day t + 1 (s12)

The observation holds ONLY public information (s17) and the firm's own books.  No latent value may appear in it
(LATENT_NAMES; tests/test_interface.py walks the observation tree).  Sim (WP7) builds it, policies (WP6) read it.
Items are addressed by template id `tid` (e.g. 'T1-017'); rival items by their public id `pid` ('toys-r3/T1-042');
suppliers by `supplier_id` (int, world-unique); terms by TermId.
Every Action field defaults to "no change / nothing"; unknown or invalid requests are rejected at T0 and reported in the
next observation's `events` (kind 'rejected') -- never silently fixed.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

TermId = Tuple[str, str]            # ('head', 'T1') | ('brand', 'us') | ('brand', 'toys-r3')

# public constants shown to every policy (s13, s17)
PUBLIC = dict(bid_cap=25.0, price_cap_mult=5.0, promise_range=(1, 30), leniency_range=(0.0, 1.0), rfq_per_month=10,
              K_vis=12, research_minutes_per_role=240, n_roles=7, return_window_W_days=30, faire_free_return_days=60)

# names that must never appear anywhere in an Observation (latent / simulator-only quantities)
LATENT_NAMES = frozenset({
    'alpha', 'delta', 'zeta', 'E', 'L_true', 'pbar', 'P_ref', 'quality', 'q_rev', 'q_rev_sc', 'theta_ref', 'units_ref',
    'u_s', 'd_level', 'M', 'conv', 'sigma', 'sigma_b', 'beta_r', 'beta_n', 'beta_0', 'beta_deal', 'lambda_loss',
    'a_max', 'psi', 'kappa_org_med', 'cpc_ref', 'mu_bid', 'floor_frac', 'patience', 'theta_u', 'fraud', 'raise_frac',
    'Rev_target', 'rival_units', 'rival_revenue', 'rival_cost', 'c0', 'm', 'a_org', 'a_aw', 'G', 'Zd', 'instock_normal',
    'lapse_day', 'lam', 'p_drop', 'q_ship'})

# added by WP7: one world-unique supplier id scheme (the docstring says "supplier_id (int, world-unique)" but no helper
# existed).  WP3 owns the scheme (suppliers.supplier_id / split_supplier_id, suppliers.SUPPLIER_ID_BASE); these helpers
# must give the same ids -- sim.SimView.platform_listings uses suppliers.platform_listings when it exists.
SUPPLIER_ID_BASE = 1000000                                 # added by WP7: supplier_id = ci * 1,000,000 + SupplierTable row


def supplier_uid(ci, row):                                 # added by WP7: (category index, SupplierTable row) -> id
    return int(ci) * SUPPLIER_ID_BASE + int(row)


def supplier_row(uid):                                     # added by WP7: id -> (category index, SupplierTable row)
    return divmod(int(uid), SUPPLIER_ID_BASE)


# ===================================================================================================== requests
@dataclass
class Inquiry:
    """s9.0 direct inquiry to one supplier for quantity qty (custom or spot)."""
    supplier_id: int
    qty: int
    kind: str = 'custom'             # 'custom' | 'spot'


@dataclass
class RFQ:
    """s9.0 request for quotation on a template; at most 10 per calendar month."""
    tid: str
    qty: int
    kind: str = 'custom'


@dataclass
class SampleOrder:
    supplier_id: int
    tid: str
    kind: str = 'custom'


@dataclass
class Counter:
    """s9.0 counteroffer x ($ per unit) on a live quote."""
    quote_id: int
    price: float


@dataclass
class PurchaseOrder:
    """s9.0-9.1 factory order.  quote_id must be live and qty >= the quote tier's MOQ.  mode None = goods wait at the
    factory for a ShipmentBooking; else ship as soon as ready with that mode.  inspect: book a pre-shipment inspection."""
    quote_id: int
    qty: int
    mode: Optional[str] = None       # None | 'express' | 'air' | 'lcl' | 'fcl'
    inspect: bool = False
    pay_method: str = 'wire'         # 'wire' ($35) | 'card' (2.99 %)


@dataclass
class ShipmentBooking:
    """book one shipment of ready goods of several POs (any suppliers) with one mode; customs entries are formed by the
    s9.1 aggregation rule."""
    po_ids: List[int]
    mode: str


@dataclass
class WholesaleOrder:
    """s9.2: source 'cat' (category wholesaler of category c) or 'brand:<k>' (Faire brand k of category c)."""
    c: str
    source: str
    lines: Dict[str, int]            # tid -> units (case packs enforced)


@dataclass
class WholesaleReturn:
    order_id: int
    lines: Dict[str, int]


@dataclass
class ThreePLChoice:
    provider: int                    # 0..2 (public quotes)
    start_day: Optional[int] = None  # None = start onboarding at T0 of the next day


# ===================================================================================================== action
@dataclass
class Action:
    # listings and storefront (s13)
    list_items: List[str] = field(default_factory=list)
    delist_items: List[str] = field(default_factory=list)
    prices: Dict[str, float] = field(default_factory=dict)          # tid -> item price p (excl. ship fee)
    shipfees: Dict[str, float] = field(default_factory=dict)        # tid -> ship fee
    display_order: Dict[str, List[str]] = field(default_factory=dict)   # sub code -> tids (None-like empty = default)
    promise_days: Optional[int] = None
    fast_promise: Optional[bool] = None
    leniency: Optional[float] = None
    # ads (s2): bids and daily budgets per term; bid <= 25
    bids: Dict[TermId, float] = field(default_factory=dict)
    budgets: Dict[TermId, float] = field(default_factory=dict)
    # after-sales (s6)
    return_rule: Optional[str] = None                                # 'approve_all' | 'refuse_all' | 'manual'
    return_decisions: Dict[int, bool] = field(default_factory=dict)  # return id -> approve
    ticket_rule: Optional[str] = None                                # 'answer' | 'ignore'
    cancel_orders: List[int] = field(default_factory=list)
    # direct sourcing (s9.0-9.1)
    inquiries: List[Inquiry] = field(default_factory=list)
    rfqs: List[RFQ] = field(default_factory=list)
    samples: List[SampleOrder] = field(default_factory=list)
    counters: List[Counter] = field(default_factory=list)
    purchase_orders: List[PurchaseOrder] = field(default_factory=list)
    po_amendments: Dict[int, int] = field(default_factory=dict)      # po_id -> new qty (s9.1 "改单重新报价", D90)
    bookings: List[ShipmentBooking] = field(default_factory=list)
    test_requests: List[str] = field(default_factory=list)           # tids (a sample must be in hand, D20)
    escrow_claims: List[int] = field(default_factory=list)           # PO ids
    balance_payments: Optional[str] = None                           # 'auto' (default) | 'manual'
    pay_balances: List[int] = field(default_factory=list)            # PO ids (manual mode)
    # wholesale (s9.2)
    wholesale_orders: List[WholesaleOrder] = field(default_factory=list)
    wholesale_returns: List[WholesaleReturn] = field(default_factory=list)
    # firm set-up (s10, s13)
    threepl: Optional[ThreePLChoice] = None
    shopify_plan: Optional[str] = None                               # 'basic' | 'basic_annual' | 'grow' | 'advanced' | 'off' (D92)
    subscriptions: Dict[str, bool] = field(default_factory=dict)     # apps, office, accounting, bop, cyber, domain
    bond: Optional[str] = None                                       # 'single' | 'continuous'
    # finance (s10)
    credit_applications: List[str] = field(default_factory=list)     # 'sba_micro' | 'sba_7a' | 'online'
    credit_amounts: Dict[str, float] = field(default_factory=dict)   # requested amounts (default: maximum)
    accept_mca: bool = False
    prepay: Dict[str, float] = field(default_factory=dict)           # product -> $ (early repayment, no penalty)
    ad_account: Optional[bool] = None                                # add a payment method (unlocks the keyword tool)


# ===================================================================================================== observation
@dataclass
class Calendar:
    day: int
    doy: int
    weekday: int
    month: int
    year: int
    business_day: bool
    holiday: bool


@dataclass
class Observation:
    """Built by sim.Sim._observe(t).  rev 2 (critiques 13, 14): NOTHING market-side is handed out for free -- rival pages,
    rival stores, price histories, traffic estimates, procurement-platform and wholesale-platform listings and freight
    quotes are ToolBox calls that cost research minutes (s12, s17).  `public` is ONE static object built once per Sim and
    shared read-only between days (never copied); own-book histories are read-only numpy views [0:t+1] of append-only
    arrays preallocated over the run (never copied).

    public (static, read-only): constants (PUBLIC), threepl_quotes [3 dicts], shopify_plans, credit_menu,
        subscription_prices, category_stats {c: dict(ret (category return rate), u_nr, keep_basic (1 - ret - 0.029),
        census_month_index [12])}, usps (dict(tables: common.RATE_TABLES keys usable through tools.postage_quote,
        zone_by_region)), terms {c: [TermId]} (head and brand terms of the category).
    today: dict(indices: dict(fax, lcl, fbx, cpi, r_f, prime, cpc_index_public=None), usps_list (key in force),
        dim_divisor, tariff_extra {'*': add on every HTS line, hts: total add} (public surcharges in force, nonzero
        only; added at integration)) -- public index values of day t (Freightos FAX / FBX, CPI, DTB3, prime; s9.1,
        s10, s11.5).
    books: cash, liquidity, revolving_available, loans {product: balance}, processor_balance, reserve, payouts
        [(day, $)], bills [(creditor, due day, $)], overdue {creditor: $}, pl {c: {line: $}}, ledger {account: $}.
    shop: listed {tid: dict(p, shipfee, P, sub, list_day, on_hand, in_transit_A, in_transit_B, waitlist, lots
        [(qty, unit_cost, channel)], hidden (price above the s13 cap, D84))}, display_order, promise_days, fast_promise,
        leniency, plan, subscriptions, threepl {provider, status, live_day}, store_open, account_closed,
        suspended {creditor: bool}.
    sales: days (view), units {tid: view}, orders {tid: view}, revenue {tid: view}, returns (list), reviews (list of
        (day, tid, stars)), tickets (open list), customers_total, repeat_orders (view by day).
    ads: per term dict(bid, budget, spend, clicks, impressions, reported_orders, reported_revenue) as views; account
        dict(payment_method, spend_30d, suspended).
    supply: quotes [dict(quote_id, supplier_id, tid, kind, tiers [(q, price)], valid_until)], inquiries, rfqs
        (with monthly count), negotiations, samples, tests, pos [dict(po_id, stage, qty, ready_day, eta, ...)],
        ready_goods, shipments, entries, escrow_claims, wholesale_accounts {source: dict(terms, limit, outstanding,
        first_done, suspended)}, wholesale_orders.
    finance: applications [dict(product, status, decision_day)], mca_offer (dict or None), bond, formal_entries_12m.
    tools: tools.ToolBox bound to day t (research clock); answers of calls deferred yesterday arrive in `events`.
    events: list of dict(kind, ...) of day t (Bridge, s12 T11)."""
    calendar: Calendar
    public: Dict[str, Any]
    today: Dict[str, Any]
    books: Dict[str, Any]
    shop: Dict[str, Any]
    sales: Dict[str, Any]
    ads: Dict[str, Any]
    supply: Dict[str, Any]
    finance: Dict[str, Any]
    tools: Any
    events: List[dict]

    @property
    def day(self):
        return self.calendar.day


class SimViewProtocol(Protocol):
    """FROZEN read-only facade the Sim gives to tools.ToolBox (rev 2, critique 14).  Implemented by sim.SimView (WP7);
    fakes.FakeView implements it on a fake world for WP6 tests.  Every method returns PUBLIC-grade data or the latent
    truth a tool adds its s17 noise to (the ToolBox never returns latent values unchanged).  Days are absolute; ranges are
    [d0, d1).  `c` category name, `term` TermId, `pid` rival item public id 'shop/tid'."""
    world_seed: int
    run_seed: int
    day: int

    def expected_searches(self, c: str, term: TermId, d0: int, d1: int):
        """S_t of the term per day (float array [d1 - d0]): backcast before day -91, warm history -91..-1, the run's
        records from day 0 (s11.5 item 9, s17).  Days > today raise ValueError."""
        ...

    def all_searches(self, d0: int, d1: int):
        """A_t: all searches of the day (Trends normaliser, s17) -- sum over the 27 head and every brand term, x a fixed
        INVENTED factor for non-modelled searches."""
        ...

    def rival_shops(self, c: str):
        """public ids of the rival shops currently active in category c (list of str)."""
        ...

    def rival_listing(self, shop_public_id: str, t: int):
        """public page fields of every listed item of a rival shop on day t: list of dict(pid, tid, sub, name, price
        (p), ship_fee, strike_price (None if not on promotion), in_stock, rating (1 dp), n_reviews, leniency,
        promise_days)."""
        ...

    def rival_history(self, pid: str, d0: int, d1: int):
        """dict of arrays (days, p, ship_fee, strike, in_stock, rating, n_reviews) from day -91 at the earliest."""
        ...

    def shop_visits_month(self, shop_public_id: str, month_index: int):
        """TRUE visits and unique visitors of a shop in one calendar month (the traffic tool adds its noise)."""
        ...

    def term_bidders(self, c: str, term: TermId, t: int):
        """number of modelled shops bidding on the term on day t (keyword-tool competition)."""
        ...

    def first_slot_cpcs(self, c: str, term: TermId, d0: int, d1: int):
        """sampled first-slot CPCs of the term's auctions in [d0, d1) (1-d array; keyword-tool bid range)."""
        ...

    def term_day_stats(self, c: str, term: TermId, t: int):
        """expected per-search outcome for a hypothetical bid of ours (dict(bid -> click, cpc, spend) evaluator) on the
        term at day t's competition (bid_forecast)."""
        ...

    def our_ad_account(self):
        """dict(payment_method, spend_30d, suspended) of our ad account."""
        ...

    def platform_listings(self, sub_code: str):
        """procurement-platform listings of the subcategory (static, shared): list of dict(tid, name, weight_lb,
        dims_in3, hts, duty0, channel, list_rank, moq_spot, moq_custom, suppliers [dict(supplier_id, kind, certified,
        years, price_lo, price_hi, reply_tag, guaranteed)]) -- only templates open to the agent (offered reserve)."""
        ...

    def wholesale_listings(self, sub_code: str, t: int):
        """wholesale-platform listings on day t: list of dict(tid, source ('cat' | 'brand:k'), W, case_pack, in_stock,
        minimum)."""
        ...

    def index_series(self, name: str, d0: int, d1: int):
        """public exogenous series (fax, lcl, fbx, cpi, r_f, prime) over [d0, d1) up to today."""
        ...

    def freight_rates(self, t: int):
        """dict(fax, lcl, fbx, L_door, postage list key, dim divisor) of day t (tools.freight_quote)."""
        ...


class Policy(Protocol):
    """A policy: act(t, obs) -> Action for day t + 1.  `name` identifies it in caches and reports."""
    name: str

    def act(self, t: int, obs: Observation) -> Action:
        ...
