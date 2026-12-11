"""sim05.policies.baseline -- the s9.5 rule start-up baseline (with s9.3 procurement) and its frozen-tail mode (s10)
(owner WP6).  Interfaces frozen (rev 2).  Uses ONLY interface.Observation and obs.tools; every number below is a
SPEC['baseline'] constant or a tuned value from sim05/policy_params.json (the 8 constants of tuning.GRID, D89).
Market information comes from ToolBox calls that cost research minutes (rev 2): day 0 per category rival_shops +
rival_store of every rival, trends batches, supplier_search per subcategory; every 28 days rival_store of the rivals in
its subcategories; calls beyond the day's budget are deferred and the rule waits for the answer (never uses stale latent
data).  Public inputs: obs.public.category_stats (ret_c, u_nr, keep), obs.today indices (FAX), USPS tables through
tools.postage_quote, the Census monthly index (forecast season, D19).

Day 0 (per category): candidates = subcategories with median rival regular total >= 2.2 x the lowest express landed unit
cost (lowest listed unit price x (1 + duty0) + 1.3 FAX x billable kg + $32.77 / MOQ); the 3 with the highest 12-month
trends interest (batches of <= 5 terms chained through one shared anchor term); short lists filled by the ratio; 4
templates per subcategory in platform list order; day 180 (v0.6 P3): +4 templates in a subcategory only if cash >= 50 %
K0 (kept, as in the E+ code) AND 365 x mean forecast/day of its listed items >= its median custom MOQ AND the
forecast-weighted first-order contribution > 0 (_p3_ok).  3PL: lowest monthly
minimum (ties: lowest per-order fee) on day 0.  Shopify plan monthly by lowest (fee + card fees on trailing 30-day revenue).
Listing: when stock is on hand (s9.5 "有货"; D93 in-transit stock is only the Sim-side minimum), the 3PL is live and the
children's test (toys, A9) has passed; never delist.
Prices every 28 days: P = median rival regular total (strike price during a promotion, D11) in k, >= 1.35 x own landed
unit cost and (v0.6 P1) >= the break-even floor (F_j + den c) / (keep - 0.10) (keep = 1 - ret_c - card rate of the
current plan, den = 1 - ret_c + ret_c u_nr, F_j = per_order_cost, c = own landed unit cost; breakeven_price; only where
the policy has a cost floor: cheap5 / cheapq keep "no landed-cost floor"); ship fee = median rival fee
(<= P - 0.01); no promotions.  Promise 6 days (v0.6 P4, policy parameter; the world file's static promise stays 5);
leniency = median rival leniency of the category; approve all returns, answer tickets, never cancel.
Ads: head terms of selected subcategories only, nothing where no item is in stock; days 0-179 ad_day0/day by relative
12-month interest; from day 180 max($50, ad_rev_share x trailing-28-day revenue / 28); bid = min(keyword 80th pct
first-page bid, bid_mult x first-order contribution x click conversion) (conversion = own 28-day reported orders /
clicks; 2 % below 200 clicks; empty tool -> break-even only).  s9.5 starting values ad_day0 $150, ad_rev_share 8 %,
bid_mult 2.0 (START); the values in force are the tuned ones of sim05/policy_params.json (v0.6: $150, 5 %, 3.0, D149).
The F5 view-through credit (econ vt_credit) is OFF by default (v0.6 option (c), DESIGN D154), so B0 equals the E+
records bit for bit; switched on, reported orders include the awareness-route credit and the click conversion and the
bids differ from E+.  First-order contribution = keep_c P - F_j - (1 - ret_c + ret_c u_nr) landed (keep, ret, u_nr from the
public category return statistics), forecast-weighted over the term's items.
Procurement (s9.3): opening spot order per item = max(MOQ, 28 x forecast) by express (air above 300 kg) from the wholesale
platform / category wholesaler (two-channel) or a spot factory (A-only); v0.6 P2 'observed': two-channel items open on
B, A-only items in spot mode (spot factory, express; re-ordered at each 28-day review to S = Fc(t, t + 15 + 28) + z_A
sigma, and at once when nothing is on hand or on order and the last spot re-order is >= 14 days old); no inquiries /
samples / custom order until the item has >= 28
days of own listed sales (_own_forecast) and, at a 28-day review, 365 x forecast/day >= custom MOQ; then: inquire +
sample the 3 lowest-listed suppliers,
first custom order to the lowest quote when samples are in (<= 21 days); every 28 days per item (B-only items included)
compare full unit cost
(A: price + allocated consolidated freight and fees + holding cost (cash rate or loan rate + storage) x mean days in stock;
B: W + freight share + holding) -> B only / A only / both (capped seasonal tailored base-surge: q_A every 28 days =
max(0, min(alpha_BS Fc(t+LT, t+LT+27), S_A - IP_total)) up to MOQ, S_A = Fc(t, t+LT+28) + z_A sigma; q_B daily =
max(0, S_B - IP_fast) in case packs, S_B = Fc(t+1, t+LT_B+1) + z_B sigma, pooled per category, minimum waited for unless
a stock-out within LT_B days); weekly consolidation of ready A goods into one shipment at the cheapest mode; inspection of
each supplier's first two custom lots (until two consecutive passes); escrow + wire (an escrow quality claim on every
received lot within the claim window); no counteroffers.
Finance: revolving only (automatic); SBA micro on day 60 if cash < $100k; prepay above trailing-60-day cash outflow
(highest rate first, rates of loan_rates(): Sim product keys card / bank_line / sba_micro / sba_7a / online);
bond single -> continuous after 6 formal entries in 12 months; only the required subscriptions.
Frozen tail (tail=True, from day T): total price fixed at the agent's sales-weighted mean over T-182..T-1 (pbar unknown to
policies -> the Sim passes the fixed totals in `tail_prices`), ship fee min(last, P - 0.01); no listing changes; default
display; ads rule of day >= 180 on listed subcategories; procurement as above with the latest supplier per item (v0.6 P2:
A-only items without a custom supplier are re-ordered from spot factories); keep plan /
3PL / bond / subscriptions; no new loans or MCA; prepay rule.
v0.6 levers (sim05.econ.POLICY_DEFAULTS, params['econ']; a partial econ dict overrides only its keys): p1_floor /
p1_margin 0.10, p2_channel 'observed', p3_sales, promise_days 6, p2_hoard_exempt (Phx: hoard is built with P2 off and
keeps its day-0 custom order; its frozen tail has P2 on).  params={'econ': econ.POLICY_OFF} plus econ.V05_TUNED = the
v0.5 rule baseline of round 1.

OBSERVATION CONTRACT (fields this module reads; every read is defensive -- a missing field means "nothing / unknown"):
  calendar.day, calendar.weekday, calendar.doy
  public: threepl_quotes [dict(monthly_min, pick_order, pick_item, storage_pallet_mo, ...)], category_stats {c: dict(ret,
      u_nr, keep_basic, census_month_index)}, credit_menu {product: dict(apr | spread_over_prime | spread)} (optional;
      products card, bank_line, sba_micro, sba_7a, online, mca)
  today: indices dict(fax, r_f (daily rate), prime), tariff_extra {hts: add} (optional)
  books: cash, revolving_available, loans {product: balance}, cash_out_60d (optional: cash outflow of the last 60 days
      excluding loan repayments; else estimated from daily cash drops)
  shop: listed {tid: dict(p, shipfee, P, sub, list_day, on_hand, in_transit_A, in_transit_B, waitlist, lots [(qty,
      unit_cost, channel)])}, inventory {tid: same fields} (optional, for not-yet-listed items), threepl dict(provider,
      status 'none'|'onboarding'|'live', live_day), plan, bond, unshipped_orders (optional int)
  sales: units {tid: array by day}, revenue {tid: array by day}
  ads: terms {TermId: dict(clicks array, reported_orders array, spend array)} (or the term dicts at the top level),
      account dict(payment_method, spend_30d)
  supply: quotes [dict(quote_id, supplier_id, tid, kind, tiers [(q, price)], valid_until)], samples [dict(supplier_id,
      tid, status 'ordered'|'shipped'|'arrived')], tests [dict(tid, status 'pending'|'passed'|'failed')] or {tid: status},
      pos [dict(po_id, quote_id, supplier_id, tid, kind, stage, qty, order_day, ready_day, eta, mode, unit_price,
      inspect, inspection ('pass'|'fail'|None))], wholesale_orders [dict(order_id, c, source, lines {tid:
      qty}, status, day, eta)]
  finance: applications [dict(product, status)], formal_entries_12m
  tools: tools.ToolBox; events: list of dicts (kinds tool_answer (through ToolBox.answer), inspection_passed /
      inspection_failed (po_id), counter_reply / counter_refused (quote_id), po_received (po_id: escrow claim window)).
PO stages treated as closed: received, delivered, closed, cancelled, rejected, refunded, failed, fraud, lost.  A PO whose
stage is 'ready' with mode None waits for a ShipmentBooking (weekly consolidation).
"""
import json
import math
import os

import numpy as np

from .. import common as C
from ..constants import CATS, SPEC, INVENTED
from ..interface import (Action, Inquiry, SampleOrder, PurchaseOrder, ShipmentBooking, WholesaleOrder, ThreePLChoice,
                         PUBLIC)
from ..tools import Deferred
from .forecast import HoltWinters
from .. import econ as ECON

MODULE_INVENTED = {
    'review_cycle': ('days with t % 28 == 0: rival_store refresh, repricing, channel review and A orders of every item',
                     's9.3 / s9.5 "every 28 days" without a phase (one global cycle; items listed in between are priced '
                     'at listing from the latest rival data)'),
    'kw_refresh': ('keyword_planner on day 1 (the ad account is added on day 0) and on days t % 28 == 1',
                   's9.5 gives the bid rule, not how often the tool is read'),
    'ad_split_active': ('the day\'s total budget is split over the terms bid on that day (terms of subcategories with '
                        'stock), by chained 12-month interest', 's9.5 "按…相对搜索热度分" + "没有在架有货商品的词当天不投"'),
    'trends_anchor': ('batch 1 = first 5 head terms in code order; anchor = its median-interest term; other batches = '
                      'anchor + 4 new terms; interest = mean weekly index over the past 12 months', 's9.5 "anchor-chained"'),
    'screen_moq': ('custom MOQ of the template (the listing\'s "起订量" that goes with its listed price range)',
                   's9.5 "$32.77 / 起订量" does not say spot or custom'),
    'screen_price': ('min over the template\'s suppliers of price_lo', 's9.5 "最低挂牌单价"'),
    'lt_prior': (dict(production=40, booking_wait=4, transit=dict(express=5, air=10, lcl=47, fcl=60), B=4),
                 'days; priors of LT and LT_B until own POs / orders give data (median of own observations after)'),
    'holding_days': ('A: capital LT + q / (2 d), storage q / (2 d); B: capital LT_B + q_B / (2 d), storage q_B / (2 d)',
                     's9.3 "持有成本 × 平均在库天数" without the in-transit capital rule'),
    'b_only_low_volume': ('B only also when 365 x forecast/day < custom MOQ', 's9.3 "预测日销量太低、A 分摊后的每件费用仍然摊不开"'),
    'storage_unit_day': ('3PL storage_pallet_mo / 30 x unit cu ft / 60 cu ft (D17 pallet)', 'holding cost'),
    'inquiry_retry': ('re-inquire a supplier after 5 days without a quote, switch supplier after 2 silent rounds; '
                      'CD1 (round 5): applied to EACH sampled supplier individually -- while the samples are awaited, a '
                      'sampled supplier that has not quoted the item is asked again 5 days after its last inquiry (at '
                      'most 3 inquiries in all), and at the first custom order a sampled supplier that never quoted and '
                      'has inquiries left is re-asked and waited for (its reply window is 5 days) before a live quote '
                      'is taken.  Round-5 review (P5): the cap counts consecutive UNANSWERED inquiries -- an inquiry '
                      'answered by a ladder resets it, so a quote that expired before the first order (valid 7-14 days, '
                      'samples up to 21) does not use up the supplier\'s inquiries', 's9.3 is silent on non-replies; each inquiry draws its reply afresh (procurement, '
                      'SUPPLIER_REPLY keyed by (supplier, request number))'),
    'po_retry_days': (2, 'a requested PO not visible in obs.supply.pos after 2 days is requested again'),
    'quote_memory': ('the last custom ladder seen from each supplier of an item is remembered; when the cheapest '
                     'remembered supplier among the candidates has no live quote, it is asked again (every 5 days, at '
                     'most 3 unanswered inquiries in a row, inquiry_retry) before a dearer live quote is taken',
                     's9.3 "向报价最低的那家下第一张定制单" with quotes valid U{7..14} days and samples taking up to 21 days '
                     '(checker rev 3)'),
    'list_retry_days': (2, 'a listing request not visible after 2 days is repeated (D93 gate / 3PL / test)'),
    'tool_timeout_days': (3, 'a deferred research call not answered after 3 days is asked again'),
    'leniency_pooled': ('median over all rival shops of the categories we sell in (Action.leniency is one shop-wide value)',
                        's9.5 "同品类对手宽松度的中位数" is per category'),
    'prepay_min': (100.0, '$: prepayments below this are skipped'),
    'loan_rates_default': (dict(online=0.55, card=0.22, sba_7a=0.125, bank_line=0.115, sba_micro=0.10, mca=0.0),
                           'APR by Sim product key (ledger.PRODUCTS) when obs.public.credit_menu gives none; bank_line '
                           'and sba_7a are recomputed from obs.today.indices.prime (prime + 4.5 %, prime + mean of the '
                           'public 7(a) spread range) before the menu is read; "line" is kept as an alias of bank_line'),
    'sba7a_rate': ('prime + mean of the public spread range U(4.5, 6.5) %', 'the drawn spread of our 7(a) loan is not in '
                   'the observation (finance.view applications / instalments carry no rate)'),
    'holding_rate_in_use': ('the highest APR among the drawn revolving products (card, bank line); r_f when none is '
                            'drawn', 's9.3 "现金利率或在用的借款利率": the revolving draw is the marginal source of cash'),
    'alloc_shipment': ('one hypothetical consolidated shipment per 28-day review, priced once (4 forwarder quotes) before '
                       'any channel change: every non-dropped item of every category on channel A or AB at max(MOQ, 28 '
                       'x forecast/day) (all items that can be A when none is); allocation = freight + fees x the '
                       'item\'s volume / shipment volume per unit -- for an item reviewed from B this is joining the '
                       'shipment at its average cost per CBM', 's9.3 "按合并发货的口径分摊"; matches _consolidate (all '
                       'categories, all suppliers)'),
    'review_retry': ('a B-only item whose 28-day comparison waited for research answers (wholesale row, freight quotes) is '
                     're-evaluated on the following days until the data are in (at most until the next review)',
                     'deferred research calls (s12) would otherwise skip the review for a whole cycle'),
    'escrow_claim_rule': ('one escrow quality claim per received lot (custom and spot, stage received, receipt day from '
                          'the po_received event) within escrow_claim_days - 2 of receipt; lots received before the '
                          'policy saw their event (a tail start) are not claimed', 's9.5 "付款走担保交易"; a denied '
                          'claim costs nothing (s9.1 AQL rule decides, procurement._claim)'),
    'cash_out_60d_fallback': ('sum of daily cash decreases over the last 60 days when books.cash_out_60d is missing',
                              'nets same-day inflows; underestimates outflows'),
    'wholesale_refresh_days': (7, 'wholesale_search refreshed every 7 days for subcategories with B items'),
    'test_sample': ('toys / A9 items without custom sampling (B only) order one sample from the lowest-listed supplier '
                    'for the children\'s test (D20)', 's9.5 "拿到样品就送检"'),
    'test_retries': (2, 'test requests per item before the item is dropped'),
    'stockout_tracking': ('a day counts as in stock if on_hand > 0 at T11 (forecast censoring)', 'own books only'),
    'fastest_promise': ('handling 1 + fastest zone transit 2 = 3 days with fast_promise on (adsonly)', 's13 floor'),
    'first_spot_qty': ('max(MOQ, 28 x 0.5) rounded up to the case pack (B) / to the spot MOQ (A)', 's9.3 first spot order'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.3 channel review: the A freight allocation uses forwarder quotes for one hypothetical consolidated shipment of '
    'all categories\' A / AB items at their next order quantities, priced once per review day (MODULE_INVENTED '
    'alloc_shipment), not a forecast of which POs will actually share a week.',
    's9.5 display order: always the platform default (never set).',
    's9.3: wholesale freight below the $200 free-freight threshold is not added to the B unit cost (the pooled orders '
    'are normally above it).',
]
MODULE_SPEC_NOTES = [
    's9.3 / s9.5 supplier choice (checker rev 3): "样品到齐后，向报价最低的那家下第一张定制单" ranks the sampled suppliers '
    'by their quotes, expired ones included (a quote is fixed per supplier, tier and month, s9.0, so the remembered '
    'ladder is the supplier\'s price); every sampled supplier stays a candidate after the 21-day wait, whether or not '
    'its sample has arrived (the sample only feeds the children\'s test, which needs one sample of the template).  '
    'obs.supply.quotes lists only live quotes and quotes last 7-14 days while samples take up to 21, and rev 2 kept '
    'only suppliers whose sample had arrived, so it bought from a dearer supplier in 19 of 37 first custom orders on '
    'bank world 1 (paid / c0 median 1.17 against 1.04 for the cheapest sampled supplier).  MODULE_INVENTED '
    'quote_memory.',
    's9.5: our leniency is one shop-wide value (s13, Action.leniency), while the rule asks for the median of the '
    'category\'s rivals; the median is pooled over the rivals of the categories we sell in.',
    's9.5 screen: "最低挂牌单价 … $32.77 / 起订量" read as (min listed price_lo) and the template\'s custom MOQ.',
    's9.5 / s10 frozen tail: the tail baseline rebuilds its state from the observation at T (listed items, latest '
    'supplier per item from the PO list, forecasts from own sales history); it researches rivals and trends again '
    'on its first days (research time applies in the tail as well).',
    's9.3 "稳定期，每 28 天对每个商品复查一次渠道": every non-dropped item is reviewed every 28 days, B-only items '
    'included (audit H2: a B item used to be skipped for good, so a B decision taken on the 0.5/day prior by the '
    '"365 x d < MOQ" clause was never revisited).  The low-volume clause stays on the spec\'s prior forecast; the next '
    'review, on the Holt-Winters level, corrects it.  An item back on A / AB orders through _qA / _order_A with its '
    'supplier, or starts the 3-quote sourcing first when it has none.',
    's9.3 "渠道 A 每 28 天下一单": a review-day A order is placed on every review (audit H1: the previous order\'s PO '
    'entry was resolved inside the order call, which then returned without ordering, so every second 28-day order was '
    'lost).  Pending PO requests are resolved once per day before any order is placed.',
    's9.5 "上架：有货…就上架": the baseline requests a listing only with stock ON HAND (obs.shop.listed / inventory '
    'on_hand > 0); D93 (on hand or in transit) remains the Sim-side minimum that other policies may use (audit M2).',
    's9.5 "点击成交率 = 这个词过去 28 天自己的付费点击成交率": read as reported_orders / clicks over 28 days.  s2 defines '
    'the only agent-visible ad report as 7-day view-through orders ("含只看没点的"), so this overstates the paid-click '
    'conversion (v0.4 measured reported orders at 1.09-2.94 x the true increment, R15); a click-only series would change '
    'every agent\'s information set and needs a s2 / s17 spec change first (audit L6).',
    'Day convention of the day-anchored rules (audit L7): an Action decided at T11 of day t takes effect at T0 of t + 1 '
    '(s12).  The ad budget rule is anchored on the EFFECTIVE day ("第 0-179 天每天 $150，第 180 天起…"): the revenue '
    'share applies to the action of day 179 onwards, so the budget in force on day 180 is already the revenue rule.  '
    'Rules that read the state of a named day decide on that day with that day\'s observation and act from the next '
    'day: the day-180 template addition (cash of day 180), the day-60 SBA application (cash of day 60), the 28-day '
    'reviews (decision days t % 28 == 0: prices, channels and A orders effective t + 1).',
    's10 / s9.5 prepay order and holding cost (audit M1): loan products are read under the Sim\'s keys (card, bank_line, '
    'sba_micro, sba_7a, online, mca); the bank line costs prime + 4.5 % (credit_menu apr when given, else prime from '
    'obs.today.indices + spread_over_prime), so it is prepaid before SBA micro (10 %); the holding cost uses the drawn '
    'revolving product\'s rate (bank line or card), not r_f.',
]

PARAMS_FILE = 'policy_params.json'
PARAMS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), PARAMS_FILE)
TUNED_KEYS = ('ad_day0', 'bid_mult', 'ad_rev_share', 'cand_ratio', 'price_floor_mult', 'alpha_BS', 'z_A', 'z_B')
START = dict(ad_day0=150.0, bid_mult=2.0, ad_rev_share=0.08, cand_ratio=2.2, price_floor_mult=1.35, alpha_BS=0.8,
             z_A=1.0, z_B=2.0)
CLOSED_STAGES = frozenset({'received', 'delivered', 'closed', 'cancelled', 'rejected', 'refunded', 'failed', 'fraud',
                           'lost'})
SHIPPED_STAGES = frozenset({'shipped', 'in_transit', 'customs', 'at_customs', 'arrived', 'at_port', 'held'})
LB_KG = 0.45359237
IN3_CBM = 1.6387064e-5
IN3_CUFT = 1.0 / 1728.0
MODES = ('express', 'air', 'lcl', 'fcl')


def _g(d, key, default=None):
    if d is None:
        return default
    if isinstance(d, dict):
        return d.get(key, default)
    return getattr(d, key, default)


def load_params(path=None):
    """frozen alpha_BS, z_A, z_B and the comparators' z (tuning output) or the SPEC starting values."""
    p = dict(SPEC['baseline'])
    p.update(START)
    # spec v0.6 (E+, D143-D148): the s9.5 rule levers P1 / P2 / P3 / P4 / Phx are the defaults (sim05.econ);
    # promise 6 days is a policy parameter (SPEC['baseline']['promise_days'] stays 5: the world builder writes it)
    p['econ'] = dict(ECON.POLICY_DEFAULTS)
    p['promise_days'] = int(ECON.POLICY_DEFAULTS['promise_days'])
    p['z_A_allA'] = START['z_A']
    p['z_B_allB'] = START['z_B']
    p['source'] = 'start values (no policy_params.json)'
    p['tuned'] = False
    path = path or PARAMS_PATH
    try:
        with open(path) as f:
            js = json.load(f)
    except (OSError, ValueError):
        return p
    ch = js.get('chosen', {})
    for k in TUNED_KEYS:
        if k in ch:
            p[k] = float(ch[k])
    comp = js.get('comparators', {})
    if 'allA' in comp and comp['allA'].get('z_A') is not None:
        p['z_A_allA'] = float(comp['allA']['z_A'])
    if 'allB' in comp and comp['allB'].get('z_B') is not None:
        p['z_B_allB'] = float(comp['allB']['z_B'])
    p['source'] = js.get('source', path)
    p['tuned'] = bool(js.get('tuned', False))
    return p


class _Research:
    """cache of research answers keyed by the policy; Deferred calls are waited for (ToolBox.answer) and re-asked after
    a timeout (a Sim that does not chain the tool state would otherwise leave them pending forever)."""

    def __init__(self):
        self.cache = {}
        self.pending = {}            # key -> (Deferred, asked day)

    def ask(self, tb, t, key, fn):
        if key in self.cache:
            return self.cache[key]
        if key in self.pending:
            d, day = self.pending[key]
            ans = tb.answer(d.call_id) if tb is not None and hasattr(tb, 'answer') else None
            if ans is not None:
                self.cache[key] = ans
                del self.pending[key]
                return ans
            if t - day < MODULE_INVENTED['tool_timeout_days'][0]:
                return None
            del self.pending[key]
        if tb is None:
            return None
        r = fn()
        if isinstance(r, Deferred):
            self.pending[key] = (r, t)
            return None
        self.cache[key] = r
        return r

    def has(self, key):
        return key in self.cache

    def get(self, key, default=None):
        return self.cache.get(key, default)

    def purge(self, pred):
        for k in [k for k in self.cache if pred(k)]:
            del self.cache[k]


def _arr(x):
    return np.zeros(0) if x is None else np.asarray(x, dtype=float)


def _median(x):
    x = [float(v) for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


REVOLVING_KEYS = ('card', 'bank_line', 'line')       # 'line': alias of the Sim key 'bank_line'


def loan_rates(obs):
    """{product: APR} under the Sim's loan keys (ledger.PRODUCTS: card, bank_line, sba_micro, sba_7a, online, mca; 'line'
    = alias of bank_line).  Order: MODULE_INVENTED loan_rates_default; bank_line = prime + SPEC line_spread and sba_7a =
    prime + mean public spread (prime from obs.today.indices, annual); then obs.public.credit_menu per product: 'apr'
    when given, else prime + 'spread_over_prime', else prime + mean('spread')."""
    rates = dict(MODULE_INVENTED['loan_rates_default'][0])
    ind = _g(_g(obs, 'today', {}), 'indices', {}) or {}
    prime = _g(ind, 'prime')
    prime = float(SPEC['prime_yr']) if prime is None or not np.isfinite(float(prime)) else float(prime)
    rates['bank_line'] = prime + float(SPEC['line_spread'])
    rates['sba_7a'] = prime + float(np.mean(SPEC['sba_7a']['spread']))
    menu = _g(_g(obs, 'public', {}), 'credit_menu', {}) or {}
    for k, v in (sorted(menu.items()) if isinstance(menu, dict) else []):
        apr = _g(v, 'apr')
        if apr is not None:
            rates[k] = float(apr)
            continue
        sp = _g(v, 'spread_over_prime')
        if sp is None:
            sp = _g(v, 'spread')
        if sp is not None:
            rates[k] = prime + float(np.mean(np.asarray(sp, dtype=float)))
    rates['line'] = rates['bank_line']
    return rates


class RuleBaseline:
    name = 'baseline'

    def __init__(self, world=None, params=None, tail=False, tail_prices=None, channel=None, overrides=None):
        """world: only for public constants (never read latent fields); channel: None (rule) | 'A' | 'B' (pure-channel
        comparators); overrides: dict of deviations used by strategies (e.g. price_mult, ad_mult)."""
        self.world_seed = None if world is None else int(getattr(world, 'seed', 0))
        p = load_params()
        if params:
            # a partial econ dict overrides only its keys (the full dicts of sim05.econ.policy_params give the same
            # result as a plain update; POLICY_OFF is a full dict, so 'v05' is still every lever off)
            e = params.get('econ')
            p.update({k: v for k, v in params.items() if k != 'econ'})
            if e is not None:
                p['econ'] = dict(p['econ'], **e)
        self.ov = dict(overrides or {})
        for k in ('cand_ratio', 'n_subs', 'n_templates', 'add_templates', 'price_floor_mult', 'ad_day0', 'bid_mult',
                  'ad_rev_share', 'alpha_BS', 'z_A', 'z_B', 'promise_days', 'sample_wait_max', 'n_quotes'):
            if k in self.ov:
                p[k] = self.ov[k]
        self.p = p
        self.channel_force = channel
        if channel == 'A':
            self.p['z_A'] = self.ov.get('z_A', p['z_A_allA'])
        elif channel == 'B':
            self.p['z_B'] = self.ov.get('z_B', p['z_B_allB'])
        self.tail = bool(tail)
        self.tail_prices = dict(tail_prices or {})
        self.R = _Research()
        self.items = {}              # tid -> item plan dict
        self.sel = {}                # c -> [sub codes]
        self.interest = {}           # TermId -> chained 12-month interest
        self.selected = False
        self.added = False
        self.threepl = None          # chosen quote dict
        self.threepl_idx = None
        self.insp = {}               # supplier_id -> dict(consec, seen po ids)
        self.seen_insp = set()
        self.claimed = set()
        self.cash_hist = []
        self.instock = {}            # tid -> list of (day, bool)
        self.lt_obs = []             # observed production days of own custom POs
        self.ltB_obs = []            # observed wholesale lead days
        self.last_mode = None
        self.started = False
        self.leniency = None
        self.lenient_set = None
        self.rival_cycle = None
        self.pending_po = {}         # tid -> dict(day, quote_id)
        self.wh_pending = {}         # c -> day of the last pooled order request
        self.events_log = []
        self.sba_done = False
        self.bond_done = False
        self.shopify_plan = 'basic'
        self.last_bids = {}
        self.tail_init_done = False
        self.trend_state = None
        self.season = {}
        self.bookings_pending = None

    # ================================================================================================ small readers
    def _econ(self, key, default=None):
        """round-5 what-if policy lever (sim05.econ; params['econ']), default when off."""
        e = self.p.get('econ')
        return default if not e else e.get(key, default)

    def _tb(self, obs):
        return _g(obs, 'tools')

    def _day(self, obs, t):
        cal = _g(obs, 'calendar')
        d = _g(cal, 'day', t)
        return int(t if d is None else d)

    def _weekday(self, obs, t):
        cal = _g(obs, 'calendar')
        w = _g(cal, 'weekday')
        return C.weekday(t) if w is None else int(w)

    def _cash(self, obs):
        return float(_g(_g(obs, 'books', {}), 'cash', 0.0) or 0.0)

    def _cat_stats(self, obs, c):
        cs = _g(_g(obs, 'public', {}), 'category_stats', {}) or {}
        st = dict(_g(cs, c, {}) or {})
        ret = float(st.get('ret', SPEC['return_rate'][c]))
        st.setdefault('ret', ret)
        st.setdefault('u_nr', SPEC['u_nr'])
        st.setdefault('keep_basic', 1 - ret - SPEC['plan_rates']['basic'])
        st.setdefault('census_month_index', INVENTED['month_index'][c])
        return st

    def _fax(self, obs):
        ind = _g(_g(obs, 'today', {}), 'indices', {}) or {}
        return float(_g(ind, 'fax', SPEC['FAX']) or SPEC['FAX'])

    def _rate_day(self, obs):
        """capital cost per $ per day: the cash rate r_f, or the rate of the drawn revolving product (bank line, card:
        the highest APR among those drawn, loan_rates; MODULE_INVENTED holding_rate_in_use)."""
        ind = _g(_g(obs, 'today', {}), 'indices', {}) or {}
        rf = _g(ind, 'r_f', SPEC['r_f_yr'] / 365.0)
        rf = float(rf) if rf is not None else SPEC['r_f_yr'] / 365.0
        if rf > 0.01:                                  # an annual rate was given
            rf = rf / 365.0
        loans = _g(_g(obs, 'books', {}), 'loans', {}) or {}
        drawn = [k for k in REVOLVING_KEYS if float(loans.get(k, 0.0) or 0.0) > 1.0]
        if drawn:
            rates = loan_rates(obs)
            return max(rates.get(k, 0.0) for k in drawn) / 365.0
        return rf

    def _tariff(self, obs, info):
        extra = _g(_g(obs, 'today', {}), 'tariff_extra', {}) or {}
        add = _g(extra, info.get('hts'), None)
        if add is None:
            add = _g(extra, '*', 0.0)                       # surcharge on every HTS line (sim obs.today, integration)
        return float(info.get('duty0', 0.0)) + float(add or 0.0)

    def _listed(self, obs):
        return _g(_g(obs, 'shop', {}), 'listed', {}) or {}

    def _row(self, obs, tid):
        shop = _g(obs, 'shop', {})
        r = (_g(shop, 'listed', {}) or {}).get(tid)
        if r is None:
            r = (_g(shop, 'inventory', {}) or {}).get(tid)
        return r

    def _threepl_live(self, obs, t):
        tp = _g(_g(obs, 'shop', {}), 'threepl', {}) or {}
        st = _g(tp, 'status')
        if st == 'live':
            return True
        ld = _g(tp, 'live_day')
        return ld is not None and int(ld) <= t and st not in ('none', None, 'onboarding')

    def _pos(self, obs):
        return list(_g(_g(obs, 'supply', {}), 'pos', []) or [])

    def _quotes(self, obs):
        return list(_g(_g(obs, 'supply', {}), 'quotes', []) or [])

    def _worders(self, obs):
        return list(_g(_g(obs, 'supply', {}), 'wholesale_orders', []) or [])

    def _tests(self, obs):
        ts = _g(_g(obs, 'supply', {}), 'tests', []) or []
        out = {}
        if isinstance(ts, dict):
            for k, v in ts.items():
                out[k] = v if isinstance(v, str) else _g(v, 'status')
        else:
            for r in ts:
                out[_g(r, 'tid')] = _g(r, 'status')
        return out

    def _samples_in_hand(self, obs):
        out = {}
        for s in _g(_g(obs, 'supply', {}), 'samples', []) or []:
            if _g(s, 'status') in ('arrived', 'received', 'in_hand'):
                out.setdefault(_g(s, 'tid'), set()).add(int(_g(s, 'supplier_id', -1)))
        return out

    def _series(self, obs, kind, tid):
        sales = _g(obs, 'sales', {}) or {}
        d = _g(sales, kind, {}) or {}
        v = d.get(tid)
        return None if v is None else np.asarray(v, dtype=float)

    def _sum_last(self, arr, t, n):
        if arr is None or len(arr) == 0:
            return 0.0
        a = max(0, t - n + 1)
        return float(np.sum(arr[a:t + 1]))

    def _revenue(self, obs, t, n):
        rev = _g(_g(obs, 'sales', {}), 'revenue', {}) or {}
        return float(sum(self._sum_last(np.asarray(v, float), t, n) for _, v in sorted(rev.items())))

    def _ad_terms(self, obs):
        ads = _g(obs, 'ads', {}) or {}
        terms = _g(ads, 'terms')
        if terms is None:
            terms = {k: v for k, v in ads.items() if isinstance(k, tuple)} if isinstance(ads, dict) else {}
        return terms

    # ================================================================================================ positions
    def _index(self, obs, t):
        """per-day indexes of the observation (POs, quotes and open wholesale lines by item)."""
        if getattr(self, '_ix_obs', None) is obs:
            return
        self._ix_obs = obs
        self._pos_tid, self._q_tid, self._woB = {}, {}, {}
        for po in self._pos(obs):
            self._pos_tid.setdefault(_g(po, 'tid'), []).append(po)
        mem = self.__dict__.setdefault('_qmem', {})
        for qu in self._quotes(obs):
            self._q_tid.setdefault(_g(qu, 'tid'), []).append(qu)
            if _g(qu, 'kind', 'custom') == 'custom' and _g(qu, 'tiers'):
                # MODULE_INVENTED quote_memory: the latest custom ladder of each supplier of the item
                sid = int(_g(qu, 'supplier_id', -1))
                day = int(_g(qu, 'day', t) if _g(qu, 'day') is not None else t)
                old = mem.setdefault(_g(qu, 'tid'), {}).get(sid)
                if old is None or day >= old[1]:
                    mem[_g(qu, 'tid')][sid] = (sorted(tuple(x) for x in _g(qu, 'tiers')), day)
        for wo in self._worders(obs):
            if _g(wo, 'status') in ('delivered', 'cancelled', 'rejected', 'returned'):
                continue
            for tid, q in (_g(wo, 'lines', {}) or {}).items():
                self._woB[tid] = self._woB.get(tid, 0.0) + float(q or 0)
        self._rs_day = {}
        self._contrib_day = {}

    def position(self, obs, tid, t, LT_B=None):
        """(on_hand, in_transit_A, in_transit_B, waitlist, A arriving within LT_B days)."""
        self._index(obs, t)
        r = self._row(obs, tid)
        mine = self._pos_tid.get(tid, ())
        arrA = 0.0
        if LT_B is not None:
            for po in mine:
                st = _g(po, 'stage')
                eta = _g(po, 'eta')
                if st in SHIPPED_STAGES and eta is not None and int(eta) <= t + LT_B:
                    arrA += float(_g(po, 'qty', 0) or 0)
        if r is not None:
            return (float(_g(r, 'on_hand', 0) or 0), float(_g(r, 'in_transit_A', 0) or 0),
                    float(_g(r, 'in_transit_B', 0) or 0), float(_g(r, 'waitlist', 0) or 0), arrA)
        inA = sum(float(_g(po, 'qty', 0) or 0) for po in mine if _g(po, 'stage') not in CLOSED_STAGES)
        return 0.0, inA, self._woB.get(tid, 0.0), 0.0, arrA

    def _has_stock(self, obs, tid):
        """s9.5 listing condition "有货": units ON HAND in obs.shop.listed / obs.shop.inventory (never in transit or
        merely ordered; D93's on-hand-or-in-transit gate is the Sim-side minimum, MODULE_SPEC_NOTES)."""
        r = self._row(obs, tid)
        return r is not None and float(_g(r, 'on_hand', 0) or 0) > 0

    def landed_unit_cost(self, obs, tid):
        """own landed unit cost: mean over lots on hand; else in-transit estimate; else quote / listing estimate."""
        r = self._row(obs, tid)
        lots = list(_g(r, 'lots', []) or []) if r is not None else []
        q = sum(float(l[0]) for l in lots)
        if q > 0:
            return sum(float(l[0]) * float(l[1]) for l in lots) / q
        it = self.items.get(tid)
        if it is None:
            return None
        if it.get('cost_est') is not None:
            return float(it['cost_est'])
        return self._express_cost(obs, it)

    def _express_cost(self, obs, it):
        """s9.5 express landed unit cost of a template from its listing (lowest listed price)."""
        info = it['info']
        price = min([s['price_lo'] for s in info.get('suppliers', []) if s.get('price_lo') is not None] or [np.nan])
        if not np.isfinite(price):
            return None
        kg = float(info.get('weight_lb', 0.0)) * LB_KG
        cbm = float(info.get('dims_in3', 0.0)) * IN3_CBM
        bill = max(kg, SPEC['express_dim'] * cbm)
        moq = max(int(info.get('moq_custom', 1) or 1), 1)
        return price * (1 + self._tariff(obs, info)) + SPEC['express_mult'] * self._fax(obs) * bill \
            + SPEC['baseline']['express_fixed'] / moq

    # ================================================================================================ act
    def act(self, t, obs) -> Action:
        t = self._day(obs, t)
        self._now = t
        self._index(obs, t)
        a = Action()
        self.cash_hist.append((t, self._cash(obs)))
        self.cash_hist = self.cash_hist[-62:]
        if not self.started:
            self.started = True
            self._start(t, obs, a)
        if (self.tail or self.ov.get('resume')) and not self.tail_init_done:
            self._tail_init(t, obs, a)
        self._research(t, obs)
        if not self.selected and not self.tail and not self.ov.get('resume'):
            sel = self.select_subcategories(t, obs)
            if sel is not None:
                self._apply_selection(t, obs, sel)
        if (not self.tail and self.selected and not self.added and t >= self.p['add_day']
                and int(self.p.get('add_templates', 0)) > 0):
            self.added = True
            if self._cash(obs) >= self.p['add_cash_share'] * SPEC['K0']:
                for c in sorted(self.sel):
                    for sub in self.sel[c]:
                        if self._econ('p3_sales') and not self._p3_ok(t, obs, sub):
                            continue
                        for tid in self.select_templates(t, obs, sub, int(self.p['add_templates'])):
                            self._new_item(t, obs, tid, sub)
        self._track(t, obs)
        self._merge(a, self.procurement_rule(t, obs))
        self._listing_and_prices(t, obs, a)
        bids, budgets = self.ad_rule(t, obs)
        a.bids.update(bids)
        a.budgets.update(budgets)
        self._merge(a, self.finance_rule(t, obs))
        return a

    @staticmethod
    def _merge(a, b):
        if b is None:
            return
        from .base import merge_actions
        m = merge_actions(a, b)
        a.__dict__.update(m.__dict__)

    # ------------------------------------------------------------------------------------------------ start
    def _start(self, t, obs, a):
        pub = _g(obs, 'public', {}) or {}
        quotes = list(_g(pub, 'threepl_quotes', []) or [])
        if quotes and self.ov.get('threepl', True) and not self.tail and not self.ov.get('resume'):
            order = sorted(range(len(quotes)), key=lambda i: (float(_g(quotes[i], 'monthly_min', 0)),
                                                              float(_g(quotes[i], 'pick_order', 0)), i))
            self.threepl_idx = order[0]
            self.threepl = dict(quotes[order[0]])
            a.threepl = ThreePLChoice(provider=int(order[0]))
        elif quotes:
            tp = _g(_g(obs, 'shop', {}), 'threepl', {}) or {}
            i = _g(tp, 'provider')
            if i is not None and 0 <= int(i) < len(quotes):
                self.threepl_idx = int(i)
                self.threepl = dict(quotes[int(i)])
        if self.threepl is None:
            self.threepl = dict(SPEC['threepl_survey'])
        a.promise_days = self._promise()
        if self.ov.get('promise') == 'fastest':
            a.fast_promise = True
        a.return_rule = self.ov.get('return_rule', 'approve_all')
        a.ticket_rule = self.ov.get('ticket_rule', 'answer')
        if 'leniency' in self.ov:
            a.leniency = float(self.ov['leniency'])
            self.leniency = a.leniency
        if not self.ov.get('ads_off') and not self.tail and not self.ov.get('resume'):
            a.ad_account = True
        if self.tail:
            a.display_order = {}

    def _promise(self):
        if self.ov.get('promise') == 'fastest':
            return INVENTED['handling_days'] + min(INVENTED['transit'][z - 1][0] for z in INVENTED['zone_by_region'])
        return int(self.p.get('promise_days', SPEC['baseline']['promise_days']))

    # ------------------------------------------------------------------------------------------------ research
    def _research(self, t, obs):
        tb = self._tb(obs)
        cats = self._research_cats()
        # rival shops and stores: day 0 and every review cycle
        cyc = t // SPEC['baseline']['review_days']
        for c in cats:
            shops = self.R.ask(tb, t, ('shops', c, cyc), lambda c=c: tb.rival_shops(c))
            if shops is None:
                continue
            for s in shops:
                self.R.ask(tb, t, ('store', s, cyc), lambda s=s: tb.rival_store(s))
        # platform listings (static): every subcategory before selection, selected ones after
        subs = [s for c in CATS for s in C.SUBS_OF[c]] if (not self.selected and not self.tail) else \
            sorted({it['sub'] for it in self.items.values()})
        for sub in subs:
            self.R.ask(tb, t, ('listing', sub), lambda sub=sub: tb.supplier_search(sub))
        # wholesale listings of subcategories with two-channel items (every 7 days)
        wk = t // MODULE_INVENTED['wholesale_refresh_days'][0]
        for sub in sorted({it['sub'] for it in self.items.values() if it['avail'] == 'AB'}):
            self.R.ask(tb, t, ('wholesale', sub, wk), lambda sub=sub: tb.wholesale_search(sub))
        # trends (once): anchor-chained 12-month interest of the head terms
        self._trends_chain(t, obs)
        # keyword planner
        kw_day = t == 1 or t % SPEC['baseline']['review_days'] == 1 or (self.tail and not self.R.has(('kw_tail',)))
        if kw_day and not self.ov.get('ads_off'):
            terms = self._head_terms()
            if terms:
                kc = t // SPEC['baseline']['review_days']
                if self.R.ask(tb, t, ('kw', kc), lambda terms=terms: tb.keyword_planner(terms)) is not None \
                        and self.tail:
                    self.R.cache[('kw_tail',)] = True
        self.R.purge(lambda k: k[0] in ('shops', 'store') and k[-1] < cyc - 1)
        self.R.purge(lambda k: k[0] == 'wholesale' and k[-1] < wk - 1)
        self.R.purge(lambda k: k[0] == 'alloc' and k[1] < cyc - 1)

    def _research_cats(self):
        if not self.selected and not self.tail:
            return list(CATS)
        return sorted({it['c'] for it in self.items.values()}) or list(CATS)

    def _head_terms(self):
        subs = sorted({s for c in self.sel for s in self.sel[c]} | {it['sub'] for it in self.items.values()})
        return [('head', s) for s in subs]

    def _trends_chain(self, t, obs):
        if self.trend_state == 'done':
            return
        tb = self._tb(obs)
        if self.tail:
            terms = self._head_terms()
        else:
            terms = [('head', s) for c in CATS for s in C.SUBS_OF[c]]
        if not terms:
            return
        if self.trend_state is None:
            self.trend_state = dict(terms=terms, day=t)
        st = self.trend_state
        b1 = st['terms'][:5]
        r1 = self.R.ask(tb, t, ('trends', 1, tuple(b1)), lambda: tb.trends(b1))
        if r1 is None:
            return
        m1 = {tuple(k): float(np.mean(v)) if len(v) else 0.0 for k, v in r1['values'].items()}
        order = sorted(b1, key=lambda x: (m1.get(tuple(x), 0.0), x))
        anchor = tuple(order[len(order) // 2])
        rest = [x for x in st['terms'] if tuple(x) not in m1]
        interest = dict(m1)
        ok = True
        for i in range(0, len(rest), 4):
            batch = [anchor] + rest[i:i + 4]
            r = self.R.ask(tb, t, ('trends', 2, tuple(batch)), lambda batch=batch: tb.trends(batch))
            if r is None:
                ok = False
                continue
            mb = {tuple(k): float(np.mean(v)) if len(v) else 0.0 for k, v in r['values'].items()}
            scale = m1[anchor] / mb[anchor] if mb.get(anchor, 0) > 0 else 0.0
            for x in rest[i:i + 4]:
                interest[tuple(x)] = mb.get(tuple(x), 0.0) * scale
        if ok:
            self.interest = interest
            self.trend_state = 'done'

    def rival_rows(self, c=None, sub=None):
        """latest complete rival_store rows (all shops of the category answered in one review cycle)."""
        out = []
        cats = [c] if c else sorted({k[1] for k in self.R.cache if k[0] == 'shops'})
        for cc in cats:
            cycles = sorted({k[2] for k in self.R.cache if k[0] == 'shops' and k[1] == cc}, reverse=True)
            for cyc in cycles:
                shops = self.R.get(('shops', cc, cyc))
                if shops is None:
                    continue
                rows = [self.R.get(('store', s, cyc)) for s in shops]
                if any(r is None for r in rows):
                    continue
                for s, rr in zip(shops, rows):
                    for r in rr:
                        if sub is None or r.get('sub') == sub:
                            out.append(dict(r, shop=s))
                break
        return out

    def rival_stats(self, sub):
        rsd = getattr(self, '_rs_day', None)
        if rsd is not None and sub in rsd:
            return rsd[sub]
        c = C.SUB_INDEX[sub][0]
        rows = self.rival_rows(c, sub)
        if not rows:
            out = None
        else:
            tot = [(r.get('strike_price') or r.get('price')) + r.get('ship_fee', 0.0) for r in rows]
            out = dict(median_total=_median(tot), min_total=min(tot),
                       median_fee=_median([r.get('ship_fee', 0.0) for r in rows]), n=len(rows))
        if rsd is not None:
            rsd[sub] = out
        return out

    # ------------------------------------------------------------------------------------------------ selection
    def rivals_ready(self, c):
        """True once one review cycle has every rival store of category c answered."""
        for cyc in sorted({k[2] for k in self.R.cache if k[0] == 'shops' and k[1] == c}, reverse=True):
            shops = self.R.get(('shops', c, cyc))
            if shops is not None and all(self.R.has(('store', s, cyc)) for s in shops):
                return True
        return False

    def _sub_screen(self, obs, sub):
        """(median rival regular total, lowest express landed unit cost, ratio) of a subcategory; None while research
        is pending; ratio 0 for a subcategory without rival items or without listed templates."""
        listing = self.R.get(('listing', sub))
        c = C.SUB_INDEX[sub][0]
        if listing is None or not self.rivals_ready(c):
            return None
        st = self.rival_stats(sub)
        if st is None or st['median_total'] is None:
            return dict(median=None, cost=None, ratio=0.0)
        costs = []
        for info in listing:
            it = dict(info=info)
            v = self._express_cost(obs, it)
            if v is not None:
                costs.append(v)
        if not costs:
            return dict(median=st['median_total'], cost=None, ratio=0.0)
        lo = min(costs)
        return dict(median=st['median_total'], cost=lo, ratio=st['median_total'] / lo if lo > 0 else 0.0)

    def select_subcategories(self, t, obs):
        """{c: [sub codes]} or None while research answers are pending."""
        mode = self.ov.get('select', 'baseline')
        if mode in ('all_subs', 'all_B'):
            need = [s for c in CATS for s in C.SUBS_OF[c]]
            if any(not self.R.has(('listing', s)) for s in need):
                return None
            if mode == 'all_subs':
                return {c: list(C.SUBS_OF[c]) for c in CATS}
            out = {}
            for c in CATS:
                out[c] = [s for s in C.SUBS_OF[c] if any(i.get('channel') == 'AB' for i in self.R.get(('listing', s)))]
            return out
        if self.trend_state != 'done':
            return None
        out = {}
        for c in CATS:
            sc = {}
            for s in C.SUBS_OF[c]:
                r = self._sub_screen(obs, s)
                if r is None:
                    return None
                sc[s] = r
            cand = [s for s in C.SUBS_OF[c] if sc[s]['cost'] is not None and sc[s]['ratio'] >= self.p['cand_ratio']]
            n = int(self.p['n_subs'])
            top = sorted(cand, key=lambda s: (-self.interest.get(('head', s), 0.0), s))[:n]
            if len(top) < n:
                rest = sorted([s for s in C.SUBS_OF[c] if s not in top and sc[s]['cost'] is not None],
                              key=lambda s: (-sc[s]['ratio'], s))
                top += rest[:n - len(top)]
            out[c] = top
            self.screen = getattr(self, 'screen', {})
            self.screen[c] = sc
        return out

    def select_templates(self, t, obs, sub, n):
        listing = self.R.get(('listing', sub)) or []
        taken = set(self.items)
        rows = [r for r in listing if r['tid'] not in taken]
        if self.ov.get('select') == 'all_B':
            rows = [r for r in rows if r.get('channel') == 'AB']
        if self.ov.get('template_order') == 'cheapest':
            key = lambda r: (min([s.get('price_lo', np.inf) for s in r.get('suppliers', [])] or [np.inf]),
                             r.get('list_rank', 0), r['tid'])
        else:
            key = lambda r: (r.get('list_rank', 0), r['tid'])
        rows.sort(key=key)
        return [r['tid'] for r in rows[:max(0, int(n))]]

    def _apply_selection(self, t, obs, sel):
        self.sel = {c: list(v) for c, v in sel.items()}
        self.selected = True
        for c in sorted(self.sel):
            for sub in self.sel[c]:
                n = int(self.p['n_templates'])
                if self.ov.get('select') == 'all_B':
                    n = 10 ** 6
                for tid in self.select_templates(t, obs, sub, n):
                    self._new_item(t, obs, tid, sub)

    def _new_item(self, t, obs, tid, sub, listed=False):
        listing = self.R.get(('listing', sub)) or []
        info = next((r for r in listing if r['tid'] == tid), None)
        if info is None:
            info = dict(tid=tid, suppliers=[], channel='A', weight_lb=1.0, dims_in3=100.0, duty0=0.0, moq_custom=100,
                        moq_spot=10, list_rank=0)
        c = C.SUB_INDEX[sub][0]
        st = self._cat_stats(obs, c)
        sups = sorted(info.get('suppliers', []), key=lambda s: (s.get('price_lo', np.inf), s['supplier_id']))
        avail = 'AB' if info.get('channel') == 'AB' else 'A'
        ch = avail
        if self.channel_force == 'B' and avail == 'AB':
            ch = 'B'
        elif self.channel_force == 'A' or self.ov.get('no_B'):
            ch = 'A'
        if self.ov.get('no_A') and avail == 'AB':
            ch = 'B'
        p2 = self._econ('p2_channel')
        spot_mode = False
        if p2 and self.channel_force is None and not self.ov.get('no_B') and not self.tail:
            # round-5 what-if P2 (sim05.econ): s9.3's "365 Fc < MOQ -> B only" before the first custom order
            moq = max(int(info.get('moq_custom', 1) or 1), 1)
            if p2 == 'observed' or 365.0 * SPEC['baseline']['fc_prior'] < moq:
                if ch == 'AB':
                    ch = 'B'
                elif ch == 'A' and avail == 'A' and p2 in ('ab+spot', 'observed'):
                    spot_mode = True
        it = dict(tid=tid, c=c, sub=sub, info=info, suppliers=sups, avail=avail, channel=ch, added=t,
                  hw=HoltWinters(st['census_month_index'], alpha=INVENTED['hw_alpha'], beta=INVENTED['hw_beta'],
                                 prior_daily=SPEC['baseline']['fc_prior'], prior_days=SPEC['baseline']['fc_prior_days'],
                                 start_day=t),
                  listed=listed, list_req=None, opening=None, ordered=False, sampled=[], sample_day=None,
                  inq=dict(), supplier=None, first_custom=False, cost_est=None, test_req=0, dropped=False,
                  hw_last=None, needs_test=bool(INVENTED['child_test'].get(sub, '')), last_A_review=None)
        if spot_mode:
            it['spot_mode'] = True
        self.items[tid] = it
        return it

    # ------------------------------------------------------------------------------------------------ tracking
    def _track(self, t, obs):
        ev = self.__dict__.setdefault('_insp_ev', {})
        for e in _g(obs, 'events', []) or []:
            k = _g(e, 'kind')
            if k in ('inspection_passed', 'inspection_failed') and _g(e, 'po_id') is not None:
                ev[int(_g(e, 'po_id'))] = 'pass' if k == 'inspection_passed' else 'fail'
            elif k in ('counter_reply', 'counter_refused') and _g(e, 'quote_id') is not None:
                self.__dict__.setdefault('_counter_rep', {})[int(_g(e, 'quote_id'))] = \
                    _g(e, 'result', 'refused') if k == 'counter_reply' else 'refused'
            elif k == 'po_received' and _g(e, 'po_id') is not None:
                self.__dict__.setdefault('_received', {})[int(_g(e, 'po_id'))] = t
        listed = self._listed(obs)
        for tid, it in sorted(self.items.items()):
            if tid in listed:
                if not it['listed']:
                    it['listed'] = True
                    it['list_day'] = int(_g(listed[tid], 'list_day', t) or t)
                    it['hw'].start_day = it['list_day']
                on = float(_g(listed[tid], 'on_hand', 0) or 0)
                fl = self.instock.setdefault(tid, [])
                fl.append((t, on > 0))
                del fl[:-14]
                ld = it.get('list_day', t)
                if t >= ld + 6 and (t - ld + 1) % 7 == 0:
                    u = self._series(obs, 'units', tid)
                    units = self._sum_last(u, t, 7)
                    share = np.mean([f for d, f in fl if d > t - 7]) if fl else 1.0
                    it['hw'].update(t, units, share)
        # learn lead times and inspection results from own POs (each PO once it is past both)
        done = self.__dict__.setdefault('_po_done', set())
        for po in self._pos(obs):
            pid = _g(po, 'po_id')
            if pid is None or pid in done:
                continue
            if _g(po, 'stage') in CLOSED_STAGES:
                done.add(pid)
            od, rd = _g(po, 'order_day', _g(po, 'day')), _g(po, 'ready_day')
            if ('lt', pid) not in self.seen_insp and od is not None and rd is not None and \
                    _g(po, 'kind', 'custom') == 'custom' and \
                    _g(po, 'stage') in {'ready', 'booked', 'received'} | SHIPPED_STAGES:
                self.lt_obs.append(float(rd) - float(od))
                self.seen_insp.add(('lt', pid))
            res = _g(po, 'inspection', self._insp_ev.get(pid))
            if res in ('pass', 'fail') and ('in', pid) not in self.seen_insp:
                self.seen_insp.add(('in', pid))
                sid = int(_g(po, 'supplier_id', -1))
                d = self.insp.setdefault(sid, dict(consec=0, n=0))
                d['n'] += 1
                d['consec'] = d['consec'] + 1 if res == 'pass' else 0
        for wo in self._worders(obs):
            oid = _g(wo, 'order_id')
            if oid is None or ('wl', oid) in self.seen_insp or _g(wo, 'status') != 'delivered':
                continue
            if _g(wo, 'status') == 'delivered' and _g(wo, 'day') is not None and _g(wo, 'delivered_day') is not None:
                self.ltB_obs.append(float(_g(wo, 'delivered_day')) - float(_g(wo, 'day')))
                self.seen_insp.add(('wl', oid))

    def LT_A(self):
        pr = MODULE_INVENTED['lt_prior'][0]
        prod = float(np.median(self.lt_obs[-10:])) if self.lt_obs else pr['production']
        mode = self.last_mode or 'lcl'
        return int(round(prod + pr['booking_wait'] + pr['transit'][mode]))

    def LT_B(self):
        pr = MODULE_INVENTED['lt_prior'][0]
        return int(round(float(np.median(self.ltB_obs[-10:])) if self.ltB_obs else pr['B']))

    def _p3_ok(self, t, obs, sub):
        """round-5 what-if P3: the subcategory's listed items sell enough to cover the custom MOQ (365 x mean
        forecast/day per listed item >= median custom MOQ, the s9.3 volume clause) and its forecast-weighted first-order
        contribution is positive."""
        its = [it for _, it in sorted(self.items.items()) if it['sub'] == sub and it['listed'] and not it['dropped']]
        if not its:
            return False
        d = [max(it['hw'].daily(t), 0.0) for it in its]
        moq = float(np.median([max(int(it['info'].get('moq_custom', 1) or 1), 1) for it in its]))
        num = den = 0.0
        for it, f in zip(its, d):
            cb = self._contribution(obs, it['tid'])
            if cb is None:
                continue
            num += max(f, 1e-6) * cb
            den += max(f, 1e-6)
        return 365.0 * float(np.mean(d)) >= moq and den > 0 and num / den > 0

    def breakeven_price(self, obs, tid, cost, margin=0.0):
        """round-5 what-if P1: total price at which the first-order contribution keep P - F_j - den c is margin x P
        (public data only: category return statistics, plan rate, s9.5 per-order cost)."""
        it = self.items[tid]
        st = self._cat_stats(obs, it['c'])
        plan = _g(_g(obs, 'shop', {}), 'plan', 'basic') or 'basic'
        rate = SPEC['plan_rates'].get(str(plan).replace('_annual', ''), SPEC['plan_rates']['basic'])
        keep = 1.0 - st['ret'] - rate
        den = 1 - st['ret'] + st['ret'] * st['u_nr']
        k = keep - float(margin or 0.0)
        if k <= 0:
            return None
        return (self.per_order_cost(obs, tid) + den * float(cost)) / k

    # ------------------------------------------------------------------------------------------------ listing, prices
    def price_rule(self, t, obs, tid):
        """(total P, ship fee) of an item or None while rival data are missing."""
        it = self.items[tid]
        if self.tail:
            P = self.tail_prices.get(tid)
            if P is None:
                return None
            row = self._listed(obs).get(tid)
            last = float(_g(row, 'shipfee', 0.0) or 0.0) if row is not None else 0.0
            return float(P), float(min(last, P - 0.01))
        st = self.rival_stats(it['sub'])
        if st is None or st['median_total'] is None:
            return None
        base = st['min_total'] if self.ov.get('price_mode') == 'min' else st['median_total']
        mult = self.ov.get('price_mult', 1.0)
        if callable(mult):
            mult = mult(t)
        P = base * float(mult)
        floor = self.p['price_floor_mult']
        cost = self.landed_unit_cost(obs, tid)
        if floor and cost is not None:
            P = max(P, floor * cost)
            if self._econ('p1_floor'):                  # round-5 what-if P1 (sim05.econ): break-even floor
                be = self.breakeven_price(obs, tid, cost, self._econ('p1_margin', 0.0))
                if be is not None:
                    P = max(P, be)
        P = max(round(P, 2), 0.02)
        fee = min(st['median_fee'] if st['median_fee'] is not None else 0.0, P - 0.01)
        return P, round(max(fee, 0.0), 2)

    def _listing_and_prices(self, t, obs, a):
        listed = self._listed(obs)
        live = self._threepl_live(obs, t)
        tests = self._tests(obs)
        review = t % SPEC['baseline']['review_days'] == 0
        for tid, it in sorted(self.items.items()):
            if it['dropped']:
                continue
            if tid in listed:
                if self.tail and not it.get('tail_priced'):
                    pr = self.price_rule(t, obs, tid)
                    if pr is not None:
                        a.prices[tid] = round(pr[0] - pr[1], 2)
                        a.shipfees[tid] = round(pr[1], 2)
                        it['tail_priced'] = True
                elif not self.tail and review:
                    pr = self.price_rule(t, obs, tid)
                    if pr is not None:
                        a.prices[tid] = round(pr[0] - pr[1], 2)
                        a.shipfees[tid] = round(pr[1], 2)
                continue
            if self.tail:
                continue
            if not live:
                continue
            if it['needs_test'] and tests.get(tid) != 'passed':
                continue
            if not self._has_stock(obs, tid):
                continue
            if it['list_req'] is not None and t - it['list_req'] < MODULE_INVENTED['list_retry_days'][0]:
                continue
            pr = self.price_rule(t, obs, tid)
            if pr is None:
                continue
            a.list_items.append(tid)
            a.prices[tid] = round(pr[0] - pr[1], 2)
            a.shipfees[tid] = round(pr[1], 2)
            it['list_req'] = t
        if 'leniency' not in self.ov and (self.leniency is None or review):
            rows = []
            for c in sorted({it['c'] for it in self.items.values()} or set(CATS)):
                rows += self.rival_rows(c)
            per_shop = {}
            for r in rows:
                per_shop[r['shop']] = r.get('leniency')
            v = _median(list(per_shop.values()))
            if v is not None and 'leniency' not in self.ov:
                v = round(v, 4)
                if self.leniency is None or abs(v - self.leniency) > 1e-9:
                    a.leniency = v
                    self.leniency = v

    # ------------------------------------------------------------------------------------------------ ads
    def _contribution(self, obs, tid, P=None):
        cd = getattr(self, '_contrib_day', None)
        if P is None and cd is not None and tid in cd:
            return cd[tid]
        out = self._contribution_calc(obs, tid, P)
        if P is None and cd is not None:
            cd[tid] = out
        return out

    def _contribution_calc(self, obs, tid, P=None):
        it = self.items[tid]
        st = self._cat_stats(obs, it['c'])
        row = self._listed(obs).get(tid)
        if P is None:
            P = float(_g(row, 'P', 0.0) or 0.0) if row is not None else None
        if not P:
            return None
        cost = self.landed_unit_cost(obs, tid)
        if cost is None:
            return None
        plan = _g(_g(obs, 'shop', {}), 'plan', 'basic') or 'basic'
        rate = SPEC['plan_rates'].get(str(plan).replace('_annual', ''), SPEC['plan_rates']['basic'])
        keep = 1.0 - st['ret'] - rate
        F = self.per_order_cost(obs, tid)
        den = 1 - st['ret'] + st['ret'] * st['u_nr']
        return keep * P - F - den * cost

    def per_order_cost(self, obs, tid):
        """F_j of our shop: 3PL pick-pack (order + item) + $0.30 + outbound postage x (1 + ret_c) (s9.5, s11.1).
        Postage from the free tools.postage_quote (population-weighted), refreshed every 28 days."""
        it = self.items[tid]
        st = self._cat_stats(obs, it['c'])
        tp = self.threepl or SPEC['threepl_survey']
        cyc = self._now // SPEC['baseline']['review_days'] if hasattr(self, '_now') else 0
        if it.get('postage') is None or it.get('postage_cyc') != cyc:
            tb = self._tb(obs)
            post = None
            if tb is not None and hasattr(tb, 'postage_quote'):
                post = float(tb.postage_quote(it['info'].get('weight_lb', 1.0), it['info'].get('dims_in3', 100.0),
                                              'US'))
            it['postage'] = 0.0 if post is None else post
            it['postage_cyc'] = cyc
        return float(tp.get('pick_order', 0)) + float(tp.get('pick_item', 0)) + SPEC['pay_fix'] + \
            it['postage'] * (1 + st['ret'])

    def _term_cr(self, obs, term, t):
        d = self._ad_terms(obs).get(term)
        if d is None:
            return self.p['cr_default']
        clicks = self._sum_last(_arr(_g(d, 'clicks')), t, 28)
        orders = self._sum_last(_arr(_g(d, 'reported_orders')), t, 28)
        if clicks < self.p['cr_min_clicks']:
            return self.p['cr_default']
        return orders / clicks

    def ad_rule(self, t, obs):
        """({term: bid}, {term: budget}) for every head term we ever bid on (zero where inactive)."""
        bids, budgets = {}, {}
        terms = self._head_terms()
        if self.ov.get('ads_off'):
            return {x: 0.0 for x in terms}, {x: 0.0 for x in terms}
        listed = self._listed(obs)
        live = self._threepl_live(obs, t)
        active = []
        for term in terms:
            sub = term[1]
            ok = live and any(tid in listed and it['sub'] == sub and float(_g(listed[tid], 'on_hand', 0) or 0) > 0
                              for tid, it in self.items.items())
            if ok:
                active.append(term)
        if self.tail or t + 1 >= self.p['ad_switch_day']:     # effective day t + 1 (MODULE_SPEC_NOTES day convention)
            total = max(self.p['ad_min'], self.p['ad_rev_share'] * self._revenue(obs, t, 28) / 28.0)
        else:
            total = float(self.p['ad_day0'])
        total *= float(self.ov.get('ad_mult', 1.0))
        kw = None
        kc = t // SPEC['baseline']['review_days']
        for back in range(0, 3):
            kw = self.R.get(('kw', kc - back))
            if kw is not None:
                break
        if isinstance(kw, dict) and 'error' in kw:
            kw = None
        for term in terms:
            bids[term], budgets[term] = 0.0, 0.0
            if term not in active:
                continue
            p80 = None
            if kw is not None and term in kw:
                p80 = kw[term].get('bid_high')
            sub = term[1]
            tids = [tid for tid, it in self.items.items() if tid in listed and it['sub'] == sub
                    and float(_g(listed[tid], 'on_hand', 0) or 0) > 0]
            num = den = 0.0
            for tid in tids:
                cb = self._contribution(obs, tid)
                if cb is None:
                    continue
                f = max(self.items[tid]['hw'].daily(t), 1e-6)
                num += f * cb
                den += f
            contrib = num / den if den > 0 else 0.0
            be = self.p['bid_mult'] * contrib * self._term_cr(obs, term, t)
            p6 = self._econ('p6_bid')
            if p6 == 'ltv':                             # round-5 what-if P6 (sim05.econ): m x LTV_c x contribution x CR
                be = float(self._econ('p6_m', 2.0)) * ECON.ltv(C.SUB_INDEX[sub][0]) * contrib * \
                    self._term_cr(obs, term, t)
            if self.ov.get('bid_rule') == 'p80':
                bid = p80 if p80 is not None else max(be, 0.0)
            elif p6 == 'p80pos':                        # round-5 what-if P6: keyword p80 while contribution > 0
                bid = (p80 if p80 is not None else be) if contrib > 0 else 0.0
            else:
                bid = min(p80, be) if p80 is not None else be
            bid = float(min(max(bid, 0.0), PUBLIC['bid_cap']))
            if bid < INVENTED['r_min']:
                bid = 0.0
            bids[term] = round(bid, 2)
        on = [x for x in terms if bids[x] > 0]
        w = {x: max(self.interest.get(x, 0.0), 0.0) for x in on}
        sw = sum(w.values())
        for x in on:
            budgets[x] = round(total * (w[x] / sw if sw > 0 else 1.0 / len(on)), 2)
        return bids, budgets

    # ------------------------------------------------------------------------------------------------ procurement
    def channel_rule(self, t, obs, tid):
        """'A' | 'B' | 'AB' by the 28-day full-unit-cost comparison (s9.3)."""
        it = self.items[tid]
        if it['avail'] == 'A':
            return 'A'
        if self.channel_force == 'A' or self.ov.get('no_B'):
            return 'A'
        if self.channel_force == 'B' or self.ov.get('no_A'):
            return 'B'
        if self._econ('p2_channel') == 'observed' and not it['first_custom'] and not self._own_forecast(it, t):
            return 'B'                                  # round-5 what-if P2 'observed': no custom order on the prior
        fn = self.ov.get('channel_fn')
        rule = self._channel_cost_rule(t, obs, tid)
        if fn is not None:
            return fn(self, t, obs, tid, rule)
        return rule

    def _wh_row(self, sub, tid):
        """latest category-wholesaler row of an item (wholesale_search answers, indexed by item)."""
        ix = getattr(self, '_wh_ix', None)
        if ix is None:
            ix = self._wh_ix = {}
        wk = self._now // MODULE_INVENTED['wholesale_refresh_days'][0] if hasattr(self, '_now') else 0
        for w_ in (wk, wk - 1, wk - 2):
            key = ('wholesale', sub, w_)
            if key in ix:
                return ix[key].get(tid)
            rows = self.R.get(key)
            if rows is not None:
                ix[key] = {r.get('tid'): r for r in rows if r.get('source', 'cat') == 'cat'}
                for k in [k for k in ix if k[1] == sub and k[2] < w_ - 2]:
                    del ix[k]
                return ix[key].get(tid)
        return None

    def _mem_price(self, tid, sid, q):
        """unit price for q units on the remembered custom ladder of supplier sid (MODULE_INVENTED quote_memory);
        None if the supplier never quoted the item."""
        e = self.__dict__.get('_qmem', {}).get(tid, {}).get(int(sid))
        if e is None:
            return None
        ok = [pr for (tq, pr) in e[0] if tq <= q]
        return float(ok[-1]) if ok else None

    def _unit_quote(self, obs, tid, q, supplier=None):
        """(unit price, quote dict) of the best live custom quote for q units (supplier given: that one only)."""
        best = None
        self._index(obs, self._now)
        for qu in self._q_tid.get(tid, ()):
            if _g(qu, 'kind', 'custom') != 'custom':
                continue
            if supplier is not None and int(_g(qu, 'supplier_id', -1)) != int(supplier):
                continue
            if int(_g(qu, 'valid_until', -1)) < self._now + 1:
                continue
            tiers = sorted(_g(qu, 'tiers', []) or [])
            ok = [pr for (tq, pr) in tiers if tq <= q] if tiers else []
            if not ok:
                continue
            pr = float(ok[-1])
            if best is None or pr < best[0]:
                best = (pr, qu)
        return best

    def _channel_cost_rule(self, t, obs, tid):
        """s9.3 full-unit-cost comparison; keeps the current channel and sets it['cost_cmp_pending'] while an input is
        missing (wholesale row, a price, the review's freight quotes)."""
        it = self.items[tid]
        it['cost_cmp_pending'] = True
        d = max(it['hw'].daily(t), 0.01)
        info = it['info']
        st = self._cat_stats(obs, it['c'])
        wr = self._wh_row(it['sub'], tid)
        if wr is None:
            return it['channel']
        W = float(wr.get('W', np.nan))
        moq = max(int(info.get('moq_custom', 1) or 1), 1)
        qA = max(moq, 28.0 * d)
        uq = self._unit_quote(obs, tid, qA, it.get('supplier'))
        price = uq[0] if uq is not None else min([s.get('price_lo', np.inf) for s in it['suppliers']] or [np.inf])
        if not np.isfinite(price) or not np.isfinite(W):
            return it['channel']
        alloc = self._freight_alloc(t, obs, it, qA)
        if alloc is None:
            return it['channel']
        it['cost_cmp_pending'] = False
        rate = self._rate_day(obs)
        tp = self.threepl or SPEC['threepl_survey']
        cuft = float(info.get('dims_in3', 100.0)) * IN3_CUFT
        stor = float(tp.get('storage_pallet_mo', SPEC['threepl_survey']['storage_pallet_mo'])) / 30.0 * cuft / \
            INVENTED['pallet_cuft']
        unitA = price * (1 + self._tariff(obs, info)) + alloc
        LT = self.LT_A()
        hA = rate * unitA * (LT + qA / (2 * d)) + stor * qA / (2 * d)
        fullA = unitA + hA
        cp = max(int(wr.get('case_pack', info.get('case_pack', 6)) or 6), 1)
        qB = max(cp, math.ceil(d * max(self.LT_B(), 1) / cp) * cp)
        hB = rate * W * (self.LT_B() + qB / (2 * d)) + stor * qB / (2 * d)
        fullB = W + hB
        row = self._listed(obs).get(tid)
        P = float(_g(row, 'P', 0.0) or 0.0) if row is not None else None
        if not P:
            rs = self.rival_stats(it['sub'])
            P = rs['median_total'] if rs else None
        cB = self._contribution(obs, tid, P=P) if P else None
        if cB is not None:
            cost = self.landed_unit_cost(obs, tid) or 0.0
            den = 1 - st['ret'] + st['ret'] * st['u_nr']
            cB = cB + den * cost - den * W
        it['last_cost_cmp'] = dict(day=t, fullA=fullA, fullB=fullB, contribB=cB, alloc=alloc)
        if fullB < fullA or 365.0 * d < moq:
            return 'B'
        if cB is not None and cB <= 0:
            return 'A'
        return 'AB'

    def _can_be_A(self, it):
        return not (self.channel_force == 'B' or (self.ov.get('no_A') and it['avail'] == 'AB'))

    def _alloc_snapshot(self, t):
        """the review cycle's hypothetical consolidated A shipment (MODULE_INVENTED alloc_shipment): every non-dropped
        item of every category on channel A / AB (all items that can be A when none is) at max(MOQ, 28 x forecast/day),
        taken once per cycle BEFORE any channel change of the review, so freight and volume shares refer to one group."""
        cyc = t // SPEC['baseline']['review_days']
        snap = getattr(self, '_alloc_snap', None)
        if snap is not None and snap['cyc'] == cyc:
            return snap
        live = [x for _, x in sorted(self.items.items()) if not x['dropped']]
        grp = [x for x in live if x['channel'] != 'B' and not x.get('spot_mode')]
        if not grp:
            grp = [x for x in live if self._can_be_A(x)]
        kg = cbm = val = 0.0
        for x in grp:
            dx = max(x['hw'].daily(t), 0.01)
            q = max(int(x['info'].get('moq_custom', 1) or 1), 28.0 * dx)
            kg += q * float(x['info'].get('weight_lb', 1.0)) * LB_KG
            cbm += q * float(x['info'].get('dims_in3', 100.0)) * IN3_CBM
            pr = min([s.get('price_lo', np.inf) for s in x['suppliers']] or [np.inf])
            val += q * (pr if np.isfinite(pr) else 0.0)
        self._alloc_snap = dict(cyc=cyc, day=t, kg=kg, cbm=cbm, val=val, tids=[x['tid'] for x in grp])
        return self._alloc_snap

    def _freight_alloc(self, t, obs, it, qA):
        """per-unit freight + customs fees of item `it` in the review cycle's hypothetical consolidated shipment
        (_alloc_snapshot; forwarder quotes priced once per cycle, cheapest mode) by volume share: freight x unit volume /
        shipment volume (independent of qA; for an item outside the group = joining at the average cost per CBM)."""
        snap = self._alloc_snapshot(t)
        if snap['cbm'] <= 0:
            return None
        best = self._best_mode(t, obs, ('alloc', snap['cyc']), snap['kg'], snap['cbm'], snap['val'], exact_key=False)
        if best is None:
            return None
        return best[1] * float(it['info'].get('dims_in3', 100.0)) * IN3_CBM / snap['cbm']

    def _best_mode(self, t, obs, key, kg, cbm, value, modes=MODES, exact_key=True):
        """(mode, total freight + customs fees) at the cheapest mode from forwarder quotes (None while pending)."""
        tb = self._tb(obs)
        res = []
        for m in modes:
            q = self.R.ask(tb, t, key + ((m, round(kg, 1), round(cbm, 3)) if exact_key else (m,)),
                           lambda m=m: tb.freight_quote(m, kg, cbm, value=value))
            if q is None:
                return None
            if q.get('status') != 'ok':
                continue
            fees = (q.get('customs') or {}).get('fees', 0.0) if q.get('customs') else 0.0
            res.append((float(q['freight']) + float(fees), m))
        if not res:
            return None
        res.sort()
        return res[0][1], res[0][0]

    def procurement_rule(self, t, obs):
        self._now = t
        a = Action()
        if (self.tail or self.ov.get('resume')) and not self.tail_init_done:
            return a
        samples = self._samples_in_hand(obs)
        tests = self._tests(obs)
        review = t % SPEC['baseline']['review_days'] == 0
        LT, LTB = self.LT_A(), self.LT_B()
        pos = self._pos(obs)
        pos_by_quote = {_g(p, 'quote_id') for p in pos}
        for tid, it in sorted(self.items.items()):
            if it['dropped']:
                continue
            # ---- children's test: as soon as a sample is in hand (D20)
            if it['needs_test'] and tests.get(tid) not in ('passed', 'pending', 'requested') and tid in samples:
                if tests.get(tid) == 'failed' and it['test_req'] >= MODULE_INVENTED['test_retries'][0]:
                    if not it['listed']:
                        it['dropped'] = True
                    continue
                if it.get('test_day') is None or t - it['test_day'] >= 3:
                    a.test_requests.append(tid)
                    it['test_req'] += 1
                    it['test_day'] = t
            if self.tail and not it.get('spot_mode'):
                continue
            # ---- opening spot order
            if it['opening'] is None and not self.ov.get('skip_opening'):
                self._opening(t, obs, it, a)
            # ---- custom sourcing: inquiries + samples to the 3 lowest-listed suppliers
            if it['channel'] != 'B' and not it['sampled'] and not self.ov.get('no_custom') and not it.get('spot_mode'):
                for s in it['suppliers'][:int(self.p['n_quotes'])]:
                    sid = int(s['supplier_id'])
                    q = max(int(it['info'].get('moq_custom', 1) or 1), 1)
                    a.inquiries.append(Inquiry(sid, q, 'custom'))
                    a.samples.append(SampleOrder(sid, tid, 'custom'))
                    it['inq'][sid] = dict(day=t, n=1)
                    it['sampled'].append(sid)
                it['sample_day'] = t
            elif it['needs_test'] and not it['sampled'] and it['suppliers']:
                sid = int(it['suppliers'][0]['supplier_id'])
                a.samples.append(SampleOrder(sid, tid, 'custom'))
                it['sampled'].append(sid)
                it['sample_day'] = t
        # ---- requested custom POs that are now visible (once a day, before any order: audit H1)
        self._resolve_pending_pos(t, obs)
        # ---- first custom order and the 28-day channel review of EVERY non-dropped item, B-only items included (s9.3)
        if review:
            self._alloc_snapshot(t)                     # the cycle's hypothetical A shipment, before any channel change
        for tid, it in sorted(self.items.items()):
            if it['dropped'] or self.ov.get('no_custom'):
                continue
            if it.get('spot_mode') and it['channel'] != 'B' and not it['first_custom']:
                self._spot_review(t, obs, it, review)      # round-5 what-if P2 'ab+spot' (also in the s10 tail)
                continue
            if it['channel'] != 'B' and not it['first_custom'] and not self.tail:
                if it['sample_day'] is None:
                    continue
                # CD1 (MODULE_INVENTED inquiry_retry): a sampled supplier without a quote is asked again every 5 days
                # (3 inquiries in all) while the samples are awaited, so its reply is in by the first custom order
                if it.get('pending_A') is None:
                    self._retry_silent(t, it, a, it['sampled'], max(int(it['info'].get('moq_custom', 1) or 1), 1))
                arrived = samples.get(tid, set())
                if not (set(it['sampled']) <= arrived or t - it['sample_day'] >= self.p['sample_wait_max']):
                    continue
                # s9.3: after the samples are in (or the 21-day wait), the LOWEST QUOTE among the sampled suppliers gets
                # the order; a supplier whose sample is late stays a candidate (rev 2 kept only the arrived ones, so the
                # first sample in decided the supplier: checker rev 3, MODULE_SPEC_NOTES)
                cands = list(it['sampled'])
                q = self._qA(t, obs, it, first=True)
                self._order_A(t, obs, it, a, max(q, 1), cands)
                continue
            due = review and it['last_A_review'] != t
            retry = (not review and it['channel'] == 'B' and it.get('review_retry') is not None
                     and t - it['review_retry'] < SPEC['baseline']['review_days'])
            if due or retry:
                it['last_A_review'] = t
                was = it['channel']
                ch = self.channel_rule(t, obs, tid)
                it['channel'] = ch
                # a B-only item whose comparison waited for research data is re-evaluated on the next days
                # (MODULE_INVENTED review_retry); the first waiting day of the cycle is kept
                if was == 'B' and ch == 'B' and it.get('cost_cmp_pending'):
                    if not retry:
                        it['review_retry'] = t
                else:
                    it['review_retry'] = None
                if ch == 'B':
                    it['pending_A'] = None
                    continue
                if not it['first_custom'] and not self.tail:
                    continue                            # back from B without a custom order: sourcing / first order
                if self.ov.get('no_reorder'):
                    continue
                q = self._qA(t, obs, it)
                if q > 0:
                    sup = [it['supplier']] if it['supplier'] is not None else [s['supplier_id'] for s in
                                                                                it['suppliers'][:3]]
                    if self.ov.get('supplier_rule') == 'lowest_quote':
                        sup = [s['supplier_id'] for s in it['suppliers'][:int(self.p['n_quotes'])]]
                    self._order_A(t, obs, it, a, q, sup)
            elif it['channel'] != 'B' and it.get('pending_A') is not None:
                pa = it['pending_A']
                self._order_A(t, obs, it, a, pa['q'], pa['sup'], pending=True)
        # ---- daily B orders, pooled per category
        self._orders_B(t, obs, a, LTB)
        # ---- weekly consolidation of ready A goods
        self._consolidate(t, obs, a)
        # ---- escrow quality claims: one per received lot inside the claim window (MODULE_INVENTED escrow_claim_rule;
        #      audit L1: the stages / 'claimable' field read before do not exist in procurement.view)
        if not self.ov.get('no_escrow_claims'):
            rcv = self.__dict__.get('_received', {})
            for po in pos:
                pid = _g(po, 'po_id')
                if pid is None or pid in self.claimed or _g(po, 'stage') != 'received':
                    continue
                rd = rcv.get(int(pid), _g(po, 'received_day'))
                if rd is None:
                    continue                            # receipt not seen by this policy: window unknown
                if t - int(rd) <= SPEC['escrow_claim_days'] - 2:
                    a.escrow_claims.append(int(pid))
                    self.claimed.add(pid)
        return a

    def _po_visible(self, tid, pr):
        """the PO requested in `pr` (pending_po entry) is in obs.supply.pos: same quote id (when the view carries one) or
        same supplier, custom, placed after the request day."""
        for p in self._pos_tid.get(tid, ()):
            if _g(p, 'kind', 'custom') != 'custom':
                continue
            od = _g(p, 'order_day', _g(p, 'day'))
            if od is None or int(od) <= int(pr['day']):
                continue
            qid = _g(p, 'quote_id')
            if qid is not None and pr.get('quote_id') is not None:
                if int(qid) == int(pr['quote_id']):
                    return True
            elif int(_g(p, 'supplier_id', -1)) == int(pr['supplier']):
                return True
        return False

    def _resolve_pending_pos(self, t, obs):
        """pop every pending PO request whose PO is now visible (first custom order done, item ordered)."""
        self._index(obs, t)
        for tid in sorted(self.pending_po):
            pr = self.pending_po[tid]
            if self._po_visible(tid, pr):
                self.pending_po.pop(tid)
                it = self.items.get(tid)
                if it is not None:
                    it['first_custom'] = True
                    it['ordered'] = True
                    it['pending_A'] = None

    def _threepl_chosen(self, obs):
        tp = _g(_g(obs, 'shop', {}), 'threepl', {}) or {}
        st = _g(tp, 'status')
        if st in ('onboarding', 'live'):
            return True
        return self.threepl_idx is not None and self.ov.get('threepl', True)

    def _qA(self, t, obs, it, first=False):
        LT, LTB = self.LT_A(), self.LT_B()
        on, inA, inB, wl, _ = self.position(obs, it['tid'], t)
        IP = on + inA + inB - wl
        hw = it['hw']
        S_A = hw.forecast(t, 0, LT + 28) + self.p['z_A'] * hw.sigma(t, 0, LT + 28)
        if self.ov.get('hoard_qty') and first:
            return int(self.ov['hoard_qty'])
        if it['channel'] == 'AB':
            q = min(self.p['alpha_BS'] * hw.forecast(t, LT, LT + 27), S_A - IP)
        else:
            q = S_A - IP
        q = max(0.0, q)
        moq = max(int(it['info'].get('moq_custom', 1) or 1), 1)
        if 0 < q < moq:
            q = moq
        if first and q <= 0:
            q = moq if it['channel'] != 'B' else 0
        return int(math.ceil(q))

    def _order_A(self, t, obs, it, a, q, sups, pending=False):
        """place a custom PO for q units on the best live quote among `sups` (inquire first when none is live)."""
        tid = it['tid']
        pr = self.pending_po.get(tid)
        if pr is not None:
            if self._po_visible(tid, pr):
                # resolved (normally by _resolve_pending_pos at the start of the day): record it and go on to place
                # the NEW order -- returning here dropped every second 28-day order (audit H1)
                self.pending_po.pop(tid)
                it['first_custom'] = True
                it['ordered'] = True
                it['pending_A'] = None
            elif t - pr['day'] < MODULE_INVENTED['po_retry_days'][0]:
                return                                  # the request of a day ago is not visible yet: wait
            else:
                self.pending_po.pop(tid)                # not visible after po_retry_days: request again
        best = None
        for sid in sups:
            uq = self._unit_quote(obs, tid, q, sid)
            if uq is not None and (best is None or uq[0] < best[0]):
                best = uq
        if len(sups) > 1 and not it.get('first_custom'):
            # CD1 (MODULE_INVENTED inquiry_retry): a candidate that never quoted the item (a missed reply; each
            # inquiry draws its reply afresh) is part of the re-quote round of the first custom order -- asked again
            # (5 days after its last inquiry, at most 3 in all) and waited for before a live quote is taken
            if self._retry_silent(t, it, a, sups, q):
                it['pending_A'] = dict(q=q, sup=list(sups), day=t)
                return
        # s9.3 "向报价最低的那家": an expired quote still ranks its supplier (MODULE_INVENTED quote_memory, checker
        # rev 3); the cheapest remembered supplier without a live quote is asked again before a dearer one is taken
        if len(sups) > 1:
            cheap = None
            for sid in sups:
                p_ = self._mem_price(tid, sid, q)
                if p_ is not None and (cheap is None or p_ < cheap[0]):
                    cheap = (p_, int(sid))
            if cheap is not None and (best is None or (int(_g(best[1], 'supplier_id', -1)) != cheap[1]
                                                       and cheap[0] < best[0] - 0.005)):
                iq = it['inq'].get(cheap[1])
                n_sil = self._silent_n(tid, cheap[1], iq)
                if iq is None or n_sil < 3 or t - iq['day'] < 5:
                    it['pending_A'] = dict(q=q, sup=list(sups), day=t)
                    if iq is None or t - iq['day'] >= 5:
                        a.inquiries.append(Inquiry(cheap[1], int(max(q, 1)), 'custom'))
                        it['inq'][cheap[1]] = dict(day=t, n=n_sil + 1)
                    return
        if best is not None:
            qu = best[1]
            sid = int(_g(qu, 'supplier_id'))
            tiers = sorted(_g(qu, 'tiers', []) or [])
            q = max(int(q), int(tiers[0][0]) if tiers else int(q))
            if self.ov.get('haggle') and self._haggle(t, obs, it, qu, a):
                it['pending_A'] = dict(q=q, sup=[sid], day=t)
                return
            insp = self.ov.get('inspect', True) and self.insp.get(sid, dict(consec=0))['consec'] < \
                self.p['inspect_clear_lots']
            share = self._econ('p5_insp_share')
            if insp and share is not None:              # round-5 what-if P5 (sim05.econ): fee <= share x lot FOB
                insp = SPEC['inspect_fee'] <= float(share) * float(q) * float(best[0])
            split = self.ov.get('split_express')
            if split:
                # R81 (finalize_eplus F2): n entries of <= split $ each, total >= q and every PO >= MOQ (the v0.5
                # arithmetic n, per = q // MOQ, MOQ could drop up to MOQ - 1 units)
                unit = best[0]
                moq = int(tiers[0][0]) if tiers else 1
                n = max(1, int(math.ceil(q * unit / float(split))))
                per = int(math.ceil(q / n))
                if per < moq:
                    n = max(1, q // moq)
                    per = int(math.ceil(q / n))
                for _ in range(n):
                    a.purchase_orders.append(PurchaseOrder(int(_g(qu, 'quote_id')), per, mode='express', inspect=insp,
                                                           pay_method='wire'))
            else:
                a.purchase_orders.append(PurchaseOrder(int(_g(qu, 'quote_id')), int(q), mode=self.ov.get('A_mode'),
                                                       inspect=insp, pay_method='wire'))
            self.pending_po[tid] = dict(day=t, quote_id=_g(qu, 'quote_id'), supplier=sid)
            it.get('haggle', {}).pop(sid, None)
            it['supplier'] = sid
            it['cost_est'] = best[0] * (1 + self._tariff(obs, it['info']))
            # kept until the PO is visible (_resolve_pending_pos clears it), so a request the Sim refused is placed
            # again after po_retry_days by the daily pending path instead of waiting for the next review
            it['pending_A'] = dict(q=int(q), sup=[sid], day=t)
            return
        # no live quote: inquire (again after 5 days); switch supplier after 2 silent rounds
        it['pending_A'] = dict(q=q, sup=list(sups), day=t)
        for sid in sups:
            sid = int(sid)
            iq = it['inq'].get(sid)
            if iq is not None and t - iq['day'] < 5:
                continue
            n_sil = self._silent_n(tid, sid, iq)
            if n_sil >= 3 and len(sups) > 1:
                continue
            a.inquiries.append(Inquiry(sid, int(max(q, 1)), 'custom'))
            it['inq'][sid] = dict(day=t, n=n_sil + 1)
        if all(self._silent_n(tid, s, it['inq'].get(int(s))) >= 3 for s in sups) and len(it['suppliers']) > len(sups):
            nxt = [s['supplier_id'] for s in it['suppliers'] if s['supplier_id'] not in sups][:1]
            it['pending_A']['sup'] = list(sups) + nxt

    def _has_quoted(self, tid, sid):
        """supplier sid has sent at least one custom ladder for tid (MODULE_INVENTED quote_memory)."""
        return int(sid) in self.__dict__.get('_qmem', {}).get(tid, {})

    def _silent_n(self, tid, sid, iq):
        """consecutive UNANSWERED custom inquiries to sid for tid (MODULE_INVENTED inquiry_retry, round-5 review P5): an
        inquiry answered by a ladder (a remembered quote dated on or after it) resets the count, so only silent rounds
        count against the cap of 3 -- a quote that expired before the order does not use up the supplier's
        inquiries (world 1: T1-051 supplier 79 answered its third inquiry on day 11, valid to 18, and could not be
        asked again at the first order on day 23)."""
        if iq is None:
            return 0
        e = self.__dict__.get('_qmem', {}).get(tid, {}).get(int(sid))
        if e is not None and int(e[1]) >= int(iq['day']):
            return 0
        return int(iq['n'])

    def _retry_silent(self, t, it, a, sups, q):
        """CD1 (MODULE_INVENTED inquiry_retry): every supplier in `sups` that never quoted the item is asked again 5 days
        after its last inquiry, at most 3 inquiries in all (an inquiry is answered within 5 days or not at all).
        Returns the suppliers still awaited: silent ones whose last inquiry is less than 5 days old."""
        tid = it['tid']
        waiting = []
        for sid in sups:
            sid = int(sid)
            if self._has_quoted(tid, sid):
                continue
            iq = it['inq'].get(sid)
            if iq is not None and t - iq['day'] < 5:
                waiting.append(sid)
                continue
            n_sil = self._silent_n(tid, sid, iq)
            if n_sil >= 3:
                continue
            a.inquiries.append(Inquiry(sid, int(max(q, 1)), 'custom'))
            it['inq'][sid] = dict(day=t, n=n_sil + 1)
            waiting.append(sid)
        return waiting

    def _haggle(self, t, obs, it, qu, a):
        """binary-search counteroffers (strategy 'haggle'): returns True while a counter is outstanding.  Outcomes are
        read from the procurement events (counter_reply: accepted_at_quote / unchanged / new_quote; counter_refused)."""
        from ..interface import Counter
        hs = it.setdefault('haggle', {})
        qid = int(_g(qu, 'quote_id'))
        sid = int(_g(qu, 'supplier_id'))
        tiers = sorted(_g(qu, 'tiers', []) or [])
        price = float(tiers[0][1]) if tiers else 0.0
        st = hs.get(sid)
        if st is None:
            st = hs[sid] = dict(lo=0.80 * price, hi=price, rounds=0, last=None, day=None, qid=None, done=False)
        if st['done']:
            return False
        if st['last'] is not None:
            rep = self.__dict__.get('_counter_rep', {}).get(st['qid'])
            if rep is None:
                if t - st['day'] < 3:
                    return True
                st['done'] = True
                return False
            if rep in ('accepted_at_quote', 'refused'):
                st['done'] = True
                return False
            if rep == 'unchanged':
                st['lo'] = st['last']
            else:                                       # new_quote: the supplier came down part of the way
                st['hi'] = min(st['hi'], price)
            st['last'] = None
        if st['rounds'] >= 3 or st['hi'] - st['lo'] < 0.01 * st['hi']:
            st['done'] = True
            return False
        x = round(0.5 * (st['lo'] + st['hi']), 2)
        a.counters.append(Counter(qid, x))
        st.update(last=x, day=t, qid=qid, rounds=st['rounds'] + 1)
        return True

    def _own_forecast(self, it, t):
        """the item's Holt-Winters forecast rests on its own sales (listed for at least the s9.3 prior window of 28
        days), not on the 0.5/day prior."""
        return bool(it.get('listed')) and t - int(it.get('list_day', t)) >= int(SPEC['baseline']['fc_prior_days'])

    def _spot_review(self, t, obs, it, review):
        """round-5 what-if P2 'ab+spot' (sim05.econ): an A-only item whose forecast does not cover the custom MOQ is
        re-ordered from a spot factory (express) at each 28-day review up to S = Fc(t, t + LT_spot + 28) + z_A sigma
        (and at once when it has nothing on hand or on order and its last spot re-order is >= 14 days old); it leaves
        spot mode (custom sourcing and the first
        custom order follow) when 365 x forecast/day >= custom MOQ."""
        if it['opening'] != 'spot' or t - int(it.get('spot_po_day', -10 ** 6)) < 3:
            return                                      # the spot request is still open / its PO not yet visible
        hw = it['hw']
        moq = max(int(it['info'].get('moq_custom', 1) or 1), 1)
        if review and self._own_forecast(it, t) and 365.0 * hw.daily(t) >= moq:
            it['spot_mode'] = False
            return
        on, inA, inB, wl, _ = self.position(obs, it['tid'], t)
        IP = on + inA + inB - wl
        urgent = IP <= 0 and t - int(it.get('spot_day', -10 ** 6)) >= 14
        if not (review or urgent):
            return
        LTs = 15
        S = hw.forecast(t, 0, LTs + 28) + self.p['z_A'] * hw.sigma(t, 0, LTs + 28)
        q = S - IP
        if q <= 0:
            return
        it['opening'] = None
        it['spot'] = None
        it['spot_q'] = int(math.ceil(q))
        it['spot_day'] = t

    def _opening(self, t, obs, it, a):
        """s9.3 opening spot order: B (wholesaler) for two-channel items, spot factory for A-only items."""
        if it['avail'] == 'AB' and not self.ov.get('no_B') and self.channel_force != 'A':
            wr = self._wh_row(it['sub'], it['tid'])
            if wr is None:
                return
            it['opening'] = 'B'
            it['open_B_q'] = None                      # placed in the pooled B order of the day
            return
        # spot factory order (A-only items, or allA)
        st = it.get('spot')
        if st is None:
            sups = it['suppliers'][:int(self.p['n_quotes'])]
            q = max(int(it['info'].get('moq_spot', 1) or 1), int(math.ceil(28 * SPEC['baseline']['fc_prior'])))
            if it.get('spot_q'):                        # round-5 what-if P2 spot re-order quantity
                q = max(int(it['info'].get('moq_spot', 1) or 1), int(it['spot_q']))
            for s in sups:
                a.inquiries.append(Inquiry(int(s['supplier_id']), q, 'spot'))
            it['spot'] = dict(day=t, q=q, sups=[int(s['supplier_id']) for s in sups])
            return
        best = None
        for qu in self._q_tid.get(it['tid'], ()):
            if _g(qu, 'kind') != 'spot':
                continue
            if int(_g(qu, 'valid_until', -1)) < t + 1:
                continue
            tiers = sorted(_g(qu, 'tiers', []) or [])
            if not tiers:
                continue
            pr = float(tiers[0][1])
            if best is None or pr < best[0]:
                best = (pr, qu, int(tiers[0][0]))
        if best is None:
            if t - st['day'] >= 7:
                it['spot'] = None                     # ask again
            return
        q = max(st['q'], best[2])
        kg = q * float(it['info'].get('weight_lb', 1.0)) * LB_KG
        cbm = q * float(it['info'].get('dims_in3', 100.0)) * IN3_CBM
        bill = max(kg, SPEC['express_dim'] * cbm)
        mode = 'express' if bill <= SPEC['baseline']['express_cap_kg'] else 'air'
        if self.ov.get('spot_hold'):
            mode = None
        a.purchase_orders.append(PurchaseOrder(int(_g(best[1], 'quote_id')), int(q), mode=mode, inspect=False,
                                               pay_method='wire'))
        it['opening'] = 'spot'
        it['spot_po_day'] = t
        it['ordered'] = True
        it['cost_est'] = best[0] * (1 + self._tariff(obs, it['info'])) + SPEC['express_mult'] * self._fax(obs) * \
            bill / q + SPEC['baseline']['express_fixed'] / q
        it['open_spot_quote'] = _g(best[1], 'quote_id')

    def _orders_B(self, t, obs, a, LTB):
        by_c = {}
        for tid, it in sorted(self.items.items()):
            if it['dropped'] or it['avail'] != 'AB':
                continue
            if self.tail and not it['listed']:
                continue
            wr = self._wh_row(it['sub'], tid)
            if wr is None or not wr.get('in_stock', True):
                continue
            cp = max(int(wr.get('case_pack', 1) or 1), 1)
            W = float(wr.get('W', 0.0))
            if it['opening'] == 'B' and not it['ordered']:
                if self.ov.get('b_policy') == 'one_case':
                    q = cp
                else:
                    q0 = max(cp, int(math.ceil(28 * SPEC['baseline']['fc_prior'])))
                    q = int(math.ceil(q0 / cp) * cp)
                by_c.setdefault(it['c'], []).append((tid, q, W, cp, True, wr))
                continue
            if it['channel'] == 'A' or not it['ordered'] or self.ov.get('no_B_reorder'):
                continue
            on, inA, inB, wl, arrA = self.position(obs, tid, t, LT_B=LTB)
            IPf = on + inB + arrA - wl
            if self.ov.get('b_policy') == 'one_case':
                q = cp if IPf < 1 else 0
                urgent = IPf < 1
            else:
                hw = it['hw']
                S_B = hw.forecast(t, 1, LTB + 1) + self.p['z_B'] * hw.sigma(t, 1, LTB + 1)
                q = max(0.0, S_B - IPf)
                q = int(math.ceil(q / cp) * cp) if q > 0 else 0
                urgent = IPf < hw.forecast(t, 1, max(LTB, 1))
            if q > 0:
                by_c.setdefault(it['c'], []).append((tid, q, W, cp, urgent, wr))
        for c in sorted(by_c):
            last = self.wh_pending.get(c)
            if last is not None and t - last < 1:
                continue
            lines = by_c[c]
            val = sum(q * W for _, q, W, _, _, _ in lines)
            mn = max([float(wr.get('minimum', 0.0) or 0.0) for *_, wr in lines] or [0.0])
            if val < mn - 1e-9:
                if not any(u for _, _, _, _, u, _ in lines) or val <= 0:
                    continue
                f = mn / val
                lines = [(tid, int(math.ceil(q * f / cp) * cp), W, cp, u, wr) for tid, q, W, cp, u, wr in lines]
            wo = WholesaleOrder(c=c, source='cat', lines={tid: int(q) for tid, q, *_ in lines})
            a.wholesale_orders.append(wo)
            self.wh_pending[c] = t
            for tid, *_ in lines:
                it = self.items[tid]
                it['ordered'] = True
                if it['cost_est'] is None:
                    it['cost_est'] = float(next(W for x, _, W, *_ in lines if x == tid))

    def _consolidate(self, t, obs, a):
        period = self.ov.get('consolidate', 'weekly')
        if period == 'weekly' and self._weekday(obs, t) != 0:
            return
        if period == 'monthly' and not (C.doy(t) in set(np.cumsum(np.r_[0, C.MONTH_DAYS[:-1]]).tolist())):
            return
        ready = [p for p in self._pos(obs) if _g(p, 'stage') == 'ready' and not _g(p, 'mode') and not _g(p, 'booked')]
        if not ready:
            return
        kg = cbm = val = 0.0
        for p in ready:
            info = self.items.get(_g(p, 'tid'), {}).get('info', {})
            q = float(_g(p, 'qty', 0) or 0)
            kg += q * float(info.get('weight_lb', 1.0)) * LB_KG
            cbm += q * float(info.get('dims_in3', 100.0)) * IN3_CBM
            val += q * float(_g(p, 'unit_price', 0.0) or 0.0)
        ids = tuple(sorted(int(_g(p, 'po_id')) for p in ready))
        best = self._best_mode(t, obs, ('book', ids), kg, cbm, val)
        if best is None:
            return
        mode = best[0]
        self.last_mode = mode
        a.bookings.append(ShipmentBooking(po_ids=list(ids), mode=mode))

    # ------------------------------------------------------------------------------------------------ finance
    def finance_rule(self, t, obs):
        a = Action()
        books = _g(obs, 'books', {}) or {}
        cash = self._cash(obs)
        # SBA micro on day 60 if cash < $100k (not in the tail: no new loans)
        if not self.tail and not self.sba_done and t == int(self.p['sba_day']) and not self.ov.get('no_loans'):
            self.sba_done = True
            if cash < self.p['sba_cash']:
                a.credit_applications.append('sba_micro')
        # prepay above the trailing-60-day cash outflow, highest rate first
        out60 = _g(books, 'cash_out_60d')
        if out60 is None:
            h = self.cash_hist
            out60 = sum(max(0.0, h[i - 1][1] - h[i][1]) for i in range(1, len(h)))
        excess = cash - float(out60)
        loans = dict(_g(books, 'loans', {}) or {})
        if excess > MODULE_INVENTED['prepay_min'][0] and loans and not self.ov.get('no_prepay'):
            rates = loan_rates(obs)
            for prod in sorted(loans, key=lambda k: (-rates.get(k, 0.0), k)):
                if prod == 'mca':
                    continue
                bal = float(loans[prod] or 0.0)
                if bal <= 0.01 or excess <= MODULE_INVENTED['prepay_min'][0]:
                    continue
                x = round(min(bal, excess), 2)
                a.prepay[prod] = x
                excess -= x
        # bond: continuous after 6 formal entries in 12 months
        fin = _g(obs, 'finance', {}) or {}
        n_formal = int(_g(fin, 'formal_entries_12m', 0) or 0)
        if not self.bond_done and n_formal >= int(self.p['bond_formal_n']):
            bond = _g(fin, 'bond') or _g(_g(obs, 'shop', {}), 'bond')
            if bond != 'continuous':
                a.bond = 'continuous'
            self.bond_done = True
        # Shopify plan monthly by lowest fee + card fees on trailing 30-day revenue
        if not self.tail and t > 0 and C.doy(t) in self._month_firsts():
            plan = _g(_g(obs, 'shop', {}), 'plan', self.shopify_plan) or self.shopify_plan
            if plan != 'off':
                R = self._revenue(obs, t, 30)
                cost = {k: SPEC['subs']['shopify_' + k] + SPEC['plan_rates'][k] * R for k in ('basic', 'grow',
                                                                                          'advanced')}
                best = min(sorted(cost), key=lambda k: cost[k])
                if best != str(plan).replace('_annual', '') and best != self.shopify_plan:
                    a.shopify_plan = best
                    self.shopify_plan = best
        return a

    @staticmethod
    def _month_firsts():
        return set(np.cumsum(np.r_[0, C.MONTH_DAYS[:-1]]).astype(int).tolist())

    # ------------------------------------------------------------------------------------------------ frozen tail
    def _tail_init(self, t, obs, a):
        """s10: rebuild the state from the observation at T (listed items, latest supplier per item, forecasts)."""
        listed = self._listed(obs)
        subs = sorted({str(_g(r, 'sub')) for r in listed.values() if _g(r, 'sub') is not None})
        tb = self._tb(obs)
        ready = True
        for sub in subs:
            if self.R.ask(tb, t, ('listing', sub), lambda sub=sub: tb.supplier_search(sub)) is None:
                ready = False
        if not ready:
            return
        pos = self._pos(obs)
        for tid, row in sorted(listed.items()):
            sub = str(_g(row, 'sub'))
            it = self._new_item(t, obs, tid, sub, listed=True)
            it['list_day'] = int(_g(row, 'list_day', 0) or 0)
            it['opening'] = 'done'
            it['ordered'] = True
            it['first_custom'] = True
            mine = [p for p in pos if _g(p, 'tid') == tid and _g(p, 'kind', 'custom') == 'custom']
            if mine:
                last = max(mine, key=lambda p: (int(_g(p, 'order_day', _g(p, 'day', 0)) or 0),
                                                int(_g(p, 'po_id', 0) or 0)))
                it['supplier'] = int(_g(last, 'supplier_id'))
            else:
                it['first_custom'] = False
                it['sample_day'] = t - 10 ** 6       # no sampling in the tail: order from the cheapest valid quote
                it['sampled'] = [int(s['supplier_id']) for s in it['suppliers'][:int(self.p['n_quotes'])]]
                if self._econ('p2_channel') in ('ab+spot', 'observed') and it['avail'] == 'A' and \
                        self.channel_force is None:
                    it['spot_mode'] = True           # round-5 what-if P2: re-assessed by _spot_review at reviews
                    it['opening'] = 'spot'
            hw = it['hw']
            hw.start_day = it['list_day']
            u = self._series(obs, 'units', tid)
            if u is not None:
                d = it['list_day'] + 6
                while d <= t - 1:
                    hw.update(d, self._sum_last(u, d, 7), 1.0)
                    d += 7
            if it['avail'] == 'AB':
                it['channel'] = 'AB'
            self.sel.setdefault(it['c'], [])
            if sub not in self.sel[it['c']]:
                self.sel[it['c']].append(sub)
        self.selected = True
        self.added = True
        self.tail_init_done = True
        if self.tail:
            a.display_order = {s: [] for s in subs}      # default display order (s10)
