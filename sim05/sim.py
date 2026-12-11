"""sim05.sim -- the daily simulator (owner WP7).  s12 order T0-T11, mapped in DESIGN.md 1.5.  Interfaces frozen (rev 2).

    sim = Sim(world, policy, run_seed=0, options=None)
    res = sim.run()                    # run.Result

Day 0 starts from world.warm (rivals at the end of the warm-up, our shop empty, bank = K0, Shopify Basic + state fee +
domain + agent on, no 3PL).  The policy acts on days 0..T-1 (T ~ U{912..1095} from Purpose.T_DRAW, or options fixed_T);
from T the frozen baseline (policies.baseline.RuleBaseline(tail=True, tail_prices=...)) takes over all controls with the
inherited state; after T10 of day T+182 the score is computed (ledger.score / ledger.bankrupt_score).  A bankruptcy stops
the run on the bankruptcy day (score by the s10 formula with DN from run.do_nothing_liq).

Per day, per category, the T4-T6 calls follow demand.py's "T4 CALL ORDER" exactly (D95); rivals' demand is always
demand.rival_expected (D101).  Cost paths c_D,j(t) and W_j(t) come from world.cost_base (base paths) or are computed once
at start for shocked paths (critique 27).  Iteration over dicts / sets keyed by strings is always in sorted order (D97).

Options (run.DEFAULT_OPTIONS): fixed_T, horizon (plain run of exactly `horizon` days, score = liquidation equity at the
end), z_neutral, ads_off, no_rival_reaction, rival_only (our shop absent), shocks (paths), catalogue (use world.shocks,
D88), tariff_step (day, add), freight_mult (day, mult), K0, unlimited_stock, record_daily (daily series; else monthly
aggregates), check_ledger, probe (dict passed to strategy probes: T, day), compute_do_nothing, burn_cash [(day, $)]
(PROBE-ONLY, D87), hooks [(day, name, fn)] (D96).

Hooks (D96, critique 25): fn(sim, t) -> JSON-able dict, called after T10 of day `day` (before T11); results go to
Result.data['hooks'][name].  Acceptance statistics that need the live MarketState or latent values (R19 expectation,
R43, R57, R70) are computed by hooks inside the run; only their scalars are cached.  Hooks may read anything but must not
change state (WP7 asserts a state hash before / after in tests).

WP7 implementation notes (also in the registries below):
  * The first policy call is act(0, obs(0)) at T11 of day 0; that "day-0 action" takes effect at T0 of day 1 (finance
    bills the cancellable day-0 items for month 0 on day 1, so a day-0 cancellation is never billed, D24 / WP1
    day0_deferral; policies.base.DoNothingPolicy cancels at t == 0).
  * run(until=d) stops after T10 + hooks of day d-1 and leaves that day's T11 pending; snapshot() + set_policy() then let
    a branch arm take that T11 (DESIGN 4.4 branch arms start from the baseline state at day d).
  * At T0 of day T the agent's last action (decided at T-1) is applied first, then the tail starts: tail prices are fixed
    (frozen_tail_prices), the frozen baseline is built and acts once on obs(T-1) with the agent's last action in effect,
    and that action is applied at once; from T11 of day T on the frozen baseline acts every day.
  * Our customers are created and their post-purchase BG/NBD dropout drawn by demand.add_customers (WP4 helper) right
    after serve_ours; the whole waitlist is passed to serve_ours in place (WP4 removes served / expired entries).
"""
import copy
import dataclasses
import hashlib
import inspect
import math
import time
from dataclasses import replace

import numpy as np

from . import common as C
from . import interface as I
from . import state as S
from .constants import CATS, SPEC, INVENTED
from . import paths as pathsmod
from . import ledger as ledgermod
from . import finance, aftersales, fulfilment, procurement, wholesale, logistics, demand, ads, rivals, tools, suppliers

MODULE_INVENTED = {
    'first_act_day': (0, 's10 "day-0 actions" / s12 T0: the first policy call is act(0) at T11 of day 0, effective at '
                         'T0 of day 1 (same reading as finance day0_deferral and policies.base.DoNothingPolicy)'),
    'paths_d0': (-400, 'first day of the per-run paths (tools.index_history needs public history before day 0; the '
                       'paths are deterministic in the world seed over a fixed span, so the range is immaterial)'),
    'ad_budget_affordability': ('scale = min(1, liquidity / sum of today\'s budgets), 0 if liquidity <= 0',
                                's10 lists "today\'s ad budget" as optional spending ("付不起就不执行") without saying '
                                'whether a partly affordable budget runs; v0.4 ran ads while liquidity > 0; '
                                '"afford" = liquidity as for every optional payment (finance SPEC_NOTES, D86)'),
    'ad_posting': ('daily dr ads / cr ap(creditor ads) per category at T6', 'D77: FirmFinance.settle bills the unbilled '
                   'ap(ads) balance every Monday (WP1 contract); the Sim never registers ad bills itself'),
    'ads_need_listing': (True, 's2 / s13: an ad of ours in a category runs only while the store is open and at least '
                               'one item is listed in that category (Shopping ads advertise listed products)'),
    'ad_gate_by_budget': ('our book bid = the agent\'s bid; the day\'s participation is gated through the book budget '
                          '(0 when ads cannot run)', 'ads.prepare_ads detects learning periods from changes of the book '
                          'bid (D12), so pausing must not touch the bid'),
    'all_searches_factor': (20.0, 's17 "A_t: all searches of the day": the spec gives no share of non-modelled searches; '
                                  'the same factor as fakes.FakeView'),
    'rating_display': ('round(rate_ws / rate_w, 1); None without reviews',
                       's17 rival pages show "rating (1 dp)" without saying which average; the exponentially weighted '
                       'star mean of the state (tau 180 d) is used'),
    'reply_tag': ("fallback only: 'high' if reply_p > 0.8 else 'mid'", 's9.0 says the public tag is derived from '
                  'reply_p without naming the tags; SimView.platform_listings uses suppliers.platform_listings (WP3) '
                  'when it exists, so this applies only without it'),
    'cash_out_60d': ('sum over 60 days of the gross bank outflow excluding loan principal (Ledger.cash_out_total: '
                     'every credit to bank whose debit is not loan; interest paid counts)',
                     's10 "现金支出（不含还款）" for the tail prepay rule (audit F5): repayment = principal'),
    'contrib_window': (28, 's8 entry rule "平均贡献毛利率": our margin = trailing-28-day sums of (revenue - refunds - '
                           'cogs - payment fees - fulfilment - unsellable-return write-off) / revenue, the same window '
                           'and terms as the rivals\' D67 margin (rivals.contribution_margin, 28-day units ring); '
                           'procurement losses booked to inventory_loss (fraud, escrow refunds) are not unit '
                           'contribution and stay out (audit F4)'),
    'public_indices': (('fax', 'lcl', 'fbx', 'cpi', 'r_f', 'prime', 'L_door', 'dim_divisor', 'postage_list'),
                       'SimView.index_series whitelist: interface "public exogenous series (fax, lcl, fbx, cpi, r_f, '
                       'prime)" plus the freight_rates fields; latent series (cpc_index, pi_late, ocean_shock, X, '
                       'fob_index) raise KeyError (audit F2)'),
    'delivery_ring_days': (90, 'ShopDyn ontime_90 / late_mean_90 of our shop: trailing 90 delivery days (name)'),
    'liq_series_days': ('last day of each calendar month and the final day (daily with record_daily)',
                        'Result liq_series "monthly" without the day'),
    'series_hash_days': ('every 50 days and the final day', 'R02 compares the first 600 days of two runs'),
    'brand_search_backcast': ('the first warm-up day\'s value before day -91 (0 for our brand)',
                              's11.5 item 9 backcasts head terms only (tools.backcast_search)'),
    'tail_price_round': ('cent', 's10 tail total = sales-weighted mean; rounded to the cent like every posted price'),
    'fixed_fees_fv': ('(state fee + agent + 3PL monthly minimum once a 3PL is chosen) on every first of month in '
                      '[d, T+182], compounded at r_f to T+182', 'R84 construction check (DESIGN 5 R84, D85); the 3PL '
                      'minimum is counted even before go-live, but not for a 3PL that will not be live at T (frozen '
                      'in the tail, F7)'),
    'cat_stats': ('conv_y1 = (rivals\' expected buyers + our new customers) / realised arrivals, days 0-364; '
                  'org_share_y1 = rivals\' organic visits / rivals\' visits (RivalDay.visits)',
                  'R06 / R61 measured on the run (DN year 1); the spec defines the targets, not the run statistics'),
    'customs_record': ('Result customs = sum of fees + duty over procurement entries, customs_fees = fees, import_value = '
                       'aggregated entry value', 'R81 "customs cost not lower": customs fees and duty are capitalised '
                       'into inv_transit, so no P&L line carries them'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.0 / s13 unlimited_stock option: affects only the stock passed to demand; fulfilment.ThreePL takes stock at '
    'once, so orders above the 3PL stock fail to ship and are refunded (seller cancellation); the v0.4 cost-at-c_D '
    'shortcut is not ported because fulfilment owns COGS.',
    'Result.repeat_cohort expected values (R19): the expectation from each customer\'s own (lam, p, lapse, mult) is left '
    'to the accept_v05 hook r19_expectation (D96); the Sim records the realised 52-week repeats of the day 0-365 cohort.',
    's17 term_bidders / first_slot_cpcs for past days: the bidder count uses the current ad book; first-slot CPC samples '
    'come from AdBook.first_slot_cpc (last 30 days) and WarmHistory.first_slot_cpc.',
]
MODULE_SPEC_NOTES = [
    's2 / s17 ad reports (audit DA-6, checker rev 3): the per-term impressions of our ads report (observation ads, '
    'Result ads) are dayads.extra["impressions_shown"][:, 0] = searches x sum_slot P(slot) for every term, brand terms '
    'included; dayads.impressions_w (D63, position-weighted, head terms only) feeds G only.  Fallback to impressions_w '
    'only for a dayads without the field (stubs).',
    's10 / s12: at T0 of day T the agent\'s action of day T-1 is applied first, then the frozen baseline takes over and '
    'its first action (on the observation of day T-1 with the agent\'s last action in effect) is applied the same T0.',
    's10 frozen tail: the Sim enforces the tail prices, no listing changes, default display order, kept plan / 3PL / bond '
    '/ subscriptions and no new loans or MCA, whatever the frozen policy returns.',
    's10 frozen tail "接管全部控制量" (audit F1 / H3): at T every bid and budget of ours is reset to 0 and fast_promise '
    'to False before the frozen baseline acts, and on every tail day the baseline\'s bids / budgets are the complete '
    'set (a term it does not name gets bid 0 and budget 0: the agent\'s brand-term and unlisted-subcategory bids '
    'stop); balance payments are forced to auto (s9.3 / s9.5 pay balances); promise, leniency, return and ticket '
    'rules are the baseline\'s values from its first action on (the agent\'s leniency stays until the baseline has '
    'measured the rival median).',
    's10 "T 时没有上线的 3PL，尾段也不开" (audit F7): at T0 of day T a signed 3PL that is not live (go-live day >= T, '
    'incl. one signed by the agent\'s last action) has its go-live cancelled (fulfilment.ThreePL.freeze_onboarding), '
    'so the store stays closed through T+182; goods it holds stay held at 2x storage.',
    's10 service suspension (audit F8): a Shopify bill (plan fees, negative processor balance) more than 7 days '
    'overdue closes the store like a 3PL suspension ("它的服务暂停": Shopify\'s service is the store).',
    's10 liquidation equity (audit F6 / S10): stock = fulfilment.ThreePL.valuation_lots (stored, held for go-live and '
    'picked backlog units); the D93 gate counts held lots as stock.',
    's13 listing: a listing request needs an item price set now or earlier (Action.prices); without one it is rejected '
    '(reason "no price") -- the spec has no default price and the s13 cap is relative to rival prices only.',
    's13 / D93 listing gate: stock on hand, a confirmed and not cancelled A PO (procurement view stages), or a placed B '
    'order (wholesale pipeline / view); also a chosen 3PL and, for toys and A9, a valid children\'s-product test.',
    's13: purchase orders and wholesale orders need a chosen 3PL (today\'s choice counts); otherwise rejected.',
    's13 promise floor: promise_days >= handling + the fastest transit over the four regions (logistics.fastest_transit).',
    'interface.Observation.public terms: brand terms of dormant entrants are left out until they enter (their public id '
    'would reveal a future entry).',
    's2 head-term searches for G (D63): realised new shoppers N[k] x p_head[k] + occasion head searches (ours sampled, '
    'rivals\' grid expected) -- the same formula rivals.step_day must use for the D101 identity.',
    's12 T6: when our shop has nothing listed in a category, no customers and no waiters there, demand.rival_expected is '
    'called with ours=None (our shop absent) -- the D101 path -- and serve_ours is skipped.',
    's10 bankruptcy L_b ("破产时未发货订单的供应商定金计为 0", D87 "unshipped supplier deposits at 0", audit F9): only '
    'the factory deposits of A POs not yet shipped count 0 (procurement pipeline(unshipped_zero=True), owned by '
    'procurement); prepaid wholesale orders are full prepayments, not deposits, and keep their normal pipeline value.',
    's6 / s12 T7: an order charged at T6 that the 3PL cannot pick (no stock) is refunded at once as a seller '
    'cancellation (aftersales.cancel); counted in Result.ship_failed (0 in every test run).',
    's12 T6 / T7: the ad charges of the day are posted dr ads / cr ap(ads) per category after T6; T3 entry inputs and '
    'the rival DS budget margins come from rivals.RivalMarket.entry_inputs / contribution_margin (after '
    'prepare_state), exactly as rivals.step_day, so the do-nothing Sim equals rival_only_run to 1e-9 (tested).',
]

PATH_D0 = -400
CONTRIB_LINES = ('revenue', 'sales_returns', 'cogs', 'payment_fees', 'fulfilment', 'return_loss')   # s8 / D67 (F4)
TERM_US = ('brand', 'us')
NHEAD = S.NSUB
CONFIRMED_STAGES = ('confirmed', 'in_production', 'ready', 'inspecting', 'awaiting_balance', 'shipped', 'at_customs')
UNSHIPPED_STAGES = ('requested', 'confirmed', 'in_production', 'ready', 'inspecting', 'awaiting_balance')
B_OPEN_STATUS_EXCL = ('cancelled', 'rejected', 'delivered', 'returned', 'refused')
STEPS = ('T0', 'T1', 'T2', 'T3', 'T4a', 'T4b', 'T4c', 'T5_T6', 'T7', 'T8', 'T9', 'T10', 'hooks', 'records', 'T11_obs',
         'T11_policy')
HASH_EVERY = 50


def _get(o, name, default=None):
    """field of a dict or an object (other packages' records may be either)."""
    if o is None:
        return default
    if isinstance(o, dict):
        return o.get(name, default)
    return getattr(o, name, default)


def _attr(o, *names):
    for n in names:
        v = getattr(o, n, None)
        if v is not None:
            return v
    return None


def _events_of(x):
    """list of event dicts from a module call's return value (None / dict / list)."""
    if x is None:
        return []
    if isinstance(x, dict):
        return [x] if 'kind' in x else []
    if isinstance(x, (list, tuple)):
        return [e for e in x if isinstance(e, dict)]
    return []


def _term_key(term):
    return '%s:%s' % (term[0], term[1])


_SIG = {}


def _accepts(fn):
    """parameter names fn accepts (None = any keyword, **kw), cached per function object."""
    k = id(fn)
    hit = _SIG.get(k)
    if hit is not None and hit[0] is fn:
        return hit[1]
    try:
        ps = inspect.signature(fn).parameters
        names = None if any(p.kind == p.VAR_KEYWORD for p in ps.values()) else frozenset(ps)
    except (TypeError, ValueError):
        names = None
    _SIG[k] = (fn, names)
    return names


def _call(fn, *args, **kw):
    """call fn with only the optional keyword arguments its signature accepts (packages add optional keywords
    additively; the skeleton signature is always satisfied by the positional arguments)."""
    names = _accepts(fn)
    if names is not None:
        kw = {k: v for k, v in kw.items() if k in names}
    return fn(*args, **kw)


def _make(cls, *args, **kw):
    return _call(cls, *args, **kw)


def _supplier_id(ci, u):
    """world-unique supplier id: WP3's suppliers.supplier_id (interface.supplier_uid gives the same ids)."""
    f = getattr(suppliers, 'supplier_id', None)
    return int(f(ci, u)) if f is not None else I.supplier_uid(ci, u)


def _fields(cls):
    try:
        return frozenset(f.name for f in dataclasses.fields(cls))
    except TypeError:
        return frozenset()


class SimView:
    """Implements interface.SimViewProtocol (frozen method list and semantics there) over a running Sim: S_t from the
    warm history / backcast / the run's records, rival public pages and histories (append-only arrays, views), visits,
    first-slot CPC samples, our ad account, static platform listings (built once per Sim), wholesale listings, public
    indices, freight rates."""

    def __init__(self, sim):
        self.sim = sim
        self.world = sim.world
        self.world_seed = int(sim.world.seed)
        self.run_seed = int(sim.run_seed)
        self.day = -1
        self.events = []            # the current observation's event list (ToolBox may append deferred answers)
        self.carry = {}             # persistent scratch space for tools (deferred calls across days)
        self._platform = {}
        self._chains = {}
        self._shop_of = {}
        for c in CATS:
            for s, pid in enumerate(sim.world.cats[c].shops.public_id):
                if s > 0 and pid:
                    self._shop_of[pid] = (c, s)

    # ------------------------------------------------------------------------------------------ helpers
    def _check_day(self, d1):
        if d1 > self.day + 1:
            raise ValueError('future days requested (d1=%d, today=%d)' % (d1, self.day))

    def _shop(self, public_id):
        if public_id not in self._shop_of:
            raise KeyError(public_id)
        return self._shop_of[public_id]

    def _search_matrix(self, c, d0, d1):
        """[d1 - d0, nterm] S_t of every term of category c."""
        sim = self.sim
        wh = sim.world.warm_history[c]
        nterm = len(sim.mk[c].ads.terms)
        out = np.zeros((max(d1 - d0, 0), nterm))
        days = np.arange(d0, d1)
        pre = days[days < -91]
        if len(pre):
            for k in range(NHEAD):
                out[:len(pre), k] = np.asarray(tools.backcast_search(sim.world, c, k, pre), float)
            first = np.asarray(wh.searches[0], float)
            for i in range(NHEAD, nterm):
                if sim.mk[c].ads.terms[i] != TERM_US:
                    out[:len(pre), i] = first[i]
        wm = (days >= -91) & (days < 0)
        if wm.any():
            out[wm] = np.asarray(wh.searches, float)[days[wm] + 91]
        rm = days >= 0
        if rm.any():
            out[rm] = sim.crec[c]['searches'][days[rm]]
        return out

    # ------------------------------------------------------------------------------------------ protocol
    def expected_searches(self, c, term, d0, d1):
        self._check_day(d1)
        i = self.sim.term_ix[c][tuple(term)]
        return self._search_matrix(c, int(d0), int(d1))[:, i].copy()

    def all_searches(self, d0, d1):
        self._check_day(d1)
        tot = np.zeros(max(int(d1) - int(d0), 0))
        for c in CATS:
            tot += self._search_matrix(c, int(d0), int(d1)).sum(axis=1)
        return tot * MODULE_INVENTED['all_searches_factor'][0]

    def rival_shops(self, c):
        sim = self.sim
        sh = sim.world.cats[c].shops
        act = sim.mk[c].shops.active
        return [sh.public_id[s] for s in range(1, sh.S) if bool(act[s])]

    def _page_row(self, c, t):
        """(p, shipfee, strike, in_stock, rating1, n_reviews) arrays over the rival items of c on day t."""
        sim = self.sim
        if t < -91:
            raise ValueError('no public page history before day -91')
        if t < 0:
            wh = sim.world.warm_history[c]
            r = t + 91
            return wh.p[r], wh.shipfee[r], wh.strike[r], wh.in_stock[r], wh.rating1[r], wh.n_reviews[r]
        pg = sim.page[c]
        return pg['p'][t], pg['shipfee'][t], pg['strike'][t], pg['in_stock'][t], pg['rating1'][t], pg['n_reviews'][t]

    def rival_listing(self, shop_public_id, t):
        t = int(t)
        self._check_day(t + 1)
        c, s = self._shop(shop_public_id)
        sim = self.sim
        cw = sim.world.cats[c]
        it = cw.items
        ridx = sim.rival_idx[c]
        p, sf, st, ins, rt, nr = self._page_row(c, t)
        subs = C.SUBS_OF[c]
        out = []
        cols = np.flatnonzero((it.owner[ridx] == s) & np.isfinite(p))
        for r in cols:
            j = int(ridx[r])
            strike = float(st[r])
            rating = float(rt[r])
            out.append(dict(pid='%s/%s' % (shop_public_id, it.tid[j]), tid=str(it.tid[j]), sub=subs[int(it.sub[j])],
                            name=it.name[j], price=float(p[r]), ship_fee=float(sf[r]),
                            strike_price=strike if math.isfinite(strike) else None, in_stock=bool(ins[r]),
                            rating=round(rating, 1) if math.isfinite(rating) else None, n_reviews=int(nr[r]),
                            leniency=float(sim.mk[c].shops.leniency[s]),
                            promise_days=int(sim.mk[c].shops.promise_days[s])))
        return out

    def rival_history(self, pid, d0, d1):
        shop, tid = str(pid).split('/', 1)
        c, s = self._shop(shop)
        sim = self.sim
        j = sim.tid_cj.get(tid, (None, None))[1]
        if j is None or int(sim.world.cats[c].items.owner[j]) != s:
            raise KeyError(pid)
        r = sim.rival_col[c][j]
        d0 = max(int(d0), -91)
        d1 = min(int(d1), self.day + 1)
        days = np.arange(d0, d1)
        cols = dict(p=[], ship_fee=[], strike=[], in_stock=[], rating=[], n_reviews=[])
        wh = sim.world.warm_history[c]
        w = days[days < 0]
        g = days[days >= 0]
        pg = sim.page[c]
        for name, wa, ra in (('p', wh.p, pg['p']), ('ship_fee', wh.shipfee, pg['shipfee']),
                             ('strike', wh.strike, pg['strike']), ('in_stock', wh.in_stock, pg['in_stock']),
                             ('rating', wh.rating1, pg['rating1']), ('n_reviews', wh.n_reviews, pg['n_reviews'])):
            parts = []
            if len(w):
                parts.append(np.asarray(wa[w + 91, r]))
            if len(g):
                parts.append(np.asarray(ra[g, r]))
            cols[name] = np.concatenate(parts) if parts else np.zeros(0)
        cols['days'] = days
        return cols

    def shop_visits_month(self, shop_public_id, month_index):
        sim = self.sim
        if shop_public_id == 'us':
            pairs = [(c, 0) for c in CATS]
        else:
            pairs = [self._shop(shop_public_id)]
        lo = -91
        days = np.arange(lo, self.day + 1)
        sel = days[sim.month_no[days - sim.month_no_d0] == int(month_index)]
        v = 0.0
        for c, s in pairs:
            wh = sim.world.warm_history[c]
            w = sel[sel < 0]
            g = sel[sel >= 0]
            if len(w):
                v += float(np.asarray(wh.visits, float)[w + 91, s].sum())
            if len(g):
                v += float(sim.crec[c]['visits'][g, s].sum())
        return dict(visits=v, uniques=SPEC['traffic_unique'] * v)

    def term_bidders(self, c, term, t):
        self._check_day(int(t) + 1)
        i = self.sim.term_ix[c][tuple(term)]
        return int((self.sim.mk[c].ads.bid[i, 1:] > 0).sum())

    def first_slot_cpcs(self, c, term, d0, d1):
        self._check_day(int(d1))
        sim = self.sim
        i = sim.term_ix[c][tuple(term)]
        d0, d1 = int(d0), int(d1)

        def dated(lst, last_day):
            """[(day, samples)] of a per-term list: (day, array) tuples (ads._record_first_slot) or plain per-day
            arrays ending at last_day (WarmHistory)."""
            if isinstance(lst, np.ndarray):
                return [(last_day, lst)]
            lst = list(lst)
            out = []
            for k, x in enumerate(lst):
                if isinstance(x, tuple) and len(x) == 2 and np.isscalar(x[0]):
                    out.append((int(x[0]), x[1]))
                else:
                    out.append((last_day - len(lst) + 1 + k, x))
            return out
        parts = []
        if d0 < 0:
            wl = sim.world.warm_history[c].first_slot_cpc[i] if i < len(sim.world.warm_history[c].first_slot_cpc) else []
            parts += [np.asarray(x, float).ravel() for d, x in dated(wl, -1) if d0 <= d < min(d1, 0)]
        lst = sim.mk[c].ads.first_slot_cpc[i] if i < len(sim.mk[c].ads.first_slot_cpc) else []
        parts += [np.asarray(x, float).ravel() for d, x in dated(lst, self.day) if max(d0, 0) <= d < d1]
        return np.concatenate(parts) if parts else np.zeros(0)

    def term_day_stats(self, c, term, t):
        sim = self.sim
        self._check_day(int(t) + 1)
        term = tuple(term)
        cw, mk = sim.world.cats[c], sim.mk[c]
        i = sim.term_ix[c][term]
        auc = ads.make_auctions(cw, sim.paths, int(t))
        auc = auc[i] if not isinstance(auc, dict) else auc.get(i, auc.get(term))
        q0 = float(mk.shops.ad_quality[0])
        shops, bids, quals = ads.term_bidders(cw, mk, i, int(t), q0)
        shops = np.asarray(shops, int)
        keep = shops != 0
        sc = (np.asarray(bids, float) * np.asarray(quals, float))[keep]
        qu = np.asarray(quals, float)[keep]
        da = sim._dayads.get(c)
        part = np.asarray(da.throttle[i, shops[keep]], float) if da is not None else np.ones(int(keep.sum()))
        mult = 1.0 if term[0] == 'head' else (SPEC['brand_quality_own'] if term == TERM_US
                                              else SPEC['brand_quality_other'])
        q_us = q0 * mult

        def evaluate(bid):
            st = auc.term_stats(np.r_[sc, float(bid) * q_us], np.r_[qu, q_us], cidx=1.0, part=np.r_[part, 1.0])
            click = float(np.asarray(st['click'])[-1])
            spend = float(np.asarray(st['spend'])[-1])
            return dict(click=click, cpc=spend / click if click > 0 else 0.0, spend=spend)
        return evaluate

    def our_ad_account(self):
        sim = self.sim
        t = self.day
        a = max(0, t - 29)
        sp = float(sim.rec['ad_spend'][a:t + 1].sum()) if t >= 0 else 0.0
        return dict(payment_method=bool(sim.ad_account), spend_30d=sp, suspended=bool(sim._suspended('ads', t)))

    def platform_listings(self, sub_code):
        if sub_code in self._platform:
            return self._platform[sub_code]
        if hasattr(suppliers, 'platform_listings'):           # WP3 owns the listing format and the supplier ids
            out = suppliers.platform_listings(self.sim.world, sub_code)
            self._platform[sub_code] = out
            return out
        c, k = C.SUB_INDEX[sub_code]
        cw = self.sim.world.cats[c]
        it, sp = cw.items, cw.suppliers
        out = []
        for j in np.flatnonzero((it.owner == -1) & it.offered & (it.sub == k)):
            rows = np.flatnonzero(sp.item == j) if sp is not None else []
            out.append(dict(tid=str(it.tid[j]), name=it.name[j], weight_lb=float(it.weight_lb[j]),
                            dims_in3=float(it.vol_in3[j]), hts=it.hts[j], duty0=float(it.duty0[j]),
                            channel='AB' if it.two_channel[j] else 'A', list_rank=int(it.list_rank[j]),
                            moq_spot=int(it.spot_moq[j]), moq_custom=int(it.custom_moq[j]),
                            suppliers=[dict(supplier_id=_supplier_id(cw.ci, u), kind=int(sp.kind[u]),
                                            certified=bool(sp.certified[u]), years=float(sp.years[u]),
                                            price_lo=float(sp.list_lo[u]), price_hi=float(sp.list_hi[u]),
                                            reply_tag='high' if sp.reply_p[u] > 0.8 else 'mid',
                                            guaranteed=bool(sp.guaranteed[u])) for u in rows]))
        out.sort(key=lambda d: (d['list_rank'], d['tid']))
        self._platform[sub_code] = out
        return out

    def _chain(self, c):
        if c not in self._chains:
            self._chains[c] = _make(wholesale.StockChain, self.sim.world, c, paths=self.sim.paths)
        return self._chains[c]

    def wholesale_listings(self, sub_code, t):
        t = int(t)
        self._check_day(t + 1)
        if hasattr(self.sim.ws, 'listings'):                  # the wholesale module's own platform view (same format)
            return self.sim.ws.listings(sub_code, t)
        c, k = C.SUB_INDEX[sub_code]
        sim = self.sim
        cw = sim.world.cats[c]
        it, cfg = cw.items, cw.wholesale
        W = sim.W_at(c, t)
        js = np.flatnonzero((it.owner == -1) & it.offered & it.two_channel & (it.sub == k))
        if not len(js):
            return []
        ins = np.asarray(self._chain(c).state_vector(t), bool)
        wmin = cfg.ws_min if (cfg is not None and isinstance(cfg.ws_min, dict)) else {}
        cat_min = float(wmin.get('first', wmin.get('min', 0.0)) or 0.0)
        out = []
        for j in js:
            base = dict(tid=str(it.tid[j]), W=float(W[j]), case_pack=int(it.case_pack[j]), in_stock=bool(ins[j]))
            out.append(dict(base, source='cat', minimum=cat_min))
            b = int(cfg.brand_of_item[j]) if cfg is not None else -1
            if b >= 0:
                out.append(dict(base, source='brand:%d' % b, minimum=float(cfg.brand_min[b])))
        return out

    def index_series(self, name, d0, d1):
        if name not in MODULE_INVENTED['public_indices'][0]:
            raise KeyError('not a public index series: %r' % (name,))
        self._check_day(int(d1))
        P = self.sim.paths
        arr = np.asarray(P.s[name])
        idx = np.clip(np.arange(int(d0), int(d1)) - P.d0, 0, len(arr) - 1)
        return arr[idx].astype(float)

    def freight_rates(self, t):
        t = int(t)
        self._check_day(t + 1)
        at = self.sim.paths.at(t)
        key, div = self.sim.paths.postage_table(t)
        return dict(fax=float(at['fax']), lcl=float(at['lcl']), fbx=float(at['fbx']), L_door=float(at['L_door']),
                    postage_list=key, dim_divisor=float(div))


class Sim:
    def __init__(self, world, policy, run_seed=0, options=None):
        from . import run as R
        from . import econ as ECON
        options = dict(options or {})
        self.econ = ECON.world_levers(options.pop('econ', None))     # round-5 what-if (sim05.econ); None = spec
        self._econ_done = set()
        o = dict(R.DEFAULT_OPTIONS)
        if options:
            unknown = sorted(set(options) - set(o))
            if unknown:
                raise ValueError('unknown options: %s' % unknown)
            o.update(options)
        o['burn_cash'] = tuple(tuple(x) for x in (o['burn_cash'] or ()))
        o['liq_days'] = tuple(int(x) for x in (o['liq_days'] or ()))
        self.opt = o
        self.world = world
        self.policy = policy
        self.policy_name = getattr(policy, 'name', type(policy).__name__)
        self.run_seed = int(run_seed)
        self.world_seed = int(world.seed)
        self.K0 = float(o['K0'] if o['K0'] is not None else world.targets.get('K0', SPEC['K0']))
        if o['horizon'] is not None:
            self.T = None
            self.E = int(o['horizon']) - 1
        else:
            self.T = int(o['fixed_T']) if o['fixed_T'] is not None else self._draw_T()
            self.E = self.T + int(SPEC['tail_days'])
        self.n_days = self.E + 1
        self.prof = {k: 0.0 for k in STEPS}
        self.hooks = {}
        self.hook_out = {}
        for d, name, fn in (o['hooks'] or ()):
            self.add_hook(d, name, fn)
        if o['probe'] is not None:
            info = dict(o['probe'])
            info.setdefault('T', self.T)
            if hasattr(policy, 'set_probe'):
                policy.set_probe(info)
            elif hasattr(policy, 'probe'):
                policy.probe = info
        self._init_state()

    # ---------------------------------------------------------------------------------------------- set-up
    def _init_state(self):
        """copy world.warm per category (MarketState), paths over [-91, T+183), cost paths (world.cost_base or computed
        once), firm objects (Ledger, FirmFinance, AfterSales, Procurement, Wholesale, ThreePL), our shop's static state,
        the static public object of the Observation, append-only histories, records."""
        W, o = self.world, self.opt
        t_init = time.perf_counter()
        # ---- exogenous paths and shocks
        sh = [dict(x) for x in (o['shocks'] or ())]
        if o['catalogue']:
            sh += [dict(x) for x in (W.shocks or [])]
        if o['tariff_step'] is not None:
            d, add = o['tariff_step']
            sh.append(dict(series='tariff_extra', day=int(d), add=float(add)))
        if o['freight_mult'] is not None:
            d, mult = o['freight_mult']
            for s in ('fax', 'lcl', 'fbx'):
                sh.append(dict(series=s, day=int(d), mult=float(mult)))
        self.shocks = sh
        self.d0 = PATH_D0
        self.d1 = self.n_days + 2
        self.paths = pathsmod.build_paths(W, self.d0, self.d1, shocks=sh, z_neutral=bool(o['z_neutral']))
        # ---- cost paths (critique 27: once per run, never inside the loop)
        self.cost = {}
        if sh:
            cp = logistics.cost_paths(W, self.paths, -int(SPEC['warmup_days']), self.d1)
            for c in CATS:
                e = dict(month_start=np.asarray(cp[c]['month_start']), cD=np.asarray(cp[c]['cD'], float))
                e['W_daily'] = np.asarray(wholesale.wholesale_price_path(W, c, e, self.d0, self.d1), float)
                e['W_d0'] = self.d0
                self.cost[c] = e
        else:
            for c in CATS:
                cb = W.cost_base[c]
                self.cost[c] = dict(month_start=np.asarray(cb['month_start']), cD=np.asarray(cb['cD'], float),
                                    W=np.asarray(cb['W'], float))
        # ---- markets and rival rules
        self.mk = {}
        self.rm = {}
        self.our_idx = {}
        self.rival_idx = {}
        self.rival_col = {}
        self.term_ix = {}
        for c in CATS:
            m = copy.deepcopy(W.warm[c])
            m.day = -1
            self.mk[c] = m
            cw = W.cats[c]
            self.rm[c] = rivals.RivalMarket(W, cw, self.paths, cost_paths=dict(month_start=self.cost[c]['month_start'],
                                                                                cD=self.cost[c]['cD']))
            self.our_idx[c] = np.flatnonzero(cw.items.owner == -1)
            ridx = np.flatnonzero(cw.items.owner > 0)
            wh = W.warm_history.get(c) if W.warm_history else None
            if wh is not None and len(wh.rival_idx) == len(ridx) and np.array_equal(np.asarray(wh.rival_idx), ridx):
                ridx = np.asarray(wh.rival_idx)
            self.rival_idx[c] = ridx
            self.rival_col[c] = {int(j): r for r, j in enumerate(ridx)}
            self.term_ix[c] = {tuple(term): i for i, term in enumerate(m.ads.terms)}
            # R19 (finalize_eplus F4): per-customer accumulators of the expected occasion rate and the realised
            # acceptance over each customer's first 364 days (demand.our_occasions / serve_ours; bookkeeping only)
            m.extra['r19_acc'] = dict(rate_int=np.zeros(0), days=np.zeros(0), acc_sum=np.zeros(0), acc_n=np.zeros(0))
            if self.econ is not None and self.econ.get('vt_credit'):    # F5 (R15): 7-day ring of our G increments
                m.extra['vt7'] = dict(ring=np.zeros(7), s7=0.0)
            if self.econ is not None:                       # round-5 what-if levers of OUR shop (sim05.econ)
                m.extra['econ_us'] = dict(self.econ)
                if self.econ.get('aw_floor_us') is not None:   # round-6 E+: rival-median awareness of the warm-end state
                    act = np.flatnonzero(np.asarray(m.shops.active, bool))
                    act = act[act > 0]
                    G = np.asarray(m.shops.G, float)[act]
                    par = cw.params
                    aw = float(par.a_max) * (1.0 - np.exp(-float(par.psi) * np.maximum(G, 0.0)))
                    m.extra['econ_us']['aw_ref'] = float(np.median(aw)) if len(aw) else 0.0
                    x = min(0.99, float(self.econ['aw_floor_us']) * m.extra['econ_us']['aw_ref'] / float(par.a_max)) \
                        if float(par.a_max) > 0 else 0.0               # V2 'add': the equivalent constant stock G0
                    m.extra['econ_us']['G0_us'] = -math.log(1.0 - x) / float(par.psi) if float(par.psi) > 0 else 0.0
                if self.econ['zd0_when'] == 'day0':
                    self._econ_head_start(c)
        self.tid_cj = W.tid_index()
        self.brand_cats = {}
        for c in CATS:
            for s, pid in enumerate(W.cats[c].shops.public_id):
                if s > 0 and pid:
                    self.brand_cats.setdefault(pid, []).append(c)
        self.brand_cats['us'] = list(CATS)
        # ---- firm side (one Ledger shared by every module)
        self.ledger = ledgermod.Ledger.open(self.K0, keep_journal=bool(o.get('keep_journal', False)))
        self.fin = _make(finance.FirmFinance, self.ledger, W, self.run_seed, self.K0, paths=self.paths)
        self.processor = _attr(self.fin, 'processor', 'proc', 'payments')
        self.credit = _attr(self.fin, 'credit')
        self.subs = _attr(self.fin, 'subs', 'subscriptions')
        self.payables = _attr(self.fin, 'payables', 'pay')
        self.ful = _make(fulfilment.ThreePL, W, self.run_seed, self.ledger, self.fin, self.paths,
                         payables=self.payables)
        self.inventory = _attr(self.ful, 'inventory', 'inv')
        self.proc = _make(procurement.Procurement, W, self.run_seed, self.ledger, self.fin, self.ful, self.paths)
        wpath = {c: self.cost[c]['W_daily'] for c in CATS} if sh else None
        self.ws = _make(wholesale.Wholesale, W, self.run_seed, self.ledger, self.fin, self.ful, self.paths,
                        payables=self.payables, W_path=wpath)
        m0 = self.mk[CATS[0]].shops
        self.promise = int(m0.promise_days[0])
        self.fast_promise = bool(m0.fast_promise[0])
        self.leniency = float(m0.leniency[0])
        self.aft = _make(aftersales.AfterSales, W, self.run_seed, self.ledger,
                         self.processor if self.processor is not None else self.fin, self.ful, self.fin,
                         postage_fn=self._postage_fn, leniency=self.leniency)
        self.attrib = {c: ads.Attribution() for c in CATS}
        self._delivered_fields = _fields(aftersales.Delivered)
        self._cm = {}
        # ---- our shop
        self.our_bids = {}
        self.our_budgets = {}
        self.bid_changed = {}
        self.ad_account = False
        self.threepl_chosen = None
        self.threepl_live_day = None
        self.price_book = {}
        self.first_listing_day = None
        self.first_ad_day = None
        self.first_order_day = None
        self.orders_total = 0.0
        self.clicks_total = 0.0
        self.first_click_day = -1
        self.delivered_n = {}
        self.open_orders = {}            # order id -> order record, charged and handed to the 3PL, not shipped yet
        self.today_orders = []
        self.ship_failed = 0
        self.in_transit = {}             # delivery day -> [order records] (delivery-performance rings)
        self.waiters = {c: [] for c in CATS}
        self.order_log = {c: [] for c in CATS}       # (customer index, day, kind) of every booked order
        self.neg_counts = {}
        self.dring = {c: np.zeros((int(MODULE_INVENTED['delivery_ring_days'][0]), 3)) for c in CATS}
        self.encounters = {c: dict(own=0.0, rival=0.0, none=0.0, wait=0.0) for c in CATS}
        self.aft_counts = {}
        self.reserve_events = []
        self.lots_seen = set()
        self.lots_log = []
        self.burned = 0.0
        self.liq_at = {}
        self.last_settle = {}
        self.last_liquidity = self.K0
        self.tail = False
        self.tail_prices = None
        self.tail_policy = None
        self.events_today = []
        self._dayads = {}
        self.promise_floor = int(INVENTED['handling_days']) + min(int(logistics.fastest_transit(g))
                                                                 for g in range(S.NREG))
        self._fast_floor = None
        self._hol = {}
        # ---- calendar tables
        self.month_no_d0 = -91
        self.month_no = np.array([C.month_index(t) for t in range(-91, self.n_days + 1)], np.int64)
        # ---- records, static public part, view
        self._init_records()
        self.public = self._build_public()
        self.view = SimView(self)
        # ---- run state
        self.next_day = 0
        self.days_run = 0
        self._t11_day = None
        self.pending = None
        self.bankrupt_day = None
        self.result = None
        self.runtime = 0.0
        self.init_s = time.perf_counter() - t_init
        self.day = -1

    def _init_records(self):
        nd = self.n_days
        z = lambda *sh: np.zeros(sh)                                            # noqa: E731
        self.rec = dict(bank=np.full(nd, np.nan), liquidity=np.full(nd, np.nan), gap=np.zeros(nd), revenue=z(nd),
                        orders=z(nd), units=z(nd), repeat_orders=z(nd), new_customers=z(nd), ad_spend=z(nd),
                        ad_clicks=z(nd), refunds=z(nd), payout=z(nd), cash_out=z(nd), liq=np.full(nd, np.nan),
                        rival_revenue=z(nd), days=np.arange(nd))
        self.crec = {}
        self.page = {}
        self.rival_ev = {}
        for c in CATS:
            m = self.mk[c]
            nterm, Sn = len(m.ads.terms), m.shops.S
            nr = len(self.rival_idx[c])
            self.crec[c] = dict(revenue=z(nd), orders=z(nd), units=z(nd), new_customers=z(nd), repeat_orders=z(nd),
                                ad_spend=z(nd), rival_revenue=z(nd), considered=z(nd), contrib=z(nd), cm_rev=z(nd),
                                cm_num=z(nd),
                                rev_shop=np.zeros((nd, Sn)), arrivals=z(nd), rbuyers=z(nd), vis_org=z(nd),
                                vis_all=z(nd),
                                searches=np.zeros((nd, nterm), np.float32), visits=np.zeros((nd, Sn), np.float32))
            f = lambda: np.full((nd, nr), np.nan, np.float32)                   # noqa: E731
            self.page[c] = dict(p=f(), shipfee=f(), strike=f(), in_stock=np.zeros((nd, nr), bool), rating1=f(),
                                n_reviews=np.zeros((nd, nr), np.int32))
            self.rival_ev[c] = dict(item_weeks=0, item_weeks_changed=0, sizes=[], promo_starts=0, entries=0, exits=0,
                                    week_changed=np.zeros(nr, bool), events=[])
        self.item_rec = {}
        self.term_rec = {}
        for c in CATS:
            for term in self.mk[c].ads.terms:
                term = tuple(term)
                if term not in self.term_rec:
                    self.term_rec[term] = {k: z(nd) for k in ('bid', 'budget', 'spend', 'clicks', 'impressions',
                                                               'reported_orders', 'reported_revenue', 'throttle')}
        self.terms_used = {}
        self.hash_state = b''                # rolling digest: h_t = sha256(h_{t-1} + day row) (deep-copyable)
        self.hash_at = {}
        self.pl_prev = {c: {k: 0.0 for k in CONTRIB_LINES} for c in CATS}
        self.cash_out_mark = 0.0
        self.sales_returns_prev = 0.0

    def _build_public(self):
        W = self.world
        sub = SPEC['subs']
        plans = dict(basic=dict(monthly=sub['shopify_basic'], rate=SPEC['plan_rates']['basic'], fixed=SPEC['pay_fix']),
                     basic_annual=dict(monthly=sub['shopify_basic_annual'], billed='12 months upfront',
                                       rate=SPEC['plan_rates']['basic'], fixed=SPEC['pay_fix']),
                     grow=dict(monthly=sub['shopify_grow'], rate=SPEC['plan_rates']['grow'], fixed=SPEC['pay_fix']),
                     advanced=dict(monthly=sub['shopify_advanced'], rate=SPEC['plan_rates']['advanced'],
                                   fixed=SPEC['pay_fix']))
        drop = ('p',)                                    # approval probabilities are not part of the public menu
        menu = dict(card=dict(limit=SPEC['card_limit'], apr=SPEC['card_apr'], open_day=0),
                    bank_line=dict(open_day=SPEC['line_open_day'], share_of_12m_revenue=SPEC['line_share'],
                                   spread_over_prime=SPEC['line_spread'], apr=SPEC['prime_yr'] + SPEC['line_spread']))
        for k in ('sba_micro', 'sba_7a', 'mca', 'online'):
            menu[k] = {a: b for a, b in SPEC[k].items() if a not in drop}
        menu['sba_7a']['open_day_this_world'] = W.params.get('sba7a_open_day')
        stats = {}
        for c in CATS:
            ret = float(SPEC['return_rate'][c])
            stats[c] = dict(ret=ret, u_nr=float(SPEC['u_nr']), keep_basic=1.0 - ret - SPEC['pay_pct'],
                            census_month_index=list(INVENTED['month_index'][c]))
        terms = {}
        for c in CATS:
            m = self.mk[c]
            pubs = set(['us'])
            for s in range(1, m.shops.S):
                if bool(m.shops.active[s]):
                    pubs.add(W.cats[c].shops.public_id[s])
            terms[c] = [tuple(x) for x in m.ads.terms if x[0] == 'head' or x[1] in pubs]
        return dict(constants=dict(I.PUBLIC), threepl_quotes=[dict(q) for q in W.threepl_quotes],
                    shopify_plans=plans, credit_menu=menu, subscription_prices=dict(sub), category_stats=stats,
                    usps=dict(tables=sorted(C.RATE_TABLES.keys()), zone_by_region=tuple(INVENTED['zone_by_region'])),
                    terms=terms)

    def _draw_T(self):
        from . import run as R
        return R.draw_T(self.world, self.run_seed)

    def _postage_fn(self, c, j, region, t):
        """aftersales postage_fn: outbound postage of item j to region at day t's USPS list (D42 return label)."""
        it = self.world.cats[c].items
        key, div = self.paths.postage_table(t)
        v = logistics.outbound_postage(np.atleast_1d(it.weight_lb[int(j)]), np.atleast_1d(it.vol_in3[int(j)]),
                                       np.atleast_1d(int(region)), key, div)
        return float(np.asarray(v, float).ravel()[0])

    # ---------------------------------------------------------------------------------------------- small helpers
    def cD_at(self, c, t):
        """c_D,j(t) [n] (D16: first-of-month value, constant within the month)."""
        e = self.cost[c]
        r = int(np.searchsorted(e['month_start'], t, side='right')) - 1
        return e['cD'][min(max(r, 0), len(e['cD']) - 1)]

    def W_at(self, c, t):
        """W_j(t) [n] (nan for A-only templates)."""
        e = self.cost[c]
        if 'W_daily' in e:
            Wd = e['W_daily']
            return Wd[min(max(int(t) - e['W_d0'], 0), len(Wd) - 1)]
        r = int(np.searchsorted(e['month_start'], t, side='right')) - 1
        return e['W'][min(max(r, 0), len(e['W']) - 1)]

    def _suspended(self, creditor, t):
        if self.payables is not None and hasattr(self.payables, 'suspended'):
            return bool(self.payables.suspended(creditor, t))
        return bool(_get(self.last_settle.get('suspended', {}), creditor, False))

    def _store_open(self, t):
        shop_on = bool(self.subs.shopify_on) if self.subs is not None else True
        closed = bool(self.processor.closed) if self.processor is not None else False
        return shop_on and not closed and bool(self.ful.live) and not self._suspended('threepl', t) \
            and not self._suspended('shopify', t)

    def _on_hand(self, c):
        if self.inventory is None:
            return np.zeros(self.world.cats[c].items.n, np.int64)
        return np.asarray(self.inventory.on_hand(c), np.int64)

    def _our_item(self, tid):
        cj = self.tid_cj.get(str(tid))
        if cj is None:
            return None
        c, j = cj
        it = self.world.cats[c].items
        if int(it.owner[j]) != -1 or not bool(it.offered[j]):
            return None
        return cj

    def _term_books(self, term):
        """[(c, term index)] of the ad books that contain the term."""
        term = tuple(term)
        if term[0] == 'head':
            c = C.SUB_INDEX[term[1]][0]
            return [(c, self.term_ix[c][term])]
        return [(c, self.term_ix[c][term]) for c in self.brand_cats.get(term[1], []) if term in self.term_ix[c]]

    def _valid_term(self, term):
        try:
            term = tuple(term)
        except TypeError:
            return False
        if len(term) != 2:
            return False
        if term[0] == 'head':
            return term[1] in C.SUB_INDEX
        return term[0] == 'brand' and term[1] in self.brand_cats

    def _extend(self, ret):
        ev = _events_of(ret)
        for e in ev:
            k = str(e.get('kind', ''))
            if k.startswith('counter'):
                self.neg_counts[k] = self.neg_counts.get(k, 0) + 1
        self.events_today.extend(ev)

    def _reject(self, t, field, reason, **kw):
        self.events_today.append(dict(kind='rejected', day=int(t), field=field, reason=reason, **kw))

    def _cap(self, c, k):
        """s13 public cap: 5 x the median total of rival items listed in k (D84)."""
        it, dy = self.world.cats[c].items, self.mk[c].items
        sel = (it.owner > 0) & dy.listed & (it.sub == k)
        if not sel.any():
            return float('inf')
        return SPEC['price_cap_mult'] * float(np.median(dy.P[sel]))

    def _pipelines(self, t):
        A = list(self.proc.pipeline(t) or [])
        B = list(self.ws.pipeline(t) or [])
        return A, B

    def _po_views(self, t):
        return list(_get(self.proc.view(t), 'pos', []) or [])

    def _po_cj(self, po):
        tid = _get(po, 'tid')
        if tid is not None and str(tid) in self.tid_cj:
            return self.tid_cj[str(tid)]
        c, j = _get(po, 'c'), _get(po, 'j')
        return (c, int(j)) if c is not None and j is not None else None

    def _transit_A(self, t):
        """{(c, j): units} of A POs confirmed and not cancelled, not received yet (procurement view stages; else the
        prepaid pipeline)."""
        out = {}
        if hasattr(self.proc, 'open_units'):                  # WP3: confirmed, not cancelled, not received (D93)
            for c in CATS:
                u = np.asarray(self.proc.open_units(c), np.int64)
                for j in np.flatnonzero(u > 0):
                    out[(c, int(j))] = int(u[j])
            return out
        pos = self._po_views(t)
        if pos:
            for po in pos:
                if str(_get(po, 'stage', '')) in CONFIRMED_STAGES:
                    cj = self._po_cj(po)
                    if cj is not None:
                        out[cj] = out.get(cj, 0) + int(_get(po, 'qty', 0) or 0)
            return out
        for e in list(self.proc.pipeline(t) or []):
            if len(e) >= 6:
                k = (e[4], int(e[5]))
                out[k] = out.get(k, 0) + int(e[2])
        return out

    def _transit_B(self, t):
        """{c: units [n]} of placed, undelivered wholesale orders (Wholesale.in_transit; else view orders / pipeline)."""
        out = {}
        if hasattr(self.ws, 'in_transit'):
            for c in CATS:
                out[c] = np.asarray(self.ws.in_transit(c), np.int64)
            return out
        for c in CATS:
            out[c] = np.zeros(self.world.cats[c].items.n, np.int64)
        orders = list(_get(self.ws.view(t), 'orders', []) or [])
        if orders:
            for od in orders:
                if str(_get(od, 'status', '')) in B_OPEN_STATUS_EXCL:
                    continue
                lines = _get(od, 'lines', {}) or {}
                for tid in sorted(lines):
                    cj = self.tid_cj.get(str(tid))
                    if cj is not None:
                        out[cj[0]][cj[1]] += int(lines[tid])
            return out
        for e in list(self.ws.pipeline(t) or []):
            if len(e) >= 6:
                out[e[4]][int(e[5])] += int(e[2])
        return out

    def _stock_or_transit(self, c, j, t, cache):
        """D93 listing gate: stock on hand (incl. lots held for the 3PL go-live), an A PO confirmed and not cancelled,
        or a placed B order."""
        if 'onhand' not in cache:
            su = getattr(self.ful, 'stock_units', None)
            cache['onhand'] = {cc: (np.asarray(su(cc), np.int64) if su is not None else self._on_hand(cc)) for cc in CATS}
        if cache['onhand'][c][j] > 0:
            return True
        if 'A' not in cache:
            cache['A'] = self._transit_A(t)
            cache['B'] = self._transit_B(t)
        return cache['A'].get((c, j), 0) > 0 or cache['B'][c][j] > 0

    # ---------------------------------------------------------------------------------------------- the day
    def step(self, t):
        """one day: T0 _apply, T1 paths, T2 procurement / logistics / wholesale / 3PL / credit, T3 rivals, T4 (prepare_state
        -> prepare_ads -> shared brand throttle -> consideration_tables), T5-T6 (arrivals, occasions, waitlist, serve_ours,
        rival_expected, expected charges), T7 ship, T8 after-sales and processor, T9 accruals (impressions_head, ads.accrue,
        rivals.post_sales, storage, interest), T10 settlement, hooks, T11 observe + policy.act (or the frozen baseline from
        T)."""
        if self._t11_day is not None and self._t11_day == t - 1:
            self._t11(t - 1)
            self._t11_day = None
        self._day(t)
        self.next_day = t + 1
        self.days_run = t + 1
        if self.bankrupt_day is None and t < self.E:
            self._t11(t)

    def _day(self, t):
        W, o, pf = self.world, self.opt, self.prof
        tic = time.perf_counter
        self.day = t
        for c in CATS:
            self.mk[c].day = t
        self.events_today = []
        # ------------------------------------------------------------------ T0
        t0 = tic()
        act, self.pending = self.pending, None
        self._apply(t, act, tail=False if (self.T is not None and t == self.T) else None)
        if self.T is not None and t == self.T and not self.tail:
            self._start_tail(t)
        if self.tail:
            self._enforce_tail(t)
        t1 = tic()
        pf['T0'] += t1 - t0
        # ------------------------------------------------------------------ T1
        self.today = self.paths.at(t)
        cost_t = {}
        for c in CATS:
            cost_t[c] = self.cD_at(c, t)
            self.mk[c].rival_cost = cost_t[c]
        t2 = tic()
        pf['T1'] += t2 - t1
        # ------------------------------------------------------------------ T2
        self._extend(self.proc.step(t))
        self._extend(self.proc.step_logistics(t))
        self._extend(self.ws.step(t))
        self._extend(self.ful.step(t))
        if self.credit is not None:
            self._extend(self.credit.step(t, self._trail('revenue', t - 1, 365), self._net_sales_30(t - 1)))
        if self.threepl_live_day is None and bool(self.ful.live):
            self.threepl_live_day = t
        t3 = tic()
        pf['T2'] += t3 - t2
        # ------------------------------------------------------------------ T3 rivals
        frozen = tuple(range(1, self.mk[CATS[0]].shops.S)) if o['no_rival_reaction'] else ()
        prev_p = {}
        for c in CATS:
            m = self.mk[c]
            ridx = self.rival_idx[c]
            prev_p[c] = (m.items.p[ridx].copy(), m.items.promo_until[ridx].copy(), m.shops.active.copy())
            fz = tuple(range(1, m.shops.S)) if o['no_rival_reaction'] else frozen
            self.rm[c].reprice(m, t, cost_t[c], frozen_shops=fz)
            if hasattr(self.rm[c], 'entry_inputs'):            # the same function rivals.step_day uses (D101)
                shares, margin = self.rm[c].entry_inputs(m, t, our_margin=self.crec[c]['contrib'][t - 1] if t > 0
                                                         else 0.0)
            else:
                shares, margin = self._entry_inputs(c, t)
            evs = self.rm[c].entry_exit(m, t, shares, margin)
            self._rival_events(c, t, prev_p[c], evs)
        t4 = tic()
        pf['T3'] += t4 - t3
        # ------------------------------------------------------------------ T4a: our fields, prepare_state
        open_ = self._store_open(t)
        ads_ok = (not o['ads_off']) and (not self._suspended('ads', t)) and open_
        scale = self._ad_scale() if ads_ok else 0.0
        stock = {}
        st = {}
        for c in CATS:
            stock[c] = self._prepare_ours(c, t, open_, scale)
            st[c] = demand.prepare_state(W, W.cats[c], self.mk[c], self.paths, t, self.run_seed)
            self._cm[c] = np.asarray(self.rm[c].contribution_margin(self.mk[c], t), float)
        t5 = tic()
        pf['T4a'] += t5 - t4
        # ------------------------------------------------------------------ T4b: ads, shared brand throttle (D76)
        dayads = {}
        q = float(ads.our_quality(self.mk, t))                    # shop-wide (D13): the three books together
        for c in CATS:
            m = self.mk[c]
            m.shops.ad_quality[0] = q
            dayads[c] = _call(ads.prepare_ads, W, W.cats[c], m, self.paths, t, st[c], q, ads_off=bool(o['ads_off']),
                              rival_cm=self._cm.get(c), run_seed=self.run_seed)
        b_us = self.our_budgets.get(TERM_US, 0.0) * scale if self.our_bids.get(TERM_US, 0.0) > 0 else 0.0
        if b_us > 0 and any(self.mk[c].ads.budget[self.term_ix[c][TERM_US], 0] > 0 for c in CATS
                            if TERM_US in self.term_ix[c]):
            ads.shared_term_throttle(dayads, TERM_US, 0, b_us)
        self._dayads = dayads
        t6 = tic()
        pf['T4b'] += t6 - t5
        # ------------------------------------------------------------------ T4c: consideration tables
        tables = {c: demand.consideration_tables(W, W.cats[c], self.mk[c], st[c], dayads[c]) for c in CATS}
        t7 = tic()
        pf['T4c'] += t7 - t6
        # ------------------------------------------------------------------ T5-T6
        day = dict(N={}, ours={}, rday={}, rev_us={c: 0.0 for c in CATS}, units_us={})
        for c in CATS:
            self._serve(c, t, st[c], tables[c], dayads[c], stock[c], day)
        t8 = tic()
        pf['T5_T6'] += t8 - t7
        # ------------------------------------------------------------------ T7 ship
        self._ship(t)
        t9 = tic()
        pf['T7'] += t9 - t8
        # ------------------------------------------------------------------ T8 after-sales, processor
        self._deliver(t)
        ares = self.aft.step(t, self.mk)
        self._count_aftersales(ares)
        pres = None
        if self.processor is not None:
            take = getattr(self.credit, 'mca_take', None) if self.credit is not None else None
            pres = self.processor.step(t, self.promise, mca_take=take)
        payout = float(_get(pres, 'payout', 0.0) or 0.0)
        rc = float(_get(pres, 'reserve_change', 0.0) or 0.0)
        if rc != 0.0:
            self.reserve_events.append((t, rc))
        self.rec['payout'][t] = payout
        t10 = tic()
        pf['T8'] += t10 - t9
        # ------------------------------------------------------------------ T9 accruals
        lam_G = float(W.targets.get('lambda_G', 0.9))
        for c in CATS:
            m = self.mk[c]
            rday, N, ours = day['rday'][c], day['N'][c], day['ours'][c]
            ads.impressions_head(dayads[c], self._head_searches(st[c], N, ours, rday))
            rev = np.asarray(rday.revenue_shop, float).copy()
            rev[0] += day['rev_us'][c]
            ads.accrue(W.cats[c], m, t, rev, dayads[c], N['mean_N'], lam_G)
            if self.econ is not None and self.econ.get('eplus_theta'):     # round-6 E+ V3: newcomer stock X
                self._eplus_accrue(c, t, day['rev_us'][c], day['units_us'].get(c))
            self.rm[c].post_sales(m, t, rday)
            ou = self.our_idx[c]
            u = day['units_us'].get(c)
            m.items.units_ring[t % 28, ou] = 0.0 if u is None else u[ou]
            m.items.units_yday[ou] = 0.0 if u is None else u[ou]
            m.shops.revenue_ring[t % 180, 0] = day['rev_us'][c]
        self.ful.accrue_storage(t)
        self.fin.accrue(t)
        t11 = tic()
        pf['T9'] += t11 - t10
        # ------------------------------------------------------------------ T10 settlement
        for d, amt in o['burn_cash']:
            if int(d) == t:
                self.burn(float(amt), t)
        bank_prev = float(self.rec['bank'][t - 1]) if t > 0 else self.K0
        sres = self.fin.settle(t, dict(revenue_12m=self._trail('revenue', t, 365), net_sales_30d=self._net_sales_30(t),
                                       cash_out_60d=self._trail('cash_out', t - 1, 60)))
        self.last_settle = sres if isinstance(sres, dict) else {}
        liq = _get(sres, 'liquidity')
        liq = float(self.fin.liquidity(t)) if liq is None else float(liq)
        self.last_liquidity = liq
        bank = float(self.ledger.bal.get('bank', 0.0))
        self.rec['bank'][t] = bank
        self.rec['liquidity'][t] = liq
        if hasattr(self.ledger, 'cash_out_total'):         # gross outflow of the day (T0..T10) excl. principal (F5)
            co = float(self.ledger.cash_out_total)
            self.rec['cash_out'][t] = co - self.cash_out_mark
            self.cash_out_mark = co
        else:
            self.rec['cash_out'][t] = max(0.0, bank_prev + payout - bank)
        sr = float(self.ledger.bal.get('sales_returns', 0.0))
        self.rec['refunds'][t] = abs(sr) - abs(self.sales_returns_prev)
        self.sales_returns_prev = sr
        if o['check_ledger']:
            self.rec['gap'][t] = float(self.ledger.check())
        if bool(_get(sres, 'bankrupt', False)) or self.fin.bankrupt_day is not None:
            self.bankrupt_day = int(self.fin.bankrupt_day if self.fin.bankrupt_day is not None else t)
        t12 = tic()
        pf['T10'] += t12 - t11
        # ------------------------------------------------------------------ records, then hooks (D96)
        self._end_of_day(t, day)
        t13 = tic()
        pf['records'] += t13 - t12
        for name, fn in self.hooks.get(t, []):
            self.view.day = int(t)
            self.hook_out.setdefault(name, {})[t] = fn(self, t)
        pf['hooks'] += tic() - t13

    # ---------------------------------------------------------------------------------------------- T0 parts
    def _apply(self, t, action, tail=None):
        """T0: validate (s13 ranges: price cap 5 x median rival total in k -- above it the item is HIDDEN, not rejected
        (D84); bid <= 25; promise >= handling + fastest transit; listing needs stock on hand or in transit (A: PO confirmed
        and not cancelled; B: wholesale order placed) (D93); 3PL chosen; children's test for toys / A9; no copies) and
        dispatch an Action."""
        if action is None:
            return
        tail = self.tail if tail is None else bool(tail)
        a = action
        if tail:
            a = replace(a, list_items=[], delist_items=[], prices={}, shipfees={}, display_order={}, threepl=None,
                        shopify_plan=None, subscriptions={}, bond=None, credit_applications=[], credit_amounts={},
                        accept_mca=False, balance_payments='auto', pay_balances=[])
            self._tail_zero_unnamed(t, a)
        # ---- 3PL (s5 / s10): one provider, chosen once (v1)
        if a.threepl is not None:
            ch = a.threepl
            prov = _get(ch, 'provider')
            start = _get(ch, 'start_day')
            start = t if start is None else int(start)
            if self.threepl_chosen is not None:
                self._reject(t, 'threepl', 'a 3PL is already chosen (v1: no change of provider)')
            elif not isinstance(prov, (int, np.integer)) or not 0 <= int(prov) < len(self.world.threepl_quotes):
                self._reject(t, 'threepl', 'unknown provider', provider=prov)
            elif start < t:
                self._reject(t, 'threepl', 'start day in the past', start_day=start)
            else:
                self._extend(self.ful.choose(int(prov), start, t))
                chosen = getattr(self.ful, 'provider', int(prov))
                self.threepl_chosen = None if chosen is None else int(chosen)
        # ---- finance part (plan, subscriptions, credit, MCA, prepay, bond)
        if a.shopify_plan is not None and a.shopify_plan not in ('basic', 'basic_annual', 'grow', 'advanced', 'off'):
            self._reject(t, 'shopify_plan', 'unknown plan', plan=a.shopify_plan)
            a = replace(a, shopify_plan=None)
        self._extend(self.fin.apply_actions(a, t))
        if a.ad_account is not None:
            self.ad_account = bool(a.ad_account)
        # ---- supply (a 3PL must be chosen first, s10 "下大货单和批发单之前要先选好 3PL")
        a_sup = a
        if self.threepl_chosen is None and (a.purchase_orders or a.wholesale_orders):
            for po in a.purchase_orders:
                self._reject(t, 'purchase_orders', 'no 3PL chosen', quote_id=_get(po, 'quote_id'))
            for wo in a.wholesale_orders:
                self._reject(t, 'wholesale_orders', 'no 3PL chosen', c=_get(wo, 'c'), source=_get(wo, 'source'))
            a_sup = replace(a, purchase_orders=[], wholesale_orders=[])
        self._extend(self.proc.submit(a_sup, t))
        self._extend(self.ws.submit(a_sup, t))
        # ---- after-sales rules and cancellations
        if a.return_rule is not None and a.return_rule not in ('approve_all', 'refuse_all', 'manual'):
            self._reject(t, 'return_rule', 'unknown rule', rule=a.return_rule)
            a = replace(a, return_rule=None)
        if a.ticket_rule is not None and a.ticket_rule not in ('answer', 'ignore'):
            self._reject(t, 'ticket_rule', 'unknown rule', rule=a.ticket_rule)
            a = replace(a, ticket_rule=None)
        if a.return_rule is not None or a.ticket_rule is not None or a.return_decisions:
            self.aft.set_rules(return_rule=a.return_rule, ticket_rule=a.ticket_rule,
                               decisions=dict(a.return_decisions) if a.return_decisions else None)
        if a.cancel_orders:
            want = sorted(set(int(x) for x in a.cancel_orders))
            known = [oid for oid in want if oid in self.open_orders]
            for oid in want:
                if oid not in self.open_orders:
                    self._reject(t, 'cancel_orders', 'not an unshipped order of ours', order_id=oid)
            done = known
            if known and hasattr(self.ful, 'cancel_orders'):
                done = [int(x) for x in (self.ful.cancel_orders(known, t) or [])]
            for oid in sorted(set(known) - set(done)):
                self._reject(t, 'cancel_orders', 'already picked for shipping', order_id=oid)
            if done:
                recs = [self.open_orders.pop(oid) for oid in done]
                self._extend(_call(self.aft.cancel, done, t, orders=recs))
        # ---- prices (before listings: a listing may use today's price)
        for tid in sorted(set(a.prices) | set(a.shipfees)):
            cj = self._our_item(tid)
            if cj is None:
                self._reject(t, 'prices', 'not an open template', tid=tid)
                continue
            old = self.price_book.get(cj)
            p = a.prices.get(tid, old[0] if old else None)
            fee = a.shipfees.get(tid, old[1] if old else 0.0)
            if p is None:
                self._reject(t, 'shipfees', 'ship fee without an item price', tid=tid)
                continue
            try:
                p, fee = float(p), float(fee)
            except (TypeError, ValueError):
                self._reject(t, 'prices', 'not a number', tid=tid)
                continue
            if not (math.isfinite(p) and math.isfinite(fee)) or p < 0 or fee < 0 or p + fee < 0.01:
                self._reject(t, 'prices', 's13: shipfee >= 0, p >= 0 and 0.01 <= P', tid=tid, p=p, shipfee=fee)
                continue
            self.price_book[cj] = (p, fee)
            c, j = cj
            dy = self.mk[c].items
            if dy.listed[j]:
                self._set_price(c, j, p, fee)
        # ---- listings
        for tid in list(a.delist_items):
            cj = self._our_item(tid)
            if cj is None or not self.mk[cj[0]].items.listed[cj[1]]:
                self._reject(t, 'delist_items', 'not listed', tid=tid)
                continue
            c, j = cj
            self.mk[c].items.listed[j] = False
            self.mk[c].items.in_stock[j] = False
        cache = {}
        for tid in list(a.list_items):
            cj = self._our_item(tid)
            if cj is None:
                self._reject(t, 'list_items', 'not an open template (unknown, rival item or not offered)', tid=tid)
                continue
            c, j = cj
            if self.mk[c].items.listed[j]:
                continue
            it = self.world.cats[c].items
            if self.threepl_chosen is None:
                self._reject(t, 'list_items', 'no 3PL chosen', tid=tid)
            elif cj not in self.price_book:
                self._reject(t, 'list_items', 'no price', tid=tid)
            elif it.child_test[j] and not bool(self.proc.tested_ok(c, j, t)):
                self._reject(t, 'list_items', "children's product test missing", tid=tid)
            elif not self._stock_or_transit(c, j, t, cache):
                self._reject(t, 'list_items', 'no stock on hand or in transit (D93)', tid=tid)
            else:
                self._list(c, j, t)
        # ---- display order (s13): {sub code: [tids]}; empty list = default
        for code in sorted(a.display_order):
            if code not in C.SUB_INDEX:
                self._reject(t, 'display_order', 'unknown subcategory', sub=code)
                continue
            c, k = C.SUB_INDEX[code]
            tids = list(a.display_order[code] or [])
            bad = [x for x in tids if self._our_item(x) is None or self._our_item(x)[0] != c
                   or int(self.world.cats[c].items.sub[self._our_item(x)[1]]) != k]
            if bad:
                self._reject(t, 'display_order', 'items not ours or not in the subcategory', sub=code, tids=bad)
                continue
            self.mk[c].our_order[k] = tids if tids else None
        # ---- storefront policies
        if a.promise_days is not None:
            pdays = a.promise_days
            if not isinstance(pdays, (int, np.integer)) or not (SPEC['promise'][0] <= pdays <= SPEC['promise'][1]) \
                    or pdays < self.promise_floor:
                self._reject(t, 'promise_days', 's13: 1..30 and >= handling + fastest transit (%d)' % self.promise_floor,
                             value=pdays)
            else:
                self.promise = int(pdays)
        if a.fast_promise is not None:
            self.fast_promise = bool(a.fast_promise)
        if a.leniency is not None:
            try:
                lv = float(a.leniency)
            except (TypeError, ValueError):
                lv = float('nan')
            if not (SPEC['leniency'][0] <= lv <= SPEC['leniency'][1]):
                self._reject(t, 'leniency', 's13: leniency in [0, 1]', value=a.leniency)
            else:
                self.leniency = lv
                if 'leniency' in (_accepts(self.aft.set_rules) or ('leniency',)):
                    self.aft.set_rules(leniency=lv)
        # ---- ads
        for term in sorted(a.bids, key=repr):
            bid = a.bids[term]
            if not self._valid_term(term):
                self._reject(t, 'bids', 'unknown term', term=term)
                continue
            term = tuple(term)
            try:
                bid = float(bid)
            except (TypeError, ValueError):
                bid = float('nan')
            if not (math.isfinite(bid) and 0.0 <= bid <= SPEC['bid_cap']):
                self._reject(t, 'bids', 's2 / s13: 0 <= bid <= 25', term=term, bid=bid)
                continue
            self._set_bid(t, term, bid)
            self.terms_used.setdefault(term, True)
        for term in sorted(a.budgets, key=repr):
            b = a.budgets[term]
            if not self._valid_term(term):
                self._reject(t, 'budgets', 'unknown term', term=term)
                continue
            term = tuple(term)
            try:
                b = float(b)
            except (TypeError, ValueError):
                b = float('nan')
            if not (math.isfinite(b) and b >= 0):
                self._reject(t, 'budgets', 's13: budget >= 0', term=term, budget=b)
                continue
            self.our_budgets[term] = b
            self.terms_used.setdefault(term, True)

    def _set_bid(self, t, term, bid):
        old = self.our_bids.get(term, 0.0)
        if (old <= 0 and bid > 0) or (old > 0 and abs(bid / old - 1.0) > INVENTED['learning_bid_change']):
            self.bid_changed[term] = t                # record only: ads.prepare_ads detects learning periods (D12)
        self.our_bids[term] = bid

    def _tail_zero_unnamed(self, t, a):
        """s10 frozen tail (F1): the frozen policy's bids / budgets are the complete set; every term of ours it does
        not name gets bid 0 and budget 0."""
        named_b, named_g = set(), set()
        for x in a.bids:
            try:
                named_b.add(tuple(x))
            except TypeError:
                pass
        for x in a.budgets:
            try:
                named_g.add(tuple(x))
            except TypeError:
                pass
        for term in sorted(self.our_bids, key=repr):
            if term not in named_b and self.our_bids[term] != 0.0:
                self._set_bid(t, term, 0.0)
        for term in sorted(self.our_budgets, key=repr):
            if term not in named_g:
                self.our_budgets[term] = 0.0

    def _set_price(self, c, j, p, fee):
        dy = self.mk[c].items
        dy.p[j] = p
        dy.shipfee[j] = fee
        dy.P[j] = p + fee
        dy.regular_P[j] = p + fee

    def _list(self, c, j, t):
        m = self.mk[c]
        dy = m.items
        p, fee = self.price_book[(c, j)]
        self._set_price(c, j, p, fee)
        dy.listed[j] = True
        dy.list_day[j] = t
        if self.econ is not None and self.econ['zd0_when'] == 'list':
            self._econ_head_start(c)
        if not math.isfinite(float(dy.pref[j])):
            dy.pref[j] = dy.P[j]
        dy.promo_until[j] = -1
        dy.promo_depth[j] = 0.0
        if (c, j) not in self.item_rec:
            nd = self.n_days
            self.item_rec[(c, j)] = dict(units=np.zeros(nd), orders=np.zeros(nd), revenue=np.zeros(nd),
                                         P=np.full(nd, np.nan))
        if self.first_listing_day is None:
            self.first_listing_day = t
            if self.subs is not None and hasattr(self.subs, 'mark_first_listing'):
                self.subs.mark_first_listing(t)

    def _econ_head_start(self, c):
        """round-5 what-if W2 (sim05.econ): once per category, our demand stock Zd += zd0_mult x Zd_med[c] and our
        awareness stock G += g0_mult x the median active rival's G (both then decay as in s2)."""
        e = self.econ
        if e is None or c in self._econ_done:
            return
        self._econ_done.add(c)
        sd, par = self.mk[c].shops, self.world.cats[c].params
        if e['zd0_mult']:
            zm = float(par.Zd_med) if np.isfinite(par.Zd_med) else 0.0
            sd.Zd[0] += float(e['zd0_mult']) * zm
        if e.get('eplus_theta'):                    # round-6 E+ V3: newcomer relative demand stock X at our first listing
            self.mk[c].extra['eplus'] = dict(X=float(e['eplus_x0']), s=0.0, Rpar=0.0)
        if e['g0_mult']:
            act = np.flatnonzero(np.asarray(sd.active, bool))
            act = act[act > 0]
            if len(act):
                sd.G[0] += float(e['g0_mult']) * float(np.median(np.asarray(sd.G, float)[act]))

    def _eplus_accrue(self, c, t, rev, units):
        """round-6 E+ V3: X <- min(xcap, (1 - delta_Z) X + s / (365 theta)) over our items L in c that are listed and in
        stock (or sold today).  inflow 'units_disc' (discount-neutral): s = sum_L units / sum_L units_ref max(1,
        (P / pbar)^-E), pbar = P_ref cpi(t) / cpi(0) -- a discount raises the parity reference with the volume it
        buys, a price above pbar is not compensated; 'rev': s = revenue / sum_L units_ref pbar."""
        from .constants import DELTA_Z_DAY
        m = self.mk[c]
        ep = m.extra.get('eplus')
        if not ep:
            return
        e = self.econ
        it = self.world.cats[c].items
        ou = self.our_idx[c]
        dy = m.items
        u = np.zeros(len(ou)) if units is None else np.nan_to_num(np.asarray(units, float)[ou])
        sel = np.asarray(dy.listed, bool)[ou] & (np.asarray(dy.in_stock, bool)[ou] | (u > 0))
        L = ou[sel]
        cpi = float(self.paths.s['cpi'][self.paths.ix(t)]) / float(self.paths.s['cpi'][self.paths.ix(0)])
        uref = np.nan_to_num(np.asarray(it.units_ref, float)[L])
        pbar = np.asarray(it.P_ref, float)[L] * cpi
        if e.get('eplus_inflow', 'units_disc') == 'rev':
            den = float(np.sum(uref * pbar))
            num = float(rev)
        else:
            P = np.asarray(dy.P, float)[L]
            x = np.where(np.isfinite(P) & (P > 0), P / pbar, 1.0)
            den = float(np.sum(uref * np.maximum(1.0, x ** (-np.asarray(it.E, float)[L]))))
            num = float(np.sum(u[sel]))
        sv = num / den if den > 0 else 0.0
        X = (1.0 - DELTA_Z_DAY) * float(ep['X']) + sv / (365.0 * float(e['eplus_theta']))
        ep.update(X=min(float(e['eplus_xcap']), X), s=sv, Rpar=den)

    def _ad_scale(self):
        tot = sum(self.our_budgets.get(term, 0.0) for term in self.our_bids if self.our_bids[term] > 0)
        if tot <= 0:
            return 1.0
        liq = self.last_liquidity
        if liq <= 0:
            return 0.0
        return min(1.0, liq / tot)

    # ---------------------------------------------------------------------------------------------- frozen tail
    def _start_tail(self, T):
        self.tail = True
        tp = self.frozen_tail_prices(T)
        self.tail_prices = tp
        for c in CATS:
            self.mk[c].our_order = {}
        # s10 "接管全部控制量" (F1 / H3): none of the agent's ad terms or its fast promise survive into the tail
        for term in sorted(self.our_bids, key=repr):
            self._set_bid(T, term, 0.0)
        for term in sorted(self.our_budgets, key=repr):
            self.our_budgets[term] = 0.0
        self.fast_promise = False
        # s10 "T 时没有上线的 3PL，尾段也不开" (F7)
        if not bool(self.ful.live) and hasattr(self.ful, 'freeze_onboarding'):
            self._extend(self.ful.freeze_onboarding(T))
        fac = self.opt.get('tail_policy')
        tail_tid = {v['tid']: v['P'] for v in tp.values()}
        if fac is None:
            from .policies import baseline
            self.tail_policy = baseline.RuleBaseline(self.world, tail=True, tail_prices=tail_tid)
        else:
            self.tail_policy = fac(self.world, tail_tid)
        self._enforce_tail(T)
        obs = self._observe(T - 1)
        a = self.tail_policy.act(T - 1, obs)
        self._apply(T, a, tail=True)

    def _enforce_tail(self, t):
        for (c, j), v in self.tail_prices.items():
            if self.mk[c].items.listed[j]:
                self._set_price(c, j, v['p'], v['shipfee'])
                self.price_book[(c, j)] = (v['p'], v['shipfee'])

    def frozen_tail_prices(self, T):
        """s10 / D49: per listed item the sales-weighted mean total over T-182..T-1 (pbar[j,T] if no sales), ship fee =
        min(last, P - 0.01)."""
        a, b = max(0, T - int(SPEC['tail_days'])), max(0, T)
        cpi_T = float(self.paths.at(T)['cpi'])
        cpi_0 = float(self.paths.at(0)['cpi'])
        out = {}
        for c in CATS:
            it, dy = self.world.cats[c].items, self.mk[c].items
            for j in self.our_idx[c][dy.listed[self.our_idx[c]]]:
                j = int(j)
                r = self.item_rec.get((c, j))
                P = None
                if r is not None and b > a:
                    U, Pw = r['units'][a:b], r['P'][a:b]
                    ok = np.isfinite(Pw) & (U > 0)
                    if U[ok].sum() > 0:
                        P = float((U[ok] * Pw[ok]).sum() / U[ok].sum())
                if P is None:
                    P = float(it.P_ref[j]) * cpi_T / cpi_0
                P = max(0.01, round(P, 2))
                fee = max(0.0, min(float(dy.shipfee[j]), P - 0.01))
                out[(c, j)] = dict(tid=str(it.tid[j]), P=P, shipfee=round(fee, 2), p=round(P - round(fee, 2), 2))
        return out

    # ---------------------------------------------------------------------------------------------- T3 helpers
    def _entry_inputs(self, c, t):
        """(shares [S], margin): yesterday's revenue share of every shop and the revenue-weighted mean contribution
        margin of the category incl. ours (s8 entry / exit rule)."""
        m = self.mk[c]
        rr = np.asarray(m.shops.revenue_ring[(t - 1) % 180], float)
        tot = float(rr.sum())
        shares = rr / tot if tot > 0 else np.zeros_like(rr)
        mg = np.asarray(self.rm[c].contribution_margin(m, t), float).copy()
        if len(mg) == len(rr):
            mg[0] = self.crec[c]['contrib'][t - 1] if t > 0 else 0.0
            ok = np.isfinite(mg)
            margin = float((shares[ok] * mg[ok]).sum()) if tot > 0 else float(np.nanmean(mg[1:])) if len(mg) > 1 \
                else 0.0
        else:
            margin = float(np.nanmean(mg)) if len(mg) else 0.0
        return shares, margin

    def _rival_events(self, c, t, prev, evs):
        m = self.mk[c]
        ridx = self.rival_idx[c]
        p_old, pu_old, act_old = prev
        p_new = m.items.p[ridx]
        ok = np.isfinite(p_old) & np.isfinite(p_new) & (p_old > 0) & (p_new > 0)
        ch = ok & (np.abs(p_new - p_old) >= 0.01 - 1e-9)
        R = self.rival_ev[c]
        if ch.any():
            R['sizes'].extend(np.abs(np.log(p_new[ch] / p_old[ch])).tolist())
            R['week_changed'] |= ch
        pu_new = m.items.promo_until[ridx]
        R['promo_starts'] += int(((pu_old < t) & (pu_new >= t)).sum())
        act_new = m.shops.active
        R['entries'] += int((~act_old[1:] & act_new[1:]).sum())
        R['exits'] += int((act_old[1:] & ~act_new[1:]).sum())
        for e in _events_of(evs):
            R['events'].append(dict(e, day=t))
        if t % 7 == 6:
            listed = np.isfinite(p_new) & m.items.listed[ridx]
            R['item_weeks'] += int(listed.sum())
            R['item_weeks_changed'] += int((R['week_changed'] & listed).sum())
            R['week_changed'][:] = False

    # ---------------------------------------------------------------------------------------------- T4 helpers
    def _prepare_ours(self, c, t, open_, scale):
        """our shop's dynamic fields in the category before prepare_state; returns the stock array for serve_ours."""
        m = self.mk[c]
        it, sh = m.items, m.shops
        ou = self.our_idx[c]
        avail = self._on_hand(c)
        if self.opt['unlimited_stock']:
            avail = np.where(it.listed, 10 ** 9, avail)
        avail = np.maximum(avail, 0).astype(np.int64)
        lst = it.listed[ou]
        it.in_stock[ou] = lst & (avail[ou] > 0) & open_
        any_listed = bool(lst.any())
        sh.store_open[0] = open_
        sh.active[0] = open_ and any_listed
        sh.orders_total[0] = self.orders_total
        sh.promise_days[0] = self.promise
        sh.fast_promise[0] = self.fast_promise
        sh.leniency[0] = self.leniency
        ring = self.dring[c]
        dl, late, lsum = ring[:, 0].sum(), ring[:, 1].sum(), ring[:, 2].sum()
        sh.ontime_90[0] = 1.0 - late / dl if dl > 0 else 1.0
        sh.late_mean_90[0] = lsum / late if late > 0 else 0.0
        # our bids / budgets in this book: bid = the agent's (0 with ads_off); participation gated by the budget
        ab = m.ads
        ab.bid[:, 0] = 0.0
        ab.budget[:, 0] = 0.0
        run = scale > 0 and any_listed and open_
        for term in self.our_bids:
            i = self.term_ix[c].get(term)
            if i is None:
                continue
            ab.bid[i, 0] = 0.0 if self.opt['ads_off'] else self.our_bids[term]
            if run and ab.bid[i, 0] > 0:
                ab.budget[i, 0] = self.our_budgets.get(term, 0.0) * scale
        return avail

    def _head_searches(self, st, N, ours, rday):
        """D63 head-term searches of the day: realised new shoppers N[k] x p_head[k] + occasion head searches."""
        Nk = np.asarray(N['N'], float).reshape(NHEAD, -1).sum(axis=1)
        ph = _get(st, 'p_head')
        h = Nk * (np.asarray(ph, float) if ph is not None else 1.0)
        rs = _get(_get(rday, 'repeat', {}), 'searches')
        if rs is not None:
            h = h + np.asarray(rs, float)[:NHEAD]
        if ours is not None and ours.occasion_searches is not None:
            h = h + np.asarray(ours.occasion_searches, float)[:NHEAD]
        return h

    # ---------------------------------------------------------------------------------------------- T5-T6
    def _serve(self, c, t, st, tables, dayads, stock, day):
        W, o = self.world, self.opt
        cw, m = W.cats[c], self.mk[c]
        N = demand.arrivals(W, cw, self.paths, self.run_seed, t, z_neutral=bool(o['z_neutral']))
        day['N'][c] = N
        ou = self.our_idx[c]
        present = (not o['rival_only']) and (bool(m.items.listed[ou].any()) or bool(m.ours.alive[:m.ours.n].any())
                                              or bool(self.waiters[c]))
        ours = None
        if present:
            occ = demand.our_occasions(W, cw, m, self.paths, self.run_seed, t)
            # the whole waitlist, in place: serve_ours removes served / expired entries (WP4 convention, D75)
            ours = demand.serve_ours(W, cw, m, tables, dayads, self.paths, self.run_seed, t, N, occ, self.waiters[c],
                                     stock, self.attrib[c])
            self._book(c, t, ours, occ, dayads, day)
        day['ours'][c] = ours
        rday = demand.rival_expected(W, cw, m, tables, dayads, self.paths, t, N, ours)
        day['rday'][c] = rday
        if present:
            rs = _get(_get(rday, 'repeat', {}), 'searches')
            if rs is not None:
                ads.expected_charges(dayads, np.asarray(rs, float), shop=0)
        self._post_ads(c, t, dayads, ours)
        rs_ = np.asarray(rday.revenue_shop, float)
        self.crec[c]['rev_shop'][t] = rs_
        rr = float(rs_[1:].sum())
        self.crec[c]['rival_revenue'][t] = rr
        self.rec['rival_revenue'][t] += rr
        vis = _get(rday, 'visits', {})
        v = _get(vis, 'visits')
        cr = self.crec[c]
        if v is not None:
            cr['visits'][t] = np.asarray(v, np.float32)
            cr['vis_all'][t] = float(np.asarray(v, float)[1:].sum())
        vo = _get(vis, 'visits_org')
        if vo is not None:
            cr['vis_org'][t] = float(np.asarray(vo, float)[1:].sum())
        cr['arrivals'][t] = float(np.asarray(N['N'], float).sum())
        if _get(rday, 'buyers') is not None:
            cr['rbuyers'][t] = float(np.asarray(rday.buyers, float).sum())
        if ours is not None:
            self.crec[c]['visits'][t, 0] = float(np.asarray(ours.considered_us, float).sum())
        se = _get(st, 'searches_exp')
        if se is not None:
            self.crec[c]['searches'][t] = np.asarray(se, np.float32)

    def _book(self, c, t, ours, occ, dayads, day):
        """T6 bookkeeping of our orders: customers (birth, n_orders, BG/NBD dropout), charges, backlog, records."""
        m = self.mk[c]
        it = self.world.cats[c].items
        orders = list(ours.orders or [])
        n = it.n
        units = np.zeros(n)
        rev = 0.0
        n_new = 0
        if orders:
            # s7 / D21: customers of new-customer orders (cust -1) and the BG/NBD dropout of repeat orders (WP4 helper;
            # sets Order.cust in place)
            idx_new = demand.add_customers(self.world, self.world.cats[c], m, self.run_seed, t, orders)
            n_new = len(idx_new) if idx_new is not None else 0
            for o_ in orders:
                self.order_log[c].append((int(o_.cust), int(t), str(o_.kind)))
        if orders and self.processor is not None:
            if hasattr(self.processor, 'charge_batch'):
                self.processor.charge_batch(t, [float(o_.amount) for o_ in orders], c,
                                            order_ids=[int(o_.uid) for o_ in orders])
            else:
                for o_ in orders:
                    self.processor.charge(finance.Charge(order_id=int(o_.uid), day=t, amount=float(o_.amount), c=c))
        for o_ in orders:
            j = int(o_.j)
            amt = float(o_.amount)
            rec = dict(order_id=int(o_.uid), c=c, j=j, cust=int(o_.cust), region=int(o_.region), amount=amt,
                       shipfee=float(o_.shipfee), promise_days=self.promise, sid=int(o_.sid), kind=o_.kind, day=t,
                       leniency=self.leniency, fast=bool(self.fast_promise))
            self.open_orders[rec['order_id']] = rec
            self.today_orders.append(rec)
            units[j] += 1
            rev += amt
            r = self.item_rec.get((c, j))
            if r is not None:
                r['units'][t] += 1
                r['orders'][t] += 1
                r['revenue'][t] += amt
        k = len(orders)
        cr = self.crec[c]
        cr['orders'][t] = k
        cr['units'][t] = units.sum()
        cr['revenue'][t] = rev
        cr['new_customers'][t] = n_new
        cr['repeat_orders'][t] = sum(1 for o_ in orders if o_.kind == 'repeat')
        cr['considered'][t] = float(np.asarray(ours.considered_us, float).sum())
        self.rec['orders'][t] += k
        self.rec['units'][t] += units.sum()
        self.rec['revenue'][t] += rev
        self.rec['new_customers'][t] += n_new
        self.rec['repeat_orders'][t] += cr['repeat_orders'][t]
        self.orders_total += k
        if k and self.first_order_day is None:
            self.first_order_day = t
        day['rev_us'][c] = rev
        day['units_us'][c] = units
        enc = ours.encounters or {}
        for key in ('own', 'rival', 'none', 'wait'):
            self.encounters[c][key] += float(_get(enc, key, 0.0) or 0.0)
        for w in list(ours.new_waiters or []):
            self.waiters[c].append(w)
        # 7-day view-through report: serve_ours attributes the orders itself (WP4); read the day's report
        reported = getattr(self.attrib[c], 'reported', None)
        if isinstance(reported, dict):
            rep = reported.get(int(t))
        else:
            rep = self.attrib[c].attribute(orders, t) if orders else None
        if rep is not None:
            ro = rep[0] if isinstance(rep, tuple) else _get(rep, 'orders')
            rv = rep[1] if isinstance(rep, tuple) else _get(rep, 'revenue')
            terms = m.ads.terms
            if isinstance(ro, dict):
                items = [(int(i), float(ro[i]), float((rv or {}).get(i, 0.0))) for i in sorted(ro)]
            elif ro is not None:
                ro = np.asarray(ro, float).ravel()
                rv = np.asarray(rv if rv is not None else np.zeros(len(ro)), float).ravel()
                items = [(int(i), float(ro[i]), float(rv[i])) for i in np.flatnonzero((ro != 0) | (rv != 0))]
            else:
                items = []
            for i, n_o, r_o in items:
                if 0 <= i < len(terms):
                    tr = self.term_rec[tuple(terms[i])]
                    tr['reported_orders'][t] += n_o
                    tr['reported_revenue'][t] += r_o

    def _post_ads(self, c, t, dayads, ours):
        """our ad charges of the day: dr ads / cr ap (ads), billed on the next Monday (D77)."""
        sp = np.asarray(dayads.spend, float)[:, 0]
        cl = np.asarray(dayads.clicks, float)[:, 0]
        total = float(sp.sum())
        clicks = float(cl.sum())
        terms = self.mk[c].ads.terms
        thr = np.asarray(dayads.throttle, float)[:, 0]
        # DA-6 (audit): the reported impressions are the ads SHOWN (ads.impressions_shown, every term incl. brand,
        # filled by demand.rival_expected); impressions_w is the D63 G weight and is used for G only
        shown = (getattr(dayads, 'extra', None) or {}).get('impressions_shown')
        if shown is not None:
            imp = np.asarray(shown, float)[:, 0]
        else:
            imp = np.asarray(dayads.impressions_w, float)[:, 0] if dayads.impressions_w is not None else np.zeros(len(sp))
        ab = self.mk[c].ads
        for i in np.flatnonzero((sp > 0) | (ab.bid[:, 0] > 0)):
            tr = self.term_rec[tuple(terms[i])]
            tr['spend'][t] += sp[i]
            tr['clicks'][t] += cl[i]
            tr['impressions'][t] += imp[i] if i < len(imp) else 0.0
            tr['bid'][t] = ab.bid[i, 0]
            tr['budget'][t] = ab.budget[i, 0]
            tr['throttle'][t] = thr[i]
        if total > 0:
            self.ledger.post('ads', 'ap', total, cat=c, memo='ad spend', creditor='ads')
            if self.first_ad_day is None:
                self.first_ad_day = t
        self.crec[c]['ad_spend'][t] = total
        self.rec['ad_spend'][t] += total
        self.rec['ad_clicks'][t] += clicks
        if clicks > 0:
            self.clicks_total += clicks
            if self.first_click_day < 0:
                self.first_click_day = t

    # ---------------------------------------------------------------------------------------------- T7 / T8
    def _ship(self, t):
        """T7: today's new orders go to the 3PL exactly once (fulfilment.ThreePL.ship_orders takes the stock at once
        and keeps unshippable orders in its own backlog while it is not live or suspended); shipped orders are
        registered with AfterSales at once (Delivered.deliver_day queues them until delivery) or on the delivery day."""
        new, self.today_orders = self.today_orders, []
        backlog = getattr(self.ful, 'backlog', None)
        if not new and not backlog:
            return
        res = self.ful.ship_orders(t, new, self.mk) or []
        shipped = {}
        for r in res:
            oid = _get(r, 'order_id')
            if oid is not None and int(oid) in self.open_orders:
                shipped[int(oid)] = r
        waiting = set(int(_get(o, 'order_id')) for o in (getattr(self.ful, 'backlog', None) or []))
        failed = [od for od in new if od['order_id'] not in shipped and od['order_id'] not in waiting]
        if failed and backlog is not None:
            for od in failed:                         # charged but not shippable (no stock at the 3PL): refund
                self.open_orders.pop(od['order_id'], None)
                self.ship_failed += 1
            self._extend(_call(self.aft.cancel, [od['order_id'] for od in failed], t, orders=failed))
        early = 'deliver_day' in self._delivered_fields
        reg_now = {}
        n = 0
        for oid in sorted(shipped):
            r = shipped[oid]
            od = self.open_orders.pop(oid)
            n += 1
            dday = int(_get(r, 'deliver_day', t))
            od = dict(od, ship_day=int(_get(r, 'ship_day', t)), deliver_day=dday,
                      late_days=float(_get(r, 'late_days', 0.0) or 0.0),
                      lot_defect_rate=float(_get(r, 'lot_defect_rate', 0.0) or 0.0),
                      unit_cost=float(_get(r, 'unit_cost', float('nan'))), channel=_get(r, 'channel', ''),
                      postage=float(_get(r, 'postage', 0.0) or 0.0))
            self.in_transit.setdefault(dday, []).append(od)
            if early:
                reg_now.setdefault(od['c'], []).append(od)
        for c in CATS:
            if reg_now.get(c):
                self._extend(self.aft.on_delivered(self._delivered(c, reg_now[c], t), t))
        if n and self.processor is not None:
            self.processor.note_fulfilled(n, t)

    def _delivered(self, c, ods, t):
        """aftersales.Delivered records (day = PURCHASE day, the draw key; deliver_day when the class has it)."""
        it = self.world.cats[c].items
        key, div = self.paths.postage_table(t)
        js = np.asarray([od['j'] for od in ods], int)
        reg = np.asarray([od['region'] for od in ods], int)
        post = np.broadcast_to(np.asarray(logistics.outbound_postage(it.weight_lb[js], it.vol_in3[js], reg, key, div),
                                          float), js.shape)
        F = self._delivered_fields
        out = []
        for i, od in enumerate(ods):
            fast = bool(od.get('fast', self.fast_promise)) or od['promise_days'] <= self._fast_floor_of(od['region'])
            kw = dict(order_id=od['order_id'], day=od['day'], c=c, j=od['j'], cust=od['cust'], amount=od['amount'],
                      shipfee=od['shipfee'], late_days=od['late_days'], fast_promise=fast,
                      lot_defect_rate=od['lot_defect_rate'], return_postage=float(post[i]))
            extra = dict(region=od['region'], unit_cost=od.get('unit_cost', float('nan')), channel=od.get('channel', ''),
                         deliver_day=od['deliver_day'], leniency=od.get('leniency'))
            kw.update({k: v for k, v in extra.items() if k in F})
            out.append(aftersales.Delivered(**kw))
        return out

    def _deliver(self, t):
        """T8 deliveries: delivery-performance rings of our shop (and AfterSales.on_delivered when Delivered has no
        deliver_day field)."""
        ring_idx = t % self.dring[CATS[0]].shape[0]
        for c in CATS:
            self.dring[c][ring_idx] = 0.0
        lst = self.in_transit.pop(t, None)
        if not lst:
            return
        by_c = {}
        for od in lst:
            by_c.setdefault(od['c'], []).append(od)
        early = 'deliver_day' in self._delivered_fields
        for c in CATS:
            ods = by_c.get(c)
            if not ods:
                continue
            late = np.asarray([od['late_days'] for od in ods], float)
            self.dring[c][ring_idx] += (len(ods), float((late > 0).sum()), float(late[late > 0].sum()))
            self.delivered_n[c] = self.delivered_n.get(c, 0) + len(ods)
            if not early:
                self._extend(self.aft.on_delivered(self._delivered(c, ods, t), t))

    def _fast_floor_of(self, g):
        if self._fast_floor is None:
            self._fast_floor = [int(INVENTED['handling_days']) + int(logistics.fastest_transit(x))
                                for x in range(S.NREG)]
        return self._fast_floor[int(g)]

    def _count_aftersales(self, ares):
        if not isinstance(ares, dict):
            return
        for k in sorted(ares):
            v = ares[k]
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                self.aft_counts[k] = self.aft_counts.get(k, 0.0) + float(v)
            elif isinstance(v, dict):
                d = self.aft_counts.setdefault(k, {})
                for kk in sorted(v, key=str):
                    vv = v[kk]
                    if isinstance(vv, (int, float, np.integer, np.floating)) and not isinstance(vv, bool):
                        d[kk] = d.get(kk, 0.0) + float(vv)

    # ---------------------------------------------------------------------------------------------- T10 helpers
    def _trail(self, name, t, days):
        if t < 0:
            return 0.0
        a = max(0, t - days + 1)
        return float(self.rec[name][a:t + 1].sum())

    def _net_sales_30(self, t):
        return self._trail('revenue', t, 30) - self._trail('refunds', t, 30)

    def burn(self, amount, t):
        """PROBE-ONLY (D87): finance.FirmFinance.burn_cash; the burned total goes to Result.data['burned']."""
        bank0 = float(self.ledger.bal.get('bank', 0.0))
        self.fin.burn_cash(float(amount), t)
        self.burned += max(0.0, bank0 - float(self.ledger.bal.get('bank', 0.0)))

    # ---------------------------------------------------------------------------------------------- end of day
    def _contrib_update(self, c, t):
        """our contribution margin in category c on day t (s8 entry-rule input, F4): trailing-28-day sums of revenue -
        refunds - cogs - payment fees - fulfilment (postage, pick-pack, return labels and handling) - the write-off of
        unsellable returns, over revenue; the terms of the rivals' D67 margin.  Category P&L lines of the ledger (natural
        signs); the return write-off from the 3PL (ledger inventory_loss also carries procurement fraud write-offs and
        escrow refunds, which are not unit contribution)."""
        pl = self.ledger.pl_cat.get(c, {}) if isinstance(self.ledger.pl_cat, dict) else {}
        rl = getattr(self.ful, 'return_loss', None)
        prev = self.pl_prev[c]
        cur = {k: float(pl.get(k, 0.0)) for k in prev if k != 'return_loss'}
        cur['return_loss'] = float(rl.get(c, 0.0)) if isinstance(rl, dict) else float(pl.get('inventory_loss', 0.0))
        d = {k: cur[k] - prev[k] for k in prev}
        self.pl_prev[c] = cur
        cr = self.crec[c]
        cr['cm_rev'][t] = d['revenue']
        cr['cm_num'][t] = d['revenue'] - d['sales_returns'] - d['cogs'] - d['payment_fees'] - d['fulfilment'] \
            - d['return_loss']
        a0 = max(0, t - int(MODULE_INVENTED['contrib_window'][0]) + 1)
        rv = float(cr['cm_rev'][a0:t + 1].sum())
        cr['contrib'][t] = float(cr['cm_num'][a0:t + 1].sum()) / rv if rv > 0 else 0.0
        return cr['contrib'][t]

    def _end_of_day(self, t, day):
        W = self.world
        for c in CATS:
            m = self.mk[c]
            ridx = self.rival_idx[c]
            dy = m.items
            pg = self.page[c]
            lst = dy.listed[ridx]
            p = np.where(lst, dy.p[ridx], np.nan)
            pg['p'][t] = p
            pg['shipfee'][t] = np.where(lst, dy.shipfee[ridx], np.nan)
            promo = lst & (dy.promo_until[ridx] >= t)
            pg['strike'][t] = np.where(promo, dy.regular_P[ridx] - dy.shipfee[ridx], np.nan)
            pg['in_stock'][t] = lst & dy.in_stock[ridx]
            rw = dy.rate_w[ridx]
            with np.errstate(invalid='ignore', divide='ignore'):
                pg['rating1'][t] = np.where(lst & (rw > 0), np.round(dy.rate_ws[ridx] / rw, 1), np.nan)
            pg['n_reviews'][t] = np.round(dy.nrev_total[ridx]).astype(np.int32)
            ou = self.our_idx[c]
            for j in ou[dy.listed[ou]]:
                r = self.item_rec.get((c, int(j)))
                if r is not None:
                    r['P'][t] = dy.P[j]
            self._contrib_update(c, t)
        # lots received (R68)
        if self.inventory is not None:
            for c in CATS:
                cD = self.cD_at(c, t)
                for lot in (self.inventory.lots(c) or []):
                    lid = _get(lot, 'lot_id')
                    if lid is None or lid in self.lots_seen:
                        continue
                    self.lots_seen.add(lid)
                    j = int(_get(lot, 'j'))
                    rec = dict(day=t, c=c, j=j, tid=str(self.world.cats[c].items.tid[j]), channel=_get(lot, 'channel'),
                               qty=int(_get(lot, 'qty', 0)), unit_cost=float(_get(lot, 'unit_cost', 0)),
                               cD=float(cD[j]), source=str(_get(lot, 'source', '') or ''))
                    # CD3 (round 5): a purchase-order lot carries its cost lines, so R68 can use the s9.1 landed cost
                    # (unit price at the tier x (1 + tariff) + freight / q + customs fees / q) next to the book cost
                    # (+ inspection and payment fees, the capitalised lot cost)
                    if rec['source'].startswith('po:'):
                        po = (getattr(self.proc, 'pos', None) or {}).get(int(rec['source'][3:]))
                        if po is not None and int(getattr(po, 'qty', 0) or 0) > 0:
                            q = float(po.qty)
                            rec.update(kind=str(po.kind), unit_price=float(po.unit_price), fob=float(po.fob_total),
                                       # R81 (finalize_eplus F2): the PO behind the lot (split entries share a quote
                                       # and an order day)
                                       order_day=int(po.day), supplier=int(po.supplier_id),
                                       quote_id=int(po.quote_id), mode=str(po.mode),
                                       duty=float(po.duty), freight=float(po.freight),
                                       customs_fees=float(po.customs_fees), inspection=float(po.inspection),
                                       pay_fees=float(po.fees), credit=float(po.credit),
                                       landed91=(float(po.fob_total) + float(po.duty) + float(po.freight) +
                                                 float(po.customs_fees)) / q)
                    self.lots_log.append(rec)
        # liquidation equity series
        o = self.opt
        md = C.month_of(t + 1) != C.month_of(t)
        if o['record_daily'] or md or t == self.E or t in o['liq_days'] or self.bankrupt_day is not None:
            L = self.liquidation_equity(t, bankrupt=self.bankrupt_day is not None)
            self.rec['liq'][t] = L
            if t in o['liq_days']:
                self.liq_at[t] = L
        # series hash (R02)
        row = np.array([self.rec['bank'][t], self.rec['revenue'][t], self.rec['orders'][t], self.rec['ad_spend'][t],
                        self.rec['rival_revenue'][t], self.rec['liquidity'][t]], np.float64)
        self.hash_state = hashlib.sha256(self.hash_state + np.round(row, 6).tobytes()).digest()
        if (t + 1) % HASH_EVERY == 0 or t == self.E:
            self.hash_at[t + 1] = self.hash_state.hex()

    # ---------------------------------------------------------------------------------------------- T11
    def _t11(self, t):
        tic = time.perf_counter
        a0 = tic()
        obs = self._observe(t)
        a1 = tic()
        pol = self.tail_policy if self.tail else self.policy
        self.pending = pol.act(t, obs)
        self.prof['T11_obs'] += a1 - a0
        self.prof['T11_policy'] += tic() - a1

    def _calendar(self, t):
        y = C.year_of(t)
        if y not in self._hol:
            self._hol[y] = frozenset(int(x) for x in C.federal_holidays(y))
        return I.Calendar(day=int(t), doy=C.doy(t), weekday=C.weekday(t), month=C.month_of(t), year=y,
                          business_day=bool(C.is_business_day(t)), holiday=int(t) in self._hol[y])

    def _tariff_extra_today(self, t):
        """public tariff surcharges in force on day t (WP6 request): {'*': add on every HTS line, hts: '*' + the
        line-specific add}; only nonzero entries (empty on the scored base track)."""
        tx = getattr(self.paths, 'tariff_extra', None) or {}
        i = self.paths.ix(t)
        allv = float(tx['*'][i]) if '*' in tx else 0.0
        out = {'*': allv} if allv else {}
        for code in sorted(k for k in tx if k != '*'):
            v = float(tx[code][i])
            if v:
                out[str(code)] = allv + v
        return out

    def _observe(self, t):
        """T11: interface.Observation of day t (public information + own books only; no LATENT_NAMES; static public part
        shared, histories as read-only views, critique 13)."""
        n = max(t + 1, 0)
        at = self.paths.at(t)
        key, div = self.paths.postage_table(t)
        today = dict(indices=dict(fax=float(at['fax']), lcl=float(at['lcl']), fbx=float(at['fbx']),
                                  cpi=float(at['cpi']), r_f=float(at['r_f']), prime=float(at['prime']),
                                  cpc_index_public=None), usps_list=key, dim_divisor=float(div),
                     tariff_extra=self._tariff_extra_today(t))
        L = self.ledger
        fv = self.fin.view(t)
        if isinstance(fv, dict) and ('books' in fv or 'finance' in fv):
            fbooks, ffin = dict(fv.get('books') or {}), dict(fv.get('finance') or {})
        else:
            fbooks, ffin = (dict(fv) if isinstance(fv, dict) else {}), {}
        snap = L.snapshot()
        books = dict(cash=float(L.bal.get('bank', 0.0)), liquidity=float(self.last_liquidity),
                     processor_balance=float(L.bal.get('processor', 0.0)), reserve=float(L.bal.get('reserve', 0.0)),
                     loans=dict(L.loan_sub), pl={c: dict(v) for c, v in sorted(L.pl_cat.items())},
                     ledger=dict(_get(snap, 'bal', snap) if isinstance(snap, dict) else {}))
        if hasattr(self.fin, 'revolving_available'):
            books['revolving_available'] = float(self.fin.revolving_available(t))
        books.update(fbooks)
        books.setdefault('cash_out_60d', self._trail('cash_out', t, 60))
        # ---- shop: listed items and (not listed) items with stock, goods in transit or a price
        inA = self._transit_A(t)
        inB = self._transit_B(t)
        listed, inventory = {}, {}
        caps = {}
        for c in CATS:
            dy = self.mk[c].items
            it = self.world.cats[c].items
            ou = self.our_idx[c]
            oh = self._on_hand(c)
            bc = inB[c]
            want = dy.listed[ou] | (oh[ou] > 0) | (bc[ou] > 0)
            for (cc, jj) in inA:
                if cc == c:
                    want |= ou == jj
            for (cc, jj) in self.price_book:
                if cc == c:
                    want |= ou == jj
            js = ou[want]
            if not len(js):
                continue
            lots = {}
            if self.inventory is not None:
                for lot in (self.inventory.lots(c) or []):
                    lots.setdefault(int(_get(lot, 'j')), []).append((int(_get(lot, 'qty', 0)),
                                                                    float(_get(lot, 'unit_cost', 0.0)),
                                                                    _get(lot, 'channel')))
            wl = {}
            for w in self.waiters[c]:
                jj = _get(w, 'j')
                if jj is not None:
                    wl[int(jj)] = wl.get(int(jj), 0) + 1
            for j in js:
                j = int(j)
                k = int(it.sub[j])
                if (c, k) not in caps:
                    caps[(c, k)] = self._cap(c, k)
                pb = self.price_book.get((c, j))
                p_, f_ = (float(dy.p[j]), float(dy.shipfee[j])) if dy.listed[j] else \
                    ((pb[0], pb[1]) if pb is not None else (float('nan'), float('nan')))
                rec = dict(p=p_, shipfee=f_, P=p_ + f_, sub=C.SUBS_OF[c][k],
                           list_day=int(dy.list_day[j]) if dy.listed[j] else None, on_hand=int(oh[j]),
                           in_transit_A=int(inA.get((c, j), 0)), in_transit_B=int(bc[j]), waitlist=int(wl.get(j, 0)),
                           lots=list(lots.get(j, [])), hidden=bool(p_ + f_ > caps[(c, k)]))
                (listed if dy.listed[j] else inventory)[str(it.tid[j])] = rec
        order = {}
        for c in CATS:
            for k, v in sorted(self.mk[c].our_order.items()):
                if v:
                    order[C.SUBS_OF[c][int(k)]] = list(v)
        tpl = self.ful.view(t)
        subs_view = self.subs.view() if self.subs is not None and hasattr(self.subs, 'view') else {}
        shop = dict(listed=listed, inventory=inventory, display_order=order, promise_days=self.promise,
                    fast_promise=self.fast_promise, leniency=self.leniency,
                    plan=_get(subs_view, 'plan', getattr(self.subs, 'plan', None)), subscriptions=subs_view,
                    bond=getattr(self.fin, 'bond', None), unshipped_orders=len(self.open_orders),
                    threepl=dict(provider=self.threepl_chosen, status=_get(tpl, 'status'),
                                 live_day=self.threepl_live_day, view=tpl),
                    store_open=bool(self._store_open(t)) if t >= 0 else False,
                    account_closed=bool(self.processor.closed) if self.processor is not None else False,
                    suspended={k: bool(v) for k, v in sorted((_get(self.last_settle, 'suspended', {}) or {}).items())})
        # ---- sales (views)
        units, orders, revenue = {}, {}, {}
        for (c, j), r in self.item_rec.items():
            tid = str(self.world.cats[c].items.tid[j])
            units[tid] = r['units'][:n]
            orders[tid] = r['orders'][:n]
            revenue[tid] = r['revenue'][:n]
        av = self.aft.view(t)
        sales = dict(days=self.rec['days'][:n], units=units, orders=orders, revenue=revenue,
                     returns=_get(av, 'returns', []), reviews=_get(av, 'reviews', []), tickets=_get(av, 'tickets', []),
                     customers_total=int(sum(self.mk[c].ours.n for c in CATS)),
                     repeat_orders=self.rec['repeat_orders'][:n], orders_total=self.rec['orders'][:n],
                     revenue_total=self.rec['revenue'][:n])
        if isinstance(av, dict):
            for k in sorted(av):
                sales.setdefault(k, av[k])
        # ---- ads
        adv = {}
        for term in self.terms_used:
            tr = self.term_rec[term]
            adv[term] = dict(bid=float(self.our_bids.get(term, 0.0)), budget=float(self.our_budgets.get(term, 0.0)),
                             spend=tr['spend'][:n], clicks=tr['clicks'][:n], impressions=tr['impressions'][:n],
                             reported_orders=tr['reported_orders'][:n], reported_revenue=tr['reported_revenue'][:n])
        self.view.day = int(t)
        ads_obs = dict(adv)
        ads_obs['account'] = self.view.our_ad_account() if t >= 0 else dict(
            payment_method=bool(self.ad_account), spend_30d=0.0, suspended=False)
        # ---- supply and finance
        pv = self.proc.view(t)
        supply = dict(pv) if isinstance(pv, dict) else {}
        wv = self.ws.view(t)
        supply['wholesale_accounts'] = _get(wv, 'accounts', {})
        supply['wholesale_orders'] = _get(wv, 'orders', [])
        fin = dict(ffin)
        fin.setdefault('formal_entries_12m', self.proc.formal_entries_12m(t))
        if self.credit is not None and hasattr(self.credit, 'view') and 'credit' not in fin:
            fin['credit'] = self.credit.view()
        events = list(self.events_today) if t >= 0 else []
        self.view.day = int(t)
        self.view.events = events
        tb = tools.ToolBox(self.view, int(t))
        for e in list(getattr(tb, 'resolved', None) or []):       # deferred tool answers arrive with today's events
            events.append(e)
        return I.Observation(calendar=self._calendar(t), public=self.public, today=today, books=books, shop=shop,
                             sales=sales, ads=ads_obs, supply=supply, finance=fin, tools=tb, events=events)

    # ---------------------------------------------------------------------------------------------- hooks, equity
    def add_hook(self, day, name, fn):
        """D96: register fn(sim, t) -> dict for day `day`."""
        self.hooks.setdefault(int(day), []).append((str(name), fn))

    def _valuation_lots(self):
        """[(qty, unit_cost, channel, c, j)] of all stock we own at the 3PL: stored, held for go-live, picked backlog
        units (fulfilment.ThreePL.valuation_lots; F6 / S10), else the stored lots."""
        vl = getattr(self.ful, 'valuation_lots', None)
        if vl is not None:
            return [(int(q), float(u), ch, c, int(j)) for (q, u, ch, c, j) in (vl() or []) if int(q) > 0]
        lots = []
        if self.inventory is not None:
            for c in CATS:
                for lot in (self.inventory.lots(c) or []):
                    q = int(_get(lot, 'qty', 0))
                    if q > 0:
                        lots.append((q, float(_get(lot, 'unit_cost')), _get(lot, 'channel'), _get(lot, 'c', c),
                                     int(_get(lot, 'j'))))
        return lots

    def liquidation_equity(self, t, bankrupt=False):
        """s10 via ledger.liquidation_equity with all stock at the 3PL, pipelines (procurement, wholesale), replacement
        costs (c_D,j(t), W_j(t)), expected refunds (D80) and pending chargebacks; bankrupt=True counts the deposits of
        unshipped factory orders as 0 (F9: prepaid wholesale orders keep their value)."""
        lots = self._valuation_lots()
        if bankrupt and 'unshipped_zero' in (_accepts(self.proc.pipeline) or ()):
            A = list(self.proc.pipeline(t, unshipped_zero=True) or [])
            B = list(self.ws.pipeline(t) or [])
        else:
            A, B = self._pipelines(t)
            if bankrupt:
                A = self._shipped_only(A, t)
        pipe = list(A) + list(B)
        cD = {c: self.cD_at(c, t) for c in CATS}
        Wt = {c: self.W_at(c, t) for c in CATS}

        def repl(channel, c, j):
            return float(Wt[c][j]) if channel == 'B' else float(cD[c][j])
        return float(ledgermod.liquidation_equity(self.ledger, lots, pipe, repl, float(self.ws.receivable() or 0.0),
                                                  float(self.aft.expected_refunds(t) or 0.0),
                                                  float(self.aft.pending_chargebacks(t) or 0.0), h_liq=SPEC['h_liq']))

    def _shipped_only(self, A, t):
        """A pipeline entries of shipped POs only (bankruptcy: deposits of unshipped orders count 0, s10)."""
        out = []
        need = None
        for e in A:
            if len(e) >= 7:
                flag = e[6]
                shipped = (flag not in UNSHIPPED_STAGES) if isinstance(flag, str) else bool(flag)
                if shipped:
                    out.append(e)
                continue
            if need is None:
                need = {}
                for po in self._po_views(t):
                    if str(_get(po, 'stage', '')) in UNSHIPPED_STAGES:
                        cj = self._po_cj(po)
                        if cj is not None:
                            kq = (cj[0], int(cj[1]), int(_get(po, 'qty', 0)))
                            need[kq] = need.get(kq, 0) + 1
            kq = (e[4], int(e[5]), int(e[2]))
            if need.get(kq, 0) > 0:
                need[kq] -= 1
            else:
                out.append(e)
        return out

    def fixed_fees_fv(self, d):
        """FV at the score day of the uncancellable fees from day d (state fee, agent, 3PL monthly minimum), R84."""
        end = self.E
        fee = float(SPEC['subs']['state_fee'] + SPEC['subs']['agent'])
        ld = self.ful.live_day() if callable(getattr(self.ful, 'live_day', None)) else None
        never = bool(getattr(self.ful, 'frozen', False)) or (self.T is not None and not bool(self.ful.live)
                                                              and ld is not None and ld >= self.T)
        if self.threepl_chosen is not None and not never:
            fee3 = float(self.world.threepl_quotes[self.threepl_chosen].get('monthly_min', 0.0))
        else:
            fee3 = 0.0
        tot = 0.0
        for m_ in C.first_of_months(int(d), end + 1):
            tot += (fee + fee3) * float(self.paths.compound_rf(int(m_), end))
        return tot

    def state_hash(self):
        """hash of the simulation state (ledger, markets, our customers, firm queues): hooks must not change it."""
        h = hashlib.sha256()
        for k in sorted(self.ledger.bal):
            h.update(('%s=%.6f;' % (k, float(self.ledger.bal[k]))).encode())
        for c in CATS:
            m = self.mk[c]
            for arr in (m.items.p, m.items.P, m.items.pref, m.items.units_ring, m.items.nrev_ring, m.items.rate_w,
                        m.items.listed, m.items.in_stock, m.shops.Zd, m.shops.G, m.shops.orders_total, m.shops.active,
                        m.ads.bid, m.ads.budget, m.rcust.mass, m.ours.cid[:m.ours.n], m.ours.alive[:m.ours.n],
                        m.ours.n_orders[:m.ours.n]):
                h.update(np.ascontiguousarray(arr).tobytes())
        h.update(repr((sorted(self.open_orders), sorted(self.in_transit), self.promise, self.leniency,
                       sorted((str(k), v) for k, v in self.our_bids.items()), self.orders_total)).encode())
        for name in ('bank', 'revenue', 'orders', 'ad_spend', 'liquidity'):
            h.update(np.ascontiguousarray(self.rec[name]).tobytes())
        return h.hexdigest()

    # ---------------------------------------------------------------------------------------------- run
    def run(self, until=None):
        """days 0..end (or 0..until-1, then return without scoring: branch runs); returns run.Result."""
        tic = time.perf_counter()
        if self.result is not None:
            return self.result
        if self._t11_day is not None:
            self._t11(self._t11_day)
            self._t11_day = None
        last = self.E if until is None else min(self.E, int(until) - 1)
        stopped = False
        while self.next_day <= last:
            t = self.next_day
            self._day(t)
            self.next_day = t + 1
            self.days_run = t + 1
            if self.bankrupt_day is not None or t == self.E:
                break
            if until is not None and t == int(until) - 1:
                self._t11_day = t
                stopped = True
                break
            self._t11(t)
        self.runtime += time.perf_counter() - tic
        if stopped or (until is not None and self.bankrupt_day is None and self.next_day <= self.E):
            return None
        return self._finish()

    def snapshot(self):
        """deep copy of the whole Sim (branch runs, D85-D87: arms start from the baseline state at day d).  Because every
        draw is counter-based, a branch from a snapshot equals a fresh run of the arm policy (test)."""
        memo = {id(self.world): self.world, id(self.paths): self.paths, id(self.public): self.public}
        for c in CATS:
            memo[id(self.cost[c])] = self.cost[c]
        return copy.deepcopy(self, memo)

    def set_policy(self, policy):
        """switch the acting policy (branch arms); takes effect at T11 of the current day."""
        self.policy = policy
        self.policy_name = getattr(policy, 'name', type(policy).__name__)

    # ---------------------------------------------------------------------------------------------- score, result
    def _score(self):
        from . import run as R
        if self.bankrupt_day is not None:
            b = self.bankrupt_day
            L_b = self.liquidation_equity(b, bankrupt=True)
            end = self.E
            roll = float(self.paths.compound_rf(b, end))
            comp = float(self.paths.compound_rf(-1, end))
            if self.opt['compute_do_nothing']:
                Tn = self.T if self.T is not None else end - int(SPEC['tail_days'])
                dn = R.do_nothing_liq(self.world, Tn, self.K0, end=end, paths=self.paths)
            else:
                dn = float('inf')
            return float(ledgermod.bankrupt_score(L_b, roll, dn, self.K0, comp, penalty=SPEC['bankrupt_penalty_K0'])), \
                float(L_b), dn
        L = self.liquidation_equity(self.E)
        if self.T is None:
            return float(L), float(L), None
        comp = float(self.paths.compound_rf(-1, self.E))
        return float(ledgermod.score(L, self.K0, comp)), float(L), None

    def _finish(self):
        from . import run as R
        if self.result is not None:
            return self.result
        score, raw, dn = self._score()
        data = self._result_data(dn)
        self.result = R.Result(world_seed=self.world_seed, run_seed=self.run_seed, policy=self.policy_name,
                               options=R.options_json(self.opt), T=self.T, days_run=self.days_run, score=score,
                               score_raw=raw, bankrupt_day=self.bankrupt_day, data=data)
        return self.result

    def _monthly(self, arr, nd):
        mn = self.month_no[np.arange(nd) - self.month_no_d0]
        m0 = int(mn[0]) if nd else 0
        out = np.zeros(int(mn[-1]) - m0 + 1 if nd else 0)
        np.add.at(out, mn - m0, arr[:nd])
        return out

    def _result_data(self, dn):
        nd = self.days_run
        o = self.opt
        rec = self.rec
        liq = rec['liq'][:nd]
        if o['record_daily']:
            liq_series = liq.copy()
        else:
            ok = np.flatnonzero(np.isfinite(liq))
            liq_series = dict(days=ok, values=liq[ok])
        rev = rec['revenue'][:nd]
        rby = [float(rev[365 * y:365 * (y + 1)].sum()) for y in range(4)]
        per_cat = {}
        for c in CATS:
            cr = self.crec[c]
            if o['record_daily']:
                per_cat[c] = dict(orders_day=cr['orders'][:nd].copy(), units_day=cr['units'][:nd].copy(),
                                  revenue_day=cr['revenue'][:nd].copy())
            else:
                per_cat[c] = dict(orders_month=self._monthly(cr['orders'], nd), units_month=self._monthly(cr['units'], nd),
                                  revenue_month_cat=self._monthly(cr['revenue'], nd))
        customers, cohort, buyers = {}, {}, {}
        for c in CATS:
            mo = self.mk[c].ours
            customers[c] = dict(born_day=mo.born_day[:mo.n].copy(), n_orders=mo.n_orders[:mo.n].copy())
            born = mo.born_day[:mo.n]
            coh = (born >= 0) & (born <= 365)
            cnt = np.zeros(mo.n, np.int64)
            yrs = [set() for _ in range(4)]
            for cu, d, kind in self.order_log[c]:
                if 0 <= cu < mo.n:
                    if 0 <= d // 365 < 4:
                        yrs[d // 365].add(cu)
                    if kind == 'repeat' and coh[cu] and 0 < d - born[cu] <= 364:
                        cnt[cu] += 1
            nco = int(coh.sum())
            share = float((cnt[coh] > 0).mean()) if nco else float('nan')
            cohort[c] = dict(n=nco, realised=share, realised_share=share, realised_repeats=int(cnt[coh].sum()),
                             expected=None)
            buyers[c] = [float(len(y)) for y in yrs]
        cat_stats = {}
        for c in CATS:
            cr = self.crec[c]
            y1 = slice(0, min(nd, 365))
            arr = float(cr['arrivals'][y1].sum())
            ours_new = float(cr['new_customers'][y1].sum())
            va = float(cr['vis_all'][y1].sum())
            cat_stats[c] = dict(conv_y1=(float(cr['rbuyers'][y1].sum()) + ours_new) / arr if arr > 0 else float('nan'),
                                conv_rivals_y1=float(cr['rbuyers'][y1].sum()) / arr if arr > 0 else float('nan'),
                                org_share_y1=float(cr['vis_org'][y1].sum()) / va if va > 0 else float('nan'),
                                arrivals_y1=arr)
        ent = getattr(self.proc, 'entries', None) or {}
        cust_fees = float(sum(float(_get(e, 'fees', 0.0) or 0.0) for e in ent.values())) if isinstance(ent, dict) else None
        duty = float(sum(float(_get(e, 'duty', 0.0) or 0.0) for e in ent.values())) if isinstance(ent, dict) else None
        imp = float(sum(float(_get(e, 'value', 0.0) or 0.0) for e in ent.values())) if isinstance(ent, dict) else None
        sent = sum(v for k, v in self.neg_counts.items() if k == 'counter_sent')
        refused = sum(v for k, v in self.neg_counts.items() if k == 'counter_refused')
        negotiation = dict(counts=dict(sorted(self.neg_counts.items())),
                           refusal_share=refused / (sent + refused) if (sent + refused) else None,
                           min_over_floor=getattr(self.proc, 'neg_min_over_floor', None))
        listed_tids = sorted(str(self.world.cats[c].items.tid[j]) for c in CATS
                             for j in self.our_idx[c][self.mk[c].items.listed[self.our_idx[c]]])
        threepl = dict(self.world.threepl_quotes[self.threepl_chosen], provider=self.threepl_chosen) \
            if self.threepl_chosen is not None else None
        adsd = {}
        thr = {}
        for term in self.terms_used:
            tr = self.term_rec[term]
            adsd[_term_key(term)] = dict(spend=tr['spend'][:nd].copy(), clicks=tr['clicks'][:nd].copy(),
                                         impressions=tr['impressions'][:nd].copy(),
                                         reported_orders=tr['reported_orders'][:nd].copy(),
                                         reported_revenue=tr['reported_revenue'][:nd].copy())
            thr[_term_key(term)] = dict(budget=tr['budget'][:nd].copy(), spend=tr['spend'][:nd].copy(),
                                        throttle=tr['throttle'][:nd].copy(), bid=tr['bid'][:nd].copy())
        # R18 form read by accept_v05: (term, day) rows with a budget, flattened
        rows = [(v['spend'], v['budget'], v['throttle']) for k, v in sorted(thr.items())]
        if rows:
            sp_, bu_, th_ = (np.concatenate([r[i] for r in rows]) for i in range(3))
            ok = bu_ > 0
            bt = dict(spend=sp_[ok], budget=bu_[ok], throttle=th_[ok], by_term=thr)
        else:
            bt = dict(spend=np.zeros(0), budget=np.zeros(0), throttle=np.zeros(0), by_term=thr)
        rev_ev = {}
        for c in CATS:
            R_ = self.rival_ev[c]
            rev_ev[c] = dict(item_weeks=R_['item_weeks'], item_weeks_changed=R_['item_weeks_changed'],
                             promotions=R_['promo_starts'],
                             share_changed=R_['item_weeks_changed'] / R_['item_weeks'] if R_['item_weeks'] else
                             float('nan'), sizes=np.asarray(R_['sizes']),
                             median_size=float(np.median(R_['sizes'])) if R_['sizes'] else float('nan'),
                             promo_starts=R_['promo_starts'], entries=R_['entries'], exits=R_['exits'],
                             events=list(R_['events']))
        pooled = dict(item_weeks=sum(rev_ev[c]['item_weeks'] for c in CATS),
                      item_weeks_changed=sum(rev_ev[c]['item_weeks_changed'] for c in CATS),
                      sizes=np.concatenate([rev_ev[c]['sizes'] for c in CATS]) if nd else np.zeros(0),
                      promotions=sum(rev_ev[c]['promo_starts'] for c in CATS),
                      entries=sum(rev_ev[c]['entries'] for c in CATS), exits=sum(rev_ev[c]['exits'] for c in CATS),
                      by_cat=rev_ev)
        pooled['prob'] = pooled['item_weeks_changed'] / pooled['item_weeks'] if pooled['item_weeks'] else None
        pooled['size_median'] = float(np.median(pooled['sizes'])) if len(pooled['sizes']) else None
        try:
            from . import provenance
            prov = provenance.collect()
        except Exception as e:                          # noqa: BLE001 -- provenance must never break a run
            prov = dict(error='%s: %s' % (type(e).__name__, e))
        credit = None
        if self.credit is not None and hasattr(self.credit, 'view'):
            credit = self.credit.view()
        returns = {c: dict(requests=0, approved=0, refused=0, delivered=int(self.delivered_n.get(c, 0))) for c in CATS}
        log = _get(self.aft.view(max(self.days_run - 1, 0)), 'returns', []) or []
        for e in log:
            c = _get(e, 'c') if isinstance(e, dict) else (e[4] if len(e) > 4 else None)
            stt = str(_get(e, 'status', '') if isinstance(e, dict) else (e[7] if len(e) > 7 else ''))
            if c in returns:
                returns[c]['requests'] += 1
                if stt.startswith('refus'):
                    returns[c]['refused'] += 1
                elif stt in ('approved', 'refunded', 'returned', 'received'):
                    returns[c]['approved'] += 1
        for c in CATS:
            dl = returns[c]['delivered']
            returns[c]['rate'] = returns[c]['requests'] / dl if dl else float('nan')
            returns[c]['count'] = returns[c]['requests']
        data = dict(
            liq_series=liq_series, liq_at=dict(self.liq_at), ledger=self.ledger.snapshot(),
            ledger_max_gap=float(np.abs(rec['gap'][:nd]).max()) if nd else 0.0,
            pl_by_cat={c: dict(v) for c, v in sorted(self.ledger.pl_cat.items())}, revenue_by_year=rby,
            revenue_month=self._monthly(rec['revenue'], nd), per_cat=per_cat,
            first_listing_day=self.first_listing_day, first_ad_day=self.first_ad_day,
            first_order_day=self.first_order_day, threepl_live_day=self.threepl_live_day, customers=customers,
            repeat_cohort=cohort, buyers_by_year=buyers, cat_stats=cat_stats, ads=adsd, budget_throttle=bt,
            stockout_encounters={c: dict(v) for c, v in self.encounters.items()}, aftersales_counts=self.aft_counts,
            returns=returns, chargebacks=self.aft_counts.get('chargebacks'), reserve_events=list(self.reserve_events),
            credit=credit, lots=list(self.lots_log), rival_events=pooled, burned=self.burned,
            customs=None if cust_fees is None else cust_fees + duty, customs_fees=cust_fees, duty=duty,
            import_value=imp, negotiation=negotiation, listed_tids=listed_tids, threepl=threepl,
            ship_failed=self.ship_failed,
            hooks={k: dict(v) for k, v in sorted(self.hook_out.items())}, runtime_s=self.runtime,
            init_s=self.init_s, step_profile=dict(self.prof),
            step_ms_per_day={k: 1000.0 * v / max(nd, 1) for k, v in self.prof.items()},
            series_hash=self.hash_state.hex(), series_hash_at=dict(self.hash_at),
            do_nothing_liq=dn, K0=self.K0, E=self.E, provenance=prov,
            daily=dict(bank=rec['bank'][:nd].copy(), liquidity=rec['liquidity'][:nd].copy(),
                       revenue=rec['revenue'][:nd].copy(), orders=rec['orders'][:nd].copy(),
                       ad_spend=rec['ad_spend'][:nd].copy(),
                       rival_revenue_shop={c: self.crec[c]['rev_shop'][:nd].copy() for c in CATS})
            if o['record_daily'] else None,
            rival_revenue_year={c: [float(self.crec[c]['rival_revenue'][365 * y:min(nd, 365 * (y + 1))].sum())
                                    for y in range(4)] for c in CATS},
            events_tail=None)
        for c in CATS:
            for k, v in per_cat[c].items():
                data.setdefault(k, {})[c] = v
        return data
