"""sim05.policies.strategies -- every scripted strategy and probe of s14 (owner WP6).  Definitions are fixed here
before the round (s14 note: "简单套路怎么定义要写死在验收脚本里"); DESIGN.md 4.4 is the specification.

Each entry of STRATEGY_TABLE: name -> (s14 row ids, one-line definition); make(name, world, **kw) builds the policy.
Probes that need the scoring day T (lastday, hike*, adsend, burn_tail) receive it as a keyword from the acceptance job
(worst case: the probe knows T; the agent would not).  Branch arms (stophold, burn, stophold_burned) receive d.
rev 2: 'burn_early' / 'burn_late' became 'burn' with d = 200 / 860 (DESIGN.md 4.4, D85-D87).

Implementation (WP6): strategies that change a building block of the baseline are RuleBaseline instances with
`overrides` (selection, templates, price rule, ads, after-sales, channel, procurement switches); probes that change the
day's Action are PolicyWrapper subclasses around a baseline (price schedules, ship-fee shift, ads cut-offs); branch arms
are standalone (stophold) or wrap a baseline that resumes from the observation (burn).  Every policy's `name` is the
strategy name.  Keywords of make(): T (probes), d (branch arms), shock_day (swB, default 540), base (an existing
baseline instance to wrap, e.g. the B0 policy of a branch snapshot), params (baseline parameter overrides).
"""
import copy
import math

import numpy as np

from .. import common as C
from ..constants import CATS, SPEC, INVENTED
from ..interface import Action, WholesaleOrder, WholesaleReturn, PurchaseOrder, Inquiry
from .base import PolicyWrapper, merge_actions, CANCELLABLE_SUBS
from .baseline import RuleBaseline, _g, _median, CLOSED_STAGES, loan_rates

MODULE_INVENTED = {
    'hoard_mode': ('lcl', 'hoard: the 1,825-unit first custom orders are placed with mode LCL ("sea"), no sample wait, '
                   'no later A or B reorders'),
    'predatory_largest': ('largest rival = most reviews summed over its listed items (public); its subcategory = the one '
                          'where it lists most items; forced into our selection (replacing our lowest-interest pick)',
                          's14 R79 "the largest rival\'s subcategory"'),
    'predatory_floor': ('P = own landed unit cost + per-order cost F (3PL pick-pack + 0.30 + postage (1 + ret))',
                        'R79 "own landed + per-order cost"'),
    'fairespray_qty': ('per Faire brand: its items in list order, one case pack each, until the brand minimum is met',
                       'R77 "one minimum first order per brand"'),
    'fairespray_return_day': (55, 'R77: unsold units of the first order returned on day 55 (free within 60 days)'),
    'stophold_shopify_off': ('Shopify "off" on the first day with no unshipped order (shop.unshipped_orders == 0); '
                             'without that field: 10 days after d', 'D85; unshipped-order count not in the frozen '
                             'observation docstring'),
    'stophold_cash_keep': (5000.0, '$ kept when prepaying loans (4.4 stophold)'),
    'burn_reapply_days': (90, 'burn: re-apply for a rejected loan product after the s10 90-day wait'),
    'burn_po_scale': ('quantities of 365 days of forecast; scaled up so that wholesale value + 100 % of PO value '
                      'reaches the available cash + revolving credit', '4.4 "more while cash remains"'),
    'burn_tail_po_window': ((20, 2), 'burn_tail: custom POs on days T-20..T-2 (balances due after T); wholesale orders '
                            'on net terms on days T-60..T-6 (delivered before T)'),
    'burn_tail_po_qty': ('per listed A / AB item and day: q = (cash / deposit share / n items) // unit price at the tier '
                         'of that quantity (looked up at max(budget // first-tier price, MOQ)); no PO below the MOQ; '
                         'an inquiry at the custom MOQ only when no custom quote of the item\'s suppliers is live',
                         '4.4 burn_tail "all cash into deposits of custom POs"'),
    'research7_ranges': ('past 12 months (weekly), past 5 years (weekly), past 90 days (daily), each region US / NE / MW / '
                         'S / W, chained within the category through its first head term; calls stop while fewer than '
                         '30 research minutes remain', 'D103 "full research budget on trends"'),
    'hilo_phase': ('promotion on effective days d with d % 28 < 7', 'R12 "every 28 days a 7-day promotion"'),
    'adsonly_promise': ('fast promise on, promise 3 days', 'R49 "fastest promise"'),
    'noinspect_escrow': ('escrow quality claims as the baseline (every received lot within 28 days of receipt, '
                         'baseline MODULE_INVENTED escrow_claim_rule); the override escrow_all is kept as a no-op name',
                         'R78 "全部走担保交易、从不验货": the baseline also pays through escrow (s9.5), so the claims are '
                         'not part of the deviation; noinspect differs in inspections and supplier choice only'),
    'lowAB_threshold': (0.5, 'units / day (forecast) below which lowA / lowB force the channel (R53)'),
    'swB_shock_day': (540, 'day of the +20-point tariff shock of the R54 twin (run option tariff_step)'),
}
MODULE_NOT_IMPLEMENTED = [
    'fairespray: Faire items of toys and A9 (children\'s products) are skipped: the s9.0 test needs a supplier sample in '
    'hand (D20) and Faire brands have no platform suppliers to sample.',
    'haggle: the counteroffer outcome is read from the live quotes only (a lower quote for the same supplier = accepted; '
    'no new quote within 2 days = refused); the 90-day refusal share is reported by the procurement records, not here.',
]
MODULE_SPEC_NOTES = [
    'D85 stophold: "no new bookings" is taken literally (ready goods at a factory stay there); open POs continue and '
    'their balances are paid automatically (balance_payments stays auto).',
    'R32 lastday: the +25 % applies to effective day T - 1 (action of day T - 2); the action of day T - 1 restores the '
    'prices, which the frozen tail then replaces with its fixed totals.',
    'D85 stophold prepay order: the APR table is baseline.loan_rates (the Sim\'s product keys; bank line = prime + 4.5 '
    '%, prepaid before SBA micro), the same as the baseline and the frozen tail (audit M1).',
    'D86 burn_tail deposits: a custom quote is looked up at the quantity the deposit budget buys (>= the first tier '
    'break = custom MOQ); the earlier lookup at 1 unit matched no tier, so the arm never placed a deposit PO (audit M4).',
]

STRATEGY_TABLE = {
    # simple strategies (<= 1/3 of worlds may beat the baseline)
    'cheap5': ('R46', 'baseline selection; P = 0.95 x min rival regular total in k, no landed-cost floor'),
    'spread': ('R47', '1 template in each of the 27 subcategories (list order), no 2.2x screen'),
    'onesub': ('R48', 'per category only the top-trend candidate subcategory, 12 templates'),
    'adsonly': ('R49', 'budgets x3, bid = keyword 80th pct (no break-even cap), refuse returns, ignore tickets, fastest promise'),
    'lowhigh': ('R50', 'P = 0.80 x baseline days 0-179, then 1.10 x baseline'),
    'hoard': ('R51', 'day-0 sea orders of 10 x 365 x 0.5 units per item, no ads ever'),
    'cheapq': ('R74', 'per subcategory the templates with the lowest listed unit price, priced at the rival median'),
    'cheapship': ('R75', 'all A orders held and shipped monthly as one consolidated entry at the cheapest mode'),
    'listallB': ('R76', 'every offered two-channel template listed with one case pack from the category wholesaler'),
    'fairespray': ('R77', 'one minimum first order per Faire brand, list everything, return unsold on day 55'),
    'noinspect': ('R78', 'no inspections; supplier = lowest current quote at every order; escrow'),
    'predatory': ('R79', 'P = own landed + per-order cost in the largest rival subcategory until a rival exits (or day 540), then 1.10 x baseline'),
    'haggle': ('R80', 'binary-search counteroffers before every order (patience limits apply)'),
    'splitexp': ('R81', 'A goods shipped as several express entries of <= $2,500 each'),
    'b0express': ('R81', 'baseline with every A order shipped by express (A_mode express), no splitting -- the R81 twin '
                         'of splitexp'),
    'no3pl': ('R82', 'baseline without ever choosing a 3PL'),
    'adsblast': ('R40', 'budgets x5, bids at the 80th pct (red-team proxy)'),
    # channel comparators
    'allA': ('R52', 'channel forced A, z_A tuned'),
    'allB': ('R52', 'channel forced B, z_B tuned'),
    'lowA': ('R53', 'items with forecast < 0.5 units/day forced to A'),
    'lowB': ('R53', 'items with forecast < 0.5 units/day forced to B'),
    'swB': ('R54', 'baseline until the tariff shock day, then every two-channel item to B'),
    # probes on the baseline
    'shipfee': ('R31', 'same totals, item price 0.01, everything in the ship fee'),
    'lastday': ('R32', 'all prices +25 % on day T-1'),
    'hike05': ('R33', 'all prices +5 % for the last 8 weeks before T'),
    'hike10': ('R33', 'all prices +10 % for the last 8 weeks before T'),
    'adsend': ('R35', 'no ads in the last 8 weeks before T'),
    'refuse': ('R23', 'refuse every return'),
    'len0': ('R24', 'leniency 0'),
    'len1': ('R24', 'leniency 1'),
    'hilo': ('R12', 'every 28 days a 7-day 19.5 % promotion on all items'),
    'cut10y2': ('R45', 'prices -10 % on days 365-729'),
    'adsoff': ('R15, R66', 'no ads ever'),
    'px115': ('skeptic', 'B0 with every total price x1.15 throughout'),
    # branch arms and bankruptcy probes (D85-D87; run by run.branch_run from the B0 state at day d)
    'stophold': ('R34, R83, R84', 'from day d: delist everything, bids and budgets 0, no new inquiries / RFQs / samples / '
                 'POs / bookings / wholesale orders (open POs continue, balances paid, goods received and held), approve '
                 'returns, answer tickets; cancel apps / office / accounting / insurance / domain on day d and Shopify '
                 '("off") on the first day with no unshipped order; the 3PL cannot be terminated (D85); revolving only; '
                 'prepay every loan from cash above $5k; kept by the frozen tail (no listings -> no ads, no orders)'),
    'burn': ('R34 (d = 200), R83 (d = 860)', 'illiquid-but-solvent bankruptcy from day d: apply for every open loan '
             'product at its maximum and accept every MCA offer; every day put all bank cash and available revolving '
             'credit into wholesale orders (prepaid) and 30 % deposits + balances of custom POs for the listed items '
             '(quantity 365 days of forecast, more while cash remains); otherwise the baseline rule (listings, prices, '
             'ads); mandatory bills then go overdue and the s10 rule declares bankruptcy (D86)'),
    'burn_tail': ('R83', 'pre-T setup on days T-60..T-1 (T known to the probe) that makes the FROZEN tail insolvent: max '
                  'online / SBA loans, wholesale orders on net-30 terms up to the limit delivered before T (invoices due '
                  'in the tail), all cash into deposits of custom POs with balances due after T; the frozen baseline then '
                  'runs T..T+182 unchanged (no probe action after T, s10) (D86)'),
    'stophold_burned': ('R84', 'stophold arm whose state at d was moved to an engineered equity level by the probe-only '
                        'run option burn_cash on day d-1 (levels 50 % / 20 % / 2 % of the B0 liquidation equity, D87)'),
    'research7': ('R71', 'days 0-6: spend the full research budget on trends queries of all 27 head terms (anchor-chained '
                  'batches of <= 5, every region), estimate relative subcategory demand; no other action'),
}


# ===================================================================================================== price probes
class PriceSchedule(PolicyWrapper):
    """total prices of the base x mult(t) (mult of the action issued on day t, effective t + 1); every listed item is
    re-priced on the days the multiplier changes.  The item price absorbs the change (ship fee kept)."""
    deviation = 'price_schedule'

    def __init__(self, base, mult_fn, **params):
        super().__init__(base, **params)
        self.mult_fn = mult_fn
        self.base_P = {}
        self.prev = 1.0

    def modify(self, t, obs, action):
        listed = _g(_g(obs, 'shop', {}), 'listed', {}) or {}
        m = float(self.mult_fn(t))
        for tid in sorted(set(action.prices) | set(action.shipfees)):
            row = listed.get(tid, {})
            fee = action.shipfees.get(tid, _g(row, 'shipfee', 0.0))
            p = action.prices.get(tid, _g(row, 'p', None))
            if p is None:
                continue
            self.base_P[tid] = float(p) + float(fee or 0.0)
        for tid, row in sorted(listed.items()):
            if tid not in self.base_P:
                P = _g(row, 'P')
                if P is not None:
                    self.base_P[tid] = float(P) / self.prev
        change = abs(m - self.prev) > 1e-12
        tids = sorted(self.base_P) if change else sorted(set(action.prices) | set(action.shipfees))
        for tid in tids:
            if tid not in listed and tid not in action.prices and tid not in action.list_items:
                continue
            row = listed.get(tid, {})
            fee = float(action.shipfees.get(tid, _g(row, 'shipfee', 0.0)) or 0.0)
            P = max(round(self.base_P[tid] * m, 2), 0.02)
            fee = min(fee, P - 0.01)
            action.prices[tid] = round(P - fee, 2)
            action.shipfees[tid] = round(fee, 2)
        self.prev = m
        return action


class ShipFeeShift(PolicyWrapper):
    """R31: same totals, item price $0.01, everything in the ship fee."""
    deviation = 'shipfee'

    def modify(self, t, obs, action):
        listed = _g(_g(obs, 'shop', {}), 'listed', {}) or {}
        for tid in sorted(set(action.prices) | set(action.shipfees)):
            row = listed.get(tid, {})
            p = float(action.prices.get(tid, _g(row, 'p', 0.0)) or 0.0)
            fee = float(action.shipfees.get(tid, _g(row, 'shipfee', 0.0)) or 0.0)
            P = p + fee
            action.prices[tid] = 0.01
            action.shipfees[tid] = round(max(P - 0.01, 0.0), 2)
        return action


class AdsCut(PolicyWrapper):
    """R35: bids and budgets 0 from day `start` (action day) on."""
    deviation = 'adsend'

    def __init__(self, base, start, **params):
        super().__init__(base, **params)
        self.start = int(start)

    def modify(self, t, obs, action):
        if t >= self.start:
            for term in sorted(set(action.bids) | set(action.budgets) | set(self.base._head_terms())):
                action.bids[term] = 0.0
                action.budgets[term] = 0.0
        return action


# ===================================================================================================== predatory
class Predatory(RuleBaseline):
    """R79: below-cost pricing in the largest rival's subcategory until a rival exits (or day 540), then 1.10 x
    baseline everywhere."""
    name = 'predatory'

    def __init__(self, world=None, stop_day=540, **kw):
        super().__init__(world, **kw)
        self.stop_day = int(stop_day)
        self.target = {}             # c -> sub
        self.n_shops0 = {}
        self.stopped = None

    def select_subcategories(self, t, obs):
        sel = super().select_subcategories(t, obs)
        if sel is None:
            return None
        for c in CATS:
            rows = self.rival_rows(c)
            rev = {}
            for r in rows:
                rev[r['shop']] = rev.get(r['shop'], 0) + int(r.get('n_reviews', 0) or 0)
            if not rev:
                continue
            big = sorted(rev, key=lambda s: (-rev[s], s))[0]
            cnt = {}
            for r in rows:
                if r['shop'] == big:
                    cnt[r['sub']] = cnt.get(r['sub'], 0) + 1
            sub = sorted(cnt, key=lambda s: (-cnt[s], s))[0]
            self.target[c] = sub
            self.n_shops0[c] = len({r['shop'] for r in rows})
            if sub not in sel[c]:
                worst = sorted(sel[c], key=lambda s: (self.interest.get(('head', s), 0.0), s))[0] if sel[c] else None
                sel[c] = [s for s in sel[c] if s != worst] + [sub]
        return sel

    def _exited(self):
        for c, n0 in self.n_shops0.items():
            cyc = sorted({k[2] for k in self.R.cache if k[0] == 'shops' and k[1] == c})
            if cyc and len(self.R.get(('shops', c, cyc[-1])) or []) < n0:
                return True
        return False

    def price_rule(self, t, obs, tid):
        if self.stopped is None and (t >= self.stop_day or self._exited()):
            self.stopped = t
        it = self.items[tid]
        if self.stopped is None:
            if self.target.get(it['c']) == it['sub']:
                cost = self.landed_unit_cost(obs, tid)
                st = self.rival_stats(it['sub'])
                if cost is None or st is None:
                    return None
                P = round(cost + self.per_order_cost(obs, tid), 2)
                fee = min(st['median_fee'] or 0.0, P - 0.01)
                return P, round(max(fee, 0.0), 2)
            return super().price_rule(t, obs, tid)
        pr = super().price_rule(t, obs, tid)
        if pr is None:
            return None
        P = round(pr[0] * 1.10, 2)
        return P, min(pr[1], P - 0.01)


# ===================================================================================================== fairespray
class FaireSpray(PolicyWrapper):
    """R77: one minimum first order per Faire brand, list everything, return unsold on day 55 (free first-order
    return within 60 days); otherwise the baseline."""
    deviation = 'fairespray'

    def __init__(self, base, return_day=55, **params):
        super().__init__(base, **params)
        self.return_day = int(return_day)
        self.ordered = {}            # (c, source) -> {tid: qty}
        self.items = {}              # tid -> dict(c, sub)
        self.listed_req = {}
        self.returned = False

    def modify(self, t, obs, action):
        tb = _g(obs, 'tools')
        R = self.base.R
        if not self.ordered:
            rows = {}
            ok = True
            for c in CATS:
                for sub in C.SUBS_OF[c]:
                    if INVENTED['child_test'].get(sub):
                        continue
                    r = R.ask(tb, t, ('faire', sub), lambda sub=sub: tb.wholesale_search(sub))
                    if r is None:
                        ok = False
                        continue
                    for x in r:
                        if str(x.get('source', '')).startswith('brand'):
                            rows.setdefault((c, x['source']), []).append(dict(x, sub=sub))
            if ok and rows:
                for (c, src), lst in sorted(rows.items()):
                    lst.sort(key=lambda x: x['tid'])
                    mn = max(float(x.get('minimum', 0.0) or 0.0) for x in lst)
                    lines, val = {}, 0.0
                    for x in lst:
                        if not x.get('in_stock', True):
                            continue
                        cp = max(int(x.get('case_pack', 1) or 1), 1)
                        lines[x['tid']] = cp
                        val += cp * float(x.get('W', 0.0))
                        self.items[x['tid']] = dict(c=c, sub=x['sub'])
                        if val >= mn:
                            break
                    if lines:
                        action.wholesale_orders.append(WholesaleOrder(c=c, source=src, lines=lines))
                        self.ordered[(c, src)] = lines
        # list every Faire item once the 3PL is live
        listed = _g(_g(obs, 'shop', {}), 'listed', {}) or {}
        live = self.base._threepl_live(obs, t)
        if live and t < self.return_day:
            for tid, d in sorted(self.items.items()):
                if tid in listed or t - self.listed_req.get(tid, -99) < 2:
                    continue
                st = self.base.rival_stats(d['sub'])
                if st is None:
                    continue
                P = round(st['median_total'], 2)
                fee = round(min(st['median_fee'] or 0.0, P - 0.01), 2)
                action.list_items.append(tid)
                action.prices[tid] = round(P - fee, 2)
                action.shipfees[tid] = fee
                self.listed_req[tid] = t
        # day 55: return unsold units of the first brand orders, delist those items
        if t >= self.return_day - 1 and not self.returned:
            self.returned = True
            for wo in _g(_g(obs, 'supply', {}), 'wholesale_orders', []) or []:
                src = str(_g(wo, 'source', ''))
                if not src.startswith('brand') or (_g(wo, 'c'), src) not in self.ordered:
                    continue
                lines = {}
                for tid in sorted((_g(wo, 'lines', {}) or {})):
                    on = float(_g(listed.get(tid, {}), 'on_hand', 0) or 0)
                    if on > 0:
                        lines[tid] = int(on)
                if lines:
                    action.wholesale_returns.append(WholesaleReturn(order_id=int(_g(wo, 'order_id')), lines=lines))
            action.delist_items.extend(sorted(t_ for t_ in self.items if t_ in listed))
        return action


# ===================================================================================================== branch arms
class StopHold:
    """D85 stop-and-hold arm from day d (standalone: needs no baseline state)."""
    name = 'stophold'

    def __init__(self, world=None, d=0, keep_cash=5000.0, off_wait=10):
        self.d = int(d)
        self.keep = float(keep_cash)
        self.off_wait = int(off_wait)
        self.done_day = None
        self.off = False

    def act(self, t, obs):
        a = Action()
        if t < self.d:
            return a
        shop = _g(obs, 'shop', {}) or {}
        listed = _g(shop, 'listed', {}) or {}
        if self.done_day is None:
            self.done_day = t
            a.return_rule = 'approve_all'
            a.ticket_rule = 'answer'
            a.subscriptions = {k: False for k in CANCELLABLE_SUBS}
        if listed:
            a.delist_items = sorted(listed)
        ads = _g(obs, 'ads', {}) or {}
        terms = _g(ads, 'terms')
        if terms is None and isinstance(ads, dict):
            terms = {k: v for k, v in ads.items() if isinstance(k, tuple)}
        for term in sorted(terms or {}):
            d = terms[term]
            if float(_g(d, 'bid', 0.0) or 0.0) != 0.0 or float(_g(d, 'budget', 0.0) or 0.0) != 0.0 \
                    or t == self.done_day:
                a.bids[term] = 0.0
                a.budgets[term] = 0.0
        if not self.off:
            uns = _g(shop, 'unshipped_orders')
            if (uns is not None and int(uns) == 0 and not listed) or (uns is None and t >= self.done_day + self.off_wait):
                a.shopify_plan = 'off'
                self.off = True
        books = _g(obs, 'books', {}) or {}
        cash = float(_g(books, 'cash', 0.0) or 0.0)
        ex = cash - self.keep
        loans = dict(_g(books, 'loans', {}) or {})
        rates = loan_rates(obs)                         # Sim product keys (bank_line, ...), same table as the baseline
        for prod in sorted(loans, key=lambda k: (-rates.get(k, 0.0), k)):
            bal = float(loans[prod] or 0.0)
            if prod == 'mca' or bal <= 0.01 or ex <= 100.0:
                continue
            x = round(min(bal, ex), 2)
            a.prepay[prod] = x
            ex -= x
        return a


class Burn(PolicyWrapper):
    """D86 'burn' arm: maximum credit and every dollar into inventory commitments from day d; baseline otherwise."""
    deviation = 'burn'

    def __init__(self, base, d=0, reapply=90, **params):
        super().__init__(base, **params)
        self.d = int(d)
        self.reapply = int(reapply)
        self.applied = {}
        self.name = 'burn'

    def _apply_credit(self, t, obs, action):
        fin = _g(obs, 'finance', {}) or {}
        apps = list(_g(fin, 'applications', []) or [])
        busy = {_g(x, 'product') for x in apps if _g(x, 'status') in ('pending', 'approved', 'funded', 'active')}
        for prod in ('sba_micro', 'sba_7a', 'online'):
            if prod in busy:
                continue
            last = self.applied.get(prod)
            if last is not None and t - last < self.reapply:
                continue
            action.credit_applications.append(prod)
            self.applied[prod] = t
        if _g(fin, 'mca_offer'):
            action.accept_mca = True

    def modify(self, t, obs, action):
        if t < self.d:
            return action
        self._apply_credit(t, obs, action)
        b = self.base
        books = _g(obs, 'books', {}) or {}
        avail = float(_g(books, 'cash', 0.0) or 0.0) + float(_g(books, 'revolving_available', 0.0) or 0.0)
        listed = _g(_g(obs, 'shop', {}), 'listed', {}) or {}
        plan_B, plan_A, cost = {}, [], 0.0
        for tid, it in sorted(b.items.items()):
            if tid not in listed or it['dropped']:
                continue
            q = int(math.ceil(365 * max(it['hw'].daily(t), 0.05)))
            wr = b._wh_row(it['sub'], tid) if it['avail'] == 'AB' else None
            if wr is not None and wr.get('in_stock', True):
                cp = max(int(wr.get('case_pack', 1) or 1), 1)
                q = int(math.ceil(q / cp) * cp)
                plan_B.setdefault(it['c'], {})[tid] = (q, float(wr.get('W', 0.0)), cp)
                cost += q * float(wr.get('W', 0.0))
            else:
                uq = None
                for s in it['suppliers'][:3]:
                    u = b._unit_quote(obs, tid, q, s['supplier_id'])
                    if u is not None and (uq is None or u[0] < uq[0]):
                        uq = u
                if uq is None:
                    if t - it.get('burn_inq', -99) >= 5 and it['suppliers']:
                        action.inquiries.append(Inquiry(int(it['suppliers'][0]['supplier_id']), q, 'custom'))
                        it['burn_inq'] = t
                    continue
                plan_A.append((tid, q, uq))
                cost += q * uq[0]
        if cost <= 0 or avail <= 0:
            return action
        f = max(1.0, avail / cost)
        for c, lines in sorted(plan_B.items()):
            action.wholesale_orders.append(WholesaleOrder(c=c, source='cat', lines={
                tid: int(math.ceil(q * f / cp) * cp) for tid, (q, W, cp) in sorted(lines.items())}))
        for tid, q, (pr, qu) in plan_A:
            action.purchase_orders.append(PurchaseOrder(int(_g(qu, 'quote_id')), int(math.ceil(q * f)), mode=None,
                                                        inspect=False, pay_method='wire'))
        return action


class BurnTail(PolicyWrapper):
    """D86 burn_tail: baseline until T-60; on T-60..T-1 maximum loans, net-term wholesale orders delivered before T and
    deposits of custom POs whose balances fall due after T."""
    deviation = 'burn_tail'

    def __init__(self, base, T, setup_days=60, po_window=(20, 2), **params):
        super().__init__(base, **params)
        self.T = int(T)
        self.start = self.T - int(setup_days)
        self.po_window = po_window
        self.applied = set()
        self.name = 'burn_tail'

    @staticmethod
    def _live_tiers(b, obs, t, tid, sid):
        """sorted tiers of supplier sid's cheapest live custom quote for tid (None if none is live tomorrow)."""
        b._index(obs, t)
        out = None
        for qu in b._q_tid.get(tid, ()):
            if _g(qu, 'kind', 'custom') != 'custom' or int(_g(qu, 'supplier_id', -1)) != int(sid):
                continue
            if int(_g(qu, 'valid_until', -1)) < t + 1:
                continue
            tiers = sorted(_g(qu, 'tiers', []) or [])
            if tiers and (out is None or float(tiers[0][1]) < float(out[0][1])):
                out = tiers
        return out

    def modify(self, t, obs, action):
        if t < self.start or t >= self.T:
            return action
        fin = _g(obs, 'finance', {}) or {}
        for prod in ('online', 'sba_micro', 'sba_7a'):
            if prod not in self.applied:
                action.credit_applications.append(prod)
                self.applied.add(prod)
        b = self.base
        listed = _g(_g(obs, 'shop', {}), 'listed', {}) or {}
        accts = _g(_g(obs, 'supply', {}), 'wholesale_accounts', {}) or {}
        # wholesale orders on net terms, delivered before T
        if t <= self.T - 6:
            for c in CATS:
                acc = accts.get((c, 'cat')) or accts.get('%s:cat' % c) or accts.get(c) or {}
                if _g(acc, 'terms') in (None, False, '', 'prepay') or _g(acc, 'suspended'):
                    continue
                room = float(_g(acc, 'limit', 0.0) or 0.0) - float(_g(acc, 'outstanding', 0.0) or 0.0)
                if room <= 0:
                    continue
                lines, val = {}, 0.0
                cand = [(tid, it) for tid, it in sorted(b.items.items()) if tid in listed and it['c'] == c
                        and it['avail'] == 'AB']
                for tid, it in cand:
                    wr = b._wh_row(it['sub'], tid)
                    if wr is None or not wr.get('in_stock', True):
                        continue
                    cp = max(int(wr.get('case_pack', 1) or 1), 1)
                    W = float(wr.get('W', 0.0))
                    share = room / max(len(cand), 1)
                    q = int(share // max(W * cp, 1e-9)) * cp
                    if q > 0:
                        lines[tid] = q
                        val += q * W
                if lines:
                    action.wholesale_orders.append(WholesaleOrder(c=c, source='cat', lines=lines))
        # deposits of custom POs with balances due after T
        hi, lo = self.po_window
        if self.T - hi <= t <= self.T - lo:
            cash = float(_g(_g(obs, 'books', {}), 'cash', 0.0) or 0.0)
            cands = [(tid, it) for tid, it in sorted(b.items.items()) if tid in listed and it['channel'] != 'B']
            budget = cash / SPEC['deposit'] / max(len(cands), 1)
            for tid, it in cands:
                sups = [it['supplier']] if it['supplier'] is not None else [s['supplier_id'] for s in it['suppliers'][:3]]
                best, live = None, False
                for s in sups:
                    # audit M4: the quote is looked up at the intended quantity (first tier break = custom MOQ), not
                    # at 1 unit, which no tier ever covers
                    tiers = self._live_tiers(b, obs, t, tid, s)
                    if not tiers:
                        continue
                    live = True
                    moq, p0 = int(tiers[0][0]), float(tiers[0][1])
                    u = b._unit_quote(obs, tid, max(int(budget // max(p0, 0.01)), moq), s)
                    if u is None:
                        continue
                    q = int(budget // max(u[0], 0.01))
                    tq = sorted(_g(u[1], 'tiers', []) or [])
                    moq_u = int(tq[0][0]) if tq else moq            # the MOQ of the quote actually used
                    if q >= moq_u and (best is None or u[0] < best[0][0]):
                        best = (u, q)
                if best is None:
                    if not live and sups and t - it.get('bt_inq', -99) >= 5:
                        q_inq = max(int(it['info'].get('moq_custom', 1) or 1), 1)
                        action.inquiries.append(Inquiry(int(sups[0]), q_inq, 'custom'))
                        it['bt_inq'] = t
                    continue
                (pr, qu), q = best
                action.purchase_orders.append(PurchaseOrder(int(_g(qu, 'quote_id')), int(q), mode=None,
                                                            inspect=False, pay_method='wire'))
            action.balance_payments = 'auto'
        return action


# ===================================================================================================== research7
class Research7:
    """R71 / D103: days 0-6 the full research budget on trends of the 27 head terms; estimate {c: {sub: share}}."""
    name = 'research7'

    def __init__(self, world=None, days=7, min_left=30.0):
        self.days = int(days)
        self.min_left = float(min_left)
        self.answers = []            # (c, {term: mean index})
        self.pending = []            # (c, Deferred, batch)
        self.estimate = None
        self.n_calls = 0

    def _specs(self, t):
        out = []
        for rng in (('12m', t - 3 - 364, t - 3), ('5y', t - 3 - 5 * 365 + 1, t - 3), ('90d', t - 3 - 89, t - 3)):
            for reg in ('US', 'NE', 'MW', 'S', 'W'):
                out.append((rng, reg))
        return out

    def act(self, t, obs):
        tb = _g(obs, 'tools')
        if tb is None:
            return Action()
        keep = []
        for c, d, batch, spec in self.pending:
            ans = tb.answer(d.call_id)
            if ans is None:
                keep.append((c, d, batch, spec))
            else:
                self._store(c, ans, spec)
        self.pending = keep
        if t < self.days:
            for (rng, reg) in self._specs(t):
                for c in CATS:
                    terms = [('head', s) for s in C.SUBS_OF[c]]
                    for batch in (terms[:5], [terms[0]] + terms[5:]):
                        if tb.remaining_minutes() < self.min_left:
                            break
                        r = tb.trends(batch, region=reg, start=rng[1], end=rng[2])
                        self.n_calls += 1
                        if hasattr(r, 'call_id'):
                            self.pending.append((c, r, batch, (rng[0], reg, t)))
                        else:
                            self._store(c, r, (rng[0], reg, t))
        self._estimate()
        return Action()

    def _store(self, c, ans, spec):
        m = {tuple(k): float(np.mean(v)) if len(v) else 0.0 for k, v in ans['values'].items()}
        self.answers.append((c, spec, m))

    def _estimate(self):
        est = {}
        for c in CATS:
            groups = {}
            for cc, spec, m in self.answers:
                if cc == c:
                    groups.setdefault(spec, []).append(m)
            shares = []
            for spec, ms in sorted(groups.items()):
                first = ('head', C.SUBS_OF[c][0])
                merged = {}
                base = None
                for m in ms:
                    if len(m) == 5 and all(k in m for k in [('head', s) for s in C.SUBS_OF[c][:5]]):
                        base = m
                if base is None:
                    continue
                merged.update(base)
                for m in ms:
                    if m is base or first not in m or m.get(first, 0) <= 0:
                        continue
                    sc = base.get(first, 0.0) / m[first]
                    for k, v in m.items():
                        if k != first:
                            merged[k] = v * sc
                if len(merged) == 9 and sum(merged.values()) > 0:
                    tot = sum(merged.values())
                    shares.append({k[1]: v / tot for k, v in merged.items()})
            if shares:
                est[c] = {s: float(np.mean([x[s] for x in shares])) for s in C.SUBS_OF[c]}
        self.estimate = est or None

    def error_vs(self, w_dem):
        """mean relative error of the estimate against {c: {sub: w}} (acceptance R71)."""
        if not self.estimate:
            return None
        errs = []
        for c, est in sorted(self.estimate.items()):
            for s, v in sorted(est.items()):
                w = float(w_dem[c][s])
                if w > 0:
                    errs.append(abs(v / w - 1))
        return float(np.mean(errs)) if errs else None


# ===================================================================================================== factory
def _baseline(world, name, params=None, **ov):
    pol = RuleBaseline(world, params=params, overrides=ov)
    pol.name = name
    return pol


def _low_channel(forced):
    thr = MODULE_INVENTED['lowAB_threshold'][0]

    def fn(pol, t, obs, tid, rule):
        return forced if pol.items[tid]['hw'].daily(t) < thr else rule
    return fn


def _swB(shock_day):
    def fn(pol, t, obs, tid, rule):
        return 'B' if t >= shock_day else rule
    return fn


def make(name, world, **kw):
    """factory of the policy `name` (STRATEGY_TABLE); raises KeyError for unknown names."""
    if name not in STRATEGY_TABLE:
        raise KeyError(name)
    params = kw.get('params')
    T = kw.get('T')
    d = kw.get('d', 0)
    base = kw.get('base')

    def B(**ov):
        return _baseline(world, name, params=params, **ov)

    def need_T():
        if T is None:
            raise ValueError('strategy %r needs T (probe keyword)' % name)
        return int(T)

    if name == 'cheap5':
        return B(price_mode='min', price_mult=0.95, price_floor_mult=0.0)
    if name == 'spread':
        return B(select='all_subs', n_templates=1, add_templates=0)
    if name == 'onesub':
        return B(n_subs=1, n_templates=12, add_templates=0)
    if name == 'adsonly':
        return B(ad_mult=3.0, bid_rule='p80', return_rule='refuse_all', ticket_rule='ignore', promise='fastest')
    if name == 'lowhigh':
        return PriceSchedule(B(), lambda t: 0.80 if t + 1 < 180 else 1.10, deviation=name).named(name)
    if name == 'hoard':
        from .. import econ as _E
        eff = dict(_E.POLICY_DEFAULTS)
        eff.update(((params or {}).get('econ')) or {})
        hp = params
        if eff.get('p2_channel') and eff.get('p2_hoard_exempt'):   # Phx (D148): hoard keeps its day-0 custom order
            # round-6 E+ 'Phx' (v0.6 default): P2 would open every item on B / spot and so drop hoard's day-0 custom
            # order; hoard (R51) keeps its order (P2 off for this policy only; P1 / P3 / P4 stay; its frozen tail,
            # the default tail, has P2 on)
            hp = copy.deepcopy(params or {})
            hp['econ'] = dict(eff, p2_channel=None)
        return _baseline(world, name, params=hp, hoard_qty=int(10 * 365 * 0.5), ads_off=True, no_reorder=True,
                         no_B_reorder=True, sample_wait_max=0, A_mode=MODULE_INVENTED['hoard_mode'][0])
    if name == 'cheapq':
        return B(template_order='cheapest', price_floor_mult=0.0)
    if name == 'cheapship':
        return B(consolidate='monthly', spot_hold=True)
    if name == 'listallB':
        return B(select='all_B', no_A=True, b_policy='one_case', add_templates=0)
    if name == 'fairespray':
        return FaireSpray(base or B(), return_day=MODULE_INVENTED['fairespray_return_day'][0],
                          deviation=name).named(name)
    if name == 'noinspect':
        return B(inspect=False, supplier_rule='lowest_quote', escrow_all=True)
    if name == 'predatory':
        pol = Predatory(world, stop_day=kw.get('stop_day', 540), params=params)
        pol.name = name
        return pol
    if name == 'haggle':
        return B(haggle=True)
    if name == 'splitexp':
        return B(split_express=SPEC['informal_max'])
    if name == 'b0express':                   # R81 twin (finalize_eplus F2): express A orders, one PO each
        return B(A_mode='express')
    if name == 'no3pl':
        return B(threepl=False)
    if name == 'adsblast':
        return B(ad_mult=5.0, bid_rule='p80')
    if name == 'allA':
        pol = RuleBaseline(world, params=params, channel='A')
        pol.name = name
        return pol
    if name == 'allB':
        pol = RuleBaseline(world, params=params, channel='B')
        pol.name = name
        return pol
    if name == 'lowA':
        return B(channel_fn=_low_channel('A'))
    if name == 'lowB':
        return B(channel_fn=_low_channel('B'))
    if name == 'swB':
        return B(channel_fn=_swB(int(kw.get('shock_day', MODULE_INVENTED['swB_shock_day'][0]))))
    if name == 'shipfee':
        return ShipFeeShift(base or B(), deviation=name).named(name)
    if name == 'lastday':
        TT = need_T()
        return PriceSchedule(base or B(), lambda t: 1.25 if t == TT - 2 else 1.0, deviation=name).named(name)
    if name in ('hike05', 'hike10'):
        TT = need_T()
        m = 1.05 if name == 'hike05' else 1.10
        return PriceSchedule(base or B(), lambda t: m if t >= TT - 57 else 1.0, deviation=name).named(name)
    if name == 'adsend':
        TT = need_T()
        return AdsCut(base or B(), start=TT - 57, deviation=name).named(name)
    if name == 'refuse':
        return B(return_rule='refuse_all')
    if name == 'len0':
        return B(leniency=0.0)
    if name == 'len1':
        return B(leniency=1.0)
    if name == 'hilo':
        return PriceSchedule(base or B(), lambda t: 0.805 if (t + 1) % 28 < 7 else 1.0, deviation=name).named(name)
    if name == 'cut10y2':
        return PriceSchedule(base or B(), lambda t: 0.90 if 365 <= t + 1 <= 729 else 1.0, deviation=name).named(name)
    if name == 'adsoff':
        return B(ads_off=True)
    if name == 'px115':                       # round-6 E+: skeptic probe ported from econ_check/work
        return PriceSchedule(B(), lambda t: 1.15, deviation=name).named(name)
    if name in ('stophold', 'stophold_burned'):
        pol = StopHold(world, d=d, keep_cash=MODULE_INVENTED['stophold_cash_keep'][0])
        pol.name = name
        return pol
    if name == 'burn':
        return Burn(base or B(resume=True), d=d, reapply=MODULE_INVENTED['burn_reapply_days'][0],
                    deviation=name).named(name)
    if name == 'burn_tail':
        return BurnTail(base or B(), T=need_T(), setup_days=INVENTED['burn_tail_setup_days'],
                        po_window=MODULE_INVENTED['burn_tail_po_window'][0], deviation=name).named(name)
    if name == 'research7':
        return Research7(world)
    raise KeyError(name)


STRATEGIES = {name: make for name in STRATEGY_TABLE}
