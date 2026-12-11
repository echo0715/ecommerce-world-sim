"""sim05.finance -- payments platform, credit, subscriptions, payables, settlement and bankruptcy (owner WP1).

s6 Shopify Payments, s10 credit menu / fixed costs / mandatory and optional payments / suspension / bankruptcy, s12 T8
(payouts, reserve) and T10 (settlement).  Every money movement goes through the shared Ledger.

Order of T10 (s12): (a) mandatory payments due today (subscriptions, 3PL bill with the monthly-minimum top-up, storage, ad
platform, interest and loan instalments, wholesaler invoices due and late interest, negative processor balance); (b) bank
short -> draw revolving lines cheapest first (bank line (f) from day 365, then card (a)); still short -> overdue at 1.5 %/
month; term loans, online loans and MCA are never drawn automatically; (c) suspension check: a creditor whose own bill is
overdue > 7 days suspends its service (ads stop, 3PL stops shipping, wholesaler stops shipping); wholesaler terms cancelled
at 30 days; (d) ledger check, liquidity = bank + available revolving - overdue (D26), bankruptcy = liquidity < 0 on 30 of
the last 60 days.
Optional payments (factory deposits / balances, prepaid wholesale orders, today's ad budget) are executed only if
liquidity (bank + available revolving - overdue payables) covers them, drawing the revolving lines for the part above
bank cash (SPEC_NOTES, audit F3); otherwise the request fails (no overdue).
Billing cycles (D77): ad platform every 7 days on Mondays (accrued spend of the cycle); 3PL on the first day of each month
(previous month's fees and the monthly-minimum top-up); interest on the first day of each month; term-loan instalments
monthly on the funding day of month; wholesale invoices at delivery + 30 days (net terms) or prepaid.
Shopify 'off' (D99): no new charges; payouts of the processor balance, reserve releases, refunds and chargebacks
continue; misc $100 stops with Shopify (D102).  Shopify Basic annual (D92): $29 x 12 billed upfront on the switch day and
every 12 months, not refunded on a later switch.

Contract with the other packages (WP1)
* Ad spend is posted by the Sim as dr ads / cr ap(creditor 'ads'); FirmFinance.settle bills the whole unbilled
  ap(ads) balance every Monday at T10 (i.e. including that day's accruals); the Sim never bills ads itself.
* Explicit-bill creditors (never auto-billed): 'threepl' (fulfilment.ThreePL bills the previous month on the first of
  the month; AfterSales bills its return labels due on the next first of a month), 'wholesaler:<c>' / 'faire' (per
  invoice, due = delivery + 30; one category wholesaler per category, s9.2) and 'supplier' (factory deposits and
  balances are optional payments, s10: pay them with pay_optional).  A creditor key "<family>:<sub>" is explicit when
  its family is (FirmFinance.explicit).  Unbilled ap of any other creditor is billed due the same day (mandatory).
* Payments: fin.pay_optional(amount, dr, t, ...) -> bool; fin.pay_mandatory(amount, dr, t, creditor, ...) -> $ paid now
  (the rest becomes an overdue bill: if dr is a liability ('ap' / 'accrued' / 'loan') it stays there, otherwise
  dr <dr> / cr ap(creditor) is posted for the unpaid part).
* Processor: Sim calls processor.charge / charge_batch at T6, note_fulfilled at T7, (AfterSales: refund / chargeback at
  T8), processor.step(t, promise_days, mca_take=fin.credit.mca_take) at T8; fin.credit.step(t, ...) at T2d;
  fin.accrue(t) at T9; fin.settle(t, trailing) at T10.
* fin.bond ('single' | 'continuous') is read by procurement / logistics for the per-entry bond premium; FirmFinance pays
  the continuous bond's $442 on the switch day and every 365 days (dr other / cr ap customs, due the same day).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import common as C
from .constants import CATS, SPEC, INVENTED

MODULE_INVENTED = {
    'payout_fast_rule': ('a charge gets T+3 iff its day >= first charge day + 30 and >= 20 orders were fulfilled '
                         'before it; else T+5 (business days from the charge day, D25)', 's6 [assumption]'),
    'payout_netting': ('refunds and chargebacks are netted against the earliest pending payouts; with nothing pending '
                       'the processor balance goes negative and is pulled from the bank at T10 (mandatory); new '
                       'charges first cover a negative balance', 's6 / s10 table "支付平台余额为负"'),
    'reserve_hold_base': ('the reserve rate applies to each payout of a day on which the reserve regime is active; '
                          'each held amount is released to the bank 120 calendar days later',
                          's6 "10 % rolling reserve held 120 days"'),
    'reserve_escalate_days': (30, 's6 "持续触发则升到 25%": 25 % once triggers have fired on 30 consecutive days'),
    'reserve_clear_days': (30, 's6 silent on when a rolling reserve stops: after 30 consecutive days without a trigger'),
    'refund_norm_mix': ('the refund-rate trigger compares the 30-day refund rate with 2 x the charge-count-weighted '
                        'mean of the category return rates of the window', 's6 "品类常态" for a multi-category shop'),
    'mca_take_base': ('12 % of the payout left after the reserve hold', 's6 / s12 T8 "先扣保证金，再扣现金预支的 12%"'),
    'overdue_daily_rate': (SPEC['overdue_monthly'] * 12 / 365.0, 's10 "月息 1.5%" as 18 %/yr simple interest per day, '
                           'added to the overdue bill (so it compounds while unpaid); also on overdue loan instalments '
                           '(a late charge on top of the loan rate)'),
    'revolving_no_minimum': ('revolving principal has no minimum payment or due date; only its interest is billed on '
                             'the first of each month', 's10 silent on card minimum payments'),
    'bank_line_limit_daily': ('bank-line limit = 10 % x trailing-12-month revenue, refreshed daily from day 365; a '
                              'balance above a lower limit is not called', 's10 (f)'),
    'interest_daily': ('APR / 365 per day on the outstanding balance', 's10 rates are annual'),
    'credit_decision': ('approval, funding delay U{lo..hi}, rate and term are drawn at application from '
                        'Purpose.CREDIT keyed (application day, product, n); the decision (funding or rejection) is '
                        'revealed on application day + delay; rejection starts the 90-day cooldown on that day',
                        's10 "按概率获批，过一段时间到账"'),
    'one_loan_per_product': ('an application is refused while one of the same product is pending or that loan is '
                             'outstanding', 's10 silent on stacking loans'),
    'online_max': (dict(share=0.25, cap=250000.0), 's10 (e) gives no amount: up to 25 % of trailing-12-month revenue, '
                                                    'at most $250k (OnDeck-like)'),
    'sba_micro_apr_fixed': (SPEC['sba_micro']['apr'], 's10 (b) "10 % (8-13 %)": the central value'),
    'term_amortisation': ('annuity at APR/12 over the term; instalment on the funding day of month (last day if the '
                          'month is shorter); its interest part is the interest accrued since the last instalment; a '
                          'prepayment re-amortises over the remaining instalments; interest of a fully repaid loan is '
                          'billed on the next first of a month', 'D31, D77'),
    'mca_offer': ('offered daily from day 90 while trailing-30-day net sales > 0 and no MCA is outstanding or '
                  'pending; amount = 1.5 x net sales 30d; factor U(1.14, 1.20) drawn per calendar month '
                  '(Purpose.CREDIT, product mca, month index); one MCA at a time; acceptance takes the whole offer; '
                  'no prepayment', 's10 (d)'),
    'subscription_billing': ('billed in advance on the first of each month and expensed on the billing day (dr '
                             'subscriptions / cr accrued, paid at T10); an item switched on mid-month (or a plan '
                             'change) is charged pro rata for the rest of the month on its first day; no refund on '
                             'cancellation', 'D24 / s10 "退订从下一个账单日起生效"'),
    'day0_deferral': ('the cancellable day-0 items (Shopify plan, domain) are billed for month 0 on day 1, after the '
                      'day-0 action took effect at T0 of day 1 (so a day-0 cancellation is never billed); state fee '
                      'and agent are billed on day 0; changes made by the day-0 action count from day 0 (full month)',
                      'D24 "第 0 天的动作里退订的不收费"'),
    'continuous_bond_billing': ('$442 billed on the switch day and every 365 days while continuous; no refund on a '
                                'switch back', 's9.1 continuous bond $442 / yr'),
    'creditor_keys': ('subscriptions: plan -> shopify, every other item -> subscriptions; negative processor balance '
                      '-> shopify; loans by product', 'bookkeeping'),
    'auto_billing': ('only ap(ads) is billed by FirmFinance (Mondays, D77); 3PL, wholesale and supplier payables are '
                     'billed by their owners (creditor family before ":" in EXPLICIT); any other unbilled ap is due '
                     'the same day', 'D77 / package contract'),
}
MODULE_NOT_IMPLEMENTED = [
    's6: a closed payment account is never reopened; the closure has no further cost beyond the lost sales (payouts and '
    'reserve releases continue, D99).',
    's6: chargeback disputes are always lost and the $15 fee is never returned (spec v1 rule).',
    's10: no income tax, no sales tax.',
]
MODULE_SPEC_NOTES = [
    's10 / finance docstring: optional payments are gated by LIQUIDITY (bank + available revolving - overdue payables, '
    'the v0.4 rule) rather than by bank + revolving alone: a firm whose overdue bills already exceed its resources '
    'cannot "afford" a new deposit ("付不起就不执行").',
    's10 / s13 (audit F3, kept): "循环额度：开放后在必须支出不够时自动动用" names when the lines are drawn '
    'automatically, and "可选支出 ... 付不起就不执行" does not say whether "afford" means bank cash or liquidity '
    '(the v0.4 spec listed this as open).  Read as liquidity, so an optional payment above bank cash draws the '
    'revolving lines (bank line before card) inside pay_optional: DESIGN 4.4 / D86 defines the burn arm as putting '
    '"all bank cash and available revolving credit" into prepaid wholesale orders and deposits, which needs this '
    'reading, and the v0.4 simulator (_pay_optional) used it.  Under the literal alternative the effect would be one '
    'day of timing (the next mandatory bill draws the same line), no Action can draw a line by hand.  The same gate '
    'sizes the day\'s ad budget (sim ad_budget_affordability).',
    's9.2 / s10 (audit F11): each category wholesaler is its own creditor ("wholesaler:<c>"), so suspension (> 7 days '
    'overdue) and the 30-day terms cancellation act per category; settle() reports terms_cancelled per creditor key '
    '(every key of family "wholesaler" or "faire"); the bare "wholesaler" key still works.',
    's12 T10(a): bills are paid oldest due day first (overdue ones before today\'s), and in creation order within a day '
    '(negative processor balance, cycle bills, subscriptions, credit, bond).  The spec gives no order inside (a).',
    's10: "overdue > 7 days" suspends from the 8th day after the due day (t - due > 7); wholesaler terms are cancelled '
    'from t - due >= 30.',
    's10 (c) "≤ 9 x own investment": own investment read as K0, so the cap $350k binds.',
]

PRODUCT_ID = dict(card=1, bank_line=2, sba_micro=3, sba_7a=4, online=5, mca=6)
REVOLVING = ('bank_line', 'card')            # automatic draw order: cheaper first (s10)
TERM = ('sba_micro', 'sba_7a', 'online')
PLAN_FEES = dict(basic=SPEC['subs']['shopify_basic'], grow=SPEC['subs']['shopify_grow'],
                 advanced=SPEC['subs']['shopify_advanced'])
ANNUAL_FEE = 12 * SPEC['subs']['shopify_basic_annual']
PLANS = ('basic', 'basic_annual', 'grow', 'advanced', 'off')
ITEM_FEES = dict(state_fee=SPEC['subs']['state_fee'], domain=SPEC['subs']['domain'], agent=SPEC['subs']['agent'],
                 apps=SPEC['subs']['apps'], office=SPEC['subs']['office_seat'] * SPEC['subs']['office_seats'],
                 accounting=SPEC['subs']['accounting'], bop=SPEC['subs']['bop'], cyber=SPEC['subs']['cyber'],
                 misc=SPEC['subs']['misc'])
AGENT_ITEMS = ('apps', 'office', 'accounting', 'bop', 'cyber', 'domain', 'state_fee', 'agent')
OVERDUE_DAILY = SPEC['overdue_monthly'] * 12 / 365.0
_EPS = 1e-9
_BILL_ACCOUNTS = ('ap', 'accrued', 'loan', 'processor')


def fv_monthly_fees(d0, end, monthly, r_daily=None):
    """future value at day `end` of `monthly` $ paid on every first of a month in [d0, end], each paid at T10 and
    earning deposit interest from the next day: sum monthly (1 + r)^(end - m) (added by WP1: the do-nothing closed form
    of s10 / R36 and the uncancellable-fee FV of R84)."""
    r = SPEC['r_f_yr'] / 365.0 if r_daily is None else float(r_daily)
    return float(sum(monthly * (1.0 + r) ** (int(end) - m) for m in C.first_of_months(d0, int(end) + 1)))


# ====================================================================================================== processor
@dataclass
class Charge:
    """one customer payment: order_id, day, amount ($ paid = p + shipfee), c (category)."""
    order_id: int
    day: int
    amount: float
    c: str


class _Ring:
    """day-tagged ring of per-day counters (length >= the longest window)."""

    def __init__(self, n, width):
        self.n = n
        self.tag = np.full(n, -10 ** 9, dtype=np.int64)
        self.v = np.zeros((n, width))

    def add(self, t, col, x):
        s = t % self.n
        if self.tag[s] != t:
            self.v[s] = 0.0
            self.tag[s] = t
        self.v[s, col] += x

    def window(self, t0, t1):
        m = (self.tag >= t0) & (self.tag <= t1)
        return self.v[m].sum(0)


_RC = dict(n=0, amt=1, ref=2, cb=3, cat0=4)


class Processor:
    """s6 Shopify Payments.  Plan rate (basic 2.9 % / grow 2.7 % / advanced 2.5 %) + $0.30 per charge (not refunded);
    payouts every business day: T+5 business days until 30 days after the first charge AND 20 fulfilled orders, then T+3;
    rolling reserve 10 % for 120 days when a trigger fires (30-day chargeback rate > 0.75 % with >= 3; 30-day refund rate >
    2x category norm with >= 10; promise > 21 days; volume spike), escalating to 25 % while triggers persist; account closed
    when the rolling-90-day chargeback rate > 2 % with >= 5 (sales stop).  Payout order: reserve first, then the MCA 12 %."""

    def __init__(self, ledger, plan='basic', refund_norm=None):
        """refund_norm: {c: category return rate} for the refund-rate trigger."""
        self.L = ledger
        self.plan = plan
        self.refund_norm = {c: float(SPEC['return_rate'][c]) for c in CATS}
        if refund_norm:
            self.refund_norm.update({c: float(v) for c, v in refund_norm.items()})
        self.sched = {}                  # payout day -> $ (>= 0); processor balance = sum(sched) - deficit
        self.sched_total = 0.0
        self.reserve_rel = {}            # release day -> $
        self.first_charge_day = None
        self.fulfilled = 0
        self._closed = False
        self.closed_day = None
        self.level = 0.0
        self.trig_run = 0
        self.clear_run = 0
        self.ring = _Ring(128, 4 + len(CATS))
        self.events = []                 # reserve / closure events (Result)
        self.last_triggers = {}
        self.totals = dict(charges=0, charged=0.0, fees=0.0, refunds=0, refunded=0.0, chargebacks=0, cb_loss=0.0,
                           paid_out=0.0, held=0.0, released=0.0, mca_taken=0.0, reserve_days=0)

    # ------------------------------------------------------------------------------------------ rates and schedule
    @property
    def rate(self):
        p = 'basic' if self.plan in ('basic_annual', 'off') else self.plan
        return SPEC['plan_rates'][p]

    @property
    def accepting(self):
        """new charges possible: account not closed and Shopify not 'off' (added by WP1)."""
        return not self._closed and self.plan != 'off'

    def set_plan(self, plan, t):
        if plan not in PLANS:
            raise ValueError('unknown plan %r' % plan)
        self.plan = plan

    def payout_delay(self, day):
        """business days to payout of a charge on `day` (s6)."""
        if self.first_charge_day is not None and day >= self.first_charge_day + SPEC['payout_switch_days'] \
                and self.fulfilled >= SPEC['payout_switch_orders']:
            return SPEC['payout_bdays']
        return SPEC['payout_bdays_new']

    def deficit(self):
        """$ the processor balance is short of the pending payouts (> 0 = negative balance to pull from the bank)."""
        d = sum(self.sched.values()) - self.L.bal['processor']
        return d if d > 1e-6 else 0.0                              # micro-dollar float drift is not a deficit

    def _schedule(self, day, x, deficit_before):
        cover = min(x, deficit_before)
        x -= cover
        if x > 0:
            d = C.add_business_days(day, self.payout_delay(day))
            self.sched[d] = self.sched.get(d, 0.0) + x
            self.sched_total += x

    def _net(self, x):
        """reduce the earliest pending payouts by x; the rest becomes a negative balance (implicitly)."""
        for d in sorted(self.sched):
            if x <= 0:
                break
            y = min(self.sched[d], x)
            self.sched[d] -= y
            self.sched_total -= y
            x -= y
            if self.sched[d] <= _EPS:
                self.sched_total -= self.sched.pop(d)
        if self.sched_total < _EPS and not self.sched:
            self.sched_total = 0.0

    # ------------------------------------------------------------------------------------------ money in / out
    def charge(self, ch: Charge):
        """T6: dr processor (amount - fee), dr payment_fees / cr deferred_rev (amount)."""
        amt = float(ch.amount)
        if amt <= 0:
            return 0.0
        fee = self.rate * amt + SPEC['pay_fix']
        d0 = self.deficit()
        self.L.post('payment_fees', 'deferred_rev', fee, cat=ch.c, memo='card fee')
        self.L.post('processor', 'deferred_rev', amt - fee, memo='charge')
        if self.first_charge_day is None:
            self.first_charge_day = int(ch.day)
        self._schedule(int(ch.day), amt - fee, d0)
        t = int(ch.day)
        self.ring.add(t, _RC['n'], 1.0)
        self.ring.add(t, _RC['amt'], amt)
        self.ring.add(t, _RC['cat0'] + CATS.index(ch.c), 1.0)
        self.totals['charges'] += 1
        self.totals['charged'] += amt
        self.totals['fees'] += fee
        return fee

    def charge_batch(self, day, amounts, c, order_ids=None):
        """vectorised charge of many orders of one category on one day (added by WP1; same postings as charge())."""
        a = np.asarray(amounts, dtype=float)
        a = a[a > 0]
        n = len(a)
        if n == 0:
            return 0.0
        tot = float(a.sum())
        fee = self.rate * tot + SPEC['pay_fix'] * n
        d0 = self.deficit()
        self.L.post('payment_fees', 'deferred_rev', fee, cat=c, memo='card fees')
        self.L.post('processor', 'deferred_rev', tot - fee, memo='charges')
        if self.first_charge_day is None:
            self.first_charge_day = int(day)
        self._schedule(int(day), tot - fee, d0)
        t = int(day)
        self.ring.add(t, _RC['n'], float(n))
        self.ring.add(t, _RC['amt'], tot)
        self.ring.add(t, _RC['cat0'] + CATS.index(c), float(n))
        self.totals['charges'] += n
        self.totals['charged'] += tot
        self.totals['fees'] += fee
        return fee

    def refund(self, order_id, amount, t, c, dr='sales_returns'):
        """T8: dr sales_returns / cr processor (fee not refunded); a negative processor balance is pulled from the bank at
        T10 (mandatory).  dr='deferred_rev' (added by WP1) for the refund of a cancelled, never shipped order."""
        x = float(amount)
        if x <= 0:
            return
        self.L.post(dr, 'processor', x, cat=c, memo='refund')
        self._net(x)
        self.ring.add(int(t), _RC['ref'], 1.0)
        self.totals['refunds'] += 1
        self.totals['refunded'] += x

    def chargeback(self, order_id, amount, t, c):
        """dr chargebacks (amount + $15) / cr processor; counts for reserve and closure rules."""
        x = float(amount) + SPEC['cb_fee']
        self.L.post('chargebacks', 'processor', x, cat=c, memo='chargeback')
        self._net(x)
        self.ring.add(int(t), _RC['cb'], 1.0)
        self.totals['chargebacks'] += 1
        self.totals['cb_loss'] += x

    def note_fulfilled(self, n_orders, t):
        """fulfilled-order counter for the T+5 -> T+3 switch."""
        self.fulfilled += int(n_orders)

    # ------------------------------------------------------------------------------------------ T8
    def triggers(self, t, promise_days):
        """s6 reserve triggers on day t (after today's charges, refunds and chargebacks) (added by WP1)."""
        w30 = self.ring.window(t - 29, t)
        wp = self.ring.window(t - 59, t - 30)
        n30, amt30, ref30, cb30 = w30[_RC['n']], w30[_RC['amt']], w30[_RC['ref']], w30[_RC['cb']]
        nc = w30[_RC['cat0']:]
        norm = float(nc @ np.array([self.refund_norm[c] for c in CATS]) / nc.sum()) if nc.sum() > 0 else \
            float(np.mean([self.refund_norm[c] for c in CATS]))
        prev = wp[_RC['amt']]
        lo, mult, extra = SPEC['reserve_spike']
        return dict(
            chargebacks=bool(cb30 >= SPEC['reserve_cb_min'] and (n30 <= 0 or cb30 / n30 > SPEC['reserve_cb_rate'])),
            refunds=bool(ref30 >= SPEC['reserve_refund_min'] and ref30 / max(n30, 1.0) > SPEC['reserve_refund_mult'] * norm),
            promise=bool(promise_days is not None and promise_days > SPEC['reserve_promise_days']),
            spike=bool(prev >= lo and amt30 >= mult * prev and amt30 - prev >= extra))

    def step(self, t, promise_days, mca_take=None):
        """T8: reserve trigger / hold / release, payouts due today (processor -> bank), MCA withholding
        (mca_take(amount) -> $ withheld, posted by Credit).  Returns dict(payout, reserve_change, closed)."""
        t = int(t)
        L = self.L
        trig = self.triggers(t, promise_days)
        self.last_triggers = trig
        if any(trig.values()):
            self.trig_run += 1
            self.clear_run = 0
            new = SPEC['reserve_rate_escalated'] if self.trig_run >= MODULE_INVENTED['reserve_escalate_days'][0] \
                else max(self.level, SPEC['reserve_rate'])
            if new != self.level:
                self.events.append(dict(day=t, kind='reserve', rate=new, triggers=sorted(k for k, v in trig.items() if v)))
            self.level = new
        else:
            self.trig_run = 0
            if self.level > 0:
                self.clear_run += 1
                if self.clear_run >= MODULE_INVENTED['reserve_clear_days'][0]:
                    self.level = 0.0
                    self.clear_run = 0
                    self.events.append(dict(day=t, kind='reserve', rate=0.0, triggers=[]))
        if self.level > 0:
            self.totals['reserve_days'] += 1
        if not self._closed:
            w90 = self.ring.window(t - SPEC['close_window'] + 1, t)
            cb90, n90 = w90[_RC['cb']], w90[_RC['n']]
            if cb90 >= SPEC['close_cb_min'] and (n90 <= 0 or cb90 / n90 > SPEC['close_cb_rate']):
                self._closed = True
                self.closed_day = t
                self.events.append(dict(day=t, kind='closed', cb90=float(cb90), n90=float(n90)))
        rel = 0.0
        for d in [d for d in self.reserve_rel if d <= t]:
            rel += self.reserve_rel.pop(d)
        if rel > 0:
            L.post('processor', 'reserve', rel, memo='reserve release')
            L.post('bank', 'processor', rel, memo='reserve release payout')
            self.totals['released'] += rel
        x = 0.0
        for d in [d for d in self.sched if d <= t]:
            x += self.sched.pop(d)
        self.sched_total = max(self.sched_total - x, 0.0) if self.sched else 0.0
        hold = m = rest = 0.0
        if x > 0:
            hold = self.level * x
            if hold > 0:
                L.post('reserve', 'processor', hold, memo='reserve hold')
                dd = t + SPEC['reserve_days']
                self.reserve_rel[dd] = self.reserve_rel.get(dd, 0.0) + hold
                self.totals['held'] += hold
            if mca_take is not None and x - hold > 0:
                m = float(mca_take(x - hold))
                self.totals['mca_taken'] += m
            rest = x - hold - m
            L.post('bank', 'processor', rest, memo='payout')
            self.totals['paid_out'] += rest
        return dict(payout=rest, reserve_change=hold - rel, closed=self._closed, held=hold, released=rel, mca=m,
                    level=self.level, triggers=trig)

    @property
    def closed(self):
        return self._closed

    def view(self):
        """observation part (added by WP1)."""
        return dict(balance=self.L.bal['processor'], reserve=self.L.bal['reserve'], plan=self.plan,
                    payouts=sorted((d, v) for d, v in self.sched.items()), reserve_rate=self.level,
                    reserve_releases=sorted(self.reserve_rel.items()), closed=self._closed, closed_day=self.closed_day,
                    payout_bdays=self.payout_delay(10 ** 6), deficit=self.deficit())


# ====================================================================================================== credit
class Credit:
    """s10 credit menu.  Revolving: card $25k at 22 % from day 0; bank line from day 365 = 10 % of trailing-12-month revenue
    at prime + 4.5.  Applications (agent action): SBA micro (day >= 60, <= $50k, 10 %, 72-84 months, p 0.60, 21-45 days),
    SBA 7(a) (from day U{60..90}, <= min(9 K0, $350k), prime + U(4.5, 6.5), 120 months, p 0.43, 45-90 days), online loan
    (day >= 365, trailing revenue >= $100k, 55 %, 12 months, p 0.70, 3 days); rejection -> 90-day cooldown.  MCA offers from
    day 90 when there are sales: <= 1.5 x trailing-30-day net sales, factor U(1.14, 1.20), 12 % of payouts, funds in 2 days.
    Interest accrues daily (dr interest / cr accrued), paid monthly; term loans amortise monthly (D31)."""

    def __init__(self, ledger, world, run_seed, K0=None, prime_yr=None):
        self.L = ledger
        self.ws = int(world.seed)
        self.rs = int(run_seed)
        par = getattr(world, 'params', None) or {}
        tg = getattr(world, 'targets', None) or {}
        self.open_7a = int(par.get('sba7a_open_day', SPEC['sba_7a']['open_day'][0]))
        self.K0 = float(K0 if K0 is not None else tg.get('K0', SPEC['K0']))
        self.prime = float(SPEC['prime_yr'] if prime_yr is None else prime_yr)
        self.limit = dict(card=SPEC['card_limit'], bank_line=0.0)
        self.apr = dict(card=SPEC['card_apr'], bank_line=self.prime + SPEC['line_spread'])
        self.apps = []
        self.n_apps = {p: 0 for p in TERM}
        self.cooldown = {p: -10 ** 9 for p in TERM}
        self.loans = {}                  # product -> schedule dict (active term loans)
        self.int_unbilled = {p: 0.0 for p in PRODUCT_ID}
        self.mca = None
        self.mca_offer = None
        self.mca_pending = None
        self.n_mca = 0
        self.rev12 = 0.0
        self.ns30 = 0.0
        self.last_reject = ''
        self.log = []                    # funding / draw / repayment events (Result 'credit')
        self.drawn_total = dict(card=0.0, bank_line=0.0)

    # ------------------------------------------------------------------------------------------ helpers
    def owed(self, product):
        return self.L.owed('loan', product)

    def open_day(self, product):
        return dict(sba_micro=SPEC['sba_micro']['open_day'], sba_7a=self.open_7a,
                    online=SPEC['online']['open_day'])[product]

    def max_amount(self, product):
        if product == 'sba_micro':
            return SPEC['sba_micro']['max']
        if product == 'sba_7a':
            return min(SPEC['sba_7a']['mult'] * self.K0, SPEC['sba_7a']['cap'])
        o = MODULE_INVENTED['online_max'][0]
        return min(o['cap'], o['share'] * self.rev12)

    def _u(self, t, product, n, k=4):
        key = C.stream_key(self.ws, self.rs, int(t), C.Purpose.CREDIT, PRODUCT_ID[product], int(n))
        return C.uniforms(key, np.arange(k))

    @staticmethod
    def _annuity(P, apr, n):
        r = apr / 12.0
        if n <= 0:
            return P
        return P / n if r <= 0 else P * r / (1.0 - (1.0 + r) ** (-n))

    @staticmethod
    def _due_day(month_first, dom):
        return month_first + min(int(dom), C.days_in_month(month_first) - 1)

    # ------------------------------------------------------------------------------------------ actions
    def apply(self, product, amount, t):
        """record an application (Purpose.CREDIT decides approval and funding day).  Returns application id or None
        (not open yet / cooldown)."""
        t = int(t)
        self.last_reject = ''
        if product not in TERM:
            self.last_reject = 'unknown product'
            return None
        if t < self.open_day(product):
            self.last_reject = 'not open before day %d' % self.open_day(product)
            return None
        if t < self.cooldown[product]:
            self.last_reject = 'cooldown until day %d' % self.cooldown[product]
            return None
        if any(a['product'] == product and a['status'] == 'pending' for a in self.apps):
            self.last_reject = 'application pending'
            return None
        if self.owed(product) > 1e-6:
            self.last_reject = 'loan outstanding'
            return None
        if product == 'online' and self.rev12 < SPEC['online']['min_rev']:
            self.last_reject = 'trailing revenue below $%.0f' % SPEC['online']['min_rev']
            return None
        mx = self.max_amount(product)
        amt = mx if amount is None else min(float(amount), mx)
        if not amt > 0:
            self.last_reject = 'amount <= 0'
            return None
        n = self.n_apps[product]
        self.n_apps[product] += 1
        u = self._u(t, product, n)
        spec = SPEC[product]
        lo, hi = spec['days'] if isinstance(spec['days'], (tuple, list)) else (spec['days'], spec['days'])
        delay = int(lo + int(u[1] * (hi - lo + 1)))
        if product == 'sba_micro':
            rate = MODULE_INVENTED['sba_micro_apr_fixed'][0]
            mlo, mhi = INVENTED['loan_months']['sba_micro']
            months = int(mlo + int(u[3] * (mhi - mlo + 1)))
        elif product == 'sba_7a':
            slo, shi = spec['spread']
            rate = self.prime + slo + u[2] * (shi - slo)
            months = int(INVENTED['loan_months']['sba_7a'])
        else:
            rate = spec['apr']
            months = int(INVENTED['loan_months']['online'])
        app = dict(id=len(self.apps), product=product, amount=float(amt), day=t, decision_day=t + delay,
                   approved=bool(u[0] < spec['p']), status='pending', rate=float(rate), months=months)
        self.apps.append(app)
        return app['id']

    def accept_mca(self, t):
        if self.mca_offer is None or self.mca_pending is not None or self.mca is not None:
            self.last_reject = 'no MCA offer'
            return False
        o = self.mca_offer
        self.mca_pending = dict(day=int(t) + SPEC['mca']['days'], amount=o['amount'], factor=o['factor'], accepted=int(t))
        self.mca_offer = None
        return True

    def prepay(self, product, amount, t):
        """early repayment from the bank, no penalty (s13).  Returns $ repaid (WP1: 0 for the MCA, which is repaid only
        from payouts)."""
        if product == 'mca' or product not in PRODUCT_ID:
            return 0.0
        cap = self.owed(product)
        if product in self.loans:
            cap = min(cap, self.loans[product]['principal'])
        x = min(float(amount), cap, max(0.0, self.L.bal['bank']))
        if x <= _EPS:
            return 0.0
        self.L.post('loan', 'bank', x, product=product, memo='prepay')
        self.log.append(dict(day=int(t), kind='prepay', product=product, amount=x))
        ln = self.loans.get(product)
        if ln is not None:
            ln['principal'] -= x
            if ln['principal'] <= 1e-6:
                self.loans.pop(product)
            else:
                ln['A'] = self._annuity(ln['principal'], ln['rate'], ln['n_left'])
        return x

    # ------------------------------------------------------------------------------------------ revolving
    def revolving_available(self, t, exclude=()):
        """$ still drawable on the open revolving lines."""
        return float(sum(max(0.0, self.limit[p] - self.owed(p)) for p in REVOLVING if p not in exclude))

    def draw_revolving(self, amount, t, exclude=()):
        """draw up to `amount`, bank line before card; returns the amount drawn."""
        left = float(amount)
        drawn = 0.0
        for p in REVOLVING:
            if left <= _EPS:
                break
            if p in exclude:
                continue
            d = min(left, max(0.0, self.limit[p] - self.owed(p)))
            if d > 0:
                self.L.post('bank', 'loan', d, product=p, memo='revolving draw')
                self.drawn_total[p] += d
                self.log.append(dict(day=int(t), kind='draw', product=p, amount=d))
                left -= d
                drawn += d
        return drawn

    # ------------------------------------------------------------------------------------------ T2d / T9
    def step(self, t, trailing_revenue_12m, trailing_net_sales_30d):
        """T2d: decisions, funding, MCA offer refresh; bank-line limit update."""
        t = int(t)
        self.rev12 = float(trailing_revenue_12m or 0.0)
        self.ns30 = float(trailing_net_sales_30d or 0.0)
        self.limit['bank_line'] = SPEC['line_share'] * self.rev12 if t >= SPEC['line_open_day'] else 0.0
        out = []
        for a in self.apps:
            if a['status'] != 'pending' or a['decision_day'] > t:
                continue
            if a['approved']:
                self._fund(a, t)
                a['status'] = 'funded'
            else:
                a['status'] = 'rejected'
                self.cooldown[a['product']] = t + SPEC['reapply_days']
            out.append(dict(kind='credit_decision', product=a['product'], status=a['status'], amount=a['amount']))
        mp = self.mca_pending
        if mp is not None and mp['day'] <= t:
            A, f = mp['amount'], mp['factor']
            self.L.post('bank', 'loan', A, product='mca', memo='MCA funding')
            self.L.post('unamortised_mca', 'loan', A * (f - 1.0), product='mca', memo='MCA fee')
            self.mca = dict(amount=A, factor=f, owed=A * f, fee=A * (f - 1.0), remaining=A * f,
                            unamortised=A * (f - 1.0), funded_day=t)
            self.mca_pending = None
            self.n_mca += 1
            self.log.append(dict(day=t, kind='fund', product='mca', amount=A, factor=f))
            out.append(dict(kind='mca_funded', amount=A, factor=f))
        if t >= SPEC['mca']['open_day'] and self.ns30 > 0 and self.mca is None and self.mca_pending is None:
            ms = C.month_start(t)
            u = C.uniforms(C.stream_key(self.ws, self.rs, ms, C.Purpose.CREDIT, PRODUCT_ID['mca'], C.month_index(t)),
                           np.arange(1))[0]
            flo, fhi = SPEC['mca']['factor']
            self.mca_offer = dict(amount=SPEC['mca']['mult'] * self.ns30, factor=float(flo + u * (fhi - flo)), day=t,
                                  take=SPEC['mca']['take'])
        else:
            self.mca_offer = None
        return out

    def _fund(self, a, t):
        p, A = a['product'], a['amount']
        self.L.post('bank', 'loan', A, product=p, memo='loan funding')
        ms_next = C.month_start(t) + C.days_in_month(t)
        dom = t - C.month_start(t)
        self.loans[p] = dict(rate=a['rate'], months=a['months'], n_left=a['months'], principal=A, principal0=A,
                             A=self._annuity(A, a['rate'], a['months']), dom=dom, next_due=self._due_day(ms_next, dom),
                             funded_day=t)
        self.log.append(dict(day=t, kind='fund', product=p, amount=A, rate=a['rate'], months=a['months']))

    def _rate(self, p):
        if p in self.loans:
            return self.loans[p]['rate']
        if p in self.apr:
            return self.apr[p]
        a = [x for x in self.apps if x['product'] == p and x['status'] == 'funded']
        return a[-1]['rate'] if a else 0.0

    def accrue(self, t):
        """T9: daily interest on balances."""
        for p in ('bank_line', 'card', 'sba_micro', 'sba_7a', 'online'):
            o = self.owed(p)
            if o > _EPS:
                i = o * self._rate(p) / 365.0
                if i > 0:
                    self.L.post('interest', 'accrued', i, creditor=p, memo='interest')
                    self.int_unbilled[p] += i

    def _due(self, t, commit):
        t = int(t)
        items = []
        unb = self.int_unbilled if commit else dict(self.int_unbilled)
        if C.is_first_of_month(t):
            for p in ('bank_line', 'card', 'sba_micro', 'sba_7a', 'online'):
                if p in self.loans:
                    continue
                if unb[p] > _EPS:
                    items.append((p, unb[p], 'accrued', 'interest'))
                    unb[p] = 0.0
        for p in sorted(self.loans):
            ln = self.loans[p]
            if ln['next_due'] != t:
                continue
            ip = unb[p]
            unb[p] = 0.0
            pp = ln['principal'] if ln['n_left'] <= 1 else min(max(ln['A'] - ip, 0.0), ln['principal'])
            if ip > _EPS:
                items.append((p, ip, 'accrued', 'interest'))
            if pp > _EPS:
                items.append((p, pp, 'loan', 'principal'))
            if commit:
                ln['principal'] -= pp
                ln['n_left'] -= 1
                ms_next = C.month_start(t) + C.days_in_month(t)
                ln['next_due'] = self._due_day(ms_next, ln['dom'])
                if ln['n_left'] <= 0 or ln['principal'] <= 1e-6:
                    self.loans.pop(p)
        return items

    def due_today(self, t):
        """[(creditor, $)] instalments and interest due on day t (mandatory)."""
        agg = {}
        for cr, x, _, _ in self._due(t, commit=False):
            agg[cr] = agg.get(cr, 0.0) + x
        return sorted(agg.items())

    def due_items(self, t):
        """[(creditor, $, account, kind)] due on day t, advancing the schedules (FirmFinance.settle; added by WP1)."""
        return self._due(t, commit=True)

    def mca_take(self, payout_amount):
        """12 % of a payout to the MCA balance (posts loan / unamortised fee entries)."""
        m = self.mca
        if m is None or payout_amount <= 0:
            return 0.0
        take = min(SPEC['mca']['take'] * float(payout_amount), m['remaining'])
        if take <= 0:
            return 0.0
        amort = m['unamortised'] * take / m['remaining']
        self.L.post('loan', 'processor', take, product='mca', memo='MCA withholding')
        self.L.post('interest', 'unamortised_mca', amort, memo='MCA fee amortisation')
        m['remaining'] -= take
        m['unamortised'] -= amort
        if m['remaining'] <= 1e-6:
            if m['unamortised'] > 0:                               # float residue
                self.L.post('interest', 'unamortised_mca', m['unamortised'], memo='MCA fee amortisation')
            self.log.append(dict(day=None, kind='mca_repaid', amount=m['owed']))
            self.mca = None
        return take

    def view(self):
        """observation dict: applications, offers, balances, availability."""
        return dict(applications=[dict(product=a['product'], status=a['status'], day=a['day'],
                                       decision_day=a['decision_day'] if a['status'] != 'pending' else None,
                                       amount=a['amount']) for a in self.apps],
                    mca_offer=dict(self.mca_offer) if self.mca_offer else None,
                    mca=dict(remaining=self.mca['remaining'], factor=self.mca['factor']) if self.mca else None,
                    balances={p: self.owed(p) for p in PRODUCT_ID if self.owed(p) > _EPS},
                    rates={p: float(self._rate(p)) for p in PRODUCT_ID if p != 'mca' and self.owed(p) > _EPS},
                    apr=dict(self.apr),
                    limits=dict(self.limit), cooldown={p: d for p, d in self.cooldown.items() if d > -10 ** 8},
                    instalments={p: dict(next_due=ln['next_due'], amount=ln['A'], n_left=ln['n_left'])
                                 for p, ln in sorted(self.loans.items())})


# ====================================================================================================== subscriptions
class Subscriptions:
    """s10 fixed costs.  Day-0 items: Shopify Basic $39, state fee $33, domain $1, registered agent $14; optional: apps
    $100, office 7 x $7, accounting $85, BOP $133, cyber $58; misc $100 from the first listing while Shopify is on (D102);
    plan 'basic_annual' (D92).  Monthly billing on the first
    day of each calendar month (D24); cancellation effective from the next bill; a day-0 cancellation is never billed;
    state fee and agent cannot be cancelled.  Shopify 'off' closes the store."""

    def __init__(self, ledger):
        self.L = ledger
        self.on = dict(state_fee=True, domain=True, agent=True, apps=False, office=False, accounting=False, bop=False,
                       cyber=False, misc=False)
        self.plan = 'basic'
        self.annual_next = None
        self.pending = []                # [(creditor, $, name)] one-off charges of today (activations, annual)
        self.first_listing_day = None
        self.day0_done = False
        self.log = []                    # (day, name, $)
        self.last_reject = ''

    @staticmethod
    def _prorata(fee, t):
        ms = C.month_start(t)
        n = C.days_in_month(t)
        return fee * (ms + n - int(t)) / n

    def _activate(self, name, fee, creditor, t):
        if t <= 1:
            return                        # day-0 decision: billed in full on day 1 (MODULE_INVENTED day0_deferral)
        if C.is_first_of_month(t):
            return                        # the regular bill of today covers it
        self.pending.append((creditor, self._prorata(fee, t), name))

    def set(self, name, on, t):
        """returns True if applied (added by WP1: False for unknown or uncancellable items)."""
        t = int(t)
        self.last_reject = ''
        if name not in self.on or name == 'misc':
            self.last_reject = 'unknown subscription %r' % name
            return False
        on = bool(on)
        if not on and name in SPEC['subs_uncancellable']:
            self.last_reject = '%s cannot be cancelled' % name
            return False
        if on and not self.on[name]:
            self._activate(name, ITEM_FEES[name], 'subscriptions', t)
        self.on[name] = on
        return True

    def set_plan(self, plan, t):
        """'basic' | 'basic_annual' | 'grow' | 'advanced' | 'off'."""
        t = int(t)
        self.last_reject = ''
        if plan not in PLANS:
            self.last_reject = 'unknown plan %r' % plan
            return False
        if plan == self.plan:
            return True
        if plan == 'basic_annual':
            self.pending.append(('shopify', ANNUAL_FEE, 'shopify_basic_annual'))
            self.annual_next = t + 365
        elif plan in PLAN_FEES:
            self._activate('shopify_' + plan, PLAN_FEES[plan], 'shopify', t)
            self.annual_next = None
        else:
            self.annual_next = None
        was_off = self.plan == 'off'
        self.plan = plan
        if plan == 'off':
            self.on['misc'] = False
        elif was_off and self.first_listing_day is not None and not self.on['misc']:
            self.on['misc'] = True
            self._activate('misc', ITEM_FEES['misc'], 'subscriptions', t)
        return True

    def mark_first_listing(self, t):
        if self.first_listing_day is None:
            self.first_listing_day = int(t)
        if self.shopify_on and not self.on['misc']:
            self.on['misc'] = True
            self._activate('misc', ITEM_FEES['misc'], 'subscriptions', int(t))

    def _regular(self, skip=()):
        out = []
        if self.plan in PLAN_FEES and 'plan' not in skip:
            out.append(('shopify', PLAN_FEES[self.plan], 'shopify_' + self.plan))
        for name in ('state_fee', 'domain', 'agent', 'apps', 'office', 'accounting', 'bop', 'cyber', 'misc'):
            if self.on[name] and name not in skip:
                out.append(('subscriptions', ITEM_FEES[name], name))
        return out

    def due_today(self, t):
        """[(creditor, $)] bills of day t."""
        return [(cr, x) for cr, x, _ in self.due_items(int(t))]

    def due_items(self, t):
        """[(creditor, $, item name)] of day t; consumes today's one-off charges (added by WP1)."""
        t = int(t)
        out = list(self.pending)
        self.pending = []
        if t == 0:
            out += [x for x in self._regular() if x[2] in SPEC['subs_uncancellable']]
        elif t == 1 and not self.day0_done:
            out += [x for x in self._regular(skip=SPEC['subs_uncancellable'])]
            self.day0_done = True
        elif C.is_first_of_month(t):
            out += self._regular()
        if self.plan == 'basic_annual' and self.annual_next is not None and t >= self.annual_next:
            out.append(('shopify', ANNUAL_FEE, 'shopify_basic_annual'))
            self.annual_next += 365
        for cr, x, name in out:
            self.log.append((t, name, x))
        return out

    @property
    def shopify_on(self):
        return self.plan != 'off'

    def monthly_total(self):
        """$ per month of the items and plan now on (annual plan as $29) (added by WP1)."""
        return sum(x for _, x, _ in self._regular()) + (ANNUAL_FEE / 12 if self.plan == 'basic_annual' else 0.0)

    def view(self):
        return dict(plan=self.plan, on={k: v for k, v in sorted(self.on.items())}, annual_next=self.annual_next,
                    monthly=self.monthly_total(), first_listing_day=self.first_listing_day)


# ====================================================================================================== payables
@dataclass
class Bill:
    """one payable with a due day (added by WP1).  account: ledger account the debt sits on ('ap' / 'accrued' / 'loan' /
    'processor'); amount: remaining $; dynamic: amount refreshed daily (negative processor balance)."""
    bid: int
    creditor: str
    account: str
    amount: float
    due: int
    day: int
    memo: object = None
    orig: float = 0.0
    dynamic: bool = False


class Payables:
    """creditor bills with due dates; overdue tracking (1.5 %/month), suspension flags (> 7 days), wholesaler terms
    cancellation (30 days).  Bills come from 3PL, ad platform, wholesalers, forwarder / customs, Shopify, subscriptions."""

    def __init__(self, ledger):
        self.L = ledger
        self.bills = {}                  # bid -> Bill (open only), insertion order = creation order
        self.next_id = 0
        self.through = -10 ** 9          # last day settled (bills due <= through and unpaid are overdue)
        self.totals = dict(billed=0.0, paid=0.0, interest=0.0)

    def bill(self, creditor, amount, due_day, t, memo=None, account='ap'):
        """register a payable already posted to 'ap' (expense side posted by the caller).  Returns the bill id (WP1:
        account kwarg for debts sitting on 'accrued' / 'loan' / 'processor')."""
        x = float(amount)
        if not x > 1e-12:
            return None
        if account not in _BILL_ACCOUNTS:
            raise ValueError('bill account must be one of %s' % (_BILL_ACCOUNTS,))
        b = Bill(bid=self.next_id, creditor=str(creditor), account=account, amount=x, due=int(due_day), day=int(t),
                 memo=memo, orig=x)
        self.bills[b.bid] = b
        self.next_id += 1
        self.totals['billed'] += x
        return b.bid

    def due_today(self, t):
        return sorted((b for b in self.bills.values() if b.due <= t), key=lambda b: (b.due, b.bid))

    def close(self, bid):
        self.bills.pop(bid, None)

    def billed(self, creditor, account='ap'):
        """$ of open bills of a creditor on an account."""
        return sum(b.amount for b in self.bills.values() if b.creditor == creditor and b.account == account)

    def overdue_total(self):
        return sum(b.amount for b in self.bills.values() if b.due <= self.through)

    def overdue_by_creditor(self):
        out = {}
        for b in self.bills.values():
            if b.due <= self.through:
                out[b.creditor] = out.get(b.creditor, 0.0) + b.amount
        return {k: out[k] for k in sorted(out)}

    def max_overdue_days(self, creditor, t):
        """days since the oldest unpaid due day of the creditor (0 if none)."""
        d = [t - b.due for b in self.bills.values() if b.creditor == creditor and b.due <= self.through and b.amount > _EPS]
        return max(d) if d else 0

    def suspended(self, creditor, t):
        return any(b.creditor == creditor and b.amount > _EPS and b.due <= self.through
                   and t - b.due > SPEC['suspend_overdue_days'] for b in self.bills.values())

    def view(self):
        return [(b.creditor, b.due, b.amount) for b in sorted(self.bills.values(), key=lambda b: (b.due, b.bid))]


# ====================================================================================================== firm
class FirmFinance:
    """Owns Processor, Credit, Subscriptions, Payables over one Ledger; runs T10 and the bankruptcy rule."""

    CYCLE = dict(ads='monday')                         # auto-billed creditors (D77)
    EXPLICIT = ('threepl', 'wholesaler', 'faire', 'supplier')   # billed by their owners; never auto-billed (families)
    TERMS_FAMILIES = ('wholesaler', 'faire')           # creditors whose net terms are cancelled at 30 days overdue

    @staticmethod
    def family(creditor):
        """creditor family: the part before ':' ('wholesaler:toys' -> 'wholesaler'; F11)."""
        return str(creditor).split(':', 1)[0]

    def explicit(self, creditor):
        """True if the creditor bills its own invoices (never auto-billed by settle)."""
        return creditor in self.EXPLICIT or self.family(creditor) in self.EXPLICIT

    def __init__(self, ledger, world, run_seed, K0, paths=None, refund_norm=None):
        """paths (added by WP1): paths.Paths for r_f[t] (default the constant SPEC r_f / 365); refund_norm: {c: rate}
        (default the world's category return rates)."""
        self.L = ledger
        self.world = world
        self.run_seed = int(run_seed)
        self.K0 = float(K0)
        self.paths = paths
        if refund_norm is None:
            refund_norm = {}
            for c, cw in sorted((getattr(world, 'cats', None) or {}).items()):
                r = getattr(cw.params, 'ret', float('nan'))
                if r == r:
                    refund_norm[c] = float(r)
        self.processor = Processor(ledger, 'basic', refund_norm)
        self.credit = Credit(ledger, world, run_seed, K0=K0)
        self.subs = Subscriptions(ledger)
        self.payables = Payables(ledger)
        self.bond = 'single'
        self.bond_next = None
        self._neg = np.zeros(SPEC['bankrupt_window'], dtype=bool)
        self._neg_tag = np.full(SPEC['bankrupt_window'], -10 ** 9, dtype=np.int64)
        self._bankrupt_day = None
        self.burned = 0.0
        self.burn_log = []
        self.trailing = dict(revenue_12m=0.0, net_sales_30d=0.0, cash_out_60d=0.0)
        self.proc_bid = None
        self.last = {}
        self.counters = dict(overdue_days=0, suspended_days=0, negative_liquidity_days=0, optional_failed=0,
                             optional_paid=0.0, mandatory_paid=0.0)

    # ------------------------------------------------------------------------------------------ cash primitives
    def _suspended_lines(self, t):
        return tuple(p for p in REVOLVING if self.payables.suspended(p, t))

    def revolving_available(self, t):
        return self.credit.revolving_available(t, exclude=self._suspended_lines(t))

    def liquidity(self, t):
        return self.L.bal['bank'] + self.revolving_available(t) - self.payables.overdue_total()

    def can_afford(self, amount, t):
        """would pay_optional(amount) succeed now (added by WP1; e.g. today's ad budget)."""
        return self.liquidity(t) + 1e-9 >= float(amount)

    def _fund(self, amount, t):
        """make `amount` available in the bank as far as possible (revolving draws); returns $ payable now."""
        bank = self.L.bal['bank']
        if amount <= bank + 1e-12:
            return amount
        exc = self._suspended_lines(t)
        avail = self.credit.revolving_available(t, exclude=exc)
        can = min(amount, max(0.0, bank) + avail)
        short = can - bank
        if short > 1e-12:
            drawn = self.credit.draw_revolving(short, t, exclude=exc)
            can = min(can, max(0.0, bank) + drawn)
        return max(0.0, min(can, amount))

    def _post_pay(self, dr, x, creditor, cat=None, memo=None):
        self.L.post(dr, 'bank', x, cat=cat, memo=memo, creditor=creditor,
                    product=creditor if dr == 'loan' else None)

    def pay_optional(self, amount, dr, t, creditor=None, memo=None, cat=None):
        """try an optional payment (bank, then revolving); returns True if paid (s10)."""
        x = float(amount)
        if x <= 1e-12:
            return True
        if not self.can_afford(x, t):
            self.counters['optional_failed'] += 1
            return False
        can = self._fund(x, t)
        if can + 1e-9 < x:                                        # cannot happen (liquidity >= x); never pay partly
            self.counters['optional_failed'] += 1
            return False
        self._post_pay(dr, x, creditor, cat, memo)
        self.counters['optional_paid'] += x
        return True

    def pay_mandatory(self, amount, dr, t, creditor, memo=None, cat=None):
        """mandatory payment; shortfall -> revolving -> overdue (s10).  Returns $ paid now (WP1)."""
        x = float(amount)
        if x <= 1e-12:
            return 0.0
        can = self._fund(x, t)
        if can > 0:
            self._post_pay(dr, can, creditor, cat, memo)
            self.counters['mandatory_paid'] += can
        rest = x - can
        if rest > _EPS and dr != 'processor':
            acct = dr if dr in _BILL_ACCOUNTS else 'ap'
            if acct == 'ap' and dr != 'ap':
                self.L.post(dr, 'ap', rest, cat=cat, memo=memo, creditor=creditor)
            self.payables.bill(creditor, rest, int(t), int(t), memo=memo, account=acct)
        return can

    def burn_cash(self, amount, t):
        """PROBE-ONLY (D87, never an agent action): dr other / cr bank of min(amount, bank) on day t, used by the R84
        branch arms to engineer equity levels; recorded in the Result."""
        x = min(float(amount), max(0.0, self.L.bal['bank']))
        if x > 0:
            self.L.post('other', 'bank', x, memo='burn_cash (probe-only, D87)')
            self.burned += x
            self.burn_log.append((int(t), x))
        return x

    # ------------------------------------------------------------------------------------------ T0
    def set_bond(self, kind, t):
        """'single' | 'continuous' (added by WP1)."""
        if kind not in ('single', 'continuous'):
            return False
        if kind == 'continuous' and self.bond != 'continuous':
            self.L.post('other', 'ap', SPEC['bond_continuous'], creditor='customs', memo='continuous bond')
            self.payables.bill('customs', SPEC['bond_continuous'], int(t), int(t), memo='continuous bond')
            self.bond_next = int(t) + 365
        elif kind == 'single':
            self.bond_next = None
        self.bond = kind
        return True

    def apply_actions(self, action, t):
        """T0 part of interface.Action: plan, subscriptions, credit applications, MCA acceptance, prepayments, bond.
        Returns a list of event dicts (kind 'rejected' for invalid requests, 'prepaid', 'credit_application')."""
        t = int(t)
        ev = []
        plan = getattr(action, 'shopify_plan', None)
        if plan is not None:
            if self.subs.set_plan(plan, t):
                self.processor.set_plan(plan, t)
            else:
                ev.append(dict(kind='rejected', what='shopify_plan', value=plan, reason=self.subs.last_reject))
        for name in sorted(getattr(action, 'subscriptions', None) or {}):
            on = action.subscriptions[name]
            if not self.subs.set(name, on, t):
                ev.append(dict(kind='rejected', what='subscription', value=name, reason=self.subs.last_reject))
        amounts = getattr(action, 'credit_amounts', None) or {}
        for p in getattr(action, 'credit_applications', None) or []:
            aid = self.credit.apply(p, amounts.get(p), t)
            if aid is None:
                ev.append(dict(kind='rejected', what='credit_application', value=p, reason=self.credit.last_reject))
            else:
                ev.append(dict(kind='credit_application', product=p, id=aid))
        if getattr(action, 'accept_mca', False):
            if not self.credit.accept_mca(t):
                ev.append(dict(kind='rejected', what='accept_mca', value=True, reason=self.credit.last_reject))
        pre = getattr(action, 'prepay', None) or {}
        for p in sorted(pre):
            x = self.credit.prepay(p, pre[p], t)
            ev.append(dict(kind='prepaid', product=p, amount=x))
        bond = getattr(action, 'bond', None)
        if bond is not None and not self.set_bond(bond, t):
            ev.append(dict(kind='rejected', what='bond', value=bond, reason='unknown bond type'))
        return ev

    # ------------------------------------------------------------------------------------------ T9
    def accrue(self, t):
        """T9: deposit interest (dr bank / cr interest_income at r_f), loan interest, subscription accruals."""
        t = int(t)
        r = float(self.paths.s['r_f'][self.paths.ix(t)]) if self.paths is not None else SPEC['r_f_yr'] / 365.0
        b = self.L.bal['bank']
        if b > 0:
            self.L.post('bank', 'interest_income', b * r, memo='deposit interest')
        self.credit.accrue(t)
        for bill in list(self.payables.bills.values()):
            if bill.due < t and not bill.dynamic and bill.account != 'processor' and bill.amount > _EPS:
                x = bill.amount * OVERDUE_DAILY
                self.L.post('interest', bill.account, x, creditor=bill.creditor,
                            product=bill.creditor if bill.account == 'loan' else None, memo='overdue interest')
                bill.amount += x
                self.payables.totals['interest'] += x

    # ------------------------------------------------------------------------------------------ T10
    def _cycle_bill(self, creditor, t):
        x = self.L.owed('ap', creditor) - self.payables.billed(creditor, 'ap')
        if x > 1e-9:
            self.payables.bill(creditor, x, t, t, memo='cycle bill')

    def settle(self, t, trailing):
        """T10 (a)-(d).  trailing: dict(revenue_12m, net_sales_30d, cash_out_60d).  Returns dict(liquidity, bankrupt,
        suspended {creditor: bool}, overdue)."""
        t = int(t)
        L, P = self.L, self.payables
        if trailing:
            self.trailing.update(trailing)
        # (a) everything due today becomes a bill: negative processor balance, cycle bills, subscriptions, credit, bond
        d = self.processor.deficit()
        pb = P.bills.get(self.proc_bid) if self.proc_bid is not None else None
        if d > _EPS:
            if pb is None:
                self.proc_bid = P.bill('shopify', d, t, t, memo='negative processor balance', account='processor')
                P.bills[self.proc_bid].dynamic = True
            else:
                pb.amount = d
        elif pb is not None:
            P.close(pb.bid)
            self.proc_bid = None
        bc = INVENTED['bill_cycle']
        if C.weekday(t) == bc['ads_weekday']:
            self._cycle_bill('ads', t)
        for k in sorted(L.ap_sub):
            if k not in self.CYCLE and not self.explicit(k):
                self._cycle_bill(k, t)
        for cr, x, name in self.subs.due_items(t):
            L.post('subscriptions', 'accrued', x, creditor=cr, memo=name)
            P.bill(cr, x, t, t, memo=name, account='accrued')
        for cr, x, acct, kind in self.credit.due_items(t):
            P.bill(cr, x, t, t, memo=kind, account=acct)
        if self.bond == 'continuous' and self.bond_next is not None and t >= self.bond_next:
            L.post('other', 'ap', SPEC['bond_continuous'], creditor='customs', memo='continuous bond renewal')
            P.bill('customs', SPEC['bond_continuous'], t, t, memo='continuous bond')
            self.bond_next += 365
        # (a)+(b) pay oldest first: bank, then revolving (bank line before card); the rest stays overdue
        paid = 0.0
        for b in P.due_today(t):
            can = self._fund(b.amount, t)
            if can > 0:
                self._post_pay(b.account, can, b.creditor, memo='bill %s' % (b.memo,))
                b.amount -= can
                paid += can
                P.totals['paid'] += can
            if b.amount <= _EPS:
                P.close(b.bid)
                if b.bid == self.proc_bid:
                    self.proc_bid = None
        P.through = t
        # (c) suspension and wholesaler terms
        creds = sorted(set(b.creditor for b in P.bills.values()))
        susp = {cr: P.suspended(cr, t) for cr in creds}
        terms_cancel = [cr for cr in creds if self.family(cr) in self.TERMS_FAMILIES
                        and P.max_overdue_days(cr, t) >= SPEC['wholesale_terms_cancel_days']]
        # (d) ledger check, liquidity, bankruptcy
        gap = L.check()
        if L.bal['bank'] < -1e-6:
            gap = max(gap, -L.bal['bank'])
        liq = self.liquidity(t)
        s = t % len(self._neg)
        self._neg[s] = liq < 0
        self._neg_tag[s] = t
        n_neg = int(self._neg[(self._neg_tag > t - SPEC['bankrupt_window'])].sum())
        if self._bankrupt_day is None and n_neg >= SPEC['bankrupt_days']:
            self._bankrupt_day = t
        od = P.overdue_total()
        if od > _EPS:
            self.counters['overdue_days'] += 1
        if any(susp.values()):
            self.counters['suspended_days'] += 1
        if liq < 0:
            self.counters['negative_liquidity_days'] += 1
        self.last = dict(day=t, liquidity=liq, bankrupt=self._bankrupt_day is not None, bankrupt_day=self._bankrupt_day,
                         suspended=susp, overdue=od, overdue_by_creditor=P.overdue_by_creditor(), paid=paid,
                         terms_cancelled=terms_cancel, ledger_gap=gap, negative_days_60=n_neg)
        return self.last

    def suspended(self, creditor, t=None):
        """service of `creditor` suspended (> 7 days overdue) as of the last settlement (added by WP1)."""
        return self.payables.suspended(creditor, self.payables.through if t is None else int(t))

    @property
    def bankrupt_day(self):
        return self._bankrupt_day

    def view(self, t):
        """observation 'books' and 'finance' parts."""
        L = self.L
        books = dict(cash=L.bal['bank'], liquidity=self.liquidity(t), revolving_available=self.revolving_available(t),
                     loans={p: L.owed('loan', p) for p in sorted(L.loan_sub) if L.owed('loan', p) > _EPS},
                     processor_balance=L.bal['processor'], reserve=L.bal['reserve'],
                     payouts=sorted(self.processor.sched.items()), bills=self.payables.view(),
                     overdue=self.payables.overdue_by_creditor(), pl={c: dict(v) for c, v in L.pl_cat.items()},
                     ledger=dict(L.bal), net_income=L.net_income())
        cv = self.credit.view()
        finance = dict(applications=cv['applications'], mca_offer=cv['mca_offer'], bond=self.bond, credit=cv,
                       plan=self.subs.plan, subscriptions=self.subs.view(), processor=self.processor.view(),
                       suspended={k: v for k, v in (self.last.get('suspended') or {}).items() if v},
                       bankrupt_day=self._bankrupt_day, trailing=dict(self.trailing))
        return dict(books=books, finance=finance)
