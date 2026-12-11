"""sim05.ledger -- s10 shadow ledger, liquidation equity and score (owner WP1).

Double entry: every money movement in the simulator is Ledger.post(dr, cr, amount, cat=None, memo=None).  Asset accounts
carry positive balances, liability / equity / income accounts negative balances (v0.4 convention: sum of all balances is
0 after every post).  Sim checks the identity daily (s14 R01: max gap < $0.01).

Accounts (s10 list):
  assets      bank, processor (payment-platform balance), reserve (platform reserve), prepaid_supplier, receivable_W,
              inv_transit, inv_onhand
  liabilities ap (payables, sub-ledger by creditor), accrued (interest, subscriptions), deferred_rev (charged, not
              shipped), tax_payable, loan (sub-ledger by product), unamortised_mca (contra: MCA fee not yet expensed)
  equity      equity (K0 on day 0)
  P&L         revenue, sales_returns, cogs, payment_fees, fulfilment, storage, ads, chargebacks, deposit_loss,
              restock_fees, inventory_loss, interest, interest_income, subscriptions, setup_fees, testing, inspection,
              samples, other
P&L lines are also kept by category where the cause has one (pl_by_cat).

Conventions (WP1)
* Sub-ledgers carry the SIGN OF THEIR PARENT ACCOUNT: ap_sub['threepl'] = -120.0 means we owe the 3PL $120 (so
  ap == sum(ap_sub) exactly).  Ledger.owed('ap', 'threepl') returns the positive amount.  Keys: ap_sub by creditor
  (CREDITORS, other strings allowed), loan_sub by product ('card', 'bank_line', 'sba_micro', 'sba_7a', 'online', 'mca'),
  acc_sub (added by WP1) by creditor of the accrual ('card', 'sba_micro', ..., 'subscriptions', 'shopify').
* post(dr, cr, x, creditor=..., product=...): `creditor` keys the ap / accrued side(s), `product` the loan side (if
  only `creditor` is given for a loan side it is used as the product).  Missing keys go to 'other'.
* pl_cat[c][line] is kept with NATURAL signs: revenue and interest_income grow when credited, every other line grows
  when debited (a credit to an expense line, e.g. a resellable return dr inv_onhand / cr cogs, lowers it).
* amount must be finite and >= 0 (a tiny negative > -1e-9 from float noise is treated as 0); unknown accounts raise.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List

from .constants import CATS, SPEC

MODULE_INVENTED = {}
MODULE_NOT_IMPLEMENTED = [
    's10: income tax is not modelled (the spec allows either); tax_payable stays 0 unless a module posts to it.',
]
MODULE_SPEC_NOTES = [
    's10 tail prepay rule "现金支出（不含还款）" (F5): Ledger.cash_out_total accumulates every credit to bank whose '
    'debit is not loan, i.e. gross cash spending excluding principal repayments (revolving, term, prepayments, '
    'instalment principal); interest paid (dr accrued / cr bank) is a cost, not a repayment, and counts.  Inflows '
    '(payouts, draws, funding, deposit interest) never net it down.',
    'creditor keys (F11): ap / bill creditors may be composite "<family>:<sub>" strings, e.g. "wholesaler:toys" for '
    'the category wholesaler of toys (s9.2 one wholesaler per category); CREDITORS lists them, other strings are '
    'still allowed.',
    's10 liquidation equity: the MCA liability counts at the full remaining amount owed (loan balance incl. the '
    'unexpensed fee); the contra account unamortised_mca is not counted ("未摊销预支费不计"), so liquidation equity is '
    'below book equity by the unamortised fee.',
    's10: prepaid_supplier, inv_transit and inv_onhand do not enter the liquidation equity at book value; they enter '
    'through the caller-supplied sellable lots and pipeline at h_liq x min(cost, replacement) and h_liq x cash paid x '
    'min(1, replacement / landed).',
]

ASSETS = ('bank', 'processor', 'reserve', 'prepaid_supplier', 'receivable_W', 'inv_transit', 'inv_onhand')
LIABILITIES = ('ap', 'accrued', 'deferred_rev', 'tax_payable', 'loan', 'unamortised_mca')
EQUITY = ('equity',)
PNL = ('revenue', 'sales_returns', 'cogs', 'payment_fees', 'fulfilment', 'storage', 'ads', 'chargebacks', 'deposit_loss',
       'restock_fees', 'inventory_loss', 'interest', 'interest_income', 'subscriptions', 'setup_fees', 'testing',
       'inspection', 'samples', 'other')
ACCOUNTS = ASSETS + LIABILITIES + EQUITY + PNL
CREDITORS = ('threepl', 'ads', 'wholesaler', 'faire', 'shopify', 'subscriptions', 'card', 'bank_line', 'sba_micro',
             'sba_7a', 'online', 'mca', 'forwarder', 'customs', 'supplier', 'inspection', 'lab', 'other') + \
    tuple('wholesaler:%s' % c for c in CATS)       # s9.2 "每个品类一家": one creditor per category wholesaler (F11)
PRODUCTS = ('card', 'bank_line', 'sba_micro', 'sba_7a', 'online', 'mca')     # added by WP1: loan sub-ledger keys

_PNL_SET = frozenset(PNL)
_CREDIT_NATURAL = frozenset(('revenue', 'interest_income'))
_ACCT_SET = frozenset(ACCOUNTS)


@dataclass
class Ledger:
    """bal: {account: $}; ap_sub {creditor: $}; loan_sub {product: $}; pl_cat {c: {line: $}}; journal kept only if
    keep_journal (tests)."""
    bal: Dict[str, float] = field(default_factory=dict)
    ap_sub: Dict[str, float] = field(default_factory=dict)
    loan_sub: Dict[str, float] = field(default_factory=dict)
    pl_cat: Dict[str, Dict[str, float]] = field(default_factory=dict)
    keep_journal: bool = False
    journal: List[tuple] = field(default_factory=list)
    acc_sub: Dict[str, float] = field(default_factory=dict)      # added by WP1: accrued sub-ledger by creditor
    n_posts: int = 0                                             # added by WP1: number of non-zero posts
    cash_out_total: float = 0.0                                  # cumulative gross bank outflow excl. principal (F5)

    @classmethod
    def open(cls, K0, keep_journal=False):
        """day-0 ledger: bank = K0 / equity = -K0, everything else 0 (s10)."""
        L = cls(bal={a: 0.0 for a in ACCOUNTS}, pl_cat={c: {x: 0.0 for x in PNL} for c in CATS},
                keep_journal=bool(keep_journal))
        L.bal['bank'] = float(K0)
        L.bal['equity'] = -float(K0)
        if L.keep_journal:
            L.journal.append(('bank', 'equity', float(K0), None, 'K0', None, None))
        return L

    def post(self, dr, cr, amount, cat=None, memo=None, creditor=None, product=None):
        """debit `dr`, credit `cr` by amount (>= 0; a zero amount is a no-op).  cat: category of a P&L side;
        creditor: ap sub-ledger key when 'ap' is a side; product: loan sub-ledger key when 'loan' is a side."""
        x = float(amount)
        if not (x > 0.0):
            if x == 0.0 or (-1e-9 < x < 0.0):
                return
            raise ValueError('Ledger.post: amount must be finite and >= 0, got %r (%s / %s, %s)' % (amount, dr, cr, memo))
        if x == math.inf:
            raise ValueError('Ledger.post: infinite amount (%s / %s, %s)' % (dr, cr, memo))
        b = self.bal
        if dr not in _ACCT_SET or cr not in _ACCT_SET:
            raise KeyError('Ledger.post: unknown account %r / %r' % (dr, cr))
        b[dr] += x
        b[cr] -= x
        self.n_posts += 1
        if cr == 'bank' and dr != 'loan':            # s10 "现金支出（不含还款）": every bank credit except principal
            self.cash_out_total += x
        for acct, sgn in ((dr, 1.0), (cr, -1.0)):
            if acct == 'ap':
                k = creditor or 'other'
                self.ap_sub[k] = self.ap_sub.get(k, 0.0) + sgn * x
            elif acct == 'accrued':
                k = creditor or 'other'
                self.acc_sub[k] = self.acc_sub.get(k, 0.0) + sgn * x
            elif acct == 'loan':
                k = product or creditor or 'other'
                self.loan_sub[k] = self.loan_sub.get(k, 0.0) + sgn * x
            elif cat is not None and acct in _PNL_SET:
                nat = -sgn if acct in _CREDIT_NATURAL else sgn
                d = self.pl_cat.get(cat)
                if d is None:
                    d = self.pl_cat[cat] = {line: 0.0 for line in PNL}
                d[acct] += nat * x
        if self.keep_journal:
            self.journal.append((dr, cr, x, cat, memo, creditor, product))

    def owed(self, account, key):
        """positive $ owed on a liability sub-ledger (account 'ap' / 'accrued' / 'loan', key creditor / product)
        (added by WP1)."""
        d = {'ap': self.ap_sub, 'accrued': self.acc_sub, 'loan': self.loan_sub}[account]
        return -d.get(key, 0.0)

    def check(self):
        """-> max(|sum of balances|, |ap - sum ap_sub|, |loan - sum loan_sub|) ($)."""
        tb = sum(self.bal.values())
        g = [abs(tb), abs(self.bal['ap'] - sum(self.ap_sub.values())),
             abs(self.bal['loan'] - sum(self.loan_sub.values())),
             abs(self.bal['accrued'] - sum(self.acc_sub.values()))]
        m = max(g)
        return m if math.isfinite(m) else math.inf

    def book_equity(self):
        """assets - liabilities ($)."""
        return sum(self.bal[a] for a in ASSETS) + sum(self.bal[a] for a in LIABILITIES)

    def net_income(self):
        """cumulative P&L (income - expenses) since day 0 (added by WP1) = book equity - K0."""
        return -sum(self.bal[a] for a in PNL)

    def snapshot(self):
        """plain-dict copy (for Result and observations)."""
        return dict(bal=dict(self.bal), ap_sub=dict(self.ap_sub), loan_sub=dict(self.loan_sub), acc_sub=dict(self.acc_sub),
                    pl_cat={c: dict(v) for c, v in self.pl_cat.items()}, book_equity=self.book_equity(),
                    gap=self.check(), n_posts=self.n_posts, cash_out_total=self.cash_out_total)


def liquidation_equity(L, sellable_lots, pipeline, repl_cost, receivable_W, expected_refunds, pending_cb, h_liq=0.8,
                       detail=False):
    """s10 liquidation equity (score before the K0 deduction).

    L: Ledger.  sellable_lots: list of (qty, unit_cost, channel, c, j) on hand (non-defective, resellable);
    pipeline: list of (cash_paid, landed_cost_per_unit, qty, channel, c, j) of prepaid / in-transit orders;
    repl_cost(channel, c, j) -> $ replacement unit cost today (A: c_D,j(t); B: W_j(t));
    expected_refunds: $ (scheduled refunds + return rate x amount paid on shipped orders still inside the return window,
    last 30 days); pending_cb: number-weighted $ (amount paid + $15) of pending chargebacks.
    = bank + processor + reserve + h_liq * sum qty * min(unit_cost, repl) + receivable_W
      + h_liq * sum cash_paid * min(1, repl / landed) - ap - accrued - deferred_rev - loan(+MCA remaining) - tax
      - expected_refunds - pending_cb.

    receivable_W None -> the ledger balance.  detail=True (added by WP1) returns (value, dict of the terms)."""
    b = L.bal
    stock = 0.0
    for (qty, unit_cost, channel, c, j) in sellable_lots:
        if qty > 0:
            stock += qty * min(float(unit_cost), float(repl_cost(channel, c, j)))
    pipe = 0.0
    for (cash_paid, landed, qty, channel, c, j) in pipeline:
        if cash_paid > 0:
            lc = float(landed)
            ratio = 1.0 if lc <= 0 else min(1.0, float(repl_cost(channel, c, j)) / lc)
            pipe += float(cash_paid) * ratio
    recv = b['receivable_W'] if receivable_W is None else float(receivable_W)
    terms = dict(bank=b['bank'], processor=b['processor'], reserve=b['reserve'], stock=h_liq * stock, receivable_W=recv,
                 pipeline=h_liq * pipe, ap=-b['ap'], accrued=-b['accrued'], deferred_rev=-b['deferred_rev'],
                 loan=-b['loan'], tax=-b['tax_payable'], expected_refunds=float(expected_refunds),
                 pending_cb=float(pending_cb))
    v = (terms['bank'] + terms['processor'] + terms['reserve'] + terms['stock'] + terms['receivable_W'] + terms['pipeline']
         - terms['ap'] - terms['accrued'] - terms['deferred_rev'] - terms['loan'] - terms['tax']
         - terms['expected_refunds'] - terms['pending_cb'])
    return (v, terms) if detail else v


def score(liq_end, K0, compound):
    """s10: score = L_{T+182} - K0 * prod_{t <= T+182} (1 + r_f[t]).  compound: that product (Paths.compound_rf)."""
    return float(liq_end) - float(K0) * float(compound)


def bankrupt_score(L_b, roll, DN_end, K0, compound, penalty=0.1):
    """s10: min(L_b * roll, DN_end) - K0 * compound - penalty * K0.

    L_b: liquidation equity on the bankruptcy day b with deposits of unshipped supplier orders counted as 0;
    roll: prod_{b < t <= T+182} (1 + r_f); DN_end: do-nothing liquidation equity at T+182 (run.do_nothing_liq, D50)."""
    return min(float(L_b) * float(roll), float(DN_end)) - float(K0) * float(compound) - float(penalty) * float(K0)
