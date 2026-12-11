"""WP1 tests: ledger (s10 entries, sub-ledgers, liquidation equity, score formulas, replay)."""
import numpy as np
import pytest

from sim05 import ledger as Lg
from sim05.constants import SPEC

K0 = 500000.0

# s10 table, one scripted event per row: (dr, cr, amount, kwargs)
S10_EVENTS = [
    # 下单扣款: dr processor (amount - fee), fee / cr deferred_rev
    ('processor', 'deferred_rev', 42.0 - 1.518, {}), ('payment_fees', 'deferred_rev', 1.518, dict(cat='toys')),
    # 发货: dr deferred_rev / cr revenue; dr cogs / cr inv_onhand; dr fulfilment / cr ap (3PL)
    ('deferred_rev', 'revenue', 42.0, dict(cat='toys')), ('cogs', 'inv_onhand', 11.0, dict(cat='toys')),
    ('fulfilment', 'ap', 8.2, dict(cat='toys', creditor='threepl')),
    # 到账
    ('bank', 'processor', 30.0, {}),
    # 退款 (sales returns, return label, resellable back to stock / unsellable loss)
    ('sales_returns', 'processor', 42.0, dict(cat='toys')), ('fulfilment', 'ap', 5.3, dict(cat='toys', creditor='threepl')),
    ('inv_onhand', 'cogs', 11.0, dict(cat='toys')), ('inventory_loss', 'cogs', 0.0, dict(cat='toys')),
    # 拒付
    ('chargebacks', 'processor', 57.0, dict(cat='apparel')),
    # 支付平台余额为负
    ('processor', 'bank', 60.0, {}),
    # 保证金扣留、释放
    ('reserve', 'processor', 3.0, {}), ('processor', 'reserve', 3.0, {}),
    # 付定金、尾款、验货费
    ('prepaid_supplier', 'bank', 3000.0, {}), ('prepaid_supplier', 'bank', 298.0, dict(memo='inspection')),
    # 出厂、运费、关税
    ('inv_transit', 'prepaid_supplier', 3298.0, {}), ('inv_transit', 'bank', 950.0, {}),
    # 入库
    ('inv_onhand', 'inv_transit', 4248.0, {}),
    # 订单被供应商取消
    ('prepaid_supplier', 'bank', 900.0, {}), ('deposit_loss', 'prepaid_supplier', 900.0, dict(cat='toys')),
    # 批发商到货 (net terms), prepaid first order
    ('inv_onhand', 'ap', 600.0, dict(creditor='wholesaler')), ('prepaid_supplier', 'bank', 300.0, {}),
    ('inv_onhand', 'prepaid_supplier', 300.0, {}),
    # 付批发商货款
    ('ap', 'bank', 600.0, dict(creditor='wholesaler')),
    # 退给批发商: receivable 0.8 W q, restocking 0.2 W q / cr inv_onhand; freight from the bank
    ('receivable_W', 'inv_onhand', 80.0, {}), ('restock_fees', 'inv_onhand', 20.0, dict(cat='apparel')),
    ('other', 'bank', 12.0, dict(cat='apparel')), ('bank', 'receivable_W', 80.0, {}),
    # 批发商逾期利息
    ('interest', 'ap', 4.5, dict(creditor='wholesaler')),
    # 仓储、广告 daily accrual and bill day
    ('storage', 'ap', 2.1, dict(cat='toys', creditor='threepl')), ('ads', 'ap', 150.0, dict(cat='toys', creditor='ads')),
    ('ap', 'bank', 150.0, dict(creditor='ads')),
    # 利息、订阅费
    ('interest', 'accrued', 1.2, dict(creditor='card')), ('accrued', 'bank', 1.2, dict(creditor='card')),
    ('subscriptions', 'accrued', 47.0, dict(creditor='subscriptions')),
    ('accrued', 'bank', 47.0, dict(creditor='subscriptions')),
    # 银行存款利息
    ('bank', 'interest_income', 57.26, {}),
    # 一次性开办费
    ('setup_fees', 'bank', 690.0, {}), ('testing', 'bank', 600.0, dict(cat='toys')),
    # 动用、归还信贷额度
    ('bank', 'loan', 5000.0, dict(product='card')), ('loan', 'bank', 2000.0, dict(product='card')),
    # 现金预支: funding, 12 % withholding, fee amortisation
    ('bank', 'loan', 10000.0, dict(product='mca')), ('unamortised_mca', 'loan', 1600.0, dict(product='mca')),
    ('loan', 'processor', 116.0, dict(product='mca')), ('interest', 'unamortised_mca', 16.0, {}),
]


def test_every_s10_entry_balances():
    L = Lg.Ledger.open(K0, keep_journal=True)
    assert L.bal['bank'] == K0 and L.bal['equity'] == -K0 and L.check() == 0.0
    for dr, cr, x, kw in S10_EVENTS:
        L.post(dr, cr, x, **kw)
        assert L.check() < 1e-9, (dr, cr)
    assert abs(L.book_equity() - (K0 + L.net_income())) < 1e-6
    assert L.owed('ap', 'threepl') == pytest.approx(8.2 + 5.3 + 2.1)
    assert L.owed('ap', 'wholesaler') == pytest.approx(4.5) and L.owed('ap', 'ads') == pytest.approx(0.0)
    assert L.owed('loan', 'card') == pytest.approx(3000.0) and L.owed('loan', 'mca') == pytest.approx(11600 - 116)
    assert L.owed('accrued', 'card') == pytest.approx(0.0)
    assert L.bal['unamortised_mca'] == pytest.approx(1584.0)
    # natural-sign P&L by category
    pl = L.pl_cat['toys']
    assert pl['revenue'] == pytest.approx(42.0) and pl['cogs'] == pytest.approx(0.0) and pl['sales_returns'] == 42.0
    assert pl['fulfilment'] == pytest.approx(13.5) and L.pl_cat['apparel']['chargebacks'] == 57.0
    assert L.pl_cat['apparel']['restock_fees'] == 20.0
    # replay of the journal into a fresh ledger reproduces every balance exactly
    R = Lg.Ledger.open(K0)
    for dr, cr, x, cat, memo, cred, prod in L.journal[1:]:
        R.post(dr, cr, x, cat=cat, memo=memo, creditor=cred, product=prod)
    for a in Lg.ACCOUNTS:
        assert abs(R.bal[a] - L.bal[a]) < 1e-6, a
    assert R.ap_sub == L.ap_sub and R.loan_sub == L.loan_sub and R.acc_sub == L.acc_sub
    snap = L.snapshot()
    assert snap['bal'] == L.bal and snap['gap'] < 1e-9 and snap['bal'] is not L.bal


def test_post_validation():
    L = Lg.Ledger.open(K0)
    L.post('bank', 'equity', 0.0)
    L.post('bank', 'equity', -1e-12)                                   # float noise -> no-op
    assert L.n_posts == 0
    for bad in (-1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            L.post('bank', 'equity', bad)
    with pytest.raises(KeyError):
        L.post('bank', 'nope', 1.0)
    L.post('interest_income', 'bank', 1.0, cat='toys')                 # reversal of a credit-natural line lowers it
    assert L.pl_cat['toys']['interest_income'] == -1.0


def test_liquidation_equity_hand_case():
    L = Lg.Ledger.open(K0)
    L.post('processor', 'deferred_rev', 970.0)
    L.post('deferred_rev', 'revenue', 700.0)                           # 300 still unshipped (deferred)
    L.post('bank', 'processor', 500.0)
    L.post('reserve', 'processor', 100.0)
    L.post('fulfilment', 'ap', 250.0, creditor='threepl')
    L.post('interest', 'accrued', 30.0, creditor='card')
    L.post('bank', 'loan', 10000.0, product='card')
    L.post('bank', 'loan', 5000.0, product='mca')
    L.post('unamortised_mca', 'loan', 800.0, product='mca')
    L.post('receivable_W', 'inv_onhand', 0.0)
    L.post('bank', 'receivable_W', 0.0)
    L.post('prepaid_supplier', 'bank', 3000.0)
    lots = [(100, 4.0, 'A', 'toys', 3), (50, 10.0, 'B', 'toys', 4), (0, 99.0, 'A', 'toys', 5)]
    pipe = [(3000.0, 8.0, 500, 'A', 'toys', 3), (1000.0, 2.0, 600, 'A', 'toys', 6), (0.0, 1.0, 1, 'A', 'toys', 3)]
    repl = {('A', 'toys', 3): 5.0, ('B', 'toys', 4): 8.0, ('A', 'toys', 6): 2.5, ('A', 'toys', 5): 1.0}
    v, terms = Lg.liquidation_equity(L, lots, pipe, lambda ch, c, j: repl[(ch, c, j)], 120.0, 40.0, 57.0, detail=True)
    bank = K0 + 500 + 10000 + 5000 - 3000
    stock = 0.8 * (100 * 4.0 + 50 * 8.0)
    pipeline = 0.8 * (3000 * 5.0 / 8.0 + 1000 * 1.0)
    hand = bank + 370.0 + 100.0 + stock + 120.0 + pipeline - 250 - 30 - 270 - (10000 + 5800) - 0 - 40 - 57
    assert v == pytest.approx(hand, abs=1e-9)
    assert terms['loan'] == pytest.approx(15800.0) and terms['deferred_rev'] == pytest.approx(270.0)
    # receivable None -> ledger balance; unamortised_mca never counted
    v2 = Lg.liquidation_equity(L, lots, pipe, lambda ch, c, j: repl[(ch, c, j)], None, 40.0, 57.0)
    assert v2 == pytest.approx(hand - 120.0)
    assert L.book_equity() - v2 > 0


def test_score_and_bankrupt_score():
    assert Lg.score(600000.0, K0, 1.15) == pytest.approx(600000 - 575000)
    rng = np.random.default_rng(3)
    for _ in range(2000):
        Lb = rng.uniform(-2e5, 2e6)
        roll = rng.uniform(1.0, 1.2)
        comp = rng.uniform(1.1, 1.16)
        DN = K0 * comp - rng.uniform(1800, 2200)
        bs = Lg.bankrupt_score(Lb, roll, DN, K0, comp)
        assert bs <= Lg.score(DN, K0, comp) - 0.1 * K0 + 1e-9            # bankrupt <= DN - 0.1 K0
        assert bs == pytest.approx(min(Lb * roll, DN) - K0 * comp - SPEC['bankrupt_penalty_K0'] * K0)


def test_cash_out_total_gross_outflow_excluding_principal():
    """audit F5: s10 "现金支出（不含还款）" -- gross cash spending: every bank credit except principal repayments (dr loan);
    inflows (payouts, draws, funding, deposit interest) never net it down; interest paid counts."""
    L = Lg.Ledger.open(1000.0)
    assert L.cash_out_total == 0.0
    L.post('bank', 'loan', 500.0, product='card')                     # revolving draw: inflow
    L.post('prepaid_supplier', 'bank', 300.0)                         # deposit: outflow
    L.post('bank', 'processor', 80.0)                                 # payout: inflow
    L.post('loan', 'bank', 200.0, product='card')                     # principal repayment / prepayment: excluded
    L.post('interest', 'accrued', 7.0, creditor='card')
    L.post('accrued', 'bank', 7.0, creditor='card')                   # interest paid: a cost, counts
    L.post('ap', 'bank', 0.0, creditor='threepl')                     # zero post: no-op
    L.post('bank', 'interest_income', 1.5)
    assert L.cash_out_total == pytest.approx(307.0)
    assert L.snapshot()['cash_out_total'] == pytest.approx(307.0) and L.check() < 1e-9
