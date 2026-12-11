"""WP3 tests of sim05.suppliers (s9.0 pools, m_n, tiers, offline theta_med / kappa_med)."""
import math
import time

import numpy as np
import pytest

from sim05 import common as C
from sim05 import suppliers as S
from sim05.constants import CAT_ID, CATS, INVENTED, SPEC
from sim05.fakes import realistic_world, tiny_world


@pytest.fixture(scope='module')
def off():
    return S.load_offline()


@pytest.fixture(scope='module')
def pools():
    w = realistic_world()
    t0 = time.time()
    tabs = {c: S.generate_pools(3, c, w.cats[c].items) for c in CATS}
    return w, tabs, time.time() - t0


def test_m_n_reference_values(off):
    for n, ref in SPEC['m_n_spec'].items():
        assert abs(S.m_n(n) - ref) < 0.01
        assert abs(float(off['m_n'][str(n)]) - ref) < 0.01
    v = [S.m_n(n) for n in range(1, 31)]
    assert abs(v[0] - math.exp(0.02) * (0.6 + 0.4 * 1.15)) < 0.005 and np.all(np.diff(v) < 0)
    assert abs(S.m_n(3, n_sim=100000, seed=5) - 0.895) < 0.01            # an independent simulation agrees


def test_offline_file_calibration(off):
    th = off['theta_diag'] if 'theta_diag' in off else off['diag']['theta']
    assert abs(th['achieved']['nontextile'] - 0.30) < SPEC['qima_tol']
    assert abs(th['achieved']['textile'] - 0.40) < SPEC['qima_tol']
    assert 0.03 < off['theta_med'] < 0.06
    k = off['diag']['kappa']
    assert abs(k['achieved'] - 1.55) < 0.01 and k['share_in_accept'] >= 0.90
    acc = off['theta_accepted_by_class']
    assert acc['nontextile'] < off['theta_med'] and acc['textile'] > acc['nontextile']
    assert off['theta_accepted_mean'] == acc['nontextile']
    # direct re-check of the binomial rejection at theta_med
    r = S.lot_reject_rate(np.array([0.0, 0.025, 0.2]), 1000)
    assert r[0] == 0 and 0 < r[1] < 0.5 and r[2] > 0.999
    assert abs(S.lot_reject_rate(0.05, 500) - S.lot_reject_rate(0.05, 500, n_draws=200000)) < 0.005
    # theta_def_rival per category: apparel all textile, toys none
    assert S.theta_def_rival_for('toys', off) == pytest.approx(acc['nontextile'])
    assert S.theta_def_rival_for('apparel', off) == pytest.approx(acc['textile'])


def test_rejection_rates_on_generated_pools(pools):
    w, tabs, _ = pools
    for c in CATS:
        r = S.pool_rejection_rates(tabs[c], w.cats[c].items, n_lots=40000)
        if not math.isnan(r['nontextile']):
            assert abs(r['nontextile'] - 0.30) < SPEC['qima_tol'], (c, r)
        if not math.isnan(r['textile']):
            assert abs(r['textile'] - 0.40) < SPEC['qima_tol'], (c, r)


def test_tier_ratios_and_floors(pools):
    w, tabs, _ = pools
    for c in CATS:
        rat = S.pool_tier_ratios(tabs[c])
        lo, hi = SPEC['tier_ratio_target']
        assert lo <= np.median(rat) <= hi
        a, b = SPEC['tier_ratio_accept']
        assert ((rat >= a - 1e-9) & (rat <= b + 0.02)).mean() >= 0.90
        t = tabs[c]
        assert np.all((t.floor_frac >= 0.85) & (t.floor_frac <= 0.95))
        assert np.all(t.floor_frac[:, None] * t.tier_price[:, :3] < t.tier_price[:, :3])     # floors < quotes
        assert np.all((t.kappa >= 0.01) & (t.kappa <= 0.30))


def test_every_supplier_carries_template_moq_and_c0u_tier(pools):
    w, tabs, _ = pools
    for c in CATS:
        it, t = w.cats[c].items, tabs[c]
        j = t.item
        assert np.all(it.owner[j] == -1) and np.all(it.offered[j])
        assert np.array_equal(t.custom_moq, it.custom_moq[j]) and np.array_equal(t.spot_moq, it.spot_moq[j])
        assert np.array_equal(t.tier_q[:, 0].astype(int), it.custom_moq[j])
        for u in range(0, t.U, 7):
            nt = int(t.n_tiers[u])
            br = t.tier_q[u, :nt]
            assert np.all(np.diff(br) > 0)
            row = S.supplier_row(t, u)
            qr = max(float(it.q_r[t.item[u]]), float(row['custom_moq']))
            assert abs(S.price_at(row, int(qr)) - t.c0_u[u]) < 0.0051              # c0_u sits on the q_r tier
            assert S.price_at(row, row['custom_moq'] - 1) is None
            assert S.price_at(row, row['spot_moq'], 'spot') == pytest.approx(1.2 * row['tier_price'][0])
            assert abs(t.list_lo[u] - t.tier_price[u, nt - 1]) < 1e-9 and t.list_hi[u] > t.list_lo[u]
        # pool sizes and trait shares
        sizes = np.bincount(t.item)[np.unique(t.item)]
        assert sizes.min() >= 3 and abs(sizes.mean() - 6.0) < 0.3
        assert abs(t.kind.mean() - 0.4) < 0.04 and abs(t.certified.mean() - 0.35) < 0.04
        assert abs(t.guaranteed.mean() - 0.20) < 0.03 and abs((t.raise_frac > 0).mean() - 0.10) < 0.03
        assert np.all((t.raise_frac == 0) | ((t.raise_frac >= 0.03) & (t.raise_frac <= 0.10)))
        assert 0.005 < t.fraud.mean() < 0.04 and np.all((t.fraud_kind > 0) == t.fraud)
        assert set(np.unique(t.reply_p).tolist()) <= {SPEC['reply_p_cert'], SPEC['reply_p_other']}


def test_cheapest_quote_averages_c0(pools):
    w, tabs, _ = pools
    for c in CATS:
        it, t = w.cats[c].items, tabs[c]
        ratio = []
        for j in np.unique(t.item):
            ratio.append(t.c0_u[t.item == j].min() / it.c0[j])
        assert abs(np.mean(ratio) - 1.0) < 0.03


def test_pools_fast_and_deterministic(pools):
    w, tabs, sec = pools
    assert sec < 10.0                                                   # DoD: generate_pools for one world < 10 s
    it = w.cats['toys'].items
    a = S.generate_pools(3, 'toys', it)
    assert np.array_equal(a.tier_price, tabs['toys'].tier_price, equal_nan=True) and np.array_equal(a.item, tabs['toys'].item)
    # a template's pool does not depend on which other templates are offered
    off_j = int(np.flatnonzero((it.owner == -1) & it.offered)[0])
    it.offered[off_j] = False
    try:
        b = S.generate_pools(3, 'toys', it)
    finally:
        it.offered[off_j] = True
    keep = a.item != off_j
    assert np.array_equal(b.tier_price, a.tier_price[keep], equal_nan=True)
    assert not np.array_equal(S.generate_pools(4, 'toys', it).c0_u, a.c0_u)


def test_tier_breaks_rule():
    rng = np.random.default_rng(0)
    for _ in range(300):
        moq = int(rng.choice([50, 100, 300, 500, 1000]))
        nt = int(rng.choice([3, 4]))
        br = S.tier_breaks(moq, nt, rng)
        assert len(br) == nt and br[0] == moq and np.all(np.diff(br) > 0)
        top = br[-1] / moq
        assert 19 <= top <= 101
        if nt == 4:
            assert abs(br[1] / moq - 5) < 0.5 and abs(br[2] / moq - 10) < 0.5
        for q in br[1:]:
            step = 50 if q < 1000 else 100 if q < 5000 else 500 if q < 20000 else 1000
            assert q % step == 0, (moq, br)
    p = S.tier_prices(10.0, [100, 500, 1000, 5000], 100, 0.2)
    assert p[0] == 10.0 and p[-1] == 4.0 and np.all(np.diff(p) <= 0)                   # floor 0.4


def test_platform_listings_ids_and_no_latent():
    from sim05.interface import LATENT_NAMES
    w = tiny_world()
    for c in CATS:
        w.cats[c].suppliers = S.generate_pools(1, c, w.cats[c].items)
    rows = S.platform_listings(w, 'E1')
    assert rows and all(r['tid'].startswith('E1') for r in rows)
    sids = [s['supplier_id'] for r in rows for s in r['suppliers']]
    assert len(set(sids)) == len(sids) and all(S.split_supplier_id(x)[0] == CAT_ID['accessories'] for x in sids)
    for r in rows:
        assert not (set(r) & LATENT_NAMES)
        for s in r['suppliers']:
            assert not (set(s) & LATENT_NAMES) and s['price_lo'] <= s['price_hi']


def test_generate_pools_requires_d71_fields():
    """audit S12: missing or unfilled template MOQs / q_r raise instead of silently becoming 100 / 1 / MOQ."""
    w = tiny_world()
    it = w.cats['toys'].items
    S.generate_pools(1, 'toys', it)                                   # filled: fine
    j = int(np.flatnonzero((it.owner == -1) & it.offered)[0])
    for name, bad in (('custom_moq', 0), ('spot_moq', 0), ('q_r', np.nan)):
        arr = getattr(it, name)
        keep = arr[j]
        arr[j] = bad
        try:
            with pytest.raises(ValueError, match=name):
                S.generate_pools(1, 'toys', it)
        finally:
            arr[j] = keep
    keep = it.custom_moq
    it.custom_moq = None
    try:
        with pytest.raises(ValueError, match='custom_moq'):
            S.generate_pools(1, 'toys', it)
    finally:
        it.custom_moq = keep
