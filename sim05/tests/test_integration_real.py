"""Integration tests (added by the integrator): the cross-package calls that the WP tests exercised only against stubs
or the WP5 reference engine, run here with the REAL producers (catalogue block A, demand, ads, rivals, calibrate,
wholesale) on a real block-A world (seed 1, toys)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sim05 import calibrate as K, catalogue, demand, paths as PM   # noqa: E402
from sim05.constants import DELTA_Z_DAY                             # noqa: E402

C0 = 'toys'


@pytest.fixture(scope='module')
def real_round():
    w = catalogue.generate_block_A(1)
    paths = PM.build_paths(w, -92, 1460)
    K.init_params(w, C0)
    w.cats[C0].diag['calib']['track'] = True
    ss = K.steady_state(w, C0, paths)
    w.cats[C0].diag['calib']['track'] = False
    wm, wh = K.warm_up(w, C0, ss, paths)
    return w, paths, ss, wm


def test_real_controlled_steady_state_converges(real_round):
    """the round-1 controlled steady state with the real engine converges (it ran into a limit cycle before the
    integration fix) and is a fixed point of the Zd recursion."""
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    info = ss.extra[K._PRIV]['ss_info']
    assert info['converged'], info
    base = ss.extra[K._PRIV]['ss_expected']
    rs = K._rival_shops(cw, base)
    rev = base.shops.revenue_ring[0]
    assert np.allclose(base.shops.Zd[rs], rev[rs] / DELTA_Z_DAY, rtol=1e-4)
    # the controlled size targets hold in the steady state (new-revenue shares and conv)
    assert float(np.asarray(ss.extra[K._PRIV]['ss_res']['conv']).ravel()[0]) == pytest.approx(
        float(cw.targets['conv']), rel=1e-3)


def test_real_fixed_budget_rows_converge(real_round):
    """the +-1 % own-budget rows of D57 reach elr_tol with the real ads auction (the bids are solved once)."""
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    base = ss.extra[K._PRIV]['ss_expected']
    base.extra.setdefault(K._PRIV, {})['budgets'] = ss.extra[K._PRIV]['budgets']
    rs = K._rival_shops(cw, base)
    out = K.steady_state(w, C0, paths, batch_shops=[rs[0], rs[0]], budget_mult=[1.01, 0.99], init=base)
    assert max(out['iterations']) < K._mi('ss_max_iter')


def test_real_beta0_ratio_responds_to_beta0(real_round):
    """s3 beta_0: the 5-vs-0-review ratio of the template calibration state moves with beta_0 (the inserted instances
    ignored the nrev overrides and the cold-start term before the integration fix, so the ratio was exactly 1)."""
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    b_old = cw.params.beta_0
    try:
        cw.params.beta_0 = 0.2
        r1, ts = K._beta0_ratio(w, C0, wm, paths)
        cw.params.beta_0 = 0.6
        r2, _ = K._beta0_ratio(w, C0, wm, paths, ts)
    finally:
        cw.params.beta_0 = b_old
    assert np.isfinite(r1) and np.isfinite(r2)
    assert r2 > r1 > 0 and abs(r1 - 1.0) > 1e-6


def test_real_extra_items_honour_state_overrides(real_round):
    """demand.expected_category: rating_eff / nrev overrides at a template's index apply to its inserted instance."""
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    x = K._ctx(w, C0, wm)
    js = np.flatnonzero((cw.items.owner == -1) & (cw.items.sub == cw.items.sub[x['win']][0]))[:1]
    ts = K._TemplateState(w, C0, wm, paths, js)
    u_lo = ts.evaluate(nrev=0.0, cold_start=True)
    u_hi = ts.evaluate(nrev=50.0, cold_start=True)
    assert np.all(u_hi > u_lo)


def test_wholesale_rule_reads_catalogue_keys():
    """wholesale.Wholesale._rule reads catalogue.wholesale_structure's ws_min keys (first / later / small_below)."""
    from sim05.wholesale import Wholesale
    w = catalogue.generate_block_A(1)
    ws = Wholesale.__new__(Wholesale)
    ws.W = w
    for c in ('toys', 'apparel', 'accessories'):
        r = w.cats[c].wholesale.ws_min
        rule = ws._rule(c)
        assert rule['order_min'] == pytest.approx(float(r['later']))
        if c == 'apparel':
            assert rule['small_order'] == (float(r['small_below']), float(r['small_fee']))
        if c == 'toys':
            assert rule['first_order_min'] == pytest.approx(float(r['first']))


# ------------------------------------------------------------------------------------------------ open problem 5 (2026-11-25)
@pytest.fixture(scope='module')
def real_B(real_round):
    """block B (D119 sweep, D110 guards, D113 templates) on a copy of the real round-1 warm end."""
    import copy
    w, paths, ss, wm = real_round
    w2 = copy.deepcopy(w)
    wm2 = K._clone(wm)
    wm2.extra[K._PRIV] = copy.deepcopy(wm.extra.get(K._PRIV, {}))
    K.measure(w2, C0, wm2, paths)                               # D115 theta sync as in the loop
    x, r0 = K._base(w2, C0, wm2, paths)
    R0 = np.asarray(r0['revenue_shop'], float).reshape(-1).copy()
    out = K.block_B(w2, C0, wm2, paths)
    out['_R0'] = R0
    return w2, paths, wm2, out


def test_real_block_B_holds_shop_sizes(real_B):
    """D127: block B fits E_j at the shop sizes of the frozen state (world 1 accessories rev: [0.97, 0.98, 0.99, 0.99] x
    target before B, [2.2, 0.23, 0.37, 0.24] after it, without the size hold)."""
    w, paths, wm, out = real_B
    x, r1 = K._base(w, C0, wm, paths)
    R1 = np.asarray(r1['revenue_shop'], float).reshape(-1)
    rs = x['rs']
    # the alpha solves hold the sizes (the relative log error at their last iteration); over the whole block the sizes
    # still move with solve_returns' beta_len (leniency differs by shop): a few % on this state, not the x 10 drift
    assert out['alpha_level']['size_dev'] < 1e-3 and out['alpha_level_2']['size_dev'] < 1e-3, (out['alpha_level'], out['alpha_level_2'])
    assert np.max(np.abs(np.log(R1[rs] / out['_R0'][rs]))) < 0.15


def test_real_block_B_hits_same_state_targets(real_B):
    """the B targets hold on the frozen real state after block B: E_j and conv (alpha_level_2), Gruen own 45 % (s4
    fallback flagged when the rival share is out of reach), e_rating, e_nrev, the 5-vs-0 ratio (or the D118 bound), the
    single-item promotion dummy -- rather than the WP5 fake's numbers."""
    w, paths, wm, out = real_B
    cw = w.cats[C0]
    assert 'restored' not in out, out.get('restored')
    assert out['alpha_level_2']['E_dev'] < 1e-3 and out['alpha_level_2']['conv_dev'] < 1e-3
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    # Gruen within its acceptance tolerance (own, or own + rival when no fallback); the betas / beta0 to < 3 % (the
    # last alpha_level_2 moves them a little after their own solves)
    assert errs['gruen'] < K.TOL['gruen'][1], errs
    assert errs['e_rating'] < 0.03 and errs['e_nrev'] < 0.03 and errs['beta0_ratio'] < 0.03, errs
    fb = cw.diag['calib'].get('gruen_fallback')
    if fb == 'own_unreachable':
        # D128: own 45 % not reachable in the stable region -- closest point, own gap and reason recorded
        D = cw.diag['calib']
        assert abs(D['gruen_own_gap']) >= K.TOL['gruen'][1] and D['gruen_fallback_reason']
        assert D['sigmas']['review_gain'] is None or D['sigmas']['review_gain'] <= K._mi('review_gain_max') * 1.05
    elif fb:
        g = K._gruen(w, C0, wm, paths)
        assert g[1] < float(cw.targets.get('gruen_rival', 0.31)) and abs(g[0] - 0.45) < 0.01
    # the promotion dummy is solved after the sweeps on the same state (solve_returns' beta_len and the closing theta_ref
    # sync of D64 follow it and move the dummy by ~0.002 on this state; the measurement re-syncs theta_ref, D115)
    assert out['deal']['converged'] and abs(out['deal']['dummy'] - 0.178) < 1e-4


def test_real_gruen_flows_are_shares(real_round):
    """D112 on the real engine: own, rival and none are shares of the would-be buyers (each in [0, 1], summing to 1),
    and the rival share respects the bound Pr(another rival considered)."""
    w, paths, ss, wm = real_round
    g = K._gruen_parts(w, C0, wm, paths)
    for k in ('own', 'rival', 'none'):
        assert -1e-9 <= g[k] <= 1 + 1e-9, g
    assert abs(g['own'] + g['rival'] + g['none'] - 1) < 1e-9
    assert g['rival'] <= g['rival_bound'] + 1e-6


def test_real_joint_rival_bids_spend_budgets(real_round):
    """DA-1 / D35 rev 3 on the real world: after the joint solve every active rival's expected spend in the JOINT
    auction (all modelled bidders, D104 noise) equals its head-term DS budget (rev 2: 59-77 % on world 1)."""
    from sim05 import ads, demand
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    mk = K._clone(wm)
    t = int(mk.day)
    o = K._opts(P=K._preg(cw, mk))
    st = demand.prepare_state(w, cw, mk, paths, t, -1, o)
    bud, bids = K._resolve_bids(w, cw, mk, paths, t)
    da = ads.prepare_ads(w, cw, mk, paths, t, st, 1.0, False, resolve_bids=False, record_stats=False)
    ratios = []
    for k in range(9):
        sh = da.bidders.get(k)
        if sh is None:
            continue
        for b, s in enumerate(sh):
            if s >= 1 and bud[k, s] > 0 and bids[k, s] < 25.0 * 0.999:
                ratios.append(float(da.stats[k]['spend'][b]) * float(st.searches_exp[k]) / float(bud[k, s]))
    assert ratios and max(abs(r - 1) for r in ratios) < 1e-3, ratios


def test_real_controlled_steady_state_pins_revenue(real_round):
    """D107: in the controlled steady state the rivals' Zd and the DS budgets' trailing revenue equal the pinned target
    revenue R*_s, and the achieved revenue equals R*_s at the fixed point."""
    w, paths, ss, wm = real_round
    cw = w.cats[C0]
    base = ss.extra[K._PRIV]['ss_expected']
    rs = K._rival_shops(cw, base)
    res = ss.extra[K._PRIV]['ss_res']
    sc = K._scale(res, cw.params)
    want = np.asarray(cw.shops.Rev_target, float) * np.asarray(
        cw.diag['calib'].get('defect', {}).get('shop', np.ones(cw.shops.S)), float)
    pinned = want / (365.0 * sc)
    assert np.allclose(base.shops.revenue_ring[0][rs], pinned[rs], rtol=1e-6)
    assert np.allclose(base.shops.Zd[rs], pinned[rs] / DELTA_Z_DAY, rtol=1e-6)
    ach = 365.0 * np.asarray(res['revenue_shop'], float).reshape(-1) * sc
    assert np.allclose(ach[rs], want[rs], rtol=2e-3)
