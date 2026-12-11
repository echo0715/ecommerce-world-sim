"""WP5 tests of sim05.calibrate on fake worlds with the WP5 reference engine (tests/wp5_ref_engine.py) standing in for
the WP2 / WP4 producers (demand.py and rivals.py still raise NotImplementedError at the time of writing).

Each solver is checked on the frozen warm-end state from a perturbed start; plus the DESIGN 7 WP5 list: block D with a
repeat share ~0.55 (rev-1 update diverges), own vs joint e_LR, the promotion dummy uses E_own, R58 unit check, M identity;
and the orchestration of calibrate_world (loop and post-convergence steps)."""
import copy
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wp5_ref_engine as REF                                       # noqa: E402

from sim05 import calibrate as K                                    # noqa: E402
from sim05 import catalogue, paths as PM, state as S                # noqa: E402
from sim05.constants import CATS, SPEC                              # noqa: E402

C0 = 'toys'

# the real WP2 / WP1 pricing functions (captured before any stub is installed) for the c0 / cost_paths consistency test
from sim05 import logistics as _L, paths as _P                      # noqa: E402
REAL_LOG = dict(reference_landed_cost=_L.reference_landed_cost, invert_c0=_L.invert_c0, cost_paths=_L.cost_paths,
                LB_KG=_L.LB_KG, IN3_CBM=_L.IN3_CBM)
REAL_BUILD_PATHS = _P.build_paths


def _fake(n_rivals=3, items=9, subs=3, reserve=6, seed=0):
    return catalogue.generate_block_A(seed, n_rivals=n_rivals, items_per_rival=items, n_subs=subs, n_reserve=reserve)


@pytest.fixture(scope='module')
def mp_module():
    mp = pytest.MonkeyPatch()
    REF.install(mp)
    yield mp
    mp.undo()


@pytest.fixture(scope='module')
def base_round(mp_module):
    """one category after round 1: steady state (controlled) -> warm-up -> block B (so the frozen state is near its
    targets)."""
    import warnings
    warnings.simplefilter('ignore')
    w = _fake()
    paths = PM.build_paths(w, -92, 1460)
    K.init_params(w, C0)
    w.cats[C0].diag['calib']['track'] = True
    ss = K.steady_state(w, C0, paths)
    wm, wh = K.warm_up(w, C0, ss, paths)
    w.cats[C0].diag['calib']['track'] = False
    K.block_B(w, C0, wm, paths)
    return w, paths, wm, wh, ss


@pytest.fixture
def rnd(base_round):
    w, paths, wm, wh, ss = base_round
    w2 = copy.deepcopy(w)
    wm2 = K._clone(wm)
    wm2.extra[K._PRIV] = copy.deepcopy(wm.extra.get(K._PRIV, {}))
    return w2, paths, wm2


# ----------------------------------------------------------------------------------------------------- closed forms
def test_init_params_closed_forms(mp_module):
    w = _fake()
    par = K.init_params(w, C0)
    cw = w.cats[C0]
    assert abs(K._repeat52(cw) - cw.targets['repeat52']) < 1e-6
    q1, q2, q3 = par.thin_bound
    assert q1 == pytest.approx(min(1, 1.5 * par.kappa_org_med))
    assert q2 == pytest.approx((1 - q1) * par.a_max)
    assert q3 == pytest.approx((1 - q1) * (1 - par.a_max) * min(1, 2.5 * 0.06))
    rs = K._rival_shops_static(cw)
    assert par.M == pytest.approx(cw.shops.Rev_target[rs].sum() * (1 - par.rep) / (365 * par.AOV * cw.targets['conv']))
    riv = cw.items.owner >= 1
    assert np.all(np.isfinite(cw.items.alpha[riv])) and np.all(np.isfinite(cw.items.delta))


def test_star_pmf_sums_to_one():
    pmf = K._star_pmf(np.array([-1.0, 0.0, 1.5]), 0.08, 2.5, 0.03)
    assert np.allclose(pmf.sum(1), 1.0) and np.all(pmf >= 0)
    assert (pmf @ np.arange(1, 6))[2] > (pmf @ np.arange(1, 6))[0]


# ----------------------------------------------------------------------------------------------------- steady state
def test_steady_state_fixed_point(base_round):
    w, paths, wm, wh, ss = base_round
    cw = w.cats[C0]
    base = ss.extra[K._PRIV]['ss_expected']
    rs = K._rival_shops(cw, base)
    rev = base.shops.revenue_ring[0]
    assert np.allclose(base.shops.Zd[rs], rev[rs] / K.DELTA_Z_DAY, rtol=1e-4)
    units = base.items.units_ring[0]
    orders = np.bincount(np.maximum(cw.items.owner, 0), weights=units * K._rival_items(cw, base), minlength=cw.shops.S)
    assert np.allclose(base.shops.orders_total[rs], orders[rs] * 365 * cw.shops.age_years[rs], rtol=1e-9)
    # integer review history at the warm-up start (D51): counts in the ring are integers, nrev_total >= nrev365
    riv = K._rival_items(cw, ss)
    assert np.all(ss.items.nrev_ring[:, riv] == np.round(ss.items.nrev_ring[:, riv]))
    assert np.all(ss.items.nrev_total[riv] >= ss.items.nrev365[riv])
    info = ss.extra[K._PRIV]['ss_info']
    assert info['iterations'] >= 1


def test_steady_state_map_is_stationary(rnd):
    """one more evaluation of the steady-state map at the converged expected state changes nothing (tol 1e-5)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    base = K.steady_state(w, C0, paths, init=wm.extra[K._PRIV]['ss_expected'], track=(), materialise=False)
    mk = base.extra[K._PRIV]['ss_expected']
    x0 = K._x_of(cw, mk)
    _, _, info = K._ss_iterate(w, cw, K._clone(mk), paths, -92, x0=x0, track=(), resort=False, max_iter=2)
    assert info['change'] < 1e-4


def test_warm_up_history(base_round):
    w, paths, wm, wh, ss = base_round
    assert wm.day == -1
    assert list(wh.days[[0, -1]]) == [-91, -1]
    assert wh.p.shape == (91, len(wh.rival_idx)) and np.all(np.isfinite(wh.p))
    assert np.all(wh.revenue.sum(1) > 0) and np.all(wh.n_reviews >= 0)
    assert len(wh.first_slot_cpc) == len(wm.ads.terms) and all(len(x) == 91 for x in wh.first_slot_cpc)


# ----------------------------------------------------------------------------------------------------- block B
def test_solve_alpha_level_from_perturbed_start(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    win = K._in_window(cw, wm)
    cw.items.alpha[win] *= np.exp(np.linspace(-0.3, 0.3, int(win.sum())))
    cw.params.d_level -= 0.5
    r = K.solve_alpha_level(w, C0, wm, paths)
    assert r['converged'], r
    E = K.shop_elasticities(w, C0, wm, paths)
    assert np.max(np.abs(E[win] / cw.items.E[win] - 1)) < 1e-4
    x, r0 = K._base(w, C0, wm, paths)
    assert abs(float(r0['conv']) / cw.targets['conv'] - 1) < 1e-6


def test_solve_sigmas_gruen(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    cw.params.sigma, cw.params.sigma_b = 0.3, 0.6
    sig, sigb, gap = K.solve_sigmas(w, C0, wm, paths)
    assert 0 <= sig <= sigb < 1
    g = K._gruen(w, C0, wm, paths)
    D = cw.diag['calib']
    assert abs(g[0] - SPEC['gruen_own']) < 0.0015 + 1e-9                # own share always secured (s4)
    if D['gruen_fallback']:
        assert sig == pytest.approx(sigb) and gap < 0 and abs(g[1] - SPEC['gruen_rival'] - gap) < 1e-9
    else:
        assert abs(g[1] - SPEC['gruen_rival']) < 0.0015 + 1e-9


def test_d128_own_unreachable_closest_point(rnd, monkeypatch):
    """D128 (round 5): own 45 % not reachable inside the stable region -> the closest reachable point (own first,
    then rival), flagged gruen_fallback = 'own_unreachable' with both gaps and the reason, counted as met; only at the
    edge of the stable region (search bound or review-loop gain), not at the per-round trust region.  Rev 1 (round-5
    review P1 / P2): met only while the own gap is within d128_own_floor (0.05) and the flag belongs to the current
    (sigma, sigma_b); a point whose full-tolerance E_j solve fails is not declared; the bounding constraint is recorded."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    D = cw.diag['calib']
    monkeypatch.setitem(cw.targets, 'gruen_own', 0.6)                  # out of reach on this engine (own <= ~0.46)
    monkeypatch.setitem(K.MODULE_INVENTED, 'sigma_b_search_max', (0.75, 'test'))
    monkeypatch.setitem(K.MODULE_INVENTED, 'review_gain_max', (None, 'test: off'))
    base = copy.deepcopy(cw.params), cw.items.alpha.copy(), cw.shops.u_s.copy()

    def reset(sig, sigb):
        cw.params = copy.deepcopy(base[0])
        cw.items.alpha[:] = base[1]
        cw.shops.u_s[:] = base[2]
        cw.params.sigma, cw.params.sigma_b = sig, sigb
        K._set_delta(cw)                                               # delta of the reset parameters (rev 1)
        D.pop('gruen_fallback', None)
        D.pop('sigmas', None)
    # (a) the search bound sigma_b <= 0.75 is inside this round's trust region
    reset(0.5, 0.7)
    sig, sigb, gap = K.solve_sigmas(w, C0, wm, paths)
    assert D['gruen_fallback'] == 'own_unreachable' and 'search bound 0.750' in D['gruen_fallback_reason']
    assert sigb == pytest.approx(0.75, abs=1e-9) and 0 <= sig <= sigb
    g = K._gruen(w, C0, wm, paths)
    assert D['gruen_own_gap'] == pytest.approx(g[0] - 0.6, abs=1e-6) and D['gruen_own_gap'] < -K.TOL['gruen'][1]
    assert gap == pytest.approx(g[1] - SPEC['gruen_rival'], abs=1e-6) and D['gruen_fallback_gap'] == gap
    assert D['sigmas']['note'].startswith('own_unreachable')
    assert D['gruen_edge']['by'] == 'sigma_b_bound'                    # rev 1: the bounding constraint is recorded
    # D128 rev 1 (review P2): the own gap (-0.15) is beyond the floor 0.05 (s14 R09 band) -> not met (own gap reported)
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    assert errs['gruen'] == pytest.approx(abs(g[0] - 0.6), abs=1e-9) and errs['gruen'] > 0.05 and not ok
    assert K._d128_check(cw, g[0])[:2] == (True, False)
    # inside the floor it counts as met (s11.3 step 4)
    monkeypatch.setitem(K.MODULE_INVENTED, 'd128_own_floor', (0.2, 'test'))
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    assert errs['gruen'] == 0.0
    # rev 1 (review P1): the flag belongs to the kept (sigma, sigma_b); after the parameters moved it is stale and
    # Gruen is measured strictly (both shares)
    cw.params.sigma -= 0.01
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    g2 = K._gruen(w, C0, wm, paths)
    assert errs['gruen'] == pytest.approx(max(abs(g2[0] - 0.6), abs(g2[1] - SPEC['gruen_rival'])), abs=1e-9)
    assert K._d128_check(cw, g2[0])[2].startswith('stale')
    cw.params.sigma += 0.01
    monkeypatch.setitem(K.MODULE_INVENTED, 'd128_own_floor', (0.05, 'test: default'))
    # (a2) rev 1 (review P1): the closest point is in the stable region only if its FULL-tolerance E_j solve converges;
    # forced to fail there, the point is not declared own_unreachable (Gruen measured strictly)
    reset(0.5, 0.7)
    real = K.solve_alpha_level

    def failing_final(world, c, state, paths, tol=None, max_iter=None, R_hold=None):
        r = real(world, c, state, paths, tol=tol, max_iter=max_iter, R_hold=R_hold)
        return dict(r, E_dev=0.5) if tol is None else r
    monkeypatch.setattr(K, 'solve_alpha_level', failing_final)
    K.solve_sigmas(w, C0, wm, paths)
    monkeypatch.setattr(K, 'solve_alpha_level', real)
    assert D['gruen_fallback'] is False and 'gruen_edge' not in D
    assert 'not valid' in D['sigmas']['note'] and D['sigmas']['d128_invalid_E'] == pytest.approx(0.5)
    # (b) the review-loop gain bounds the stable region before the search bound
    reset(0.5, 0.7)
    monkeypatch.setitem(K.MODULE_INVENTED, 'review_gain_max', (0.4, 'test'))
    sig, sigb, gap = K.solve_sigmas(w, C0, wm, paths)
    assert D['gruen_fallback'] == 'own_unreachable' and 'review-loop gain' in D['gruen_fallback_reason']
    assert sigb < 0.75 - 1e-3
    gains = [v for v in [D['sigmas']['review_gain']] if v is not None]
    assert gains and gains[0] <= 0.4 * 1.05                            # predicted at the full-tolerance solve
    # (c) the trust region (l2 >= 0.6 / 1.5) stops the search before the bound: not declared, the next round goes on
    reset(0.3, 0.4)
    monkeypatch.setitem(K.MODULE_INVENTED, 'review_gain_max', (None, 'test: off'))
    sig, sigb, gap = K.solve_sigmas(w, C0, wm, paths)
    assert D['gruen_fallback'] is False and sigb == pytest.approx(0.6, abs=1e-9)
    assert 'not reached' in D['sigmas']['note']


def test_gruen_search_evaluations_start_from_the_entry_theta(rnd, monkeypatch):
    """D123 rev 2 (round-5 review rebuild): every search evaluation of solve_sigmas starts from the entry
    theta_ref_shop (like alpha, u_s, d_level); solve_alpha_level syncs theta to its iterate, and a failed evaluation
    left a theta behind from which every later evaluation failed too (world 8 apparel: the entry point's E_dev went
    from 2.8e-7 to 0.86 after one failed step)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    par = cw.params
    th0 = np.array(par.theta_ref_shop, copy=True)
    real = K.solve_alpha_level
    seen = []

    def corrupting(world, c, state, paths, tol=None, max_iter=None, R_hold=None):
        p = world.cats[c].params
        seen.append(np.array(p.theta_ref_shop, copy=True))
        r = real(world, c, state, paths, tol=tol, max_iter=max_iter, R_hold=R_hold)
        p.theta_ref_shop = p.theta_ref_shop * 1.7                       # what a diverged solve can leave behind
        return r
    monkeypatch.setattr(K, 'solve_alpha_level', corrupting)
    cw.params.sigma, cw.params.sigma_b = 0.5, 0.65
    K.solve_sigmas(w, C0, wm, paths)
    assert len(seen) >= 3
    for th in seen:
        assert np.allclose(th, th0, rtol=0, atol=0)


def test_gruen_search_invalid_weak_side_and_mirrored_edge(rnd, monkeypatch):
    """D123 rev 2 / D128 rev 1 (d) (round-5 review rebuild, world 8 apparel): own above the target at the entry, the
    inner E_j solve fails at weaker nesting beyond a cliff.  An invalid point on the weak side counts as "own too low"
    for the own secant (bisect back), not "own too high" (which sent the secant to STRONGER nesting and kept the
    entry); the closest valid point next to the cliff is the D128 point, its edge on the weak side ('E_solve')."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    D = cw.diag['calib']
    monkeypatch.setitem(cw.targets, 'gruen_own', 0.2)                 # own far above the target everywhere valid
    monkeypatch.setitem(K.MODULE_INVENTED, 'review_gain_max', (None, 'test: off'))
    D.pop('gruen_fallback', None)
    D.pop('sigmas', None)
    cw.params.sigma, cw.params.sigma_b = 0.6, 0.6
    K._set_delta(cw)
    g_entry = K._gruen(w, C0, wm, paths)
    real = K.solve_alpha_level
    cliff = 0.48                                                        # l2 = 1 - sigma_b beyond which E_j fails

    def cliff_solve(world, c, state, paths, tol=None, max_iter=None, R_hold=None):
        r = real(world, c, state, paths, tol=tol, max_iter=max_iter, R_hold=R_hold)
        if 1 - world.cats[c].params.sigma_b > cliff:
            r = dict(r, E_dev=0.8)
        return r
    monkeypatch.setattr(K, 'solve_alpha_level', cliff_solve)
    K.solve_sigmas(w, C0, wm, paths)
    sg = D['sigmas']
    l2 = 1 - sg['sigma_b']
    assert sg['own'] < g_entry[0] - 0.02                                 # moved to weaker nesting (own down)
    assert cliff - 0.03 < l2 <= cliff + 1e-12, (l2, sg['note'])          # up to the cliff, not past it
    assert D['gruen_fallback'] == 'own_unreachable' and D['gruen_edge']['by'] == 'E_solve'
    assert 'weaker nesting' in D['gruen_fallback_reason'] and D['gruen_own_gap'] > 0


def test_d133_E_residual_factors(rnd):
    """D133 (round 5): residual-form E_j targets -- f_j <- f_j x E_j / E_warm,j for in-window items, step clipped to
    +-3 %, total to +-10 %, only when the measured max E_j error is below 10 %; solve_alpha_level fits E_j x f_j."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    D = cw.diag['calib']
    D.pop('E_resid', None)
    win = K._in_window(cw, wm)
    E = np.asarray(cw.items.E, float)
    Ew = np.where(win, E * 1.02, np.nan)                                # warm end 2 % too elastic
    j = int(np.flatnonzero(win)[0])
    Ew[j] = E[j] * 0.9                                                  # 10 % too low: step clipped to 3 %
    K._update_E_resid(cw, wm, Ew, 0.2)                                  # above the gate: no update
    assert np.all(K._E_resid(cw) == 1.0)
    K._update_E_resid(cw, wm, Ew, 0.05)
    f = K._E_resid(cw)
    assert f[j] == pytest.approx(1.03) and np.allclose(f[win & (np.arange(len(f)) != j)], 1 / 1.02)
    assert np.all(f[~win] == 1.0)
    for _ in range(5):
        K._update_E_resid(cw, wm, Ew, 0.05)
    assert K._E_resid(cw)[j] == pytest.approx(1.1)                      # total clip
    r = K.solve_alpha_level(w, C0, wm, paths)
    Eb = K.shop_elasticities(w, C0, wm, paths)
    fa = K._E_resid(cw)
    assert r['E_dev'] < 1e-3 and np.nanmax(np.abs(Eb[win] / (E[win] * fa[win]) - 1)) < 1e-3
    D.pop('E_resid', None)


def test_solve_betas(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    cw.params.beta_r *= 2.0
    cw.params.beta_n *= 0.5
    K.solve_betas(w, C0, wm, paths)
    er, en, _ = K._beta_responses(w, C0, wm, paths)
    assert er == pytest.approx(w.targets['e_rating'], rel=1e-4)
    assert en == pytest.approx(w.targets['e_nrev'], rel=1e-4)


def test_solve_beta0(rnd):
    w, paths, wm = rnd
    w.cats[C0].params.beta_0 = 0.05
    r = K.solve_beta0(w, C0, wm, paths)
    ratio, _ = K._beta0_ratio(w, C0, wm, paths)
    if str(r.get('note', '')).startswith('bound'):
        # D118: the review-count term alone exceeds 2.0 -> beta_0 = 0, ratio inside the s3 range 1.5-3.7
        assert w.cats[C0].params.beta_0 == 0.0 and 2.0 <= ratio <= 3.7 and r['converged']
    else:
        assert r['converged'] and ratio == pytest.approx(2.0, rel=1e-5)


def test_promo_dummy_uses_E_own(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    cw.params.beta_deal = 2.0
    r = K.solve_deal(w, C0, wm, paths)
    pr = r['_promo']
    dm, _ = pr.dummy(cw.params.beta_deal, r['E_own'])
    assert abs(dm - SPEC['deal_coef']) < 0.002
    # the own-price elasticity is not the shop-wide one (D55): using E_shop would shift the dummy by far more than tol
    E_shop = K.shop_elasticities(w, C0, wm, paths)[pr.js]
    assert np.mean(r['E_own']) > 1.2 * np.mean(E_shop)
    dm_shop, _ = pr.dummy(cw.params.beta_deal, E_shop)
    assert dm_shop - dm > 0.01


def test_solve_loss(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    K.solve_deal(w, C0, wm, paths)
    cw.params.lambda_loss = 0.0
    r = K.solve_loss(w, C0, wm, paths)
    pr = K._Promo(w, C0, wm, paths)
    dip = pr.dip(cw.params.beta_deal, cw.params.lambda_loss)
    if r['note'] == 'solved':
        assert dip == pytest.approx(cw.targets['dip'], rel=2e-3)
        assert 0 < cw.params.lambda_loss <= r['cap'] + 1e-12
    else:
        assert r['note'].startswith(('capped', 'dip at lambda_loss = 0'))


def test_solve_returns(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    cw.params.beta_len, cw.params.rho_pol, cw.params.rho0 = 0.4, 1.5, 0.0
    r = K.solve_returns(w, C0, wm, paths)
    rate, stat, _, _ = K._return_stats(w, C0, wm, paths)
    assert abs(rate - cw.params.ret) < 1e-8
    assert abs(stat) < 0.1 * K.TOL['len_stat'][1], r
    assert K._lift_len(w, C0, wm, paths) == pytest.approx(w.targets['lift_len'], rel=1e-5)


def test_solve_a_rate_is_closed_form(mp_module):
    w = _fake()
    cw = w.cats[C0]
    cw.targets['repeat52'] = 0.27
    r = K.solve_a_rate(w, C0)
    assert abs(r['achieved'] - 0.27) < 1e-9
    assert cw.params.lapse_daily == pytest.approx(math.log(2) / (365 * w.targets['H_lapse']))


# ----------------------------------------------------------------------------------------------------- block C
def test_block_C_hits_ads_targets(rnd, monkeypatch):
    w, paths, wm = rnd
    cw = w.cats[C0]
    par = cw.params
    K.block_C(w, C0, wm, paths)                            # calibrates mu_bid, psi, kappa at the world's e_LR target
    # an e_LR target the stub world can reach (its own e_LR at a_max = 0.2), then restart from a perturbed point.  The
    # DS budgets scale with the e_LR target itself, so the budget rule keeps the world's original target here (else the
    # new target moves the budgets and with them the e_LR curve; on the reference engine the auction then saturates)
    e0 = float(w.targets['e_LR'])
    rb = K.ads.rival_budgets
    monkeypatch.setattr(K.ads, 'rival_budgets', lambda cw_, mk_, rev, cm, e_LR, sx: rb(cw_, mk_, rev, cm, e0, sx))
    snap = K._param_snapshot(cw)
    e_mid, _, _ = K._e_lr_at(w, C0, wm, paths, 0.2)
    K._param_restore(cw, snap)
    w.targets['e_LR'] = e_mid
    par.mu_bid += 0.3
    par.kappa_org_med *= 1.02
    par.a_max = 0.12
    out = K.block_C(w, C0, wm, paths)
    x, r0 = K._base(w, C0, wm, paths)
    assert K._rival_cpc(x, r0) == pytest.approx(par.cpc_ref, rel=2e-3)
    rs = x['rs']
    assert 1 - math.exp(-par.psi * float(np.median(wm.shops.G[rs]))) == pytest.approx(cw.targets['s_aw'], rel=1e-9)
    assert K._share_org(x, r0) == pytest.approx(cw.targets['share_org'], rel=1e-5)
    assert out['a_max']['feasible'], out['a_max']
    assert out['a_max']['e_LR'] == pytest.approx(e_mid, rel=2e-3)
    assert par.thin_bound[0] == pytest.approx(min(1, 1.5 * par.kappa_org_med))


def test_block_C_reports_infeasible_awareness(rnd):
    """R17: an e_LR target outside the reachable range is reported as infeasible (no spurious root)."""
    w, paths, wm = rnd
    w.targets['e_LR'] = 50.0
    out = K.block_C(w, C0, wm, paths)
    assert out['a_max']['feasible'] is False and w.cats[C0].diag['calib']['a_max_feasible'] is False
    assert 0 < w.cats[C0].params.a_max <= 1
    # D106 rev 2 (round 5): without a root the closest grid point is taken among 0.1 <= a_max <= 0.2 (a_max is not
    # identified by its target there), for targets above and below the reachable range alike
    assert 0.1 - 1e-12 <= w.cats[C0].params.a_max <= 0.2 + 1e-12, out['a_max']
    w.cats[C0].diag['calib'].pop('e_LR_scan', None)
    w.targets['e_LR'] = 1e-4
    out = K.block_C(w, C0, wm, paths)
    assert out['a_max']['feasible'] is False and 0.1 - 1e-12 <= w.cats[C0].params.a_max <= 0.2 + 1e-12, out['a_max']


def test_own_e_LR_differs_from_joint(rnd):
    """D57: with business stealing between rivals the own long-run elasticity (one shop's budget +-1 %) exceeds the
    joint one (every rival's budget +-1 %), which nets out the stealing."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    base = K._ss_base(w, C0, wm, paths)
    own = K.own_e_LR(w, C0, base, paths)
    rs = K._rival_shops(cw, base)
    b0 = np.asarray(base.extra[K._PRIV]['budgets'], float)
    rev = {}
    for mult in (1.01, 0.99):
        mk = K._clone(base)
        bud = b0.copy()
        bud[:K.HEAD, rs] *= mult
        _, res, _ = K._ss_iterate(w, cw, mk, paths, -92, x0=K._x_of(cw, base), budgets_fixed=bud, resort=False,
                                  tol=K._mi('elr_tol'))
        rev[mult] = np.asarray(res['revenue_shop'], float)[rs]
    joint = (np.log(rev[1.01]) - np.log(rev[0.99])) / (math.log(1.01) - math.log(0.99))
    assert np.all(np.isfinite(own['e'][rs]))
    assert np.all(own['e'][rs] > joint + 1e-4)


# ----------------------------------------------------------------------------------------------------- block D
def _rev_err(w, paths, mk):
    """max |ln| error of the rivals' TOTAL revenue shares against the Rev_s shares."""
    cw = w.cats[C0]
    x, r = K._base(w, C0, mk, paths)
    rt = np.asarray(r['revenue_shop'], float)
    rs = x['rs']
    a = rt[rs] / rt[rs].sum()
    b = cw.shops.Rev_target[rs] / cw.shops.Rev_target[rs].sum()
    return float(np.max(np.abs(np.log(a / b))))


def _rev1_block_D(w, paths, mk):
    """rev-1 size update (the one D65 replaced): Newton on TOTAL revenue with the frozen-state derivative."""
    cw = w.cats[C0]
    par, sh = cw.params, cw.shops
    x = K._ctx(w, C0, mk)
    rs = x['rs']
    eps = 0.01
    dv = np.zeros((1 + len(rs), x['n']))
    for i, s in enumerate(rs):
        dv[1 + i, x['owner'] == s] = eps
    r = K._eng_rows(w, cw, mk, paths, x['t'], len(dv), row_kw=dict(dv=dv), P=x['P'][None, :])
    rt = np.asarray(r['revenue_shop'], float)
    for i, s in enumerate(rs):
        der = (math.log(rt[1 + i, s]) - math.log(rt[0, s])) / eps
        sh.u_s[s] += math.log(sh.Rev_target[s] / (365 * rt[0, s] * K._scale(r, par))) / der
    med = float(np.median(sh.u_s[rs]))
    sh.u_s[rs] -= med
    par.d_level += med
    K._set_delta(cw)
    K._solve_level(w, C0, mk, paths)


def _grid_steady(w, paths, mk, n=40):
    """steady state of the rivals' customer grids alone (Zd, G, reviews frozen): stationary mass from the new-customer
    inflow at acceptance 0.5; sets rep_shop (repeat share of revenue) of the resulting state."""
    cw = w.cats[C0]
    par = cw.params
    g = mk.rcust
    for _ in range(n):
        x, r = K._base(w, C0, mk, paths)
        inflow = np.asarray(r['new_customers'], float).sum(-1)
        rate = SPEC['occ_mult'] * 0.5 * g.lam[None, :] / 7.0 * np.ones((cw.shops.S, 1))
        new = REF.stationary_mass(inflow, g, par.lapse_daily, rate)
        new[0] = 0.0
        if np.allclose(new, g.mass, rtol=1e-10, atol=0):
            break
        g.mass[:] = new
    rn, rr, _, _ = K._size_stats(cw, mk, r)
    with np.errstate(divide='ignore', invalid='ignore'):
        par.rep_shop = np.where(rn + rr > 0, rr / (rn + rr), 0.0)
    rs = x['rs']
    par.rep = float(rr[rs].sum() / (rn[rs] + rr[rs]).sum())


def test_block_D_converges_with_high_repeat_share(mp_module):
    """DESIGN 7 WP5 (D65): the size block converges on a fake whose rivals' repeat share is ~0.55, the rev-1 update does
    not.  Between rounds only the customer grids re-equilibrate (repeat purchases follow the new-customer inflow, the
    mechanism D65 is about; Zd, G and reviews frozen).  D65 = Newton on NEW-customer revenue with target Rev (1 - rep);
    rev-1 = Newton on TOTAL revenue with the frozen derivative.  DESIGN expects rev-1 to diverge (error x -rep / (1 - rep)
    per round); with acceptance min(1, theta_t / 2 theta_ref) responding to u_s in the frozen state it plateaus instead
    (recorded in calibrate.MODULE_SPEC_NOTES), so the test asserts D65 converges and rev-1 is >= 10x less accurate."""
    import warnings
    warnings.simplefilter('ignore')
    out = {}
    for variant in ('D65', 'rev1'):
        w = _fake(n_rivals=2, items=6, subs=3)
        cw = w.cats[C0]
        cw.targets['repeat52'] = 0.27
        w.targets['H_lapse'] = 2.2
        cw.shops.Rev_target[1:3] = (6e5, 1.8e6)
        paths = PM.build_paths(w, -92, 1460)
        K.init_params(w, C0)
        cw.diag['calib']['track'] = True
        ss = K.steady_state(w, C0, paths, track=('Zd_med', 'psi', 'theta', 'level'))   # sizes NOT tracked
        mk = ss.extra[K._PRIV]['ss_expected']
        errs = []
        reps = []
        for r in range(6):
            _grid_steady(w, paths, mk)
            reps.append(cw.params.rep)
            errs.append(_rev_err(w, paths, mk))
            if variant == 'D65':
                K.block_D(w, C0, mk, paths)
            else:
                _rev1_block_D(w, paths, mk)
        out[variant] = (reps, errs)
    reps, e65 = out['D65']
    assert 0.45 < reps[-1] < 0.70, reps
    assert e65[-1] < 0.01 and e65[-1] < 0.1 * e65[0], e65
    _, e1 = out['rev1']
    # observed (MODULE_SPEC_NOTES): rev-1 plateaus instead of diverging, because repeat acceptance responds to u_s in
    # the frozen state; it stays far less accurate than D65
    assert e1[-1] > 10 * e65[-1], (e1, e65)


def test_M_identity(rnd):
    """s1 / s11.3: sum of the rivals' new-customer revenue = 365 M conv AOV at the calibrated frozen state."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    K.block_D(w, C0, wm, paths)
    x, r = K._base(w, C0, wm, paths)
    rn, un = K._new_revenue(x, r)
    conv = float(r['conv'])
    aov = float(rn[0, x['rs']].sum() / un[0, x['rs']].sum())
    lhs = 365 * rn[0, x['rs']].sum() * K._scale(r, cw.params)
    assert lhs == pytest.approx(365 * cw.params.M * conv * aov, rel=1e-9)
    assert conv == pytest.approx(cw.targets['conv'], rel=1e-6)
    assert cw.params.M == pytest.approx(float(np.sum(cw.shops.Rev_target[x['rs']] * (1 - cw.params.rep_shop[x['rs']])))
                                        / (365 * cw.params.AOV * cw.targets['conv']))


# ----------------------------------------------------------------------------------------------------- post steps
def test_solve_templates_and_R58(rnd):
    w, paths, wm = rnd
    cw = w.cats[C0]
    it = cw.items
    r = K.solve_templates(w, C0, wm, paths)
    assert r['failures'] == [] and r['n'] > 0
    js = np.flatnonzero(~K._in_window(cw, wm))
    ts = K._TemplateState(w, C0, wm, paths, js)
    E = ts.elasticity()
    assert np.max(np.abs(E / it.E[js] - 1)) < 2e-5
    assert np.all(it.units_ref[js] > 0) and np.all(np.isfinite(it.theta_ref[js]))
    # R58: the template back in its calibration state at P = P_j has its calibration units (+-2 %)
    u = ts.per_template(ts.evaluate())
    assert np.max(np.abs(u / it.units_ref[js] - 1)) < 0.02
    # reserve templates: delta has no shop component
    res = it.owner == -1
    assert np.allclose(it.delta[res], cw.params.d_level + it.zeta[res])


def test_solve_c0_matches_real_cost_paths(rnd, monkeypatch):
    """s11.1 step 5: with the REAL logistics (WP2) and paths (WP1), c_D,j(0) of logistics.cost_paths equals m_j for the
    items of every rival shipment without a c0 failure and every offered reserve template; failures are exactly the
    items with c0 <= 0 (rivals -> swap list, reserve -> not offered)."""
    from sim05 import logistics as L
    w, paths, wm = rnd
    K.solve_templates(w, C0, wm, paths)
    for c in CATS:                                        # cost_paths covers every category: give them units
        it = w.cats[c].items
        it.units_ref[:] = np.where(np.isfinite(it.units_ref), it.units_ref, 0.5)
    for k, v in REAL_LOG.items():
        monkeypatch.setattr(L, k, v)
    rpaths = REAL_BUILD_PATHS(w, -92, 1460)
    fails = {}
    for c in CATS:                                        # only C0 has a warm-end market state in this fixture
        fails[c] = K.solve_c0(w, c, wm if c == C0 else None, rpaths)
    cp = L.cost_paths(w, rpaths, 0, 31)
    n_checked = 0
    for c in CATS:
        it, sh = w.cats[c].items, w.cats[c].shops
        fail, n_not = fails[c]
        bad = ~np.isfinite(it.c0) | (it.c0 <= 0)
        assert sorted(fail) == sorted(np.flatnonzero(bad & (it.owner >= 1)).tolist())
        assert n_not == int(np.sum(bad & (it.owner == -1))) and not np.any(it.offered & bad)
        bad_shops = set(int(o) for o in it.owner[bad & (it.owner >= 1)])
        ok = np.isin(it.owner, [s for s in range(1, sh.S) if s not in bad_shops])
        if K._median_rival(sh) not in bad_shops:
            ok |= it.offered
        assert np.allclose(cp[c]['cD'][0][ok], it.m[ok], rtol=1e-9)
        n_checked += int(ok.sum())
        assert np.all(it.q_r >= it.custom_moq)
    assert n_checked > 0


def test_c0_shipment_is_the_calibration_state_sales(rnd, monkeypatch):
    """CD2 (round 5, s11.1 step 5 "每月件数 = 对手在校准状态下的预期月销量"): a rival ships 30 x units_ref of its items
    inside the K_vis window and 0 of the items outside it (their template-method units_ref only serves alpha /
    theta_ref); every item of the shop is costed at the shipment's freight + fees per CBM; q_r of an out-of-window item
    is its custom MOQ; the shipment base reproduces Rev_target (diag ship_rev_ratio)."""
    from sim05 import logistics as L
    w, paths, wm = rnd
    K.solve_templates(w, C0, wm, paths)
    for k, v in REAL_LOG.items():
        monkeypatch.setattr(L, k, v)
    rpaths = REAL_BUILD_PATHS(w, -92, 1460)
    cw = w.cats[C0]
    it = cw.items
    win = K._in_window(cw, wm)
    riv = np.isin(it.owner, K._rival_shops_static(cw))
    # force one shop to have items beyond its window (K_vis = 2 for this test)
    monkeypatch.setitem(K.SPEC, 'K_vis', 2)
    win = K._in_window(cw, wm)
    out = riv & ~win
    assert out.any() and (riv & win).any()
    K.solve_c0(w, C0, wm, rpaths)
    assert np.allclose(it.q_ship[riv & win], 30.0 * it.units_ref[riv & win])
    assert np.all(it.q_ship[out] == 0.0) and np.all(np.isnan(it.q_ship[it.owner == -1]))
    assert np.all(it.q_r[out] == it.custom_moq[out])
    for s in sorted(set(int(o) for o in it.owner[out])):
        js = np.flatnonzero(it.owner == s)
        K._c0_rates(rpaths)
        rate = K._shop_rate_per_cbm(cw, s, market=wm)
        cbm = it.vol_in3[js] * L.IN3_CBM
        ok = np.isfinite(it.c0[js])
        assert np.allclose(it.c0[js][ok], ((it.m[js] - rate * cbm) / (1 + it.duty0[js]))[ok], rtol=1e-9)
    # a shop without a calibration-state shipment (dormant entrant) is screened for D114 swaps at the median rival's
    # shipment rate, where solve_c0 costs its items
    sm = K._median_rival(cw.shops)
    other = [int(s) for s in K._rival_shops_static(cw) if int(s) != int(sm)][0]
    real_ship = K._ship_units
    monkeypatch.setattr(K, '_ship_units', lambda cw_, mk_: np.where(cw_.items.owner == other, 0.0, real_ship(cw_, mk_)))
    assert K._shop_rate_per_cbm(cw, other, market=wm) == pytest.approx(K._shop_rate_per_cbm(cw, sm, market=wm))
    monkeypatch.setattr(K, '_ship_units', real_ship)
    rr = cw.diag['calib']['ship_rev_ratio']
    assert set(rr) == set(int(s) for s in K._rival_shops_static(cw))
    P = K._preg(cw, wm)
    for s, v in rr.items():
        js = np.flatnonzero((it.owner == s) & win)
        assert v == pytest.approx(365.0 * float(np.sum(it.units_ref[js] * P[js])) / float(cw.shops.Rev_target[s]))


def test_solve_passthrough_secant(mp_module):
    """s8: rho_cp / rho_a closed forms per shop, then one world multiplier by secant in <= 4 twin evaluations; the
    reference RivalMarket passes costs through deterministically."""
    import warnings
    warnings.simplefilter('ignore')
    w = __import__('sim05.fakes', fromlist=['tiny_world']).tiny_world()
    for c in CATS:
        w.cats[c].shops.algo[1:] = [False, True, False][:w.cats[c].shops.S - 1]
    paths = REF.build_paths(w, -92, 1460)
    for c in CATS:                                        # consistent c0 (c_D,j(0) = m_j), as after solve_c0
        K.solve_c0(w, c, w.warm[c], paths)
    K.MODULE_INVENTED['passthrough_days'] = (40, 'test')
    try:
        d = K.solve_passthrough(w, paths)
    finally:
        K.MODULE_INVENTED['passthrough_days'] = (365, 's8 / DESIGN 3.2 step 8')
    assert len(d['evals']) <= 4
    assert d['achieved'] == pytest.approx(w.targets['passthrough'], rel=0.02)
    assert d['converged']


def test_backcast_params(base_round):
    w, paths, wm, wh, ss = base_round
    w2 = copy.deepcopy(w)
    bc = K.backcast_params(w2, C0, wm, paths)
    cw = w2.cats[C0]
    mN = REF.mean_arrivals(cw, paths, -1)
    k = 0
    assert bc['h'][k] == pytest.approx(wm.ads.searches_exp[k] / (mN * cw.params.w_dem[k]))
    assert set(bc['brand_end']) == {p for p in cw.shops.public_id if p != 'us'}


# ----------------------------------------------------------------------------------------------------- orchestration
def _all_ok_measure(world, c, state, paths):
    return {k: (1.0, 1.0, 0.0, True) for k in K.TARGETS}


def test_calibrate_world_post_steps(mp_module, monkeypatch):
    """the post-convergence chain (templates, c0, pools, pass-through, backcast, cost_base, freeze) on a fake whose
    loop is declared converged after round 1 (measure patched), and the DIAG_KEYS are filled."""
    import warnings
    warnings.simplefilter('ignore')
    monkeypatch.setattr(K, 'measure', _all_ok_measure)
    monkeypatch.setitem(K.MODULE_INVENTED, 'passthrough_days', (30, 'test'))
    w = _fake(n_rivals=2, items=6, subs=3)
    K.calibrate_world(w, max_rounds=1)
    assert not w.diag['discarded'] and w.diag['converged']
    for k in S.DIAG_KEYS['world']:
        assert k in w.diag, k
    for c in CATS:
        cw = w.cats[c]
        it = cw.items
        assert all(k in cw.diag['calib'] for k in S.DIAG_KEYS['cat_calib'])
        assert np.all(np.isfinite(it.alpha)) and np.all(np.isfinite(it.units_ref)) and np.all(np.isfinite(it.c0))
        assert cw.suppliers is not None and set(np.unique(cw.suppliers.item)) == set(np.flatnonzero(it.offered))
        assert w.cost_base[c]['cD'].shape == (len(w.cost_base[c]['month_start']), it.n)
        assert w.cost_base[c]['month_start'][0] <= -91
        assert isinstance(w.warm[c], S.MarketState) and K._PRIV not in w.warm[c].extra
        assert isinstance(w.warm_history[c], S.WarmHistory)
        assert c in w.backcast and cw.params.h_backcast is not None
        assert np.all(np.isfinite(cw.shops.rho_cp[1:])) and cw.params.thin_bound is not None


def test_calibrate_world_loop_records_rounds(mp_module, monkeypatch):
    """two real rounds of the loop: every round is recorded with target / achieved / error per target; a world that
    does not converge is discarded with (category, target, error) causes and no exception."""
    import warnings
    warnings.simplefilter('ignore')
    w = _fake(n_rivals=2, items=6, subs=3)
    for c in CATS[1:]:
        w.cats.pop(c)
    monkeypatch.setattr(K, 'CATS', (C0,))
    K.calibrate_world(w, max_rounds=2)
    D = w.cats[C0].diag['calib']
    assert 1 <= len(D['rounds']) <= 2
    for rec in D['rounds']:
        assert set(rec['rel_err']) == set(K.TARGETS)
    if w.diag['discarded']:
        assert w.diag['discard_causes'] and all(c == C0 for c, _, _ in w.diag['discard_causes'])
    assert D['rounds'][0]['timing']['steady_state'] > 0


def test_nf_checks_keys(mp_module, monkeypatch):
    import warnings
    import json
    warnings.simplefilter('ignore')
    monkeypatch.setattr(K, 'measure', _all_ok_measure)
    monkeypatch.setitem(K.MODULE_INVENTED, 'passthrough_days', (20, 'test'))
    w = _fake(n_rivals=2, items=6, subs=3)
    K.calibrate_world(w, max_rounds=1)
    out = K.nf_checks(w)
    for r in ('R03', 'R05', 'R09', 'R10', 'R11', 'R13', 'R14', 'R16', 'R22', 'R58', 'R60', 'R61', 'R62', 'R67', 'R72'):
        assert r in out and set(out[r]) == set(CATS), r
    json.dumps(out)
    for c in CATS:
        assert out['R58'][c]['max_abs_dev'] < 0.02
        assert 0 < out['R03'][c]['ratio_sales_weighted'] < 10
        # checker rev 3 (W4 request): R09 carries the D112 rival bound, R16 the D106 a_max_feasible flag
        assert 'rival_bound' in out['R09'][c] and 'a_max_feasible' in out['R16'][c]
        assert out['R16'][c]['a_max_feasible'] == w.cats[c].diag['calib'].get('a_max_feasible')


def test_registries_filled():
    assert len(K.MODULE_INVENTED) >= 20 and all(isinstance(v, tuple) and len(v) == 2 for v in K.MODULE_INVENTED.values())
    assert len(K.MODULE_NOT_IMPLEMENTED) >= 3 and len(K.MODULE_SPEC_NOTES) >= 8
    from sim05 import world as W
    assert W.MODULE_INVENTED and W.MODULE_NOT_IMPLEMENTED and W.MODULE_SPEC_NOTES


# ----------------------------------------------------------------------------------------------------- 2026-11-25 fixes
def test_share_org_counts_new_shoppers_only():
    """D116: returning customers' occasions are not new shoppers' considerations (denominator)."""
    x = dict(rs=np.array([1, 2]))
    res = dict(visits_org=np.array([0.0, 3.0, 1.0]), visits=np.array([0.0, 10.0, 10.0]),
               repeat=dict(occasions_shop=np.array([0.0, 2.0, 0.0])))
    assert np.isclose(K._share_org(x, res), 4.0 / 18.0)
    assert np.isclose(K._share_org_rs(res, np.array([1, 2])), 4.0 / 18.0)


def test_defect_residual_update_has_a_fixed_point(rnd):
    """D108: with warm-end revenue = k x Rev_s the shop correction becomes 1/k in one update and stays there once the
    warm end hits the target (rev 2 multiplied a persistent ratio into the correction every round)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    x, r0 = K._base(w, C0, wm, paths)
    rn, rr, cv, _ = K._size_stats(cw, wm, r0)
    rev_w = 365.0 * (rn + rr) * K._scale(r0, cw.params)
    rs = K._rival_shops(cw, wm)
    cw.diag['calib'].pop('defect', None)
    tgt = np.array(cw.shops.Rev_target, float, copy=True)
    try:
        cw.shops.Rev_target[rs] = rev_w[rs] / 1.2                 # warm end 20 % above target
        d1 = K._defects(cw, None, None, r0, wm)
        assert np.allclose(d1['shop'][rs], 1 / 1.2)
        cw.shops.Rev_target[rs] = rev_w[rs]                       # warm end on target: the correction is kept
        d2 = K._defects(cw, None, None, r0, wm)
        assert np.allclose(d2['shop'][rs], 1 / 1.2)
        d3 = K._defects(cw, None, None, r0, wm, ss_converged=False)
        assert np.allclose(d3['shop'][rs], d2['shop'][rs])
    finally:
        cw.shops.Rev_target[:] = tgt
        cw.diag['calib'].pop('defect', None)


def test_write_ss_state_refreshes_nmed_cache(rnd):
    """bug fix: the steady state refreshes the day-keyed nmed cache whenever it writes the review state (every
    evaluation is on day -92; the stale cache of round 1's cold start biased conv by ~17 %)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    mk = K._clone(wm)
    mk.day = -92
    x = K._x_of(cw, mk)
    _, stars = K._exp_stars(cw)
    mk.extra['demand_nmed'] = (-92, np.full(9, -1.0))
    x['units'] = x['units'] * 3.0
    K._write_ss_state(w, cw, mk, x, stars)
    day, nm = mk.extra['demand_nmed']
    assert day == -92 and not np.allclose(nm, -1.0)


def test_steady_state_get_p_guards_nonpositive_M(rnd):
    """bug fix (math domain error): M <= 0 does not raise inside the steady state; the iterate is reported failed."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    M0 = cw.params.M
    try:
        cw.params.M = 0.0
        mk = K._clone(wm)
        x, res, info = K._ss_iterate(w, cw, mk, paths, -92, x0=K._x_of(cw, mk), track=('u', 'level'), max_iter=3)
        assert info['failed'] and not info['converged']
    finally:
        cw.params.M = M0


def test_theta_def_rival_per_category(mp_module):
    """S11: init_params takes D67 theta_def_rival from suppliers.theta_def_rival_for (textile mix per category)."""
    from sim05 import suppliers
    w = _fake()
    vals = {}
    for c in CATS:
        w.cats[c].params.theta_def_rival = float('nan')            # as catalogue.generate_block_A leaves it
        K.init_params(w, c)
        vals[c] = w.cats[c].params.theta_def_rival
        assert vals[c] == pytest.approx(suppliers.theta_def_rival_for(c, K._offline()))
    assert vals['apparel'] > vals['toys']                          # textile share


def test_build_procs_forced_to_one_in_daemon(monkeypatch):
    """D121: category processes are disabled inside a daemonic process (a multiprocessing.Pool worker)."""
    import multiprocessing as mp
    assert K._build_procs(3) == 3 and K._build_procs(7) == 3 and K._build_procs(1) == 1
    monkeypatch.setattr(mp.current_process(), 'daemon', True, raising=False)
    try:
        assert K._build_procs(3) == 1
    finally:
        monkeypatch.undo()


def test_block_C_residual_form_aims_at_warm_end(rnd):
    """D122: with the round's warm-end measurement in diag, block C aims the FROZEN CPC at target x frozen / warm and psi
    at the predicted warm-end G (here the measured warm-end CPC is 10 % above the frozen one)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    par = cw.params
    K.block_C(w, C0, wm, paths, a_max_search=False)           # frozen CPC on target
    x, r0 = K._base(w, C0, wm, paths)
    c_f = K._rival_cpc(x, r0)
    tgt = float(par.cpc_ref) * K._cidx(paths, x['t'])
    assert c_f == pytest.approx(tgt, rel=2e-3)
    G_w = wm.shops.G.copy()
    cw.diag['calib']['last_meas'] = dict(cpc=1.1 * c_f, s_aw=float(cw.targets['s_aw']), share_org=K._share_org(x, r0))
    out = K.block_C(w, C0, wm, paths, a_max_search=False)
    x, r1 = K._base(w, C0, wm, paths)
    # the secant's corrected objective is on target; the frozen CPC sits ~1/1.1 below it (the kappa step that follows
    # the mu step moves the frozen CPC by ~2 % on the reference engine)
    assert out['mu_bid']['cpc'] == pytest.approx(tgt, rel=2e-3)
    # offset = ln(warm / frozen at the same mu); the frozen CPC at mu0 of this call differs from c_f by the kappa step
    assert math.log(1.05) < out['mu_bid']['residual_offset'] < math.log(1.15)
    assert K._rival_cpc(x, r1) == pytest.approx(tgt / 1.1, rel=3e-2) and K._rival_cpc(x, r1) < tgt / 1.05
    assert out['psi']['residual']
    rs = x['rs']
    assert 1 - math.exp(-par.psi * float(np.median(wm.shops.G[rs]))) == pytest.approx(cw.targets['s_aw'], rel=1e-9)
    cw.diag['calib'].pop('last_meas', None)


def _copy_round(w, wm):
    w2 = copy.deepcopy(w)
    wm2 = K._clone(wm)
    wm2.extra[K._PRIV] = copy.deepcopy(wm.extra.get(K._PRIV, {}))
    return w2, wm2


def test_d129_kappa_step_halved_after_sign_flip(rnd):
    """D129 (round 5): block C (v) halves the ln kappa_org_med step when the warm-end share_org log error changed sign
    since the previous round (and is >= 1 %); same sign or no previous error: the full residual step."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    x, r0 = K._base(w, C0, wm, paths)
    so_t = float(cw.targets['share_org'])
    c_f = K._rival_cpc(x, r0)
    lk0 = math.log(cw.params.kappa_org_med)

    def run(prev_err):
        w2, wm2 = _copy_round(w, wm)
        D = w2.cats[C0].diag.setdefault('calib', {})
        D['last_meas'] = dict(cpc=c_f, s_aw=float(cw.targets['s_aw']), share_org=1.1 * so_t)   # warm end 10 % high
        if prev_err is None:
            D.pop('share_org_werr', None)
        else:
            D['share_org_werr'] = prev_err
        out = K.block_C(w2, C0, wm2, paths, a_max_search=False)
        return math.log(w2.cats[C0].params.kappa_org_med), out['kappa']['damp'], D['share_org_werr']
    lk_full, d_full, e_rec = run(None)
    assert d_full == 1.0 and e_rec == pytest.approx(math.log(1.1))      # the round's error is stored for the next
    assert lk_full < lk0 - 1e-3                                         # share_org too high -> kappa down
    lk_same, d_same, _ = run(0.05)                                      # same sign as last round
    assert d_same == 1.0 and lk_same == pytest.approx(lk_full, abs=1e-12)
    lk_flip, d_flip, _ = run(-0.05)                                     # sign flip -> half step
    assert d_flip == K._mi('kappa_damp') == 0.5
    assert lk_flip - lk0 == pytest.approx(0.5 * (lk_full - lk0), rel=1e-9)
    lk_small, d_small, _ = run(-0.005)                                  # previous error below 1 %: still a flip
    assert d_small == 0.5


def _gruen_flag(D, par, fb, note):
    D['gruen_fallback'] = fb
    D['gruen_own_gap'] = 0.0
    D['gruen_fallback_gap'] = 0.0
    for k in ('gruen_fallback_reason', 'gruen_edge'):
        D.pop(k, None)
    D['sigmas'] = dict(note=note, own=0.45, rival=0.1, none=0.45, sigma=par.sigma, sigma_b=par.sigma_b, inner={})


def _stub_sigmas(seen, e_dev):
    """solve_sigmas stand-in: moves sigma = sigma_b by +0.05 (beta / l2 kept) and declares a D128 own_unreachable point
    with the given full-tolerance inner E_dev; records the state it was called in."""
    def stub(world, c, state, paths):
        cw = world.cats[c]
        par = cw.params
        D = cw.diag['calib']
        seen.setdefault('alpha_in', cw.items.alpha.copy())
        seen['calls'] = seen.get('calls', 0) + 1
        l2o = 1 - par.sigma_b
        par.sigma_b = par.sigma = min(par.sigma_b + 0.05, 0.85)
        par.beta_r *= (1 - par.sigma_b) / l2o
        par.beta_n *= (1 - par.sigma_b) / l2o
        K._set_delta(cw)
        D['gruen_fallback'] = 'own_unreachable'
        D['gruen_own_gap'], D['gruen_fallback_gap'] = -0.02, -0.2
        D['gruen_fallback_reason'] = 'test'
        D['gruen_edge'] = dict(by='review_gain')
        D['sigmas'] = dict(note='own_unreachable: test', own=0.43, rival=0.11, none=0.46, sigma=par.sigma,
                           sigma_b=par.sigma_b, inner=dict(E_dev=e_dev))
        return par.sigma, par.sigma_b, -0.2
    return stub


def test_d110_rejection_restores_the_gruen_flag(rnd, monkeypatch):
    """D128 rev 1 (round-5 review P1, regression): when block B's D110 guard rejects a solve_sigmas update (the full
    E_j solve at the new sigmas failed), the Gruen classification is restored with the parameters -- the round-start
    flag, not the rejected point's own_unreachable -- so neither the sweep check nor measure counts Gruen as met at
    sigmas that are not the D128 point (v2_partial world 4 accessories converged with own 0.042 this way)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    par = cw.params
    D = cw.diag['calib']
    _gruen_flag(D, par, False, 'round start')
    s0 = (par.sigma, par.sigma_b, par.beta_r, par.beta_n)
    seen = {}
    monkeypatch.setattr(K, 'solve_sigmas', _stub_sigmas(seen, 0.9))
    out = K.block_B(w, C0, wm, paths)
    assert seen['calls'] >= 1 and all((sw['rejected'] or {}).get('after') == 'sigmas' for sw in out['sweeps'])
    assert (par.sigma, par.sigma_b) == pytest.approx(s0[:2])
    assert D['gruen_fallback'] is False and 'gruen_edge' not in D and 'gruen_fallback_reason' not in D
    assert D['sigmas']['note'] == 'round start' and D['sigmas']['sigma_b'] == pytest.approx(par.sigma_b)
    g = K._gruen(w, C0, wm, paths)
    strict = max(abs(g[0] - SPEC['gruen_own']), abs(g[1] - SPEC['gruen_rival']))
    chk = out['sweeps'][0].get('check')
    if chk is not None:
        assert chk['gruen'] > 0                                         # rev 3 code: 0.0 (stale own_unreachable)
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    assert errs['gruen'] == pytest.approx(strict, abs=1e-9)
    # a flag left behind at other sigmas (no restore) is stale: measured strictly as well
    D['gruen_fallback'] = 'own_unreachable'
    D['sigmas'] = dict(D['sigmas'], sigma=par.sigma + 0.05, sigma_b=par.sigma_b + 0.05, own=g[0])
    ok, errs = K._b_targets_ok(w, C0, wm, paths)
    assert errs['gruen'] == pytest.approx(strict, abs=1e-9)


def test_d130_partial_keep_after_failed_final_E_solve(rnd, monkeypatch):
    """D130 (round 5): when the final E_j solve of block B fails (E_dev >= b_reject_E), the state after the FIRST
    alpha_level solve is kept (alpha, u_s, d_level), with sigma, sigma_b, beta_r, beta_n, beta_0 at the round start,
    the promotion / return / repeat solves run on it, 'B_E_partial' is recorded -- and (rev 1) the Gruen diag keys
    are the round-start ones, not those of the discarded sigma update."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    par = cw.params
    D = cw.diag['calib']
    D.pop('failures', None)
    _gruen_flag(D, par, True, 'round start (rival fallback)')
    p0 = {k: getattr(par, k) for k in ('sigma', 'sigma_b', 'beta_r', 'beta_n', 'beta_0')}
    seen = {}
    monkeypatch.setattr(K, 'solve_sigmas', _stub_sigmas(seen, 1e-4))            # accepted by the D110 check
    real = K.solve_alpha_level
    calls = []

    def alpha_level(world, c, state, paths, tol=None, max_iter=None, R_hold=None):
        calls.append(1)
        if len(calls) == 1:
            return real(world, c, state, paths, tol=tol, max_iter=max_iter, R_hold=R_hold)
        world.cats[c].items.alpha[:] *= 1.3                                     # a diverged solve moves alpha
        return dict(E_dev=0.9, conv_dev=0.5)
    monkeypatch.setattr(K, 'solve_alpha_level', alpha_level)
    monkeypatch.setattr(K, 'solve_betas', lambda world, c, state, paths: setattr(
        world.cats[c].params, 'beta_n', world.cats[c].params.beta_n * 1.2) or {})
    monkeypatch.setattr(K, 'solve_beta0', lambda world, c, state, paths: setattr(
        world.cats[c].params, 'beta_0', world.cats[c].params.beta_0 + 0.3) or {})
    D['last_E_err'] = 0.05
    out = K.block_B(w, C0, wm, paths)
    assert 'D130' in out['restored'] and 'B_E_partial' in D['failures'] and 'B_E' not in D['failures']
    for k, v in p0.items():
        assert getattr(par, k) == pytest.approx(v, abs=1e-15), k
    assert np.allclose(cw.items.alpha, seen['alpha_in'], equal_nan=True)     # state after the first alpha_level
    assert 'deal' in out and 'returns' in out and 'a_rate' in out             # the rest of block B ran on it
    assert D['gruen_fallback'] is True and D['sigmas']['note'] == 'round start (rival fallback)'
    assert 'gruen_edge' not in D and D['gruen_own_gap'] == 0.0
    # b_partial_keep off: the whole block B is discarded (round-start alpha)
    w2, paths2, wm2 = w, paths, wm
    D.pop('failures', None)
    a_start = cw.items.alpha.copy()
    calls.clear()
    seen.clear()
    monkeypatch.setitem(K.MODULE_INVENTED, 'b_partial_keep', (False, 'test'))
    out = K.block_B(w2, C0, wm2, paths2)
    assert 'discarded' in out['restored'] and D['failures'] == ['B_E']
    assert np.allclose(cw.items.alpha, a_start, equal_nan=True) and D['gruen_fallback'] is True


def test_swap_initialises_alpha_from_host_ratio(rnd):
    """D114 + W1: a swapped-in template starts from E x the host's units-weighted alpha / E (not from the reserve row's
    start alpha, which made the template take over its shop at strong nesting)."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    it = cw.items
    win = K._in_window(cw, wm)
    j = int(np.flatnonzero(win & (it.owner >= 1))[0])
    s = int(it.owner[j])
    cand = np.flatnonzero((it.owner == -1) & (it.sub == it.sub[j]))
    if not len(cand):
        pytest.skip('no reserve template in the subcategory of the fake')
    ratio = K._alpha_ratio(cw, wm, s)
    from sim05 import catalogue as CAT
    mp = pytest.MonkeyPatch()
    mp.setattr(CAT, 'swap_candidates', lambda cw_, j_, rate, tried=(), margin=0.1: (cand[:1], np.ones(1)))
    mp.setattr(K, '_shop_rate_per_cbm', lambda cw_, s_, c0=None, market=None: 900.0)     # the reference engine stubs logistics
    try:
        done, stuck = K.swap_c0_failures(w, C0, wm, paths, [j], attempt=0)
    finally:
        mp.undo()
    assert done and not stuck
    assert it.alpha[j] == pytest.approx(it.E[j] * ratio)
    assert np.isfinite(it.alpha[cand[0]]) and it.alpha[cand[0]] > 0


def test_steady_state_tracks_theta_ref_every_round(rnd):
    """D115 (verified variant, ss_track_theta): later rounds' controlled steady states also track theta_ref_shop."""
    w, paths, wm = rnd
    cw = w.cats[C0]
    cw.diag['calib']['track'] = False
    cw.params.theta_ref_shop = cw.params.theta_ref_shop * 1.7
    ss = K.steady_state(w, C0, paths, init=wm.extra[K._PRIV].get('ss_expected') or wm)
    base = ss.extra[K._PRIV]['ss_expected']
    x, r0 = K._base(w, C0, base, paths)
    th = np.transpose(np.asarray(r0['theta'], float).reshape(3, x['Sn'], 9), (1, 2, 0))
    rs = x['rs']
    ok = np.isfinite(th[rs]) & (th[rs] > 0)
    assert np.allclose(cw.params.theta_ref_shop[rs][ok], th[rs][ok], rtol=1e-3)
