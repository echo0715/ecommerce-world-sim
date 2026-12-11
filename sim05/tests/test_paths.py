"""WP1 tests: paths (s11.5 exogenous series, postage schedule, r_f compounding, shocks)."""
import math

import numpy as np
import pytest

from sim05 import paths as Pa
from sim05.constants import SPEC, INVENTED, SHOCK_CATALOGUE
from sim05.fakes import tiny_world

W = tiny_world()


@pytest.fixture(scope='module')
def P():
    return Pa.build_paths(W, -91, 1278)


def test_postage_dates(P):
    sch = Pa.postage_schedule()
    assert [(d, k) for d, k, _ in sch[1:]] == [(194, '2024-07-14'), (558, '2025-07-13'), (747, '2026-01-18'),
                                               (922, '2026-07-12'), (1006, '2026-10-04_peak'), (1113, '2026-07-12')]
    assert P.postage_table(0) == ('2023-07-09', 166.0) and P.postage_table(-91) == ('2023-07-09', 166.0)
    assert P.postage_table(193) == ('2023-07-09', 166.0) and P.postage_table(194) == ('2024-07-14', 166.0)
    assert P.postage_table(921) == ('2026-01-18', 166.0) and P.postage_table(922) == ('2026-07-12', 139.0)
    assert P.postage_table(1005)[0] == '2026-07-12' and P.postage_table(1006) == ('2026-10-04_peak', 139.0)
    assert P.postage_table(1112)[0] == '2026-10-04_peak' and P.postage_table(1113) == ('2026-07-12', 139.0)
    assert P.postage_table(1277) == ('2026-07-12', 139.0)
    assert set(k for _, k, _ in sch) == set(SPEC['postage_lists'])
    # every list key is a sim_v04 rate table
    from sim05 import common as C
    assert all(k in C.RATE_TABLES for _, k, _ in sch)


def test_rf_compounding(P):
    r = SPEC['r_f_yr'] / 365.0
    for T in (912, 1000, 1095):
        assert abs(P.compound_rf(-1, T + 182) / (1 + r) ** (T + 183) - 1) < 1e-12
    assert P.compound_rf(5, 5) == 1.0 and P.compound_rf(7, 3) == 1.0
    assert abs(P.compound_rf(0, 1) - (1 + r)) < 1e-15
    a, b, c = -50, 400, 1200
    assert abs(P.compound_rf(a, b) * P.compound_rf(b, c) / P.compound_rf(a, c) - 1) < 1e-13
    # outside the built span the constant SPEC rate applies
    Q = Pa.build_paths(W, 0, 100)
    assert abs(Q.compound_rf(-10, 200) / (1 + r) ** 210 - 1) < 1e-12
    assert np.all(P.s['r_f'] == r) and np.all(P.s['prime'] == SPEC['prime_yr'])


def test_levels_determinism_and_span_independence(P):
    i0 = P.ix(0)
    assert P.s['cpi'][i0] == 1.0 and P.s['cpc_index'][i0] == 1.0
    assert P.s['fax'][i0] == SPEC['FAX'] and P.s['lcl'][i0] == SPEC['lcl_rate'] and P.s['fbx'][i0] == SPEC['fbx_feu']
    assert abs(P.s['cpi'][P.ix(365)] - 1.025) < 1e-12
    assert abs(P.s['lcl'] / SPEC['lcl_rate'] - P.s['fbx'] / SPEC['fbx_feu']).max() < 1e-12   # shared ocean residual
    assert P.s['pi_late'][P.ix(303)] == INVENTED['pi_late'] and P.s['pi_late'][P.ix(304)] == INVENTED['pi_late_peak']
    assert P.s['pi_late'][P.ix(-1)] == INVENTED['pi_late_peak'] and P.s['L_door'][0] == SPEC['L_door']
    Q = Pa.build_paths(W, -91, 1278)
    for k in P.s:
        assert np.array_equal(P.s[k], Q.s[k]), k
    R = Pa.build_paths(W, 100, 400)                                     # day t never depends on the span
    for k in ('X', 'cpc_index', 'fax', 'lcl', 'cpi'):
        assert np.allclose(R.s[k], P.s[k][P.ix(100):P.ix(400)], rtol=0, atol=1e-12), k
    for c in P.cat:
        assert np.allclose(R.cat[c]['Z'], P.cat[c]['Z'][P.ix(100):P.ix(400)], rtol=0, atol=1e-12)
    # world-level: another world seed differs; Z per category differs; z_neutral
    W2 = tiny_world(seed=1)
    assert not np.allclose(Pa.build_paths(W2, -91, 1278).cat['toys']['Z'], P.cat['toys']['Z'])
    assert not np.allclose(P.cat['toys']['Z'], P.cat['apparel']['Z'])
    Z0 = Pa.build_paths(W, -91, 1278, z_neutral=True)
    assert all(np.all(Z0.cat[c]['Z'] == 1.0) for c in Z0.cat)
    lz = np.log(P.cat['toys']['Z'])
    assert abs(lz).max() < 8 * INVENTED['sigma_Z'] / math.sqrt(1 - INVENTED['phi_Z'] ** 2)
    with pytest.raises(ValueError):
        Pa.build_paths(W, -3000, 0)
    at = P.at(10)
    assert set(Pa.SERIES) <= set(at) and at['postage_key'] == '2023-07-09' and set(at['Z']) == set(P.cat)


def test_step_shocks_and_tariff(P):
    sh = [dict(series='tariff_extra', day=540, add=0.20),
          dict(series='tariff_extra', day=100, end=200, add=0.05, hts='9503.00.0073'),
          dict(series='freight', day=300, end=330, mult=2.0),
          dict(series='cpi', day=50, end=80, trend=0.5),
          dict(series='demand_mult', day=10, end=20, mult=1.3, cat='toys')]
    Q = Pa.build_paths(W, -91, 1278, shocks=sh)
    assert Q.tariff('x', 0.1, 539) == pytest.approx(0.1) and Q.tariff('x', 0.1, 540) == pytest.approx(0.3)
    assert Q.tariff('9503.00.0073', 0.0, 150) == pytest.approx(0.05) and Q.tariff('9503.00.0073', 0.0, 200) == 0.0
    assert np.allclose(Q.tariff_vec(['x', '9503.00.0073'], [0.1, 0.0], 150), [0.1, 0.05])
    i = Q.ix(310)
    assert Q.s['fax'][i] == pytest.approx(2 * P.s['fax'][i]) and Q.s['fbx'][i] == pytest.approx(2 * P.s['fbx'][i])
    assert Q.s['ocean_shock'][i] and not Q.s['ocean_shock'][Q.ix(330)] and not P.s['ocean_shock'].any()
    lvl = Q.s['cpi'] / P.s['cpi']                                          # trend shock: level persists after the end
    assert lvl[Q.ix(49)] == pytest.approx(1.0) and lvl[Q.ix(79)] == pytest.approx(1.5 ** (30 / 365))
    assert lvl[Q.ix(1000)] == pytest.approx(1.5 ** (30 / 365))
    assert Q.cat['toys']['demand_mult'][Q.ix(15)] == pytest.approx(1.3) and Q.cat['apparel']['demand_mult'].max() == 1.0
    with pytest.raises(ValueError):
        Pa.build_paths(W, 0, 100, shocks=[dict(series='nope', day=1, add=1.0)])


def _active(sh, t):
    return sh['day'] <= t < (sh['end'] if sh['end'] is not None else 10 ** 9)


def test_catalogue_shocks_one_per_series_and_deterministic():
    n_tot = 0
    for seed in range(1, 41):
        a = Pa.catalogue_shocks(seed)
        assert a == Pa.catalogue_shocks(seed)                              # deterministic in the seed
        n_tot += len(a)
        assert len(set(x['name'] for x in a)) == len(a)                     # without replacement
        for x in a:
            assert 0 <= x['day'] < 1277 and x['series'] in {e['series'] for e in SHOCK_CATALOGUE}
        for t in range(0, 1277, 3):
            act = [x['series'] for x in a if _active(x, t)]
            assert len(act) == len(set(act)), (seed, t, act)
    assert Pa.catalogue_shocks(1) != Pa.catalogue_shocks(2)
    # Poisson(1.5 / yr x 3.5 yr) capped at the 10 catalogue events: mean ~ 5.1
    assert 3.5 < n_tot / 40 < 6.5
    # applying a catalogue draw: shaped tariff event with its spike, freight event flags the ocean shock
    ev = [dict(e, day=100, end=None) for e in SHOCK_CATALOGUE if e['name'] in ('tariff_2025', 'freight_2021')]
    Q = Pa.build_paths(W, -91, 1278, shocks=ev)
    te = Q.tariff_extra['*']
    assert te[Q.ix(99)] == 0 and 0 < te[Q.ix(110)] < 0.2 and te[Q.ix(130)] == pytest.approx(0.20)
    assert te[Q.ix(170)] == pytest.approx(0.20 + 1.25) and te[Q.ix(200)] == pytest.approx(0.20)
    base = Pa.build_paths(W, -91, 1278)
    r = Q.s['fbx'] / base.s['fbx']
    assert r[Q.ix(99)] == 1.0 and r[Q.ix(100 + 365 + 60)] == pytest.approx(8.0) and Q.s['ocean_shock'].any()
    assert Q.s['fax'][Q.ix(500)] == base.s['fax'][Q.ix(500)]              # air is a separate catalogue event
