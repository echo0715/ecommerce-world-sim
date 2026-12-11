"""Architect-owned smoke tests of the frozen interfaces (keep passing while packages are implemented)."""
import importlib
import time

import numpy as np

MODULES = ['sim05', 'sim05.constants', 'sim05.common', 'sim05.state', 'sim05.interface', 'sim05.provenance',
           'sim05.paths', 'sim05.ledger', 'sim05.finance', 'sim05.aftersales', 'sim05.catalogue', 'sim05.logistics',
           'sim05.suppliers', 'sim05.procurement', 'sim05.wholesale', 'sim05.fulfilment', 'sim05.demand', 'sim05.ads',
           'sim05.rivals', 'sim05.calibrate', 'sim05.world', 'sim05.tools', 'sim05.policies', 'sim05.policies.base',
           'sim05.policies.forecast', 'sim05.policies.baseline', 'sim05.policies.strategies', 'sim05.policies.tuning',
           'sim05.sim', 'sim05.run', 'sim05.fakes', 'accept_v05']


def test_import_all_fast():
    t0 = time.time()
    for m in MODULES:
        mod = importlib.import_module(m)
        if m not in ('sim05', 'sim05.constants', 'sim05.common', 'sim05.state', 'sim05.interface', 'sim05.fakes',
                     'accept_v05', 'sim05.policies'):
            assert hasattr(mod, 'MODULE_INVENTED') and hasattr(mod, 'MODULE_NOT_IMPLEMENTED') \
                and hasattr(mod, 'MODULE_SPEC_NOTES'), m
    assert time.time() - t0 < 5.0


def test_v04_implicit_constants_equal_v05():
    import sim_v04 as v
    from sim05.constants import SPEC
    assert v.SPEC['dim_divisor'] == SPEC['dim_divisor_2023']
    assert v.SPEC['postage_list'] == SPEC['postage_lists'][0]
    assert v.SPEC['templates_per_sub'] == SPEC['templates_per_sub']
    assert v.SPEC['cat_price'] == SPEC['cat_price'] and v.SPEC['band_z'] == SPEC['band_z']
    assert v.SPEC['pack_lb'] == SPEC['pack_lb'] and tuple(v.SPEC['case_pack']) == tuple(SPEC['case_pack'])
    assert v.SPEC['share99_apparel'] == SPEC['share99_apparel'] and v.SPEC['density_med'] == SPEC['density_med']


def test_w_dem_normalised():
    from sim05.constants import W_DEM
    for c, w in W_DEM.items():
        assert abs(sum(w.values()) - 1) < 1e-12 and len(w) == 9
    assert abs(W_DEM['toys']['T8'] - 0.15) < 1e-12 and abs(W_DEM['accessories']['E1'] - 0.346) < 1e-3


def test_stream_keys_scope():
    from sim05.common import stream_key, Purpose, uniforms
    a = stream_key(1, 0, 5, Purpose.SHOPPER, 3)
    b = stream_key(1, 1, 5, Purpose.SHOPPER, 3)
    assert a != b
    assert stream_key(1, 0, 5, Purpose.RIVAL_PROMO, 2) == stream_key(1, 7, 5, Purpose.RIVAL_PROMO, 2)
    u = uniforms(a, np.arange(10))
    assert np.all((u >= 0) & (u < 1)) and np.array_equal(u, uniforms(a, np.arange(10)))


def test_fake_world_shapes():
    from sim05.fakes import tiny_world
    from sim05 import state as S
    w = tiny_world()
    for c, cw in w.cats.items():
        it, sh, m = cw.items, cw.shops, w.warm[c]
        assert isinstance(m, S.MarketState) and m.items.n == it.n and m.shops.S == sh.S
        assert np.all(it.P_ref > 0) and np.all(np.isfinite(it.m)) and np.all(it.m > 0)
        assert len(m.ads.terms) == 9 + sh.S and m.ads.bid.shape == (9 + sh.S, sh.S)
        assert cw.suppliers.U > 0 and np.all(it.owner[cw.suppliers.item] == -1)


def test_accept_rows_and_jobs():
    import accept_v05 as A
    assert len(A.ROWS) == 84
    # round 2 (finalize_eplus): the world list is explicit (bank2's accepted seeds; FAKE_WORLDS for tests) and the R81
    # twin b0express adds one run per world
    W = list(getattr(A, 'FAKE_WORLDS', None) or A.WORLDS)
    J = A.job_list(W)
    assert sum(1 for j in J if j[0] == 'run') == 684 + (len(W) if 'b0express' in getattr(A, 'STRATS', ()) else 0)
    assert sum(1 for j in J if j[0] == 'branch') == 24 and ('wb', 1, 0, 'dup') in J
    assert len(set(A.jkey(j) for j in J)) == len(J)                      # unique cache keys
    assert A.choose_cuts(W, 90.0, 9) == []                                # rev-2 plan fits at 90 s / run
    cuts = A.choose_cuts(W, 120.0, 9)
    assert A.predict_wall(A.job_list(W, cuts), 120.0, 9) <= A.BUDGET_WALL_S


def test_rev2_rng_layout():
    from sim05.common import SLOT, order_uid, WG, gen, Purpose, WORLD_PURPOSES
    vals = [v for k, v in SLOT.items() if not k.endswith('_BASE')]
    assert len(vals) == len(set(vals)) and max(vals) < SLOT['SHOP_BASE'] and SLOT['SHOP_BASE'] + 16 <= SLOT['OUT_BASE']
    ids = np.arange(1000, dtype=np.uint64) + np.uint64(123456789)
    a, b = order_uid('new', ids), order_uid('repeat', ids, 1)
    assert len(set(a.tolist()) | set(b.tolist())) == 2000
    assert len(set(WG.values())) == len(WG)
    x = gen(5, 'threepl', 1).random()
    y = gen(5, 'credit', 0).random()
    assert x != y                                                         # separate seed elements, no '+ ci' collision
    assert Purpose.RIVAL_REVIEW in WORLD_PURPOSES and Purpose.QUEUE not in WORLD_PURPOSES


def test_rev2_fakes_and_view():
    from sim05.fakes import realistic_world, FakeView
    from sim05 import interface as I, state as S
    w = realistic_world()
    for c, cw in w.cats.items():
        assert cw.items.n == 6 * 45 + 540 and cw.items.theta_ref.shape == (cw.items.n, S.NSEG)
        assert cw.params.theta_ref_shop.shape == (cw.shops.S, S.NSUB, S.NSEG)
        assert np.all(cw.shops.sub_counts[1:7] > 0)                       # every rival in all 9 subcategories
        assert isinstance(w.warm_history[c], S.WarmHistory) and w.cost_base[c]['cD'].shape[1] == cw.items.n
    v = FakeView(w, t=0)
    for name in [m for m in dir(I.SimViewProtocol) if not m.startswith('_') and callable(getattr(I.SimViewProtocol, m))]:
        assert callable(getattr(v, name, None)), name
    shop = v.rival_shops('toys')[0]
    assert v.rival_listing(shop, 0) and v.platform_listings('T1')


def test_rev2_constants():
    from sim05.constants import INVENTED, DELTA_Z_DAY, SHOCK_CATALOGUE
    assert INVENTED['postage_days']['2024-07-14'] == 194
    assert abs(DELTA_Z_DAY - 0.000577) < 1e-6
    assert all({'name', 'series', 'kind', 'value'} <= set(e) for e in SHOCK_CATALOGUE)
