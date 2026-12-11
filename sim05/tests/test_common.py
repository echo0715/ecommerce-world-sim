"""WP1 tests: common (calendar, RNG streams, uids) and provenance."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from sim05 import common as C
from sim05.constants import INVENTED

CHECKS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------------------------------------ calendar
def test_month_start_index_and_firsts():
    starts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    assert list(C.MONTH_START_DOY) == starts
    for y in (0, 1, 2, 3):
        for m, s in enumerate(starts):
            d0 = C.year_start(y) + s
            for t in (d0, d0 + C.days_in_month(d0) - 1):
                assert C.month_start(t) == d0
                assert C.month_index(t) == (y - 1) * 12 + m
                assert C.month_of(t) == m
    assert C.month_start(-1) == -31 and C.month_index(-1) == -1 and C.month_index(0) == 0
    assert C.first_of_months(-91, 1277 + 1)[:4] == [-61, -31, 0, 31]
    assert len(C.first_of_months(0, 365)) == 12 and len(C.first_of_months(0, 1278)) == 43
    assert C.first_of_months(5, 5) == [] and all(C.is_first_of_month(d) for d in C.first_of_months(-400, 1500))
    assert C.weekday(0) == 0 and C.weekday(-1) == 6 and C.doy(-1) == 364 and C.year_of(-1) == 0


def _wd_of_month(d):
    return C.weekday(d), d - C.month_start(d)


def test_federal_holidays_rules():
    for y in range(0, 6):
        h = sorted(C.federal_holidays(y))
        assert len(h) == 11
        assert all(C.weekday(d) < 5 for d in h)                       # observed days are weekdays
        ys = C.year_start(y)
        rel = [d - ys for d in h]
        # MLK, Presidents: 3rd Monday of Jan / Feb; Memorial: last Monday of May; Labor 1st Monday Sep;
        # Columbus 2nd Monday Oct; Thanksgiving 4th Thursday Nov
        mlk = [d for d in h if C.month_of(d) == 0 and C.weekday(d) == 0 and 14 <= d - ys <= 20]
        assert len(mlk) == 1
        thanks = [d for d in h if C.month_of(d) == 10 and C.weekday(d) == 3 and d - C.month_start(d) >= 21]
        assert len(thanks) == 1 and thanks[0] - C.month_start(thanks[0]) <= 27
        mem = [d for d in h if C.month_of(d) == 4]
        assert len(mem) == 1 and C.weekday(mem[0]) == 0 and mem[0] - C.month_start(mem[0]) >= 24
        lab = [d for d in h if C.month_of(d) == 8]
        assert len(lab) == 1 and C.weekday(lab[0]) == 0 and lab[0] - C.month_start(lab[0]) < 7
        col = [d for d in h if C.month_of(d) == 9]
        assert len(col) == 1 and 7 <= col[0] - C.month_start(col[0]) < 14
        # fixed dates within one day of the nominal date (observed shift), Christmas = doy 358 +- 1
        assert any(abs(r - 358) <= 1 for r in rel) and any(abs(r - 184) <= 1 for r in rel)
    # day 0 = Monday 1 January year 1 -> New Year's Day is a holiday; year 6 starts on a Saturday -> observed Friday
    assert 0 in C.federal_holidays(1)
    y = next(y for y in range(2, 30) if C.weekday(C.year_start(y)) == 5)
    assert C.year_start(y) - 1 in C.federal_holidays(y) and not C.is_business_day(C.year_start(y) - 1)


def test_business_days():
    assert not C.is_business_day(0)                                   # New Year, Monday
    assert [C.is_business_day(t) for t in range(1, 8)] == [True, True, True, True, False, False, True]
    assert C.add_business_days(1, 0) == 1 and C.add_business_days(0, 0) == 1     # non-business t -> next business day
    assert C.add_business_days(1, 3) == 4 and C.add_business_days(2, 3) == 7     # Wed + 3 -> Mon (weekend skipped)
    assert C.add_business_days(5, 1) == C.add_business_days(7, 1) == 8          # Saturday counts from Monday
    mlk = sorted(d for d in C.federal_holidays(1) if C.month_of(d) == 0 and d > 0)[0]
    fri = mlk - 3
    assert C.weekday(fri) == 4 and C.add_business_days(fri, 1) == mlk + 1        # Friday + 1 skips weekend + MLK
    assert C.add_business_days(fri, 4) == mlk + 4 and C.add_business_days(fri, 5) == mlk + 7   # Tue..Fri, Mon


# ------------------------------------------------------------------------------------------------ RNG
def test_stream_keys_independent_of_call_order():
    ids = np.arange(50, dtype=np.uint64) + np.uint64(10 ** 9)
    keys = [(1, 0, 5, C.Purpose.SHOPPER, 3), (1, 0, 6, C.Purpose.SHOPPER, 3), (1, 0, 5, C.Purpose.AFTERSALE, 0),
            (1, 2, 5, C.Purpose.SHIP), (2, 0, -40, C.Purpose.RIVAL_PROMO, 1, 2)]
    a = {k: C.uniforms(C.stream_key(*k), ids) for k in keys}
    rng = np.random.default_rng(0)
    for _ in range(3):                                                  # any order, interleaved with other draws
        for i in rng.permutation(len(keys)):
            C.uniforms(C.stream_key(9, 9, 9, C.Purpose.QUEUE), ids)
            assert np.array_equal(C.uniforms(C.stream_key(*keys[i]), ids), a[keys[i]])
    vals = list(a.values())
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            assert not np.array_equal(vals[i], vals[j])
    # a subset of ids gives the same draws for those ids (no dependence on how many entities exist)
    k = C.stream_key(*keys[0])
    assert np.array_equal(C.uniforms(k, ids[[3, 7, 11]]), a[keys[0]][[3, 7, 11]])
    # world purposes ignore the run seed, run purposes do not
    assert C.stream_key(1, 0, 5, C.Purpose.TRENDS, 1) == C.stream_key(1, 5, 5, C.Purpose.TRENDS, 1)
    assert C.stream_key(1, 0, 5, C.Purpose.CREDIT, 1) != C.stream_key(1, 5, 5, C.Purpose.CREDIT, 1)
    u = C.uniforms(C.stream_key(3, 1, 0, C.Purpose.AFTERSALE, 2), np.arange(200000))
    assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.005


def test_order_uid_uniqueness_and_po_key():
    ids = C.shopper_ids(10, 2, 8, 3, 5000)
    assert len(np.unique(ids)) == 5000
    allids = np.concatenate([C.shopper_ids(t, ci, k, g, 50) for t in (-91, 0, 1) for ci in range(3) for k in range(9)
                             for g in range(4)])
    assert len(np.unique(allids)) == len(allids)
    assert int(allids.max()) < 2 ** 53
    u = np.concatenate([C.order_uid('new', allids), C.order_uid('repeat', allids, 0), C.order_uid('repeat', allids, 1),
                        C.order_uid('wait', allids, 0), C.order_uid(2, allids, 7)])
    assert len(np.unique(u[:-len(allids)])) == len(u) - len(allids)
    assert np.array_equal(C.order_uid('wait', allids, 7), C.order_uid(2, allids, 7))
    assert (int(C.order_uid('repeat', 5, 3)) >> 61) == 1 and ((int(C.order_uid('repeat', 5, 3)) >> 53) & 0xFF) == 3
    assert C.po_key(1, 17, 2) == (1, 17, 2) and C.po_key(np.int64(1), 17.0, 2) == (1, 17, 2)


def test_gen_families_and_slot_layout_frozen():
    assert C.WG['paths'] == 130 and len(set(C.WG.values())) == len(C.WG)
    draws = {f: C.gen(7, f, 0).random() for f in C.WG}
    assert len(set(draws.values())) == len(draws)
    assert C.gen(7, 'threepl', 1).random() != C.gen(7, 'credit', 0).random()
    assert C.gen(7, 'paths', 3).random() == C.gen(7, 'paths', 3).random()
    # finalize_eplus F5 (R15) added VT_CREDIT = 15 (a free slot; every existing slot unchanged)
    assert C.SLOT == dict(BOUND=0, BOUND_U=1, ORG_US=2, AW_US=3, TERM=4, PART=5, NOUT=6, CLICK=7, SEG=8, BUY=9, SHOP=10,
                          ITEM=11, WAIT=12, RECHOICE=13, QNOISE=14, VT_CREDIT=15, SHOP_BASE=32, OUT_BASE=64)
    assert C.ORDER_KIND == dict(new=0, repeat=1, wait=2)


# ------------------------------------------------------------------------------------------------ provenance / import
def test_provenance_collect_and_conflicts():
    from sim05 import provenance as P
    mine = ('common', 'paths', 'ledger', 'finance', 'aftersales', 'provenance')
    m = P.collect(modules=mine)
    assert not m['import_errors'], m['import_errors']
    assert P.check_no_conflicts(m)
    for mod in ('common', 'paths', 'finance', 'aftersales'):
        assert any(k.startswith(mod + '.') for k in m['INVENTED']), mod
    assert any(s.startswith('paths: ') for s in m['NOT_IMPLEMENTED'])
    assert any(s.startswith('finance: ') for s in m['SPEC_NOTES'])
    assert set(INVENTED) <= set(m['INVENTED'])
    bad = P.collect(modules=('no_such_module',))
    assert 'no_such_module' in bad['import_errors']
    with pytest.raises(AssertionError):
        P.check_no_conflicts(dict(SPEC={'K0': 1}, INVENTED={'x.K0': 2}))
    full = P.collect()                                                   # never raises, whatever other packages do
    assert set(full) >= {'SPEC', 'INVENTED', 'NOT_IMPLEMENTED', 'SPEC_NOTES', 'import_errors'}


def test_import_sim05_light():
    code = 'import time; t=time.time(); import sim05; print(time.time()-t)'
    out = subprocess.run([sys.executable, '-c', code], cwd=CHECKS, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONHASHSEED='0'))
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip()) < 1.0


# ------------------------------------------------------------------------------------------------ v0.4 re-exports
def test_v04_reexports_match_v05_values():
    import sim_v04 as v
    from sim05.constants import SPEC
    assert C._h64 is v._h64 and C.TEMPLATES is v.TEMPLATES and C.postage is v.postage   # imported, not copied
    assert v.SPEC['postage_list'] == SPEC['postage_lists'][0] == '2023-07-09' and '2023-07-09' in C.RATE_TABLES
    assert all(k in C.RATE_TABLES for k in SPEC['postage_lists'])
    # dimensional weight only above 1 cubic foot (s5), divisor passed explicitly
    w = np.array([1.0, 1.0, 1.0])
    vol = np.array([1700.0, 1728.0, 2000.0])
    assert np.allclose(C.billable_lb(w, vol, 166.0), [1.0, 1.0, 2000.0 / 166.0])
    assert np.allclose(C.billable_lb(w, vol, 139.0), [1.0, 1.0, 2000.0 / 139.0])
    for c, (mu, sd) in SPEC['cat_price'].items():
        lo, hi = C.band(c)
        assert lo == pytest.approx(np.exp(mu)) and hi == pytest.approx(np.exp(mu + SPEC['band_z'] * sd))
    assert v.SPEC['share99_apparel'] == SPEC['share99_apparel'] and v.SPEC['pack_lb'] == SPEC['pack_lb']
    assert v.SPEC['density_med'] == SPEC['density_med']
    assert len(C.TEMPLATES) == 27 and all(len(x) == SPEC['templates_per_sub'] for x in C.TEMPLATES.values())
    packs = {c: sorted(set(x['case_pack'] for s in C.SUBS_OF[c] for x in C.TEMPLATES[s])) for c in C.SUBS_OF}
    assert packs['toys'] == packs['accessories'] == [6, 12] and packs['apparel'] == [1]   # apparel one size, singles
    assert C.SUB_INDEX['E9'] == ('accessories', 8) and C.SUBS_OF['toys'][0] == 'T1'
    assert len(C.MONTH_DAYS) == 12 and int(np.sum(C.MONTH_DAYS)) == 365
