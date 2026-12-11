"""WP2 tests of sim05.catalogue (block A of s11.3)."""
import math
import time

import numpy as np
import pytest

from sim05 import catalogue as K
from sim05 import common as C
from sim05 import state as S
from sim05.constants import CATS, CAT_ID, SPEC, INVENTED, W_DEM

SEEDS = tuple(range(1, 13))


@pytest.fixture(scope='module')
def worlds():
    out, times = {}, []
    for s in SEEDS:
        t0 = time.time()
        out[s] = K.generate_block_A(s)
        times.append(time.time() - t0)
    out['times'] = times
    return out


def test_block_A_timing_gate_and_diag_keys(worlds):
    assert max(worlds['times']) < 30.0                     # DESIGN 6.5 gate: block A <= 30 s per world
    for s in SEEDS:
        w = worlds[s]
        assert w.diag['timing']['block_A'] < 30.0
        for c in CATS:
            d = w.cats[c].diag['A']
            for k in S.DIAG_KEYS['cat_A']:
                assert k in d, (c, k)
            assert d['accepted']
        assert set(w.diag['pi_cb_refuse']) >= {'value', 'by_category_max', 'cap_binds'}


def test_coverage_caps_and_templates(worlds):
    for s in SEEDS:
        for c in CATS:
            cw = worlds[s].cats[c]
            it, sh = cw.items, cw.shops
            assert len(set(it.tid.tolist())) == it.n                       # every template at most once
            assert it.n == 9 * SPEC['templates_per_sub']                    # rivals + reserve = whole catalogue
            assert sh.R == cw.targets['R'] and 4 <= sh.R <= 7 and sh.S == 1 + sh.R + 1
            riv = (it.owner >= 1) & (it.owner <= sh.R)
            for k in range(9):
                shops_k = set(it.owner[riv & (it.sub == k)].tolist())
                assert len(shops_k) >= SPEC['min_rivals_per_sub'], (s, c, k)       # coverage rule
                n_r = int(((it.owner >= 1) & (it.sub == k)).sum())
                assert n_r <= SPEC['rival_cap_per_sub']                             # cap 100 rival templates
                assert int(((it.owner == -1) & (it.sub == k)).sum()) >= SPEC['min_left_per_sub']
            for s_ in range(1, sh.S):
                n_s = int((it.owner == s_).sum())
                assert SPEC['rival_items'][0] <= n_s <= SPEC['rival_items'][1]
                assert np.array_equal(sh.sub_counts[s_], np.bincount(it.sub[it.owner == s_], minlength=9))
            # templates belong to their subcategory and category
            for j in range(0, it.n, 37):
                t = C.TEMPLATE_BY_ID[it.tid[j]]
                assert t['sub'] == C.SUBS_OF[c][int(it.sub[j])] and t['cat'] == c


def test_prices_in_band_and_99_rounding(worlds):
    for s in SEEDS:
        for c in CATS:
            it = worlds[s].cats[c].items
            lo, hi = C.band(c)
            assert np.all(it.p_ref >= lo) and np.all(it.p_ref <= hi)
            assert np.allclose(np.round(it.p_ref, 2), it.p_ref)
            cents = np.round(it.p_ref * 100).astype(int) % 100
            share99 = float((cents == 99).mean())
            assert 0.3 < share99 < 0.85
            assert np.allclose(it.P_ref, it.p_ref + it.ship_ref)
            assert np.allclose(np.round(it.ship_ref, 2), it.ship_ref)


def test_costs_margins_and_screens(worlds):
    for s in SEEDS:
        w = worlds[s]
        for c in CATS:
            cw = w.cats[c]
            it, par = cw.items, cw.params
            ret = SPEC['return_rate'][c]
            assert par.ret == ret and abs(par.keep - (1 - ret - 0.029)) < 1e-15
            assert abs(par.den - (1 - ret + ret * SPEC['u_nr'])) < 1e-15
            # step 2: F
            sv = SPEC['threepl_survey']
            assert np.allclose(it.F, sv['pick_order'] + sv['pick_item'] + SPEC['pay_fix'] + it.ship_ref * (1 + ret))
            # step 5: m closed form and SKU screen on every item
            m = (par.keep * it.P_ref * (1 - 1 / it.L) - it.F) / par.den
            assert np.allclose(m, it.m)
            assert np.all(it.m > 0)
            gm = 1 - it.m / it.p_ref
            assert np.all((gm >= 0.20) & (gm <= 0.90)) and np.allclose(gm, it.gm)
            assert all(K.item_screen(p, mm) is None for p, mm in zip(it.p_ref[:50], it.m[:50]))
            # step 4: L_j = L_c e^(v_j)
            L_c = cw.targets['L_c']
            assert abs(L_c - math.exp(math.log(4.0) + w.targets['a_W'] + cw.targets['b_Wc_used'])) < 1e-9 * L_c
            assert np.allclose(it.L, L_c * np.exp(cw.targets['v_j']))
            # step 6: category gross margin of the active rivals in the band
            riv = (it.owner >= 1) & (it.owner <= cw.shops.R)
            g = 1 - it.m[riv].sum() / it.p_ref[riv].sum()
            lo, hi = SPEC['cat_gm'][c]
            assert lo <= g <= hi and abs(g - cw.diag['A']['gm']) < 1e-12
            # step 7: E
            assert np.all(it.E >= SPEC['E_floor'])
            mult = 1 - 1 / it.L + 1 / (it.L * np.exp(cw.targets['e_Wc'] + cw.targets['e_j']))
            assert np.all((mult >= 0.80 - 1e-12) & (mult <= 1.25 + 1e-12))


def test_item_screen_causes():
    assert K.item_screen(20.0, -1.0) == 'm_nonpositive'
    assert K.item_screen(20.0, 17.0) == 'gm_below_0.20'
    assert K.item_screen(20.0, 1.0) == 'gm_above_0.90'
    assert K.item_screen(20.0, 8.0) is None
    assert list(K.item_screen(np.array([20.0, 20.0]), np.array([8.0, -2.0]))) == [None, 'm_nonpositive']
    assert np.allclose(K.solve_cost('toys', 50.0, 10.0, 4.0, 0.193),
                       ((1 - 0.193 - 0.029) * 50 * 0.75 - 10) / (1 - 0.193 + 0.193 * 0.3))


def test_rival_size_medians_by_R():
    """R55: largest-share and HHI medians by R within +-0.03 of the s1 table (100k draws per R)."""
    for R, (big, hhi) in SPEC['rival_size_table'].items():
        rev = K.draw_rival_revenues(np.random.default_rng(R), 100000 * R).reshape(100000, R)
        sh = rev / rev.sum(1, keepdims=True)
        assert abs(np.median(sh.max(1)) - big) <= SPEC['rival_size_tol'], R
        assert abs(np.median((sh ** 2).sum(1)) - hhi) <= SPEC['rival_size_tol'], R
    rev = K.draw_rival_revenues(np.random.default_rng(9), 200000)
    lo, hi = SPEC['Rev_trunc']
    assert rev.min() >= lo and rev.max() <= hi
    assert abs(np.median(rev) - 0.77e6) < 0.03e6 and abs(rev.mean() - 1.75e6) < 0.05e6    # s1: median 0.77M, mean 1.75M


def test_moqs_within_invented_ranges(worlds):
    for s in SEEDS:
        for c in CATS:
            it = worlds[s].cats[c].items
            codes = [C.SUBS_OF[c][int(k)] for k in it.sub]
            for key in ('custom_moq', 'spot_moq'):
                v = getattr(it, key)
                lo = np.array([INVENTED[key][x][0] for x in codes])
                hi = np.array([INVENTED[key][x][1] for x in codes])
                assert np.all(v >= lo) and np.all(v <= hi), (s, c, key)
                big = v >= 10
                assert np.all(v[big] % 10 == 0)
                assert v.dtype.kind == 'i'
            # a range with lo < hi actually varies
            k = C.SUBS_OF[c].index([x for x in C.SUBS_OF[c] if INVENTED['custom_moq'][x][0] < INVENTED['custom_moq'][x][1]][0])
            assert len(set(it.custom_moq[it.sub == k].tolist())) > 3


def test_wholesale_prices_and_structure(worlds):
    for s in SEEDS:
        for c in CATS:
            cw = worlds[s].cats[c]
            it, ws = cw.items, cw.wholesale
            tc = it.two_channel
            assert np.all(np.isnan(it.W0[~tc])) and np.all(np.isfinite(it.W0[tc]))
            r = it.W0[tc] / it.m[tc]
            assert np.all(r >= 1 + SPEC['mu_floor'][c] - 1e-12) and np.all(r <= 1 + SPEC['mu_max'][c] + 1e-12)
            # Faire brands: only reserve two-channel templates, disjoint, inside one subcategory each
            b = ws.brand_of_item
            assert np.all(b[(it.owner != -1) | ~tc] == -1)
            for B in range(len(ws.brand_min)):
                ks = set(it.sub[b == B].tolist())
                assert len(ks) <= 1
            assert np.all((ws.brand_min >= 100) & (ws.brand_min <= 400))
            nAB = sum(1 for x in C.SUBS_OF[c] if C.SUBCATS[x]['channel'] == 'AB')
            assert nAB <= len(ws.brand_min) <= 3 * nAB
            assert 2500 <= ws.brand_credit <= 20000
            assert np.all((ws.instock_normal >= 0.90) & (ws.instock_normal <= 0.98))
            assert np.all((ws.instock_shock >= 0.70) & (ws.instock_shock <= 0.90))
            assert np.all((ws.oos_weeks >= 3) & (ws.oos_weeks <= 12))
            assert 0.7 <= ws.s_c <= 1.0 and 0.10 <= ws.delta_c <= 0.20
            lw = SPEC['lag_weeks'][c]
            assert 7 * lw[0] <= ws.lag_days <= 7 * lw[1]
            if c == 'toys':
                # S12: the Q4 drop is a per-template draw of wholesale.StockChain; no dead category-level key
                assert ws.ws_min['first'] == 250.0 and 'q4_drop' not in ws.ws_min
            if c == 'accessories':
                assert 100 <= ws.ws_min['first'] <= 150
        # the Faire credit is a world-level draw
        assert len(set(worlds[s].cats[c].wholesale.brand_credit for c in CATS)) == 1


def test_wholesale_price_formula():
    rng = np.random.default_rng(1)
    p, m = np.array([20.0, 50.0, 30.0]), np.array([5.0, 30.0, 12.0])
    W, r, fb, cb = K.wholesale_prices('toys', p, m, rng)
    eps = np.random.default_rng(1).normal(0, 0.1, 3)
    raw = p * 0.55 * np.exp(eps) / m
    assert np.allclose(r, np.clip(raw, 1.18, 1.46)) and np.allclose(W, r * m)
    assert np.array_equal(fb, raw <= 1.18) and np.array_equal(cb, raw >= 1.46)


def test_quality_review_rates_and_shops(worlds):
    for s in SEEDS:
        w = worlds[s]
        for c in CATS:
            cw = w.cats[c]
            it, sh = cw.items, cw.shops
            assert np.allclose(it.quality, 0.5 * it.zeta / 0.3)
            own = np.where(it.owner >= 0, it.owner, 0)
            ratio = it.q_rev / sh.q_rev_sc[own]
            assert np.all(ratio > 0) and abs(np.std(np.log(ratio)) - 0.3) < 0.05
            q = cw.targets['q_rev_c']
            assert 0.01 <= q <= 0.03 and np.all((sh.q_rev_sc >= 0.5 * q) & (sh.q_rev_sc <= 1.5 * q))
            r = slice(1, sh.S)
            assert np.all((sh.leniency[r] >= 0.3) & (sh.leniency[r] <= 0.8))
            assert np.all((sh.hazard[r] >= 1 / 270) & (sh.hazard[r] <= 1 / 110))
            assert np.all((sh.b_s[r] >= 0.05) & (sh.b_s[r] <= 0.8))
            assert np.all((sh.tau_s[r] >= 1) & (sh.tau_s[r] <= 7)) and np.all(sh.phase < sh.tau_s)
            assert np.all((sh.promo_p[r] >= 0.05) & (sh.promo_p[r] <= 0.10))
            assert np.all((sh.age_years[1:sh.R + 1] >= 2) & (sh.age_years[1:sh.R + 1] <= 8))
            assert np.all((sh.promise_days[r] >= 4) & (sh.promise_days[r] <= 8))
            assert sh.kind[0] == 'us' and sh.public_id[0] == 'us' and sh.kind[-1] == 'entrant'
            assert np.all(np.isfinite(sh.Rev_target[1:sh.R + 1])) and np.isnan(sh.Rev_target[-1])
            # A_j ~ U(1, min(3, age_s)) for rival items, nan for reserve
            for s_ in range(1, sh.R + 1):
                a = it.A_years[it.owner == s_]
                assert np.all(a >= 1.0) and np.all(a <= max(1.0, min(3.0, sh.age_years[s_])) + 1e-12)
            assert np.all(np.isnan(it.A_years[it.owner == -1]))
            # list rank: a permutation per subcategory over the reserve templates
            for k in range(9):
                js = (it.sub == k) & (it.owner == -1)
                assert sorted(it.list_rank[js].tolist()) == list(range(int(js.sum())))
            assert np.all(it.list_rank[it.owner >= 0] == -1)


def test_targets_and_params(worlds):
    for s in SEEDS:
        w = worlds[s]
        T = w.targets
        assert -1 < T['a_W'] < 1 and 0.83 <= T['lambda_G'] <= 0.985 and 0.014 <= T['e_LR'] <= 0.24
        assert 0.005 <= T['beta_d'] <= 0.03 and 1.5 <= T['H_lapse'] <= 3.0 and 0.10 <= T['passthrough'] <= 0.15
        assert abs(T['w_seg'].sum() - 1) < 1e-12 and abs(T['w_seg'] @ T['a_seg_norm'] - 1) < 1e-12
        assert abs(T['cat_share'].sum() - 1) < 1e-12 and 0 <= T['cpc_trend'] <= 0.08 and T['K0'] == 500000.0
        assert 60 <= w.params['sba7a_open_day'] <= 90 and len(w.threepl_quotes) == 3
        for c in CATS:
            cw = w.cats[c]
            ct, par = cw.targets, cw.params
            assert 0.005 <= ct['conv'] <= 0.058 and SPEC['repeat52'][c][0] <= ct['repeat52'] <= SPEC['repeat52'][c][1]
            assert 0.06 <= ct['dip'] <= 0.22 and 0.3 <= ct['share_org'] <= 0.6 and 0.03 <= ct['g_c'] <= 0.08
            assert abs(ct['cpc_ref'] - SPEC['cpc0'][c] * math.exp(ct['eps_c'])) < 1e-12
            assert np.allclose(par.w_dem, [W_DEM[c][x] for x in C.SUBS_OF[c]])
            assert par.season.shape == (365,) and par.peak.shape == (365,)
            for mth in range(12):
                sel = C.MONTH_OF_DOY == mth
                assert abs(par.season[sel].mean() - par.month_index[mth]) < 1e-9
                assert abs(par.peak[sel].mean() - 1.0) < 1e-12
            assert par.pi_cb_refuse == w.params['pi_cb_refuse']
            assert abs(par.lapse_daily - math.log(2) / (365 * T['H_lapse'])) < 1e-15


def test_pi_cb_refuse_formula(worlds):
    w = worlds[3]
    mx = max(float(np.max((cw.items.P_ref + cw.items.ship_ref - 0.7 * cw.items.m) / (cw.items.P_ref + 15.0)))
             for cw in w.cats.values())
    assert w.params['pi_cb_refuse'] == pytest.approx(min(0.98, mx + 0.05))


def test_deterministic_and_seed_dependent(worlds):
    a = K.generate_block_A(4)
    b = worlds[4]
    for c in CATS:
        x, y = a.cats[c].items, b.cats[c].items
        assert list(x.tid) == list(y.tid)
        for k in ('p_ref', 'm', 'E', 'weight_lb', 'q_rev', 'W0', 'custom_moq', 'list_rank'):
            assert np.array_equal(getattr(x, k), getattr(y, k), equal_nan=True), k
    assert list(worlds[5].cats['toys'].items.tid) != list(worlds[6].cats['toys'].items.tid)


def test_overrides_hook():
    w = K.generate_block_A(2, overrides={'world': {'a_W': 0.1}, 'cat': {'toys': {'R': 4, 'conv': 0.02}}})
    assert w.targets['a_W'] == 0.1
    assert w.cats['toys'].shops.R == 4 and w.cats['toys'].params.conv == 0.02


def test_block_A_magnitudes_vs_s11_1():
    """s11.1 step 5-6 table (simplified formula, uniform subcategories): first-draw acceptance 60 / 88 / 77 %, contribution
    margin 17-19 %, AOV $45.6 / $46.6 / $31.1.  With w_dem compositions and the coverage rule the spec says the numbers
    must be recomputed, so this checks magnitudes only (40 worlds)."""
    fd = {c: [] for c in CATS}
    cm = {c: [] for c in CATS}
    aov = {c: [] for c in CATS}
    for s in range(100, 140):
        w = K.generate_block_A(s)
        for c in CATS:
            d = w.cats[c].diag['A']
            fd[c].append(d['first_draw_passed'])
            cm[c].append(d['contribution_margin'])
            aov[c].append(d['mean_P_rival'])
    for c, lo_hi in dict(toys=(0.35, 0.85), apparel=(0.7, 1.0), accessories=(0.5, 0.95)).items():
        assert lo_hi[0] <= np.mean(fd[c]) <= lo_hi[1], (c, np.mean(fd[c]))
        assert 0.15 <= np.median(cm[c]) <= 0.22, (c, np.median(cm[c]))
    assert 40 < np.mean(aov['toys']) < 51 and 41 < np.mean(aov['apparel']) < 52 and 26 < np.mean(aov['accessories']) < 35


def test_weights_and_postage_of_items(worlds):
    for s in SEEDS[:3]:
        for c in CATS:
            it = worlds[s].cats[c].items
            d = worlds[s].cats[c].diag['A']
            assert d['weights_in_band'] >= 0.95                               # R30
            assert np.allclose(it.vol_in3 > 0, True) and np.all(it.weight_lb > SPEC['pack_lb'][c])
            post = C.postage(it.weight_lb, it.vol_in3, np.array(INVENTED['zone_by_region']), '2023-07-09', 166.0)
            assert np.allclose(it.post_by_region, post)
            assert np.allclose(it.ship_ref, np.round(post @ np.array(SPEC['w_region']), 2))
            assert np.allclose(it.bill_lb, C.billable_lb(it.weight_lb, it.vol_in3, 166.0))
            assert all(n.endswith(C.TEMPLATE_BY_ID[t]['base_name']) for n, t in zip(it.name[:30], it.tid[:30]))


# ------------------------------------------------------------------------------------------------ D114 template swap
def test_swap_template_exchanges_rows():
    """D114: a rival row takes a reserve template's content (row-bound fields kept), the failing template becomes a
    reserve row, q_rev is re-based on the new owner's shop factor, solved fields are reset, the swap is recorded."""
    w = K.generate_block_A(1)
    cw = w.cats['toys']
    it = cw.items
    j = int(np.flatnonzero(it.owner >= 1)[0])
    r = int(np.flatnonzero((it.owner == -1) & (it.sub == it.sub[j]))[0])
    before = dict(tid_j=str(it.tid[j]), tid_r=str(it.tid[r]), m_j=float(it.m[j]), m_r=float(it.m[r]),
                  rank_r=int(it.list_rank[r]), own_j=int(it.owner[j]), qn_r=float(it.q_rev[r] / cw.shops.q_rev_sc[0]))
    K.swap_template(w, 'toys', j, r)
    assert str(it.tid[j]) == before['tid_r'] and str(it.tid[r]) == before['tid_j']
    assert float(it.m[j]) == before['m_r'] and float(it.m[r]) == before['m_j']
    assert int(it.owner[j]) == before['own_j'] and int(it.owner[r]) == -1
    assert int(it.list_rank[r]) == before['rank_r']
    s = before['own_j']
    assert np.isclose(it.q_rev[j] / cw.shops.q_rev_sc[s], before['qn_r'])
    assert np.isnan(it.c0[j]) and np.isnan(it.units_ref[j]) and not it.offered[j] and it.offered[r]
    assert w.diag['swaps'][-1]['old'] == before['tid_j'] and w.diag['swaps'][-1]['new'] == before['tid_r']


def test_swap_candidates_margin():
    """D114: candidates are never-swapped reserve templates of the subcategory with predicted c0 >= SWAP_MARGIN m at the
    host's shipment rate per CBM."""
    from sim05 import logistics
    w = K.generate_block_A(1)
    cw = w.cats['toys']
    it = cw.items
    j = int(np.flatnonzero(it.owner >= 1)[0])
    rate = 900.0
    cand, c0p = K.swap_candidates(cw, j, rate)
    assert len(cand) and np.all(it.owner[cand] == -1) and np.all(it.sub[cand] == it.sub[j])
    cbm = np.asarray(it.vol_in3, float)[cand] * logistics.IN3_CBM
    assert np.allclose(c0p, (it.m[cand] - rate * cbm) / (1 + it.duty0[cand]))
    assert np.all(c0p >= K.SWAP_MARGIN * it.m[cand])
    c2, _ = K.swap_candidates(cw, j, rate, tried={str(it.tid[cand[0]])})
    assert cand[0] not in set(c2.tolist())
