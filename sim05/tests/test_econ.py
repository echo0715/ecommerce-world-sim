"""tests of sim05.econ as the spec v0.6 defaults (E+ adopted 2026-11-26; finalize_eplus CONTRACT 1.1 / 1.3 / 1.6):
lever defaults and the 'v05' off switch, the organic pin and the awareness head start of our shop (ads), the gating
(econ_us only in Sim markets), and the s9.5 rule fixes P1-P4 / Phx of the baseline."""
import copy
import math

import numpy as np
import pytest

from sim05 import ads as AD
from sim05 import econ as ECON
from sim05 import rivals
from sim05.constants import CATS, SPEC
from sim05.fakes import tiny_world
from sim05.policies import make_policy
from sim05.policies import strategies as ST
from sim05.policies.baseline import RuleBaseline, load_params
from sim05.sim import Sim

V06_WORLD = dict(floor_org_us=1.0, zd0_mult=0.0, zd0_when='list', g0_mult=0.0, beta0_mult_us=1.0,
                 new_store_mult_us=1.0, org_cap_us=1.0, aw_floor_us=1.35, aw_form='add', eplus_theta=None,
                 eplus_x0=ECON.FHS_ZD0, eplus_xcap=1.0, eplus_elast=0.92, eplus_inflow='units_disc')
V06_POLICY = dict(p1_floor=True, p1_margin=0.10, p2_channel='observed', p3_sales=True, promise_days=6,
                  p5_insp_share=None, p6_bid=None, p6_m=None, p2_hoard_exempt=True)


@pytest.fixture(scope='module')
def world():
    return tiny_world()


# ------------------------------------------------------------------------------------------------ lever machinery
def test_world_levers_defaults_are_v06_and_off_is_none():
    exp = dict(V06_WORLD)
    if 'vt_credit' in ECON.WORLD_DEFAULTS:          # F5 (R15) adds the view-through switch, OFF by default (D154 (c))
        exp['vt_credit'] = False
    assert ECON.world_levers(None) == exp
    assert ECON.world_levers({}) == exp
    assert ECON.world_levers(ECON.WORLD_OFF) is None
    assert ECON.world_levers(ECON.resolve('v05')['world']) is None
    assert ECON.world_levers(ECON.resolve('Eplus_tuned')['world']) == exp
    assert ECON.world_levers(ECON.resolve('spec')['world']) == exp
    with pytest.raises(ValueError):
        ECON.world_levers(dict(nonsense=1))
    with pytest.raises(ValueError):
        ECON.world_levers(dict(aw_form='mul'))


def test_policy_params_defaults_and_v05():
    p = ECON.policy_params(None)
    assert p == dict(econ=V06_POLICY, promise_days=6)
    assert ECON.policy_params({}) == p
    v = ECON.resolve('v05')
    q = ECON.policy_params(v['policy'], v['tuned'])
    assert q['econ'] == ECON.POLICY_OFF and q['promise_days'] == 5
    assert {k: q[k] for k in ECON.TUNED_KEYS} == ECON.V05_TUNED
    e = ECON.resolve('Eplus_tuned')
    r = ECON.policy_params(e['policy'], e['tuned'])
    assert r['econ'] == V06_POLICY and r['promise_days'] == 6
    lp = load_params()
    assert {k: r[k] for k in ECON.TUNED_KEYS} == {k: lp[k] for k in ECON.TUNED_KEYS}      # T89 = policy_params.json
    # a v0.5-relative what-if
    w = ECON.resolve('v05+P1m10')
    assert w['policy']['p1_floor'] is True and w['policy']['p1_margin'] == 0.10 and w['policy']['p2_channel'] is None
    with pytest.raises(ValueError):
        ECON.policy_params(dict(nonsense=1))


def test_load_params_carries_econ_and_promise_6_world_spec_keeps_5():
    p = load_params()
    assert p['econ'] == V06_POLICY and p['promise_days'] == 6
    assert SPEC['baseline']['promise_days'] == 5              # the world builder writes it (catalogue, world hash)
    js = load_params('/nonexistent/policy_params.json')       # the no-file branch carries them too
    assert js['econ'] == V06_POLICY and js['promise_days'] == 6 and js['tuned'] is False
    assert p['ad_day0'] == 150.0 and p['z_B'] == 3.0 and p['tuned'] is True    # D89 under v0.6 (frozen)


def test_partial_econ_dict_overrides_only_its_keys(world):
    pol = RuleBaseline(world, params={'econ': dict(p1_floor=False)})
    assert pol.p['econ'] == dict(V06_POLICY, p1_floor=False)
    pol = RuleBaseline(world, params={'econ': ECON.POLICY_OFF})
    assert pol.p['econ'] == ECON.POLICY_OFF
    pol = RuleBaseline(world, params=ECON.policy_params(ECON.POLICY_OFF, ECON.V05_TUNED))
    assert pol.p['econ'] == ECON.POLICY_OFF and pol.p['promise_days'] == 5 and pol.p['ad_day0'] == 250.0
    assert pol._promise() == 5
    assert RuleBaseline(world)._promise() == 6                # P4


# ------------------------------------------------------------------------------------------------ world side (ads)
def _market_with(world, c, econ):
    m = copy.deepcopy(world.warm[c])
    if econ is not None:
        m.extra['econ_us'] = dict(econ)
    return m


def test_organic_pin_for_us_rival_formula_unchanged(world):
    c = CATS[0]
    cw = world.cats[c]
    par = cw.params
    m = _market_with(world, c, ECON.world_levers(None))
    zm = float(par.Zd_med) if np.isfinite(par.Zd_med) and par.Zd_med > 0 else 1.0
    m.shops.Zd[0] = 0.0                                         # a new store: no demand stock
    m.shops.Zd[1] = 10.0 * zm                                   # a big rival: capped at 1.5
    out = AD.organic_reach(cw, m)
    k = float(par.kappa_org_med)
    assert out[0] == k
    r = np.power(np.maximum(np.asarray(m.shops.Zd, float), 0.0) / zm, SPEC['org_elast'])
    exp = k * np.maximum(SPEC['floor_org'], np.minimum(SPEC['org_cap'], r))
    assert np.array_equal(out[1:], exp[1:])
    m.shops.Zd[0] = 10.0 * zm                                   # our Zd still accrues, it does not move our reach
    assert AD.organic_reach(cw, m)[0] == k
    # without econ_us (calibration, NF / RO twins, world building): the v0.5 formula for shop 0 as well
    m0 = _market_with(world, c, None)
    m0.shops.Zd[0] = 0.0
    assert AD.organic_reach(cw, m0)[0] == k * SPEC['floor_org']


def test_awareness_head_start_G0_by_hand(world):
    c = CATS[0]
    cw = world.cats[c]
    par = cw.params
    amax, psi = float(par.a_max), float(par.psi)
    sim = Sim(world, make_policy('do_nothing', world), 0, dict(horizon=5, compute_do_nothing=False))
    m = sim.mk[c]
    e = m.extra['econ_us']
    wm = world.warm[c]
    act = [s for s in range(len(wm.shops.active)) if bool(wm.shops.active[s]) and s > 0]
    aw = [amax * (1.0 - math.exp(-psi * max(float(wm.shops.G[s]), 0.0))) for s in act]
    assert abs(e['aw_ref'] - float(np.median(aw))) < 1e-15
    g0 = -math.log(1.0 - min(0.99, 1.35 * e['aw_ref'] / amax)) / psi
    assert abs(e['G0_us'] - g0) < 1e-12
    G = np.asarray(m.shops.G, float)
    out = AD.awareness_reach(cw, m)
    assert abs(out[0] - amax * (1.0 - math.exp(-psi * max(0.0, float(G[0]) + g0)))) < 1e-15
    assert np.array_equal(out[1:], amax * (1.0 - np.exp(-psi * np.maximum(G[1:], 0.0))))
    # G0 is never written into shops.G
    assert float(m.shops.G[0]) == float(wm.shops.G[0])
    # without econ_us: the v0.5 formula
    m0 = _market_with(world, c, None)
    assert AD.awareness_reach(cw, m0)[0] == amax * (1.0 - np.exp(-psi * max(float(m0.shops.G[0]), 0.0)))


def test_aw_ref_fixed_at_init_while_rival_G_moves(world):
    pol = make_policy('do_nothing', world)
    sim = Sim(world, pol, 0, dict(horizon=40, compute_do_nothing=False))
    ref0 = {c: (sim.mk[c].extra['econ_us']['aw_ref'], sim.mk[c].extra['econ_us']['G0_us']) for c in CATS}
    G0 = {c: np.asarray(sim.mk[c].shops.G, float).copy() for c in CATS}
    sim.run()
    moved = False
    for c in CATS:
        e = sim.mk[c].extra['econ_us']
        assert (e['aw_ref'], e['G0_us']) == ref0[c]
        moved = moved or not np.array_equal(np.asarray(sim.mk[c].shops.G, float)[1:], G0[c][1:])
    assert moved


def test_econ_us_only_in_sim_markets(world):
    for c in CATS:
        assert 'econ_us' not in (world.warm[c].extra or {})
    sim = Sim(world, make_policy('do_nothing', world), 0, dict(horizon=3, compute_do_nothing=False))
    assert all('econ_us' in sim.mk[c].extra for c in CATS)
    for c in CATS:
        assert 'econ_us' not in (world.warm[c].extra or {})      # the world's warm state is deep-copied, not touched
    ro = rivals.rival_only_run(world, CATS[0], 3, record=('units',))
    assert 'econ_us' not in (ro['market'].extra or {})
    off = Sim(world, make_policy('do_nothing', world), 0, dict(horizon=3, compute_do_nothing=False,
                                                                 econ=dict(ECON.WORLD_OFF)))
    assert off.econ is None and all('econ_us' not in off.mk[c].extra for c in CATS)
    # 'econ' is popped before the option check: the recorded options are unchanged
    assert 'econ' not in sim.opt


# ------------------------------------------------------------------------------------------------ policy side
def test_p3_sales_gate_by_hand(world):
    pol = RuleBaseline(world)

    class HW:
        def __init__(self, d):
            self.d = d

        def daily(self, t):
            return self.d
    pol.items = {
        'a': dict(tid='a', sub='S1', listed=True, dropped=False, hw=HW(0.5), info=dict(moq_custom=100)),
        'b': dict(tid='b', sub='S1', listed=True, dropped=False, hw=HW(0.1), info=dict(moq_custom=300)),
        'x': dict(tid='x', sub='S2', listed=False, dropped=False, hw=HW(5.0), info=dict(moq_custom=10)),
    }
    contrib = dict(a=2.0, b=-1.0)
    pol._contribution = lambda obs, tid: contrib.get(tid)
    # 365 x mean(0.5, 0.1) = 109.5 < median MOQ 200 -> no expansion
    assert pol._p3_ok(180, None, 'S1') is False
    pol.items['b']['info']['moq_custom'] = 100                   # 109.5 >= 100 and contribution (0.5 x 2 - 0.1) > 0
    assert pol._p3_ok(180, None, 'S1') is True
    contrib['a'] = 0.1                                            # forecast-weighted contribution 0.05 - 0.1 < 0
    assert pol._p3_ok(180, None, 'S1') is False
    assert pol._p3_ok(180, None, 'S2') is False                  # nothing listed


def test_phx_hoard_keeps_day0_custom_order_tail_keeps_p2(world):
    pol = ST.make('hoard', world)
    assert pol.p['econ'] == dict(V06_POLICY, p2_channel=None)    # P2 off for hoard only; P1 / P3 / P4 stay
    assert pol.p['promise_days'] == 6
    tail = RuleBaseline(world, tail=True, tail_prices={})       # the default frozen tail (hoard's tail too)
    assert tail.p['econ']['p2_channel'] == 'observed'
    # without the exemption (or with P2 off) hoard is built as asked
    pol2 = ST.make('hoard', world, params={'econ': dict(p2_hoard_exempt=False)})
    assert pol2.p['econ']['p2_channel'] == 'observed'
    pol3 = ST.make('hoard', world, params=ECON.policy_params(ECON.POLICY_OFF))
    assert pol3.p['econ'] == ECON.POLICY_OFF
    # the E+ full dict gives the same as the default
    e = ECON.resolve('Eplus_tuned')
    pol4 = ST.make('hoard', world, params=ECON.policy_params(e['policy'], e['tuned']))
    assert pol4.p['econ'] == pol.p['econ']


def test_px115_kept(world):
    assert 'px115' in ST.STRATEGY_TABLE
    pol = ST.make('px115', world)
    assert pol.name == 'px115'


# ------------------------------------------------------------------------------------------------ F5 (R15) view-through
def _dayads_for(m, imp_us):
    from types import SimpleNamespace
    iw = np.zeros_like(np.asarray(m.ads.impressions_w, float))
    iw[0, 0] = imp_us                                             # head term 0, our shop
    return SimpleNamespace(impressions_w=iw, clicks=np.zeros_like(iw), spend=np.zeros_like(iw),
                           searches_exp=np.zeros_like(np.asarray(m.ads.searches_exp, float)))


def test_vt_s7_formula_by_hand(world):
    """s7 = sum_{a<7} lambda^a inc_{t-a} / (G[0] + G0) after the G update (inc = our head-term impressions / mean N)."""
    c = CATS[0]
    cw = world.cats[c]
    sim = Sim(world, make_policy('do_nothing', world), 0, dict(horizon=3, compute_do_nothing=False,
                                                                econ=dict(vt_credit=True)))   # F5 is off by default
    m = sim.mk[c]
    assert m.extra['vt7']['s7'] == 0.0 and len(m.extra['vt7']['ring']) == 7
    g0 = m.extra['econ_us']['G0_us']
    lam, mN = 0.97, 50.0
    m.shops.G[0] = 0.4
    G = 0.4
    incs = [3.0, 0.0, 5.0, 1.0, 2.0, 0.0, 4.0, 6.0, 1.5]
    for d, x in enumerate(incs):
        AD.accrue(cw, m, d, np.zeros(m.shops.S), _dayads_for(m, x), mN, lam)
        G = lam * G + x / mN
        last = [y / mN for y in incs[:d + 1]][::-1][:7]
        g7 = sum(v * lam ** a for a, v in enumerate(last))
        assert abs(float(m.shops.G[0]) - G) < 1e-12
        assert abs(m.extra['vt7']['s7'] - min(1.0, g7 / (G + g0))) < 1e-12
    # without the 'add' G0 (e.g. aw_form 'max') the denominator is G alone
    m.extra['econ_us']['aw_form'] = 'max'
    AD.accrue(cw, m, 99, np.zeros(m.shops.S), _dayads_for(m, 2.0), mN, lam)
    G = lam * G + 2.0 / mN
    last = ([2.0 / mN] + [y / mN for y in incs][::-1])[:7]
    assert abs(m.extra['vt7']['s7'] - min(1.0, sum(v * lam ** a for a, v in enumerate(last)) / G)) < 1e-12


def test_attribution_reports_a_credited_buyer_under_its_head_term():
    from sim05.demand import Order
    att = AD.Attribution()
    att.saw(np.array([7], np.uint64), 4, 10)                     # shopper 7 saw our ad on term 4 on day 10
    mk = lambda sid, saw, at: Order(uid=sid, c='toys', j=0, cust=-1, sid=sid, seg=0, region=0, amount=10.0,
                                    shipfee=0.0, day=12, kind='new', via='aw', saw_ad=saw, key_uid=sid, ad_term=at)
    orders = [mk(7, True, 2), mk(8, True, 2), mk(9, False, -1), mk(11, True, -1)]
    oo, rr = att.attribute(orders, 12)
    assert oo == {4: 1, 2: 1} and rr == {4: 10.0, 2: 10.0}       # seen -> its term (no double count); credited -> 2
    assert [o.saw_ad for o in orders] == [True, True, False, True]


def test_vt_credit_in_a_run_only_for_unexposed_aware_buyers(world, monkeypatch):
    """with s7 forced to 1, every credited order of a run is a new awareness-route buyer, reported under the head term
    of its item's subcategory (market.ads.terms[k] == ('head', SUBS_OF[c][k]))."""
    from sim05 import common as C
    from sim05.fakes import tiny_world as _tw
    w = _tw(M=20000.0)
    real = AD.accrue

    def accrue(cw, market, *a, **k):
        out = real(cw, market, *a, **k)
        if market.extra.get('vt7') is not None:
            market.extra['vt7']['s7'] = 1.0
        return out
    monkeypatch.setattr(AD, 'accrue', accrue)
    seen = []
    real_att = AD.Attribution.attribute

    def attribute(self, orders, t):
        out = real_att(self, orders, t)
        seen.extend((o.c, o.j, o.via, o.kind, o.ad_term, o.saw_ad) for o in orders)
        return out
    monkeypatch.setattr(AD.Attribution, 'attribute', attribute)
    sim = Sim(w, make_policy('baseline', w), 0, dict(horizon=150, compute_do_nothing=False, econ=dict(vt_credit=True)))
    sim.run()
    cred = [x for x in seen if x[4] >= 0]
    assert cred
    for c, j, via, kind, at, saw in cred:
        assert via == 'aw' and kind == 'new' and saw
        k = int(w.cats[c].items.sub[j])
        assert at == k and tuple(sim.mk[c].ads.terms[k]) == ('head', C.SUBS_OF[c][k])
    assert all(x[4] == -1 for x in seen if x[2] != 'aw')


def test_vt_credit_off_is_bit_identical_to_the_F4_state(monkeypatch):
    """econ=dict(vt_credit=False): no vt7 state, no draw, every order ad_term -1, and the run equals the code before F5
    bit for bit (series hash of this tiny-world run computed with the pre-F5 code, trends rho v05)."""
    from sim05 import run as RN
    from sim05.fakes import tiny_world as _tw
    monkeypatch.setenv('SIM05_TRENDS_RHO', 'v05')
    w = _tw(M=20000.0)
    res = RN.run_policy(w, make_policy('baseline', w), run_seed=0, horizon=150, compute_do_nothing=False,
                        econ=dict(vt_credit=False))
    assert res.data['series_hash'] == 'd933be6ac5813416c91cde300feaeb492f1a821cf5d207c75c3f2796ffd51247'
    sim = Sim(w, make_policy('do_nothing', w), 0, dict(horizon=2, compute_do_nothing=False, econ=dict(vt_credit=False)))
    assert all('vt7' not in sim.mk[c].extra for c in CATS)
