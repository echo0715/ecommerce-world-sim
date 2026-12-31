"""tooling.py: RoleToolBox over a real sim05 ToolBox (ch03 3.4, ch05 5.10, ch10.7).

The world side is sim05.tools.ToolBox on sim05.fakes.FakeView (and, for the sim.py known paths, a short real run of
world 39).  agent05solo: the world is called with role=None, its own pool of 7 slots x 240 (each call booked whole on
the slot with the most minutes left).  Boundaries follow ch03: the emptiest slot 12 left with m = 11.3 passes, with
m = 14.0 is refused (also when the pool as a whole has more than m left); disposable 20 left with m = 18.4 passes,
with m = 21.6 is refused.  Also: the same call twice gets two numbers and two logged m on two slots; the last slot
filled to exactly 240 by its last call refuses the next, with no Deferred; the whole pool drains without a Deferred;
known world paths are plain returns whose minutes are the logged m (per call, world 39); index_history rows carry
their day numbers; long inline lists are paged between numbers.
"""
import inspect
import re
from pathlib import Path

import pytest

from sim05 import tools as ST
from sim05.fakes import FakeView, tiny_world
from sim05.interface import Action

from agent05solo.clock import Refused, RoleDay, fmt_min
from agent05solo.roles import P, RESEARCH_CHARGED, RESEARCH_FREE, ROLE_SLOTS, HarnessError
from agent05solo.tooling import NOT_FOUND, ResearchResult, RoleToolBox, page_texts, paginate, render

ROOT = Path(__file__).resolve().parents[2]
BANNED = ('建议', '注意', '应该', '考虑', '最好', '务必', '最省', '便宜得多', '必看', '异常', '禁忌')
MINUTES_RE = re.compile(r'^\[分钟\] 本次 (0|−\d+(\.\d)?) ｜ 调研钟剩 [\d.]+ / 1680 ｜ 工作钟可支配剩 [\d.]+$')
T = 30


def _world_tb(t=T, seed=0):
    return ST.ToolBox(FakeView(tiny_world(seed=seed), t=t), t)


def _rtb(slot=0, t=T, tb=None):
    tb = tb if tb is not None else _world_tb(t)
    rd = RoleDay(ROLE_SLOTS[slot], slot, t)
    rd.open_session()
    return RoleToolBox(tb, rd), rd, tb


def _fix_m(monkeypatch, clk, m):
    monkeypatch.setattr(clk, 'minutes_for', lambda call_no: m)


# ------------------------------------------------------------------------------------------------ wiring
def test_wraps_exactly_the_world_tools():
    assert set(RoleToolBox.CHARGED) == set(ST.TOOL_IDS) == set(RESEARCH_CHARGED)
    for name in RESEARCH_CHARGED + RESEARCH_FREE:
        mine = inspect.signature(getattr(RoleToolBox, name)).parameters
        world = inspect.signature(getattr(ST.ToolBox, name)).parameters
        assert [p for p in mine if p != 'self'] == [p for p in world if p not in ('self', 'role')] or \
            sorted(p for p in mine if p != 'self') == sorted(p for p in world if p not in ('self', 'role')), name
        for p in mine:
            if p != 'self':
                assert mine[p].default == world[p].default, (name, p)


def test_source_uses_public_accessors_only():
    src = (ROOT / 'agent05solo' / 'tooling.py').read_text(encoding='utf-8')
    for bad in ('_' + 'view', '_wp6' + '_tool_state', '.state'):     # spelled apart: this file is scanned too
        assert bad not in src, bad


def test_role_sent_to_the_world_is_none(monkeypatch):
    """agent05solo: role=None, the world's pool; the world books each call on its emptiest slot."""
    rt, rd, tb = _rtb()
    seen = []
    orig = tb._call

    def spy(tool, args, kw, role):
        seen.append(role)
        return orig(tool, args, kw, role)
    monkeypatch.setattr(tb, '_call', spy)
    rt.rival_shops('toys')
    rt.supplier_search('T1')
    rt.related({'kind': 'head', 'name': 'T2'})
    assert seen == [None, None, None]
    assert [e[1] for e in tb.clock.log] == [0, 1, 2]
    assert rd.research_by_slot == [float(u) for u in tb.clock.used]
    with pytest.raises(HarnessError):
        RoleToolBox(tb, type('D', (), {'slot': '2', 'params': P})())


# ------------------------------------------------------------------------------------------------ exact minutes
def test_exact_m_equals_the_world_charge():
    rt, rd, tb = _rtb()
    for _ in range(4):
        m = tb.clock.minutes_for(tb.clock.n_calls)
        res = rt.rival_shops('apparel')
        assert isinstance(res, ResearchResult)
        assert tb.clock.log[-1][2] == m == res.minutes and tb.clock.log[-1][3]
        assert res.call_no == tb.clock.log[-1][0]
    assert rd.research_by_slot == [float(u) for u in tb.clock.used]   # bit-equal: the day-end check is exact
    assert rd.research_used == pytest.approx(float(tb.clock.used.sum()), abs=1e-9)
    assert rd.minutes_by_key['tool_call'] == rd.research_used
    assert rd.left() == pytest.approx(3325 - rd.research_used)


@pytest.mark.parametrize('m,ok', [(11.3, True), (12.0, True), (14.0, False)])
def test_research_slot_boundary(monkeypatch, m, ok):
    rt, rd, tb = _rtb()
    tb.clock.used[:] = [240.0, 240.0, 240.0, 240 - 12.0, 240.0, 240.0, 240.0]    # pool: one slot, 12 left
    _fix_m(monkeypatch, tb.clock, m)
    n0 = tb.clock.n_calls
    res = rt.rival_shops('toys')
    if ok:
        assert isinstance(res, ResearchResult) and res.minutes == m and tb.clock.n_calls == n0 + 1
        assert tb.clock.log == [(n0, 3, m, True)] and rd.research_by_slot[3] == m
    else:
        assert isinstance(res, Refused) and res.reason == 'day_exhausted' and res.minutes == 0.0
        assert tb.clock.n_calls == n0 and tb.clock.log == [] and rd.refused['research'] == 1
        assert rd.left() == 3325.0
        assert '这次要 14 分钟；调研钟剩 12 / 1680，其中剩得最多的一份剩 12，工作钟可支配剩 3325。没有扣分钟。' in res.text
        assert MINUTES_RE.match(res.text.split('\n')[0])


def test_pool_refuses_when_the_emptiest_slot_cannot_fit(monkeypatch):
    """the world books a call whole on one slot: 7 x 5 = 35 minutes left in the pool, but no slot has 14."""
    rt, rd, tb = _rtb()
    tb.clock.used[:] = 235.0
    _fix_m(monkeypatch, tb.clock, 14.0)
    res = rt.rival_shops('toys')
    assert isinstance(res, Refused) and res.reason == 'day_exhausted' and tb.clock.n_calls == 0
    assert '这次要 14 分钟；调研钟剩 35 / 1680，其中剩得最多的一份剩 5，工作钟可支配剩 3325。没有扣分钟。' in res.text
    _fix_m(monkeypatch, tb.clock, 5.0)
    ok = rt.rival_shops('toys')
    assert isinstance(ok, ResearchResult) and tb.clock.log == [(0, 0, 5.0, True)]


def test_call_goes_to_the_slot_with_the_most_minutes_left(monkeypatch):
    rt, rd, tb = _rtb()
    tb.clock.used[:] = [100.0, 50.0, 200.0, 50.0, 240.0, 120.0, 60.0]
    _fix_m(monkeypatch, tb.clock, 20.0)
    rt.rival_shops('toys')
    rt.rival_shops('toys')
    rt.rival_shops('toys')
    assert [e[1] for e in tb.clock.log] == [1, 3, 6]          # argmin used, the first one on a tie
    assert rd.research_by_slot == [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 20.0]


@pytest.mark.parametrize('m,ok', [(18.4, True), (20.0, True), (21.6, False)])
def test_disposable_boundary(monkeypatch, m, ok):
    rt, rd, tb = _rtb()
    rd.charge_raw('x', rd.left() - 20.0)              # disposable: 20 left (reserved 15 untouched)
    _fix_m(monkeypatch, tb.clock, m)
    res = rt.rival_shops('toys')
    if ok:
        assert isinstance(res, ResearchResult) and rd.left() == pytest.approx(20.0 - m)
        assert res.split('\n')[0] == rd.minutes_line(m)
    else:
        assert isinstance(res, Refused) and res.reason == 'day_exhausted' and tb.clock.n_calls == 0
        assert rd.left() == 20.0 and rd.refused['research'] == 1 and rd.reserved == 15.0


def test_refusal_keeps_the_call_number_and_m():
    rt, rd, tb = _rtb()
    m = tb.clock.minutes_for(0)
    rd.charge_raw('x', rd.left() - (m - 0.5))
    assert isinstance(rt.supplier_search('T1'), Refused)
    assert isinstance(rt.supplier_search('T1'), Refused)
    assert tb.clock.n_calls == 0 and rd.refused['research'] == 2
    rd2 = RoleDay('solo', 0, T)
    rd2.open_session()
    res = RoleToolBox(tb, rd2).supplier_search('T1')          # a fresh book takes the same call number 0
    assert res.minutes == m and tb.clock.log == [(0, 0, m, True)]


def test_same_question_twice_goes_to_the_world_twice():
    rt, rd, tb = _rtb()
    a, b = rt.supplier_search('E1'), rt.supplier_search('E1')
    assert [e[0] for e in tb.clock.log] == [0, 1] and a.call_no == 0 and b.call_no == 1
    assert rd.research_used == pytest.approx(a.minutes + b.minutes) and a.block != b.block
    assert a.lines == b.lines


def test_same_question_twice_two_minutes_both_logged():
    rt, rd, tb = _rtb()
    ms = [tb.clock.minutes_for(0), tb.clock.minutes_for(1)]
    a, b = rt.rival_shops('toys'), rt.rival_shops('toys')
    assert [a.minutes, b.minutes] == ms == [e[2] for e in tb.clock.log]
    assert [e[:2] for e in tb.clock.log] == [(0, 0), (1, 1)]
    assert rd.research_calls == 2 and rd.calls_by_key['tool_call'] == 2


def test_last_call_fills_the_slot_exactly_then_refused():
    """the other six slots are full; slot 3 is set so that the next k world draws fill it to exactly 240: all k pass
    (each on slot 3, the emptiest), the next is refused, no Deferred anywhere."""
    tb = _world_tb()
    k = 5
    draws = [tb.clock.minutes_for(n) for n in range(k)]
    total = 0.0
    for m in draws:
        total += m
    tb.clock.used[:] = 240.0
    tb.clock.used[3] = 240.0 - total
    rd = RoleDay('solo', 0, T)
    rd.open_session()
    rt = RoleToolBox(tb, rd)
    outs = [rt.rival_shops('toys') for _ in range(k)]
    assert all(isinstance(r, ResearchResult) and not r.deferred for r in outs)
    assert [r.minutes for r in outs] == draws
    assert float(tb.clock.used[3]) == pytest.approx(240.0, abs=1e-9)
    nxt = rt.rival_shops('toys')
    assert isinstance(nxt, Refused) and nxt.reason == 'day_exhausted' and nxt.minutes == 0.0
    assert tb.clock.n_calls == k and rt.deferred_total == 0 and tb.pending() == []
    assert [e[1] for e in tb.clock.log] == [3] * k
    assert rd.research_used == pytest.approx(total) and rd.refused['research'] == 1


def test_drain_the_pool_without_deferred():
    rt, rd, tb = _rtb()
    n = 0
    while True:
        m = tb.clock.minutes_for(tb.clock.n_calls)
        fits = float(tb.clock.used.min()) + m <= 240 + 1e-9
        res = rt.rival_shops('toys')
        if not fits:
            assert isinstance(res, Refused) and res.reason == 'day_exhausted'
            break
        assert isinstance(res, ResearchResult)
        n += 1
    assert n >= 56 and len(tb.clock.log) == n and all(e[3] for e in tb.clock.log)
    assert rt.deferred_total == 0 and tb.pending() == []
    assert rd.research_by_slot == [float(u) for u in tb.clock.used]
    assert all(float(u) <= 240 + 1e-9 for u in tb.clock.used) and float(tb.clock.used.min()) > 240 - 30
    assert rd.research_used == pytest.approx(float(tb.clock.used.sum()), abs=1e-9)
    assert rd.left() == pytest.approx(3325 - rd.research_used)


# ------------------------------------------------------------------------------------------------ refusals and paths
def test_bad_args_never_reach_the_world():
    rt, rd, tb = _rtb()
    for call in (lambda: rt.supplier_search('T0'), lambda: rt.rival_shops('toy'),
                 lambda: rt.trends([]), lambda: rt.trends([('head', 'T1')], start=T - 2),
                 lambda: rt.freight_quote('ship', 1.0, 1.0), lambda: rt.related({'kind': 'x', 'name': 'T1'}),
                 lambda: rt.index_history('cpc_index', 0, 3), lambda: rt.postage_quote(1.0, 1.0, 'XX')):
        res = call()
        assert isinstance(res, Refused) and res.reason == 'bad_args' and res.minutes == 2.0
        assert res.text.split('\n')[1].startswith('拒绝（本地，没有送进世界）：')
        assert res.text.split('\n')[2].startswith('原因：')
    assert tb.clock.n_calls == 0 and tb.clock.log == [] and rd.local_reject == 8
    assert rd.left() == 3325 - 16


def test_known_path_tools_172_is_a_plain_return():
    rt, rd, tb = _rtb()
    res = rt.related({'kind': 'brand', 'name': 'zzz'})
    assert isinstance(res, ResearchResult) and res.known_path == ('tools.py', 172)
    assert res.split('\n')[2] == NOT_FOUND
    assert res.minutes == tb.clock.log[-1][2] and tb.clock.log[-1][3]
    assert rd.research_by_slot == [float(u) for u in tb.clock.used]
    res = rt.trends([('head', 'T1'), {'kind': 'brand', 'name': 'nobody'}])
    assert res.known_path == ('tools.py', 172) and len(tb.clock.log) == 2


def test_unknown_world_error_is_a_harness_error_but_minutes_agree():
    rt, rd, tb = _rtb()
    with pytest.raises(HarnessError):
        rt.price_history('toys-r1/')                       # FakeView raises IndexError: not a known path
    assert len(tb.clock.log) == 1 and rd.research_by_slot == [float(u) for u in tb.clock.used]


def test_deferred_is_counted(monkeypatch):
    rt, rd, tb = _rtb()
    draws = iter([10.0, 300.0])                            # our exact m, then a world draw that cannot fit
    monkeypatch.setattr(tb.clock, 'minutes_for', lambda call_no: next(draws))
    res = rt.rival_shops('toys')
    assert res.deferred and rt.deferred_total == 1 and res.minutes == 0.0
    assert tb.pending() != [] and rd.research_used == 0.0


def test_keyword_planner_without_payment_method_costs_zero():
    rt, rd, tb = _rtb()
    res = rt.keyword_planner([{'kind': 'head', 'name': 'T1'}])
    assert isinstance(res, ResearchResult) and res.minutes == 0.0 and res.call_no is None
    assert tb.clock.n_calls == 0 and 'payment method' in res
    assert rd.research_calls == 1 and rd.research_used == 0.0


def test_free_tools():
    rt, rd, tb = _rtb()
    a = rt.index_history('prime', 0, T + 1)
    b = rt.postage_quote(1.0, 100.0, 'NE')
    assert a.minutes == b.minutes == 2.0 and tb.clock.n_calls == 0 and tb.clock.log == []
    assert rd.minutes_by_key['tool_free'] == 4.0 and rd.research_used == 0.0
    rd.charge_raw('x', rd.left() - 1.0)
    res = rt.postage_quote(1.0, 100.0, 'all')
    assert isinstance(res, Refused) and res.reason == 'day_exhausted' and rd.refused['free'] == 1
    assert '这次要 2 分钟；工作钟可支配剩 1。没有扣分钟。' in res.text


def test_call_dispatch_with_model_side_inputs():
    rt, rd, tb = _rtb()
    res = rt.call('trends', {'terms': [{'kind': 'head', 'name': 'A1'}], 'region': 'NE'})
    assert isinstance(res, ResearchResult) and res.args['region'] == 'NE'
    res = rt.call('freight_quote', {'mode': 'lcl', 'kg': 50, 'cbm': 1.0, 'value': 1000.0, 'duty_rate': 0.1})
    assert 'freight:' in res and 'customs' in res
    with pytest.raises(HarnessError):
        rt.call('place_po', {})


# ------------------------------------------------------------------------------------------------ rendering
def test_texts_start_with_the_minutes_line_and_are_neutral():
    rt, rd, tb = _rtb()
    outs = [rt.rival_shops('toys'), rt.supplier_search('T1'), rt.wholesale_search('A2'),
            rt.rival_store('toys-r1'), rt.price_history('toys-r1/T1-001'), rt.trends([('head', 'T1')]),
            rt.bid_forecast(('head', 'T1'), 0.5, 10.0), rt.traffic_estimate('toys-r1', months=2),
            rt.freight_quote('air', 100.0, 0.5), rt.related({'kind': 'brand', 'name': 'zzz'}),
            rt.supplier_search('Q9')]
    for r in outs:
        text = r.text if isinstance(r, Refused) else str(r)
        assert MINUTES_RE.match(text.split('\n')[0]), text[:80]
        assert not [w for w in BANNED if w in text]
        if isinstance(r, ResearchResult):
            assert text.split('\n')[1].startswith('世界返回（%s）：' % r.block)


def test_price_history_renders_one_row_per_day():
    rt, rd, tb = _rtb()
    res = rt.price_history('toys-r1/T1-001')
    assert res.lines[0].split(' | ')[:2] == ['days', 'p']
    assert len(res.lines) == 1 + 91 + T + 1                # header + days -91 .. t
    assert res.lines[1].startswith('-91 | ')


def test_paging_by_line():
    rt, rd, tb = _rtb()
    rt.limit = 300
    res = rt.price_history('toys-r1/T1-001')
    assert len(res.pages) > 2 and sum(len(p) for p in res.pages) == len(res.lines)
    assert all(len('\n'.join(p)) <= 300 for p in res.pages)
    k = len(res.pages[0])
    assert res.endswith("共 %d 行，本页 1–%d；后续用 read_detail('%s', page=2)" % (len(res.lines), k, res.block))
    p2 = res.page_text(2)
    assert p2.split('\n')[0] == res.pages[1][0] and "page=3" in p2
    last = res.page_text(len(res.pages))
    assert last.endswith('本页 %d–%d' % (len(res.lines) - len(res.pages[-1]) + 1, len(res.lines)))
    assert res.page_text(len(res.pages) + 1) is None
    assert rt.results[res.block] is res and res.block == 'r-%d-0-1' % T


def test_index_history_rows_carry_their_days():
    rt, rd, tb = _rtb()
    res = rt.index_history('fax', T - 4, T + 10)                  # days after today are not in the answer
    assert res.lines[0] == 'days | fax' and len(res.lines) == 1 + 5
    assert [ln.split(' | ')[0] for ln in res.lines[1:]] == [str(d) for d in range(T - 4, T + 1)]
    assert rt.index_history('fax', T + 1, T + 5).split('\n')[2] == '[]'
    old = rt.index_history('prime', -20, -10)
    assert [ln.split(' | ')[0] for ln in old.lines[1:]] == [str(d) for d in range(-20, -10)]


def test_long_inline_lists_are_cut_between_numbers():
    line = '[' + ', '.join('%.4f' % (i / 7.0) for i in range(1500)) + ']'
    flat, pages = paginate([line], 2500)
    assert ''.join(flat) == line and all(len(x) <= 2500 for x in flat)
    for piece in flat[1:]:
        assert piece[0].isdigit(), piece[:10]
    texts = page_texts('ms-3-1-1', ['a' * 30] * 5, 70)
    assert len(texts) == 3 and texts[0].endswith("共 5 行，本页 1–2；后续用 read_detail('ms-3-1-1', page=2)")
    assert texts[-1].endswith('本页 5–5') and page_texts('ms-3-1-1', ['x'], 70) == ['x']


def test_render_and_paginate_helpers():
    assert render({'a': 1.23456789, 'b': None, 'c': True}) == ['a: 1.2346', 'b: null', 'c: true']
    assert render([{'x': 1}, {'x': 2, 'y': 'z'}]) == ['x | y', '1 | null', '2 | z']
    assert render({('head', 'T1'): {'v': 1}, ('brand', 'us'): {'v': 2}}) == ['key | v', 'head:T1 | 1', 'brand:us | 2']
    flat, pages = paginate(['x' * 7, 'y' * 3], 5)
    assert flat == ['xxxxx', 'xx', 'yyy'] and pages == [['xxxxx'], ['xx'], ['yyy']]
    assert paginate([], 10) == ([], [[]])


# ------------------------------------------------------------------------------------------------ real world paths
WORLD = ROOT / 'worlds_v05_bank2' / 'world_039.pkl'


@pytest.mark.skipif(not WORLD.is_file(), reason='world 39 pickle not present')
def test_known_sim_paths_on_world_39():
    """sim.py:281 / 310 / 363 / 368 become plain returns; minutes equal clock.log; the run goes on."""
    from sim05.run import run_policy
    from sim05.world import load_world
    out = {}

    class Probe:
        name = 'probe'

        def act(self, t, obs):
            if t == 0:
                rd = RoleDay('solo', 0, t)
                rd.open_session()
                rt = RoleToolBox(obs.tools, rd)
                shop = rt.rival_shops('toys')
                sid = shop.value[0]
                for key, call in (('281', lambda: rt.rival_store('no-such-shop')),
                                  ('363', lambda: rt.price_history('no-slash')),
                                  ('368', lambda: rt.price_history('%s/zz-999' % sid)),
                                  ('310', lambda: rt.trends([('brand', 'toys-zz9')]))):
                    before = rd.left()
                    out[key] = call()
                    assert rd.left() == pytest.approx(before - out[key].minutes)
                    out.setdefault('lines', {})[key] = out[key].split('\n')[0]
                out['used'] = (list(rd.research_by_slot), [float(u) for u in obs.tools.clock.used],
                               list(obs.tools.clock.log))
            return Action()
    run_policy(load_world(39, folder=str(WORLD.parent)), Probe(), 0, horizon=2)
    ours, world, log = out['used']
    assert ours == world and len(log) == 5 and all(e[3] for e in log)
    assert [e[1] for e in log] == [0, 1, 2, 3, 4]                       # role=None: the emptiest slot each time
    for i, key in enumerate(('281', '363', '368', '310'), 1):
        res = out[key]
        assert isinstance(res, ResearchResult) and res.known_path == ('sim.py', int(key)), key
        assert NOT_FOUND in res and res.split('\n')[2] == NOT_FOUND
        assert (res.call_no, res.minutes) == (log[i][0], log[i][2])       # the 480 book charged the logged m
        line = out['lines'][key]
        assert MINUTES_RE.match(line) and line.startswith('[分钟] 本次 −%s ｜' % fmt_min(res.minutes))
