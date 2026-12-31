"""clock.py: RoleDay and DayClock minute books (ch03 3.7, ch10.7).  The RoleToolBox parts live in test_tooling.py.

Unit tests on RoleDay, then observe.read_detail pricing, then one scripted day 0 on world 39 (real ToolBox, real
session through wake.py).  agent05solo: one role, a 3360-minute day and a 1680-minute research clock (the world's
pool of 7 x 240): solo reads its own blocks at 0 and a block outside its view at 8, makes two research calls that the
world books on its two emptiest slots (DayRec clock_used / clock_log == the role's research_by_slot), writes and
withdraws a draft entry (2), drains its disposable minutes with free calls, gets an action refused (0 minutes,
nothing written) while a cheaper call still passes, ends at 0 disposable and still ends its shift.  agent05's
"growth works two sessions" case needs a second role's wake message and has no solo counterpart; RoleDay's
several-session books are still tested as units."""
import re

import pytest

from agent05solo.clock import DayClock, Refused, RoleDay, fmt_min
from agent05solo.roles import P, ROLE_SLOTS, WORLD_RESEARCH_SLOTS, HarnessError

C = P['cost']


def _day(slot=0, t=10):
    return RoleDay(ROLE_SLOTS[slot], slot, t)


def test_budget_is_3360_every_wake_day():
    dc = DayClock()
    for t in (0, 1, 7, 400):
        dc.new_day(t)
        assert dc.role_day(0).budget == 3360.0 == P['day_minutes']
        assert dc.role_day(0).spent == 0.0


def test_session_costs_35_and_first_session_has_3325():
    d = _day()
    assert d.open_session() == 1
    assert d.spent == C['day_open'] == 20 and d.reserved == C['end_shift'] == 15
    assert d.left() == 3325.0
    led = d.close_session()
    assert d.spent == 35.0 and d.reserved == 0.0 and d.day_left() == 3325.0
    assert led['minutes'] == {'day_open': 20.0, 'end_shift': 15.0} and led['session_no'] == 1


def test_sessions_share_one_3360_and_one_1680():
    """RoleDay books for several sessions of a day (unreachable through the agent with one role and no messages,
    kept as a unit: the books are agent05's)."""
    d = _day()
    d.open_session()
    assert d.charge('purchase_order') == 25.0
    assert d.charge_research(11.3, 0) == 11.3
    d.close_session()
    d.open_session()
    assert d.sessions == 2
    assert d.left() == pytest.approx(3360 - 35 - 25 - 11.3 - 20 - 15)
    assert d.research_left() == pytest.approx(1680 - 11.3)
    d.charge_research(20.0, 1)
    assert d.research_used == pytest.approx(31.3) and d.research_calls == 2
    assert d.research_by_slot == [11.3, 20.0] + [0.0] * (WORLD_RESEARCH_SLOTS - 2)
    d.close_session()
    assert d.spent == pytest.approx(70 + 25 + 31.3)


def test_research_needs_the_world_slot():
    d = _day()
    d.open_session()
    for bad in (None, -1, WORLD_RESEARCH_SLOTS, '0'):
        with pytest.raises(HarnessError):
            d.charge_research(10.0, bad)
    assert d.research_used == 0.0 and d.research_calls == 0


def test_cannot_open_below_35_and_at_most_96_sessions():
    d = _day()
    n = 0
    while d.can_open():
        d.open_session()
        d.close_session()
        n += 1
    assert n == 96 == 3360 // 35 and d.day_left() == 0.0
    with pytest.raises(HarnessError):
        d.open_session()
    d2 = _day()
    d2.open_session()
    d2.charge('purchase_order', n=1, minutes=d2.left() - 34.0)     # leave 34 + 15 reserved -> 49 today
    d2.close_session()
    assert d2.day_left() == 34.0 and not d2.can_open()


def test_no_carry_over():
    dc = DayClock()
    dc.new_day(5)
    dc.role_day(0).open_session()
    dc.role_day(0).close_session()
    dc.new_day(6)
    assert dc.get(0) is None and dc.day_left(0) == 3360.0
    assert dc.role_day(0).budget == 3360.0 and dc.role_day(0).spent == 0.0


def test_price_that_does_not_fit_is_refused_and_cheaper_calls_pass():
    d = _day()
    d.open_session()
    d.charge('purchase_order', minutes=d.left() - 20.0)          # 20 disposable left
    before = (d.spent, dict(d.minutes_by_key))
    assert d.charge('purchase_order') is None                    # 25 > 20: refused, nothing booked
    d.refuse('action')
    assert (d.spent, d.minutes_by_key) == before and d.refused['action'] == 1
    assert d.charge('inquiry') == 15.0                            # cheaper one still fits
    assert d.left() == 5.0
    assert d.charge('withdraw_draft') == 2.0 and d.left() == 3.0
    assert Refused('day_exhausted', 0, 'x').minutes == 0.0


def test_bad_args_charges_2_clamped_and_never_the_reserve():
    d = _day()
    d.open_session()
    assert d.charge_bad_args() == 2.0 and d.local_reject == 1
    d.charge('purchase_order', minutes=d.left() - 1.0)            # 1 disposable left
    assert d.charge_bad_args() == 1.0 and d.left() == 0.0
    assert d.charge_bad_args() == 0.0 and d.local_reject == 3
    assert d.reserved == 15.0
    led = d.close_session()                                      # end_shift still works at 0
    assert d.day_left() == 0.0 and led['local_reject'] == 3


def test_free_tools_bounded_only_by_minutes():
    d = _day()
    d.open_session()
    n = 0
    while d.charge('tool_free') is not None:
        n += 1
    assert n == 3325 // 2 and d.left() == 1.0
    d.refuse('free')
    assert d.refused['free'] == 1 and d.calls_by_key['tool_free'] == n


def test_withdraw_and_read_prices():
    d = _day()
    d.open_session()
    assert d.price('withdraw_draft') == 2.0
    for key in ('send_message', 'read_message'):                 # agent05solo: no message prices
        with pytest.raises(KeyError):
            d.price(key)
    assert d.price('read_detail', 3) == 24.0
    assert d.price('set_price', 2) == 6.0
    assert d.price('wholesale_order', 5) == 15.0 and d.price('wholesale_order', 100) == 40.0
    with pytest.raises(ValueError):
        d.price('tool_call')


def test_charge_raw_books_world_minutes_and_flags_overrun():
    d = _day()
    d.open_session()
    d.charge_research(0.0, 0)                                    # keyword_planner without payment: world charged 0
    assert d.research_used == 0.0 and d.research_calls == 1
    d.charge('purchase_order', minutes=d.left() - 5.0)
    with pytest.raises(HarnessError):
        d.charge_raw('tool_call', 6.0)


def test_charges_need_an_open_session():
    d = _day()
    with pytest.raises(HarnessError):
        d.charge('inquiry')
    with pytest.raises(HarnessError):
        d.close_session()
    d.open_session()
    with pytest.raises(HarnessError):
        d.open_session()


def test_refused_shape():
    r = Refused('bad_args', 2, 'why')
    assert (r.reason, r.minutes, r.text) == ('bad_args', 2.0, 'why')
    with pytest.raises(ValueError):
        Refused('quota')
    with pytest.raises(AttributeError):
        r.extra = 1


def test_slot_and_role_must_agree():
    with pytest.raises(HarnessError):
        RoleDay('solo', 1, 0)
    with pytest.raises(HarnessError):
        RoleDay('ops', 0, 0)
    with pytest.raises(HarnessError):
        RoleDay('solo', 'solo', 0)


def test_dayclock_summary_and_research_vector():
    dc = DayClock()
    dc.new_day(3)
    s = dc.summary()
    assert s['solo']['spent'] == 0.0 and s['solo']['sessions'] == 0 and dc.slots() == []
    d = dc.role_day(0)
    d.open_session()
    d.charge_research(12.5, 5)
    d.close_session()
    assert dc.research_used_vector() == [12.5]
    assert dc.research_by_world_slot() == [0.0] * 5 + [12.5, 0.0]
    s = dc.summary()
    assert list(s) == list(ROLE_SLOTS) == ['solo']
    assert s['solo']['spent'] == 47.5 and s['solo']['sessions'] == 1
    assert s['solo']['research_by_slot'] == [0.0] * 5 + [12.5, 0.0]
    assert dc.can_open(0) and dc.slots() == [0]


def test_minutes_line():
    d = _day()
    d.open_session()
    d.charge('purchase_order', minutes=25)
    assert d.minutes_line(25) == '[分钟] 本次 −25 ｜ 调研钟剩 1680 / 1680 ｜ 工作钟可支配剩 3300'
    d.charge_research(18.4, 3)
    assert d.minutes_line(18.4).endswith('调研钟剩 1661.6 / 1680 ｜ 工作钟可支配剩 3281.6')
    assert fmt_min(0) == '0' and fmt_min(2.0) == '2' and fmt_min(11.25) == '11.2'


# ------------------------------------------------------------------------------------------------ read_detail prices
def _detail_ctx():
    import types
    from agent05solo import observe
    doc = {'calendar': {'day': 10}, 'books': {'cash': 5.0, 'pl': {'revenue': 1.0}}, 'supply': {'pos': []}}
    return types.SimpleNamespace(
        t=10, obs_docs={'solo': doc},
        obs=None, event_tape=observe.EventTape(), daily_tape=observe.DailyTape(), alarms={0: {}},
        alarm_view={0: {'gone': 'x'}}, notes={}, memo=None, mailroom=None, params=P,
        pages={'r-10-0-1': ['p1', 'p2'], 'ms-10-0-1': ['m1', 'm2'], 'r-10-2-1': ['other']})


def test_read_detail_is_free_for_what_the_role_holds():
    """own blocks, events, series, alarms, own research results and memory_search results: 0 minutes (priced False);
    a page of a result block of another slot is not the role's (bad_args)."""
    from agent05solo import observe
    ctx = _detail_ctx()
    for block, page in (('events', 1), ('series', 1), ('alarms', 1), ('r-10-0-1', 2), ('ms-10-0-1', 2)):
        text, priced = observe.read_detail(0, block, page, ctx)
        assert priced is False and text, block
    assert 'p2' in observe.read_detail(0, 'r-10-0-1', 2, ctx)[0]
    assert 'm2' in observe.read_detail(0, 'ms-10-0-1', 2, ctx)[0]
    with pytest.raises(ValueError):
        observe.read_detail(0, 'r-10-2-1', 1, ctx)


# ------------------------------------------------------------------------------------------------ sessions on world 39
END = {'kind': 'in_days', 'n': 3}
MIN_RE = re.compile(r'本次 (0|−[\d.]+) ｜ 调研钟剩 ([\d.]+) / 1680 ｜ 工作钟可支配剩 ([\d.]+)')
POSTAGE = ('postage_quote', {'weight_lb': 1.0, 'vol_in3': 100.0, 'region': 'NE'})


def _minutes(text):
    """(minutes charged, disposable left) from the first line of a tool result."""
    m = MIN_RE.search(text.split('\n')[0])
    return (0.0 if m.group(1) == '0' else float(m.group(1)[1:])), float(m.group(3))


def _tu(name, inp, i):
    return {'type': 'tool_use', 'id': 'toolu_%d' % i, 'name': name, 'input': inp}


class _Scripted:
    model_id = 'echo:test'

    def __init__(self, reply):
        self.reply = reply

    def turn(self, system, messages, tools, key=None):
        from agent05solo.model import Turn
        out = self.reply(ROLE_SLOTS[key[2]], tuple(key), messages)
        content = [_tu(n, i, k) for k, (n, i) in enumerate(out)] or [{'type': 'text', 'text': 'x'}]
        return Turn(content, 'tool_use' if out else 'end_turn', {'input_tokens': 10, 'output_tokens': 5}, 0.0,
                    self.model_id)


def _results(msgs):
    return [b['content'] for b in msgs[-1]['content'] if isinstance(b, dict) and b.get('type') == 'tool_result']


@pytest.fixture(scope='module')
def day0(tmp_path_factory):
    """world 39, day 0: solo reads, makes two research calls, writes, withdraws, drains its disposable minutes with
    free tools and ends its shift at 0."""
    from agent05solo import trace
    from agent05solo.tests.conftest import WORLD39, run_echo
    if not WORLD39.is_file():
        pytest.skip('world 39 pickle not present')
    got = {}

    def reply(role, key, msgs):
        t, pass_no, slot, step, attempt = key
        assert role == 'solo'
        if t != 0:
            return [('end_shift', {'next_wake': END})]
        if step == 1:
            return [('read_detail', {'block': 'events'}), ('read_detail', {'block': 'supply.pos'}),
                    ('read_detail', {'block': 'public.usps'}), ('supplier_search', {'sub': 'T1'}),
                    ('send_inquiry', {'supplier_id': 1, 'qty': 10}),
                    ('withdraw_draft', {'field': 'inquiries', 'index': 1}), ('rival_shops', {'c': 'toys'})]
        if step == 2:
            got['r1'] = r = _results(msgs)
            block = re.search(r'r-0-0-\d+', r[3]).group(0)
            left = _minutes(r[-1])[1]
            n = int((left - 13.0) // 2)                       # leaves 13 <= left < 15: an inquiry (15) cannot fit
            got['n_drain'] = n
            return [('read_detail', {'block': block, 'page': 2})] + [POSTAGE] * n + \
                [('send_inquiry', {'supplier_id': 1, 'qty': 10}), POSTAGE] + [POSTAGE] * 8 + \
                [('memory_search', {'query': 'x', 'scope': 'messages'})]
        if step == 3:
            got['r2'] = _results(msgs)
            return [('end_shift', {'next_wake': END})]
        got['r3'] = _results(msgs)
        return []
    d = tmp_path_factory.mktemp('clock') / 'w'
    res, agent, rec = run_echo(model=_Scripted(reply), horizon=2, trace_dir=d, params={'tool_return_chars': 400})
    return dict(got=got, wakes=trace.read_wakes(d), days=trace.read_days(d), rec=rec, agent=agent)


def test_reads_writes_and_withdraw_prices(day0):
    r1 = day0['got']['r1']
    assert [_minutes(x)[0] for x in r1[:3]] == [0.0, 0.0, 8.0]      # events, own block: 0; outside the view: 8
    assert _minutes(r1[4])[0] == 15.0 and '已写入草案' in r1[4]
    assert _minutes(r1[5])[0] == 2.0 and '已撤回草案' in r1[5]        # withdraw_draft: 2
    page2 = day0['got']['r2'][0]
    assert _minutes(page2)[0] == 0.0 and '本页' in page2                 # own research result, page 2: 0


def test_free_tools_drain_then_refusal_writes_nothing_and_cheaper_passes(day0):
    got = day0['got']
    r2, n = got['r2'], got['n_drain']
    assert n >= 1500                                                  # a day of free calls, minutes only
    drain = r2[1:1 + n]
    assert all(_minutes(x)[0] == 2.0 for x in drain)
    left = _minutes(drain[-1])[1]
    assert 13.0 <= left < 15.0
    inquiry = r2[1 + n]
    assert '这次要 15 分钟' in inquiry and '没有扣分钟' in inquiry and _minutes(inquiry) == (0.0, left)
    assert _minutes(r2[2 + n]) == (2.0, left - 2.0)                    # a cheaper call still passes
    tail = r2[3 + n:3 + n + 8]
    passed = [x for x in tail if _minutes(x)[0] == 2.0]
    refused = [x for x in tail if '没有扣分钟' in x]
    assert len(passed) + len(refused) == 8 and refused and all(_minutes(x)[0] == 0.0 for x in refused)
    bad = r2[-1]
    assert '拒绝（本地' in bad and _minutes(bad)[1] == 0.0               # bad_args clamped to what was left
    assert _minutes(bad)[0] <= 2.0
    # the day's draft has no inquiry: written then withdrawn; the refused one was never written
    t0 = [a for t, a in day0['rec'].actions if t == 0][0]
    assert t0.inquiries == []


def test_end_shift_works_at_zero_disposable(day0):
    src = [w for w in day0['wakes'] if w['t'] == 0 and w['role_i'] == 0]
    assert len(src) == 1 and src[0]['ended_by'] == 'end_shift'
    led = src[0]['ledger']
    assert led['close_day_left'] == 0.0
    mins = led['minutes']
    assert mins['day_open'] == 20.0 and mins['end_shift'] == 15.0 and mins['read_detail'] == 8.0
    assert mins['withdraw_draft'] == 2.0 and mins['inquiry'] == 15.0
    assert led['refused']['action'] == 1 and led['refused']['free'] >= 1
    day = day0['days'][0]['ledger']['solo']
    assert day['spent'] == 3360.0 and day['left'] == 0.0 and day['sessions'] == 1


def test_research_pool_is_the_worlds_own_book(day0):
    """the two charged calls go to the world with role=None: the world books each whole on its emptiest slot (0,
    then 1); the role's research_by_slot equals the DayRec clock_used slot by slot, research_used their sum."""
    w = [w for w in day0['wakes'] if w['t'] == 0 and w['role_i'] == 0][0]
    m1, m2 = (x['minutes'] for x in w['tools'])
    rec = day0['days'][0]
    assert [e[1] for e in rec['clock_log']] == [0, 1] and all(e[3] for e in rec['clock_log'])
    assert [e[2] for e in rec['clock_log']] == [m1, m2]
    assert [e[0] for e in rec['clock_log']] == [x['call_no'] for x in w['tools']] == [0, 1]
    assert rec['clock_used'] == [m1, m2] + [0.0] * (WORLD_RESEARCH_SLOTS - 2)
    led = rec['ledger']['solo']
    assert led['research_by_slot'] == rec['clock_used'] and led['research_used'] == m1 + m2
    assert w['ledger']['close_research_used'] == m1 + m2 and w['ledger']['research_minutes'] == m1 + m2
