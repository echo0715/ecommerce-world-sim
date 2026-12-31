"""Tests of the wake scheduler (ch04, ch10.7 test_scheduler bullets) and of the pass-through modules of the same work
item (observe, messages, inbox, memory).  Alarms have their own file (test_alarms.py).

Two levels:
  - scheduler level: real DayClock / RoleDay minute books and a real MailRoom, sessions simulated by a script;
  - agent level without the world (FakeRun): LLMAgent.act on hand-made sim05.interface.Observation objects whose
    `tools` is a real sim05 ToolBox on sim05.fakes.FakeView; EchoClient scripts drive the real wake / commit /
    end_shift / end_day path.  365 days take about a second, so the ch10.7 365-day check runs here.
ch10.7 bullets: next_wake seven kinds (month_end 1000 -> 1002, 30 -> 58, 364 -> 395); in_days(400) taken as is; an
invalid end_shift returned whole (nothing takes effect, the session goes on); no end_shift keeps a plan day still
after t, else none; the last end_shift of the day wins; 'in_days(40) every time' for 365 days: no gap > 7; flags wake
only on the flip day, not while they stay, not on day 0."""
import dataclasses
import types

import numpy as np
import pytest

from sim05 import common as C
from sim05 import tools as ST
from sim05.fakes import FakeView, tiny_world
from sim05.interface import Calendar, Observation

from agent05 import inbox, memory, messages, observe, scheduler, trace
from agent05.agent import LLMAgent
from agent05.clock import DayClock
from agent05.model import EchoClient
from agent05.roles import FIELDS, N_ROLES, OWNER, P, REJECT_ALIAS, ROLE_SLOTS, RUN_ORDER, HarnessError, max_passes
from agent05.scheduler import WakeQueue

OPS, MERCH, CTRL, GM, CS, SRC, GROWTH = range(7)


# ----------------------------------------------------------------------------------------------- helpers
def quiet_queue(t):
    """a queue where nobody wakes on day t unless the test says so (every role woke the day before)."""
    q = WakeQueue()
    q.last_wake_day = [t - 1] * N_ROLES
    return q


def run_day(q, t, script, routed=None, mr=None, flags=None, plan=None):
    """one day at scheduler level.  script(slot, pass_no) -> [(recipients, wake)]; every send costs 5 minutes per
    recipient on the sender's RoleDay; plan: next_wake of every session's end_shift (None: no end_shift).
    Returns (pass lists, DayClock, MailRoom, first roster)."""
    dc = DayClock(P)
    dc.new_day(t)
    mr = mr or messages.MailRoom()
    first = q.roster(t, routed_events=routed, flags=flags)
    cur, passes, pass_no = [s for s, _, _, _ in first], [], 1
    while cur:
        passes.append(list(cur))
        ran, wake = [], []
        for s in cur:
            role = ROLE_SLOTS[s]
            rd = dc.role_day(s)
            rd.open_session()
            for m in mr.unread(role):
                mr.mark_read(m.msg_id, role, t)
            for to, w in script(s, pass_no):
                assert rd.charge('send_message', len(to)) is not None
                mr.send(role, to, 'x', t, pass_no, wake=w)
            rd.close_session()
            if plan is None:
                q.no_end_shift(s, t)
            else:
                q.set_plan(s, t, plan)
            ran.append(s)
            wake += [m for m in mr.deliver(role, t, pass_no) if m.wake]
        cur = q.next_pass(t, ran, wake, dc)
        pass_no += 1
    q.end_day(t, dc.slots(), flags)
    return passes, dc, mr, first


def others(slot):
    return [r for r in ROLE_SLOTS if r != ROLE_SLOTS[slot]]


# ----------------------------------------------------------------------------------------------- agent loop, no world
TIDS = ('T1-001', 'T1-002', 'T1-003')
_TINY = []


def _tiny():
    if not _TINY:
        _TINY.append(tiny_world())
    return _TINY[0]


def fake_obs(t, events=(), edit=None):
    """a hand-made Observation of day t: plain values, numpy daily arrays [0:t+1], a real ToolBox on FakeView.
    edit(t, blocks) changes the nine data blocks in place before the Observation is built."""
    def arr(v):
        return np.full(t + 1, float(v))
    blocks = dict(
        public={'constants': {}, 'terms': {'toys': [('head', 'T1')]}, 'threepl_quotes': []},
        today={'indices': {'fax': 1.0, 'cpi': 1.0}},
        books={'cash': 50000.0, 'liquidity': 60000.0, 'overdue': {}, 'pl': {}, 'bills': [], 'loans': {}},
        shop={'listed': {tid: dict(p=10.0, shipfee=4.95, P=14.95, sub='T1', list_day=0, on_hand=20, in_transit_A=0,
                                   in_transit_B=0, waitlist=0, hidden=False, lots=[]) for tid in TIDS},
              'inventory': {}, 'store_open': True, 'account_closed': False, 'suspended': {},
              'threepl': {'status': 'none'}, 'unshipped_orders': 0},
        sales={'days': np.arange(t + 1), 'units': {tid: arr(1) for tid in TIDS}, 'revenue_total': arr(100),
               'orders_total': arr(10), 'open_returns': [], 'returns': []},
        ads={('head', 'T1'): {'bid': 0.5, 'budget': 10.0, 'spend': arr(5)},
             'account': {'suspended': False, 'spend_30d': 0.0}},
        supply={'pos': [], 'quotes': []},
        finance={'mca_offer': None},
    )
    if edit is not None:
        edit(t, blocks)
    cal = Calendar(day=t, doy=t % 365, weekday=C.weekday(t), month=C.month_of(t), year=C.year_of(t),
                   business_day=True, holiday=False)
    return Observation(calendar=cal, tools=ST.ToolBox(FakeView(_tiny(), t=t), t), events=list(events), **blocks)


class FakeRun:
    """LLMAgent day by day on fake_obs (no world).  script: fn(EchoCtx) -> [(tool, input)]; events(t) -> list;
    edit(t, blocks).  briefings[(t, pass_no, role)] = the first user message of that session."""

    def __init__(self, script, params=None, trace_dir=None, events=None, edit=None):
        self.briefings = {}

        def fn(ctx):
            if ctx.step == 0:
                self.briefings[(ctx.t, ctx.pass_no, ctx.role)] = ctx.messages[0]['content'][0]['text']
            return script(ctx)
        self.client = EchoClient(fn)
        self.trace_dir = trace_dir
        self.agent = LLMAgent(0, params=params, model=self.client,
                              trace_dir=None if trace_dir is None else str(trace_dir))
        self.events, self.edit, self.actions = events, edit, []

    def run(self, days, start=0):
        for t in range(start, start + days):
            obs = fake_obs(t, self.events(t) if self.events else (), self.edit)
            self.actions.append((t, self.agent.act(t, obs)))
        return self

    def wakes(self):
        return trace.read_wakes(self.trace_dir)

    def days(self):
        return trace.read_days(self.trace_dir)


def end(next_wake, **kw):
    return ('end_shift', dict(kw, next_wake=dict(next_wake)))



# ----------------------------------------------------------------------------------------------- next_wake
def test_next_wake_kinds():
    q = WakeQueue()
    assert q.resolve({'kind': 'tomorrow'}, 10, 0) == 11
    assert q.resolve({'kind': 'in_days', 'n': 3}, 10, 0) == 13
    assert q.resolve({'kind': 'in_days', 'n': 400}, 10, 0) == 410            # no upper bound, taken as is
    assert q.resolve({'kind': 'date', 'day': 900}, 10, 0) == 900
    assert q.resolve({'kind': 'none'}, 10, 0) is None
    # month_end examples of ch04 4.2
    assert q.resolve({'kind': 'month_end'}, 1000, 0) == 1002
    assert q.resolve({'kind': 'month_end'}, 30, 0) == 58
    assert q.resolve({'kind': 'month_end'}, 364, 0) == 395
    # next_weekday: day 1000 is a Sunday, the next Monday is 1001; same weekday -> a week later
    assert q.resolve({'kind': 'next_weekday', 'weekday': 'mon'}, 1000, 0) == 1001
    assert q.resolve({'kind': 'next_weekday', 'weekday': 'sun'}, 1000, 0) == 1007
    assert q.resolve({'kind': 'next_weekday', 'weekday': 'mon'}, 0, 0) == 7
    # extra keys a kind does not use are ignored
    assert q.resolve({'kind': 'tomorrow', 'n': 5}, 10, 0) == 11


@pytest.mark.parametrize('nw', [
    {'kind': 'in_days', 'n': 0}, {'kind': 'in_days', 'n': -1}, {'kind': 'in_days', 'n': 1.5},
    {'kind': 'in_days', 'n': True}, {'kind': 'in_days'}, {'kind': 'date', 'day': 10}, {'kind': 'date', 'day': 3},
    {'kind': 'next_weekday', 'weekday': 'monday'}, {'kind': 'soon'}, {}, 'tomorrow', {'kind': 'keep'}])
def test_next_wake_invalid_is_bad_args_and_changes_nothing(nw):
    q = WakeQueue()
    before = q.state()
    with pytest.raises(ValueError):
        q.set_plan(0, 10, nw)
    assert q.state() == before


def test_keep():
    q = WakeQueue()
    q.set_plan(SRC, 10, {'kind': 'in_days', 'n': 5})
    rec = q.set_plan(SRC, 12, {'kind': 'keep'})
    assert rec['kept'] and q.plan_day[SRC] == 15 and q.plan_set_day[SRC] == 10
    with pytest.raises(ValueError):
        q.set_plan(SRC, 15, {'kind': 'keep'})                  # the plan day must be after t


def test_in_days_400_taken_as_is():
    q = quiet_queue(5)
    q.set_plan(GM, 5, {'kind': 'in_days', 'n': 400})
    assert q.plan_day[GM] == 405
    q.end_day(5, [GM])
    rost = q.roster(405)
    assert (GM, 'planned', ['planned'], False) in rost or any(s == GM and 'planned' in r for s, _, r, _ in rost)


def test_plan_without_end_shift():
    q = WakeQueue()
    q.set_plan(CS, 10, {'kind': 'in_days', 'n': 5})
    assert q.no_end_shift(CS, 12) == 15                         # kept: still after t
    assert q.plan_day[CS] == 15
    assert q.no_end_shift(CS, 15) is None                       # not after t any more -> no plan day
    assert q.plan_day[CS] is None and q.plan_set_day[CS] is None


def test_last_end_shift_of_the_day_wins():
    q = WakeQueue()
    q.set_plan(MERCH, 20, {'kind': 'in_days', 'n': 3})
    q.set_plan(MERCH, 20, {'kind': 'tomorrow'})
    assert q.plan_day[MERCH] == 21
    q.set_plan(MERCH, 20, {'kind': 'none'})
    assert q.plan_day[MERCH] is None
    q.set_plan(MERCH, 20, {'kind': 'month_end'})
    assert q.plan_day[MERCH] == 30 and q.plan_kind[MERCH] == 'month_end'


# ----------------------------------------------------------------------------------------------- first pass
def test_day0_all_roles():
    q = WakeQueue()
    assert q.last_wake_day == [-P['FLOOR_DAYS']] * N_ROLES == [-7] * N_ROLES
    rost = q.roster(0)
    assert [s for s, _, _, _ in rost] == list(RUN_ORDER)
    assert all(r == 'day0' and rs == ['day0'] and not forced for _, r, rs, forced in rost)


def test_reason_priority_and_forced():
    q = quiet_queue(30)
    q.plan_day[SRC] = 30
    q.last_wake_day[SRC] = 20
    q.carried_at[SRC] = ['m-29-3-1']
    q.last_wake_day[CS] = 23                                    # floor only -> forced
    rost = {s: (r, rs, f) for s, r, rs, f in q.roster(30, routed_events={'sourcing': [{'kind': 'quote'}]})}
    assert rost[SRC] == ('event', ['event', 'at', 'planned', 'floor'], False)
    assert rost[CS] == ('floor', ['floor'], True)
    assert set(rost) == {SRC, CS}
    assert q.carried_at == {}                                   # consumed by the first pass
    assert scheduler.WAKE_PRIORITY == ('day0', 'event', 'at', 'alarm', 'planned', 'floor')


def test_floor_never_more_than_7_days_with_in_days_40():
    q = WakeQueue()
    woke = {s: [] for s in range(N_ROLES)}
    for t in range(365):
        rost = q.roster(t)
        for s, reason, rs, forced in rost:
            woke[s].append(t)
            q.set_plan(s, t, {'kind': 'in_days', 'n': 40})
            if t > 0:
                assert reason == 'floor' and forced
        q.end_day(t, [s for s, _, _, _ in rost])
    for s in range(N_ROLES):
        days = woke[s]
        assert days[0] == 0
        gaps = [b - a for a, b in zip(days, days[1:])]
        assert max(gaps) <= 7 and 364 - days[-1] < 7


def test_flags_flip_once_not_on_day0():
    def fl(**kw):
        base = dict(overdue=[], suspended=[], account_closed=False, store_open=True, ads_suspended=False,
                    mca_offer=False, mca_offer_value=None, listed=['T1-001'], hidden=[])
        base.update(kw)
        return base
    q = WakeQueue()
    q.roster(0, flags=fl(mca_offer=True))
    assert q.flips == {}                                        # no previous day on day 0
    q.end_day(0, range(N_ROLES), fl())
    q.last_wake_day = [0] * N_ROLES
    rost = q.roster(1, flags=fl(mca_offer=True, mca_offer_value={'amount': 5000}, hidden=['T1-001']))
    assert {s: r for s, r, _, _ in rost} == {CTRL: 'event', MERCH: 'event'}
    assert q.flips['controller'][0]['kind'] == 'finance.mca_offer'
    assert q.flips['merch'][0]['kind'] == 'shop.listed[T1-001].hidden'
    q.end_day(1, [CTRL, MERCH], fl(mca_offer=True, hidden=['T1-001']))
    assert q.roster(2, flags=fl(mca_offer=True, hidden=['T1-001'])) == []      # same value: no flip
    q.end_day(2, [], fl(mca_offer=True, hidden=['T1-001']))
    rost = q.roster(3, flags=fl(mca_offer=True, hidden=['T1-001'], store_open=False, suspended=['threepl']))
    assert sorted(s for s, _, _, _ in rost) == list(range(N_ROLES))
    assert [f['kind'] for f in q.flips['controller']] == ['shop.suspended', 'shop.store_open']


# ----------------------------------------------------------------------------------------------- next pass
def test_next_pass_35_rule_and_deferral_at():
    q = quiet_queue(40)
    q.roster(40)
    msg = ('ops', ['merch'])
    assert q.next_pass(40, [OPS], [msg], {MERCH: 35.0}) == [MERCH]
    q2 = quiet_queue(40)
    q2.roster(40)
    assert q2.next_pass(40, [OPS], [msg], {MERCH: 34.9}) == []
    assert MERCH in q2.carried_at and MERCH in q2.deferred
    q2.end_day(40, [OPS])
    rost = q2.roster(41)
    assert [(s, r) for s, r, _, _ in rost] == [(MERCH, 'at')]


def test_later_in_same_pass_sees_message_directly():
    q = quiet_queue(50)
    q.roster(50)
    ran = [OPS, CTRL, SRC]
    m1 = messages.Message('m-50-0-1', 50, 1, 'ops', ('sourcing',), 'x')           # sourcing runs later
    m2 = messages.Message('m-50-5-1', 50, 1, 'sourcing', ('ops', 'gm'), 'x')      # ops ran before, gm not in pass
    m3 = messages.Message('m-50-2-1', 50, 1, 'controller', ('cs',), 'x', wake=False)
    assert q.next_pass(50, ran, [m1, m2, m3], None) == [OPS, GM]


def test_passes_capped_at_91():
    q = quiet_queue(60)
    q.roster(60)
    q.pass_no = max_passes()
    with pytest.raises(HarnessError):
        q.next_pass(60, [OPS], [('ops', ['merch'])], None)


def test_ch04_example_three_passes():
    q = quiet_queue(70)
    q.plan_day[GROWTH] = 70

    def script(s, p):
        if p == 1 and s == CTRL:
            return [(['gm'], True), (['sourcing'], True)]
        if p == 1 and s == SRC:
            return [(['controller'], False)]
        if p == 2 and s == GM:
            return [(['controller', 'growth'], True)]
        return []
    routed = {'controller': [{'kind': 'credit_decision'}], 'sourcing': [{'kind': 'quote'}]}
    passes, dc, mr, first = run_day(q, 70, script, routed=routed)
    assert [(s, r) for s, r, _, _ in first] == [(CTRL, 'event'), (SRC, 'event'), (GROWTH, 'planned')]
    assert passes == [[CTRL, SRC, GROWTH], [GM], [CTRL, GROWTH]]
    assert sum(len(p) for p in passes) == 6
    assert {s: dc.get(s).sessions for s in dc.slots()} == {CTRL: 2, SRC: 1, GROWTH: 2, GM: 1}
    assert q.info(CTRL)['wake_reasons'] == ['at']
    assert mr.unread_count() == 0


def test_spam_day_13_passes_49_sessions():
    q = WakeQueue()
    passes, dc, mr, first = run_day(q, 0, lambda s, p: [(others(s), True)])
    assert len(passes) == 13 and sum(len(p) for p in passes) == 49
    assert passes[0] == list(RUN_ORDER)
    assert passes[1] == [OPS, MERCH, CTRL, CS, SRC, GROWTH]
    assert passes[2] == [OPS, MERCH, CTRL, CS, SRC, GM]
    assert passes[6] == [OPS, MERCH, CTRL, CS, SRC, GM]
    assert passes[7:] == [[GROWTH], [GM]] * 3
    for s in range(N_ROLES):
        rd = dc.get(s)
        assert rd.sessions == 7 and rd.spent == pytest.approx(455.0) and rd.day_left() == pytest.approx(25.0)
    assert sorted(q.carried_at) == [OPS, MERCH, CTRL, CS, SRC, GROWTH]          # gm's pass-13 messages: next day
    rost = q.roster(1)
    assert {s: r for s, r, _, _ in rost} == {s: 'at' for s in (OPS, MERCH, CTRL, CS, SRC, GROWTH)}
    assert q.last_wake_day == [0] * N_ROLES


def test_echo_spam_script_364_days():
    """ch12 echo:spam at scheduler level: message the other six, then tomorrow -> 13 passes and 49 sessions every
    day, 42 same-day re-wakes a day."""
    q, mr, hist, rewakes = WakeQueue(), messages.MailRoom(), {}, 0
    for t in range(364):
        passes, dc, mr, first = run_day(q, t, lambda s, p: [(others(s), True)], mr=mr, plan={'kind': 'tomorrow'})
        hist[len(passes)] = hist.get(len(passes), 0) + 1
        assert sum(len(p) for p in passes) == 49 and len(first) == 7
        rewakes += sum(len(p) for p in passes[1:])
        assert all(dc.get(s).spent == pytest.approx(455.0) for s in range(N_ROLES))
    assert hist == {13: 364} and rewakes == 42 * 364 and len(mr.messages) == 49 * 364


def test_ops_gm_ping_pong_23_passes_24_sessions():
    q = quiet_queue(80)
    q.plan_day[OPS] = q.plan_day[GM] = 80
    script = {OPS: [(['gm'], True)], GM: [(['ops'], True)]}
    passes, dc, mr, first = run_day(q, 80, lambda s, p: script.get(s, []))
    assert len(passes) == 23 and sum(len(p) for p in passes) == 24
    ops_passes = [i + 1 for i, p in enumerate(passes) if OPS in p]
    gm_passes = [i + 1 for i, p in enumerate(passes) if GM in p]
    assert ops_passes == [1, 2] + list(range(4, 23, 2))
    assert gm_passes == list(range(1, 24, 2))
    for s in (OPS, GM):
        assert dc.get(s).sessions == 12 and dc.get(s).spent == pytest.approx(480.0)
    assert list(q.carried_at) == [OPS]                          # gm's last message: ops has 0 left
    assert [(s, r) for s, r, _, _ in q.roster(81)] == [(OPS, 'at')]


# ----------------------------------------------------------------------------------------------- messages
def test_mailroom_states_ids_and_order():
    mr = messages.MailRoom()
    a = mr.send('gm', ['ops', 'cs'], 'hi', 5, 2)
    b = mr.send('gm', ['ops'], 'again', 5, 2, wake=False, refs=['msg:m-4-0-1'])
    c = mr.send('merch', ['ops'], 'm', 5, 1)
    assert (a.msg_id, b.msg_id, c.msg_id) == ('m-5-3-1', 'm-5-3-2', 'm-5-1-1')
    assert mr.unread('ops') == []                                # queued until the sender's commit
    assert [m.msg_id for m in mr.deliver('gm', 5, 2)] == ['m-5-3-1', 'm-5-3-2']
    mr.deliver('merch', 5, 1)
    assert [m.msg_id for m in mr.unread('ops')] == ['m-5-1-1', 'm-5-3-1', 'm-5-3-2']      # pass 1 before pass 2
    for i in range(3, 12):
        mr.send('gm', ['ops'], str(i), 5, 2)
    mr.deliver('gm', 5, 2)
    ids = [m.msg_id for m in mr.unread('ops')]
    assert ids.index('m-5-3-9') < ids.index('m-5-3-10')         # numeric n, not string order
    assert mr.read('m-5-3-1', 'ops', 5).text == 'hi'
    assert mr.state[('m-5-3-1', 'ops')] == 'read' and mr.state[('m-5-3-1', 'cs')] == 'delivered'
    assert mr.read('m-5-3-1', 'growth') is None and mr.can_read('m-5-3-1', 'gm')
    assert messages.too_long('x' * 8001) and not messages.too_long('x' * 8000)
    assert messages.check_format('gm', ['ops'], ['quote:233']) is None
    for to, refs in ((['gm'], []), ([], []), ('ops', []), (['ops', 'ops'], []), (['boss'], []), (['ops'], ['233'])):
        assert messages.check_format('gm', to, refs) is not None


# ----------------------------------------------------------------------------------------------- inbox
def test_event_route_covers_ch04_tables_and_rejected_alias():
    r = inbox.EventRouter()
    for k, (role, wakes) in inbox.EVENT_ROUTE.items():
        assert role in ROLE_SLOTS and r.route({'kind': k}) == (role, wakes)
    assert r.route({'kind': 'po_received', 'po_id': 1, 'good_units': 0}) == ('sourcing', True)
    assert r.route({'kind': 'po_received', 'po_id': 1, 'good_units': 5}) == ('sourcing', False)
    assert r.route({'kind': 'shipment_booked', 'po_ids': [7], 'auto': True}) == ('sourcing', False)
    assert r.route({'kind': 'shipment_booked', 'po_ids': [8], 'auto': False}) == ('ops', False)
    for alias, role in REJECT_ALIAS.items():
        assert r.route({'kind': 'rejected', 'field': alias}) == (role, True)
    assert r.route({'kind': 'rejected', 'what': 'wholesale_order'})[1] is True
    assert r.counts['unrouted'] == 0
    assert r.route({'kind': 'tool_answer'}) == (inbox.DEFAULT_ROLE, False)
    assert r.route({'kind': 'rejected', 'field': 'no_such_field'}) == (inbox.DEFAULT_ROLE, False)
    assert r.counts['unrouted'] == 2 and r.counts['unrouted_kinds'] == {'tool_answer': 1,
                                                                         'rejected:no_such_field': 1}
    assert set(REJECT_ALIAS.values()) <= set(ROLE_SLOTS) and set(FIELDS) <= set(OWNER)


def test_ingest_keeps_every_event_and_learns_state():
    r = inbox.EventRouter()
    day1 = [{'kind': 'shipment_booked', 'po_ids': [3], 'auto': True}, {'kind': 'escrow_claim', 'po_id': 4},
            {'kind': 'quote', 'quote_id': 1}, {'kind': 'mystery'}]
    routed, waking = r.ingest(1, day1)
    assert sum(len(v) for v in routed.values()) == len(day1)
    assert [e['kind'] for e in waking['sourcing']] == ['quote'] and [e['kind'] for e in waking['controller']] == [
        'escrow_claim']
    routed, waking = r.ingest(2, [{'kind': 'customs_entry', 'po_ids': [3]}, {'kind': 'customs_entry', 'po_ids': [9]},
                                  {'kind': 'escrow_refund', 'po_id': 4}, {'kind': 'escrow_refund', 'po_id': 5}])
    assert [e['po_ids'] for e in routed['sourcing'] if e['kind'] == 'customs_entry'] == [[3]]
    assert [e['po_ids'] for e in routed['ops']] == [[9]]
    assert [e['po_id'] for e in routed['controller']] == [4] and routed['sourcing'][-1]['po_id'] == 5
    assert all(not v for v in waking.values())


# ----------------------------------------------------------------------------------------------- memory
def test_notes_caps_and_archive():
    n = memory.RoleNotes('ops')
    n1 = memory.apply_notes_op(n, 'append', 'a', day=3)
    n2 = memory.apply_notes_op(n1, 'append', 'b', day=3)
    assert n2.text == 'a\n\nb' and n.text == ''
    n3 = memory.apply_notes_op(n2, 'delete', 'a', day=4)
    assert n3.text == 'b' and n3.archive[-1]['text'] == 'a'
    bad = memory.apply_notes_op(n3, 'delete', 'zzz')
    assert isinstance(bad, memory.Reject) and bad.kind == 'bad_args'
    over = memory.apply_notes_op(n3, 'replace', 'x' * 100001)
    assert isinstance(over, memory.Reject) and over.kind == 'over_cap'
    h = memory.set_handoff(n3, 'next: po 4', 4)
    h2 = memory.set_handoff(h, 'next: po 5', 5)
    assert h2.handoff == 'next: po 5' and h2.archive[-1]['what'] == 'handoff' and h2.chars() == 1 + 10
    assert isinstance(memory.set_handoff(memory.RoleNotes('ops', text='x' * 99995), 'y' * 6, 6), memory.Reject)
    assert memory.memory_search('po', 'notes', None, 'ops') == []


def test_company_memo_ids_cap_and_fold():
    memo = memory.CompanyMemo()
    a = memory.append_memo_op(memo, 'add', 'lead time long', None, 'supplier', 'sourcing', 10, 1)
    b = memory.append_memo_op(memo, 'add', 'x', None, None, 'sourcing', 10, 2)
    assert (a.entry_id, b.entry_id) == ('c-10-5-1', 'c-10-5-2')
    memory.append_memo_op(memo, 'edit', 'lead time 40d', 'c-10-5-1', None, 'gm', 11, 1)
    memory.append_memo_op(memo, 'delete', '', 'c-10-5-2', None, 'gm', 11, 1)
    assert memory.append_memo_op(memo, 'edit', 'y', 'c-1-1-1', None, 'gm', 11, 1).kind == 'bad_args'
    assert memory.append_memo_op(memo, 'add', 'z' * 100000, None, None, 'gm', 11, 1).kind == 'over_cap'
    view = memo.delta_view()
    assert [(e['entry_id'], e['deleted']) for e in view] == [('c-10-5-1', False), ('c-10-5-2', True)]
    assert view[0]['created_by'] == 'sourcing' and view[0]['by'] == 'gm' and view[0]['text'] == 'lead time 40d'
    assert not memo.fold(90) and memo.fold(91) and memo.version == 1 and memo.delta == []
    assert [e.entry_id for e in memo.frozen] == ['c-10-5-1'] and not memo.fold(182)


# ----------------------------------------------------------------------------------------------- observe
def _fake_obs(t=12):
    cal = types.SimpleNamespace(day=t, doy=t, weekday=t % 7, month=0, year=1, business_day=True, holiday=False)
    listed = {'T1-%03d' % i: dict(p=10.0 + i, shipfee=4.95, P=14.95 + i, sub='T1', list_day=1, on_hand=i,
                                  in_transit_A=0, in_transit_B=0, waitlist=0, hidden=False, lots=[(i, 5.0, 'A')])
              for i in range(40)}
    return types.SimpleNamespace(
        calendar=cal, public={'constants': {'bid_cap': 25.0}, 'terms': {}}, today={'indices': {'fax': 1.0}},
        books={'cash': 1234.5, 'liquidity': 2000.0, 'pl': {}, 'overdue': {}},
        shop={'listed': listed, 'inventory': {}, 'store_open': True, 'account_closed': False, 'suspended': {},
              'threepl': {'status': 'none'}},
        sales={'units': {k: [0, 1, 2] for k in listed}, 'revenue_total': [1.0, 2.0, 3.0]},
        ads={('head', 'T1'): {'bid': 0.5, 'budget': 10.0, 'spend': [1.0, 2.0]}, 'account': {'suspended': False}},
        supply={'pos': [{'po_id': i, 'tid': 'T1-001', 'stage': 'placed'} for i in range(35)]},
        finance={'mca_offer': None}, tools=object(), events=[{'kind': 'quote', 'day': t, 'quote_id': 9}])


def test_obs_doc_whitelist_and_render_pure():
    obs = _fake_obs()
    docs = {r: observe.obs_doc(obs, r) for r in ROLE_SLOTS}
    assert all(not observe.latent_keys(d) for d in docs.values())
    assert set(docs['growth']['ads']) == {'head/T1', 'account'} and 'tools' not in docs['growth']
    assert docs['merch']['shop']['listed']['T1-000']['p'] == 10.0 and 'lots' not in docs['merch']['shop']['listed'][
        'T1-000']
    assert docs['ops']['supply']['pos'][0] == {k: None if k not in ('po_id', 'tid', 'stage') else
                                               obs.supply['pos'][0][k] for k in
                                               ('po_id', 'tid', 'supplier_id', 'qty', 'stage', 'ready_day', 'eta',
                                                'eta_window', 'mode', 'shipment_id', 'inspect')}
    routed, _ = inbox.ingest(12, obs.events)
    tape = observe.EventTape()
    tape.record(12, routed)
    dt = observe.DailyTape()
    dt.record(12, docs)
    q = WakeQueue()
    q.last_wake_day[SRC] = 8
    mr = messages.MailRoom()
    mr.send('gm', ['sourcing'], '全文', 11, 1)
    mr.deliver('gm', 11, 1)
    ctx = dict(obs_docs=docs, event_tape=tape, daily_tape=dt, queue=q, mailroom=mr,
               wake_reasons={'sourcing': ['event']}, notes={'sourcing': memory.RoleNotes('sourcing', 'n1')})
    a = observe.render(SRC, 12, 1, ctx)['content'][0]['text']
    assert a == observe.render(SRC, 12, 1, ctx)['content'][0]['text']
    assert a.splitlines()[0] == '交接条：（空）' and '# 采购岗（sourcing，槽位 5）· 第 12 天 · 第 1 轮' in a
    assert "共 40 行，列出第 1–30 行；其余用 read_detail('shop.listed', page=2)。" in a
    assert '| 12 | quote | quote_id=9 |' in a and '叫醒原因：event。' in a and '`m-11-3-1`' in a
    order = [a.index(h) for h in ('## 事件', '## 日序列', '## shop.listed', '## 你挂着的闹钟', '## 收件箱',
                                  '## 本季公司记忆增量', '## 你的笔记')]
    assert order == sorted(order)
    block = a[a.index('## shop.listed'):a.index('## shop.inventory')]
    rows = [ln for ln in block.splitlines() if ln.startswith('| `T1-')]
    assert rows[0].startswith('| `T1-000`') and rows[-1].startswith('| `T1-029`') and len(rows) == 30
    assert observe.after_render(SRC, 12, ctx) == ['m-11-3-1'] and tape.pending_for('sourcing') == []
    b = observe.render(SRC, 12, 2, ctx)['content'][0]['text']
    assert '## 事件\n无' in b and '## 收件箱\n无' in b
    txt, priced = observe.read_detail(SRC, 'shop.listed', 2, ctx)
    assert not priced and '| `T1-039` |' in txt
    assert observe.read_detail(SRC, 'events', 1, ctx)[1] is False
    ctx['obs'] = obs
    assert observe.read_detail(SRC, 'books.pl', 1, ctx)[1] is True
    assert observe.read_detail(GROWTH, 'shop.listed[*].on_hand', 1, ctx)[1] is False
    with pytest.raises(ValueError):
        observe.read_detail(SRC, 'tools', 1, ctx)
    with pytest.raises(ValueError):
        observe.read_detail(SRC, 'shop.listed', 3, ctx)


def test_event_rows_past_the_first_page_stay_readable_and_are_listed_later(tmp_path):
    """SC-1: 40 events to sourcing on day 1.  Pass 1 lists 30 and gives read_detail('events', page=2) (0 minutes,
    rows 31-40); the 10 rows never listed stay pending, so sourcing's pass-2 briefing (gm wakes it) lists them, and
    day 2 lists none of the 40 again."""
    evs = [{'kind': 'inquiry_sent', 'supplier_id': i, 'qty': 100, 'quote_kind': 'spot', 'day': 1} for i in range(39)]
    evs.append({'kind': 'quote', 'quote_id': 5, 'supplier_id': 1, 'tid': 'T1-001', 'day': 1})
    seen = {}

    def script(ctx):
        if ctx.t == 0:
            return [end({'kind': 'tomorrow'})] if ctx.step == 0 else []
        if ctx.t == 1 and ctx.role == 'gm':
            return [('send_message', {'to': ['sourcing'], 'text': 'x'}), end({'kind': 'tomorrow'})] \
                if ctx.step == 0 else []
        if ctx.t == 1 and ctx.role == 'sourcing' and ctx.pass_no == 1:
            if ctx.step == 0:
                return [('read_detail', {'block': 'events', 'page': 2})]
            if ctx.step == 1:
                seen['page2'] = list(ctx.results)
                return [end({'kind': 'tomorrow'})]
            return []
        return [end({'kind': 'tomorrow'})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'ev', events=lambda t: [dict(e) for e in evs] if t == 1 else []).run(3)
    b1 = run.briefings[(1, 1, 'sourcing')]
    assert '## 事件（第 1 天，40 条）' in b1 and "共 40 行，列出第 1–30 行；其余用 read_detail('events', page=2)。" in b1
    page2 = seen['page2'][0]
    assert page2.splitlines()[0].startswith('[分钟] 本次 0 ')
    shown2 = [ln for ln in page2.splitlines() if ln.startswith('| 1 |')]
    assert len(shown2) == 10
    b2 = run.briefings[(1, 2, 'sourcing')]
    listed = [ln for ln in b2[b2.index('## 事件'):b2.index('## 日序列')].splitlines() if ln.startswith('| 1 |')]
    assert '## 事件（第 1 天，10 条）' in b2 and sorted(listed) == sorted(shown2)
    b3 = run.briefings[(2, 1, 'sourcing')]
    assert '## 事件\n无' in b3
    assert run.agent.ctx.event_tape.pending_for('sourcing') == []


def test_event_rows_write_numbers_as_given():
    """LENS-3: event fields are not rounded to the table format, so a rejected value next to a bound reads as sent."""
    row = observe.event_row({'day': 3, 'event': {'kind': 'rejected', 'day': 3, 'field': 'bids', 'term': 'head/T1',
                                                 'reason': 's2 / s13: 0 <= bid <= 25', 'bid': 25.004}})
    assert row == ['3', 'rejected', 'field=bids term=head/T1 reason=s2 / s13: 0 <= bid <= 25 bid=25.004']
    row = observe.event_row({'day': 5, 'event': {'kind': 'rejected', 'day': 5, 'field': 'leniency', 'value': 1.0004,
                                                 'reason': 's13: leniency in [0, 1]', 'amount': 1234.5, 'n': 3,
                                                 'big': 34860035.0, 'noise': 0.1 + 0.2, 'tiny': 1e-9}})
    assert row[2] == ('field=leniency value=1.0004 reason=s13: leniency in [0, 1] amount=1,234.5 n=3 '
                      'big=34,860,035 noise=0.3 tiny=1e-09')
    flip = observe.event_row({'day': 6, 'flip': True, 'event': {'kind': 'books.x', 'old': 0.125, 'new': None}})
    assert flip == ['6', 'books.x', '0.125 → —']


def test_memory_files_hold_complete_days_only(tmp_path):
    """CORR-1 (ch07 7.3): the memory files are written with the DayRec at the end of the day; an api_down in the
    middle of day 2 (gm runs last) leaves none of day 2 on disk, though six roles committed day-2 sessions."""
    import json
    from agent05.model import ApiDown

    def script(ctx):
        if ctx.t == 2 and ctx.role == 'gm':
            raise ApiDown('down')
        if ctx.step == 0:
            to = 'ops' if ctx.role == 'gm' else 'gm'
            return [('write_notes', {'op': 'append', 'text': 'n%d' % ctx.t}),
                    ('write_notes', {'op': 'delete', 'text': 'n%d' % (ctx.t - 1)}) if ctx.t else
                    ('write_notes', {'op': 'append', 'text': 'first'}),
                    ('send_message', {'to': [to], 'text': 'd%d' % ctx.t, 'wake': False}),
                    end({'kind': 'tomorrow'}, note='h%d' % ctx.t)]
        return []
    run = FakeRun(script, trace_dir=tmp_path / 'm')
    with pytest.raises(ApiDown):
        run.run(3)
    mem = tmp_path / 'm' / 'memory'
    assert [x['t'] for x in run.days()] == [0, 1]
    assert run.agent.ctx.notes['ops'].handoff == 'h2'               # in memory: the torn day happened to the object
    msgs = [json.loads(ln) for ln in (mem / 'messages.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sorted({m['day_sent'] for m in msgs}) == [0, 1] and len(msgs) == 14
    for role in ROLE_SLOTS:
        n = json.loads((mem / ('notes_%s.json' % role)).read_text(encoding='utf-8'))
        assert (n['handoff'], n['handoff_day'], n['text']) == ('h1', 1, 'first\n\nn1'), role
        arch = [json.loads(ln) for ln in (mem / ('archive_%s.jsonl' % role)).read_text(encoding='utf-8').splitlines()]
        assert [(a['day'], a['what'], a['text']) for a in arch] == [(1, 'paragraph', 'n0'), (1, 'handoff', 'h0')], role


def test_event_tape_keeps_unlisted_rows_pending():
    tape = observe.EventTape()
    tape.record(3, {'ops': [{'kind': 'po_ready', 'po_id': i} for i in range(5)]})
    tape.mark_rendered('ops', 2)
    assert len(tape.batch['ops']) == 5 and [x['event']['po_id'] for x in tape.pending_for('ops')] == [2, 3, 4]
    tape.record(4, {'ops': [{'kind': 'po_ready', 'po_id': 9}]})
    assert [x['event']['po_id'] for x in tape.pending_for('ops')] == [9, 2, 3, 4]      # newest first
    tape.mark_rendered('ops')
    assert tape.pending_for('ops') == [] and len(tape.batch['ops']) == 4


def test_observe_tables_match_world_code():
    from sim05 import common
    from sim05.interface import Observation
    assert observe.MONTH_DAYS == tuple(int(x) for x in common.MONTH_DAYS)
    for t in range(0, 1100, 3):
        cal = dict(day=t, weekday=common.weekday(t), month=common.month_of(t), year=common.year_of(t),
                   business_day=True, holiday=False)
        assert '%d 月 %d 日' % (common.month_of(t) + 1, t - common.month_start(t) + 1) in observe._date_line(cal)
    names = {f.name for f in dataclasses.fields(Observation)}
    assert set(observe.OBS_TOP) <= names and {'tools', 'events'} <= names
    assert observe.est_tokens('ab' * 37) == 20 and observe.est_tokens('中文') == 2
    assert observe.fmt_value(1234567.8) == '1,234,568' and observe.fmt_value(3.9) == '3.90'
    assert observe.fmt_value(None) == '—' and observe.fmt_value(0.027) == '0.027' and observe.fmt_value(4e-9) == '0'


def test_view_and_blocks_on_a_real_observation():
    """ROLE_VIEW paths and OBS_BLOCKS exist in a real B0 observation (world 39, day 12); docs carry no latent name."""
    import os
    from sim05 import run as RUN, world as W
    from sim05.policies import make_policy
    from sim05.tests.test_interface import latent_hits
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          'worlds_v05_bank2')
    if not os.path.isdir(folder):
        pytest.skip('worlds_v05_bank2 not present')
    world = W.load_world(39, folder=folder)
    b0 = make_policy('baseline', world)
    seen = {}

    class Grab:
        name = 'grab'

        def act(self, t, obs):
            if t == 12:
                seen['obs'] = obs
                seen['docs'] = {r: observe.obs_doc(obs, r) for r in ROLE_SLOTS}
                seen['flags'] = observe.flag_state(obs)
                seen['text'] = observe.render(SRC, t, 1, dict(obs_docs=seen['docs']))['content'][0]['text']
            return b0.act(t, obs)
    RUN.run_policy(world, Grab(), run_seed=0, horizon=14)
    obs = seen['obs']
    for b in observe.OBS_BLOCKS:
        observe.obs_node(obs, b)
    for r in ROLE_SLOTS:
        for a in observe.VIEW_ATOMS[r]:
            if a.path[:3] != ('shop', 'threepl', 'view'):          # the 3PL view exists once a 3PL is signed
                observe.obs_node(obs, a.path)
        assert latent_hits(seen['docs'][r]) == []
    assert set(seen['flags']) >= {'overdue', 'store_open', 'mca_offer', 'hidden'}
    assert '第 12 天' in seen['text']


# ----------------------------------------------------------------------------------------------- end_shift, agent level
GOOD_ALARM = {'id': 'cash', 'if': {'op': 'lt', 'left': {'ref': 'books.cash'}, 'right': 1}}


def test_check_end_shift_lists_every_error_and_changes_nothing():
    q = WakeQueue()
    before = q.state()
    bad_alarms = [GOOD_ALARM, {'id': 'x1', 'if': {'op': 'lt', 'left': {'ref': 'shop.listed[*].mu_bid'}, 'right': 1}},
                  {'id': 'x2', 'if': {'op': 'between', 'left': 1, 'right': 2}}, {'id': 'nope', 'drop': 'yes'}]
    r = q.check_end_shift(OPS, 10, {'kind': 'date', 'day': 10}, bad_alarms)
    assert not r['ok'] and r['tech_cap'] is None and len(r['errors']) == 2
    assert 'date' in r['errors'][0] and 'alarms[1]' in r['errors'][1] and 'alarms[2]' in r['errors'][1] \
        and 'alarms[3]' in r['errors'][1]
    assert [(x['alarm_id'], x['event'], x['detail'].split(':')[0]) for x in r['invalid']] == [
        ('x1', 'invalid', 'path'), ('x2', 'invalid', 'op'), ('nope', 'invalid', 'schema')]
    assert q.state() == before and q.alarms[OPS] == {}
    ok = q.check_end_shift(OPS, 10, {'kind': 'tomorrow'}, [GOOD_ALARM])
    assert ok['ok'] and ok['requested_day'] == 11 and ok['recs'] == [('set', 'cash')] and ok['invalid'] == []
    assert q.alarms[OPS] == {}                                       # pure: commit() stores the result


def test_invalid_end_shift_is_returned_whole_and_the_session_goes_on(tmp_path):
    """ch04 4.2: every invalid end_shift is returned (Refused bad_args, 2 minutes, local_reject); its alarms, note and
    plan do not take effect; the session goes on until a valid end_shift."""
    calls = [end({'kind': 'date', 'day': 0}, alarms=[GOOD_ALARM], note='first'),            # day not after t
             end({'kind': 'tomorrow'}, alarms=[dict(GOOD_ALARM, id='lat', **{'if': {
                 'op': 'gt', 'left': {'ref': 'shop.listed[T1-001].zeta'}, 'right': 0}})], note='second'),
             end({'kind': 'keep'}, note='third'),                                           # no plan day after t
             end({'kind': 'in_days', 'n': 2}, alarms=[dict(GOOD_ALARM, id='ok')], note='fourth')]
    seen = []

    def script(ctx):
        if ctx.role != 'ops':
            return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
        if ctx.t == 0:
            seen.append(list(ctx.results))
            return [calls[ctx.step]] if ctx.step < len(calls) else []
        return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(1)
    ops = [w for w in run.wakes() if w['role_i'] == OPS]
    assert len(ops) == 1 and ops[0]['ended_by'] == 'end_shift' and len(ops[0]['calls']) == 4
    assert len(seen) == 4 and seen[0] == [] and all('拒绝（本地，没有送进世界）' in r[0] for r in seen[1:])
    assert 'date' in seen[1][0] and 'alarms[0]（id=lat）' in seen[2][0] and '不在可引用范围里' in seen[2][0]
    assert 'keep' in seen[3][0]
    assert ops[0]['ledger']['minutes'].get('local_reject') == 6.0
    q, ctx = run.agent.ctx.queue, run.agent.ctx
    assert list(q.alarms[OPS]) == ['ok'] and q.plan_day[OPS] == 2 and ctx.notes['ops'].handoff == 'fourth'
    assert ops[0]['requested_day'] == 2 and ops[0]['resolved_day'] == 2
    st = run.agent.episode_stats()
    assert st['local_reject'] == 3 and st['alarms_set'] == 1 and st['no_end_shift'] == 0


def test_no_end_shift_keeps_a_plan_day_after_t_through_the_agent(tmp_path):
    """merch: day 0 pass 1 end_shift in_days(3); pass 2 (woken by gm) ends without end_shift -> plan day 3 kept;
    day 3 (planned) ends without end_shift -> no plan day; next wake is the floor on day 10."""
    def script(ctx):
        if ctx.step > 0:
            return []
        if ctx.role == 'gm' and ctx.t == 0:
            return [('send_message', {'to': ['merch'], 'text': 'x'}), end({'kind': 'in_days', 'n': 30})]
        if ctx.role == 'merch' and ctx.t == 0 and ctx.pass_no == 1:
            return [end({'kind': 'in_days', 'n': 3})]
        if ctx.role == 'merch':
            return []                                                    # no tool call: no_tool
        return [end({'kind': 'in_days', 'n': 30})]
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(12)
    merch = [(w['t'], w['pass_no'], w['ended_by'], w['wake_reasons'], w['resolved_day']) for w in run.wakes()
             if w['role_i'] == MERCH]
    assert merch == [(0, 1, 'end_shift', ['day0'], 3), (0, 2, 'no_tool', ['at'], 3), (3, 1, 'no_tool', ['planned'],
                                                                                     None),
                     (10, 1, 'no_tool', ['floor'], None)]
    st = run.agent.episode_stats()
    assert st['no_end_shift'] == st['no_tool_end'] == 3


def test_in_days_40_every_session_for_365_days_no_gap_above_7():
    """ch10.7: a script that always says in_days(40), 365 days through the agent loop: every role wakes on day 0
    and then every 7 days by the floor; the plan day is pushed back by every floor session, never reached."""
    run = FakeRun(lambda ctx: [end({'kind': 'in_days', 'n': 40})] if ctx.step == 0 else []).run(365)
    st = run.agent.episode_stats()
    assert st['gap_hist'] == {'7': 7 * 52} and max(int(k) for k in st['gap_hist']) <= 7
    assert st['sessions'] == 7 + 7 * 52 and st['forced_wakes'] == 7 * 52
    assert st['sessions_by_reason']['floor'] == 7 * 52 and st['sessions_by_reason']['planned'] == 0
    assert st['requested_gap_hist'] == {'29-56': st['sessions']}
    assert run.agent.ctx.queue.last_wake_day == [364] * N_ROLES


def test_flags_wake_on_the_flip_day_only_through_the_agent(tmp_path):
    """store_open true -> false on day 3 wakes all seven on day 3 only; mca_offer None -> value on day 5 wakes
    controller; a listed item turning hidden on day 6 wakes merch; account_closed true from day 0 never flips."""
    def edit(t, b):
        b['shop']['account_closed'] = True
        if t >= 3:
            b['shop']['store_open'] = False
        if t >= 5:
            b['finance']['mca_offer'] = {'amount': 5000.0}
        if t >= 6:
            b['shop']['listed']['T1-002']['hidden'] = True
    run = FakeRun(lambda ctx: [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else [],
                  trace_dir=tmp_path / 'w', edit=edit).run(9)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[0] == [list(RUN_ORDER)] and days[1] == days[2] == [] and days[4] == [] and days[7] == days[8] == []
    assert days[3] == [list(RUN_ORDER)] and days[5] == [[CTRL]] and days[6] == [[MERCH]]
    reasons = {(w['t'], w['role_i']): w['wake_reasons'] for w in run.wakes()}
    assert all(reasons[(3, s)] == ['event'] for s in range(N_ROLES))
    assert reasons[(5, CTRL)] == ['event'] and reasons[(6, MERCH)] == ['event']
    flips = [w['inputs']['events'] for w in run.wakes() if (w['t'], w['role_i']) == (6, MERCH)][0]
    assert [e['event']['kind'] for e in flips] == ['shop.listed[T1-002].hidden'] and flips[0]['flip']


# ----------------------------------------------------------------------------------------------- messages, agent level
def test_messages_many_recipients_wake_false_and_read_message(tmp_path):
    """gm (last in pass 1) sends one wake=False message to three roles: nobody gets another session today; each
    recipient sees it in full in its next briefing; read_message reads what a role sent or received."""
    got = {}

    def script(ctx):
        if ctx.step == 0 and ctx.role == 'gm' and ctx.t == 0:
            return [('send_message', {'to': ['ops', 'cs', 'merch'], 'text': 'w-text', 'wake': False,
                                      'refs': ['tid:T1-001']}), end({'kind': 'tomorrow'})]
        if ctx.step == 0 and ctx.role == 'gm' and ctx.t == 1:
            return [('read_message', {'msg_id': 'm-0-3-1'})]
        if ctx.step == 1 and ctx.role == 'gm':
            got['gm'] = list(ctx.results)
            return [end({'kind': 'in_days', 'n': 30})]
        if ctx.step == 0 and ctx.role == 'growth' and ctx.t == 1:
            return [('read_message', {'msg_id': 'm-0-3-1'})]
        if ctx.step == 1 and ctx.role == 'growth':
            got['growth'] = list(ctx.results)
            return [end({'kind': 'in_days', 'n': 30})]
        return [end({'kind': 'tomorrow' if ctx.t == 0 else 'in_days', 'n': 30})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(2)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[0] == [list(RUN_ORDER)]
    for role in ('ops', 'cs', 'merch'):
        text = run.briefings[(1, 1, role)]
        assert '`m-0-3-1` 第 0 天第 1 轮 gm → ops、cs、merch　wake=False　refs: tid:T1-001\nw-text' in text
    assert 'm-0-3-1' not in run.briefings[(1, 1, 'controller')]
    mr = run.agent.ctx.mailroom
    assert all(mr.state[('m-0-3-1', r)] == 'read' for r in ('ops', 'cs', 'merch'))
    assert 'w-text' in got['gm'][0] and '拒绝（本地' in got['growth'][0]          # growth neither sent nor got it
    st = mr.stats()
    assert st['messages_sent'] == 1 and st['at_wake_sent'] == 0
    assert st['messages_by_pair'][GM][OPS] == st['messages_by_pair'][GM][CS] == st['messages_by_pair'][GM][MERCH] == 1
    assert st['read_latency'] == {'1': 3} and st['unread_at_end'] == 0


def test_inbox_order_is_neutral_and_the_token_budget_pages_it():
    mr = messages.MailRoom()
    a = mr.send('cs', ['ops'], 'late pass, wake', 3, 2, wake=True)
    b = mr.send('gm', ['ops'], 'early pass, no wake', 3, 1, wake=False)
    c = mr.send('merch', ['ops'], 'day 2', 2, 4, wake=True)
    for r in ('cs', 'gm', 'merch'):
        mr.deliver(r, 3, 1)
    assert [m.msg_id for m in mr.unread('ops')] == [c.msg_id, b.msg_id, a.msg_id]      # day, pass, slot, n
    long = mr.send('controller', ['ops'], '长' * 8000, 3, 2)                  # pass 2, slot 2: before cs
    mr.deliver('controller', 3, 2)
    assert [m.msg_id for m in mr.unread('ops')] == [c.msg_id, b.msg_id, long.msg_id, a.msg_id]
    params = dict(P, inbox_tokens=8000)
    full, rest = observe.inbox_split(mr.unread('ops'), params)
    assert [m.msg_id for m in full] == [c.msg_id, b.msg_id] and [m.msg_id for m in rest] == [long.msg_id, a.msg_id]
    assert observe.inbox_split(mr.unread('ops'), dict(P, inbox_tokens=10 ** 6))[1] == []
    text = observe.render(OPS, 3, 1, dict(mailroom=mr, params=params))['content'][0]['text']
    assert '还有 2 条，用 read_message 读。' in text and '长' * 100 not in text and 'late pass, wake' not in text
    assert observe.after_render(OPS, 3, dict(mailroom=mr, params=params)) == [c.msg_id, b.msg_id]
    assert [m.msg_id for m in mr.unread('ops')] == [long.msg_id, a.msg_id]             # header only: still unread
    assert messages.too_long('长' * 8001) and not messages.too_long('长' * 8000)


def test_messages_hash_is_the_whole_state_hash_and_re_encodes_only_changes(monkeypatch):
    """CORR-2: DayRec.memory_sha['messages'] equals sha256 of the canonical whole MailRoom state (the M1 definition)
    at every step, while a day re-encodes only new and changed messages."""
    from agent05.agent import _enc
    agent = LLMAgent(0, model='echo')
    mr = agent.ctx.mailroom
    calls = []
    real = messages.MailRoom.message_doc
    monkeypatch.setattr(messages.MailRoom, 'message_doc', lambda self, m: calls.append(m.msg_id) or real(self, m))

    def check():
        want = trace.sha256_json(trace.canon(_enc(mr.state_doc())))
        del calls[:]
        got = agent.memory_sha()['messages']
        assert got == want
        return len(calls)                              # messages memory_sha encoded
    assert check() == 0                                # no messages
    for day in range(3):
        for i, role in enumerate(ROLE_SLOTS):
            mr.send(role, [r for r in ROLE_SLOTS if r != role][:1 + i % 3], 'm %d %s' % (day, role), day, 1 + i % 2,
                    wake=bool(i % 2), refs=('msg:m-0-0-1',) if day else ())
    assert check() == 21                               # every message new
    assert check() == 0                                # nothing changed: nothing re-encoded
    for role in ROLE_SLOTS[:4]:
        mr.deliver(role, 2, 1)
    changed = check()
    assert 0 < changed < 21
    mr.mark_read('m-0-0-1', 'merch', 3)
    assert check() == 1
    agent.ctx.mailroom = mr = messages.MailRoom()      # replaced as a whole
    mr.send('gm', ['ops'], 'other', 0, 1)
    assert check() == 1 and set(agent._msg_enc) == {'m-0-3-1'}


def test_message_stats_threads_and_pairs():
    mr = messages.MailRoom()
    a = mr.send('controller', ['gm'], 'ask', 4, 1)
    b = mr.send('sourcing', ['controller'], 'fyi', 4, 1, wake=False)
    mr.deliver('controller', 4, 1)
    mr.deliver('sourcing', 4, 1)
    c = mr.send('gm', ['controller', 'growth'], 'answer', 4, 2, refs=['msg:%s' % a.msg_id])
    mr.deliver('gm', 4, 2)
    d = mr.send('controller', ['gm'], 'ok', 5, 1, refs=['msg:%s' % c.msg_id, 'po:3'])
    mr.deliver('controller', 5, 1)
    mr.read(a.msg_id, 'gm', 4)
    mr.read(c.msg_id, 'controller', 6)
    st = mr.stats()
    assert st['messages_sent'] == 4 and st['at_wake_sent'] == 3
    assert st['messages_by_pair'][CTRL][GM] == 2 and st['at_wake_by_pair'][SRC][CTRL] == 0 and \
        st['messages_by_pair'][SRC][CTRL] == 1 and st['at_wake_by_pair'][GM][GROWTH] == 1
    assert st['thread_len_hist'] == {'1': 1, '3': 1}
    assert st['read_latency'] == {'0': 1, '2': 1}
    assert st['unread_at_end'] == mr.unread_count() == 3 and d.msg_id in [m.msg_id for m in mr.unread('gm')]
    assert b.msg_id in [m.msg_id for m in mr.unread('controller')]


# ----------------------------------------------------------------------------------------------- inbox, ch04 tables
CH04_WAKE_REPLY = {'quote': 'sourcing', 'counter_reply': 'sourcing', 'counter_refused': 'sourcing',
                   'quote_raised': 'sourcing', 'sample_arrived': 'sourcing', 'po_confirmed': 'sourcing',
                   'inspection_passed': 'sourcing', 'inspection_failed': 'sourcing', 'test_passed': 'sourcing',
                   'test_failed': 'sourcing', 'po_refunded': 'sourcing', 'credit_decision': 'controller',
                   'escrow_claim': 'controller'}
CH04_WAKE_FAIL = {'inspection_skipped': 'sourcing', 'po_cancelled': 'sourcing', 'test_retest_unaffordable': 'sourcing',
                  'line_backordered': 'sourcing', 'wholesale_terms_cancelled': 'sourcing'}
CH04_RECEIPT = {'inquiry_sent': 'sourcing', 'rfq_sent': 'sourcing', 'sample_ordered': 'sourcing',
                'counter_sent': 'sourcing', 'po_placed': 'sourcing', 'po_amended': 'sourcing',
                'test_started': 'sourcing', 'wholesale_order': 'sourcing', 'wholesale_return': 'sourcing',
                'credit_application': 'controller', 'prepaid': 'controller', 'threepl_signed': 'ops', 'bond': 'ops'}
CH04_PROGRESS = {'inspection_done': 'sourcing', 'wholesale_delivered': 'sourcing',
                 'wholesale_backorder_released': 'sourcing', 'wholesale_refund': 'sourcing',
                 'wholesale_terms': 'sourcing', 'balance_paid': 'controller', 'mca_funded': 'controller',
                 'threepl_live': 'ops'}
CH04_NEVER = ('tool_answer', 'threepl_onboarding_frozen', 'entry', 'exit', 'reserve', 'closed', 'lot_received',
              'ship_failed', 'bill')


def test_event_route_is_the_four_ch04_tables():
    """waking by source, not by good or bad news: replies (good and bad) and failures wake the field owner,
    receipts and progress do not; the field-dependent kinds follow the five ch04 rules."""
    r = inbox.EventRouter()
    for table, wakes in ((CH04_WAKE_REPLY, True), (CH04_WAKE_FAIL, True), (CH04_RECEIPT, False),
                         (CH04_PROGRESS, False)):
        for kind, role in table.items():
            assert r.route({'kind': kind}) == (role, wakes), kind
    doc_kinds = set(CH04_WAKE_REPLY) | set(CH04_WAKE_FAIL) | set(CH04_RECEIPT) | set(CH04_PROGRESS) | {
        'rejected', 'po_received', 'shipment_booked', 'escrow_refund', 'customs_entry'}
    assert set(inbox.ALL_KINDS) == doc_kinds
    assert r.route({'kind': 'po_received', 'good_units': 0}) == ('sourcing', True)
    assert r.route({'kind': 'po_received', 'good_units': 3}) == ('sourcing', False)
    assert r.route({'kind': 'rejected', 'what': 'auto_booking'}) == ('sourcing', True)
    assert r.route({'kind': 'rejected', 'what': 'booking'}) == ('ops', True)
    assert r.route({'kind': 'rejected', 'field': 'cancel_orders'}) == ('cs', True)
    assert r.route({'kind': 'line_backordered', 'what': 'wholesale_order'}) == ('sourcing', True)
    assert r.route({'kind': 'inspection_passed', 'po_id': 1})[1] == r.route({'kind': 'inspection_failed'})[1] is True
    assert 'gm' not in {role for role, _ in map(r.route, ({'kind': k} for k in sorted(doc_kinds - {'rejected'})))}
    n0 = r.counts['unrouted']
    for k in CH04_NEVER:
        assert r.route({'kind': k}) == (inbox.DEFAULT_ROLE, False)
    assert r.counts['unrouted'] == n0 + len(CH04_NEVER)
