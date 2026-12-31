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
only on the flip day, not while they stay, not on day 0.

agent05solo: one role 'solo' in slot 0 gets every event and every flag flip and has one pass a day (no messages,
nothing wakes it again the same day).  Dropped as inherently multi-role (messages between roles, same-day re-wakes,
several slots in one pass): test_later_in_same_pass_sees_message_directly, test_ch04_example_three_passes,
test_spam_day_13_passes_49_sessions, test_echo_spam_script_364_days, test_ops_gm_ping_pong_23_passes_24_sessions,
test_mailroom_states_ids_and_order, test_messages_many_recipients_wake_false_and_read_message,
test_inbox_order_is_neutral_and_the_token_budget_pages_it,
test_messages_hash_is_the_whole_state_hash_and_re_encodes_only_changes, test_message_stats_threads_and_pairs.
The MailRoom stays empty (test_mailroom_stays_empty_through_the_agent)."""
import dataclasses
import types

import numpy as np
import pytest

from sim05 import common as C
from sim05 import tools as ST
from sim05.fakes import FakeView, tiny_world
from sim05.interface import Calendar, Observation

from agent05solo import inbox, memory, messages, observe, scheduler, trace
from agent05solo.agent import LLMAgent
from agent05solo.clock import DayClock
from agent05solo.model import EchoClient
from agent05solo.roles import (AREA_REJECT_ALIAS, AREAS, FIELDS, N_ROLES, OWNER, P, REJECT_ALIAS, ROLE, ROLE_SLOTS,
                                RUN_ORDER, HarnessError, max_passes)
from agent05solo.scheduler import WakeQueue

SOLO = 0


# ----------------------------------------------------------------------------------------------- helpers
def quiet_queue(t):
    """a queue where nobody wakes on day t unless the test says so (every role woke the day before)."""
    q = WakeQueue()
    q.last_wake_day = [t - 1] * N_ROLES
    return q


def run_day(q, t, plan=None, routed=None, flags=None):
    """one day at scheduler level: the role's session (if it wakes) on a real RoleDay, then next_pass with no wake
    messages (there are none in agent05solo).  plan: next_wake of the end_shift (None: no end_shift).
    Returns (pass lists, DayClock, first roster)."""
    dc = DayClock(P)
    dc.new_day(t)
    first = q.roster(t, routed_events=routed, flags=flags)
    cur, passes = [s for s, _, _, _ in first], []
    while cur:
        passes.append(list(cur))
        for s in cur:
            rd = dc.role_day(s)
            rd.open_session()
            rd.close_session()
            if plan is None:
                q.no_end_shift(s, t)
            else:
                q.set_plan(s, t, plan)
        cur = q.next_pass(t, list(cur), [], dc)
    q.end_day(t, dc.slots(), flags)
    return passes, dc, first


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
    q.set_plan(SOLO, 10, {'kind': 'in_days', 'n': 5})
    rec = q.set_plan(SOLO, 12, {'kind': 'keep'})
    assert rec['kept'] and q.plan_day[SOLO] == 15 and q.plan_set_day[SOLO] == 10
    with pytest.raises(ValueError):
        q.set_plan(SOLO, 15, {'kind': 'keep'})                 # the plan day must be after t


def test_in_days_400_taken_as_is():
    q = quiet_queue(5)
    q.set_plan(SOLO, 5, {'kind': 'in_days', 'n': 400})
    assert q.plan_day[SOLO] == 405
    q.end_day(5, [SOLO])
    rost = q.roster(405)
    assert any(s == SOLO and 'planned' in r for s, _, r, _ in rost)


def test_plan_without_end_shift():
    q = WakeQueue()
    q.set_plan(SOLO, 10, {'kind': 'in_days', 'n': 5})
    assert q.no_end_shift(SOLO, 12) == 15                       # kept: still after t
    assert q.plan_day[SOLO] == 15
    assert q.no_end_shift(SOLO, 15) is None                     # not after t any more -> no plan day
    assert q.plan_day[SOLO] is None and q.plan_set_day[SOLO] is None


def test_last_end_shift_of_the_day_wins():
    q = WakeQueue()
    q.set_plan(SOLO, 20, {'kind': 'in_days', 'n': 3})
    q.set_plan(SOLO, 20, {'kind': 'tomorrow'})
    assert q.plan_day[SOLO] == 21
    q.set_plan(SOLO, 20, {'kind': 'none'})
    assert q.plan_day[SOLO] is None
    q.set_plan(SOLO, 20, {'kind': 'month_end'})
    assert q.plan_day[SOLO] == 30 and q.plan_kind[SOLO] == 'month_end'


# ----------------------------------------------------------------------------------------------- first pass
def test_day0_all_roles():
    q = WakeQueue()
    assert q.last_wake_day == [-P['FLOOR_DAYS']] * N_ROLES == [-7]
    rost = q.roster(0)
    assert [s for s, _, _, _ in rost] == list(RUN_ORDER) == [SOLO]
    assert all(r == 'day0' and rs == ['day0'] and not forced for _, r, rs, forced in rost)


def test_reason_priority_and_forced():
    q = quiet_queue(30)
    q.plan_day[SOLO] = 30
    q.last_wake_day[SOLO] = 20
    rost = {s: (r, rs, f) for s, r, rs, f in q.roster(30, routed_events={'solo': [{'kind': 'quote'}]})}
    assert rost == {SOLO: ('event', ['event', 'planned', 'floor'], False)}
    q2 = quiet_queue(30)
    q2.last_wake_day[SOLO] = 23                                 # floor only -> forced
    assert [(s, r, rs, f) for s, r, rs, f in q2.roster(30)] == [(SOLO, 'floor', ['floor'], True)]
    q3 = quiet_queue(30)
    q3.last_wake_day[SOLO] = 25
    q3.carried_at[SOLO] = [None]                                # the queue still knows 'at' (never set in solo)
    assert q3.roster(30)[0][1:3] == ('at', ['at']) and q3.carried_at == {}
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
    """every flip goes to the one role (agent05: controller / merch / growth / all)."""
    def fl(**kw):
        base = dict(overdue=[], suspended=[], account_closed=False, store_open=True, ads_suspended=False,
                    mca_offer=False, mca_offer_value=None, listed=['T1-001'], hidden=[])
        base.update(kw)
        return base
    assert set(scheduler.FLAG_ROUTE.values()) == {ROLE_SLOTS}
    q = WakeQueue()
    q.roster(0, flags=fl(mca_offer=True))
    assert q.flips == {}                                        # no previous day on day 0
    q.end_day(0, range(N_ROLES), fl())
    q.last_wake_day = [0] * N_ROLES
    rost = q.roster(1, flags=fl(mca_offer=True, mca_offer_value={'amount': 5000}, hidden=['T1-001']))
    assert {s: r for s, r, _, _ in rost} == {SOLO: 'event'}
    assert [f['kind'] for f in q.flips['solo']] == ['finance.mca_offer', 'shop.listed[T1-001].hidden']
    q.end_day(1, [SOLO], fl(mca_offer=True, hidden=['T1-001']))
    assert q.roster(2, flags=fl(mca_offer=True, hidden=['T1-001'])) == []      # same value: no flip
    q.end_day(2, [], fl(mca_offer=True, hidden=['T1-001']))
    rost = q.roster(3, flags=fl(mca_offer=True, hidden=['T1-001'], store_open=False, suspended=['threepl'],
                                ads_suspended=True, overdue=['card'], account_closed=True))
    assert [s for s, _, _, _ in rost] == [SOLO]
    assert [f['kind'] for f in q.flips['solo']] == ['books.overdue', 'shop.suspended', 'shop.account_closed',
                                                    'shop.store_open', 'ads.account.suspended']


# ----------------------------------------------------------------------------------------------- next pass
def test_one_pass_a_day():
    """no messages: next_pass is empty after the first pass, whatever minutes are left; a day of one session."""
    q = quiet_queue(40)
    q.plan_day[SOLO] = 40
    passes, dc, first = run_day(q, 40, plan={'kind': 'tomorrow'})
    assert passes == [[SOLO]] and dc.get(SOLO).sessions == 1 and q.passes == [[SOLO]]
    assert dc.get(SOLO).day_left() == pytest.approx(P['day_minutes'] - P['session_overhead'])
    assert q.next_pass(40, [SOLO], [], {SOLO: 3325.0}) == [] and q.carried_at == {} and q.deferred == {}


def test_passes_capped_at_96():
    """the cap is day_minutes // session_overhead (96 with 3360 minutes); only a wake message could open a pass
    beyond the first, so the cap is reached only by the scheduler unit."""
    assert max_passes() == 96 == P['day_minutes'] // P['session_overhead']
    q = quiet_queue(60)
    q.roster(60)
    q.pass_no = max_passes()
    with pytest.raises(HarnessError):
        q.next_pass(60, [SOLO], [('solo', ['solo'])], {SOLO: 100.0})


# ----------------------------------------------------------------------------------------------- messages
# ----------------------------------------------------------------------------------------------- inbox
def test_event_route_covers_ch04_tables_and_rejected_alias():
    """route() gives every event to the one role with the agent05 wake flag; route_area() is the agent05 routing
    (area = agent05 role) that the wake flag and the counts come from."""
    r = inbox.EventRouter()
    for k, (area, wakes) in inbox.EVENT_ROUTE.items():
        assert area in AREAS and r.route({'kind': k}) == (ROLE, wakes) and r.route_area({'kind': k}) == (area, wakes)
    assert r.route({'kind': 'po_received', 'po_id': 1, 'good_units': 0}) == ('solo', True)
    assert r.route({'kind': 'po_received', 'po_id': 1, 'good_units': 5}) == ('solo', False)
    assert r.route_area({'kind': 'shipment_booked', 'po_ids': [7], 'auto': True}) == ('sourcing', False)
    assert r.route_area({'kind': 'shipment_booked', 'po_ids': [8], 'auto': False}) == ('ops', False)
    assert r.route({'kind': 'shipment_booked', 'po_ids': [8], 'auto': False}) == ('solo', False)
    for alias, area in AREA_REJECT_ALIAS.items():
        assert r.route({'kind': 'rejected', 'field': alias}) == (ROLE, True)
        assert r.route_area({'kind': 'rejected', 'field': alias}) == (area, True)
    assert r.route({'kind': 'rejected', 'what': 'wholesale_order'})[1] is True
    assert r.counts['unrouted'] == 0
    assert r.route({'kind': 'tool_answer'}) == (inbox.DEFAULT_ROLE, False) == ('solo', False)
    assert r.route({'kind': 'rejected', 'field': 'no_such_field'}) == (inbox.DEFAULT_ROLE, False)
    assert r.route_area({'kind': 'tool_answer'}) == (inbox.DEFAULT_AREA, False) == ('gm', False)
    assert r.counts['unrouted'] == 3 and r.counts['unrouted_kinds'] == {'tool_answer': 2,
                                                                         'rejected:no_such_field': 1}
    assert set(REJECT_ALIAS.values()) == {ROLE} and set(REJECT_ALIAS) == set(AREA_REJECT_ALIAS)
    assert set(FIELDS) <= set(OWNER)


def test_ingest_keeps_every_event_and_learns_state():
    r = inbox.EventRouter()
    day1 = [{'kind': 'shipment_booked', 'po_ids': [3], 'auto': True}, {'kind': 'escrow_claim', 'po_id': 4},
            {'kind': 'quote', 'quote_id': 1}, {'kind': 'mystery'}]
    routed, waking = r.ingest(1, day1)
    assert list(routed) == ['solo'] and [e['kind'] for e in routed['solo']] == [e['kind'] for e in day1]
    assert [e['kind'] for e in waking['solo']] == ['escrow_claim', 'quote']
    # the learned state (auto bookings, escrow claims) still decides the agent05 area and the wake flag
    day2 = [{'kind': 'customs_entry', 'po_ids': [3]}, {'kind': 'customs_entry', 'po_ids': [9]},
            {'kind': 'escrow_refund', 'po_id': 4}, {'kind': 'escrow_refund', 'po_id': 5}]
    assert [r.route_area(e)[0] for e in day2] == ['sourcing', 'ops', 'controller', 'sourcing']
    routed, waking = r.ingest(2, day2)
    assert routed == {'solo': day2} and all(not v for v in waking.values())


# ----------------------------------------------------------------------------------------------- memory
def test_notes_caps_and_archive():
    n = memory.RoleNotes('solo')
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
    assert isinstance(memory.set_handoff(memory.RoleNotes('solo', text='x' * 99995), 'y' * 6, 6), memory.Reject)
    assert memory.memory_search('po', 'notes', None, 'solo') == []


def test_company_memo_ids_cap_and_fold():
    memo = memory.CompanyMemo()
    a = memory.append_memo_op(memo, 'add', 'lead time long', None, 'supplier', 'solo', 10, 1)
    b = memory.append_memo_op(memo, 'add', 'x', None, None, 'solo', 10, 2)
    assert (a.entry_id, b.entry_id) == ('c-10-0-1', 'c-10-0-2')
    memory.append_memo_op(memo, 'edit', 'lead time 40d', 'c-10-0-1', None, 'solo', 11, 1)
    memory.append_memo_op(memo, 'delete', '', 'c-10-0-2', None, 'solo', 11, 1)
    assert memory.append_memo_op(memo, 'edit', 'y', 'c-1-1-1', None, 'solo', 11, 1).kind == 'bad_args'
    assert memory.append_memo_op(memo, 'add', 'z' * 100000, None, None, 'solo', 11, 1).kind == 'over_cap'
    view = memo.delta_view()
    assert [(e['entry_id'], e['deleted']) for e in view] == [('c-10-0-1', False), ('c-10-0-2', True)]
    assert view[0]['created_by'] == 'solo' and view[0]['by'] == 'solo' and view[0]['text'] == 'lead time 40d'
    assert not memo.fold(90) and memo.fold(91) and memo.version == 1 and memo.delta == []
    assert [e.entry_id for e in memo.frozen] == ['c-10-0-1'] and not memo.fold(182)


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
    assert list(docs) == ['solo'] and all(not observe.latent_keys(d) for d in docs.values())
    d = docs['solo']
    assert set(d['ads']) == {'head/T1', 'account'} and 'tools' not in d
    assert d['shop']['listed']['T1-000']['p'] == 10.0 and d['shop']['listed']['T1-000']['lots'] == [[0, 5.0, 'A']]
    po_fields = ('po_id', 'tid', 'supplier_id', 'qty', 'stage', 'ready_day', 'eta', 'eta_window', 'mode',
                 'shipment_id', 'inspect')                               # agent05 ops' fields come first
    assert tuple(d['supply']['pos'][0])[:len(po_fields)] == po_fields
    assert d['supply']['pos'][0] == {k: obs.supply['pos'][0].get(k) for k in d['supply']['pos'][0]}
    routed, _ = inbox.ingest(12, obs.events)
    tape = observe.EventTape()
    tape.record(12, routed)
    dt = observe.DailyTape()
    dt.record(12, docs)
    q = WakeQueue()
    q.last_wake_day[SOLO] = 8
    ctx = dict(obs_docs=docs, event_tape=tape, daily_tape=dt, queue=q,
               wake_reasons={'solo': ['event']}, notes={'solo': memory.RoleNotes('solo', 'n1')})
    a = observe.render(SOLO, 12, 1, ctx)['content'][0]['text']
    assert a == observe.render(SOLO, 12, 1, ctx)['content'][0]['text']
    assert a.splitlines()[0] == '交接条：（空）' and '# 唯一经营岗（solo，槽位 0）· 第 12 天 · 第 1 轮' in a
    assert "共 40 行，列出第 1–30 行；其余用 read_detail('shop.listed', page=2)。" in a
    assert '| 12 | quote | quote_id=9 |' in a and '叫醒原因：event。' in a
    assert '## 收件箱' not in a and 'read_message' not in a
    order = [a.index(h) for h in ('## 事件', '## 日序列', '## shop.listed', '## 你挂着的闹钟',
                                  '## 本季公司记忆增量', '## 你的笔记')]
    assert order == sorted(order)
    block = a[a.index('## shop.listed'):a.index('## shop.inventory')]
    rows = [ln for ln in block.splitlines() if ln.startswith('| `T1-')]
    assert rows[0].startswith('| `T1-000`') and rows[-1].startswith('| `T1-029`') and len(rows) == 30
    assert observe.after_render(SOLO, 12, ctx) == [] and tape.pending_for('solo') == []
    b = observe.render(SOLO, 12, 2, ctx)['content'][0]['text']
    assert '## 事件\n无' in b and '## 收件箱' not in b
    txt, priced = observe.read_detail(SOLO, 'shop.listed', 2, ctx)
    assert not priced and '| `T1-039` |' in txt
    assert observe.read_detail(SOLO, 'events', 1, ctx)[1] is False
    ctx['obs'] = obs
    assert observe.read_detail(SOLO, 'books.pl', 1, ctx)[1] is False             # in the union (agent05 controller)
    assert observe.read_detail(SOLO, 'public.constants', 1, ctx)[1] is True      # outside every role's view
    assert observe.read_detail(SOLO, 'shop.listed[*].on_hand', 1, ctx)[1] is False
    with pytest.raises(ValueError):
        observe.read_detail(SOLO, 'tools', 1, ctx)
    with pytest.raises(ValueError):
        observe.read_detail(SOLO, 'shop.listed', 3, ctx)
    mr = messages.MailRoom()
    mr.send('solo', ['solo'], 'x', 11, 1)
    mr.deliver('solo', 11, 1)
    with pytest.raises(HarnessError):                      # a message in the inbox would be a harness bug
        observe.render(SOLO, 12, 1, dict(ctx, mailroom=mr))


def test_event_rows_within_merged_rows_are_listed_and_rendered_in_one_briefing(tmp_path):
    """40 events on day 1 (more than table_rows 30, at most merged_rows 210): the day-1 briefing lists all 40 with
    no footer, all 40 are marked rendered, there is no page 2, and day 2 lists none of them again."""
    evs = [{'kind': 'inquiry_sent', 'supplier_id': i, 'qty': 100, 'quote_kind': 'spot', 'day': 1} for i in range(39)]
    evs.append({'kind': 'quote', 'quote_id': 5, 'supplier_id': 1, 'tid': 'T1-001', 'day': 1})
    seen = {}

    def script(ctx):
        if ctx.t == 1 and ctx.step == 0:
            return [('read_detail', {'block': 'events', 'page': 2})]
        if ctx.t == 1 and ctx.step == 1:
            seen['page2'] = list(ctx.results)
            return [end({'kind': 'tomorrow'})]
        return [end({'kind': 'tomorrow'})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'ev', events=lambda t: [dict(e) for e in evs] if t == 1 else []).run(3)
    b1 = run.briefings[(1, 1, 'solo')]
    block = b1[b1.index('## 事件'):b1.index('## 日序列')]
    assert '## 事件（第 1 天，40 条）' in block and '共 40 行' not in block and "read_detail('events'" not in block
    assert len([ln for ln in block.splitlines() if ln.startswith('| 1 |')]) == 40
    assert 'events 共 40 行，没有第 2 页' in seen['page2'][0]
    assert '## 事件\n无' in run.briefings[(2, 1, 'solo')]
    assert run.agent.ctx.event_tape.pending_for('solo') == []


def test_event_rows_past_the_first_page_stay_readable_and_are_listed_later(tmp_path):
    """SC-1: 250 events on day 1.  The day-1 briefing lists merged_rows = 210 and gives read_detail('events', page=2)
    (0 minutes, rows 211-250); the 40 rows never listed stay pending, so the next briefing (day 2; agent05: a pass-2
    session that gm woke) lists them, and day 3 lists none of the 250 again."""
    evs = [{'kind': 'inquiry_sent', 'supplier_id': i, 'qty': 100, 'quote_kind': 'spot', 'day': 1} for i in range(249)]
    evs.append({'kind': 'quote', 'quote_id': 5, 'supplier_id': 1, 'tid': 'T1-001', 'day': 1})
    seen = {}

    def script(ctx):
        if ctx.t == 1:
            if ctx.step == 0:
                return [('read_detail', {'block': 'events', 'page': 2})]
            if ctx.step == 1:
                seen['page2'] = list(ctx.results)
                return [end({'kind': 'tomorrow'})]
            return []
        return [end({'kind': 'tomorrow'})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'ev', events=lambda t: [dict(e) for e in evs] if t == 1 else []).run(4)
    b1 = run.briefings[(1, 1, 'solo')]
    assert '## 事件（第 1 天，250 条）' in b1 and "共 250 行，列出第 1–210 行；其余用 read_detail('events', page=2)。" in b1
    shown1 = [ln for ln in b1[b1.index('## 事件'):b1.index('## 日序列')].splitlines() if ln.startswith('| 1 |')]
    assert len(shown1) == 210
    page2 = seen['page2'][0]
    assert page2.splitlines()[0].startswith('[分钟] 本次 0 ') and '共 250 行，列出第 211–250 行。' in page2
    shown2 = [ln for ln in page2.splitlines() if ln.startswith('| 1 |')]
    assert len(shown2) == 40 and not set(shown1) & set(shown2)
    b2 = run.briefings[(2, 1, 'solo')]
    listed = [ln for ln in b2[b2.index('## 事件'):b2.index('## 日序列')].splitlines() if ln.startswith('| 1 |')]
    assert '## 事件（第 1 天，40 条）' in b2 and sorted(listed) == sorted(shown2)
    b3 = run.briefings[(3, 1, 'solo')]
    assert '## 事件\n无' in b3
    assert run.agent.ctx.event_tape.pending_for('solo') == []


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
    middle of day 2 (after the day-2 session made its writes) leaves none of day 2 on disk."""
    import json
    from agent05solo.model import ApiDown

    def script(ctx):
        if ctx.t == 2 and ctx.step == 1:
            raise ApiDown('down')
        if ctx.step == 0:
            return [('write_notes', {'op': 'append', 'text': 'n%d' % ctx.t}),
                    ('write_notes', {'op': 'delete', 'text': 'n%d' % (ctx.t - 1)}) if ctx.t else
                    ('write_notes', {'op': 'append', 'text': 'first'}),
                    ('write_company_memo', {'op': 'add', 'text': 'm%d' % ctx.t})] + \
                ([] if ctx.t == 2 else [end({'kind': 'tomorrow'}, note='h%d' % ctx.t)])
        return []
    run = FakeRun(script, trace_dir=tmp_path / 'm')
    with pytest.raises(ApiDown):
        run.run(3)
    mem = tmp_path / 'm' / 'memory'
    assert [x['t'] for x in run.days()] == [0, 1]
    assert not (mem / 'messages.jsonl').exists() or (mem / 'messages.jsonl').read_text(encoding='utf-8') == ''
    n = json.loads((mem / 'notes_solo.json').read_text(encoding='utf-8'))
    assert (n['handoff'], n['handoff_day'], n['text']) == ('h1', 1, 'first\n\nn1')
    arch = [json.loads(ln) for ln in (mem / 'archive_solo.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [(a['day'], a['what'], a['text']) for a in arch] == [(1, 'paragraph', 'n0'), (1, 'handoff', 'h0')]
    memo = json.loads((mem / 'memo_company.json').read_text(encoding='utf-8'))
    assert 'm2' not in json.dumps(memo, ensure_ascii=False) and 'm1' in json.dumps(memo, ensure_ascii=False)


def test_event_tape_keeps_unlisted_rows_pending():
    tape = observe.EventTape()
    tape.record(3, {'solo': [{'kind': 'po_ready', 'po_id': i} for i in range(5)]})
    tape.mark_rendered('solo', 2)
    assert len(tape.batch['solo']) == 5 and [x['event']['po_id'] for x in tape.pending_for('solo')] == [2, 3, 4]
    tape.record(4, {'solo': [{'kind': 'po_ready', 'po_id': 9}]})
    assert [x['event']['po_id'] for x in tape.pending_for('solo')] == [9, 2, 3, 4]      # newest first
    tape.mark_rendered('solo')
    assert tape.pending_for('solo') == [] and len(tape.batch['solo']) == 4


# ----------------------------------------------------------------------------------------------- page sizes
def _paging_ctx(n_series=0, n_events=0, n_alarms=0, n_hits=0, t=12, params=P):
    """observe ctx of day t on the _fake_obs doc (shop.listed 40 rows, supply.pos 35 rows): n_series rows in the
    series block (one day), n_events pending events, n_alarms alarms in force and n_hits hit keys of alarm a000."""
    docs = {'solo': observe.obs_doc(_fake_obs(t), 'solo')}
    dt = observe.DailyTape()
    dt.days[t] = {'x%03d' % i: float(i) for i in range(n_series)}
    dt.names[t] = {'solo': ['x%03d' % i for i in range(n_series)]}
    tape = observe.EventTape()
    tape.record(t, {'solo': [{'kind': 'quote', 'quote_id': i, 'day': t} for i in range(n_events)]})
    q = WakeQueue()
    q.last_wake_day[SOLO] = t
    alarms = {'solo': {'a%03d' % i: {'if': {'op': 'gt', 'left': {'ref': 'books.cash'}, 'right': i}}
                       for i in range(n_alarms)}}
    view = {'solo': {'a000': {'holds': True, 'keys': ['k%03d' % i for i in range(n_hits)]}}} if n_hits else {}
    return dict(obs_docs=docs, event_tape=tape, daily_tape=dt, queue=q, alarms=alarms, alarm_view=view, t=t,
                params=params)


def _section(text, head):
    """the briefing text from the heading `head` to the next heading."""
    i = text.index(head)
    ends = [j for j in (text.find('\n## ', i + 1), text.find('\n### ', i + 1)) if j >= 0]
    return text[i:min(ends)] if ends else text[i:]


def _rows(text, start):
    return [ln for ln in text.splitlines() if ln.startswith(start)]


def test_block_rows_merged_blocks_and_the_rest():
    """events, series and the alarm list merge agent05's seven roles' blocks of that name: merged_rows (7 x
    table_rows = 210) a page; every other block, the alarms.<id> hit tables included, keeps table_rows (30)."""
    assert P['merged_rows'] == len(AREAS) * P['table_rows'] == 210
    assert observe.MERGED_BLOCKS == ('events', 'series', 'alarms')
    for b in ('events', 'series', 'alarms'):
        assert observe.block_rows(b, P) == 210
    for b in ('alarms.a000', 'shop.listed', 'supply.pos', 'books.pl', 'r-1-0-1', 'notes', 'events[*]', 'series.x'):
        assert observe.block_rows(b, P) == 30


def test_series_page_holds_merged_rows():
    """more than table_rows but at most merged_rows series rows: all on the briefing's page 1, no footer and no page 2;
    more than merged_rows: 210 rows and the footer, and read_detail('series', page=2) starts at row 211."""
    for n in (31, 141, 210):
        ctx = _paging_ctx(n_series=n)
        block = _section(observe.render_text(SOLO, 12, 1, ctx), '## 日序列')
        assert _rows(block, '| x') == ['| x%03d | %s |' % (i, observe.fmt_value(float(i))) for i in range(n)]
        assert '共 %d 行' % n not in block and "read_detail('series'" not in block
        assert _rows(observe.read_detail(SOLO, 'series', 1, ctx)[0], '| x') == _rows(block, '| x')
        with pytest.raises(ValueError, match='没有第 2 页'):
            observe.read_detail(SOLO, 'series', 2, ctx)
    ctx = _paging_ctx(n_series=250)
    block = _section(observe.render_text(SOLO, 12, 1, ctx), '## 日序列')
    assert [r.split(' | ')[0] for r in _rows(block, '| x')] == ['| x%03d' % i for i in range(210)]
    assert "共 250 行，列出第 1–210 行；其余用 read_detail('series', page=2)。" in block
    txt, priced = observe.read_detail(SOLO, 'series', 2, ctx)
    assert not priced and [r.split(' | ')[0] for r in _rows(txt, '| x')] == ['| x%03d' % i for i in range(210, 250)]
    assert txt.splitlines()[0] == '## series（第 2 页）' and txt.endswith('共 250 行，列出第 211–250 行。')
    with pytest.raises(ValueError):
        observe.read_detail(SOLO, 'series', 3, ctx)


def test_events_page_holds_merged_rows_and_marks_them_rendered():
    """40 pending entries: all listed, all marked rendered after one briefing.  250: the briefing lists 210 and
    after_render marks those 210; read_detail('events', page=2) gives the other 40, which the next briefing lists."""
    ctx = _paging_ctx(n_events=40)
    block = _section(observe.render_text(SOLO, 12, 1, ctx), '## 事件')
    assert block.startswith('## 事件（第 12 天，40 条）') and '共 40 行' not in block
    assert _rows(block, '| 12 |') == ['| 12 | quote | quote_id=%d |' % i for i in range(40)]
    observe.after_render(SOLO, 12, ctx)
    assert ctx['event_tape'].pending_for('solo') == [] and len(ctx['event_tape'].batch['solo']) == 40
    assert '## 事件\n无' in observe.render_text(SOLO, 12, 2, ctx)

    ctx = _paging_ctx(n_events=250)
    block = _section(observe.render_text(SOLO, 12, 1, ctx), '## 事件')
    assert block.startswith('## 事件（第 12 天，250 条）')
    assert _rows(block, '| 12 |') == ['| 12 | quote | quote_id=%d |' % i for i in range(210)]
    assert "共 250 行，列出第 1–210 行；其余用 read_detail('events', page=2)。" in block
    observe.after_render(SOLO, 12, ctx)
    tape = ctx['event_tape']
    assert [x['event']['quote_id'] for x in tape.pending_for('solo')] == list(range(210, 250))
    assert len(tape.batch['solo']) == 250
    txt, priced = observe.read_detail(SOLO, 'events', 2, ctx)
    assert not priced and _rows(txt, '| 12 |') == ['| 12 | quote | quote_id=%d |' % i for i in range(210, 250)]
    assert _rows(observe.read_detail(SOLO, 'events', 1, ctx)[0], '| 12 |') == _rows(block, '| 12 |')
    block2 = _section(observe.render_text(SOLO, 12, 2, ctx), '## 事件')
    assert block2.startswith('## 事件（第 12 天，40 条）') and '共 40 行' not in block2
    assert _rows(block2, '| 12 |') == ['| 12 | quote | quote_id=%d |' % i for i in range(210, 250)]
    observe.after_render(SOLO, 12, ctx)
    assert tape.pending_for('solo') == []


def test_alarm_list_holds_merged_rows_and_every_other_block_keeps_table_rows():
    """the alarm list (block 'alarms') pages at merged_rows; a hit table alarms.<id> and the role's observation
    blocks (shop.listed 40 rows, supply.pos 35) keep table_rows 30, in the briefing and in read_detail."""
    ctx = _paging_ctx(n_alarms=100, n_hits=40)
    text = observe.render_text(SOLO, 12, 1, ctx)
    block = _section(text, '## 你挂着的闹钟')
    assert block.startswith('## 你挂着的闹钟（100 个）') and '共 100 行' not in block
    assert [r.split(' | ')[0] for r in _rows(block, '| `a')] == ['| `a%03d`' % i for i in range(100)]
    hits = _section(text, '### alarms.a000 今天命中')
    assert _rows(hits, '| `k') == ['| `k%03d` |' % i for i in range(30)]
    assert "共 40 行，列出第 1–30 行；其余用 read_detail('alarms.a000', page=2)。" in hits
    assert _rows(observe.read_detail(SOLO, 'alarms.a000', 2, ctx)[0], '| `k') == ['| `k%03d` |' % i
                                                                                 for i in range(30, 40)]
    assert "共 40 行，列出第 1–30 行；其余用 read_detail('shop.listed', page=2)。" in text
    assert "共 35 行，列出第 1–30 行；其余用 read_detail('supply.pos', page=2)。" in text
    assert len(_rows(observe.read_detail(SOLO, 'shop.listed', 2, ctx)[0], '| `T1-')) == 10
    with pytest.raises(ValueError):
        observe.read_detail(SOLO, 'alarms', 2, ctx)

    ctx = _paging_ctx(n_alarms=230)
    block = _section(observe.render_text(SOLO, 12, 1, ctx), '## 你挂着的闹钟')
    assert [r.split(' | ')[0] for r in _rows(block, '| `a')] == ['| `a%03d`' % i for i in range(210)]
    assert "共 230 行，列出第 1–210 行；其余用 read_detail('alarms', page=2)。" in block
    txt, priced = observe.read_detail(SOLO, 'alarms', 2, ctx)
    assert not priced and [r.split(' | ')[0] for r in _rows(txt, '| `a')] == ['| `a%03d`' % i for i in range(210, 230)]


def test_page_sizes_follow_the_params():
    """the page sizes are the params' table_rows and merged_rows (here 5 and 7 x 5 = 35), not literals."""
    from agent05solo.roles import load_params
    p = load_params({'table_rows': 5, 'merged_rows': 35})
    ctx = _paging_ctx(n_series=40, n_events=36, n_alarms=36, n_hits=6, params=p)
    text = observe.render_text(SOLO, 12, 1, ctx)
    assert "共 40 行，列出第 1–35 行；其余用 read_detail('series', page=2)。" in text
    assert "共 36 行，列出第 1–35 行；其余用 read_detail('events', page=2)。" in text
    assert "共 36 行，列出第 1–35 行；其余用 read_detail('alarms', page=2)。" in text
    assert "共 6 行，列出第 1–5 行；其余用 read_detail('alarms.a000', page=2)。" in text
    assert "共 40 行，列出第 1–5 行；其余用 read_detail('shop.listed', page=2)。" in text
    observe.after_render(SOLO, 12, ctx)
    assert [x['event']['quote_id'] for x in ctx['event_tape'].pending_for('solo')] == [35]
    assert '共 40 行，列出第 36–40 行。' in observe.read_detail(SOLO, 'series', 2, ctx)[0]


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
                seen['text'] = observe.render(SOLO, t, 1, dict(obs_docs=seen['docs']))['content'][0]['text']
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
    r = q.check_end_shift(SOLO, 10, {'kind': 'date', 'day': 10}, bad_alarms)
    assert not r['ok'] and r['tech_cap'] is None and len(r['errors']) == 2
    assert 'date' in r['errors'][0] and 'alarms[1]' in r['errors'][1] and 'alarms[2]' in r['errors'][1] \
        and 'alarms[3]' in r['errors'][1]
    assert [(x['alarm_id'], x['event'], x['detail'].split(':')[0]) for x in r['invalid']] == [
        ('x1', 'invalid', 'path'), ('x2', 'invalid', 'op'), ('nope', 'invalid', 'schema')]
    assert q.state() == before and q.alarms[SOLO] == {}
    ok = q.check_end_shift(SOLO, 10, {'kind': 'tomorrow'}, [GOOD_ALARM])
    assert ok['ok'] and ok['requested_day'] == 11 and ok['recs'] == [('set', 'cash')] and ok['invalid'] == []
    assert q.alarms[SOLO] == {}                                      # pure: commit() stores the result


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
        if ctx.t == 0:
            seen.append(list(ctx.results))
            return [calls[ctx.step]] if ctx.step < len(calls) else []
        return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(1)
    ops = [w for w in run.wakes() if w['role_i'] == SOLO]
    assert len(ops) == 1 and ops[0]['ended_by'] == 'end_shift' and len(ops[0]['calls']) == 4
    assert len(seen) == 4 and seen[0] == [] and all('拒绝（本地，没有送进世界）' in r[0] for r in seen[1:])
    assert 'date' in seen[1][0] and 'alarms[0]（id=lat）' in seen[2][0] and '不在可引用范围里' in seen[2][0]
    assert 'keep' in seen[3][0]
    assert ops[0]['ledger']['minutes'].get('local_reject') == 6.0
    q, ctx = run.agent.ctx.queue, run.agent.ctx
    assert list(q.alarms[SOLO]) == ['ok'] and q.plan_day[SOLO] == 2 and ctx.notes['solo'].handoff == 'fourth'
    assert ops[0]['requested_day'] == 2 and ops[0]['resolved_day'] == 2
    st = run.agent.episode_stats()
    assert st['local_reject'] == 3 and st['alarms_set'] == 1 and st['no_end_shift'] == 0


def test_no_end_shift_keeps_a_plan_day_after_t_through_the_agent(tmp_path):
    """day 0 end_shift in_days(3); day 1 (woken by a quote event) ends without end_shift -> plan day 3 kept; day 3
    (planned) ends without end_shift -> no plan day; next wake is the floor on day 10.  (agent05: merch's pass-2
    session woken by gm's message.)"""
    ev = {'kind': 'quote', 'quote_id': 7, 'supplier_id': 1, 'tid': 'T1-001', 'day': 1}

    def script(ctx):
        if ctx.step > 0:
            return []
        if ctx.t == 0:
            return [end({'kind': 'in_days', 'n': 3})]
        return []                                                        # no tool call: no_tool
    run = FakeRun(script, trace_dir=tmp_path / 'w', events=lambda t: [dict(ev)] if t == 1 else []).run(12)
    got = [(w['t'], w['pass_no'], w['ended_by'], w['wake_reasons'], w['resolved_day']) for w in run.wakes()]
    assert got == [(0, 1, 'end_shift', ['day0'], 3), (1, 1, 'no_tool', ['event'], 3),
                   (3, 1, 'no_tool', ['planned'], None), (10, 1, 'no_tool', ['floor'], None)]
    st = run.agent.episode_stats()
    assert st['no_end_shift'] == st['no_tool_end'] == 3


def test_in_days_40_every_session_for_365_days_no_gap_above_7():
    """ch10.7: a script that always says in_days(40), 365 days through the agent loop: the role wakes on day 0 and
    then every 7 days by the floor; the plan day is pushed back by every floor session, never reached."""
    run = FakeRun(lambda ctx: [end({'kind': 'in_days', 'n': 40})] if ctx.step == 0 else []).run(365)
    st = run.agent.episode_stats()
    assert st['gap_hist'] == {'7': 52} and max(int(k) for k in st['gap_hist']) <= 7
    assert st['sessions'] == 1 + 52 and st['forced_wakes'] == 52
    assert st['sessions_by_reason']['floor'] == 52 and st['sessions_by_reason']['planned'] == 0
    assert st['requested_gap_hist'] == {'29-56': st['sessions']}
    assert run.agent.ctx.queue.last_wake_day == [364] * N_ROLES


def test_flags_wake_on_the_flip_day_only_through_the_agent(tmp_path):
    """store_open true -> false on day 3, mca_offer None -> value on day 5, a listed item turning hidden on day 6:
    each wakes the role on its flip day only; account_closed true from day 0 never flips."""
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
    assert days[3] == days[5] == days[6] == [[SOLO]]
    reasons = {(w['t'], w['role_i']): w['wake_reasons'] for w in run.wakes()}
    assert reasons[(3, SOLO)] == reasons[(5, SOLO)] == reasons[(6, SOLO)] == ['event']
    kinds = {w['t']: [e['event']['kind'] for e in w['inputs']['events'] if e.get('flip')] for w in run.wakes()}
    assert kinds[3] == ['shop.store_open'] and kinds[5] == ['finance.mca_offer']
    assert kinds[6] == ['shop.listed[T1-002].hidden']


# ----------------------------------------------------------------------------------------------- messages, agent level
def test_mailroom_stays_empty_through_the_agent(tmp_path):
    """no message tools: the MailRoom of the agent is never written; its memory hash is the empty state's; no inbox
    block in any briefing."""
    from agent05solo.agent import _enc
    run = FakeRun(lambda ctx: [end({'kind': 'tomorrow'})] if ctx.step == 0 else [], trace_dir=tmp_path / 'w').run(4)
    mr = run.agent.ctx.mailroom
    assert not mr.messages and mr.unread_count() == 0 and mr.unread('solo') == []
    assert run.agent.memory_sha()['messages'] == trace.sha256_json(trace.canon(_enc(messages.MailRoom().state_doc())))
    st = run.agent.episode_stats()
    assert st['messages_sent'] == 0 and st['at_wake_sent'] == 0 and st['unread_at_end'] == 0
    assert all('## 收件箱' not in b for b in run.briefings.values()) and len(run.briefings) == 4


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
    """waking by source, not by good or bad news: replies (good and bad) and failures wake, receipts and progress do
    not; the field-dependent kinds follow the five ch04 rules.  route_area keeps the agent05 area (field owner);
    route gives every event to the one role with the same wake flag."""
    r = inbox.EventRouter()
    for table, wakes in ((CH04_WAKE_REPLY, True), (CH04_WAKE_FAIL, True), (CH04_RECEIPT, False),
                         (CH04_PROGRESS, False)):
        for kind, area in table.items():
            assert r.route_area({'kind': kind}) == (area, wakes), kind
            assert r.route({'kind': kind}) == (ROLE, wakes), kind
    doc_kinds = set(CH04_WAKE_REPLY) | set(CH04_WAKE_FAIL) | set(CH04_RECEIPT) | set(CH04_PROGRESS) | {
        'rejected', 'po_received', 'shipment_booked', 'escrow_refund', 'customs_entry'}
    assert set(inbox.ALL_KINDS) == doc_kinds
    assert r.route_area({'kind': 'po_received', 'good_units': 0}) == ('sourcing', True)
    assert r.route_area({'kind': 'po_received', 'good_units': 3}) == ('sourcing', False)
    assert r.route_area({'kind': 'rejected', 'what': 'auto_booking'}) == ('sourcing', True)
    assert r.route_area({'kind': 'rejected', 'what': 'booking'}) == ('ops', True)
    assert r.route_area({'kind': 'rejected', 'field': 'cancel_orders'}) == ('cs', True)
    assert r.route_area({'kind': 'line_backordered', 'what': 'wholesale_order'}) == ('sourcing', True)
    assert r.route({'kind': 'inspection_passed', 'po_id': 1})[1] == r.route({'kind': 'inspection_failed'})[1] is True
    assert 'gm' not in {a for a, _ in map(r.route_area, ({'kind': k} for k in sorted(doc_kinds - {'rejected'})))}
    n0 = r.counts['unrouted']
    for k in CH04_NEVER:
        assert r.route({'kind': k}) == (inbox.DEFAULT_ROLE, False)
    assert r.counts['unrouted'] == n0 + len(CH04_NEVER)
