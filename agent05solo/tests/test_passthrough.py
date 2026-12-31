"""Tool writes pass through to the Action unchanged (ch10.7, ch12.2 criterion 4).

EchoClient on world 39, horizon 60.  On day 1 the one role calls every action tool (all 33, in one reply, the areas
in agent05's slot order), list fields get duplicate entries, dict fields get the same key twice, scalars are written
twice, and some list entries are withdrawn.  Checks: each day's Action handed to the world equals the replay of that day's decisions.jsonl rows in
seq order; list duplicates and order kept; dict / scalar = last write, with the neutral overwrite note; withdrawn
entries gone, the rest in order, with 'withdraw' rows; every research call not refused reached the world, ToolRec
and clock.log one to one, all ok (agent05solo: the ToolRec keeps the harness slot 0, clock.log the world slot of the
pool the call was booked on; the DayRec ledger's research_by_slot equals clock_used slot by slot)."""
import dataclasses

from sim05.interface import Action

from agent05solo import audit, trace
from agent05solo.actions import TOOL_BY_NAME
from agent05solo.agent import audit_replay
from agent05solo.model import EchoClient, script_default
from agent05solo.roles import ACTION_TOOLS, AREAS, RESEARCH_CHARGED, ROLE_SLOTS
from agent05solo.tests.conftest import needs_world, run_echo

pytestmark = needs_world

X = 987654                     # ids the world does not know: it rejects those entries (and says so in events)
LINES = [{'tid': 'T1-001', 'units': 1}]
BURST = {
    'ops': [('book_shipment', {'po_ids': [X], 'mode': 'air'}), ('book_shipment', {'po_ids': [X], 'mode': 'air'}),
            ('book_shipment', {'po_ids': [X + 1], 'mode': 'lcl'}),
            ('choose_threepl', {'provider': 0}), ('choose_threepl', {'provider': 1, 'start_day': 30}),
            ('set_bond', {'kind': 'single'}), ('set_bond', {'kind': 'single'})],
    'merch': [('set_price', {'tid': 'T1-001', 'price': 19.99, 'ship_fee': None}),
              ('set_price', {'tid': 'T1-001', 'price': 21.0, 'ship_fee': 4.0}),
              ('list_item', {'tid': 'T1-001'}), ('list_item', {'tid': 'T1-001'}),
              ('delist_item', {'tid': 'T1-002'}), ('delist_item', {'tid': 'T1-002'}),
              ('set_display_order', {'sub': 'T1', 'tids': ['T1-001']}),
              ('set_display_order', {'sub': 'T1', 'tids': ['T1-002', 'T1-001']}),
              ('set_promise', {'days': 5, 'fast': False}), ('set_promise', {'days': 6, 'fast': None})],
    'controller': [('apply_credit', {'product': 'online', 'amount': 1000.0}),
                   ('apply_credit', {'product': 'online', 'amount': 1500.0}),
                   ('accept_mca', {}), ('prepay', {'product': 'card', 'amount': 1.0}),
                   ('prepay', {'product': 'card', 'amount': 2.0}),
                   ('set_balance_payments', {'mode': 'auto'}), ('set_balance_payments', {'mode': 'auto'}),
                   ('pay_balance', {'po_id': X}), ('pay_balance', {'po_id': X}),
                   ('claim_escrow', {'po_id': X}), ('claim_escrow', {'po_id': X}),
                   ('set_shopify_plan', {'plan': 'zz'}), ('set_shopify_plan', {'plan': 'zz2'}),
                   ('set_subscription', {'name': 'zz', 'on': True}), ('set_subscription', {'name': 'zz', 'on': False})],
    'cs': [('set_return_rule', {'rule': 'approve_all'}), ('set_return_rule', {'rule': 'approve_all'}),
           ('decide_return', {'return_id': X, 'approve': True}), ('decide_return', {'return_id': X, 'approve': False}),
           ('set_ticket_rule', {'rule': 'answer'}), ('cancel_order', {'order_id': X}), ('cancel_order', {'order_id': X}),
           ('set_leniency', {'x': 0.5}), ('set_leniency', {'x': 0.25})],
    'sourcing': [('send_inquiry', {'supplier_id': X, 'qty': 100}), ('send_inquiry', {'supplier_id': X, 'qty': 100}),
                 ('post_rfq', {'tid': 'T1-001', 'qty': 100}), ('post_rfq', {'tid': 'T1-001', 'qty': 100}),
                 ('order_sample', {'supplier_id': X, 'tid': 'T1-001'}),
                 ('counter_quote', {'quote_id': X, 'price': 1.0}), ('counter_quote', {'quote_id': X, 'price': 1.0}),
                 ('place_po', {'quote_id': X, 'qty': 100}), ('place_po', {'quote_id': X, 'qty': 100}),
                 ('amend_po', {'po_id': X, 'qty': 10}),
                 ('request_test', {'tid': 'T1-001'}), ('request_test', {'tid': 'T1-002'}),
                 ('request_test', {'tid': 'T1-001'}),
                 ('place_wholesale_order', {'c': 'toys', 'source': 'zz', 'lines': LINES}),
                 ('return_wholesale', {'order_id': X, 'lines': LINES})],
    'growth': [('set_bid', {'term_kind': 'head', 'term_name': 'T1', 'bid': 0.0}),
               ('set_bid', {'term_kind': 'head', 'term_name': 'T1', 'bid': 0.0}),
               ('set_budget', {'term_kind': 'head', 'term_name': 'T1', 'budget': 0.0}),
               ('enable_ad_account', {})],
}
SOLO_BURST = [c for a in AREAS for c in BURST.get(a, ())]            # every area's calls, agent05 slot order
WITHDRAW = [('bookings', 2), ('test_requests', 1)]
BURST_DAY = 1
SEEN = {'overwrite': 0, 'refused_research': 0}


def script(ctx):
    for r in ctx.results:
        SEEN['overwrite'] += '覆盖了当天早先的值' in r
        SEEN['refused_research'] += '拒绝（本地' in r and '调研钟剩' in r
    if ctx.t == 0:
        return [ctx.research()] if ctx.step == 0 else [ctx.end({'kind': 'tomorrow'})] if ctx.step <= 2 else []
    if ctx.t != BURST_DAY:
        return script_default(ctx)
    calls = {0: [ctx.research()], 1: list(SOLO_BURST),
             2: [('withdraw_draft', {'field': f, 'index': i}) for f, i in WITHDRAW],
             3: [ctx.end({'kind': 'in_days', 'n': 2})]}
    if ctx.step == 2 and not calls[2]:
        return calls[3]
    return calls.get(ctx.step, [])


def test_burst_covers_all_33_tools():
    tools = {n for n, _ in SOLO_BURST}
    assert set(BURST) <= set(AREAS) and ROLE_SLOTS == ('solo',)
    assert tools == set(ACTION_TOOLS['solo']) and len(tools) == 33


def test_passthrough_h60(tmp_path):
    SEEN.update(overwrite=0, refused_research=0)
    d = tmp_path / 'pass'
    res, agent, rec = run_echo(model=EchoClient(script, echo=None), trace_dir=d)
    assert res.days_run == 60 and len(rec.actions) == 59
    rows = audit.read_rows(d / 'decisions.jsonl')
    days = trace.read_days(d)
    assert [x['t'] for x in days] == [t for t, _ in rec.actions]
    # each day's Action == replay of decisions.jsonl == the DayRec copy
    for (t, act), day in zip(rec.actions, days):
        assert audit.check_day(rows, t, act, Action()) == [], t
        assert trace.encode_action(act) == day['action']
    act1 = dict(rec.actions)[BURST_DAY]
    # every action tool wrote at least once (fragment of the WakeRecs)
    wakes = trace.read_wakes(d)
    written = {f['tool'] for w in wakes for f in w['fragment'] if f['op'] != 'withdraw'}
    assert written == {n for r in ROLE_SLOTS for n in ACTION_TOOLS[r]}
    # lists: duplicates and order kept; withdrawn entries gone, the rest in order
    assert len(act1.inquiries) == 2 and act1.inquiries[0] == act1.inquiries[1]
    assert [b.po_ids for b in act1.bookings] == [[X], [X + 1]]
    assert act1.test_requests == ['T1-002', 'T1-001']
    assert len(act1.purchase_orders) == 2 and act1.purchase_orders[0] == act1.purchase_orders[1]
    assert act1.credit_applications == ['online', 'online'] and len(act1.cancel_orders) == 2
    # dict / scalar: the last write
    assert act1.prices['T1-001'] == 21.0 and act1.shipfees['T1-001'] == 4.0
    assert act1.display_order['T1'] == ['T1-002', 'T1-001'] and act1.promise_days == 6
    assert act1.prepay['card'] == 2.0 and act1.credit_amounts['online'] == 1500.0
    assert act1.subscriptions == {'zz': False} and act1.shopify_plan == 'zz2' and act1.leniency == 0.25
    assert act1.threepl.provider == 1 and act1.threepl.start_day == 30
    assert SEEN['overwrite'] > 0
    wd = [r for r in rows if r['day'] == BURST_DAY and r['op'] == 'withdraw']
    assert sorted((r['field'], r['payload']) for r in wd) == [('bookings', 2), ('test_requests', 1)]
    # decisions.jsonl `msg` = id of the model response that made the write, found in that session's CallRecs
    resp = {(w['t'], w['pass_no'], w['role_i'], c['response']['id']) for w in wakes for c in w['calls']
            if c['response']}
    assert rows and all(r['msg'].startswith('msg_') for r in rows)
    assert all((r['day'], r['pass'], r['slot'], r['msg']) in resp for r in rows)
    # the post-run check eval runs (ch06 6.5): every day replays to its DayRec Action
    rep = audit_replay(d)
    assert rep['bad'] == [] and rep['days'] == 59 and rep['rows'] == len(rows)
    # research: every call not refused reached the world; ToolRec <-> clock.log one to one, all ok
    assert SEEN['refused_research'] == 0
    for day in days:
        t = day['t']
        recs = [tr for w in wakes if w['t'] == t for tr in w['tools']]
        asked = sum(1 for w in wakes if w['t'] == t for c in w['calls'] if c['response']
                    for b in c['response']['content'] if b.get('type') == 'tool_use' and b['name'] in RESEARCH_CHARGED)
        assert asked == len(recs) == len(day['clock_log']), t
        assert sorted(r['call_no'] for r in recs) == [x[0] for x in day['clock_log']]
        assert all(x[3] for x in day['clock_log']) and all(r['ok'] for r in recs)
        for r in recs:
            entry = [x for x in day['clock_log'] if x[0] == r['call_no']][0]
            assert r['role_i'] == 0 and entry[2] == r['minutes']
        assert day['clock_used'] == day['ledger']['solo']['research_by_slot']
    st = agent.episode_stats()
    assert st['withdraws'] == 2 and st['deferred_total'] == 0 and st['tool_schema_error'] == 0
    assert st['local_reject'] == 0 and sum(st['refused_minutes'].values()) == 0


def test_action_fields_match_tools():
    """x-writes of the 33 tools cover the 36 Action fields (the burst above writes them all)."""
    fields = {f for r in ROLE_SLOTS for n in ACTION_TOOLS[r] for f in TOOL_BY_NAME[n]['x-writes']}
    assert fields == {f.name for f in dataclasses.fields(Action)}


def test_eval_post_run_audit_check(tmp_path):
    """eval runs the ch06 6.5 replay after the episode; a decisions.jsonl row that does not match the Action handed to
    the world voids the episode with void_reason 'selfcheck'."""
    import json

    from agent05solo import eval as E
    from agent05solo.roles import SLOT
    row = E.run_episode(39, 'echo', horizon=5, out=str(tmp_path), check=False)
    assert row['status'] == 'ok' and row['void_reason'] is None
    assert row['audit_replay']['bad'] == [] and row['audit_replay']['days'] == 4
    ep = tmp_path / row['episode_id']
    with open(ep / 'decisions.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'v': 1, 'run': '', 'ep': '', 'day': 2, 'seq': 999, 'pass': 1, 'role': 'solo',
                             'slot': SLOT['solo'], 'field': 'leniency', 'op': 'set', 'payload': 0.123,
                             'msg': 'msg_x'}) + '\n')
    again = dict(row, status='ok', void_reason=None, selfcheck_after=None)
    rep = E.check_audit(again, str(ep))
    assert rep['bad'] == [[2, ['leniency']]]
    assert again['status'] == 'void' and again['void_reason'] == 'selfcheck' and again['selfcheck_after'] is False
