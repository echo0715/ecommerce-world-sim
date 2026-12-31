"""merge.py (ch06 6.2), plus the audit replay (ch06 6.5) and the canonical Action encoding (ch09 9.4)."""
import copy
import dataclasses
import functools
import itertools
import json

import pytest

from sim05.interface import (Action, Counter, PurchaseOrder, RFQ, ShipmentBooking, ThreePLChoice, WholesaleOrder)
from sim05.policies.base import merge_actions

from agent05 import audit, trace
from agent05.merge import merge_day, trim_to_owner
from agent05.roles import OWNER, ROLE_FIELDS, ROLE_SLOTS, SLOT, HarnessError


def _drafts():
    """seven field-exclusive drafts, each touching its own fields only."""
    d = {s: Action() for s in range(len(ROLE_SLOTS))}
    d[SLOT['ops']].bookings = [ShipmentBooking([3, 4], 'air'), ShipmentBooking([3, 4], 'air')]
    d[SLOT['ops']].threepl = ThreePLChoice(1)
    d[SLOT['merch']].prices = {'T2-003': 19.99, 'A1-001': 7.5}
    d[SLOT['merch']].list_items = ['T2-003', 'T2-003']
    d[SLOT['merch']].fast_promise = False
    d[SLOT['controller']].prepay = {'card': 100.0}
    d[SLOT['controller']].accept_mca = True
    d[SLOT['cs']].return_decisions = {17: True, 4: False}
    d[SLOT['cs']].cancel_orders = [9, 2, 9]
    d[SLOT['sourcing']].test_requests = ['T2-003', 'T2-003']
    d[SLOT['sourcing']].purchase_orders = [PurchaseOrder(8841, 3000), PurchaseOrder(8841, 3000)]
    d[SLOT['sourcing']].rfqs = [RFQ('T1-001', 500, 'custom')]
    d[SLOT['growth']].bids = {('head', 'T1'): 1.2, ('brand', 'us'): 0.4}
    d[SLOT['growth']].ad_account = False
    return d


def test_fields_copied_only_from_owner():
    d = _drafts()
    d[SLOT['gm']].prices = {'X': 1.0}                     # gm's draft is never read
    d[SLOT['cs']].bids = {('head', 'T9'): 9.0}            # a foreign field is never read
    a = merge_day(d)
    assert a.prices == {'T2-003': 19.99, 'A1-001': 7.5}
    assert a.bids == {('head', 'T1'): 1.2, ('brand', 'us'): 0.4}
    for f in dataclasses.fields(Action):
        assert getattr(a, f.name) == getattr(d[SLOT[OWNER[f.name]]], f.name)


def test_duplicates_kept_unlike_merge_actions():
    draft = Action(test_requests=['T2-003', 'T2-003'])
    a = merge_day({SLOT['sourcing']: draft})
    assert a.test_requests == ['T2-003', 'T2-003']
    folded = functools.reduce(merge_actions, [draft], Action())
    assert folded.test_requests == ['T2-003']                 # the world's helper dedups; we must not use it
    a2 = merge_day(_drafts())
    assert a2.list_items == ['T2-003', 'T2-003'] and a2.cancel_orders == [9, 2, 9]
    assert len(a2.purchase_orders) == 2 and len(a2.bookings) == 2


def test_order_of_drafts_does_not_matter():
    d = _drafts()
    want = trace.action_str(merge_day(d))
    for perm in itertools.islice(itertools.permutations(sorted(d)), 0, 5040, 97):
        assert trace.action_str(merge_day({s: d[s] for s in perm})) == want


def test_merge_deep_copies():
    d = _drafts()
    a = merge_day(d)
    d[SLOT['merch']].list_items.append('Z')
    d[SLOT['sourcing']].purchase_orders[0].qty = 1
    assert a.list_items == ['T2-003', 'T2-003'] and a.purchase_orders[0].qty == 3000


def test_trim_to_owner_reports_foreign_fields():
    d = _drafts()
    for s, dr in d.items():
        assert trim_to_owner(s, dr) == []
    bad = copy.deepcopy(d[SLOT['cs']])
    bad.bids = {('head', 'T9'): 9.0}
    bad.prices = {'T1': 1.0}
    assert trim_to_owner(SLOT['cs'], bad) == ['prices', 'bids']
    assert trim_to_owner(SLOT['gm'], Action(fast_promise=False)) == ['fast_promise']   # False is a real value


def test_nobody_awake_gives_default_action():
    assert merge_day({}) == Action()
    assert merge_day({SLOT['gm']: Action()}) == Action()


def test_each_role_draft_fills_exactly_its_fields():
    for r in ROLE_SLOTS:
        a = merge_day({SLOT[r]: _drafts()[SLOT[r]]})
        changed = {f.name for f in dataclasses.fields(Action) if getattr(a, f.name) != getattr(Action(), f.name)}
        assert changed <= set(ROLE_FIELDS[r])


# ------------------------------------------------------------------------------------------- audit replay
def _log_day(log, t):
    log.append(t, 1, 'sourcing', 'purchase_orders', PurchaseOrder(8841, 3000), 'msg_a')
    log.append(t, 1, 'sourcing', 'purchase_orders', PurchaseOrder(8841, 3000), 'msg_a')
    log.append(t, 1, 'sourcing', 'test_requests', 'T2-003', 'msg_a')
    log.append(t, 1, 'sourcing', 'test_requests', 'T2-003', 'msg_a')
    log.append(t, 1, 'sourcing', 'counters', Counter(8841, 2.5), 'msg_a')
    log.set_key(t, 1, 'merch', 'prices', 'T2-003', 18.0, 'msg_b')
    log.set_key(t, 2, 'merch', 'prices', 'T2-003', 19.99, 'msg_c')          # overwrite
    log.set_key(t, 2, 'growth', 'bids', ('head', 'T1'), 1.2, 'msg_d')
    log.set_scalar(t, 2, 'merch', 'fast_promise', False, 'msg_c')
    log.set_scalar(t, 2, 'ops', 'threepl', ThreePLChoice(1), 'msg_e')
    log.append(t, 2, 'sourcing', 'wholesale_orders', WholesaleOrder('toys', 'cat', {'T1-001': 24}), 'msg_f')
    log.withdraw(t, 2, 'sourcing', 'purchase_orders', 1, 'msg_f')            # 1-based: drops the first PO


def test_audit_replay_equals_day_action(tmp_path):
    p = tmp_path / 'decisions.jsonl'
    log = audit.AuditLog(str(p), run='r', ep='e')
    _log_day(log, 312)
    a = Action(purchase_orders=[PurchaseOrder(8841, 3000)], test_requests=['T2-003', 'T2-003'],
               counters=[Counter(8841, 2.5)], prices={'T2-003': 19.99}, bids={('head', 'T1'): 1.2},
               fast_promise=False, threepl=ThreePLChoice(1),
               wholesale_orders=[WholesaleOrder('toys', 'cat', {'T1-001': 24})])
    rows = audit.read_rows(str(p))
    assert rows == log.rows and [r['seq'] for r in rows] == list(range(1, 13))
    assert rows[0]['v'] == 1 and rows[0]['slot'] == 5 and rows[0]['payload'] == {
        'quote_id': 8841, 'qty': 3000, 'mode': None, 'inspect': False, 'pay_method': 'wire'}
    assert audit.check_day(rows, 312, a, Action()) == []
    a.test_requests = ['T2-003']
    a.prices = {'T2-003': 18.0}
    assert audit.check_day(rows, 312, a, Action()) == ['prices', 'test_requests']
    assert audit.check_day(rows, 313, Action(), Action()) == []


def test_audit_seq_restarts_each_day_and_resumes(tmp_path):
    p = tmp_path / 'decisions.jsonl'
    log = audit.AuditLog(str(p), run='r', ep='e')
    log.append(1, 1, 'cs', 'cancel_orders', 5)
    log.append(2, 1, 'cs', 'cancel_orders', 5)
    log2 = audit.AuditLog(str(p), run='r', ep='e')         # resume continues day 2 numbering
    row = log2.append(2, 2, 'cs', 'cancel_orders', 6)
    assert row['seq'] == 2 and len(audit.read_rows(str(p))) == 3


def test_audit_rejects_harness_bugs():
    log = audit.AuditLog()
    with pytest.raises(HarnessError):
        log.append(0, 1, 'cs', 'prices', 1)                 # cs does not own prices
    with pytest.raises(HarnessError):
        log.log(0, 1, 'merch', 'prices', 'merge', {})
    log.append(0, 1, 'cs', 'cancel_orders', 1)
    log.withdraw(0, 1, 'cs', 'cancel_orders', 2)            # beyond the list
    with pytest.raises(HarnessError):
        audit.replay_doc(log.rows, 0, audit.action_doc(Action()))


# ------------------------------------------------------------------------------------------- canonical encoding
def test_canonical_encoding():
    a = merge_day(_drafts())
    enc = trace.encode_action(a)
    assert set(enc) == {f.name for f in dataclasses.fields(Action)}
    assert enc['bids'] == [[['brand', 'us'], 0.4], [['head', 'T1'], 1.2]]
    assert enc['prices'] == [['A1-001', 7.5], ['T2-003', 19.99]]
    b = merge_day({s: _drafts()[s] for s in reversed(range(7))})
    assert trace.action_str(a) == trace.action_str(b)
    b.prices['A1-001'] = 7.500000000000001
    assert trace.action_str(a) != trace.action_str(b)
    json.loads(trace.action_str(a))


def test_trace_writer_round_trip(tmp_path):
    w = trace.TraceWriter(str(tmp_path), level=0)
    rec = trace.WakeRec(t=0, pass_no=1, role_i=5, session_no=1, wake_reason='day0', wake_reasons=['day0'],
                        forced=False, inputs={'x': 1},
                        calls=[trace.CallRec(1, 1, 'sha', {'model': 'echo'},
                                             {'content': [{'type': 'text', 'text': 'hi'},
                                                          {'type': 'tool_use', 'name': 'end_shift'}],
                                              'stop_reason': 'tool_use'})],
                        tools=[trace.ToolRec(1, 5, 'supplier_search', ['T1'], {}, 0, 12.0, True, 'r', [1, 2])],
                        ended_by='end_shift')
    w.wake(rec)
    w.alarm(0, 'sourcing', 1, 'set', {'path': 'books.cash'})
    w.day(trace.DayRec(t=0, passes=[[5]], action=trace.encode_action(Action()), clock_log=[(0, 5, 12.0, True)],
                       clock_used=[0.0] * 5 + [12.0, 0.0], ledger={}))
    days = trace.read_days(str(tmp_path))
    assert len(days) == 1 and days[0]['clock_log'] == [[0, 5, 12.0, True]]
    wk = trace.read_wakes(str(tmp_path))[0]
    assert wk['inputs'] is None and wk['tools'][0]['result'] is None                     # level 0
    assert wk['calls'][0]['response']['content'] == [{'type': 'tool_use', 'name': 'end_shift'}]
    assert trace.last_complete_day(str(tmp_path)) == 0
    assert trace.read_jsonl_gz(str(tmp_path / 'alarms.jsonl.gz'))[0]['event'] == 'set'


def test_encoding_round_trip():
    from agent05.replay import decode_action
    a = merge_day(_drafts())
    a.wholesale_orders = [WholesaleOrder('toys', 'cat', {'T1-001': 24, 'T1-002': 12})]
    a.display_order = {'T2': ['T2-003', 'A1-001']}
    back = decode_action(json.loads(trace.action_str(a)))
    assert back == a and trace.action_str(back) == trace.action_str(a)
    assert decode_action(trace.encode_action(Action())) == Action()
