"""actions.py: tool schemas, format checks, action handlers, the day draft and withdraw_draft (ch05 5.6-5.8, ch06,
ch10.7)."""
import ast
import copy
import inspect
import math
import re
from pathlib import Path

import pytest

from sim05 import common as SC
from sim05 import constants as K
from sim05 import tools as ST
from sim05.fakes import FakeView, tiny_world
from sim05.interface import Action, PurchaseOrder, WholesaleOrder

from agent05 import actions as A
from agent05.audit import AuditLog, action_doc, replay_doc
from agent05.clock import Refused, RoleDay
from agent05.roles import ACTION_TOOLS, FIELDS, OWNER, P, ROLE_SLOTS, ROLE_TOOLS, HarnessError

ROOT = Path(__file__).resolve().parents[2]
BANNED = ('建议', '注意', '应该', '考虑', '最好', '务必', '最省', '便宜得多', '必看', '异常', '禁忌')
MINUTES_RE = re.compile(r'^\[分钟\] 本次 (0|−\d+(\.\d)?) ｜ 调研钟剩 [\d.]+ / 240 ｜ 工作钟可支配剩 [\d.]+$')
C = P['cost']
NAN = float('nan')


def _day(role='sourcing', t=10, open_=True):
    rd = RoleDay(role, ROLE_SLOTS.index(role), t)
    if open_:
        rd.open_session()
    return rd


def _draft(role='sourcing', t=10):
    return A.ActionDraft(role, ROLE_SLOTS.index(role), t)


def _sample(node, name, key=''):
    """a valid value for a schema node (non-null side of anyOf)."""
    if 'anyOf' in node:
        return _sample([a for a in node['anyOf'] if a['type'] != 'null'][0], name, key)
    typ = node['type']
    if typ == 'object':
        return {k: _sample(v, name, k) for k, v in node.get('properties', {}).items()}
    if typ == 'array':
        return [_sample(node['items'], name, key), _sample(node['items'], name, key)]
    if typ == 'string':
        return {'product': 'sba_7a', 'kind': 'custom', 'mode': 'air', 'c': 'toys', 'term_kind': 'head',
                'term_name': 'T1', 'sub': 'T1', 'rule': 'manual', 'plan': 'basic', 'pay_method': 'wire'}.get(
            key, 'T1-001')
    if typ == 'integer':
        return 3
    if typ == 'number':
        return 2.5
    if typ == 'boolean':
        return True
    raise AssertionError(typ)


def _sample_input(tool):
    return _sample(A.TOOL_BY_NAME[tool]['input_schema'], tool)


# ------------------------------------------------------------------------------------------------ tool table
def test_write_targets_cover_the_36_fields_and_follow_owner():
    union = set()
    for t in A.TOOLS:
        if t['x-group'] != 'action':
            continue
        union |= set(t['x-writes'])
        assert all(OWNER[f] == t['x-role'] for f in t['x-writes']), t['name']
        assert t['name'] in ACTION_TOOLS[t['x-role']]
    assert union == set(FIELDS) and len(FIELDS) == 36
    assert sum(len(v) for v in ACTION_TOOLS.values()) == 33 and ACTION_TOOLS['gm'] == ()


def test_every_tool_is_priced_or_free():
    free = {'write_notes', 'write_company_memo'}           # ch03 "不计分钟的事"
    for t in A.TOOLS:
        if t['name'] in free:
            assert t['x-cost'] is None
        else:
            assert t['x-cost'] in C, (t['name'], t['x-cost'])


@pytest.mark.parametrize('tool', [n for r in ROLE_SLOTS for n in ACTION_TOOLS[r]])
def test_each_action_tool_writes_only_its_x_writes(tool):
    role = A.TOOL_BY_NAME[tool]['x-role']
    d, rd = _draft(role), _day(role)
    inp = _sample_input(tool)
    assert A.check_schema(tool, inp, role) is None
    res = d.apply(tool, inp, rd)
    assert isinstance(res, A.Written), res
    written = {w['field'] for w in res.writes}
    assert written == set(A.TOOL_BY_NAME[tool]['x-writes'])
    for f in FIELDS:
        if f not in written:
            assert getattr(d.action, f) == getattr(Action(), f), (tool, f)


@pytest.mark.parametrize('role', ROLE_SLOTS)
def test_tools_for_role(role):
    tl = A.tools_for(role)
    assert [t['name'] for t in tl] == list(ROLE_TOOLS[role])
    assert tl == A.tools_for(ROLE_SLOTS.index(role))
    for t in tl:
        assert set(t) <= set(A.API_KEYS)
        assert ('strict' in t) == (t['name'] in ACTION_TOOLS[role])
    tl[0]['input_schema']['properties'].clear()
    assert A.tools_for(role)[0]['input_schema']['properties']


# ------------------------------------------------------------------------------------------------ schema (step 1)
def test_schema_errors():
    cs = A.check_schema
    assert cs('place_po', {'quote_id': 1, 'qty': 3}) is None
    assert '没有这个工具' in cs('fly', {})
    assert '没有这个工具' in cs('place_po', {'quote_id': 1, 'qty': 3}, role='merch')
    assert '缺少必填参数：qty' in cs('place_po', {'quote_id': 1})
    assert '没有这个参数：price' in cs('place_po', {'quote_id': 1, 'qty': 3, 'price': 2})
    assert '整数' in cs('place_po', {'quote_id': 1.0, 'qty': 3})
    assert '整数' in cs('place_po', {'quote_id': True, 'qty': 3})
    assert cs('set_price', {'tid': 'x', 'price': None, 'ship_fee': 3}) is None
    assert cs('set_price', {'tid': 'x', 'price': 3, 'ship_fee': 1.5}) is None
    assert '数' in cs('set_price', {'tid': 'x', 'price': '3', 'ship_fee': None})
    assert cs('prepay', {'product': 'card', 'amount': NAN}) is None          # NaN is a number: step 2 decides
    err = cs('place_wholesale_order', {'c': 'toys', 'source': 'cat', 'lines': [{'tid': 'a', 'units': 'x'}]})
    assert 'lines[0].units' in err
    assert 'next_wake.n' in cs('end_shift', {'next_wake': {'kind': 'in_days', 'n': '3'}})
    assert cs('end_shift', {'next_wake': {'kind': 'tomorrow'}, 'alarms': [{'id': 'a', 'if': {'any': 1}}]}) is None
    assert 'JSON 对象' in cs('accept_mca', [])


# ------------------------------------------------------------------------------------------------ format (step 2)
def test_prepay_nan_is_the_only_action_format_error():
    for p in ('card', 'bank_line', 'sba_micro', 'sba_7a', 'online'):
        assert A.check_format('prepay', (), {'product': p, 'amount': NAN}) == 'amount 是 NaN'
        assert A.check_format('prepay', (), {'product': p, 'amount': math.inf}) is None
        assert A.check_format('prepay', (), {'product': p, 'amount': -5.0}) is None
    assert A.check_format('prepay', (), {'product': 'mca', 'amount': NAN}) is None
    assert A.check_format('prepay', (), {'product': 'zzz', 'amount': NAN}) is None
    for tool in (n for r in ROLE_SLOTS for n in ACTION_TOOLS[r] if n != 'prepay'):
        assert A.check_format(tool, (), _sample_input(tool)) is None
    assert A.check_format('set_leniency', (), {'x': NAN}) is None
    assert A.check_format('set_price', (), {'tid': 'x', 'price': -1.0, 'ship_fee': math.inf}) is None


@pytest.mark.parametrize('name,kw,bad', [
    ('trends', dict(terms=[]), True),
    ('trends', dict(terms=[('head', 'T1')] * 6), True),
    ('trends', dict(terms=[('head', 'T1')] * 5), False),
    ('trends', dict(terms=[{'kind': 'head', 'name': 'Z9'}]), True),
    ('trends', dict(terms=[{'kind': 'shop', 'name': 'us'}]), True),
    ('trends', dict(terms=[{'kind': 'brand', 'name': 'nobody'}]), False),       # known path, not a local block
    ('trends', dict(terms=[('head', 'T1')], region='EU'), True),
    ('trends', dict(terms=[('head', 'T1')], region=None), False),
    ('trends', dict(terms=[('head', 'T1')], start=-3000), False),
    ('related', dict(term={'kind': 'head', 'name': 'X1'}), True),
    ('related', dict(term={'kind': 'brand', 'name': 'zzz'}), False),
    ('keyword_planner', dict(terms=[('head', 'E9'), ('brand', 'us')]), False),
    ('keyword_planner', dict(terms=[('head', 'E10')]), True),
    ('bid_forecast', dict(term=('head', 'A1'), bid=-1.0, budget=0.0), False),
    ('bid_forecast', dict(term=('head', 'A1'), bid=NAN, budget=math.inf), False),
    ('rival_shops', dict(c='toy'), True),
    ('rival_shops', dict(c='accessories'), False),
    ('rival_store', dict(shop_public_id='nope'), False),
    ('rival_page', dict(pid='nope'), False),
    ('traffic_estimate', dict(shop_public_id='x', months=9), False),
    ('price_history', dict(pid='no-slash'), False),
    ('supplier_search', dict(sub='T0'), True),
    ('supplier_search', dict(sub='E9', query='bear'), False),
    ('wholesale_search', dict(sub='a1'), True),
    ('freight_quote', dict(mode='sea', kg=1.0, cbm=1.0), True),
    ('freight_quote', dict(mode='fcl', kg=-1.0, cbm=math.inf), False),
    ('freight_quote', dict(mode='lcl', kg=1.0, cbm=1.0, bond='weird'), False),            # no value: never read
    ('freight_quote', dict(mode='lcl', kg=1.0, cbm=1.0, value=100.0, bond='weird'), True),
    ('freight_quote', dict(mode='lcl', kg=1.0, cbm=1.0, value=100.0, bond='continuous'), False),
    ('index_history', dict(name='cpc_index', d0=0, d1=5), True),
    ('index_history', dict(name='postage_list', d0=-100000, d1=5), False),
    ('postage_quote', dict(weight_lb=NAN, vol_in3=-1.0, region='all'), False),
    ('postage_quote', dict(weight_lb=1.0, vol_in3=1.0, region='SE'), True),
])
def test_research_local_blocks(name, kw, bad):
    assert (A.check_format(name, (), kw, t=200) is not None) == bad


def test_trends_start_boundary():
    t = 100
    ok = dict(terms=[('head', 'T1')])
    assert A.check_format('trends', (), dict(ok, start=t - 3), t=t) is None
    assert 'start' in A.check_format('trends', (), dict(ok, start=t - 2), t=t)
    assert A.check_format('trends', (), dict(ok, start=50, end=50), t=t) is None
    assert A.check_format('trends', (), dict(ok, start=51, end=50), t=t) is not None
    assert A.check_format('trends', (), dict(ok, start=t - 3, end=t + 50), t=t) is None
    assert A.check_format('trends', (), dict(ok, start=t + 5)) is None                       # no t: not checked
    assert A.check_format('trends', (ok['terms'], 'US', t - 2), {}, t=t) is not None          # positional


def test_general_tool_value_checks():
    cf = A.check_format
    assert cf('end_shift', (), {'next_wake': {'kind': 'later'}}) is not None
    assert cf('end_shift', (), {'next_wake': {'kind': 'in_days', 'n': 0}}) is not None
    assert cf('end_shift', (), {'next_wake': {'kind': 'in_days', 'n': 40}}) is None
    assert cf('end_shift', (), {'next_wake': {'kind': 'next_weekday', 'weekday': 'monday'}}) is not None
    assert cf('end_shift', (), {'next_wake': {'kind': 'date', 'day': 10}}, t=10) is not None
    assert cf('end_shift', (), {'next_wake': {'kind': 'date', 'day': 11}}, t=10) is None
    for k in ('tomorrow', 'month_end', 'keep', 'none'):
        assert cf('end_shift', (), {'next_wake': {'kind': k}}, t=10) is None
    assert cf('end_shift', (), {'next_wake': {'kind': 'none'}, 'alarms': [{'id': 'Bad-Id', 'if': {}}]}) is not None
    assert cf('end_shift', (), {'next_wake': {'kind': 'none'}, 'alarms': [{'id': 'x', 'drop': True}]}) is None
    assert cf('end_shift', (), {'next_wake': {'kind': 'none'},
                                'alarms': [{'id': 'x', 'if': {}, 'cooldown_days': -1}]}) is not None
    assert cf('send_message', (), {'to': ['ops'], 'text': 'a'}, role='gm') is None
    assert cf('send_message', (), {'to': ['gm'], 'text': 'a'}, role='gm') is not None
    assert cf('send_message', (), {'to': ['ops', 'ops'], 'text': 'a'}, role='gm') is not None
    assert cf('send_message', (), {'to': ['boss'], 'text': 'a'}, role='gm') is not None
    assert cf('send_message', (), {'to': [], 'text': 'a'}, role='gm') is not None
    refs = ['msg:m-1-2-3', 'po:17', 'tid:A2-061']
    assert cf('send_message', (), {'to': ['cs'], 'text': 'a', 'refs': refs}, role=3) is None
    assert cf('send_message', (), {'to': ['cs'], 'text': 'a', 'refs': ['m-1-2-3']}, role=3) is not None
    assert cf('write_notes', (), {'op': 'rewrite', 'text': ''}) is not None
    assert cf('write_company_memo', (), {'op': 'edit', 'text': ''}) is None
    assert cf('memory_search', (), {'query': 'a', 'scope': 'all'}) is not None
    assert cf('read_detail', (), {'block': 'x', 'page': 0}) is not None
    assert cf('read_message', (), {'msg_id': 'whatever'}) is None                # stateful: messages.py


def test_local_constants_mirror_sim05():
    assert A.CATS == tuple(K.CATS) and A.REGIONS == tuple(K.REGIONS)
    assert list(A.SUB_CODES) == [s for c in K.CATS for s in SC.SUBS_OF[c]]
    assert A.TRENDS_LAG == K.SPEC['trends_lag']
    assert set(A.TREND_REGIONS) - {None} == set(ST.REGION_CODE)
    text = (ROOT / 'sim05' / 'sim.py').read_text(encoding='utf-8')
    m = re.search(r"'public_indices': \((\([^)]*\))", text)
    assert A.PUBLIC_INDICES == ast.literal_eval(m.group(1))
    fin = (ROOT / 'sim05' / 'finance.py').read_text(encoding='utf-8')
    prod = re.search(r'^PRODUCT_ID = dict\(([^)]*)\)', fin, re.M).group(1)
    names = [x.split('=')[0].strip() for x in prod.split(',')]
    assert set(A.PREPAY_POSTED) == set(names) - {'mca'}
    for name, params in A.RESEARCH_PARAMS.items():
        sig = inspect.signature(getattr(ST.ToolBox, name))
        world = [p for p in sig.parameters if p not in ('self', 'role')]
        assert sorted(world) == sorted(params), name
        for k, v in A.RESEARCH_DEFAULTS.get(name, {}).items():
            assert sig.parameters[k].default == v, (name, k)


def test_local_blocks_are_exactly_the_raising_values():
    """over a FakeView ToolBox: every blocked value raises in the world, the accepted ones do not."""
    t = 30
    tb = ST.ToolBox(FakeView(tiny_world(seed=0), t=t), t)
    for mode in A.FREIGHT_MODES:
        tb.freight_quote(mode, 10.0, 0.1, value=100.0, bond='continuous', role=0)
    with pytest.raises(ValueError):
        tb.freight_quote('sea', 10.0, 0.1, role=0)
    with pytest.raises(ValueError):
        tb.freight_quote('air', 10.0, 0.1, value=100.0, bond='weird', role=0)
    for r in A.TREND_REGIONS:
        tb.trends([('head', 'T1')], region=r, role=1)
    with pytest.raises(ValueError):
        tb.trends([('head', 'T1')], region='EU', role=1)
    with pytest.raises(ValueError):
        tb.trends([('head', 'T1')], start=t - 2, role=1)
    tb.trends([('head', 'T1')], start=t - 3, role=1)
    for r in A.POSTAGE_REGIONS:
        tb.postage_quote(1.0, 10.0, r)
    with pytest.raises(ValueError):
        tb.postage_quote(1.0, 10.0, 'SE')
    with pytest.raises(KeyError):
        tb.supplier_search('T0', role=2)
    with pytest.raises(KeyError):
        tb.related(('head', 'Z1'), role=2)
    with pytest.raises(KeyError):
        tb.rival_shops('toy', role=2)
    for c in A.CATS:
        tb.rival_shops(c, role=2)


# ------------------------------------------------------------------------------------------------ handlers
def test_place_po_text_and_minutes():
    d, rd = _draft(), _day()
    res = d.apply('place_po', {'quote_id': 231, 'qty': 3000}, rd)
    lines = res.split('\n')
    assert lines[0] == '[分钟] 本次 −25 ｜ 调研钟剩 240 / 240 ｜ 工作钟可支配剩 420'
    assert lines[1] == "已写入草案：place_po quote_id=231 qty=3000 mode=None inspect=False pay_method='wire'"
    assert lines[2] == '今天草案里的 purchase_orders 现有 1 条。'
    assert res.minutes == 25.0 and rd.left() == 420.0
    assert d.action.purchase_orders == [PurchaseOrder(231, 3000, None, False, 'wire')]


def test_lists_append_duplicates_kept_in_order():
    d, rd = _draft(), _day()
    for q in (5, 5, 7):
        d.apply('place_po', {'quote_id': q, 'qty': 100}, rd)
    assert [p.quote_id for p in d.action.purchase_orders] == [5, 5, 7]
    assert rd.minutes_by_key['purchase_order'] == 75.0


def test_dict_and_scalar_last_write_wins_with_note():
    d, rd = _draft('merch'), _day('merch')
    r1 = d.apply('set_price', {'tid': 'A2-061', 'price': 28.49, 'ship_fee': None}, rd)
    assert '覆盖' not in r1 and r1.minutes == 3.0
    r2 = d.apply('set_price', {'tid': 'A2-061', 'price': 27.99, 'ship_fee': None}, rd)
    assert r2.split('\n')[1:] == ["已写入草案：set_price tid='A2-061' price=27.99 ship_fee=None",
                                  '覆盖了当天早先的值 prices[A2-061]=28.49。']
    assert d.action.prices == {'A2-061': 27.99} and d.action.shipfees == {}
    r3 = d.apply('set_price', {'tid': 'A2-061', 'price': 1, 'ship_fee': 2}, rd)
    assert r3.minutes == 6.0 and isinstance(d.action.prices['A2-061'], float)
    assert d.action.shipfees == {'A2-061': 2.0}
    r4 = d.apply('set_price', {'tid': 'A2-061', 'price': None, 'ship_fee': None}, rd)
    assert r4.minutes == 0.0 and r4.writes == [] and '没有写入草案' in r4
    d.apply('set_promise', {'days': 9, 'fast': None}, rd)
    r5 = d.apply('set_promise', {'days': 7, 'fast': True}, rd)
    assert '覆盖了当天早先的值 promise_days=9。' in r5 and '覆盖了当天早先的值 fast_promise' not in r5
    assert (d.action.promise_days, d.action.fast_promise) == (7, True)


def test_bids_key_terms_and_wholesale_lines():
    g, rg = _draft('growth'), _day('growth')
    g.apply('set_bid', {'term_kind': 'head', 'term_name': 'T1', 'bid': 1}, rg)
    r = g.apply('set_bid', {'term_kind': 'head', 'term_name': 'T1', 'bid': 0.5}, rg)
    assert g.action.bids == {('head', 'T1'): 0.5} and '覆盖了当天早先的值 bids[head:T1]=1.0。' in r
    s, rs = _draft(), _day()
    lines = [{'tid': 'a', 'units': 2}, {'tid': 'b', 'units': 3}, {'tid': 'a', 'units': 4}]
    r = s.apply('place_wholesale_order', {'c': 'toys', 'source': 'cat', 'lines': lines}, rs)
    assert s.action.wholesale_orders == [WholesaleOrder('toys', 'cat', {'a': 4, 'b': 3})]
    assert r.minutes == C['wholesale_order'] + 3 * C['wholesale_order_line']
    big = [{'tid': 'x%d' % i, 'units': 1} for i in range(60)]
    assert s.apply('place_wholesale_order', {'c': 'toys', 'source': 'cat', 'lines': big}, rs).minutes == 40.0


def test_wholesale_order_without_lines_goes_to_the_world():
    """lines=[] is written as given (the world rejects it with 'no lines'); price = wholesale_order + 0 lines."""
    log = AuditLog()
    s, rs = _draft(), _day()
    r = s.apply('place_wholesale_order', {'c': 'toys', 'source': 'zz', 'lines': []}, rs, log, 1, 'msg_x')
    assert isinstance(r, A.Written) and r.minutes == C['wholesale_order'] and '已写入草案' in r
    assert s.action.wholesale_orders == [WholesaleOrder('toys', 'zz', {})]
    assert [(x['field'], x['op'], x['payload']) for x in log.rows] == [
        ('wholesale_orders', 'append', {'c': 'toys', 'source': 'zz', 'lines': {}})]
    r2 = s.apply('return_wholesale', {'order_id': 7, 'lines': []}, rs, log, 1, 'msg_x')
    assert isinstance(r2, A.Written) and r2.minutes == C['wholesale_return'] and len(s.action.wholesale_returns) == 1


def test_bad_args_prepay_nan():
    d, rd = _draft('controller'), _day('controller')
    res = d.apply('prepay', {'product': 'sba_7a', 'amount': NAN}, rd)
    assert isinstance(res, Refused) and res.reason == 'bad_args' and res.minutes == 2.0
    lines = res.text.split('\n')
    assert lines[0] == '[分钟] 本次 −2 ｜ 调研钟剩 240 / 240 ｜ 工作钟可支配剩 443'
    assert lines[1:] == ["拒绝（本地，没有送进世界）：prepay product='sba_7a' amount=NaN", '原因：amount 是 NaN。']
    assert rd.local_reject == 1 and d.action == Action()
    ok = d.apply('prepay', {'product': 'mca', 'amount': NAN}, rd)
    assert isinstance(ok, A.Written) and math.isnan(d.action.prepay['mca'])


def test_bad_args_clamped_to_disposable_minutes():
    d, rd = _draft('controller'), _day('controller')
    rd.charge_raw('x', rd.left() - 1.5)
    res = d.apply('prepay', {'product': 'card', 'amount': NAN}, rd)
    assert res.minutes == 1.5 and rd.left() == 0.0 and rd.reserved == 15.0
    res = d.apply('prepay', {'product': 'card', 'amount': NAN}, rd)
    assert res.minutes == 0.0 and rd.local_reject == 2


def test_day_exhausted_writes_nothing():
    d, rd = _draft(), _day()
    rd.charge_raw('x', rd.left() - 24.9)
    res = d.apply('place_po', {'quote_id': 1, 'qty': 1}, rd)
    assert isinstance(res, Refused) and res.reason == 'day_exhausted' and res.minutes == 0.0
    assert '这次要 25 分钟；工作钟可支配剩 24.9。没有扣分钟。' in res.text
    assert MINUTES_RE.match(res.text.split('\n')[0])
    assert rd.refused['action'] == 1 and d.action == Action()
    assert isinstance(d.apply('send_inquiry', {'supplier_id': 1, 'qty': 1}, rd), A.Written)   # 15 fits


def test_schema_error_costs_nothing():
    d, rd = _draft(), _day()
    res = d.apply('place_po', {'quote_id': '1', 'qty': 1}, rd)
    assert isinstance(res, A.SchemaError) and res.is_error and res.minutes == 0
    assert rd.left() == 445.0 and rd.local_reject == 0 and d.action == Action()


def test_wrong_role_or_day_is_a_harness_error():
    d = _draft()
    with pytest.raises(HarnessError):
        d.apply('set_price', {'tid': 'a', 'price': 1, 'ship_fee': None}, _day())
    with pytest.raises(HarnessError):
        d.apply('place_po', {'quote_id': 1, 'qty': 1}, _day(t=11))
    with pytest.raises(HarnessError):
        d.apply('place_po', {'quote_id': 1, 'qty': 1}, _day('merch'))
    with pytest.raises(HarnessError):
        _draft('gm').apply('set_bond', {'kind': 'single'}, _day('gm'))


def test_draft_accumulates_across_sessions_and_audit_replays():
    log = AuditLog()
    d, rd = _draft(), _day()
    d.apply('place_po', {'quote_id': 1, 'qty': 10}, rd, log, 1, 'toolu_a')
    d.apply('amend_po', {'po_id': 4, 'qty': 50}, rd, log, 1, 'toolu_b')
    rd.close_session()
    rd.open_session()
    d.apply('place_po', {'quote_id': 1, 'qty': 10}, rd, log, 2, 'toolu_c')
    d.apply('amend_po', {'po_id': 4, 'qty': 60}, rd, log, 2, 'toolu_d')
    r = d.withdraw('purchase_orders', 1, rd, log, 2, 'toolu_e')
    assert isinstance(r, A.Written) and r.minutes == 2.0
    assert [row['op'] for row in log.rows] == ['append', 'set', 'append', 'set', 'withdraw']
    assert [row['pass'] for row in log.rows] == [1, 1, 2, 2, 2] and log.rows[-1]['payload'] == 1
    assert log.rows[1]['payload'] == {'key': 4, 'value': 50} and log.rows[0]['msg'] == 'toolu_a'
    assert d.action.po_amendments == {4: 60} and len(d.action.purchase_orders) == 1
    assert replay_doc(log.rows, 10, action_doc(Action())) == action_doc(d.action)


def test_one_audit_row_per_field_written():
    log = AuditLog()
    d, rd = _draft('controller'), _day('controller')
    r = d.apply('apply_credit', {'product': 'online', 'amount': 5000}, rd, log, 1, 'm')
    assert [(w['field'], w['op']) for w in r.writes] == [('credit_applications', 'append'), ('credit_amounts', 'set')]
    assert len(r.rows) == 2 == len(log.rows) and r.minutes == C['credit_apply']
    m, rm = _draft('merch'), _day('merch')
    r = m.apply('set_price', {'tid': 't', 'price': 1.0, 'ship_fee': 2.0}, rm, log, 1, 'm')
    assert [row['field'] for row in r.rows] == ['prices', 'shipfees']


def test_withdraw_rules():
    d, rd = _draft(), _day()
    for q in (1, 2, 3):
        d.apply('place_po', {'quote_id': q, 'qty': 1}, rd)
    r = d.withdraw('purchase_orders', 2, rd)
    assert [p.quote_id for p in d.action.purchase_orders] == [1, 3]
    assert r.split('\n')[1].startswith('已撤回草案：purchase_orders 第 2 条 PurchaseOrder(quote_id=2')
    assert r.split('\n')[2] == '今天草案里的 purchase_orders 现有 2 条。'
    for field, index in (('purchase_orders', 3), ('purchase_orders', 0), ('po_amendments', 1),
                         ('list_items', 1), ('nothing', 1)):
        bad = d.withdraw(field, index, rd)
        assert isinstance(bad, Refused) and bad.reason == 'bad_args' and bad.minutes == 2.0, (field, index)
    assert len(d.action.purchase_orders) == 2
    rd.charge_raw('x', rd.left() - 1.0)
    ex = d.withdraw('purchase_orders', 1, rd)
    assert ex.reason == 'day_exhausted' and rd.refused['free'] == 1 and len(d.action.purchase_orders) == 2


def test_returned_texts_are_neutral():
    texts = []
    d, rd = _draft(), _day()
    texts.append(d.apply('place_po', {'quote_id': 1, 'qty': 1}, rd))
    texts.append(d.apply('amend_po', {'po_id': 1, 'qty': 2}, rd))
    texts.append(d.apply('amend_po', {'po_id': 1, 'qty': 3}, rd))
    texts.append(d.withdraw('purchase_orders', 1, rd))
    texts.append(d.withdraw('purchase_orders', 5, rd).text)
    c, rc = _draft('controller'), _day('controller')
    texts.append(c.apply('prepay', {'product': 'card', 'amount': NAN}, rc).text)
    for s in texts:
        assert MINUTES_RE.match(s.split('\n')[0]), s
        assert not [w for w in BANNED if w in s], s


def test_draft_is_deepcopyable():
    d, rd = _draft(), _day()
    r = d.apply('place_po', {'quote_id': 1, 'qty': 1}, rd)
    d2 = copy.deepcopy(d)
    assert d2.action == d.action and d2.action is not d.action
    r2 = copy.deepcopy(r)
    assert r2 == r and r2.writes == r.writes and isinstance(r2, A.Written)
