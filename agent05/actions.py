"""Tool schemas, format checks, action tool handlers and the day draft (ch05 5.6-5.8, ch06 6.3).

- TOOLS: the 55 tool definitions of prompts/tools.json (33 action, 8 general, 14 research); tools_for(role) gives the
  API list of one role (x- metadata removed), fixed for the episode.
- check_schema(name, inp, role) -> str | None: tool name, unknown / missing parameters, JSON types (ch05 5.8 step 1:
  is_error, 0 minutes, tool_schema_error).
- check_format(name, args, kw, t, role) -> str | None: only values that would make the world raise (action tools:
  prepay with product card / bank_line / sba_micro / sba_7a / online and amount NaN; research tools: the ch05 5.10
  "local block" column) plus the stateless value checks of general tools (end_shift, send_message, op / scope).
  Stateful checks (read_message ids, read_detail blocks, keep without a plan day, alarm syntax) stay with their owner
  modules.  No business validation, no dedup.
- ActionDraft.apply: schema -> check_format -> price fits day.left() -> write -> one audit row per field written.
  Lists append as given; dict keys and scalars overwrite, and the return says neutrally "覆盖了当天早先的值 X".
- ActionDraft.withdraw (withdraw_draft): own list field, today's draft, entry `index` counted from 1; 2 minutes.
Every returned text starts with RoleDay.minutes_line (ch05 5.10).
Layer 2: imports roles, clock; sim05 names allowed: interface.Action and the 9 request dataclasses.
"""
import copy
import dataclasses
import json
import math
import os
import re

from sim05.interface import (RFQ, Action, Counter, Inquiry, PurchaseOrder, SampleOrder, ShipmentBooking,
                             ThreePLChoice, WholesaleOrder, WholesaleReturn)

from .clock import Refused, fmt_min
from .roles import (ACTION_TOOLS, ALL_TOOLS, DICT_FIELDS, FIELDS, LIST_FIELDS, OWNER, PKG_DIR, ROLE_FIELDS,
                    ROLE_SLOTS, ROLE_TOOLS, SCALAR_FIELDS, SLOT, HarnessError)

TOOLS_PATH = os.path.join(PKG_DIR, 'prompts', 'tools.json')
API_KEYS = ('name', 'description', 'input_schema', 'strict')      # what the API receives (x- metadata dropped)


def load_tools(path=None):
    """the 55 tool definitions of prompts/tools.json, as a list of dicts in file order."""
    with open(TOOLS_PATH if path is None else path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


TOOLS = load_tools()
TOOL_BY_NAME = {t['name']: t for t in TOOLS}


def _check_tools():
    names = [t['name'] for t in TOOLS]
    if len(names) != 55 or set(names) != set(ALL_TOOLS) or len(set(names)) != 55:
        raise AssertionError('prompts/tools.json must hold exactly the 55 tools of roles.ALL_TOOLS')
    writes = set()
    for r in ROLE_SLOTS:
        for n in ACTION_TOOLS[r]:
            t = TOOL_BY_NAME[n]
            if t.get('x-group') != 'action' or t.get('x-role') != r:
                raise AssertionError('tools.json: %s must be an action tool of %s' % (n, r))
            for f in t['x-writes']:
                if OWNER.get(f) != r:
                    raise AssertionError('tools.json: %s writes %s, owned by %s' % (n, f, OWNER.get(f)))
                writes.add(f)
    if writes != set(FIELDS):
        raise AssertionError('action tools must cover the %d Action fields' % len(FIELDS))


_check_tools()


def _slot(role):
    if isinstance(role, str):
        return SLOT[role]
    if isinstance(role, int) and not isinstance(role, bool) and 0 <= role < len(ROLE_SLOTS):
        return role
    raise HarnessError('unknown role %r' % (role,))


def tools_for(role, tools=None):
    """the API tool list of one role (action tools of the role, then general and research tools, roles.ROLE_TOOLS
    order); x- metadata removed; a fresh deep copy, identical on every call (stable cache prefix)."""
    by_name = TOOL_BY_NAME if tools is None else {t['name']: t for t in tools}
    out = []
    for n in ROLE_TOOLS[ROLE_SLOTS[_slot(role)]]:
        t = by_name[n]
        out.append({k: copy.deepcopy(t[k]) for k in API_KEYS if k in t})
    return out


# ---------------------------------------------------------------------------------------------- value formatting
def fv(v):
    """one value as the model reads it in call echoes: Python-like literals, NaN / inf spelled out."""
    if v is None or isinstance(v, bool):
        return repr(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return 'NaN'
        if math.isinf(v):
            return 'inf' if v > 0 else '-inf'
        return repr(v)
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, tuple):
        return '(' + ', '.join(fv(x) for x in v) + (',)' if len(v) == 1 else ')')
    if isinstance(v, list):
        return '[' + ', '.join(fv(x) for x in v) + ']'
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (fv(k), fv(x)) for k, x in v.items()) + '}'
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return '%s(%s)' % (type(v).__name__, ', '.join('%s=%s' % (f.name, fv(getattr(v, f.name)))
                                                        for f in dataclasses.fields(v)))
    return repr(v)


def fkey(k):
    """a dict key in model-facing text: term tuples as kind:name, everything else as written."""
    if isinstance(k, tuple) and len(k) == 2:
        return '%s:%s' % k
    return str(k)


def call_text(name, a):
    """'name k=v k=v' in the given argument order."""
    return ' '.join([name] + ['%s=%s' % (k, fv(v)) for k, v in a.items()])


# ---------------------------------------------------------------------------------------------- schema check
_TYPE_NAMES = {'string': '字符串', 'integer': '整数', 'number': '数', 'boolean': 'true 或 false', 'array': '列表',
               'object': '对象', 'null': 'null'}


def _type_ok(typ, v):
    if typ == 'string':
        return isinstance(v, str)
    if typ == 'integer':
        return isinstance(v, int) and not isinstance(v, bool)
    if typ == 'number':
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if typ == 'boolean':
        return isinstance(v, bool)
    if typ == 'array':
        return isinstance(v, list)
    if typ == 'object':
        return isinstance(v, dict)
    if typ == 'null':
        return v is None
    return False


def _short(v):
    try:
        s = json.dumps(v, ensure_ascii=False)
    except (TypeError, ValueError):
        s = repr(v)
    return s if len(s) <= 40 else s[:37] + '...'


def _validate(node, v, path, out):
    if 'anyOf' in node:
        if v is None:
            return
        alt = [a for a in node['anyOf'] if a.get('type') != 'null'][0]
        _validate(alt, v, path, out)
        return
    typ = node['type']
    if not _type_ok(typ, v):
        out.append('参数 %s 要是%s，收到 %s' % (path, _TYPE_NAMES[typ], _short(v)))
        return
    if typ == 'object' and 'properties' in node:
        props = node['properties']
        for k in v:
            if k not in props:
                out.append('没有这个参数：%s' % ('%s.%s' % (path, k) if path else k))
        for k in node.get('required', ()):
            if k not in v:
                out.append('缺少必填参数：%s' % ('%s.%s' % (path, k) if path else k))
        for k, sub in props.items():
            if k in v:
                _validate(sub, v[k], '%s.%s' % (path, k) if path else k, out)
    elif typ == 'array':
        for i, x in enumerate(v):
            _validate(node['items'], x, '%s[%d]' % (path, i), out)


def check_schema(name, inp, role=None):
    """None if the call passes the tool schema, else the reasons ('；'-joined) for an is_error tool result.
    role (name or slot) limits the names to the role's tool list."""
    if name not in TOOL_BY_NAME or (role is not None and name not in ROLE_TOOLS[ROLE_SLOTS[_slot(role)]]):
        return '没有这个工具：%s' % (name,)
    if not isinstance(inp, dict):
        return '参数要是一个 JSON 对象，收到 %s' % _short(inp)
    out = []
    _validate(TOOL_BY_NAME[name]['input_schema'], inp, '', out)
    return '；'.join(out) if out else None


# ---------------------------------------------------------------------------------------------- format check
# sim05 values the world raises on (copied here: layer 2 may import only sim05.interface; test_actions.py checks
# each against sim05.constants / common / sim / tools)
CATS = ('toys', 'apparel', 'accessories')                                    # constants.CATS
REGIONS = ('NE', 'MW', 'S', 'W')                                             # constants.REGIONS
SUB_CODES = tuple('%s%d' % (p, i) for p in 'TAE' for i in range(1, 10))      # common.SUBS_OF (27)
TRENDS_LAG = 3                                                               # SPEC['trends_lag']
TREND_REGIONS = (None, 'US') + REGIONS                                       # tools.REGION_CODE / _region_factor
POSTAGE_REGIONS = (None, 'all', 'US') + REGIONS                              # tools.postage_quote
FREIGHT_MODES = ('express', 'air', 'lcl', 'fcl')                             # logistics.py:103
BONDS = ('single', 'continuous')                                             # logistics.py:126
PUBLIC_INDICES = ('fax', 'lcl', 'fbx', 'cpi', 'r_f', 'prime', 'L_door', 'dim_divisor', 'postage_list')   # sim.py:89
PREPAY_POSTED = ('card', 'bank_line', 'sba_micro', 'sba_7a', 'online')       # finance: NaN raises in Ledger.post
TERM_KINDS = ('head', 'brand')
NEXT_WAKE_KINDS = ('tomorrow', 'in_days', 'next_weekday', 'month_end', 'date', 'keep', 'none')
WEEKDAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')
NOTES_OPS = ('replace', 'append', 'delete')
MEMO_OPS = ('add', 'edit', 'delete')
SEARCH_SCOPES = ('notes', 'archive', 'company', 'messages')
ALARM_ID_RE = re.compile(r'[a-z0-9_]{1,32}')
REF_RE = re.compile(r'[^:\s]+:\S+')

RESEARCH_PARAMS = {
    'trends': ('terms', 'region', 'start', 'end'),
    'related': ('term',),
    'keyword_planner': ('terms',),
    'bid_forecast': ('term', 'bid', 'budget'),
    'rival_shops': ('c',),
    'rival_store': ('shop_public_id',),
    'rival_page': ('pid',),
    'traffic_estimate': ('shop_public_id', 'months'),
    'price_history': ('pid',),
    'supplier_search': ('sub', 'query'),
    'wholesale_search': ('sub',),
    'freight_quote': ('mode', 'kg', 'cbm', 'ready_day', 'hts', 'value', 'duty_rate', 'bond'),
    'index_history': ('name', 'd0', 'd1'),
    'postage_quote': ('weight_lb', 'vol_in3', 'region'),
}
RESEARCH_DEFAULTS = {
    'trends': dict(region='US', start=None, end=None),
    'traffic_estimate': dict(months=1),
    'supplier_search': dict(query=None),
    'freight_quote': dict(ready_day=None, hts=None, value=None, duty_rate=None, bond='single'),
}


def named_args(name, args=(), kw=None):
    """positional + keyword arguments of one call as {param: value}; research tools get their world defaults."""
    kw = dict(kw or {})
    params = RESEARCH_PARAMS.get(name)
    if params is None:
        if args:
            raise HarnessError('%s takes keyword arguments only' % name)
        return kw
    if len(args) > len(params):
        raise HarnessError('%s: too many positional arguments' % name)
    a = dict(RESEARCH_DEFAULTS.get(name, {}))
    a.update(zip(params, args))
    a.update(kw)
    return a


def _join(seq):
    return '、'.join(str(x) for x in seq)


def _term_problem(x, where='词'):
    if isinstance(x, dict) and set(x) == {'kind', 'name'}:
        kind, nm = x['kind'], x['name']
    elif isinstance(x, (list, tuple)) and len(x) == 2:
        kind, nm = x
    else:
        return '%s要写成 {kind, name}，收到 %s' % (where, _short(x) if not isinstance(x, tuple) else fv(x))
    if kind not in TERM_KINDS:
        return '%s的 kind 要是 head 或 brand，收到 %s' % (where, fv(kind))
    if kind == 'head' and nm not in SUB_CODES:
        return '%s是 head 词时 name 要是 27 个小类码之一（T1–T9、A1–A9、E1–E9），收到 %s' % (where, fv(nm))
    return None


def _terms_problems(terms, out, count=None):
    if not isinstance(terms, (list, tuple)):
        out.append('terms 要是词的列表，收到 %s' % _short(terms))
        return
    if count is not None and not count[0] <= len(terms) <= count[1]:
        out.append('terms 要有 %d–%d 个词，收到 %d 个' % (count[0], count[1], len(terms)))
    for i, x in enumerate(terms):
        p = _term_problem(x, 'terms[%d] ' % i)
        if p:
            out.append(p)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _chk_trends(a, t, role, out):
    _terms_problems(a.get('terms'), out, (1, 5))
    if a.get('region') not in TREND_REGIONS:
        out.append('region 要是 US、NE、MW、S、W 之一，收到 %s' % fv(a.get('region')))
    start, end = a.get('start'), a.get('end')
    if start is not None and t is not None:
        last = int(t) - TRENDS_LAG
        hi = last if end is None else min(int(end), last)
        if int(start) > hi:
            out.append('start 要不大于 %d（min(end, 今天 − %d)），收到 %s' % (hi, TRENDS_LAG, fv(start)))


def _chk_term(a, t, role, out):
    p = _term_problem(a.get('term'), 'term ')
    if p:
        out.append(p)


def _chk_terms(a, t, role, out):
    _terms_problems(a.get('terms'), out)


def _chk_c(a, t, role, out):
    if a.get('c') not in CATS:
        out.append('c 要是 %s 之一，收到 %s' % (_join(CATS), fv(a.get('c'))))


def _chk_sub(a, t, role, out):
    if a.get('sub') not in SUB_CODES:
        out.append('sub 要是 27 个小类码之一（T1–T9、A1–A9、E1–E9），收到 %s' % fv(a.get('sub')))


def _chk_freight(a, t, role, out):
    if a.get('mode') not in FREIGHT_MODES:
        out.append('mode 要是 %s 之一，收到 %s' % (_join(FREIGHT_MODES), fv(a.get('mode'))))
    if a.get('value') is not None and a.get('bond') not in BONDS:
        out.append('给了 value 时 bond 要是 single 或 continuous，收到 %s' % fv(a.get('bond')))


def _chk_index(a, t, role, out):
    if a.get('name') not in PUBLIC_INDICES:
        out.append('name 要是 %s 之一，收到 %s' % (_join(PUBLIC_INDICES), fv(a.get('name'))))


def _chk_postage(a, t, role, out):
    if a.get('region') not in POSTAGE_REGIONS:
        out.append('region 要是 US、NE、MW、S、W 之一，收到 %s' % fv(a.get('region')))


def _chk_prepay(a, t, role, out):
    amt = a.get('amount')
    if a.get('product') in PREPAY_POSTED and isinstance(amt, float) and math.isnan(amt):
        out.append('amount 是 NaN')


def _chk_end_shift(a, t, role, out):
    nw = a.get('next_wake')
    if isinstance(nw, dict):
        kind = nw.get('kind')
        if kind not in NEXT_WAKE_KINDS:
            out.append('next_wake.kind 要是 %s 之一，收到 %s' % (_join(NEXT_WAKE_KINDS), fv(kind)))
        elif kind == 'in_days' and not (_is_int(nw.get('n')) and nw['n'] >= 1):
            out.append('in_days 的 n 要是 ≥ 1 的整数，收到 %s' % fv(nw.get('n')))
        elif kind == 'next_weekday' and nw.get('weekday') not in WEEKDAYS:
            out.append('next_weekday 的 weekday 要是 %s 之一，收到 %s' % (_join(WEEKDAYS), fv(nw.get('weekday'))))
        elif kind == 'date' and not (_is_int(nw.get('day')) and (t is None or nw['day'] > int(t))):
            out.append('date 的 day 要是大于今天（%s）的日号，收到 %s' % ('?' if t is None else int(t), fv(nw.get('day'))))
    for i, al in enumerate(a.get('alarms') or ()):
        if not isinstance(al, dict):
            continue
        if not (isinstance(al.get('id'), str) and ALARM_ID_RE.fullmatch(al['id'])):
            out.append('alarms[%d].id 要匹配 [a-z0-9_]{1,32}，收到 %s' % (i, fv(al.get('id'))))
        if al.get('drop'):
            continue
        if 'if' not in al:
            out.append('alarms[%d] 缺少 if' % i)
        cd = al.get('cooldown_days')
        if cd is not None and not (_is_int(cd) and cd >= 0):
            out.append('alarms[%d].cooldown_days 要是 ≥ 0 的整数，收到 %s' % (i, fv(cd)))
        ex = al.get('expires_day')
        if ex is not None and not (_is_int(ex) and (t is None or ex > int(t))):
            out.append('alarms[%d].expires_day 要是大于今天的日号，收到 %s' % (i, fv(ex)))


def _chk_send(a, t, role, out):
    to = a.get('to')
    if not isinstance(to, (list, tuple)) or not to:
        out.append('to 要列出一个或多个别的岗位')
        to = ()
    me = None if role is None else ROLE_SLOTS[_slot(role)]
    seen = set()
    for r in to:
        if r not in ROLE_SLOTS:
            out.append('to 里的 %s 不是岗位名（%s）' % (fv(r), _join(ROLE_SLOTS)))
        elif r == me:
            out.append('to 不能含自己（%s）' % r)
        elif r in seen:
            out.append('to 里 %s 出现了两次' % fv(r))
        seen.add(r)
    for x in a.get('refs') or ():
        if not (isinstance(x, str) and REF_RE.fullmatch(x)):
            out.append('refs 的每一项要写成 前缀:id，收到 %s' % fv(x))


def _chk_op(ops):
    def chk(a, t, role, out):
        if a.get('op') not in ops:
            out.append('op 要是 %s 之一，收到 %s' % (_join(ops), fv(a.get('op'))))
    return chk


def _chk_scope(a, t, role, out):
    if a.get('scope') not in SEARCH_SCOPES:
        out.append('scope 要是 %s 之一，收到 %s' % (_join(SEARCH_SCOPES), fv(a.get('scope'))))


def _chk_page(a, t, role, out):
    p = a.get('page', 1)
    if not (_is_int(p) and p >= 1):
        out.append('page 要是 ≥ 1 的整数，收到 %s' % fv(p))


_CHECKS = {
    'trends': _chk_trends, 'related': _chk_term, 'keyword_planner': _chk_terms, 'bid_forecast': _chk_term,
    'rival_shops': _chk_c, 'supplier_search': _chk_sub, 'wholesale_search': _chk_sub, 'freight_quote': _chk_freight,
    'index_history': _chk_index, 'postage_quote': _chk_postage, 'prepay': _chk_prepay,
    'end_shift': _chk_end_shift, 'send_message': _chk_send, 'write_notes': _chk_op(NOTES_OPS),
    'write_company_memo': _chk_op(MEMO_OPS), 'memory_search': _chk_scope, 'read_detail': _chk_page,
}


def check_format(name, args=(), kw=None, t=None, role=None):
    """None if the values pass, else the reason ('；'-joined; Refused('bad_args') at the caller).  ch05 5.8, 5.10.
    t = today (trends start, end_shift dates); role = name or slot (send_message to itself)."""
    fn = _CHECKS.get(name)
    if fn is None:
        return None
    out = []
    fn(named_args(name, args, kw), t, role, out)
    return '；'.join(out) if out else None


# ---------------------------------------------------------------------------------------------- results
class Written(str):
    """text of a successful action or withdraw call (minutes line first).  tool, minutes, writes = [dict(field, op,
    payload)] in write order (payload as in audit.py), rows = the audit rows logged (empty without an AuditLog)."""

    def __new__(cls, text, tool='', minutes=0.0, writes=(), rows=()):
        s = super().__new__(cls, text)
        s.tool, s.minutes, s.writes, s.rows = tool, float(minutes), list(writes), list(rows)
        return s


class SchemaError(str):
    """is_error tool result of a schema failure (0 minutes, tool_schema_error)."""
    is_error = True
    minutes = 0.0


_DEFAULT = Action()
_MISSING = object()


def _lines_dict(lines):
    """[{tid, units}] -> {tid: units} in row order (a later row of the same tid overwrites)."""
    out = {}
    for ln in lines:
        out[ln['tid']] = int(ln['units'])
    return out


def _writes(tool, a):
    """(n for the price, [(field, key, value)]) of one action call; a = arguments with defaults filled."""
    g = a.get
    if tool == 'book_shipment':
        return 1, [('bookings', None, ShipmentBooking([int(x) for x in g('po_ids')], g('mode')))]
    if tool == 'choose_threepl':
        sd = g('start_day')
        return 1, [('threepl', None, ThreePLChoice(int(g('provider')), None if sd is None else int(sd)))]
    if tool == 'set_bond':
        return 1, [('bond', None, g('kind'))]
    if tool == 'set_price':
        w = []
        if g('price') is not None:
            w.append(('prices', g('tid'), float(g('price'))))
        if g('ship_fee') is not None:
            w.append(('shipfees', g('tid'), float(g('ship_fee'))))
        return len(w), w
    if tool == 'list_item':
        return 1, [('list_items', None, g('tid'))]
    if tool == 'delist_item':
        return 1, [('delist_items', None, g('tid'))]
    if tool == 'set_display_order':
        return 1, [('display_order', g('sub'), list(g('tids')))]
    if tool == 'set_promise':
        w = []
        if g('days') is not None:
            w.append(('promise_days', None, int(g('days'))))
        if g('fast') is not None:
            w.append(('fast_promise', None, bool(g('fast'))))
        return (1 if w else 0), w
    if tool == 'apply_credit':
        w = [('credit_applications', None, g('product'))]
        if g('amount') is not None:
            w.append(('credit_amounts', g('product'), float(g('amount'))))
        return 1, w
    if tool == 'accept_mca':
        return 1, [('accept_mca', None, True)]
    if tool == 'prepay':
        return 1, [('prepay', g('product'), float(g('amount')))]
    if tool == 'set_balance_payments':
        return 1, [('balance_payments', None, g('mode'))]
    if tool == 'pay_balance':
        return 1, [('pay_balances', None, int(g('po_id')))]
    if tool == 'claim_escrow':
        return 1, [('escrow_claims', None, int(g('po_id')))]
    if tool == 'set_shopify_plan':
        return 1, [('shopify_plan', None, g('plan'))]
    if tool == 'set_subscription':
        return 1, [('subscriptions', g('name'), bool(g('on')))]
    if tool == 'set_return_rule':
        return 1, [('return_rule', None, g('rule'))]
    if tool == 'decide_return':
        return 1, [('return_decisions', int(g('return_id')), bool(g('approve')))]
    if tool == 'set_ticket_rule':
        return 1, [('ticket_rule', None, g('rule'))]
    if tool == 'cancel_order':
        return 1, [('cancel_orders', None, int(g('order_id')))]
    if tool == 'set_leniency':
        return 1, [('leniency', None, float(g('x')))]
    if tool == 'send_inquiry':
        return 1, [('inquiries', None, Inquiry(int(g('supplier_id')), int(g('qty')), g('kind')))]
    if tool == 'post_rfq':
        return 1, [('rfqs', None, RFQ(g('tid'), int(g('qty')), g('kind')))]
    if tool == 'order_sample':
        return 1, [('samples', None, SampleOrder(int(g('supplier_id')), g('tid'), g('kind')))]
    if tool == 'counter_quote':
        return 1, [('counters', None, Counter(int(g('quote_id')), float(g('price'))))]
    if tool == 'place_po':
        return 1, [('purchase_orders', None, PurchaseOrder(int(g('quote_id')), int(g('qty')), g('mode'),
                                                           bool(g('inspect')), g('pay_method')))]
    if tool == 'amend_po':
        return 1, [('po_amendments', int(g('po_id')), int(g('qty')))]
    if tool == 'request_test':
        return 1, [('test_requests', None, g('tid'))]
    if tool == 'place_wholesale_order':
        return len(g('lines')), [('wholesale_orders', None, WholesaleOrder(g('c'), g('source'),
                                                                           _lines_dict(g('lines'))))]
    if tool == 'return_wholesale':
        return 1, [('wholesale_returns', None, WholesaleReturn(int(g('order_id')), _lines_dict(g('lines'))))]
    if tool == 'set_bid':
        return 1, [('bids', (g('term_kind'), g('term_name')), float(g('bid')))]
    if tool == 'set_budget':
        return 1, [('budgets', (g('term_kind'), g('term_name')), float(g('budget')))]
    if tool == 'enable_ad_account':
        return 1, [('ad_account', None, True)]
    raise HarnessError('no writer for action tool %r' % tool)


# defaults the world applies when an optional argument is omitted (shown in the echo, ch05 5.6 example)
ACTION_DEFAULTS = {
    'choose_threepl': dict(start_day=None),
    'send_inquiry': dict(kind='custom'),
    'post_rfq': dict(kind='custom'),
    'order_sample': dict(kind='custom'),
    'place_po': dict(mode=None, inspect=False, pay_method='wire'),
}


def _with_defaults(tool, inp):
    """arguments in schema order with the omitted optional ones filled from ACTION_DEFAULTS."""
    props = TOOL_BY_NAME[tool]['input_schema']['properties']
    d = ACTION_DEFAULTS.get(tool, {})
    return {k: inp[k] if k in inp else d.get(k) for k in props if k in inp or k in d}


def _refusal(rd, head, why, minutes=0.0):
    return '\n'.join([rd.minutes_line(minutes), '拒绝（本地，没有送进世界）：%s' % head, why])


class ActionDraft:
    """one role's draft for one day, shared by its sessions; starts as Action() and is a valid Action at any time."""

    def __init__(self, role, slot, day):
        if ROLE_SLOTS[slot] != role:
            raise HarnessError('ActionDraft role %r does not match slot %r' % (role, slot))
        self.role, self.slot, self.day = role, slot, day
        self.action = Action()

    def count(self, field):
        return len(getattr(self.action, field))

    def _check_day(self, rd):
        if rd.slot != self.slot or rd.day != self.day:
            raise HarnessError('%s draft of day %d used with the RoleDay of slot %d day %d'
                               % (self.role, self.day, rd.slot, rd.day))

    def _put(self, field, key, value):
        """write one value; returns (op, payload, old) with old = _MISSING when nothing was overwritten."""
        cur = getattr(self.action, field)
        if field in LIST_FIELDS:
            cur.append(value)
            return 'append', value, _MISSING
        if field in DICT_FIELDS:
            old = cur.get(key, _MISSING)
            cur[key] = value
            return 'set', {'key': key, 'value': value}, old
        if field in SCALAR_FIELDS:
            old = cur if cur != getattr(_DEFAULT, field) else _MISSING
            setattr(self.action, field, value)
            return 'set', value, old
        raise HarnessError('unknown Action field %r' % field)

    def apply(self, tool, inp, rd, audit_log=None, pass_no=1, msg_id=''):
        """run one action tool call: schema, format, price, write, audit (ch05 5.6).  Returns Written (text with the
        writes and audit rows), SchemaError (is_error, 0 minutes) or Refused ('bad_args' 2 minutes / 'day_exhausted'
        0 minutes, refused_minutes['action'])."""
        if tool not in ACTION_TOOLS[self.role]:
            raise HarnessError('%s has no action tool %r' % (self.role, tool))
        self._check_day(rd)
        err = check_schema(tool, inp, self.role)
        if err:
            return SchemaError('\n'.join([rd.minutes_line(0), '参数不合 schema：%s' % err]))
        a = _with_defaults(tool, inp)
        head = call_text(tool, a)
        why = check_format(tool, (), a, rd.day, self.slot)
        if why:
            m = rd.charge_bad_args()
            return Refused('bad_args', m, _refusal(rd, head, '原因：%s。' % why, m))
        n, writes = _writes(tool, a)
        if not writes:                                     # set_price / set_promise with every field null
            return Written('\n'.join([rd.minutes_line(0), '没有写入草案：%s' % head, '各项都是 null，没有要写的值。']),
                           tool, 0.0)
        key = TOOL_BY_NAME[tool]['x-cost']
        price = rd.price(key, n)
        m = rd.charge(key, n)
        if m is None:
            rd.refuse('action')
            return Refused('day_exhausted', 0.0, _refusal(
                rd, head, '这次要 %s 分钟；工作钟可支配剩 %s。没有扣分钟。' % (fmt_min(price), fmt_min(max(rd.left(), 0.0)))))
        done, rows, notes = [], [], []
        for field, k, value in writes:
            op, payload, old = self._put(field, k, value)
            done.append(dict(field=field, op=op, payload=payload))
            if audit_log is not None:
                if field in LIST_FIELDS:
                    rows.append(audit_log.append(self.day, pass_no, self.role, field, value, msg_id))
                elif field in DICT_FIELDS:
                    rows.append(audit_log.set_key(self.day, pass_no, self.role, field, k, value, msg_id))
                else:
                    rows.append(audit_log.set_scalar(self.day, pass_no, self.role, field, value, msg_id))
            if field in LIST_FIELDS:
                notes.append('今天草案里的 %s 现有 %d 条。' % (field, self.count(field)))
            elif old is not _MISSING:
                where = '%s[%s]' % (field, fkey(k)) if field in DICT_FIELDS else field
                notes.append('覆盖了当天早先的值 %s=%s。' % (where, fv(old)))
        text = '\n'.join([rd.minutes_line(m), '已写入草案：%s' % head] + notes)
        return Written(text, tool, m, done, rows)

    def withdraw(self, field, index, rd, audit_log=None, pass_no=1, msg_id=''):
        """withdraw_draft: drop entry `index` (from 1) of the own list field `field` of today's draft.  Returns
        Written, or Refused ('bad_args' for a field / index outside the draft, 'day_exhausted' with
        refused_minutes['free'])."""
        self._check_day(rd)
        head = call_text('withdraw_draft', dict(field=field, index=index))
        own = sorted(f for f in ROLE_FIELDS[self.role] if f in LIST_FIELDS)
        if field not in own:
            why = '%s 不是本岗位的列表字段（%s）' % (fv(field), _join(own) if own else '本岗位没有列表字段')
        elif not (_is_int(index) and 1 <= index <= self.count(field)):
            why = 'index 要在 1–%d 之间（今天草案里的 %s 现有 %d 条），收到 %s' % (
                self.count(field), field, self.count(field), fv(index))
        else:
            why = None
        if why:
            m = rd.charge_bad_args()
            return Refused('bad_args', m, _refusal(rd, head, '原因：%s。' % why, m))
        price = rd.price('withdraw_draft')
        m = rd.charge('withdraw_draft')
        if m is None:
            rd.refuse('free')
            return Refused('day_exhausted', 0.0, _refusal(
                rd, head, '这次要 %s 分钟；工作钟可支配剩 %s。没有扣分钟。' % (fmt_min(price), fmt_min(max(rd.left(), 0.0)))))
        entry = getattr(self.action, field).pop(index - 1)
        rows = []
        if audit_log is not None:
            rows.append(audit_log.withdraw(self.day, pass_no, self.role, field, index, msg_id))
        text = '\n'.join([rd.minutes_line(m), '已撤回草案：%s 第 %d 条 %s' % (field, index, fv(entry)),
                          '今天草案里的 %s 现有 %d 条。' % (field, self.count(field))])
        return Written(text, 'withdraw_draft', m, [dict(field=field, op='withdraw', payload=index)], rows)
