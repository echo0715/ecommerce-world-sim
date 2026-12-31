"""Observation slices, tapes, token estimate, rendering and read_detail (ch05 5.1-5.5, 5.7).

- ROLE_VIEW[role]: explicit path list per role.  agent05solo: one role 'solo', whose view is the union of agent05's
  seven role views (AREA_VIEW, the ch05 5.1 table verbatim): union_view() merges them atom by atom in first-appearance
  order over the slots ops, merch, controller, gm, cs, sourcing, growth; duplicates are dropped, the columns of one
  '[*]' table are united (first-appearance order), and a whole block subsumes '[*]' columns of the same block and
  paths below it (it takes the earliest position of what it subsumes).  obs_doc(obs, role)
  -> plain JSON-ready dict built only from those paths (no generic walker over the observation).  Path syntax:
  'a.b' key, 'a.{x,y}' these sub-keys, 'a[*]' every row (dict entry or list item), 'a[*].{x,y}' these columns of each
  row, 'a[<key>]' one row.  Term keys are written 'head/T1' ('head:T1' is read too).
- OBS_BLOCKS: the explicit table of the whole observation (two levels; no latent names, no research results, no
  tools, no events), checked complete against real observations of world 39 (B0, days 150 and 399).  read_detail
  outside the role view and the alarm whitelist use it; full_doc(obs) gives all of it as plain data.
- DailyTape / EventTape (ch05 5.3): what a role could see while asleep: the scalars of its view (lists and variable-key
  dicts as counts; id tables and the world's daily arrays not recorded), its routed events, flag flips, and the events
  its event alarms matched (EventTape.record(t, routed, flips, hits={role: [events]}, events=obs.events); an event
  both routed to the role and matched is listed once).  No cap on entries; each is listed once on the first page of
  one briefing (entries past merged_rows stay pending until a briefing lists them).
- est_tokens(s): offline estimate, CJK x 1.1 + other / 3.7 (ch05 5.4).
- render(slot, t, pass_no, ctx) -> the first user message of a session: handoff line, header, events, series, the
  role's blocks in ROLE_VIEW order, alarms (each alarm in force with today's result from ctx.alarm_view, then the hit
  keys / matched events per alarm), memo delta, notes (agent05solo: no inbox block, there are no messages).  Neutral sort keys (names ascending, ids or dates newest
  first), every table capped at table_rows rows (events, series and the alarm list, which merge agent05's seven
  roles' blocks of that name: merged_rows = 7 x table_rows; block_rows) with the count of omitted rows and a
  read_detail entry.  Pure: the same inputs give the same string.  render(..., reduced=...) is the reduced briefing
  wake.py sends when the full one does not fit the context limit (notes, and at level 2 the memo delta, as size
  lines and read_detail pages).
  after_render(slot, t, ctx) does the bookkeeping (events rendered, inbox messages shown in full marked read); wake.py
  calls it once the briefing has gone to the model.
- read_detail(slot, block, page, ctx) -> (text, priced): 0 minutes (priced False) for what the role already holds
  (its blocks and view paths, 'events', 'series', 'alarms', 'alarms.<id>', its research results 'r-<day>-<slot>-<n>'
  and memory_search results 'ms-<day>-<slot>-<n>'); priced True (read_detail minutes per page) for observation blocks
  outside its view.  Raises ValueError(reason) for an unknown block or page (bad_args).
Layer 1: imports roles only (rng not needed); no sim05.
"""
import dataclasses
import json
import math
import re
from collections import namedtuple

import numpy as np

from .roles import AREAS, LATENT_NAMES, P, RESEARCH_POOL_MIN, ROLE, ROLE_SLOTS, SLOT, HarnessError

# ----------------------------------------------------------------------------------------------- view table (ch05 5.1)
OBS_TOP = ('calendar', 'public', 'today', 'books', 'shop', 'sales', 'ads', 'supply', 'finance')

HEADER_VIEW = (
    'calendar.{day,weekday,month,year,business_day,holiday}',
    'books.{cash,liquidity}',
    'shop.{store_open,account_closed,suspended}',
    'shop.threepl.status',
)
_ITEM = '{p,shipfee,P,sub,list_day,on_hand,in_transit_A,in_transit_B,waitlist,hidden}'
_ITEM_SOURCING = '{on_hand,in_transit_A,in_transit_B,waitlist,lots}'
_BOOKS = 'books.{cash,liquidity,revolving_available,loans,processor_balance,reserve,payouts,bills,overdue,pl,ledger,' \
         'net_income,cash_out_60d}'
_FINANCE = 'finance.{applications,mca_offer,credit,processor,plan,subscriptions,suspended,trailing,bond,' \
           'formal_entries_12m,bankrupt_day}'

# agent05's seven role views verbatim (ch05 5.1 table): the source of the solo view
AREA_VIEW = {
    'ops': HEADER_VIEW + (
        'supply.pos[*].{po_id,tid,supplier_id,qty,stage,ready_day,eta,eta_window,mode,shipment_id,inspect}',
        'supply.ready_goods',
        'supply.shipments[*].{shipment_id,po_ids,mode,book_day,eta,eta_window,freight,kg,cbm,status}',
        'supply.entries[*].{entry_id,kind,value,duty,fees,mode,po_ids}',
        'shop.bond',
        'finance.formal_entries_12m',
        'shop.threepl.{provider,live_day}',
        'shop.threepl.view.{stock,held,lots,backlog,month_to_date,bills,suspended,quote}',
        'shop.unshipped_orders',
        'public.threepl_quotes',
        'today.indices.{fax,lcl,fbx}',
        'today.dim_divisor',
        'today.usps_list',
        'today.tariff_extra',
    ),
    'merch': HEADER_VIEW + (
        'shop.listed[*].' + _ITEM,
        'shop.inventory[*].' + _ITEM,
        'shop.display_order',
        'shop.promise_days',
        'shop.fast_promise',
        'sales.units[*]',
        'sales.orders[*]',
        'sales.revenue[*]',
        'sales.{revenue_total,orders_total,repeat_orders,customers_total,reviews}',
        'supply.tests[*].{status,valid_until}',
        'public.category_stats',
        'public.constants.{price_cap_mult,promise_range}',
        'today.indices.cpi',
    ),
    'controller': HEADER_VIEW + (
        _BOOKS,
        _FINANCE,
        'supply.pos[*].{po_id,tid,stage,fob,deposit_paid,balance_paid,balance_due}',
        'supply.{balance_payments,escrow_claims,wholesale_accounts}',
        'shop.plan',
        'shop.subscriptions',
        'public.{shopify_plans,credit_menu,subscription_prices}',
        'today.indices.{r_f,prime}',
    ),
    'gm': HEADER_VIEW + (
        _BOOKS,
        _FINANCE,
        'sales.{days,revenue_total,orders_total,repeat_orders,customers_total,totals}',
    ),
    'cs': HEADER_VIEW + (
        'sales.returns',
        'sales.open_returns',
        'sales.tickets',
        'sales.reviews',
        'sales.{return_rule,ticket_rule,leniency,totals}',
        'shop.promise_days',
        'shop.unshipped_orders',
        'public.category_stats[*].{ret,u_nr}',
        'public.constants.return_window_W_days',
    ),
    'sourcing': HEADER_VIEW + (
        'supply.quotes[*].{quote_id,supplier_id,tid,kind,tiers,valid_until,counters_used,via}',
        'supply.inquiries',
        'supply.rfqs.{month_count,limit,recent}',
        'supply.negotiations[*].{counters_30d,refused_until}',
        'supply.samples[*].{sample_id,supplier_id,tid,kind,status,arrive_day}',
        'supply.tests',
        'supply.pos[*].{po_id,quote_id,supplier_id,tid,kind,qty,unit_price,stage,ready_day,eta,mode,good_units,'
        'landed_so_far}',
        'supply.wholesale_accounts[*].{terms,limit,outstanding,suspended}',
        'supply.wholesale_orders[*].{order_id,c,source,status,eta,lines,value}',
        'shop.listed[*].' + _ITEM_SOURCING,
        'shop.inventory[*].' + _ITEM_SOURCING,
        'sales.units[*]',
        'books.revolving_available',
        'today.indices.{fax,lcl,fbx}',
        'today.tariff_extra',
    ),
    'growth': HEADER_VIEW + (
        'ads[*].{bid,budget,spend,clicks,impressions,reported_orders,reported_revenue}',
        'ads.account.{payment_method,spend_30d,suspended}',
        'public.terms',
        'public.constants.bid_cap',
        'shop.listed[*].{sub,P,on_hand,hidden}',
        'sales.{revenue_total,orders_total}',
        'books.pl[*].{revenue,ads}',
    ),
}

# the whole observation, two levels (read_detail outside the view; the alarm whitelist).  Keys checked against a
# real Observation in tests; a new world field is not reachable until it is added here.
OBS_BLOCKS = (
    ('calendar',),
    ('public', 'constants'), ('public', 'threepl_quotes'), ('public', 'shopify_plans'), ('public', 'credit_menu'),
    ('public', 'subscription_prices'), ('public', 'category_stats'), ('public', 'usps'), ('public', 'terms'),
    ('today', 'indices'), ('today', 'usps_list'), ('today', 'dim_divisor'), ('today', 'tariff_extra'),
    ('books', 'cash'), ('books', 'liquidity'), ('books', 'processor_balance'), ('books', 'reserve'),
    ('books', 'loans'), ('books', 'pl'), ('books', 'ledger'), ('books', 'revolving_available'),
    ('books', 'payouts'), ('books', 'bills'), ('books', 'overdue'), ('books', 'net_income'),
    ('books', 'cash_out_60d'),
    ('shop', 'listed'), ('shop', 'inventory'), ('shop', 'display_order'), ('shop', 'promise_days'),
    ('shop', 'fast_promise'), ('shop', 'leniency'), ('shop', 'plan'), ('shop', 'subscriptions'), ('shop', 'bond'),
    ('shop', 'unshipped_orders'), ('shop', 'threepl'), ('shop', 'store_open'), ('shop', 'account_closed'),
    ('shop', 'suspended'),
    ('sales', 'days'), ('sales', 'units'), ('sales', 'orders'), ('sales', 'revenue'), ('sales', 'returns'),
    ('sales', 'reviews'), ('sales', 'tickets'), ('sales', 'customers_total'), ('sales', 'repeat_orders'),
    ('sales', 'orders_total'), ('sales', 'revenue_total'), ('sales', 'leniency'), ('sales', 'open_returns'),
    ('sales', 'return_rule'), ('sales', 'ticket_rule'), ('sales', 'totals'),
    ('ads',),
    ('supply', 'quotes'), ('supply', 'inquiries'), ('supply', 'rfqs'), ('supply', 'negotiations'),
    ('supply', 'samples'), ('supply', 'tests'), ('supply', 'pos'), ('supply', 'ready_goods'),
    ('supply', 'shipments'), ('supply', 'entries'), ('supply', 'escrow_claims'), ('supply', 'bond'),
    ('supply', 'balance_payments'), ('supply', 'formal_entries_12m'), ('supply', 'wholesale_accounts'),
    ('supply', 'wholesale_orders'),
    ('finance', 'applications'), ('finance', 'mca_offer'), ('finance', 'bond'), ('finance', 'credit'),
    ('finance', 'plan'), ('finance', 'subscriptions'), ('finance', 'processor'), ('finance', 'suspended'),
    ('finance', 'bankrupt_day'), ('finance', 'trailing'), ('finance', 'formal_entries_12m'),
)

# the world's daily arrays (numpy views [0:t+1]); '[*]' = any key
SERIES = frozenset({
    'sales.days', 'sales.revenue_total', 'sales.orders_total', 'sales.repeat_orders',
    'sales.units[*]', 'sales.orders[*]', 'sales.revenue[*]',
    'ads[*].spend', 'ads[*].clicks', 'ads[*].impressions', 'ads[*].reported_orders', 'ads[*].reported_revenue',
})
INDEX_SERIES = frozenset({'sales.days'})                # day numbers: shown as a day range, not summed
# dicts with fixed keys: the tape keeps each scalar key (other dicts and lists: their count)
FIXED_DICTS = frozenset({'finance.mca_offer', 'finance.trailing', 'finance.processor', 'finance.credit',
                         'finance.subscriptions', 'shop.subscriptions', 'sales.totals',
                         'shop.threepl.view.month_to_date', 'shop.threepl.view.quote'})
# row keys left out of '[*]' tables
EXCLUDE = {'ads': ('account',)}
# column name of the key column of dict tables
KEY_NAME = {'shop.listed': 'tid', 'shop.inventory': 'tid', 'sales.units': 'tid', 'sales.orders': 'tid',
            'sales.revenue': 'tid', 'supply.tests': 'tid', 'shop.threepl.view.stock': 'tid',
            'shop.threepl.view.held': 'tid', 'ads': 'term', 'supply.negotiations': 'supplier_id',
            'supply.wholesale_accounts': 'account', 'public.category_stats': 'c', 'public.terms': 'c',
            'books.pl': 'c', 'books.ledger': 'account', 'books.loans': 'product', 'books.overdue': 'creditor',
            'shop.suspended': 'creditor', 'finance.suspended': 'creditor', 'shop.display_order': 'sub',
            'public.shopify_plans': 'plan', 'public.credit_menu': 'product', 'public.subscription_prices': 'name',
            'today.tariff_extra': 'hts'}
# columns of tuple rows, names as in the world code (sim05/aftersales.py:509-510, 529, 286; interface.py books)
ROW_COLUMNS = {'sales.returns': ('rid', 'oid', 'pday', 'req_day', 'c', 'tid', 'amount', 'status'),
               'sales.tickets': ('day', 'oid', 'c', 'tid', 'status'),
               'sales.reviews': ('day', 'c', 'tid', 'stars'),
               'books.payouts': ('day', 'amount'),
               'books.bills': ('creditor', 'due_day', 'amount'),
               'finance.processor.payouts': ('day', 'amount')}
# list tables, newest first by this field (or tuple index); others: world order with a '#' position column
LIST_ID = {'supply.pos': 'po_id', 'supply.quotes': 'quote_id', 'supply.samples': 'sample_id',
           'supply.shipments': 'shipment_id', 'supply.entries': 'entry_id', 'supply.wholesale_orders': 'order_id',
           'supply.inquiries': 'day', 'supply.escrow_claims': 'day', 'shop.threepl.view.lots': 'lot_id',
           'shop.threepl.view.bills': 'day', 'sales.returns': 0, 'sales.tickets': 0, 'sales.reviews': 0,
           'books.payouts': 0, 'books.bills': 1}
ID_COLUMNS = frozenset({'rid', 'oid', 'tid', 'term', 'pid', 'sub'})

AREA_TITLE = {'ops': '履约与物流岗', 'merch': '选品与定价岗', 'controller': '财务岗', 'gm': '总经理岗',
              'cs': '客服售后岗', 'sourcing': '采购岗', 'growth': '广告投放岗'}     # agent05's role titles
ROLE_TITLE = {ROLE: '唯一经营岗'}
WEEKDAY_ZH = ('星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日')
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)     # 365-day calendar, = sim05/common.py (tested)
MONTH_START = tuple(sum(MONTH_DAYS[:i]) for i in range(12))
RESULT_RE = re.compile(r'(r|ms)-(-?\d+)-(\d+)-(\d+)')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')

Atom = namedtuple('Atom', 'path sel fields')        # path: keys; sel: None | '*' | row key; fields: tuple | None


def atom_name(a):
    return '.'.join(a.path)


# ----------------------------------------------------------------------------------------------- paths
def parse_path(s):
    """(keys, sel, fields) of a path string; raises ValueError for a malformed path."""
    if not isinstance(s, str) or not s.strip():
        raise ValueError('路径为空')
    s = s.strip()
    fields = None
    if s.endswith('}'):
        i = s.rfind('.{')
        if i < 0:
            raise ValueError('路径写法不对：%r' % s)
        fields = tuple(x.strip() for x in s[i + 2:-1].split(','))
        if not fields or not all(_NAME.fullmatch(f) for f in fields):
            raise ValueError('路径写法不对：%r' % s)
        s = s[:i]
    sel = None
    if '[' in s:
        i, j = s.index('['), s.find(']')
        if j < i or s.count('[') != 1 or s.count(']') != 1:
            raise ValueError('路径写法不对：%r' % s)
        sel, tail, s = s[i + 1:j].strip(), s[j + 1:], s[:i]
        if not sel:
            raise ValueError('路径写法不对：方括号里为空')
        if tail:
            if fields is not None or not tail.startswith('.') or not _NAME.fullmatch(tail[1:]):
                raise ValueError('路径写法不对：%r' % (s + '[' + sel + ']' + tail))
            fields = (tail[1:],)
    keys = tuple(s.split('.'))
    if not all(_NAME.fullmatch(k) for k in keys):
        raise ValueError('路径写法不对：%r' % s)
    return keys, sel, fields


def spec_atoms(spec):
    keys, sel, fields = parse_path(spec)
    if sel is None:
        return [Atom(keys + (f,), None, None) for f in fields] if fields else [Atom(keys, None, None)]
    return [Atom(keys, sel, fields)]


def union_view(views):
    """spec strings of the union of several views (agent05solo: AREA_VIEW in slot order), atom by atom:
    - atoms are taken in first-appearance order; an exact duplicate is dropped;
    - '[*]' atoms of the same path are one table whose columns are united in first-appearance order (all columns
      when any of them takes every column);
    - a whole atom (no selector) subsumes '[*]' atoms of its path and every atom of a longer path below it; the
      merged block sits at the earliest position of the atoms it covers.
    Each result is written back as one spec: 'a.b' for a whole atom, 'a.b[*]' or 'a.b[*].{x,y}' for a table."""
    atoms, seen = [], set()
    for view in views:
        for spec in view:
            for a in spec_atoms(spec):
                if a not in seen:
                    seen.add(a)
                    atoms.append(a)
    wholes = {a.path for a in atoms if a.sel is None}

    def cover(a):
        n = len(a.path) if a.sel is not None else len(a.path) - 1
        for k in range(1, n + 1):
            if a.path[:k] in wholes:
                return a.path[:k]
        return None

    slots, pos = {}, {}                 # merged key -> [sel, fields]; merged key -> first position
    for i, a in enumerate(atoms):
        top = cover(a)
        if top is not None:
            key = (top, None)
        elif a.sel is None:
            key = (a.path, None)
        else:
            key = (a.path, a.sel)
        pos.setdefault(key, i)
        if key[1] is None:
            slots.setdefault(key, None)
            continue
        cur = slots.get(key, ())
        if cur is None or a.fields is None:
            slots[key] = None
        else:
            slots[key] = cur + tuple(f for f in a.fields if f not in cur)
    out = []
    for key in sorted(pos, key=pos.get):
        path, sel = key
        name = '.'.join(path)
        if sel is None:
            out.append(name)
        elif slots[key] is None:
            out.append('%s[%s]' % (name, sel))
        else:
            out.append('%s[%s].{%s}' % (name, sel, ','.join(slots[key])))
    return tuple(out)


ROLE_VIEW = {ROLE: union_view(AREA_VIEW[a] for a in AREAS)}


def _view_atoms(role):
    out, seen = [], set()
    for spec in ROLE_VIEW[role]:
        for a in spec_atoms(spec):
            if a not in seen:
                seen.add(a)
                out.append(a)
    return tuple(out)


VIEW_ATOMS = {r: _view_atoms(r) for r in ROLE_SLOTS}


def _check_view():
    for r, atoms in VIEW_ATOMS.items():
        for a in atoms:
            if a.path[0] not in OBS_TOP:
                raise AssertionError('observe: %s view path %s is not in the observation' % (r, atom_name(a)))
            if not any(a.path[:len(b)] == b for b in OBS_BLOCKS):
                raise AssertionError('observe: %s view path %s is not in OBS_BLOCKS' % (r, atom_name(a)))
            for part in a.path + (a.fields or ()):
                if part in LATENT_NAMES:
                    raise AssertionError('observe: %s view path %s names a latent variable' % (r, atom_name(a)))


_check_view()


# ----------------------------------------------------------------------------------------------- values
def _is_term(x):
    return isinstance(x, tuple) and len(x) == 2 and x[0] in ('head', 'brand') and isinstance(x[1], str)


def _key(k):
    if isinstance(k, str):
        return k
    if _is_term(k):
        return '%s/%s' % k
    if isinstance(k, (bool, np.bool_)):
        return str(bool(k))
    if isinstance(k, (int, np.integer)):
        return str(int(k))
    if isinstance(k, tuple):
        return '/'.join(str(x) for x in k)
    return str(k)


def jsonify(x):
    """plain JSON-ready copy: numpy -> Python, tuples -> lists, dict keys -> str (terms 'head/T1')."""
    if x is None or isinstance(x, (bool, str, int, float)):
        return x
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {_key(k): jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if _is_term(x):
            return '%s/%s' % x
        return [jsonify(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [jsonify(v) for v in sorted(x, key=repr)]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonify(getattr(x, f.name)) for f in dataclasses.fields(x)}
    return str(x)


def _alt_keys(key):
    out = []
    for sep in ('/', ':'):
        if sep in key:
            out.append(tuple(key.split(sep, 1)))
    try:
        out.append(int(key))
    except ValueError:
        pass
    return out


def _child(node, key):
    if key in LATENT_NAMES:
        raise KeyError(key)
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for k in _alt_keys(key):
            if k in node:
                return node[k]
        raise KeyError(key)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        if key in {f.name for f in dataclasses.fields(node)}:
            return getattr(node, key)
    raise KeyError(key)


def obs_node(obs, keys):
    """raw value at `keys` in the observation; KeyError if it is not there (tools and events are never reached)."""
    if not keys or keys[0] not in OBS_TOP:
        raise KeyError(keys[0] if keys else '')
    node = getattr(obs, keys[0])
    for k in keys[1:]:
        node = _child(node, k)
    return node


def _select(v, fields):
    if fields is None:
        return jsonify(v)
    if isinstance(v, dict):
        return {f: jsonify(v.get(f)) for f in fields}
    return jsonify(v)


def _rows_value(node, name, fields):
    if isinstance(node, dict):
        ex = EXCLUDE.get(name, ())
        return {_key(k): _select(v, fields) for k, v in node.items() if k not in ex}
    if isinstance(node, (list, tuple)):
        return [_select(v, fields) for v in node]
    return jsonify(node)


def atom_value(obs, a):
    """JSON-ready value of one view atom (None when the observation does not have it)."""
    try:
        node = obs_node(obs, a.path)
    except KeyError:
        return None
    if a.sel is None:
        return jsonify(node)
    if a.sel == '*':
        return _rows_value(node, atom_name(a), a.fields)
    try:
        return {a.sel: _select(_child(node, a.sel), a.fields)}
    except KeyError:
        return None


def _put(doc, path, value):
    d = doc
    for k in path[:-1]:
        d = d.setdefault(k, {})
    old = d.get(path[-1])
    if isinstance(old, dict) and isinstance(value, dict):
        old.update(value)
    else:
        d[path[-1]] = value


def obs_doc(obs, role, events=None):
    """values of ROLE_VIEW[role] from obs (tools never read), as plain JSON-ready data.  `events`: optional list of
    the events routed to the role today (inbox.ingest), stored under 'events'."""
    doc = {}
    for a in VIEW_ATOMS[role]:
        _put(doc, a.path, atom_value(obs, a))
    if events is not None:
        doc['events'] = jsonify(list(events))
    return doc


def full_doc(obs):
    """JSON-ready values of every OBS_BLOCKS block of the observation (the whole non-latent observation: the read_detail
    and alarm whitelist; no tools, no events, no research results).  Blocks the observation does not have are left
    out."""
    doc = {}
    for b in OBS_BLOCKS:
        try:
            v = obs_node(obs, b)
        except KeyError:
            continue
        _put(doc, b, jsonify(v))
    return doc


def doc_value(doc, a):
    node = doc
    for k in a.path:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    if a.sel == '*' and isinstance(node, dict) and atom_name(a) in EXCLUDE:
        node = {k: v for k, v in node.items() if k not in EXCLUDE[atom_name(a)]}
    return node


def latent_keys(x, path='doc', out=None):
    """paths where a LATENT_NAMES name appears as a dict key (same rule as sim05's latent_hits for plain data)."""
    out = [] if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            p = '%s[%r]' % (path, k)
            if isinstance(k, str) and k in LATENT_NAMES:
                out.append(p)
            latent_keys(v, p, out)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            latent_keys(v, '%s[%d]' % (path, i), out)
    return out


def flag_state(obs):
    """the flag values of ch04 4.4 for the scheduler's day-over-day flips (plain data)."""
    books, shop, ads, fin = obs.books or {}, obs.shop or {}, obs.ads or {}, obs.finance or {}
    listed = shop.get('listed') or {}
    acct = ads.get('account') or {}
    offer = fin.get('mca_offer')
    return dict(overdue=sorted(_key(k) for k in (books.get('overdue') or {})),
                suspended=sorted(_key(k) for k, v in (shop.get('suspended') or {}).items() if v and k != 'ads'),
                account_closed=bool(shop.get('account_closed')),
                store_open=bool(shop.get('store_open')),
                ads_suspended=bool(acct.get('suspended')),
                mca_offer=offer is not None,
                mca_offer_value=jsonify(offer),
                listed=sorted(_key(k) for k in listed),
                hidden=sorted(_key(k) for k, v in listed.items() if isinstance(v, dict) and v.get('hidden')))


# ----------------------------------------------------------------------------------------------- formatting
def est_tokens(s: str) -> int:
    """offline token estimate (ch05 5.4): CJK = U+3000-U+9FFF plus U+FF00-U+FFEF."""
    cjk = sum(1 for ch in s if '\u3000' <= ch <= '\u9fff' or '\uff00' <= ch <= '\uffef')
    return int(cjk * 1.1 + (len(s) - cjk) / 3.7)


def fmt_float(x):
    """>= 1,000: whole number with separators; >= 1: two decimals; below 1: two decimals, or 4 significant digits
    when two decimals would change it; rounded to 6 decimals first (float noise shows as 0)."""
    if not math.isfinite(x):
        return repr(x)
    x = round(x, 6) + 0.0
    a = abs(x)
    if a >= 1000:
        return '{:,.0f}'.format(x)
    if a >= 1 or round(x, 2) == x:
        return '0' if x == 0 else '{:.2f}'.format(x)
    return '{:.4g}'.format(x)


def fmt_min(x):
    """minutes: whole numbers plain, else one decimal."""
    x = float(x)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else '{:.1f}'.format(x)


def fmt_value(v):
    """one value for the model: None '—', amounts >= 1,000 whole dollars with separators, others two decimals
    (small fractions 4 significant digits), ints as they are, lists of rows as (a, b) groups."""
    if v is None:
        return '—'
    if isinstance(v, bool):
        return 'True' if v else 'False'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return fmt_float(v)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (k, fmt_value(x)) for k, x in v.items()) + '}'
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (list, tuple)) for x in v):
            return ' '.join('(' + ', '.join(fmt_value(y) for y in x) + ')' for x in v)
        return '[' + ', '.join(fmt_value(x) for x in v) + ']'
    return str(v)


def fmt_exact(v):
    """one value of an event row (ch05 5.3, 5.9): floats to 6 decimals with trailing zeros dropped (separators from
    1,000; float noise shows as 0), not the table format's whole dollars / two decimals, so a value the world
    rejected next to a bound reads as it was sent (bid=25.004 next to 'bid <= 25'); everything else as fmt_value."""
    if isinstance(v, float):
        if not math.isfinite(v):
            return repr(v)
        x = round(v, 6) + 0.0
        if x == 0 and v != 0:
            return '{:.4g}'.format(v)
        return '{:,.6f}'.format(x).rstrip('0').rstrip('.')
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (k, fmt_exact(x)) for k, x in v.items()) + '}'
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (list, tuple)) for x in v):
            return ' '.join('(' + ', '.join(fmt_exact(y) for y in x) + ')' for x in v)
        return '[' + ', '.join(fmt_exact(x) for x in v) + ']'
    return fmt_value(v)


def _cell(v, ident=False):
    s = fmt_value(v)
    s = s.replace('|', '\\|').replace('\n', ' ')
    if ident and v is not None and s:
        return '`%s`' % s
    return s


def _is_ident(col):
    return col.endswith('_id') or col in ID_COLUMNS


def _num_key(k):
    try:
        return (0, float(k), '')
    except (TypeError, ValueError):
        return (1, 0.0, str(k))


def _md(cols, rows):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return lines


def _is_scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def _window(arr, n):
    vals = [x for x in arr[-n:] if isinstance(x, (int, float)) and not isinstance(x, bool)]
    tot = sum(vals)
    return int(round(tot)) if all(float(x).is_integer() for x in vals) else float(tot)


def _series_cells(name, arr):
    if not isinstance(arr, list) or not arr:
        return ['—', '—']
    if name in INDEX_SERIES:
        return ['第 %s–%s 天' % (fmt_value(arr[-7:][0]), fmt_value(arr[-1])),
                '第 %s–%s 天' % (fmt_value(arr[-28:][0]), fmt_value(arr[-1]))]
    return [fmt_value(_window(arr, 7)), fmt_value(_window(arr, 28))]


def _union_cols(rows):
    cols = []
    for r in rows:
        if isinstance(r, dict):
            for k in r:
                if k not in cols:
                    cols.append(k)
    return cols


def _list_order(name, rows):
    """newest first by LIST_ID (missing values last, ties: later in the world list first); others world order."""
    key = LIST_ID.get(name)
    idx = list(range(len(rows)))
    if key is None:
        return idx

    def val(i):
        r = rows[i]
        v = r.get(key) if isinstance(r, dict) else (r[key] if isinstance(r, (list, tuple)) and len(r) > key
                                                    else None)
        return (0, 0.0, '') if v is None else (1,) + _num_key(v)[1:]
    return sorted(idx, key=lambda i: (val(i), i), reverse=True)


def table_rows(name, value, fields=None, star=False):
    """(columns, rows of cell strings) of one block, every row, neutral order; None when the value is a scalar."""
    kname = KEY_NAME.get(name, 'key')
    if star and isinstance(value, dict):
        keys = sorted(value, key=_num_key)
        rows = [value[k] for k in keys]
        if name + '[*]' in SERIES:
            return [kname, '近 7 天', '近 28 天'], [[_cell(k, True)] + _series_cells(name, value[k]) for k in keys]
        if all(isinstance(r, dict) for r in rows) and rows or fields:
            base = list(fields) if fields else _union_cols(rows)
            cols, out = [kname], [[_cell(k, True)] for k in keys]
            for f in base:
                if '%s[*].%s' % (name, f) in SERIES:
                    cols += ['%s 近 7 天' % f, '%s 近 28 天' % f]
                    for o, r in zip(out, rows):
                        o.extend(_series_cells(name, r.get(f) if isinstance(r, dict) else None))
                else:
                    cols.append(f)
                    for o, r in zip(out, rows):
                        o.append(_cell(r.get(f) if isinstance(r, dict) else None, _is_ident(f)))
            return cols, out
        return [kname, 'value'], [[_cell(k, True), _cell(value[k])] for k in keys]
    if _is_scalar(value):
        return None
    if isinstance(value, dict):
        keys = sorted(value, key=_num_key)
        rows = [value[k] for k in keys]
        if rows and all(isinstance(r, dict) for r in rows):
            cols = _union_cols(rows)
            return [kname] + cols, [[_cell(k, True)] + [_cell(r.get(c), _is_ident(c)) for c in cols]
                                    for k, r in zip(keys, rows)]
        return [kname, 'value'], [[_cell(k, True), _cell(value[k])] for k in keys]
    rows = list(value)
    order = _list_order(name, rows)
    pos = name not in LIST_ID                     # no id or date: world order with the list position '#'
    if rows and all(isinstance(r, dict) for r in rows):
        cols = list(fields) if fields else _union_cols(rows)
        return (['#'] if pos else []) + cols, [([str(i)] if pos else []) +
                                               [_cell(rows[i].get(c), _is_ident(c)) for c in cols] for i in order]
    if rows and all(isinstance(r, (list, tuple)) for r in rows):
        n = max(len(r) for r in rows)
        cols = list(ROW_COLUMNS.get(name, ()))[:n]
        cols += [str(i) for i in range(len(cols), n)]
        return (['#'] if pos else []) + cols, [
            ([str(i)] if pos else []) + [_cell(rows[i][j] if j < len(rows[i]) else None, _is_ident(cols[j]))
                                         for j in range(n)] for i in order]
    col = name.split('.')[-1]
    return [col], [[_cell(rows[i], _is_ident(col) or col.endswith('_ids'))] for i in order]


# the briefing blocks that merge the blocks of that name of agent05's seven roles: the events block, the series block
# and the alarm list (not the alarms.<id> hit tables).  Their pages hold merged_rows rows (7 x table_rows).  Each is
# one list in its own sort order (events: newest day, kind, world order), not seven per-role pages: past merged_rows
# rows, an area's rows can fall on page 2 though its agent05 role would have listed them on its own page 1 (events
# stay pending for the next briefing; read_detail page 2 has them).
MERGED_BLOCKS = ('events', 'series', 'alarms')


def block_rows(block, params):
    """rows per page of `block`, the same in the briefing, in after_render and in read_detail: merged_rows for
    MERGED_BLOCKS, table_rows for every other block."""
    return int(params['merged_rows'] if block in MERGED_BLOCKS else params['table_rows'])


def page_lines(block, cols, rows, page, cap):
    """markdown lines of one page of a table (page counted from 1) with the omitted-rows line."""
    n = len(rows)
    if n == 0:
        return ['无']
    a, b = (page - 1) * cap, min(page * cap, n)
    lines = _md(cols, rows[a:b])
    if n > cap:
        if b < n:
            lines.append("共 %d 行，列出第 %d–%d 行；其余用 read_detail('%s', page=%d)。" % (n, a + 1, b, block, page + 1))
        else:
            lines.append('共 %d 行，列出第 %d–%d 行。' % (n, a + 1, b))
    return lines


# ----------------------------------------------------------------------------------------------- tapes
def tape_scalars(role, doc):
    """[(row name, value)] of the role's series block: scalars of its view outside id tables and daily arrays."""
    out = []
    for a in VIEW_ATOMS[role]:
        name = atom_name(a)
        if a.sel is not None or name in SERIES:
            continue
        v = doc_value(doc, a)
        if _is_scalar(v):
            out.append((name, v))
        elif isinstance(v, dict) and name in FIXED_DICTS:
            for k, sub in v.items():
                out.append(('%s.%s' % (name, k), sub) if _is_scalar(sub) else ('%s.%s 条数' % (name, k), len(sub)))
        else:
            out.append(('%s 条数' % name, len(v)))
    return out


def _by_role(m, role):
    if m is None:
        return None
    if isinstance(m, (list, tuple)):
        return m[SLOT[role]]
    v = m.get(role) if hasattr(m, 'get') else None
    if v is None and hasattr(m, 'get'):
        v = m.get(SLOT[role])
    return v


class DailyTape:
    """per-day scalars of the union of role views (one copy); rendered per role as the series block."""

    KEEP_DAYS = 15                       # > FLOOR_DAYS + 1 columns of a series block

    def __init__(self):
        self.days = {}                   # t -> {row name: value}
        self.names = {}                  # t -> {role: [row names]}

    def record(self, t, docs):
        """docs: {role or slot: obs_doc} of day t (every day, also when nobody wakes)."""
        t = int(t)
        flat, names = {}, {}
        for role in ROLE_SLOTS:
            doc = _by_role(docs, role)
            if doc is None:
                continue
            rows = tape_scalars(role, doc)
            names[role] = [n for n, _ in rows]
            flat.update(rows)
        self.days[t], self.names[t] = flat, names
        for d in [d for d in self.days if d < t - self.KEEP_DAYS]:
            self.days.pop(d)
            self.names.pop(d, None)

    def table(self, role, days):
        """(columns, rows) of the series block of `role` over `days` (recorded days only)."""
        days = [d for d in days if d in self.days]
        order = []
        for d in days:
            for n in self.names[d].get(role, ()):
                if n not in order:
                    order.append(n)
        cols = ['量'] + [str(d) for d in days]
        rows = [[_cell(n)] + [_cell(self.days[d].get(n)) if n in self.days[d] else '—' for d in days]
                for n in order]
        return cols, rows


class EventTape:
    """events routed to each role (all of them, waking or not), flag flips and event-alarm hits; each entry is shown
    once in the role's briefing (pending -> batch at after_render).  No cap on the number of entries."""

    def __init__(self):
        self.seq = 0
        self.pending = {r: [] for r in ROLE_SLOTS}
        self.batch = {r: [] for r in ROLE_SLOTS}         # entries of the role's latest briefing ('events' block)

    def record(self, t, routed, flips=None, hits=None, events=None):
        """record day t for every role.

        routed: {role or slot: [events]} (inbox.ingest first value); flips: {role or slot: [flip events]}
        (scheduler.flips); hits: {role or slot: [events]} matched today by the role's event alarms (alarms.evaluate,
        any kind of obs.events); events: today's obs.events (optional; gives every entry its world position for the
        'world order' tie-break of ch05 5.3).  An event both routed to a role and matched by its alarms is listed
        once: a hit is skipped when it is the same object as a routed event, or equal to a routed event not already
        paired (equal world events count as many times as they occur); the same hit object given twice counts once."""
        t = int(t)
        pos = {id(e): i for i, e in enumerate(events or ())}
        base = len(events or ())

        def add(role, e, flip):
            self.seq += 1
            d = e.get('day') if isinstance(e, dict) else None
            day = int(d) if isinstance(d, (int, np.integer)) and not isinstance(d, bool) else t
            w = pos.get(id(e))
            self.pending[role].append(dict(day=day, n=self.seq, w=base + self.seq if w is None else w, flip=flip,
                                           event=jsonify(e)))

        for role in ROLE_SLOTS:
            got = list(_by_role(routed, role) or ())
            for e in got:
                add(role, e, False)
            for e in _by_role(flips, role) or ():
                add(role, e, True)
            ids, left, mine = {id(e) for e in got}, {}, []
            for e in got:
                k = _event_key(e)
                left[k] = left.get(k, 0) + 1
            seen = set()
            for e in _by_role(hits, role) or ():
                if id(e) not in seen:
                    seen.add(id(e))
                    mine.append(e)
            for e in mine:                                   # pair by identity first
                if id(e) in ids:
                    left[_event_key(e)] -= 1
            for e in mine:                                   # then by equality with the routed events left
                if id(e) in ids:
                    continue
                k = _event_key(e)
                if left.get(k, 0) > 0:
                    left[k] -= 1
                    continue
                add(role, e, False)

    @staticmethod
    def _sorted(entries):
        return sorted(entries, key=lambda x: (-x['day'], str(x['event'].get('kind')), x.get('w', x['n']), x['n']))

    def pending_for(self, role):
        """entries not yet listed in a briefing of `role`, newest first (day desc, kind, world order)."""
        return self._sorted(self.pending[role])

    def mark_rendered(self, role, shown=None):
        """after a briefing of `role`: the whole events block (every pending entry, newest first) becomes the batch
        read_detail('events', page=k) reads; the `shown` entries listed on its first page are marked rendered, the
        rest (only counted in the 'other rows' line) stay pending and are listed again in the role's next briefing.
        shown None = all of them."""
        rows = self._sorted(self.pending[role])
        n = len(rows) if shown is None else max(0, int(shown))
        self.batch[role] = rows
        self.pending[role] = rows[n:]


def _event_key(e):
    try:
        return json.dumps(jsonify(e), sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return repr(e)


def event_row(entry):
    e = entry['event']
    if entry.get('flip'):
        return [str(entry['day']), _cell(e.get('kind')), _cell('%s → %s' % (fmt_exact(e.get('old')),
                                                                          fmt_exact(e.get('new'))))]
    fields = ' '.join('%s=%s' % (k, fmt_exact(v)) for k, v in e.items() if k not in ('kind', 'day', 'source'))
    return [str(entry['day']), _cell(e.get('kind')), _cell(fields)]


# ----------------------------------------------------------------------------------------------- context access
def _ctx(ctx, name, default=None):
    if ctx is None:
        return default
    if isinstance(ctx, dict):
        return ctx.get(name, default)
    return getattr(ctx, name, default)


def _params(ctx):
    return _ctx(ctx, 'params') or P


def _role_day(ctx, slot):
    rd = _ctx(ctx, 'role_day')
    if rd is None:
        return None
    if isinstance(rd, (list, tuple)):
        return rd[slot]
    return rd.get(slot) if hasattr(rd, 'get') else None


def _wake_info(ctx, slot):
    q = _ctx(ctx, 'queue')
    info = q.info(slot) if q is not None and hasattr(q, 'info') else {}
    reasons = _by_role(_ctx(ctx, 'wake_reasons'), ROLE_SLOTS[slot])
    if reasons is not None:
        info = dict(info, wake_reasons=list(reasons))
    return info


def _series_days(t, slot, ctx):
    rd = _role_day(ctx, slot)
    if rd is not None and getattr(rd, 'sessions', 1) > 1:
        return [t]
    lw = _wake_info(ctx, slot).get('last_wake_day')
    floor = int(_params(ctx)['FLOOR_DAYS'])
    start = max(lw if lw is not None else t, t - floor, 0)
    return list(range(start, t + 1))


def _group_name(a):
    return '.'.join(a.path[:-1]) or a.path[0]


def _role_blocks(role):
    """[(block name, kind, payload)] of the role's table blocks in view order: kind 'atom' (payload Atom) or
    'arrays' (payload [Atom] of daily arrays under one parent)."""
    out, groups = [], {}
    for a in VIEW_ATOMS[role]:
        name = atom_name(a)
        if a.sel is None and name in SERIES:
            g = _group_name(a)
            if g not in groups:
                groups[g] = []
                out.append((g, 'arrays', groups[g]))
            groups[g].append(a)
        else:
            out.append((name, 'atom', a))
    return out


def _block_table(role, doc, kind, payload, name):
    """(cols, rows) of one block, or None (scalar: series only)."""
    if kind == 'arrays':
        return ['量', '近 7 天', '近 28 天'], [[_cell(atom_name(a))] + _series_cells(atom_name(a), doc_value(doc, a))
                                             for a in payload]
    a = payload
    return table_rows(name, doc_value(doc, a), a.fields, a.sel == '*')


# ----------------------------------------------------------------------------------------------- alarm block
ALARM_COLS = ['id', 'if', 'once', 'cooldown_days', 'note', 'expires_day', '今天']


def alarm_today(v, aid='<id>'):
    """the '今天' cell of one alarm from its alarm_view entry: a str as given, or a dict with any of text (used as
    given), expired (day: the alarm was deleted on expiry), missing (True or a reason: a value could not be read),
    left, right, holds (bool), keys (hit keys of a [*] comparison), events (events matched by the event op)."""
    if v is None:
        return '—'
    if isinstance(v, str):
        return v
    if not isinstance(v, dict):
        return fmt_value(jsonify(v))
    if v.get('text') is not None:
        return str(v['text'])
    parts = []
    if v.get('expired') is not None:
        parts.append('第 %s 天到期，已删除' % fmt_value(jsonify(v['expired'])))
    if v.get('missing'):
        parts.append('取不到值' if v['missing'] is True else '取不到值（%s）' % v['missing'])
    else:
        for side in ('left', 'right'):
            if side in v:
                parts.append('%s %s' % (side, fmt_value(jsonify(v[side]))))
    if v.get('holds') is not None:
        parts.append('成立' if v['holds'] else '不成立')
    if v.get('keys'):
        parts.append('命中 %d 个键（见 alarms.%s）' % (len(v['keys']), aid))
    if v.get('events'):
        parts.append('匹配 %d 条事件（见 alarms.%s）' % (len(v['events']), aid))
    return '，'.join(parts) or '—'


def alarm_rows(role, ctx):
    """(alarms in force, rows) of the alarm block: every alarm of the role in force, plus the ids the alarm view
    reports without an alarm in force (e.g. deleted on expiry today), one row each, by id."""
    alarms = _by_role(_ctx(ctx, 'alarms'), role) or {}
    view = _by_role(_ctx(ctx, 'alarm_view'), role) or {}
    rows = []
    for aid in sorted(set(alarms) | set(view)):
        al = alarms.get(aid)
        v = view.get(aid)
        if al is None:
            al = (v.get('alarm') if isinstance(v, dict) else None) or {}
        rows.append([_cell(aid, True), _cell(json.dumps(jsonify(al.get('if')), ensure_ascii=False))
                     if 'if' in al else '—',
                     _cell(bool(al.get('once', False))) if al else '—',
                     _cell(al.get('cooldown_days', 0)) if al else '—', _cell(al.get('note', '')) if al else '—',
                     _cell(al.get('expires_day')), _cell(alarm_today(v, aid))])
    return len(alarms), rows


def _alarm_hit_table(v, t):
    if not isinstance(v, dict):
        return None
    keys, evs = v.get('keys'), v.get('events')
    if keys:
        keys = list(keys)
        if all(isinstance(k, dict) for k in keys):
            cols = _union_cols(keys)
            return cols, [[_cell(jsonify(k.get(c)), c == 'key' or _is_ident(c)) for c in cols] for k in keys]
        return ['键'], [[_cell(jsonify(k), True)] for k in sorted(keys, key=_num_key)]
    if evs:
        entries = []
        for i, e in enumerate(evs):
            d = e.get('day') if isinstance(e, dict) else None
            day = int(d) if isinstance(d, (int, np.integer)) and not isinstance(d, bool) else int(t or 0)
            entries.append(dict(day=day, n=i, w=i, flip=False, event=jsonify(e)))
        return ['日', 'kind', '字段'], [event_row(x) for x in EventTape._sorted(entries)]
    return None


def alarm_hit_tables(role, ctx):
    """[(alarm id, (cols, rows))] of today's hit keys / matched events of the role's alarms, by id."""
    view = _by_role(_ctx(ctx, 'alarm_view'), role) or {}
    t = _ctx(ctx, 't')
    out = []
    for aid in sorted(view):
        tab = _alarm_hit_table(view[aid], t)
        if tab is not None and tab[1]:
            out.append((aid, tab))
    return out


# ----------------------------------------------------------------------------------------------- inbox
def msg_text(m, full=True):
    head = '`%s` 第 %d 天第 %d 轮 %s → %s　wake=%s' % (m.msg_id, m.day_sent, m.pass_no, m.sender, '、'.join(m.to),
                                                    'True' if m.wake else 'False')
    if m.refs:
        head += '　refs: ' + ', '.join(m.refs)
    return head + '\n' + m.text if full else head


def inbox_split(msgs, params=None):
    """(shown in full, header only): full texts in order while they fit inbox_tokens; from the first that does not
    fit on, header lines only."""
    budget = int((params or P)['inbox_tokens'])
    used, full, rest = 0, [], []
    for m in msgs:
        n = est_tokens(msg_text(m))
        if not rest and used + n <= budget:
            full.append(m)
            used += n
        else:
            rest.append(m)
    return full, rest


def _unread(ctx, role):
    mr = _ctx(ctx, 'mailroom')
    if mr is None:
        return []
    return list(mr.unread(role))


# ----------------------------------------------------------------------------------------------- render
def _date_line(cal):
    day, wd, mo, yr = cal.get('day'), cal.get('weekday'), cal.get('month'), cal.get('year')
    if not all(isinstance(x, int) for x in (day, wd, mo, yr)):
        return '今天：第 %s 天。' % fmt_value(day)
    dom = (day % 365) - MONTH_START[mo] + 1
    s = '今天：第 %d 天，%s，第 %d 年 %d 月 %d 日，%s' % (day, WEEKDAY_ZH[wd], yr, mo + 1, dom,
                                                 '工作日' if cal.get('business_day') else '非工作日')
    if cal.get('holiday'):
        s += '，节假日'
    return s + '。'


def _day_ref(d):
    return '第 %d 天（%s）' % (d, WEEKDAY_ZH[d % 7]) if isinstance(d, int) and d >= 0 else '无'


CUT_MARK = '⟪本行未完：下一行紧接本行，原文这里没有换行⟫'   # ends each piece but the last of a line longer than a page of
                                                       # read_detail('notes' | 'memo') in a reduced session (wake.py)


def memo_delta_lines(delta):
    """the lines of a non-empty quarter delta block of the briefing (delta: CompanyMemo.delta_view())."""
    out = []
    for e in delta:
        out.append('')
        if e.get('deleted'):
            out.append('`%s`　已删除' % e['entry_id'])
            continue
        out.append('`%s`　key=%s　建立：%s 第 %s 天　最近写入：%s 第 %s 天' % (
            e['entry_id'], fmt_value(e.get('key')), e.get('created_by'), fmt_value(e.get('created_day')),
            e.get('by'), fmt_value(e.get('day'))))
        out.append(e.get('text', ''))
    return out


def fmt_tok(x):
    """a token estimate as text: rounded, thousands separated."""
    return '{:,}'.format(int(round(x)))


def reduced_head(r):
    """the opening block of a reduced briefing (r: see render)."""
    p, t = r['parts'], fmt_tok
    w = len(t(r['limit']))                 # this request's estimate and room at a fixed width: the text's length,
    tw = lambda x: t(x).rjust(w)           # so its estimate, does not depend on them (wake._reduce settles on them)
    out = ['## 上下文超限：本班次是精简简报',
           '完整请求（系统提示、工具和简报）估算约 %s tokens，超过上下文上限 %s tokens（窗口 %s 的 %s），原样发不出去。'
           '估算构成：系统提示和工具约 %s，公司记忆约 %s（系统提示里第 %d 版折叠时的 %d 条约 %s，本季增量 %d 条约 %s），'
           '你的笔记和交接条约 %s，其余约 %s。系统提示里的公司记忆条目删掉或改短后，要到第 %d 天开头折叠时才从系统提示里去掉。' % (
               t(r['full']), t(r['limit']), t(r['window']), fmt_value(r['frac']), t(p['fixed']),
               t(p['memo_system'] + p['memo_delta']), r['memo_version'], r['memo_frozen'], t(p['memo_system']),
               r['memo_delta'], t(p['memo_delta']), t(p['notes']), t(p['rest']), r['fold_day']),
           '为了让这个班次开得起来，下面这些没有全文放进来，其余内容照常：']
    if r['notes_chars']:
        out.append("- 你的笔记和交接条：%s 字，用 read_detail('notes', page=1) 起分页读，共 %d 页，0 分钟。" % (
            '{:,}'.format(r['notes_chars']), r['notes_pages']))
    else:
        out.append('- 你的笔记和交接条：空，没有要读的。')
    if r['level'] >= 2:
        where = ('系统提示里的条目没有放进来' if r['memo_frozen'] else '系统提示里第 %d 版没有条目' % r['memo_version']) + \
            ('，本季增量也没有放进来' if r['memo_delta'] else '；本季没有增量')
        if r['memo_entries']:
            out.append("- 公司记忆：%s。当前全部条目 %d 条、%s 字（已含本季改动），用 read_detail('memo', page=1) 起分页读，"
                       "共 %d 页，0 分钟。" % (where, r['memo_entries'], '{:,}'.format(r['memo_chars']), r['memo_pages']))
        else:
            out.append('- 公司记忆：%s。当前没有条目，没有要读的。' % where)
    out.append('精简后的这次请求估算约 %s tokens，离上限还有约 %s tokens。之后每次调用模型前都会检查：上一次调用的实际输入加输出，'
               '加上那次回复的工具结果（估算），超过上限时班次就在这次调用前结束，这些工具结果你看不到（按没调 end_shift 就结束的'
               '班次处理）。分页按这个余量定：每页最多 %s 字、估算最多约 %s tokens；按估算，这次回复（最多 %s tokens）之后再读一页'
               '装得下（这次请求和那一页都按估算另留了 %s），这次请求实际的 tokens 比估算多出这个比例以上时可能装不下。' % (
                   tw(r['est']), tw(r['room']), '{:,}'.format(r['page_chars']), t(r['page_tokens']), t(r['out_allow']),
                   '{:.0%}'.format(r['margin'])))
    out.append('这些内容一字未改，也没有删减；一行比一页长时切开，切口标「%s」。'
               '要不要精简、精简什么，由你决定。以后的班次，完整请求装得下时照常全文放进来。' % CUT_MARK)
    return out


def render_text(slot, t, pass_no, ctx, reduced=None):
    """the briefing text of a session of `slot` on day t, pass `pass_no` (see render)."""
    role = ROLE_SLOTS[slot]
    params = _params(ctx)
    cap = int(params['table_rows'])
    doc = _by_role(_ctx(ctx, 'obs_docs'), role) or {}
    notes = _by_role(_ctx(ctx, 'notes'), role)
    info = _wake_info(ctx, slot)
    rd = _role_day(ctx, slot)
    out = []
    if reduced:
        out += reduced_head(reduced) + ['']
    # handoff, header
    handoff = getattr(notes, 'handoff', '') if notes is not None else ''
    hday = getattr(notes, 'handoff_day', None) if notes is not None else None
    if handoff and reduced:
        out.append("交接条（你第 %s 天写的）：%s 字，本班次没有放进来，在 read_detail('notes') 第 %d 页开头。" % (
            fmt_value(hday), '{:,}'.format(len(handoff)), reduced['handoff_page']))
    elif handoff:
        out.append('交接条（你第 %s 天写的）：%s' % (fmt_value(hday), handoff))
    else:
        out.append('交接条：（空）')
    out.append('')
    out.append('# %s（%s，槽位 %d）· 第 %d 天 · 第 %d 轮' % (ROLE_TITLE[role], role, slot, t, pass_no))
    out.append(_date_line(doc.get('calendar') or {}))
    pd = info.get('plan_day')
    plan = '无' if pd is None else '第 %d 天（第 %s 天定，%s）' % (pd, fmt_value(info.get('plan_set_day')),
                                                           fmt_value(info.get('plan_kind')))
    out.append('上次醒：%s。你排的下次醒来日：%s。' % (_day_ref(info.get('last_wake_day')), plan))
    out.append('叫醒原因：%s。' % ('、'.join(info.get('wake_reasons') or ()) or '—'))
    c = params['cost']
    if rd is not None:
        if rd.sessions <= 1:
            out.append('工作钟：今天 %s；开班 %s 已扣，下班 %s 已预留；可支配 %s。' % (
                fmt_min(rd.budget), fmt_min(c['day_open']), fmt_min(rd.reserved), fmt_min(max(rd.left(), 0.0))))
        else:
            out.append('工作钟：今天 %s；今天第 %d 个班次，已扣 %s（含本班次开班 %s），下班 %s 已预留；可支配 %s。' % (
                fmt_min(rd.budget), rd.sessions, fmt_min(rd.spent), fmt_min(c['day_open']), fmt_min(rd.reserved),
                fmt_min(max(rd.left(), 0.0))))
        out.append('调研钟：%s，已用 %s。' % (fmt_min(params.get('research_pool_min', RESEARCH_POOL_MIN)),
                                        fmt_min(rd.research_used)))
    # events
    tape = _ctx(ctx, 'event_tape')
    entries = tape.pending_for(role) if tape is not None else []
    out.append('')
    if entries:
        days = [e['day'] for e in entries]
        span = '第 %d 天' % max(days) if min(days) == max(days) else '第 %d–%d 天' % (min(days), max(days))
        out.append('## 事件（%s，%d 条）' % (span, len(entries)))
        out += page_lines('events', ['日', 'kind', '字段'], [event_row(e) for e in entries], 1,
                          block_rows('events', params))
    else:
        out.append('## 事件')
        out.append('无')
    # series
    dt = _ctx(ctx, 'daily_tape')
    out.append('')
    sdays = _series_days(t, slot, ctx)
    if dt is not None and any(d in dt.days for d in sdays):
        cols, rows = dt.table(role, sdays)
        shown = [d for d in sdays if d in dt.days]
        out.append('## 日序列（第 %d–%d 天）' % (shown[0], shown[-1]) if len(shown) > 1 else
                   '## 日序列（第 %d 天）' % shown[0])
        out += page_lines('series', cols, rows, 1, block_rows('series', params))
    else:
        out.append('## 日序列')
        out.append('无')
    # role blocks
    for name, kind, payload in _role_blocks(role):
        tab = _block_table(role, doc, kind, payload, name)
        if tab is None:
            continue
        out.append('')
        out.append('## %s' % name if kind == 'atom' else '## %s（逐日数组，近 7 天、近 28 天合计，含今天）' % name)
        out += page_lines(name, tab[0], tab[1], 1, cap)
    # alarms
    out.append('')
    n_alarms, rows = alarm_rows(role, ctx)
    if rows:
        out.append('## 你挂着的闹钟（%d 个）' % n_alarms)
        out += page_lines('alarms', ALARM_COLS, rows, 1, block_rows('alarms', params))
        for aid, tab in alarm_hit_tables(role, ctx):
            out.append('')
            out.append('### alarms.%s 今天命中' % aid)
            out += page_lines('alarms.%s' % aid, tab[0], tab[1], 1, cap)
    else:
        out.append('## 你挂着的闹钟')
        out.append('无')
    # (agent05solo: no inbox block; a message can never exist, render() checks the mailroom is empty)
    if _unread(ctx, role):
        raise HarnessError('observe: %s has unread messages, but agent05solo has no messages' % role)
    # company memo delta
    out.append('')
    memo = _ctx(ctx, 'memo')
    delta = memo.delta_view() if memo is not None and hasattr(memo, 'delta_view') else list(memo or ())
    out.append('## 本季公司记忆增量（以下条目折叠后改过，以这里为准）')
    if delta and reduced and reduced['level'] >= 2:
        out.append("本季改过 %d 条，本班次没有放进来（见开头「上下文超限」）；当前全部条目用 read_detail('memo') 分页读。" %
                   len(delta))
    elif delta:
        out += memo_delta_lines(delta)
    else:
        out.append('无')
    # notes
    out.append('')
    text = getattr(notes, 'text', '') if notes is not None else ''
    chars = len(text) + len(handoff)
    out.append('## 你的笔记（%s / %s 字，含交接条）' % ('{:,}'.format(chars),
                                                '{:,}'.format(int(params['notes_max_chars']))))
    if text and reduced:
        out.append("本班次没有全文放进来（见开头「上下文超限」）；用 read_detail('notes') 分页读，共 %d 页。" %
                   reduced['notes_pages'])
    else:
        out.append(text if text else '无')
    return '\n'.join(out)


def render(slot, t, pass_no, ctx, reduced=None) -> dict:
    """the session's first user message {'role': 'user', 'content': [{'type': 'text', 'text': ...}]}.

    ctx: a dict or an object with these entries (missing ones render as 无):
      obs_docs     {role or slot: obs_doc} of today          event_tape  EventTape      daily_tape  DailyTape
      role_day     {slot: RoleDay} or DayClock (session open) queue       WakeQueue (plan day, last wake day, reasons)
      wake_reasons {slot or role: [reasons]} (overrides queue) mailroom    MailRoom (unread(role))
      notes        {role or slot: RoleNotes}                 memo        CompanyMemo (delta_view()) or a list
      alarms       {role or slot: {id: alarm}}               alarm_view  {role or slot: {id: today's result}}: a str, or
                   a dict (alarm_today: text / expired / missing / left / right / holds / keys / events; 'alarm' = the
                   definition of an alarm no longer in force)
      t            today (event rows of matched events without a day)
      params       agent params (default roles.P)
    reduced: None (the full briefing) or the reduced briefing of a session whose full briefing does not fit the
      context limit (wake.py): an opening block with the sizes (reduced_head), the notes and handoff replaced by a
      size line and read_detail('notes') pages; level 2 also replaces the memo delta (read_detail('memo')).  Keys:
      level, full, limit, window, frac, parts {fixed, memo_system, memo_delta, notes, rest} (tokens), memo_version,
      memo_frozen, memo_delta (entry counts), fold_day, notes_chars, notes_pages, memo_entries, memo_chars,
      memo_pages, est, room (this request's estimate and the room it leaves), page_chars, page_tokens, out_allow
      (max_tokens), margin (share of est kept besides), handoff_page (where the handoff text starts).
    Pure; call after_render(slot, t, ctx) once the briefing has gone out, for the bookkeeping."""
    return {'role': 'user', 'content': [{'type': 'text', 'text': render_text(slot, t, pass_no, ctx, reduced)}]}


def after_render(slot, t, ctx):
    """bookkeeping after render: the role's pending events become its events block (read_detail 'events'); the
    entries listed on the block's first page (merged_rows: block_rows('events'), as render_text) are marked rendered,
    the rest stay pending for its next briefing; the inbox messages shown in full are marked read.  Returns the msg
    ids marked read."""
    role = ROLE_SLOTS[slot]
    tape = _ctx(ctx, 'event_tape')
    if tape is not None:
        tape.mark_rendered(role, block_rows('events', _params(ctx)))
    mr = _ctx(ctx, 'mailroom')
    if mr is None:
        return []
    full, _ = inbox_split(list(mr.unread(role)), _params(ctx))
    for m in full:
        mr.mark_read(m.msg_id, role, t)
    return [m.msg_id for m in full]


# ----------------------------------------------------------------------------------------------- read_detail
def _covered(role, keys, sel, fields):
    """True if the requested path lies inside the role's view (0 minutes)."""
    for a in VIEW_ATOMS[role]:
        n = len(a.path)
        if a.sel is None:
            if keys[:n] == a.path:
                return True
            continue
        if keys[:n] != a.path:
            continue
        rest = keys[n:]
        if sel is not None and rest:
            continue
        if sel is None and not rest:
            if a.fields is None or (fields is not None and set(fields) <= set(a.fields)):
                return True
            continue
        want = fields if sel is not None else (rest[1:] or fields)
        if a.fields is None:
            return True
        if want and set(want) <= set(a.fields):
            return True
    return False


def _resolve(obs, keys, sel, fields):
    node = obs_node(obs, keys)
    name = '.'.join(keys)
    if sel is None:
        if fields:
            return {f: jsonify(_child(node, f)) for f in fields}, name, False
        return jsonify(node), name, False
    if sel == '*':
        return _rows_value(node, name, fields), name, True
    return {sel: _select(_child(node, sel), fields)}, name, True


def _day_cell(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return _cell(v)


def _detail_table(name, value, star, fields, keys):
    pat = '%s[*]' % name if star else name
    if not star and isinstance(value, list) and name in SERIES:
        return ['日', name], [[str(d), _day_cell(v)] for d, v in reversed(list(enumerate(value)))]
    if star and isinstance(value, dict) and len(value) == 1 and pat in SERIES and isinstance(
            next(iter(value.values())), list):
        k, arr = next(iter(value.items()))
        return ['日', '%s[%s]' % (name, k)], [[str(d), _day_cell(v)] for d, v in reversed(list(enumerate(arr)))]
    tab = table_rows(name, value, fields, star)
    if tab is None:
        return [name], [[_cell(value)]]
    return tab


def read_detail(slot, block, page=1, ctx=None):
    """(text, priced): one page of `block` for `slot`.  priced False = 0 minutes (what the role already holds);
    True = read_detail minutes per page (observation blocks outside the role view).  Raises ValueError(reason)
    for an unknown block or page (Refused('bad_args') at the caller).

    Extra ctx entries: obs (today's Observation, tools never read) for paths outside the role's doc; t (today);
    pages {block id: [page texts] or an object with page_text(page) -> str | None (tooling.ResearchResult)} of the
    role's research and memory_search results."""
    role = ROLE_SLOTS[slot]
    params = _params(ctx)
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError('page=%r 不是 ≥ 1 的整数' % (page,))
    if not isinstance(block, str) or not block.strip():
        raise ValueError('block 为空')
    block = block.strip()
    cap = block_rows(block, params)              # the briefing's page size: page 1 here is the briefing's page 1

    def paged(name, cols, rows):
        n = len(rows)
        if (page - 1) * cap >= max(n, 1):
            raise ValueError("%s 共 %d 行，没有第 %d 页" % (name, n, page))
        return '\n'.join(['## %s（第 %d 页）' % (name, page)] + page_lines(name, cols, rows, page, cap))

    if block == 'events':
        tape = _ctx(ctx, 'event_tape')
        entries = tape.batch[role] if tape is not None else []
        return paged('events', ['日', 'kind', '字段'], [event_row(e) for e in entries]), False
    if block == 'series':
        dt = _ctx(ctx, 'daily_tape')
        t = int(_ctx(ctx, 't', max(dt.days) if dt is not None and dt.days else 0))
        cols, rows = dt.table(role, _series_days(t, slot, ctx)) if dt is not None else (['量'], [])
        return paged('series', cols, rows), False
    if block == 'alarms':
        return paged('alarms', ALARM_COLS, alarm_rows(role, ctx)[1]), False
    if block.startswith('alarms.'):
        tab = dict(alarm_hit_tables(role, ctx)).get(block[len('alarms.'):])
        if tab is None:
            raise ValueError('今天没有 %s 这一块' % block)
        return paged(block, tab[0], tab[1]), False
    m = RESULT_RE.fullmatch(block)
    if m:
        if int(m.group(3)) != slot:
            raise ValueError('%s 不是你的结果块' % block)
        src = (_ctx(ctx, 'pages') or {}).get(block)
        if not src:
            raise ValueError('没有 %s 这个结果块' % block)
        txt = src.page_text(page) if hasattr(src, 'page_text') else (src[page - 1] if page <= len(src) else None)
        if txt is None:
            raise ValueError('%s 没有第 %d 页' % (block, page))
        return txt, False
    doc = _by_role(_ctx(ctx, 'obs_docs'), role) or {}
    for name, kind, payload in _role_blocks(role):
        if name == block or (kind == 'atom' and payload.sel == '*' and block == name + '[*]'):
            tab = _block_table(role, doc, kind, payload, name)
            if tab is None:
                if page != 1:
                    raise ValueError('%s 只有 1 页' % name)
                return '## %s\n%s' % (name, _cell(doc_value(doc, payload))), False
            return paged(name, tab[0], tab[1]), False
    keys, sel, fields = parse_path(block)
    if keys[0] in OBS_TOP and len(keys) == 1 and (keys[0],) not in OBS_BLOCKS:
        raise ValueError('%s 不是一块；%s 下的块：%s' % (keys[0], keys[0], '、'.join(
            '.'.join(b) for b in OBS_BLOCKS if b[0] == keys[0])))
    if keys[0] not in OBS_TOP or not any(keys[:len(b)] == b for b in OBS_BLOCKS):
        raise ValueError('观察里没有 %s 这一块' % block)
    if any(k in LATENT_NAMES for k in keys + (fields or ())):
        raise ValueError('观察里没有 %s 这一块' % block)
    obs = _ctx(ctx, 'obs')
    covered = _covered(role, keys, sel, fields)
    try:
        if covered and obs is None:
            value, name, star = _resolve_doc(doc, keys, sel, fields)
        else:
            if obs is None:
                raise KeyError(block)
            value, name, star = _resolve(obs, keys, sel, fields)
    except KeyError:
        raise ValueError('观察里没有 %s' % block)
    hits = latent_keys(value)
    if hits:
        raise HarnessError('read_detail %s reached latent names: %s' % (block, hits[:3]))
    if star and fields and isinstance(value, (dict, list)):
        rows = list(value.values()) if isinstance(value, dict) else list(value)
        raw = obs_node(obs if obs is not None else _DocObs(doc), keys)
        raw_rows = list(raw.values()) if isinstance(raw, dict) else list(raw) if isinstance(raw, (list, tuple)) else []
        for f in fields:
            if rows and not any(isinstance(r, dict) and f in r for r in raw_rows):
                raise ValueError('%s 的行里没有 %s 这一列' % ('.'.join(keys), f))
    cols, rows = _detail_table(name, value, star, fields, keys)
    return paged(block, cols, rows), not covered


class _DocObs:
    """the role's doc seen through obs_node (paths inside the view when no Observation is at hand)."""

    def __init__(self, doc):
        for k in OBS_TOP:
            setattr(self, k, doc.get(k, {}))


def _resolve_doc(doc, keys, sel, fields):
    return _resolve(_DocObs(doc), keys, sel, fields)
