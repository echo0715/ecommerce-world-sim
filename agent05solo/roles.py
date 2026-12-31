"""The one role table of agent05solo: one role, field ownership, tool lists, rejected-event aliases, agent params.

agent05solo is agent05 with a single operator instead of seven roles.  agent05's seven roles survive here only as
AREAS, the source tables the solo tables are built from (AREA_OWNER, AREA_ACTION_TOOLS, AREA_REJECT_ALIAS are
agent05's OWNER, ACTION_TOOLS and REJECT_ALIAS verbatim):
- one role 'solo', slot 0 (ROLE_SLOTS, SLOT, N_ROLES = 1, RUN_ORDER = (0,));
- it owns every Action field (OWNER) and has every action tool of the seven roles, in agent05's slot order (33);
- the general tools without send_message and read_message (no one to message: 6), and the 14 research tools;
- every rejected-event alias routes to it.
Resources equal the whole agent05 company: day_minutes = 7 x 480 = 3360 (params.json) and a research clock of
WORLD_RESEARCH_SLOTS x RESEARCH_ROLE_MIN = 7 x 240 = 1680 a day (RESEARCH_POOL_MIN), the world's own pool: research
calls reach sim05's ToolBox with role=None, which charges the world slot with the most minutes left (tooling.py).

Design: ch02 (roles, OWNER), ch03 (price table assertion), ch05 (tools, REJECT_ALIAS), ch10.4 (import-time checks).
Layer 0: imports no agent05solo module.  sim05 names allowed here (ch10.4): interface.Action, interface.LATENT_NAMES,
constants.SPEC (research_min, research_role_min only), constants.INVENTED (read only).

Counts are computed from the sources (INVENTED['n_roles'], dataclasses.fields(Action)); nothing is hard-coded.  The
checks run at import time and raise AssertionError (explicit raise, so `python -O` keeps them).
"""
import copy
import dataclasses
import hashlib
import json
import os
import zlib

from sim05.constants import INVENTED, SPEC
from sim05.interface import Action, LATENT_NAMES

__all__ = ['ROLE', 'ROLE_SLOTS', 'SLOT', 'N_ROLES', 'FIELDS', 'OWNER', 'ROLE_FIELDS', 'LIST_FIELDS', 'DICT_FIELDS',
           'SCALAR_FIELDS', 'RUN_ORDER', 'ACTION_TOOLS', 'GENERAL_TOOLS', 'RESEARCH_CHARGED', 'RESEARCH_FREE',
           'RESEARCH_TOOLS', 'ROLE_TOOLS', 'ALL_TOOLS', 'REJECT_ALIAS', 'LATENT_NAMES', 'Action', 'HarnessError',
           'AREAS', 'AREA_OWNER', 'AREA_ACTION_TOOLS', 'AREA_REJECT_ALIAS', 'AREA_FIELDS',
           'RESEARCH_ROLE_MIN', 'WORLD_RESEARCH_SLOTS', 'RESEARCH_POOL_MIN', 'TOOL_CALL_MIN', 'TOOL_CALL_MAX',
           'PARAMS_PATH', 'PRICES_PATH', 'P', 'load_params', 'params_sha256', 'load_prices', 'max_passes',
           'check_roles', 'check_areas', 'check_prices', 'check_rows']

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(PKG_DIR, 'params.json')
PRICES_PATH = os.path.join(PKG_DIR, 'prices.json')


class HarnessError(RuntimeError):
    """Our own bug (ch09 9.1): the episode stops and is voided; never swallowed."""


# ----------------------------------------------------------------------------------------------- import-time checks
def _require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def check_areas(areas, area_owner, area_tools, n_roles=None, fields=None):
    """the source tables (agent05's roles): n_roles areas whose crc32(name) % n_roles is their slot, every Action field
    owned by one area, gm owns no field and has no action tool, the action tools named for every area."""
    n_roles = INVENTED['n_roles'] if n_roles is None else n_roles
    fields = {f.name for f in dataclasses.fields(Action)} if fields is None else fields
    _require(len(areas) == n_roles, 'areas: %d names but INVENTED n_roles = %d' % (len(areas), n_roles))
    _require(all(zlib.crc32(a.encode('utf-8')) % n_roles == i for i, a in enumerate(areas)),
             'areas: crc32(name) % n_roles must equal the slot of every area name (agent05 role table)')
    _require(set(area_owner) == set(fields), 'areas: AREA_OWNER keys differ from Action fields: missing %s, extra %s'
             % (sorted(set(fields) - set(area_owner)), sorted(set(area_owner) - set(fields))))
    _require(set(area_owner.values()) <= set(areas), 'areas: AREA_OWNER names an unknown area')
    _require('gm' in areas and 'gm' not in area_owner.values() and area_tools.get('gm') == (),
             'areas: gm owns no Action field and has no action tool')
    _require(set(area_tools) == set(areas), 'areas: AREA_ACTION_TOOLS must list every area')


def check_roles(role_slots, owner, run_order, fields=None):
    """the solo invariants (in place of agent05's seven-role assertions of ch02 / ch10.4): exactly one role, 'solo' in
    slot 0; it owns every Action field; RUN_ORDER is its one slot.  The world is never given a role name (research
    calls pass role=None, the pool), so no crc32 slot binding applies to it."""
    fields = {f.name for f in dataclasses.fields(Action)} if fields is None else fields
    _require(tuple(role_slots) == ('solo',), 'roles: exactly one role, solo in slot 0, got %r' % (tuple(role_slots),))
    _require(set(owner) == set(fields), 'roles: OWNER keys differ from Action fields: missing %s, extra %s'
             % (sorted(set(fields) - set(owner)), sorted(set(owner) - set(fields))))
    _require(set(owner.values()) == {'solo'}, 'roles: solo owns every Action field')
    _require(tuple(run_order) == (0,), 'roles: RUN_ORDER must be (0,): one role, one session per pass')


# ----------------------------------------------------------------------------------------------- areas (agent05 ch02)
# agent05's roles in slot order and its tables, verbatim: the source of the solo tables and of the prompt's area list
AREAS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')
AREA_OWNER = {
    'bookings': 'ops', 'threepl': 'ops', 'bond': 'ops',
    'list_items': 'merch', 'delist_items': 'merch', 'prices': 'merch', 'shipfees': 'merch',
    'display_order': 'merch', 'promise_days': 'merch', 'fast_promise': 'merch',
    'credit_applications': 'controller', 'credit_amounts': 'controller', 'accept_mca': 'controller',
    'prepay': 'controller', 'balance_payments': 'controller', 'pay_balances': 'controller',
    'escrow_claims': 'controller', 'shopify_plan': 'controller', 'subscriptions': 'controller',
    'return_rule': 'cs', 'return_decisions': 'cs', 'ticket_rule': 'cs', 'cancel_orders': 'cs', 'leniency': 'cs',
    'inquiries': 'sourcing', 'rfqs': 'sourcing', 'samples': 'sourcing', 'counters': 'sourcing',
    'purchase_orders': 'sourcing', 'po_amendments': 'sourcing', 'test_requests': 'sourcing',
    'wholesale_orders': 'sourcing', 'wholesale_returns': 'sourcing',
    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth',
}
# action tools per area, ch05 5.6 table order; gm has none
AREA_ACTION_TOOLS = {
    'ops': ('book_shipment', 'choose_threepl', 'set_bond'),
    'merch': ('set_price', 'list_item', 'delist_item', 'set_display_order', 'set_promise'),
    'controller': ('apply_credit', 'accept_mca', 'prepay', 'set_balance_payments', 'pay_balance', 'claim_escrow',
                   'set_shopify_plan', 'set_subscription'),
    'gm': (),
    'cs': ('set_return_rule', 'decide_return', 'set_ticket_rule', 'cancel_order', 'set_leniency'),
    'sourcing': ('send_inquiry', 'post_rfq', 'order_sample', 'counter_quote', 'place_po', 'amend_po', 'request_test',
                 'place_wholesale_order', 'return_wholesale'),
    'growth': ('set_bid', 'set_budget', 'enable_ad_account'),
}
# e.get('field') or e.get('what') of a kind='rejected' event -> area of the original request (ch05 5.9).
# 32 values found by the two regexes of test_reject_alias plus 'booking' / 'auto_booking' (procurement.py:1055).
AREA_REJECT_ALIAS = {
    # ops
    'booking': 'ops', 'threepl': 'ops', 'bond': 'ops',
    # merch
    'prices': 'merch', 'shipfees': 'merch', 'list_items': 'merch', 'delist_items': 'merch',
    'display_order': 'merch', 'promise_days': 'merch',
    # controller
    'credit_application': 'controller', 'accept_mca': 'controller', 'balance_payments': 'controller',
    'pay_balance': 'controller', 'escrow_claim': 'controller', 'shopify_plan': 'controller',
    'subscription': 'controller',
    # cs
    'return_rule': 'cs', 'ticket_rule': 'cs', 'cancel_orders': 'cs', 'leniency': 'cs',
    # sourcing ('auto_booking' comes from a PO placed with a mode, procurement.py:1130)
    'inquiry': 'sourcing', 'rfq': 'sourcing', 'sample': 'sourcing', 'counter': 'sourcing',
    'purchase_order': 'sourcing', 'purchase_orders': 'sourcing', 'po_amendment': 'sourcing', 'test': 'sourcing',
    'wholesale_order': 'sourcing', 'wholesale_orders': 'sourcing', 'wholesale_return': 'sourcing',
    'auto_booking': 'sourcing',
    # growth
    'bids': 'growth', 'budgets': 'growth',
}
check_areas(AREAS, AREA_OWNER, AREA_ACTION_TOOLS)

# ----------------------------------------------------------------------------------------------- the role (ch02 2.1)
ROLE = 'solo'
ROLE_SLOTS = (ROLE,)
SLOT = {r: i for i, r in enumerate(ROLE_SLOTS)}
N_ROLES = len(ROLE_SLOTS)                           # 1 (the world's research clock keeps its INVENTED n_roles slots)
FIELDS = frozenset(f.name for f in dataclasses.fields(Action))
RUN_ORDER = (0,)                                    # one role, one session per pass

# field -> owning role: every field is the solo role's (AREA_OWNER order)
OWNER = {f: ROLE for f in AREA_OWNER}
check_roles(ROLE_SLOTS, OWNER, RUN_ORDER)           # before any table is keyed by role name

# ----------------------------------------------------------------------------------------------- tools (ch05)
# every action tool of the seven areas, in agent05's slot order (= agent05's ALL_TOOLS order)
ACTION_TOOLS = {ROLE: tuple(t for a in AREAS for t in AREA_ACTION_TOOLS[a])}
# general tools (ch05 5.7 order) without send_message and read_message: there is no other role to message
GENERAL_TOOLS = ('end_shift', 'write_notes', 'write_company_memo', 'memory_search', 'read_detail', 'withdraw_draft')
# research tools (ch05 5.10 order): 12 charged (world research clock) + 2 free
RESEARCH_CHARGED = ('trends', 'related', 'keyword_planner', 'bid_forecast', 'rival_shops', 'rival_store',
                    'rival_page', 'traffic_estimate', 'price_history', 'supplier_search', 'wholesale_search',
                    'freight_quote')
RESEARCH_FREE = ('index_history', 'postage_quote')
RESEARCH_TOOLS = RESEARCH_CHARGED + RESEARCH_FREE
ROLE_TOOLS = {r: ACTION_TOOLS[r] + GENERAL_TOOLS + RESEARCH_TOOLS for r in ROLE_SLOTS}
ALL_TOOLS = tuple(t for r in ROLE_SLOTS for t in ACTION_TOOLS[r]) + GENERAL_TOOLS + RESEARCH_TOOLS

# ----------------------------------------------------------------------------------------------- rejected events
# every alias of AREA_REJECT_ALIAS routes to the one role (AREA_REJECT_ALIAS order)
REJECT_ALIAS = {alias: ROLE for alias in AREA_REJECT_ALIAS}

# ----------------------------------------------------------------------------------------------- research clock
RESEARCH_ROLE_MIN = SPEC['research_role_min']       # 240 per world slot per day (constants.py:240)
WORLD_RESEARCH_SLOTS = INVENTED['n_roles']          # 7 slots of the world's ResearchClock (constants.py:337)
RESEARCH_POOL_MIN = WORLD_RESEARCH_SLOTS * RESEARCH_ROLE_MIN    # 1680 a day: the pool of role=None calls
TOOL_CALL_MIN, TOOL_CALL_MAX = SPEC['research_min']  # m = 10 + 20u (constants.py:240)


def _field_kinds():
    lists, dicts, scalars = set(), set(), set()
    for f in dataclasses.fields(Action):
        d = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        (lists if isinstance(d, list) else dicts if isinstance(d, dict) else scalars).add(f.name)
    return frozenset(lists), frozenset(dicts), frozenset(scalars)


LIST_FIELDS, DICT_FIELDS, SCALAR_FIELDS = _field_kinds()
ROLE_FIELDS = {r: tuple(sorted(f for f, o in OWNER.items() if o == r)) for r in ROLE_SLOTS}
AREA_FIELDS = {a: tuple(sorted(f for f, o in AREA_OWNER.items() if o == a)) for a in AREAS}


# ----------------------------------------------------------------------------------------------- params
def _merge(base, over):
    """deep merge: dicts key by key, anything else replaced; returns a new object."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = {k: copy.deepcopy(v) for k, v in base.items()}
        for k, v in over.items():
            out[k] = _merge(out[k], v) if k in out else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def _read_json(path):
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def load_params(params=None):
    """agent params as a fresh dict.

    params: None = agent05solo/params.json; a path = that JSON file merged key by key over params.json; a dict =
    merged key by key over params.json (eval.py adds the run setting `usd_cap` this way, ch10.5).  The world-spec keys
    are added from sim05 (not written in params.json): cost.tool_call_min / cost.tool_call_max = SPEC['research_min'],
    research_role_min = SPEC['research_role_min'] (one world slot), research_pool_min = INVENTED['n_roles'] x
    research_role_min (the solo role's research clock).  A given value that differs raises ValueError, and so does a
    merged_rows that is not an int equal to len(AREAS) x table_rows (check_rows).  The ch03 price binding
    cost.day_open + cost.end_shift == session_overhead is asserted on every result (check_prices), so scaled params
    (ch13 13.3 x0.5 / x2) must scale both together."""
    base = _read_json(PARAMS_PATH)
    if params is None:
        out = base
    elif isinstance(params, dict):
        out = _merge(base, params)
    elif isinstance(params, (str, bytes, os.PathLike)):
        out = _merge(base, _read_json(os.fspath(params)))
    else:
        raise TypeError('params must be None, a path or a dict, not %r' % type(params).__name__)
    cost = out.setdefault('cost', {})
    for key, val in (('tool_call_min', TOOL_CALL_MIN), ('tool_call_max', TOOL_CALL_MAX)):
        if key in cost and cost[key] != val:
            raise ValueError('cost.%s comes from SPEC research_min (%r), got %r' % (key, val, cost[key]))
        cost[key] = val
    if out.get('research_role_min', RESEARCH_ROLE_MIN) != RESEARCH_ROLE_MIN:
        raise ValueError('research_role_min comes from SPEC (%r)' % RESEARCH_ROLE_MIN)
    out['research_role_min'] = RESEARCH_ROLE_MIN
    if out.get('research_pool_min', RESEARCH_POOL_MIN) != RESEARCH_POOL_MIN:
        raise ValueError('research_pool_min comes from INVENTED n_roles x SPEC research_role_min (%r)'
                         % RESEARCH_POOL_MIN)
    out['research_pool_min'] = RESEARCH_POOL_MIN
    check_rows(out)
    check_prices(out)
    return out


def check_rows(params):
    """merged_rows (the page size of the briefing blocks events, series and alarms, each the merge of the blocks of
    that name of agent05's seven roles) is an int equal to len(AREAS) x table_rows: seven pages' worth.  ValueError
    otherwise."""
    merged, rows = params.get('merged_rows'), params.get('table_rows')
    if isinstance(merged, bool) or not isinstance(merged, int):
        raise ValueError('merged_rows must be an int, got %r' % (merged,))
    if isinstance(rows, bool) or not isinstance(rows, (int, float)) or merged != len(AREAS) * rows:
        raise ValueError('merged_rows must equal len(AREAS) x table_rows = %d x %r, got %r'
                         % (len(AREAS), rows, merged))


def params_sha256(params=None):
    """sha256 hex of the canonical JSON of load_params(params) (sorted keys, no spaces).  prices.json is not in it."""
    doc = load_params(params)
    blob = json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def load_prices(path=None):
    """agent05solo/prices.json (USD per million tokens per model id, with as_of; ch08).  Callers hand the per-model
    entry to model.py, which imports no agent05solo module."""
    return _read_json(PRICES_PATH if path is None else os.fspath(path))


def max_passes(params=None):
    """largest number of passes in one day: (day_minutes // session_overhead) sessions per role x N_ROLES (= 96)."""
    p = P if params is None else params
    return int(p['day_minutes'] // p['session_overhead']) * N_ROLES


def check_prices(params):
    """the price assertion of ch03: day_open + end_shift == session_overhead."""
    c = params['cost']
    _require(c['day_open'] + c['end_shift'] == params['session_overhead'],
             'params: cost.day_open + cost.end_shift must equal session_overhead')


def _check_tables():
    _require(set(OWNER.values()) <= set(ROLE_SLOTS), 'roles: OWNER names an unknown role')
    _require(set(REJECT_ALIAS.values()) <= set(ROLE_SLOTS), 'roles: REJECT_ALIAS names an unknown role')
    _require(set(ACTION_TOOLS) == set(ROLE_SLOTS), 'roles: ACTION_TOOLS must list every role')
    _require(len(set(ALL_TOOLS)) == len(ALL_TOOLS), 'roles: a tool name is used twice')
    _require(set(AREA_REJECT_ALIAS.values()) <= set(AREAS) - {'gm'}, 'areas: AREA_REJECT_ALIAS names an unknown area')
    for alias, area in AREA_REJECT_ALIAS.items():
        if alias in AREA_OWNER:
            _require(AREA_OWNER[alias] == area, 'areas: AREA_REJECT_ALIAS[%r] disagrees with AREA_OWNER' % alias)
    for alias, role in REJECT_ALIAS.items():
        if alias in OWNER:
            _require(OWNER[alias] == role, 'roles: REJECT_ALIAS[%r] disagrees with OWNER' % alias)
    _require(set(ACTION_TOOLS[ROLE]) == {t for a in AREAS for t in AREA_ACTION_TOOLS[a]},
             'roles: the solo role must have every action tool of the areas')
    _require('send_message' not in ALL_TOOLS and 'read_message' not in ALL_TOOLS,
             'roles: one role has no message tools')
    _require(RESEARCH_POOL_MIN == WORLD_RESEARCH_SLOTS * RESEARCH_ROLE_MIN, 'roles: research pool != slots x 240')


_check_tables()
P = load_params()
check_prices(P)
