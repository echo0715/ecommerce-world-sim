"""The one role table of agent05: slots, field ownership, tool lists, rejected-event aliases, agent params.

Design: ch02 (roles, OWNER), ch03 (price table assertion), ch05 (tools, REJECT_ALIAS), ch10.4 (import-time checks).
Layer 0: imports no agent05 module.  sim05 names allowed here (ch10.4): interface.Action, interface.LATENT_NAMES,
constants.SPEC (research_min, research_role_min only), constants.INVENTED (read only).

Role and field counts are computed from the sources (INVENTED['n_roles'], dataclasses.fields(Action)); nothing is
hard-coded.  The checks run at import time and raise AssertionError (explicit raise, so `python -O` keeps them).
"""
import copy
import dataclasses
import hashlib
import json
import os
import zlib

from sim05.constants import INVENTED, SPEC
from sim05.interface import Action, LATENT_NAMES

__all__ = ['ROLE_SLOTS', 'SLOT', 'N_ROLES', 'FIELDS', 'OWNER', 'ROLE_FIELDS', 'LIST_FIELDS', 'DICT_FIELDS',
           'SCALAR_FIELDS', 'RUN_ORDER', 'ACTION_TOOLS', 'GENERAL_TOOLS', 'RESEARCH_CHARGED', 'RESEARCH_FREE',
           'RESEARCH_TOOLS', 'ROLE_TOOLS', 'ALL_TOOLS', 'REJECT_ALIAS', 'LATENT_NAMES', 'Action', 'HarnessError',
           'RESEARCH_ROLE_MIN', 'TOOL_CALL_MIN', 'TOOL_CALL_MAX', 'PARAMS_PATH', 'PRICES_PATH', 'P', 'load_params',
           'params_sha256', 'load_prices', 'max_passes', 'check_roles', 'check_prices']

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(PKG_DIR, 'params.json')
PRICES_PATH = os.path.join(PKG_DIR, 'prices.json')


class HarnessError(RuntimeError):
    """Our own bug (ch09 9.1): the episode stops and is voided; never swallowed."""


# ----------------------------------------------------------------------------------------------- import-time checks
def _require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def check_roles(role_slots, owner, run_order, n_roles=None, fields=None):
    """the five role assertions of ch02 / ch10.4 (n_roles, fields default to INVENTED['n_roles'], Action fields)."""
    n_roles = INVENTED['n_roles'] if n_roles is None else n_roles
    fields = {f.name for f in dataclasses.fields(Action)} if fields is None else fields
    _require(len(role_slots) == n_roles, 'roles: %d names but INVENTED n_roles = %d' % (len(role_slots), n_roles))
    _require(all(zlib.crc32(r.encode('utf-8')) % n_roles == i for i, r in enumerate(role_slots)),
             'roles: crc32(name) % n_roles must equal the slot of every role name')
    _require(set(owner) == set(fields), 'roles: OWNER keys differ from Action fields: missing %s, extra %s'
             % (sorted(set(fields) - set(owner)), sorted(set(owner) - set(fields))))
    _require('gm' not in owner.values(), 'roles: gm owns no Action field')
    _require('gm' in role_slots and sorted(run_order) == list(range(n_roles))
             and run_order[-1] == list(role_slots).index('gm'),
             'roles: RUN_ORDER must be a permutation of the slots with gm last')


# ----------------------------------------------------------------------------------------------- roles (ch02 2.1)
ROLE_SLOTS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')
SLOT = {r: i for i, r in enumerate(ROLE_SLOTS)}
N_ROLES = INVENTED['n_roles']                       # sim05/constants.py:337 (INVENTED, not SPEC)
FIELDS = frozenset(f.name for f in dataclasses.fields(Action))
RUN_ORDER = (0, 1, 2, 4, 5, 6, 3)                   # each pass: ops merch controller cs sourcing growth, gm last

# field -> owning role (ch02 2.3); gm owns nothing
OWNER = {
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
check_roles(ROLE_SLOTS, OWNER, RUN_ORDER)           # before any table is keyed by role name

# ----------------------------------------------------------------------------------------------- tools (ch05)
# action tools per role, ch05 5.6 table order; gm has none
ACTION_TOOLS = {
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
# general tools, every role (ch05 5.7 order)
GENERAL_TOOLS = ('end_shift', 'send_message', 'read_message', 'write_notes', 'write_company_memo', 'memory_search',
                 'read_detail', 'withdraw_draft')
# research tools, every role (ch05 5.10 order): 12 charged (world research clock) + 2 free
RESEARCH_CHARGED = ('trends', 'related', 'keyword_planner', 'bid_forecast', 'rival_shops', 'rival_store',
                    'rival_page', 'traffic_estimate', 'price_history', 'supplier_search', 'wholesale_search',
                    'freight_quote')
RESEARCH_FREE = ('index_history', 'postage_quote')
RESEARCH_TOOLS = RESEARCH_CHARGED + RESEARCH_FREE
ROLE_TOOLS = {r: ACTION_TOOLS[r] + GENERAL_TOOLS + RESEARCH_TOOLS for r in ROLE_SLOTS}
ALL_TOOLS = tuple(t for r in ROLE_SLOTS for t in ACTION_TOOLS[r]) + GENERAL_TOOLS + RESEARCH_TOOLS

# ----------------------------------------------------------------------------------------------- rejected events
# e.get('field') or e.get('what') of a kind='rejected' event -> role that sent the original request (ch05 5.9).
# 32 values found by the two regexes of test_reject_alias plus 'booking' / 'auto_booking' (procurement.py:1055).
REJECT_ALIAS = {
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

# ----------------------------------------------------------------------------------------------- research clock
RESEARCH_ROLE_MIN = SPEC['research_role_min']       # 240 per role per day (constants.py:240)
TOOL_CALL_MIN, TOOL_CALL_MAX = SPEC['research_min']  # m = 10 + 20u (constants.py:240)


def _field_kinds():
    lists, dicts, scalars = set(), set(), set()
    for f in dataclasses.fields(Action):
        d = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        (lists if isinstance(d, list) else dicts if isinstance(d, dict) else scalars).add(f.name)
    return frozenset(lists), frozenset(dicts), frozenset(scalars)


LIST_FIELDS, DICT_FIELDS, SCALAR_FIELDS = _field_kinds()
ROLE_FIELDS = {r: tuple(sorted(f for f, o in OWNER.items() if o == r)) for r in ROLE_SLOTS}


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

    params: None = agent05/params.json; a path = that JSON file merged key by key over params.json; a dict = merged
    key by key over params.json (eval.py adds the run setting `usd_cap` this way, ch10.5).  The world-spec keys are
    added from sim05 (not written in params.json): cost.tool_call_min / cost.tool_call_max = SPEC['research_min'],
    research_role_min = SPEC['research_role_min'].  A given value that differs from SPEC raises ValueError.  The ch03
    price binding cost.day_open + cost.end_shift == session_overhead is asserted on every result (check_prices), so
    scaled params (ch13 13.3 x0.5 / x2) must scale both together."""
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
    check_prices(out)
    return out


def params_sha256(params=None):
    """sha256 hex of the canonical JSON of load_params(params) (sorted keys, no spaces).  prices.json is not in it."""
    doc = load_params(params)
    blob = json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def load_prices(path=None):
    """agent05/prices.json (USD per million tokens per model id, with as_of; ch08).  Callers hand the per-model entry
    to model.py, which imports no agent05 module."""
    return _read_json(PRICES_PATH if path is None else os.fspath(path))


def max_passes(params=None):
    """largest number of passes in one day: (day_minutes // session_overhead) sessions per role x N_ROLES (= 91)."""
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
    for alias, role in REJECT_ALIAS.items():
        if alias in OWNER:
            _require(OWNER[alias] == role, 'roles: REJECT_ALIAS[%r] disagrees with OWNER' % alias)


_check_tables()
P = load_params()
check_prices(P)
