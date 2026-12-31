"""Every world rejection is routed to the role that sent the request (ch05 5.9, ch10.7).

Reads sim05/*.py as text with the two regexes of ch05 5.9: 32 values, plus the booking pair the regexes cannot see
('auto_booking' if auto else 'booking', procurement.py) = 34; each must be a key of roles.REJECT_ALIAS.
agent05solo: every value goes to the one role 'solo' (REJECT_ALIAS); AREA_REJECT_ALIAS keeps the agent05 table
(the area that owns the field), which inbox.route_area uses.
"""
import re
from pathlib import Path

from agent05solo.roles import AREA_REJECT_ALIAS, AREAS, REJECT_ALIAS, ROLE, ROLE_SLOTS

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / 'sim05'
RE_REJECT = re.compile(r"_reject\(t, '([a-z_]+)'")
RE_WHAT = re.compile(r"what='([a-z_]+)'")
BOOKING = ('booking', 'auto_booking')

# ch05 5.9 table
TABLE = {
    'ops': ('booking', 'threepl', 'bond'),
    'merch': ('prices', 'shipfees', 'list_items', 'delist_items', 'display_order', 'promise_days'),
    'controller': ('credit_application', 'accept_mca', 'balance_payments', 'pay_balance', 'escrow_claim',
                   'shopify_plan', 'subscription'),
    'cs': ('return_rule', 'ticket_rule', 'cancel_orders', 'leniency'),
    'sourcing': ('inquiry', 'rfq', 'sample', 'counter', 'purchase_order', 'purchase_orders', 'po_amendment', 'test',
                 'wholesale_order', 'wholesale_orders', 'wholesale_return', 'auto_booking'),
    'growth': ('bids', 'budgets'),
}


def _scan():
    found = set()
    for p in sorted(SIM.glob('*.py')):
        text = p.read_text(encoding='utf-8')
        found |= set(RE_REJECT.findall(text)) | set(RE_WHAT.findall(text))
    return found


def test_regexes_find_32_values():
    found = _scan()
    assert len(found) == 32, sorted(found)
    assert not found & set(BOOKING)


def test_booking_pair_is_a_variable_in_procurement():
    text = (SIM / 'procurement.py').read_text(encoding='utf-8')
    assert "'auto_booking' if auto else 'booking'" in text


def test_all_34_values_are_routed():
    values = _scan() | set(BOOKING)
    assert len(values) == 34
    missing = sorted(values - set(REJECT_ALIAS))
    assert not missing, 'REJECT_ALIAS lacks %s' % missing
    assert set(REJECT_ALIAS) == values, sorted(set(REJECT_ALIAS) - values)


def test_alias_targets_match_ch05_table():
    want = {v: r for r, vs in TABLE.items() for v in vs}
    assert len(want) == 34
    assert AREA_REJECT_ALIAS == want
    assert set(AREA_REJECT_ALIAS.values()) <= set(AREAS) - {'gm'}
    assert REJECT_ALIAS == {v: ROLE for v in want} and set(REJECT_ALIAS.values()) == set(ROLE_SLOTS)


def test_both_event_shapes_normalise():
    """slot = e.get('field') or e.get('what') (ch05 5.9)."""
    for e in (dict(kind='rejected', day=3, field='prices', reason='x'),
              dict(kind='rejected', what='rfq', reason='y'),
              dict(kind='rejected', what='auto_booking', reason='z')):
        key = e.get('field') or e.get('what')
        assert REJECT_ALIAS[key] in ROLE_SLOTS
