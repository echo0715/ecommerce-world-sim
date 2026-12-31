"""World events to roles (ch04 4.4).

agent05solo: there is one role, so every event goes to it ('solo'); whether an event wakes it is decided exactly as
in agent05.  The agent05 tables are kept as the area of each event (EVENT_ROUTE, AREA_REJECT_ALIAS: the area that
owned the field in agent05); route() returns (ROLE, wakes) and route_area() the agent05 (area, wakes).

Waking is by source, not by good or bad news.  In agent05 each event goes to exactly one role, by Action field
ownership (the field whose request the event's id traces back to; world-initiated events go to the domain field's
owner):
  - kind 'rejected': e.get('field') or e.get('what') looked up in roles.AREA_REJECT_ALIAS; wakes.
  - EVENT_ROUTE[kind] = (role, wakes) for the other kinds of the four ch04 tables, plus four field-dependent kinds:
    po_received (good_units == 0 wakes sourcing, else a sourcing receipt), shipment_booked (auto=True -> sourcing,
    else ops; no wake), escrow_refund (po with an escrow claim seen -> controller, else sourcing; no wake),
    customs_entry (first PO auto-booked -> sourcing, else ops; no wake).
  - Anything else (a kind or a rejected alias not in the tables; ch04 lists tool_answer and a few module-internal
    kinds that never reach obs.events) goes, without waking, to DEFAULT_ROLE's event tape (agent05: gm, agent05solo:
    solo) and is counted
    (counts['unrouted'], counts['unrouted_kinds']).  Nothing is dropped.
EventRouter keeps the little state the field-dependent kinds need (auto-booked PO ids, PO ids with an escrow claim),
built from the events themselves; the agent holds one router per episode.
Layer 1: imports roles; no sim05.
"""
from .roles import AREA_REJECT_ALIAS, AREAS, REJECT_ALIAS, ROLE, ROLE_SLOTS

DEFAULT_ROLE = ROLE           # unrouted events: the one role; never wakes on them (agent05: gm)
DEFAULT_AREA = 'gm'           # the agent05 role of unrouted events

# kind -> (area, wakes); ch04 4.4 tables (agent05: kind -> (role, wakes))
EVENT_ROUTE = {
    # replies to our requests (wake)
    'quote': ('sourcing', True), 'counter_reply': ('sourcing', True), 'counter_refused': ('sourcing', True),
    'quote_raised': ('sourcing', True), 'sample_arrived': ('sourcing', True), 'po_confirmed': ('sourcing', True),
    'inspection_passed': ('sourcing', True), 'inspection_failed': ('sourcing', True),
    'test_passed': ('sourcing', True), 'test_failed': ('sourcing', True), 'po_refunded': ('sourcing', True),
    'credit_decision': ('controller', True), 'escrow_claim': ('controller', True),
    # world refusals and failures (wake); 'rejected' goes through REJECT_ALIAS
    'inspection_skipped': ('sourcing', True), 'po_cancelled': ('sourcing', True),
    'test_retest_unaffordable': ('sourcing', True), 'line_backordered': ('sourcing', True),
    'wholesale_terms_cancelled': ('sourcing', True),
    # receipts of our day-T0 requests (no wake)
    'inquiry_sent': ('sourcing', False), 'rfq_sent': ('sourcing', False), 'sample_ordered': ('sourcing', False),
    'counter_sent': ('sourcing', False), 'po_placed': ('sourcing', False), 'po_amended': ('sourcing', False),
    'test_started': ('sourcing', False), 'wholesale_order': ('sourcing', False),
    'wholesale_return': ('sourcing', False),
    'credit_application': ('controller', False), 'prepaid': ('controller', False),
    'threepl_signed': ('ops', False), 'bond': ('ops', False),
    # logistics and money progress (no wake)
    'inspection_done': ('sourcing', False), 'wholesale_delivered': ('sourcing', False),
    'wholesale_backorder_released': ('sourcing', False), 'wholesale_refund': ('sourcing', False),
    'wholesale_terms': ('sourcing', False),
    'balance_paid': ('controller', False), 'mca_funded': ('controller', False),
    'threepl_live': ('ops', False),
}
# kinds whose role or wake depends on the event's fields (see module docstring)
FIELD_ROUTED = ('rejected', 'po_received', 'shipment_booked', 'escrow_refund', 'customs_entry')
ALL_KINDS = tuple(sorted(set(EVENT_ROUTE) | set(FIELD_ROUTED)))
if not ({a for a, _ in EVENT_ROUTE.values()} <= set(AREAS) and DEFAULT_ROLE in ROLE_SLOTS):
    raise AssertionError('inbox: EVENT_ROUTE names an unknown area')


class EventRouter:
    """routes one episode's events day by day; holds the state of the field-dependent kinds."""

    def __init__(self):
        self.auto_pos = {}            # po_id -> auto flag of the shipment_booked that carried it
        self.claimed_pos = set()      # po ids with an escrow_claim event
        self.counts = dict(unrouted=0, unrouted_kinds={})

    def learn(self, e):
        k = e.get('kind')
        if k == 'shipment_booked':
            for p in e.get('po_ids') or ():
                self.auto_pos[p] = bool(e.get('auto'))
        elif k == 'escrow_claim' and e.get('po_id') is not None:
            self.claimed_pos.add(e.get('po_id'))

    def route(self, e):
        """(role, wakes) for one event: (ROLE, wakes of route_area); (DEFAULT_ROLE, False) and a count for anything
        not in the tables."""
        area, wakes = self.route_area(e)
        return ROLE, wakes

    def route_area(self, e):
        """(area, wakes) for one event, the agent05 routing; (DEFAULT_AREA, False) and a count for anything not in
        the tables."""
        k = e.get('kind')
        if k == 'rejected':
            alias = e.get('field') or e.get('what')
            area = AREA_REJECT_ALIAS.get(alias)
            if area is not None:
                if REJECT_ALIAS.get(alias) != ROLE:
                    raise AssertionError('inbox: REJECT_ALIAS[%r] must be the one role' % (alias,))
                return area, True
            return self._unrouted('rejected:%s' % (alias,))
        if k == 'po_received':
            return 'sourcing', e.get('good_units') == 0
        if k == 'shipment_booked':
            return ('sourcing' if e.get('auto') else 'ops'), False
        if k == 'escrow_refund':
            return ('controller' if e.get('po_id') in self.claimed_pos else 'sourcing'), False
        if k == 'customs_entry':
            pos = e.get('po_ids') or ()
            return ('sourcing' if pos and self.auto_pos.get(pos[0]) else 'ops'), False
        if k in EVENT_ROUTE:
            return EVENT_ROUTE[k]
        return self._unrouted(k)

    def _unrouted(self, label):
        self.counts['unrouted'] += 1
        kinds = self.counts['unrouted_kinds']
        kinds[str(label)] = kinds.get(str(label), 0) + 1
        return DEFAULT_AREA, False

    def ingest(self, t, events):
        """({role: [events]}, {role: [waking events]}) for day t, world order kept; every role is a key."""
        routed = {r: [] for r in ROLE_SLOTS}
        waking = {r: [] for r in ROLE_SLOTS}
        for e in events or ():
            self.learn(e)                               # a claim or booking of today counts for today's refunds
        for e in events or ():
            role, wakes = self.route(e)
            routed[role].append(e)
            if wakes:
                waking[role].append(e)
        return routed, waking


def route(event, router=None):
    """role name that receives `event` (a throwaway router when none is given: field-dependent kinds then see no
    history)."""
    return (router or EventRouter()).route(event)[0]


def ingest(t, events, router=None):
    """({role: [events]}, {role: [waking events]}) for day t.  Pass the episode's EventRouter to keep the state of
    the field-dependent kinds and the unrouted counts."""
    return (router or EventRouter()).ingest(t, events)
