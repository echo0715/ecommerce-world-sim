"""sim05.policies.base -- policy plumbing (owner WP6)."""
import copy
from dataclasses import fields

from ..interface import Action
from ..constants import SPEC

MODULE_INVENTED = {}
MODULE_NOT_IMPLEMENTED = []
MODULE_SPEC_NOTES = [
    's13 / s10: do-nothing cancels every cancellable subscription on day 0 (Shopify "off", domain, and apps / office / '
    'accounting / bop / cyber, which are off already); state fee and registered agent cannot be cancelled (s13).',
]

# subscriptions the agent can switch (s13); 'shopify' goes through Action.shopify_plan
CANCELLABLE_SUBS = ('apps', 'office', 'accounting', 'bop', 'cyber', 'domain')


class DoNothingPolicy:
    """s14 / DD 5.3: day 0 cancels Shopify, domain and every cancellable subscription; never selects a 3PL, lists, bids
    or orders.  Score = -FV of the state fee and registered agent ($47 / month) to T+182 (row R36)."""
    name = 'do_nothing'

    def __init__(self, world=None):
        self.world = None            # never reads the world (public constants are not needed)

    def act(self, t, obs) -> Action:
        a = Action()
        if int(t) == 0:
            a.shopify_plan = 'off'
            a.subscriptions = {k: False for k in CANCELLABLE_SUBS}
        return a


class PolicyWrapper:
    """base policy + one deviation: subclasses override `modify(t, obs, action) -> action` (strategies, probes).
    `name` = base name + '+' + deviation."""
    name = 'wrapper'
    deviation = 'identity'

    def __init__(self, base, **params):
        self.base = base
        self.params = dict(params)
        dev = self.params.pop('deviation', None) or getattr(type(self), 'deviation', 'identity')
        self.deviation = dev
        self.name = '%s+%s' % (getattr(base, 'name', 'policy'), dev)

    def act(self, t, obs) -> Action:
        return self.modify(t, obs, self.base.act(t, obs))

    def modify(self, t, obs, action):
        return action

    def named(self, name):
        """set the policy name (strategy id) and return self."""
        self.name = name
        return self

    def __getattr__(self, item):
        # delegate read access (e.g. `estimate`, `state`) to the wrapped policy
        d = self.__dict__
        if item.startswith('__') or 'base' not in d or item in ('base', 'params', 'deviation', 'name'):
            raise AttributeError(item)
        return getattr(d['base'], item)


def _merge_list(x, y):
    out = list(x)
    for v in y:
        if isinstance(v, str) and v in out:
            continue
        out.append(v)
    return out


def merge_actions(a, b):
    """field-wise merge of two Actions (b wins on conflicts).

    dict fields: a updated by b; list fields: concatenated (strings de-duplicated, e.g. list_items); scalar / Optional
    fields: b's value unless it is the default (None / False for accept_mca)."""
    out = copy.copy(a)
    for f in fields(Action):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, dict):
            d = dict(va)
            d.update(vb or {})
            setattr(out, f.name, d)
        elif isinstance(va, list):
            setattr(out, f.name, _merge_list(va, vb or []))
        elif f.name == 'accept_mca':
            setattr(out, f.name, bool(va) or bool(vb))
        else:
            setattr(out, f.name, va if vb is None else vb)
    return out


def subs_price(name):
    return SPEC['subs'].get(name, 0.0)
