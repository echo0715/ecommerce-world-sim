"""WP6 test of the observation boundary (DESIGN.md 4.1): walk the observation tree and fail on any name in
interface.LATENT_NAMES.  `latent_hits` is the walker (also usable by WP7 / WP8 hooks, R57 "no latent names in the
observation").  The real Sim observation is walked when sim.Sim is implemented; until then the test of it is skipped
and the MiniSim observation of test_policies (the WP6 integration fake) is walked instead.

Walk rules: dict keys (str) and dataclass field names are checked and their values recursed; lists / tuples / sets are
recursed; numpy arrays, numbers and strings are leaves; any other object (e.g. tools.ToolBox and its state) is walked
through its PUBLIC attributes only -- names with a leading underscore are private by convention (the ToolBox keeps
the SimView, which reaches the world, in `_view`; policies use the tool methods only).
"""
import dataclasses

import numpy as np
import pytest

from sim05.interface import LATENT_NAMES, Observation, Action, PUBLIC, Calendar
from sim05.constants import CATS


def latent_hits(obj, path='obs', seen=None, out=None):
    """list of paths where a LATENT_NAMES name appears as a dict key, dataclass field or public attribute."""
    seen = set() if seen is None else seen
    out = [] if out is None else out
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, np.generic)):
        return out
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = '%s[%r]' % (path, k)
            if isinstance(k, str) and k in LATENT_NAMES:
                out.append(p)
            latent_hits(v, p, seen, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for i, v in enumerate(obj):
            latent_hits(v, '%s[%d]' % (path, i), seen, out)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            p = '%s.%s' % (path, f.name)
            if f.name in LATENT_NAMES:
                out.append(p)
            latent_hits(getattr(obj, f.name), p, seen, out)
    elif hasattr(obj, '__dict__') and not callable(obj):
        for k, v in vars(obj).items():
            if k.startswith('_'):
                continue
            p = '%s.%s' % (path, k)
            if k in LATENT_NAMES:
                out.append(p)
            latent_hits(v, p, seen, out)
    return out


def test_walker_catches_planted_latent_names():
    class Box:
        def __init__(self):
            self.ok = dict(a=1)
            self.q_rev = 0.02
            self._view = dict(alpha=1.0)                                # private: skipped
    cal = Calendar(day=0, doy=0, weekday=0, month=0, year=1, business_day=True, holiday=False)
    obs = Observation(calendar=cal, public=dict(constants=PUBLIC), today={}, books={},
                      shop=dict(listed={'T1-001': dict(p=1.0, alpha=3.0)}), sales={}, ads={},
                      supply=dict(quotes=[dict(c0=1.0)]), finance={}, tools=Box(), events=[])
    hits = latent_hits(obs)
    assert any(h.endswith("['alpha']") for h in hits)
    assert any(h.endswith("['c0']") for h in hits)
    assert any(h.endswith('.q_rev') for h in hits)
    assert not any('_view' in h for h in hits)


def test_frozen_field_names_are_public():
    assert not (set(Observation.__dataclass_fields__) & LATENT_NAMES)
    assert not (set(Action.__dataclass_fields__) & LATENT_NAMES)
    assert not (set(PUBLIC) & LATENT_NAMES)


def test_minisim_observations_have_no_latent_names(monkeypatch):
    import test_policies as TP
    from sim05 import logistics as LG
    monkeypatch.setattr(LG, 'freight', TP._stub_freight)
    monkeypatch.setattr(LG, 'transit_days_range', TP._stub_transit)
    monkeypatch.setattr(LG, 'customs_fees', TP._stub_customs)
    from sim05.policies.baseline import RuleBaseline
    w = TP._world()
    pol = RuleBaseline(w)
    sim = TP.MiniSim(w, pol, days=120)
    a = Action()
    walked = 0
    for t in range(120):
        sim.t = t
        sim.apply(t, a)
        sim.events(t)
        sim.demand(t)
        obs = sim.observe(t)
        a = pol.act(t, obs)
        if t % 10 == 0 or t in (1, 2):
            hits = latent_hits(obs)
            assert not hits, hits[:5]
            walked += 1
    assert walked >= 12
    # the tool answers collected during the run (tool state on the observation) were walked as well
    assert obs.tools.state.n_charged > 20


def test_real_sim_observation_has_no_latent_names():
    """walks the WP7 observation (real Sim on fakes.tiny_world)."""
    from sim05 import fakes
    from sim05.policies.base import DoNothingPolicy
    from sim05 import sim as SM
    w = fakes.tiny_world()
    hits = []

    class Walker(DoNothingPolicy):
        name = 'walker'

        def act(self, t, obs):
            hits.extend(latent_hits(obs))
            return super().act(t, obs)
    s = SM.Sim(w, Walker(), run_seed=0, options=dict(horizon=5, compute_do_nothing=False))
    s.run(until=5)
    assert not hits, hits[:5]


def test_real_sim_fields_the_baseline_reads():
    """the observation fields policies/baseline.py relies on, on the WP7 Sim (audit M1 / M2 / L1 / H1: loan product
    keys and the credit menu, prime, on-hand rows of unlisted items, PO fields and stages, po_received events)."""
    from sim05 import fakes, ledger, procurement
    from sim05 import sim as SM
    from sim05.policies.baseline import RuleBaseline, loan_rates
    w = fakes.tiny_world()
    seen = dict(obs=[], events=[], pending_age=[])

    class Rec(RuleBaseline):
        def act(self, t, obs):
            a = super().act(t, obs)
            seen['obs'].append((t, obs))
            seen['events'].extend(e for e in (obs.events or []) if isinstance(e, dict))
            seen['pending_age'].extend(t - pr['day'] for pr in self.pending_po.values())
            return a
    pol = Rec(w)
    s = SM.Sim(w, pol, run_seed=0, options=dict(horizon=60, compute_do_nothing=False))
    s.run(until=60)
    t, obs = seen['obs'][-1]
    menu = obs.public['credit_menu']
    assert set(menu) <= set(ledger.PRODUCTS) and 'bank_line' in menu
    prime = obs.today['indices']['prime']
    assert 0 < prime < 1                                              # annual
    r = loan_rates(obs)
    exp = menu['bank_line'].get('apr', prime + menu['bank_line'].get('spread_over_prime', 0.045))
    assert abs(r['bank_line'] - exp) < 1e-12 and r['bank_line'] > r['sba_micro']
    assert set(obs.books.get('loans') or {}) <= set(ledger.PRODUCTS)
    rows = list((obs.shop.get('inventory') or {}).values()) + list((obs.shop.get('listed') or {}).values())
    assert rows and all('on_hand' in x for x in rows)
    pos = [p for _, o in seen['obs'] for p in (o.supply.get('pos') or [])]
    assert pos, 'the baseline placed no PO in 60 days'
    for p in pos:
        assert {'po_id', 'quote_id', 'supplier_id', 'tid', 'kind', 'stage', 'day'} <= set(p)
        assert p['stage'] in procurement.PO_STAGES
    for e in seen['events']:
        if e.get('kind') == 'po_received':
            assert e.get('po_id') is not None
    assert all(a <= 3 for a in seen['pending_age'])                   # requested POs become visible (H1 bookkeeping)
