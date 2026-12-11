"""sim05.provenance -- merge the value-origin registries of every module (owner WP1).

Every module defines MODULE_INVENTED (dict key -> (value, reason)), MODULE_NOT_IMPLEMENTED (list of str) and
MODULE_SPEC_NOTES (list of str).  collect() returns one dict with SPEC, INVENTED, NOT_IMPLEMENTED, SPEC_NOTES where module
entries are prefixed '<module>.'; the world pickle and every Result carry it (as v0.4 did with its four dictionaries).
"""
import importlib

MODULES = ('common', 'paths', 'ledger', 'finance', 'aftersales', 'catalogue', 'logistics', 'suppliers', 'procurement',
           'wholesale', 'fulfilment', 'demand', 'ads', 'rivals', 'calibrate', 'world', 'tools', 'policies.base',
           'policies.forecast', 'policies.baseline', 'policies.strategies', 'policies.tuning', 'sim', 'run')

MODULE_INVENTED = {}          # provenance itself invents nothing
MODULE_NOT_IMPLEMENTED = []
MODULE_SPEC_NOTES = []


def collect(modules=MODULES):
    """-> dict(SPEC=..., INVENTED=..., NOT_IMPLEMENTED=[...], SPEC_NOTES=[...]) merged over constants and `modules`.

    Modules that fail to import are listed under 'import_errors' (never raises).  Module INVENTED keys are prefixed
    '<module>.'; list entries of NOT_IMPLEMENTED / SPEC_NOTES are prefixed '<module>: '.  Module order is `modules`
    order and keys inside a module are sorted (D97), so the merged dict is deterministic."""
    from . import constants as K
    out = dict(SPEC=dict(K.SPEC), INVENTED=dict(K.INVENTED), NOT_IMPLEMENTED=list(K.NOT_IMPLEMENTED),
               SPEC_NOTES=list(K.SPEC_NOTES), import_errors={}, modules=[])
    for m in modules:
        try:
            mod = importlib.import_module('.' + m, __package__)
        except Exception as e:                                       # noqa: BLE001 -- never raises (docstring)
            out['import_errors'][m] = '%s: %s' % (type(e).__name__, e)
            continue
        out['modules'].append(m)
        inv = getattr(mod, 'MODULE_INVENTED', None) or {}
        for k in sorted(inv, key=str):
            out['INVENTED']['%s.%s' % (m, k)] = inv[k]
        for s in getattr(mod, 'MODULE_NOT_IMPLEMENTED', None) or []:
            out['NOT_IMPLEMENTED'].append('%s: %s' % (m, s))
        for s in getattr(mod, 'MODULE_SPEC_NOTES', None) or []:
            out['SPEC_NOTES'].append('%s: %s' % (m, s))
    return out


def check_no_conflicts(merged):
    """assert no INVENTED key duplicates a SPEC key (a value is either pinned by the spec or invented, never both).

    Compares the architect-level INVENTED keys and the base names (after the module prefix) of module keys with the SPEC
    keys.  Returns True; raises AssertionError listing every conflict."""
    spec = set(merged['SPEC'])
    bad = sorted(k for k in merged['INVENTED'] if k.rsplit('.', 1)[-1] in spec)
    assert not bad, 'INVENTED keys that duplicate SPEC keys: %s' % ', '.join(bad)
    return True
