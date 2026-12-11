"""sim05 -- market simulator of world-model-spec v0.5 ("open a shop from zero").  See DESIGN.md.

    from sim05 import world, run
    w = world.load_world(1)
    res = run.run_policy(w, policies.baseline.RuleBaseline(w), run_seed=0)

Importing the package must stay light (< 1 s): only constants, common, state and interface are imported here.
"""
VERSION = '0.5.0-skeleton-rev2'  # interfaces frozen (rev 2), DESIGN.md

from . import constants, common, state, interface          # noqa: E402,F401
from .constants import CATS, SPEC, INVENTED                # noqa: E402,F401


def collect_provenance():
    """merged SPEC / INVENTED / NOT_IMPLEMENTED / SPEC_NOTES of every module (provenance.collect)."""
    from . import provenance
    return provenance.collect()
