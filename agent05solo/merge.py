"""Day merge (ch06 6.2): copy every Action field from its owner's draft; never sim05's merge_actions.

merge_actions dedups strings in list fields (sim05/policies/base.py:67-73); copying by owner keeps every entry in call
order.  The result does not depend on RUN_ORDER.  agent05solo: the one role owns every field, so the day's Action is a
deep copy of its draft (gm owned no field in agent05).
Layer 1: imports roles; sim05 names allowed: interface.Action only.
"""
import copy
import dataclasses

from sim05.interface import Action

from .roles import OWNER, SLOT

_DEFAULT = Action()


def trim_to_owner(slot: int, draft: Action) -> list:
    """names of non-default fields in `draft` that `slot` does not own.  Non-empty = harness bug (ch09 harness_error);
    nothing is cleared here."""
    return [f.name for f in dataclasses.fields(Action)
            if SLOT[OWNER[f.name]] != slot and getattr(draft, f.name) != getattr(_DEFAULT, f.name)]


def merge_day(drafts: dict) -> Action:
    """drafts: {slot: Action} of the day (ActionDraft.action).  Each field is deep-copied from its owner's draft;
    a missing owner leaves the default."""
    out = Action()
    for f in dataclasses.fields(Action):
        src = drafts.get(SLOT[OWNER[f.name]])
        if src is not None:
            setattr(out, f.name, copy.deepcopy(getattr(src, f.name)))
    return out
