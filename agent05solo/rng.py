"""The only random source of agent05solo (ch03 3.9): keyed uniforms on Purpose.POLICY, used for neutral presentation only.

Purpose.POLICY = 30 (sim05/common.py:124) is a run-scope purpose that no world stream uses, so drawing here never
moves a world stream.  Two sub-streams: tie_break (break exact ties of a neutral sort key) and sample_order (order of
a sampled display).  No business option is ever picked by a random number.  Layer 0; sim05 names allowed:
common.stream_key, common.uniforms, common.Purpose.
"""
import numpy as np

from sim05.common import Purpose, stream_key, uniforms

AGENT_TAG = 7311
SUB = dict(tie_break=0, sample_order=1)          # fixed small ids; only add, never change


def agent_u(world_seed, run_seed, t, slot, sub, ids):
    """U[0, 1) per id for (world_seed, run_seed, day t, slot, sub-stream).  ids: uint64-castable array-like.
    Returns a float64 numpy array, a pure function of the arguments."""
    key = stream_key(world_seed, run_seed, t, Purpose.POLICY, AGENT_TAG, int(slot), SUB[sub])
    return uniforms(key, np.asarray(ids, dtype=np.uint64))
