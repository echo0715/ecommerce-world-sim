"""Shared helpers of the agent05solo tests: world 39 loading, EchoClient episodes with a per-day Action recorder, the
--trace-dir option of test_no_latent.py (not --trace: pytest's own --trace starts the debugger)."""
import copy
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / 'worlds_v05_bank2'
WORLD39 = BANK / 'world_039.pkl'
needs_world = pytest.mark.skipif(not WORLD39.is_file(), reason='world 39 pickle not present')


def pytest_addoption(parser):
    parser.addoption('--trace-dir', action='store', default=None,
                     help='test_no_latent.py: check the trace of a real-model episode (level >= 1) in this folder')


def load39():
    from sim05.world import load_world
    return load_world(39, folder=str(BANK))


class Recorder:
    """policy wrapper: hands every act() to the agent and keeps (t, deep copy of the Action)."""

    def __init__(self, agent):
        self.agent, self.name, self.actions = agent, agent.name, []

    def act(self, t, obs):
        a = self.agent.act(t, obs)
        self.actions.append((t, copy.deepcopy(a)))
        return a


def run_echo(model='echo', horizon=60, trace_dir=None, params=None, rep=0, world=None):
    """one EchoClient episode on world 39: (Result, LLMAgent, Recorder)."""
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    agent = LLMAgent(39, params=params, model=model, rep=rep,
                     trace_dir=None if trace_dir is None else os.fspath(trace_dir))
    rec = Recorder(agent)
    res = run_policy(world if world is not None else load39(), rec, run_seed=0, horizon=horizon)
    return res, agent, rec


@pytest.fixture(scope='session')
def echo_h60(tmp_path_factory):
    """the default EchoClient h60 episode with a level-1 trace (shared by several test files)."""
    if not WORLD39.is_file():
        pytest.skip('world 39 pickle not present')
    d = tmp_path_factory.mktemp('echo_h60') / 'w39.s0.echo.r0.a0'
    res, agent, rec = run_echo(trace_dir=d)
    return dict(res=res, agent=agent, rec=rec, trace_dir=d)
