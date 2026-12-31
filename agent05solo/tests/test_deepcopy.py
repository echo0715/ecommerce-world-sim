"""LLMAgent survives Sim.snapshot() (ch09 9.7, ch10.5, ch10.7): branch_run(world, LLMAgent, 30, arms={'same':
{'policy': None}}, horizon=60) runs to the end, and the branch hands the world the same Action every day as an
unforked run of the same agent (same series_hash too).  The copy drops the model client and the trace writer.
LLMAgent.from_state(export_state() as JSON) at a day boundary continues the run the same way (ch09 9.7)."""
import copy
import json

from sim05.run import branch_run

from agent05solo import trace
from agent05solo.agent import LLMAgent
from agent05solo.model import EchoClient
from agent05solo.tests.conftest import load39, needs_world, run_echo

pytestmark = needs_world
LOG = {}


class Logged:
    """keeps action strings in a module dict keyed by tag: the deep copy in the branch appends to the same list."""

    def __init__(self, agent, tag):
        self.agent, self.tag, self.name = agent, tag, agent.name

    def act(self, t, obs):
        a = self.agent.act(t, obs)
        LOG.setdefault(self.tag, []).append((t, trace.action_str(a)))
        return a


def test_branch_equals_plain_run(echo_h60):
    LOG.clear()
    out = branch_run(load39(), Logged(LLMAgent(39, model='echo'), 'branch'), 30, {'same': {'policy': None}},
                     run_seed=0, horizon=60)
    res = out['same']
    plain = echo_h60
    assert res.days_run == 60
    assert res.data['series_hash'] == plain['res'].data['series_hash'] and res.score == plain['res'].score
    assert LOG['branch'] == [(t, trace.action_str(a)) for t, a in plain['rec'].actions]


def test_copy_drops_client_and_trace(tmp_path):
    res, agent, rec = run_echo(horizon=5, trace_dir=tmp_path / 'orig')
    assert agent._model is not None and agent._trace is not None
    c = copy.deepcopy(agent)
    assert c._model is None and c._trace is None and c.trace_dir is None and c.ctx.audit.path is None
    assert c.ctx.mailroom is not agent.ctx.mailroom and c.ctx.notes == agent.ctx.notes
    assert c.model().model_id == 'echo'                          # rebuilt from the model id on first use
    assert agent.ctx.audit.path is not None


def test_branch_with_a_given_echo_client():
    """an agent built from an EchoClient object branches too: the client is deep-copied with the agent."""
    LOG.clear()
    out = branch_run(load39(), Logged(LLMAgent(39, model=EchoClient('default')), 'given'), 5,
                     {'same': {'policy': None}}, run_seed=0, horizon=10)
    res = out['same']
    plain_res, _, plain_rec = run_echo(model=EchoClient('default'), horizon=10)
    assert res.days_run == 10 and res.data['series_hash'] == plain_res.data['series_hash']
    assert LOG['given'] == [(t, trace.action_str(a)) for t, a in plain_rec.actions]
    agent = LLMAgent(39, model=EchoClient('default'))
    c = copy.deepcopy(agent)
    assert isinstance(c._model, EchoClient) and c._model is not agent._model


STATE = {}


class Exporting(Logged):
    """the base: exports its state as JSON at the end of day d - 2 (the last act before the branch point)."""

    def __init__(self, agent, tag, at):
        super().__init__(agent, tag)
        self.at = at

    def act(self, t, obs):
        a = super().act(t, obs)
        if t == self.at:
            STATE['json'] = json.dumps(self.agent.export_state())
        return a


class FromState:
    """an arm policy that builds LLMAgent.from_state(...) on its first act()."""
    name = 'llm/echo/r0'

    def __init__(self):
        self.inner = None

    def act(self, t, obs):
        if self.inner is None:
            self.inner = Logged(LLMAgent.from_state(json.loads(STATE['json']), model='echo'), 'resumed')
        return self.inner.act(t, obs)


def test_from_state_continues_the_same_run(echo_h60):
    LOG.clear()
    STATE.clear()
    out = branch_run(load39(), Exporting(LLMAgent(39, model='echo'), 'base', 28), 30,
                     {'resumed': {'policy': FromState()}}, run_seed=0, horizon=60)
    res = out['resumed']
    plain = echo_h60
    assert res.data['series_hash'] == plain['res'].data['series_hash']
    want = [(t, trace.action_str(a)) for t, a in plain['rec'].actions]
    assert LOG['base'] + LOG['resumed'] == want
