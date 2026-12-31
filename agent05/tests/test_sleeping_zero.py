"""The two clocks agree every day (ch03 3.5, ch10.7, ch12.2 criterion 5).

EchoClient on world 39 for 60 days; the script staggers the roles (end_shift in_days(1 + slot mod 3)) so that on most
days some roles work and some sleep.  After every act(): world clock.used[slot] == the role's research minutes, a
sleeping slot has clock.used 0.0; clock.log all ok; nothing queued; deferred_total == 0.  The DayRec of the trace says
the same, and its ToolRecs match clock.log one to one."""
from sim05.run import run_policy

from agent05 import trace
from agent05.agent import LLMAgent
from agent05.model import EchoClient
from agent05.roles import N_ROLES, ROLE_SLOTS
from agent05.tests.conftest import load39, needs_world

pytestmark = needs_world
CHARGED = {'controller': ('rival_shops', {'c': 'toys'}), 'cs': ('rival_shops', {'c': 'accessories'})}


def stagger(ctx):
    if ctx.step in (0, 1):
        return [CHARGED.get(ctx.role) or ctx.research()]
    if ctx.step <= 3:
        return [ctx.end({'kind': 'in_days', 'n': 1 + ctx.slot % 3})]
    return []


class Checked:
    """runs the agent and checks the three conditions on the world's own tool box right after act()."""

    def __init__(self, agent):
        self.agent, self.name, self.days = agent, agent.name, []

    def act(self, t, obs):
        a = self.agent.act(t, obs)
        clk = obs.tools.clock
        dc = self.agent.ctx.clock
        awake = set(dc.slots())
        for s in range(N_ROLES):
            assert abs(float(clk.used[s]) - dc.research_used(s)) < 1e-9, (t, s)
            if s not in awake:
                assert float(clk.used[s]) == 0.0, (t, s)
        assert all(x[3] for x in clk.log), t
        assert not obs.tools.pending(), t
        assert self.agent.ctx.deferred_total == 0
        self.days.append((t, sorted(awake), len(clk.log)))
        return a


def test_sleeping_slots_stay_zero(tmp_path):
    agent = LLMAgent(39, model=EchoClient(stagger), trace_dir=str(tmp_path / 'sz'))
    pol = Checked(agent)
    res = run_policy(load39(), pol, run_seed=0, horizon=60)
    assert res.days_run == 60 and len(pol.days) == 59
    mixed = [t for t, awake, _ in pol.days if 0 < len(awake) < N_ROLES]
    assert len(mixed) >= 30                          # most days: some roles work, some sleep
    assert sum(n for _, _, n in pol.days) > 100      # plenty of research reached the world
    wakes = trace.read_wakes(tmp_path / 'sz')
    for day in trace.read_days(tmp_path / 'sz'):
        t = day['t']
        for s, role in enumerate(ROLE_SLOTS):
            assert abs(day['clock_used'][s] - day['ledger'][role]['research_used']) < 1e-9
            if day['ledger'][role]['sessions'] == 0:
                assert day['clock_used'][s] == 0.0
        recs = sorted(r['call_no'] for w in wakes if w['t'] == t for r in w['tools'])
        assert recs == [x[0] for x in day['clock_log']] and all(x[3] for x in day['clock_log'])
    st = agent.episode_stats()
    assert st['deferred_total'] == 0 and st['wake_failed'] == 0
    assert sum(st['research_calls']) == sum(n for _, _, n in pol.days)
