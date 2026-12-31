"""The two clocks agree every day (ch03 3.5, ch10.7, ch12.2 criterion 5).

agent05solo: one role whose research calls the world books on the 7 slots of its own pool (role=None).  EchoClient on
world 39 for 60 days; the script sleeps on some days (end_shift in_days(1 + t mod 3); agent05 staggered seven roles by
slot).  After every act(): world clock.used[world slot] == the role's research_by_slot of that slot; on a day the role
sleeps every world slot is 0.0; clock.log all ok; nothing queued; deferred_total == 0.  The DayRec of the trace says
the same, and its ToolRecs match clock.log one to one."""
from sim05.run import run_policy

from agent05solo import trace
from agent05solo.agent import LLMAgent
from agent05solo.model import EchoClient
from agent05solo.roles import AREAS, N_ROLES, ROLE_SLOTS, WORLD_RESEARCH_SLOTS
from agent05solo.tests.conftest import load39, needs_world

pytestmark = needs_world


def stagger(ctx):
    if ctx.step in (0, 1):
        return [('rival_shops', {'c': 'toys'}), ('rival_shops', {'c': 'accessories'})] + \
            [ctx.research(charged=True, area=a) for a in AREAS]
    if ctx.step <= 3:
        return [ctx.end({'kind': 'in_days', 'n': 1 + ctx.t % 3})]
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
        mine = dc.research_by_world_slot()
        assert len(mine) == len(clk.used) == WORLD_RESEARCH_SLOTS
        for w in range(WORLD_RESEARCH_SLOTS):
            assert float(clk.used[w]) == mine[w], (t, w)                 # bit-equal
            if not awake:
                assert float(clk.used[w]) == 0.0, (t, w)
        assert abs(float(clk.used.sum()) - sum(dc.research_used(s) for s in range(N_ROLES))) < 1e-6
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
    asleep = [t for t, awake, _ in pol.days if not awake]
    assert len(asleep) >= 15 and len(asleep) < len(pol.days) - 15         # some days awake, some asleep
    assert sum(n for _, _, n in pol.days) > 100      # plenty of research reached the world
    assert {w for d in trace.read_days(tmp_path / 'sz') for w in (x[1] for x in d['clock_log'])} >= {0, 1, 2, 3, 4}
    wakes = trace.read_wakes(tmp_path / 'sz')
    for day in trace.read_days(tmp_path / 'sz'):
        t = day['t']
        led = day['ledger'][ROLE_SLOTS[0]]
        assert day['clock_used'] == led['research_by_slot']
        assert abs(sum(day['clock_used']) - led['research_used']) < 1e-9
        if led['sessions'] == 0:
            assert day['clock_used'] == [0.0] * WORLD_RESEARCH_SLOTS
        recs = sorted(r['call_no'] for w in wakes if w['t'] == t for r in w['tools'])
        assert recs == [x[0] for x in day['clock_log']] and all(x[3] for x in day['clock_log'])
    st = agent.episode_stats()
    assert st['deferred_total'] == 0 and st['wake_failed'] == 0
    assert sum(st['research_calls']) == sum(n for _, _, n in pol.days)
