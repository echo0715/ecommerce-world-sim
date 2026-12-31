"""Same-day re-wake through the real agent loop (ch04 4.5, ch10.7): passes, sessions and the minute books.

agent05solo: there is one role and no message tool, so nothing can wake it again the same day: every day has at most
one pass with one session.  agent05's four re-wake cases are inherently multi-role and are dropped: the ch04 example
(controller / sourcing / gm / growth messages, 3 passes), every role waking the six others (echo:spam, 13 passes),
ops and gm waking each other (23 passes), and drafts accumulating across two sessions of sourcing woken by gm.  What
is left here: one session a day over a run of the default script, and the drafts, audit rows and the world's research
book of the day's one session (several model turns)."""
from sim05.interface import Action

from agent05solo import audit, trace
from agent05solo.model import EchoClient
from agent05solo.roles import P, RESEARCH_POOL_MIN, WORLD_RESEARCH_SLOTS
from agent05solo.tests.conftest import needs_world, run_echo

pytestmark = needs_world


def run(fn, tmp_path, name, horizon=4, model=None):
    d = tmp_path / name
    res, agent, rec = run_echo(model=model or EchoClient(fn), horizon=horizon, trace_dir=d)
    return res, agent, rec, trace.read_days(d), trace.read_wakes(d)


def test_one_session_a_day(tmp_path):
    res, agent, rec, days, wakes = run(None, tmp_path, 'default', horizon=12, model=EchoClient('echo:default'))
    assert len(days) == 11
    for d in days:
        assert d['passes'] in ([], [[0]]), d['t']
        if d['passes']:
            led = d['ledger']['solo']
            assert led['sessions'] == 1 and led['spent'] <= P['day_minutes']
    awake = [d['t'] for d in days if d['passes']]
    assert [(w['t'], w['pass_no'], w['session_no'], w['role_i']) for w in wakes] == [(t, 1, 1, 0) for t in awake]
    st = agent.episode_stats()
    assert st['same_day_rewakes'] == 0 and st['sessions'] == len(awake)
    assert st['passes_hist'] == {'0': len(days) - len(awake), '1': len(awake)}
    assert st['messages_sent'] == 0 and st['at_wake_sent'] == 0 and st['sessions_by_reason'].get('at', 0) == 0


def day1(ctx):
    """day 0: tomorrow; day 1: a test request and a research call on each of two model turns, then in_days(2)."""
    if ctx.t == 0:
        return [ctx.end({'kind': 'tomorrow'})] if ctx.step == 0 else []
    if ctx.t == 1 and ctx.step < 2:
        return [('request_test', {'tid': 'T1-00%d' % (ctx.step + 1)}), ('supplier_search', {'sub': 'T1'})]
    if ctx.t == 1 and ctx.step == 2:
        return [ctx.end({'kind': 'in_days', 'n': 2})]
    return [ctx.end({'kind': 'in_days', 'n': 5})] if ctx.step == 0 else []


def test_drafts_of_the_one_session_and_the_research_pool(tmp_path):
    res, agent, rec, days, wakes = run(day1, tmp_path, 'acc')
    d1 = days[1]
    assert d1['passes'] == [[0]]
    act1 = dict(rec.actions)[1]
    assert act1.test_requests == ['T1-001', 'T1-002']
    rows = [r for r in audit.read_rows(tmp_path / 'acc' / 'decisions.jsonl') if r['day'] == 1]
    assert [(r['pass'], r['role'], r['payload']) for r in rows] == [(1, 'solo', 'T1-001'), (1, 'solo', 'T1-002')]
    assert audit.check_day(audit.read_rows(tmp_path / 'acc' / 'decisions.jsonl'), 1, act1, Action()) == []
    w = [x for x in wakes if x['t'] == 1]
    assert len(w) == 1 and w[0]['requested_day'] == 3 and w[0]['resolved_day'] == 3
    minutes = [t['minutes'] for t in w[0]['tools']]
    assert len(minutes) == 2 and all(m > 0 for m in minutes)
    # the world books each call whole on its emptiest slot: 0, then 1
    assert [e[1] for e in d1['clock_log']] == [0, 1] and [e[2] for e in d1['clock_log']] == minutes
    assert d1['clock_used'] == minutes + [0.0] * (WORLD_RESEARCH_SLOTS - 2)
    led = d1['ledger']['solo']
    assert led['research_by_slot'] == d1['clock_used'] and abs(led['research_used'] - sum(minutes)) < 1e-9
    assert led['sessions'] == 1 and RESEARCH_POOL_MIN == 1680
