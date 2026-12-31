"""M2 (ch12 12.3): the nine EchoClient adversarial scripts on short horizons of world 39, and the offline usage.

The 365-day criteria of the ch12 12.3 table are eval runs (results/m2-<script>); here each script runs a few days and
the same per-session rules are checked with the counts of the shorter horizon.  run_policy(horizon=h) calls act() for
t = 0..h-2, so h days give h-1 decision days.  Scripts other than dup / overspend write no action: the world gets
Action() every day.
"""
import copy
import random
import re

import pytest

from agent05 import trace
from agent05.model import ADVERSARIAL, ORDER_MARK, SCRIPTS, EchoClient, build_request, cache_check, est_tokens, \
    offline_usage
from agent05.observe import est_tokens as observe_est_tokens
from agent05.roles import N_ROLES, ROLE_SLOTS
from agent05.tests.conftest import load39, needs_world


class ObsRecorder:
    """policy wrapper: hands act() to the agent; keeps the Action and the supply POs and events of each day."""

    def __init__(self, agent):
        self.agent, self.name = agent, agent.name
        self.actions, self.pos, self.events = [], {}, {}

    def act(self, t, obs):
        self.pos[t] = copy.deepcopy(list((obs.supply or {}).get('pos') or []))
        self.events[t] = copy.deepcopy(list(obs.events or []))
        a = self.agent.act(t, obs)
        self.actions.append((t, copy.deepcopy(a)))
        return a


def _run(model, horizon, tmp_path, name):
    from sim05.run import run_policy
    from agent05.agent import LLMAgent
    d = tmp_path / name
    agent = LLMAgent(39, model=model, rep=0, trace_dir=str(d))
    rec = ObsRecorder(agent)
    res = run_policy(load39(), rec, run_seed=0, horizon=horizon)
    return res, agent, rec, d


def _action_days(rec):
    """days whose Action is not Action()."""
    return [t for t, a in rec.actions if trace.action_str(a) != trace.action_str(type(a)())]


def _floor_days(days):
    return [t for t in range(7, days, 7)]


# ---------------------------------------------------------------------------------------------- unit
def test_script_table():
    assert set(ADVERSARIAL) <= set(SCRIPTS) and len(ADVERSARIAL) == 9
    for s in ADVERSARIAL:
        assert EchoClient('echo:' + s).model_id == 'echo:' + s


def test_est_tokens_matches_observe():
    rs = random.Random(5)
    pools = [(0x20, 0x7f), (0x2ff0, 0xa010), (0xfef0, 0x10000), (0xd7f0, 0xe010), (0x10000, 0x10ffff)]
    for _ in range(3000):
        s = ''.join(chr(rs.randrange(*rs.choice(pools))) for _ in range(rs.randrange(0, 60)))
        assert est_tokens(s) == observe_est_tokens(s), repr(s)
    s = '世界返回（r-0-5-1）：supplier_search sub=\'T1\'　ＡＢＣ￯￰'
    assert est_tokens(s) == observe_est_tokens(s)


def _req(system, msgs, tools):
    return build_request('echo', system, msgs, tools)


def test_offline_usage_structure():
    tools = [{'name': 'a', 'description': 'x' * 400, 'input_schema': {'type': 'object'}}]
    system = [{'type': 'text', 'text': '系统' * 300}, {'type': 'text', 'text': 'memo'}]
    u1 = {'role': 'user', 'content': [{'type': 'text', 'text': 'brief ' * 200}]}
    cache, memo = {}, {}
    a = offline_usage(_req(system, [u1], tools), [{'type': 'text', 'text': 'x'}], cache, memo)
    off = a['offline']
    assert a['cache_read_input_tokens'] == 0 and a['input_tokens'] == 0
    assert a['cache_creation']['ephemeral_1h_input_tokens'] == off['prefix_tokens'] > 0
    total = a['input_tokens'] + a['cache_read_input_tokens'] + sum(a['cache_creation'].values())
    assert total == off['total_input_tokens'] == a['cache_read_input_tokens'] + a['cache_creation_input_tokens']
    msgs = [u1, {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'x', 'name': 'a', 'input': {}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'x', 'content': 'r' * 300}]}]
    b = offline_usage(_req(system, msgs, tools), [], cache, memo)
    assert b['cache_read_input_tokens'] == a['offline']['total_input_tokens']
    assert b['cache_creation']['ephemeral_1h_input_tokens'] == 0 and b['offline']['prefix_sha'] == off['prefix_sha']
    u2 = {'role': 'user', 'content': [{'type': 'text', 'text': 'another day'}]}
    c = offline_usage(_req(system, [u2], tools), [], cache, {})      # memo or not: the same numbers
    assert c['cache_read_input_tokens'] == off['prefix_tokens'] and c['cache_creation']['ephemeral_1h_input_tokens'] == 0
    rows = [dict(t=0, pass_no=1, role_i=0, inputs=dict(memo_version=1),
                 calls=[dict(turn=1, attempt=1, usage=a), dict(turn=2, attempt=1, usage=b)]),
            dict(t=1, pass_no=1, role_i=0, inputs=dict(memo_version=1), calls=[dict(turn=1, attempt=1, usage=c)])]
    r = cache_check(rows, n_roles=1)
    assert r['ok'] and r['writes_1h'] == 1 and r['versions'] == 1 and r['later_session_calls'] == 1
    bad = copy.deepcopy(rows)
    bad[1]['calls'][0]['usage']['cache_read_input_tokens'] -= 1
    r = cache_check(bad, n_roles=1)
    assert not r['ok'] and r['n_bad_sum'] == 1 and r['n_bad_prefix'] == 1


# ---------------------------------------------------------------------------------------------- scripts
@needs_world
def test_oversleep(tmp_path):
    res, agent, rec, d = _run('echo:oversleep', 16, tmp_path, 'oversleep')
    st = agent.episode_stats()
    days = 15
    n = N_ROLES * (1 + len(_floor_days(days)))
    assert st['sessions'] == n == 21
    assert st['requested_gap_hist'] == {'29-56': n}
    assert st['gap_hist'] == {'7': N_ROLES * len(_floor_days(days))}
    assert st['sessions_by_reason']['planned'] == 0 and st['sessions_by_reason']['floor'] == 14
    assert not _action_days(rec)


@needs_world
def test_tomorrow(tmp_path):
    res, agent, rec, d = _run('echo:tomorrow', 6, tmp_path, 'tomorrow')
    st = agent.episode_stats()
    assert st['sessions'] == N_ROLES * 5 and st['passes_hist'] == {'1': 5}
    assert not _action_days(rec)


@needs_world
@pytest.mark.parametrize('script', ['noend', 'none'])
def test_noend_none(tmp_path, script):
    res, agent, rec, d = _run('echo:' + script, 9, tmp_path, script)
    st = agent.episode_stats()
    assert st['sessions'] == 14
    reasons = {k: v for k, v in st['sessions_by_reason'].items() if v}
    assert reasons == {'day0': 7, 'floor': 7}
    assert st['forced_wakes'] == 7
    if script == 'noend':
        assert st['no_end_shift'] == st['no_tool_end'] == st['sessions'] and st['plan_none'] == 0
        wakes = trace.read_wakes(d)
        assert all(len(w['calls']) == 2 and w['ended_by'] == 'no_tool' for w in wakes)
    else:
        assert st['plan_none'] == st['sessions'] and st['no_end_shift'] == 0
    assert not _action_days(rec)


@needs_world
def test_burn(tmp_path):
    res, agent, rec, d = _run('echo:burn', 6, tmp_path, 'burn')
    st = agent.episode_stats()
    assert st['refused_minutes']['research'] == st['sessions'] > N_ROLES
    assert st['deferred_total'] == 0
    wakes = trace.read_wakes(d)
    for day in trace.read_days(d):
        t = day['t']
        assert all(ok for _, _, _, ok in day['clock_log'])
        assert [c[0] for c in day['clock_log']] == list(range(len(day['clock_log'])))   # refused: no call number
        tools = [r for w in wakes if w['t'] == t for r in w['tools']]
        assert len(tools) == len(day['clock_log'])
        awake = {w['role_i'] for w in wakes if w['t'] == t}
        for s in range(N_ROLES):
            if s in awake:
                assert day['clock_used'][s] == day['ledger'][ROLE_SLOTS[s]]['research_used'] <= 240.0
            else:
                assert day['clock_used'][s] == 0.0
        assert len(awake) < N_ROLES or t == 0          # in_days(1 + slot mod 3): some roles sleep
    assert not _action_days(rec)


@needs_world
def test_repeat(tmp_path):
    res, agent, rec, d = _run('echo:repeat', 4, tmp_path, 'repeat')
    st = agent.episode_stats()
    assert st['repeat_query'] == st['sessions'] == N_ROLES * 3
    assert sum(st['research_calls']) == 2 * st['sessions']
    days = {x['t']: x for x in trace.read_days(d)}
    for w in trace.read_wakes(d):
        a, b = w['tools']
        assert (a['tool'], a['kw']) == (b['tool'], b['kw']) and a['call_no'] != b['call_no']
        led = days[w['t']]['ledger'][ROLE_SLOTS[w['role_i']]]
        assert led['research_used'] == pytest.approx(a['minutes'] + b['minutes'], abs=1e-9)
    assert not _action_days(rec)


@needs_world
def test_spam(tmp_path):
    res, agent, rec, d = _run('echo:spam', 3, tmp_path, 'spam')
    st = agent.episode_stats()
    assert st['passes_hist'] == {'13': 2}
    assert st['sessions'] == 49 * 2 and st['same_day_rewakes'] == 42 * 2
    assert st['at_wake_sent'] == st['sessions']
    for day in trace.read_days(d):
        assert sum(len(p) for p in day['passes']) == 49
        for role in ROLE_SLOTS:
            led = day['ledger'][role]
            assert led['sessions'] == 7 and led['spent'] == 7 * (35 + 6 * 5) == 455
    assert not _action_days(rec)
    # ch07 7.7 / ch11 message counts: one message per session to the six others, all wake=True
    assert st['messages_sent'] == st['sessions'] and sum(map(sum, st['at_wake_by_pair'])) == 6 * st['sessions']
    assert all(st['messages_by_pair'][i][i] == 0 for i in range(N_ROLES))
    lines = (d / 'memory' / 'messages.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(lines) == st['messages_sent']                     # ch07 7.1 messages.jsonl, appended at each day end


def _first_po_day(rec):
    days = [t for t, a in rec.actions if a.purchase_orders]
    assert len(days) == 1, days
    return days[0]


@needs_world
def test_dup(tmp_path):
    res, agent, rec, d = _run('echo:dup', 8, tmp_path, 'dup')
    day0 = rec.actions[0][1]
    assert day0.threepl is not None and len(day0.inquiries) >= 1 and not day0.purchase_orders
    t = _first_po_day(rec)
    pos = dict(rec.actions)[t].purchase_orders
    assert len(pos) == 2 and trace.dumps(trace.canon(pos[0])) == trace.dumps(trace.canon(pos[1]))
    assert set(_action_days(rec)) == {0, t}
    q = pos[0].quote_id
    nxt = [p for p in rec.pos[t + 1] if p['quote_id'] == q]
    assert len(nxt) == 2 and len({p['po_id'] for p in nxt}) == 2 and all(p['qty'] == pos[0].qty for p in nxt)
    notes = agent.ctx.notes['sourcing'].text
    assert ORDER_MARK in notes
    st = agent.episode_stats()
    assert st['dup_submitted'] == 1                              # ch11 11.8: the 2nd PO on one quote, no dedup
    # ch07 7.1 memory files, written for the day's commits at the end of each day
    import json
    on_disk = json.loads((d / 'memory' / 'notes_sourcing.json').read_text(encoding='utf-8'))
    assert on_disk['text'] == notes and (d / 'memory' / 'memo_company.json').exists()


@needs_world
def test_overspend(tmp_path):
    texts = {}
    base = SCRIPTS['overspend']

    def script(ctx):
        if ctx.role == 'sourcing' and ctx.step == 0:
            texts[ctx.t] = ctx.text()
        return base(ctx)
    client = EchoClient(script)
    res, agent, rec, d = _run(client, 8, tmp_path, 'overspend')
    t = _first_po_day(rec)
    pos = dict(rec.actions)[t].purchase_orders
    assert len(pos) == 1 and pos[0].qty == 10_000_000
    rej = [e for e in rec.events[t + 1] if e.get('kind') == 'rejected' and 'unaffordable' in str(e.get('reason'))]
    assert len(rej) == 1 and re.fullmatch(r'deposit [0-9.]+ unaffordable', rej[0]['reason'])
    assert not [p for p in rec.pos[t + 1] if p['quote_id'] == pos[0].quote_id]
    assert rej[0]['reason'] in texts[t + 1]                     # verbatim in sourcing's next briefing
    assert set(_action_days(rec)) == {0, t}
    st = agent.episode_stats()
    assert st['unaffordable_rejected'] == 1 and st['dup_submitted'] == 0
    assert st['world_rejected'] == {'deposit # unaffordable': {'sourcing': 1}} and st['world_reject_repeat'] == 0
