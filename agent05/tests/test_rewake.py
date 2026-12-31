"""Same-day re-wake through the real agent loop (ch04 4.5, ch10.7): passes, sessions and the minute books.

EchoClient scripts on world 39 (no world events in these few days, so wakes come from day 0, plan days and @):
 1. the ch04 example: first pass controller, sourcing, growth -> 3 passes, 6 sessions, the table pass by pass;
 2. every session wakes the six others: 13 passes, 49 sessions, 7 per role, 455 minutes each, the pass lists; the
    last recipients (25 minutes left: the six roles gm wrote to in pass 13) carried to the next day with reason 'at';
    episode totals (sessions, same_day_rewakes, at_wake_sent, passes_hist, message pairs);
 3. a later recipient in the same pass sees the message when it runs, no extra session (inside case 1);
 4. ops and gm wake only each other: 23 passes, 24 sessions, 12 each, 480 minutes each, ops in passes 1, 2, 4 .. 22,
    gm in 1, 3 .. 23; gm's last message carried to ops' next day ('at'); passes_hist counts 23;
 5. drafts accumulate across the sessions of a day, the last end_shift sets the plan, one research slot per day."""
from sim05.interface import Action

from agent05 import audit, trace
from agent05.model import EchoClient
from agent05.roles import ROLE_SLOTS, RUN_ORDER, SLOT
from agent05.tests.conftest import needs_world, run_echo

pytestmark = needs_world
OPS, MERCH, CTRL, GM, CS, SRC, GROWTH = range(7)


def msg(to, wake=True, text='x'):
    return ('send_message', {'to': list(to), 'text': text, 'wake': wake})


def scripted(day1, day0_tomorrow, later=None):
    """day 0: roles in day0_tomorrow plan day 1, the rest in_days(5); day 1: day1(ctx) -> calls of the session,
    end_shift appended (default in_days(5)); later days: end_shift in_days(5) only."""
    def fn(ctx):
        if ctx.step > 0:
            return []
        if ctx.t == 0:
            return [ctx.end({'kind': 'tomorrow'} if ctx.role in day0_tomorrow else {'kind': 'in_days', 'n': 5})]
        if ctx.t == 1:
            calls, nw = day1(ctx)
            return list(calls) + [ctx.end(nw or {'kind': 'in_days', 'n': 5})]
        return (later or (lambda c: []))(ctx) + [ctx.end({'kind': 'in_days', 'n': 5})]
    return fn


def run(fn, tmp_path, name, horizon=4, model=None):
    d = tmp_path / name
    res, agent, rec = run_echo(model=model or EchoClient(fn), horizon=horizon, trace_dir=d)
    return res, agent, rec, trace.read_days(d), trace.read_wakes(d)


def day_wakes(wakes, t):
    return [w for w in wakes if w['t'] == t]


# ----------------------------------------------------------------------------------------------- case 1 and 3
def ch04_day1(ctx):
    if ctx.role == 'controller' and ctx.pass_no == 1:
        return [msg(['gm'], True, 'q'), msg(['sourcing'], True, 'f')], None
    if ctx.role == 'sourcing':
        return [msg(['controller'], False, 'r')], None
    if ctx.role == 'gm':
        return [msg(['controller'], True, 'a'), msg(['growth'], True, 'n')], None
    return [], None


def test_ch04_example(tmp_path):
    res, agent, rec, days, wakes = run(scripted(ch04_day1, ('controller', 'sourcing', 'growth')), tmp_path, 'ch04')
    assert days[0]['passes'] == [[0, 1, 2, 4, 5, 6, 3]]
    assert days[1]['passes'] == [[CTRL, SRC, GROWTH], [GM], [CTRL, GROWTH]]
    w1 = day_wakes(wakes, 1)
    assert len(w1) == 6
    count = {}
    for w in w1:
        count[w['role_i']] = count.get(w['role_i'], 0) + 1
    assert count == {CTRL: 2, SRC: 1, GROWTH: 2, GM: 1}
    by = {(w['pass_no'], w['role_i']): w for w in w1}
    assert by[(1, CTRL)]['wake_reasons'] == ['planned'] and by[(2, GM)]['wake_reasons'] == ['at']
    assert by[(3, CTRL)]['wake_reason'] == 'at' and by[(3, GROWTH)]['session_no'] == 2
    assert by[(3, GROWTH)]['wake_reasons'] == ['at'] and by[(1, GROWTH)]['wake_reasons'] == ['planned']
    led = days[1]['ledger']
    assert led['controller']['sessions'] == 2 and led['controller']['spent'] == 35 + 10 + 35
    assert led['gm']['spent'] == 35 + 10 and led['sourcing']['spent'] == 35 + 5 and led['growth']['spent'] == 70
    mr = agent.ctx.mailroom
    sent = {m.text: m for m in mr.messages.values() if m.day_sent == 1}
    # case 3: sourcing runs after controller in pass 1 and sees 'f' in its inbox; no extra session
    assert sent['f'].msg_id in by[(1, SRC)]['inputs']['inbox']
    # pass 3: controller sees gm's answer and sourcing's no-wake message
    assert {sent['a'].msg_id, sent['r'].msg_id} <= set(by[(3, CTRL)]['inputs']['inbox'])
    assert sent['n'].msg_id in by[(3, GROWTH)]['inputs']['inbox'] and not sent['r'].wake
    assert agent.episode_stats()['same_day_rewakes'] == 3
    ms = mr.stats()
    assert ms['at_wake_by_pair'][CTRL][GM] == ms['at_wake_by_pair'][GM][CTRL] == ms['at_wake_by_pair'][GM][GROWTH] == 1
    assert ms['messages_by_pair'][SRC][CTRL] == 1 and ms['at_wake_by_pair'][SRC][CTRL] == 0


# ----------------------------------------------------------------------------------------------- case 2
def test_everyone_wakes_everyone(tmp_path):
    res, agent, rec, days, wakes = run(None, tmp_path, 'spam', horizon=3, model=EchoClient('echo:spam'))
    no_gm, no_growth = [s for s in RUN_ORDER if s != GM], [s for s in RUN_ORDER if s != GROWTH]
    expect = [list(RUN_ORDER)] + [no_gm, no_growth] * 3 + [[GROWTH], [GM]] * 3
    assert len(days) >= 2
    for d in days:
        assert d['passes'] == expect, d['t']
        assert len(d['passes']) == 13 and sum(len(p) for p in d['passes']) == 49
        for role in ROLE_SLOTS:
            led = d['ledger'][role]
            assert led['sessions'] == 7 and led['spent'] == 455.0 and led['left'] == 25.0
    w1 = {w['role_i']: w for w in day_wakes(wakes, 1) if w['pass_no'] == 1}
    carried = sorted(s for s, w in w1.items() if 'at' in w['wake_reasons'])
    assert carried == sorted(no_gm)                     # gm's pass-13 message: 25 minutes left -> tomorrow, 'at'
    assert all(w1[s]['wake_reasons'] == ['at', 'planned'] and w1[s]['wake_reason'] == 'at' for s in carried)
    assert w1[GM]['wake_reasons'] == ['planned']
    n = len(days)
    st = agent.episode_stats()
    assert st['passes_hist'] == {'13': n} and st['sessions'] == 49 * n and st['same_day_rewakes'] == 42 * n
    assert st['at_wake_sent'] == st['sessions'] and st['sessions_by_reason']['at'] == 42 * n + 6 * (n - 1)
    ms = agent.ctx.mailroom.stats()
    assert ms['messages_sent'] == ms['at_wake_sent'] == 49 * n
    assert all(ms['at_wake_by_pair'][a][b] == (0 if a == b else 7 * n) for a in range(7) for b in range(7))


# ----------------------------------------------------------------------------------------------- case 4
def ping_pong(ctx):
    other = {'ops': 'gm', 'gm': 'ops'}.get(ctx.role)
    return ([msg([other])] if other else []), {'kind': 'tomorrow'}


def test_ops_and_gm_ping_pong(tmp_path):
    res, agent, rec, days, wakes = run(scripted(ping_pong, ('ops', 'gm')), tmp_path, 'pp')
    d1 = days[1]
    assert d1['passes'] == [[OPS, GM]] + [[OPS], [GM]] * 11
    assert len(d1['passes']) == 23 and sum(len(p) for p in d1['passes']) == 24
    ops_p = [i + 1 for i, p in enumerate(d1['passes']) if OPS in p]
    gm_p = [i + 1 for i, p in enumerate(d1['passes']) if GM in p]
    assert ops_p == [1] + list(range(2, 23, 2)) and gm_p == list(range(1, 24, 2))
    for role in ('ops', 'gm'):
        assert d1['ledger'][role]['sessions'] == 12 and d1['ledger'][role]['spent'] == 480.0
    for role in ('ops', 'gm'):
        assert d1['ledger'][role]['left'] == 0.0
    w2 = {w['role_i']: w for w in day_wakes(wakes, 2) if w['pass_no'] == 1}
    assert w2[OPS]['wake_reasons'] == ['at', 'planned'] and w2[OPS]['wake_reason'] == 'at'    # gm's pass-23 message
    assert w2[GM]['wake_reasons'] == ['planned']                                               # ops' pass 22: ran
    st = agent.episode_stats()
    assert st['passes_hist'].get('23') == 1


# ----------------------------------------------------------------------------------------------- case 5
def accumulate(ctx):
    if ctx.role == 'sourcing':
        n = 1 if ctx.pass_no == 1 else 2
        return [('request_test', {'tid': 'T1-00%d' % n}), ('supplier_search', {'sub': 'T1'})], \
            ({'kind': 'in_days', 'n': 5} if n == 1 else {'kind': 'in_days', 'n': 2})
    if ctx.role == 'gm':
        return [msg(['sourcing'])], None
    return [], None


def test_drafts_accumulate_across_sessions(tmp_path):
    res, agent, rec, days, wakes = run(scripted(accumulate, ('sourcing', 'gm')), tmp_path, 'acc')
    d1 = days[1]
    assert d1['passes'] == [[SRC, GM], [SRC]]
    act1 = dict(rec.actions)[1]
    assert act1.test_requests == ['T1-001', 'T1-002']
    rows = [r for r in audit.read_rows(tmp_path / 'acc' / 'decisions.jsonl') if r['day'] == 1]
    assert [(r['pass'], r['payload']) for r in rows] == [(1, 'T1-001'), (2, 'T1-002')]
    assert audit.check_day(audit.read_rows(tmp_path / 'acc' / 'decisions.jsonl'), 1, act1, Action()) == []
    src = [w for w in day_wakes(wakes, 1) if w['role_i'] == SRC]
    assert [w['session_no'] for w in src] == [1, 2] and [w['requested_day'] for w in src] == [6, 3]
    assert src[-1]['resolved_day'] == 3                          # the last end_shift of the day wins
    per_session = [sum(t['minutes'] for t in w['tools']) for w in src]
    assert len(per_session) == 2 and all(m > 0 for m in per_session)
    assert abs(d1['clock_used'][SRC] - sum(per_session)) < 1e-9
    assert abs(d1['ledger']['sourcing']['research_used'] - d1['clock_used'][SRC]) < 1e-9
    assert d1['ledger']['sourcing']['sessions'] == 2 and SLOT['sourcing'] == SRC
