"""replay.ReplayClient and eval's resume (ch09 9.7).  A full replay of an EchoClient episode reproduces it bit for bit
without calling the model; a resume replays days < d and runs the live client from day d; a request that differs from
the recording, or a call the recording does not have, stops the run (harness_error); the recording is never the
folder the run writes.

agent05solo: one role, one session a day.  Counts that were "one per role" (7) are 1; the scripts that had several
roles act in one session do the same calls in the one role's session; send_message (gone) is replaced by
memory_search with unknown keys where only its schema-error echo was used; the 'session' cut of
test_live_at_end_continues_where_the_recording_ends (a cut after the third session of a day) is inherently
multi-session and is dropped (the 'day' cut is kept).
"""
import gzip
import json
import os
import shutil

import pytest

from agent05solo import eval as E
from agent05solo import trace, wake
from agent05solo.model import BrokenResponse, Turn, price_entry, usage_usd
from agent05solo.replay import ReplayClient, ReplayDivergence, request_sha
from agent05solo.roles import load_prices

H = 6
KIMI = 'moonshotai/Kimi-K3.1-Pro:peft:262144'


@pytest.fixture(scope='module')
def recorded(tmp_path_factory):
    out = tmp_path_factory.mktemp('rec')
    row = E.run_episode(39, 'echo', horizon=H, out=str(out), check=False)
    assert row['status'] == 'ok' and row['model_calls'] > 0
    return row


def _days(ep):
    return [(d['t'], trace.dumps(d['action']), d['memory_sha']) for d in trace.read_days(ep)]


def _calls(ep):
    return [(w['t'], w['pass_no'], w['role_i'], c['turn'], c['attempt'], c['prompt_sha'], trace.dumps(c['response']),
             c['error']) for w in trace.read_wakes(ep) for c in w['calls']]


def _copy_with(src, dst, edit):
    shutil.copytree(src, dst)
    rows = trace.read_wakes(str(dst))
    edit(rows)
    with gzip.open(os.path.join(str(dst), 'wakes.jsonl.gz'), 'wb') as fh:
        for r in rows:
            fh.write((trace.dumps(r) + '\n').encode('utf-8'))
    return str(dst)


def _legacy(rows):
    """edit for _copy_with: a recording made before CallRec.tool_inputs (the tool inputs' key order lost)."""
    for r in rows:
        for c in r['calls']:
            c.pop('tool_inputs', None)


def _legacy_copy(src, dst, keep=None):
    def edit(rows):
        if keep is not None:
            rows[:] = [r for r in rows if keep(r)]
        _legacy(rows)
    return _copy_with(src, dst, edit)


# ------------------------------------------------------------------------------------------------ whole episodes
def test_full_replay_reproduces_the_recording(recorded, tmp_path):
    src = recorded['trace_dir']
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path), check=False, replay_from=src)
    assert row['status'] == 'ok' and row['error'] is None
    for k in ('score', 'series_hash', 'days_run', 'sessions', 'model_calls', 'usd', 'revenue_by_year'):
        assert row[k] == recorded[k], k
    assert _days(row['trace_dir']) == _days(src)
    assert _calls(row['trace_dir']) == _calls(src)
    assert row['audit_replay']['bad'] == []
    m = trace.read_meta(row['trace_dir'])
    assert m['replay_from'] == os.path.abspath(src) and m['live_from_day'] is None
    assert (m['replayed_calls'], m['live_calls'], m['live_usd']) == (recorded['model_calls'], 0, 0.0)


@pytest.mark.parametrize('d', [0, 3])
def test_resume_from_day_d_runs_the_live_client(recorded, tmp_path, d):
    src = recorded['trace_dir']
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path), check=False, replay_from=src, live_from_day=d)
    assert row['status'] == 'ok'
    assert (row['score'], row['series_hash']) == (recorded['score'], recorded['series_hash'])
    # EchoClient is deterministic, so the live days repeat the recording
    assert _days(row['trace_dir']) == _days(src)
    assert _calls(row['trace_dir']) == _calls(src)
    before = sum(1 for c in _calls(src) if c[0] < d)
    m = trace.read_meta(row['trace_dir'])
    assert (m['live_from_day'], m['replayed_calls'], m['live_calls']) == (d, before, recorded['model_calls'] - before)
    assert 0 < m['live_calls']


def test_a_changed_request_stops_the_run(recorded, tmp_path):
    t_bad = []

    def edit(rows):
        w = next(r for r in rows if r['t'] >= 2)
        w['calls'][0]['prompt_sha'] = '0' * 64
        t_bad.append(w['t'])

    src = _copy_with(recorded['trace_dir'], tmp_path / 'src', edit)
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path / 'out'), check=False, replay_from=src)
    assert (row['status'], row['stopped'], row['void_reason']) == ('void', 'harness_error', 'harness_error')
    assert 'ReplayDivergence' in row['error'] and 'prompt_sha' in row['error']
    assert row['days_run'] == t_bad[0]


def test_a_missing_call_stops_the_run(recorded, tmp_path):
    def edit(rows):
        w = next(r for r in rows if r['t'] >= 1)
        rows.remove(w)

    src = _copy_with(recorded['trace_dir'], tmp_path / 'src', edit)
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path / 'out'), check=False, replay_from=src)
    assert row['status'] == 'void' and 'ReplayDivergence' in row['error'] and 'call key' in row['error']


def test_eval_refuses_a_wrong_recording(recorded, tmp_path):
    src = recorded['trace_dir']
    with pytest.raises(ValueError, match='folder this run writes'):
        E.run_episode(39, 'echo', horizon=H, out=os.path.dirname(src), check=False, replay_from=src)
    assert os.path.isdir(src) and trace.read_days(src)                       # not moved aside
    with pytest.raises(ValueError, match='horizon'):                    # a longer recording for a shorter run
        E.run_episode(39, 'echo', horizon=H - 1, out=str(tmp_path), check=False, replay_from=src)
    with pytest.raises(ValueError, match='model_id'):
        E.run_episode(39, 'echo:tomorrow', horizon=H, out=str(tmp_path), check=False, replay_from=src)
    with pytest.raises(ValueError, match='needs replay_from'):
        E.run_episode(39, 'echo', horizon=H, out=str(tmp_path), check=False, live_from_day=2)


def test_a_plain_recording_continues_into_a_longer_run(recorded, tmp_path):
    """a plain run of H days replayed into a run of H + 3 days (live from the end) is that longer run, call by call;
    a full run (horizon None) passes the same check."""
    from agent05solo.agent import prompts_sha256
    src = recorded['trace_dir']
    fresh = E.run_episode(39, 'echo', horizon=H + 3, out=str(tmp_path / 'fresh'), check=False)
    row = E.run_episode(39, 'echo', horizon=H + 3, out=str(tmp_path / 'cont'), check=False, replay_from=src,
                        live_from_day='end')
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (fresh['score'], fresh['series_hash'])
    assert _calls(row['trace_dir']) == _calls(fresh['trace_dir'])
    m = trace.read_meta(row['trace_dir'])
    assert m['replayed_calls'] == len(_calls(src)) and m['live_calls'] == row['model_calls'] - len(_calls(src)) > 0
    assert m['horizon'] == H + 3 and m['live_switch_key'][0] >= H - 1        # the plain run never acts on day H - 1
    args = (src, str(tmp_path / 'full' / 'ep'), 39, 0, None, 'echo', prompts_sha256())
    E._check_replay_source(*args, live_from_day='end')                       # a full run passes too
    E._check_replay_source(*args, live_from_day=H - 1)
    for bad in (None, H):                                                    # replay only, or live after a gap
        with pytest.raises(ValueError, match='goes live by day %d' % (H - 1)):
            E._check_replay_source(*args, live_from_day=bad)


# ------------------------------------------------------------------------------------------------ the client
SYS =[{'type': 'text', 'text': 'system'}]
MSGS = [{'role': 'user', 'content': [{'type': 'text', 'text': 'briefing'}]}]
TOOLS = [{'name': 'end_shift', 'input_schema': {'type': 'object'}}]
RESP = dict(id='msg_1', content=[{'type': 'thinking', 'thinking': '', 'signature': ''},
                                 {'type': 'tool_use', 'id': 'tu_1', 'name': 'end_shift', 'input': {'ok': False}}],
            stop_reason='tool_use')
USAGE = {'input_tokens': 1000, 'output_tokens': 200, 'cache_read_input_tokens': 5000}


def _fake_ep(tmp_path, calls, model_id='echo'):
    d = tmp_path / 'ep'
    d.mkdir()
    (d / 'meta.json').write_text(json.dumps(dict(model_id=model_id)), encoding='utf-8')
    with gzip.open(str(d / 'wakes.jsonl.gz'), 'wb') as fh:
        for t in (4, 5):
            fh.write((json.dumps(dict(t=t, pass_no=1, role_i=2, calls=calls)) + '\n').encode('utf-8'))
    return str(d)


class FakeLive:
    model_id = KIMI

    def __init__(self):
        self.keys = []

    def turn(self, system, messages, tools, key=None):
        self.keys.append(tuple(key))
        return Turn([{'type': 'text', 'text': 'live'}], 'end_turn', {}, 0.25, self.model_id, 'msg_live')


def test_request_sha_is_the_one_wake_records():
    assert request_sha(SYS, MSGS, TOOLS) == wake._sha(dict(system=SYS, messages=MSGS, tools=TOOLS))


def test_replay_client_returns_copies_and_raises_recorded_errors(tmp_path):
    sha = request_sha(SYS, MSGS, TOOLS)
    ep = _fake_ep(tmp_path, [
        dict(turn=1, attempt=1, prompt_sha=sha, response=None, usage=None, error='parse:bad json'),
        dict(turn=1, attempt=2, prompt_sha=sha, response=RESP, usage=USAGE, error=None)])
    rc = ReplayClient(ep)
    assert rc.model_id == 'echo'
    with pytest.raises(BrokenResponse, match='bad json'):
        rc.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 1, 1))
    out = rc.turn(SYS, MSGS, TOOLS, key=[4, 1, 2, 1, 2])
    assert (out.content, out.stop_reason, out.usage, out.usd, out.served_model, out.msg_id) == \
        (RESP['content'], 'tool_use', USAGE, 0.0, 'echo', 'msg_1')
    out.content[1]['input']['ok'] = True                                      # a copy: the recording stays
    out.usage['input_tokens'] = 0
    again = rc.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 1, 2))
    assert again.content == RESP['content'] and again.usage == USAGE
    with pytest.raises(ReplayDivergence, match='prompt_sha') as e:
        rc.turn(SYS, MSGS + [{'role': 'user', 'content': 'x'}], TOOLS, key=(4, 1, 2, 1, 2))
    assert e.value.t == 4
    with pytest.raises(ReplayDivergence, match='call key'):
        rc.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 2, 1))
    with pytest.raises(ReplayDivergence, match='live client'):
        ReplayClient(ep, live_from_day=5).turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 1, 2))
    assert rc.replayed == 3 and rc.live_calls == 0


def test_replay_client_prices_replayed_calls_and_switches_to_live(tmp_path):
    sha = request_sha(SYS, MSGS, TOOLS)
    ep = _fake_ep(tmp_path, [dict(turn=1, attempt=1, prompt_sha=sha, response=RESP, usage=USAGE, error=None)],
                  model_id=KIMI)
    live = FakeLive()
    rc = ReplayClient(ep, live=live, live_from_day=5)
    out = rc.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 1, 1))
    assert out.usd == pytest.approx(usage_usd(USAGE, price_entry(load_prices(), KIMI))) and out.usd > 0
    assert out.served_model == KIMI and live.keys == []
    out = rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 1, 1))                     # recorded, but day 5 is live
    assert out.content == [{'type': 'text', 'text': 'live'}] and live.keys == [(5, 1, 2, 1, 1)]
    assert (rc.replayed, rc.live_calls, rc.live_usd) == (1, 1, 0.25)
    rc2 = ReplayClient(ep, live=live, live_wakes={(4, 1, 2)})                 # one wake live, the rest replayed
    assert rc2.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 1, 1)).msg_id == 'msg_live'
    assert rc2.turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 1, 1)).msg_id == 'msg_1'
    with pytest.raises(ValueError, match='not the recorded model'):
        ReplayClient(ep, live=type('Other', (), {'model_id': 'claude-opus-5-5'})(), live_from_day=5)


# ------------------------------------------------------------------------------------------------ key-order repair
COND = {'op': 'gt', 'left': {'ref': 'books.cash', 'fn': 'last'}, 'right': 0}       # not in sorted key order


def script_alarm_order(ctx):
    """day 0: the role sets an alarm whose condition keys are not sorted; every session ends tomorrow."""
    if ctx.step > 0:
        return []
    args = {'next_wake': {'kind': 'tomorrow'}}
    if ctx.t == 0 and ctx.pass_no == 1:
        args['alarms'] = [{'id': 'cash_up', 'if': json.loads(json.dumps(COND)), 'note': 'n'}]
    return [('end_shift', args)]


def _record_alarm_episode(out, h=4):
    from sim05 import world as W
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.model import EchoClient
    ep = os.path.join(str(out), 'ep')
    ag = LLMAgent(39, model=EchoClient(script_alarm_order), trace_dir=ep)
    w = W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2'))
    res = run_policy(w, ag, run_seed=0, horizon=h)
    return ep, res


def test_trace_keeps_the_key_order_of_tool_inputs(tmp_path):
    """CallRec.tool_inputs keeps each tool input as the model wrote it; replay gives the inputs that order back, so the
    alarm rows come out right without any repair."""
    ep, res = _record_alarm_episode(tmp_path / 'rec')
    rec = [c for w in trace.read_wakes(ep) for c in w['calls']]
    kept = [json.loads(x) for c in rec for x in c.get('tool_inputs') or ()]
    conds = [x['alarms'][0]['if'] for x in kept if 'alarms' in x]
    assert len(conds) == 1 and all(json.dumps(x) == json.dumps(COND) for x in conds)
    assert all(len(c['tool_inputs']) == sum(b.get('type') == 'tool_use' for b in c['response']['content'])
               for c in rec)
    row = E.run_episode(39, 'echo:script_alarm_order', horizon=4, out=str(tmp_path / 'out'), check=False,
                        replay_from=ep)
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row['trace_dir']) == _calls(ep)
    m = trace.read_meta(row['trace_dir'])
    assert m['key_order_repairs'] == 0 and m['exact_tool_inputs'] == sum(len(c['tool_inputs']) for c in rec)
    # a kept input that is not the recorded one stops the run
    def edit(rows):
        c = next(c for r in rows for c in r['calls'] if any('alarms' in json.loads(x) for x in c['tool_inputs']))
        c['tool_inputs'] = [json.dumps(dict(json.loads(x), note='other')) for x in c['tool_inputs']]
    bad = _copy_with(ep, tmp_path / 'bad', edit)
    row = E.run_episode(39, 'echo:script_alarm_order', horizon=4, out=str(tmp_path / 'o2'), check=False,
                        replay_from=bad)
    assert row['status'] == 'void' and 'tool_inputs' in row['error']


def test_key_order_repair_proves_the_recorded_order(tmp_path):
    from agent05solo.agent import LLMAgent
    rec_ep, res = _record_alarm_episode(tmp_path / 'rec')
    ep = _legacy_copy(rec_ep, tmp_path / 'legacy')
    rec = [c for w in trace.read_wakes(ep) for c in w['calls']]
    stored = [b['input']['alarms'][0]['if'] for c in rec for b in c['response']['content']
              if b.get('type') == 'tool_use' and 'alarms' in b['input']]
    assert stored and all(list(x) == sorted(x) for x in stored)                # the trace lost the model's order
    # without the repair (no agent attached) the first briefing that shows the alarm differs
    from sim05 import world as W
    from sim05.run import run_policy
    ag = LLMAgent(39, model=ReplayClient(ep), trace_dir=str(tmp_path / 'plain'))
    with pytest.raises(ReplayDivergence, match='prompt_sha'):
        run_policy(W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2')), ag, run_seed=0, horizon=4)
    # with it, eval's replay matches every request and reproduces the episode
    row = E.run_episode(39, 'echo:script_alarm_order', horizon=4, out=str(tmp_path / 'out'), check=False,
                        replay_from=ep)
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row['trace_dir']) == _calls(ep)                             # incl. every recorded prompt_sha
    m = trace.read_meta(row['trace_dir'])
    assert m['key_order_repairs'] == 1                                         # the first briefing with it
    with open(os.path.join(row['trace_dir'], 'replay_repairs.json'), encoding='utf-8') as fh:
        reps = json.load(fh)
    assert [r['alarms'] for r in reps['repairs']] == [{'cash_up': json.dumps(COND, ensure_ascii=False)}]
    assert all(r['inputs'] == [] for r in reps['repairs']) and reps['guesses'] == []
    assert m['exact_tool_inputs'] == 0


def test_key_order_repair_does_not_hide_other_differences(tmp_path):
    ep, _ = _record_alarm_episode(tmp_path / 'rec', h=3)

    def edit(rows):
        _legacy(rows)
        w = next(r for r in rows if r['t'] == 1)
        w['calls'][0]['prompt_sha'] = '0' * 64

    src = _copy_with(ep, tmp_path / 'src', edit)
    row = E.run_episode(39, 'echo:script_alarm_order', horizon=3, out=str(tmp_path / 'out'), check=False,
                        replay_from=src)
    assert row['status'] == 'void' and 'ReplayDivergence' in row['error'] and 'prompt_sha' in row['error']


def test_order_helpers():
    from agent05solo.replay import _best_first, _dicts, _near, _nodes, _schema_orders, _set_order
    x = {'op': 'gt', 'left': {'ref': 'a', 'fn': 'sum', 'days': 7}, 'right': [{'b': 1, 'a': 2}], 'one': {'k': 1}}
    assert _dicts(x, []) == [x, x['left'], x['right'][0]]                       # two keys or more, outer first
    assert _nodes(x, []) == [x, x['left'], x['right'], x['right'][0]]
    inner = x['left']
    _set_order(x, ['right', 'left', 'one', 'op'])
    assert list(x) == ['right', 'left', 'one', 'op'] and x['left'] is inner     # in place, same objects
    tuples = list(_best_first([[0.0, -1.0, -3.0], [0.0], [-0.5, -0.6]]))
    assert len(tuples) == len(set(tuples)) == 6 and tuples[:3] == [(0, 0, 0), (0, 0, 1), (1, 0, 0)]
    assert list(_best_first([[0.0, 0.0], [0.0, 0.0]])) == [(0, 0), (0, 1), (1, 0), (1, 1)]   # ties: index sum
    near = _near([('a', 'b', 'c')], 1)
    assert near == [('a', 'b', 'c'), ('b', 'a', 'c'), ('a', 'c', 'b')]
    schema = {'type': 'object', 'properties': {
        'next_wake': {'type': 'object', 'properties': {'kind': {}, 'n': {}}},
        'alarms': {'type': 'array', 'items': {'type': 'object', 'properties': {'id': {}, 'if': {'type': 'object'},
                                                                               'note': {}}}},
        'note': {'anyOf': [{'type': 'null'}, {'type': 'object', 'properties': {'b': {}, 'a': {}}}]}}}
    inp = {'note': {'a': 1, 'b': 2}, 'alarms': [{'if': {'op': 'gt', 'x': 1}, 'id': 'z'}], 'next_wake': {'n': 1, 'kind': 'k'}}
    got = {i: v[1] for i, v in _schema_orders(inp, schema, {}).items()}
    assert got == {id(inp): ['next_wake', 'alarms', 'note'], id(inp['note']): ['b', 'a'],
                   id(inp['alarms'][0]): ['id', 'if', 'note'], id(inp['next_wake']): ['kind', 'n']}


def test_a_repair_proves_what_the_matching_texts_show(tmp_path):
    """right after a repair, a dict the texts show whole is proven (a 2-key dict included); one shown cut is not."""
    from agent05solo.replay import _Site, _set_order
    rc = ReplayClient.__new__(ReplayClient)
    rc._schema, rc._pairs, rc._proven, rc._inputs, rc._agent, rc.repairs = {}, {}, {}, [], None, []
    two, cut = {'a': 1, 'b': 2}, {'k1': 'x' * 50, 'k2': 1, 'k3': 2}
    model = (json.dumps({'b': 2, 'a': 1}), json.dumps({'k1': 'x' * 50, 'k3': 2, 'k2': 1})[:30])
    msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': 'A %s B %s' % model}]}]
    want = request_sha([], msgs, [])
    msgs[0]['content'][0]['text'] = 'A %s B %s' % (json.dumps(two), json.dumps(cut)[:30])
    rc._inputs = [dict(key=(0, 1, 0, 1, 1), block=0, t=0, name='x', inp={'p': two, 'q': cut})]
    texts = [(msgs[0]['content'][0], 'text', None)]
    sites = [_Site(json.dumps(two), lambda: json.dumps(two), [two], ('input', rc._inputs[0])),
             _Site(json.dumps(cut)[:30], lambda: json.dumps(cut)[:30], [cut], ('input', rc._inputs[0]))]
    dims = rc._open(sites, {})
    assert [id(d) for d in dims] == [id(two), id(cut)]   # moving k1 shows in the cut text ...
    assert [id(d) for d in rc._open(sites, {}, whole=True)] == [id(two)]      # ... moving k2 / k3 does not
    assert rc._search([], msgs, [], texts, sites, dims, want, 100)
    rc._prove_shown(sites, dims)
    assert list(two) == ['b', 'a'] and list(cut)[0] == 'k1'
    assert id(two) in rc._proven and id(cut) not in rc._proven


def test_ranking_follows_the_schema_then_the_proven_pairs():
    rc = ReplayClient.__new__(ReplayClient)
    rc._schema, rc._pairs, rc._proven = {}, {}, {}
    d = {'b': 1, 'a': 2, 'c': 3}
    orders, scores = rc._ranked(d)
    assert orders[0] == ('b', 'a', 'c') and len(orders) == 6                     # no evidence: as stored first
    assert scores == sorted(scores, reverse=True)
    rc._schema[id(d)] = (d, ['c', 'a', 'b'])
    assert rc._ranked(d)[0][0] == ('c', 'a', 'b')                                # the schema's order
    for _ in range(5):
        rc._prove_dict({'a': 0, 'c': 0})
        rc._prove_dict({'b': 0, 'c': 0})
    assert rc._ranked(d)[0][0] == ('a', 'b', 'c')               # the model's habit (c last) beats the schema
    big = {k: 0 for k in 'abcdefghi'}                                            # 9 keys: only the near orders
    orders, _ = rc._ranked(big)
    assert orders[0] == tuple('abcdefghi') and len(orders) < 100


# ------------------------------------------------------------------------------------------------ the live switch
def script_alarm_two_days(ctx):
    """days 0 and 1: the role sets one more alarm (keys not in sorted order); every session ends tomorrow."""
    if ctx.step > 0:
        return []
    args = {'next_wake': {'kind': 'tomorrow'}}
    if ctx.t in (0, 1) and ctx.pass_no == 1:
        args['alarms'] = [{'id': 'cash_up%d' % ctx.t, 'if': json.loads(json.dumps(COND)), 'note': 'n'}]
    return [('end_shift', args)]


@pytest.fixture
def two_days_script(monkeypatch):
    """the live EchoClient of a resume is built from the model id 'echo:script_alarm_two_days'."""
    from agent05solo import model as M
    monkeypatch.setitem(M.SCRIPTS, 'script_alarm_two_days', script_alarm_two_days)


def _record_two_days(out, h=4):
    from sim05 import world as W
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.model import EchoClient
    ep = os.path.join(str(out), 'ep')
    ag = LLMAgent(39, model=EchoClient(script_alarm_two_days), trace_dir=ep)
    res = run_policy(W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2')), ag, run_seed=0, horizon=h)
    return ep, res


def test_resume_at_day_d_proves_alarms_set_the_day_before(two_days_script, tmp_path):
    """an alarm set on day d-1 is first shown on day d (live): the recorded day-d request proves its key order, so the
    live requests are the ones of the recording."""
    rec_ep, res = _record_two_days(tmp_path / 'rec')
    ep = _legacy_copy(rec_ep, tmp_path / 'legacy')
    row = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'out'), check=False,
                        replay_from=ep, live_from_day=2)
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row['trace_dir']) == _calls(ep)
    m = trace.read_meta(row['trace_dir'])
    assert [tuple(x) for x in m['unverified_at_live']] == [('solo', 'cash_up1')]
    assert m['key_order_repairs'] == 2 and m['key_order_guesses'] == 0           # 1 on day 1, 1 proof on day 2
    assert m['live_switch_key'][0] == 2
    assert (row['live_from_day'], row['replayed_calls'] + row['live_calls']) == (2, row['model_calls'])
    # a recording that kept the tool inputs' key order: nothing to prove or repair
    row = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'out2'), check=False,
                        replay_from=rec_ep, live_from_day=2)
    assert row['status'] == 'ok' and _calls(row['trace_dir']) == _calls(rec_ep)
    m = trace.read_meta(row['trace_dir'])
    assert (m['unverified_at_live'], m['key_order_repairs'], m['key_order_guesses']) == ([], 0, 0)


def _drop_after(src, dst, keep):
    """a copy of the recording whose wakes.jsonl.gz keeps only the sessions keep(row) accepts (a run cut short)."""
    def edit(rows):
        rows[:] = [r for r in rows if keep(r)]
    return _copy_with(src, dst, edit)


@pytest.mark.parametrize('cut', ['day'])
def test_live_at_end_continues_where_the_recording_ends(two_days_script, tmp_path, cut):
    """--live-from-day end: every recorded call is replayed, the first missing one goes live; with no recorded request
    to prove it, an alarm first shown live takes the order the proven ones used (a guess)."""
    ep, res = _record_two_days(tmp_path / 'rec')
    day2 = [(r['pass_no'], r['role_i']) for r in trace.read_wakes(ep) if r['t'] == 2]
    assert day2 == [(1, 0)]
    if cut == 'day':
        src = _legacy_copy(ep, tmp_path / 'src', lambda r: r['t'] < 2)
    else:                                                    # day 2 cut after its third session
        src = _legacy_copy(ep, tmp_path / 'src', lambda r: r['t'] < 2 or (r['t'] == 2 and
                                                                          (r['pass_no'], r['role_i']) in day2[:3]))
    row = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'out'), check=False,
                        replay_from=src, live_from_day='end')
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row['trace_dir']) == _calls(ep)                             # the uninterrupted run, call by call
    m = trace.read_meta(row['trace_dir'])
    n_src = len(_calls(src))
    assert (m['replayed_calls'], m['live_calls']) == (n_src, row['model_calls'] - n_src)
    assert m['live_switch_key'][:3] == [2] + list(day2[0 if cut == 'day' else 3])
    assert m['key_order_guesses'] == 1 and m['live_from_day'] == 'end'
    with open(os.path.join(row['trace_dir'], 'replay_repairs.json'), encoding='utf-8') as fh:
        g = json.load(fh)['guesses']
    assert {x['alarm'] for x in g} == {'cash_up1'} and all(x['order'] == json.dumps(COND) for x in g)


def test_live_at_end_refuses_a_gap_or_a_cut_inside_a_session(two_days_script, tmp_path):
    ep, _ = _record_two_days(tmp_path / 'rec', h=4)              # days 0-2: day 1's one session is in the middle
    first = next((r['t'], r['pass_no'], r['role_i']) for r in trace.read_wakes(ep) if r['t'] == 1)
    gap = _drop_after(ep, tmp_path / 'gap', lambda r: (r['t'], r['pass_no'], r['role_i']) != first)
    row = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'o1'), check=False,
                        replay_from=gap, live_from_day='end')
    assert row['status'] == 'void' and 'call key' in row['error']           # a session missing in the middle
    sha = request_sha(SYS, MSGS, TOOLS)
    fake = tmp_path / 'fake'
    fake.mkdir()
    rec = dict(turn=1, attempt=1, prompt_sha=sha, response=RESP, usage=USAGE, error=None)
    live = FakeLive()
    rc = ReplayClient(_fake_ep(fake, [rec], model_id=KIMI), live=live, live_at_end=True)
    assert rc.turn(SYS, MSGS, TOOLS, key=(4, 1, 2, 1, 1)).msg_id == 'msg_1'
    with pytest.raises(ReplayDivergence, match='call key'):
        rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 3, 1, 1))                       # day 5's call not replayed yet
    assert rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 1, 1)).msg_id == 'msg_1'
    with pytest.raises(ReplayDivergence, match='end of the recording'):
        rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 2, 1))                       # the recording ends inside a session
    assert rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 3, 1, 1)).msg_id == 'msg_live'
    assert rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 3, 2, 1)).msg_id == 'msg_live'   # every later call is live
    assert rc.switched_at == (5, 1, 3, 1, 1) and (rc.replayed, rc.live_calls) == (2, 2)


def test_replay_refuses_calls_made_with_other_settings(recorded, tmp_path):
    src = recorded['trace_dir']
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path), check=False, replay_from=src,
                        params={'model': {'max_tokens': 1234}})
    assert row['status'] == 'void' and 'request settings' in row['error']


def test_resume_row_and_interrupt(recorded, tmp_path, monkeypatch):
    src = recorded['trace_dir']
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path / 'a'), check=False, replay_from=src, live_from_day=3)
    with open(os.path.join(str(tmp_path / 'a'), 'episodes.jsonl'), encoding='utf-8') as fh:
        saved = json.loads(fh.read().splitlines()[-1])
    assert saved['replay_from'] == os.path.abspath(src) and saved['live_from_day'] == 3
    assert saved['replayed_calls'] + saved['live_calls'] == saved['model_calls'] and saved['live_usd'] == 0.0
    assert row['usd_cap'] is None

    from agent05solo.model import EchoClient
    real = EchoClient.turn

    def boom(self, system, messages, tools, key=None):
        if key[0] >= 4:
            raise KeyboardInterrupt('stop')
        return real(self, system, messages, tools, key=key)
    monkeypatch.setattr(EchoClient, 'turn', boom)
    row = E.run_episode(39, 'echo', horizon=H, out=str(tmp_path / 'b'), check=False, replay_from=src, live_from_day=3)
    assert (row['status'], row['stopped']) == ('error', 'interrupted')
    m = trace.read_meta(row['trace_dir'])
    assert m['replay_from'] == os.path.abspath(src) and m['live_calls'] > 0 and m['stopped'] == 'interrupted'


def test_live_calls_count_a_broken_live_reply(tmp_path):
    sha = request_sha(SYS, MSGS, TOOLS)
    ep = _fake_ep(tmp_path, [dict(turn=1, attempt=1, prompt_sha=sha, response=RESP, usage=USAGE, error=None)],
                  model_id=KIMI)

    class Broken(FakeLive):
        def turn(self, system, messages, tools, key=None):
            raise BrokenResponse('bad')
    rc = ReplayClient(ep, live=Broken(), live_from_day=5)
    with pytest.raises(BrokenResponse):
        rc.turn(SYS, MSGS, TOOLS, key=(5, 1, 2, 1, 1))
    assert rc.live_calls == 1 and rc.switched_at == (5, 1, 2, 1, 1)
    with pytest.raises(ValueError, match='exclude'):
        ReplayClient(ep, live_from_day=5, live_at_end=True)


def test_repair_finds_several_conditions_in_one_request(tmp_path):
    """three unproven conditions shown in one briefing are repaired together."""
    def script(ctx):
        if ctx.step > 0:
            return []
        args = {'next_wake': {'kind': 'tomorrow'}}
        if ctx.t == 0 and ctx.pass_no == 1:
            args['alarms'] = [{'id': 'a%d' % i, 'if': {'op': 'gt', 'left': {'ref': 'books.cash', 'fn': 'last'},
                                                       'right': i}, 'note': 'n'} for i in range(3)]
        return [('end_shift', args)]
    from sim05 import world as W
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.model import EchoClient
    world = W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2'))
    ep = str(tmp_path / 'ep')
    res = run_policy(world, LLMAgent(39, model=EchoClient(script), trace_dir=ep), run_seed=0, horizon=3)
    ep = _legacy_copy(ep, tmp_path / 'legacy')
    rc = ReplayClient(ep)
    ag = LLMAgent(39, model=rc, trace_dir=str(tmp_path / 'rep'))
    rc.attach(ag)
    res2 = run_policy(world, ag, run_seed=0, horizon=3)
    assert res2.data['series_hash'] == res.data['series_hash'] and rc.replayed == len(_calls(ep))
    assert rc.repairs and len(rc.repairs[0]['alarms']) == 3


# ------------------------------------------------------------------------------------------------ tool-input echoes
BAD_END = {'note': 'x', 'alarms': [{'note': 'n', 'id': 'late', 'if': {'op': 'gt', 'left': {'ref': 'books.cash'},
                                                                      'right': 0}, 'expires_day': 0}],
           'next_wake': {'n': 2, 'kind': 'in_days'}}                            # keys off the schema order
TERM = {'name': 'T1', 'kind': 'head'}


def script_echo_order(ctx):
    """day 0, pass 1: the first reply is an end_shift refused for its expires_day (the refusal echoes the call in the
    model's key order) and a related call with its term's keys unsorted; then end_shift tomorrow."""
    if ctx.t == 0 and ctx.pass_no == 1 and ctx.step == 0:
        return [('end_shift', json.loads(json.dumps(BAD_END))), ('related', {'term': dict(TERM)})]
    return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})] if ctx.step <= 1 else []


@pytest.fixture
def echo_order_script(monkeypatch):
    from agent05solo import model as M
    monkeypatch.setitem(M.SCRIPTS, 'script_echo_order', script_echo_order)


def test_repair_finds_the_key_order_of_tool_input_echoes(echo_order_script, tmp_path):
    """an older recording (no tool_inputs): the echo of a refused general tool call (top-level and nested order) and a
    research echo (tooling._fv of a nested dict) are repaired; the repaired inputs have the model's order."""
    from sim05 import world as W
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.model import EchoClient
    ep = str(tmp_path / 'ep')
    res = run_policy(W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2')),
                     LLMAgent(39, model=EchoClient(script_echo_order), trace_dir=ep), run_seed=0, horizon=2)
    src = _legacy_copy(ep, tmp_path / 'legacy')
    row = E.run_episode(39, 'echo:script_echo_order', horizon=2, out=str(tmp_path / 'out'), check=False,
                        replay_from=src)
    assert row['status'] == 'ok', row['error']
    assert (row['score'], row['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row['trace_dir']) == _calls(ep)
    with open(os.path.join(row['trace_dir'], 'replay_repairs.json'), encoding='utf-8') as fh:
        reps = json.load(fh)['repairs']
    fixed = [(x['tool'], x['input']) for r in reps for x in r['inputs']]
    assert sorted(t for t, _ in fixed) == ['end_shift', 'related']
    assert all(x == json.dumps(BAD_END, ensure_ascii=False) for t, x in fixed if t == 'end_shift')
    assert [x for t, x in fixed if t == 'related'] == [json.dumps({'term': TERM}, ensure_ascii=False)]
    # the same recording with the orders kept: no repair at all
    row = E.run_episode(39, 'echo:script_echo_order', horizon=2, out=str(tmp_path / 'out2'), check=False,
                        replay_from=ep)
    assert row['status'] == 'ok' and _calls(row['trace_dir']) == _calls(ep)
    assert trace.read_meta(row['trace_dir'])['key_order_repairs'] == 0


LONG_TERMS = {'name': 'a long name that the 40 characters cut', 'kind': 'head', 'x': 1}


def script_schema_echo(ctx):
    """day 0, pass 1, one reply: memory_search with two unknown keys (the schema error lists them in input order;
    agent05: send_message), trends given a dict where a list goes (the error shows it cut at 40 characters), an
    end_shift whose alarm op is a dict (the alarm check error shows it with %r); then end_shift tomorrow."""
    if ctx.t == 0 and ctx.pass_no == 1 and ctx.step == 0:
        return [('memory_search', {'zz': 1, 'yy': 2, 'query': 'hi', 'scope': 'notes'}),
                ('trends', {'terms': dict(LONG_TERMS)}),
                ('end_shift', {'next_wake': {'kind': 'tomorrow'},
                               'alarms': [{'id': 'x', 'if': {'op': {'b': 1, 'a': 2}, 'left': {'ref': 'books.cash'},
                                                             'right': 0}}]})]
    return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})] if ctx.step <= 2 else []


def test_repair_reads_schema_errors_and_cut_values(monkeypatch, tmp_path):
    """schema errors (unknown keys in input order, a value cut at 40 characters) and an alarm check error (%r) are
    repaired too; a dict whose order only a cut text shows keeps the order found but is not proven."""
    from agent05solo import model as M
    monkeypatch.setitem(M.SCRIPTS, 'script_schema_echo', script_schema_echo)
    from sim05 import world as W
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.model import EchoClient
    ep = str(tmp_path / 'ep')
    res = run_policy(W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2')),
                     LLMAgent(39, model=EchoClient(script_schema_echo), trace_dir=ep), run_seed=0, horizon=2)
    src = _legacy_copy(ep, tmp_path / 'legacy')
    rc = ReplayClient(src)
    ag = LLMAgent(39, model=rc, trace_dir=str(tmp_path / 'rep'))
    rc.attach(ag)
    res2 = run_policy(W.load_world(39, folder=os.path.join(E.ROOT, 'worlds_v05_bank2')), ag, run_seed=0, horizon=2)
    assert res2.data['series_hash'] == res.data['series_hash'] and _calls(str(tmp_path / 'rep')) == _calls(ep)
    fixed = {x['tool']: json.loads(x['input']) for r in rc.repairs for x in r['inputs']}
    assert set(fixed) == {'memory_search', 'trends', 'end_shift'}
    keys = list(fixed['memory_search'])
    assert keys.index('zz') < keys.index('yy')                  # the error shows only the unknown keys' order ...
    proven = [set(d) for d in rc._proven.values()]
    assert {'zz', 'yy', 'query', 'scope'} not in proven         # ... so the dict is not proven
    assert list(fixed['end_shift']['alarms'][0]['if']['op']) == ['b', 'a']
    assert {'b', 'a'} in proven                                 # the head shows it whole
    assert list(fixed['trends']['terms'])[0] == 'name'          # the cut text shows the first key only
    assert set(LONG_TERMS) not in proven


def test_a_resume_of_an_older_recording_can_be_replayed_again(two_days_script, tmp_path):
    """a resume writes tool_inputs only where it knows the key order (live calls, calls replayed with it), so the new
    episode replays again (old calls by the repair, new ones exactly)."""
    rec_ep, res = _record_two_days(tmp_path / 'rec')
    src = _legacy_copy(rec_ep, tmp_path / 'legacy')
    row = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'r1'), check=False,
                        replay_from=src, live_from_day=2)
    assert row['status'] == 'ok', row['error']
    ep1 = row['trace_dir']
    kept = {(w['t'], c.get('tool_inputs') is not None) for w in trace.read_wakes(ep1) for c in w['calls']}
    assert kept == {(0, False), (1, False), (2, True)}                       # days 0-1 replayed, day 2 live
    row2 = E.run_episode(39, 'echo:script_alarm_two_days', horizon=4, out=str(tmp_path / 'r2'), check=False,
                         replay_from=ep1)
    assert row2['status'] == 'ok', row2['error']
    assert (row2['score'], row2['series_hash']) == (float(res.score), res.data['series_hash'])
    assert _calls(row2['trace_dir']) == _calls(ep1) == _calls(rec_ep)
    m = trace.read_meta(row2['trace_dir'])
    assert m['exact_tool_inputs'] > 0 and m['key_order_repairs'] > 0


SORTED_COND = {'left': {'fn': 'last', 'ref': 'books.cash'}, 'op': 'lt', 'right': 5}            # sorted key order
LIVE_COND = {'right': 0, 'left': {'ref': 'books.cash', 'fn': 'last'}, 'op': 'gt'}               # neither


def script_live_orders(ctx):
    """day 0: an end_shift is refused (its echo shows an op-first condition: pair evidence op < left), then the next
    end_shift sets alarm 'a' in sorted key order; day 1: alarm 'b' in yet another order; else end_shift tomorrow."""
    if ctx.pass_no == 1 and ctx.t == 0 and ctx.step == 0:
        return [('end_shift', json.loads(json.dumps(BAD_END)))]
    if ctx.pass_no == 1 and ((ctx.t == 0 and ctx.step == 1) or (ctx.t == 1 and ctx.step == 0)):
        aid, cond = ('a', SORTED_COND) if ctx.t == 0 else ('b', LIVE_COND)
        return [('end_shift', {'next_wake': {'kind': 'tomorrow'},
                               'alarms': [{'id': aid, 'if': json.loads(json.dumps(cond))}]})]
    return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})] if ctx.step <= 1 else []


@pytest.mark.parametrize('legacy', [True, False])
def test_live_calls_keep_the_orders_the_recording_and_the_live_model_show(monkeypatch, tmp_path, legacy):
    """resume at day 1: the day-1 requests the recording holds already match, so alarm 'a' keeps its recorded (sorted)
    order although the pair evidence says op first; alarm 'b', set by the live model, keeps the live model's order;
    nothing is guessed and the resumed episode replays again."""
    from agent05solo import model as M
    monkeypatch.setitem(M.SCRIPTS, 'script_live_orders', script_live_orders)
    rec = E.run_episode(39, 'echo:script_live_orders', horizon=3, out=str(tmp_path / 'rec'), check=False)
    assert rec['status'] == 'ok', rec['error']
    src = _legacy_copy(rec['trace_dir'], tmp_path / 'legacy') if legacy else rec['trace_dir']
    row = E.run_episode(39, 'echo:script_live_orders', horizon=3, out=str(tmp_path / 'res'), check=False,
                        replay_from=src, live_from_day=1)
    assert row['status'] == 'ok', row['error']
    assert _calls(row['trace_dir']) == _calls(rec['trace_dir'])
    with open(os.path.join(row['trace_dir'], 'replay_repairs.json'), encoding='utf-8') as fh:
        rr = json.load(fh)
    assert rr['guesses'] == []
    again = E.run_episode(39, 'echo:script_live_orders', horizon=3, out=str(tmp_path / 'again'), check=False,
                          replay_from=row['trace_dir'])
    assert again['status'] == 'ok', again['error']
    assert _calls(again['trace_dir']) == _calls(rec['trace_dir'])


REL_A, REL_B = {'kind': 'head', 'name': 'T1'}, {'name': 'T1', 'kind': 'head'}


def script_same_text(ctx):
    """day 0, pass 1: related with one term in two key orders (turns 1 and 2: the same sorted text); in turn 1 also
    two end_shifts with the same content in two top-level key orders (both refused: n=0) and memory_search with two
    unknown keys that a known key separates in sorted order (agent05: send_message); then end_shift tomorrow."""
    if ctx.t == 0 and ctx.pass_no == 1 and ctx.step == 0:
        return [('related', {'term': dict(REL_A)}),
                ('end_shift', {'note': 'x', 'next_wake': {'n': 0, 'kind': 'in_days'}}),
                ('end_shift', {'next_wake': {'n': 0, 'kind': 'in_days'}, 'note': 'x'}),
                ('memory_search', {'zz': 1, 'query': 'hi', 'scope': 'notes', 'aa': 2})]
    if ctx.t == 0 and ctx.pass_no == 1 and ctx.step == 1:
        return [('related', {'term': dict(REL_B)})]
    return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})] if ctx.step <= 3 else []


def test_repair_keeps_each_echo_with_its_own_call(monkeypatch, tmp_path):
    """an older recording: equal sorted texts of different calls (two turns, two blocks of one reply) are repaired
    each in its own call's result, and a schema error whose unknown keys sort apart is repaired too."""
    from agent05solo import model as M
    monkeypatch.setitem(M.SCRIPTS, 'script_same_text', script_same_text)
    rec = E.run_episode(39, 'echo:script_same_text', horizon=2, out=str(tmp_path / 'rec'), check=False)
    assert rec['status'] == 'ok', rec['error']
    src = _legacy_copy(rec['trace_dir'], tmp_path / 'legacy')
    row = E.run_episode(39, 'echo:script_same_text', horizon=2, out=str(tmp_path / 'rep'), check=False,
                        replay_from=src)
    assert row['status'] == 'ok', row['error']
    assert _calls(row['trace_dir']) == _calls(rec['trace_dir'])
    with open(os.path.join(row['trace_dir'], 'replay_repairs.json'), encoding='utf-8') as fh:
        fixed = [(x['tool'], x['call'][2:4], json.loads(x['input'])) for r in json.load(fh)['repairs']
                 for x in r['inputs']]
    assert ('related', [0, 2], {'term': REL_B}) in fixed                     # turn 1's text was already right
    assert sum(t == 'end_shift' and c[0] == 0 for t, c, _ in fixed) == 2
    keys = next(list(x) for t, c, x in fixed if t == 'memory_search')
    assert keys.index('zz') < keys.index('aa')


def script_many_alarms(ctx):
    """day 0: the role sets six alarms in one order (op first, ref before fn), shown together in day 1's alarm
    block."""
    if ctx.t == 0 and ctx.pass_no == 1 and ctx.step == 0:
        return [('end_shift', {'next_wake': {'kind': 'tomorrow'},
                               'alarms': [{'id': 'a%d' % i, 'if': dict(COND, right=i)} for i in range(6)]})]
    return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})] if ctx.step <= 1 else []


def test_repair_tries_one_order_for_alike_dicts_first(monkeypatch, tmp_path):
    """six alarms written alike, first shown together with no evidence: the shared orders come first (a few tries,
    where one order per dict on its own would take far more than REPAIR_LIMIT)."""
    from agent05solo import model as M, replay as R
    monkeypatch.setitem(M.SCRIPTS, 'script_many_alarms', script_many_alarms)
    rec = E.run_episode(39, 'echo:script_many_alarms', horizon=2, out=str(tmp_path / 'rec'), check=False)
    src = _legacy_copy(rec['trace_dir'], tmp_path / 'legacy')
    n, sha = [0], R.request_sha

    def count(*a):
        n[0] += 1
        return sha(*a)
    monkeypatch.setattr(R, 'request_sha', count)
    row = E.run_episode(39, 'echo:script_many_alarms', horizon=2, out=str(tmp_path / 'rep'), check=False,
                        replay_from=src)
    assert row['status'] == 'ok', row['error']
    assert _calls(row['trace_dir']) == _calls(rec['trace_dir']) and n[0] < 200
    # _combos: one order for the dicts with the same keys first, then the rest
    dims = [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}, {'c': 1}]
    rs = [([('a', 'b'), ('b', 'a')], [0.0, -1.0])] * 2 + [([('c',)], [0.0])]
    got = list(R._combos(dims, rs, 100))
    assert got[:2] == [(0, 0, 0), (1, 1, 0)] and sorted(got) == sorted(set(got)) and len(got) == 4


def test_head_sites_are_the_general_tools():
    """only the general tools echo call_text in the model's top-level order (action, research and withdraw_draft
    echoes have fixed orders, so their call_text proves nothing)."""
    from agent05solo import replay as R, wake
    assert set(R.HEAD_TOOLS) == set(wake.GENERAL)
