"""Session endings and tool dispatch of wake.py (ch05 5.11, ch09 9.1, ch10.6) through LLMAgent on world 39, day 0.

A scripted client returns given replies: transport failures (3 attempts, the third with the reason, then
wake_failed), no_tool, turn_cap, context, usd_cap in the middle of a pass, schema errors (0 minutes), bad_args
(2 minutes), msg_too_long, write_rejected_over_cap, the alarm technical cap (end_shift returned whole, the session
goes on), read_message and memory_search.  Every turn() gets key = (t, pass_no, role_i, turn, attempt).

agent05solo: one role, one session a day, so "the episode goes on" after a session's ending is shown on later days of
the same role (agent05: the other roles of the same day).  Messages are gone: send_message / read_message are
unknown tools (schema error, 0 minutes) and msg_too_long cannot happen; the two inbox tests become the same
bookkeeping for the event block (rows listed in a briefing that never reached the model stay pending)."""
import re

import pytest
from sim05.interface import Action

from agent05solo import trace
from agent05solo.model import BrokenResponse, Turn
from agent05solo.roles import ROLE_SLOTS
from agent05solo.tests.conftest import needs_world, run_echo

pytestmark = needs_world
END = {'kind': 'in_days', 'n': 3}


def tu(name, inp, i=0):
    return {'type': 'tool_use', 'id': 'toolu_%s_%d' % (name, i), 'name': name, 'input': inp}


class Scripted:
    """reply(role, key, messages) -> Turn, or raises; keys and requests are kept."""
    model_id = 'echo:test'

    def __init__(self, reply, usd=0.0):
        self.reply, self.usd, self.keys, self.requests = reply, usd, [], []

    def turn(self, system, messages, tools, key=None):
        assert key is not None and len(key) == 5
        self.keys.append(tuple(key))
        self.requests.append(messages)
        out = self.reply(ROLE_SLOTS[key[2]], tuple(key), messages)
        if isinstance(out, Turn):
            return out
        content = [tu(n, i, k) for k, (n, i) in enumerate(out)] or [{'type': 'text', 'text': 'x'}]
        return Turn(content, 'tool_use' if out else 'end_turn', {'input_tokens': 10, 'output_tokens': 5}, self.usd,
                    self.model_id)


def results(messages):
    last = messages[-1]['content']
    return [b['content'] for b in last if isinstance(b, dict) and b.get('type') == 'tool_result']


def go(tmp_path, client, params=None, horizon=2):
    res, agent, rec = run_echo(model=client, horizon=horizon, trace_dir=tmp_path / 'w', params=params)
    return agent, trace.read_wakes(tmp_path / 'w'), trace.read_days(tmp_path / 'w'), rec


def test_transport_failures_then_wake_failed(tmp_path):
    def reply(role, key, msgs):
        if key[0] == 0:
            if key[4] == 1:
                return Turn([tu('end_shift', {'next_wake': END})], 'max_tokens', {}, 0.0, 'echo:test')
            raise BrokenResponse('bad json')
        return [('end_shift', {'next_wake': END})]
    c = Scripted(reply)
    agent, wakes, days, _ = go(tmp_path, c)
    ops = [w for w in wakes if w['t'] == 0][0]
    assert ops['role_i'] == 0
    assert ops['ended_by'] == 'wake_failed' and [x['attempt'] for x in ops['calls']] == [1, 2, 3]
    assert [x['error'] for x in ops['calls']] == ['max_tokens', 'parse:bad json', 'parse:bad json']
    assert [k for k in c.keys if k[0] == 0] == [(0, 1, 0, 1, 1), (0, 1, 0, 1, 2), (0, 1, 0, 1, 3)]
    req = [m for k, m in zip(c.keys, c.requests) if k[0] == 0]
    assert req[1] == req[0] and req[2] != req[0] and '上一次输出没有被接收' in str(req[2][-1])
    st = agent.episode_stats()
    assert st['wake_failed'] == 1 and st['parse_retry'] == 3 and st['no_end_shift'] == 1
    assert ops['resolved_day'] is None and ops['ledger']['minutes'] == {'day_open': 20.0, 'end_shift': 15.0}


def test_no_tool_turn_cap_context(tmp_path):
    """day 0: a reply without tool calls (no_tool); the floor wakes the role on day 7: read_detail forever
    (turn_cap); a context window of 1,000: every session ends 'context' before any call."""
    def reply(role, key, msgs):
        if key[0] == 0:
            return []                                                   # no tool call
        if key[0] == 7:
            return [('read_detail', {'block': 'events'})]               # never ends: turn_cap
        return [('end_shift', {'next_wake': END})]
    agent, wakes, _, _ = go(tmp_path, Scripted(reply), params={'max_turns': 4}, horizon=9)
    by = {w['t']: w for w in wakes}
    assert sorted(by) == [0, 7]
    assert by[0]['ended_by'] == 'no_tool' and len(by[0]['calls']) == 1
    assert by[7]['ended_by'] == 'turn_cap' and len(by[7]['calls']) == 4 and by[7]['wake_reasons'] == ['floor']
    st = agent.episode_stats()
    assert st['no_tool_end'] == 1 and st['turn_cap_hit'] == 1 and st['no_end_shift'] == 2
    agent2, wakes2, _, _ = go(tmp_path / 'ctx', Scripted(reply), params={'model': {'context_window': 1000}},
                              horizon=9)
    assert all(w['ended_by'] == 'context' and w['calls'] == [] for w in wakes2)
    assert agent2.episode_stats()['context_cap_hit'] == len(wakes2) == 2


def _est0(system, messages, tools):
    """the turn-1 estimate run_wake makes (est_tokens of system blocks, tools and briefing)."""
    import json
    from agent05solo.model import est_tokens
    return sum(est_tokens(b['text']) for b in system) + est_tokens(json.dumps(tools, ensure_ascii=False)) + \
        est_tokens(messages[0]['content'][0]['text'])


class Sized(Scripted):
    """end_shift on every call; turn-1 usage reports prompt(est0) tokens; reject(role, key) may raise instead."""

    def __init__(self, prompt=lambda e: e, reject=None):
        super().__init__(None)
        self.prompt, self.reject, self.est0 = prompt, reject, {}

    def turn(self, system, messages, tools, key=None):
        self.keys.append(tuple(key))
        e = _est0(system, messages, tools)
        if key[3] == 1:
            self.est0[tuple(key)] = e
        if self.reject is not None:
            self.reject(ROLE_SLOTS[key[2]], tuple(key))
        usage = {'input_tokens': int(self.prompt(e)) if key[3] == 1 else 10, 'output_tokens': 5}
        return Turn([tu('end_shift', {'next_wake': {'kind': 'tomorrow'}})], 'tool_use', usage, 0.0, self.model_id)


def test_context_estimate_learns_the_real_prompt_size(tmp_path):
    """est_tokens undercounts some tokenizers: the first turn-1 usage that shows a prompt 1.5x the estimate makes
    every later estimate 1.5x as large, so prompts the formula alone would pass end 'context' before the call (day 1
    here; agent05: the other roles of day 0)."""
    probe = Sized()
    go(tmp_path / 'probe', probe, horizon=3)
    e0 = probe.est0[(0, 1, 0, 1, 1)]
    window = 1.25 * e0 / 0.85                                            # limit 1.25 x the day-0 estimate
    c = Sized(prompt=lambda e: 1.5 * e)
    agent, wakes, _, _ = go(tmp_path / 'a', c, params={'model': {'context_window': window}}, horizon=3)
    assert all(e < 0.85 * window for e in c.est0.values()) and len(c.est0) == 1       # the formula alone passes
    assert [(w['t'], w['role_i'], w['ended_by'], len(w['calls'])) for w in wakes] == [
        (0, 0, 'end_shift', 1), (1, 0, 'context', 0)]
    assert agent.ctx.tok_ratio == pytest.approx(1.5, abs=1e-3)
    assert agent.cost_doc()['tok_ratio'] == pytest.approx(1.5, abs=1e-3)
    assert agent.export_state()['ctx']['tok_ratio'] == agent.ctx.tok_ratio
    c1 = Sized(prompt=lambda e: e // 2)                                    # a tokenizer the formula overcounts
    agent1, wakes1, _, _ = go(tmp_path / 'small', c1, params={'model': {'context_window': window}}, horizon=3)
    assert agent1.ctx.tok_ratio == 1.0 and all(w['ended_by'] == 'end_shift' for w in wakes1) and len(wakes1) == 2
    c4 = Sized(prompt=lambda e: 100 * e)                                   # never above TOK_RATIO_MAX
    agent4, _, _, _ = go(tmp_path / 'huge', c4, params={'model': {'context_window': 10 ** 7}})
    from agent05solo.wake import TOK_RATIO_MAX
    assert agent4.ctx.tok_ratio == TOK_RATIO_MAX


def test_a_prompt_rejected_as_too_long_ends_only_the_session(tmp_path):
    """the API's 'prompt is too long' rejection is recorded (error too_long:...), ends the session with 'context',
    raises tok_ratio to stated size / estimate, and the episode goes on (the floor session of day 7 ends 'context'
    before the call at that ratio); a replay of the trace does the same."""
    from agent05solo.model import RequestRejected
    from agent05solo.replay import ReplayClient
    probe = Sized()
    go(tmp_path / 'probe', probe)
    e0 = probe.est0[(0, 1, 0, 1, 1)]
    stated, cap = int(1.7 * e0), int(1.5 * e0)

    def reject(role, key):
        if key[0] == 0 and key[3] == 1:
            raise RequestRejected("HTTP 400 on %r: Error code: 400 - {'type': 'error', 'error': {'type': "
                                  "'invalid_request_error', 'message': 'prompt is too long: %d tokens > "
                                  "%d maximum'}}" % (key, stated, cap))
    c = Sized(reject=reject)
    params = {'model': {'context_window': 1.2 * e0 / 0.85}}             # the formula alone passes every day
    agent, wakes, _, _ = go(tmp_path / 'a', c, params=params, horizon=9)
    by = {(w['t'], w['role_i']): w for w in wakes}
    first = by[(0, 0)]
    assert first['ended_by'] == 'context' and len(first['calls']) == 1
    assert first['calls'][0]['error'] == 'too_long:prompt is too long: %d tokens > %d' % (stated, cap)
    assert first['calls'][0]['response'] is None
    ratio = stated / c.est0[(0, 1, 0, 1, 1)]
    assert 1.5 < ratio < 2 and agent.ctx.tok_ratio == pytest.approx(ratio)
    later = [w for w in wakes if w['t'] > 0]
    assert [w['t'] for w in later] == [7] and all(w['ended_by'] == 'context' and w['calls'] == [] for w in later)
    assert agent.episode_stats()['context_cap_hit'] == len(later) + 1
    rc = ReplayClient(str(tmp_path / 'a' / 'w'))                           # offline replay of that trace
    agent2, wakes2, _, _ = go(tmp_path / 'replay', rc, params=params, horizon=9)
    assert [(w['t'], w['role_i'], w['ended_by'], [x['error'] for x in w['calls']]) for w in wakes2] == \
        [(w['t'], w['role_i'], w['ended_by'], [x['error'] for x in w['calls']]) for w in wakes]
    assert rc.replayed == sum(len(w['calls']) for w in wakes) and agent2.ctx.tok_ratio == agent.ctx.tok_ratio


def test_too_long_wordings():
    from agent05solo.wake import _too_long
    assert _too_long("Error code: 400 - {'message': 'prompt is too long: 300031 tokens > 262144 maximum'}") == \
        ('prompt is too long: 300031 tokens > 262144', 300031)
    assert _too_long('input length and `max_tokens` exceed context limit: 250000 + 32000 > 262144, decrease') == \
        ('input length and `max_tokens` exceed context limit: 250000 + 32000 > 262144', 250000)
    assert _too_long("This model's maximum context length is 262144 tokens. However, you requested 300000 tokens "
                     "(290000 in the messages, 10000 in the completion).")[1] == 290000
    for w in ('prompt is too long: 300031 tokens > 262144', 'input length and max_tokens exceed context limit: '
              '1 + 2 > 3'):
        assert _too_long(_too_long(w)[0]) == _too_long(w)                    # replay re-reads the recorded words
    assert _too_long("unknown field 'x'") is None and _too_long('prompt is too long') is None


def test_other_rejections_still_stop_the_episode(tmp_path):
    from agent05solo.model import RequestRejected
    from agent05solo.roles import HarnessError

    def reject(role, key):
        raise RequestRejected("HTTP 400 on %r: unknown field 'x'" % (key,))
    with pytest.raises(HarnessError, match='request rejected'):
        go(tmp_path, Sized(reject=reject))


def test_usd_cap_in_the_middle_of_a_session(tmp_path):
    def reply(role, key, msgs):
        if key[3] == 1:
            return [('request_test', {'tid': 'T1-001'}), ('set_bond', {'kind': 'single'}),
                    ('read_detail', {'block': 'events'})]
        return [('end_shift', {'next_wake': {'kind': 'tomorrow'}})]
    agent, wakes, days, rec = go(tmp_path, Scripted(reply, usd=1.0), params={'usd_cap': 4.5}, horizon=5)
    # days 0 and 1: 2 calls each; day 2: the 5th call reaches 4.5 -> its tools run, the session ends usd_cap
    assert [(w['t'], w['role_i'], w['ended_by']) for w in wakes] == [(0, 0, 'end_shift'), (1, 0, 'end_shift'),
                                                                     (2, 0, 'usd_cap')]
    assert [d['passes'] for d in days] == [[[0]], [[0]], [[0]], []]
    assert rec.actions[2][1].bond == 'single'                          # day 2 drafts still go to the world
    assert all(trace.action_str(a) == trace.action_str(Action()) for _, a in rec.actions[3:])
    st = agent.episode_stats()
    assert st['usd_cap_day'] == 2 and st['model_calls'] == 5 and st['no_end_shift'] == 0 and st['usd'] == 5.0


def test_usd_cap_on_a_reply_without_tool_calls(tmp_path):
    """the call that reaches usd_cap has no tool call: ended_by 'usd_cap', not 'no_tool' (ch09 9.1, Y17)."""
    def reply(role, key, msgs):
        return [('read_detail', {'block': 'events'})] if key[3] == 1 else []
    agent, wakes, days, _ = go(tmp_path, Scripted(reply, usd=1.0), params={'usd_cap': 2.0})
    assert [(w['role_i'], w['ended_by'], len(w['calls'])) for w in wakes] == [(0, 'usd_cap', 2)]
    st = agent.episode_stats()
    assert st['usd_cap_day'] == 0 and st['model_calls'] == 2 and st['ended_by'].get('usd_cap') == 1
    assert st['no_end_shift'] == 0 and st['no_tool_end'] == 0 and st['ended_by'].get('no_tool', 0) == 0


def test_refusals_and_free_tools(tmp_path):
    def reply(role, key, msgs):
        step = key[3]
        if step == 1:
            return [('set_price', {'tid': 'T1-001'}),                              # schema: 0 minutes
                    ('memory_search', {'query': 'x', 'scope': 'messages'}),       # bad_args: 2 minutes
                    ('send_message', {'to': ['solo'], 'text': 'self'}),            # no such tool: schema
                    ('read_message', {'msg_id': 'm-0-0-1'}),                        # no such tool: schema
                    ('write_notes', {'op': 'append', 'text': 'y' * 60}),            # over the cap of 50
                    ('memory_search', {'query': 'x', 'scope': 'notes'}),
                    ('end_shift', {'next_wake': END, 'alarms': [
                        {'id': 'a1', 'if': {'op': 'lt', 'left': {'ref': 'books.cash'}, 'right': 1}},
                        {'id': 'a2', 'if': {'op': 'lt', 'left': {'ref': 'books.cash'}, 'right': 2}}]})]
        if step == 2:
            r = results(msgs)
            assert '参数不合 schema' in r[0] and '拒绝（本地' in r[1] and '退回' in r[4]
            assert '没有这个工具：send_message' in r[2] and '没有这个工具：read_message' in r[3]
            assert '退回（没有生效）' in r[6]
            return [('end_shift', {'next_wake': END, 'alarms': [
                {'id': 'a1', 'if': {'op': 'lt', 'left': {'ref': 'books.cash'}, 'right': 1}}]})]
        return []
    agent, wakes, days, _ = go(tmp_path, Scripted(reply), params={'notes_max_chars': 50, 'alarm_tech_cap': 1})
    m = [w for w in wakes if w['role_i'] == 0][0]
    assert m['ended_by'] == 'end_shift' and len(m['calls']) == 2
    led = m['ledger']
    assert led['minutes'].get('local_reject') == 2.0 and led['minutes'].get('memory_search') == 10.0
    assert 'send_message' not in led['minutes'] and 'read_message' not in led['minutes']
    st = agent.episode_stats()
    assert st['tool_schema_error'] == 3 and st['local_reject'] == 1 and st['msg_too_long'] == 0
    assert st['write_rejected_over_cap'] == 1 and st['alarm_tech_cap_hit'] == 1 and st['alarms_set'] == 1
    assert list(agent.ctx.queue.alarms[0]) == ['a1']
    alarms = trace.read_alarms(tmp_path / 'w')
    assert [a['event'] for a in alarms] == ['invalid', 'set']


TH = {'type': 'thinking', 'thinking': 't', 'signature': ''}
TX = {'type': 'text', 'text': 'x'}
ORDER = {'model': {'reply_block_order': 'thinking_text_tools'}}


def _order_reply(bad_on_attempt_1):
    def reply(role, key, msgs):
        if role == 'solo':
            end = tu('end_shift', {'next_wake': END})
            if bad_on_attempt_1 and key[4] == 1:
                return Turn([TH, end, TX], 'tool_use', {}, 0.0, 'echo:test')      # text after the tool call
            return Turn([TH, TX, end], 'tool_use', {}, 0.0, 'echo:test')
        return [('end_shift', {'next_wake': END})]
    return reply


def test_reply_block_order_is_a_transport_failure(tmp_path):
    """model.reply_block_order: a reply with text after a tool call is retried (its tool calls do not run)."""
    c = Scripted(_order_reply(True))
    agent, wakes, _, _ = go(tmp_path, c, params=ORDER)
    ops = [w for w in wakes if w['role_i'] == 0]
    assert ops and all([x['error'] for x in w['calls']] == ['parse:block_order', None] for w in ops)
    assert all(w['ended_by'] == 'end_shift' for w in ops)
    assert agent.episode_stats()['parse_retry'] == len(ops)
    req = [m for k, m in zip(c.keys, c.requests) if k[2] == 0]
    assert req[1] == req[0]                                     # attempt 2 resends as is


def test_reply_block_order_off_by_default(tmp_path):
    agent, wakes, _, _ = go(tmp_path, Scripted(_order_reply(True)))
    ops = [w for w in wakes if w['role_i'] == 0]
    assert ops and all([x['error'] for x in w['calls']] == [None] for w in ops)
    assert agent.episode_stats()['parse_retry'] == 0


def test_reply_block_order_rules():
    import pytest
    from agent05solo.roles import HarnessError
    from agent05solo.wake import _transport_failure
    t = lambda *bs: Turn(list(bs), 'tool_use', {}, 0.0, 'm')
    u, u2 = tu('note', {}), tu('note', {}, 1)
    ok = [(TH, TX, u), (u,), (TX, u), (TH, TH, u, u2), (TH, TX, TX, u), (TX, TH)]   # the last: no tool call
    bad = [(TH, u, TX), (u, TX), (TH, u, TH), (TH, u, TH, u2), (TX, TH, u), (TH, u, TX, u2)]
    assert [_transport_failure(t(*bs), 'thinking_text_tools') for bs in ok] == [None] * len(ok)
    assert [_transport_failure(t(*bs), 'thinking_text_tools') for bs in bad] == ['parse:block_order'] * len(bad)
    assert [_transport_failure(t(*bs)) for bs in bad] == [None] * len(bad)
    with pytest.raises(HarnessError):
        _transport_failure(t(TH, u), 'bogus')


# ---------------------------------------------------------------------------------------------- reduced briefing
class Seen(Scripted):
    """Scripted that also keeps the system blocks and a copy of the messages of every request, and reports a turn-1
    prompt size of usage_ratio x the request's est_tokens estimate (other turns 10 tokens)."""

    def __init__(self, reply, usage_ratio=None):
        super().__init__(reply)
        self.systems, self.usage_ratio = [], usage_ratio or {}

    def turn(self, system, messages, tools, key=None):
        import copy
        self.systems.append(system)
        out = super().turn(system, messages, tools, key=key)
        self.requests[-1] = copy.deepcopy(messages)                  # run_wake appends to the same list later
        r = self.usage_ratio.get(ROLE_SLOTS[key[2]])
        if r is not None and key[3] == 1:
            out = Turn(out.content, out.stop_reason, {'input_tokens': int(r * _est0(system, messages, tools)),
                                                      'output_tokens': 5}, out.usd, out.served_model)
        return out


def go_with(tmp_path, client, params=None, prep=None, horizon=2):
    """go() with prep(agent) run on the fresh agent before day 0."""
    from sim05.run import run_policy
    from agent05solo.agent import LLMAgent
    from agent05solo.tests.conftest import Recorder, load39
    agent = LLMAgent(39, params=params, model=client, trace_dir=str(tmp_path / 'w'))
    if prep is not None:
        prep(agent)
    run_policy(load39(), Recorder(agent), run_seed=0, horizon=horizon)
    return agent, trace.read_wakes(tmp_path / 'w')


def _first_text(client, key):
    return client.requests[client.keys.index(key)][0]['content'][0]['text']


BIG_NOTES = '\n\n'.join('段落%d %s' % (i, 'x' * 2000) for i in range(30))          # ~60k chars, ~16k est tokens
TOMORROW = {'kind': 'tomorrow'}


def _notes_reply(role, key, msgs):
    """day 0: read_detail('notes') in a full session (refused), then the big notes; day 1 (reduced): pages 1, last
    and 99, then prune; later days: tomorrow."""
    t, pass_no, turn = key[0], key[1], key[3]
    if t == 0 and turn == 1:
        return [('read_detail', {'block': 'notes'})]
    if t == 0:
        return [('write_notes', {'op': 'replace', 'text': BIG_NOTES}), ('end_shift', {'next_wake': TOMORROW})]
    if t == 1 and turn == 1:
        m = re.search(r"共 (\d+) 页", msgs[0]['content'][0]['text'])       # the probe run's briefing is full
        n = int(m.group(1)) if m else 1
        return [('read_detail', {'block': 'notes', 'page': 1}), ('read_detail', {'block': 'notes', 'page': n}),
                ('read_detail', {'block': 'notes', 'page': 99})]
    if t == 1:
        return [('write_notes', {'op': 'replace', 'text': '只留一句'}), ('end_shift', {'next_wake': TOMORROW})]
    return [('end_shift', {'next_wake': TOMORROW})]


def test_reduced_briefing_pages_the_notes(tmp_path):
    """a briefing over the limit because of the notes goes out at level 1: an opening block with the sizes, the
    room left and the page size, the notes as read_detail('notes') pages (0 minutes) sized to that room; the role
    prunes and its next briefing is full again.  'notes' is not a block outside a reduced session.  tok_ratio is
    calibrated on the request actually sent.  With max_tokens too big for the room no level is used."""
    from agent05solo.actions import tools_for
    probe = Seen(_notes_reply)
    go_with(tmp_path / 'probe', probe, horizon=4)
    k = (1, 1, 0, 1, 1)
    req = probe.requests[probe.keys.index(k)]
    full = _est0(probe.systems[probe.keys.index(k)], req, tools_for(0))
    assert '段落29' in req[0]['content'][0]['text']                         # the probe run sent the full notes
    window = (full - 4000) / 0.85                                        # limit = full - 4,000: notes must go
    c = Seen(_notes_reply, usage_ratio={'solo': 1.05})
    agent, wakes = go_with(tmp_path, c, params={'model': {'context_window': window, 'max_tokens': 500}}, horizon=4)
    by = {(w['t'], w['pass_no'], w['role_i']): w for w in wakes}
    m1 = by[(1, 1, 0)]
    red = m1['inputs']['reduced']
    assert m1['ended_by'] == 'end_shift' and red['level'] == 1
    text = _first_text(c, k)
    assert text.startswith('## 上下文超限：本班次是精简简报') and '段落0' not in text
    assert "read_detail('notes', page=1)" in text and '本班次没有全文放进来' in text
    n, chars = red['notes_pages'], red['page_chars']
    r = red['full'] / red['est_full']                                     # tok_ratio of the session (~1.05)
    room = red['limit'] - red['est0'] * r
    assert re.search('离上限还有约 +%s tokens' % '{:,}'.format(int(round(room))), text)     # fixed width
    assert '每页最多 %s 字' % '{:,}'.format(chars) in text and '最多 500 tokens' in text
    assert '这次请求和那一页都按估算另留了 2%' in text
    assert '系统提示里第 0 版折叠时的 0 条约 0，本季增量 0 条约 0' in text      # entries only, no block headings
    assert 1 < n and chars < 20000                                        # one page fits after the reply, 2% kept:
    assert (red['est0'] + chars * 1.1 + 300) * r * 1.02 + 500 <= red['limit']
    r = results(c.requests[c.keys.index((1, 1, 0, 2, 1))])
    assert '## notes（第 1 / %d 页）' % n in r[0] and '【笔记正文】' in r[0] and '段落0' in r[0]
    assert '## notes（第 %d / %d 页）' % (n, n) in r[1] and '段落29' in r[1]
    assert '拒绝（本地' in r[2] and '没有第 99 页' in r[2]
    assert m1['ledger']['minutes'].get('read_detail') is None              # notes pages are 0 minutes
    m2 = by[(2, 1, 0)]
    assert 'reduced' not in m2['inputs'] and '只留一句' in _first_text(c, (2, 1, 0, 1, 1))
    ops0 = results(c.requests[c.keys.index((0, 1, 0, 2, 1))])
    assert '拒绝（本地' in ops0[0]                                           # not a block in a full session
    est_sent = _est0(c.systems[c.keys.index(k)], c.requests[c.keys.index(k)], tools_for(0))
    assert est_sent == m1['inputs']['reduced']['est0'] < full - 4000
    assert agent.ctx.tok_ratio == pytest.approx(1.05, abs=1e-3)           # reduced est0, not the full one
    c2 = Seen(_notes_reply, usage_ratio={'solo': 1.05})                   # default max_tokens 16,000: no room
    _, wakes2 = go_with(tmp_path / 'big', c2, params={'model': {'context_window': window}}, horizon=3)
    m1b = [w for w in wakes2 if (w['t'], w['role_i']) == (1, 0)][0]
    assert m1b['ended_by'] == 'context' and m1b['calls'] == [] and m1b['inputs']['reduced']['level'] is None


CJK_NOTES = '\n\n'.join(['长' * 30000] + ['段落%d %s' % (i, '字' * 3000) for i in range(5)])   # ~45k chars, ~50k est


def _cjk_reply(role, key, msgs):
    t, turn = key[0], key[3]
    if t == 0:
        return [('write_notes', {'op': 'replace', 'text': CJK_NOTES}), ('end_shift', {'next_wake': TOMORROW})]
    if t == 1 and turn == 1:
        return [('read_detail', {'block': 'notes', 'page': 2})]
    if t == 1 and turn == 2:
        return [('read_detail', {'block': 'notes', 'page': 1})]
    return [('end_shift', {'next_wake': TOMORROW})]


def test_reduced_page_fits_after_the_reply_and_long_lines_are_marked(tmp_path):
    """CJK notes, a request whose real size is its estimate: reading a full page (page 2: page 1 holds the two
    headings, the long line's first piece does not fit beside them) does not end the session, the page was sized to
    the room; a line longer than a page is cut with CUT_MARK, and taking the marks out gives the line back."""
    from agent05solo.actions import tools_for
    from agent05solo.wake import CUT_MARK, _cut_long
    from agent05solo.tooling import page_texts
    probe = Seen(_cjk_reply)
    go_with(tmp_path / 'probe', probe, horizon=3)
    k = (1, 1, 0, 1, 1)
    full = _est0(probe.systems[probe.keys.index(k)], probe.requests[probe.keys.index(k)], tools_for(0))
    window = (full - 40000) / 0.85
    c = Seen(_cjk_reply, usage_ratio={'solo': 1.0})
    _, wakes = go_with(tmp_path, c, params={'model': {'context_window': window, 'max_tokens': 500}}, horizon=3)
    m1 = [w for w in wakes if (w['t'], w['role_i']) == (1, 0)][0]
    red = m1['inputs']['reduced']
    assert red['level'] == 1 and red['page_chars'] < 20000 and m1['ended_by'] == 'end_shift'
    r1 = results(c.requests[c.keys.index((1, 1, 0, 2, 1))])                # turn 2 went out with page 2
    assert '## notes（第 2 / %d 页）' % red['notes_pages'] in r1[0] and r1[0].count(CUT_MARK) == 1
    assert red['page_chars'] - 30 <= r1[0].count('长') + len(CUT_MARK) <= red['page_chars']
    r2 = results(c.requests[c.keys.index((1, 1, 0, 3, 1))])
    assert '## notes（第 1 / ' in r2[0] and '【笔记正文】（45,030 字）' not in r2[0] and '【笔记正文】' in r2[0]
    lines = ['头', '长' * 100, '尾']
    pieces = _cut_long(lines, 40)
    assert all(len(x) <= 40 for x in pieces) and sum(x.endswith(CUT_MARK) for x in pieces) == len(pieces) - 3
    assert '\n'.join(pieces).replace(CUT_MARK + '\n', '') == '\n'.join(lines)
    assert len(page_texts('notes', pieces, 40)) >= len(pieces) - 1                      # paginate cuts nothing more


def _memo_prep(agent):
    from agent05solo.memory import CompanyMemo, MemoEntry
    agent.ctx.memo = CompanyMemo(version=1, frozen=tuple(
        MemoEntry('c-0-0-%d' % i, 'k%d' % i, '条目%d %s' % (i, 'y' * 1500), 'solo', 0, 'solo', 0) for i in range(40)))


def _memo_reply(role, key, msgs):
    if key[3] == 1:
        return [('read_detail', {'block': 'memo'}), ('write_company_memo', {'op': 'delete', 'entry_id': 'c-0-0-0',
                                                                             'text': ''})]
    if key[3] == 2:
        return [('read_detail', {'block': 'memo'})]
    return [('end_shift', {'next_wake': TOMORROW})]


def test_reduced_briefing_level_2_pages_the_memo(tmp_path):
    """the frozen memo in the system prompt is what does not fit: level 1 (notes) is not enough, level 2 replaces
    the frozen memo block and the delta by read_detail('memo') pages of every entry now, from the session's working
    copy; the reduced system block never reaches system_cache."""
    from agent05solo.actions import tools_for
    probe = Seen(_memo_reply)
    go_with(tmp_path / 'probe', probe, prep=_memo_prep, horizon=2)
    k = (0, 1, 0, 1, 1)
    full = _est0(probe.systems[probe.keys.index(k)], probe.requests[probe.keys.index(k)], tools_for(0))
    window = (full - 8000) / 0.85
    c = Seen(_memo_reply)
    agent, wakes = go_with(tmp_path, c, params={'model': {'context_window': window, 'max_tokens': 500}},
                           prep=_memo_prep, horizon=2)
    ops = [w for w in wakes if w['role_i'] == 0][0]
    assert ops['ended_by'] == 'end_shift' and ops['inputs']['reduced']['level'] == 2
    sys0 = c.systems[c.keys.index(k)]
    assert '本班次没有放进来' in sys0[1]['text'] and 'y' * 100 not in sys0[1]['text']
    assert sys0[0] == probe.systems[probe.keys.index(k)][0]                 # the static block as usual
    text = _first_text(c, k)
    assert "read_detail('memo', page=1)" in text and '当前全部条目 40 条' in text and '第 91 天开头' in text
    assert '系统提示里的条目没有放进来；本季没有增量' in text and '本季增量 0 条约 0' in text
    r1 = results(c.requests[c.keys.index((0, 1, 0, 2, 1))])
    assert '公司记忆当前全部条目（40 条' in r1[0] and '条目0 ' in r1[0]
    r2 = results(c.requests[c.keys.index((0, 1, 0, 3, 1))])
    assert '公司记忆当前全部条目（39 条' in r2[0] and '条目0 ' not in r2[0]   # the working copy after the delete
    cached = agent.ctx.system_cache[0][1]
    assert 'y' * 100 in cached[1]['text']                                   # the cache keeps the full blocks


def test_events_stay_pending_when_the_request_is_rejected_as_too_long(tmp_path):
    """the briefing never reached the model: the event rows it listed stay pending and come again in the role's next
    session (agent05: inbox messages, here the event block, the same after_render bookkeeping); a replay of the
    trace does the same."""
    from agent05solo.agent import LLMAgent
    from agent05solo.model import RequestRejected
    from agent05solo.replay import ReplayClient
    from agent05solo.tests.test_scheduler import FakeRun, end, fake_obs
    ev = {'kind': 'quote', 'quote_id': 41, 'supplier_id': 2, 'tid': 'T1-001', 'day': 1}
    events = (lambda t: [dict(ev)] if t == 1 else [])

    def script(ctx):
        if ctx.t == 0:
            return [end({'kind': 'in_days', 'n': 2})] if ctx.step == 0 else []
        if ctx.t == 1:
            raise RequestRejected("HTTP 400: {'message': 'prompt is too long: 5 tokens > 4 maximum'}")
        return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w', events=events).run(3)
    wakes = run.wakes()
    assert [(w['t'], w['wake_reasons'], w['ended_by']) for w in wakes] == [
        (0, ['day0'], 'end_shift'), (1, ['event'], 'context'), (2, ['planned'], 'end_shift')]
    assert wakes[1]['calls'][0]['error'].startswith('too_long:')
    assert 'quote_id=41' in run.briefings[(1, 1, 'solo')] and 'quote_id=41' in run.briefings[(2, 1, 'solo')]
    assert run.agent.ctx.tok_ratio == 1.0 and run.agent.ctx.event_tape.pending_for('solo') == []
    rc = ReplayClient(str(tmp_path / 'w'))
    agent2 = LLMAgent(0, model=rc, trace_dir=str(tmp_path / 'replay'))
    for t in range(3):
        agent2.act(t, fake_obs(t, events(t)))
    wakes2 = trace.read_wakes(tmp_path / 'replay')
    assert [(w['t'], w['pass_no'], w['role_i'], w['ended_by']) for w in wakes2] == \
        [(w['t'], w['pass_no'], w['role_i'], w['ended_by']) for w in wakes]
    assert rc.replayed == sum(len(w['calls']) for w in wakes)


def test_no_call_context_end_leaves_the_event_rows_pending(tmp_path):
    """still over the limit at level 2: 'context' with no call, and the event rows the briefing listed stay pending
    (the role sees them in its next session that fits)."""
    from agent05solo.tests.test_scheduler import FakeRun, end
    ev = {'kind': 'quote', 'quote_id': 42, 'supplier_id': 2, 'tid': 'T1-001', 'day': 0}
    run = FakeRun(lambda ctx: [end({'kind': 'tomorrow'})], params={'model': {'context_window': 1000}},
                  trace_dir=tmp_path / 'w', events=lambda t: [dict(ev)] if t == 0 else []).run(2)
    wakes = run.wakes()
    assert wakes and all(w['ended_by'] == 'context' and w['calls'] == [] for w in wakes)
    assert wakes[0]['inputs']['reduced']['level'] is None
    assert [x['event']['quote_id'] for x in run.agent.ctx.event_tape.pending_for('solo')] == [42]


def test_reduced_head_states_its_own_size_across_a_digit_boundary(tmp_path):
    """the opening block states the estimate of the very request it is in and the room left; around a room of
    10,000 (one digit fewer below) the stated figures still equal the request's own.  They are written at a fixed
    width, so the head's length does not depend on them and the settle loop has a fixed point."""
    from agent05solo.observe import reduced_head
    from agent05solo.actions import tools_for
    probe = Seen(_notes_reply)
    go_with(tmp_path / 'probe', probe, horizon=3)
    k = (1, 1, 0, 1, 1)
    full = _est0(probe.systems[probe.keys.index(k)], probe.requests[probe.keys.index(k)], tools_for(0))
    c0 = Seen(_notes_reply, usage_ratio={'solo': 1.05})
    _, w0 = go_with(tmp_path / 'c0', c0, params={'model': {'context_window': (full - 4000) / 0.85, 'max_tokens': 500}},
                    horizon=3)
    red0 = [w for w in w0 if (w['t'], w['role_i']) == (1, 0)][0]['inputs']['reduced']
    r = red0['full'] / red0['est_full']
    base = red0['est0'] * r + 10000                                      # the limit that leaves a room of 10,000
    seen = set()
    for i, d in enumerate(range(-40, 41, 20)):
        limit = base + d + 0.37
        c = Seen(_notes_reply, usage_ratio={'solo': 1.05})
        _, wakes = go_with(tmp_path / ('s%d' % i), c, horizon=3,
                           params={'model': {'context_window': limit / 0.85, 'max_tokens': 500}})
        m1 = [w for w in wakes if (w['t'], w['role_i']) == (1, 0)][0]
        red = m1['inputs']['reduced']
        assert red['level'] == 1
        est = _est0(c.systems[c.keys.index(k)], c.requests[c.keys.index(k)], tools_for(0))
        assert est == red['est0']
        line = [x for x in _first_text(c, k).split('\n') if x.startswith('精简后')][0]
        got = re.search(r'估算约 +([\d,]+) tokens，离上限还有约 +([\d,]+) tokens', line).groups()
        assert got == ('{:,}'.format(int(round(est * r))), '{:,}'.format(int(round(red['limit'] - est * r))))
        seen.add(len(got[1]))
    assert seen == {5, 6}                                                 # both sides of the boundary were run
    a = dict(red0, level=1, est=red0['limit'] - 10000.2, room=10000.2, page_chars=4000, page_tokens=4700.0,
             handoff_page=1, notes_pages=3, memo_pages=1)
    b = dict(a, est=red0['limit'] - 9999.4, room=9999.4)
    ha, hb = '\n'.join(reduced_head(a)), '\n'.join(reduced_head(b))
    assert ha != hb and len(ha) == len(hb) and '约  9,999 tokens' in hb


def test_handoff_page_is_where_the_handoff_text_starts():
    """a handoff line too long to sit beside the 【交接条】 heading starts on page 2; a short one on page 1."""
    from types import SimpleNamespace
    from agent05solo.wake import CUT_MARK, _handoff_page, reduced_pages
    long_s = SimpleNamespace(notes=SimpleNamespace(handoff='交' * 9000, handoff_day=0, text='正文'), page_chars=4000)
    assert _handoff_page(long_s) == 2
    pages = reduced_pages('notes', long_s, None)
    assert pages[0].startswith('【交接条】') and '交交' not in pages[0] and pages[1].startswith('交' * 100)
    assert CUT_MARK in pages[1]
    short = SimpleNamespace(notes=SimpleNamespace(handoff='明天先看库存', handoff_day=3, text='正文'), page_chars=4000)
    assert _handoff_page(short) == 1 and '明天先看库存' in reduced_pages('notes', short, None)[0]


def test_smallest_pages_are_tried_before_a_level_is_given_up(tmp_path, monkeypatch):
    """at the smallest limit where level 1 with pages of REDUCED_PAGE_MIN fits (worked out from the estimate of that
    request), the loop, which starts at REDUCED_PAGE_CHARS with a first render that states the full size and is a
    little longer, still gets there instead of giving the level up."""
    import itertools
    import agent05solo.wake as W
    n = itertools.count()

    def run(limit, start=None):
        if start is not None:
            monkeypatch.setattr(W, 'REDUCED_PAGE_CHARS', start)
        try:
            c = Seen(_cjk_reply)
            _, wakes = go_with(tmp_path / ('run%d' % next(n)), c, horizon=3,
                               params={'model': {'context_window': limit / 0.85, 'max_tokens': 500}})
        finally:
            monkeypatch.setattr(W, 'REDUCED_PAGE_CHARS', 20000)
        return [w for w in wakes if (w['t'], w['role_i']) == (1, 0)][0]['inputs']['reduced']
    ref = run(60000.0, W.REDUCED_PAGE_MIN)                 # the level-1 request with the smallest pages
    assert ref['level'] == 1 and ref['page_chars'] == W.REDUCED_PAGE_MIN
    r = ref['full'] / ref['est_full']
    edge = (ref['est0'] + W.REDUCED_PAGE_MIN * 1.1 + W.PAGE_SLACK) * r * (1 + W.PAGE_MARGIN) + 500   # its fit, exactly
    for d in (0.001, 0.3, 0.6):
        red = run(edge + d)
        assert (red['level'], red.get('page_chars'), red['est0']) == (1, W.REDUCED_PAGE_MIN, ref['est0'])
    assert run(edge - 0.5)['level'] != 1
    est = W._est_request                                    # a first render a few tokens longer than the last
    monkeypatch.setattr(W, '_est_request', lambda sy, to, fi: est(sy, to, fi) + (
        5 if '每页最多 20,000 字' in fi['content'][0]['text'] else 0))
    red = run(edge + 0.001)
    assert (red['level'], red.get('page_chars'), red['est0']) == (1, W.REDUCED_PAGE_MIN, ref['est0'])
