"""No latent variable reaches the agent (ch05, ch07, ch10.7, ch12 M3).

Default: a deterministic EchoClient replay of world 39, horizon 60, offline.  The script adds read_detail calls,
memory_search calls and note / memo writes to the default one.  Checked: the seven obs_doc of every day (each leaf
path is in ROLE_VIEW, and sim05's latent_hits finds nothing), every raw research answer, every read_detail return,
every memory_search return, the notes after every write (write_notes, end_shift handoff) and the company memo after
every write.  Text in notes, memo and search returns also goes through memory._ECHO; its hit count is only reported.
memory_search gets the session's memory as its store from wake.py (the wrapper below only records the returns and
asserts the store is given).
`--trace-dir DIR`: the same checks on the level >= 1 trace of a real-model episode, session by session (obs_doc,
notes, handoff, memo delta in the session inputs; research arguments and raw world answers in the tool records).
Also here: memory_search and the notes writers on hand-made memory, and alarm hits in the event block.
agent05solo: one obs_doc a day (the union view), memory_search scopes notes / archive / company (no messages)."""
import pytest
from sim05.tests.test_interface import latent_hits

from agent05solo import memory, messages, observe, trace, tooling, wake
from agent05solo.memory import echo_count, echo_hits
from agent05solo.model import EchoClient, script_default
from agent05solo.roles import ROLE_SLOTS
from agent05solo.tests.conftest import WORLD39, run_echo


def _trie(role):
    t = {}
    for a in observe.VIEW_ATOMS[role]:
        node = t
        for k in a.path:
            node = node.setdefault(k, {})
        spec = node.setdefault(None, [])
        spec.append(a)
    return t


def leaf_problems(doc, role):
    """paths of `doc` that no ROLE_VIEW atom of `role` covers (empty = every leaf is in the view)."""
    out = []

    def walk(d, node, path):
        for k, v in d.items():
            if k == 'events' and not path:
                continue
            sub = node.get(k)
            if sub is None:
                out.append('.'.join(path + [k]))
                continue
            atoms = sub.get(None)
            if atoms:
                whole = any(a.sel is None for a in atoms)
                if whole:
                    continue
                deeper = {rk: rv for rk, rv in v.items() if rk in sub} if isinstance(v, dict) else {}
                if deeper:                                   # keys covered by a longer view path (ads.account)
                    walk(deeper, sub, path + [k])
                for a in atoms:
                    if a.sel == '*' and a.fields:
                        rows = [rv for rk, rv in v.items() if rk not in deeper] if isinstance(v, dict) else \
                            v if isinstance(v, list) else ()
                        fields = {f for b in atoms for f in (b.fields or ())}
                        for r in rows:
                            if isinstance(r, dict) and not set(r) <= fields:
                                out.append('.'.join(path + [k]) + '[*]' + str(sorted(set(r) - fields)))
                    elif a.sel not in (None, '*') and isinstance(v, dict) and not set(v) <= {b.sel for b in atoms}:
                        out.append('.'.join(path + [k]))
                continue
            if isinstance(v, dict):
                walk(v, sub, path + [k])
            else:
                out.append('.'.join(path + [k]))
    walk(doc, _trie(role), [])
    return out


def script(ctx):
    """default script plus read_detail, memory_search and note / memo writes in the second reply."""
    if ctx.step == 1:
        extra = [('read_detail', {'block': 'series'}), ('read_detail', {'block': 'events'}),
                 ('read_detail', {'block': 'books.cash'}),
                 ('write_notes', {'op': 'append', 'text': 'day %d note' % ctx.t}),
                 ('memory_search', {'query': 'note', 'scope': 'notes'}),
                 ('memory_search', {'query': '', 'scope': 'archive' if ctx.t % 2 else 'notes'})]
        extra.append(('memory_search', {'query': 'memo', 'scope': 'company', 'since_day': ctx.t - 20}))
        blocks = [b for r in ctx.results for b in observe.RESULT_RE.findall(r)]
        if blocks:
            extra.append(('read_detail', {'block': '%s-%s-%s-%s' % blocks[0]}))
        extra.append(('write_company_memo', {'op': 'add', 'text': 'memo %d' % ctx.t, 'key': 'k%d' % ctx.t}))
        return extra + list(script_default(ctx))
    return script_default(ctx)


def _check_trace(d):
    """(problems, sessions checked, _ECHO hits) over the session records of a trace folder.  Research calls that
    reached the world are checked through their ToolRec: the arguments (kw) and the raw world answer (raw, ch05 5.10).
    read_detail returns exist in a trace only as rendered text (level 2 blobs), which has no keys for latent_hits; the
    values behind them are the obs_doc checked here and the whole-observation blocks read_detail itself checks at run
    time (HarnessError on a latent name)."""
    problems, n, echo = [], 0, 0
    n_raw = _check_trace.raw = [0]
    for w in trace.read_wakes(d):
        inp = w.get('inputs') or {}
        doc = inp.get('obs_doc')
        if doc is None:
            continue
        n += 1
        role = ROLE_SLOTS[w['role_i']]
        problems += [(w['t'], role, p) for p in leaf_problems(doc, role)]
        problems += [(w['t'], role, h) for h in latent_hits(doc)]
        for name in ('notes', 'handoff', 'memo_delta', 'events'):
            problems += [(w['t'], role, name, h) for h in latent_hits(inp.get(name), name)]
        for tool in w.get('tools') or ():
            problems += [(w['t'], role, tool.get('tool'), h) for h in latent_hits(tool.get('kw'), 'kw')]
            if 'raw' not in tool:
                problems.append((w['t'], role, tool.get('tool'), 'no raw answer in the ToolRec'))
            problems += [(w['t'], role, tool.get('tool'), h) for h in latent_hits(tool.get('raw'), 'raw')]
            n_raw[0] += tool.get('raw') is not None
        echo += echo_count(inp.get('notes'), inp.get('handoff'),
                           [x.get('text') for x in inp.get('memo_delta') or () if isinstance(x, dict)])
    return problems, n, echo


class _Seen:
    """wrappers around the memory writers and memory_search as wake.py calls them."""

    def __init__(self, monkeypatch):
        self.notes, self.memo, self.search, self.ctx = [], [], [], None
        real_run, real_notes, real_hand = wake.run_tool, wake.apply_notes_op, wake.set_handoff
        real_memo, real_search = wake.append_memo_op, memory.memory_search

        def run_tool(s, ctx, name, inp, msg_id=''):
            self.ctx = ctx
            return real_run(s, ctx, name, inp, msg_id)

        def notes_op(notes, *a, **kw):
            out = real_notes(notes, *a, **kw)
            self.notes.append(out)
            return out

        def handoff(notes, *a, **kw):
            out = real_hand(notes, *a, **kw)
            self.notes.append(out)
            return out

        def memo_op(memo, *a, **kw):
            out = real_memo(memo, *a, **kw)
            self.memo.append((out, list(memo.entries().values()), memo.delta_view()))
            return out

        def search(query, scope, since_day, role, store=None):
            assert store is not None, 'wake.py calls memory_search without the session memory'
            out = real_search(query, scope, since_day, role, store)
            self.search.append((role, scope, out))
            return out
        monkeypatch.setattr(wake, 'run_tool', run_tool)
        monkeypatch.setattr(wake, 'apply_notes_op', notes_op)
        monkeypatch.setattr(wake, 'set_handoff', handoff)
        monkeypatch.setattr(wake, 'append_memo_op', memo_op)
        monkeypatch.setattr(wake, 'memory_search', search)


def test_no_latent(monkeypatch, tmp_path, request):
    d = request.config.getoption('--trace-dir')
    if d:                                                  # a real-model trace, session by session
        problems, n, echo = _check_trace(d)
        assert n > 0, 'no level >= 1 session inputs in %s' % d
        assert problems == []
        print('memory _ECHO hits in session inputs (report only): %d' % echo)
        return
    if not WORLD39.is_file():
        pytest.skip('world 39 pickle not present')
    seen = {'docs': [], 'answers': [], 'details': []}
    real_doc, real_result, real_detail = observe.obs_doc, tooling.RoleToolBox._result, observe.read_detail

    def obs_doc(obs, role, events=None):
        d = real_doc(obs, role, events)
        seen['docs'].append((role, d))
        return d

    def result(self, name, a, value, m, **kw):
        seen['answers'].append((name, value))
        return real_result(self, name, a, value, m, **kw)

    def read_detail(slot, block, page=1, ctx=None):
        out = real_detail(slot, block, page, ctx)
        seen['details'].append((slot, block, out[0]))
        return out

    monkeypatch.setattr(observe, 'obs_doc', obs_doc)
    monkeypatch.setattr(tooling.RoleToolBox, '_result', result)
    monkeypatch.setattr(observe, 'read_detail', read_detail)
    mem = _Seen(monkeypatch)
    res, agent, rec = run_echo(model=EchoClient(script), trace_dir=tmp_path / 'nl')
    assert res.days_run == 60
    assert len(seen['docs']) == 1 * 59 and {r for r, _ in seen['docs']} == {'solo'}
    for role, d in seen['docs']:
        assert leaf_problems(d, role) == [], role
        assert latent_hits(d) == [], role
    assert seen['answers'] and all(latent_hits(v) == [] for _, v in seen['answers'])
    n_sess = agent.stats.sessions
    assert n_sess >= 9 and len(seen['details']) >= 3 * n_sess
    assert all(latent_hits(txt) == [] for _, _, txt in seen['details'])
    ctx = agent.ctx
    assert all(latent_hits(ctx.notes[r]) == [] for r in ROLE_SLOTS)
    # the memo entries and their view (the container's own field 'delta' is a word of ours, not world data)
    assert latent_hits(list(ctx.memo.entries().values())) == [] and latent_hits(ctx.memo.delta_view()) == []
    assert ctx.memo.entries() and any(ctx.notes[r].text for r in ROLE_SLOTS)
    # after every write: the notes (write_notes, end_shift handoff) and the memo working copy
    assert len(mem.notes) >= 2 * n_sess and len(mem.memo) >= n_sess
    for n in mem.notes:
        assert latent_hits(n, 'notes') == []
    for op, entries, delta in mem.memo:
        assert latent_hits(op, 'op') == [] and latent_hits(entries, 'memo') == [] and latent_hits(delta, 'delta') == []
    # every memory_search return
    scopes = {sc for _, sc, _ in mem.search}
    assert scopes == {'notes', 'archive', 'company'} == set(memory.SCOPES)
    assert any(hits for _, sc, hits in mem.search if sc == 'notes')
    assert any(hits for _, sc, hits in mem.search if sc == 'company')
    for role, sc, hits in mem.search:
        assert latent_hits(hits, 'hits') == [] and all(isinstance(h, str) for h in hits)
    echo = sum(echo_hits(ctx.notes[r].text) for r in ROLE_SLOTS) + sum(echo_hits(e.text)
                                                                         for e in ctx.memo.entries().values())
    echo_search = sum(echo_count(list(h)) for _, _, h in mem.search)
    print('memory _ECHO hits (report only): %d; in memory_search returns: %d' % (echo, echo_search))
    problems, n, _ = _check_trace(tmp_path / 'nl')
    assert n == agent.stats.sessions and problems == []
    assert _check_trace.raw[0] > 0                    # ToolRecs hold the raw answers ('no raw answer' is a problem)


def test_trace_mode_checks_the_raw_research_answers(tmp_path):
    """SC-4 (ch05 5.10, ch10.7): the raw world answer of every research call is in the level >= 1 ToolRec, and the
    --trace-dir mode runs latent_hits on it (a planted latent name is found); level 0 keeps no raw answer."""
    from sim05.interface import LATENT_NAMES
    name = sorted(LATENT_NAMES)[0]
    for level in (1, 0):
        d = tmp_path / ('l%d' % level)
        w = trace.TraceWriter(str(d), level)
        tool = trace.ToolRec(seq=1, role_i=0, tool='rival_store', args=[], kw={'shop_public_id': 'x'}, call_no=1,
                             minutes=12.0, ok=True, result_sha='s', result='text', raw={'items': [{name: 1.0}]})
        w.wake(trace.WakeRec(t=0, pass_no=1, role_i=0, session_no=1, wake_reason='day0', wake_reasons=['day0'],
                             forced=False, inputs={'obs_doc': {}}, tools=[tool]))
        w.day(trace.DayRec(t=0, passes=[[0]], action={}, clock_log=[], clock_used=[0.0] * 7, ledger={}))
        got = trace.read_wakes(str(d))[0]['tools'][0]
        if level == 1:
            assert got['raw'] == {'items': [{name: 1.0}]}
            problems, n, _ = _check_trace(str(d))
            assert n == 1 and len(problems) == 1 and name in str(problems[0])
        else:
            assert got['raw'] is None and got['result'] is None


# ------------------------------------------------------------------------------------------------ hand-made memory
def _store():
    n = memory.RoleNotes('solo')
    n = memory.apply_notes_op(n, 'append', 'PO 58 lead time', day=3, pass_no=1)
    n = memory.apply_notes_op(n, 'append', 'second\nline', day=4, pass_no=1)
    n = memory.set_handoff(n, 'handoff 1', 4)
    n = memory.set_handoff(n, 'handoff 2', 9)
    memo = memory.CompanyMemo()
    r = memory.append_memo_op(memo, 'add', 'freight via lcl', None, 'lanes', 'solo', 5, 1)
    memory.append_memo_op(memo, 'edit', 'freight via fcl', r.entry_id, None, 'solo', 8, 1)
    return dict(notes=n, memo=memo, mailroom=messages.MailRoom())


def test_memory_search_returns_the_role_memory_as_written():
    st = _store()
    assert memory.SCOPES == ('notes', 'archive', 'company')
    assert memory.memory_search('po', 'notes', None, 'solo') == []          # no store: nothing
    notes = memory.memory_search('po', 'notes', None, 'solo', st)
    assert [h.text for h in notes] == ['PO 58 lead time'] and notes[0].day == 4
    every = memory.memory_search('', 'notes', None, 'solo', st)
    assert [h.ref for h in every] == ['handoff', 1, 2] and every[0].text == 'handoff 2'
    arch = memory.memory_search('HANDOFF', 'archive', None, 'solo', st)      # casefolded substring
    assert [h.text for h in arch] == ['handoff 1']
    comp = memory.memory_search('freight', 'company', None, 'solo', st)
    assert [h.text for h in comp] == ['freight via fcl', 'freight via lcl']   # newest first, every version
    assert '当前版本' in comp[0].header and '旧版本' in comp[1].header and 'key=lanes' in comp[0].header
    assert memory.memory_search('freight', 'company', 6, 'solo', st)[0].day == 8
    assert len(memory.memory_search('lanes', 'company', None, 'solo', st)) == 2   # key is searched
    for sc in memory.SCOPES:
        hits = memory.memory_search('', sc, None, 'solo', st)
        assert latent_hits(hits, sc) == [] and all(str(h) == h.header + '\n' + h.text for h in hits)
    lines = memory.search_lines(memory.memory_search('', 'notes', None, 'solo', st))
    assert lines[1] == 'handoff 2' and 'line' in lines


def test_notes_writers_keep_every_other_byte():
    n = memory.RoleNotes('cs', text='a\n\n\n  b\n \nc\n')
    d = memory.apply_notes_op(n, 'delete', '  b', day=2)
    assert d.text == 'a\n\n\nc\n' and d.archive[-1]['text'] == '  b'
    assert memory.apply_notes_op(n, 'delete', 'c\n', day=2).text == 'a\n\n\n  b'
    assert memory.apply_notes_op(n, 'append', 'x').text == 'a\n\n\n  b\n \nc\n\nx'
    assert memory.apply_notes_op(memory.RoleNotes('cs', text='a\n\n'), 'append', 'x').text == 'a\n\nx'
    over = memory.apply_notes_op(n, 'append', 'y' * 10, cap=len(n.text) + 5)
    assert isinstance(over, memory.Reject) and over.kind == 'over_cap' and n.text == 'a\n\n\n  b\n \nc\n'
    assert echo_count('L_true', None, ['P_ref', 'x'], 'alpha') == echo_hits('L_true P_ref alpha')


def test_alarm_hits_enter_the_event_block_once():
    """agent05solo: every event is routed to the one role, so its alarm hits are the routed events themselves (by
    identity) or equal ones (by equality), and none adds a row; a hit that was not routed (unit only) adds one."""
    tape = observe.EventTape()
    e1, e2, e3 = {'kind': 'po_ready', 'po_id': 3}, {'kind': 'po_ready', 'po_id': 3}, {'kind': 'stockout', 'tid': 'x'}
    tape.record(5, {'solo': [e1, e2, e3]}, hits={0: [e1, e2, e3, e3]}, events=[e1, e2, e3])
    got = tape.pending_for('solo')
    assert [x['event'] for x in got] == [e1, e2, e3] and [x['w'] for x in got] == [0, 1, 2]
    tape.mark_rendered('solo')
    tape.record(6, {'solo': [e3]}, hits={'solo': [dict(e3)]})
    assert len(tape.pending['solo']) == 1                                  # equal to the routed one: listed once
    tape.record(7, {'solo': [e1]}, hits={0: [e1, e3]})
    assert len(tape.pending['solo']) == 3                                  # e3 was not routed on day 7: a row
    assert latent_hits([x['event'] for x in tape.pending_for('solo')]) == []

