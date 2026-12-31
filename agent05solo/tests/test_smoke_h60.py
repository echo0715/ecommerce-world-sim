"""Smoke (ch10.7, ch12.2 criterion 7, ch12.3): EchoClient on world 39, horizon 60, twice: per-day Action, the pass
lists, clock.log, minute ledgers and series_hash are identical.  A usd_cap=0 run stops calling the model after the
first model call of day 0, records usd_cap_day == 0, hands Action() every day and still runs the 60 days.
M2: the no-cost cache structure check (ch08 8.9, ch12 12.3 criterion 3) on the same default-script h60 trace (the
m2-cache episode): read + write + uncached == total input on every call, the static prefix is read whole from each
role's second session on, and the 1h writes == roles x prefix versions (agent05solo: 1 role x 1 version, nobody
writes the company memo; agent05: 7).  One role and no messages: no same-day re-wake, one pass on every wake day."""
from agent05solo import trace
from agent05solo.model import cache_check
from agent05solo.roles import N_ROLES, WORLD_RESEARCH_SLOTS
from agent05solo.tests.conftest import needs_world, run_echo

pytestmark = needs_world


def _days(d):
    return trace.read_days(d)


def test_two_runs_are_identical(echo_h60, tmp_path):
    a = echo_h60
    res2, agent2, rec2 = run_echo(trace_dir=tmp_path / 'again')
    res1, rec1 = a['res'], a['rec']
    assert res1.days_run == res2.days_run == 60
    assert res1.data['series_hash'] == res2.data['series_hash']
    assert res1.score == res2.score
    assert [(t, trace.action_str(x)) for t, x in rec1.actions] == [(t, trace.action_str(x)) for t, x in rec2.actions]
    d1, d2 = _days(a['trace_dir']), _days(tmp_path / 'again')
    assert len(d1) == len(d2) == len(rec1.actions)
    for x, y in zip(d1, d2):
        for k in ('t', 'passes', 'action', 'clock_log', 'clock_used', 'ledger', 'memory_sha'):
            assert x[k] == y[k], (x['t'], k)
    assert trace.read_wakes(a['trace_dir']) and len(trace.read_wakes(a['trace_dir'])) == a['agent'].stats.sessions
    s1, s2 = a['agent'].episode_stats(), agent2.episode_stats()
    for k in ('sessions', 'sessions_by_reason', 'passes_hist', 'gap_hist', 'same_day_rewakes', 'research_minutes',
              'shift_min_by_role', 'model_calls', 'draft_writes'):
        assert s1[k] == s2[k], k


def test_m1_counters(echo_h60):
    """ch12.2 criteria 1-3 on the default script."""
    st = echo_h60['agent'].episode_stats()
    assert st['wake_failed'] == 0 and st['deferred_total'] == 0 and st['usd_cap_day'] is None
    assert N_ROLES == 1 and st['sessions'] >= 9 and st['sessions_by_reason']['floor'] > 0     # 59 days, floor 7
    assert st['gap_hist'] and set(int(k) for k in st['gap_hist']) <= set(range(1, 8))
    assert st['same_day_rewakes'] == 0 and set(st['passes_hist']) <= {'0', '1'}
    assert sum(st['passes_hist'].values()) == len(echo_h60['rec'].actions)
    assert st['ended_by']['end_shift'] == st['sessions']


def test_usd_cap_zero(tmp_path):
    res, agent, rec = run_echo(params={'usd_cap': 0.0}, trace_dir=tmp_path / 'cap0')
    st = agent.episode_stats()
    assert res.days_run == 60
    assert st['usd_cap_day'] == 0 and st['model_calls'] == 1 and st['sessions'] == 1
    assert st['ended_by']['usd_cap'] == 1 and st['no_end_shift'] == 0
    empty = trace.action_str(type(rec.actions[0][1])())
    assert all(trace.action_str(a) == empty for _, a in rec.actions)
    days = trace.read_days(tmp_path / 'cap0')
    assert days[0]['passes'] == [[0]] and all(d['passes'] == [] for d in days[1:])
    wakes = trace.read_wakes(tmp_path / 'cap0')
    assert len(wakes) == 1 and wakes[0]['ended_by'] == 'usd_cap' and len(wakes[0]['calls']) == 1
    assert len(days[0]['clock_used']) == WORLD_RESEARCH_SLOTS == 7


def test_cache_structure(echo_h60):
    """the three ch08 8.9 checks from the trace's per-call offline usage alone (trace level 1)."""
    wakes = trace.read_wakes(echo_h60['trace_dir'])
    res = cache_check(wakes)
    assert res['ok'], res
    assert res['n_bad_sum'] == 0 and res['n_bad_prefix'] == 0
    assert res['versions'] == 1 and res['writes_1h'] == res['expected_1h'] == 1 and list(res['prefix_tokens']) == ['solo']
    assert res['calls'] == echo_h60['agent'].episode_stats()['model_calls']
    assert res['later_session_calls'] > 0
    assert len({w['inputs']['memo_version'] for w in wakes}) == 1
    for w in wakes:
        for c in w['calls']:
            u = c['usage']
            cc = u['cache_creation']
            assert u['input_tokens'] + u['cache_read_input_tokens'] + cc['ephemeral_5m_input_tokens'] + \
                cc['ephemeral_1h_input_tokens'] == u['offline']['total_input_tokens']


def test_eval_cache_check_command(echo_h60, tmp_path, capsys, monkeypatch):
    """`python3 -m agent05solo.eval cache-check <episode dir>` prints the three checks; exit 0 on this trace, 1 on a broken
    one (a call whose parts no longer add up to its total input)."""
    import gzip
    import json
    import shutil
    from agent05solo import eval as ev
    d = echo_h60['trace_dir']
    res = ev.cache_check(d)
    assert res['ok'] and res['checks'] == {'1_sum': True, '2_prefix': True, '3_writes_1h': True}
    monkeypatch.setenv('PYTHONHASHSEED', '0')               # main() runs in this process (no re-exec)
    assert ev.main(['cache-check', str(d)]) == 0
    out = capsys.readouterr().out
    assert out.count(' PASS: ') == 3 and 'writes_1h=1 versions=1 expected_1h=1' in out
    bad = tmp_path / 'cache-broken'
    shutil.copytree(d, bad)
    rows = trace.read_wakes(bad)
    rows[0]['calls'][0]['usage']['input_tokens'] += 1
    with gzip.open(bad / 'wakes.jsonl.gz', 'wb') as fh:
        for r in rows:
            fh.write((json.dumps(r) + '\n').encode('utf-8'))
    res = ev.cache_check(str(bad))
    assert not res['ok'] and res['checks']['1_sum'] is False and res['detail']['n_bad_sum'] == 1
    assert ev.main(['cache-check', str(bad)]) == 1
