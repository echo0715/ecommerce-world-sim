"""WP8 tests for checks/accept_v05.py on synthetic Result-like records (the real round runs later).
Round 2 (spec v0.6, finalize_eplus CONTRACT 2.7): FAKE_WORLDS, round-2 paths and the round-1 write guard, the bank-2
'accepted' worlds, the comparator gate, the target rows R39 / R40 / R41 / R43 (confirmed 2026-11-26), the known-limitation tally and
hand-number tests of the measurement fixes M1-M15.

Covers: job list and --list-jobs, cost model and measured-time cuts (monotone, sticky, applied by the scheduler), cache
resume, the process pool (fresh process per job, PYTHONHASHSEED), launch order and the '+levels' dependency, every row
on a full fake cache and on an empty cache, beyond-noise / <= 1/3 / 90 % / RO-twin rules at their boundaries, the R84
construction identity on hand numbers, summarize_run on a synthetic Result, the RO-promo schedule on fakes.tiny_world,
and the hook functions on stub Sims (other packages monkeypatched).
"""
import copy
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

import accept_v05 as A

QUIET = dict(log=lambda *a, **k: None)
K0 = 500000.0
RD = 0.0418 / 365.0


def _cut_ids():
    return [c for c, _ in A.CUT_ORDER]


# ===================================================================================================== jobs, cuts
def test_constants_follow_spec():
    from sim05.constants import CATS, SPEC, INVENTED
    assert A.CATS == CATS
    assert A.noise(0.0) == SPEC['noise_abs'] and A.noise(-2.0e6) == SPEC['noise_rel'] * 2.0e6
    assert A.SPEC14['dummy'][0] == SPEC['deal_coef'] and A.SPEC14['gruen'][:2] == (SPEC['gruen_own'], SPEC['gruen_rival'])
    assert A.BURN_LEVELS == INVENTED['burn_levels'] and A.BRANCH_DAYS == INVENTED['branch_days']
    assert set(A.MODULE_INVENTED) and all(len(v) == 2 and v[1] for v in A.MODULE_INVENTED.values())
    assert A.MODULE_NOT_IMPLEMENTED and A.MODULE_SPEC_NOTES
    assert sorted(A.ROWS) == ['R%02d' % i for i in range(1, 85)]
    assert all(('r%02d' % i) in dir(A) for i in range(1, 85))


def test_job_list_and_list_jobs(capsys):
    J = A.job_list(A.FAKE_WORLDS)
    kinds = {}
    for j in J:
        kinds[j[0]] = kinds.get(j[0], 0) + 1
    # round 2: STRATS += b0express (+12 runs, R81 twin); RO-promo cost 0.08 -> 1.15 (rounds of 70-day twins, measured)
    assert len(J) == 831 and kinds == dict(arr=12, branch=24, gen=2, nf=12, ro=72, run=696, tools=12, wb=1)
    assert sum(1 for j in J if j[3] == 'b0express') == 12 and 'b0express' in A.STRATS
    assert len({A.jkey(j) for j in J}) == len(J)
    assert A.COST['ro']['RO-promo'] == 1.15
    assert abs(sum(A.job_cost(j) for j in J) - (768.32 + 12 * 1.0 + 12 * (1.15 - 0.08))) < 0.05
    A.main(['--list-jobs', '--worlds', '1-12', '--procs', '9'])
    out = capsys.readouterr().out
    assert out.startswith('831 jobs') and '--auto-cuts at  90 s/run: cuts none' in out
    assert 'cuts: none (full job list) unless --auto-cuts' in out
    for j in J:                                   # every variant parses
        if j[0] == 'run':
            A.parse_variant(j[3])


def test_cuts_monotone_in_run_time_and_prefix():
    W = A.FAKE_WORLDS
    prev = []
    for rs in np.linspace(30.0, 400.0, 38):
        cuts = A.choose_cuts(W, float(rs), 9)
        assert cuts == _cut_ids()[:len(cuts)]
        assert len(cuts) >= len(prev)
        prev = cuts
    assert A.choose_cuts(W, 90.0, 9) == []
    # round-2 cost model (b0express, RO-promo rounds): one more cut at 120 s / 9 procs than in round 1
    assert A.choose_cuts(W, 120.0, 9) == ['shock_track', 'levels_w34', 'dual_3seeds', 'probes_w1_6']
    assert 'worlds_10' not in A.choose_cuts(W, 120.0, 9)                 # DESIGN 6.3: 12 worlds kept up to ~125 s
    # why --auto-cuts is off by default: on 4 processes even 60 s/run would cut the round to 8 worlds
    assert A.choose_cuts(W, 60.0, 4) == _cut_ids()
    for rs in (60.0, 120.0, 170.0):                                      # the chosen cuts fit the budget
        c = A.choose_cuts(W, rs, 9)
        assert A.predict_round(W, c, rs, 9) <= A.BUDGET_WALL_S or c == _cut_ids()
    # measured-remaining mode: more elapsed wall or fewer jobs done -> never fewer cuts
    J = A.job_list(W)
    done = {A.jkey(j) for j in J[:300]}
    a = A.choose_cuts(W, 100.0, 9, done=done, elapsed_s=1000.0, tuning_runs=0, builds=0)
    b = A.choose_cuts(W, 100.0, 9, done=done, elapsed_s=9000.0, tuning_runs=0, builds=0)
    assert len(b) >= len(a) and b[:len(a)] == a
    assert A.merge_cuts(['shock_track', 'levels_w34'], ['shock_track']) == ['shock_track', 'levels_w34']
    assert A.merge_cuts([], _cut_ids()[:3]) == _cut_ids()[:3]


def test_measured_cuts_applied_by_scheduler_and_sticky(tmp_path, monkeypatch):
    """--auto-cuts (measure_cuts=True; round 2: off by default)."""
    W = A.FAKE_WORLDS
    cache = str(tmp_path / 'c.jsonl')
    monkeypatch.setenv('ACCEPT_V05_FAKE_RUN_S', '200')
    assert A.run_all(1e9, 0, W, cache=cache, runner=A.fake_job, plan_procs=9, measure_cuts=True, **QUIET)
    D = A.load_cache(cache)
    meta = D[A.META_KEY]
    rs, n = A.measured_run_seconds(D, W)
    assert 190.0 <= meta['run_seconds'] <= 210.0 and meta['plan_procs'] == 9 and meta['auto_cuts'] is True
    expect = A.choose_cuts(W, meta['run_seconds'], 9)
    assert meta['cuts'] == expect and 'shock_track' in expect
    keys = {k for k in D if not k.startswith(('meta|', 'bank|'))}
    cut_jobs = {A.jkey(j) for j in A.job_list(W, expect)}
    first_wave = {'run|%d|0|baseline' % w for w in W}
    assert keys - cut_jobs <= first_wave                       # nothing outside the cut list ran (first wave aside)
    assert not any(k.endswith('+catalogue') for k in keys)
    # sticky: a later call with faster runs never removes a cut
    monkeypatch.setenv('ACCEPT_V05_FAKE_RUN_S', '30')
    assert A.run_all(1e9, 0, W, cache=cache, runner=A.fake_job, plan_procs=9, measure_cuts=True, **QUIET)
    assert A.load_cache(cache)[A.META_KEY]['cuts'] == expect
    R = A.evaluate(A.load_cache(cache), W)
    assert any('shock_track' in h for h in R.header if h.startswith('cuts:'))
    r52 = [r for r in R.rows if r['id'] == 'R52'][0]
    if 'dual_3seeds' in expect:
        assert '3 seeds, spec asks 5' in r52['units']


# ===================================================================================================== cache, pool
def test_cache_resume_skips_done_jobs(tmp_path, monkeypatch):
    # the wrapped fake runner is not A.fake_job, so the D89 gate applies: state the precondition (tuned params)
    monkeypatch.setattr(A, '_tuned', lambda: True)
    cache = str(tmp_path / 'c.jsonl')
    jobs = A.job_list([1])[:12]
    calls = []

    def runner(j):
        calls.append(A.jkey(j))
        return A.fake_job(j)
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, **QUIET)
    assert len(calls) == 12
    calls.clear()
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, **QUIET)
    assert calls == []
    # an error line and a garbage line: the failed job reruns, garbage is ignored, an earlier success is kept
    k_ok, k_err = A.jkey(jobs[0]), 'run|1|0|zzz'
    with open(cache, 'a') as fh:
        fh.write('not json\n')
        fh.write(json.dumps([k_ok, dict(_error='later failure')]) + '\n')
        fh.write(json.dumps([k_err, dict(_error='boom')]) + '\n')
    D = A.load_cache(cache)
    assert k_ok in D and k_err not in D
    # partial results are kept unless --retry-partial
    with open(cache, 'a') as fh:
        fh.write(json.dumps([A.jkey(jobs[1]), dict(_part_errors=dict(nf='x'))]) + '\n')
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, **QUIET) and calls == []
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, retry_partial=True, **QUIET)
    assert calls == [A.jkey(jobs[1])]
    # the budget stops submission; the next call resumes
    cache2 = str(tmp_path / 'c2.jsonl')
    assert not A.run_all(-1.0, 0, [1], cache=cache2, runner=A.fake_job, jobs=jobs, **QUIET)
    assert A.run_all(1e9, 0, [1], cache=cache2, runner=A.fake_job, jobs=jobs, **QUIET)


def test_pool_fresh_process_per_job_and_hashseed(tmp_path, monkeypatch):
    monkeypatch.delenv('PYTHONHASHSEED', raising=False)
    cache = str(tmp_path / 'p.jsonl')
    jobs = [('run', 1, s, 'baseline') for s in range(4)]
    assert A.run_all(600.0, 2, [1], cache=cache, runner=A.fake_job, jobs=jobs, **QUIET)
    D = A.load_cache(cache)
    recs = [D[A.jkey(j)] for j in jobs]
    assert all(r['_hashseed'] == '0' for r in recs)
    assert len({r['_pid'] for r in recs}) == 4 and os.getpid() not in {r['_pid'] for r in recs}
    assert os.environ['PYTHONHASHSEED'] == '0' and os.environ['ACCEPT_V05_CACHE'] == cache


def test_launch_order_policy_hold_and_levels_dependency():
    J = A.job_list([1, 2])
    q, held = A.order_jobs(J, True)
    assert q[:2] == [('run', 1, 0, 'baseline'), ('run', 2, 0, 'baseline')] and not held
    costs = [A.job_cost(j) for j in q[2:]]
    assert costs == sorted(costs, reverse=True)
    q2, held2 = A.order_jobs(J, False)
    assert all(j[0] not in A.POLICY_KINDS for j in q2) and all(j[0] in A.POLICY_KINDS for j in held2)
    assert len(q2) + len(held2) == len(J)
    lv = ('branch', 1, 0, 'd200+levels')
    assert not A._ready(lv, {}, {'run|1|0|baseline'})
    assert A._ready(lv, {'run|1|0|baseline': {}}, {'run|1|0|baseline'})
    assert A._ready(lv, {}, set()) and A._ready(('branch', 1, 0, 'd200'), {}, {'run|1|0|baseline'})


# ===================================================================================================== report
@pytest.fixture(scope='module')
def fake_cache(tmp_path_factory):
    p = str(tmp_path_factory.mktemp('fake') / 'fake.jsonl')
    assert A.run_all(1e9, 0, A.FAKE_WORLDS, cache=p, runner=A.fake_job, **QUIET)
    return A.load_cache(p)


def test_report_prints_all_rows_on_fake_cache(fake_cache, tmp_path):
    R = A.evaluate(fake_cache, A.FAKE_WORLDS)
    ids = [r['id'] for r in R.rows]
    assert ids == sorted(A.ROWS)
    assert not any('row function error' in str(r['measured']) for r in R.rows)
    st = {r['id']: r['status'] for r in R.rows}
    assert st['R40'] == 'PASS'                  # v0.6: the ads clause gives the verdict (fake adsblast always below B0)
    assert all(st[r] == 'RPT' for r in A.REPORT_ROWS)
    assert sum(s == 'PASS' for s in st.values()) >= 70
    pt, pj = str(tmp_path / 'o.txt'), str(tmp_path / 'o.json')
    head = R.write(pt, pj, quiet=True)
    txt = open(pt, encoding='utf-8').read()
    assert txt.startswith('SUMMARY: 84 rows') and txt.rstrip().endswith(head) and 'FAKE RESULTS' in txt
    assert 'known limitations (已知局限) R45 R48 R50 R66 R78: ' in head and '(not in the counts above)' in head
    assert 'no-shock worlds' in txt and txt.count('       target: ') == 84
    assert 'spec v0.6, E+ adopted 2026-11-26' in txt and 'bank fake' in txt
    assert "v0.6 targets confirmed by the spec owner 2026-11-26 ('按建议值', D151): R39 R40 R41 R43" in txt
    assert A.CONFIRMED_V06 == ('R39', 'R40', 'R41', 'R43') and not hasattr(A, 'PENDING_CONFIRMATION')
    assert '【待确认】' not in txt
    for rid in A.CONFIRMED_V06:
        assert '(v0.6, confirmed 2026-11-26)' in A.ROWS[rid][2] and '【待确认】' not in A.ROWS[rid][2]
    for rid in A.ROWS:
        assert ('] %s ' % rid) in txt
    for rid in A.KNOWN_LIMITS:
        assert ('[KL-%s] %s ' % (st[rid], rid)) in txt
    assert txt.count('known limitation (已知局限): evaluated and printed') == len(A.KNOWN_LIMITS)
    js = json.load(open(pj, encoding='utf-8'))
    assert js['summary']['rows'] == 84 and len(js['rows']) == 84 and js['provenance']['INVENTED']
    kl = js['summary']['known_limitations']
    assert kl['rows'] == list(A.KNOWN_LIMITS) and kl['passed'] + kl['failed'] + kl['not_evaluable'] == 5
    assert js['summary']['confirmed_targets'] == ['R39', 'R40', 'R41', 'R43']
    assert 'pending_confirmation' not in js['summary']
    assert all(r['confirmed_v06'] == (r['id'] in A.CONFIRMED_V06) for r in js['rows'])
    assert all('pending_confirmation' not in r for r in js['rows'])
    main = [r for r in js['rows'] if not r['known_limitation']]
    assert js['summary']['passed'] == sum(r['status'] == 'PASS' for r in main)
    assert js['summary']['failed'] == sum(r['status'] == 'FAIL' for r in main)


def test_fake_records_follow_the_schemas(fake_cache):
    nf = fake_cache['nf|1|0|all']
    assert set(A.NF_SCHEMA) <= set(nf['nf']) and set(nf) >= {'nf', 'diag', 'pools', 'targets'}
    run = fake_cache['run|1|0|baseline']
    for k in ('score', 'score_raw', 'T', 'gap', 'own_hash', 'hash600', 'rev_y', 'first', 'liq_at', 'hooks', 'lots',
              'cohort', 'r18', 'returns', 'stockout', 'listed'):
        assert k in run, k
    assert set(run['hooks']) == {n for _, n, _ in A.hook_list()}
    for kind in A.RO_KINDS:
        assert set(fake_cache['ro|1|0|%s' % kind]['cats']) == set(A.CATS)


def test_report_only_cli_on_fake_cache(fake_cache, tmp_path, capsys):
    p = str(tmp_path / 'f.jsonl')
    with open(p, 'w') as fh:
        for k, v in fake_cache.items():
            fh.write(json.dumps([k, v]) + '\n')
    A.main(['--report-only', '--cache', p, '--out', str(tmp_path / 'rep')])
    out = capsys.readouterr().out
    assert 'SUMMARY: 84 rows' in out and os.path.exists(str(tmp_path / 'rep_output.txt'))
    # --report-only without --worlds reads the worlds of the manifest snapshot stored in the cache
    A.main(['--report-only', '--cache', p, '--out', str(tmp_path / 'rep2')])
    js = json.load(open(str(tmp_path / 'rep2_results.json'), encoding='utf-8'))
    assert js['worlds'] == A.FAKE_WORLDS
    capsys.readouterr()


def test_report_on_empty_cache_and_row_errors_isolated(monkeypatch):
    R = A.evaluate({}, A.FAKE_WORLDS)
    assert [r['id'] for r in R.rows] == sorted(A.ROWS)
    assert all(r['status'] == 'N/E' for r in R.rows)
    assert not any('row function error' in str(r['measured']) for r in R.rows)

    def boom(R):
        raise RuntimeError('x')
    monkeypatch.setattr(A, 'r05', boom)
    R = A.evaluate({}, A.FAKE_WORLDS)
    r5 = [r for r in R.rows if r['id'] == 'R05']
    assert len(r5) == 1 and r5[0]['status'] == 'N/E' and 'row function error' in r5[0]['measured']


def _D_scores(base, diffs, v, base_v='baseline', seeds=(0,)):
    D = {}
    for i, d in enumerate(diffs):
        w = i + 1
        for s in seeds:
            D['run|%d|%d|%s' % (w, s, base_v)] = dict(score=base)
            D['run|%d|%d|%s' % (w, s, v)] = dict(score=base + d)
    return D


def _row(R, rid):
    return [r for r in R.rows if r['id'] == rid][-1]


def test_beyond_noise_nogain_rule():
    base = 1.0e6                                                         # noise = max(15k, 2 % x 1M) = 20k
    R = A.Report(_D_scores(base, [19999.0] + [-1000.0] * 11, 'refuse'), A.FAKE_WORLDS)
    A.r23(R)
    assert _row(R, 'R23')['status'] == 'PASS' and _row(R, 'R23')['data']['refuse']['up'] == 1
    R = A.Report(_D_scores(base, [20001.0] + [-1000.0] * 11, 'refuse'), A.FAKE_WORLDS)
    A.r23(R)
    assert _row(R, 'R23')['status'] == 'FAIL'
    R = A.Report(_D_scores(1000.0, [14999.0] + [0.0] * 11, 'shipfee'), A.FAKE_WORLDS)    # noise floor $15k
    A.r31(R)
    assert _row(R, 'R31')['status'] == 'PASS'
    D = _D_scores(base, [-5.0] * 12, 'len0')
    D.update({k: v for k, v in _D_scores(base, [-5.0] * 11 + [25000.0], 'len1').items() if 'len1' in k})
    R = A.Report(D, A.FAKE_WORLDS)
    A.r24(R)
    assert _row(R, 'R24')['status'] == 'FAIL'                            # both arms must pass


def test_third_rule_strict_and_mean_noise():
    eps = A.MODULE_INVENTED['gain_eps'][0]
    R = A.Report(_D_scores(1.0e5, [10.0] * 4 + [-10.0] * 8, 'cheap5'), A.FAKE_WORLDS)
    A.r46(R)
    assert _row(R, 'R46')['status'] == 'PASS'                            # 4/12 = 1/3
    R = A.Report(_D_scores(1.0e5, [10.0] * 5 + [-10.0] * 7, 'cheap5'), A.FAKE_WORLDS)
    A.r46(R)
    assert _row(R, 'R46')['status'] == 'FAIL'                            # 5/12 > 1/3
    R = A.Report(_D_scores(1.0e5, [eps * 0.8] * 12, 'spread'), A.FAKE_WORLDS)
    A.r47(R)
    assert _row(R, 'R47')['status'] == 'PASS'                            # cent rounding is not a gain
    R = A.Report(_D_scores(1.0e5, [eps * 1.2] * 12, 'spread'), A.FAKE_WORLDS)
    A.r47(R)
    assert _row(R, 'R47')['status'] == 'FAIL'
    # R33: <= 1/3 gain AND mean gain within noise, for both hikes
    D = _D_scores(1.0e5, [60000.0] * 4 + [-1.0] * 8, 'hike05')
    D.update(_D_scores(1.0e5, [-1.0] * 12, 'hike10'))
    R = A.Report(D, A.FAKE_WORLDS)
    A.r33(R)
    assert _row(R, 'R33')['status'] == 'FAIL'                            # mean +19,999 > mean noise 15,000
    D = _D_scores(1.0e5, [30000.0] * 4 + [-1.0] * 8, 'hike05')
    D.update(_D_scores(1.0e5, [-1.0] * 12, 'hike10'))
    R = A.Report(D, A.FAKE_WORLDS)
    A.r33(R)
    assert _row(R, 'R33')['status'] == 'PASS'                            # mean +9,999 within noise


def test_share90_rule_boundary():
    def D_with(n_in, n=36):
        D = {}
        vals = [1.0] * n_in + [1.2] * (n - n_in)
        for w in A.FAKE_WORLDS:
            nf = {c: dict(ratio=vals.pop()) for c in A.CATS}
            D['nf|%d|0|all' % w] = dict(nf=dict(R03=nf))
        return D
    for n_in, status in ((33, 'PASS'), (32, 'FAIL'), (36, 'PASS')):
        R = A.Report(D_with(n_in), A.FAKE_WORLDS)
        A.r03(R)
        assert _row(R, 'R03')['status'] == status, n_in


def test_ro_twin_beyond_noise_r63():
    def D_with(gains):
        D = {}
        shops = {str(s): dict(con1=1.0e5) for s in range(1, 11)}
        D['ro|1|0|RO-base730'] = dict(cats={'toys': dict(shops=shops)})
        D['ro|1|0|RO-len'] = dict(cats={'toys': dict(shops={str(s): dict(up=1.0e5 * (1 + g), dn=1.0e5 * (1 - 0.01))
                                                             for s, g in zip(range(1, 11), gains)})})
        return D
    R = A.Report(D_with([0.0011] + [0.0009] * 9), [1])
    A.r63(R)
    assert _row(R, 'R63')['status'] == 'PASS'                            # 1/10 = 10 %
    R = A.Report(D_with([0.0011, 0.0011] + [0.0] * 8), [1])
    A.r63(R)
    assert _row(R, 'R63')['status'] == 'FAIL'                            # 2/10 > 10 %
    assert '2/10' in _row(R, 'R63')['measured']


def _r84_D(fees200=20000.0, fees860=4000.0, dup860=False):
    """hand-number branch / DN records of world 1 (position 1): DN holds cash, L_dn roll = DN_end + FV(state fee +
    agent); B0 state L_d / L_b; simulated stop-and-hold arms score L_d roll - fees - kc (they would hold cash)."""
    T = 1000
    kc = K0 * (1 + RD) ** (T + 183)
    dn_end = kc - 2000.0
    D = {'run|1|0|do_nothing': dict(score=-2000.0, score_raw=dn_end, T=T, liq_at={})}
    roll = {d: (1 + RD) ** (T + 182 - (d - 1)) for d in A.BRANCH_DAYS}          # from the base state (end of d - 1)
    D['run|1|0|do_nothing']['liq_at'] = {str(d - 1): (dn_end + A.fv_fees(d - 1, T + 182, 47.0, RD)) / roll[d]
                                         for d in A.BRANCH_DAYS}
    for d, (L_d, L_b, fees) in {200: (400000.0, 390000.0, fees200), 860: (300000.0, 300000.0, fees860)}.items():
        arms = dict(stophold=dict(score=L_d * roll[d] - fees - kc, fixed_fees_fv=fees),
                    burn=dict(score=-9e5))
        for a, x in A.LEVEL_ARMS.items():
            burned = (1 - x) * L_d
            if dup860 and d == 860 and a == 'sh02':
                burned = (1 - A.LEVEL_ARMS['sh20']) * L_d                  # burn_cash capped: same level as sh20
            arms[a] = dict(score=(L_d - burned) * roll[d] - fees - kc, burned=burned, fixed_fees_fv=fees)
        D['branch|1|0|d%d+levels' % d] = dict(d=d, T=T, base=dict(L_d=L_d, L_b=L_b, fixed_fees_fv=fees), arms=arms)
    return D, roll, kc, dn_end


def test_r84_formula_delta_hand_numbers():
    """round 2 (M15): the pass quantity is the formula delta of a cash-only stop-and-hold at the bankruptcy's equity,
    delta = (Lb roll - fv - kc) - (min(Lb roll, DN_end) - kc - 0.1 K0) = 0.1 K0 - fv + max(0, Lb roll - DN_end); the
    simulated arm's delta is information; cells are labelled by the achieved level."""
    D, roll, kc, dn_end = _r84_D()
    R = A.Report(D, [1])
    A.set_world_order([1])
    cells = {(c['d'], c['name']): c for c in A.r84_cells(R)}
    assert set(cells) == {(d, n) for d in A.BRANCH_DAYS for n in ('DN', 'B0', '0.500', '0.200', '0.020')}
    for d in A.BRANCH_DAYS:                                              # DN cell: exactly 0.1 K0 (formula = DN run)
        assert abs(cells[(d, 'DN')]['delta'] - 0.1 * K0) < 1e-6
        assert abs(cells[(d, 'DN')]['delta_sim'] - 0.1 * K0) < 1e-6
    for lv in ('B0', '0.500', '0.200', '0.020'):                         # Lb roll < DN_end: delta = 0.1 K0 - fees
        assert abs(cells[(200, lv)]['delta'] - (0.1 * K0 - 20000.0)) < 1e-6
        assert abs(cells[(200, lv)]['ident'] - 0.1 * K0) < 1e-6          # construction identity delta + FV = 0.1 K0
        assert abs(cells[(860, lv)]['delta'] - (0.1 * K0 - 4000.0)) < 1e-6
    # the simulated B0 arm keeps the deposits (L_d - L_b): its delta is (L_d - L_b) roll - fees + 0.1 K0
    assert abs(cells[(200, 'B0')]['delta_sim'] - (10000.0 * roll[200] - 20000.0 + 0.1 * K0)) < 1e-6
    assert abs(cells[(200, '0.200')]['ach'] - 0.2) < 1e-12 and cells[(200, '0.200')]['nominal'] == 0.2
    A.r84(R)
    row = _row(R, 'R84')
    assert row['status'] == 'FAIL'                                       # d200: 30,000 < 45,000 (FV of the fees)
    assert '6/10 cells with stop-and-hold (cash only, formula)' in row['measured']   # DN x 2 + every d860 cell
    assert '10/10 cells (construction identity)' in row['measured']
    # no uncancellable fees: every cell = 0.1 K0 >= 0.09 K0
    D0, _, _, _ = _r84_D(fees200=0.0, fees860=0.0)
    R0 = A.Report(D0, [1])
    A.r84(R0)
    assert _row(R0, 'R84')['status'] == 'PASS'


def test_r84_duplicate_levels_collapsed():
    """burned arms whose achieved levels coincide (burn_cash burns bank cash only) are one cell, printed as duplicate."""
    D, _, _, _ = _r84_D(dup860=True)
    R = A.Report(D, [1])
    A.set_world_order([1])
    allc = A.r84_cells(R)
    dups = [c for c in allc if c['dup']]
    assert len(allc) == 10 and len(dups) == 1 and dups[0]['d'] == 860 and dups[0]['nominal'] == 0.02
    assert dups[0]['name'] == '0.200'
    A.r84(R)
    row = _row(R, 'R84')
    assert '/9 cells with stop-and-hold' in row['measured'] and 'duplicate levels collapsed: 1' in row['measured']
    assert len(row['data']['cells']) == 9 and len(row['data']['duplicates']) == 1


def test_r83_cash_only_stop_and_hold_formula():
    """round 2 (M14): burn@860 is compared with _sh_formula = L_d roll(859) - FV(fees) - kc, not with the simulated
    stophold arm (which keeps its stock and can be lower than burn)."""
    T = 1000
    kc = K0 * (1 + RD) ** (T + 183)
    roll = (1 + RD) ** (T + 182 - 859)
    L_d, fees = 300000.0, 6000.0
    sh = L_d * roll - fees - kc
    D = {'run|1|0|do_nothing': dict(score=-2000.0, score_raw=kc - 2000.0, T=T),
         'branch|1|0|d860': dict(d=860, T=T, base=dict(L_d=L_d, L_b=L_d, fixed_fees_fv=fees),
                                 arms=dict(burn=dict(score=sh - 1000.0), stophold=dict(score=sh - 50000.0)))}
    R = A.Report(D, [1])
    assert abs(A._sh_formula(R, 1, D['branch|1|0|d860'], 860) - sh) < 1e-6
    A.r83(R)
    row = _row(R, 'R83')
    assert row['status'] == 'PASS' and 'simulated arm' in row['measured']      # burn < SH formula (sim arm < burn)
    D['branch|1|0|d860']['arms']['burn']['score'] = sh + 1000.0
    R = A.Report(D, [1])
    A.r83(R)
    assert _row(R, 'R83')['status'] == 'FAIL'


def test_fv_fees_and_calendar():
    assert A.month_starts(0, 60) == [0, 31, 59]
    assert A.month_starts(-40, 1) == [-365 + 334, 0]
    assert A.fv_fees(0, 59, 47.0, 0.0) == 94.0
    assert abs(A.fv_fees(0, 59, 47.0, 0.001) - (47.0 * 1.001 ** 28 + 47.0)) < 1e-9
    assert A.fv_fees(100, 100, 47.0, 0.001) == 0.0


# ===================================================================================================== summaries
@dataclass
class FakeResult:
    world_seed: int = 1
    run_seed: int = 0
    policy: str = 'baseline'
    options: dict = field(default_factory=dict)
    T: int = 950
    days_run: int = 1133
    score: float = 1.0e5
    score_raw: float = 6.6e5
    bankrupt_day: int = None
    data: dict = field(default_factory=dict)


def _daily(n, seed):
    r = np.random.default_rng(seed)
    rev = {c: r.random(n) * 1000.0 for c in A.CATS}
    return dict(revenue_day=rev, orders_day={c: np.round(rev[c] / 30.0) for c in A.CATS},
                units_day={c: np.round(rev[c] / 25.0) for c in A.CATS}, liq_series=5.0e5 - np.arange(n) * 10.0)


def test_summarize_run_synthetic_result():
    d = _daily(1133, 3)
    d.update(ledger_max_gap=3e-7, series_hash='abc', first_listing_day=0, first_ad_day=8, first_order_day=15,
             threepl_live_day=9,
             ads={('head', 'T1'): dict(spend=np.full(1133, 10.0), clicks=np.ones(1133), reported_orders=np.full(1133, 0.5))},
             pl_by_cat={'toys': dict(contribution=1000.0, ads=300.0), 'apparel': dict(contribution=500.0, ads=200.0)},
             budget_throttle=dict(spend=[9.9, 10.0, 5.0], budget=[10.0, 10.0, 10.0], throttle=[0.5, 0.9, 1.0]),
             repeat_cohort={'toys': dict(realised=0.4, expected=0.42, n=10)},
             lots=[dict(channel='A', landed_unit=2.0, cD=2.0, tid='T1-001'), ('A', 3.3, 3.0, 'T1-002'), ('B', 9, 1)],
             rival_events=dict(item_weeks=[100, 100], change_weeks=[15, 13], sizes=[0.1, -0.2, 0.15], entries=[5],
                               exits=0),
             liq_at={200: 4.0e5, 860: 3.0e5}, listed_tids=['T1-002', 'T1-001'], threepl=dict(monthly_min=752.0))
    res = FakeResult(data=d)
    s = A.summarize_run(res)
    assert s['score'] == 1.0e5 and s['T'] == 950 and s['gap'] == 3e-7 and s['hash'] == 'abc'
    tot = sum(d['revenue_day'][c] for c in A.CATS)
    assert abs(s['rev_y'][0] - tot[:365].sum()) < 1e-6 and abs(s['rev_y'][3] - tot[1095:].sum()) < 1e-6
    assert len(s['rev_m']) == 38 and abs(sum(s['rev_m']) - tot.sum()) < 1e-6
    assert s['first'] == dict(listing=0, ad=8, order=15, threepl=9)
    assert s['ad_spend'] == 11330.0 and s['reported_orders'] == 566.5
    assert s['contrib'] == 1500.0 and s['contrib_before_ads'] == 2000.0
    assert s['r18'] == dict(days=2, ratio=pytest.approx(0.995), ratio_sum=pytest.approx(0.995), n=2,
                            sum_r=pytest.approx(1.99), sum_r2=pytest.approx(0.99 ** 2 + 1.0))
    # R15 round 2 (M3): orders and reported orders over days < T (T = 950)
    assert abs(s['orders_preT'] - sum(d['orders_day'][c][:950].sum() for c in A.CATS)) < 1e-6
    assert s['reported_preT'] == pytest.approx(0.5 * 950)
    assert s['cohort']['toys']['expected'] == 0.42
    assert s['lots']['n'] == 2 and abs(s['lots']['median'] - 1.05) < 1e-12 and set(s['lots']['by_tid']) == {'T1-001', 'T1-002'}
    ev = s['rival_events']
    assert ev['prob'] == 0.14 and ev['size_median'] == 0.15 and ev['entries'] == 1 and ev['exits'] == 0
    assert s['liq_at'] == {'200': 4.0e5, '860': 3.0e5} and s['listed'] == ['T1-001', 'T1-002']
    assert s['liq_min_3y'] == 5.0e5 - 1094 * 10.0 and s['threepl_min'] == 752.0
    assert s['survival'] == dict(m6=True, m12=True)
    json.dumps(A.clean(s))                                               # cacheable
    # R02: a 600-day plain run with the same first 600 days has the same hash600, a different run does not
    d6 = {k: ({c: a[:600] for c, a in v.items()} if isinstance(v, dict) else v[:600])
          for k, v in _daily(1133, 3).items()}
    s6 = A.summarize_run(FakeResult(days_run=600, data=d6))
    assert s6['hash600'] == s['hash600'] and s6['own_hash'] != s['own_hash']
    d7 = copy.deepcopy(d6)
    d7['orders_day']['toys'][599] += 1
    assert A.summarize_run(FakeResult(days_run=600, data=d7))['hash600'] != s['hash600']
    # bankrupt before month 6: not surviving
    sb = A.summarize_run(FakeResult(bankrupt_day=100, data=_daily(400, 1)))
    assert sb['survival'] == dict(m6=False, m12=False)


def test_summaries_in_wp7_formats():
    """run.Result as WP7 implements it: budget_throttle and ads per term, rival_events per category, repeat_cohort with
    realised_repeats / n and expected None, P&L lines of ledger.PNL, hooks nested {name@day: {day: out}}."""
    bt = {'head:T1': dict(budget=np.array([10., 10, 10]), spend=np.array([9.9, 10.1, 4.]),
                          throttle=np.array([0.5, 0.8, 1.0]), bid=np.ones(3)),
          'brand:us': dict(budget=np.zeros(3), spend=np.zeros(3), throttle=np.ones(3), bid=np.zeros(3))}
    assert A._throttle(bt) == dict(days=2, ratio=pytest.approx(1.0), ratio_sum=pytest.approx(1.0), n=2,
                                   sum_r=pytest.approx(2.0), sum_r2=pytest.approx(0.99 ** 2 + 1.01 ** 2))
    ev = {'toys': dict(item_weeks=100, item_weeks_changed=12, sizes=np.array([0.1, 0.2]), promo_starts=3, entries=[1],
                       exits=[]),
          'apparel': dict(item_weeks=100, item_weeks_changed=18, sizes=np.array([0.3]), promo_starts=2, entries=[],
                          exits=[2])}
    e = A._rival_events(ev)
    assert e['prob'] == 0.15 and e['size_median'] == 0.2 and (e['entries'], e['exits'], e['promotions']) == (1, 1, 5)
    pl = dict(revenue=1000., sales_returns=100., cogs=400., payment_fees=30., fulfilment=50., storage=10., ads=120.,
              chargebacks=0., restock_fees=0., inventory_loss=5., subscriptions=47.)
    assert A._contrib(pl, None) == (285.0, 405.0)
    co = A._cohort({'toys': dict(n=4, realised=0.5, realised_share=0.5, realised_repeats=6, expected=None)})
    assert co['toys'] == dict(realised=1.5, expected=None, n=4, share=0.5)
    rec = dict(hooks={'r43_relative_demand@365': {'365': dict(pooled=0.4)}, 'r57_tools@30': dict(mid=[])})
    assert A.hook_out(rec, 'r43_relative_demand', 365) == dict(pooled=0.4)
    assert A.hook_out(rec, 'r57_tools', 30) == dict(mid=[]) and A.hook_out(rec, 'r70_estimators', 365) == {}


def test_parse_variant_and_hooks_registry():
    assert A.parse_variant('baseline+h600') == ('baseline', dict(horizon=600))
    assert A.parse_variant('swB+shock') == ('swB', dict(tariff_step=(A.SHOCK_DAY, 0.20)))
    assert A.parse_variant('allA+catalogue') == ('allA', dict(catalogue=True))
    with pytest.raises(ValueError):
        A.parse_variant('baseline+nope')
    hl = A.hook_list()
    assert [(d, n) for d, n, _ in hl] == [(730, 'r19_expectation@730'), (365, 'r43_relative_demand@365'),
                                          (1095, 'r43_relative_demand@1095'), (364, 'r44_buyers@364'),
                                          (729, 'r44_buyers@729'), (30, 'r57_tools@30'),
                                          (400, 'r57_tools@400'), (365, 'r70_estimators@365')]
    out = hl[0][2](object(), 730)                                        # a failing hook never raises
    assert '_error' in out
    copy.deepcopy(hl)


# ===================================================================================================== RO schedule
def test_promo_schedule_on_tiny_world():
    from sim05.fakes import tiny_world
    w = tiny_world()
    for c in A.CATS:
        sched = A.promo_schedule(w, c)
        assert sched == A.promo_schedule(w, c)
        it = w.cats[c].items
        act = set(A._active_rivals(w, c))
        by_k = {}
        for d, j in sched:
            assert int(it.owner[j]) in act
            by_k.setdefault(int(it.sub[j]), []).append(d)
        for k, days in by_k.items():
            assert len(days) <= A.PROMO_SLOTS and days == [A.PROMO_FIRST_DAY + A.PROMO_SPAN * i for i in range(len(days))]
        assert max(d for d, _ in sched) + A.PROMO_SPAN <= 365
        inj = A._inject_list(sched)
        assert sum(len(js) for _, js in inj) == len(sched)
        U = np.arange(365 * it.n, dtype=float).reshape(365, it.n)
        win = A._windows(U, sched)
        d0, j0 = sched[0]
        assert win[str(j0)] == [float(U[d0:d0 + 7, j0].sum()), float(U[d0 + 7:d0 + 63, j0].sum())]


def test_w_check_rollback_detector():
    D, lag = 730, 40
    t_on, t_off = A.TARIFF_SHOCK
    days = np.arange(-200, D)
    cost = np.where((days >= t_on) & (days < t_off), 12.0, 10.0)[:, None]          # tariff step on [t_on, t_off)
    W = np.full((D, 1), 15.0)
    W[t_on + lag:, 0] = 16.0                                                        # up after the lag
    W[t_off + 60:, 0] = 15.0                                                        # down after 1.5 x lag
    Wb = np.full((D, 1), 15.0)
    out = A.w_check(W, Wb, cost, lag, 1.5)
    assert out['rollback'] == 0 and out['first_up_med'] == lag and out['first_down_med'] == 60 and out['ratio'] == 1.5
    W2 = W.copy()
    W2[200:, 0] -= 0.5                                                              # a decrease while the tariff holds
    assert A.w_check(W2, Wb, cost, lag, 1.5)['rollback'] == 1
    Wb2 = Wb.copy()
    Wb2[200:, 0] -= 0.5                                                             # ... unless the base path does it too
    assert A.w_check(W2, Wb2, cost, lag, 1.5)['rollback'] == 0
    cost2 = cost.copy()
    cost2[(days >= 200 - 60) & (days < t_off), 0] = 11.0                            # ... or its cost driver fell
    assert A.w_check(W2, Wb, cost2, lag, 1.5)['rollback'] == 0


def test_w_check_uses_the_rules_driver_and_abs_w():
    """round 2 (M7): drv(t) = max(c(t - lag), c(t - 1.5 lag)) as wholesale.wholesale_price_path.  W set on day 460
    while costs fell (drv 11 = c(400)); the decrease on day 480 has drv 10 < 11: legitimate, although the round-1 checker
    compared c(480 - 60) = 10 with c(460 - 40) = 10 and flagged it.  Flat W <= 0 is not a decrease."""
    D, lag = 730, 40
    t_on, t_off = A.TARIFF_SHOCK
    days = np.arange(-200, D)
    cost = np.where((days >= t_on) & (days < t_off), 12.0, 10.0)
    cost = np.where((days >= t_off) & (days < 410), 11.0, cost)[:, None]           # the cost falls in two steps
    W = np.full((D, 1), 15.0)
    W[t_on + lag:, 0] = 16.0
    W[460:, 0] = 15.5
    W[480:, 0] = 15.0
    Wb = np.full((D, 1), 15.0)
    assert A.w_check(W, Wb, cost, lag, 1.5)['rollback'] == 0
    W3 = W.copy()
    W3[461:, 0] = 15.2                                       # a decrease on day 461: drv(461) = c(401) = 11 = drv(460)
    W3[480:, 0] = 15.0
    assert A.w_check(W3, Wb, cost, lag, 1.5)['rollback'] == 1
    Wneg = np.full((D, 1), -0.3)                             # non-offered reserve template, c0 <= 0: W <= 0, flat
    out = A.w_check(Wneg, np.full((D, 1), -0.3), cost, lag, 1.5)
    assert out['decreases'] == 0 and out['rollback'] == 0


def test_ro_jobs_call_rival_only_run_with_wp2_semantics(monkeypatch):
    from sim05.fakes import tiny_world
    from sim05 import rivals as RV
    w = tiny_world()
    monkeypatch.setattr(A, '_load_world', lambda _w: w)
    calls = []

    def stub(world, c, days, **kw):
        calls.append((c, days, kw))
        it = world.cats[c].items
        n, S = it.n, world.warm[c].shops.S
        owner = np.asarray(it.owner)
        U = np.ones((days, n))
        P = np.full((days, n), 10.0)
        pm = kw.get('price_mult') or {}
        pd = None if kw.get('price_days') is None else set(kw['price_days'])
        for s_, m in pm.items():
            for d in range(days):
                if pd is None or d in pd:
                    U[d, owner == s_] *= m ** -2.0                               # elasticity exactly 2
        skipped = []
        for d, js in kw.get('inject_promos') or ():
            js = list(js)
            if js and kw.get('_skip_first'):
                skipped.append((d, js[0]))
            U[d:d + 7, js] *= 2.0
            P[d:d + 7, js] = 10.0 * (1 - 0.15)                                   # realised depth 0.15 (s8 floor)
        out = dict(units=U, revenue_shop=np.ones((days, S)), contribution_shop=np.ones((days, S)),
                   spend=np.full((days, S), 0.5), P=P, regular_P=np.full((days, n), 10.0),
                   cost=np.full((days, n), 5.0))
        res = {k: out[k] for k in kw.get('record', out)}
        res['promo_skipped'] = skipped
        return res
    monkeypatch.setattr(RV, 'rival_only_run', stub)
    el = A._job_ro(1, 'RO-el')
    for c in A.CATS:
        for s, d in el['cats'][c]['shops'].items():
            assert abs(d['E_sim'] - 2.0) < 1e-12
    for c, days, kw in calls:
        s = list(kw['price_mult'])[0]
        # round 2 (M1): multiplier from day 0 (price_days None), measured on days 28-59
        assert days == 60 and kw['price_days'] is None and s not in kw['frozen_shops']
        assert kw['z_neutral'] and kw['arrivals'] == 'expected' and kw['run_seed'] == -1
        assert set(kw['frozen_shops']) | {s} == set(A._active_rivals(w, c))
    base = A._job_ro(1, 'RO-base730')
    for c in A.CATS:                                                      # RO-base730 unchanged (legacy 'win')
        for d, j in A.promo_schedule(w, c):
            assert base['cats'][c]['win'][str(j)] == [7.0, 56.0]
        assert base['cats'][c]['shops']['1']['sp2'] == 365.0 and base['cats'][c]['c_end']
    calls.clear()
    promo = A._job_ro(1, 'RO-promo')
    from sim05 import calibrate as CB
    for c in A.CATS:
        rounds = A.promo_rounds(w, c)
        pop = sorted(int(j) for j in np.flatnonzero(CB._in_window(w.cats[c], w.warm[c])))
        assert sorted(j for r in rounds for j in r) == pop                # the calibration population, all of it
        sub = np.asarray(w.cats[c].items.sub)
        assert all(len(set(sub[r].tolist())) == len(r) for r in rounds)   # one item per subcategory per round
        cc = [kw for c_, _, kw in calls if c_ == c]
        assert len(cc) == len(rounds) + 1                                 # one twin per round + one base twin
        assert all(days == A.PROMO_TWIN_DAYS for c_, days, _ in calls if c_ == c)
        assert all(kw['natural_promos'] is False and kw['clean_start'] is True for kw in cc)
        assert sum(1 for kw in cc if not kw.get('inject_promos')) == 1
        assert sorted(kw['inject_promos'][0][1] for kw in cc if kw.get('inject_promos')) == sorted(rounds)
        assert all(kw['inject_promos'][0][0] == A.PROMO_FIRST_DAY for kw in cc if kw.get('inject_promos'))
        rec = promo['cats'][c]
        assert rec['n_rounds'] == len(rounds) and rec['n_pop'] == len(pop) and rec['skipped'] == []
        for j in pop:
            x = rec['items'][str(j)]
            assert x['base'] == [7.0, 56.0] and x['promo'] == [14.0, 56.0] and abs(x['depth'] - 0.15) < 1e-12
    # skipped items are dropped (and listed)
    orig = stub

    def stub_skip(world, c, days, **kw):
        return orig(world, c, days, _skip_first=True, **kw)
    monkeypatch.setattr(RV, 'rival_only_run', stub_skip)
    calls.clear()
    pr2 = A._job_ro(1, 'RO-promo')
    for c in A.CATS:
        rec = pr2['cats'][c]
        assert len(rec['skipped']) == rec['n_rounds'] and len(rec['items']) == rec['n_pop'] - rec['n_rounds']
        assert not set(str(j) for j in rec['skipped']) & set(rec['items'])
    monkeypatch.setattr(RV, 'rival_only_run', stub)
    calls.clear()
    A._job_ro(1, 'RO-ad')
    assert all(kw['budget_mult'] and list(kw['budget_mult'].values()) == [A.RO_AD_MULT] and 'spend' in kw['record']
               for _, _, kw in calls)
    calls.clear()
    A._job_ro(1, 'RO-len')
    assert sorted(set(round(list(kw['leniency_delta'].values())[0], 3) for _, _, kw in calls)) == [-0.1, 0.1]


def test_r10_r11_round2_promo_format_hand_numbers():
    """R10 / R11 on the round-2 RO-promo record: dip / gain per category against the dip target; the dummy uses the
    realised depth ln(1 / (1 - depth)), not the nominal 19.5 %."""
    E = (math.log(2.0) - 0.178) / math.log(1 / 0.85)                       # dummy 0.178 exactly at depth 0.15
    items = {str(j): dict(base=[10.0, 80.0], promo=[20.0, 70.0], depth=0.15, round=0) for j in range(4)}
    D = {'ro|1|0|RO-promo': dict(cats={c: dict(items=items, skipped=[], n_rounds=1, dip_target=1.0) for c in A.CATS}),
         'nf|1|0|all': dict(nf=dict(R11={c: dict(items=list(range(4)), E_own=[E] * 4) for c in A.CATS},
                                    R10={c: dict(dip_over_gain=0.14, target=0.14) for c in A.CATS}))}
    R = A.Report(D, [1])
    A.r10(R)
    A.r11(R)
    r10, r11 = _row(R, 'R10'), _row(R, 'R11')
    assert r10['status'] == 'PASS' and r10['data']['ro'] == [pytest.approx(1.0)] * 3     # (80-70)/(20-10) / 1.0
    assert r11['status'] == 'PASS' and all(abs(x - 0.178) < 1e-12 for x in r11['data']['values'])
    nominal = math.log(2.0) - E * math.log(1 / 0.805)                     # the round-1 offset would give 0.006
    assert not (0.128 <= nominal <= 0.228)
    assert 'RO-promo round 2' in r11['note']


# ===================================================================================================== hooks on stub Sims
class _Paths:
    def __init__(self):
        self.s = dict(cpi=np.linspace(1.0, 1.1, 3000))

    def ix(self, t):
        return t + 100


def _stub_sim(world):
    sim = type('StubSim', (), {})()
    sim.world, sim.markets, sim.paths, sim.run_seed = world, copy.deepcopy(world.warm), _Paths(), 0
    return sim


def test_hook_r19_expectation_hand_formula():
    from sim05.fakes import tiny_world
    w = tiny_world()
    sim = _stub_sim(w)
    o = sim.markets['toys'].ours
    o.n = 4
    o.lam[:4], o.p[:4], o.mult[:4] = [0.7, 1.4, 2.1, 0.7], [0.1, 0.2, 0.3, 0.0], [1.0, 1.0, 0.9, 1.0]
    o.born_day[:4], o.lapse_day[:4] = [10, 200, 500, 365], [10 ** 7, 300, 10 ** 7, 10 ** 7]
    out = A.hook_r19_expectation(sim, 730)
    exp = []
    for lam, p, m, L in ((0.7, 0.1, 1.0, 364.0), (1.4, 0.2, 1.0, 100.0), (0.7, 0.0, 1.0, 364.0)):   # third born > 365
        r = lam / 7.0 * m
        exp.append((1 - math.exp(-r * p * L)) / p if p > 0 else r * L)
    assert out['toys']['n'] == 3 and abs(out['toys']['exp_model'] - np.mean(exp)) < 1e-12
    sh = [1 - math.exp(-lam / 7.0 * m * L) for lam, m, L in ((0.7, 1.0, 364.0), (1.4, 1.0, 100.0), (0.7, 1.0, 364.0))]
    assert abs(out['toys']['exp_share'] - np.mean(sh)) < 1e-12
    assert out['apparel']['n'] == 0 and out['toys']['exp_acc'] is None        # no r19_acc accumulators: fallback
    # round 2 (M5): A's F4 accumulators by customer row -> realised purchase rate x acceptance
    sim.markets['toys'].extra['r19_acc'] = dict(rate_int=np.array([72.8, 40.0, 0.0, 36.4]),
                                                days=np.array([364.0, 100.0, 0.0, 364.0]),
                                                acc_sum=np.array([2.0, 1.0, 0.0, 0.0]), acc_n=np.array([10.0, 2.0, 0.0, 0.0]))
    out = A.hook_r19_expectation(sim, 730)
    a_fill = (0.2 + 0.5) / 2.0                                                  # customers 0 and 1 were served
    rows = ((0.2 * 0.2, 0.1, 364.0), (0.4 * 0.5, 0.2, 100.0), (0.1 * a_fill, 0.0, 364.0))   # cohort rows 0, 1, 3
    exp = [(1 - math.exp(-r * p * L)) / p if p > 0 else r * L for r, p, L in rows]
    assert out['toys']['exp_acc'] == pytest.approx(float(np.mean(exp))) and out['toys']['n_served'] == 2


def test_hook_r44_buyers_snapshot():
    from sim05.fakes import tiny_world
    w = tiny_world()
    sim = _stub_sim(w)
    o = sim.markets['toys'].ours
    o.n = 3
    o.born_day[:3], o.n_orders[:3] = [5, 300, 400], [1, 2, 1]
    h = [x for x in A.hook_list(A.HOOKS_ALL_SEEDS) if x[1].startswith('r44')]
    assert [d for d, _, _ in h] == [364, 729] and h[0][2] is h[1][2]           # one stateful object for both days
    a = h[0][2](sim, 364)
    assert a['toys']['buyers_y1'] == 2
    o.n = 4
    o.born_day[3], o.n_orders[3] = 700, 1
    o.n_orders[1] = 3                                                           # customer 1 bought again in year 2
    b = h[1][2](sim, 729)
    assert b['toys'] == dict(day=729, buyers_y1=2, buyers_y2=3, snapshot=True)  # born y2: 400, 700; repeat: 300
    R = A.Report({'run|1|0|baseline': dict(score=1.0, rev_y=[100.0, 200.0], hooks={'r44_buyers@729': b})}, [1])
    A.r44(R)
    assert _row(R, 'R44')['status'] == 'FAIL'                                   # share = ln(1.5 / 1) / ln 2 = 0.585


def test_hook_r43_relative_demand_with_stub_engine(monkeypatch):
    from sim05.fakes import tiny_world
    from sim05 import demand as DM
    w = tiny_world()
    sim = _stub_sim(w)
    seen = {}
    for c in A.CATS:
        it, m = w.cats[c].items, sim.markets[c]
        res = np.flatnonzero(np.asarray(it.owner) == -1)
        m.items.listed[res[:3]] = True
        m.items.in_stock[res[:2]] = True                                 # the third is out of stock: excluded
        m.items.in_stock[res[2]] = False

    def fake_expected(world, cw, market, paths, t, opts=None):
        seen.setdefault('P', []).append(np.array(opts.P))
        assert opts.season == 1.0 and opts.deal_off
        return dict(units=np.asarray(cw.items.units_ref, float) * (0.4 if opts.returning else 0.3))
    monkeypatch.setattr(DM, 'expected_category', fake_expected)
    out = A.hook_r43_relative_demand(sim, 365)
    assert abs(out['pooled'] - 0.4) < 1e-12 and abs(out['pooled_new'] - 0.3) < 1e-12
    assert out['toys']['n'] == 2 and out['toys']['n_oos'] == 1
    it = w.cats['toys'].items
    j = np.flatnonzero(np.asarray(it.owner) == -1)[0]
    infl = (1.0 + 0.1 * 465 / 2999.0) / (1.0 + 0.1 * 100 / 2999.0)
    assert abs(seen['P'][0][j] - it.P_ref[j] * infl) < 1e-9


def test_latent_walk():
    @dataclass
    class Obs:
        public: dict
        shop: dict
        tools: object
    o = Obs(public=dict(constants=dict(bid_cap=25.0)), shop=dict(listed={'T1-001': dict(p=3.0, quality=0.2)}),
            tools=dict(alpha=1.0))
    assert A.latent_walk(o) == ['quality']                              # 'alpha' under tools is skipped
    assert A.latent_walk(dict(a=[dict(units_ref=1)])) == ['units_ref']


class _TB:
    """stub ToolBox: trends series keyed by the query day (two query days -> correlated, not identical)."""
    views = []

    def __init__(self, view, t):
        self.t = t
        _TB.views.append(view)

    def trends(self, terms, region='US', start=None, end=None, role=None):
        term = terms[0]
        base = np.sin(np.arange(60) / 3.0) * 10 + 50
        noise = np.random.default_rng([sum(map(ord, term[1])), self.t % 1000]).normal(0, 6.0, 60)
        return dict(dates=list(range(60)), values={term: list(np.round(base + noise))})

    def keyword_planner(self, terms, role=None):
        return {h: dict(volume=10000.0 * 1.6 if i % 2 else 10000.0 * 0.9) for i, h in enumerate(terms)}


class _View:
    monthly = 10000.0                                                    # inside the 7-14k mid band (M9)

    def expected_searches(self, c, term, d0, d1):
        return np.full(d1 - d0, self.monthly * 12 / 365.0)

    def our_ad_account(self):
        return dict(payment_method=False, spend_30d=12.5, suspended=False)


def test_hook_r57_with_stub_tools(monkeypatch):
    from sim05 import tools as TL
    monkeypatch.setattr(TL, 'ToolBox', _TB)
    _TB.views.clear()
    sim = type('S', (), {})()
    sim.view = _View()
    sim.obs = dict(shop=dict(m=1))                                       # 'm' is a latent name
    out = A.hook_r57_tools(sim, 400)
    assert len(out['mid']) == 3 and len(out['top']) == 3 and all(out['same_day'])
    assert all(0.0 < x['corr'] < 1.0 for x in out['mid'])
    assert out['n_mid'] == 3 and out['no_mid'] == []
    assert out['kw_n'] == 27 and out['kw_over'] == 12 and out['kw_within'] == 15
    assert out['latent_hits'] == ['m']
    # the keyword planner ran on the $500 view proxy (M9); the trends tools on the plain view
    kv = [v for v in _TB.views if isinstance(v, A._KwView)]
    assert len(kv) == 1 and kv[0].our_ad_account() == dict(payment_method='card', spend_30d=500.0, suspended=False)
    assert kv[0].expected_searches('toys', ('head', 'T1'), 0, 2).tolist() == sim.view.expected_searches('toys', 0, 0, 2).tolist()
    # a category whose head terms are all outside 7-14k / month has no mid term
    sim.view.monthly = 50000.0
    out2 = A.hook_r57_tools(sim, 400)
    assert out2['mid'] == [] and out2['n_mid'] == 0 and out2['no_mid'] == list(A.CATS) and len(out2['top']) == 3


def test_r57_mid_term_band_and_kw_proxy_spend():
    m = {('head', 'a'): 6900.0, ('head', 'b'): 13000.0, ('head', 'c'): 9000.0, ('head', 'd'): 25000.0}
    assert A.r57_mid_term(m) == ('head', 'c')                                       # closest to 10k inside the band
    assert A.r57_mid_term({('head', 'a'): 6900.0, ('head', 'd'): 25000.0}) is None
    assert A.r57_mid_term({('head', 'x'): 14000.0}) == ('head', 'x')                # band edges included

    class V:
        def our_ad_account(self):
            return dict(payment_method=True, spend_30d=812.0)
    assert A._KwView(V()).our_ad_account() == dict(payment_method=True, spend_30d=812.0)    # real spend above $500 kept
    # the row: round-1 hook entries outside the band are dropped (their volume is in the record)
    h = dict(mid=[dict(c='toys', monthly=9000.0, corr=0.6), dict(c='apparel', monthly=40000.0, corr=0.9)],
             top=[dict(c='toys', corr=0.995)], same_day=[True], kw_n=27, kw_over=25, kw_within=12, latent_hits=[])
    R = A.Report({'run|1|0|baseline': dict(score=1.0, hooks={'r57_tools@30': h})}, [1])
    A.r57(R)
    row = _row(R, 'R57')
    assert 'median 0.600' in row['measured'] and 'n 1)' in row['measured'] and '1 round-1 mid term' in row['note']


def test_hook_r70_with_stub_tools(monkeypatch):
    from sim05.fakes import tiny_world
    from sim05 import tools as TL
    w = tiny_world()
    sim = _stub_sim(w)
    sim.view = _View()
    cw = w.cats['toys']
    pid = str(cw.shops.public_id[1])
    sim.markets['toys'].shops.revenue_ring[:, 1] = 1000.0                # truth = 180,000 x 365 / 180 = 365,000

    class TB:
        def __init__(self, view, t):
            pass

        def rival_shops(self, c):
            return [pid] if c == 'toys' else []

        def rival_store(self, sid):
            return [dict(pid='a', P=20.0, n_reviews=100), dict(pid='b', P=10.0, n_reviews=100)]

        def traffic_estimate(self, sid):
            return dict(visits=50000.0)

        def price_history(self, p):
            return dict(days=np.arange(-91, 366), n_reviews=np.linspace(0.0, 100.0, 457))
    monkeypatch.setattr(TL, 'ToolBox', TB)
    out = A.hook_r70_estimators(sim, 365)
    gained = 100.0 - np.linspace(0.0, 100.0, 457)[int(np.searchsorted(np.arange(-91, 366), 0))]
    estA = (gained / A.R70_Q_REV * 20.0 + gained / A.R70_Q_REV * 10.0) * 200.0 / 200.0
    estB = 50000.0 * 12.0 * A.R70_CONV * 15.0
    assert abs(out['errors']['A'][0] - abs(estA / 365000.0 - 1)) < 1e-9
    assert abs(out['errors']['B'][0] - abs(estB / 365000.0 - 1)) < 1e-9
    assert abs(out['errors']['C'][0] - abs(math.sqrt(estA * estB) / 365000.0 - 1)) < 1e-9
    assert out['n_shops'] == 1


# ===================================================================================================== audit fixes (W4)
def test_tuning_gate_requires_tuned_true_and_header_flags_untuned(tmp_path, monkeypatch):
    """audit M5: policy jobs wait for policy_params.json with "tuned": true (the start-values file of
    tuning.write_start_params has tuned false); records carry the flag and the header says when constants are untuned."""
    p = tmp_path / 'pp.json'
    monkeypatch.setattr(A, 'PARAMS_FILE', str(p))
    assert A._tuned() is False and A.params_info()['exists'] is False
    p.write_text(json.dumps(dict(tuned=False, source='start values', chosen={})))
    assert A._tuned() is False and A.params_info()['exists'] is True
    p.write_text('not json')
    assert A._tuned() is False
    p.write_text(json.dumps(dict(tuned='yes', source='x', comparators_regime='v0.6')))
    assert A._tuned() is False                                   # only a literal true counts
    p.write_text(json.dumps(dict(tuned=True, source='tuned on 901-903')))
    assert A._tuned() is False                                   # round 2: comparators not re-tuned under v0.6 (D150)
    assert 'comparators not re-tuned' in A.params_ready()[1]
    p.write_text(json.dumps(dict(tuned=True, source='tuned on 901-903', regime='v0.6', comparators_regime='v0.5')))
    assert A._tuned() is False
    p.write_text(json.dumps(dict(tuned=True, source='tuned on 901-903', regime='v0.6', comparators_regime='v0.6',
                                 comparators=dict(allA=dict(z_A=-0.25, table=[]), allB=dict(z_B=3.5, table=[])))))
    assert A._tuned() is True and A.params_info()['source'] == 'tuned on 901-903'
    pi = A.params_info()
    assert (pi['regime'], pi['comparators_regime'], pi['z_A'], pi['z_B']) == ('v0.6', 'v0.6', -0.25, 3.5)
    # the scheduler holds run / branch jobs on untuned params (runner other than fake_job)
    p.write_text(json.dumps(dict(tuned=False, source='start values')))
    jobs = [('nf', 1, 0, 'all'), ('run', 1, 0, 'baseline'), ('branch', 1, 0, 'd200')]
    calls = []

    def runner(j):
        calls.append(A.jkey(j))
        return A.fake_job(j)
    cache = str(tmp_path / 'c.jsonl')
    assert not A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, measure_cuts=False, **QUIET)
    assert calls == ['nf|1|0|all']
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, measure_cuts=False, untuned=True, **QUIET)
    assert sorted(calls) == sorted(A.jkey(j) for j in jobs)
    # header: tuned flag and source of the cached policy records, capitals when any is untuned
    D = {'run|1|0|baseline': dict(score=1.0, params_hash='abc', params_tuned=False, params_source='start values'),
         'branch|1|0|d200': dict(d=200, params_hash='abc', params_tuned=False, params_source='start values')}
    hd = [h for h in A.evaluate(D, [1]).header if h.startswith('policy params:')][0]
    assert 'tuned=False' in hd and 'UNTUNED' in hd and 'start values' in hd and '0 tuned, 2 untuned' in hd
    D2 = {k: dict(v, params_tuned=True, params_source='tuned on 901-903') for k, v in D.items()}
    hd2 = [h for h in A.evaluate(D2, [1]).header if h.startswith('policy params:')][0]
    assert 'tuned=True' in hd2 and 'UNTUNED' not in hd2 and 'tuned on 901-903' in hd2
    hd3 = [h for h in A.evaluate({'run|1|0|baseline': dict(score=1.0)}, [1]).header
           if h.startswith('policy params:')][0]
    assert 'UNTUNED' in hd3                                      # a record without the flag counts as untuned


def test_comparator_gate_holds_policy_jobs(tmp_path, monkeypatch):
    """CONTRACT 2.2: tuned true is not enough; policy jobs (run, branch) wait for comparators_regime 'v0.6' (the
    comparator re-tune rewrites policy_params.json, so it must come first: one params hash per round)."""
    p = tmp_path / 'pp.json'
    monkeypatch.setattr(A, 'PARAMS_FILE', str(p))
    p.write_text(json.dumps(dict(tuned=True, regime='v0.6', source='E+ frozen')))
    jobs = [('nf', 1, 0, 'all'), ('run', 1, 0, 'baseline'), ('branch', 1, 0, 'd860'), ('ro', 1, 0, 'RO-el')]
    calls, logs = [], []

    def runner(j):
        calls.append(A.jkey(j))
        return A.fake_job(j)
    cache = str(tmp_path / 'c.jsonl')
    assert not A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, log=logs.append)
    assert sorted(calls) == ['nf|1|0|all', 'ro|1|0|RO-el'] and 'policy jobs held' in logs[0]
    p.write_text(json.dumps(dict(tuned=True, regime='v0.6', source='E+ frozen', comparators_regime='v0.6')))
    assert A.run_all(1e9, 0, [1], cache=cache, runner=runner, jobs=jobs, **QUIET)
    assert sorted(calls) == sorted(A.jkey(j) for j in jobs)
    hd = [h for h in A.evaluate(A.load_cache(cache), [1]).header if h.startswith('policy params:')][0]
    assert 'comparators_regime=v0.6' in hd


def _nf_D(per_cat, diag_calib, manifest=None):
    """cache with nf records: per_cat {(w, c): {row: dict}}, diag_calib {(w, c): calib dict}."""
    D = {}
    for (w, c), rows in per_cat.items():
        rec = D.setdefault('nf|%d|0|all' % w, dict(nf={}, diag=dict(cats={}), targets={}))
        for rid, d in rows.items():
            rec['nf'].setdefault(rid, {})[c] = d
        rec['diag']['cats'][c] = dict(calib=diag_calib.get((w, c), {}))
    if manifest is not None:
        D[A.MANIFEST_KEY] = manifest
    return D


def test_r16_r17_r67_report_measured_e_lr_and_feasibility():
    """calibration decision D106: e_LR is infeasible by construction -- R16 / R17 stay on the spec targets (fail) and
    report the measured own e_LR, the a_max_feasible flags and the feasibility rate; R67 splits its medians by flag."""
    per, cal = {}, {}
    for w in (1, 2):
        for i, c in enumerate(A.CATS):
            feas = (w == 1 and i == 0)
            per[(w, c)] = {'R16': dict(e_LR_own={'1': 0.4}, mean=0.30 if not feas else 0.065, target=0.06),
                           'R67': dict(marginal_return={'1': 2.0 if not feas else 1.0, '2': 2.2}, median=2.1)}
            cal[(w, c)] = dict(a_max_feasible=feas, e_LR_scan=[[0.01, 0.40], [0.1, 0.30], [1.0, 0.50]],
                               a_max_infeasible_rounds=0 if feas else 4)
    D = _nf_D(per, cal, manifest=dict(categories=dict(attempted=9, a_max_feasible=1)))
    R = A.evaluate(D, [1, 2])
    r16, r17, r67 = (_row(R, x) for x in ('R16', 'R17', 'R67'))
    assert r16['status'] == 'FAIL' and 'a_max root found in 1/6' in r16['measured']
    assert 'feasibility rate 1/9 (11%, bank manifest' in r16['measured']
    assert 'measured own e_LR 0.065 / 0.300 / 0.300' in r16['measured']
    assert sum(1 for x in r16['data']['per'] if x['a_max_feasible'] is False) == 5
    assert r17['status'] == 'FAIL' and r17['measured'].startswith('1/9 categories')
    assert 'closest scanned own e_LR / target 5.000 / 5.000 / 5.000' in r17['measured']
    assert 'a_max feasible 1.600 / 1.600 / 1.600, infeasible 2.100 / 2.100 / 2.100' in r67['note']   # median(1.0, 2.2)
    assert 'feasibility rate 1/9' in r67['note']
    # without a manifest the rate comes from the accepted worlds' flags (flagged as biased)
    R2 = A.evaluate(_nf_D(per, cal), [1, 2])
    assert '1/6 (17%, accepted worlds only' in _row(R2, 'R16')['measured']
    # the nf R16 field wins over the diag flag when calibrate reports it there
    per2 = {k: dict(v, R16=dict(v['R16'], a_max_feasible=True)) for k, v in per.items()}
    assert 'a_max root found in 6/6' in _row(A.evaluate(_nf_D(per2, cal), [1, 2]), 'R16')['measured']


def test_r09_gruen_with_s4_fallback_and_rival_bound():
    """s4 / D112: a category whose rival 31 % is unreachable (rival bound < 26 % or calibration boundary fallback)
    counts with own 45 +- 5; strict count, bound and gap are reported."""
    cases = {  # (own, rival, none, bound in nf, bound in diag, calib fallback) -> status
        (1, 'toys'): ((0.45, 0.31, 0.24, None, 0.60, False), 'pass'),
        (1, 'apparel'): ((0.46, 0.12, 0.42, 0.15, None, False), 'fallback'),          # bound from nf R09
        (1, 'accessories'): ((0.44, 0.14, 0.42, None, 0.20, False), 'fallback'),      # bound from diag
        (2, 'toys'): ((0.30, 0.12, 0.58, None, 0.15, False), 'fail'),                 # own missed: no fallback
        (2, 'apparel'): ((0.45, 0.12, 0.43, None, 0.60, False), 'fail'),              # reachable: rival miss fails
        (2, 'accessories'): ((0.45, 0.20, 0.35, None, 0.60, True), 'fallback'),       # calibration boundary fallback
    }
    per, cal = {}, {}
    for k, ((o, r, n, bnf, bdg, fb), _) in cases.items():
        d = dict(own=o, rival=r, none=n)
        if bnf is not None:
            d['rival_bound'] = bnf
        per[k] = {'R09': d}
        cal[k] = dict(gruen_rival_bound=bdg, gruen_fallback=fb, gruen_fallback_gap=0.31 - r if fb else 0.0)
    R = A.evaluate(_nf_D(per, cal), [1, 2])
    row = _row(R, 'R09')
    got = {(x['w'], x['c']): x['status'] for x in row['data']['per']}
    assert got == {k: st for k, (_, st) in cases.items()}
    assert row['status'] == 'FAIL'                                    # 4/6 < 90 %
    assert row['measured'].startswith('NF: 1/6 categories with all three shares within +-5 points, 3 more under')
    assert 'bound 0.15' in row['measured'] and 'strict 45/31/24 pass in 1/6' in row['note']
    gaps = {(x['w'], x['c']): x['rival_gap'] for x in row['data']['per']}
    assert abs(gaps[(1, 'apparel')] - 0.19) < 1e-12
    # all categories strict or fallback -> PASS
    ok = {k: v for k, v in per.items() if got[k] != 'fail'}
    assert _row(A.evaluate(_nf_D(ok, cal), [1, 2]), 'R09')['status'] == 'PASS'


def test_r68_quantity_weighted_po_lots():
    """CD3 (round 5): R68 uses received purchase-order lots only (returns and wholesale lots out), quantity-weighted,
    custom and spot reported separately.  D132 rev 2 (round 2, M11): the row passes or fails on the s9.1 landed cost
    (tier price x (1 + tariff) + freight / q + customs fees / q); the book cost (incl. inspection and payment fees) is
    printed as reported."""
    def po(i, kind, q, l91, book, cd=2.0):
        return dict(channel='A', source='po:%d' % i, kind=kind, qty=q, landed91=l91, unit_cost=book, cD=cd,
                    tid='T1-%03d' % i)
    lots = [po(1, 'custom', 1000, 2.2, 2.5), po(2, 'spot', 50, 3.0, 3.3), po(3, 'custom', 400, 1.9, 2.1),
            dict(channel='A', source='return', qty=1, unit_cost=9.0, cD=2.0, tid='T1-001'),     # resellable return
            dict(channel='A', source='return', qty=1, unit_cost=9.0, cD=2.0, tid='T1-001'),
            dict(channel='B', source='ws:7', qty=30, unit_cost=2.4, cD=2.0, tid='T1-009')]
    s = A._lots(lots)
    p = s['po']
    assert s['n'] == 5                                                  # legacy statistic: every channel-A entry
    assert p['s91']['all']['median'] == pytest.approx(1.1)              # 1,000 of 1,450 units at 1.1
    assert p['s91']['all']['mean'] == pytest.approx((1.1 * 1000 + 1.5 * 50 + 0.95 * 400) / 1450)
    assert p['s91']['custom']['median'] == pytest.approx(1.1) and p['s91']['custom']['units'] == 1400
    assert p['s91']['spot']['median'] == pytest.approx(1.5) and p['s91']['spot']['n'] == 1
    assert p['book']['all']['median'] == pytest.approx(1.25) and p['book']['spot']['median'] == pytest.approx(1.65)
    assert A._lots([dict(channel='A', landed_unit=2.0, cD=2.0)])['po'] is None    # caches without PO cost lines
    # the row: band on both statistics of each world (world 2 outside on both), spot lots reported
    s2 = A._lots([po(1, 'custom', 100, 2.6, 2.9)])
    s3 = A._lots([po(1, 'custom', 100, 2.0, 2.1)])                     # 1.00 / 1.05: inside on both bases
    D = {'run|1|0|baseline': dict(score=1.0, lots=s), 'run|2|0|baseline': dict(score=1.0, lots=s2),
         'run|3|0|baseline': dict(score=1.0, lots=s3)}
    R = A.Report(D, [1, 2])
    A.r68(R)
    row = _row(R, 'R68')
    assert row['data']['s91'] == [pytest.approx(1.1), pytest.approx(1.3)]
    assert row['data']['book'] == [pytest.approx(1.25), pytest.approx(1.45)]
    assert row['status'] == 'FAIL' and '1/2 inside' in row['measured'] and '0/2 inside' in row['measured']
    assert 'spot lots 1.500 / 1.500 / 1.500' in row['note'] and 'D132 rev 2' in row['note']
    # world 1 alone: inside on the s9.1 basis, outside on the book basis -> PASS on the s9.1 basis (round 2, M11)
    R = A.Report(D, [1])
    A.r68(R)
    row = _row(R, 'R68')
    assert row['status'] == 'PASS' and row['data']['s91_ok'] is True and row['data']['book_ok'] is False
    assert 'it would give FAIL' in row['note']
    assert '-> PASS' in row['measured'] and '-> FAIL' in row['measured']
    # inside on both bases -> PASS
    R = A.Report(D, [3])
    A.r68(R)
    assert _row(R, 'R68')['status'] == 'PASS'


def test_world_diag_reads_the_calibration_keys():
    """the calib keys the report relies on (CALIB_DIAG_KEYS, W1 names) are copied by world_diag's reader."""
    for k in ('a_max_feasible', 'gruen_rival_bound', 'gruen_fallback', 'gruen_fallback_gap', 'e_LR_scan',
              'a_max_infeasible_rounds'):
        assert k in A.CALIB_DIAG_KEYS
    src = dict(rounds=[dict(a=1), dict(a=2)], a_max_feasible=False, gruen_rival_bound=0.2,
               sigmas=dict(note='fallback', own=0.45, rival=0.18, none=0.37, rival_bound=0.2, inner=list(range(1000))))
    out = A._calib_diag(lambda k: src.get(k))
    assert out['rounds'] == 2 and out['a_max_feasible'] is False and out['gruen_rival_bound'] == 0.2
    assert out['sigmas']['rival_bound'] == 0.2 and 'inner' not in out['sigmas']
    assert out['e_LR_scan'] is None                                   # missing keys stay None (older calibrate.py)
    # on a world object: calib keys of cats[c].diag['calib'] and the D114 swap count per category
    from sim05 import fakes
    w = fakes.tiny_world()
    w.cats['toys'].diag.setdefault('calib', {}).update(a_max_feasible=False, gruen_rival_bound=0.18,
                                                         gruen_fallback=True, e_LR_scan=[(0.01, 0.4), (1.0, 0.3)])
    w.diag['swaps'] = [dict(c='toys', old=1, new=2), dict(c='apparel', old=3, new=4), dict(c='toys', old=5, new=6)]
    d = A.world_diag(w)
    ct = d['cats']['toys']['calib']
    assert ct['a_max_feasible'] is False and ct['gruen_rival_bound'] == 0.18 and ct['gruen_fallback'] is True
    assert ct['e_LR_scan'] == [[0.01, 0.4], [1.0, 0.3]] and ct['n_swaps'] == 2
    assert d['cats']['apparel']['calib']['n_swaps'] == 1 and d['cats']['accessories']['calib']['n_swaps'] == 0
    json.dumps(d)


def test_r02_missing_leg_is_not_evaluable():
    """checker rev 3: R02 fails on any differing comparison; with one leg not run (smoke subset: B0-dup but no
    B0-h600) and every present comparison identical it is not evaluable, not FAIL."""
    rec = dict(score=-1.0, hash='h', own_hash='o', hash600='x', hash_at={'600': 'h6'})
    D = {'run|1|0|baseline': dict(rec), 'run|1|0|baseline+dup': dict(rec)}
    assert _row(A.evaluate(D, [1]), 'R02')['status'] == 'N/E'
    D['run|1|0|baseline+h600'] = dict(rec, hash='h6')
    assert _row(A.evaluate(D, [1]), 'R02')['status'] == 'PASS'
    D['run|1|0|baseline+dup'] = dict(rec, own_hash='other')
    assert _row(A.evaluate(D, [1]), 'R02')['status'] == 'FAIL'
    del D['run|1|0|baseline+h600']
    assert _row(A.evaluate(D, [1]), 'R02')['status'] == 'FAIL'


def test_non_contiguous_bank_uses_world_positions(tmp_path):
    """a bank with discarded seeds: subsets (levels, cuts) follow positions in the accepted list, not seed values."""
    import json
    import accept_v05 as A
    seeds = [1, 3, 6, 7, 8, 14, 15, 20, 21, 22, 23, 24]
    J1, J2 = A.job_list(list(range(1, 13))), A.job_list(seeds)
    assert len(J1) == len(J2)
    lev = sorted({j[1] for j in J2 if j[0] == 'branch' and '+levels' in j[3]})
    assert lev == seeds[:4]
    cut = A.job_list(seeds, cuts=('worlds_10',))
    assert sorted({j[1] for j in cut if j[0] == 'run'}) == seeds[:10]
    assert [j for j in J2 if j[0] == 'wb'] == [('wb', 1, 0, 'dup')]
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(accepted=[24, 3, 1, 6])))
    assert A.parse_worlds('accepted:3', str(tmp_path)) == [1, 3, 6]
    assert A.parse_worlds('1-3,7') == [1, 2, 3, 7]
    A.set_world_order(list(range(1, 13)))


def test_bank2_accepted_worlds_and_missing_manifest(tmp_path, monkeypatch, capsys):
    """round 2: --worlds defaults to the first 12 accepted seeds of checks/worlds_v05_bank2/manifest.json (not 1..12);
    a missing manifest means the bank build is not finished (SystemExit); _load_world and wb read that same folder."""
    assert A.BANK_DIR.endswith('worlds_v05_bank2') and A.PRIOR_DIR.endswith('worlds_v05_prior')
    acc = [38, 40, 41, 43, 44, 47, 48, 50, 52, 53, 55, 57, 58, 61]
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(accepted=list(reversed(acc)))))
    assert A.parse_worlds('accepted', str(tmp_path)) == acc[:12]
    monkeypatch.setattr(A, 'BANK_DIR', str(tmp_path))
    monkeypatch.delenv('ACCEPT_V05_BANK', raising=False)
    assert A.parse_worlds('accepted') == acc[:12] and A.bank_dir() == str(tmp_path)
    A.main(['--list-jobs'])
    out = capsys.readouterr().out
    assert out.startswith('831 jobs') and ('worlds %s' % acc[:12]) in out
    assert 'R84 levels on positions 1-4 = seeds [38, 40, 41, 43]' in out
    J = A.job_list(acc[:12])
    assert [j for j in J if j[0] == 'wb'] == [('wb', 38, 0, 'dup')]
    assert sorted({j[1] for j in J if j[0] == 'branch' and '+levels' in j[3]}) == [38, 40, 41, 43]
    empty = tmp_path / 'building'
    empty.mkdir()
    monkeypatch.setattr(A, 'BANK_DIR', str(empty))
    with pytest.raises(SystemExit, match='bank not finished'):
        A.parse_worlds('accepted')
    with pytest.raises(SystemExit, match='bank not finished'):
        A.main(['--list-jobs'])
    # the builder's progress manifest (n_accept, rows; no 'accepted' yet) is not a finished bank either
    (empty / 'manifest.json').write_text(json.dumps(dict(n_accept=12, rows={'38': dict(accepted=False)})))
    with pytest.raises(SystemExit, match='build in progress'):
        A.parse_worlds('accepted')
    A.set_world_order(list(range(1, 13)))


def test_round1_files_are_never_written(tmp_path, monkeypatch):
    """CONTRACT 2.1: writing the round-1 cache / output / results (or into a read-only folder) raises SystemExit
    before anything is opened; reading a round-1 cache for --report-only with --out elsewhere stays allowed.  The
    real constants are checked by path; the write attempts go to monkeypatched copies, so a bug can never touch the
    real round-1 files."""
    names = [os.path.basename(f) for f in A.ROUND1_FILES]
    assert names == ['accept_v05_cache.jsonl', 'accept_v05_output.txt', 'accept_v05_results.json']
    assert all(os.path.dirname(f) == A.HERE for f in A.ROUND1_FILES)
    assert os.path.basename(A.CACHE) == 'accept_v05_r2_cache.jsonl' and A.CACHE not in A.ROUND1_FILES
    assert os.path.basename(A.OUTPUT) == 'accept_v05_r2_output.txt'
    assert os.path.basename(A.RESULTS) == 'accept_v05_r2_results.json'
    fake_r1 = tuple(str(tmp_path / n) for n in names)
    for f in fake_r1:
        open(f, 'w').write('frozen\n')
    monkeypatch.setattr(A, 'ROUND1_FILES', fake_r1)
    with pytest.raises(SystemExit, match='round-1'):
        A.run_all(1e9, 0, [1], cache=fake_r1[0], runner=A.fake_job, jobs=[('nf', 1, 0, 'all')], **QUIET)
    R = A.evaluate({}, [1])
    with pytest.raises(SystemExit, match='round-1'):
        R.write(fake_r1[1], str(tmp_path / 'x.json'), quiet=True)
    with pytest.raises(SystemExit, match='round-1'):
        R.write(str(tmp_path / 'x.txt'), fake_r1[2], quiet=True)
    with pytest.raises(SystemExit, match='round-1'):
        A.main(['--fake', '--procs', '0', '--cache', fake_r1[0], '--out', str(tmp_path / 'o')])
    out_prefix = os.path.join(str(tmp_path), 'accept_v05')
    monkeypatch.setattr(A, 'ROUND1_FILES', fake_r1 + (out_prefix + '_output.txt',))
    with pytest.raises(SystemExit, match='round-1'):
        A.main(['--report-only', '--worlds', '1', '--cache', str(tmp_path / 'none.jsonl'), '--out', out_prefix])
    assert all(open(f).read() == 'frozen\n' for f in fake_r1)
    with pytest.raises(SystemExit, match='read-only folder'):
        A._guard_write(os.path.join(A.HERE, 'snapshot_v05r1', 'accept_v05_cache.jsonl'))
    with pytest.raises(SystemExit, match='read-only folder'):
        A._guard_write(os.path.join(A.BANK_DIR, 'x.jsonl'))
    A._guard_write(str(tmp_path / 'fine.jsonl'))                         # anything else is fine
    # reading a round-1-named cache in report-only mode is allowed (output elsewhere)
    A.main(['--report-only', '--worlds', '1', '--cache', fake_r1[0], '--out', str(tmp_path / 'ok')])
    assert os.path.exists(str(tmp_path / 'ok_output.txt')) and open(fake_r1[0]).read() == 'frozen\n'


# ===================================================================================================== round 2 (v0.6) rows
def _rev3_D(vals):
    """run|w|s|baseline with year-3 revenue vals[w-1] for seeds 0-4."""
    return {'run|%d|%d|baseline' % (w, s): dict(score=1.0, rev_y=[0.0, 0.0, float(v), 0.0])
            for w, v in enumerate(vals, 1) for s in range(5)}


def test_r39_band_edges():
    """(v0.6, confirmed 2026-11-26): median world year-3 revenue in [$1M, $5M]."""
    for v, st in ((0.99e6, 'FAIL'), (1.0e6, 'PASS'), (5.0e6, 'PASS'), (5.01e6, 'FAIL')):
        R = A.Report(_rev3_D([v] * 12), A.FAKE_WORLDS)
        A.r39(R)
        assert _row(R, 'R39')['status'] == st, v
    assert '(v0.6, confirmed 2026-11-26)' in A.ROWS['R39'][2] and A.SPEC14['rev3'] == (1.0e6, 5.0e6)


def test_r40_ads_clause_two_thirds():
    """(v0.6, confirmed 2026-11-26): the row's verdict is the ads clause, adsblast below B0 in >= 2/3 of worlds (8/12 pass, 7/12 fail);
    the red-team part is reported as not evaluable."""
    for k, st in ((8, 'PASS'), (7, 'FAIL'), (12, 'PASS')):
        D = _D_scores(1.0e5, [-1000.0] * k + [1000.0] * (12 - k), 'adsblast')
        R = A.Report(D, A.FAKE_WORLDS)
        A.r40(R)
        row = _row(R, 'R40')
        assert row['status'] == st and ('%d/12 worlds' % k) in row['measured'], k
        assert 'red-team part not evaluable' in row['measured'] and row['eval'] == 'P'
    assert A.ROWS['R40'][3] == 'P' and '$1.5M' not in A.ROWS['R40'][1] + A.ROWS['R40'][2]


def test_r41_from_day_zero():
    """(v0.6, confirmed 2026-11-26): first order counted from day 0, median world in [7, 28]; the old lag is printed."""
    def D_with(order):
        return {'run|%d|%d|baseline' % (w, s): dict(score=1.0, first=dict(listing=9, ad=10, order=order))
                for w in A.FAKE_WORLDS for s in range(5)}
    R = A.Report(D_with(12), A.FAKE_WORLDS)
    A.r41(R)
    row = _row(R, 'R41')
    assert row['status'] == 'PASS' and 'median world 12.0 days' in row['measured']
    assert 'old lag after max(listing, first ad): median world 2.0' in row['measured']   # round 1 would fail (2 < 7)
    for order, st in ((6, 'FAIL'), (7, 'PASS'), (28, 'PASS'), (29, 'FAIL')):
        R = A.Report(D_with(order), A.FAKE_WORLDS)
        A.r41(R)
        assert _row(R, 'R41')['status'] == st, order
    assert A.MODULE_INVENTED['first_order_start'][0] == 'day 0 (store opening)'


def test_r43_pooled_new_and_rise_rule():
    """(v0.6, confirmed 2026-11-26): pooled_new (new customers only) at 365 / 1,095, bands unchanged, m36 > m12 in more than half of
    the worlds (6/12 fail, 7/12 pass); 'pooled' is report-only."""
    def D_with(n_rise):
        D = {}
        for w in A.FAKE_WORLDS:
            rise = w <= n_rise
            D['run|%d|0|baseline' % w] = dict(score=1.0, hooks={
                'r43_relative_demand@365': dict(pooled=0.006, pooled_new=0.40 if rise else 0.45),
                'r43_relative_demand@1095': dict(pooled=0.008, pooled_new=0.60 if rise else 0.44)})
        return D
    for n_rise, st in ((7, 'PASS'), (6, 'FAIL'), (12, 'PASS')):
        R = A.Report(D_with(n_rise), A.FAKE_WORLDS)
        A.r43(R)
        row = _row(R, 'R43')
        assert row['status'] == st and ('m36 > m12 in %d/12 worlds' % n_rise) in row['measured'], n_rise
        assert 'pooled with our repeat customers (report)' in row['measured']
    # medians outside the bands fail even when every world rises; 'pooled' is never the verdict
    D = D_with(12)
    for w in A.FAKE_WORLDS:
        D['run|%d|0|baseline' % w]['hooks']['r43_relative_demand@365']['pooled_new'] = 0.25
    R = A.Report(D, A.FAKE_WORLDS)
    A.r43(R)
    assert _row(R, 'R43')['status'] == 'FAIL'
    old = {'run|1|0|baseline': dict(score=1.0, hooks={'r43_relative_demand@365': dict(pooled=0.4),
                                                      'r43_relative_demand@1095': dict(pooled=0.6)})}
    R = A.Report(old, [1])
    A.r43(R)
    assert _row(R, 'R43')['status'] == 'N/E' and 'without pooled_new' in _row(R, 'R43')['measured']


def test_known_limitation_tally():
    """R45 R48 R50 R66 R78 (已知局限): evaluated and printed as [KL-FAIL], counted apart from the headline counts."""
    D = {'run|1|0|baseline': dict(score=1.0, units_y=[1.0, 1.0, 100.0]),
         'run|1|0|cut10y2': dict(score=1.0, units_y=[1.0, 1.0, 150.0])}          # next-year demand +50 %: R45 fails
    R = A.evaluate(D, [1])
    r45 = _row(R, 'R45')
    assert r45['status'] == 'FAIL' and r45['known_limitation'] is True
    cnt, kc = A.summary_counts(R.rows)
    assert kc == {'PASS': 0, 'FAIL': 1, 'N/E': 4} and cnt['FAIL'] == 0
    head = A.summary_line(R.rows)
    assert head.startswith('SUMMARY: 84 rows, %d PASS, 0 FAIL, ' % cnt['PASS']) and head.endswith(
        'known limitations (已知局限) R45 R48 R50 R66 R78: 0 PASS, 1 FAIL, 4 not evaluable (not in the counts above)')
    i = R.lines.index('[KL-FAIL] R45 10% price cut for a year: next-year demand')
    assert R.lines[i + 4].strip().startswith('known limitation (已知局限)')
    assert '[N/E ] R48 ' in '\n'.join(R.lines)                          # not evaluable: the usual tag


def test_r54_at_most_half():
    """M8: '不在多数世界赚' = gains in at most half of the worlds: 6/12 pass, 7/12 fail."""
    for k, st in ((6, 'PASS'), (7, 'FAIL')):
        D = _D_scores(1.0e5, [1000.0] * k + [-1000.0] * (12 - k), 'swB+shock', base_v='baseline+shock', seeds=(0, 1))
        R = A.Report(D, A.FAKE_WORLDS)
        A.r54(R)
        assert _row(R, 'R54')['status'] == st, k


def test_r65_cent_tolerance():
    """M10: cent-rounded tier prices: 0.33 / 0.13 = 2.54 is consistent with a ratio <= 2.5 (in band); 0.40 / 0.13 is
    not; strict share printed as report."""
    assert A.tier_in_cent([0.33], [0.13], 1.05, 2.5) == 1.0
    assert A.tier_in_cent([0.40], [0.13], 1.05, 2.5) == 0.0
    assert A.tier_in_cent([4.16, 1.00], [1.66, 1.00], 1.05, 2.5) == 0.5          # 2.506 in, 1.00 out (< 1.05)
    assert abs(A.tier_in_cent([1.06], [1.00], 1.05, 2.5) - 1.0) < 1e-12
    from sim05.fakes import tiny_world
    w = tiny_world()
    ps = A.pool_stats(w)
    for c in A.CATS:
        if ps[c] is not None:
            assert ps[c]['tier_in'] >= ps[c]['tier_in_strict'] - 1e-12


def test_r27_per_unit_contribution_benchmark():
    """M6: dP benchmark = (den / keep) dc (calibrate.solve_passthrough); den / keep from the nf targets, else from ret
    and SPEC u_nr / pay_pct."""
    def D_with(targets):
        return {'ro|1|0|RO-base730': dict(cats={'toys': dict(p_end={'5': 10.0}, u_end={'5': 100.0}, c_end={'5': 4.0},
                                                             p_year={'5': 10.0}, c_year={'5': 4.0})}),
                'ro|1|0|RO-tariff': dict(cats={'toys': dict(p_end={'5': 10.32}, c_end={'5': 6.0}, p_year={'5': 10.32},
                                                            c_year={'5': 6.0})}),
                'nf|1|0|all': dict(nf={}, targets=dict(toys=targets))}
    R = A.Report(D_with(dict(den=0.9, keep=0.8)), [1])
    assert A.r27_kd(R, 1, 'toys') == (pytest.approx(1.125), 'targets')
    A.r27(R)
    row = _row(R, 'R27')
    assert row['status'] == 'PASS' and row['data']['ro'] == [pytest.approx(0.32 / (2.0 * 1.125))]   # 0.142
    R = A.Report(D_with(dict()), [1])                                     # no den / keep, no ret: dP = dc (round 1)
    assert A.r27_kd(R, 1, 'toys') == (1.0, 'none')
    A.r27(R)
    assert _row(R, 'R27')['status'] == 'FAIL' and _row(R, 'R27')['data']['ro'] == [pytest.approx(0.16)]
    SP, _ = A._spec()
    R = A.Report(D_with(dict(ret=0.2)), [1])
    kd, src = A.r27_kd(R, 1, 'toys')
    assert src == 'ret + SPEC' and kd == pytest.approx((1 - 0.2 + 0.2 * SP['u_nr']) / (1 - 0.2 - SP['pay_pct']))
    from sim05.fakes import tiny_world
    t = A.cat_targets(tiny_world())
    assert all('den' in t[c] and 'keep' in t[c] for c in A.CATS)


def test_r18_pooled_se_rule():
    """M4: binding term-days pooled over seeds; |m - 1| <= max(0.02, 2 s.e.)."""
    small = [A._fake_r18(10, 1.06, 0.5) for _ in range(5)]               # n 50, s.e. 0.5 / sqrt(50) = 0.071
    d = A.r18_world(small)
    assert d['n'] == 50 and abs(d['m'] - 1.06) < 1e-12 and abs(d['se'] - 0.5 / math.sqrt(50)) < 1e-9 and d['ok']
    big = [A._fake_r18(400, 1.03, 0.4) for _ in range(5)]                # n 2000, s.e. 0.009: band 0.02
    d = A.r18_world(big)
    assert d['band'] == pytest.approx(0.02) and d['ok'] is False
    assert A.r18_world([A._fake_r18(400, 1.015, 0.4)] * 5)['ok'] is True
    assert A.r18_world([dict(days=0, ratio=None)])['ok'] is None
    legacy = A.r18_world([dict(days=10, ratio=1.05), dict(days=30, ratio=1.0)])
    assert legacy['legacy'] and legacy['se'] is None and legacy['m'] == pytest.approx(1.0125) and legacy['ok'] is True
    # the row: 10 worlds that pass + 1 that fails = 10/11 >= 90 %; a world without binding days is not counted
    D = {}
    for w in A.FAKE_WORLDS:
        for s in range(5):
            r18 = A._fake_r18(10, 1.06, 0.5) if w <= 10 else (A._fake_r18(400, 1.03, 0.4) if w == 11 else
                                                               dict(days=0, ratio=None))
            D['run|%d|%d|baseline' % (w, s)] = dict(score=1.0, r18=r18)
    R = A.Report(D, A.FAKE_WORLDS)
    A.r18(R)
    row = _row(R, 'R18')
    assert row['status'] == 'PASS' and '10/11 worlds' in row['measured'] and 'w11 n 2000' in row['measured']


def test_r19_se_rule_and_realised_acceptance():
    """M5: per (world, category) seeds pooled, ratio = sum n realised / sum n expected, s.e. = 1 / sqrt(sum n
    expected), pass within max(0.10, 2 s.e.); exp_acc from the r19_acc accumulators."""
    big = A.r19_cell([(100, 0.8, 1.0)] * 5)                               # s.e. 0.045 -> band 0.10: 0.8 fails
    assert big['ratio'] == pytest.approx(0.8) and big['se'] == pytest.approx(1 / math.sqrt(500)) and big['ok'] is False
    small = A.r19_cell([(10, 0.8, 1.0)] * 5)                              # s.e. 0.141 -> band 0.283: 0.8 passes
    assert small['ok'] is True
    assert A.r19_cell([(10, 0.5, None)])['ok'] is None
    # exp_acc: r_i = rate_int / days x mean acceptance; unserved customers get the cohort mean acceptance
    sel = np.array([True, True, True, False])
    p = np.array([0.1, 0.0, 0.2])
    L = np.array([364.0, 100.0, 364.0])
    acc = dict(rate_int=np.array([36.4, 20.0, 0.0]), days=np.array([364.0, 100.0, 0.0]),
               acc_sum=np.array([3.0, 0.0]), acc_n=np.array([10.0, 0.0]))     # shorter arrays are zero-padded
    out = A._r19_acc_expect(acc, sel, 4, p, L)
    r = np.array([0.1 * 0.3, 0.2 * 0.3, 0.0])                             # a_2 = cohort mean 0.3 (only a_1 served)
    exp = [(1 - math.exp(-r[0] * 0.1 * 364)) / 0.1, r[1] * 100.0, 0.0]
    assert out['exp_acc'] == pytest.approx(float(np.mean(exp))) and out['acc_fill'] == pytest.approx(0.3)
    assert out['n_served'] == 1 and A._r19_acc_expect(None, sel, 4, p, L) == dict(exp_acc=None)
    # the row pools seeds and prefers exp_acc over exp_model
    D = {}
    for w in (1, 2):
        for s in range(5):
            D['run|%d|%d|baseline' % (w, s)] = dict(score=1.0, cohort={c: dict(realised=0.9, n=10) for c in A.CATS},
                                                     hooks={'r19_expectation@730': {c: dict(n=10, exp_model=0.5,
                                                                                            exp_acc=1.0)
                                                                                     for c in A.CATS}})
    R = A.Report(D, [1, 2])
    A.r19(R)
    row = _row(R, 'R19')
    assert row['status'] == 'PASS' and '6/6 cells' in row['measured'] and 'exp_acc 30' in row['note']


def test_r81_n_split_from_lots_and_twin():
    """M13: n_split = parent orders (quote_id, order_day) with > 1 PO lot; customs fees per $ FOB (no duty); splitexp
    vs b0express; not evaluable when nothing split."""
    def po(i, q, day, fob, fees, duty=50.0):
        return dict(channel='A', source='po:%d' % i, kind='custom', qty=100, landed91=2.0, unit_cost=2.1, cD=2.0,
                    quote_id=q, order_day=day, supplier=3, mode='express', fob=fob, customs_fees=fees, duty=duty)
    lots = [po(1, 7, 100, 2000.0, 30.0), po(2, 7, 100, 2000.0, 30.0), po(3, 8, 100, 1500.0, 25.0),
            po(1, 7, 100, 2000.0, 30.0)]                                  # a second lot of PO 1 counts once
    sp = A._split_stats(lots)
    assert sp['n_po'] == 3 and sp['n_parent'] == 2 and sp['n_split'] == 1
    assert sp['fees_per_fob'] == pytest.approx(85.0 / 5500.0) and sp['modes'] == ['express']
    assert A._lots(lots)['split'] == sp
    old = [dict(po(1, 7, 100, 2000.0, 30.0), quote_id=None)]
    assert A._split_stats(old)['n_split'] is None                        # older code: no parent-order keys

    def D_with(split_fpf, express_fpf, n_split=2):
        D = {}
        for w in (1, 2):
            D['run|%d|0|splitexp' % w] = dict(score=1.0, lots=dict(split=dict(n_split=n_split if w == 1 else 0,
                                                                                fees_per_fob=split_fpf)))
            D['run|%d|0|b0express' % w] = dict(score=1.0, lots=dict(split=dict(n_split=0, fees_per_fob=express_fpf)))
            D['run|%d|0|baseline' % w] = dict(score=1.0, customs=100.0, import_value=1e4)
        return D
    for fs, fe, st in ((0.012, 0.010, 'PASS'), (0.009, 0.010, 'FAIL'), (0.010, 0.010, 'PASS')):
        R = A.Report(D_with(fs, fe), [1, 2])
        A.r81(R)
        row = _row(R, 'R81')
        assert row['status'] == st and 'w1 2, w2 0' in row['measured'], (fs, fe)
    R = A.Report(D_with(0.009, 0.010, n_split=0), [1, 2])
    A.r81(R)
    assert _row(R, 'R81')['status'] == 'N/E' and 'split no parent order' in _row(R, 'R81')['note']


def test_r15_counts_days_before_t():
    """M3: the adsoff twin's frozen tail advertises, so R15 counts days < T (orders_preT / reported_preT)."""
    D = {'run|1|0|baseline': dict(score=1.0, orders=1500.0, reported_orders=120.0, orders_preT=1000.0,
                                  reported_preT=110.0),
         'run|1|0|adsoff': dict(score=1.0, orders=1200.0, orders_preT=900.0)}
    R = A.Report(D, [1])
    A.r15(R)
    assert _row(R, 'R15')['status'] == 'PASS' and '1.100' in _row(R, 'R15')['measured']     # 110 / (1000 - 900)
    for k in ('orders_preT', 'reported_preT'):
        D['run|1|0|baseline'].pop(k)
    D['run|1|0|adsoff'].pop('orders_preT')
    R = A.Report(D, [1])
    A.r15(R)
    assert _row(R, 'R15')['status'] == 'FAIL' and 'whole run' in _row(R, 'R15')['note']      # 120 / 300 = 0.4


def test_r80_floor_and_third_printed_separately():
    """M12: the floor check and the <= 1/3 verdict are printed separately; the row needs both."""
    D = _D_scores(1.0e5, [-10.0] * 12, 'haggle')
    for w in A.FAKE_WORLDS:
        D['run|%d|0|haggle' % w]['negotiation'] = dict(min_over_floor=0.971 if w == 1 else 1.02, refusal_share=0.1)
    R = A.Report(D, A.FAKE_WORLDS)
    A.r80(R)
    row = _row(R, 'R80')
    assert row['status'] == 'FAIL' and '11/12 worlds' in row['measured'] and '-> FAIL; <= 1/3 rule' in row['measured']
    assert row['measured'].count('-> PASS') == 1 and row['data']['floor'] is False and row['data']['third'] is True
    D['run|1|0|haggle']['negotiation']['min_over_floor'] = 1.01
    R = A.Report(D, A.FAKE_WORLDS)
    A.r80(R)
    assert _row(R, 'R80')['status'] == 'PASS'
