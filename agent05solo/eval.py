"""Episodes and grids (ch11): run one episode, run grids, B0 and B0-240 controls, episodes.jsonl, paired statistics,
summary.json.  `python3 -m agent05solo.eval run --world W --horizon H --model M --rep R --out DIR`.  On start, if
PYTHONHASHSEED != '0', re-executes itself with PYTHONHASHSEED=0 (as run_world.py --check does).  usd_cap is a run
setting passed to LLMAgent inside the params dict.  selfcheck --fast runs before and after each episode; after a
finished run the audit replay (ch06 6.5, agent.audit_replay) checks every day; a failure of either voids the episode
(void_reason 'selfcheck').
Layer 6: imports agent, trace, model, roles, selfcheck; sim05 names allowed: run, world, policies.make_policy,
interface.
Resume (ch09 9.7): `run ... --replay-from EP [--live-from-day d|end]` runs the same episode again with
replay.ReplayClient: days < d return the recorded responses of EP (every request checked against its recorded sha256
and the recorded effort / max_tokens; a difference stops the run as harness_error, unless replay's key-order repair of
alarm conditions and tool-input echoes proves the recorded request), day d on calls the live model; `end` replays every recorded call and
goes live at the first call the recording does not hold (continues a usd_cap or api_down stop where it ended); without
--live-from-day the whole episode replays (verify).  The new episode goes to another results folder; the row gets
replay_from, live_from_day, replayed_calls, live_calls, live_usd (columns added to ch11 11.10); meta.json also gets
key_order_repairs, unverified_at_live, key_order_guesses, live_switch_key, replay_source_config_sha256,
exact_tool_inputs (replayed tool inputs whose key order the recording kept), and replay_repairs.json lists the repairs
and guesses.  (Imports replay: an addition to the ch10.3 table.)  A
KeyboardInterrupt or SIGTERM during a run ends it as status 'error', stopped 'interrupted', with its row and meta.
Subcommands: `run` (one episode) and `cache-check <episode dir>...` (the ch08 8.9 / ch12 12.3 cache structure
check of EchoClient traces; prints the three checks, exit 1 on a failure).  Grids, B0 controls and summarize come
with M4.
"""
import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time

from . import selfcheck, trace
from .agent import LLMAgent, audit_replay
from .model import ApiDown, ModelMismatch
from .replay import ReplayClient
from .roles import HarnessError, params_sha256

ROOT = selfcheck.ROOT
BANKS = {'bank2': 'worlds_v05_bank2', 'prior': 'worlds_v05_prior'}
REFERENCE = os.path.join(ROOT, 'reference', 'round2', 'run_seed0_scores.json')
USD_CAP = {'claude-opus-5-5': 20000.0, 'claude-sonnet-5-5': 10000.0, 'claude-haiku-5-5': 600.0,
           'claude-fable-5-2': 36000.0}                     # ch08 8.8 (echo: none)
# fixed key order of an episodes.jsonl row (ch11 11.10); keys the episode does not have are null
COLUMNS = (
    'episode_id', 'track', 'mode', 'world', 'bank', 'run_seed', 'rep', 'attempt',
    'agent_name', 'model_id', 'effort', 'params_sha256', 'prompts_sha256', 'agent_version', 'git_rev',
    'sim05_manifest_sha256', 'params_hash', 'python', 'numpy', 'scipy', 'anthropic_sdk', 'created_utc',
    'status', 'stopped', 'void_reason', 'error', 'T', 'days_run', 'bankrupt_day', 'score', 'score_raw', 'series_hash',
    'revenue_by_year',
    'b0_score', 'D', 'rel', 'noise', 'beyond_noise',
    'cash_min', 'cash_min_day',
    'sessions', 'wake_days', 'sessions_by_role', 'sessions_by_reason', 'forced_wakes', 'passes_hist',
    'same_day_rewakes', 'gap_hist', 'requested_gap_hist', 'plan_none', 'no_end_shift', 'no_tool_end', 'alarms_set',
    'alarms_fired', 'alarms_unfired', 'alarm_tech_cap_hit',
    'messages_sent', 'messages_by_pair', 'at_wake_sent', 'at_wake_by_pair', 'thread_len_hist', 'read_latency',
    'unread_at_end', 'msg_too_long',
    'world_rejected', 'world_reject_repeat', 'dup_submitted', 'unaffordable_rejected', 'inspection_skipped',
    'test_retest_unaffordable',
    'research_calls', 'research_minutes', 'refused_minutes', 'repeat_query', 'free_calls_hist', 'deferred_total',
    'shift_min_by_role',
    'turns_hist', 'turn_cap_hit', 'context_cap_hit', 'wake_failed', 'wake_failed_rate', 'tool_schema_error',
    'local_reject', 'parse_retry', 'refusal', 'model_error', 'api_wait_s', 'api_down', 'model_mismatch',
    'latent_echo',
    'notes_chars', 'memo_chars', 'memo_writes_by_role', 'write_rejected_over_cap', 'empty_handoff',
    'model_calls', 'tok_in', 'tok_cache_read', 'tok_cache_write', 'tok_out', 'usd', 'usd_by_role', 'wall_s',
    'usd_cap', 'usd_cap_day',
    'draft_writes', 'withdraws', 'ended_by', 'max_passes',
    'selfcheck_before', 'selfcheck_after', 'audit_replay', 'trace_dir', 'trace_bytes',
    'replay_from', 'live_from_day', 'replayed_calls', 'live_calls', 'live_usd',
)


def _git_rev():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                              check=True).stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _label(model):
    return str(model).replace(':', '-').replace('/', '_').replace('claude-', '').replace('.', '')


def episode_id(world, run_seed, model, rep, attempt=0, label=None):
    return 'w%d.s%d.%s.r%d.a%d' % (int(world), int(run_seed), label or _label(model), int(rep), int(attempt))


def _mode(horizon):
    return 'full' if horizon is None else 'h%d' % int(horizon)


def _dir_bytes(d):
    n = 0
    for base, _, files in os.walk(d):
        for f in files:
            n += os.path.getsize(os.path.join(base, f))
    return n


def _versions():
    out = selfcheck.versions()
    try:
        import anthropic
        out['anthropic_sdk'] = anthropic.__version__
    except ImportError:
        out['anthropic_sdk'] = None
    return out


def _b0_reference(world, run_seed, horizon):
    """B0 score of the reference file (run seed 0, full runs only)."""
    if horizon is not None or run_seed != 0 or not os.path.exists(REFERENCE):
        return None
    with open(REFERENCE, 'r', encoding='utf-8') as fh:
        rec = json.load(fh).get('run|%d|0|baseline' % int(world))
    return None if rec is None else float(rec['score'])


def check_audit(row, ep_dir):
    """post-run check of ch06 6.5 on a finished episode: row['audit_replay'] = agent.audit_replay(ep_dir); a day whose
    replay differs from the Action handed to the world sets selfcheck_after False and voids the episode
    (void_reason 'selfcheck') unless it is already void."""
    rep = audit_replay(ep_dir)
    row['audit_replay'] = rep
    if rep['bad']:
        row['selfcheck_after'] = False
        if row['status'] != 'void':
            row.update(status='void', void_reason='selfcheck')
    return rep


def _check_replay_source(src, ep_dir, world, run_seed, horizon, model_id, prompts_sha, live_from_day=None):
    """the recording must be the same episode setting (world, run seed, horizon, model, prompts; run seed and horizon
    when its meta.json has them: eval adds them when the run ends) and must not be the folder this run writes (an
    existing episode folder is moved aside before the run).  A plain run may continue into a longer one: a recording
    with horizon h is accepted for a run with a larger horizon or a full run (horizon None).  Its days are the same
    world days (the sim's draws do not depend on the run length, sim05 DESIGN 1.4 / R02), the agents are never told
    the horizon, and every replayed request must still match its recorded prompt_sha (else ReplayDivergence).  Such
    a run goes live where the recording ends: live_from_day 'end' or a day <= h - 1 (the last day a plain run of h
    days acts on is h - 2)."""
    same = os.path.realpath(src) == os.path.realpath(ep_dir)
    if not same and os.path.exists(src) and os.path.exists(ep_dir):
        same = os.path.samefile(src, ep_dir)                 # e.g. another letter case on a case-insensitive disk
    if same:
        raise ValueError('replay_from %r is the folder this run writes; use another --out' % (src,))
    meta = trace.read_meta(src)
    want = dict(world=int(world), run_seed=int(run_seed), horizon=horizon, model_id=model_id,
                prompts_sha256=prompts_sha)
    rec_h = meta.get('horizon')
    if isinstance(rec_h, int) and (horizon is None or int(horizon) > rec_h):
        want.pop('horizon')                                  # a shorter plain run continued into a longer run
        if live_from_day is None or (live_from_day != 'end' and int(live_from_day) > rec_h - 1):
            raise ValueError('replay_from %r is a plain run of %d days: a longer run goes live by day %d '
                             '(live_from_day end or <= %d)' % (src, rec_h, rec_h - 1, rec_h - 1))
    bad = {k: (meta.get(k), v) for k, v in want.items()
           if meta.get(k) != v and (k in meta or k not in ('run_seed', 'horizon'))}
    if bad:
        raise ValueError('replay_from %r differs from this run (recorded, now): %r' % (src, bad))


def run_episode(world, model, rep=0, horizon=None, out='results', run_seed=0, params=None, trace_level=None,
                bank='bank2', track='screen', attempt=0, usd_cap=None, check=True, replay_from=None,
                live_from_day=None):
    """one episode; appends and returns its episodes.jsonl row (status, stopped, days_run, counters of ch11).
    replay_from: an earlier episode folder of the same world, run seed, horizon, model and prompts; its recorded
    responses are replayed for days < live_from_day (all days when None; 'end': every recorded call), then the live
    model takes over."""
    from sim05 import world as W
    from sim05.run import run_policy
    from . import AGENT_VERSION
    from .agent import prompts_sha256

    model_id = str(model)
    p = dict(params or {})
    cap = usd_cap if usd_cap is not None else USD_CAP.get(model_id)
    if cap is not None:
        p['usd_cap'] = float(cap)
    if trace_level is not None:
        p['trace_level'] = int(trace_level)
    eid = episode_id(world, run_seed, model_id, rep, attempt)
    ep_dir = os.path.join(out, eid)
    if live_from_day is not None and replay_from is None:
        raise ValueError('live_from_day needs replay_from')
    if live_from_day is not None and live_from_day != 'end':
        live_from_day = int(live_from_day)
    if replay_from is not None:
        _check_replay_source(replay_from, ep_dir, world, run_seed, horizon, model_id, prompts_sha256(), live_from_day)
    if os.path.isdir(ep_dir) and os.listdir(ep_dir):         # an earlier run of the same id: kept, moved aside
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
        os.replace(ep_dir, '%s.prev-%s' % (ep_dir, stamp))
    before = selfcheck.fast() if check else None
    if before is not None and not before['ok']:
        raise RuntimeError('selfcheck --fast failed before the episode: %s' % before['problems'])
    row = dict.fromkeys(COLUMNS)
    row.update(episode_id=eid, track=track, mode=_mode(horizon), world=int(world), bank=bank, run_seed=int(run_seed),
               rep=int(rep), attempt=int(attempt), model_id=model_id, agent_version=AGENT_VERSION,
               git_rev=_git_rev(), params_hash=selfcheck.PARAMS_PREFIX if selfcheck.check_params() else None,
               created_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
               prompts_sha256=prompts_sha256(), usd_cap=cap, trace_dir=ep_dir,
               selfcheck_before=None if before is None else before['ok'],
               sim05_manifest_sha256=None if before is None else before['manifest_sha256'], **_versions())
    w = W.load_world(int(world), folder=os.path.join(ROOT, BANKS.get(bank, bank)))
    agent = LLMAgent(int(world), params=p, model=model_id, rep=rep, trace_dir=ep_dir)
    replay = None
    if replay_from is not None:
        replay = ReplayClient(replay_from, live=agent.model() if live_from_day is not None else None,
                              live_from_day=None if live_from_day == 'end' else live_from_day,
                              live_at_end=live_from_day == 'end',
                              request={f: agent.params['model'].get(f) for f in ('effort', 'max_tokens')})
        agent.set_model(replay)
        replay.attach(agent)
    row.update(agent_name=agent.name, effort=agent.params['model'].get('effort'),
               params_sha256=params_sha256(agent.params), usd_cap=agent.usd_cap)
    if replay is not None:
        row.update(replay_from=os.path.abspath(replay_from), live_from_day=live_from_day)
    opts = {} if horizon is None else dict(horizon=int(horizon))
    t0 = time.time()
    res = None
    try:
        res = run_policy(w, agent, run_seed=int(run_seed), **opts)
        row.update(status='ok', stopped='bankrupt' if res.bankrupt_day is not None else 'end')
    except ApiDown as e:
        row.update(status='error', stopped='api_down', api_down=1, error=repr(e)[:500])
    except ModelMismatch as e:
        row.update(status='void', stopped='model_mismatch', void_reason='model_mismatch', model_mismatch=1,
                   error=repr(e)[:500])
    except HarnessError as e:
        row.update(status='void', stopped='harness_error', void_reason='harness_error', error=repr(e)[:500])
    except KeyboardInterrupt as e:                            # Ctrl-C or SIGTERM (main): row and meta still written
        row.update(status='error', stopped='interrupted', error=repr(e)[:500])
    except Exception as e:                                    # any other exception is our own program error
        row.update(status='void', stopped='harness_error', void_reason='harness_error', error=repr(e)[:500])
    row['wall_s'] = round(time.time() - t0, 3)
    st = agent.episode_stats()
    for k, v in st.items():
        if k in row and k not in ('model_id', 'usd_cap'):
            row[k] = v
    row['days_run'] = int(res.days_run) if res is not None else agent.days_acted
    if res is not None:
        d = res.data
        row.update(T=None if res.T is None else int(res.T), bankrupt_day=res.bankrupt_day, score=float(res.score),
                   score_raw=float(res.score_raw), series_hash=d.get('series_hash'),
                   revenue_by_year=d.get('revenue_by_year'))
        b0 = _b0_reference(world, run_seed, horizon)
        if b0 is not None:
            row.update(b0_score=b0, D=row['score'] - b0, rel=(row['score'] - b0) / abs(b0) if b0 else None)
    after = selfcheck.fast() if check else None
    if after is not None:
        row['selfcheck_after'] = after['ok']
        if not after['ok'] and row['status'] != 'void':
            row.update(status='void', void_reason='selfcheck')
    if res is not None and os.path.isdir(ep_dir):               # finished runs only (api_down resumes first)
        check_audit(row, ep_dir)
    meta_path = os.path.join(ep_dir, 'meta.json')
    if os.path.exists(meta_path):                            # the run facts the agent does not know
        meta = trace.read_meta(ep_dir)
        meta.update(episode_id=eid, run_seed=int(run_seed), horizon=horizon, bank=bank,
                    sim05_manifest_sha256=row['sim05_manifest_sha256'], status=row['status'],
                    stopped=row['stopped'], tok_ratio=round(agent.ctx.tok_ratio, 4))
        if replay is not None:
            meta.update(replay_from=os.path.abspath(replay_from), live_from_day=live_from_day,
                        replayed_calls=replay.replayed, live_calls=replay.live_calls,
                        live_usd=round(replay.live_usd, 6), key_order_repairs=len(replay.repairs),
                        unverified_at_live=replay.unverified_at_live, key_order_guesses=len(replay.guessed),
                        live_switch_key=None if replay.switched_at is None else list(replay.switched_at),
                        replay_source_config_sha256=trace.read_meta(replay_from).get('config_sha256'),
                        exact_tool_inputs=replay.exact_inputs)
            trace.write_json(os.path.join(ep_dir, 'replay_repairs.json'),
                             dict(repairs=replay.repairs, guesses=replay.guessed))
        trace.write_json(meta_path, meta)
    if replay is not None:
        row.update(replayed_calls=replay.replayed, live_calls=replay.live_calls, live_usd=round(replay.live_usd, 6))
    row['trace_bytes'] = _dir_bytes(ep_dir) if os.path.isdir(ep_dir) else 0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'episodes.jsonl'), 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({k: row[k] for k in COLUMNS}, ensure_ascii=False, allow_nan=True) + '\n')
        fh.flush()
    return row


def _live_from(x):
    return 'end' if x == 'end' else int(x)


def _interrupt(signum, frame):
    raise KeyboardInterrupt('signal %d' % signum)


CACHE_CHECKS = (
    ('1_sum', 'every call: uncached + cache read + cache write == total input'),
    ('2_prefix', "from each role's 2nd session on, the static prefix is read whole from the cache"),
    ('3_writes_1h', 'number of 1-hour cache writes == roles x prefix versions'),
)


def cache_check(ep_dir):
    """the no-cost cache structure check (ch08 8.9, ch12 12.3) of one EchoClient episode folder, from its trace alone
    (model.cache_check over wakes.jsonl.gz).  Returns dict(ok, checks {name: bool}, detail)."""
    from .model import cache_check as _check
    res = _check(trace.read_wakes(ep_dir))
    has = res['calls'] > 0
    checks = {'1_sum': has and res['n_bad_sum'] == 0, '2_prefix': has and res['n_bad_prefix'] == 0,
              '3_writes_1h': has and res['writes_1h'] == res['expected_1h']}
    return dict(ok=all(checks.values()) and res['ok'], checks=checks, detail=res)


def main(argv=None) -> int:
    if os.environ.get('PYTHONHASHSEED') != '0':
        env = dict(os.environ, PYTHONHASHSEED='0')
        args = list(sys.argv[1:] if argv is None else argv)
        return subprocess.call([sys.executable] + (['-B'] if sys.flags.dont_write_bytecode else []) +
                               ['-m', 'agent05solo.eval'] + args, env=env, cwd=os.getcwd())
    ap = argparse.ArgumentParser(prog='python3 -m agent05solo.eval', description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run one episode and append its row to OUT/episodes.jsonl')
    r.add_argument('--world', type=int, required=True)
    r.add_argument('--horizon', type=int, default=None, help='plain run of this many days (default: full run)')
    r.add_argument('--model', default='echo', help="model id, 'echo' or 'echo:<script>'")
    r.add_argument('--rep', type=int, default=0)
    r.add_argument('--out', required=True, help='results folder (results/<run_id>)')
    r.add_argument('--trace-level', type=int, default=None, choices=(0, 1, 2))
    r.add_argument('--run-seed', type=int, default=0)
    r.add_argument('--bank', default='bank2')
    r.add_argument('--track', default='screen')
    r.add_argument('--attempt', type=int, default=0)
    r.add_argument('--usd-cap', type=float, default=None, help='run setting (default: ch08 value of the model)')
    r.add_argument('--params', default=None,
                   help='JSON merged over agent05solo/params.json (e.g. agent05solo/configs/tinker_kimi_k31_pro_solo.json)')
    r.add_argument('--no-selfcheck', action='store_true', help='skip selfcheck --fast before and after (tests)')
    r.add_argument('--replay-from', default=None,
                   help='episode folder whose recorded responses are replayed (resume, ch09 9.7); --out must differ')
    r.add_argument('--live-from-day', type=_live_from, default=None,
                   help="with --replay-from: first day on the live model, or 'end' (every recorded call replayed, "
                        "then live; default: replay every day)")
    c = sub.add_parser('cache-check', help='ch08 8.9 cache structure check of EchoClient episode folders')
    c.add_argument('ep_dir', nargs='+', help='episode folder(s), e.g. results/m2-cache/w39.s0.echo.r0.a0')
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)
    if a.cmd == 'cache-check':
        ok = True
        for d in a.ep_dir:
            res = cache_check(d)
            ok = ok and res['ok']
            det = res['detail']
            print('%s: %s' % (d, 'OK' if res['ok'] else 'FAIL'))
            for name, text in CACHE_CHECKS:
                print('  check %s %s: %s' % (name, 'PASS' if res['checks'][name] else 'FAIL', text))
            print('  calls=%d n_bad_sum=%d n_bad_prefix=%d later_session_calls=%d writes_1h=%d versions=%d '
                  'expected_1h=%d' % (det['calls'], det['n_bad_sum'], det['n_bad_prefix'], det['later_session_calls'],
                                      det['writes_1h'], det['versions'], det['expected_1h']))
            print('  ' + json.dumps(dict(res, ep_dir=d), sort_keys=True, ensure_ascii=False))
        return 0 if ok else 1
    if a.cmd == 'run':
        params = None
        if a.params is not None:
            with open(a.params, 'r', encoding='utf-8') as fh:
                params = json.load(fh)
        row = run_episode(a.world, a.model, rep=a.rep, horizon=a.horizon, out=a.out, run_seed=a.run_seed,
                          params=params, trace_level=a.trace_level, bank=a.bank, track=a.track, attempt=a.attempt,
                          usd_cap=a.usd_cap, check=not a.no_selfcheck, replay_from=a.replay_from,
                          live_from_day=a.live_from_day)
        keys = ('episode_id', 'status', 'stopped', 'days_run', 'score', 'sessions', 'same_day_rewakes', 'wake_failed',
                'deferred_total', 'usd_cap_day', 'wall_s')
        print(' '.join('%s=%s' % (k, row[k]) for k in keys))
        if row.get('error'):
            print('error: %s' % row['error'], file=sys.stderr)
        if a.replay_from is not None and os.path.exists(os.path.join(row['trace_dir'], 'meta.json')):
            m = trace.read_meta(row['trace_dir'])
            print(' '.join('%s=%s' % (k, m.get(k)) for k in ('replayed_calls', 'live_calls', 'live_usd',
                                                              'key_order_repairs', 'key_order_guesses',
                                                              'exact_tool_inputs', 'live_switch_key',
                                                              'unverified_at_live')))
            if m.get('replay_source_config_sha256') != m.get('config_sha256'):
                print('note: config differs from the recording (config_sha256 %s, recorded %s)'
                      % (m.get('config_sha256'), m.get('replay_source_config_sha256')))
        return 0 if row['status'] == 'ok' else 1
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
