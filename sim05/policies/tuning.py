"""sim05.policies.tuning -- freeze the s9.3 / s9.5 constants on prior worlds before the round (owner WP6).
Interfaces frozen (rev 2).

    python3 -m sim05.policies.tuning --worlds 901-903 --procs 9

rev 2 (critique 12, D89): s9.5 says ALL its numeric constants are starting values to tune with alpha_BS, z_A, z_B.
Tuned here (8): the constants of GRID, by ONE pass of coordinate descent in ORDER, starting from the spec values; each step
evaluates the two alternatives with the current best values of the others on worlds 901-903 x run seeds 0-1 (common random
numbers: same seeds, same worlds) and moves when the mean paired score gain over the 6 (world, seed) pairs is > 0; the
paired s.e. of each step is reported.  Kept at the s9.5 starting values (decision D89): n_subs 3, n_templates 4, add_day
180, add_cash_share 0.5, add_templates 4, review_days 28, promise 5, ad_min $50, cr_default 2 %, cr_min_clicks 200,
inspection 2 / 2, sba_day 60, sba_cash $100k, bond 6, sample_wait 21, n_quotes 3 (structural or low-leverage constants).
Pure-channel comparators: z_A over SPEC alldirect_z_grid for allA, z_B over allwholesale_z_grid for allB, same 6 pairs,
argmax of the mean score.  Writes sim05/policy_params.json {'chosen': {...}, 'table': [...], 'source': ...}.
Never run on acceptance worlds: world seeds < 900 are refused (since v0.6 the acceptance banks are worlds_v05 1-37 and
worlds_v05_bank2 38+); prior worlds load from checks/worlds_v05_prior.  Cost: 2 x 8 x 6 + 6 = 102 baseline runs + (8 + 6)
x 6 = 84 comparator runs.

v0.6 (finalize_eplus T1, D150): the 8 D89 constants are FROZEN by the user (E+ re-tune, sim05/policy_params.json
'chosen'); tune_comparators() re-tunes only the pure-channel comparators allA / allB under the v0.6 defaults on the prior
worlds 901 / 903 / 906 x seeds 0-1 (84 runs) and writes back only 'comparators' + comparators_regime 'v0.6' /
comparators_source / comparators_n_runs / comparators_seconds:
    python3 -m sim05.policies.tuning --comparators-only --worlds 901,903,906 --seeds 0-1 --procs 4

Implementation (WP6): `tune(..., runner=None)`; the default runner evaluates one (world seed, run seed, kind, params) job
in a fresh process (Pool(maxtasksperchild=1), PYTHONHASHSEED=0, D97) with world.load_world + run.run_policy and returns
Result.score; a custom runner (tests) maps the same arguments to a score.  Every step's alternatives are evaluated in one
parallel batch.  When two alternatives both gain, the larger mean gain moves.  write_start_params() writes the
untuned file (starting values, tuned = False) used until the real tuning has run.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from ..constants import SPEC

MODULE_INVENTED = {
    'tune_tie_rule': ('the alternative with the larger mean paired gain moves (only if > 0)', 'D89 "moves when > 0" with '
                      'two alternatives'),
    'tune_comparator_base': ('allA / allB use the chosen baseline constants of the coordinate pass', 's14 note silent'),
}
MODULE_NOT_IMPLEMENTED = []
MODULE_SPEC_NOTES = [
    'D89: policy_params.json in this build holds the s9.5 STARTING values with tuned = false; the coordinate-descent '
    'pass needs the prior worlds 901-903 and run.run_policy (WP5, WP7) and is run before the acceptance round.',
]

GRID = dict(ad_day0=(100.0, 150.0, 250.0), bid_mult=(1.5, 2.0, 3.0), ad_rev_share=(0.05, 0.08, 0.12),
            cand_ratio=(1.8, 2.2, 2.6), price_floor_mult=(1.2, 1.35, 1.5), alpha_BS=(0.6, 0.8, 1.0),
            z_A=(0.5, 1.0, 2.0), z_B=(1.0, 2.0, 3.0))
ORDER = ('ad_day0', 'bid_mult', 'ad_rev_share', 'cand_ratio', 'price_floor_mult', 'alpha_BS', 'z_A', 'z_B')
START = dict(ad_day0=150.0, bid_mult=2.0, ad_rev_share=0.08, cand_ratio=2.2, price_floor_mult=1.35, alpha_BS=0.8,
             z_A=1.0, z_B=2.0)
SEEDS = (0, 1)
WORLDS = (901, 902, 903)

OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'policy_params.json')
PRIOR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'worlds_v05_prior')
COMPARATORS = (('allA', 'z_A', 'alldirect_z_grid'), ('allB', 'z_B', 'allwholesale_z_grid'))


def _run_job(job):
    """one tuning run in a fresh process: job = (world_seed, run_seed, kind, params) -> (job, score, seconds)."""
    os.environ.setdefault('PYTHONHASHSEED', '0')
    t0 = time.time()
    w_seed, r_seed, kind, params = job
    from .. import world as W
    from .. import run as RN
    from .baseline import RuleBaseline
    wd = W.load_world(int(w_seed), PRIOR_DIR if int(w_seed) >= 900 else None)
    params = dict(params)
    if kind == 'baseline':
        pol = RuleBaseline(wd, params=params)
    elif kind == 'allA':
        pol = RuleBaseline(wd, params=params, channel='A', overrides=dict(z_A=params['z_A']))
    elif kind == 'allB':
        pol = RuleBaseline(wd, params=params, channel='B', overrides=dict(z_B=params['z_B']))
    else:
        raise ValueError(kind)
    res = RN.run_policy(wd, pol, run_seed=int(r_seed))
    return job, float(res.score), time.time() - t0


def _pool_runner(procs):
    def run(jobs):
        os.environ['PYTHONHASHSEED'] = '0'
        if procs <= 1:
            return [_run_job(j) for j in jobs]
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(procs, maxtasksperchild=1) as pool:
            return pool.map(_run_job, jobs, chunksize=1)
    return run


def _freeze(params):
    return tuple(sorted((k, float(v)) for k, v in params.items()))


def _paired(gains):
    g = np.asarray(gains, float)
    n = len(g)
    se = float(g.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
    return float(g.mean()), se


def tune(worlds=WORLDS, seeds=SEEDS, procs=9, out=None, runner=None, write=True, log=print):
    """D89 coordinate descent; returns the policy_params dict (and writes it to `out` / sim05/policy_params.json).

    runner(jobs) -> [(job, score, seconds)] with job = (world_seed, run_seed, kind, params_tuple_dict)."""
    run = runner or _pool_runner(procs)
    pairs = [(int(w), int(s)) for w in worlds for s in seeds]
    cache = {}
    n_runs = [0]

    def evaluate(kind, plist):
        jobs, keys = [], []
        for params in plist:
            for w, s in pairs:
                k = (kind, _freeze(params), w, s)
                if k not in cache and k not in keys:
                    keys.append(k)
                    jobs.append((w, s, kind, dict(params)))
        if jobs:
            for job, score, sec in run(jobs):
                w, s, kd, pr = job
                cache[(kd, _freeze(pr), int(w), int(s))] = float(score)
                n_runs[0] += 1
        return [np.array([cache[(kind, _freeze(p), w, s)] for w, s in pairs]) for p in plist]

    cur = dict(START)
    t0 = time.time()
    base = evaluate('baseline', [cur])[0]
    table = [dict(step='start', params=dict(cur), mean_score=float(base.mean()), scores=base.tolist())]
    for key in ORDER:
        alts = [v for v in GRID[key] if abs(v - cur[key]) > 1e-12]
        plist = [dict(cur, **{key: v}) for v in alts]
        res = evaluate('baseline', plist)
        best = None
        rows = []
        for v, sc in zip(alts, res):
            mg, se = _paired(sc - base)
            rows.append(dict(value=v, mean_gain=mg, se=se, mean_score=float(sc.mean()), scores=sc.tolist()))
            if mg > 0 and (best is None or mg > best[1]):
                best = (v, mg, sc)
        moved = best is not None
        if moved:
            cur[key] = best[0]
            base = best[2]
        table.append(dict(step=key, kept=not moved, chosen=cur[key], alternatives=rows))
        if log:
            log('tune %-16s -> %s  (%s)' % (key, cur[key], ', '.join('%s: %+.0f +- %.0f' % (r['value'], r['mean_gain'],
                                                                                         r['se']) for r in rows)))
    comps = {}
    for kind, zkey, grid in (('allA', 'z_A', SPEC['alldirect_z_grid']), ('allB', 'z_B', SPEC['allwholesale_z_grid'])):
        plist = [dict(cur, **{zkey: float(z)}) for z in grid]
        res = evaluate(kind, plist)
        means = [float(r.mean()) for r in res]
        i = int(np.argmax(means))
        comps[kind] = {zkey: float(grid[i]), 'table': [dict(z=float(z), mean_score=m, scores=r.tolist())
                                                       for z, m, r in zip(grid, means, res)]}
    js = dict(chosen=cur, start=dict(START), table=table, comparators=comps, worlds=list(worlds), seeds=list(seeds),
              n_runs=n_runs[0], seconds=time.time() - t0, tuned=True,
              source='sim05.policies.tuning.tune on prior worlds %s x seeds %s (D89)' % (list(worlds), list(seeds)),
              kept_at_start=['n_subs', 'n_templates', 'add_day', 'add_cash_share', 'add_templates', 'review_days',
                             'promise_days', 'ad_min', 'cr_default', 'cr_min_clicks', 'inspect_first_lots',
                             'inspect_clear_lots', 'sba_day', 'sba_cash', 'bond_formal_n', 'sample_wait_max',
                             'n_quotes'])
    if write:
        with open(out or OUT_PATH, 'w') as f:
            json.dump(js, f, indent=1, sort_keys=True)
    return js


def tune_comparators(worlds=(901, 903, 906), seeds=(0, 1), procs=4, path=None, runner=None, log=print):
    """T1 (finalize_eplus, D150): re-tune the pure-channel comparators under the current defaults (v0.6) with the
    frozen D89 constants of `path` (default sim05/policy_params.json 'chosen'): allA over SPEC alldirect_z_grid, allB
    over allwholesale_z_grid on the (world, seed) pairs, argmax of the mean score -- the comparator part of tune(),
    all 84 jobs in one batch (<= 4 processes).  Writes back ONLY 'comparators' (same layout) and comparators_regime
    'v0.6', comparators_source, comparators_n_runs, comparators_seconds; chosen / table / start / tuned / source /
    regime are not touched.  Returns the written dict."""
    path = path or OUT_PATH
    with open(path) as f:
        js = json.load(f)
    cur = {k: float(js['chosen'][k]) for k in ORDER}
    run = runner or _pool_runner(max(1, min(int(procs), 9)))     # <= 9 processes (4 while bank 2 was building)
    pairs = [(int(w), int(s)) for w in worlds for s in seeds]
    t0 = time.time()
    plists, jobs = {}, []
    for kind, zkey, gname in COMPARATORS:
        plists[kind] = [dict(cur, **{zkey: float(z)}) for z in SPEC[gname]]
        for p in plists[kind]:
            for w, s in pairs:
                jobs.append((w, s, kind, dict(p)))
    sc = {}
    n_runs = 0
    for job, score, sec in run(jobs):
        w, s, kd, pr = job
        sc[(kd, _freeze(pr), int(w), int(s))] = float(score)
        n_runs += 1
    comps = {}
    for kind, zkey, gname in COMPARATORS:
        grid = SPEC[gname]
        res = [np.array([sc[(kind, _freeze(p), w, s)] for w, s in pairs]) for p in plists[kind]]
        means = [float(r.mean()) for r in res]
        i = int(np.argmax(means))
        comps[kind] = {zkey: float(grid[i]), 'table': [dict(z=float(z), mean_score=m, scores=r.tolist())
                                                       for z, m, r in zip(grid, means, res)]}
        if log:
            log('tune_comparators %s -> %s = %s  (%s)' % (kind, zkey, grid[i], ', '.join(
                '%s: %.0f' % (z, m) for z, m in zip(grid, means))))
    js['comparators'] = comps
    js['comparators_regime'] = 'v0.6'
    js['comparators_source'] = ('sim05.policies.tuning.tune_comparators on prior worlds %s x seeds %s under the v0.6 '
                                'defaults (D150), %s' % (list(worlds), list(seeds), time.strftime('%Y-%m-%d')))
    js['comparators_n_runs'] = n_runs
    js['comparators_seconds'] = time.time() - t0
    with open(path, 'w') as f:
        json.dump(js, f, indent=1, sort_keys=True)
    return js


def write_start_params(out=None):
    """the untuned policy_params.json: s9.5 starting values, tuned = False (D89 runs later on worlds 901-903)."""
    js = dict(chosen=dict(START), start=dict(START), table=[],
              comparators=dict(allA=dict(z_A=START['z_A'], table=[]), allB=dict(z_B=START['z_B'], table=[])),
              worlds=list(WORLDS), seeds=list(SEEDS), n_runs=0, tuned=False,
              source='s9.5 / s9.3 starting values (UNTUNED: sim05.policies.tuning has not been run on worlds 901-903)',
              note='alpha_BS start = 0.8 (middle of the s9.3 range [0.6, 1.0]); z_A 1.0, z_B 2.0 (tuning.START); the '
                   'comparators allA / allB use z_A / z_B of START until tuned')
    with open(out or OUT_PATH, 'w') as f:
        json.dump(js, f, indent=1, sort_keys=True)
    return js


def _range(s):
    out = []
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return tuple(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description='D89 tuning of the s9.5 rule baseline on prior worlds')
    ap.add_argument('--worlds', default='901,903,906')
    ap.add_argument('--seeds', default='0-1')
    ap.add_argument('--procs', type=int, default=9)
    ap.add_argument('--out', default=None)
    ap.add_argument('--write-start', action='store_true', help='only write the untuned starting values')
    ap.add_argument('--comparators-only', action='store_true',
                    help='T1 (D150): re-tune only allA / allB under the current defaults (<= 4 processes); writes the '
                         'comparators block of --out (default sim05/policy_params.json)')
    a = ap.parse_args(argv)
    if a.write_start:
        js = write_start_params(a.out)
    else:
        ws = _range(a.worlds)
        if any(w < 900 for w in ws):
            raise SystemExit('never tune on acceptance worlds: world seeds < 900 are refused (D89; acceptance banks '
                             'worlds_v05 1-37 and worlds_v05_bank2 38+)')
        if a.comparators_only:
            js = tune_comparators(ws, _range(a.seeds), min(int(a.procs), 4), a.out)
            print(json.dumps(dict(comparators={k: {kk: vv for kk, vv in v.items() if kk != 'table'}
                                               for k, v in js['comparators'].items()},
                                  comparators_regime=js['comparators_regime']), sort_keys=True))
            return
        js = tune(ws, _range(a.seeds), a.procs, a.out)
    print(json.dumps(dict(chosen=js['chosen'], tuned=js['tuned']), sort_keys=True))


if __name__ == '__main__':
    main()
