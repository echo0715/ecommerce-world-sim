"""Run one policy on one world and (optionally) compare with the frozen round-2 acceptance record.

    python3 run_world.py --list                                   # worlds in the two banks, and policy names
    python3 run_world.py --world 39                               # rule baseline B0, run seed 0, round-2 bank
    python3 run_world.py --world 39 --policy cheap5 --seed 1
    python3 run_world.py --world 906 --bank prior                 # a tuning (prior) world
    python3 run_world.py --world 39 --check                       # same run as accept_v05 and compare with reference/
    python3 run_world.py --world 39 --policy swB --shock --check  # tariff +20 points from day 540 ('+shock' records)
    python3 run_world.py --world 39 --horizon 60 --agent agent05/params.json --agent-model echo

This is a thin wrapper around sim05.run (it does not change the simulator).  Set PYTHONHASHSEED=0 for runs that must
match the reference records bit for bit (the wrapper re-executes itself with it when --check is given).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BANKS = {'bank2': os.path.join(HERE, 'worlds_v05_bank2'), 'prior': os.path.join(HERE, 'worlds_v05_prior')}
REFERENCE = os.path.join(HERE, 'reference', 'round2', 'run_seed0_scores.json')


def bank_folder(name):
    return BANKS.get(name) or os.path.abspath(name)


def accepted(folder):
    with open(os.path.join(folder, 'manifest.json')) as f:
        return sorted(int(x) for x in json.load(f)['accepted'])


def list_all():
    sys.path.insert(0, HERE)
    from sim05.policies import strategies
    for name, folder in BANKS.items():
        print('%-6s %s: worlds %s' % (name, os.path.relpath(folder, HERE), accepted(folder)))
    print('policies: baseline, do_nothing, ' + ', '.join(sorted(strategies.STRATEGY_TABLE)))
    print('agent05: --agent agent05/params.json --agent-model echo|<model id> [--agent-rep R] [--trace DIR]')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--list', action='store_true', help='list worlds and policies, then exit')
    ap.add_argument('--world', type=int, help='world seed (bank2: 39 40 41 42 44 49 52 53 56 58 61 63; prior: 901 903 906)')
    ap.add_argument('--bank', default='bank2', help="'bank2' (default), 'prior', or a folder")
    ap.add_argument('--policy', default='baseline')
    ap.add_argument('--seed', type=int, default=0, help='run seed (the world stays the same)')
    ap.add_argument('--fixed-T', type=int, default=None, help='scoring day T instead of the random draw')
    ap.add_argument('--horizon', type=int, default=None, help='plain run of this many days, no frozen tail')
    ap.add_argument('--shock', action='store_true', help='tariff +20 points on every HTS line from day 540 '
                                                         "(accept_v05 '+shock' variant)")
    ap.add_argument('--check', action='store_true',
                    help='run exactly as accept_v05 does and compare score and series hash with reference/round2')
    ap.add_argument('--json', default=None, help='write the full result here')
    ap.add_argument('--agent', default=None, help='agent05 params json; given = run agent05.LLMAgent instead of --policy')
    ap.add_argument('--agent-model', default=None, help="model id (e.g. claude-opus-5-5), or 'echo' (offline)")
    ap.add_argument('--agent-rep', type=int, default=0, help='repetition index of the LLM run (the world stays the same)')
    ap.add_argument('--trace', default=None, help='agent05 trace folder')
    a = ap.parse_args(argv)
    if a.list:
        list_all()
        return 0
    if a.world is None:
        ap.error('--world is required (or --list)')
    if a.agent is not None and a.check:
        ap.error('--agent cannot be combined with --check (reference/round2 holds scripted policies only)')
    if a.agent is not None and os.environ.get('PYTHONHASHSEED') != '0':
        env = dict(os.environ, PYTHONHASHSEED='0')
        return subprocess.call([sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:] if argv is None else argv),
                               env=env)
    if a.check and os.environ.get('PYTHONHASHSEED') != '0':
        env = dict(os.environ, PYTHONHASHSEED='0')
        return subprocess.call([sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:] if argv is None else argv),
                               env=env)

    sys.path.insert(0, HERE)
    from sim05 import run as RUN
    from sim05 import world as W
    from sim05.policies import make_policy

    folder = bank_folder(a.bank)
    world = W.load_world(a.world, folder=folder)
    kw = {}
    options = {}
    if a.check:
        # the accept_v05 _job_run setup for plain policies (hooks are read-only measurements and are left out)
        options['record_daily'] = True
        if a.policy in ('lastday', 'hike05', 'hike10', 'adsend', 'burn_tail'):    # accept_v05.T_PROBES: told T
            kw['T'] = RUN.draw_T(world, a.seed)
            options['probe'] = dict(T=kw['T'])
    if a.policy == 'swB':
        kw['shock_day'] = 540                                                    # accept_v05.SHOCK_DAY
    if a.shock:
        options['tariff_step'] = (540, 0.20)                                     # accept_v05.parse_variant '+shock'
    if a.fixed_T is not None:
        options['fixed_T'] = a.fixed_T
    if a.horizon is not None:
        options['horizon'] = a.horizon
    if a.agent is not None:
        from agent05 import LLMAgent
        pol = LLMAgent(world.seed, params=a.agent, model=a.agent_model, rep=a.agent_rep, trace_dir=a.trace)
    else:
        pol = make_policy(a.policy, world, **kw)
    res = RUN.run_policy(world, pol, run_seed=a.seed, **options)
    d = res.data
    print('world %d (%s) seed %d policy %s: T %s, days %d, score %.2f, liquidation equity %.2f, bankrupt day %s, '
          'runtime %.1f s' % (a.world, a.bank, a.seed, res.policy, res.T, res.days_run, res.score, res.score_raw,
                              res.bankrupt_day, d.get('runtime_s', float('nan'))))
    rev = d.get('revenue_by_year')
    if rev:
        print('revenue by year: ' + ', '.join('%.0f' % x for x in rev))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res.to_json(), f)
    if a.check:
        key = 'run|%d|%d|%s%s' % (a.world, a.seed, a.policy, '+shock' if a.shock else '')
        ref = json.load(open(REFERENCE)).get(key) if os.path.exists(REFERENCE) else None
        if ref is None:
            print('no reference record for %s (reference/round2 holds run seed 0 of the bank2 worlds)' % key)
            return 0
        same_score = abs(res.score - ref['score']) <= 1e-6 * max(1.0, abs(ref['score']))
        same_hash = d.get('series_hash') == ref['hash']
        print('reference %s: score %.2f, hash %s' % (key, ref['score'], ref['hash'][:16]))
        print('this run      : score %.2f, hash %s' % (res.score, str(d.get('series_hash'))[:16]))
        print('MATCH' if same_score and same_hash else 'DIFFERENT (score %s, hash %s)' % (same_score, same_hash))
        return 0 if same_score and same_hash else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
