"""Self-check without touching the world (ch10.10): is the world and its reference still the frozen copy?

--fast: file manifest + git status + policy_params prefix + h60 golden (score, series_hash); --full: --fast +
`PYTHONHASHSEED=0 python3 run_world.py --world 58 --check` prints MATCH; --accept: full accept_v05.py run.  --init
(first milestone only) writes MANIFEST_sim05.sha256 and golden_b0_h60.json.
Independent: imports no agent05solo module; sim05 names allowed: run, world, policies.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys

PROTECTED = ('sim05', 'worlds_v05_bank2', 'worlds_v05_prior', 'reference/round2', 'accept_v05.py',
             'sim_v04.py', 'v04_policy_params.json', 'amz_fit_results.json', 'pl_usps_rates.json',
             'v05_landed_cost_examples.py', 'v05_landed_cost_examples_output.txt')
PARAMS_PREFIX = '35f08fcb4056'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = 'agent05solo/MANIFEST_sim05.sha256'
GOLDEN = 'agent05solo/golden_b0_h60.json'
GOLDEN_RUN = dict(world=39, policy='baseline', horizon=60, run_seed=0, bank='worlds_v05_bank2')
GOLDEN_SCORE = '462941.702753'          # ch10.10 / ch12.2: the golden must be this (6 decimals) ...
GOLDEN_HASH = '8b3a8b15242c726a'        # ... and this series_hash prefix
REFERENCE_WORLD = 58


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(root=ROOT) -> dict:
    """relpath -> sha256 of the git-tracked PROTECTED files (no __pycache__ / *.pyc)."""
    out = subprocess.run(['git', 'ls-files', '-z', '--'] + list(PROTECTED), cwd=root, capture_output=True,
                         check=True).stdout.decode('utf-8')
    paths = sorted(p for p in out.split('\0') if p and '__pycache__' not in p and not p.endswith('.pyc'))
    return {p: _sha256_file(os.path.join(root, p)) for p in paths}


def check_manifest(expected='agent05solo/MANIFEST_sim05.sha256', root=ROOT) -> list:
    """paths whose sha256 differs from the expected manifest (missing or extra files included)."""
    want = {}
    with open(os.path.join(root, expected), 'r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                sha, path = line.rstrip('\n').split('  ', 1)
                want[path] = sha
    got = manifest(root)
    return sorted(p for p in set(want) | set(got) if want.get(p) != got.get(p))


def check_git_clean(root=ROOT) -> list:
    """`git status --porcelain -- PROTECTED` lines (must be empty)."""
    out = subprocess.run(['git', 'status', '--porcelain', '--'] + list(PROTECTED), cwd=root, capture_output=True,
                         check=True).stdout.decode('utf-8')
    return [ln for ln in out.splitlines() if ln.strip()]


def check_params(root=ROOT) -> bool:
    """sha256(sim05/policy_params.json)[:12] == '35f08fcb4056'."""
    return _sha256_file(os.path.join(root, 'sim05', 'policy_params.json'))[:12] == PARAMS_PREFIX


def versions():
    import numpy
    try:
        import scipy
        sv = scipy.__version__
    except ImportError:
        sv = None
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=sv)


def _golden_inproc():
    from sim05 import world as W
    from sim05.policies import make_policy
    from sim05.run import run_policy
    g = GOLDEN_RUN
    w = W.load_world(g['world'], folder=os.path.join(ROOT, g['bank']))
    res = run_policy(w, make_policy(g['policy'], w), run_seed=g['run_seed'], horizon=g['horizon'])
    return dict(GOLDEN_RUN, score=float(res.score), score_6='%.6f' % res.score, days_run=int(res.days_run),
                series_hash=res.data['series_hash'], **versions())


def golden_run():
    """the B0 h60 golden values of this machine (run under PYTHONHASHSEED=0, in a subprocess if needed)."""
    if os.environ.get('PYTHONHASHSEED') == '0':
        return _golden_inproc()
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    code = 'import json, agent05solo.selfcheck as S; print(json.dumps(S._golden_inproc()))'
    out = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, env=env, capture_output=True, check=True)
    return json.loads(out.stdout.decode('utf-8').strip().splitlines()[-1])


def golden_compare(got, root=ROOT):
    """(ok, notes): `got` (golden_run()) equals golden_b0_h60.json bit for bit (score, series_hash).  Other Python /
    numpy / scipy versions than the golden's: a difference is only a warning."""
    with open(os.path.join(root, GOLDEN), 'r', encoding='utf-8') as fh:
        want = json.load(fh)
    same = got['score'] == want['score'] and got['series_hash'] == want['series_hash']
    vdiff = [k for k in ('python', 'numpy', 'scipy') if got.get(k) != want.get(k)]
    notes = []
    if vdiff:
        notes.append('warning: versions differ from the golden (%s)' % ', '.join(
            '%s %s != %s' % (k, got.get(k), want.get(k)) for k in vdiff))
    if not same:
        notes.append('golden h60 differs: score %r vs %r, series_hash %s vs %s' % (
            got['score'], want['score'], got['series_hash'][:16], want['series_hash'][:16]))
    return (same or bool(vdiff)), notes


def check_golden_h60(root=ROOT) -> bool:
    """world 39 + baseline + horizon=60 equals golden_b0_h60.json (score 462941.702753, hash 8b3a8b15242c726a)."""
    return golden_compare(golden_run(), root)[0]


def reference_run(world=REFERENCE_WORLD, root=ROOT):
    """(ok, output lines) of subprocess `PYTHONHASHSEED=0 python3 run_world.py --world 58 --check` (about 2 minutes);
    ok = exit code 0 and a line that is exactly MATCH."""
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    out = subprocess.run([sys.executable, '-B', 'run_world.py', '--world', str(world), '--check'], cwd=root, env=env,
                         capture_output=True)
    lines = out.stdout.decode('utf-8', 'replace').splitlines()
    lines += ['stderr: ' + ln for ln in out.stderr.decode('utf-8', 'replace').splitlines()[-5:]
              if out.returncode != 0]
    return out.returncode == 0 and any(ln.strip() == 'MATCH' for ln in lines), lines


def check_reference(world=REFERENCE_WORLD, root=ROOT) -> bool:
    """subprocess `PYTHONHASHSEED=0 python3 run_world.py --world 58 --check` prints MATCH."""
    return reference_run(world, root)[0]


def check_accept(root=ROOT) -> bool:
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, '-B', 'accept_v05.py', '--procs', '9', '--budget', '43200'], cwd=root,
                          env=env).returncode == 0


def manifest_text(man):
    return ''.join('%s  %s\n' % (man[p], p) for p in sorted(man))


def manifest_sha256(root=ROOT):
    """sha256 of agent05solo/MANIFEST_sim05.sha256 (episodes.jsonl sim05_manifest_sha256)."""
    return _sha256_file(os.path.join(root, MANIFEST))


def init(root=ROOT):
    """write the manifest and the golden once (first milestone).  The golden must be score 462941.702753 and
    series_hash 8b3a8b15242c726a...; anything else writes nothing and raises."""
    bad = check_git_clean(root)
    if bad:
        raise RuntimeError('protected files are not clean: %s' % bad[:5])
    if not check_params(root):
        raise RuntimeError('sim05/policy_params.json prefix is not %s' % PARAMS_PREFIX)
    g = golden_run()
    if g['score_6'] != GOLDEN_SCORE or not g['series_hash'].startswith(GOLDEN_HASH):
        raise RuntimeError('B0 h60 gives score %s hash %s, expected %s / %s: golden not written'
                           % (g['score_6'], g['series_hash'][:16], GOLDEN_SCORE, GOLDEN_HASH))
    man = manifest(root)
    with open(os.path.join(root, MANIFEST), 'w', encoding='utf-8') as fh:
        fh.write(manifest_text(man))
    with open(os.path.join(root, GOLDEN), 'w', encoding='utf-8') as fh:
        json.dump(g, fh, indent=1, sort_keys=True)
        fh.write('\n')
    return man, g


def fast(root=ROOT):
    """--fast: dict(ok, problems, notes, manifest_sha256, golden)."""
    problems, notes = [], []
    diff = check_manifest(MANIFEST, root)
    if diff:
        problems.append('manifest: %d files differ (%s)' % (len(diff), ', '.join(diff[:5])))
    dirty = check_git_clean(root)
    if dirty:
        problems.append('git status not clean: %s' % '; '.join(dirty[:5]))
    if not check_params(root):
        problems.append('policy_params.json prefix is not %s' % PARAMS_PREFIX)
    g = golden_run()
    ok, n = golden_compare(g, root)
    notes += n
    if not ok:
        problems.append('golden h60 differs')
    return dict(ok=not problems, problems=problems, notes=notes, manifest_sha256=manifest_sha256(root),
                golden=dict(score=g['score'], series_hash=g['series_hash']))


def main(argv=None) -> int:
    """--fast (default) | --full | --accept; --init writes the manifest and the golden file once."""
    ap = argparse.ArgumentParser(prog='python3 -m agent05solo.selfcheck', description=__doc__.splitlines()[0])
    lvl = ap.add_mutually_exclusive_group()
    lvl.add_argument('--fast', action='store_true', help='manifest + git status + params prefix + h60 golden')
    lvl.add_argument('--full', action='store_true', help='--fast + run_world.py --world 58 --check')
    lvl.add_argument('--accept', action='store_true', help='--full + accept_v05.py')
    ap.add_argument('--init', action='store_true', help='write MANIFEST_sim05.sha256 and golden_b0_h60.json first')
    ap.add_argument('--json', action='store_true', help='print the result as one JSON line')
    a = ap.parse_args(argv)
    if a.init:
        try:
            man, g = init()
        except RuntimeError as e:
            print('selfcheck --init: %s' % e)
            return 2
        print('selfcheck --init: %d files in %s; golden score %s hash %s' % (len(man), MANIFEST, g['score_6'],
                                                                             g['series_hash'][:16]))
    res = fast()
    ref_lines = []
    if (a.full or a.accept) and res['ok']:
        ok, out = reference_run()
        ref_lines = [ln for ln in out if ln.startswith(('world ', 'reference ', 'this run', 'MATCH', 'DIFFERENT',
                                                        'no reference', 'stderr: '))]
        if not ok:
            res['problems'].append('run_world.py --world %d --check did not print MATCH' % REFERENCE_WORLD)
        res['reference'] = dict(world=REFERENCE_WORLD, match=ok, lines=ref_lines)
    if a.accept and not res['problems']:
        if not check_accept():
            res['problems'].append('accept_v05.py failed')
    res['ok'] = not res['problems']
    if a.json:
        print(json.dumps(res, sort_keys=True))
    else:
        for n in res['notes']:
            print(n)
        for ln in ref_lines:                     # --full: run_world.py's reference lines, MATCH last
            print(ln)
        for p in res['problems']:
            print('FAIL', p)
        print('selfcheck %s: %s  (golden score %.6f hash %s; manifest %s)' % (
            'full' if a.full else 'accept' if a.accept else 'fast', 'OK' if res['ok'] else 'FAIL',
            res['golden']['score'], res['golden']['series_hash'][:16], res['manifest_sha256'][:12]))
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
