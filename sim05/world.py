"""sim05.world -- build, save and load calibrated worlds; the world bank (owner WP5).  Interfaces frozen (rev 2).

    python3 -m sim05.world build --seeds 1-12 --procs 9          # from checks/; skips existing pickles
    python3 -m sim05.world build --seeds 901-903 --folder worlds_v05_prior
    python3 -m sim05.world show 3

Bank: checks/worlds_v05/world_<seed:03d>.pkl, log_<seed:03d>.txt, manifest.json (accepted and discarded seeds with causes;
build_bank keeps trying new seeds until `n_accept` worlds are accepted, R07 reports the discard rate).
"""
import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

MODULE_INVENTED = {
    'bank_seed_step': (1, 'build_bank tries seeds in increasing order after the requested ones until n_accept worlds are '
                          'accepted (R07 discard rate = discarded / tried)'),
    'bank_max_tries_mult': (3, 'build_bank gives up after 3 x n_accept seeds'),
    'bank_cat_procs': (3, 'D121: category processes per world build inside the bank (procs // 3 worlds at a time on '
                          'NON-daemonic worker processes, e.g. 3 worlds x 3 categories on 9 processes)'),
}
MODULE_NOT_IMPLEMENTED = [
    's11.4 held-out worlds: build_world(overrides=...) passes the overrides to catalogue.generate_block_A only (hook); no '
    'held-out world list is built here.',
]
MODULE_SPEC_NOTES = [
    'D97 world_hash: sha256 over the static arrays of every category (items, shops, params, suppliers, wholesale, '
    'targets), the world targets / params / 3PL quotes / backcast / shocks, the warm MarketStates (MarketState.extra '
    'excluded: module caches), warm_history and cost_base, walked in sorted key order; diag and provenance are excluded '
    '(timings differ between builds).',
]

HERE = os.path.dirname(os.path.abspath(__file__))
BANK_DIR = os.path.join(os.path.dirname(HERE), 'worlds_v05')


def _fname(seed, folder, kind='world', ext='pkl'):
    return os.path.join(folder or BANK_DIR, '%s_%03d.%s' % (kind, int(seed), ext))


def build_world(seed, overrides=None, log=None, force_post=False, max_rounds=None, procs=None, progress=None):
    """catalogue.generate_block_A(seed, overrides) -> calibrate.calibrate_world -> world.shocks = paths.catalogue_shocks
    (report-only shock track, D88) -> provenance; returns state.World (world.diag['discarded'] True when the loop did not
    converge).  Timing gate (WP5 done-when): <= 10 min on one core; diag['timing'] per block and round.

    Optional (integration): force_post=True runs the post-convergence steps even when the loop did not converge (a
    diagnostic, simulable world; diag['discarded'] stays True, diag['forced_post'] True, never accepted by the bank);
    max_rounds overrides SPEC max_rounds.  procs (D121): category processes (default env SIM05_CAT_PROCS or 1;
    always 1 inside a daemonic pool worker); identical world_hash.  progress: optional folder for per-category
    progress files of the category processes."""
    from . import catalogue, calibrate, paths, provenance
    t0 = time.time()
    w = catalogue.generate_block_A(int(seed), overrides)
    tA = time.time() - t0
    calibrate.calibrate_world(w, log=log, max_rounds=max_rounds, force_post=force_post, procs=procs, progress=progress)
    w.shocks = list(paths.catalogue_shocks(int(seed)))
    try:
        w.provenance = provenance.collect()
    except Exception as e:                                   # provenance must never fail a build (collect never raises)
        w.provenance = dict(error=repr(e))
    tm = w.diag.setdefault('timing', {})
    tm['block_A_build'] = tA
    tm['build_world'] = time.time() - t0
    w.diag.setdefault('discarded', False)
    return w


def save_world(world, folder=None):
    folder = folder or BANK_DIR
    os.makedirs(folder, exist_ok=True)
    path = _fname(world.seed, folder)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump(world, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def load_world(seed, folder=None):
    with open(_fname(seed, folder), 'rb') as fh:
        return pickle.load(fh)


def _feed(h, o, depth=0):
    """deterministic structural hash of o (sorted keys; arrays by dtype, shape and bytes)."""
    if depth > 60:
        raise ValueError('world_hash: structure too deep')
    if o is None:
        h.update(b'N')
    elif isinstance(o, (bool, np.bool_)):
        h.update(b'b1' if o else b'b0')
    elif isinstance(o, (int, np.integer)):
        h.update(b'i' + str(int(o)).encode())
    elif isinstance(o, (float, np.floating)):
        h.update(b'f' + np.float64(o).tobytes())
    elif isinstance(o, str):
        h.update(b's' + o.encode('utf-8') + b'\x00')
    elif isinstance(o, bytes):
        h.update(b'y' + o)
    elif isinstance(o, np.ndarray):
        if o.dtype == object:
            h.update(b'O' + str(o.shape).encode())
            for v in o.ravel().tolist():
                _feed(h, v, depth + 1)
        else:
            a = np.ascontiguousarray(o)
            h.update(b'A' + str(a.dtype).encode() + str(a.shape).encode())
            h.update(a.tobytes())
    elif isinstance(o, dict):
        h.update(b'D%d' % len(o))
        for k in sorted(o.keys(), key=lambda k: repr(k)):
            _feed(h, repr(k), depth + 1)
            _feed(h, o[k], depth + 1)
    elif isinstance(o, (list, tuple)):
        h.update(b'L%d' % len(o))
        for v in o:
            _feed(h, v, depth + 1)
    elif dataclasses.is_dataclass(o):
        h.update(b'C' + type(o).__name__.encode())
        for f in dataclasses.fields(o):
            if type(o).__name__ == 'MarketState' and f.name == 'extra':
                continue
            if type(o).__name__ == 'CatWorld' and f.name == 'diag':
                continue
            _feed(h, f.name, depth + 1)
            _feed(h, getattr(o, f.name), depth + 1)
    elif callable(o):
        h.update(b'F' + getattr(o, '__name__', type(o).__name__).encode())
    else:
        h.update(b'R' + type(o).__name__.encode())
        d = getattr(o, '__dict__', None)
        if d is not None:
            _feed(h, d, depth + 1)
        else:
            h.update(repr(o).encode())


def world_hash(world):
    """sha256 over the static arrays, the warm state, warm_history and cost_base, in sorted key order (determinism check:
    job 'wb-dup|1' rebuilds world 1 in a fresh process and compares, D97)."""
    h = hashlib.sha256()
    _feed(h, int(world.seed))
    for c in sorted(world.cats):
        _feed(h, c)
        _feed(h, world.cats[c])
    for part in ('targets', 'params', 'threepl_quotes', 'backcast', 'shocks', 'warm', 'warm_history', 'cost_base'):
        _feed(h, part)
        _feed(h, getattr(world, part))
    return h.hexdigest()


def _feasible(w):
    """{c: a_max root found (R17)} of a built world."""
    return {c: bool((w.cats[c].diag.get('calib') or {}).get('a_max_feasible')) for c in sorted(w.cats)}


def _build_one(args):
    """process-pool job: build, save, write the log; returns a manifest row.  args = (seed, folder, overrides[,
    cat_procs]) -- cat_procs (D121) category processes of this build (the worker must not be daemonic)."""
    seed, folder, overrides = args[:3]
    cat_procs = args[3] if len(args) > 3 else 1
    os.environ.setdefault('PYTHONHASHSEED', '0')
    logp = _fname(seed, folder, 'log', 'txt')
    t0 = time.time()
    try:
        with open(logp, 'w') as fh:
            w = build_world(seed, overrides, log=fh, procs=cat_procs) if int(cat_procs) > 1 else \
                build_world(seed, overrides, log=fh)
            fh.write('built in %.1f s, discarded=%s, causes=%s\n' % (time.time() - t0, w.diag.get('discarded'),
                                                                  w.diag.get('discard_causes')))
        save_world(w, folder)
        return dict(seed=int(seed), accepted=not bool(w.diag.get('discarded')), seconds=time.time() - t0,
                    causes=[list(map(str, c)) for c in w.diag.get('discard_causes', [])], hash=world_hash(w),
                    a_max_feasible=_feasible(w))
    except Exception as e:                                   # a crashed build is a discarded seed with its cause
        with open(logp, 'a') as fh:
            fh.write('FAILED: %r\n' % (e,))
        return dict(seed=int(seed), accepted=False, seconds=time.time() - t0, causes=[['error', repr(e)]], hash=None)


def build_bank(seeds, n_accept=12, procs=9, folder=None, overrides=None, cat_procs=None):
    """build worlds in a process pool until n_accept are accepted; writes manifest.json; returns manifest dict.
    D121: each world build uses cat_procs category processes (default MODULE_INVENTED bank_cat_procs, capped at
    procs); procs // cat_procs worlds run at a time on NON-daemonic workers (concurrent.futures.ProcessPoolExecutor,
    spawn, one task per worker), so the category processes can be created.  Results are identical to serial builds."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    cp = int(MODULE_INVENTED['bank_cat_procs'][0] if cat_procs is None else cat_procs)
    cp = max(1, min(cp, int(procs or 1)))
    n_world = max(1, int(procs or 1) // cp)
    folder = folder or BANK_DIR
    os.makedirs(folder, exist_ok=True)
    os.environ['PYTHONHASHSEED'] = '0'                       # D97: before the pool is created
    mpath = os.path.join(folder, 'manifest.json')
    man = dict(rows={}, n_accept=int(n_accept))
    if os.path.exists(mpath):
        with open(mpath) as fh:
            man = json.load(fh)
        man.setdefault('rows', {})
    rows = man['rows']
    for s in seeds:                                          # existing pickles count as built
        if str(int(s)) not in rows and os.path.exists(_fname(s, folder)):
            w = load_world(s, folder)
            rows[str(int(s))] = dict(seed=int(s), accepted=not bool(w.diag.get('discarded')), seconds=None,
                                     causes=[list(map(str, c)) for c in w.diag.get('discard_causes', [])],
                                     hash=world_hash(w), a_max_feasible=_feasible(w))
    queue = sorted(set(int(s) for s in seeds))
    nxt = (max(queue) if queue else 0) + 1
    max_tries = int(MODULE_INVENTED['bank_max_tries_mult'][0] * n_accept) + len(queue)

    def n_ok():
        return sum(1 for r in rows.values() if r['accepted'])
    while n_ok() < n_accept and len(rows) < max_tries:
        todo = [s for s in queue if str(s) not in rows]
        queue = []
        if not todo:                                         # replacement seeds for discarded worlds (R07)
            while len(todo) < n_accept - n_ok():
                if str(nxt) not in rows:
                    todo.append(nxt)
                nxt += MODULE_INVENTED['bank_seed_step'][0]
        jobs = [(s, folder, overrides, cp) for s in todo]
        if n_world > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(n_world, len(jobs)), mp_context=mp.get_context('spawn'),
                                     max_tasks_per_child=1) as ex:
                res = list(ex.map(_build_one, jobs))
        else:
            res = [_build_one(j) for j in jobs]
        for r in res:
            rows[str(r['seed'])] = r
        man['rows'] = rows
        _write_manifest(man, mpath)
    acc = sorted(r['seed'] for r in rows.values() if r['accepted'])
    # discarded {seed: [cause strings]} and the attempted categories' awareness-block feasibility: the format
    # accept_v05 reads for R07 / R17 (integration)
    dis = {str(r['seed']): [':'.join(map(str, cc[:2])) for cc in (r.get('causes') or [])] or ['unknown']
           for r in sorted(rows.values(), key=lambda r: r['seed']) if not r['accepted']}
    feas = [v for r in rows.values() for v in (r.get('a_max_feasible') or {}).values()]
    man['categories'] = dict(attempted=len(feas), a_max_feasible=int(sum(bool(v) for v in feas)))
    causes = {}
    for r in rows.values():
        for cc in r.get('causes') or []:
            key = ':'.join(cc[:2]) if len(cc) >= 2 else str(cc)
            causes[key] = causes.get(key, 0) + 1
    man.update(accepted=acc, discarded=dis, discard_rate=len(dis) / max(len(rows), 1), causes=causes)
    _write_manifest(man, mpath)
    return man


def _write_manifest(man, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(man, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def _parse_seeds(txt):
    out = []
    for part in str(txt).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m sim05.world')
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--seeds', default='1-12')
    b.add_argument('--procs', type=int, default=9)
    b.add_argument('--cat-procs', type=int, default=None)
    b.add_argument('--n-accept', type=int, default=None)
    b.add_argument('--folder', default=None)
    s = sub.add_parser('show')
    s.add_argument('seed', type=int)
    s.add_argument('--folder', default=None)
    a = ap.parse_args(argv)
    folder = None
    if getattr(a, 'folder', None):
        folder = a.folder if os.path.isabs(a.folder) else os.path.join(os.path.dirname(HERE), a.folder)
    if a.cmd == 'build':
        seeds = _parse_seeds(a.seeds)
        man = build_bank(seeds, n_accept=a.n_accept or len(seeds), procs=a.procs, folder=folder,
                         cat_procs=a.cat_procs)
        print(json.dumps(dict(accepted=man['accepted'], discarded=man['discarded'], discard_rate=man['discard_rate'],
                              causes=man['causes']), indent=1))
        return 0
    w = load_world(a.seed, folder)
    D = w.diag
    print('world %d (%s): discarded=%s converged=%s rounds=%s' % (w.seed, w.version, D.get('discarded'),
                                                                 D.get('converged'), D.get('rounds')))
    print('timing:', {k: round(v, 1) for k, v in sorted(D.get('timing', {}).items()) if isinstance(v, (int, float))})
    for c, cw in sorted(w.cats.items()):
        cd = cw.diag.get('calib', {})
        print(' %s: converged=%s rel_err=%s' % (c, cd.get('converged'),
                                               {k: round(float(v), 4) for k, v in (cd.get('rel_err') or {}).items()
                                                if v is not None and np.isfinite(v)}))
    print('hash', world_hash(w))
    return 0


if __name__ == '__main__':
    sys.exit(main())
