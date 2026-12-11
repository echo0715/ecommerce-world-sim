"""WP5 tests of sim05.world: save / load round trip, world_hash, deterministic rebuild in a fresh process (D97), bank
build with manifest.  The world is a fake block-A world calibrated with the WP5 reference engine (tests/wp5_ref_engine.py);
calibrate.measure is patched to "all targets met" so the build exercises every post-convergence step quickly."""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wp5_ref_engine as REF                                       # noqa: E402

from sim05 import calibrate as K, world as W                        # noqa: E402

FRESH = r'''
import os, sys, warnings
warnings.simplefilter('ignore')
sys.path.insert(0, %(checks)r); sys.path.insert(0, %(here)r)
import wp5_ref_engine as REF
REF.install_global()
from sim05 import calibrate as K, world as W
K.measure = lambda world, c, state, paths: {k: (1.0, 1.0, 0.0, True) for k in K.TARGETS}
K.MODULE_INVENTED['passthrough_days'] = (20, 'test')
w = W.build_world(%(seed)d)
print('HASH', W.world_hash(w))
'''


def _ok_measure(world, c, state, paths):
    return {k: (1.0, 1.0, 0.0, True) for k in K.TARGETS}


@pytest.fixture(scope='module')
def built():
    import warnings
    warnings.simplefilter('ignore')
    mp = pytest.MonkeyPatch()
    REF.install(mp)
    mp.setattr(K, 'measure', _ok_measure)
    mp.setitem(K.MODULE_INVENTED, 'passthrough_days', (20, 'test'))
    w = W.build_world(3)
    yield w, mp
    mp.undo()


def test_build_world_fills_world(built):
    w, _ = built
    assert not w.diag['discarded'] and w.diag['converged']
    assert w.shocks and isinstance(w.provenance, dict)
    assert 'build_world' in w.diag['timing'] and w.diag['timing']['build_world'] > 0
    for c, cw in w.cats.items():
        assert c in w.warm and c in w.warm_history and c in w.cost_base and c in w.backcast


def test_save_load_round_trip(built, tmp_path):
    w, _ = built
    p = W.save_world(w, str(tmp_path))
    assert os.path.basename(p) == 'world_003.pkl' and not os.path.exists(p + '.tmp')
    w2 = W.load_world(3, str(tmp_path))
    assert W.world_hash(w2) == W.world_hash(w)
    for c in w.cats:
        assert np.array_equal(w2.cats[c].items.alpha, w.cats[c].items.alpha)
        assert np.array_equal(w2.warm[c].shops.Zd, w.warm[c].shops.Zd)
        assert np.array_equal(w2.cost_base[c]['cD'], w.cost_base[c]['cD'], equal_nan=True)


def test_world_hash_sensitivity(built):
    w, _ = built
    h0 = W.world_hash(w)
    w2 = copy.deepcopy(w)
    assert W.world_hash(w2) == h0
    w2.diag['timing']['build_world'] += 1.0                           # diag is excluded
    w2.warm['toys'].extra['some_cache'] = 1                           # module caches are excluded
    assert W.world_hash(w2) == h0
    w2.cats['toys'].items.alpha[0] += 1e-12                           # any static value changes the hash
    assert W.world_hash(w2) != h0
    w3 = copy.deepcopy(w)
    w3.warm_history['apparel'].p[0, 0] += 1
    assert W.world_hash(w3) != h0


def test_rebuild_is_deterministic_in_fresh_processes(built):
    """D97 / job wb|1|0|dup: the same seed built in two fresh processes (PYTHONHASHSEED=0) gives the in-process hash."""
    w, _ = built
    env = dict(os.environ, PYTHONHASHSEED='0')
    hashes = []
    for _ in range(2):
        r = subprocess.run([sys.executable, '-c', FRESH % dict(checks=CHECKS, here=HERE, seed=3)], cwd=CHECKS, env=env,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        hashes.append([ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith('HASH')][0])
    assert hashes[0] == hashes[1] == W.world_hash(w)


def test_build_bank_manifest(built, tmp_path):
    """procs = 1 (in-process); two seeds; manifest with accepted / discarded lists, discard rate and hashes; a second
    call skips the existing pickles."""
    man = W.build_bank([3], n_accept=1, procs=1, folder=str(tmp_path))      # seed 3 is accepted (fixture)
    assert man['accepted'] == [3] and man['discarded'] == {} and man['discard_rate'] == 0.0
    assert man['categories']['attempted'] == 3
    assert os.path.exists(os.path.join(str(tmp_path), 'world_003.pkl'))
    assert os.path.exists(os.path.join(str(tmp_path), 'log_003.txt'))
    with open(os.path.join(str(tmp_path), 'manifest.json')) as fh:
        js = json.load(fh)
    assert js['rows']['3']['hash'] == W.world_hash(W.load_world(3, str(tmp_path))) == W.world_hash(built[0])
    man2 = W.build_bank([3], n_accept=1, procs=1, folder=str(tmp_path))
    assert man2['accepted'] == [3]


def test_bank_replaces_discarded_seeds(built, tmp_path, monkeypatch):
    """R07: a discarded seed is replaced by the next untried seed until n_accept worlds are accepted."""
    real = W.build_world

    def fake_build(seed, overrides=None, log=None):
        w = real(seed, overrides, log)
        if int(seed) == 7:
            w.diag['discarded'] = True
            w.diag['discard_causes'] = [('toys', 'e_LR', 1.0)]
        return w
    monkeypatch.setattr(W, 'build_world', fake_build)
    man = W.build_bank([7], n_accept=1, procs=1, folder=str(tmp_path))
    assert '7' in man['discarded'] and len(man['accepted']) == 1 and man['accepted'][0] > 7
    n = len(man['accepted']) + len(man['discarded'])
    assert man['discard_rate'] == pytest.approx(len(man['discarded']) / n) and man['causes'].get('toys:e_LR') == 1


def test_cli_show(built, tmp_path, capsys):
    w, _ = built
    W.save_world(w, str(tmp_path))
    assert W.main(['show', '3', '--folder', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'world 3' in out and 'hash ' + W.world_hash(w) in out
    assert W._parse_seeds('1-3,9') == [1, 2, 3, 9]
