"""Import discipline (ch10.3, ch10.4): the dependency table, the sim05 whitelist, the three bans, and the world does
not know agent05solo (`grep -rn agent05solo sim05/ accept_v05.py` finds nothing).  AST scan of every agent05solo file."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'agent05solo'
TESTS = PKG / 'tests'

# ch10.3: agent05solo modules each module may import ('agent05solo' = the package's own exports, AGENT_VERSION)
LOWER = {
    'roles': set(), 'model': set(), 'bedrock': {'model'}, 'gemini': {'bedrock', 'model'}, 'trace': set(), 'rng': set(),
    'clock': {'roles'}, 'inbox': {'roles'}, 'messages': {'roles'}, 'memory': {'roles'}, 'merge': {'roles'},
    'audit': {'roles'}, 'observe': {'roles', 'rng'},
    'alarms': {'roles', 'observe'}, 'actions': {'roles', 'clock'},
    'tooling': {'roles', 'clock', 'actions'}, 'scheduler': {'roles', 'clock', 'alarms'},
    'wake': {'roles', 'clock', 'tooling', 'scheduler', 'observe', 'actions', 'inbox', 'messages', 'memory', 'audit',
             'model'},
    'selfcheck': set(),
    'gen_world_rules': set(),
    '__init__': {'roles', 'agent'},
}
LOWER['agent'] = set().union(*(LOWER[m] | {m} for m in ('wake', 'trace', 'rng'))) | {'merge', 'bedrock', 'gemini', 'agent05solo'}
LOWER['replay'] = {'agent', 'trace', 'model', 'roles', 'agent05solo',
                   'actions', 'tooling'}          # actions, tooling: the echo renderers of the key-order repair
LOWER['eval'] = {'agent', 'trace', 'model', 'roles', 'selfcheck', 'replay', 'agent05solo'}   # replay: resume (not in ch10.3)

# ch10.4: sim05 modules and names per agent05solo module (None = any name of that module)
REQUESTS = {'Action', 'RFQ', 'Counter', 'Inquiry', 'PurchaseOrder', 'SampleOrder', 'ShipmentBooking', 'ThreePLChoice',
            'WholesaleOrder', 'WholesaleReturn'}
SIM05 = {
    'roles': {'sim05.interface': {'Action', 'LATENT_NAMES'}, 'sim05.constants': {'SPEC', 'INVENTED'}},
    'tooling': {'sim05.tools': {'Deferred', 'TOOL_IDS'}},
    'scheduler': {'sim05.common': {'weekday', 'month_start', 'days_in_month'}},
    'rng': {'sim05.common': {'stream_key', 'uniforms', 'Purpose'}},
    'actions': {'sim05.interface': REQUESTS},
    'merge': {'sim05.interface': {'Action'}},
    'memory': {'sim05.interface': {'LATENT_NAMES'}},
    'agent': {'sim05.interface': {'Action'}, 'sim05.tests.test_interface': {'latent_hits'}},
    'replay': {'sim05.run': {'run_policy', 'branch_run'}, 'sim05.world': {'load_world'}, 'sim05.interface': None,
               'sim05.sim': {'Sim'}},
    'eval': {'sim05.run': None, 'sim05.world': None, 'sim05.policies': {'make_policy'}, 'sim05.interface': None},
    'selfcheck': {'sim05.run': None, 'sim05.world': None, 'sim05.policies': None},
    # not in the ch10.4 table (an added offline generator of prompts/world_rules.md, never imported at run time):
    # the interface module (Action, request dataclasses, PUBLIC, LATENT_NAMES) and SPEC; other sim05 files as text
    'gen_world_rules': {'sim05.interface': None, 'sim05.constants': {'SPEC'}},
}
TEST_SIM05 = {'sim05.interface', 'sim05.constants', 'sim05.tools', 'sim05.common', 'sim05.run', 'sim05.world',
              'sim05.policies', 'sim05.policies.base', 'sim05.fakes', 'sim05.tests.test_interface'}
INTERNAL = ('sim05.sim', 'sim05.state', 'sim05.demand', 'sim05.rivals', 'sim05.suppliers', 'sim05.procurement',
            'sim05.finance', 'sim05.fulfilment', 'sim05.aftersales', 'sim05.ads', 'sim05.wholesale', 'sim05.ledger',
            'sim05.logistics', 'sim05.paths', 'sim05.catalogue', 'sim05.econ', 'sim05.calibrate', 'sim05.provenance')
PRIVATE = re.compile(r'(?<![A-Za-z0-9])(%s|%s)\b' % ('_' + 'view', '_wp6' + '_tool_state'))
DUNDER_IMPORT, IMPORT_MODULE = '__imp' + 'ort__(', 'import_' + 'module('      # spelled apart: this file is scanned
TB_STATE = re.compile(r'\b(tools|tb|_tb|raw_tb|toolbox)\.state\b')


def _modules():
    return sorted(p for p in PKG.glob('*.py'))


def _tests():
    return sorted(p for p in TESTS.glob('*.py'))


def imports(path):
    """(agent05solo modules, {sim05 module: set of names or None for a plain module import}) of one file."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    a5, s5 = set(), {}
    pkg_mods = {p.stem for p in _modules()}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ''
            if n.level == 1 and path.parent == PKG or (n.level == 0 and mod.split('.')[0] == 'agent05solo'):
                sub = mod[len('agent05solo'):].lstrip('.') if n.level == 0 else mod
                if sub:
                    a5.add(sub.split('.')[0])
                else:
                    for x in n.names:
                        a5.add(x.name if x.name in pkg_mods else 'agent05solo')
            elif n.level >= 1:
                pass                                                   # tests: relative imports inside tests/
            elif mod == 'sim05':
                for x in n.names:
                    s5.setdefault('sim05.' + x.name, None)
            elif mod.startswith('sim05.'):
                cur = s5.setdefault(mod, set())
                if cur is not None:
                    cur.update(x.name for x in n.names)
        elif isinstance(n, ast.Import):
            for x in n.names:
                if x.name.split('.')[0] == 'sim05':
                    s5[x.name] = None
                elif x.name.split('.')[0] == 'agent05solo':
                    a5.add(x.name.split('.')[1] if '.' in x.name else 'agent05solo')
    return a5, s5


def test_dependency_table():
    bad = []
    for p in _modules():
        a5, _ = imports(p)
        allowed = LOWER.get(p.stem)
        assert allowed is not None, 'agent05solo/%s is not in the dependency table' % p.name
        extra = sorted(a5 - allowed - {p.stem})
        if extra:
            bad.append((p.name, extra))
    assert not bad, 'imports outside ch10.3: %s' % bad


def test_no_cycles():
    graph = {p.stem: imports(p)[0] - {'agent05solo', p.stem} for p in _modules() if p.stem != '__init__'}

    def visit(m, path):
        assert m not in path, 'import cycle: %s' % ' -> '.join(path + [m])
        for n in graph.get(m, ()):
            visit(n, path + [m])
    for m in graph:
        visit(m, [])


def test_sim05_whitelist():
    bad = []
    for p in _modules():
        _, s5 = imports(p)
        rules = SIM05.get(p.stem, {})
        for mod, names in s5.items():
            if mod not in rules:
                bad.append((p.name, mod))
            elif rules[mod] is not None and (names is None or not names <= rules[mod]):
                bad.append((p.name, mod, sorted(names or ['<module>'])))
    assert not bad, 'sim05 imports outside ch10.4: %s' % bad


def test_tests_import_only_allowed_sim05():
    bad = []
    for p in _tests():
        _, s5 = imports(p)
        for mod, names in s5.items():
            if mod not in TEST_SIM05:
                bad.append((p.name, mod))
            elif mod == 'sim05.policies.base' and names is not None and not names <= {'merge_actions'}:
                bad.append((p.name, mod, sorted(names)))
    assert not bad, 'test imports outside ch10.4: %s' % bad


def test_no_world_internals():
    """ban 1: no agent05solo file (tests too) imports a world internal module (replay.py: sim05.sim.Sim only)."""
    bad = []
    for p in _modules() + _tests():
        _, s5 = imports(p)
        for mod in s5:
            if mod in INTERNAL or any(mod.startswith(x + '.') for x in INTERNAL):
                if not (p.name == 'replay.py' and mod == 'sim05.sim' and s5[mod] == {'Sim'}):
                    bad.append((p.relative_to(ROOT).as_posix(), mod))
    assert not bad, bad


def test_no_private_names():
    """ban 2: no private world names, no reading of the tool box queue state (pending() only)."""
    bad = []
    for p in _modules() + _tests():
        for i, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
            if PRIVATE.search(line) or TB_STATE.search(line):
                bad.append((p.relative_to(ROOT).as_posix(), i, line.strip()[:80]))
    assert not bad, bad


def test_no_dynamic_imports_of_sim05():
    """only agent.py imports modules by name (its state codec, agent05solo modules only)."""
    bad = []
    for p in _modules() + _tests():
        text = p.read_text(encoding='utf-8')
        if DUNDER_IMPORT in text or (IMPORT_MODULE in text and p.name != 'agent.py'):
            bad.append(p.name)
    assert not bad, bad


def test_world_does_not_know_agent05solo():
    """`grep -rn agent05solo sim05/ accept_v05.py` finds nothing."""
    hits = []
    files = [ROOT / 'accept_v05.py'] + [p for p in (ROOT / 'sim05').rglob('*') if p.is_file()
                                        and '__pycache__' not in p.parts]
    for p in files:
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if b'agent05solo' in data:
            hits.append(p.relative_to(ROOT).as_posix())
    assert hits == []
