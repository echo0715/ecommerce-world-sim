"""roles.py: the role table and its import-time checks (ch02, ch03, ch10.4, ch10.7)."""
import dataclasses
import json
import os
import zlib

import pytest

from sim05.constants import INVENTED, SPEC
from sim05.interface import Action, LATENT_NAMES

import agent05
from agent05 import roles as R

ROLES_PATH = R.__file__


def _exec_roles(src):
    """run a (patched) copy of roles.py as a fresh module; import-time checks run as in a real import."""
    ns = {'__name__': 'agent05_roles_variant', '__file__': ROLES_PATH}
    exec(compile(src, ROLES_PATH, 'exec'), ns)
    return ns


def _patched(old, new):
    src = open(ROLES_PATH, encoding='utf-8').read()
    assert src.count(old) == 1, old
    return src.replace(old, new)


# ------------------------------------------------------------------------------------------- the table itself
def test_counts_come_from_sources():
    assert R.N_ROLES == INVENTED['n_roles'] == len(R.ROLE_SLOTS)
    assert R.FIELDS == {f.name for f in dataclasses.fields(Action)}
    assert set(R.OWNER) == R.FIELDS


def test_crc32_matches_slot():
    for i, r in enumerate(R.ROLE_SLOTS):
        assert zlib.crc32(r.encode('utf-8')) % R.N_ROLES == i == R.SLOT[r]


def test_field_split_per_role():
    sizes = {r: len(R.ROLE_FIELDS[r]) for r in R.ROLE_SLOTS}
    assert sizes == dict(ops=3, merch=7, controller=9, gm=0, cs=5, sourcing=9, growth=3)
    assert sum(sizes.values()) == len(R.FIELDS)


def test_run_order_gm_last():
    assert R.RUN_ORDER == (0, 1, 2, 4, 5, 6, 3)
    assert R.RUN_ORDER[-1] == R.SLOT['gm']


def test_field_kinds_match_ch06():
    assert R.LIST_FIELDS == {'inquiries', 'rfqs', 'samples', 'counters', 'purchase_orders', 'bookings',
                             'wholesale_orders', 'wholesale_returns', 'list_items', 'delist_items', 'test_requests',
                             'credit_applications', 'cancel_orders', 'escrow_claims', 'pay_balances'}
    assert R.DICT_FIELDS == {'prices', 'shipfees', 'display_order', 'bids', 'budgets', 'return_decisions',
                             'po_amendments', 'subscriptions', 'credit_amounts', 'prepay'}
    assert len(R.SCALAR_FIELDS) == 11 and 'accept_mca' in R.SCALAR_FIELDS and 'threepl' in R.SCALAR_FIELDS


def test_tools_per_role():
    assert sum(len(v) for v in R.ACTION_TOOLS.values()) == 33
    assert R.ACTION_TOOLS['gm'] == ()
    assert len(R.GENERAL_TOOLS) == 8 and len(R.RESEARCH_CHARGED) == 12 and len(R.RESEARCH_FREE) == 2
    assert len(R.ALL_TOOLS) == len(set(R.ALL_TOOLS)) == 55
    for r in R.ROLE_SLOTS:
        assert R.ROLE_TOOLS[r] == R.ACTION_TOOLS[r] + R.GENERAL_TOOLS + R.RESEARCH_TOOLS
    assert set(R.ROLE_TOOLS['gm']) == set(R.GENERAL_TOOLS) | set(R.RESEARCH_TOOLS)


def test_reject_alias_targets_roles():
    assert len(R.REJECT_ALIAS) == 34
    assert set(R.REJECT_ALIAS.values()) <= set(R.ROLE_SLOTS) - {'gm'}
    for alias, role in R.REJECT_ALIAS.items():
        if alias in R.OWNER:
            assert R.OWNER[alias] == role


def test_latent_names_reexported():
    assert R.LATENT_NAMES is LATENT_NAMES


# ------------------------------------------------------------------------------------------- params
def test_params_from_file_and_spec():
    p = R.load_params()
    assert p['day_minutes'] == 480 and p['session_overhead'] == 35
    assert p['cost']['day_open'] + p['cost']['end_shift'] == p['session_overhead']
    assert (p['cost']['tool_call_min'], p['cost']['tool_call_max']) == tuple(SPEC['research_min'])
    assert p['research_role_min'] == SPEC['research_role_min']
    assert p['model']['effort'] == 'high' and p['model']['id'] == 'claude-opus-5-5'
    assert 'usd_cap' not in p and 'max_passes' not in p
    raw = json.load(open(R.PARAMS_PATH, encoding='utf-8'))
    assert 'tool_call_min' not in raw['cost'] and 'research_role_min' not in raw   # not hard-coded in the file
    assert R.max_passes() == 91


def test_params_dict_and_path_merge(tmp_path):
    p = R.load_params({'usd_cap': 12.5, 'model': {'id': 'echo'}})
    assert p['usd_cap'] == 12.5 and p['model']['id'] == 'echo' and p['model']['effort'] == 'high'
    assert p['cost']['day_open'] == 20
    f = tmp_path / 'p.json'
    f.write_text(json.dumps({'trace_level': 2}))
    assert R.load_params(str(f))['trace_level'] == 2
    with pytest.raises(ValueError):
        R.load_params({'cost': {'tool_call_min': 5}})
    with pytest.raises(TypeError):
        R.load_params(3)
    assert R.load_params() == R.load_params()          # fresh copies, file unchanged
    R.load_params()['cost']['day_open'] = 99
    assert R.load_params()['cost']['day_open'] == 20


def test_params_sha256():
    a = R.params_sha256()
    assert a == R.params_sha256() and len(a) == 64
    assert R.params_sha256({'usd_cap': 1.0}) != a
    assert R.load_prices()['models']['claude-opus-5-5']['input'] == 4.0      # prices live apart from params


def test_package_exports():
    assert agent05.load_params is R.load_params
    assert isinstance(agent05.AGENT_VERSION, str)


# ------------------------------------------------------------------------------------------- import-time counterexamples
def test_unpatched_source_imports():
    ns = _exec_roles(open(ROLES_PATH, encoding='utf-8').read())
    assert ns['OWNER'] == R.OWNER


@pytest.mark.parametrize('old,new,what', [
    ("ROLE_SLOTS = ('ops', 'merch',", "ROLE_SLOTS = ('ops', 'merchant',", 'crc32'),          # renamed: slot clash
    ("ROLE_SLOTS = ('ops', 'merch',", "ROLE_SLOTS = ('merch', 'ops',", 'crc32'),             # swapped slots
    ("ROLE_SLOTS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')",
     "ROLE_SLOTS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing')", 'n_roles'),     # one role short
    ("    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth',\n}",
     "    'bids': 'growth', 'budgets': 'growth',\n}", 'OWNER keys'),                           # a field missing
    ("    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth',\n}",
     "    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth', 'tip': 'growth',\n}", 'OWNER keys'),
    ("'bookings': 'ops', 'threepl': 'ops', 'bond': 'ops',",
     "'bookings': 'ops', 'threepl': 'ops', 'bond': 'gm',", 'gm owns'),                        # gm given a field
    ("RUN_ORDER = (0, 1, 2, 4, 5, 6, 3)", "RUN_ORDER = (0, 1, 2, 3, 4, 5, 6)", 'gm last'),   # gm not last
    ("RUN_ORDER = (0, 1, 2, 4, 5, 6, 3)", "RUN_ORDER = (0, 1, 2, 4, 5, 6, 6, 3)", 'RUN_ORDER'),
    ("    'bids': 'growth', 'budgets': 'growth',\n}", "    'bids': 'growth', 'budgets': 'growht',\n}", 'unknown role'),
])
def test_import_fails_on_bad_table(old, new, what):
    with pytest.raises(AssertionError, match=what):
        _exec_roles(_patched(old, new))


@pytest.mark.parametrize('cost', [{'day_open': 21}, {'end_shift': 14}])
def test_import_fails_on_bad_price(tmp_path, cost):
    raw = json.load(open(R.PARAMS_PATH, encoding='utf-8'))
    raw['cost'].update(cost)
    f = tmp_path / 'params.json'
    f.write_text(json.dumps(raw))
    src = _patched("PARAMS_PATH = os.path.join(PKG_DIR, 'params.json')", 'PARAMS_PATH = %r' % str(f))
    with pytest.raises(AssertionError, match='session_overhead'):
        _exec_roles(src)


def test_check_functions_directly():
    R.check_roles(R.ROLE_SLOTS, R.OWNER, R.RUN_ORDER)
    with pytest.raises(AssertionError):
        R.check_roles(R.ROLE_SLOTS[::-1], R.OWNER, R.RUN_ORDER)
    with pytest.raises(AssertionError):
        R.check_roles(R.ROLE_SLOTS, dict(R.OWNER, prepay='gm'), R.RUN_ORDER)
    with pytest.raises(AssertionError):
        R.check_roles(R.ROLE_SLOTS, R.OWNER, (3, 0, 1, 2, 4, 5, 6))
    with pytest.raises(AssertionError):
        R.check_prices(R.load_params({'session_overhead': 36}))
    assert os.path.basename(R.PARAMS_PATH) == 'params.json'


def test_price_binding_holds_for_params_given_at_run_time():
    """CORR-3: the ch03 binding day_open + end_shift == session_overhead is asserted on every load_params result
    (eval.run_episode / LLMAgent params dicts, the ch13 13.3 x0.5 / x2 runs), not only on params.json at import."""
    from agent05.agent import LLMAgent
    for bad in ({'cost': {'day_open': 40, 'end_shift': 30}}, {'session_overhead': 70}, {'cost': {'end_shift': 7.5}}):
        with pytest.raises(AssertionError, match='session_overhead'):
            R.load_params(bad)
        with pytest.raises(AssertionError, match='session_overhead'):
            LLMAgent(39, params=bad, model='echo')
    half = R.load_params({'cost': {'day_open': 10, 'end_shift': 7.5}, 'session_overhead': 17.5})
    assert half['session_overhead'] == 17.5
    assert LLMAgent(39, params={'cost': {'day_open': 40, 'end_shift': 30}, 'session_overhead': 70},
                    model='echo').params['session_overhead'] == 70
