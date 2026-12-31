"""roles.py: the role table and its import-time checks (ch02, ch03, ch10.4, ch10.7).

agent05solo: one role 'solo' in slot 0 owning every field; agent05's seven roles are the AREAS source tables (their
crc32 / n_roles / gm checks moved to check_areas); the solo invariants are check_roles."""
import dataclasses
import json
import os
import zlib

import pytest

from sim05.constants import INVENTED, SPEC
from sim05.interface import Action, LATENT_NAMES

import agent05solo
from agent05solo import roles as R

ROLES_PATH = R.__file__


def _exec_roles(src):
    """run a (patched) copy of roles.py as a fresh module; import-time checks run as in a real import."""
    ns = {'__name__': 'agent05solo_roles_variant', '__file__': ROLES_PATH}
    exec(compile(src, ROLES_PATH, 'exec'), ns)
    return ns


def _patched(old, new):
    src = open(ROLES_PATH, encoding='utf-8').read()
    assert src.count(old) == 1, old
    return src.replace(old, new)


# ------------------------------------------------------------------------------------------- the table itself
def test_counts_come_from_sources():
    assert R.ROLE_SLOTS == ('solo',) and R.N_ROLES == 1 and R.SLOT == {'solo': 0} and R.ROLE == 'solo'
    assert len(R.AREAS) == INVENTED['n_roles'] == R.WORLD_RESEARCH_SLOTS
    assert R.FIELDS == {f.name for f in dataclasses.fields(Action)}
    assert set(R.OWNER) == R.FIELDS == set(R.AREA_OWNER)
    assert set(R.OWNER.values()) == {'solo'}


def test_area_crc32_matches_slot():
    for i, a in enumerate(R.AREAS):
        assert zlib.crc32(a.encode('utf-8')) % INVENTED['n_roles'] == i


def test_field_split_per_area_and_role():
    sizes = {a: len(R.AREA_FIELDS[a]) for a in R.AREAS}
    assert sizes == dict(ops=3, merch=7, controller=9, gm=0, cs=5, sourcing=9, growth=3)
    assert sum(sizes.values()) == len(R.FIELDS)
    assert R.ROLE_FIELDS == {'solo': tuple(sorted(R.FIELDS))}


def test_run_order_one_role():
    assert R.RUN_ORDER == (0,)


def test_field_kinds_match_ch06():
    assert R.LIST_FIELDS == {'inquiries', 'rfqs', 'samples', 'counters', 'purchase_orders', 'bookings',
                             'wholesale_orders', 'wholesale_returns', 'list_items', 'delist_items', 'test_requests',
                             'credit_applications', 'cancel_orders', 'escrow_claims', 'pay_balances'}
    assert R.DICT_FIELDS == {'prices', 'shipfees', 'display_order', 'bids', 'budgets', 'return_decisions',
                             'po_amendments', 'subscriptions', 'credit_amounts', 'prepay'}
    assert len(R.SCALAR_FIELDS) == 11 and 'accept_mca' in R.SCALAR_FIELDS and 'threepl' in R.SCALAR_FIELDS


def test_tools_per_role():
    assert len(R.ACTION_TOOLS['solo']) == 33 and set(R.ACTION_TOOLS) == {'solo'}
    assert R.ACTION_TOOLS['solo'] == tuple(t for a in R.AREAS for t in R.AREA_ACTION_TOOLS[a])
    assert R.AREA_ACTION_TOOLS['gm'] == ()
    assert R.GENERAL_TOOLS == ('end_shift', 'write_notes', 'write_company_memo', 'memory_search', 'read_detail',
                               'withdraw_draft')
    assert len(R.RESEARCH_CHARGED) == 12 and len(R.RESEARCH_FREE) == 2
    assert len(R.ALL_TOOLS) == len(set(R.ALL_TOOLS)) == 53
    assert 'send_message' not in R.ALL_TOOLS and 'read_message' not in R.ALL_TOOLS
    for r in R.ROLE_SLOTS:
        assert R.ROLE_TOOLS[r] == R.ACTION_TOOLS[r] + R.GENERAL_TOOLS + R.RESEARCH_TOOLS


def test_reject_alias_targets_roles():
    assert len(R.REJECT_ALIAS) == len(R.AREA_REJECT_ALIAS) == 34
    assert list(R.REJECT_ALIAS) == list(R.AREA_REJECT_ALIAS)
    assert set(R.REJECT_ALIAS.values()) == {'solo'}
    assert set(R.AREA_REJECT_ALIAS.values()) <= set(R.AREAS) - {'gm'}
    for alias, area in R.AREA_REJECT_ALIAS.items():
        if alias in R.AREA_OWNER:
            assert R.AREA_OWNER[alias] == area


def test_latent_names_reexported():
    assert R.LATENT_NAMES is LATENT_NAMES


# ------------------------------------------------------------------------------------------- params
def test_params_from_file_and_spec():
    p = R.load_params()
    assert p['day_minutes'] == 3360 == INVENTED['n_roles'] * 480 and p['session_overhead'] == 35
    assert p['cost']['day_open'] + p['cost']['end_shift'] == p['session_overhead']
    assert (p['cost']['tool_call_min'], p['cost']['tool_call_max']) == tuple(SPEC['research_min'])
    assert p['research_role_min'] == SPEC['research_role_min']
    assert p['research_pool_min'] == INVENTED['n_roles'] * SPEC['research_role_min'] == 1680
    assert 'send_message' not in p['cost'] and 'read_message' not in p['cost']
    assert p['model']['effort'] == 'high' and p['model']['id'] == 'claude-opus-5-5'
    assert 'usd_cap' not in p and 'max_passes' not in p
    raw = json.load(open(R.PARAMS_PATH, encoding='utf-8'))
    assert 'tool_call_min' not in raw['cost'] and 'research_role_min' not in raw   # not hard-coded in the file
    assert 'research_pool_min' not in raw
    assert R.max_passes() == 96                         # 3360 // 35 sessions x 1 role


def test_params_dict_and_path_merge(tmp_path):
    p = R.load_params({'usd_cap': 12.5, 'model': {'id': 'echo'}})
    assert p['usd_cap'] == 12.5 and p['model']['id'] == 'echo' and p['model']['effort'] == 'high'
    assert p['cost']['day_open'] == 20
    f = tmp_path / 'p.json'
    f.write_text(json.dumps({'trace_level': 2}))
    assert R.load_params(str(f))['trace_level'] == 2
    with pytest.raises(ValueError):
        R.load_params({'cost': {'tool_call_min': 5}})
    with pytest.raises(ValueError):
        R.load_params({'research_pool_min': 240})
    with pytest.raises(TypeError):
        R.load_params(3)
    assert R.load_params() == R.load_params()          # fresh copies, file unchanged
    R.load_params()['cost']['day_open'] = 99
    assert R.load_params()['cost']['day_open'] == 20


def test_merged_rows_is_seven_times_table_rows():
    """merged_rows (the page size of events, series and the alarm list) is written in params.json and is an int equal
    to len(AREAS) x table_rows; load_params (and so LLMAgent) rejects any other value."""
    from agent05solo.agent import LLMAgent
    raw = json.load(open(R.PARAMS_PATH, encoding='utf-8'))
    assert raw['merged_rows'] == 210 and raw['table_rows'] == 30 and 'merged_rows' in raw['_notes']
    p = R.load_params()
    assert p['merged_rows'] == len(R.AREAS) * p['table_rows'] == 210
    assert R.load_params({'table_rows': 5, 'merged_rows': 35})['merged_rows'] == 35
    for bad in ({'merged_rows': 30}, {'merged_rows': 211}, {'table_rows': 31}, {'table_rows': 5},
                {'merged_rows': 210.0}, {'merged_rows': True}, {'merged_rows': '210'}, {'merged_rows': None},
                {'table_rows': None}):
        with pytest.raises(ValueError, match='merged_rows'):
            R.load_params(bad)
    with pytest.raises(ValueError, match='merged_rows'):
        LLMAgent(39, params={'merged_rows': 30}, model='echo')
    with pytest.raises(ValueError, match='merged_rows'):
        R.check_rows({'table_rows': 30})


def test_params_sha256():
    a = R.params_sha256()
    assert a == R.params_sha256() and len(a) == 64
    assert R.params_sha256({'usd_cap': 1.0}) != a
    assert R.load_prices()['models']['claude-opus-5-5']['input'] == 4.0      # prices live apart from params


def test_package_exports():
    assert agent05solo.load_params is R.load_params
    assert isinstance(agent05solo.AGENT_VERSION, str)


# ------------------------------------------------------------------------------------------- import-time counterexamples
def test_unpatched_source_imports():
    ns = _exec_roles(open(ROLES_PATH, encoding='utf-8').read())
    assert ns['OWNER'] == R.OWNER


@pytest.mark.parametrize('old,new,what', [
    ("AREAS = ('ops', 'merch',", "AREAS = ('ops', 'merchant',", 'crc32'),                    # renamed: slot clash
    ("AREAS = ('ops', 'merch',", "AREAS = ('merch', 'ops',", 'crc32'),                       # swapped slots
    ("AREAS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')",
     "AREAS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing')", 'n_roles'),          # one area short
    ("    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth',\n}",
     "    'bids': 'growth', 'budgets': 'growth',\n}", 'AREA_OWNER keys'),                      # a field missing
    ("    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth',\n}",
     "    'bids': 'growth', 'budgets': 'growth', 'ad_account': 'growth', 'tip': 'growth',\n}", 'AREA_OWNER keys'),
    ("'bookings': 'ops', 'threepl': 'ops', 'bond': 'ops',",
     "'bookings': 'ops', 'threepl': 'ops', 'bond': 'gm',", 'gm owns'),                        # gm given a field
    ("ROLE_SLOTS = (ROLE,)", "ROLE_SLOTS = (ROLE, 'gm')", 'exactly one role'),                # a second role
    ("ROLE = 'solo'", "ROLE = 'ops'", 'exactly one role'),                                     # another name
    ("RUN_ORDER = (0,)", "RUN_ORDER = (0, 0)", 'RUN_ORDER'),                                   # two sessions a pass
    ("OWNER = {f: ROLE for f in AREA_OWNER}", "OWNER = dict({f: ROLE for f in AREA_OWNER}, bond='gm')",
     'solo owns every'),                                                                       # a field not solo's
    ("    'bids': 'growth', 'budgets': 'growth',\n}", "    'bids': 'growth', 'budgets': 'growht',\n}", 'unknown area'),
    ("RESEARCH_POOL_MIN = WORLD_RESEARCH_SLOTS * RESEARCH_ROLE_MIN ", "RESEARCH_POOL_MIN = RESEARCH_ROLE_MIN ",
     'research pool'),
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
    R.check_areas(R.AREAS, R.AREA_OWNER, R.AREA_ACTION_TOOLS)
    with pytest.raises(AssertionError):
        R.check_roles(('solo', 'gm'), R.OWNER, R.RUN_ORDER)
    with pytest.raises(AssertionError):
        R.check_roles(R.ROLE_SLOTS, dict(R.OWNER, prepay='gm'), R.RUN_ORDER)
    with pytest.raises(AssertionError):
        R.check_roles(R.ROLE_SLOTS, R.OWNER, (0, 0))
    with pytest.raises(AssertionError):
        R.check_areas(R.AREAS[::-1], R.AREA_OWNER, R.AREA_ACTION_TOOLS)
    with pytest.raises(AssertionError):
        R.check_areas(R.AREAS, dict(R.AREA_OWNER, prepay='gm'), R.AREA_ACTION_TOOLS)
    with pytest.raises(AssertionError):
        R.check_prices(R.load_params({'session_overhead': 36}))
    assert os.path.basename(R.PARAMS_PATH) == 'params.json'


def test_price_binding_holds_for_params_given_at_run_time():
    """CORR-3: the ch03 binding day_open + end_shift == session_overhead is asserted on every load_params result
    (eval.run_episode / LLMAgent params dicts, the ch13 13.3 x0.5 / x2 runs), not only on params.json at import."""
    from agent05solo.agent import LLMAgent
    for bad in ({'cost': {'day_open': 40, 'end_shift': 30}}, {'session_overhead': 70}, {'cost': {'end_shift': 7.5}}):
        with pytest.raises(AssertionError, match='session_overhead'):
            R.load_params(bad)
        with pytest.raises(AssertionError, match='session_overhead'):
            LLMAgent(39, params=bad, model='echo')
    half = R.load_params({'cost': {'day_open': 10, 'end_shift': 7.5}, 'session_overhead': 17.5})
    assert half['session_overhead'] == 17.5
    assert LLMAgent(39, params={'cost': {'day_open': 40, 'end_shift': 30}, 'session_overhead': 70},
                    model='echo').params['session_overhead'] == 70
