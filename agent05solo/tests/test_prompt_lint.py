"""Lint the model-facing prompt files (ch05 5.5, ch10.7).

Scans common.md, system_solo.md, world_rules.md (skipped if not generated yet), every string in tools.json and the
fixed strings of the agent05solo modules for the banned words, and checks the shape of tools.json: 53 tools (33
strict action, 6 generic, 14 research; agent05's send_message / read_message are gone), unique names, schemas in the
supported subset, x- metadata (x-role 'solo' on every action tool).
"""
import ast
import dataclasses
import inspect
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'agent05solo'
PROMPTS = PKG / 'prompts'

BANNED = ('建议', '注意', '应该', '考虑', '最好', '务必', '最省', '便宜得多', '必看', '异常', '禁忌')
ROLES = ('solo',)
SLOTS = dict(solo=0)
AREAS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')
GOAL = '公司的目标是长期净资产尽可能高。'
COST_PLACEHOLDER = '{{cost_table}}'

# JSON-schema subset used by tools.json (documented for actions.py / tooling.py)
SCHEMA_KEYS = {'type', 'properties', 'required', 'additionalProperties', 'items', 'anyOf', 'description'}
SCHEMA_TYPES = {'object', 'array', 'string', 'integer', 'number', 'boolean', 'null'}
TOOL_KEYS = {'name', 'description', 'input_schema', 'strict'}
META_KEYS = {'x-group', 'x-role', 'x-writes', 'x-cost'}
NAME_RE = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')


def _hits(text):
    return [w for w in BANNED if w in text]


def _load_tools():
    with open(PROMPTS / 'tools.json', encoding='utf-8') as f:
        return json.load(f)


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


# ------------------------------------------------------------------------------------------------ banned words
@pytest.mark.parametrize('name', ['common.md'] + ['system_%s.md' % r for r in ROLES])
def test_prompt_file_has_no_banned_words(name):
    path = PROMPTS / name
    assert path.is_file(), 'missing prompt file %s' % path
    text = path.read_text(encoding='utf-8')
    bad = [(i + 1, w) for i, line in enumerate(text.splitlines()) for w in _hits(line)]
    assert not bad, '%s: banned words (line, word): %s' % (name, bad)


def test_world_rules_has_no_banned_words():
    path = PROMPTS / 'world_rules.md'
    if not path.is_file():
        pytest.skip('agent05solo/prompts/world_rules.md not generated yet (python3 -B -m agent05solo.gen_world_rules)')
    text = path.read_text(encoding='utf-8')
    bad = [(i + 1, w) for i, line in enumerate(text.splitlines()) for w in _hits(line)]
    assert not bad, 'world_rules.md: banned words (line, word): %s' % bad


def test_tools_json_has_no_banned_words():
    bad = []
    for tool in _load_tools():
        for s in _strings(tool):
            for w in _hits(s):
                bad.append((tool.get('name'), w, s[:60]))
    assert not bad, 'tools.json: banned words: %s' % bad


def _module_strings(path):
    """String constants of a module, minus docstrings and constants that are exactly one banned word (lint lists)."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, 'body', [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docs.add(id(body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs \
                and node.value not in BANNED:
            yield node.lineno, node.value


MODULES = sorted(p.name for p in PKG.glob('*.py'))


@pytest.mark.parametrize('name', MODULES or ['<none>'])
def test_module_fixed_text_has_no_banned_words(name):
    """Renderer and tool-return fixed text lives in the agent05solo modules (ch05 5.2)."""
    if name == '<none>':
        pytest.skip('no agent05solo modules yet')
    bad = [(ln, w, s[:60]) for ln, s in _module_strings(PKG / name) for w in _hits(s)]
    assert not bad, '%s: banned words in fixed text (line, word, text): %s' % (name, bad)


# ------------------------------------------------------------------------------------------------ prompt content
def test_common_md_goal_and_placeholder():
    text = (PROMPTS / 'common.md').read_text(encoding='utf-8')
    assert text.count(GOAL) == 1, 'common.md must state the goal sentence exactly once'
    assert text.count(COST_PLACEHOLDER) == 1, 'common.md must hold the %s placeholder exactly once' % COST_PLACEHOLDER


@pytest.mark.parametrize('role', ROLES)
def test_system_file_identity_and_fields(role):
    text = (PROMPTS / ('system_%s.md' % role)).read_text(encoding='utf-8')
    assert text.startswith('## 你的岗位'), 'system_%s.md must open with the role section' % role
    assert '（%s，槽位 %d）' % (role, SLOTS[role]) in text
    assert GOAL not in text and COST_PLACEHOLDER not in text
    tools = _load_tools()
    own = [t for t in tools if t.get('x-role') == role]
    for t in own:
        assert t['name'] in text, 'system_%s.md does not name its tool %s' % (role, t['name'])
        for f in t['x-writes']:
            assert f in text, 'system_%s.md does not list its field %s' % (role, f)
    assert len(own) == 33
    for a in AREAS:
        assert a in text, 'system_%s.md does not name the area %s' % (role, a)


def test_only_the_solo_system_file():
    assert sorted(p.name for p in PROMPTS.glob('system_*.md')) == ['system_solo.md']


def test_no_message_tools_or_wording_in_tools_json():
    names = [t['name'] for t in _load_tools()]
    assert 'send_message' not in names and 'read_message' not in names
    for t in _load_tools():
        for x in _strings(t):
            assert 'send_message' not in x and 'read_message' not in x, t['name']


# ------------------------------------------------------------------------------------------------ tools.json shape
def test_tools_json_counts_and_names():
    tools = _load_tools()
    assert isinstance(tools, list)
    assert len(tools) == 53, len(tools)
    names = [t['name'] for t in tools]
    assert len(set(names)) == 53, 'duplicate tool names'
    for n in names:
        assert NAME_RE.match(n), n
    groups = {}
    for t in tools:
        groups.setdefault(t['x-group'], []).append(t)
    assert sorted(groups) == ['action', 'generic', 'research']
    assert len(groups['action']) == 33 and len(groups['generic']) == 6 and len(groups['research']) == 14
    for t in tools:
        assert set(t) <= TOOL_KEYS | META_KEYS, (t['name'], set(t) - TOOL_KEYS - META_KEYS)
        assert META_KEYS <= set(t), (t['name'], META_KEYS - set(t))
        assert isinstance(t['description'], str) and t['description'].strip()
        if t['x-group'] == 'action':
            assert t.get('strict') is True, t['name']
            assert t['x-role'] == 'solo', t['name']
            assert t['x-writes'], t['name']
        else:
            assert 'strict' not in t, t['name']
            assert t['x-role'] is None and t['x-writes'] == [], t['name']


def _check_schema(node, where, strict, errors):
    if not isinstance(node, dict):
        errors.append('%s: not an object' % where)
        return
    extra = set(node) - SCHEMA_KEYS
    if extra:
        errors.append('%s: unsupported keywords %s' % (where, sorted(extra)))
    if 'anyOf' in node:
        alts = node['anyOf']
        types = sorted(a.get('type') for a in alts if isinstance(a, dict))
        if len(alts) != 2 or 'null' not in types or set(node) - {'anyOf', 'description'}:
            errors.append('%s: anyOf must be [<type>, null] only' % where)
        for i, a in enumerate(alts):
            _check_schema(a, '%s.anyOf[%d]' % (where, i), strict, errors)
        return
    typ = node.get('type')
    if not isinstance(typ, str) or typ not in SCHEMA_TYPES:
        errors.append('%s: bad type %r' % (where, typ))
        return
    if typ == 'object':
        props = node.get('properties')
        if props is None:
            if strict:
                errors.append('%s: free-form object in a strict schema' % where)
            return
        if node.get('additionalProperties') is not False:
            errors.append('%s: additionalProperties must be false' % where)
        req = node.get('required', [])
        if not isinstance(req, list) or not set(req) <= set(props) or len(set(req)) != len(req):
            errors.append('%s: required %r not a subset of properties' % (where, req))
        if strict and 'required' not in node:
            errors.append('%s: strict object without required' % where)
        for k, v in props.items():
            _check_schema(v, '%s.%s' % (where, k), strict, errors)
    elif typ == 'array':
        if 'items' not in node:
            errors.append('%s: array without items' % where)
        else:
            _check_schema(node['items'], where + '[]', strict, errors)
    else:
        for k in ('properties', 'required', 'additionalProperties', 'items'):
            if k in node:
                errors.append('%s: %s on a %s' % (where, k, typ))


def test_tools_json_schemas_valid():
    errors = []
    for t in _load_tools():
        s = t['input_schema']
        if s.get('type') != 'object' or 'properties' not in s:
            errors.append('%s: input_schema must be an object with properties' % t['name'])
            continue
        _check_schema(s, t['name'], t.get('strict') is True, errors)
    assert not errors, '\n'.join(errors)


def test_tools_json_metadata_strips_to_api_shape():
    for t in _load_tools():
        api = {k: v for k, v in t.items() if not k.startswith('x-')}
        assert set(api) <= TOOL_KEYS and {'name', 'description', 'input_schema'} <= set(api), t['name']
        json.dumps(api, ensure_ascii=False)


def test_action_writes_cover_action_fields():
    interface = pytest.importorskip('sim05.interface')
    fields = {f.name for f in dataclasses.fields(interface.Action)}
    written = []
    for t in _load_tools():
        if t['x-group'] == 'action':
            written.extend(t['x-writes'])
    assert set(written) == fields, ('missing', fields - set(written), 'extra', set(written) - fields)
    assert len(written) == len(set(written)), 'a field is written by two action tools'


def test_action_tools_match_roles():
    roles = pytest.importorskip('agent05solo.roles')
    tools = _load_tools()
    for r in ROLES:
        got = tuple(t['name'] for t in tools if t['x-group'] == 'action' and t['x-role'] == r)
        assert got == tuple(roles.ACTION_TOOLS[r]), (r, got)
        for t in tools:
            if t['x-role'] == r:
                for f in t['x-writes']:
                    assert roles.OWNER[f] == r, (t['name'], f)
    assert tuple(t['name'] for t in tools if t['x-group'] == 'generic') == tuple(roles.GENERAL_TOOLS)
    assert tuple(t['name'] for t in tools if t['x-group'] == 'research') == tuple(roles.RESEARCH_TOOLS)


def test_cost_keys_exist():
    with open(PKG / 'params.json', encoding='utf-8') as f:
        cost = json.load(f)['cost']
    free = ('index_history', 'postage_quote')
    assert 'send_message' not in cost and 'read_message' not in cost
    for t in _load_tools():
        key = t['x-cost']
        if t['name'] in ('write_notes', 'write_company_memo'):
            assert key is None, t['name']          # ch03: not charged
            continue
        assert key in cost, (t['name'], key)
        if t['x-group'] == 'research':
            assert key == ('tool_free' if t['name'] in free else 'tool_call'), t['name']
        if t['x-group'] == 'action' or t['name'] in ('end_shift', 'memory_search', 'read_detail', 'withdraw_draft'):
            assert '价目键 %s' % key in t['description'], (t['name'], key)


def test_research_params_match_toolbox():
    tools_mod = pytest.importorskip('sim05.tools')
    for t in _load_tools():
        if t['x-group'] != 'research':
            continue
        sig = inspect.signature(getattr(tools_mod.ToolBox, t['name']))
        params = [p for n, p in sig.parameters.items() if n not in ('self', 'role')]
        schema = t['input_schema']
        assert set(schema['properties']) == {p.name for p in params}, (t['name'], list(schema['properties']))
        need = {p.name for p in params if p.default is inspect.Parameter.empty}
        assert set(schema['required']) == need, (t['name'], schema['required'], need)
