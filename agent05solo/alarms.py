"""Alarm JSON (ch04 4.3): whitelist, validation, evaluation, alarm records.

Whitelist.  ALLOWED = every observation block minus latent names and research results, not limited to the role view,
taken from observe.OBS_BLOCKS (an explicit table; no generic walk over the Observation).  A path is allowed when its
leading names form an ALLOWED block and no segment (name or [key]) is in LATENT_NAMES.  Never paths: 'tools' and
research results ('r-<day>-<slot>-<n>', 'ms-...'), 'events' (events only through op 'event').
Syntax.  Paths 'a.b[k].c' ([k] = a dict key, a term 'head:T1' or 'head/T1', or a list row by its id column);
operators lt le gt ge, streak (N >= 2 days of a comparison or event), change (of a daily series; pct >= 0, dir
down/up/any), event {"op": "event", "kind": K, "where": {...}} (any kind).  Expressions: a number, {"ref": path, "fn",
"days", "times"}, {"add": [E, ...]}.  [*] only in comparisons (not inside streak / change), at most one per path; the
[*] tables of one comparison must have the same key set (same KEY_NAME column, e.g. tid, or the same table).
Leaf types: number / bool (fn last), daily series (observe.SERIES; last, sum, mean, min, max over `days`, all days when
`days` is left out), {key: number} (total, count), list (count).  The default fn follows the leaf type.
Fields: id [a-z0-9_]{1,32}, if, once (false), cooldown_days (0), note (''), expires_day (> setting day); {"id",
"drop": true} deletes (an id with no alarm deletes nothing: valid, no record, listed in check_ops 'missing').
Technical cap alarm_tech_cap = 1000 per role.
Validation (check_ops / apply_ops): every entry of one end_shift is checked in order against the role's alarms as they
stand after the earlier entries; all errors are listed, each with a category (schema, path, type, op) and an `invalid`
record.  Given today's observation (root), each reference's leaf is also read on it and a leaf that does not take its
fn is category type (check_types; unreadable leaves are not checked).  With no error, a role passing alarm_tech_cap
gets one `invalid` record (category tech_cap); the end_shift is returned whole either way.
Evaluation (evaluate): once a day at T11, slot 0..6, ids sorted; day t data; alarms set on day t are first evaluated on
day t + 1.  An alarm is deleted on its expires_day (record 'expire', before evaluation).  streak counts update every
day.  A holding condition fires unless the day is inside cooldown_days after the last firing (record 'fire'; once:
deleted after firing).  A value that cannot be read (missing key, None, a leaf of another type) makes the condition
false that day; the alarm stays and the briefing says so.  Events matched by an event condition go to the
subscriber's event block (also on cooldown days; the wake follows cooldown_days); the `fire` record of an event
condition lists them.  `where` compares field values for equality; a term matches as 'head/T1', 'head:T1' or a
list.  Per-alarm state lives in the stored alarm under 'state' (fresh on set / replace); view_text gives the
briefing's entry (observe.alarm_today).
unfired_counts(rows): alarms_set / fired / unfired / open_unfired / invalid from alarm records (ch04 4.10, ch11).
Layer 2: imports roles, observe; no sim05.  Import-time check: ALLOWED is disjoint from LATENT_NAMES.
"""
import dataclasses
import re

import numpy as np

from . import observe
from .roles import LATENT_NAMES, P

ALLOWED = frozenset('.'.join(b) for b in observe.OBS_BLOCKS)
TOPS = frozenset(observe.OBS_TOP)
EVENTS = ('set', 'replace', 'fire', 'drop', 'expire', 'invalid')     # alarms.jsonl event values (ch04)
CATEGORIES = ('schema', 'path', 'type', 'op', 'tech_cap')             # detail prefix of 'invalid' records
COMPARE_OPS = ('lt', 'le', 'gt', 'ge')
OPS = COMPARE_OPS + ('streak', 'change', 'event')
FNS = ('last', 'sum', 'mean', 'min', 'max', 'total', 'count')
SERIES_FNS = ('last', 'sum', 'mean', 'min', 'max')
ALARM_KEYS = frozenset({'id', 'if', 'once', 'cooldown_days', 'note', 'expires_day', 'drop'})
ID_RE = re.compile(r'[a-z0-9_]{1,32}')
RESULT_RE = re.compile(r'(r|ms)-\d+-\d+-\d+')
_SEG = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)|\[([^\[\]]+)\]|\.')
_CMP = {'lt': lambda a, b: a < b, 'le': lambda a, b: a <= b, 'gt': lambda a, b: a > b, 'ge': lambda a, b: a >= b}
_CMP_SIGN = {'lt': '<', 'le': '≤', 'gt': '>', 'ge': '≥'}

if any(part in LATENT_NAMES for path in ALLOWED for part in path.replace('[', '.').split('.')):
    raise AssertionError('alarm whitelist touches a latent name')


class AlarmError(ValueError):
    """an end_shift alarm list that does not follow ch04 4.3 (bad_args).  errors: [(index, alarm id, category,
    reason)]; str() lists them all."""

    def __init__(self, reason, errors=None):
        super().__init__(reason)
        self.errors = list(errors or [])

    def records(self):
        """the `invalid` alarm records of these errors: [dict(alarm_id, event, detail)]."""
        return [dict(alarm_id=aid if isinstance(aid, str) else '', event='invalid', detail='%s: %s' % (cat, why))
                for _, aid, cat, why in self.errors]


class _Bad(Exception):
    def __init__(self, category, reason):
        super().__init__(reason)
        self.category, self.reason = category, reason


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# ----------------------------------------------------------------------------------------------- paths
def split_path(path):
    """[('name' | 'key', text)] segments of 'a.b[k].c'; raises AlarmError for a malformed path."""
    if not isinstance(path, str) or not path:
        raise AlarmError('ref 须是非空的路径字符串')
    segs, pos, last = [], 0, '.'
    while pos < len(path):
        m = _SEG.match(path, pos)
        if not m or m.end() == pos:
            raise AlarmError('路径写法不对：%r' % path)
        tok = m.group(0)
        if tok == '.':
            if last == '.':
                raise AlarmError('路径写法不对：%r' % path)
        elif m.group(1):
            if last != '.':
                raise AlarmError('路径写法不对：%r' % path)
            segs.append(('name', m.group(1)))
        else:
            if last == '.':
                raise AlarmError('路径写法不对：%r' % path)
            segs.append(('key', m.group(2).strip()))
        last, pos = tok, m.end()
    if last == '.':
        raise AlarmError('路径写法不对：%r' % path)
    return segs


def pattern(segs):
    """'sales.units[*]'-style pattern of a segment list (every key written [*])."""
    out = ''
    for kind, v in segs:
        out += ('.' + v if out else v) if kind == 'name' else '[*]'
    return out


def is_series(segs):
    """True if the path is one of the world's daily arrays (observe.SERIES)."""
    return pattern(segs) in observe.SERIES


def check_path(path):
    """(block, star table or None, segments) of an allowed path; raises AlarmError otherwise.  The star table is the
    names before [*] joined with '.' (e.g. 'shop.listed')."""
    head = path.split('.')[0].split('[')[0] if isinstance(path, str) else ''
    if head == 'tools' or RESULT_RE.fullmatch(head):
        raise AlarmError('路径 %r 是调研结果，不在可引用范围里' % path)
    segs = split_path(path)
    if any(v in LATENT_NAMES for _, v in segs):
        raise AlarmError('路径 %r 不在可引用范围里' % path)
    names = []
    for kind, v in segs:
        if kind != 'name':
            break
        names.append(v)
    if not names:
        raise AlarmError('路径 %r 不在可引用范围里' % path)
    if names[0] == 'events':
        raise AlarmError('事件只能用 {"op": "event", ...} 引用，不能当路径取：%r' % path)
    if names[0] not in TOPS:
        raise AlarmError('路径 %r 不在可引用范围里' % path)
    block = '.'.join(names[:2]) if '.'.join(names[:2]) in ALLOWED else names[0]
    if block not in ALLOWED:
        raise AlarmError('路径 %r 不在可引用范围里' % path)
    stars = [i for i, (kind, v) in enumerate(segs) if kind == 'key' and v == '*']
    if len(stars) > 1:
        raise AlarmError('路径 %r 里 [*] 多于一处' % path)
    star_at = None
    if stars:
        star_at = '.'.join(v for k, v in segs[:stars[0]] if k == 'name')
    return block, star_at, segs


def key_set(table):
    """the key set a [*] table is indexed by: its KEY_NAME column (tid, term, ...) or the table itself."""
    return observe.KEY_NAME.get(table) or ('table', table)


# ----------------------------------------------------------------------------------------------- validation
def _expr(e, stars, allow_star):
    if _is_num(e):
        return
    if not isinstance(e, dict):
        raise _Bad('schema', '表达式须是数、{"ref": ...} 或 {"add": [...]}')
    if 'add' in e:
        if set(e) != {'add'} or not isinstance(e['add'], list) or not e['add']:
            raise _Bad('schema', 'add 须是非空的表达式列表')
        for x in e['add']:
            _expr(x, stars, allow_star)
        return
    if 'ref' not in e or not set(e) <= {'ref', 'fn', 'days', 'times'}:
        raise _Bad('schema', '引用只能有 ref、fn、days、times')
    try:
        _, star_at, segs = check_path(e['ref'])
    except AlarmError as err:
        raise _Bad('path', str(err))
    if star_at is not None:
        if not allow_star:
            raise _Bad('path', 'streak 和 change 里不能用 [*]')
        stars.add(key_set(star_at))
    fn = e.get('fn', 'last')
    if fn not in FNS:
        raise _Bad('type', 'fn=%r 不在 %s 之中' % (fn, '、'.join(FNS)))
    if 'days' in e and (not _is_int(e['days']) or e['days'] < 1):
        raise _Bad('schema', 'days 须是 ≥ 1 的整数')
    if 'times' in e and not _is_num(e['times']):
        raise _Bad('schema', 'times 须是数')
    series = is_series(segs)
    if series and fn not in SERIES_FNS:
        raise _Bad('type', '%s 是日序列，fn 只能是 %s' % (e['ref'], '、'.join(SERIES_FNS)))
    if not series and fn in SERIES_FNS[1:]:
        raise _Bad('type', '%s 不是日序列，fn=%s 只用于日序列' % (e['ref'], fn))
    if not series and 'days' in e:
        raise _Bad('type', '%s 不是日序列，days 只用于日序列' % e['ref'])


def _cond(c, allow_star=True):
    if not isinstance(c, dict):
        raise _Bad('schema', '条件须是对象')
    if c.get('op') not in OPS:
        raise _Bad('op', '条件的 op=%r 不在 %s 之中' % (c.get('op'), '、'.join(OPS)))
    op = c['op']
    if op in COMPARE_OPS:
        if set(c) != {'op', 'left', 'right'}:
            raise _Bad('schema', '%s 须有且只有 left、right' % op)
        stars = set()
        _expr(c['left'], stars, allow_star)
        _expr(c['right'], stars, allow_star)
        if len(stars) > 1:
            raise _Bad('path', '[*] 的两边须是同一个键集合')
    elif op == 'streak':
        if set(c) != {'op', 'days', 'cond'} or not _is_int(c['days']) or c['days'] < 2:
            raise _Bad('schema', 'streak 须有 days（≥ 2 的整数）和 cond')
        if not isinstance(c['cond'], dict) or c['cond'].get('op') not in COMPARE_OPS + ('event',):
            raise _Bad('op', 'streak 的 cond 须是比较或 event')
        _cond(c['cond'], allow_star=False)
    elif op == 'change':
        if not set(c) <= {'op', 'of', 'pct', 'dir'} or 'of' not in c or 'pct' not in c:
            raise _Bad('schema', 'change 须有 of、pct，可有 dir')
        of = c['of']
        if not isinstance(of, dict) or 'ref' not in of or 'add' in of:
            raise _Bad('schema', 'change 的 of 须是序列引用 {"ref": ...}')
        _expr(of, set(), False)
        if not is_series(split_path(of['ref'])):
            raise _Bad('type', 'change 的 of 须是日序列，%s 不是' % of['ref'])
        if of.get('fn', 'sum') not in ('sum', 'mean'):
            raise _Bad('type', 'change 的 fn 须是 sum 或 mean')
        if not _is_num(c['pct']) or c['pct'] < 0:
            raise _Bad('schema', 'pct 须是 ≥ 0 的数')
        if c.get('dir', 'any') not in ('down', 'up', 'any'):
            raise _Bad('schema', 'dir 须是 down、up 或 any')
    else:
        if not set(c) <= {'op', 'kind', 'where'} or not isinstance(c.get('kind'), str) or not c['kind']:
            raise _Bad('schema', 'event 须有 kind（字符串），可有 where')
        if 'where' in c and not isinstance(c['where'], dict):
            raise _Bad('schema', 'where 须是 {字段: 值}')


def check_alarm(alarm, existing, t=None, root=None):
    """None if one alarm entry is valid against the role's alarms `existing` {id: alarm}, else (category, reason).
    t: the setting day (expires_day must be after it).  root: today's observation (observe.full_doc form, or an
    Observation); with it, each reference's leaf is read on it and a leaf that does not take its fn (ch04 4.3 rule
    4: '类型不配') is category type.  A leaf that cannot be read today is not checked."""
    try:
        if not isinstance(alarm, dict):
            raise _Bad('schema', '闹钟须是对象')
        extra = set(alarm) - ALARM_KEYS
        if extra:
            raise _Bad('schema', '闹钟里有不认识的字段：%s' % '、'.join(sorted(map(str, extra))))
        aid = alarm.get('id')
        if not isinstance(aid, str) or not ID_RE.fullmatch(aid):
            raise _Bad('schema', 'id 须匹配 [a-z0-9_]{1,32}')
        if alarm.get('drop') is not None:
            if alarm['drop'] is not True or set(alarm) != {'id', 'drop'}:
                raise _Bad('schema', '删除写成 {"id": ..., "drop": true}')
            return None                                  # an id with no alarm: nothing to delete (check_ops)
        if 'if' not in alarm:
            raise _Bad('schema', '缺 if')
        _cond(alarm['if'])
        if root is not None:
            check_types(alarm['if'], root)
        if not isinstance(alarm.get('once', False), bool):
            raise _Bad('schema', 'once 须是 true 或 false')
        cd = alarm.get('cooldown_days', 0)
        if not _is_int(cd) or cd < 0:
            raise _Bad('schema', 'cooldown_days 须是 ≥ 0 的整数')
        if not isinstance(alarm.get('note', ''), str):
            raise _Bad('schema', 'note 须是字符串')
        ex = alarm.get('expires_day')
        if ex is not None and (not _is_int(ex) or (t is not None and ex <= int(t))):
            raise _Bad('schema', 'expires_day 须是大于今天的日号')
    except _Bad as err:
        return err.category, err.reason
    except AlarmError as err:
        return 'path', str(err)
    return None


def validate(alarm, slot, existing, t=None):
    """None if the alarm JSON is valid for `slot`, else the reason (bad_args)."""
    bad = check_alarm(alarm, existing, t)
    return None if bad is None else bad[1]


def new_state():
    return dict(streak=0, last_fire=None, fires=0, eval_day=None, view=None)


def check_ops(existing, ops, slot, t, params=None, root=None):
    """the alarm list of one end_shift, checked without raising and without changing `existing`.  Returns dict(
    alarms (new {id: alarm}), recs [(event, id)] with event set / replace / drop, errors [(index, id, category,
    reason)], tech_cap (None or the reason), invalid [dict(alarm_id, event='invalid', detail)], missing [ids of drop
    entries with no such alarm at that point: valid, nothing deleted, no record]).  root: today's observation as
    observe.full_doc gives it (optional); with it, every reference is also read on it and a leaf that does not take
    its fn (the evaluation's '类型不配') is an error of category type."""
    p = P if params is None else params
    cur, recs, errors, missing = dict(existing or {}), [], [], []
    if ops is None:
        ops = ()
    if not isinstance(ops, (list, tuple)):
        errors.append((None, '', 'schema', 'alarms 须是列表'))
        ops = ()
    for i, a in enumerate(ops):
        bad = check_alarm(a, cur, t, root)
        aid = a.get('id') if isinstance(a, dict) else None
        if bad is not None:
            errors.append((i, aid if isinstance(aid, str) else '', bad[0], bad[1]))
            continue
        if a.get('drop'):
            if aid in cur:
                cur.pop(aid)
                recs.append(('drop', aid))
            else:
                missing.append(aid)
            continue
        full = dict(id=aid, once=False, cooldown_days=0, note='', expires_day=None)
        full.update(a)
        full['set_day'] = int(t)
        full['state'] = new_state()
        recs.append(('replace' if aid in cur else 'set', aid))
        cur[aid] = full
    cap = int(p['alarm_tech_cap'])
    tech = None
    if not errors and len(cur) > cap:
        tech = '%d alarms > alarm_tech_cap %d' % (len(cur), cap)
    err = AlarmError('', errors)
    invalid = err.records()
    if tech is not None:
        invalid.append(dict(alarm_id='', event='invalid', detail='tech_cap: %s' % tech))
    return dict(alarms=cur, recs=recs, errors=errors, tech_cap=tech, invalid=invalid, missing=missing)


def error_text(errors):
    """one line per error, for the tool return."""
    out = []
    for i, aid, cat, why in errors:
        where = 'alarms' if i is None else 'alarms[%d]%s' % (i, '（id=%s）' % aid if aid else '')
        out.append('%s：%s' % (where, why))
    return '；'.join(out)


def apply_ops(existing, ops, slot, t, params=None, root=None):
    """(new {id: alarm}, records) after the alarm list of one end_shift, or raises AlarmError (bad_args; .errors lists
    every invalid entry, .records() their `invalid` rows) / OverflowError (the role would pass alarm_tech_cap; returned
    whole).  `existing` is not changed.  records: [(event, id)] with event in EVENTS ('set', 'replace', 'drop')."""
    r = check_ops(existing, ops, slot, t, params, root)
    if r['errors']:
        raise AlarmError(error_text(r['errors']), r['errors'])
    if r['tech_cap']:
        raise OverflowError(r['tech_cap'])
    return r['alarms'], r['recs']


# ----------------------------------------------------------------------------------------------- reading values
class Missing(Exception):
    """a value that cannot be read today (the reason is shown in the briefing)."""


def _num(x):
    if isinstance(x, (bool, np.bool_)):
        return 1.0 if x else 0.0
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    return None


def _top(root, name):
    if root is None:
        raise Missing('没有观察')
    if isinstance(root, dict):
        if name not in root:
            raise Missing('观察里没有 %s' % name)
        return root[name]
    if name not in TOPS or not hasattr(root, name):
        raise Missing('观察里没有 %s' % name)
    return getattr(root, name)


def _alt(key):
    out = []
    for sep in ('/', ':'):
        if sep in key:
            out.append(tuple(key.split(sep, 1)))
            out.append(key.replace(sep, '/' if sep == ':' else ':'))
    try:
        out.append(int(key))
    except ValueError:
        pass
    return out


def disp_key(k):
    """display form of a table key (terms 'head/T1', numbers as text), as observe shows it."""
    if isinstance(k, str):
        return k
    if isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, str) for x in k):
        return '%s/%s' % k
    if isinstance(k, (bool, np.bool_)):
        return str(bool(k))
    if isinstance(k, (int, np.integer)):
        return str(int(k))
    if isinstance(k, tuple):
        return '/'.join(str(x) for x in k)
    return str(k)


def _sort_key(k):
    try:
        return (0, float(k), '')
    except (TypeError, ValueError):
        return (1, 0.0, str(k))


def _row_key(table, row, pos):
    """display key of one list row: its LIST_ID column when there is one, else its position."""
    col = observe.LIST_ID.get(table)
    if isinstance(col, str) and isinstance(row, dict) and row.get(col) is not None:
        return disp_key(row.get(col))
    if _is_int(col) and isinstance(row, (list, tuple)) and len(row) > col:
        return disp_key(row[col])
    return str(pos)


def table_keys(node, table):
    """display keys of a [*] table (dict keys, or list rows by their id column / position)."""
    if isinstance(node, dict):
        ex = observe.EXCLUDE.get(table, ())
        return [disp_key(k) for k in node if k not in ex]
    if isinstance(node, (list, tuple, np.ndarray)):
        return [_row_key(table, r, i) for i, r in enumerate(node)]
    raise Missing('%s 不是表' % table)


def _step(node, kind, key, table):
    if key in LATENT_NAMES:
        raise Missing(key)
    if node is None:
        raise Missing('%s 是 None' % (table or '值'))
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for k in _alt(key):
            if k in node:
                return node[k]
        raise Missing('%s 里没有 %s' % (table or '表', key))
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        if kind == 'name' and key in {f.name for f in dataclasses.fields(node)}:
            return getattr(node, key)
        raise Missing('%s 里没有 %s' % (table or '值', key))
    if kind == 'key' and isinstance(node, (list, tuple)):
        for i, r in enumerate(node):
            if _row_key(table, r, i) == key:
                return r
        raise Missing('%s 里没有 %s' % (table or '表', key))
    raise Missing('%s 里没有 %s' % (table or '值', key))


def navigate(root, segs):
    """raw value at the segment list; raises Missing."""
    node, names = None, []
    for i, (kind, v) in enumerate(segs):
        node = _top(root, v) if i == 0 else _step(node, kind, v, '.'.join(names))
        if kind == 'name':
            names.append(v)
    return node


def _series(node):
    if isinstance(node, np.ndarray):
        vals = node.tolist()
    elif isinstance(node, (list, tuple)):
        vals = list(node)
    else:
        raise Missing('不是日序列')
    out = []
    for v in vals:
        x = _num(v)
        if x is None:
            raise Missing('日序列里有非数值')
        out.append(x)
    return out


def leaf(node, fn, days, series):
    """number of one leaf under fn (None fn = the type's default); raises Missing."""
    if node is None:
        raise Missing('值是 None')
    if series or isinstance(node, np.ndarray):
        vals = _series(node)
        if not vals:
            raise Missing('日序列是空的')
        f = fn or 'last'
        if f == 'last':
            return vals[-1]
        if f not in SERIES_FNS:
            raise Missing('类型不配：fn=%s 不用于日序列' % f)
        w = vals[-days:] if days else vals
        if f == 'sum':
            return float(sum(w))
        if f == 'mean':
            return float(sum(w)) / len(w)
        return float(min(w)) if f == 'min' else float(max(w))
    x = _num(node)
    if x is not None:
        if (fn or 'last') != 'last':
            raise Missing('类型不配：数值只用 last')
        return x
    if isinstance(node, dict):
        f = fn or 'total'
        if f == 'count':
            return float(len(node))
        if f != 'total':
            raise Missing('类型不配：{键: 数} 只用 total、count')
        tot = 0.0
        for v in node.values():
            x = _num(v)
            if x is None:
                raise Missing('类型不配：值不全是数，total 取不到')
            tot += x
        return tot
    if isinstance(node, (list, tuple)):
        if (fn or 'count') != 'count':
            raise Missing('类型不配：列表只用 count')
        return float(len(node))
    raise Missing('类型不配：%s' % type(node).__name__)


class _Ctx:
    """one day's reading context: the observation root, today's events, the [*] key in force."""

    def __init__(self, root, events, t):
        self.root, self.events, self.t = root, list(events or ()), int(t)
        self.key = None
        self._cache = {}

    def path_segs(self, path):
        hit = self._cache.get(path)
        if hit is None:
            _, star_at, segs = check_path(path)
            hit = self._cache[path] = (star_at, segs)
        return hit

    def ref(self, e):
        star_at, segs = self.path_segs(e['ref'])
        if star_at is not None:
            segs = [('key', self.key) if (k == 'key' and v == '*') else (k, v) for k, v in segs]
        node = navigate(self.root, segs)
        x = leaf(node, e.get('fn'), e.get('days'), is_series(segs))
        return x * float(e.get('times', 1))

    def expr(self, e):
        if _is_num(e):
            return float(e)
        if 'add' in e:
            return float(sum(self.expr(x) for x in e['add']))
        return self.ref(e)

    def stars(self, e, out):
        """[*] tables referenced in an expression -> out list of (table, segs before [*])."""
        if isinstance(e, dict):
            if 'add' in e:
                for x in e['add']:
                    self.stars(x, out)
            elif 'ref' in e:
                star_at, segs = self.path_segs(e['ref'])
                if star_at is not None:
                    i = next(i for i, (k, v) in enumerate(segs) if k == 'key' and v == '*')
                    out.append((star_at, segs[:i]))
        return out


def _refs(c, out):
    """every {"ref": ...} expression of a condition (comparisons, add lists, streak cond, change of)."""
    if isinstance(c, dict):
        if 'ref' in c:
            out.append(c)
            return out
        for k in ('left', 'right', 'cond', 'of'):
            if k in c:
                _refs(c[k], out)
        for x in c.get('add') or ():
            _refs(x, out)
    return out


def check_types(cond, root):
    """raises _Bad('type') when a reference's leaf, read on today's observation `root`, does not take its fn: the
    same rule the daily evaluation applies (leaf(): numbers and booleans last; daily series last / sum / mean / min /
    max; {key: number} total / count; lists count; a whole dict of rows cannot be compared).  For a [*] path the
    first row that can be read is checked.  A leaf that cannot be read today (missing key, None, empty table or
    series) is not checked: the alarm is kept and its daily result says so."""
    if root is not None and not isinstance(root, dict):
        root = observe.full_doc(root)
    ctx = _Ctx(root, (), 0)
    for e in _refs(cond, []):
        star_at, segs = ctx.path_segs(e['ref'])
        series = is_series(segs)
        if star_at is None:
            cands = [segs]
        else:
            i = next(j for j, (k, v) in enumerate(segs) if k == 'key' and v == '*')
            try:
                keys = table_keys(navigate(root, segs[:i]), star_at)
            except Missing:
                continue
            cands = [segs[:i] + [('key', k)] + segs[i + 1:] for k in sorted(keys, key=_sort_key)]
        for sg in cands:
            try:
                node = navigate(root, sg)
                leaf(node, e.get('fn'), e.get('days'), series)
            except Missing as m:
                if str(m).startswith('类型不配'):
                    raise _Bad('type', '%s：%s' % (e['ref'], m))
                continue
            break


def _fmt(x):
    return observe.fmt_value(x)


def _norm(x):
    """plain value for `where` equality (numpy -> Python, tuples -> lists, terms 'head/T1')."""
    return observe.jsonify(x)


_TERM_TEXT = re.compile(r'(head|brand)[/:](.+)')


def _term_form(x):
    """(kind, name) of a term written as the world's tuple, a 2-item list, 'head/T1' or 'head:T1'; else None."""
    if isinstance(x, (tuple, list)) and len(x) == 2 and x[0] in ('head', 'brand') and isinstance(x[1], str):
        return x[0], x[1]
    if isinstance(x, str):
        m = _TERM_TEXT.fullmatch(x)
        if m:
            return m.group(1), m.group(2)
    return None


def where_equal(have, want):
    """`where` equality of one event field: equal plain values; a term matches in any of the forms paths accept
    ('head/T1', 'head:T1', ['head', 'T1'])."""
    if _norm(have) == _norm(want):
        return True
    a = _term_form(have)
    return a is not None and a == _term_form(want)


def match_events(cond, events):
    """events of today matching {"op": "event", "kind", "where"} (world order)."""
    where = cond.get('where') or {}
    out = []
    for e in events:
        if not isinstance(e, dict) or e.get('kind') != cond['kind']:
            continue
        if all(k in e and where_equal(e[k], v) for k, v in where.items()):
            out.append(e)
    return out


def _compare(c, ctx):
    """(holds, detail, text) of a comparison; with [*] it holds when it holds for at least one key (detail keys:
    [dict(key, left, right)] of the keys where it holds)."""
    op = c['op']
    tabs = ctx.stars(c['left'], []) + ctx.stars(c['right'], [])
    if not tabs:
        try:
            a, b = ctx.expr(c['left']), ctx.expr(c['right'])
        except Missing as m:
            return False, dict(missing=str(m)), '取不到值（%s）' % m
        ok = bool(_CMP[op](a, b))
        return ok, dict(left=a, right=b), 'left %s %s right %s，%s' % (_fmt(a), _CMP_SIGN[op], _fmt(b),
                                                                     '成立' if ok else '不成立')
    keys = []
    for table, segs in tabs:
        try:
            for k in table_keys(navigate(ctx.root, segs), table):
                if k not in keys:
                    keys.append(k)
        except Missing:
            continue
    keys.sort(key=_sort_key)
    hits, missing = [], 0
    for k in keys:
        ctx.key = k
        try:
            a, b = ctx.expr(c['left']), ctx.expr(c['right'])
        except Missing:
            missing += 1
            continue
        if _CMP[op](a, b):
            hits.append(dict(key=k, left=a, right=b))
    ctx.key = None
    text = '逐键求值 %d 个键，成立 %d 个' % (len(keys), len(hits))
    if missing:
        text += '，取不到值 %d 个' % missing
    if not keys:
        text = '取不到值（表里没有键）'
    return bool(hits), dict(keys=hits, missing=missing) if missing else dict(keys=hits), text


def _holds(c, ctx):
    """(holds, detail, text, matched events) of a comparison or event condition today.  The detail of an event
    condition lists the matched events (the `fire` record's detail, ch04 4.10)."""
    if c['op'] == 'event':
        got = match_events(c, ctx.events)
        return bool(got), dict(events=[_norm(e) for e in got]), '今天匹配的事件 %d 条' % len(got), got
    ok, detail, text = _compare(c, ctx)
    return ok, detail, text, []


def _change(c, ctx):
    of = c['of']
    k = int(of.get('days', 1))
    try:
        _, segs = ctx.path_segs(of['ref'])
        vals = _series(navigate(ctx.root, segs))
    except Missing as m:
        return False, dict(missing=str(m)), '取不到值（%s）' % m
    n = len(vals)
    if n < 2 * k:
        return False, dict(missing='days'), '取不到值（序列有 %d 天，比较要 %d 天）' % (n, 2 * k)
    fn = of.get('fn', 'sum')
    times = float(of.get('times', 1))
    cur, prev = sum(vals[n - k:]) * times, sum(vals[n - 2 * k:n - k]) * times
    if fn == 'mean':
        cur, prev = cur / k, prev / k
    span = '近 %d 天对前 %d 天' % (k, k)
    if prev <= 0:
        return False, dict(cur=cur, prev=prev), '%s：cur %s，prev %s，prev ≤ 0，不成立' % (span, _fmt(cur), _fmt(prev))
    r = cur / prev - 1.0
    x, d = float(c['pct']), c.get('dir', 'any')
    ok = r <= -x if d == 'down' else r >= x if d == 'up' else abs(r) >= x
    return ok, dict(cur=cur, prev=prev, r=r), '%s：cur %s，prev %s，r %s，%s' % (
        span, _fmt(cur), _fmt(prev), _fmt(r), '成立' if ok else '不成立')


def eval_alarm(alarm, ctx):
    """(holds, detail, text, matched events) of one alarm today; updates its streak count."""
    c = alarm['if']
    st = alarm.setdefault('state', new_state())
    if c['op'] == 'streak':
        ok, detail, text, got = _holds(c['cond'], ctx)
        st['streak'] = st['streak'] + 1 if ok else 0
        n = int(c['days'])
        holds = st['streak'] >= n
        return holds, dict(detail, streak=st['streak']), '今天 %s；连续成立 %d 天（streak %d 天），%s' % (
            text, st['streak'], n, '成立' if holds else '不成立'), (got if holds else [])
    if c['op'] == 'change':
        ok, detail, text = _change(c, ctx)
        return ok, detail, text, []
    return _holds(c, ctx)


def definition(alarm):
    """the alarm as the agent wrote it (no evaluation state)."""
    return {k: v for k, v in alarm.items() if k != 'state'}


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate(t, root, events, alarms_by_slot, exclude=None):
    """evaluate every alarm for day t (slot 0..6, ids sorted).  root: the Observation (read through observe.full_doc:
    every OBS_BLOCKS block, no tools, no events) or a JSON doc of it; events: obs.events; alarms_by_slot {slot: {id:
    alarm}} is changed in place (expired and fired-once alarms deleted, state and today's view updated).  exclude:
    {slot: set of id(event)} already routed to the slot (kept out of its matched events).
    Matched events of an event condition (op event, or streak of event on the days the streak holds) go to the
    subscriber whether or not cooldown_days lets the alarm fire; firing (the wake) follows cooldown_days.
    Returns dict(fired {slot: [ids]}, events {slot: [events]}, records [dict(slot, alarm_id, event, detail)],
    gone {slot: {id: view entry}})."""
    t = int(t)
    if root is not None and not isinstance(root, dict) and any(alarms_by_slot.values()):
        root = observe.full_doc(root)                  # the whole non-latent observation, as read_detail sees it
    ctx = _Ctx(root, events, t)
    fired, matched, records, gone = {}, {}, [], {}
    for slot in sorted(alarms_by_slot):
        book = alarms_by_slot[slot]
        if not book:
            continue
        seen = set((exclude or {}).get(slot, ()))
        for aid in sorted(book):
            al = book[aid]
            st = al.setdefault('state', new_state())
            ex = al.get('expires_day')
            if ex is not None and t >= int(ex):
                del book[aid]
                records.append(dict(slot=slot, alarm_id=aid, event='expire', detail=dict(expires_day=int(ex))))
                gone.setdefault(slot, {})[aid] = dict(text='第 %d 天到期（expires_day %d），已删除' % (t, int(ex)),
                                                      expired=int(ex), alarm=definition(al))
                continue
            holds, detail, text, got = eval_alarm(al, ctx)
            st['eval_day'] = t
            view = dict(holds=bool(holds))
            if detail.get('keys'):
                view['keys'] = detail['keys']
            if got:
                view['events'] = [_norm(e) for e in got]
                for e in got:
                    if id(e) not in seen:
                        seen.add(id(e))
                        matched.setdefault(slot, []).append(e)
            fire = False
            if holds:
                lf, cd = st.get('last_fire'), int(al.get('cooldown_days', 0) or 0)
                if lf is not None and t <= lf + cd:
                    text += '；第 %d 天响过，cooldown_days %d，今天不响' % (lf, cd)
                else:
                    fire = True
            if fire:
                st['last_fire'] = t
                st['fires'] = st.get('fires', 0) + 1
                fired.setdefault(slot, []).append(aid)
                records.append(dict(slot=slot, alarm_id=aid, event='fire', detail=_norm(detail)))
                text += '；响了'
            view['text'] = text
            st['view'] = view
            if fire and al.get('once'):
                del book[aid]
                view = dict(view, text=text + '；once，已删除', alarm=definition(al))
                gone.setdefault(slot, {})[aid] = view
    order = {id(e): i for i, e in enumerate(ctx.events)}
    for slot, evs in matched.items():                   # world order inside one subscriber's block
        evs.sort(key=lambda e: order.get(id(e), 0))
    return dict(fired=fired, events=matched, records=records, gone=gone)


def view_text(alarm, t):
    """today's alarm_view entry of one alarm in force on day t (observe.alarm_today: a dict with text, holds, keys,
    events), or None when it has no result for today."""
    st = alarm.get('state') or {}
    if alarm.get('set_day') == t:
        return dict(text='第 %d 天设，第 %d 天起每天求值一次' % (t, t + 1))
    if st.get('eval_day') == t and st.get('view') is not None:
        return st['view']
    return None


def unfired_counts(rows):
    """ch04 4.10 / ch11 counts from alarm records (alarms.jsonl rows: t, role, alarm_id, event): an alarm is one
    (role, alarm_id, setting day); unfired = gone by drop / replace / expire with no fire; open_unfired = still set
    after the last row with no fire (right-censored, reported apart); set / fired / invalid totals."""
    live, unfired, fired, n_set, n_invalid = {}, 0, 0, 0, 0
    for r in rows:
        key, ev = (r.get('role'), r.get('alarm_id')), r.get('event')
        if ev in ('set', 'replace'):
            n_set += 1
            old = live.pop(key, None)
            if old is not None and old == 0:
                unfired += 1
            live[key] = 0
        elif ev == 'fire':
            fired += 1
            if key in live:
                live[key] += 1
        elif ev in ('drop', 'expire'):
            old = live.pop(key, None)
            if old is not None and old == 0:
                unfired += 1
        elif ev == 'invalid':
            n_invalid += 1
    return dict(alarms_set=n_set, alarms_fired=fired, alarms_unfired=unfired,
                open_unfired=sum(1 for v in live.values() if v == 0), invalid=n_invalid)

