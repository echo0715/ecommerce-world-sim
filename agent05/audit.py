"""Audit log decisions.jsonl (ch06 6.5): one append-only row per draft write and per withdraw_draft.

Row: v=1, run, ep, day, seq, pass, role, slot, field, op, payload, msg.  (day, seq) is the key; seq counts calls of
the day across roles and sessions from 1.  op: 'append' (list field), 'set' (dict key or scalar), 'withdraw'.
payload: 'append' = the entry as JSON (dataclass -> object, tuple -> list); 'set' on a dict field =
{"key": k, "value": v}; 'set' on a scalar field = the value; 'withdraw' = withdraw_draft's index (counted from 1).
No reasons, no cash estimates, no world verdicts.

Post-run check: replaying a day's rows by seq must give the day's Action.  This module imports no sim05 (ch10.4), so
replay works on the JSON form: replay_doc(rows, day) == action_doc(action), compared by check_day().
Layer 1: imports roles only.
"""
import dataclasses
import json
import os

from .roles import DICT_FIELDS, LIST_FIELDS, OWNER, SCALAR_FIELDS, SLOT, HarnessError

VERSION = 1
OPS = ('append', 'set', 'withdraw')


def jsonify(x):
    """plain JSON value of a draft entry: dataclass -> dict, tuple/list -> list, dict -> dict (str keys kept; other
    keys -> canonical JSON string of the key), numpy scalars -> Python scalars."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonify(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (list, tuple)):
        return [jsonify(v) for v in x]
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else _dumps(jsonify(k))): jsonify(v) for k, v in x.items()}
    if hasattr(x, 'item') and hasattr(x, 'dtype'):          # numpy scalar or 0-d array
        return jsonify(x.item())
    if hasattr(x, 'tolist') and hasattr(x, 'dtype'):
        return jsonify(x.tolist())
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError('cannot put %r into decisions.jsonl' % type(x).__name__)


def _dumps(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=True)


class AuditLog:
    """append-only writer of results/<run_id>/<episode_id>/decisions.jsonl.  path=None keeps rows in memory only.
    Every row is written and flushed at once; old rows are never rewritten.  seq restarts at 1 each day."""

    def __init__(self, path=None, run='', ep=''):
        self.path, self.run, self.ep = path, str(run), str(ep)
        self.rows = []
        self._day, self._seq = None, 0
        if path is not None:
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
            if os.path.exists(path):                       # resume: continue the day numbering of the file
                for r in read_rows(path):
                    self._day, self._seq = r['day'], r['seq']

    def log(self, day, pass_no, role, field, op, payload, msg=''):
        """write one row and return it.  payload is turned into JSON with jsonify()."""
        if role not in SLOT:
            raise HarnessError('audit: unknown role %r' % (role,))
        if OWNER.get(field) != role:
            raise HarnessError('audit: %r does not own field %r' % (role, field))
        if op not in OPS:
            raise HarnessError('audit: unknown op %r' % (op,))
        day = int(day)
        if day != self._day:
            self._day, self._seq = day, 0
        self._seq += 1
        row = {'v': VERSION, 'run': self.run, 'ep': self.ep, 'day': day, 'seq': self._seq, 'pass': int(pass_no),
               'role': role, 'slot': SLOT[role], 'field': field, 'op': op, 'payload': jsonify(payload),
               'msg': '' if msg is None else str(msg)}
        self.rows.append(row)
        if self.path is not None:
            with open(self.path, 'a', encoding='utf-8') as fh:
                fh.write(_dumps(row) + '\n')
                fh.flush()
        return row

    def append(self, day, pass_no, role, field, entry, msg=''):
        return self.log(day, pass_no, role, field, 'append', entry, msg)

    def set_key(self, day, pass_no, role, field, key, value, msg=''):
        return self.log(day, pass_no, role, field, 'set', {'key': jsonify(key), 'value': jsonify(value)}, msg)

    def set_scalar(self, day, pass_no, role, field, value, msg=''):
        return self.log(day, pass_no, role, field, 'set', value, msg)

    def withdraw(self, day, pass_no, role, field, index, msg=''):
        return self.log(day, pass_no, role, field, 'withdraw', int(index), msg)


def read_rows(path):
    """all rows of a decisions.jsonl (a torn last line is skipped)."""
    out = []
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return out


def _canon(field, value):
    """JSON form of one Action field: list -> list of entries, dict -> [[key, value]] sorted by key JSON."""
    if field in DICT_FIELDS:
        pairs = [[jsonify(k), jsonify(v)] for k, v in value.items()]
        return sorted(pairs, key=lambda kv: _dumps(kv[0]))
    return jsonify(value)


def action_doc(action):
    """JSON form of an Action (any dataclass with the 36 fields) for comparison with replay_doc."""
    return {f.name: _canon(f.name, getattr(action, f.name)) for f in dataclasses.fields(action)}


def replay_doc(rows, day, defaults):
    """replay the rows of `day` in seq order onto `defaults` (action_doc(Action()))."""
    lists = {f: list(v) for f, v in defaults.items() if f in LIST_FIELDS}
    dicts = {f: {_dumps(k): [k, v] for k, v in defaults[f]} for f in DICT_FIELDS}
    scalars = {f: defaults[f] for f in SCALAR_FIELDS}
    for r in sorted((r for r in rows if r['day'] == day), key=lambda r: r['seq']):
        f, op, p = r['field'], r['op'], r['payload']
        if op == 'append' and f in LIST_FIELDS:
            lists[f].append(p)
        elif op == 'withdraw' and f in LIST_FIELDS:
            i = int(p) - 1
            if not 0 <= i < len(lists[f]):
                raise HarnessError('audit replay: day %d seq %d withdraws %r #%d of %d' % (day, r['seq'], f, int(p),
                                                                                           len(lists[f])))
            del lists[f][i]
        elif op == 'set' and f in DICT_FIELDS:
            dicts[f][_dumps(p['key'])] = [p['key'], p['value']]
        elif op == 'set' and f in SCALAR_FIELDS:
            scalars[f] = p
        else:
            raise HarnessError('audit replay: day %d seq %d: op %r on field %r' % (day, r['seq'], op, f))
    out = {}
    for f in defaults:
        if f in LIST_FIELDS:
            out[f] = lists[f]
        elif f in DICT_FIELDS:
            out[f] = sorted(dicts[f].values(), key=lambda kv: _dumps(kv[0]))
        else:
            out[f] = scalars[f]
    return out


def check_day(rows, day, action, default_action):
    """fields where the replay of `day` differs from `action` (empty = pass).  default_action = Action()."""
    got = replay_doc(rows, day, action_doc(default_action))
    want = action_doc(action)
    return [f for f in want if _dumps(got.get(f)) != _dumps(want[f])]

