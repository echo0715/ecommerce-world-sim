"""Episode trace (ch09 9.4): record types, canonical Action encoding, the per-episode writer and readers.

Files in results/<run_id>/<episode_id>/: meta.json, days.jsonl.gz (DayRec per day), wakes.jsonl.gz (WakeRec per
session), alarms.jsonl.gz (t, role, alarm_id, event, detail), cost.json (soft ledger), blobs/<sha[:2]>/<sha>.gz
(level 2 only, content-addressed).  Levels: 0 = usage, ToolRec without result and raw answer, fragment, end_shift,
ledger; responses keep only the id, tool_use blocks and stop_reason; 1 (default) = 0 + structured inputs and tool
results (ToolRec.result = the model-facing text, ToolRec.raw = the world's raw answer as JSON); 2 = 1 + blobs.
CallRec.response.id is the model response id, the `msg` of the decisions.jsonl rows the call wrote (ch06 6.5).
Write order (ch09): all WakeRecs (and alarm rows) of the day, then DayRec(complete=True), on disk before act()
returns.  Resume trusts the last complete DayRec; anything after it is dropped.
Layer 0: imports no agent05solo module and no sim05.
"""
import dataclasses
import gzip
import hashlib
import json
import os
from dataclasses import dataclass, field

LEVELS = (0, 1, 2)
ENDED_BY = ('end_shift', 'no_tool', 'turn_cap', 'context', 'wake_failed', 'usd_cap')
WAKE_REASONS = ('planned', 'alarm', 'event', 'at', 'floor', 'day0')


@dataclass
class CallRec:                    # one model call; failed attempts too
    turn: int
    attempt: int                  # 1..attempts
    prompt_sha: str               # sha256 of the full request body
    request: dict                 # model, effort, max_tokens, tool table version; no message text
    response: dict = None         # id, content blocks as returned, stop_reason (level 0: tool_use blocks only)
    usage: dict = None            # API usage as returned
    error: str = None             # 'rate_limit' | 'timeout' | 'refusal' | 'max_tokens' | 'parse:<why>' ...
    latency_s: float = 0.0
    tool_inputs: list = None      # json.dumps of each tool_use input of the response in the model's key order
                                  # (the sorted trace loses it; replay restores it); None without tool calls or
                                  # when unknown (a call replayed from a trace that did not keep it)


@dataclass
class ToolRec:                    # one charged research call that reached the world
    seq: int                      # company-wide order of the day; replay sorts by it
    role_i: int
    tool: str
    args: list
    kw: dict
    call_no: int
    minutes: float
    ok: bool                      # clock.log[-1] after the call
    result_sha: str               # sha256 of the model-facing text (first page)
    result: object = None         # the model-facing text, stored from level 1
    raw: object = None            # the world's raw answer as plain JSON (ch05 5.10), stored from level 1


@dataclass
class WakeRec:                    # one session (ch04 session record)
    t: int
    pass_no: int
    role_i: int
    session_no: int
    wake_reason: str
    wake_reasons: list
    forced: bool
    inputs: dict = None           # level >= 1: role slice, tapes, handover, notes, memo delta, inbox (pre-render)
    calls: list = field(default_factory=list)      # [CallRec]
    tools: list = field(default_factory=list)      # [ToolRec]
    ended_by: str = ''
    fragment: list = field(default_factory=list)   # draft writes and withdraws of this session, in call order
    end_shift: dict = None
    next_wake_raw: dict = None
    requested_day: int = None
    resolved_day: int = None
    kept: bool = False
    n_actions: int = 0
    n_messages: int = 0
    ledger: dict = field(default_factory=dict)


@dataclass
class DayRec:
    t: int
    passes: list                  # slots run in each pass, in run order
    action: dict                  # encode_action(day's Action)
    clock_log: list               # clock.log of the day: (call_no, role_index, minutes, ok)
    clock_used: list              # N_ROLES research minutes
    ledger: dict                  # per-role minute summary of the day
    complete: bool = True
    memory_sha: dict = None       # notes_<role>, archive_<role>, memo_company, messages (ch07)


# ------------------------------------------------------------------------------------------- canonical encoding
def canon(x):
    """canonical JSON value: dataclass -> asdict; every dict -> [[key, value]] sorted by the key's JSON; tuple ->
    list; numpy -> Python; floats stay JSON numbers (json writes repr(float), exact round trip)."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = dataclasses.asdict(x)
    if isinstance(x, dict):
        pairs = [[canon(k), canon(v)] for k, v in x.items()]
        return sorted(pairs, key=lambda kv: dumps(kv[0]))
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if hasattr(x, 'dtype'):
        return canon(x.tolist() if getattr(x, 'ndim', 0) else x.item())
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError('no canonical form for %r' % type(x).__name__)


def encode_action(action):
    """DayRec.action: {field: canon(value)} over the dataclass fields (the top level stays an object)."""
    return {f.name: canon(getattr(action, f.name)) for f in dataclasses.fields(action)}


def dumps(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=True)


def action_str(action):
    """two Actions are equal iff these strings are equal (ch09)."""
    return dumps(encode_action(action))


def sha256_text(s):
    if isinstance(s, str):
        s = s.encode('utf-8')
    return hashlib.sha256(s).hexdigest()


def sha256_json(x):
    return sha256_text(dumps(x))


def _plain(x):
    """JSON-ready value for records: dataclasses -> dicts, tuples -> lists, numpy -> Python, other dict keys -> str."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else dumps(_plain(k))): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, 'dtype'):
        return _plain(x.tolist() if getattr(x, 'ndim', 0) else x.item())
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return repr(x)


def for_level(rec, level):
    """copy of a WakeRec reduced to what `level` keeps (ch09 9.4)."""
    if level not in LEVELS:
        raise ValueError('trace level must be one of %s' % (LEVELS,))
    if level >= 1:
        return rec
    calls = []
    for c in rec.calls:
        resp = c.response
        if isinstance(resp, dict):
            blocks = [b for b in resp.get('content', []) if isinstance(b, dict) and b.get('type') == 'tool_use']
            resp = {'id': resp.get('id'), 'content': blocks, 'stop_reason': resp.get('stop_reason')}
        calls.append(dataclasses.replace(c, response=resp))
    tools = [dataclasses.replace(r, result=None, raw=None) for r in rec.tools]
    return dataclasses.replace(rec, inputs=None, calls=calls, tools=tools)


# ------------------------------------------------------------------------------------------- writer
def _append_gz(path, rows):
    if not rows:
        return
    with gzip.open(path, 'ab') as fh:              # one gzip member per flush; gzip readers concatenate members
        for r in rows:
            fh.write((dumps(_plain(r)) + '\n').encode('utf-8'))


def write_json(path, obj):
    """atomic JSON write (tmp file + os.replace)."""
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(_plain(obj), fh, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=True)
        fh.write('\n')
    os.replace(tmp, path)


class TraceWriter:
    """writer of one episode directory.  wake() and alarm() buffer rows; day() writes the buffered WakeRecs and alarm
    rows, then the DayRec, each file closed (one gzip member per day per file)."""

    def __init__(self, ep_dir, level=1):
        if level not in LEVELS:
            raise ValueError('trace level must be one of %s' % (LEVELS,))
        self.ep_dir, self.level = ep_dir, level
        os.makedirs(ep_dir, exist_ok=True)
        self._wakes, self._alarms = [], []

    def path(self, name):
        return os.path.join(self.ep_dir, name)

    def write_meta(self, **meta):
        """meta.json: world, run_seed, model_id, agent_version, config_sha256, sim05_manifest_sha256,
        prompts_sha256, prices_as_of (and any extra key given)."""
        write_json(self.path('meta.json'), meta)

    def write_cost(self, cost):
        write_json(self.path('cost.json'), cost)

    def wake(self, rec):
        self._wakes.append(for_level(rec, self.level))

    def alarm(self, t, role, alarm_id, event, detail=None):
        self._alarms.append({'t': int(t), 'role': role, 'alarm_id': alarm_id, 'event': event, 'detail': detail})

    def blob(self, data):
        """store a rendered prompt at level 2; returns its sha256 (also below level 2, without writing)."""
        raw = data.encode('utf-8') if isinstance(data, str) else bytes(data)
        sha = hashlib.sha256(raw).hexdigest()
        if self.level >= 2:
            d = os.path.join(self.ep_dir, 'blobs', sha[:2])
            p = os.path.join(d, sha + '.gz')
            if not os.path.exists(p):
                os.makedirs(d, exist_ok=True)
                with gzip.open(p + '.tmp', 'wb') as fh:
                    fh.write(raw)
                os.replace(p + '.tmp', p)
        return sha

    def day(self, rec):
        """end of day t: the day's WakeRecs and alarm rows, then DayRec(complete=True) last."""
        if not rec.complete:
            raise ValueError('DayRec must be complete when written')
        wakes, self._wakes = self._wakes, []
        alarms, self._alarms = self._alarms, []
        _append_gz(self.path('wakes.jsonl.gz'), wakes)
        _append_gz(self.path('alarms.jsonl.gz'), alarms)
        _append_gz(self.path('days.jsonl.gz'), [rec])


# ------------------------------------------------------------------------------------------- readers
def read_jsonl_gz(path):
    """rows of a .jsonl.gz written by TraceWriter; a torn tail (crash mid-write) is dropped."""
    out = []
    if not os.path.exists(path):
        return out
    try:
        with gzip.open(path, 'rb') as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except (EOFError, gzip.BadGzipFile, OSError):
        pass
    return out


def read_days(ep_dir):
    """complete DayRec rows as dicts, in order."""
    return [r for r in read_jsonl_gz(os.path.join(ep_dir, 'days.jsonl.gz')) if r.get('complete')]


def last_complete_day(ep_dir):
    """t of the last complete DayRec, or None."""
    days = read_days(ep_dir)
    return days[-1]['t'] if days else None


def read_wakes(ep_dir, upto_t=None):
    """WakeRec rows as dicts; with upto_t only days <= upto_t (resume drops the rest)."""
    rows = read_jsonl_gz(os.path.join(ep_dir, 'wakes.jsonl.gz'))
    return rows if upto_t is None else [r for r in rows if r['t'] <= upto_t]


def read_alarms(ep_dir, upto_t=None):
    """alarm rows as dicts; with upto_t only days <= upto_t."""
    rows = read_jsonl_gz(os.path.join(ep_dir, 'alarms.jsonl.gz'))
    return rows if upto_t is None else [r for r in rows if r['t'] <= upto_t]


def read_meta(ep_dir):
    with open(os.path.join(ep_dir, 'meta.json'), 'r', encoding='utf-8') as fh:
        return json.load(fh)
