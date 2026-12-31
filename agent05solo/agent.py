"""LLMAgent: the only object agent05solo hands to the world (sim05.interface.Policy: `name` + act(t, obs) -> Action).

Constructor (ch10.5): LLMAgent(world_seed, params=None, model=None, rep=0, trace_dir=None, name=None)
  world_seed  int, only for naming and trace paths (no World object: latent variables stay out of reach)
  params      None = agent05solo/params.json; a path; or a dict merged key by key (eval.py adds usd_cap this way)
  model       None = params['model']['id']; a model id; 'echo' / 'echo:<script>'; or a ModelClient (ReplayClient)
  rep         repetition index: name / episode id and EchoClient script choice only
  trace_dir   None = nothing on disk; else results/<run_id>/<episode_id>/
  name        default 'llm/<model_id>/r<rep>'; must match [A-Za-z0-9_./-]+ ('|' separates reference keys)
usd_cap reached: the current session stops after that model call and commits; from then on act() returns Action()
every day; episode_stats()['usd_cap_day'] records the day.  __deepcopy__ copies all state but the SDK client and the
trace writer (rebuilt lazily from the model id), so Sim.snapshot() / branch_run work.  A client given as an object is
not rebuilt: an EchoClient is deep-copied with the agent; any other client (ReplayClient) needs set_model().

act(t, obs) steps (ch10.6):
  1 new day: clear RoleDay table, drafts, pass counter; keep raw obs.tools, pass dataclasses.replace(obs, tools=None)
    on; usd_cap already hit -> step 5.                                                   clock.new_day(t)
  2 one obs_doc per role (agent05solo: one), through latent_hits (hit = harness_error); DailyTape / EventTape.
                                                                                         observe.obs_doc(obs, r)
  3 route obs.events (agent05solo: all to the one role; wake flags as agent05); waking events to the scheduler.
                                                                                         inbox.ingest(t, obs.events)
  4 first pass roster: events -> flag flips -> alarms (evaluated on the whole non-latent observation) -> plan_day == t
    -> carried @ -> floor / day0; reasons day0 > event > at > alarm > planned > floor.  The event tape gets the
    routed events, flag flips and event-alarm hits (listed once); ctx.alarm_view = the queue's live alarm view;
    fire / expire records to alarms.jsonl and the alarm counters.                       scheduler.roster(t, ...)
  5 empty roster or usd_cap hit: store today's flags, write the day record, return Action().   trace.day(...)
  6 run a pass (pass_no from 1) in RUN_ORDER, one session each; RoleDay (3360) and ActionDraft made on a role's first
    session of the day.                                                                  wake.run_wake(slot, t, pass_no, ctx)
    6a open: day_open 20 charged, end_shift 15 reserved; RoleToolBox(raw_tb, day); render the first user message
    6b model loop (<= 500 calls, context 85%, usd_cap); tools priced per ch03; one audit row per draft write
    6c commit(slot, ctx, ended_by=...): deliver messages, land memory, apply end_shift, close_session(), WakeRec
  7 next pass from this pass's wake=True messages (>= 35 minutes left; else carried to tomorrow, reason 'at');
    agent05solo has no messages, so a day has one pass.  passes <= max_passes() is an invariant.  scheduler.next_pass()
  8 trim_to_owner on every draft; non-empty = harness_error.                             merge.trim_to_owner
  9 merge_day: each field copied from its owner's draft; no merge_actions, no dedup.     merge.merge_day(drafts)
  10 clock check: world clock.used[r] == research minutes booked on world slot r, for each of the 7 world slots
     (the role's research_used == their sum); clock.log all ok;
     raw_tb.pending() empty; deferred_total == 0; else harness_error.
  11 last_wake_day = t for roles that worked; store flags; memory sha256; DayRec(complete=True) flushed.  trace.day
  12 return the Action (applied at T0 of day t + 1).
Counters of ch11 11.8 kept here besides the session ones: world_rejected / world_reject_repeat /
unaffordable_rejected / inspection_skipped / test_retest_unaffordable from each day's obs.events, dup_submitted from
the merged Action, alarms_unfired from the alarm records, the message pair / thread / latency counts from the MailRoom.
Memory files (ch07 7.1) under <trace_dir>/memory/: notes_<role>.json, archive_<role>.jsonl, memo_company.json,
messages.jsonl, written for the day's commits at the end of each day with the DayRec (the files match the end of the
last complete day, ch07 7.3).
audit_replay(ep_dir): the post-run check of ch06 6.5 (decisions.jsonl replayed day by day == DayRec.action), run by
eval.py after each episode.
Layer 5: imports every agent05solo module below it plus merge, trace; sim05 names allowed: interface.Action,
sim05.tests.test_interface.latent_hits.
"""
import copy
import dataclasses
import importlib
import json
import os
import re

from sim05.interface import Action
from sim05.tests.test_interface import latent_hits

from . import audit, memory, observe, trace, wake
from .clock import EPS, DayClock
from .inbox import EventRouter, route as route_event
from .merge import merge_day, trim_to_owner
from .messages import MailRoom, order_key
from .bedrock import BedrockClient
from .gemini import GeminiClient
from .model import AnthropicClient, EchoClient
from .roles import N_ROLES, ROLE_SLOTS, WORLD_RESEARCH_SLOTS, HarnessError, load_params, load_prices, max_passes, \
    params_sha256
from .scheduler import WakeQueue

NAME_RE = re.compile(r'[A-Za-z0-9_./-]+')
DOTENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')    # repo root .env


def api_key(m, dotenv_path=None):
    """the API key named by params model.api_key_env: that environment variable, else the line
    `<model.api_key_dotenv>=...` of the repo-root .env (git-ignored).  No api_key_env -> None (the SDK's own lookup,
    e.g. ANTHROPIC_API_KEY).  The key is passed to the client only; it is never logged or traced."""
    name = m.get('api_key_env')
    if not name:
        return None
    val = os.environ.get(name)
    if val:
        return val
    dot = m.get('api_key_dotenv')
    path = DOTENV_PATH if dotenv_path is None else dotenv_path
    if dot and os.path.isfile(path):
        with open(path, 'r', encoding='utf-8') as fh:
            for line in fh:
                k, sep, v = line.strip().partition('=')
                if sep and k.strip() == dot:
                    v = v.strip().strip('"').strip("'")
                    if v:
                        return v
    raise HarnessError('model.api_key_env %s is not set%s' % (name, ' and .env has no %s' % dot if dot else ''))
STATE_FORMAT = 2                        # 2 (M2): alarm state and counters in WakeQueue and EpisodeStats
WAKE_REASONS = ('planned', 'alarm', 'event', 'at', 'floor', 'day0')
GAP_BUCKETS = ((1, 1, '1'), (2, 3, '2-3'), (4, 7, '4-7'), (8, 14, '8-14'), (15, 28, '15-28'), (29, 56, '29-56'))
REFUSE_KINDS = ('research', 'free', 'action', 'message')
_NUM_RE = re.compile(r'-?\d+(?:\.\d+)?(?:e[-+]?\d+)?')
_ENDED_COUNTER = {'turn_cap': 'turn_cap_hit', 'context': 'context_cap_hit', 'no_tool': 'no_tool_end',
                  'wake_failed': 'wake_failed'}


def _hist_add(h, k, n=1):
    k = str(k)
    h[k] = h.get(k, 0) + n


def _gap_bucket(gap):
    if gap is None:
        return 'none'
    for lo, hi, name in GAP_BUCKETS:
        if lo <= gap <= hi:
            return name
    return '57+'


class EpisodeStats:
    """per-episode counters of ch11 11.8 (wake, message, research, session, memory and cost groups)."""

    def __init__(self):
        z7 = lambda: [0] * N_ROLES                                    # noqa: E731
        self.sessions, self.wake_days, self.sessions_by_role = 0, 0, z7()
        self.sessions_by_reason = dict.fromkeys(WAKE_REASONS, 0)
        self.ended_by = dict.fromkeys(wake.ENDED_BY, 0)
        self.forced_wakes, self.same_day_rewakes = 0, 0
        self.passes_hist, self.gap_hist, self.requested_gap_hist = {}, {}, {}
        self.plan_none = self.no_end_shift = self.no_tool_end = 0
        self.turn_cap_hit = self.context_cap_hit = self.wake_failed = 0
        self.alarms_set = self.alarms_fired = self.alarm_tech_cap_hit = 0
        self.alarms_unfired = 0                       # filled by doc(): gone unfired + still set unfired
        self._alarm_live, self._alarm_gone_unfired = {}, 0     # (role, id) -> firings of the alarm in force
        self.messages_sent = self.at_wake_sent = self.msg_too_long = 0
        self.world_rejected, self.world_reject_repeat, self._reject_seen = {}, 0, {}
        self.dup_submitted = self.unaffordable_rejected = 0
        self.inspection_skipped = self.test_retest_unaffordable = 0
        self.research_calls, self.research_minutes, self.shift_min_by_role = z7(), [0.0] * N_ROLES, [0.0] * N_ROLES
        self.refused_minutes = dict.fromkeys(REFUSE_KINDS, 0)
        self.repeat_query, self.free_calls_hist, self.deferred_total = 0, {}, 0
        self.turns_hist = {}
        self.tool_schema_error = self.local_reject = self.parse_retry = self.refusal = self.latent_echo = 0
        self.memo_writes_by_role = z7()
        self.write_rejected_over_cap = self.empty_handoff = 0
        self.notes_chars = dict(sum=0, n=0, max=0)
        self.memo_chars = dict(sum=0, n=0, max=0)
        self.model_calls = self.tok_in = self.tok_cache_read = self.tok_cache_write = self.tok_out = 0
        self.tok_cache_write_5m = self.tok_cache_write_1h = 0
        self.usd, self.usd_by_role = 0.0, [0.0] * N_ROLES
        self.draft_writes = self.withdraws = 0
        self.cash_min, self.cash_min_day = None, None
        self.days, self.max_passes = 0, 0
        self.last_wake_day = [None] * N_ROLES

    def session(self, rec, extra, notes_chars, memo_chars):
        s = rec['role_i']
        c = extra['counters']
        self.sessions += 1
        self.sessions_by_role[s] += 1
        self.sessions_by_reason[rec['wake_reason']] = self.sessions_by_reason.get(rec['wake_reason'], 0) + 1
        self.ended_by[rec['ended_by']] += 1
        self.forced_wakes += bool(rec['forced'])
        self.same_day_rewakes += rec['pass_no'] >= 2
        key = _ENDED_COUNTER.get(rec['ended_by'])
        if key:
            setattr(self, key, getattr(self, key) + 1)
        if rec['ended_by'] in wake.NO_END_SHIFT:
            self.no_end_shift += 1
        if rec['ended_by'] == 'end_shift':
            self.plan_none += bool(extra['plan_none'])
            req = rec['requested_day']
            _hist_add(self.requested_gap_hist, _gap_bucket(None if req is None else req - rec['t']))
            if not (extra.get('handoff') or '').strip():
                self.empty_handoff += 1
        self.alarm_rows(extra['alarm_rows'])
        self.alarm_tech_cap_hit += c['alarm_tech_cap_hit']
        self.messages_sent += len(extra['messages'])
        self.msg_too_long += c['msg_too_long']
        _hist_add(self.free_calls_hist, c['free_calls'])
        _hist_add(self.turns_hist, extra['turns'])
        self.tool_schema_error += c['tool_schema_error']
        self.parse_retry += c['parse_retry']
        self.refusal += c['refusal']
        self.latent_echo += c['latent_echo']
        self.memo_writes_by_role[s] += c['memo_writes']
        self.write_rejected_over_cap += c['write_rejected_over_cap']
        self.draft_writes += c['draft_writes']
        self.withdraws += c['withdraws']
        self.model_calls += c['model_calls']
        u = extra['usage']
        self.tok_in += u['input_tokens']
        self.tok_out += u['output_tokens']
        self.tok_cache_read += u['cache_read_input_tokens']
        self.tok_cache_write_5m += u['cache_write_5m']
        self.tok_cache_write_1h += u['cache_write_1h']
        self.tok_cache_write = self.tok_cache_write_5m + self.tok_cache_write_1h
        self.usd += extra['usd']
        self.usd_by_role[s] += extra['usd']
        for d, v in ((self.notes_chars, notes_chars), (self.memo_chars, memo_chars)):
            d['sum'] += v
            d['n'] += 1
            d['max'] = max(d['max'], v)

    def alarm_rows(self, rows):
        """alarms.jsonl rows in order (session set / replace / drop / invalid, roster fire / expire): alarms_set
        (set + replace), alarms_fired, and the unfired bookkeeping of alarms.unfired_counts (an alarm = one set or
        replace of a (role, id); unfired = removed by drop / replace / expiry, or still set at the end, never fired)."""
        live = self._alarm_live
        for r in rows:
            key, ev = (r['role'], r['alarm_id']), r['event']
            if ev in ('set', 'replace'):
                self.alarms_set += 1
                if live.pop(key, None) == 0:
                    self._alarm_gone_unfired += 1
                live[key] = 0
            elif ev == 'fire':
                self.alarms_fired += 1
                if key in live:
                    live[key] += 1
            elif ev in ('drop', 'expire'):
                if live.pop(key, None) == 0:
                    self._alarm_gone_unfired += 1

    def world_events(self, events):
        """ch11 11.8 counts over one day's obs.events: world_rejected {reason class: {role: n}} (role by REJECT_ALIAS,
        reason class = the reason text with its numbers written '#'), world_reject_repeat (same role, field and reason
        class from the 2nd time on), unaffordable_rejected ('unaffordable' in the reason), inspection_skipped and
        test_retest_unaffordable (events of that kind).  Counted only; nothing reaches the agent."""
        for e in events or ():
            if not isinstance(e, dict):
                continue
            k = e.get('kind')
            if k == 'inspection_skipped':
                self.inspection_skipped += 1
            elif k == 'test_retest_unaffordable':
                self.test_retest_unaffordable += 1
            if k != 'rejected':
                continue
            reason = str(e.get('reason'))
            cls = _NUM_RE.sub('#', reason)
            role = route_event(e)
            by = self.world_rejected.setdefault(cls, {})
            by[role] = by.get(role, 0) + 1
            key = '%s|%s|%s' % (role, e.get('field') or e.get('what'), cls)
            n = self._reject_seen.get(key, 0)
            self.world_reject_repeat += n >= 1
            self._reject_seen[key] = n + 1
            self.unaffordable_rejected += 'unaffordable' in reason

    def merged_action(self, action):
        """dup_submitted (ch11 11.8): entries of a list field of the day's merged Action equal to an earlier entry of
        the same list (trace.canon JSON); purchase_orders compared by quote_id (the 2nd and later PO on one quote)."""
        for f in dataclasses.fields(action):
            v = getattr(action, f.name)
            if not isinstance(v, (list, tuple)) or len(v) < 2:
                continue
            seen = set()
            for x in v:
                k = 'quote_id=' + trace.dumps(trace.canon(getattr(x, 'quote_id', None))) \
                    if f.name == 'purchase_orders' else trace.dumps(trace.canon(x))
                self.dup_submitted += k in seen
                seen.add(k)

    def day(self, t, passes, clock, tools, at_wake, cash=None):
        self.days += 1
        if isinstance(cash, (int, float)) and (self.cash_min is None or cash < self.cash_min):
            self.cash_min, self.cash_min_day = float(cash), t
        _hist_add(self.passes_hist, len(passes))
        self.max_passes = max(self.max_passes, len(passes))
        self.at_wake_sent += at_wake
        seen = {}
        for r in tools:
            k = (r['role_i'], r['tool'], trace.dumps(trace.canon(r['kw'])))
            seen[k] = seen.get(k, 0) + 1
        self.repeat_query += sum(n - 1 for n in seen.values())
        for s in clock.slots():
            rd = clock.get(s)
            prev = self.last_wake_day[s]
            if prev is not None:
                _hist_add(self.gap_hist, t - prev)
            self.last_wake_day[s] = t
            self.wake_days += 1
            self.research_calls[s] += rd.research_calls
            self.research_minutes[s] += rd.research_used
            self.shift_min_by_role[s] += rd.spent
            self.local_reject += rd.local_reject
            for k in REFUSE_KINDS:
                self.refused_minutes[k] += rd.refused.get(k, 0)

    def doc(self):
        out = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if k != 'last_wake_day' and k[0] != '_'}
        out['alarms_unfired'] = self._alarm_gone_unfired + sum(1 for v in self._alarm_live.values() if v == 0)
        for k in ('notes_chars', 'memo_chars'):
            d = out[k]
            out[k] = dict(mean=(d['sum'] / d['n']) if d['n'] else 0.0, max=d['max'])
        out['wake_failed_rate'] = self.wake_failed / self.sessions if self.sessions else 0.0
        for k in ('passes_hist', 'gap_hist', 'turns_hist', 'free_calls_hist'):
            out[k] = {kk: out[k][kk] for kk in sorted(out[k], key=int)}
        return out


# ---------------------------------------------------------------------------------------------- state codec
_STATE_MODULES = ('agent05solo.wake', 'agent05solo.agent', 'agent05solo.scheduler', 'agent05solo.messages', 'agent05solo.memory',
                  'agent05solo.observe', 'agent05solo.inbox', 'agent05solo.clock', 'agent05solo.audit')


def _enc(x):
    """JSON form of agent state: dicts with str keys stay dicts; other keys, tuples, sets and objects tagged."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, dict):
        if all(isinstance(k, str) and not k.startswith('__') for k in x):
            return {k: _enc(v) for k, v in x.items()}
        return {'__items__': [[_enc(k), _enc(v)] for k, v in x.items()]}
    if isinstance(x, list):
        return [_enc(v) for v in x]
    if isinstance(x, tuple):
        return {'__tuple__': [_enc(v) for v in x]}
    if isinstance(x, (set, frozenset)):
        return {'__set__': sorted((_enc(v) for v in x), key=trace.dumps)}
    if hasattr(x, 'dtype'):
        return _enc(x.tolist() if getattr(x, 'ndim', 0) else x.item())
    mod = type(x).__module__
    if mod not in _STATE_MODULES:
        raise HarnessError('state export: %s.%s is not agent state' % (mod, type(x).__name__))
    return {'__obj__': '%s.%s' % (mod, type(x).__qualname__), '__dict__': _enc(vars(x))}


def _dec(x):
    if isinstance(x, list):
        return [_dec(v) for v in x]
    if not isinstance(x, dict):
        return x
    if '__items__' in x:
        return {_dec(k): _dec(v) for k, v in x['__items__']}
    if '__tuple__' in x:
        return tuple(_dec(v) for v in x['__tuple__'])
    if '__set__' in x:
        return set(_dec(v) for v in x['__set__'])
    if '__obj__' in x:
        mod, _, name = x['__obj__'].rpartition('.')
        if mod not in _STATE_MODULES:
            raise HarnessError('state import: %s is not agent state' % x['__obj__'])
        cls = getattr(importlib.import_module(mod), name)
        obj = cls.__new__(cls)
        if dataclasses.is_dataclass(cls) and getattr(cls, '__dataclass_params__').frozen:
            for k, v in _dec(x['__dict__']).items():
                object.__setattr__(obj, k, v)
        else:
            obj.__dict__.update(_dec(x['__dict__']))
        return obj
    return {k: _dec(v) for k, v in x.items()}


# ---------------------------------------------------------------------------------------------- the agent
class LLMAgent:
    def __init__(self, world_seed, params=None, model=None, rep=0, trace_dir=None, name=None):
        self.world_seed, self.rep, self.trace_dir = int(world_seed), int(rep), trace_dir
        self.params = load_params(params)
        if model is None or isinstance(model, str):
            self.model_id = self.params['model']['id'] if model is None else model
            self.model_spec = self.model_id
            self._model = None                  # built lazily (AnthropicClient / EchoClient)
        else:
            self.model_id = getattr(model, 'model_id', type(model).__name__)
            self.model_spec = None              # a given client: a deep copy copies an EchoClient, else set_model()
            self._model = model
        self._trace = None
        self.name = name if name is not None else 'llm/%s/r%d' % (str(self.model_id).replace(':', '-'), self.rep)
        if not NAME_RE.fullmatch(self.name):
            raise ValueError('agent name %r must match [A-Za-z0-9_./-]+' % (self.name,))
        self.usd_cap = self.params.get('usd_cap')
        self.stats = EpisodeStats()
        self.ctx = self._new_ctx()
        self.days_acted = 0
        self.last_t = None
        self.meta_written = False
        self._day_tools = []
        self._mem_files = dict(archive={}, memo=None)
        self._mem_pending = []                     # (role, delivered msg ids) of today's commits, written at day end
        self._msg_enc = {}                         # msg_id -> (order key, status signature, canonical JSON)

    # ------------------------------------------------------------------------------------------- plumbing
    def _new_ctx(self):
        log = audit.AuditLog(None if self.trace_dir is None else os.path.join(self.trace_dir, 'decisions.jsonl'),
                             run=os.path.basename(os.path.dirname(os.path.abspath(self.trace_dir)))
                             if self.trace_dir else '', ep=os.path.basename(os.path.abspath(self.trace_dir))
                             if self.trace_dir else '')
        p = self.params
        return wake.Ctx(p, WakeQueue(p), MailRoom(p), DayClock(p), EventRouter(), observe.EventTape(),
                        observe.DailyTape(), log)

    def model(self):
        """the model client, built from the model id on first use (also after a deep copy)."""
        if self._model is None:
            spec = self.model_spec
            if spec is None:
                raise HarnessError('this copy has no model client; call set_model()')
            if spec == 'echo' or str(spec).startswith('echo:'):
                self._model = EchoClient(spec, rep=self.rep, echo=self.params.get('echo'))
            else:
                m = self.params['model']
                kw = dict(effort=m.get('effort', 'high'), max_tokens=m.get('max_tokens', 16000),
                          timeout_s=m.get('timeout_s', 120.0), max_retries=m.get('max_retries', 2),
                          backoff=self.params.get('backoff'))
                provider = m.get('provider', 'anthropic')
                if provider == 'bedrock':
                    self._model = BedrockClient(spec, load_prices(), region=m.get('region'),
                                                extra_fields=m.get('extra_fields'),
                                                cache_points=m.get('cache_points', False),
                                                send_thinking=m.get('send_thinking', True),
                                                context_window=m.get('context_window', 1000000),
                                                arn_env=m.get('arn_env'), **kw)
                elif provider == 'gemini':
                    self._model = GeminiClient(spec, load_prices(), base_url=m.get('base_url'), api_key=api_key(m),
                                               context_window=m.get('context_window', 1000000), **kw)
                elif provider == 'anthropic':
                    self._model = AnthropicClient(spec, load_prices(), base_url=m.get('base_url'), api_key=api_key(m), **kw)
                else:
                    raise HarnessError("model.provider must be 'anthropic', 'bedrock' or 'gemini', not %r" % (provider,))
        return self._model

    def set_model(self, client):
        self._model = client
        self.model_id = getattr(client, 'model_id', self.model_id)

    def set_trace_dir(self, trace_dir):
        """give this agent (e.g. a branch copy) its own trace folder; decisions.jsonl continues there."""
        self.trace_dir, self._trace = trace_dir, None
        self.ctx.audit.path = None if trace_dir is None else os.path.join(trace_dir, 'decisions.jsonl')
        self.meta_written = False
        self._mem_files = dict(archive={}, memo=None)
        self._mem_pending = []

    def tracer(self):
        if self._trace is None and self.trace_dir is not None:
            self._trace = trace.TraceWriter(self.trace_dir, int(self.params.get('trace_level', 1)))
        return self._trace

    def _write_meta(self, tw):
        from . import AGENT_VERSION
        prices = load_prices()
        tw.write_meta(world=self.world_seed, model_id=self.model_id, agent_name=self.name, rep=self.rep,
                      agent_version=AGENT_VERSION, config_sha256=params_sha256(self.params),
                      prompts_sha256=prompts_sha256(), prices_as_of=prices.get('as_of'),
                      trace_level=int(self.params.get('trace_level', 1)), usd_cap=self.usd_cap)
        self.meta_written = True

    # ------------------------------------------------------------------------------------------- one day
    def act(self, t: int, obs) -> Action:
        t = int(t)
        if self.ctx.session is not None or self.ctx.drafts:
            raise HarnessError('act(%d): the previous day was left open' % t)
        tw = self.tracer()
        if tw is not None and not self.meta_written:
            self._write_meta(tw)
        ctx = self.ctx
        q = ctx.queue
        # step 1: new day; the world's tool box stays here, the rest sees obs without tools
        ctx.clock.new_day(t)
        ctx.clear_day()
        ctx.t, ctx.raw_tb = t, obs.tools
        obs = dataclasses.replace(obs, tools=None)
        ctx.obs = obs
        flags = observe.flag_state(obs)
        passes, action, at_wake = [], Action(), 0
        self._day_tools = []
        self._mem_pending = []                             # a day that never completed is not on disk
        self.stats.world_events(obs.events)
        ctx.memo.fold(t)                                   # quarter fold before the first pass (ch07 7.5)
        try:
            if ctx.usd_cap_day is None:
                # step 2: role docs, each through the world's latent_hits
                docs = {}
                for r in ROLE_SLOTS:
                    d = observe.obs_doc(obs, r)
                    hits = latent_hits(d)
                    if hits:
                        raise HarnessError('day %d: obs_doc of %s holds latent names %s' % (t, r, hits[:5]))
                    docs[r] = d
                ctx.obs_docs = docs
                ctx.daily_tape.record(t, docs)
                # step 3: route events
                routed, waking = ctx.router.ingest(t, obs.events)
                # step 4: first pass (alarms evaluated on the whole observation; event-alarm hits and flag flips
                # go to the event tape with the routed events; today's alarm results to the briefing)
                first = q.roster(t, routed_events=waking, flags=flags, obs_docs=docs, events=obs.events, obs=obs,
                                 routed=routed)
                ctx.event_tape.record(t, routed, flips=q.flips, hits=q.alarm_events, events=obs.events)
                ctx.alarm_view = q.alarm_view
                self.stats.alarm_rows(q.alarm_records)
                if tw is not None:
                    for r in q.alarm_records:
                        tw.alarm(r['t'], r['role'], r['alarm_id'], r['event'], r['detail'])
                ctx.wake_reasons = q.reasons
                cur = [s for s, _, _, _ in first]
                # steps 6-7: passes
                pass_no = 0
                model = self.model() if cur else None
                ctx.model = model
                while cur:
                    pass_no += 1
                    if pass_no > max_passes(self.params):
                        raise HarnessError('day %d: pass %d exceeds %d' % (t, pass_no, max_passes(self.params)))
                    passes.append(list(cur))
                    ran = []
                    ctx.pass_wake_msgs = []
                    for s in cur:
                        if ctx.usd_cap_day is not None:
                            break
                        rec = wake.run_wake(s, t, pass_no, ctx)
                        self._session_done(rec)
                        ran.append(s)
                    if ran != cur:
                        passes[-1] = list(ran)
                    at_wake += len(ctx.pass_wake_msgs)
                    if ctx.usd_cap_day is not None:
                        break
                    cur = q.next_pass(t, ran, ctx.pass_wake_msgs, ctx.clock)
                # step 8: owner check; step 9: merge
                for s, dr in ctx.drafts.items():
                    bad = trim_to_owner(s, dr.action)
                    if bad:
                        raise HarnessError('day %d: draft of %s holds fields it does not own: %s'
                                           % (t, ROLE_SLOTS[s], bad))
                action = merge_day({s: dr.action for s, dr in ctx.drafts.items()})
                self.stats.merged_action(action)
            # step 10: the two clocks
            self._check_clocks(t)
            # step 11: last wake days, flags, memory hashes, DayRec
            worked = ctx.clock.slots()
            q.end_day(t, worked, flags)
            cash = (obs.books or {}).get('cash')
            self.stats.day(t, passes, ctx.clock, self._day_tools, at_wake,
                           None if cash is None else float(cash))
            if tw is not None:
                self._write_memory()                       # today's commits, then the memo (also a quarter fold)
                clk = ctx.raw_tb.clock
                tw.day(trace.DayRec(t=t, passes=passes, action=trace.encode_action(action),
                                    clock_log=[list(x) for x in clk.log], clock_used=[float(u) for u in clk.used],
                                    ledger=ctx.clock.summary(), complete=True, memory_sha=self.memory_sha()))
                tw.write_cost(self.cost_doc())
            self.stats.deferred_total = ctx.deferred_total
            self.days_acted += 1
            self.last_t = t
            return action
        finally:
            ctx.model = None
            ctx.obs, ctx.raw_tb, ctx.obs_docs, ctx.full_doc = None, None, {}, None
            ctx.drafts = {}
            ctx.session = None

    def _session_done(self, rec):
        extra = rec.pop('_extra')
        role = ROLE_SLOTS[rec['role_i']]
        self.stats.session(rec, extra, self.ctx.notes[role].chars(), self.ctx.memo.chars())
        tools = rec['tools']
        self._day_tools.extend(tools)
        tw = self.tracer()
        if tw is None:
            return
        tool_keys = {f.name for f in dataclasses.fields(trace.ToolRec)}
        call_recs = [trace.CallRec(**c) for c in rec['calls']]
        tool_recs = [trace.ToolRec(**{k: v for k, v in r.items() if k in tool_keys}) for r in tools]
        tw.wake(trace.WakeRec(**dict(rec, calls=call_recs, tools=tool_recs)))
        for a in extra['alarm_rows']:
            tw.alarm(a['t'], a['role'], a['alarm_id'], a['event'], a['detail'])
        self._mem_pending.append((role, list(extra['messages'])))

    # ------------------------------------------------------------------------------------------- memory files
    def _write_memory(self):
        """ch07 7.1 files under <trace_dir>/memory/, written at the end of each day with the DayRec, for the sessions
        committed that day in commit order: notes_<role>.json of each role that committed (rewritten), the new rows
        of archive_<role>.jsonl and messages.jsonl (appended: the messages each session delivered), then
        memo_company.json when the memo changed (rewritten; also after a quarter fold with nobody awake).  So the
        files always match the end of the last complete day (ch07 7.3): a day stopped part-way (api_down) leaves
        nothing on disk."""
        pending, self._mem_pending = self._mem_pending, []
        if self.trace_dir is None:
            return
        ctx = self.ctx
        d = os.path.join(self.trace_dir, 'memory')
        os.makedirs(d, exist_ok=True)
        st = self._mem_files
        done_notes = set()
        for role, msg_ids in pending:
            n = ctx.notes[role]
            if role not in done_notes:
                done_notes.add(role)
                trace.write_json(os.path.join(d, 'notes_%s.json' % role),
                                 dict(role=n.role, text=n.text, handoff=n.handoff, updated_day=n.updated_day,
                                      handoff_day=n.handoff_day, chars=n.chars()))
            done = st['archive'].get(role, 0)
            if len(n.archive) > done:
                _append_jsonl(os.path.join(d, 'archive_%s.jsonl' % role), n.archive[done:])
                st['archive'][role] = len(n.archive)
            if msg_ids:
                mr = ctx.mailroom
                _append_jsonl(os.path.join(d, 'messages.jsonl'), [
                    dict(msg_id=m.msg_id, day_sent=m.day_sent, pass_no=m.pass_no, sender=m.sender, to=list(m.to),
                         text=m.text, refs=list(m.refs), wake=m.wake, delivered=list(mr.delivered_at[m.msg_id]))
                    for m in (mr.messages[i] for i in msg_ids)])
        m = ctx.memo
        key = [id(m), m.version, len(m.delta), len(m.log)]
        if key != st['memo']:
            trace.write_json(os.path.join(d, 'memo_company.json'), memory.disk_docs({}, m)['memo_company.json'])
            st['memo'] = key

    def _check_clocks(self, t):
        """step 10 (ch03 3.5): agent05solo: the world's clock.used == the minutes booked on each world research slot
        (RoleDay.research_by_slot, every slot; 0.0 when no call went there) and the role's research_used == their sum
        (1e-6: two summation orders); clock.log all ok; nothing queued; no Deferred."""
        ctx = self.ctx
        tb = ctx.raw_tb
        clk = tb.clock
        if len(clk.used) != WORLD_RESEARCH_SLOTS:
            raise HarnessError('day %d: the world research clock has %d slots, expected %d'
                               % (t, len(clk.used), WORLD_RESEARCH_SLOTS))
        booked = ctx.clock.research_by_world_slot()
        for r in range(WORLD_RESEARCH_SLOTS):
            if abs(float(clk.used[r]) - booked[r]) > EPS:
                raise HarnessError('day %d: clock.used[%d]=%r but %r research minutes were booked on it'
                                   % (t, r, float(clk.used[r]), booked[r]))
        for s in range(N_ROLES):
            want = ctx.clock.research_used(s)
            if abs(float(clk.used.sum()) - want) > 1e-6:
                raise HarnessError('day %d: clock.used sums to %r but %s booked %r research minutes'
                                   % (t, float(clk.used.sum()), ROLE_SLOTS[s], want))
        bad = [x for x in clk.log if not x[3]]
        if bad:
            raise HarnessError('day %d: clock.log has entries not ok: %s' % (t, bad[:3]))
        if tb.pending():
            raise HarnessError('day %d: the tool box has queued calls' % t)
        if ctx.deferred_total:
            raise HarnessError('day %d: %d Deferred research results' % (t, ctx.deferred_total))

    def memory_sha(self):
        """the four memory hashes of ch07 (notes_<role>, archive_<role>, memo_company, messages)."""
        ctx = self.ctx
        out = {}
        for r in ROLE_SLOTS:
            n = ctx.notes[r]
            out['notes_%s' % r] = trace.sha256_json(trace.canon(dict(text=n.text, handoff=n.handoff)))
            out['archive_%s' % r] = trace.sha256_json(trace.canon(n.archive))
        m = ctx.memo
        out['memo_company'] = trace.sha256_json(trace.canon(dict(version=m.version, frozen=list(m.frozen),
                                                                 delta=list(m.delta))))
        out['messages'] = self._messages_sha()
        return out

    def _messages_sha(self):
        """sha256 of trace.canon(_enc(mailroom.state_doc())), the same bytes, built from each message's canonical JSON
        kept until its delivery or a recipient's status changes: a day re-encodes only new and changed messages
        (the whole-state encoding grew with every message of the episode, quadratic over a run)."""
        mr = self.ctx.mailroom
        cache = self._msg_enc
        rows = []
        for mid, m in mr.messages.items():
            sig = mr.status_sig(m)
            hit = cache.get(mid)
            if hit is None or hit[0] is not m or hit[2] != sig:
                hit = cache[mid] = (m, order_key(m), sig, trace.dumps(trace.canon(_enc(mr.message_doc(m)))))
            rows.append(hit)
        if len(cache) > len(rows):                         # a mailroom replaced as a whole (from_state, tests)
            for mid in [k for k in cache if k not in mr.messages]:
                del cache[mid]
        rows.sort(key=lambda h: h[1])
        return trace.sha256_text('[["messages",[' + ','.join(h[3] for h in rows) + ']]]')

    def cost_doc(self):
        s = self.stats
        return dict(model_id=self.model_id, model_calls=s.model_calls, tok_in=s.tok_in, tok_out=s.tok_out,
                    tok_cache_read=s.tok_cache_read, tok_cache_write_5m=s.tok_cache_write_5m,
                    tok_cache_write_1h=s.tok_cache_write_1h, usd=s.usd, usd_by_role=list(s.usd_by_role),
                    usd_cap=self.usd_cap, usd_cap_day=self.ctx.usd_cap_day, tok_ratio=round(self.ctx.tok_ratio, 4))

    # ------------------------------------------------------------------------------------------- state
    def export_state(self) -> dict:
        """versioned JSON state at a day boundary (ch09 9.7): notes, memo, alarms, plans, mail, tapes, USD."""
        from . import AGENT_VERSION
        ctx = self.ctx
        if ctx.session is not None or ctx.drafts:
            raise HarnessError('export_state: a day is still open')
        keep = ('queue', 'mailroom', 'router', 'event_tape', 'daily_tape', 'notes', 'memo', 'pages', 'usd_total',
                'usd_cap_day', 'deferred_total', 'memory_search_n', 'tok_ratio')
        return dict(format=STATE_FORMAT, agent_version=AGENT_VERSION, world_seed=self.world_seed, rep=self.rep,
                    name=self.name, model_id=self.model_id, last_t=self.last_t, days_acted=self.days_acted,
                    ctx={k: _enc(getattr(ctx, k)) for k in keep}, stats=_enc(self.stats))

    @classmethod
    def from_state(cls, state_json, **kw) -> 'LLMAgent':
        """cross-version fork (ch09 9.7): build from an exported state; today's drafts and passes must be empty."""
        st = state_json if isinstance(state_json, dict) else json.loads(state_json)
        if st.get('format') != STATE_FORMAT:
            raise ValueError('state format %r, expected %r' % (st.get('format'), STATE_FORMAT))
        kw.setdefault('rep', st['rep'])
        agent = cls(st['world_seed'], **kw)
        ctx = agent.ctx
        for k, v in st['ctx'].items():
            setattr(ctx, k, _dec(v))
        ctx.alarms = ctx.queue.alarms
        ctx.queue.params = ctx.params = agent.params
        ctx.mailroom.params = agent.params
        agent.stats = _dec(st['stats'])
        agent.last_t, agent.days_acted = st['last_t'], st['days_acted']
        assert ctx.session is None and not ctx.drafts, 'from_state: drafts and passes must be empty'
        return agent

    def episode_stats(self) -> dict:
        """sessions, failure counters, minutes, tokens, USD, usd_cap_day (read by eval.py at episode end)."""
        out = self.stats.doc()
        out.update(deferred_total=self.ctx.deferred_total, usd_cap_day=self.ctx.usd_cap_day, usd_cap=self.usd_cap,
                   days_acted=self.days_acted, unread_at_end=self.ctx.mailroom.unread_count(),
                   model_id=self.model_id, agent_name=self.name)
        out.update({k: v for k, v in self.ctx.mailroom.stats().items() if k not in out})
        return out

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, None if k in ('_model', '_trace') else copy.deepcopy(v, memo))
        if self.model_spec is None and isinstance(self._model, EchoClient):
            new._model = copy.deepcopy(self._model, memo)    # a given EchoClient: pure Python, copied as it is
        new.ctx.model = None
        new.trace_dir = None                    # a branch writes nowhere until set_trace_dir()
        new.ctx.audit.path = None
        return new


def _append_jsonl(path, rows):
    with open(path, 'a', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(trace.canon(r) if not isinstance(r, dict) else r, ensure_ascii=False,
                                sort_keys=True, default=str) + '\n')


def audit_replay(ep_dir):
    """post-run check (ch06 6.5): each day's decisions.jsonl rows replayed in seq order must equal the Action of that
    day's DayRec (compared as trace.canon JSON).  Returns {days, rows, bad: [[t, [fields]]]}; bad == [] passes."""
    path = os.path.join(ep_dir, 'decisions.jsonl')
    rows = audit.read_rows(path) if os.path.exists(path) else []
    days = trace.read_days(ep_dir)
    base = audit.action_doc(Action())
    bad = []
    for d in days:
        try:
            got = audit.replay_doc(rows, d['t'], base)
        except HarnessError as e:
            bad.append([d['t'], ['replay: %s' % e]])
            continue
        want = d['action']
        diff = sorted(f for f in set(got) | set(want)
                      if trace.dumps(trace.canon(got.get(f))) != trace.dumps(want.get(f)))
        if diff:
            bad.append([d['t'], diff])
    for t in sorted({r['day'] for r in rows} - {d['t'] for d in days}):
        bad.append([t, ['rows without a DayRec']])
    return dict(days=len(days), rows=len(rows), bad=bad)


def prompts_sha256():
    """combined sha256 of every file in agent05solo/prompts/ (sorted names, name and bytes)."""
    import hashlib
    h = hashlib.sha256()
    for name in sorted(os.listdir(wake.PROMPT_DIR)):
        path = os.path.join(wake.PROMPT_DIR, name)
        if os.path.isfile(path):
            h.update(name.encode('utf-8') + b'\0')
            with open(path, 'rb') as fh:
                h.update(fh.read())
            h.update(b'\0')
    return h.hexdigest()
