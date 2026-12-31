"""Replay (ch09 9.5-9.8): TracePolicy, ReplayClient, ReplayDivergence, decode_action; CLI verify / resume / wake / fork.

TracePolicy(ep_dir, check=True): name 'trace'; act(t, obs) replays the day's ToolRecs in seq order on obs.tools with
role=tooling.WORLD_ROLE (None: the world's pool, as RoleToolBox calls it; ToolRec.role_i is the harness slot 0, not the
world slot) (KeyError / ValueError on the known paths caught as RoleToolBox does), checks clock_log and clock_used
(slot by slot) against the DayRec when `check`, and returns decode_action(DayRec.action).  No agent code, no model.
ReplayClient(ep_dir, live=None, live_from_day=None, live_wakes=frozenset(), prices=None, live_at_end=False,
request=None): a ModelClient returning the recorded response for key = (t, pass_no, role_i, turn, attempt); t >=
live_from_day or (t, pass_no, role_i) in live_wakes goes to `live` with the key unchanged; with live_at_end every
recorded call is replayed and the first key the recording does not hold goes live, with every later one (allowed only
once every recorded call was replayed and at a session's first call: the point where a usd_cap or api_down stop ended
the recording); unknown key or request sha256 != recorded prompt_sha -> ReplayDivergence; a recorded error without a
response (BrokenResponse) is raised again; `request` {effort, max_tokens}: a recorded call made with other settings ->
ReplayDivergence.  A replayed call costs its recorded usage at prices.json rates (EchoClient traces: 0), so the soft
ledger and usd_cap run as in the recording.
Key order: a WakeRec stores the model's tool inputs with sorted keys, but some texts render a tool input (or a dict
taken from it) in the order the model wrote it.  A recording that has CallRec.tool_inputs (json.dumps of each tool_use
input in the model's order; wake.py writes it) gives the replayed inputs that order back, and their dicts are proven
(exact_inputs counts them); a replayed reply without them comes back as Turn.inputs_known=False, so the new trace
does not record a key order it does not know.  For an older recording, the key-order repair (attach(agent)): the order-dependent texts a
request can show are the sites: the alarm rows (an alarm's `if` as json.dumps; any text) and, only in the result of
the call itself, the echo of a general tool call (HEAD_TOOLS; wake.run_tool: call_text in the model's top-level order),
its schema error text (unknown keys in input order) and any value of a tool input as RENDERERS draw it (actions.fv,
tooling._fv, json.dumps, actions._short, repr), tool inputs of replayed replies being tracked until their day ends
(only the alarm rows show them later).  On a prompt_sha difference the client tries the key orders of the unproven
dicts held by the sites the request's user texts show (outside a longer site), counting only dicts whose order changes
the text (some swap of two keys does): each dict's orders ranked by how often the proven dicts put each pair of keys
that way (a tool schema's property order as the prior, ties keep the stored order), combinations most likely first
(dicts with the same keys all in one order first), at most REPAIR_LIMIT tries; the orders whose request sha256 equals the recorded
one are the model's: the texts are fixed in place and the dicts reordered in place (the alarm book and the tracked input
alike) and proven when the texts show its whole order (a text cut short, actions._short, shows a start only: such a
dict keeps the order found, unproven).  No order matching = ReplayDivergence.  A matching request proves the dicts
whose whole order it shows.  repairs
lists the repairs; unverified_at_live is the alarms in force with a dict no request proved when the first live call
came.  Live calls: the dicts of a live reply's tool inputs are known (the model's own orders); a request the
recording also holds (day live_from_day's calls, kept for this only) proves orders the same way (as they are when it
already matches; else PROOF_LIMIT tries, no error when none matches); a dict still unproven when a live request first
shows it is set to its most likely order (guessed lists the changed ones), else left as stored.
eval.run_episode(replay_from=EP, live_from_day=d) uses it to resume (ch09 9.7: an api_down stop, or a usd_cap day
re-run with a higher cap): days < d replay, day d on is the live model; without live_from_day it replays the whole
episode (verify).
Layer 6: imports agent, trace, model, roles, actions and tooling (the renderers); sim05 names allowed:
run.run_policy / branch_run, world.load_world, interface, sim.Sim.
"""
import copy
import dataclasses
import functools
import hashlib
import heapq
import itertools
import json
import math
import re

from sim05.interface import (RFQ, Action, Counter, Inquiry, PurchaseOrder, SampleOrder, ShipmentBooking,
                             ThreePLChoice, WholesaleOrder, WholesaleReturn)

from . import actions as A, tooling as TL, trace
from .agent import observe as O
from .model import BrokenResponse, RequestRejected, Turn, price_entry, usage_usd
from .roles import DICT_FIELDS, GENERAL_TOOLS, ROLE_SLOTS, load_prices

_REQUEST = dict(inquiries=Inquiry, rfqs=RFQ, samples=SampleOrder, counters=Counter, purchase_orders=PurchaseOrder,
                bookings=ShipmentBooking, wholesale_orders=WholesaleOrder, wholesale_returns=WholesaleReturn,
                threepl=ThreePLChoice)


class ReplayDivergence(Exception):
    """(t, field, expected, actual) of the first difference."""

    def __init__(self, t, field, expected, actual):
        super().__init__('day %s, %s: expected %r, got %r' % (t, field, expected, actual))
        self.t, self.field, self.expected, self.actual = t, field, expected, actual


def _key(k):
    return tuple(k) if isinstance(k, list) else k


def _request(cls, pairs):
    kw = {k: v for k, v in pairs}
    if 'lines' in kw:
        kw['lines'] = {k: v for k, v in kw['lines']}
    return cls(**kw)


def decode_action(enc):
    """inverse of trace.encode_action (dict pairs -> dicts, TermId lists -> tuples, request pairs -> dataclasses)."""
    a = Action()
    for f in dataclasses.fields(Action):
        v = enc[f.name]
        if f.name in DICT_FIELDS:
            v = {_key(k): x for k, x in v}
        elif f.name in _REQUEST and v is not None:
            cls = _REQUEST[f.name]
            v = _request(cls, v) if f.name == 'threepl' else [_request(cls, e) for e in v]
        setattr(a, f.name, v)
    return a


class TracePolicy:
    name = 'trace'

    def __init__(self, ep_dir: str, check: bool = True):
        self.ep_dir, self.check = ep_dir, check

    def act(self, t: int, obs) -> Action:
        raise NotImplementedError('M2: TracePolicy.act (ch09 9.5)')


def request_sha(system, messages, tools):
    """sha256 of one model request as wake.py records it in CallRec.prompt_sha (= wake._sha of the same dict)."""
    x = dict(system=system, messages=messages, tools=tools)
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                     default=str).encode('utf-8')).hexdigest()


def _is_echo(model_id):
    return model_id == 'echo' or str(model_id).startswith('echo:')


REPAIR_LIMIT = 50000                  # key-order combinations tried for one replayed request
PROOF_LIMIT = 2000                    # ... for one live request the recording also holds
ORDERS_MAX = 40320                    # key orders of one dict (8!) searched in full; a bigger dict: the near ones


def _json(v):
    return json.dumps(v, ensure_ascii=False)


# how model-facing texts render a value of a tool input in its key order: actions.fv (action and general tool echoes),
# tooling._fv (research echoes), json.dumps (alarm cells), actions._short (schema errors, cut at 40 characters), repr
# (alarm check errors: op=%r, fn=%r)
RENDERERS = (A.fv, TL._fv, _json, A._short, repr)
# the tools whose echo is call_text of the input in the model's top-level order (wake.GENERAL; withdraw_draft's echo,
# the action and the research echoes have fixed orders)
HEAD_TOOLS = tuple(t for t in GENERAL_TOOLS if t != 'withdraw_draft')


def _dicts(x, out):
    """every dict with two keys or more in x (recursively), outer first."""
    if isinstance(x, dict):
        if len(x) > 1:
            out.append(x)
        for v in x.values():
            _dicts(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _dicts(v, out)
    return out


def _nodes(x, out):
    """x and every value inside it that holds a dict with two keys or more, outer first."""
    if _dicts(x, []):
        out.append(x)
        for v in (x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()):
            _nodes(v, out)
    return out


def _set_order(d, order):
    """give the dict d (in place) the key order `order` (its own keys)."""
    vals = dict(d)
    d.clear()
    for k in order:
        d[k] = vals[k]


def _best_first(scores):
    """index tuples into lists of scores (each list best first) in order of decreasing total score; ties: smaller index
    sum, then lexicographic."""
    start = (0,) * len(scores)
    heap, seen = [(-sum(s[0] for s in scores), 0, start)], {start}
    while heap:
        neg, n, idx = heapq.heappop(heap)
        yield idx
        for j, s in enumerate(scores):
            i = idx[j] + 1
            if i < len(s):
                nxt = idx[:j] + (i,) + idx[j + 1:]
                if nxt not in seen:
                    seen.add(nxt)
                    heapq.heappush(heap, (neg + s[i - 1] - s[i], n + 1, nxt))


def _near(seeds, n_swaps=2):
    """the orders at most n_swaps adjacent swaps away from the seeds (seeds first)."""
    out, front = list(dict.fromkeys(seeds)), list(dict.fromkeys(seeds))
    seen = set(out)
    for _ in range(n_swaps):
        nxt = []
        for o in front:
            for i in range(len(o) - 1):
                x = o[:i] + (o[i + 1], o[i]) + o[i + 2:]
                if x not in seen:
                    seen.add(x)
                    nxt.append(x)
        out += nxt
        front = nxt
    return out


def _user_texts(messages):
    """(holder, field, owner) of every text the user messages carry: the briefing and other texts (owner None) and
    the tool results (owner: the tool_use block of the assistant message before that the result answers; wake.py
    sends one result per call, in the order of the calls)."""
    out, calls = [], []
    for m in messages:
        c = m.get('content')
        if m.get('role') == 'assistant':
            calls = [b for b in c if isinstance(b, dict) and b.get('type') == 'tool_use'] if isinstance(c, list) else []
            continue
        if m.get('role') != 'user':
            continue
        if isinstance(c, str):
            out.append((m, 'content', None))
        else:
            n = 0
            for b in c or ():
                if b.get('type') == 'text':
                    out.append((b, 'text', None))
                elif b.get('type') == 'tool_result':
                    tid = b.get('tool_use_id')
                    owner = calls[n] if n < len(calls) and calls[n].get('id') == tid else \
                        next((x for x in calls if x.get('id') == tid), None)
                    n += 1
                    cc = b.get('content')
                    if isinstance(cc, str):
                        out.append((b, 'content', owner))
                    else:
                        out += [(x, 'text', owner) for x in cc or () if x.get('type') == 'text']
        calls = []
    return out


def _groups(texts, sites):
    """[(holder, field, regex, {text: site})] for the texts a site may be in: an alarm row anywhere, a rendering of a
    tool input only in its own call's result (where it wins over an alarm row with the same text); the regex takes
    the longest text first (a text inside a longer one is not matched)."""
    alarm, per = [s for s in sites if s.scope is None], {}
    for s in sites:
        if s.scope is not None:
            per.setdefault(s.scope, []).append(s)
    cache, out = {}, []
    for h, f, o in texts:
        sc = None if o is None else id(o)
        if sc not in cache:
            m = {x.old: x for x in alarm + per.get(sc, [])}
            cache[sc] = (_pattern(list(m)), m) if m else None
        if cache[sc] is not None:
            out.append((h, f) + cache[sc])
    return out


def _alarm_row(aid, cond):
    """the start of an alarm's row in the alarm table (observe.alarm_rows, page_lines)."""
    return '| %s | %s |' % (O._cell(aid, True), O._cell(json.dumps(O.jsonify(cond), ensure_ascii=False)))


def _head(name, inp):
    """the echo of a general tool call (wake.run_tool: the model's own top-level key order)."""
    return A.call_text(name, dict(A.ACTION_DEFAULTS.get(name, {}), **inp))


def _schema_error(name, inp, slot):
    """the schema error text of a tool call (wake.run_tool: '参数不合 schema：<this>'; unknown keys in input order)."""
    return A.check_schema(name, inp, slot)


def _pattern(olds):
    """one regex for the texts `olds`, longest first (a text inside a longer one that is shown is not matched)."""
    return re.compile('|'.join(re.escape(o) for o in sorted(olds, key=len, reverse=True)))


def _schema_orders(x, node, out):
    """id(dict) -> (dict, property order of its schema node) for the dicts of a tool input x."""
    if not isinstance(node, dict):
        return out
    if 'anyOf' in node:
        alts = [a for a in node['anyOf'] if isinstance(a, dict) and
                (a.get('type') == 'object') == isinstance(x, dict) and (a.get('type') == 'array') == isinstance(x, list)]
        return _schema_orders(x, alts[0], out) if alts else out
    if isinstance(x, dict):
        props = node.get('properties') or {}
        if props:
            out[id(x)] = (x, list(props))
        for k, v in x.items():
            _schema_orders(v, props.get(k), out)
    elif isinstance(x, list):
        for v in x:
            _schema_orders(v, node.get('items'), out)
    return out


class _Site:
    """one order-dependent rendering a request shows: its text now, render() after a reorder, the dicts in it, what
    it is (('alarm', id, condition) or ('input', tracked input)) and where it can be (None: any text; else id of the
    tool_use block whose result holds it)."""
    __slots__ = ('old', 'render', 'dicts', 'label', 'scope')

    def __init__(self, old, render, dicts, label, scope=None):
        self.old, self.render, self.dicts, self.label, self.scope = old, render, dicts, label, scope


def _combos(dims, rs, limit):
    """index tuples into the dims' ranked orders (rs: [(orders, scores)]), most likely first.  While some dims have
    the same keys, first (at most limit // 10) the combinations giving all of them one order (a model writes alike
    dicts alike), then every combination not tried yet."""
    groups = {}
    for j, d in enumerate(dims):
        groups.setdefault(frozenset(d), []).append(j)
    tried = set()
    if len(groups) < len(dims):
        gl, g_orders, g_scores = list(groups.values()), [], []
        pos = [{o: i for i, o in enumerate(r[0])} for r in rs]
        for js in gl:
            orders = [o for o in rs[js[0]][0] if all(o in pos[j] for j in js)]
            sc = [sum(rs[j][1][pos[j][o]] for j in js) for o in orders]
            idx = sorted(range(len(orders)), key=lambda i: (-sc[i], i))
            g_orders.append([orders[i] for i in idx])
            g_scores.append([sc[i] for i in idx])
        for n, gi in enumerate(_best_first(g_scores)):
            if n >= limit // 10:
                break
            out = [0] * len(dims)
            for js, go, i in zip(gl, g_orders, gi):
                for j in js:
                    out[j] = pos[j][go[i]]
            out = tuple(out)
            tried.add(out)
            yield out
    for idx in _best_first([r[1] for r in rs]):
        if idx not in tried:
            yield idx


class ReplayClient:
    def __init__(self, ep_dir: str, live=None, live_from_day=None, live_wakes=frozenset(), prices=None,
                 live_at_end=False, request=None):
        if live_at_end and live_from_day is not None:
            raise ValueError('live_at_end and live_from_day exclude each other')
        self.ep_dir, self.live = ep_dir, live
        self.live_from_day = None if live_from_day is None else int(live_from_day)
        self.live_at_end = bool(live_at_end)
        self.request = None if request is None else dict(request)
        self.live_wakes = frozenset(tuple(int(x) for x in w) for w in live_wakes)
        self.model_id = trace.read_meta(ep_dir)['model_id']
        if live is not None and getattr(live, 'model_id', None) != self.model_id:
            raise ValueError('live client %r is not the recorded model %r'
                             % (getattr(live, 'model_id', None), self.model_id))
        self.price = None if _is_echo(self.model_id) else price_entry(
            load_prices() if prices is None else prices, self.model_id)
        self._calls, self._proof, self._used = {}, {}, set()
        for w in trace.read_wakes(ep_dir, upto_t=self.live_from_day):
            for c in w.get('calls') or ():
                k = (int(w['t']), int(w['pass_no']), int(w['role_i']), int(c['turn']), int(c['attempt']))
                if self.live_from_day is not None and k[0] >= self.live_from_day:
                    self._proof[k] = c['prompt_sha']         # day d: its requests prove key orders, never replayed
                else:
                    self._calls[k] = c
        self.replayed, self.live_calls, self.live_usd = 0, 0, 0.0
        self.switched_at = None                              # the first live key
        self._agent = None
        self._inputs = []                  # [{key, block, t, name, inp, blk}] the day's replayed tool inputs, order
                                           # unknown (blk: the tool_use block, whose result shows their echoes)
        self._schema = {}                  # id -> (dict of a tracked input, property order of its schema node)
        self._proven = {}                  # id -> dict whose key order a matching request (or the trace) proved
        self._pairs = {}                   # (key a, key b) -> proven dicts with a before b
        self.repairs = []                  # [{key, alarms: {id: condition}, inputs: [{call, block, tool, input}]}]
        self.unverified_at_live = None     # [(role, alarm id)] at the first live call
        self._guessed = {}                 # id -> dict set to its most likely order at a live call
        self.guessed = []                  # [{key, role, alarm | tool + call + block, order (json.dumps)}]
        self.exact_inputs = 0              # replayed tool inputs whose key order the trace kept (tool_inputs)

    def attach(self, agent):
        """the LLMAgent this client serves: its alarm book is what the key-order repair reads and reorders."""
        self._agent = agent

    def _alarm_conds(self, slot):
        """[(alarm id, condition dict)] the slot's alarm block shows (observe.alarm_rows: alarms in force plus the
        definitions the alarm view still reports)."""
        ctx = self._agent.ctx
        role = ROLE_SLOTS[slot]
        alarms = O._by_role(O._ctx(ctx, 'alarms'), role) or {}
        view = O._by_role(O._ctx(ctx, 'alarm_view'), role) or {}
        out = []
        for aid in sorted(set(alarms) | set(view)):
            al = alarms.get(aid)
            v = view.get(aid)
            if al is None:
                al = (v.get('alarm') if isinstance(v, dict) else None) or {}
            if isinstance(al.get('if'), (dict, list)) and _dicts(al['if'], []):
                out.append((aid, al['if']))
        return out

    def _sites(self, slot, texts):
        """[_Site] the user texts show: the slot's alarm rows (any text) and the renderings (RENDERERS, a general
        tool's echo, its schema error) of a tracked tool input in its own call's result, each kept only where the
        texts show it outside a longer one."""
        by = {}
        for h, f, o in texts:
            by.setdefault(None, []).append(h[f])
            if o is not None:
                by.setdefault(id(o), []).append(h[f])
        blob = {sc: '\x00'.join(v) for sc, v in by.items()}
        cands = []
        if self._agent is not None:
            for aid, cond in self._alarm_conds(slot):
                cands.append((None, functools.partial(_alarm_row, aid, cond), cond, ('alarm', aid, cond)))
        for r in self._inputs:
            sc = id(r['blk'])
            if sc not in blob:
                continue                                     # the request does not hold its call's result
            if r['name'] in HEAD_TOOLS:
                cands.append((sc, functools.partial(_head, r['name'], r['inp']), r['inp'], ('input', r)))
            cands.append((sc, functools.partial(_schema_error, r['name'], r['inp'], r['key'][2]), r['inp'],
                          ('input', r)))
            for node in _nodes(r['inp'], []):
                cands += [(sc, functools.partial(f, node), node, ('input', r)) for f in RENDERERS]
        out, seen = [], set()
        for sc, render, root, label in cands:
            try:
                old = render()
            except (TypeError, ValueError):
                continue
            if old and isinstance(old, str) and (sc, old) not in seen and old in blob.get(sc, ''):
                seen.add((sc, old))
                out.append(_Site(old, render, _dicts(root, []), label, sc))
        if not out:
            return out
        hit = set()
        for h, f, pat, m in _groups(texts, out):
            hit.update(id(m[x.group(0)]) for x in pat.finditer(h[f]))
        return [s for s in out if id(s) in hit]

    def _open(self, sites, skip, whole=False):
        """the dicts of the sites, not in skip, whose key order changes a site's text (some swap of two keys does:
        a schema error shows the unknown keys only); whole: only those whose whole order the texts show (every swap
        of two neighbouring keys changes one; a text cut short shows a start only)."""
        out, seen = [], set()
        for s in sites:
            for d in s.dicts:
                if id(d) in seen or id(d) in skip:
                    continue
                seen.add(id(d))
                mine = [x for x in sites if any(y is d for y in x.dicts)]
                olds = [x.old for x in mine]
                keep = tuple(d)
                pairs = [(i, i + 1) for i in range(len(keep) - 1)] if whole else \
                    list(itertools.combinations(range(len(keep)), 2))
                shows = []
                for i, j in pairs:
                    o = list(keep)
                    o[i], o[j] = o[j], o[i]
                    _set_order(d, o)
                    shows.append([x.render() for x in mine] != olds)
                    _set_order(d, keep)
                    if shows[-1] and not whole:
                        break
                if (all if whole else any)(shows):
                    out.append(d)
        return out

    def _prove_shown(self, sites, dims=None):
        """prove the dicts (of `dims`, default all) whose whole order a site of the matching request shows."""
        ok = {id(d) for d in self._open(sites, self._proven, whole=True)}
        for d in (dims if dims is not None else [x for s in sites for x in s.dicts]):
            if id(d) in ok:
                self._prove_dict(d)

    def _prove_dict(self, d):
        if id(d) in self._proven:
            return
        self._proven[id(d)] = d
        ks = list(d)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                self._pairs[ks[i], ks[j]] = self._pairs.get((ks[i], ks[j]), 0) + 1

    def _ranked(self, d):
        """(orders, log scores): d's key orders, most likely first: by how often the proven dicts put each pair of keys in that order, the
        schema's property order (tracked inputs) as a prior; ties keep the present order first.  All orders up to
        8 keys, else the ones within two adjacent swaps of the present and the schema order."""
        keys = tuple(d)
        sch = self._schema.get(id(d))
        pos = {} if sch is None else {k: i for i, k in enumerate(sch[1])}
        lp = {}
        for a in keys:
            for b in keys:
                if a != b:
                    prior = 0.5 if a not in pos or b not in pos else (0.8 if pos[a] < pos[b] else 0.2)
                    n_ab, n_ba = self._pairs.get((a, b), 0), self._pairs.get((b, a), 0)
                    lp[a, b] = math.log((n_ab + 2 * prior) / (n_ab + n_ba + 2))
        if math.factorial(len(keys)) <= ORDERS_MAX:
            cands = list(itertools.permutations(keys))
        else:
            seeds = [keys] + ([tuple(sorted(keys, key=lambda x: pos.get(x, len(pos))))] if pos else [])
            cands = _near(seeds)
        n = len(keys)
        sc = [sum(lp[o[i], o[j]] for i in range(n) for j in range(i + 1, n)) for o in cands]
        idx = sorted(range(len(cands)), key=lambda i: (-sc[i], i))
        return [cands[i] for i in idx], [sc[i] for i in idx]

    def _search(self, system, messages, tools, texts, sites, dims, want, limit):
        """True when some key orders of `dims` (most likely combinations first; at most `limit`) make the request
        sha256 `want`: the dicts and the texts keep them; else False with both as they were."""
        rs = [self._ranked(d) for d in dims]
        ranked = [r[0] for r in rs]
        stored = [tuple(d) for d in dims]
        base = [(h, f, h[f], pat, m) for h, f, pat, m in _groups(texts, sites) if pat.search(h[f])]
        for n, idx in enumerate(_combos(dims, rs, limit)):
            if n >= limit:
                break
            for d, r, i in zip(dims, ranked, idx):
                _set_order(d, r[i])
            new = {id(s): s.render() for s in sites}
            for h, f, txt, pat, m in base:
                h[f] = pat.sub(lambda x, m=m: new[id(m[x.group(0)])], txt)
            if request_sha(system, messages, tools) == want:
                for s in sites:
                    s.old = new[id(s)]                       # the sites as the texts now show them
                return True
        for d, o in zip(dims, stored):
            _set_order(d, o)
        for h, f, txt, _, _ in base:
            h[f] = txt
        return False

    def _labels(self, sites, dims):
        """the alarms {id: condition} and the tracked inputs whose sites hold one of `dims`."""
        ids = {id(d) for d in dims}
        alarms, inputs = {}, []
        for s in sites:
            if not any(id(d) in ids for d in s.dicts):
                continue
            if s.label[0] == 'alarm':
                alarms[s.label[1]] = s.label[2]
            elif not any(r is s.label[1] for r in inputs):
                inputs.append(s.label[1])
        return alarms, inputs

    def _entry(self, k, sites, dims):
        alarms, inputs = self._labels(sites, dims)
        return dict(key=list(k), alarms={a: _json(c) for a, c in alarms.items()},
                    inputs=[dict(call=list(r['key']), block=r['block'], tool=r['name'], input=_json(r['inp']))
                            for r in inputs])

    def _prove(self, slot, messages):
        self._prove_shown(self._sites(slot, _user_texts(messages)))

    def _repair(self, system, messages, tools, k, want, limit=REPAIR_LIMIT):
        """True when some key order of the unproven dicts the request shows (alarm conditions, tracked tool inputs)
        makes its sha256 `want` (texts and dicts then fixed in place, the dicts proven)."""
        texts = _user_texts(messages)
        sites = self._sites(k[2], texts)
        dims = self._open(sites, self._proven)
        if not dims or not self._search(system, messages, tools, texts, sites, dims, want, limit):
            return False
        self._prove_shown(sites, dims)                       # a dict shown only cut keeps its order, unproven
        self.repairs.append(self._entry(k, sites, dims))
        return True

    def _unverified(self):
        if self._agent is None:
            return None
        return [(ROLE_SLOTS[s], aid) for s in range(len(ROLE_SLOTS)) for aid, cond in self._alarm_conds(s)
                if any(id(d) not in self._proven for d in _dicts(cond, []))]

    def _is_live(self, k):
        if (self.live_from_day is not None and k[0] >= self.live_from_day) or k[:3] in self.live_wakes:
            return True
        if not self.live_at_end:
            return False
        if self.switched_at is not None:
            return True
        if k in self._calls or len(self._used) < len(self._calls):
            return False                                     # not the end yet (a missing key: divergence)
        if (k[3], k[4]) != (1, 1):
            raise ReplayDivergence(k[0], 'end of the recording at %r' % (k,), "a session's first call", k)
        return True

    def _fix_live(self, system, messages, tools, k):
        """the key orders of the unproven dicts a live request shows: proven by the recorded request of the same key
        when there is one, else each set to its most likely order (texts and dicts fixed in place)."""
        texts = _user_texts(messages)
        sites = self._sites(k[2], texts)
        dims = self._open(sites, set(self._proven) | set(self._guessed))
        if not dims:
            return
        want = self._proof.get(k)
        if want is not None:
            same = request_sha(system, messages, tools) == want
            if same or self._search(system, messages, tools, texts, sites, dims, want, PROOF_LIMIT):
                self._prove_shown(sites, dims)
                if not same:
                    self.repairs.append(self._entry(k, sites, dims))
                for d in dims:                               # shown cut: keeps the order the recording shows
                    if id(d) not in self._proven:
                        self._guessed[id(d)] = d
                return
        changed = []
        for d in dims:
            best = self._ranked(d)[0][0]
            self._guessed[id(d)] = d
            if best != tuple(d):
                _set_order(d, best)
                changed.append(d)
        if not changed:
            return                                           # no evidence for other orders: as stored
        new = {id(s): s.render() for s in sites}
        for h, f, pat, m in _groups(texts, sites):
            h[f] = pat.sub(lambda x, m=m: new[id(m[x.group(0)])], h[f])
        alarms, inputs = self._labels(sites, changed)
        role = ROLE_SLOTS[k[2]]
        self.guessed += [dict(key=list(k), role=role, alarm=a, order=_json(c)) for a, c in alarms.items()]
        self.guessed += [dict(key=list(k), role=role, tool=r['name'], call=list(r['key']), block=r['block'],
                              order=_json(r['inp'])) for r in inputs]

    def _restore_inputs(self, k, rec, content):
        """True when the trace kept the model's key order of the reply's tool inputs (CallRec.tool_inputs, json.dumps
        of each tool_use input): the inputs get it and are proven."""
        kept = rec.get('tool_inputs')
        if kept is None:
            return False
        uses = [b for b in content if isinstance(b, dict) and b.get('type') == 'tool_use']
        if len(kept) != len(uses):
            raise ReplayDivergence(k[0], 'tool_inputs of %r' % (k,), len(uses), len(kept))
        for b, s in zip(uses, kept):
            x = json.loads(s)
            if trace.dumps(x) != trace.dumps(b.get('input')):
                raise ReplayDivergence(k[0], 'tool_inputs of %r' % (k,), b.get('input'), x)
            if 'input' in b:
                b['input'] = x
            for d in _dicts(x, []):
                self._prove_dict(d)
        self.exact_inputs += len(uses)
        return True

    def _expire(self, t):
        """drop the tracked inputs of days before t (their echoes and notes are shown on their own day)."""
        self._inputs = [r for r in self._inputs if r['t'] == t]
        keep = {id(d) for r in self._inputs for d in _dicts(r['inp'], [])}
        self._schema = {i: v for i, v in self._schema.items() if i in keep}

    def _track(self, k, content, tools, exact):
        """keep the reply's tool inputs (when the trace lost their key order) for the repair until the day ends."""
        if exact:
            return
        schemas = {t.get('name'): t.get('input_schema') for t in tools or () if isinstance(t, dict)}
        uses = [b for b in content if isinstance(b, dict) and b.get('type') == 'tool_use']
        for i, b in enumerate(uses):
            inp = b.get('input')
            if isinstance(inp, dict) and _dicts(inp, []):
                self._inputs.append(dict(key=k, block=i, t=k[0], name=b.get('name'), inp=inp, blk=b))
                _schema_orders(inp, schemas.get(b.get('name')), self._schema)

    def see(self, slot, t, doc):
        """passed on to a live client that reads the role's doc (EchoClient)."""
        f = getattr(self.live, 'see', None)
        if callable(f):
            f(slot, t, doc)

    def turn(self, system: list, messages: list, tools: list, key=None):
        if key is None or len(key) != 5:
            raise ValueError('ReplayClient needs key = (t, pass_no, role_i, turn, attempt)')
        k = tuple(int(x) for x in key)
        if self._inputs and self._inputs[0]['t'] != k[0]:
            self._expire(k[0])
        if self._is_live(k):
            if self.live is None:
                raise ReplayDivergence(k[0], 'live client for %r' % (k,), 'a live client', None)
            if self.switched_at is None:
                self.switched_at = k
                self.unverified_at_live = self._unverified()
            self._fix_live(system, messages, tools, k)
            self.live_calls += 1                             # counted when sent, like a replayed call
            out = self.live.turn(system, messages, tools, key=key)
            self.live_usd += float(out.usd or 0.0)
            if getattr(out, 'inputs_known', True) and isinstance(out.content, list):
                for b in out.content:                        # the live model's own key orders: known
                    if isinstance(b, dict) and b.get('type') == 'tool_use':
                        for d in _dicts(b.get('input'), []):
                            self._prove_dict(d)
            return out
        rec = self._calls.get(k)
        if rec is None:
            raise ReplayDivergence(k[0], 'call key', 'no recorded call', k)
        if self.request is not None and isinstance(rec.get('request'), dict):
            got = {f: rec['request'].get(f) for f in self.request}
            if got != self.request:
                raise ReplayDivergence(k[0], 'request settings of %r' % (k,), got, self.request)
        sha = request_sha(system, messages, tools)
        if sha != rec['prompt_sha'] and not self._repair(system, messages, tools, k, rec['prompt_sha']):
            raise ReplayDivergence(k[0], 'prompt_sha of %r' % (k,), rec['prompt_sha'], sha)
        self._prove(k[2], messages)
        self._used.add(k)
        self.replayed += 1
        resp = rec.get('response')
        if resp is None:
            err = str(rec.get('error') or '')
            if err.startswith('parse:'):
                raise BrokenResponse(err[len('parse:'):])
            if err.startswith('too_long:'):                  # the API rejected the request as over the window
                raise RequestRejected(err[len('too_long:'):])
            raise ReplayDivergence(k[0], 'response of %r' % (k,), 'a recorded response', err or None)
        usage = copy.deepcopy(rec.get('usage') or {})
        usd = 0.0 if self.price is None else usage_usd(usage, self.price)
        content = copy.deepcopy(resp['content'])
        exact = isinstance(content, list) and self._restore_inputs(k, rec, content)
        if isinstance(content, list):
            self._track(k, content, tools, exact)
        return Turn(content, resp['stop_reason'], usage, usd, self.model_id, str(resp.get('id') or ''),
                    inputs_known=exact)


def main(argv=None) -> int:
    """python3 -m agent05solo.replay verify|resume|wake|fork --episode EP ... (ch09 9.6-9.8)."""
    raise NotImplementedError('M2: replay CLI (ch09)')


if __name__ == '__main__':
    raise SystemExit(main())
