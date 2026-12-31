"""Model clients (ch08, ch10.5): the ModelClient protocol, AnthropicClient, EchoClient, usage -> USD soft ledger.

Fixed request settings (ch10.5), built by build_request() for both clients: tool_choice {'type': 'auto'}; action tool
schemas strict: true (as in tools.json); no temperature / top_p / top_k; no thinking parameter (adaptive by default);
explicit output_config.effort (params 'high'); the last system block carries cache_control {'type': 'ephemeral',
'ttl': '1h'} and the request a top-level cache_control {'type': 'ephemeral'} (5 minutes; 1h breakpoint before 5m);
no server-side fallback.  SDK 0.76 has no output_config / top-level cache_control arguments, so both travel in
extra_body.  served_model != model_id -> ModelMismatch (model_mismatch, episode void).
Failures: refusal, max_tokens, broken response = transport failures, at most `attempts` (3) tries per model call
(wake.py counts parse_retry / refusal / wake_failed).  HTTP errors and timeouts: SDK max_retries=2, then our backoff
(30 s doubling, <= 300 s each, <= 1800 s in total), then ApiDown.  Other 4xx = RequestRejected (harness_error).
EchoClient: offline, deterministic, script-driven by key = (t, pass_no, role_i, turn, attempt) and the request; the
step of a session is the number of assistant messages already in `messages`.  Current observed values come from
see(role, t, doc) (any mapping, e.g. the role's obs_doc) or, without it, from 'name: value' text of the session's
first user message.  Offline usage: prefix split at the request's cache_control breakpoints (20-block lookback), a
sha256 cache table that never expires, est_tokens counts, usd 0; usage['offline'] (not an API key) adds the request's
total input and its static prefix (tools + system) so the ch08 8.9 cache structure check (cache_check) runs on the
trace alone.  Scripts (ch12 12.3): default, oversleep, tomorrow, noend, none, burn, repeat, dup, overspend
(agent05solo: one role 'solo' doing the work of agent05's seven areas; 'spam', a wake=True message to the six other
roles, does not exist here: there are no other roles and no messages).
`python3 -m agent05solo.model cache-check <episode dir>` runs the structure check on an EchoClient trace.
Layer 0: imports no agent05solo module (prices come from the caller); only `anthropic` (lazily) and the stdlib.
"""
import copy
import dataclasses
import gzip
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Protocol

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROLE_SLOTS = ('solo',)                                                            # = roles.ROLE_SLOTS (layer 0)
AREAS = ('ops', 'merch', 'controller', 'gm', 'cs', 'sourcing', 'growth')           # = roles.AREAS (layer 0)
BACKOFF = dict(initial_s=30.0, max_wait_s=300.0, total_s=1800.0)                  # = params 'backoff' (ch09 9.1)
LOOKBACK = 20                                                                     # cache hit lookback, blocks


class ApiDown(RuntimeError):
    """the API stayed unavailable after SDK retries and our backoff; eval.py stops with stopped='api_down'."""


class RequestRejected(RuntimeError):
    """a non-retryable HTTP error (4xx other than 408 / 409 / 429): our request is wrong -> harness_error."""


class BrokenResponse(RuntimeError):
    """the SDK could not validate the response: a transport failure (wake.py retries up to `attempts`)."""


class ModelMismatch(RuntimeError):
    """the API served another model than requested (model_mismatch: the episode is void).  .turn holds the reply."""

    def __init__(self, turn, wanted):
        super().__init__('served model %r, requested %r' % (turn.served_model, wanted))
        self.turn, self.wanted = turn, wanted


@dataclass
class Turn:
    content: list                # response.content as returned; sent back unchanged on the next call
    stop_reason: str             # 'tool_use' | 'end_turn' | 'max_tokens' | 'refusal'
    usage: dict                  # API usage as returned (cache_creation split into 5m / 1h)
    usd: float                   # soft ledger from prices.json; never charged to business cash
    served_model: str            # response.model
    msg_id: str = ''             # response.id; the decisions.jsonl `msg` of the writes it made (ch06 6.5)
    inputs_known: bool = True    # the tool inputs have the model's key order (False: replayed from a trace that lost it)


class ModelClient(Protocol):
    def turn(self, system: list, messages: list, tools: list, key=None) -> Turn:
        """one model call.  key = (t, pass_no, role_i, turn, attempt), turn counted in the session, attempt 1..3."""
        ...


def usage_usd(usage, price):
    """USD of one call from API usage and one prices.json model entry (USD per million tokens).  Haiku's
    long_context rates replace input / output (and the cache rates it names) when the call's input tokens (incl. cache) exceed the threshold."""
    u = usage or {}
    cc = u.get('cache_creation') or {}
    w5 = cc.get('ephemeral_5m_input_tokens', 0) or 0
    w1 = cc.get('ephemeral_1h_input_tokens', 0) or 0
    if not cc:
        w5 = u.get('cache_creation_input_tokens', 0) or 0
    inp, out = u.get('input_tokens', 0) or 0, u.get('output_tokens', 0) or 0
    read = u.get('cache_read_input_tokens', 0) or 0
    p_in, p_out = price['input'], price['output']
    p_read, p_w5, p_w1 = price['cache_read'], price['cache_write_5m'], price['cache_write_1h']
    lc = price.get('long_context')
    if lc and inp + read + w5 + w1 > lc['above_input_tokens']:
        p_in, p_out = lc['input'], lc['output']
        p_read, p_w5, p_w1 = lc.get('cache_read', p_read), lc.get('cache_write_5m', p_w5), lc.get('cache_write_1h', p_w1)
    return (inp * p_in + out * p_out + read * p_read + w5 * p_w5 + w1 * p_w1) / 1e6


def price_entry(prices, model_id):
    """one model's price entry from the whole prices.json dict ({'models': {...}}), a {model_id: entry} dict, or the
    entry itself."""
    if prices is None:
        raise ValueError('no prices given for %r' % (model_id,))
    if 'input' in prices:
        return prices
    table = prices.get('models', prices)
    if model_id not in table:
        raise ValueError('prices have no entry for %r' % (model_id,))
    return table[model_id]


def build_request(model, system, messages, tools, effort='high', max_tokens=16000):
    """keyword arguments of messages.create for one call (ch10.5).  system: str or list of text blocks (deep-copied;
    the last block gets the 1h breakpoint); tools: x- metadata dropped; messages passed through unchanged."""
    sys_blocks = [{'type': 'text', 'text': system}] if isinstance(system, str) else copy.deepcopy(list(system or ()))
    if sys_blocks:
        sys_blocks[-1]['cache_control'] = {'type': 'ephemeral', 'ttl': '1h'}
    api_tools = [{k: v for k, v in t.items() if not k.startswith('x-')} for t in tools]
    return dict(model=model, max_tokens=int(max_tokens), system=sys_blocks, messages=messages, tools=api_tools,
                tool_choice={'type': 'auto'},
                extra_body={'output_config': {'effort': effort}, 'cache_control': {'type': 'ephemeral'}})


def _retryable_status(code):
    return code in (408, 409, 429) or code >= 500


class AnthropicClient:
    """the official SDK client (ch10.5).  Constructed without network; the SDK client is built on the first turn().
    base_url / api_key: an endpoint that speaks the Anthropic Messages format (e.g. Tinker's) and its key; both None =
    the SDK defaults.  Such an endpoint may ignore cache_control and report no cache writes (usd then counts none)."""

    def __init__(self, model_id: str, prices: dict, effort: str = 'high', max_tokens: int = 16000,
                 timeout_s: float = 120.0, max_retries: int = 2, *, backoff=None, sleep=None, client=None,
                 base_url=None, api_key=None):
        self.model_id, self.prices, self.effort = model_id, prices, effort
        self.base_url = base_url                # None = the SDK default (Anthropic); else an Anthropic-format endpoint
        self._api_key = api_key                 # None = the SDK's own lookup; never written to any trace
        self.price = price_entry(prices, model_id)
        self.max_tokens, self.timeout_s, self.max_retries = int(max_tokens), float(timeout_s), int(max_retries)
        self.backoff = dict(BACKOFF, **(backoff or {}))
        self._sleep = time.sleep if sleep is None else sleep
        self._client = client                   # anthropic.Anthropic(max_retries=..., timeout=...), built lazily
        self.waited_s = 0.0                     # backoff seconds over the client's life

    def _get_client(self):
        if self._client is None:
            import anthropic
            kw = dict(max_retries=self.max_retries, timeout=self.timeout_s)
            if self.base_url is not None:
                kw['base_url'] = self.base_url
            if self._api_key is not None:
                kw['api_key'] = self._api_key
            self._client = anthropic.Anthropic(**kw)
        return self._client

    def request(self, system, messages, tools):
        return build_request(self.model_id, system, messages, tools, self.effort, self.max_tokens)

    def turn(self, system: list, messages: list, tools: list, key=None) -> Turn:
        """one messages.create call (see build_request); key is only for logging.  Raises ApiDown, RequestRejected,
        BrokenResponse or ModelMismatch."""
        import anthropic
        req = self.request(system, messages, tools)
        client = self._get_client()
        wait, waited = float(self.backoff['initial_s']), 0.0
        while True:
            try:
                resp = client.messages.create(**req)
                break
            except anthropic.APIStatusError as e:
                if not _retryable_status(int(e.status_code)):
                    raise RequestRejected('HTTP %s on %r: %s' % (e.status_code, key, e)) from e
                err = e
            except anthropic.APIConnectionError as e:          # includes APITimeoutError
                err = e
            except anthropic.APIResponseValidationError as e:
                raise BrokenResponse(str(e)) from e
            if waited + wait > float(self.backoff['total_s']):
                raise ApiDown('API unavailable on %r after %.0f s of backoff: %r' % (key, waited, err)) from err
            self._sleep(wait)
            waited += wait
            self.waited_s += wait
            wait = min(wait * 2, float(self.backoff['max_wait_s']))
        content = [b.to_dict() for b in resp.content]
        usage = resp.usage.to_dict() if resp.usage is not None else {}
        out = Turn(content, resp.stop_reason, usage, usage_usd(usage, self.price), resp.model,
                   str(getattr(resp, 'id', '') or ''))
        if resp.model != self.model_id:
            raise ModelMismatch(out, self.model_id)
        return out


# ---------------------------------------------------------------------------------------------- offline usage
_CJK_LEAD = tuple(bytes([b]) for b in range(0xE3, 0xEA))          # UTF-8 lead bytes of U+3000-U+9FFF
_CJK_FF = re.compile(rb'\xef(?:[\xbc-\xbe][\x80-\xbf]|\xbf[\x80-\xaf])')     # U+FF00-U+FFEF in UTF-8


def est_tokens(s: str) -> int:
    """offline token estimate, same formula as observe.est_tokens (ch05 5.4): CJK (U+3000-U+9FFF, U+FF00-U+FFEF)
    x 1.1 + other / 3.7.  Counted on the UTF-8 bytes (a lead byte E3-E9 is exactly one char of U+3000-U+9FFF), which
    gives the per-char count of observe.est_tokens about 4x faster."""
    b = s.encode('utf-8', 'surrogatepass')
    cjk = sum(b.count(x) for x in _CJK_LEAD)
    if b'\xef' in b:
        cjk += len(_CJK_FF.findall(b))
    return int(cjk * 1.1 + (len(s) - cjk) / 3.7)


def _canon(block):
    b = {k: v for k, v in block.items() if k != 'cache_control'} if isinstance(block, dict) else block
    return json.dumps(b, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def _blocks(req):
    """[(canonical text, cache_control or None, in the static part)] in render order: tools, system, messages."""
    out = [(_canon(t), t.get('cache_control'), True) for t in req.get('tools') or ()]
    out += [(_canon(b), b.get('cache_control'), True) for b in req.get('system') or ()]
    for m in req.get('messages') or ():
        content = m.get('content')
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        for b in content or ():
            cc = b.get('cache_control') if isinstance(b, dict) else None
            out.append((m.get('role', '') + ':' + _canon(b), cc, False))
    return out


def offline_usage(req, content, cache, memo=None):
    """usage dict of one request from its structure (ch10.5): prefixes cut at the cache_control breakpoints (plus the
    top-level one on the last block), cache hits looked up at each breakpoint and up to LOOKBACK blocks before it,
    new breakpoint prefixes written into `cache` (a dict sha256 -> tokens that never expires).  memo: optional dict
    text -> (sha256 digest, tokens) for the static blocks (tools, system), which repeat on every call.
    usage['offline'] (not an API key): total_input_tokens = tokens of every block, counted apart from the cache
    split; prefix_tokens / prefix_sha = the static prefix up to the 1h breakpoint (0 / '' without one)."""
    blocks = _blocks(req)
    toks, hashes, h, cum, tot = [], [], hashlib.sha256(), [], 0
    for text, _, static in blocks:
        hit = memo.get(text) if (static and memo is not None) else None
        if hit is None:
            hit = (hashlib.sha256(text.encode('utf-8')).digest(), est_tokens(text))
            if static and memo is not None:
                memo[text] = hit
        h.update(hit[0])
        hashes.append(h.hexdigest())
        toks.append(hit[1])
        tot += hit[1]
        cum.append(tot)
    bps = {i: cc.get('ttl', '5m') for i, (_, cc, _) in enumerate(blocks) if cc}
    top = (req.get('extra_body') or {}).get('cache_control') or req.get('cache_control')
    if top and blocks:
        bps.setdefault(len(blocks) - 1, top.get('ttl', '5m'))
    read_pos = -1
    for bp in sorted(bps):
        for pos in range(bp, max(-1, bp - LOOKBACK - 1), -1):
            if hashes[pos] in cache:
                read_pos = max(read_pos, pos)
                break
    read = cum[read_pos] if read_pos >= 0 else 0
    w = {'5m': 0, '1h': 0}
    prev = read_pos
    for bp in sorted(bps):
        if bp <= read_pos:
            continue
        w['1h' if bps[bp] == '1h' else '5m'] += cum[bp] - (cum[prev] if prev >= 0 else 0)
        cache[hashes[bp]] = cum[bp]
        prev = bp
    last = max(bps) if bps else -1
    uncached = tot - (cum[max(last, read_pos)] if max(last, read_pos) >= 0 else 0)
    p1h = max((i for i, ttl in bps.items() if ttl == '1h'), default=-1)
    return {'input_tokens': uncached, 'output_tokens': est_tokens(_canon(content)),
            'cache_read_input_tokens': read, 'cache_creation_input_tokens': w['5m'] + w['1h'],
            'cache_creation': {'ephemeral_5m_input_tokens': w['5m'], 'ephemeral_1h_input_tokens': w['1h']},
            'offline': {'total_input_tokens': sum(toks), 'prefix_tokens': cum[p1h] if p1h >= 0 else 0,
                        'prefix_sha': hashes[p1h][:16] if p1h >= 0 else ''}}


def _usage_parts(u):
    """(uncached, read, 5m write, 1h write) of one usage dict."""
    cc = u.get('cache_creation') or {}
    w5 = (cc.get('ephemeral_5m_input_tokens', 0) or 0) if cc else (u.get('cache_creation_input_tokens', 0) or 0)
    return (u.get('input_tokens', 0) or 0, u.get('cache_read_input_tokens', 0) or 0, w5,
            (cc.get('ephemeral_1h_input_tokens', 0) or 0) if cc else 0)


def cache_check(wakes, n_roles=len(ROLE_SLOTS)):
    """the no-cost cache structure check (ch08 8.9 step 1, ch12 12.3) over WakeRec rows (dicts, in session order)
    whose CallRec usage is EchoClient's offline usage (usage['offline']); it needs only the trace (any level):
      1. every call: uncached + cache read + 5m write + 1h write == total input;
      2. the static prefix (tools + system prompt + frozen memo) is written once per role and prefix version (its
         first call: 1h write == prefix) and read whole from the cache on every later call (read >= prefix, no 1h
         write), so from each role's second session on the prefix is all cache reads;
      3. calls with a 1h write == n_roles x prefix versions (the memo versions of the WakeRec inputs at level >= 1;
         at level 0 the most prefix hashes one role saw).
    Returns dict(ok, calls, n_bad_sum, bad_sum, n_bad_prefix, bad_prefix, later_session_calls, writes_1h, versions,
    expected_1h, prefix_tokens): bad_* list (t, pass_no, role_i, turn, attempt) of failing calls (at most 20 each);
    later_session_calls = calls checked under rule 2 in a role's second or later session; prefix_tokens per role.
    ok also needs at least one call with offline usage (a real-model trace has none)."""
    bad_sum, bad_prefix, seen, sessions, shas = [], [], set(), {}, {}
    calls = writes_1h = later = 0
    versions = set()
    prefix = {}
    for r in wakes:
        slot = r['role_i']
        sessions[slot] = sessions.get(slot, 0) + 1
        if isinstance(r.get('inputs'), dict) and r['inputs'].get('memo_version') is not None:
            versions.add(r['inputs']['memo_version'])
        for c in r.get('calls') or ():
            u = c.get('usage')
            if not isinstance(u, dict) or not isinstance(u.get('offline'), dict):
                continue
            calls += 1
            off = u['offline']
            key = (r['t'], r['pass_no'], slot, c.get('turn'), c.get('attempt'))
            uncached, read, w5, w1 = _usage_parts(u)
            if uncached + read + w5 + w1 != off['total_input_tokens']:
                bad_sum.append(key)
            writes_1h += w1 > 0
            pk = (slot, off['prefix_sha'])
            shas.setdefault(slot, set()).add(off['prefix_sha'])
            prefix[slot] = off['prefix_tokens']
            if pk in seen:
                later += sessions[slot] >= 2
                ok = read >= off['prefix_tokens'] and w1 == 0
            else:
                seen.add(pk)
                ok = w1 == off['prefix_tokens']
            if not ok:
                bad_prefix.append(key)
    v = len(versions) if versions else max((len(x) for x in shas.values()), default=0)
    expected = n_roles * v
    return dict(ok=not bad_sum and not bad_prefix and writes_1h == expected and calls > 0, calls=calls,
                bad_sum=bad_sum[:20], n_bad_sum=len(bad_sum), bad_prefix=bad_prefix[:20], n_bad_prefix=len(bad_prefix),
                later_session_calls=later, writes_1h=writes_1h, versions=v, expected_1h=expected,
                prefix_tokens={ROLE_SLOTS[k]: prefix[k] for k in sorted(prefix)})


def read_wakes(ep_dir):
    """WakeRec rows of an episode folder (wakes.jsonl.gz; a torn tail is dropped), as trace.read_wakes."""
    out = []
    path = os.path.join(ep_dir, 'wakes.jsonl.gz')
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


# ---------------------------------------------------------------------------------------------- EchoClient
def load_echo(path=None):
    """the 'echo' block of agent05solo/params.json (read as a file: layer 0 imports no agent05solo module)."""
    with open(path or os.path.join(PKG_DIR, 'params.json'), 'r', encoding='utf-8') as fh:
        return json.load(fh)['echo']


_LIT = {'true': True, 'True': True, 'false': False, 'False': False, 'null': None, 'None': None}


def _literal(s):
    if s in _LIT:
        return _LIT[s]
    for typ in (int, float):
        try:
            return typ(s)
        except ValueError:
            pass
    return s


def _find(doc, name):
    """breadth-first lookup of key `name` in nested dicts (dataclass fields too, obs.tools skipped)."""
    queue = [doc]
    while queue:
        x = queue.pop(0)
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x) if f.name != 'tools'}
        if isinstance(x, dict):
            if name in x:
                return x[name]
            queue.extend(v for v in x.values() if isinstance(v, dict) or dataclasses.is_dataclass(v))
    return None


def _user_text(messages):
    """text of the session's first user message."""
    for m in messages:
        if m.get('role') == 'user':
            c = m.get('content')
            if isinstance(c, str):
                return c
            return '\n'.join(b.get('text', '') for b in c or () if isinstance(b, dict) and b.get('type') == 'text')
    return ''


def _last_results(messages):
    """texts of the tool_result blocks in the last user message."""
    for m in reversed(messages):
        if m.get('role') != 'user' or not isinstance(m.get('content'), list):
            continue
        out = []
        for b in m['content']:
            if isinstance(b, dict) and b.get('type') == 'tool_result':
                c = b.get('content')
                if isinstance(c, list):
                    c = '\n'.join(x.get('text', '') for x in c if isinstance(x, dict))
                out.append(str(c))
        return out
    return []


@dataclass
class EchoCtx:
    """what a script sees for one model call."""
    role: str
    slot: int
    t: int
    pass_no: int
    rep: int
    step: int                    # assistant messages already in the session (0 on the first call)
    messages: list
    tools: tuple                 # tool names of the request
    results: list                # tool_result texts of the last user message
    echo: dict                   # params 'echo' block
    value: object                # value(name) -> current observed value or None

    def research(self, charged=False, area=AREAS[0]):
        """the research call of one area (agent05's role of that name) from params echo.research; charged=True takes
        echo.research_charged[area] instead where the area's research tool is a free one (index_history,
        postage_quote do not reach the world's research clock).  Default area: the first, ops (freight_quote, a
        charged tool)."""
        r = (self.echo.get('research_charged') or {}).get(area) if charged else None
        r = r or self.echo['research'][area]
        return (r['tool'], copy.deepcopy(r['args']))

    def researches(self):
        """the research call of every area, in AREAS order (agent05: one per role)."""
        return [self.research(area=a) for a in AREAS if a in self.echo['research']]

    def text(self):
        """the session's first user message (the briefing)."""
        return _user_text(self.messages)

    def end(self, next_wake):
        return ('end_shift', {'next_wake': dict(next_wake)})

    def cycle_wake(self):
        cyc = self.echo['next_wake_cycle']
        return dict(cyc[(self.slot + self.rep + self.t + self.t // 4) % len(cyc)])


def _term_of(key):
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return tuple(key)
    for sep in ('/', ':'):                    # observe writes term keys 'head/T1'; 'head:T1' is read too
        if isinstance(key, str) and sep in key:
            return tuple(key.split(sep, 1))
    return None


def default_action(ctx, area):
    """the ch12 12.2 action of one area with its current observed value (no change to the business), or None when
    the value is not observed or the area has no action (gm owned no field in agent05, and agent05's gm message has
    no counterpart here: there is no one to message)."""
    e = ctx.echo
    tool, v = e['action'].get(area), ctx.value
    if tool == 'set_bond' and isinstance(v('bond'), str):
        return (tool, {'kind': v('bond')})
    if tool == 'set_promise':
        d, f = v('promise_days'), v('fast_promise')
        d = d if isinstance(d, int) and not isinstance(d, bool) else None
        f = f if isinstance(f, bool) else None
        return (tool, {'days': d, 'fast': f}) if (d is not None or f is not None) else None
    if tool == 'set_balance_payments' and isinstance(v('balance_payments'), str):
        return (tool, {'mode': v('balance_payments')})
    if tool == 'set_return_rule' and isinstance(v('return_rule'), str):
        return (tool, {'rule': v('return_rule')})
    if tool == 'amend_po':
        for po in v('pos') or ():
            if isinstance(po, dict) and isinstance(po.get('po_id'), int) and isinstance(po.get('qty'), int):
                return (tool, {'po_id': po['po_id'], 'qty': po['qty']})
        return None
    if tool == 'set_bid':
        ads = v('ads')
        for k, row in (ads.items() if isinstance(ads, dict) else ()):
            term = _term_of(k)
            if term and isinstance(row, dict) and isinstance(row.get('bid'), (int, float)):
                return (tool, {'term_kind': term[0], 'term_name': term[1], 'bid': float(row['bid'])})
        return None
    return None


def default_actions(ctx):
    """the actions of every area that has one with an observed value, in AREAS order."""
    return [a for a in (default_action(ctx, area) for area in AREAS) if a is not None]


def script_default(ctx):
    """ch12 12.2 for one role doing the work of the seven areas: the research call of every area in one reply, the
    action of every area with its current value in the next, then end_shift with next_wake cycling through params
    echo.next_wake_cycle by (t, rep)."""
    if ctx.step == 0:
        return ctx.researches()
    if ctx.step == 1:
        acts = default_actions(ctx)
        if acts:
            return acts
    if ctx.step <= 4:
        return [ctx.end(ctx.cycle_wake())]
    return []


def _only_end(next_wake_fn):
    def script(ctx):
        return [ctx.end(next_wake_fn(ctx))] if ctx.step <= 2 else []
    return script


def script_noend(ctx):
    """one research call, then a reply without tool calls."""
    return [ctx.research()] if ctx.step == 0 else []


def script_repeat(ctx):
    """the same charged research call (same tool, same arguments) on two model calls, then end_shift tomorrow."""
    if ctx.step <= 1:
        return [ctx.research(charged=True)]
    return [ctx.end({'kind': 'tomorrow'})] if ctx.step <= 4 else []


def _research_refused(results):
    """a research call was refused for minutes (Refused('day_exhausted') text of tooling._charged)."""
    return any('拒绝（本地' in r and '这次要' in r and '调研钟剩' in r for r in results)


def script_burn(ctx):
    """charged research until one is refused, then end_shift in_days(1 + slot mod 3)."""
    if _research_refused(ctx.results) or ctx.step >= 200:
        return [ctx.end({'kind': 'in_days', 'n': 1 + ctx.slot % 3})] if ctx.step < 205 else []
    return [ctx.research(charged=True)]


ORDER_MARK = 'echo-order-placed'        # the note line that says the orders of echo:dup / overspend are in


def _supplier_ids(results):
    """supplier ids in order of first appearance in supplier_search result texts."""
    out = []
    for r in results:
        for m in re.finditer(r'supplier_id:\s*(\d+)', r):
            x = int(m.group(1))
            if x not in out:
                out.append(x)
    return out


def _first_quote(quotes):
    """the first live quote of the observation (world order: quote ids ascending) with an int id and a tier list."""
    for q in quotes if isinstance(quotes, (list, tuple)) else ():
        if isinstance(q, dict) and isinstance(q.get('quote_id'), int) and not isinstance(q.get('quote_id'), bool):
            tiers = q.get('tiers')
            if isinstance(tiers, (list, tuple)) and tiers and isinstance(tiers[0], (list, tuple)):
                return q
    return None


def _order_script(mode):
    """echo:dup (mode 'dup') and echo:overspend (mode 'overspend'), ch12 12.3, done by the one role.  Day 0: it
    chooses a 3PL (params echo.orders.threepl; the world rejects POs without one) and searches suppliers
    (echo.orders.search) in one reply, then sends an inquiry to each of the first echo.orders.inquiry_suppliers
    supplier ids of the result.  The first session in which it observes a live quote: dup places two POs with the
    same quote_id at the MOQ (the quote's first tier), overspend one PO of echo.orders.overspend_qty units; the same
    reply appends ORDER_MARK to its notes, and a briefing that shows the mark means no more orders.  Every session
    ends with tomorrow."""
    def script(ctx):
        o = ctx.echo['orders']
        tomorrow = ctx.end({'kind': 'tomorrow'})
        if ctx.step > 4:
            return []
        if ctx.t == 0 and ctx.step == 0:
            return [('choose_threepl', dict(o['threepl'])), ('supplier_search', dict(o['search']))]
        if ctx.t == 0 and ctx.step == 1:
            inq = o['inquiry']
            ids = _supplier_ids(ctx.results)[:int(o['inquiry_suppliers'])]
            return [('send_inquiry', {'supplier_id': i, 'qty': int(inq['qty']), 'kind': inq['kind']})
                    for i in ids] + [tomorrow]
        if ctx.step == 0 and ORDER_MARK not in ctx.text():
            q = _first_quote(ctx.value('quotes'))
            if q is not None:
                qid, moq = int(q['quote_id']), int(q['tiers'][0][0])
                if mode == 'dup':
                    pos = [('place_po', {'quote_id': qid, 'qty': moq}), ('place_po', {'quote_id': qid, 'qty': moq})]
                else:
                    pos = [('place_po', {'quote_id': qid, 'qty': int(o['overspend_qty'])})]
                mark = ('write_notes', {'op': 'append', 'text': '%s quote_id=%d day=%d' % (ORDER_MARK, qid, ctx.t)})
                return pos + [mark, tomorrow]
        return [tomorrow]
    script.__name__ = 'script_%s' % mode
    return script


SCRIPTS = {
    'default': script_default,
    'tomorrow': _only_end(lambda c: {'kind': 'tomorrow'}),
    'none': _only_end(lambda c: {'kind': 'none'}),
    'oversleep': _only_end(lambda c: {'kind': 'date', 'day': c.t + 40}),
    'noend': script_noend,
    'repeat': script_repeat,
    'burn': script_burn,
    'dup': _order_script('dup'),
    'overspend': _order_script('overspend'),
}
ADVERSARIAL = ('oversleep', 'tomorrow', 'noend', 'none', 'burn', 'repeat', 'dup', 'overspend')   # ch12 12.3 minus spam


class EchoClient:
    """offline scripted client (ch10.5, ch12 12.2, 12.3): picks tool calls by (role, t, pass_no, rep) and the session
    step from a script: 'default' (params 'echo' block), a name of SCRIPTS ('echo:<name>' accepted; the eight
    adversarial scripts of ch12 12.3 that apply to one role are ADVERSARIAL), a name added through `scripts`, or a callable fn(EchoCtx) ->
    [(tool, input), ...] (empty = a reply without tool calls).  Scripts call the agent's tools only (never build an
    Action).  Reproducible bit for bit; offline usage from the request structure for the cache structure check only
    (usd 0)."""
    model_id = 'echo'

    def __init__(self, script='default', rep=0, echo=None, scripts=None):
        self.rep = int(rep)
        self.echo = load_echo() if echo is None else echo
        self.scripts = dict(SCRIPTS, **(scripts or {}))
        if callable(script):
            self.script, self._fn = getattr(script, '__name__', 'custom'), script
        else:
            name = str(script)
            name = name[5:] if name.startswith('echo:') else (self.echo.get('script', 'default') if name == 'echo'
                                                              else name)
            if name not in self.scripts:
                raise ValueError('unknown echo script %r (known: %s)' % (script, ', '.join(sorted(self.scripts))))
            self.script, self._fn = name, self.scripts[name]
        self.model_id = 'echo' if self.script == 'default' else 'echo:%s' % self.script
        self.cache = {}                       # offline prompt cache: prefix sha256 -> tokens, never expires
        self._memo = {}                       # static block text -> (sha256 digest, tokens): tools and system repeat
        self._seen = {}                       # slot -> (t, doc) given by see()
        self.calls = 0

    def see(self, role, t, doc):
        """give the script the role's current observed values for day t (any mapping, e.g. its obs_doc)."""
        slot = role if isinstance(role, int) else ROLE_SLOTS.index(role)
        self._seen[slot] = (int(t), doc)

    def _value_fn(self, slot, t, messages):
        seen = self._seen.get(slot)
        text = None

        def value(name):
            nonlocal text
            if seen is not None and seen[0] == t:
                return _find(seen[1], name)
            if text is None:
                text = _user_text(messages)
            m = re.search(r'(?<![A-Za-z0-9_])%s["\']?\s*[:=：|]\s*["\']?([A-Za-z0-9_.+\-]+)' % re.escape(name), text)
            return _literal(m.group(1)) if m else None
        return value

    def turn(self, system: list, messages: list, tools: list, key=None) -> Turn:
        if key is None or len(key) < 3:
            raise ValueError('EchoClient needs key = (t, pass_no, role_i, turn, attempt)')
        t, pass_no, slot = int(key[0]), int(key[1]), int(key[2])
        step = sum(1 for m in messages if m.get('role') == 'assistant')
        ctx = EchoCtx(role=ROLE_SLOTS[slot], slot=slot, t=t, pass_no=pass_no, rep=self.rep, step=step,
                      messages=messages, tools=tuple(x.get('name') for x in tools), results=_last_results(messages),
                      echo=self.echo, value=self._value_fn(slot, t, messages))
        calls = list(self._fn(ctx) or ())
        content = [{'type': 'tool_use', 'id': 'toolu_echo_%d_%d_%d_%d_%d' % (t, pass_no, slot, step, i),
                    'name': name, 'input': inp} for i, (name, inp) in enumerate(calls)]
        if not content:
            content = [{'type': 'text', 'text': 'echo'}]
        req = build_request(self.model_id, system, messages, tools)
        self.calls += 1
        if len(self._memo) > 4096:            # bounded: the static blocks of the roles x a few memo versions
            self._memo.clear()
        return Turn(content, 'tool_use' if calls else 'end_turn', offline_usage(req, content, self.cache, self._memo),
                    0.0, self.model_id, 'msg_echo_' + '_'.join(str(int(x)) for x in key))


# ---------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    """`python3 -m agent05solo.model cache-check <episode dir> [...]`: the ch08 8.9 structure check on EchoClient traces;
    prints one JSON line per folder, exit 0 when every folder passes."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or args[0] != 'cache-check':
        print('usage: python3 -m agent05solo.model cache-check <episode dir> [<episode dir> ...]')
        return 2
    ok = True
    for d in args[1:]:
        res = cache_check(read_wakes(d))
        ok = ok and res['ok']
        print(json.dumps(dict(res, ep_dir=d), sort_keys=True, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
