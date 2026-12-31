"""RoleToolBox: the only path from role code to the world's research tools (ch03 3.4, ch05 5.10, ch10.5).

Built once per session from the day's raw obs.tools and the role's RoleDay (slot 0, the one role).  agent05solo: the
world is always called with role=None, its own pool of WORLD_RESEARCH_SLOTS x 240 = 1,680 minutes a day (sim05
ResearchClock.role_index(None): the call is charged whole on the world slot with the most minutes left, argmin used),
so role names and int slots are never written.  No cache, no call quota, no business pre-check.  Reads only the
public parts of the world's ToolBox (ch10.4): clock.log / used / n_calls / minutes / minutes_for() / role_index(),
remaining_minutes(), pending(), and the 14 tool methods.

Order of every charged call (_charged; first hit returns):
  1. check_format(name, args, kw) (values that would make the world raise; ch05) -> Refused('bad_args'),
     local_reject 2 minutes clamped to the disposable minutes (the reserved 15 untouched); world not called.
  2. exact m = clock.minutes_for(clock.n_calls) and r = clock.role_index(None); if used[r] + m > clock.minutes + 1e-9
     or m > day.left() + 1e-9 -> Refused('day_exhausted'), 0 minutes, refused_minutes['research']; world not called,
     no call number used.
  3. call the world with role=None; book before - after of remaining_minutes(None) on both clocks in a finally
     (day.charge_research on world slot r; when it matches the one new clock.log entry within 1e-6, the logged m
     itself, so that research_by_slot[r] stays bit-equal to clock.used[r]); KeyError / ValueError on the known paths of ch05 become a
     plain return "世界：没有这个店铺 / 商品", minutes as charged by the world; any other exception -> HarnessError.
     A Deferred is impossible; if seen, deferred_total += 1 (harness_error at the day-end check).
Free tools (index_history, postage_quote): check_format, then tool_free 2 minutes if they fit (else
Refused('day_exhausted') with refused_minutes['free']), then the world call.
Every return starts with RoleDay.minutes_line(...) (ch05 5.10).  A successful call returns ResearchResult (a str: the
model-facing text) carrying the raw answer, the block id 'r-<day>-<slot>-<n>' and its pages (2,500 characters each,
split by line; later pages are read with read_detail at 0 minutes).  Rendering keeps the world's rows and order:
tables for rows, one row per day for day-indexed answers (index_history with its day numbers), inline lists.
page_texts(block, lines, limit) pages any other return the same way (memory_search results 'ms-...').
Known world exception paths (KNOWN_PATHS, ch05 5.10 table; re-probed on world 39 days 0, 2 and 119 with schema-valid
edge values for all 14 tools: no other exception): KeyError sim.py:281 / 310 / 368 and tools.py:172, ValueError
sim.py:363.
Layer 3: imports roles, clock, actions (check_format only); sim05 names allowed: tools.Deferred, tools.TOOL_IDS.
"""
import dataclasses
import math
import os

from sim05.tools import TOOL_IDS, Deferred

from .actions import check_format
from .clock import EPS, Refused, fmt_min
from .roles import N_ROLES, P, RESEARCH_CHARGED, RESEARCH_FREE, ROLE_SLOTS, HarnessError

WORLD_ROLE = None          # the role argument of every charged world call: the world's pool (agent05solo)

if set(RESEARCH_CHARGED) != set(TOOL_IDS):
    raise AssertionError('RoleToolBox charged methods must be exactly sim05.tools.TOOL_IDS')

NOT_FOUND = '世界：没有这个店铺 / 商品'
# (file in sim05/, line) -> exception type of the known "shop / item does not exist" paths (ch05 5.10, RULING Y13/Y16)
KNOWN_PATHS = {('sim.py', 281): KeyError, ('sim.py', 310): KeyError, ('sim.py', 363): ValueError,
               ('sim.py', 368): KeyError, ('tools.py', 172): KeyError}


def known_path(exc):
    """(file, line) when exc was raised on one of the KNOWN_PATHS inside sim05/, else None."""
    tb = exc.__traceback__
    if tb is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    fn = os.path.abspath(tb.tb_frame.f_code.co_filename)
    key = (os.path.basename(fn), tb.tb_lineno)
    typ = KNOWN_PATHS.get(key)
    if typ is None or os.path.basename(os.path.dirname(fn)) != 'sim05' or not isinstance(exc, typ):
        return None
    return key


# ---------------------------------------------------------------------------------------------- rendering
def plain(x):
    """JSON-like plain data: numpy -> Python, tuples -> lists, dataclasses -> dicts, term keys -> 'kind:name'."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {_key(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, 'tolist') and hasattr(x, 'dtype'):
        return plain(x.tolist())
    if hasattr(x, 'item') and hasattr(x, 'dtype'):
        return plain(x.item())
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return repr(x)


def _key(k):
    if isinstance(k, tuple) and len(k) == 2 and all(isinstance(v, str) for v in k):
        return '%s:%s' % k
    if isinstance(k, (tuple, list)):
        return ','.join(str(_key(v)) for v in k)
    return k if isinstance(k, str) else str(plain(k))


def cell(v):
    """one value in rendered text: JSON-style null / true / false, floats to at most 4 decimals."""
    if v is None:
        return 'null'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return 'NaN'
        if math.isinf(v):
            return 'inf' if v > 0 else '-inf'
        s = ('%.4f' % v).rstrip('0').rstrip('.')
        return '0' if s in ('-0', '') else s
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return '[' + ', '.join(cell(x) for x in v) + ']'
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (k, cell(x)) for k, x in v.items()) + '}'
    return str(v)


def _scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def _table(rows, first=None):
    """rows = list of dicts; columns in first-seen order; one '|'-separated line per row, header first."""
    cols = [] if first is None else [first[0]]
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    out = [' | '.join(cols)]
    for i, r in enumerate(rows):
        vals = [cell(r.get(c)) if (first is None or c != first[0]) else first[1][i] for c in cols]
        out.append(' | '.join(vals))
    return out


SERIES_KEYS = ('days', 'dates')        # an answer holding one of these lists is drawn as one row per day


def _rows_of(x):
    """True for a non-empty dict whose values are all dicts (rendered as a table with a key column)."""
    return isinstance(x, dict) and bool(x) and all(isinstance(y, dict) for y in x.values())


def render(v):
    """lines of a world answer, in the world's order: one table row per day for day-indexed series, tables for lists
    of rows and dicts of rows, key: value lines, inline lists; nothing summarised or dropped."""
    v = plain(v)
    if _scalar(v):
        return [cell(v)]
    if isinstance(v, list):
        if v and all(isinstance(r, dict) for r in v):
            return _table(v)
        if all(_scalar(x) for x in v):
            return [cell(v)]
        return [ln for x in v for ln in render(x)]
    if _rows_of(v):
        return _table(list(v.values()), first=('key', list(v.keys())))
    out, used = [], set()
    idx = next((k for k in SERIES_KEYS if isinstance(v.get(k), list)), None)
    if idx is not None:
        n = len(v[idx])
        cols = [k for k, x in v.items() if isinstance(x, list) and len(x) == n and all(_scalar(y) for y in x)]
        subs = [k for k, x in v.items() if isinstance(x, dict) and x
                and all(isinstance(y, list) and len(y) == n for y in x.values())]      # trends values {term: [..]}
        rows = []
        for i in range(n):
            r = {k: v[k][i] for k in cols}
            for k in subs:
                r.update((t, ys[i]) for t, ys in v[k].items())
            rows.append(r)
        out.extend(_table(rows))
        used = set(cols) | set(subs)
    for k, x in v.items():
        if k in used:
            continue
        if _scalar(x) or (isinstance(x, (list, dict)) and not x) or \
                (isinstance(x, list) and all(_scalar(y) for y in x)):
            out.append('%s: %s' % (k, cell(x)))
        elif isinstance(x, list) and all(isinstance(r, dict) for r in x):
            out.append('[%s]' % k)
            out.extend(_table(x))
        else:
            out.append('[%s]' % k)
            out.extend(render(x))
    return out


def paginate(lines, limit):
    """split lines into pages of at most `limit` characters (newlines counted).  A longer line is cut into pieces,
    after the last ', ' that leaves at least half a page (so a number of an inline list stays whole), else at the
    limit."""
    flat = []
    for ln in lines:
        while len(ln) > limit:
            cut = ln.rfind(', ', 0, limit)
            cut = cut + 2 if cut >= limit // 2 else limit
            flat.append(ln[:cut])
            ln = ln[cut:]
        flat.append(ln)
    pages, cur, size = [], [], 0
    for ln in flat:
        add = len(ln) + (1 if cur else 0)
        if cur and size + add > limit:
            pages.append(cur)
            cur, size = [], 0
            add = len(ln)
        cur.append(ln)
        size += add
    if cur or not pages:
        pages.append(cur)
    return flat, pages


def page_texts(block, lines, limit):
    """page texts of a paged return (research results r-..., memory_search results ms-...): each page is its lines
    plus, when there are several pages, the footer '共 N 行，本页 a–b；后续用 read_detail('<block>', page=k)'."""
    flat, pages = paginate(list(lines), int(limit))
    return [_page_body(block, flat, pages, p) for p in range(1, len(pages) + 1)]


def _display(name, a, value, t):
    """what is rendered for the model: the world's answer as is, except index_history, whose bare array of values
    for days d0 .. min(d1, t + 1) - 1 is drawn with its day numbers (one row per day, world order)."""
    if name == 'index_history':
        vals = plain(value)
        if isinstance(vals, list) and vals:
            d0, d1 = a.get('d0'), a.get('d1')
            if isinstance(d0, int) and isinstance(d1, int) and len(vals) == max(min(d1, int(t) + 1) - d0, 0):
                return {'days': list(range(d0, d0 + len(vals))), a.get('name'): vals}
    return value


def _fv(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return 'NaN' if math.isnan(v) else ('inf' if v > 0 else '-inf')
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (_fv(k), _fv(x)) for k, x in v.items()) + '}'
    if isinstance(v, (list, tuple)):
        return '[' + ', '.join(_fv(x) for x in v) + ']'
    return repr(v)


_DEFAULTS = {'trends': dict(region='US', start=None, end=None), 'traffic_estimate': dict(months=1),
             'supplier_search': dict(query=None),
             'freight_quote': dict(ready_day=None, hts=None, value=None, duty_rate=None, bond='single')}


def call_text(name, a):
    """'name k=v ...' with the arguments that differ from the world defaults."""
    d = _DEFAULTS.get(name, {})
    return ' '.join([name] + ['%s=%s' % (k, _fv(v)) for k, v in a.items() if k not in d or d[k] != v])


def _term(x):
    """model-side {kind, name} -> the world's TermId tuple; tuples / lists pass as tuples."""
    if isinstance(x, dict) and set(x) == {'kind', 'name'}:
        return (x['kind'], x['name'])
    return tuple(x)


def _world_args(name, a):
    a = dict(a)
    if 'terms' in a:
        a['terms'] = [_term(x) for x in a['terms']]
    if 'term' in a:
        a['term'] = _term(a['term'])
    return a


class ResearchResult(str):
    """model-facing text of one research call (minutes line, header, page 1, paging footer).
    tool, args (as called), value (raw answer, for the trace), minutes, block ('r-<day>-<slot>-<n>'), lines (rendered
    rows), pages (lists of lines; pages[0] is in the text), call_no (world call number or None), known_path
    ((file, line) or None), deferred (bool)."""

    def __new__(cls, text, **kw):
        s = super().__new__(cls, text)
        s.tool, s.args, s.value = kw.get('tool'), kw.get('args'), kw.get('value')
        s.minutes, s.block = float(kw.get('minutes', 0.0)), kw.get('block')
        s.lines, s.pages = list(kw.get('lines', ())), list(kw.get('pages', ()))
        s.call_no, s.known_path, s.deferred = kw.get('call_no'), kw.get('known_path'), bool(kw.get('deferred'))
        return s

    def page_text(self, page):
        """text of page `page` (from 1) for read_detail, with the same footer; None if there is no such page."""
        if not 1 <= int(page) <= len(self.pages):
            return None
        return _page_body(self.block, self.lines, self.pages, int(page))


def _page_body(block, lines, pages, page):
    body = list(pages[page - 1])
    if len(pages) > 1:
        a = sum(len(p) for p in pages[:page - 1]) + 1
        b = a + len(pages[page - 1]) - 1
        tail = '共 %d 行，本页 %d–%d' % (len(lines), a, b)
        if page < len(pages):
            tail += "；后续用 read_detail('%s', page=%d)" % (block, page + 1)
        body.append(tail)
    return '\n'.join(body)


class RoleToolBox:
    CHARGED = RESEARCH_CHARGED
    FREE = RESEARCH_FREE

    def __init__(self, tb, day):
        """tb = the day's raw obs.tools; day = the role's RoleDay.  slot = day.slot (0), fixed for life; the world is
        called with role=None (WORLD_ROLE)."""
        self._tb, self._day = tb, day
        self.slot = day.slot
        if not (isinstance(self.slot, int) and not isinstance(self.slot, bool) and 0 <= self.slot < N_ROLES):
            raise HarnessError('RoleToolBox slot must be an int 0..%d' % (N_ROLES - 1))
        self.deferred_total = 0
        self.results = {}                     # block -> ResearchResult of this session (for read_detail pages)
        self.limit = int(day.params.get('tool_return_chars', P['tool_return_chars']))

    # ------------------------------------------------------------------------------------------- plumbing
    def remaining_minutes(self):
        """minutes left on the world's research pool (role=None)."""
        return self._tb.remaining_minutes(WORLD_ROLE)

    def call(self, name, inp):
        """dispatch a model tool call (input dict of the schema) to the method of the same name."""
        if name not in self.CHARGED and name not in self.FREE:
            raise HarnessError('not a research tool: %r' % (name,))
        return getattr(self, name)(**inp)

    def _block(self):
        d = self._day
        n = d.calls_by_key.get('tool_call', 0) + d.calls_by_key.get('tool_free', 0)
        return 'r-%d-%d-%d' % (d.day, self.slot, n)

    def _bad_args(self, head, why):
        m = self._day.charge_bad_args()
        return Refused('bad_args', m, '\n'.join([self._day.minutes_line(m), '拒绝（本地，没有送进世界）：%s' % head,
                                                 '原因：%s。' % why]))

    def _result(self, name, a, value, m, call_no=None, known=None, deferred=False):
        block = self._block()
        if known is not None:
            lines = [NOT_FOUND]
        elif deferred:
            lines = ['世界没有回答这次调用（Deferred，call_id=%s）' % getattr(value, 'call_id', '?')]
        else:
            lines = render(_display(name, a, value, self._day.day))
        flat, pages = paginate(lines, self.limit)
        text = '\n'.join([self._day.minutes_line(m), '世界返回（%s）：%s' % (block, call_text(name, a)),
                          _page_body(block, flat, pages, 1)])
        res = ResearchResult(text, tool=name, args=a, value=value, minutes=m, block=block, lines=flat, pages=pages,
                             call_no=call_no, known_path=known, deferred=deferred)
        self.results[block] = res
        return res

    def _charged(self, name, args, kw):
        day, tb = self._day, self._tb
        a = dict(kw)
        head = call_text(name, a)
        why = check_format(name, args, a, day.day, self.slot)
        if why:
            return self._bad_args(head, why)
        clk = tb.clock
        m = float(clk.minutes_for(clk.n_calls))
        r = int(clk.role_index(WORLD_ROLE))      # the world slot this call would be charged on (most minutes left)
        if float(clk.used[r]) + m > float(clk.minutes) + EPS or m > day.left() + EPS:
            day.refuse('research')
            return Refused('day_exhausted', 0.0, '\n'.join([
                day.minutes_line(0), '拒绝（本地，没有送进世界）：%s' % head,
                '这次要 %s 分钟；调研钟剩 %s / %s，其中剩得最多的一份剩 %s，工作钟可支配剩 %s。没有扣分钟。' % (
                    fmt_min(m), fmt_min(float(clk.minutes) * len(clk.used) - float(sum(clk.used))),
                    fmt_min(float(clk.minutes) * len(clk.used)), fmt_min(float(clk.minutes) - float(clk.used[r])),
                    fmt_min(max(day.left(), 0.0)))]))
        before, n0, log0 = tb.remaining_minutes(WORLD_ROLE), clk.n_calls, len(clk.log)
        known = value = None
        try:
            value = getattr(tb, name)(*args, role=WORLD_ROLE, **_world_args(name, a))
        except (KeyError, ValueError) as e:
            known = known_path(e)
            if known is None:
                raise HarnessError('%s raised outside the known paths: %r' % (head, e)) from e
        except Exception as e:
            raise HarnessError('%s raised: %r' % (head, e)) from e
        finally:
            diff = before - tb.remaining_minutes(WORLD_ROLE)
            new = clk.log[log0:]
            if len(new) == 1 and new[0][3] and abs(float(new[0][2]) - diff) <= 1e-6:
                diff = float(new[0][2])         # the logged m itself: research_by_slot[r] stays bit-equal to used[r]
            spent = day.charge_research(diff, r)
        if len(new) > 1 or clk.n_calls - n0 > 1:
            raise HarnessError('%s: %d clock entries for one call' % (head, len(new)))
        if new and int(new[0][1]) != r:
            raise HarnessError('%s: world charged slot %r, expected %r' % (head, new[0][1], r))
        if new and new[0][3] and (abs(float(new[0][2]) - m) > 1e-6 or spent != float(new[0][2])):
            raise HarnessError('%s: world charged %r, expected %r, booked %r' % (head, new[0][2], m, spent))
        deferred = isinstance(value, Deferred)
        if deferred:
            self.deferred_total += 1
        return self._result(name, a, value, spent, call_no=new[0][0] if new else None, known=known,
                            deferred=deferred)

    def _free(self, name, args, kw):
        day = self._day
        a = dict(kw)
        head = call_text(name, a)
        why = check_format(name, args, a, day.day, self.slot)
        if why:
            return self._bad_args(head, why)
        price = day.price('tool_free')
        m = day.charge('tool_free')
        if m is None:
            day.refuse('free')
            return Refused('day_exhausted', 0.0, '\n'.join([
                day.minutes_line(0), '拒绝（本地，没有送进世界）：%s' % head,
                '这次要 %s 分钟；工作钟可支配剩 %s。没有扣分钟。' % (fmt_min(price), fmt_min(max(day.left(), 0.0)))]))
        try:
            value = getattr(self._tb, name)(*args, **a)
        except Exception as e:
            raise HarnessError('%s raised: %r' % (head, e)) from e
        return self._result(name, a, value, m)

    # 12 charged methods: sim05.tools.ToolBox signatures without `role`
    def trends(self, terms, region='US', start=None, end=None):
        return self._charged('trends', (), dict(terms=terms, region=region, start=start, end=end))

    def related(self, term):
        return self._charged('related', (), dict(term=term))

    def keyword_planner(self, terms):
        return self._charged('keyword_planner', (), dict(terms=terms))

    def bid_forecast(self, term, bid, budget):
        return self._charged('bid_forecast', (), dict(term=term, bid=bid, budget=budget))

    def rival_shops(self, c):
        return self._charged('rival_shops', (), dict(c=c))

    def rival_store(self, shop_public_id):
        return self._charged('rival_store', (), dict(shop_public_id=shop_public_id))

    def rival_page(self, pid):
        return self._charged('rival_page', (), dict(pid=pid))

    def traffic_estimate(self, shop_public_id, months=1):
        return self._charged('traffic_estimate', (), dict(shop_public_id=shop_public_id, months=months))

    def price_history(self, pid):
        return self._charged('price_history', (), dict(pid=pid))

    def supplier_search(self, sub, query=None):
        return self._charged('supplier_search', (), dict(sub=sub, query=query))

    def wholesale_search(self, sub):
        return self._charged('wholesale_search', (), dict(sub=sub))

    def freight_quote(self, mode, kg, cbm, ready_day=None, hts=None, value=None, duty_rate=None, bond='single'):
        return self._charged('freight_quote', (), dict(mode=mode, kg=kg, cbm=cbm, ready_day=ready_day, hts=hts,
                                                       value=value, duty_rate=duty_rate, bond=bond))

    # 2 free methods: no research clock, no call number, tool_free 2 minutes
    def index_history(self, name, d0, d1):
        return self._free('index_history', (), dict(name=name, d0=d0, d1=d1))

    def postage_quote(self, weight_lb, vol_in3, region):
        return self._free('postage_quote', (), dict(weight_lb=weight_lb, vol_in3=vol_in3, region=region))


_missing = [n for n in RESEARCH_CHARGED + RESEARCH_FREE if not callable(getattr(RoleToolBox, n, None))]
if _missing or set(RoleToolBox.CHARGED) != set(TOOL_IDS) or len(ROLE_SLOTS) != N_ROLES:
    raise AssertionError('RoleToolBox must wrap the 12 sim05.tools.TOOL_IDS and the 2 free tools: %s' % _missing)
