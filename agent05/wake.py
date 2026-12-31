"""One session of one role (ch05 5.11, ch10.6 steps 6a-6c).

run_wake(slot, t, pass_no, ctx) -> session record (dict with the WakeRec fields of ch09 9.4 plus counters):
  6a  day = ctx.clock.role_day(slot) (shared by the role's sessions today), draft = ctx.drafts[slot] (made on the
      role's first session of the day), day.open_session() (day_open charged, end_shift reserved), RoleToolBox(raw tb,
      day), the briefing observe.render(...) as the first user message; observe.after_render(...) (inbox messages
      shown in full marked read, listed events rendered) runs after the turn-1 call, unless no turn-1 request reached
      the model (every attempt rejected as too long) or the session ended before it.
      Reduced briefing: when the full turn-1 request (system blocks, tools, briefing) x ctx.tok_ratio is over the
      limit, level 1 sends the briefing with the notes and handoff replaced by size lines and read_detail('notes')
      pages (0 minutes); if that is still over, level 2 also replaces the memo delta and the frozen memo system block
      (reduced_system_blocks, never cached) by read_detail('memo') pages of every entry now; pages are sized so one
      page still fits after a reply of max_tokens, with PAGE_MARGIN of the request kept besides (at most
      REDUCED_PAGE_CHARS characters; a level whose pages would be under REDUCED_PAGE_MIN is not used); a line longer
      than a page is cut with CUT_MARK; no level -> 'context' with no call.  The briefing opens with the
      estimated sizes, the limit, the room left, the page size and the next fold day; nothing in the notes or memo
      changes, the role decides what to do.  'notes' and
      'memo' are read_detail blocks only in a reduced session (elsewhere they are not blocks, as before).  A
      session whose full request fits is byte-identical to before.
  6b  up to max_turns model calls, key = (t, pass_no, slot, turn, attempt) on every turn():
        - before each call: context estimate > context_frac x context_window -> 'context'.  Turn 1: est_tokens of
          the system blocks, tools and briefing x ctx.tok_ratio; later turns: last usage in + out, plus est_tokens of
          the tool results added since x ctx.tok_ratio.  ctx.tok_ratio (>= 1, at most TOK_RATIO_MAX) is the largest
          real / estimated prompt size seen on a turn-1 call of the episode (est_tokens undercounts some tokenizers,
          e.g. Qwen's by about a third); a request the API rejects as too long (TOO_LONG, e.g. 'prompt is too long:
          N tokens > M') is recorded with error 'too_long:...', raises tok_ratio to N / estimate on turn 1, and ends
          the session with 'context' (the episode goes on; replay raises the same rejection; any other rejection
          still stops the episode); tok_ratio is in cost.json, meta.json and the exported state;
        - transport failures (BrokenResponse, stop_reason max_tokens / refusal, malformed tool_use blocks; with
          params model.reply_block_order = 'thinking_text_tools' also a reply with tool calls whose blocks are not
          in thinking -> text -> tool_use order, which that provider's chat format cannot take back) retried:
          attempt 2 resends as is, attempt 3 adds the failure reason; all attempts failed -> 'wake_failed'; no tool
          call in the reply -> 'no_tool' ('usd_cap' if this call reached the cap); else every tool call runs in
          order (dispatch below); decisions.jsonl rows carry the response id (Turn.msg_id) as `msg`;
        - USD of every attempt is added to ctx.usd_total; usd_total >= usd_cap sets ctx.usd_cap_day = t, the tool
          calls of that reply still run, then 'usd_cap' (unless end_shift succeeded in it);
        - end_shift succeeded in this reply -> 'end_shift' after the reply's remaining tool calls; after max_turns
          calls -> 'turn_cap'.
      Dispatch: check_schema first (is_error result, 0 minutes, tool_schema_error); action tools ActionDraft.apply
      (one decisions.jsonl row per field written); withdraw_draft ActionDraft.withdraw; research RoleToolBox.call;
      general tools priced per ch03 (send_message per recipient, read_message, memory_search, read_detail outside the
      view; write_notes / write_company_memo / end_shift no minutes).  Value-level format errors are
      Refused('bad_args') (local_reject 2 minutes, clamped); a price that does not fit is Refused('day_exhausted')
      (refused_minutes by kind).  Over-cap notes / memo writes and over-long messages are returned whole (no minutes).
  6c  commit(slot, ctx, ended_by): the only exit.  Delivers this session's messages, lands the notes and memo working
      copies, applies end_shift (alarms, plan day; the handoff was already written into the notes copy) or, without
      end_shift, keeps a plan day still after t (else none); day.close_session() books the reserved minutes.
Every session ending commits what the session already did; nothing is rolled back.
Layer 4: imports roles, clock, tooling, scheduler (through ctx.queue), observe, actions, messages, memory, model (and
may import inbox, audit); no sim05, no trace (agent.py turns the record into a trace.WakeRec).
"""
import copy
import hashlib
import json
import os
import re
import time

from . import observe
from .actions import ACTION_DEFAULTS, ActionDraft, SchemaError, Written, call_text, check_format, check_schema, \
    tools_for
from .audit import jsonify
from .clock import Refused, fmt_min
from .memory import FOLD_DAYS, CompanyMemo, Reject, RoleNotes, append_memo_op, apply_notes_op, echo_count, \
    memory_search, search_lines, set_handoff
from .messages import too_long
from .model import BrokenResponse, RequestRejected, est_tokens
from .roles import ACTION_TOOLS, PKG_DIR, RESEARCH_CHARGED, RESEARCH_FREE, ROLE_SLOTS, HarnessError
from .tooling import ResearchResult, RoleToolBox, page_texts, paginate

ENDED_BY = ('end_shift', 'no_tool', 'turn_cap', 'context', 'wake_failed', 'usd_cap')
NO_END_SHIFT = ('no_tool', 'turn_cap', 'context', 'wake_failed')     # counted as no_end_shift (RULING Y17)
PROMPT_DIR = os.path.join(PKG_DIR, 'prompts')
COUNTERS = ('tool_schema_error', 'msg_too_long', 'write_rejected_over_cap', 'alarm_tech_cap_hit', 'parse_retry',
            'refusal', 'latent_echo', 'memo_writes', 'notes_writes', 'model_calls', 'draft_writes', 'withdraws',
            'research_calls', 'free_calls')
FAIL_TEXT = {'max_tokens': '输出在 max_tokens 处截断', 'refusal': '输出是拒答',
             'parse:block_order': '工具调用之后又出现了文字或思考（这个模型接口只接受 思考→文字→工具调用 的顺序）'}
BLOCK_ORDERS = (None, 'thinking_text_tools')          # params model.reply_block_order
_BLOCK_RANK = {'thinking': 0, 'redacted_thinking': 0, 'text': 1, 'tool_use': 2}
TOK_RATIO_MAX = 2.0           # ctx.tok_ratio never grows past this (bounds a wrong usage report; a tokenizer
#                               beyond it is caught by the API's rejection below)
TOO_LONG = (re.compile(r'prompt is too long: (\d+) tokens? > \d+'),     # Anthropic, Tinker (probed 2026-12)
            re.compile(r'input length and `?max_tokens`? exceed context limit: (\d+) \+ \d+ > \d+'),   # Anthropic
            re.compile(r'maximum context length is \d+ tokens\. However, you requested \d+ tokens '
                       r'\((\d+) in the messages'))                                                   # vLLM


def _too_long(text):
    """the API's context-window rejection in text: (the matched words, prompt tokens they state), else None."""
    for rx in TOO_LONG:
        m = rx.search(text)
        if m is not None:
            return m.group(0), int(m.group(1))
    return None


# ---------------------------------------------------------------------------------------------- context
class Ctx:
    """state the sessions share: the episode part (kept across days) and the day part (set by agent.py each day).
    observe.render / read_detail read it by attribute (obs_docs, event_tape, daily_tape, role_day, queue,
    wake_reasons, mailroom, notes, memo, alarms, alarm_view, params, obs, t, pages)."""

    def __init__(self, params, queue, mailroom, clock, router, event_tape, daily_tape, audit):
        self.params = params
        self.queue = queue
        self.alarms = queue.alarms                 # slot -> {id: alarm} (the queue's own dict)
        self.mailroom = mailroom
        self.clock = clock                         # DayClock
        self.router = router
        self.event_tape, self.daily_tape = event_tape, daily_tape
        self.audit = audit
        self.notes = {r: RoleNotes(r) for r in ROLE_SLOTS}
        self.memo = CompanyMemo()
        self.pages = {}                            # 'r-<day>-<slot>-<n>' / 'ms-...' -> [page texts] (read_detail)
        self.alarm_view = {}
        self.usd_cap = params.get('usd_cap')
        self.usd_total = 0.0
        self.usd_cap_day = None
        self.tok_ratio = 1.0                       # real / est_tokens prompt size, largest seen on a turn 1 (>= 1)
        self.deferred_total = 0
        self.system_cache = {}                     # slot -> (memo version, system blocks)
        self.tools_cache = {}                      # slot -> API tool list (fixed for the episode)
        self.model = None                          # set by agent.py for the duration of act()
        self.clear_day()

    @property
    def role_day(self):
        return self.clock

    def clear_day(self):
        """drop the day part (world references included, so a deep copy never reaches the world)."""
        self.t, self.obs, self.raw_tb = None, None, None
        self.full_doc = None                       # observe.full_doc(obs) of today, made on first use (alarm types)
        self.obs_docs, self.drafts, self.wake_reasons = {}, {}, {}
        self.pass_wake_msgs, self.tool_seq, self.session = [], 0, None
        self.memory_search_n = {}


class Session:
    """the open session of one role (commit() reads it)."""

    def __init__(self, slot, t, pass_no, session_no, day, draft, rtb, ctx):
        self.slot, self.role, self.t, self.pass_no, self.session_no = slot, ROLE_SLOTS[slot], t, pass_no, session_no
        self.day, self.draft, self.rtb = day, draft, rtb
        reasons = list(ctx.wake_reasons.get(slot) or ['at'])
        self.wake_reasons, self.wake_reason, self.forced = reasons, reasons[0], reasons == ['floor']
        self.notes = ctx.notes[self.role]          # working copy (RoleNotes are replaced, never changed in place)
        self.memo = None                           # working copy of the company memo, made on the first write
        self.end = None                            # pending end_shift: raw, next_wake, requested_day, alarms, recs
        self.calls, self.tools, self.fragment, self.messages, self.alarm_rows = [], [], [], [], []
        self.inputs = None
        self.reduced = 0                           # 0 full briefing; 1 notes paged; 2 notes and memo paged
        self.page_chars = None                     # characters a page of read_detail('notes' | 'memo') when reduced
        self.turns = 0
        self.usd = 0.0
        self.usage = dict(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_write_5m=0,
                          cache_write_1h=0)
        self.c = dict.fromkeys(COUNTERS, 0)


# ---------------------------------------------------------------------------------------------- prompts
def _read(name):
    with open(os.path.join(PROMPT_DIR, name), 'r', encoding='utf-8') as fh:
        return fh.read()


def cost_table(params):
    """the {{cost_table}} lines: params cost as-is (keys in file order, tool_call_min / max last)."""
    return '\n'.join('- %s: %s' % (k, json.dumps(v)) for k, v in params['cost'].items())


def system_text(role, params):
    """static system prompt of a role: system_<role>.md, world_rules.md, common.md (cost table filled in)."""
    common = _read('common.md').replace('{{cost_table}}', cost_table(params))
    parts = [_read('system_%s.md' % role).rstrip('\n'), _read('world_rules.md').rstrip('\n'), common.rstrip('\n')]
    return '\n\n'.join(parts) + '\n'


def memo_frozen_text(memo):
    """the frozen part of the company memo, last block of the system prompt (stable within a quarter, ch07 7.5)."""
    out = ['## 公司记忆（上次折叠时的全部条目，第 %d 版）' % memo.version]
    if not memo.frozen:
        out.append('无')
    for e in memo.frozen:
        out.append('')
        out.append('`%s`　key=%s　建立：%s 第 %s 天　最近写入：%s 第 %s 天' % (
            e.entry_id, observe.fmt_value(e.key), e.created_by, e.created_day, e.by, e.day))
        out.append(e.text)
    return '\n'.join(out)


def system_blocks(slot, ctx):
    """[static text block, frozen memo block]; model.build_request puts the 1h breakpoint on the last block."""
    hit = ctx.system_cache.get(slot)
    if hit is not None and hit[0] == ctx.memo.version:
        return hit[1]
    blocks = [{'type': 'text', 'text': system_text(ROLE_SLOTS[slot], ctx.params)},
              {'type': 'text', 'text': memo_frozen_text(ctx.memo)}]
    ctx.system_cache[slot] = (ctx.memo.version, blocks)
    return blocks


def reduced_system_blocks(slot, ctx):
    """the system blocks of a level-2 reduced session: the static block as usual, the frozen memo block replaced by a
    pointer to the briefing's opening block (an empty frozen block, '无', stays).  Never cached (the next full session
    gets the full blocks)."""
    blocks = system_blocks(slot, ctx)
    if not ctx.memo.frozen:
        return blocks
    return [blocks[0],
            {'type': 'text', 'text': '## 公司记忆（上次折叠时的全部条目，第 %d 版）\n本班次没有放进来：见简报开头「上下文超限」。'
                                     % ctx.memo.version}]


# ---------------------------------------------------------------------------------------------- reduced briefing
REDUCED_PAGE_CHARS = 20000    # most characters a page of read_detail('notes') / read_detail('memo') in a reduced session
REDUCED_PAGE_MIN = 4000       # fewest: a level whose room leaves smaller pages is not used
PAGE_SLACK = 300              # est tokens kept for a page's heading, minutes line and footer
PAGE_MARGIN = 0.02            # share of the estimate of the reduced request and of a page kept besides (a real size
                              # above the estimate also raises tok_ratio, which then scales the page too)
CUT_MARK = observe.CUT_MARK   # ends each piece but the last of a line longer than a page


def _memo_head(e):
    return '`%s`　key=%s　建立：%s 第 %s 天　最近写入：%s 第 %s 天' % (
        e.entry_id, observe.fmt_value(e.key), e.created_by, e.created_day, e.by, e.day)


def notes_lines(notes):
    """lines of read_detail('notes') in a reduced session: the handoff, then the notes text, as written."""
    out = ['【交接条】（%s，%d 字）' % ('第 %s 天写的' % observe.fmt_value(notes.handoff_day) if notes.handoff else '空',
                                  len(notes.handoff))]
    if notes.handoff:
        out += notes.handoff.split('\n')
    out.append('【笔记正文】（%d 字）' % len(notes.text))
    out += notes.text.split('\n') if notes.text else ['无']
    return out


def memo_lines(memo):
    """lines of read_detail('memo') in a reduced session: every entry now (the quarter's changes applied), creation
    order, in the system prompt's entry format."""
    ents = list(memo.entries().values())
    out = ['公司记忆当前全部条目（%d 条，已含本季改动）' % len(ents)]
    for e in ents:
        out += ['', _memo_head(e)] + e.text.split('\n')
    return out


def _cut_long(lines, limit):
    """a line longer than `limit` characters as pieces of at most `limit`, each but the last ending in CUT_MARK."""
    keep = limit - len(CUT_MARK)
    out = []
    for ln in lines:
        while len(ln) > limit:
            out.append(ln[:keep] + CUT_MARK)
            ln = ln[keep:]
        out.append(ln)
    return out


def reduced_pages(block, s, ctx):
    """page texts of read_detail('notes' | 'memo') in a reduced session, from the session's working copies, pages of
    s.page_chars characters (a longer line cut with CUT_MARK, never elsewhere)."""
    if block == 'notes':
        lines = notes_lines(s.notes)
    else:
        lines = memo_lines(s.memo if s.memo is not None else ctx.memo)
    return page_texts(block, _cut_long(lines, s.page_chars), s.page_chars)


def _est_request(system, tools, first):
    return sum(est_tokens(b['text']) for b in system) + est_tokens(json.dumps(tools, ensure_ascii=False)) + \
        est_tokens(first['content'][0]['text'])


def _page_chars(est0, r, limit, out_allow):
    """characters a page may have so that, after a reply of out_allow tokens to a request of est0 x r, one page
    (est_tokens at most 1.1 a character, plus PAGE_SLACK) still fits the limit with PAGE_MARGIN of the request and
    the page kept besides: (est0 + page) x r x (1 + PAGE_MARGIN) + out_allow <= limit.  So it fits whenever the
    request's real size is at most est0 x r x (1 + PAGE_MARGIN) (tok_ratio then rises at most that much too).  At
    most REDUCED_PAGE_CHARS."""
    return min(REDUCED_PAGE_CHARS, int(((limit - out_allow) / (r * (1 + PAGE_MARGIN)) - est0 - PAGE_SLACK) / 1.1))


def _handoff_page(s):
    """the page of read_detail('notes') where the handoff text starts (the line after the 【交接条】 heading)."""
    _, pages = paginate(_cut_long(notes_lines(s.notes), s.page_chars), s.page_chars)
    n = 0
    for i, pg in enumerate(pages):
        n += len(pg)
        if n > 1:
            return i + 1
    return len(pages)


def _reduce(s, ctx, system, tools, est_full, limit):
    """the reduced briefing of a session whose full turn-1 request is over the limit: level 1 replaces the notes and
    handoff by size lines and read_detail('notes') pages; level 2 also the memo delta and the frozen memo system
    block (read_detail('memo')).  Pages are sized to the room the reduced request leaves after a reply of
    max_tokens and PAGE_MARGIN of the request; a level is used when that gives pages of at least REDUCED_PAGE_MIN
    characters and the text sent states its own estimate.  Returns (system, first, est0) of the first such level,
    else None.  Nothing in the notes or memo changes; the sizes go
    to s.inputs['reduced']."""
    r, p = ctx.tok_ratio, ctx.params
    memo, notes = ctx.memo, s.notes
    out_allow = float(p['model'].get('max_tokens') or 0)
    fixed = est_tokens(system[0]['text']) + est_tokens(json.dumps(tools, ensure_ascii=False))
    msys = est_tokens(system[1]['text'].split('\n', 1)[1]) if memo.frozen else 0     # the entries, as the delta part
    delta = memo.delta_view()
    mdelta = est_tokens('\n'.join(observe.memo_delta_lines(delta))) if delta else 0
    nts = est_tokens(notes.handoff) + est_tokens(notes.text)
    rest = max(est_full - fixed - msys - mdelta - nts, 0)
    info = dict(full=est_full * r, limit=limit, window=float(p['model'].get('context_window', 1000000)),
                frac=float(p['context_frac']), parts=dict(fixed=fixed * r, memo_system=msys * r,
                                                          memo_delta=mdelta * r, notes=nts * r, rest=rest * r),
                memo_version=memo.version, memo_frozen=len(memo.frozen), memo_delta=len(delta),
                fold_day=(s.t // FOLD_DAYS + 1) * FOLD_DAYS, notes_chars=notes.chars(),
                memo_entries=len(memo.entries()), memo_chars=memo.chars(), out_allow=out_allow, margin=PAGE_MARGIN)
    rec = dict(info, parts=dict(info['parts']), est_full=est_full, level=None, est0=None)
    for level in (1, 2):
        sys_l = system if level == 1 else reduced_system_blocks(s.slot, ctx)
        chars, stated = REDUCED_PAGE_CHARS, est_full
        for _ in range(8):            # the head states this request's own size and its pages: settle them (pages
            s.page_chars = chars      # only shrink and the size is stated at a fixed width, so this ends; the last
            red = dict(info, level=level, est=stated * r, room=limit - stated * r, page_chars=chars,   # render is sent
                       page_tokens=(chars * 1.1 + PAGE_SLACK) * r, handoff_page=_handoff_page(s),
                       notes_pages=len(reduced_pages('notes', s, ctx)), memo_pages=len(reduced_pages('memo', s, ctx)))
            first = observe.render(s.slot, s.t, s.pass_no, ctx, reduced=red)
            est0 = _est_request(sys_l, tools, first)
            fits = _page_chars(est0, r, limit, out_allow)
            settled = observe.fmt_tok(est0 * r) == observe.fmt_tok(stated * r)
            if settled and (fits >= chars or chars == REDUCED_PAGE_MIN):
                break                 # fits, or not even the smallest pages do (on a render that states itself)
            chars, stated = max(min(chars, fits), REDUCED_PAGE_MIN), est0
        if REDUCED_PAGE_MIN <= s.page_chars <= _page_chars(est0, r, limit, out_allow) and \
                observe.fmt_tok(est0 * r) == observe.fmt_tok(red['est']):     # what is sent states its own size
            s.reduced = rec['level'] = level
            rec.update(est0=est0, page_chars=s.page_chars, notes_pages=red['notes_pages'],
                       memo_pages=red['memo_pages'])
            if s.inputs is not None:
                s.inputs['reduced'] = rec
            return sys_l, first, est0
    s.page_chars = None
    if s.inputs is not None:
        s.inputs['reduced'] = rec
    return None


def role_tools(slot, ctx):
    tools = ctx.tools_cache.get(slot)
    if tools is None:
        tools = ctx.tools_cache[slot] = tools_for(slot)
    return tools


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                     default=str).encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------------------------- results
def _bad_args(s, head, why):
    m = s.day.charge_bad_args()
    return '\n'.join([s.day.minutes_line(m), '拒绝（本地，没有送进世界）：%s' % head, '原因：%s。' % why])


def _exhausted(s, head, kind, price):
    s.day.refuse(kind)
    return '\n'.join([s.day.minutes_line(0), '拒绝（本地，没有送进世界）：%s' % head,
                      '这次要 %s 分钟；工作钟可支配剩 %s。没有扣分钟。' % (fmt_min(price), fmt_min(max(s.day.left(), 0.0)))])


def _ok(s, m, *lines):
    return '\n'.join([s.day.minutes_line(m)] + [ln for ln in lines if ln is not None])


# ---------------------------------------------------------------------------------------------- general tools
def _end_shift(s, ctx, inp, head):
    """end_shift: the whole call is checked first (scheduler.check_end_shift: next_wake and every alarm entry, each
    reference's leaf type read on today's observation, all errors listed at once, an `invalid` alarm record per bad
    alarm); any value error returns it whole as Refused('bad_args'); the technical cap returns it whole with no
    minutes (alarm_tech_cap_hit); else it is pending until the end of the reply (the last successful end_shift of the
    session wins).  A drop of an id with no alarm deletes nothing and is listed in the return."""
    t, slot, p = s.t, s.slot, ctx.params
    base = s.end['alarms'] if s.end is not None else None
    s.c['latent_echo'] += echo_count(inp.get('note'))
    ops = inp.get('alarms') or ()
    root = None
    if getattr(ctx, 'obs', None) is not None and isinstance(ops, (list, tuple)) and \
            any(isinstance(a, dict) and 'if' in a for a in ops):
        if getattr(ctx, 'full_doc', None) is None:
            ctx.full_doc = observe.full_doc(ctx.obs)
        root = ctx.full_doc
    chk = ctx.queue.check_end_shift(slot, t, inp.get('next_wake'), ops, base, root)
    why = check_format('end_shift', (), inp, t, slot)
    if why or chk['errors']:
        s.alarm_rows.extend(dict(t=t, role=s.role, **r) for r in chk['invalid'])
        return _bad_args(s, head, '；'.join(chk['errors']) or why)
    if chk['tech_cap']:
        s.c['alarm_tech_cap_hit'] += 1
        s.alarm_rows.extend(dict(t=t, role=s.role, **r) for r in chk['invalid'])
        return _ok(s, 0, '退回（没有生效）：%s' % head,
                   '闹钟总数会超过每岗位 %d 个的上限。班次没有结束，没有扣分钟。' % int(p['alarm_tech_cap']))
    nw = inp['next_wake']
    requested, new_alarms, recs = chk['requested_day'], chk['alarms'], chk['recs']
    note = inp.get('note', '')
    notes = set_handoff(s.notes, note, t, p['notes_max_chars'], s.pass_no)
    if isinstance(notes, Reject):
        s.c['write_rejected_over_cap'] += 1
        return _ok(s, 0, '退回（没有生效）：%s' % head, '交接条写入后笔记超过上限：%s班次没有结束，没有扣分钟。' % notes)
    s.notes = notes
    old_recs = s.end['recs'] if s.end is not None else []
    s.end = dict(raw=jsonify(inp), next_wake=dict(nw), requested_day=requested, alarms=new_alarms,
                 recs=old_recs + [(ev, aid) for ev, aid in recs])
    when = '不排下次醒来日' if requested is None else '下次醒来日：第 %d 天' % requested
    al = '；'.join(['%s %s' % (ev, aid) for ev, aid in recs] +
                  ['drop %s：没有这个 id 的闹钟，未改动' % aid for aid in chk.get('missing') or ()])
    return _ok(s, 0, '已下班：%s（%s）。' % (when, nw.get('kind')),
               '闹钟：%s。' % al if al else None,
               '交接条已写（%d 字）。这次回复里其余的工具调用照常执行，之后班次结束。' % len(note))


def _send_message(s, ctx, inp, head):
    s.c['latent_echo'] += echo_count(inp.get('text'), inp.get('refs'))
    why = check_format('send_message', (), inp, s.t, s.slot)
    if why:
        return _bad_args(s, head, why)
    text, to = inp['text'], list(inp['to'])
    if too_long(text, ctx.params):
        s.c['msg_too_long'] += 1
        return _ok(s, 0, '退回（没有投递）：send_message to=%s' % to,
                   '正文 %d 字，上限 %d 字。没有扣分钟。' % (len(text), int(ctx.params['msg_max_chars'])))
    price = s.day.price('send_message', len(to))
    m = s.day.charge('send_message', len(to))
    if m is None:
        return _exhausted(s, 'send_message to=%s' % to, 'message', price)
    wake = inp.get('wake', True)
    msg = ctx.mailroom.send(s.role, to, text, s.t, s.pass_no, wake=wake, refs=tuple(inp.get('refs') or ()))
    s.messages.append(msg.msg_id)
    return _ok(s, m, '已放进发件箱：%s → %s，wake=%s。本班次结束时投递。' % (msg.msg_id, '、'.join(to),
                                                                'True' if wake else 'False'))


def _read_message(s, ctx, inp, head):
    mid = inp['msg_id']
    if not ctx.mailroom.can_read(mid, s.role):
        return _bad_args(s, head, '没有你发出或收到的 msg_id=%s' % mid)
    price = s.day.price('read_message')
    m = s.day.charge('read_message')
    if m is None:
        return _exhausted(s, head, 'free', price)
    msg = ctx.mailroom.read(mid, s.role, s.t)
    return _ok(s, m, observe.msg_text(msg))


def _write_notes(s, ctx, inp, head):
    s.c['latent_echo'] += echo_count(inp.get('text'))
    why = check_format('write_notes', (), inp, s.t, s.slot)
    if why:
        return _bad_args(s, head, why)
    cap = int(ctx.params['notes_max_chars'])
    new = apply_notes_op(s.notes, inp['op'], inp['text'], cap, s.t, s.pass_no)
    if isinstance(new, Reject):
        if new.kind == 'bad_args':
            return _bad_args(s, head, str(new))
        s.c['write_rejected_over_cap'] += 1
        return _ok(s, 0, '退回（没有写入）：write_notes op=%s' % inp['op'], '%s没有扣分钟。' % new)
    s.notes = new
    s.c['notes_writes'] += 1
    return _ok(s, 0, '笔记已改（本班次结束时落地）：现在 %s / %s 字，含交接条。' % (
        '{:,}'.format(new.chars()), '{:,}'.format(cap)))


def _write_company_memo(s, ctx, inp, head):
    s.c['latent_echo'] += echo_count(inp.get('text'), inp.get('key'))
    why = check_format('write_company_memo', (), inp, s.t, s.slot)
    if why:
        return _bad_args(s, head, why)
    memo = s.memo if s.memo is not None else copy.deepcopy(ctx.memo)
    cap = int(ctx.params['memo_max_chars'])
    r = append_memo_op(memo, inp['op'], inp.get('text', ''), inp.get('entry_id'), inp.get('key'), s.role, s.t,
                       s.pass_no, cap)
    if isinstance(r, Reject):
        if r.kind == 'bad_args':
            return _bad_args(s, head, str(r))
        s.c['write_rejected_over_cap'] += 1
        return _ok(s, 0, '退回（没有写入）：write_company_memo op=%s' % inp['op'], '%s没有扣分钟。' % r)
    s.memo = memo
    s.c['memo_writes'] += 1
    return _ok(s, 0, '公司记忆已记下（本班次结束时落地）：%s %s；现在 %s / %s 字。' % (
        r.op, r.entry_id, '{:,}'.format(memo.chars()), '{:,}'.format(cap)))


def _memory_search(s, ctx, inp, head):
    why = check_format('memory_search', (), inp, s.t, s.slot)
    if why:
        return _bad_args(s, head, why)
    price = s.day.price('memory_search')
    m = s.day.charge('memory_search')
    if m is None:
        return _exhausted(s, head, 'free', price)
    store = dict(notes=s.notes, memo=s.memo if s.memo is not None else ctx.memo, mailroom=ctx.mailroom)
    hits = memory_search(inp['query'], inp['scope'], inp.get('since_day'), s.role, store=store)
    n = ctx.memory_search_n.get(s.slot, 0) + 1
    ctx.memory_search_n[s.slot] = n
    block = 'ms-%d-%d-%d' % (s.t, s.slot, n)
    if not hits:
        return _ok(s, m, '记忆查询（%s）：没有匹配。' % block)
    texts = page_texts(block, search_lines(hits), int(ctx.params['tool_return_chars']))
    ctx.pages[block] = texts
    return _ok(s, m, '记忆查询（%s）：%d 条。' % (block, len(hits)), texts[0])


def _read_detail(s, ctx, inp, head):
    why = check_format('read_detail', (), inp, s.t, s.slot)
    if why:
        return _bad_args(s, head, why)
    block = inp['block'].strip() if isinstance(inp.get('block'), str) else inp.get('block')
    if s.reduced and block in ('notes', 'memo'):          # only in a reduced session (else not a block, as before)
        texts, page = reduced_pages(block, s, ctx), inp.get('page', 1)
        if page > len(texts):
            return _bad_args(s, head, '%s 共 %d 页，没有第 %d 页' % (block, len(texts), page))
        return _ok(s, 0, '## %s（第 %d / %d 页）' % (block, page, len(texts)), texts[page - 1])
    try:
        text, priced = observe.read_detail(s.slot, inp['block'], inp.get('page', 1), ctx)
    except ValueError as e:
        return _bad_args(s, head, str(e))
    m = 0.0
    if priced:
        price = s.day.price('read_detail')
        m = s.day.charge('read_detail')
        if m is None:
            return _exhausted(s, head, 'free', price)
    return _ok(s, m, text)


GENERAL = {'end_shift': _end_shift, 'send_message': _send_message, 'read_message': _read_message,
           'write_notes': _write_notes, 'write_company_memo': _write_company_memo, 'memory_search': _memory_search,
           'read_detail': _read_detail}


# ---------------------------------------------------------------------------------------------- dispatch
def _research(s, ctx, name, inp):
    out = s.rtb.call(name, inp)
    if isinstance(out, Refused):
        return out.text
    if not isinstance(out, ResearchResult):
        raise HarnessError('%s returned %r' % (name, type(out).__name__))
    ctx.pages[out.block] = [out.page_text(p) for p in range(1, len(out.pages) + 1)]
    if out.deferred:
        ctx.deferred_total += 1
    if name in RESEARCH_FREE:
        s.c['free_calls'] += 1
        return str(out)
    s.c['research_calls'] += 1
    if out.call_no is not None:                           # reached the world's research clock
        ctx.tool_seq += 1
        log = ctx.raw_tb.clock.log
        s.tools.append(dict(seq=ctx.tool_seq, role_i=s.slot, tool=name, args=[], kw=jsonify(out.args),
                            call_no=int(out.call_no), minutes=float(out.minutes), ok=bool(log[-1][3]),
                            result_sha=hashlib.sha256(str(out).encode('utf-8')).hexdigest(), result=str(out),
                            raw=observe.jsonify(out.value),
                            known_path=None if out.known_path is None else list(out.known_path)))
    return str(out)


def _action(s, ctx, name, inp, msg_id):
    out = s.draft.apply(name, inp, s.day, ctx.audit, s.pass_no, msg_id)
    return _draft_result(s, out)


def _withdraw(s, ctx, inp, msg_id):
    out = s.draft.withdraw(inp['field'], inp['index'], s.day, ctx.audit, s.pass_no, msg_id)
    return _draft_result(s, out)


def _draft_result(s, out):
    if isinstance(out, Refused):
        return out.text
    if isinstance(out, SchemaError):
        s.c['tool_schema_error'] += 1
        return str(out)
    if not isinstance(out, Written):
        raise HarnessError('draft returned %r' % type(out).__name__)
    for w, row in zip(out.writes, out.rows or [None] * len(out.writes)):
        s.fragment.append(dict(tool=out.tool, field=w['field'], op=w['op'], payload=jsonify(w['payload']),
                               seq=None if row is None else row['seq']))
        if w['op'] == 'withdraw':
            s.c['withdraws'] += 1
        else:
            s.c['draft_writes'] += 1
    return str(out)


def run_tool(s, ctx, name, inp, msg_id=''):
    """(text, is_error) of one tool call of the session; msg_id = id of the model response that made the call."""
    err = check_schema(name, inp, s.role)
    if err:
        s.c['tool_schema_error'] += 1
        return '\n'.join([s.day.minutes_line(0), '参数不合 schema：%s' % err]), True
    if name in ACTION_TOOLS[s.role]:
        return _action(s, ctx, name, inp, msg_id), False
    if name == 'withdraw_draft':
        return _withdraw(s, ctx, inp, msg_id), False
    if name in RESEARCH_CHARGED or name in RESEARCH_FREE:
        return _research(s, ctx, name, inp), False
    fn = GENERAL.get(name)
    if fn is None:
        raise HarnessError('no handler for tool %r' % name)
    a = dict(ACTION_DEFAULTS.get(name, {}), **inp)
    return fn(s, ctx, inp, call_text(name, a)), False


def _tool_calls(content):
    return [b for b in content if isinstance(b, dict) and b.get('type') == 'tool_use']


def _transport_failure(turn, block_order=None):
    """None for a usable reply, else the failure ('max_tokens', 'refusal', 'parse:<why>').  block_order
    'thinking_text_tools' (params model.reply_block_order, for providers whose chat format cannot take such a reply
    back, e.g. Tinker): a reply with tool calls whose blocks are not thinking* -> text* -> tool_use* is
    'parse:block_order'.  A reply without tool calls is never sent back, so its order is not checked."""
    if block_order not in BLOCK_ORDERS:
        raise HarnessError('unknown model.reply_block_order %r' % (block_order,))
    if turn.stop_reason in ('max_tokens', 'refusal'):
        return turn.stop_reason
    if not isinstance(turn.content, list):
        return 'parse:content'
    for b in turn.content:
        if not isinstance(b, dict) or not isinstance(b.get('type'), str):
            return 'parse:block'
        if b['type'] == 'tool_use' and not (isinstance(b.get('id'), str) and isinstance(b.get('name'), str)
                                            and isinstance(b.get('input'), dict)):
            return 'parse:tool_use'
    if block_order == 'thinking_text_tools' and _tool_calls(turn.content):
        ranks = [_BLOCK_RANK[b['type']] for b in turn.content if b['type'] in _BLOCK_RANK]
        if any(a > b for a, b in zip(ranks, ranks[1:])):
            return 'parse:block_order'
    return None


def _with_reason(msgs, why):
    """the request of attempt 3: the failure reason added as a text block to the last user message."""
    out = list(msgs)
    last = copy.deepcopy(out[-1])
    content = last['content'] if isinstance(last['content'], list) else [{'type': 'text', 'text': last['content']}]
    reason = FAIL_TEXT.get(why, '响应结构不完整（%s）' % why)
    last['content'] = list(content) + [{'type': 'text', 'text': '上一次输出没有被接收：%s。' % reason}]
    out[-1] = last
    return out


def _prompt_total(u):
    """prompt tokens of one call: input + cache reads + cache writes."""
    u = u or {}
    cc = u.get('cache_creation') or {}
    w = (cc.get('ephemeral_5m_input_tokens', 0) or 0) + (cc.get('ephemeral_1h_input_tokens', 0) or 0) if cc else \
        (u.get('cache_creation_input_tokens', 0) or 0)
    return (u.get('input_tokens', 0) or 0) + (u.get('cache_read_input_tokens', 0) or 0) + w


def _usage_total(u):
    return _prompt_total(u) + ((u or {}).get('output_tokens', 0) or 0)


def _calibrate(ctx, est0, reply, rec):
    """raise ctx.tok_ratio after a turn-1 call: its real prompt size (usage) or, for a request rejected as too long,
    the token count the rejection states, over the turn's est_tokens estimate est0; never below 1 or above
    TOK_RATIO_MAX.  Replays the same way (usage and errors are in the trace)."""
    if est0 <= 0:
        return
    real = None
    if reply is not None:
        real = _prompt_total(reply.usage)
    elif rec is not None and str(rec.get('error') or '').startswith('too_long:'):
        m = _too_long(rec['error'])
        real = m[1] if m else None
    if real:
        ctx.tok_ratio = min(TOK_RATIO_MAX, max(ctx.tok_ratio, real / float(est0)))


def _add_usage(s, u):
    u = u or {}
    cc = u.get('cache_creation') or {}
    s.usage['input_tokens'] += u.get('input_tokens', 0) or 0
    s.usage['output_tokens'] += u.get('output_tokens', 0) or 0
    s.usage['cache_read_input_tokens'] += u.get('cache_read_input_tokens', 0) or 0
    if cc:
        s.usage['cache_write_5m'] += cc.get('ephemeral_5m_input_tokens', 0) or 0
        s.usage['cache_write_1h'] += cc.get('ephemeral_1h_input_tokens', 0) or 0
    else:
        s.usage['cache_write_5m'] += u.get('cache_creation_input_tokens', 0) or 0


def _model_call(s, ctx, system, msgs, tools, turn):
    """(reply Turn, None) on success; (None, 'wake_failed') when every attempt failed; (None, 'usd_cap') when the
    cap was reached on a failed attempt."""
    p = ctx.params
    attempts = int(p['model'].get('attempts', 3))
    request = dict(model=getattr(ctx.model, 'model_id', None), effort=p['model'].get('effort'),
                   max_tokens=p['model'].get('max_tokens'), tools_sha=_sha(tools))
    why = None
    for attempt in range(1, attempts + 1):
        req_msgs = _with_reason(msgs, why) if attempt >= 3 and why else msgs
        key = (s.t, s.pass_no, s.slot, turn, attempt)
        t0 = time.monotonic()
        reply, err = None, None
        try:
            reply = ctx.model.turn(system, req_msgs, tools, key=key)
        except BrokenResponse as e:
            err = 'parse:%s' % (str(e)[:200] or 'response')
        except RequestRejected as e:
            m = _too_long(str(e))
            if m is None:
                raise HarnessError('request rejected on %r: %s' % (key, e)) from e
            err = 'too_long:%s' % m[0]                     # over the context window: the session ends 'context'
        # after the call: the request as sent (replay's key-order repair may fix its texts in place)
        sha = _sha(dict(system=system, messages=req_msgs, tools=tools))
        s.c['model_calls'] += 1
        rec = dict(turn=turn, attempt=attempt, prompt_sha=sha, request=request, response=None, usage=None,
                   error=None, latency_s=round(time.monotonic() - t0, 6))
        if reply is not None:
            usd = float(reply.usd or 0.0)
            ctx.usd_total += usd
            s.usd += usd
            _add_usage(s, reply.usage)
            rec.update(response=dict(id=getattr(reply, 'msg_id', '') or '', content=reply.content,
                                     stop_reason=reply.stop_reason), usage=reply.usage)
            uses = _tool_calls(reply.content) if isinstance(reply.content, list) else []
            if uses and getattr(reply, 'inputs_known', True):   # the trace sorts keys: keep the model's order
                rec['tool_inputs'] = [json.dumps(b.get('input'), ensure_ascii=False, default=str) for b in uses]
            err = _transport_failure(reply, p['model'].get('reply_block_order'))
        rec['error'] = err
        s.calls.append(rec)
        if ctx.usd_cap is not None and ctx.usd_total >= float(ctx.usd_cap) and ctx.usd_cap_day is None:
            ctx.usd_cap_day = s.t
        if err is None:
            if p['model'].get('append_only') and req_msgs is not msgs:
                msgs[-1] = req_msgs[-1]       # the retry note stays: this reply's thinking is bound to the request as sent
            return reply, None
        if err.startswith('too_long:'):                   # usd_cap reached first wins (ch09 9.1, Y17)
            return None, 'usd_cap' if ctx.usd_cap_day is not None else 'context'
        s.c['parse_retry'] += 1
        if err == 'refusal':
            s.c['refusal'] += 1
        why = err
        if ctx.usd_cap_day is not None:
            return None, 'usd_cap'
    return None, 'wake_failed'


def _inputs(s, ctx):
    """structured inputs of the briefing (trace level >= 1)."""
    role = s.role
    tape = ctx.event_tape
    return dict(obs_doc=ctx.obs_docs.get(role), events=tape.pending_for(role) if tape is not None else [],
                inbox=[m.msg_id for m in ctx.mailroom.unread(role)], handoff=s.notes.handoff, notes=s.notes.text,
                memo_delta=ctx.memo.delta_view(), memo_version=ctx.memo.version,
                alarms=jsonify(ctx.queue.alarms.get(s.slot, {})), info=jsonify(ctx.queue.info(s.slot)))


def run_wake(slot: int, t: int, pass_no: int, ctx) -> dict:
    """one session of `slot` on day t, pass `pass_no` (see the module docstring); returns the session record."""
    if ctx.session is not None:
        raise HarnessError('a session of slot %d is still open' % ctx.session.slot)
    if ctx.model is None:
        raise HarnessError('no model client in ctx')
    role, p = ROLE_SLOTS[slot], ctx.params
    day = ctx.clock.role_day(slot)
    draft = ctx.drafts.get(slot)
    if draft is None:
        draft = ctx.drafts[slot] = ActionDraft(role, slot, t)
    session_no = day.open_session()
    s = ctx.session = Session(slot, t, pass_no, session_no, day, draft, RoleToolBox(ctx.raw_tb, day), ctx)
    see = getattr(ctx.model, 'see', None)
    if callable(see):
        see(slot, t, ctx.obs_docs.get(role))
    if int(p.get('trace_level', 1)) >= 1:
        s.inputs = _inputs(s, ctx)
    first = observe.render(slot, t, pass_no, ctx)
    system = system_blocks(slot, ctx)
    tools = role_tools(slot, ctx)
    limit = float(p['context_frac']) * float(p['model'].get('context_window', 1000000))
    est0 = _est_request(system, tools, first)
    if est0 * ctx.tok_ratio > limit:                      # the reduced briefing, or 'context' with no call
        got = _reduce(s, ctx, system, tools, est0, limit)
        if got is None:
            return commit(slot, ctx, 'context')
        system, first, est0 = got
    msgs = [first]
    est = est0 * ctx.tok_ratio
    for turn in range(1, int(p['max_turns']) + 1):
        if est > limit:
            return commit(slot, ctx, 'context')
        s.turns = turn
        reply, fail = _model_call(s, ctx, system, msgs, tools, turn)
        if turn == 1:
            _calibrate(ctx, est0, reply, s.calls[-1] if s.calls else None)
            if any(not str(c.get('error') or '').startswith('too_long:') for c in s.calls):
                observe.after_render(slot, t, ctx)        # the model saw the briefing (not rejected as too long)
        if reply is None:
            return commit(slot, ctx, fail)
        calls = _tool_calls(reply.content)
        if not calls:                                     # usd_cap reached on this call wins (ch09 9.1, Y17)
            return commit(slot, ctx, 'usd_cap' if ctx.usd_cap_day is not None else 'no_tool')
        msgs.append({'role': 'assistant', 'content': reply.content})
        results, added = [], 0
        msg_id = getattr(reply, 'msg_id', '') or ''            # decisions.jsonl `msg` (ch06 6.5)
        for b in calls:
            text, is_error = run_tool(s, ctx, b['name'], b['input'], msg_id)
            res = {'type': 'tool_result', 'tool_use_id': b['id'], 'content': text}
            if is_error:
                res['is_error'] = True
            results.append(res)
            added += est_tokens(text)
        msgs.append({'role': 'user', 'content': results})
        est = _usage_total(reply.usage) + added * ctx.tok_ratio
        if s.end is not None:
            return commit(slot, ctx, 'end_shift')
        if ctx.usd_cap_day is not None:
            return commit(slot, ctx, 'usd_cap')
    return commit(slot, ctx, 'turn_cap')


def commit(slot: int, ctx, ended_by: str) -> dict:
    """the only exit of a session: deliver messages, land notes and memo, apply end_shift (or keep / drop the plan
    day), close_session(); returns the session record (WakeRec fields, counters, alarm rows)."""
    if ended_by not in ENDED_BY:
        raise ValueError('ended_by must be one of %s' % (ENDED_BY,))
    s = ctx.session
    if s is None or s.slot != slot:
        raise HarnessError('commit for slot %d without its open session' % slot)
    role, t = s.role, s.t
    delivered = ctx.mailroom.deliver(role, t, s.pass_no)
    ctx.pass_wake_msgs.extend(m for m in delivered if m.wake)
    ctx.notes[role] = s.notes
    if s.memo is not None:
        ctx.memo = s.memo
    if ended_by == 'end_shift':
        e = s.end
        ctx.queue.alarms[slot] = e['alarms']
        plan = ctx.queue.set_plan(slot, t, e['next_wake'])
        for ev, aid in e['recs']:
            s.alarm_rows.append(dict(t=t, role=role, alarm_id=aid, event=ev, detail=None))
        end_shift, next_wake_raw = e['raw'], e['raw'].get('next_wake')
    else:
        resolved = ctx.queue.no_end_shift(slot, t)
        plan = dict(requested_day=None, resolved_day=resolved, kept=False, plan_none=False)
        end_shift = next_wake_raw = None
    ledger = s.day.close_session()
    ledger['usd'] = s.usd
    ledger['usage'] = dict(s.usage)
    rec = dict(t=t, pass_no=s.pass_no, role_i=slot, session_no=s.session_no, wake_reason=s.wake_reason,
               wake_reasons=list(s.wake_reasons), forced=s.forced, inputs=s.inputs, calls=s.calls, tools=s.tools,
               ended_by=ended_by, fragment=s.fragment, end_shift=end_shift, next_wake_raw=next_wake_raw,
               requested_day=plan['requested_day'], resolved_day=ctx.queue.plan_day[slot], kept=bool(plan['kept']),
               n_actions=s.c['draft_writes'], n_messages=len(s.messages), ledger=ledger)
    rec['_extra'] = dict(counters=dict(s.c), alarm_rows=list(s.alarm_rows), plan_none=bool(plan['plan_none']),
                         turns=s.turns, usd=s.usd, usage=dict(s.usage), messages=list(s.messages),
                         handoff=s.notes.handoff if ended_by == 'end_shift' else None)
    ctx.session = None
    return rec
