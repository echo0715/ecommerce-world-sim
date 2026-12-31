"""Role notes, company memo, archive, memory_search and the _ECHO scan (ch07).

RoleNotes: free text + handoff (the last successful end_shift note); len(text) + len(handoff) <= notes_max_chars.
write_notes ops: replace, append (new paragraph), delete (exact paragraph, else bad_args).  append and delete keep
every other byte of the text as written (only the separator next to the deleted paragraph goes; append adds one blank
line before the new paragraph unless the text already ends with one).  CompanyMemo: entries any role reads and
writes; frozen part (stable prefix) + quarter delta, folded when t % 91 == 0 and the delta is not empty, merge only
(no entry is dropped).  Writes over a cap are returned whole (write_rejected_over_cap, no minutes).  The caller works
on a copy during a session and lands it at commit().  Replaced / deleted text and replaced handoffs go to the role's
archive (RoleNotes.archive); every memo write stays in CompanyMemo.log.
Only these writers exist: apply_notes_op, set_handoff, append_memo_op.  None of them sees the observation.
A refusal is a Reject (a str with .kind 'bad_args' or 'over_cap').
memory_search(query, scope, since_day, role, store): case-insensitive substring search over one scope of the role's
memory (notes: handoff and paragraphs; archive; company: every memo version in the write log; messages: sent and
received, delivered); returns Hit strings, newest first where the unit has a day; search_lines(hits) gives the
lines the caller pages (ms-<day>-<slot>-<n>, 2,500 characters a page).  No ranking, no summary, no cap.
_ECHO counts SCANNED latent names (echo_hits / echo_count); count only, never blocks a write.
disk_docs(notes, memo): the memory/ files of ch07 7.1 as JSON-ready values (the caller writes them).
Layer 1: imports roles; sim05 names allowed: interface.LATENT_NAMES.
"""
import copy
import dataclasses
import re
from dataclasses import dataclass, field

from sim05.interface import LATENT_NAMES

from .roles import P, SLOT

FOLD_DAYS = 91
NOTE_OPS = ('replace', 'append', 'delete')
MEMO_OPS = ('add', 'edit', 'delete')
SCOPES = ('notes', 'archive', 'company', 'messages')


class Reject(str):
    """refusal text with a kind: 'bad_args' (Refused('bad_args'), local_reject) or 'over_cap'
    (write_rejected_over_cap, no minutes)."""

    def __new__(cls, text, kind):
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj


@dataclass
class RoleNotes:
    role: str
    text: str = ''
    handoff: str = ''
    updated_day: int = -1
    handoff_day: int = None           # day of the end_shift that wrote the handoff
    archive: list = field(default_factory=list)   # [{day, pass_no, what, text}] removed text, in order

    def chars(self):
        return len(self.text) + len(self.handoff)


@dataclass
class MemoEntry:
    entry_id: str                # 'c-<day>-<slot>-<n>'
    key: str
    text: str
    created_by: str
    created_day: int
    by: str
    day: int


@dataclass
class MemoOp:
    seq: int
    day: int
    pass_no: int
    by: str
    op: str                      # 'add' | 'edit' | 'delete'
    entry_id: str
    key: str
    text: str


@dataclass
class CompanyMemo:
    version: int = 0
    frozen: tuple = ()           # MemoEntry of the last fold, creation order
    delta: list = field(default_factory=list)    # MemoOp since the last fold, write order
    log: list = field(default_factory=list)      # every MemoOp ever (memory_search 'company', old versions)

    def entries(self):
        """{entry_id: MemoEntry} now (frozen part with the delta applied), creation order."""
        cur = {e.entry_id: copy.copy(e) for e in self.frozen}
        for op in self.delta:
            _apply(cur, op)
        return cur

    def chars(self):
        return sum(len(e.text) + len(e.key or '') for e in self.entries().values())

    def delta_view(self):
        """entries changed since the last fold, creation order: dicts with entry_id, key, created_by,
        created_day, by, day, text, deleted (the briefing block of ch07 7.5)."""
        cur = self.entries()
        touched, order = set(), []
        for op in self.delta:
            if op.entry_id not in touched:
                touched.add(op.entry_id)
                order.append(op.entry_id)
        created = {e.entry_id: i for i, e in enumerate(self.frozen)}
        for i, op in enumerate(self.delta):
            created.setdefault(op.entry_id, len(self.frozen) + i)
        out = []
        for eid in sorted(order, key=lambda x: created[x]):
            e = cur.get(eid)
            if e is None:
                out.append(dict(entry_id=eid, key=None, created_by=None, created_day=None, by=None, day=None,
                                text='', deleted=True))
            else:
                out.append(dict(entry_id=e.entry_id, key=e.key, created_by=e.created_by, created_day=e.created_day,
                                by=e.by, day=e.day, text=e.text, deleted=False))
        return out

    def fold(self, t):
        """quarter fold at the start of day t (t % 91 == 0, before the first pass): merge the delta into the
        frozen part, version + 1.  No write this quarter: nothing changes.  Returns True if it folded."""
        if int(t) % FOLD_DAYS != 0 or not self.delta:
            return False
        self.frozen = tuple(self.entries().values())
        self.delta = []
        self.version += 1
        return True


def _apply(cur, op):
    if op.op == 'add':
        cur[op.entry_id] = MemoEntry(op.entry_id, op.key, op.text, op.by, op.day, op.by, op.day)
    elif op.op == 'edit':
        e = cur[op.entry_id]
        e.text, e.by, e.day = op.text, op.by, op.day
        if op.key is not None:
            e.key = op.key
    elif op.op == 'delete':
        cur.pop(op.entry_id, None)


AMBIGUOUS = frozenset({'E', 'M', 'G', 'm', 'c0', 'conv', 'quality', 'sigma', 'alpha', 'delta', 'zeta',
                       'psi', 'lam', 'fraud', 'patience', 'u_s', 'a_max'})
SCANNED = LATENT_NAMES - AMBIGUOUS
if not AMBIGUOUS <= LATENT_NAMES or len(AMBIGUOUS) + len(SCANNED) != len(LATENT_NAMES):
    raise AssertionError('memory: AMBIGUOUS must be a subset of LATENT_NAMES')
_ECHO = re.compile(r'(?<![A-Za-z0-9_])(' + '|'.join(sorted(SCANNED, key=len, reverse=True)) + r')(?![A-Za-z0-9_])')


def echo_hits(text):
    """number of SCANNED latent names in `text` (latent_echo counter)."""
    return len(_ECHO.findall(text or ''))


def echo_count(*parts):
    """_ECHO hits over every part of one write (ch07 7.6): strings, None, or lists of strings (message refs).  The
    caller scans each write once, refused writes too; the count is only reported (latent_echo)."""
    n = 0
    for x in parts:
        if x is None:
            continue
        if isinstance(x, str):
            n += echo_hits(x)
        elif isinstance(x, (list, tuple)):
            n += echo_count(*x)
        else:
            n += echo_hits(str(x))
    return n


def _copy_notes(notes):
    """copy for a write: the archive list is copied, its (never changed) entries are shared."""
    return dataclasses.replace(notes, archive=list(notes.archive))


_SEP = re.compile(r'(\n\s*\n)')


def _parts(text):
    """(paragraphs, separators) of text; paragraphs are blocks separated by blank lines (whitespace-only lines
    count as blank); text == p0 + s0 + p1 + s1 + ... + pn."""
    if not text:
        return [], []
    parts = _SEP.split(text)
    return parts[0::2], parts[1::2]


def _paragraphs(text):
    return _parts(text)[0]


def _delete_paragraph(text, i):
    """text without paragraph i and the one separator next to it; every other byte stays as written."""
    paras, seps = _parts(text)
    if len(paras) == 1:
        return ''
    if i < len(paras) - 1:
        paras, seps = paras[:i] + paras[i + 1:], seps[:i] + seps[i + 1:]
    else:
        paras, seps = paras[:i], seps[:i - 1]
    out = [paras[0]]
    for sep, para in zip(seps, paras[1:]):
        out += [sep, para]
    return ''.join(out)


def _append_paragraph(text, new):
    """text + new as a new paragraph: one blank line between them unless the text already ends with one."""
    if not text:
        return new
    if re.search(r'\n\s*\n\Z', text):
        return text + new
    return text + ('\n' if text.endswith('\n') else '\n\n') + new


def _over(now, after, cap):
    return Reject('当前 %d 字，这次写入后会是 %d 字，上限 %d。' % (now, after, cap), 'over_cap')


def apply_notes_op(notes, op, text, cap=None, day=None, pass_no=None):
    """new RoleNotes after write_notes(op, text), or a Reject (bad_args: unknown op, delete finds no identical
    paragraph; over_cap: the total would pass `cap`, default notes_max_chars).  `notes` is not changed."""
    cap = int(P['notes_max_chars'] if cap is None else cap)
    if op not in NOTE_OPS:
        return Reject('op=%r 不在 %s 之中' % (op, '、'.join(NOTE_OPS)), 'bad_args')
    text = str(text)
    new = _copy_notes(notes)
    if op == 'replace':
        removed = [('text', notes.text)] if notes.text else []
        new.text = text
    elif op == 'append':
        removed = []
        new.text = _append_paragraph(notes.text, text)
    else:
        paras = _paragraphs(notes.text)
        if text not in paras:
            return Reject('笔记里没有和 text 完全相同的段落', 'bad_args')
        i = paras.index(text)
        removed = [('paragraph', paras[i])]
        new.text = _delete_paragraph(notes.text, i)
    if new.chars() > cap:
        return _over(notes.chars(), new.chars(), cap)
    for what, old in removed:
        new.archive.append(dict(day=day, pass_no=pass_no, what=what, text=old))
    if day is not None:
        new.updated_day = int(day)
    return new


def set_handoff(notes, note, day, cap=None, pass_no=None):
    """new RoleNotes with handoff = note (end_shift), the old handoff archived; or Reject over_cap."""
    cap = int(P['notes_max_chars'] if cap is None else cap)
    new = _copy_notes(notes)
    new.handoff = str(note)
    if new.chars() > cap:
        return _over(notes.chars(), new.chars(), cap)
    if notes.handoff:
        new.archive.append(dict(day=day, pass_no=pass_no, what='handoff', text=notes.handoff))
    new.handoff_day = int(day)
    return new


def next_entry_id(memo, day, slot):
    """'c-<day>-<slot>-<n>', n counted per (day, slot) over every add ever written (log and delta)."""
    prefix = 'c-%d-%d-' % (int(day), int(slot))
    ids = {op.entry_id for op in list(memo.log) + list(memo.delta) if op.op == 'add' and op.entry_id.startswith(prefix)}
    ids |= {e.entry_id for e in memo.frozen if e.entry_id.startswith(prefix)}
    return prefix + str(len(ids) + 1)


def append_memo_op(memo, op, text, entry_id, key, by, day, pass_no, cap=None):
    """apply one write_company_memo to the working copy `memo` (changed in place) and return the MemoOp, or a
    Reject (bad_args: unknown op, entry_id missing or not found; over_cap: the total would pass `cap`)."""
    cap = int(P['memo_max_chars'] if cap is None else cap)
    if op not in MEMO_OPS:
        return Reject('op=%r 不在 %s 之中' % (op, '、'.join(MEMO_OPS)), 'bad_args')
    cur = memo.entries()
    if op in ('edit', 'delete') and entry_id not in cur:
        return Reject('没有 entry_id=%r 这一条' % (entry_id,), 'bad_args')
    if op == 'add':
        entry_id = next_entry_id(memo, day, SLOT[by])
    rec = MemoOp(len(memo.log) + 1, int(day), int(pass_no), by, op, entry_id, key,
                 '' if op == 'delete' else str(text))
    now = sum(len(e.text) + len(e.key or '') for e in cur.values())
    _apply(cur, rec)
    after = sum(len(e.text) + len(e.key or '') for e in cur.values())
    if after > cap:
        return _over(now, after, cap)
    memo.delta.append(rec)
    memo.log.append(rec)
    return rec


# ----------------------------------------------------------------------------------------------- memory_search
class Hit(str):
    """one memory_search match: str = header line + '\n' + text.  scope, ref (handoff / paragraph number / archive
    index / entry_id / msg_id), day (None when the unit has no day), header, text."""

    def __new__(cls, scope, ref, day, header, text):
        s = super().__new__(cls, header + '\n' + text)
        s.scope, s.ref, s.day, s.header, s.text = scope, ref, day, header, text
        return s


ARCHIVE_WHAT = {'text': '被替换的正文', 'paragraph': '删掉的段落', 'handoff': '被替换的交接条'}


def _get(store, name):
    if store is None:
        return None
    if isinstance(store, dict):
        return store.get(name)
    return getattr(store, name, None)


def _day(d):
    return '—' if d is None else str(d)


def _units_notes(notes):
    if notes is None:
        return []
    out = []
    if notes.handoff:
        out.append(Hit('notes', 'handoff', notes.handoff_day, '笔记 · 交接条（第 %s 天写）' % _day(notes.handoff_day),
                       notes.handoff))
    day = notes.updated_day if notes.updated_day is not None and notes.updated_day >= 0 else None
    for i, para in enumerate(_paragraphs(notes.text), 1):
        out.append(Hit('notes', i, day, '笔记 · 第 %d 段（正文最近写入：第 %s 天）' % (i, _day(day)), para))
    return out


def _units_archive(notes):
    if notes is None:
        return []
    out = []
    for i, a in reversed(list(enumerate(notes.archive))):                  # newest first
        out.append(Hit('archive', i + 1, a.get('day'), '归档 · 第 %s 天第 %s 轮 · %s' % (
            _day(a.get('day')), _day(a.get('pass_no')), ARCHIVE_WHAT.get(a.get('what'), a.get('what'))),
            a.get('text', '')))
    return out


def _units_company(memo):
    if memo is None:
        return []
    cur = memo.entries()
    last, keys, key_at = {}, {e.entry_id: e.key for e in memo.frozen}, {}
    for op in memo.log:                                                      # the entry's key after each write
        last[op.entry_id] = op.seq
        if op.op == 'add' or (op.op == 'edit' and op.key is not None):
            keys[op.entry_id] = op.key
        key_at[op.seq] = keys.get(op.entry_id)
    out = []
    for op in reversed(list(memo.log)):                                      # newest first
        if op.op == 'delete':
            status = '删除'
        elif op.entry_id in cur and last.get(op.entry_id) == op.seq:
            status = '当前版本'
        else:
            status = '旧版本'
        key = key_at.get(op.seq)
        head = '公司记忆 · `%s`　key=%s　第 %d 天第 %d 轮 %s %s（%s）' % (
            op.entry_id, '—' if key is None else key, op.day, op.pass_no, op.by, op.op, status)
        h = Hit('company', op.entry_id, op.day, head, op.text)
        h.search = '\n'.join([op.entry_id, key or '', op.text])
        out.append(h)
    logged = set(last)
    for e in memo.frozen:                                                    # entries with no write in the log
        if e.entry_id not in logged:
            head = '公司记忆 · `%s`　key=%s　建立：%s 第 %s 天　最近写入：%s 第 %s 天（当前版本）' % (
                e.entry_id, '—' if e.key is None else e.key, e.created_by, e.created_day, e.by, e.day)
            h = Hit('company', e.entry_id, e.day, head, e.text)
            h.search = '\n'.join([e.entry_id, e.key or '', e.text])
            out.append(h)
    return out


def _units_messages(store, role):
    msgs = _get(store, 'messages')
    if msgs is None:
        mr = _get(store, 'mailroom')
        msgs = mr.history(role) if mr is not None else ()
    msgs = sorted(msgs, key=lambda m: (m.day_sent, m.pass_no, SLOT.get(m.sender, 99), _msg_n(m.msg_id), m.msg_id),
                  reverse=True)                                              # the inbox order, newest first
    out = []
    for m in msgs:
        head = '消息 · `%s` 第 %d 天第 %d 轮 %s → %s　wake=%s' % (m.msg_id, m.day_sent, m.pass_no, m.sender,
                                                         '、'.join(m.to), 'True' if m.wake else 'False')
        if m.refs:
            head += '　refs: ' + ', '.join(m.refs)
        h = Hit('messages', m.msg_id, m.day_sent, head, m.text)
        h.search = '\n'.join([m.msg_id, m.sender, ' '.join(m.to), ' '.join(m.refs), m.text])
        out.append(h)
    return out


def _msg_n(msg_id):
    """n of 'm-<day>-<slot>-<n>' (0 for another shape)."""
    try:
        return int(msg_id.rsplit('-', 1)[1])
    except (ValueError, IndexError):
        return 0


def memory_search(query, scope, since_day, role, store=None):
    """matches of `query` in one scope of `role`'s memory, as Hit strings (ch07 7.3-7.4, ch05 5.7).

    store: dict or object with notes (the role's RoleNotes, the session's working copy), memo (CompanyMemo, the
    working copy when the session wrote one), and messages (the role's sent and received messages) or mailroom
    (MailRoom: history(role)).  No store: no matches.  scope (checked by the caller): notes = handoff and each
    paragraph of the text (day = handoff day / last write of the text); archive = replaced text, deleted paragraphs,
    replaced handoffs, newest first; company = every version in the memo's write log, newest first, each marked
    当前版本 / 旧版本 / 删除 (entry_id and key are searched too); messages = delivered messages the role sent or
    received, newest first (msg_id, sender, recipients and refs searched too; nothing is marked read).
    Match: query is a substring of the unit, both casefolded; an empty query matches every unit.  since_day: only
    units with a day >= since_day."""
    if scope not in SCOPES or store is None:
        return []
    if scope == 'notes':
        units = _units_notes(_get(store, 'notes'))
    elif scope == 'archive':
        units = _units_archive(_get(store, 'notes'))
    elif scope == 'company':
        units = _units_company(_get(store, 'memo'))
    else:
        units = _units_messages(store, role)
    q = str(query or '').casefold()
    out = []
    for u in units:
        if since_day is not None and (u.day is None or u.day < int(since_day)):
            continue
        if q in getattr(u, 'search', u.text).casefold():
            out.append(u)
    return out


def search_lines(hits):
    """lines of a memory_search result for paging (each hit: its header line, then its text lines)."""
    out = []
    for h in hits:
        out.append(h.header)
        out.extend(h.text.split('\n'))
    return out


# ----------------------------------------------------------------------------------------------- files
def disk_docs(notes, memo):
    """the memory/ files of ch07 7.1 as JSON-ready values: {'notes_<role>.json': dict, 'archive_<role>.jsonl': [rows],
    'memo_company.json': dict}.  notes: {role: RoleNotes}; memo: CompanyMemo."""
    out = {}
    for role in sorted(notes, key=lambda r: SLOT.get(r, 99)):
        n = notes[role]
        out['notes_%s.json' % role] = dict(role=n.role, text=n.text, handoff=n.handoff, updated_day=n.updated_day,
                                           handoff_day=n.handoff_day, chars=n.chars())
        out['archive_%s.jsonl' % role] = [dict(a) for a in n.archive]
    out['memo_company.json'] = dict(version=memo.version, frozen=[dataclasses.asdict(e) for e in memo.frozen],
                                    delta=[dataclasses.asdict(o) for o in memo.delta],
                                    log=[dataclasses.asdict(o) for o in memo.log], chars=memo.chars())
    return out
