"""Messages between roles (ch07 7.7).

agent05solo: there is one role and no send_message / read_message tool, so no message is ever sent; the MailRoom is
kept, always empty, so the agent state, the trace (messages.jsonl, the messages sha256) and the ch11 counts keep the
agent05 format (all zero).

Message is frozen; msg_id 'm-<day>-<slot>-<n>' with n counted per (day, sender slot) across sessions (given at send
time).  Recipients: one or more other roles, no self, no repeats (else bad_args).  Text <= msg_max_chars (8,000);
longer is returned whole (msg_too_long, no minutes).  refs: shape 'prefix:id' only (no lookup).  wake defaults to
True.  Price: send_message 5 minutes per recipient, charged by the caller for the whole message.  MailRoom tracks per
recipient queued (in the sender's open session) -> delivered (sender's commit, every ending) -> read (full text in a
briefing, or read_message).  Inbox order is neutral: (day sent, pass, sender slot, n of the msg_id), wake=True and
wake=False alike.  The briefing shows unread messages in that order in full while they fit inbox_tokens, then header
lines (observe.inbox_split).  No quota, no expiry, no archive.  stats(): the ch07 7.7 / ch11 message counts (offline
only, never shown to the agent).
Layer 1: imports roles; no sim05.
"""
import re
from dataclasses import dataclass

from .roles import N_ROLES, P, ROLE_SLOTS, SLOT

REF_RE = re.compile(r'[^:\s]+:\S+')
MSG_ID_RE = re.compile(r'm-(-?\d+)-(\d+)-(\d+)')
STATES = ('queued', 'delivered', 'read')


@dataclass(frozen=True)
class Message:
    msg_id: str
    day_sent: int
    pass_no: int
    sender: str
    to: tuple
    text: str
    refs: tuple = ()
    wake: bool = True


def msg_seq(msg_id):
    """n of 'm-<day>-<slot>-<n>' (int), for a numeric order inside one (day, sender)."""
    m = MSG_ID_RE.fullmatch(msg_id)
    return int(m.group(3)) if m else 0


def order_key(msg):
    """neutral inbox order: (day sent, pass, sender slot, n)."""
    return (msg.day_sent, msg.pass_no, SLOT[msg.sender], msg_seq(msg.msg_id), msg.msg_id)


def check_format(sender, to, refs=()):
    """None if `to` and `refs` have the right shape, else the reason (Refused('bad_args') at the caller):
    to = one or more role names other than the sender, no repeats; every ref is 'prefix:id'."""
    if isinstance(to, str) or not isinstance(to, (list, tuple)) or not to:
        return 'to 须是一个或多个岗位名的列表'
    for r in to:
        if r not in SLOT:
            return 'to 里的 %r 不是岗位名（%s）' % (r, '、'.join(ROLE_SLOTS))
    if sender in to:
        return 'to 里有自己（%s）' % sender
    if len(set(to)) != len(to):
        return 'to 里有重复的岗位'
    if isinstance(refs, str) or not isinstance(refs, (list, tuple)):
        return 'refs 须是列表'
    for x in refs:
        if not isinstance(x, str) or not REF_RE.fullmatch(x):
            return 'refs 里的 %r 不是 前缀:id 的形状' % (x,)
    return None


def too_long(text, params=None):
    """True if the text is over msg_max_chars (the message is returned whole: msg_too_long, no minutes)."""
    p = P if params is None else params
    return len(text) > int(p['msg_max_chars'])


class MailRoom:
    STATES = STATES

    def __init__(self, params=None):
        self.params = P if params is None else params
        self.messages = {}                      # msg_id -> Message
        self.state = {}                         # (msg_id, role) -> 'queued' | 'delivered' | 'read'
        self.outbox = {}                        # sender role -> [msg_id] queued in its open session
        self.seq = {}                           # (day, sender slot) -> last n
        self.delivered_at = {}                  # msg_id -> (day, pass_no) of delivery
        self.read_at = {}                       # (msg_id, role) -> day read
        self.unread_ids = {}                    # role -> {msg_id} delivered and not read (index for unread())

    # ------------------------------------------------------------------------------------------- send
    def new_id(self, day, sender):
        k = (int(day), SLOT[sender])
        n = self.seq.get(k, 0) + 1
        self.seq[k] = n
        return 'm-%d-%d-%d' % (k[0], k[1], n)

    def send(self, sender, to, text, day, pass_no, wake=True, refs=()):
        """build and queue a message (format and length already checked by the caller).  Returns the Message."""
        msg = Message(self.new_id(day, sender), int(day), int(pass_no), sender, tuple(to), str(text),
                      tuple(refs), bool(wake))
        self.queue(msg)
        return msg

    def queue(self, msg):
        """put `msg` in its sender's outbox; recipients cannot see it until deliver()."""
        if msg.msg_id in self.messages:
            raise ValueError('message %s already exists' % msg.msg_id)
        self.messages[msg.msg_id] = msg
        self.outbox.setdefault(msg.sender, []).append(msg.msg_id)
        for r in msg.to:
            self.state[(msg.msg_id, r)] = 'queued'
        return msg

    def deliver(self, sender, day, pass_no):
        """sender's commit(): its queued messages become delivered (every session ending).  Returns all delivered
        messages in send order; the caller keeps the wake=True ones for next_pass."""
        out = []
        for mid in self.outbox.pop(sender, []):
            msg = self.messages[mid]
            for r in msg.to:
                self.state[(mid, r)] = 'delivered'
                self.unread_ids.setdefault(r, set()).add(mid)
            self.delivered_at[mid] = (int(day), int(pass_no))
            out.append(msg)
        return out

    # ------------------------------------------------------------------------------------------- read
    def inbox(self, role, unread_only=True):
        """messages delivered to `role` (unread only by default), neutral order."""
        if unread_only:
            return sorted((self.messages[mid] for mid in self.unread_ids.get(role, ())), key=order_key)
        msgs = [m for (mid, r), st in self.state.items() if r == role and st in ('delivered', 'read')
                for m in (self.messages[mid],)]
        return sorted(msgs, key=order_key)

    def unread(self, role):
        return self.inbox(role, unread_only=True)

    def can_read(self, msg_id, role):
        """True if `role` sent `msg_id` or it was delivered to `role` (read_message format check)."""
        m = self.messages.get(msg_id)
        if m is None:
            return False
        if m.sender == role:
            return True
        return self.state.get((msg_id, role)) in ('delivered', 'read')

    def mark_read(self, msg_id, role, day=None):
        """the full text reached `role` (briefing or read_message): delivered -> read."""
        if self.state.get((msg_id, role)) == 'delivered':
            self.state[(msg_id, role)] = 'read'
            self.unread_ids[role].discard(msg_id)
            self.read_at[(msg_id, role)] = None if day is None else int(day)

    def read(self, msg_id, role, day=None):
        """read_message: the Message (marked read for a recipient), or None if `role` may not read it."""
        if not self.can_read(msg_id, role):
            return None
        self.mark_read(msg_id, role, day)
        return self.messages[msg_id]

    def history(self, role):
        """every message `role` sent or received (delivered), neutral order (memory_search scope 'messages')."""
        msgs = [m for m in self.messages.values()
                if m.msg_id in self.delivered_at and (m.sender == role or role in m.to)]
        return sorted(msgs, key=order_key)

    def unread_count(self):
        """(msg_id, role) pairs still unread (unread_at_end)."""
        return sum(len(v) for v in self.unread_ids.values())

    def message_doc(self, m):
        """JSON-ready state of one message: its fields, delivery (day, pass) and every recipient's status."""
        return dict(msg_id=m.msg_id, day_sent=m.day_sent, pass_no=m.pass_no, sender=m.sender, to=list(m.to),
                    text=m.text, refs=list(m.refs), wake=m.wake,
                    delivered=list(self.delivered_at[m.msg_id]) if m.msg_id in self.delivered_at else None,
                    status={r: self.state.get((m.msg_id, r)) for r in m.to})

    def status_sig(self, m):
        """what message_doc(m) can change by: (delivery, recipient statuses)."""
        d = self.delivered_at.get(m.msg_id)
        return None if d is None else tuple(d), tuple(self.state.get((m.msg_id, r)) for r in m.to)

    def state_doc(self):
        """JSON-ready state with every per-recipient status, for the messages sha256 of ch07 7.8."""
        return dict(messages=[self.message_doc(m) for m in sorted(self.messages.values(), key=order_key)])

    # ------------------------------------------------------------------------------------------- counts
    def stats(self):
        """ch07 7.7 / ch11 counts of the episode so far: messages_sent (one per message, however many recipients),
        messages_by_pair [sender slot][recipient slot] (per recipient), at_wake_sent and at_wake_by_pair (wake=True),
        thread_len_hist {messages in a thread: threads} (threads = messages linked by 'msg:<msg_id>' refs),
        read_latency {days from delivery to read: (message, recipient) pairs}, unread_at_end."""
        by_pair = [[0] * N_ROLES for _ in range(N_ROLES)]
        at_pair = [[0] * N_ROLES for _ in range(N_ROLES)]
        sent = at = 0
        parent = {mid: mid for mid in self.messages}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for m in sorted(self.messages.values(), key=order_key):
            sent += 1
            at += bool(m.wake)
            s = SLOT[m.sender]
            for r in m.to:
                by_pair[s][SLOT[r]] += 1
                if m.wake:
                    at_pair[s][SLOT[r]] += 1
            for ref in m.refs:
                if ref.startswith('msg:') and ref[4:] in parent:
                    a, b = find(m.msg_id), find(ref[4:])
                    if a != b:
                        parent[max(a, b)] = min(a, b)
        sizes = {}
        for mid in parent:
            root = find(mid)
            sizes[root] = sizes.get(root, 0) + 1
        threads = {}
        for n in sizes.values():
            threads[str(n)] = threads.get(str(n), 0) + 1
        latency = {}
        for (mid, role), day in sorted(self.read_at.items()):
            if day is None or mid not in self.delivered_at:
                continue
            k = str(int(day) - int(self.delivered_at[mid][0]))
            latency[k] = latency.get(k, 0) + 1
        return dict(messages_sent=sent, messages_by_pair=by_pair, at_wake_sent=at, at_wake_by_pair=at_pair,
                    thread_len_hist={k: threads[k] for k in sorted(threads, key=int)},
                    read_latency={k: latency[k] for k in sorted(latency, key=int)},
                    unread_at_end=self.unread_count())
