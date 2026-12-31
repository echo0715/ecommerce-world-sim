"""Minute books (ch03): RoleDay, DayClock and the agent-side refusal Refused.

RoleDay is one role's day_minutes book (agent05solo: 3,360 = 7 x 480) for one wake day, shared by every session of
that role that day (ch03 3.7).
Each session pays session_overhead = day_open 20 (charged at open) + end_shift 15 (reserved at open, booked at
close).  The disposable minutes of the open session are left() = budget - spent - reserved.  A charge that does not
fit is refused (nothing changes); the books never go negative.  No carry-over across days, no session cap: a role can
open a session while budget - spent >= session_overhead.  DayClock holds the day's RoleDay table (ch10.2).

The research clock of the one role is the world's pool (agent05solo): RESEARCH_POOL_MIN = 7 x 240 = 1,680 a day,
the world's seven research slots together.  research_by_slot keeps the minutes booked on each world slot (the slot
the world charged, tooling.py) so the day-end check against clock.used is exact per slot.

Refused lives here (layer 1) so that actions.py (layer 2) and tooling.py (layer 3) share one class (ch03 3.4).
Layer 1: imports roles only; no sim05.
"""
from dataclasses import dataclass, field

from .roles import N_ROLES, P, RESEARCH_POOL_MIN, ROLE_SLOTS, WORLD_RESEARCH_SLOTS, HarnessError

EPS = 1e-9
REFUSE_KINDS = ('research', 'free', 'action', 'message')     # refused_minutes{...} categories (ch03 3.7, X8')


class Refused:
    """agent-side refusal: the world was not called (ch03 3.4).

    reason: 'bad_args' (value-level format error, 2 minutes, counted as local_reject) or 'day_exhausted' (the price
    does not fit; 0 minutes, counted in refused_minutes).  minutes: minutes charged by this refusal.  text: the one
    neutral line shown to the model."""
    __slots__ = ('reason', 'minutes', 'text')
    REASONS = ('bad_args', 'day_exhausted')

    def __init__(self, reason, minutes=0.0, text=''):
        if reason not in self.REASONS:
            raise ValueError('Refused reason must be one of %s, not %r' % (self.REASONS, reason))
        self.reason, self.minutes, self.text = reason, float(minutes), str(text)

    def __repr__(self):
        return 'Refused(%r, minutes=%r, text=%r)' % (self.reason, self.minutes, self.text)

    def __eq__(self, other):
        return isinstance(other, Refused) and (self.reason, self.minutes, self.text) == \
            (other.reason, other.minutes, other.text)


def fmt_min(x):
    """minutes for model-facing text: whole numbers without decimals, else one decimal."""
    x = float(x)
    if abs(x - round(x)) < 1e-6:
        return '%d' % int(round(x))
    return '%.1f' % x


def _blank_session(no, rd):
    return dict(session_no=no, open_day_left=rd.budget - rd.spent, open_research_used=rd.research_used,
                minutes={}, calls={}, refused=dict.fromkeys(REFUSE_KINDS, 0), local_reject=0, research_calls=0)


@dataclass
class RoleDay:
    """day_minutes book of one role on one wake day (ch03 3.7).  Counters updated by the charge helpers:
    spent, reserved, research_used, research_by_slot, research_calls, sessions, local_reject, minutes_by_key,
    calls_by_key, refused, and the same per open session in `session` (closed sessions go to session_log)."""
    role: str
    slot: int
    day: int
    budget: float = None                 # None -> params['day_minutes'] (3360)
    spent: float = 0.0                   # booked today, incl. every session's day_open 20 and end_shift 15
    reserved: float = 0.0                # end_shift 15 of the open session
    research_used: float = 0.0           # must equal the world's clock.used.sum() at the end of the day
    research_by_slot: list = field(default_factory=lambda: [0.0] * WORLD_RESEARCH_SLOTS)   # == clock.used[r]
    sessions: int = 0
    is_open: bool = False
    local_reject: int = 0
    research_calls: int = 0
    minutes_by_key: dict = field(default_factory=dict)
    calls_by_key: dict = field(default_factory=dict)
    refused: dict = field(default_factory=lambda: dict.fromkeys(REFUSE_KINDS, 0))
    session: dict = None                 # ledger of the open session
    session_log: list = field(default_factory=list)
    params: dict = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.params is None:
            self.params = P
        if not (isinstance(self.slot, int) and 0 <= self.slot < N_ROLES):
            raise HarnessError('RoleDay slot must be an int 0..%d, got %r' % (N_ROLES - 1, self.slot))
        if self.role != ROLE_SLOTS[self.slot]:
            raise HarnessError('RoleDay role %r does not match slot %d' % (self.role, self.slot))
        if self.budget is None:
            self.budget = float(self.params['day_minutes'])

    # ------------------------------------------------------------------------------------------- balances
    @property
    def cost(self):
        return self.params['cost']

    def left(self):
        """disposable minutes of the open session: budget - spent - reserved."""
        return self.budget - self.spent - self.reserved

    def day_left(self):
        """minutes left today, the reserved end_shift included: budget - spent."""
        return self.budget - self.spent

    def fits(self, c):
        return c <= self.left() + EPS

    def can_open(self):
        """a new session needs session_overhead (35) left today; no other limit."""
        return (not self.is_open) and self.day_left() >= self.params['session_overhead'] - EPS

    def research_left(self):
        """minutes left on the role's research clock, the world's pool (1680 - research_used)."""
        return RESEARCH_POOL_MIN - self.research_used

    # ------------------------------------------------------------------------------------------- sessions
    def open_session(self):
        """charge day_open (20) and reserve end_shift (15).  Returns the session number of the day (1, 2, ...)."""
        if self.is_open:
            raise HarnessError('%s: a session is already open on day %d' % (self.role, self.day))
        if not self.can_open():
            raise HarnessError('%s: %.6g minutes left on day %d, a session needs %s'
                               % (self.role, self.day_left(), self.day, self.params['session_overhead']))
        self.sessions += 1
        self.session = _blank_session(self.sessions, self)
        self._book('day_open', float(self.cost['day_open']))
        self.reserved = float(self.cost['end_shift'])
        self.is_open = True
        return self.sessions

    def close_session(self):
        """book the reserved end_shift minutes, however the session ended (ch04).  Returns the session ledger:
        minutes and calls by price key, refused counts, local_reject, research minutes, balances at open and close."""
        if not self.is_open:
            raise HarnessError('%s: no open session on day %d' % (self.role, self.day))
        res, self.reserved = self.reserved, 0.0
        self._book('end_shift', res)
        self.is_open = False
        led = self.session
        led.update(close_day_left=self.day_left(), close_research_used=self.research_used,
                   research_minutes=self.research_used - led['open_research_used'])
        self.session_log.append(led)
        self.session = None
        return dict(led)

    # ------------------------------------------------------------------------------------------- prices and charges
    def price(self, key, n=1):
        """minutes of a priced call: cost[key] x n; wholesale_order is base + per line x n (lines), capped.
        send_message n = recipients; read_detail n = pages; set_price / set_bid n = fields written."""
        c = self.cost
        if key == 'tool_call':
            raise ValueError('tool_call minutes are drawn by the world (clock.minutes_for)')
        if key == 'wholesale_order':
            return float(min(c['wholesale_order'] + c['wholesale_order_line'] * n, c['wholesale_order_max']))
        return float(c[key]) * n

    def _book(self, key, m):
        self.spent += m
        self.minutes_by_key[key] = self.minutes_by_key.get(key, 0.0) + m
        self.calls_by_key[key] = self.calls_by_key.get(key, 0) + 1
        if self.session is not None:
            s = self.session
            s['minutes'][key] = s['minutes'].get(key, 0.0) + m
            s['calls'][key] = s['calls'].get(key, 0) + 1

    def _need_open(self, what):
        if not self.is_open:
            raise HarnessError('%s: %s outside a session on day %d' % (self.role, what, self.day))

    def charge(self, key, n=1, minutes=None):
        """charge a priced call (price(key, n), or `minutes` when given) against the disposable minutes.
        Returns the minutes charged, or None when they do not fit (nothing changes; the caller returns
        Refused('day_exhausted') and calls refuse(kind))."""
        self._need_open('charge %r' % key)
        c = self.price(key, n) if minutes is None else float(minutes)
        if not self.fits(c):
            return None
        self._book(key, c)
        return c

    def charge_raw(self, key, m):
        """book minutes the world already charged (research: the before/after difference of remaining_minutes).
        Always books them, so both clocks agree; going below 0 is a harness bug (the exact check of ch03 3.4 runs
        before the world call) and raises HarnessError after booking."""
        self._need_open('charge_raw %r' % key)
        m = float(m)
        self._book(key, m)
        if self.left() < -EPS:
            raise HarnessError('%s: %r of %.6g minutes overran the disposable minutes' % (self.role, key, m))
        return m

    def charge_research(self, m, world_slot):
        """book one research call that reached the world: charge_raw('tool_call', m), research_used += m,
        research_by_slot[world_slot] += m (the world slot the call was charged on), research_calls += 1.
        m may be 0 (keyword_planner without a payment method)."""
        if not (isinstance(world_slot, int) and 0 <= world_slot < WORLD_RESEARCH_SLOTS):
            raise HarnessError('%s: research world slot must be an int 0..%d, got %r'
                               % (self.role, WORLD_RESEARCH_SLOTS - 1, world_slot))
        m = self.charge_raw('tool_call', m)
        self.research_used += m
        self.research_by_slot[world_slot] += m
        self.research_calls += 1
        if self.session is not None:
            self.session['research_calls'] += 1
        return m

    def charge_bad_args(self):
        """a value-level format error: local_reject (2) minutes, at most the disposable minutes (never the reserved
        end_shift); local_reject += 1.  Returns the minutes charged (may be 0)."""
        self._need_open('charge_bad_args')
        m = min(float(self.cost['local_reject']), max(self.left(), 0.0))
        self._book('local_reject', m)
        self.local_reject += 1
        if self.session is not None:
            self.session['local_reject'] += 1
        return m

    def refuse(self, kind):
        """count one refusal for want of minutes: refused[kind] += 1, kind in REFUSE_KINDS."""
        if kind not in REFUSE_KINDS:
            raise ValueError('refuse kind must be one of %s, not %r' % (REFUSE_KINDS, kind))
        self.refused[kind] += 1
        if self.session is not None:
            self.session['refused'][kind] += 1

    # ------------------------------------------------------------------------------------------- text and summary
    def minutes_line(self, this_call=0.0):
        """first line of every tool return (ch05 5.10): this call, research clock left, disposable minutes left."""
        this = fmt_min(this_call)
        if float(this_call) > 0:
            this = '−' + this
        return '[分钟] 本次 %s ｜ 调研钟剩 %s / %s ｜ 工作钟可支配剩 %s' % (
            this, fmt_min(self.research_left()), fmt_min(RESEARCH_POOL_MIN), fmt_min(max(self.left(), 0.0)))

    def summary(self):
        """the role's day in one dict (DayRec.ledger entry, ch09)."""
        return dict(role=self.role, slot=self.slot, day=self.day, budget=self.budget, spent=self.spent,
                    left=self.day_left(), research_used=self.research_used,
                    research_by_slot=list(self.research_by_slot), research_calls=self.research_calls,
                    sessions=self.sessions, local_reject=self.local_reject,
                    minutes_by_key={k: self.minutes_by_key[k] for k in sorted(self.minutes_by_key)},
                    calls_by_key={k: self.calls_by_key[k] for k in sorted(self.calls_by_key)},
                    refused=dict(self.refused))


class DayClock:
    """the day's RoleDay table (ch10.2): new_day(t) drops yesterday's books (no carry-over); role_day(slot) makes a
    role's book on its first session of the day; summary() is the end-of-day minute summary of all roles."""

    def __init__(self, params=None):
        self.params = P if params is None else params
        self.t = None
        self.days = {}

    def new_day(self, t):
        self.t = int(t)
        self.days = {}

    def role_day(self, slot):
        """the RoleDay of `slot` today, made (budget day_minutes) on first use."""
        if self.t is None:
            raise HarnessError('DayClock.new_day was not called')
        rd = self.days.get(slot)
        if rd is None:
            rd = RoleDay(ROLE_SLOTS[slot], slot, self.t, params=self.params)
            self.days[slot] = rd
        return rd

    def get(self, slot):
        """the RoleDay of `slot` today, or None if the role has not opened a session today."""
        return self.days.get(slot)

    def slots(self):
        return sorted(self.days)

    def day_left(self, slot):
        """minutes left today for `slot` (day_minutes for a role that has not worked yet)."""
        rd = self.days.get(slot)
        return float(self.params['day_minutes']) if rd is None else rd.day_left()

    def can_open(self, slot):
        rd = self.days.get(slot)
        if rd is None:
            return float(self.params['day_minutes']) >= self.params['session_overhead'] - EPS
        return rd.can_open()

    def research_used(self, slot):
        rd = self.days.get(slot)
        return 0.0 if rd is None else rd.research_used

    def research_used_vector(self):
        return [self.research_used(s) for s in range(N_ROLES)]

    def research_by_world_slot(self):
        """minutes booked on each of the world's research slots today, summed over the roles (one role here)."""
        out = [0.0] * WORLD_RESEARCH_SLOTS
        for rd in self.days.values():
            for r, m in enumerate(rd.research_by_slot):
                out[r] += m
        return out

    def summary(self):
        """{role: RoleDay.summary()} for all N_ROLES roles in slot order; sleeping roles show an untouched book."""
        out = {}
        for s in range(N_ROLES):
            rd = self.days.get(s)
            if rd is None:
                rd = RoleDay(ROLE_SLOTS[s], s, -1 if self.t is None else self.t, params=self.params)
            out[ROLE_SLOTS[s]] = rd.summary()
        return out
