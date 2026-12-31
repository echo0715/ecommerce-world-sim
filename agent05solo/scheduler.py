"""Who wakes, in which pass, and why (ch04).

WakeQueue keeps per role (slot-indexed lists): plan_day (None = no planned day), the day and kind of the end_shift
that set it, last_wake_day (starts at -FLOOR_DAYS = -7), the role's alarms {id: alarm}, the @ wakes carried over to
the next day, and yesterday's flags.  Nothing here costs minutes or calls a model.

- next_wake kinds (end_shift): tomorrow, in_days(n >= 1), next_weekday, month_end, date(day > t), keep, none; only
  "after t" is required, no upper bound.  Month end = month_start(t) + days_in_month(t) - 1, the next month's end when
  t is a month end (C.weekday for weekdays, ch04 4.2).
- check_end_shift(slot, t, next_wake, alarm_ops, base) is pure: every value error (next_wake and each alarm entry)
  listed at once, an `invalid` record per bad alarm, or the technical cap (tech_cap, one `invalid` record); the caller
  returns the whole end_shift (nothing takes effect, the session goes on).  resolve(next_wake, t, slot) raises
  ValueError(reason); set_plan / no_end_shift apply a session's outcome at commit(): the last end_shift of the day
  wins; without end_shift the latest plan day is kept while it is after t, else there is no plan day.
- roster(t, ...): first pass of the day.  Order of the checks: routed waking events -> flag flips -> alarms (slot 0..6,
  ids sorted, alarms.evaluate on the whole observation) -> plan_day == t -> @ carried from yesterday -> floor / day0.
  Reasons: event (waking events, flag flips), at (carried), alarm, planned, floor (t - last_wake_day >= FLOOR_DAYS),
  day0 (t == 0, every role; replaces floor); wake_reason by priority day0 > event > at > alarm > planned > floor;
  forced = only floor.  After roster: flips {role: [flip events]}, alarm_hits {slot: [fired ids]}, alarm_events
  {role: [events matched by the role's event alarms]} (for its event block), alarm_records [today's fire / expire
  rows], alarm_view (live mapping {role or slot: {id: entry}}, removed alarms included until the role worked).
- next_pass(t, ran, wake_msgs, clock): recipients of this pass's wake=True messages who ran before the sender in this
  pass or did not run in it join the next pass if they still have >= session_overhead minutes today (reason at);
  the others carry to tomorrow's first pass (reason at).  Recipients that run after the sender in the same pass see
  the message then (no extra session).  One session per role per pass.  passes <= max_passes() is an invariant.
  agent05solo: one role and no messages, so there is never a wake message and every wake day has one pass.
- end_day(t, worked, flags): last_wake_day = t for every role that opened a session today; store today's flags; the
  removed-alarm lines of roles that worked have been shown.
Flags (ch04 4.4) are compared day over day; a flip wakes its roles once (day 0 has no previous day).
Layer 3: imports roles, clock, alarms; sim05 names allowed: common.weekday, common.month_start, common.days_in_month.
"""
from sim05.common import days_in_month, month_start, weekday

from . import alarms
from .clock import EPS
from .roles import N_ROLES, P, ROLE_SLOTS, RUN_ORDER, SLOT, HarnessError, max_passes

NEXT_WAKE_KINDS = ('tomorrow', 'in_days', 'next_weekday', 'month_end', 'date', 'keep', 'none')
WAKE_PRIORITY = ('day0', 'event', 'at', 'alarm', 'planned', 'floor')
WEEKDAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')      # 0 = Monday, as C.weekday

# flag (ch04 4.4) -> roles it wakes; 'all' = every role
# agent05solo: every flag flip wakes the one role (agent05: controller / all / growth / merch, in the comments)
FLAG_ROUTE = {
    'books.overdue': ROLE_SLOTS,                     # a new creditor key (agent05: controller)
    'shop.suspended': ROLE_SLOTS,                    # some creditor other than 'ads' false -> true (controller)
    'shop.account_closed': ROLE_SLOTS,               # false -> true (all roles)
    'shop.store_open': ROLE_SLOTS,                   # true -> false (all roles)
    'ads.account.suspended': ROLE_SLOTS,             # false -> true (growth)
    'finance.mca_offer': ROLE_SLOTS,                 # None -> value (controller)
    'shop.listed.hidden': ROLE_SLOTS,                # listed both days, hidden false -> true (merch)
}


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def month_end_after(t):
    """month_end of ch04 4.2: the last day of t's month, or of the next month when t is a month end."""
    e = month_start(t) + days_in_month(t) - 1
    if e <= t:
        e = e + days_in_month(e + 1)
    return e


def next_weekday_after(t, w):
    """first day > t whose weekday is w (0 = Monday)."""
    return t + ((w - weekday(t) - 1) % 7) + 1


def flag_flips(prev, cur, t):
    """{role: [flip events]} between yesterday's flags `prev` and today's `cur` (observe.flag_state dicts).
    A flip event is dict(kind=<path>, day=t, old=..., new=...); no previous day -> no flips."""
    out = {}
    if not prev or not cur:
        return out

    def add(path, roles, old, new):
        for r in roles:
            out.setdefault(r, []).append(dict(kind=path, day=int(t), old=old, new=new))

    old_o, new_o = sorted(prev.get('overdue', ())), sorted(cur.get('overdue', ()))
    if set(new_o) - set(old_o):
        add('books.overdue', FLAG_ROUTE['books.overdue'], old_o, new_o)
    old_s, new_s = sorted(prev.get('suspended', ())), sorted(cur.get('suspended', ()))
    if set(new_s) - set(old_s):
        add('shop.suspended', FLAG_ROUTE['shop.suspended'], old_s, new_s)
    if not prev.get('account_closed') and cur.get('account_closed'):
        add('shop.account_closed', FLAG_ROUTE['shop.account_closed'], False, True)
    if prev.get('store_open') and not cur.get('store_open'):
        add('shop.store_open', FLAG_ROUTE['shop.store_open'], True, False)
    if not prev.get('ads_suspended') and cur.get('ads_suspended'):
        add('ads.account.suspended', FLAG_ROUTE['ads.account.suspended'], False, True)
    if not prev.get('mca_offer') and cur.get('mca_offer'):
        add('finance.mca_offer', FLAG_ROUTE['finance.mca_offer'], None, cur.get('mca_offer_value'))
    both = set(prev.get('listed', ())) & set(cur.get('listed', ()))
    for tid in sorted((set(cur.get('hidden', ())) - set(prev.get('hidden', ()))) & both):
        add('shop.listed[%s].hidden' % tid, FLAG_ROUTE['shop.listed.hidden'], False, True)
    return out


def _slot_of(x):
    if _is_int(x):
        return x
    return SLOT[x]


def _msg_parts(m):
    """(sender slot, [recipient slots]) of a Message-like object or a (sender, recipients) pair."""
    if isinstance(m, (tuple, list)):
        sender, to = m[0], m[1]
    else:
        sender, to = m.sender, m.to
    if isinstance(to, (str, int)):
        to = (to,)
    return _slot_of(sender), [_slot_of(r) for r in to]


def _left(clock, slot, params):
    """minutes left today for `slot`: DayClock / object with day_left(slot), a mapping, or a callable."""
    if clock is None:
        return float(params['day_minutes'])
    if hasattr(clock, 'day_left'):
        return float(clock.day_left(slot))
    if callable(clock):
        return float(clock(slot))
    v = clock.get(slot) if hasattr(clock, 'get') else clock[slot]
    if v is None:
        v = clock.get(ROLE_SLOTS[slot], params['day_minutes'])
    return float(v.day_left()) if hasattr(v, 'day_left') else float(v)


def _merge_docs(docs):
    """one JSON doc holding the union of the role docs (fallback root for alarms when the observation is not given)."""
    out = {}

    def merge(dst, src):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                merge(dst[k], v)
            elif isinstance(v, dict):
                dst[k] = {}
                merge(dst[k], v)
            else:
                dst[k] = v
    for r in ROLE_SLOTS:
        d = docs.get(r) if hasattr(docs, 'get') else None
        if d is None and hasattr(docs, 'get'):
            d = docs.get(SLOT[r])
        if isinstance(d, dict):
            merge(out, {k: v for k, v in d.items() if k != 'events'})
    return out


class AlarmView:
    """live mapping {role or slot: {alarm id: entry}} for the briefing's alarm block (observe reads ctx.alarm_view;
    entries are observe.alarm_today dicts: text, holds, keys, events, expired, alarm): today's evaluation of every
    alarm in force, a line for alarms set today, and the alarms removed since the role last worked (expired, fired
    with once) with their definition."""

    def __init__(self, queue):
        self.queue = queue

    def get(self, key, default=None):
        if key in SLOT:
            slot = SLOT[key]
        elif isinstance(key, int) and not isinstance(key, bool) and 0 <= key < N_ROLES:
            slot = key
        else:
            return default
        q = self.queue
        out = {aid: v for aid, v in q.alarm_gone.get(slot, {}).items() if aid not in q.alarms.get(slot, {})}
        for aid, al in q.alarms.get(slot, {}).items():
            v = alarms.view_text(al, q.t)
            if v is not None:
                out[aid] = v
        return out

    def __getitem__(self, key):
        v = self.get(key)
        if v is None:
            raise KeyError(key)
        return v


class WakeQueue:
    def __init__(self, params=None):
        self.params = P if params is None else params
        self.floor_days = int(self.params['FLOOR_DAYS'])
        self.plan_day = [None] * N_ROLES          # the plan day in force (None = no plan day)
        self.plan_set_day = [None] * N_ROLES      # day of the end_shift that set it
        self.plan_kind = [None] * N_ROLES         # its next_wake kind
        self.last_wake_day = [-self.floor_days] * N_ROLES
        self.carried_at = {}                      # slot -> [msg ids] carried to the next day's first pass
        self.prev_flags = None                    # flags of the last day stored by end_day
        self.alarms = {s: {} for s in range(N_ROLES)}     # slot -> {alarm id: alarm} (never rebound: ctx shares it)
        self.alarm_gone = {}                      # slot -> {alarm id: view entry} removed since the role worked
        self.alarms_fired = 0                     # alarm firings of the episode
        # the current day
        self.t = None
        self.pass_no = 0
        self.passes = []                          # [[slots of pass 1], [slots of pass 2], ...]
        self.reasons = {}                         # slot -> wake_reasons of its latest session today
        self.flips = {}                           # role -> [flip events] found by today's roster
        self.alarm_hits = {}                      # slot -> [alarm ids fired today]
        self.alarm_events = {}                    # role -> [events matched by its event alarms today]
        self.alarm_records = []                   # today's roster records: dict(t, role, alarm_id, event, detail)
        self.deferred = {}                        # slot -> [msg ids] deferred to tomorrow today

    @property
    def alarm_view(self):
        """live {role or slot: {id: text}} mapping for the briefing (observe's ctx.alarm_view)."""
        return AlarmView(self)

    # ------------------------------------------------------------------------------------------- end_shift
    def resolve(self, next_wake, t, slot):
        """day number of a next_wake dict (None for 'none'); raises ValueError(reason) on an invalid value
        (Refused('bad_args') at the caller).  Pure: nothing changes.  Keys a kind does not use are ignored."""
        t = int(t)
        if not isinstance(next_wake, dict):
            raise ValueError('next_wake 不是对象')
        kind = next_wake.get('kind')
        if kind not in NEXT_WAKE_KINDS:
            raise ValueError('next_wake.kind=%r 不在 %s 之中' % (kind, '、'.join(NEXT_WAKE_KINDS)))
        if kind == 'tomorrow':
            return t + 1
        if kind == 'in_days':
            n = next_wake.get('n')
            if not _is_int(n) or n < 1:
                raise ValueError('in_days 的 n=%r 不是 ≥ 1 的整数' % (n,))
            return t + n
        if kind == 'next_weekday':
            w = next_wake.get('weekday')
            if w not in WEEKDAYS:
                raise ValueError('next_weekday 的 weekday=%r 不在 %s 之中' % (w, '、'.join(WEEKDAYS)))
            return next_weekday_after(t, WEEKDAYS.index(w))
        if kind == 'month_end':
            return month_end_after(t)
        if kind == 'date':
            d = next_wake.get('day')
            if not _is_int(d) or d <= t:
                raise ValueError('date 的 day=%r 不是大于今天（%d）的整数' % (d, t))
            return d
        if kind == 'keep':
            d = self.plan_day[slot]
            if d is None or d <= t:
                raise ValueError('keep：当前没有在今天（%d）之后的计划日' % t)
            return d
        return None                                                    # 'none'

    def check_end_shift(self, slot, t, next_wake, alarm_ops=(), base=None, root=None):
        """the whole end_shift checked without changing anything.  base: the role's alarms the list applies to
        (default the alarms in force; a second end_shift of the same session passes the first one's result).
        root: today's observation (alarms.check_types reads each reference's leaf on it; None = not checked).
        Returns dict(ok, errors [reason texts: next_wake first, then every bad alarm entry], invalid [dict(alarm_id,
        event='invalid', detail)] (one per bad alarm; one for the technical cap), tech_cap (None or reason; only
        when there is no value error), requested_day, alarms (new {id: alarm}), recs [(event, id)], missing [drop
        ids with no such alarm: nothing deleted]).
        ok False with errors -> Refused('bad_args'); ok False with tech_cap -> returned whole, no minutes,
        alarm_tech_cap_hit (ch04 4.2)."""
        errors = []
        requested = None
        try:
            requested = self.resolve(next_wake, t, slot)
        except ValueError as e:
            errors.append(str(e))
        cur = self.alarms[slot] if base is None else base
        r = alarms.check_ops(cur, alarm_ops, slot, t, self.params, root)
        if r['errors']:
            errors.append(alarms.error_text(r['errors']))
        tech = r['tech_cap'] if not errors else None
        invalid = [x for x in r['invalid'] if tech is not None or not x['detail'].startswith('tech_cap')]
        return dict(ok=not errors and tech is None, errors=errors, invalid=invalid, tech_cap=tech,
                    requested_day=requested, alarms=r['alarms'], recs=r['recs'], missing=r['missing'])

    def set_plan(self, slot, t, next_wake):
        """apply a successful end_shift at commit(): the plan day becomes resolve(...).  Returns
        dict(requested_day, resolved_day, kept, plan_none) for the WakeRec.  A later end_shift the same day wins."""
        d = self.resolve(next_wake, t, slot)
        kind = next_wake['kind']
        if kind == 'keep':
            return dict(requested_day=d, resolved_day=d, kept=True, plan_none=False)
        self.plan_day[slot] = d
        self.plan_set_day[slot] = None if d is None else int(t)
        self.plan_kind[slot] = None if d is None else kind
        return dict(requested_day=d, resolved_day=d, kept=False, plan_none=d is None)

    def no_end_shift(self, slot, t):
        """a session ended without end_shift: keep the latest plan day while it is after t, else no plan day.
        Returns the plan day in force (resolved_day of the WakeRec)."""
        d = self.plan_day[slot]
        if d is None or d <= int(t):
            self.plan_day[slot] = self.plan_set_day[slot] = self.plan_kind[slot] = None
        return self.plan_day[slot]

    def apply_alarms(self, slot, ops, t, base=None):
        """(new {id: alarm}, records) after the alarm list of one end_shift (alarms.apply_ops on `base`, default the
        role's alarms in force); nothing is stored here (commit() assigns self.alarms[slot]).  Raises
        alarms.AlarmError (a ValueError: bad_args; .records() are its `invalid` rows) or OverflowError
        (alarm_tech_cap)."""
        cur = self.alarms[slot] if base is None else base
        return alarms.apply_ops(cur, ops, slot, t, self.params)

    # ------------------------------------------------------------------------------------------- first pass
    def roster(self, t, routed_events=None, flags=None, clock=None, obs_docs=None, events=None, obs=None,
               routed=None):
        """[(slot, wake_reason, wake_reasons, forced)] of the first pass of day t, in RUN_ORDER.

        routed_events: {role or slot: [waking events]} (inbox.ingest second value).  flags: observe.flag_state(obs)
        of today (None = no flag check); flips against the flags stored by end_day are kept in self.flips
        {role: [flip events]} for the event tape.  clock is not needed (every role has the full day).  Alarms are
        evaluated on `obs` (the whole observation; without it on the union of `obs_docs`) and `events` (obs.events);
        routed: {role: [events]} (inbox.ingest first value) keeps events already routed to a role out of its matched
        events.  Results in alarm_hits, alarm_events, alarm_records.  Consumes yesterday's carried @ wakes."""
        t = int(t)
        self.t, self.pass_no, self.passes, self.reasons, self.deferred = t, 0, [], {}, {}
        self.flips = flag_flips(self.prev_flags, flags, t) if flags is not None else {}
        self.alarm_hits, self.alarm_events, self.alarm_records = {}, {}, []
        if any(self.alarms.values()):
            root = obs if obs is not None else (_merge_docs(obs_docs) if obs_docs is not None else None)
            exclude = {}
            for k, evs in (routed or {}).items():
                exclude[_slot_of(k)] = {id(e) for e in evs or ()}
            res = alarms.evaluate(t, root, events, self.alarms, exclude)
            self.alarm_hits = {s: ids for s, ids in res['fired'].items() if ids}
            self.alarm_events = {ROLE_SLOTS[s]: evs for s, evs in res['events'].items() if evs}
            self.alarm_records = [dict(t=t, role=ROLE_SLOTS[r['slot']], alarm_id=r['alarm_id'], event=r['event'],
                                       detail=r['detail']) for r in res['records']]
            self.alarms_fired += sum(1 for r in res['records'] if r['event'] == 'fire')
            for s, gone in res['gone'].items():
                self.alarm_gone.setdefault(s, {}).update(gone)
        waking = {}
        for k, v in (routed_events or {}).items():
            if v:
                waking[_slot_of(k)] = True
        for role, v in self.flips.items():
            if v:
                waking[SLOT[role]] = True
        out = []
        for s in RUN_ORDER:
            rs = []
            if t == 0:
                rs.append('day0')
            if waking.get(s):
                rs.append('event')
            if self.carried_at.get(s):
                rs.append('at')
            if self.alarm_hits.get(s):
                rs.append('alarm')
            if self.plan_day[s] is not None and self.plan_day[s] == t:
                rs.append('planned')
            if t != 0 and t - self.last_wake_day[s] >= self.floor_days:
                rs.append('floor')
            if rs:
                rs.sort(key=WAKE_PRIORITY.index)
                self.reasons[s] = list(rs)
                out.append((s, rs[0], list(rs), rs == ['floor']))
        self.carried_at = {}
        if out:
            self.pass_no = 1
            self.passes.append([s for s, _, _, _ in out])
        return out

    # ------------------------------------------------------------------------------------------- next pass
    def next_pass(self, t, ran, wake_msgs, clock):
        """slots (RUN_ORDER) of the next pass, all with reason 'at'.

        ran: slots that ran a session in this pass, in run order.  wake_msgs: this pass's delivered wake=True
        messages (Message-like with .sender / .to role names, or (sender, recipients) pairs).  clock: minutes left
        today per slot (DayClock, mapping, or callable).  Recipients short of session_overhead are carried to
        tomorrow's first pass (self.carried_at, reason at).  Raises HarnessError above max_passes() passes."""
        t = int(t)
        pos = {s: i for i, s in enumerate(ran)}
        need, ids = set(), {}
        for m in wake_msgs or ():
            if not isinstance(m, (tuple, list)) and not getattr(m, 'wake', True):
                continue
            snd, rcpts = _msg_parts(m)
            for r in rcpts:
                if r in pos and snd in pos and pos[r] > pos[snd]:
                    continue                                   # runs after the sender in this pass: sees it then
                need.add(r)
                ids.setdefault(r, []).append(getattr(m, 'msg_id', None))
        nxt = []
        overhead = float(self.params['session_overhead'])
        for s in RUN_ORDER:
            if s not in need:
                continue
            if _left(clock, s, self.params) >= overhead - EPS:
                nxt.append(s)
                self.reasons[s] = ['at']
            else:
                got = [i for i in ids[s] if i is not None]
                self.carried_at.setdefault(s, []).extend(got or [None])
                self.deferred.setdefault(s, []).extend(got or [None])
        if nxt:
            self.pass_no += 1
            if self.pass_no > max_passes(self.params):
                raise HarnessError('day %d: pass %d exceeds %d' % (t, self.pass_no, max_passes(self.params)))
            self.passes.append(list(nxt))
        return nxt

    # ------------------------------------------------------------------------------------------- end of day
    def end_day(self, t, worked, flags=None):
        """step 11: last_wake_day = t for every slot that opened a session today (any pass, any ending); store
        today's flags (also on days nobody worked); removed-alarm lines of the slots that worked are dropped (shown
        in their briefings today); today's alarm_events / alarm_records are cleared.  `worked`: iterable of slots or
        role names."""
        for s in worked or ():
            s = _slot_of(s)
            self.last_wake_day[s] = int(t)
            self.alarm_gone.pop(s, None)
        if flags is not None:
            self.prev_flags = flags
        self.alarm_events, self.alarm_records = {}, []         # read by the caller after roster(); no world data kept

    def info(self, slot):
        """facts for the briefing header of `slot`."""
        return dict(plan_day=self.plan_day[slot], plan_set_day=self.plan_set_day[slot],
                    plan_kind=self.plan_kind[slot], last_wake_day=self.last_wake_day[slot],
                    wake_reasons=list(self.reasons.get(slot, ())), pass_no=self.pass_no,
                    alarm_hits=list(self.alarm_hits.get(slot, ())))

    def state(self):
        """JSON-ready state (trace / replay checks)."""
        return dict(plan_day=list(self.plan_day), plan_set_day=list(self.plan_set_day),
                    plan_kind=list(self.plan_kind), last_wake_day=list(self.last_wake_day),
                    carried_at={str(k): list(v) for k, v in sorted(self.carried_at.items())},
                    prev_flags=self.prev_flags,
                    alarms={str(s): {aid: dict(al) for aid, al in sorted(book.items())}
                            for s, book in sorted(self.alarms.items())},
                    alarm_gone={str(k): dict(v) for k, v in sorted(self.alarm_gone.items())},
                    alarms_fired=self.alarms_fired)
