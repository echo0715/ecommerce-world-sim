"""Tests of the JSON alarms (ch04 4.3, ch10.7 test_alarms bullets).

ch10.7 bullets: research-result paths and latent paths are rejected with an `invalid` record; a non-latent path
outside the role's view is accepted and evaluated against the whole observation; an event subscription of any kind
fires on the arrival day and its matched events reach the subscriber's event block; firing on consecutive days;
cooldown_days; once deletes after firing; the 1,001st alarm returns that end_shift whole (session goes on, minutes and
local_reject unchanged, an `invalid` record, alarm_tech_cap_hit + 1).
Levels: alarms.check_ops / evaluate on plain docs and on hand-made Observations (fake_obs of test_scheduler);
WakeQueue.roster; the agent loop without the world (FakeRun of test_scheduler), through the wiring of agent.py (alarm
evaluation on the whole observation, event-alarm hits into the event block, alarm records, the alarm view) and wake.py
(end_shift checked whole by scheduler.check_end_shift, `invalid` records).

agent05solo: one role 'solo' (slot 0) holds every alarm.  Every world event is routed to it, so an event alarm's
matched events are already in its event block and are never added a second time; the agent05 cases "controller
subscribes to an event routed to sourcing" become the solo role's own subscription.  The ordering test across
slots becomes the id order inside the one book.
"""
import numpy as np
import pytest

from agent05solo import alarms, observe, trace
from agent05solo.roles import LATENT_NAMES, N_ROLES, ROLE_SLOTS, SLOT
from agent05solo.scheduler import WakeQueue
from agent05solo.tests.test_scheduler import FakeRun, end, fake_obs

SOLO = 0


def cmp_alarm(aid, op, left, right, **kw):
    return dict(kw, id=aid, **{'if': {'op': op, 'left': left, 'right': right}})


def ref(path, **kw):
    return dict(kw, ref=path)


def stored(*alarm_list, t=0, slot=SOLO, existing=None):
    cur, _ = alarms.apply_ops(existing or {}, list(alarm_list), slot, t)
    return cur


def run_eval(book, t, root, events=(), slot=SOLO, exclude=None):
    """evaluate one role's alarms {id: alarm} on day t; returns (result, book)."""
    by_slot = {s: {} for s in range(N_ROLES)}
    by_slot[slot] = book
    return alarms.evaluate(t, root, list(events), by_slot, exclude), book


def doc(**blocks):
    """a plain JSON doc of the observation (what observe.full_doc gives)."""
    base = dict(books={'cash': 100.0, 'overdue': {}}, shop={'listed': {}, 'store_open': True},
                sales={'units': {}, 'revenue_total': [], 'open_returns': []}, finance={'mca_offer': None},
                public={'constants': {}}, ads={})
    for k, v in blocks.items():
        base[k] = dict(base.get(k, {}), **v) if isinstance(v, dict) else v
    return base


# ----------------------------------------------------------------------------------------------- whitelist
def test_whitelist_is_the_whole_observation_table_without_latent_names():
    assert alarms.ALLOWED == frozenset('.'.join(b) for b in observe.OBS_BLOCKS)
    assert len(LATENT_NAMES) == 48
    for path in alarms.ALLOWED:
        assert not set(path.split('.')) & LATENT_NAMES
        assert alarms.validate(cmp_alarm('a', 'ge', ref(path), 0), SOLO, {}) is None, path
    views = {r: {'.'.join(a.path[:2]) for a in observe.VIEW_ATOMS[r]} for r in ROLE_SLOTS}
    outside = {r: sorted(alarms.ALLOWED - views[r] - {'.'.join(a.path[:1]) for a in observe.VIEW_ATOMS[r]})
               for r in ROLE_SLOTS}
    assert all(outside[r] for r in ROLE_SLOTS)
    for r in ROLE_SLOTS:                                    # outside the role's view: accepted for that role
        for path in outside[r][:5]:
            assert alarms.validate(cmp_alarm('a', 'ge', ref(path), 0), SLOT[r], {}) is None, (r, path)


@pytest.mark.parametrize('path', ['shop.listed[T1-001].zeta', 'public.constants.lam', 'sales.units[T1-001].quality',
                                  'ads[head:T1].mu_bid', 'books.L_true', 'shop.listed[*].theta_u'])
def test_latent_paths_are_invalid(path):
    r = alarms.check_ops({}, [cmp_alarm('lat', 'gt', ref(path), 0)], SOLO, 3)
    assert [e[2] for e in r['errors']] == ['path'] and r['alarms'] == {}
    assert r['invalid'] == [dict(alarm_id='lat', event='invalid', detail=r['invalid'][0]['detail'])]
    assert r['invalid'][0]['detail'].startswith('path: ') and '不在可引用范围里' in r['invalid'][0]['detail']


@pytest.mark.parametrize('path', ['r-3-1-1', 'r-3-1-1.rows', 'ms-2-0-14.hits', 'tools', 'tools.search_index',
                                  'events', 'events[0].kind', 'calendar2.day', 'books.cash_flow', 'supply'])
def test_research_results_tools_events_and_unknown_paths_are_invalid(path):
    r = alarms.check_ops({}, [cmp_alarm('res', 'gt', ref(path), 0)], SOLO, 3)
    assert [e[2] for e in r['errors']] == ['path'] and r['invalid'][0]['detail'].startswith('path: ')
    if path.startswith(('r-', 'ms-')):
        assert '调研结果' in r['errors'][0][3]


def test_every_error_of_one_end_shift_is_listed_with_its_category():
    good = cmp_alarm('ok', 'lt', ref('books.cash'), 5)
    bad = [good,
           {'id': 'Bad-Id', 'if': good['if']},                                         # schema
           {'id': 'x1', 'if': good['if'], 'color': 'red'},                             # schema: unknown key
           {'id': 'x2'},                                                               # schema: no if
           cmp_alarm('x3', 'between', 1, 2),                                           # op
           cmp_alarm('x4', 'lt', ref('books.cash', fn='sum'), 1),                      # type: sum of a number
           cmp_alarm('x5', 'lt', ref('sales.revenue_total', fn='total'), 1),           # type: total of a series
           cmp_alarm('x6', 'lt', ref('books.cash', days=3), 1),                        # type: days on a number
           {'id': 'x7', 'if': {'op': 'change', 'of': ref('books.cash'), 'pct': 0.1}},  # type: change of a number
           {'id': 'x8', 'if': {'op': 'streak', 'days': 1, 'cond': good['if']}},        # schema: N < 2
           {'id': 'x9', 'if': {'op': 'streak', 'days': 2, 'cond': {
               'op': 'lt', 'left': ref('shop.listed[*].on_hand'), 'right': 1}}},       # path: [*] in streak
           cmp_alarm('y1', 'lt', ref('shop.listed[*].lots[*]'), 1),                    # path: two [*]
           cmp_alarm('y2', 'lt', ref('shop.listed[*].on_hand'), ref('ads[*].spend')),  # path: key sets differ
           dict(good, id='y3', expires_day=3),                                         # schema: not after t
           dict(good, id='y4', once='yes'),                                            # schema
           dict(good, id='y5', cooldown_days=-1),                                      # schema
           {'id': 'nope', 'drop': False}]                                              # schema: drop must be true
    r = alarms.check_ops({}, bad, SOLO, 3)
    got = [(i, aid, cat) for i, aid, cat, _ in r['errors']]
    assert got == [(1, 'Bad-Id', 'schema'), (2, 'x1', 'schema'), (3, 'x2', 'schema'), (4, 'x3', 'op'),
                   (5, 'x4', 'type'), (6, 'x5', 'type'), (7, 'x6', 'type'), (8, 'x7', 'type'), (9, 'x8', 'schema'),
                   (10, 'x9', 'path'), (11, 'y1', 'path'), (12, 'y2', 'path'), (13, 'y3', 'schema'),
                   (14, 'y4', 'schema'), (15, 'y5', 'schema'), (16, 'nope', 'schema')]
    assert len(r['invalid']) == 16 and r['tech_cap'] is None and r['recs'] == [('set', 'ok')] and r['missing'] == []
    with pytest.raises(alarms.AlarmError) as ei:
        alarms.apply_ops({}, bad, SOLO, 3)
    assert len(ei.value.errors) == 16 and ei.value.records() == r['invalid']
    assert all('alarms[%d]' % i in str(ei.value) for i in range(1, 17))
    q = WakeQueue()
    chk = q.check_end_shift(SOLO, 3, {'kind': 'in_days', 'n': 0}, bad)
    assert not chk['ok'] and len(chk['errors']) == 2 and len(chk['invalid']) == 16 and q.alarms[SOLO] == {}


def test_doc_examples_validate():
    """the four ch04 4.3 examples with the placeholders filled, example 1 also with [*] on both sides."""
    ex1 = {'id': 'restock', 'if': {'op': 'lt', 'left': ref('shop.listed[T1-001].on_hand'),
                                   'right': ref('sales.units[T1-001]', fn='mean', days=14, times=10)}, 'note': ''}
    ex1s = {'id': 'restock_all', 'if': {'op': 'lt', 'left': ref('shop.listed[*].on_hand'),
                                        'right': ref('sales.units[*]', fn='mean', days=14, times=10)}, 'note': ''}
    ex1a = {'id': 'restock_pipe', 'if': {'op': 'lt', 'left': {'add': [ref('shop.listed[T1-001].on_hand'),
                                                                       ref('shop.listed[T1-001].in_transit_A'),
                                                                       ref('shop.listed[T1-001].in_transit_B')]},
                                         'right': ref('sales.units[T1-001]', fn='mean', days=14, times=10)}}
    ex2 = {'id': 'cash_low', 'if': {'op': 'streak', 'days': 3,
                                    'cond': {'op': 'lt', 'left': ref('books.cash'), 'right': 20000}}, 'note': ''}
    ex3 = {'id': 'rev_drop', 'if': {'op': 'change', 'of': ref('sales.revenue_total', fn='sum', days=7),
                                    'pct': 0.2, 'dir': 'down'}, 'cooldown_days': 7, 'note': ''}
    ex4 = {'id': 'po7', 'if': {'op': 'event', 'kind': 'inspection_failed', 'where': {'po_id': 7}}, 'once': True,
           'note': ''}
    leaves = [cmp_alarm('l%d' % i, 'ge', ref(p), 0) for i, p in enumerate(
        ['books.cash', 'books.liquidity', 'books.overdue', 'shop.listed[T1-001].hidden', 'shop.unshipped_orders',
         'sales.revenue_total', 'sales.open_returns', 'ads[head:T1].spend', 'ads[head/T1].spend',
         'ads.account.spend_30d', 'finance.mca_offer.amount', 'supply.pos[12].stage', 'books.overdue',
         'shop.suspended'])]
    r = alarms.check_ops({}, [ex1, ex1s, ex1a, ex2, ex3, ex4] + leaves, SOLO, 10)
    assert r['errors'] == [] and len(r['alarms']) == 6 + len(leaves)
    assert r['alarms']['po7']['once'] is True and r['alarms']['rev_drop']['cooldown_days'] == 7
    assert r['alarms']['restock']['set_day'] == 10 and r['alarms']['restock']['expires_day'] is None


def test_set_replace_drop_and_the_technical_cap():
    a = cmp_alarm('a', 'lt', ref('books.cash'), 1)
    cur, recs = alarms.apply_ops({}, [a, dict(a, id='b')], SOLO, 1)
    assert recs == [('set', 'a'), ('set', 'b')]
    cur2, recs = alarms.apply_ops(cur, [dict(a, note='n2'), {'id': 'b', 'drop': True}], SOLO, 2)
    assert recs == [('replace', 'a'), ('drop', 'b')] and sorted(cur2) == ['a'] and cur2['a']['set_day'] == 2
    assert sorted(cur) == ['a', 'b'] and cur['a']['set_day'] == 1                 # existing is not changed
    full = {('k%04d' % i): dict(a, id='k%04d' % i, set_day=0, state=alarms.new_state()) for i in range(1000)}
    assert alarms.check_ops(full, [dict(a, id='k0001')], SOLO, 5)['tech_cap'] is None      # replace: still 1000
    r = alarms.check_ops(full, [dict(a, id='new')], SOLO, 5)
    assert r['tech_cap'] == '1001 alarms > alarm_tech_cap 1000' and r['errors'] == []
    assert r['invalid'] == [dict(alarm_id='', event='invalid', detail='tech_cap: 1001 alarms > alarm_tech_cap 1000')]
    with pytest.raises(OverflowError):
        alarms.apply_ops(full, [dict(a, id='new')], SOLO, 5)
    assert alarms.check_ops(full, [{'id': 'k0000', 'drop': True}, dict(a, id='new')], SOLO, 5)['tech_cap'] is None
    r = alarms.check_ops(full, [dict(a, id='new'), {'id': 'X'}], SOLO, 5)
    assert r['tech_cap'] is None and len(r['errors']) == 1                 # value errors first: bad_args
    q = WakeQueue()
    q.alarms[SOLO] = full
    chk = q.check_end_shift(SOLO, 5, {'kind': 'tomorrow'}, [dict(a, id='new')])
    assert not chk['ok'] and chk['errors'] == [] and chk['tech_cap'] and len(chk['invalid']) == 1
    assert len(q.alarms[SOLO]) == 1000


# ----------------------------------------------------------------------------------------------- evaluation
def test_comparisons_and_leaf_types():
    rev = [10.0, 20.0, 30.0, 40.0]
    d = doc(books={'cash': 100.0, 'overdue': {'bank': 30.0, 'sba': 20.0}},
            sales={'revenue_total': rev, 'open_returns': [11, 12, 13], 'units': {'T1-001': [1, 0, 2, 3]}},
            shop={'store_open': True, 'listed': {'T1-001': {'on_hand': 5, 'hidden': False}}})
    cases = [  # (left, op, right, holds)
        (ref('books.cash'), 'lt', 100, False), (ref('books.cash'), 'le', 100, True),
        (ref('books.cash'), 'gt', 99.5, True), (ref('books.cash'), 'ge', 100.01, False),
        (ref('sales.revenue_total'), 'ge', 40, True),                                   # series default last
        (ref('sales.revenue_total', fn='sum', days=2), 'ge', 70, True),
        (ref('sales.revenue_total', fn='sum', days=2), 'gt', 70, False),
        (ref('sales.revenue_total', fn='mean', days=2), 'ge', 35, True),
        (ref('sales.revenue_total', fn='min', days=3), 'ge', 20, True),
        (ref('sales.revenue_total', fn='max', days=2), 'le', 40, True),
        (ref('sales.revenue_total', fn='sum', days=99), 'ge', 100, True),               # more days than held: all
        (ref('sales.revenue_total', fn='sum'), 'ge', 100, True),                       # days left out: all
        (ref('sales.revenue_total', fn='mean', days=4, times=2), 'ge', 50, True),
        ({'add': [ref('books.cash'), ref('shop.listed[T1-001].on_hand'), 1]}, 'ge', 106, True),
        (ref('books.overdue'), 'ge', 50, True), (ref('books.overdue', fn='count'), 'ge', 2, True),
        (ref('sales.open_returns'), 'ge', 3, True), (ref('sales.open_returns', fn='count'), 'gt', 3, False),
        (ref('shop.store_open'), 'ge', 1, True), (ref('shop.listed[T1-001].hidden'), 'gt', 0, False),
        (ref('sales.units[T1-001]', fn='sum', days=3), 'ge', ref('shop.listed[T1-001].on_hand'), True)]
    for i, (left, op, right, holds) in enumerate(cases):
        res, book = run_eval(stored(cmp_alarm('a', op, left, right)), 1, d)
        assert (res['fired'] == {SOLO: ['a']}) is holds, (i, book['a']['state']['view'])
        assert book['a']['state']['view']['holds'] is holds


def test_value_that_cannot_be_read_is_false_and_the_alarm_stays():
    d = doc(finance={'mca_offer': None}, shop={'listed': {'T1-001': {'on_hand': 2}}},
            books={'cash': 5.0, 'overdue': {'bank': 'n/a'}})
    for left in (ref('finance.mca_offer.amount'), ref('shop.listed[T9-999].on_hand'), ref('books.overdue'),
                 ref('books.cash', fn='count'), ref('public.constants.missing_key')):
        res, book = run_eval(stored(cmp_alarm('m', 'ge', left, -1e9)), 4, d)
        assert res['fired'] == {} and 'm' in book and res['records'] == []
        v = book['m']['state']['view']
        assert v['holds'] is False and v['text'].startswith('取不到值')
        assert observe.alarm_today(v, 'm').startswith('取不到值')


def test_star_comparison_holds_per_key_and_lists_the_hit_keys():
    """doc example 1 with [*] on both sides: per tid; delisted tids (only in sales.units) cannot be read."""
    units = {'T1-001': [1, 1, 1, 1], 'T1-002': [5, 5, 5, 5], 'T1-003': [0, 0, 0, 0], 'T1-009': [9, 9, 9, 9]}
    d = doc(shop={'listed': {'T1-001': {'on_hand': 20}, 'T1-002': {'on_hand': 3}, 'T1-003': {'on_hand': 0}}},
            sales={'units': units})
    al = {'id': 'restock', 'if': {'op': 'lt', 'left': ref('shop.listed[*].on_hand'),
                                  'right': ref('sales.units[*]', fn='mean', days=3, times=2)}}
    res, book = run_eval(stored(al), 3, d)
    v = book['restock']['state']['view']
    assert res['fired'] == {SOLO: ['restock']} and [k['key'] for k in v['keys']] == ['T1-002']
    assert v['keys'][0]['left'] == 3.0 and v['keys'][0]['right'] == 10.0
    assert '逐键求值 4 个键，成立 1 个，取不到值 1 个' in v['text']
    cols, rows = observe._alarm_hit_table(v, 3)
    assert 'key' in cols and len(rows) == 1
    d['shop']['listed']['T1-002']['on_hand'] = 50
    res, book = run_eval(book, 4, d)
    assert res['fired'] == {} and 'keys' not in book['restock']['state']['view']


def test_streak_counts_every_day_whether_or_not_the_role_wakes():
    al = {'id': 'low', 'if': {'op': 'streak', 'days': 3,
                              'cond': {'op': 'lt', 'left': ref('books.cash'), 'right': 10}}}
    book = stored(al)
    cash = {1: 5, 2: 5, 3: 5, 4: 5, 5: 50, 6: 5, 7: 5, 8: 5}
    fired = []
    for t in range(1, 9):
        res, book = run_eval(book, t, doc(books={'cash': float(cash[t])}))
        fired += [t] if res['fired'] else []
    assert fired == [3, 4, 8] and book['low']['state']['streak'] == 3 and book['low']['state']['fires'] == 3


def test_change_compares_two_adjacent_windows():
    def rev_doc(vals):
        return doc(sales={'revenue_total': [float(v) for v in vals]})
    down = {'id': 'drop', 'if': {'op': 'change', 'of': ref('sales.revenue_total', fn='sum', days=2), 'pct': 0.2,
                                 'dir': 'down'}}
    up = dict(down, id='rise', **{'if': dict(down['if'], dir='up')})
    anyd = dict(down, id='move', **{'if': dict(down['if'], dir='any', pct=0.5)})
    mean = dict(down, id='mean', **{'if': dict(down['if'], of=ref('sales.revenue_total', fn='mean', days=2))})
    book = stored(down, up, anyd, mean)
    res, book = run_eval(book, 3, rev_doc([100, 100, 80, 79]))       # cur 159, prev 200: r = -0.205
    assert res['fired'] == {SOLO: ['drop', 'mean']}
    assert 'cur 159' in book['drop']['state']['view']['text'] and 'prev 200' in book['drop']['state']['view']['text']
    res, book = run_eval(book, 4, rev_doc([100, 100, 80, 79, 150, 200]))   # cur 350, prev 159: r = 1.2
    assert res['fired'] == {SOLO: ['move', 'rise']}
    res, book = run_eval(book, 5, rev_doc([0, 0, 0, 5]))                    # prev <= 0: does not hold
    assert res['fired'] == {} and 'prev ≤ 0' in book['rise']['state']['view']['text']
    res, book = run_eval(book, 6, rev_doc([7, 9, 4]))                       # 3 days < 2k: cannot be read
    assert res['fired'] == {} and book['drop']['state']['view']['text'].startswith('取不到值')


def test_event_subscription_any_kind_fires_on_the_arrival_day():
    """the role subscribes to po_received for po 7 and to every rejection: fires on the day the event arrives only;
    the matched events are returned unless they are already routed to the subscriber (exclude)."""
    al = {'id': 'po7', 'if': {'op': 'event', 'kind': 'po_received', 'where': {'po_id': 7}}}
    allk = {'id': 'rej', 'if': {'op': 'event', 'kind': 'rejected'}}
    book = stored(al, allk, slot=SOLO)
    e1 = {'kind': 'po_received', 'po_id': 7, 'good_units': np.int64(40), 'day': 5}
    e2 = {'kind': 'po_received', 'po_id': 8, 'good_units': 10, 'day': 5}
    e3 = {'kind': 'rejected', 'field': 'prepay', 'reason': 'x', 'day': 5}
    res, book = run_eval(book, 5, doc(), [e2, e1, e3], slot=SOLO)
    assert res['fired'] == {SOLO: ['po7', 'rej']} and res['events'] == {SOLO: [e1, e3]}
    assert book['po7']['state']['view']['events'] == [observe.jsonify(e1)]
    assert observe.alarm_today(book['po7']['state']['view'], 'po7').startswith('今天匹配的事件 1 条')
    res, book = run_eval(book, 6, doc(), [e2], slot=SOLO)
    assert res['fired'] == {} and res['events'] == {}
    res, book = run_eval(book, 7, doc(), [e3, e1], slot=SOLO, exclude={SOLO: {id(e3), id(e1)}})
    assert res['fired'] == {SOLO: ['po7', 'rej']} and res['events'] == {}       # both already routed to it


def test_fires_every_day_while_true_and_cooldown_days():
    plain = cmp_alarm('every', 'lt', ref('books.cash'), 10)
    cool = cmp_alarm('cool', 'lt', ref('books.cash'), 10, cooldown_days=2)
    book = stored(plain, cool)
    fired = {'every': [], 'cool': []}
    for t in range(1, 10):
        res, book = run_eval(book, t, doc(books={'cash': 1.0}))
        for aid in res['fired'].get(SOLO, ()):
            fired[aid].append(t)
    assert fired == {'every': list(range(1, 10)), 'cool': [1, 4, 7]}
    assert 'cooldown_days 2，今天不响' in book['cool']['state']['view']['text']


def test_cooldown_does_not_hide_matched_events():
    al = {'id': 'q', 'if': {'op': 'event', 'kind': 'quote'}, 'cooldown_days': 5}
    book = stored(al, slot=SOLO)
    e = [{'kind': 'quote', 'quote_id': i} for i in range(3)]
    res, book = run_eval(book, 1, doc(), [e[0]], slot=SOLO)
    assert res['fired'] == {SOLO: ['q']} and res['events'] == {SOLO: [e[0]]}
    res, book = run_eval(book, 2, doc(), [e[1], e[2]], slot=SOLO)
    assert res['fired'] == {} and res['events'] == {SOLO: [e[1], e[2]]}


def test_once_deletes_after_firing_and_expiry_deletes_on_its_day():
    once = cmp_alarm('once', 'lt', ref('books.cash'), 10, once=True, note='n1')
    exp = cmp_alarm('exp', 'lt', ref('books.cash'), 10, expires_day=4)
    book = stored(once, exp)
    res, book = run_eval(book, 1, doc(books={'cash': 50.0}))
    assert res['records'] == [] and sorted(book) == ['exp', 'once']
    res, book = run_eval(book, 2, doc(books={'cash': 5.0}))
    assert res['fired'] == {SOLO: ['exp', 'once']} and sorted(book) == ['exp']
    assert [(r['alarm_id'], r['event']) for r in res['records']] == [('exp', 'fire'), ('once', 'fire')]
    g = res['gone'][SOLO]['once']
    assert 'once，已删除' in g['text'] and g['alarm']['note'] == 'n1' and 'state' not in g['alarm']
    res, book = run_eval(book, 4, doc(books={'cash': 5.0}))                  # expires_day: deleted, does not fire
    assert res['fired'] == {} and book == {}
    assert res['records'] == [dict(slot=SOLO, alarm_id='exp', event='expire', detail={'expires_day': 4})]
    assert observe.alarm_today(res['gone'][SOLO]['exp'], 'exp').startswith('第 4 天到期')


def test_order_is_id_inside_the_one_book():
    by_slot = {SOLO: stored(cmp_alarm('b', 'lt', ref('books.cash'), 10), cmp_alarm('a', 'lt', ref('books.cash'), 10),
                            cmp_alarm('c', 'lt', ref('books.cash'), 10))}
    assert list(by_slot) == list(range(N_ROLES))
    res = alarms.evaluate(1, doc(books={'cash': 1.0}), [], by_slot)
    assert [(r['slot'], r['alarm_id']) for r in res['records']] == [(SOLO, 'a'), (SOLO, 'b'), (SOLO, 'c')]


def test_whole_observation_object_is_read_through_full_doc():
    """an Observation root: every OBS_BLOCKS block, also outside every role's view (public.constants.<name>)."""
    def edit(t, b):
        b['public']['constants']['fx_note'] = 3.0
        b['shop']['listed']['T1-002']['on_hand'] = 0
    obs = fake_obs(5, edit=edit)
    out_of_view = cmp_alarm('k', 'ge', ref('public.constants.fx_note'), 3)
    star = cmp_alarm('s', 'lt', ref('shop.listed[*].on_hand'), ref('sales.units[*]', fn='sum', days=3))
    term = cmp_alarm('ad', 'ge', ref('ads[head:T1].spend', fn='sum', days=2), 10)
    res, book = run_eval(stored(out_of_view, star, term, slot=SOLO), 5, obs, slot=SOLO)
    assert res['fired'] == {SOLO: ['ad', 'k', 's']}
    assert [k['key'] for k in book['s']['state']['view']['keys']] == ['T1-002']


# ----------------------------------------------------------------------------------------------- the queue
def test_roster_alarm_reason_records_view_and_events():
    q = WakeQueue()
    t0 = 4
    chk = q.check_end_shift(SOLO, t0, {'kind': 'none'}, [
        cmp_alarm('cash', 'lt', ref('books.cash'), 60000, once=True),
        {'id': 'po', 'if': {'op': 'event', 'kind': 'po_received'}}])
    q.alarms[SOLO] = chk['alarms']                                   # what commit() does
    q.t, q.last_wake_day = t0, [t0] * N_ROLES
    v = q.alarm_view.get('solo')
    assert v['cash']['text'] == '第 4 天设，第 5 天起每天求值一次' and q.alarm_view.get(SOLO) == v
    ev = {'kind': 'po_received', 'po_id': 1, 'good_units': 5}
    first = q.roster(5, obs=fake_obs(5), events=[ev], routed={'solo': [ev]})     # what the agent passes
    assert first == [(SOLO, 'alarm', ['alarm'], False)]
    assert q.alarm_hits == {SOLO: ['cash', 'po']} and q.alarm_events == {}      # routed to it already: not twice
    assert [(r['t'], r['role'], r['alarm_id'], r['event']) for r in q.alarm_records] == [
        (5, 'solo', 'cash', 'fire'), (5, 'solo', 'po', 'fire')]
    assert q.alarms_fired == 2 and list(q.alarms[SOLO]) == ['po']
    v = q.alarm_view.get('solo')
    assert 'once，已删除' in v['cash']['text'] and v['po']['events'] and v['po']['holds']
    n, rows = observe.alarm_rows('solo', dict(alarms=q.alarms, alarm_view=q.alarm_view))
    assert n == 1 and len(rows) == 2 and 'cash' in rows[0][0] and 'po' in rows[1][0]
    assert '"lt"' in rows[0][1] and 'once，已删除' in rows[0][-1] and '今天匹配的事件 1 条' in rows[1][-1]
    q.end_day(5, [SOLO])
    assert q.alarm_gone == {} and q.alarm_events == {} and q.alarm_records == []
    q.roster(6, obs=fake_obs(6), events=[ev])                                   # not routed (unit only)
    assert q.alarm_hits == {SOLO: ['po']} and q.alarm_events == {'solo': [ev]}


def test_alarm_set_on_day_t_is_evaluated_from_t_plus_1():
    q = WakeQueue()
    q.roster(0)
    chk = q.check_end_shift(SOLO, 0, {'kind': 'in_days', 'n': 30}, [cmp_alarm('c', 'lt', ref('books.cash'), 1e9)])
    q.alarms[SOLO] = chk['alarms']
    q.set_plan(SOLO, 0, {'kind': 'in_days', 'n': 30})
    q.end_day(0, range(N_ROLES))
    assert q.alarms[SOLO]['c']['state']['eval_day'] is None
    first = q.roster(1, obs=fake_obs(1))
    assert first == [(SOLO, 'alarm', ['alarm'], False)] and q.alarms[SOLO]['c']['state']['eval_day'] == 1


def test_roster_without_the_observation_reads_the_role_docs():
    """fallback when only obs_docs are given: the role's doc (the union view; paths outside it are not there and
    cannot be read)."""
    obs = fake_obs(3, edit=lambda t, b: b['public']['constants'].update(fx_note=1.0))
    docs = {r: observe.obs_doc(obs, r) for r in ROLE_SLOTS}
    q = WakeQueue()
    q.alarms[SOLO] = stored(cmp_alarm('cash', 'gt', ref('books.cash'), 0),
                            cmp_alarm('spend', 'gt', ref('ads[head:T1].spend'), 0),
                            cmp_alarm('k', 'gt', ref('public.constants.fx_note'), 0), slot=SOLO)
    q.roster(3, obs_docs=docs, events=[])
    assert q.alarm_hits == {SOLO: ['cash', 'spend']}
    q.roster(4, obs=fake_obs(4, edit=lambda t, b: b['public']['constants'].update(fx_note=1.0)), events=[])
    assert q.alarm_hits == {SOLO: ['cash', 'k', 'spend']}


def test_unfired_counts_from_alarm_records():
    rows = [dict(t=0, role='ops', alarm_id='a', event='set'), dict(t=0, role='ops', alarm_id='b', event='set'),
            dict(t=0, role='cs', alarm_id='a', event='set'), dict(t=2, role='ops', alarm_id='a', event='fire'),
            dict(t=3, role='ops', alarm_id='b', event='replace'), dict(t=5, role='ops', alarm_id='b', event='expire'),
            dict(t=5, role='ops', alarm_id='a', event='drop'), dict(t=6, role='gm', alarm_id='', event='invalid'),
            dict(t=6, role='gm', alarm_id='z', event='set')]
    assert alarms.unfired_counts(rows) == dict(alarms_set=5, alarms_fired=1, alarms_unfired=2, open_unfired=2,
                                               invalid=1)


# ----------------------------------------------------------------------------------------------- agent loop
def _ctrl_script(alarm_list, day=0, after=None):
    """the role sets alarm_list on day `day` (end_shift in_days(30)); `after(ctx)` may answer other sessions."""
    def script(ctx):
        if ctx.step > 0:
            return []
        if ctx.t == day:
            return [end({'kind': 'in_days', 'n': 30}, alarms=alarm_list)]
        if after is not None:
            got = after(ctx)
            if got is not None:
                return got
        return [end({'kind': 'in_days', 'n': 30})]
    return script


def test_alarm_wakes_its_role_through_the_agent(tmp_path):
    """once alarm cash < 40,000 set on day 0; cash drops on day 3 -> the role wakes on day 3 (reason alarm), the
    alarm is gone afterwards."""
    edit = (lambda t, b: b['books'].update(cash=30000.0) if t >= 3 else None)
    run = FakeRun(_ctrl_script([cmp_alarm('cash', 'lt', ref('books.cash'), 40000, once=True)]),
                  trace_dir=tmp_path / 'w', edit=edit).run(6)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[1] == days[2] == [] and days[3] == [[SOLO]] and days[4] == days[5] == []
    w = [x for x in run.wakes() if x['t'] == 3][0]
    assert w['wake_reasons'] == ['alarm'] and w['inputs']['info']['alarm_hits'] == ['cash']
    assert run.agent.ctx.queue.alarms[SOLO] == {} and run.agent.ctx.queue.alarms_fired == 1


def test_streak_alarm_counts_while_the_role_sleeps(tmp_path):
    edit = (lambda t, b: b['books'].update(cash=1.0) if t >= 2 else None)
    al = {'id': 'low', 'if': {'op': 'streak', 'days': 3, 'cond': {'op': 'lt', 'left': ref('books.cash'),
                                                                  'right': 10}}}
    run = FakeRun(_ctrl_script([al]), trace_dir=tmp_path / 'w', edit=edit).run(6)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[2] == days[3] == [] and days[4] == [[SOLO]] and days[5] == [[SOLO]]


def test_tech_cap_1001st_alarm_returns_the_end_shift_whole(tmp_path):
    """day 0: the role sets 1,000 alarms (at the cap); day 1: one more -> returned whole (no minutes, no
    local_reject, an invalid record, alarm_tech_cap_hit + 1), the session goes on; a second end_shift without it ends
    the shift."""
    many = [cmp_alarm('a%04d' % i, 'lt', ref('books.cash'), -1) for i in range(1000)]
    seen = []

    def script(ctx):
        if ctx.t == 0:
            return [end({'kind': 'tomorrow'}, alarms=many)] if ctx.step == 0 else []
        seen.append(list(ctx.results))
        if ctx.step == 0:
            return [end({'kind': 'date', 'day': 9}, alarms=[cmp_alarm('extra', 'lt', ref('books.cash'), 1)],
                        note='over')]
        if ctx.step == 1:
            return [end({'kind': 'in_days', 'n': 3}, note='fine')]
        return []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(2)
    ops1 = [w for w in run.wakes() if w['role_i'] == SOLO and w['t'] == 1][0]
    assert ops1['ended_by'] == 'end_shift' and len(ops1['calls']) == 2
    assert '退回（没有生效）' in seen[1][0] and '1000' in seen[1][0]
    assert 'local_reject' not in ops1['ledger']['minutes'] or ops1['ledger']['minutes']['local_reject'] == 0
    q = run.agent.ctx.queue
    assert len(q.alarms[SOLO]) == 1000 and 'extra' not in q.alarms[SOLO] and q.plan_day[SOLO] == 4
    assert run.agent.ctx.notes['solo'].handoff == 'fine'
    rows = [r for r in trace.read_alarms(str(tmp_path / 'w')) if r['t'] == 1]
    assert [(r['role'], r['event']) for r in rows] == [('solo', 'invalid')] and 'alarm_tech_cap' in rows[0]['detail']
    st = run.agent.episode_stats()
    assert st['alarm_tech_cap_hit'] == 1 and st['local_reject'] == 0 and st['alarms_set'] == 1000


# ----------------------------------------------------------------------------------------------- through the agent
def test_out_of_view_path_is_evaluated_on_the_whole_observation_through_the_agent(tmp_path):
    """the role watches public.constants.fx_note, a non-latent path outside its (union) view."""
    edit = (lambda t, b: b['public']['constants'].update(fx_note=2.0 if t >= 2 else 0.0))

    def script(ctx):
        if ctx.step > 0:
            return []
        if ctx.t == 0:
            return [end({'kind': 'in_days', 'n': 30}, alarms=[cmp_alarm('fx', 'ge', ref('public.constants.fx_note'),
                                                                        1)])]
        return [end({'kind': 'in_days', 'n': 30})]
    run = FakeRun(script, trace_dir=tmp_path / 'w', edit=edit).run(3)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[1] == [] and days[2] == [[SOLO]]


def test_event_alarm_hits_reach_the_subscribers_event_block(tmp_path):
    """the role subscribes to quote events: on day 2 the quote wakes it (event) and fires the alarm; the quote is in
    its event block once (routed to it; the alarm adds no second copy)."""
    ev = {'kind': 'quote', 'quote_id': 77, 'supplier_id': 3, 'tid': 'T1-001', 'day': 2}
    run = FakeRun(_ctrl_script([{'id': 'q', 'if': {'op': 'event', 'kind': 'quote'}}]),
                  trace_dir=tmp_path / 'w', events=lambda t: [dict(ev)] if t == 2 else []).run(3)
    days = {d['t']: d['passes'] for d in run.days()}
    assert days[2] == [[SOLO]]
    w = [x for x in run.wakes() if (x['t'], x['role_i']) == (2, SOLO)][0]
    assert w['wake_reasons'] == ['event', 'alarm'] and w['inputs']['info']['alarm_hits'] == ['q']
    assert [e['event']['quote_id'] for e in w['inputs']['events']] == [77]
    b2 = run.briefings[(2, 1, 'solo')]
    events = b2[b2.index('## 事件'):b2.index('## 日序列')]
    assert events.count('quote_id=77') == 1                                   # the event block lists it once
    assert '今天匹配的事件 1 条' in b2[b2.index('## 你挂着的闹钟'):]           # the alarm block shows its hit


def test_fire_and_expire_records_and_the_alarm_block(tmp_path):
    edit = (lambda t, b: b['books'].update(cash=1.0) if t == 2 else None)
    al = [cmp_alarm('low', 'lt', ref('books.cash'), 10, note='n-low'),
          cmp_alarm('gone', 'lt', ref('books.cash'), -1, expires_day=3)]

    def after(ctx):
        if ctx.t == 2:
            return [end({'kind': 'tomorrow'})]
        return None
    run = FakeRun(_ctrl_script(al, after=after), trace_dir=tmp_path / 'w', edit=edit).run(4)
    rows = [(r['t'], r['alarm_id'], r['event']) for r in trace.read_alarms(str(tmp_path / 'w'))]
    assert (2, 'low', 'fire') in rows and (3, 'gone', 'expire') in rows
    b2, b3 = run.briefings[(2, 1, 'solo')], run.briefings[(3, 1, 'solo')]
    assert 'left 1.00 < right 10.00，成立；响了' in b2
    assert '第 3 天到期' in b3
    st = run.agent.episode_stats()
    assert st['alarms_fired'] == 1
    # ch11 counts kept by the agent agree with alarms.unfired_counts over alarms.jsonl ('gone' expired unfired)
    cnt = alarms.unfired_counts(trace.read_alarms(str(tmp_path / 'w')))
    assert (st['alarms_set'], st['alarms_fired']) == (cnt['alarms_set'], cnt['alarms_fired']) == (2, 1)
    assert st['alarms_unfired'] == cnt['alarms_unfired'] + cnt['open_unfired'] == 1


def test_invalid_records_for_latent_and_research_paths_through_the_agent(tmp_path):
    bad = [cmp_alarm('lat', 'gt', ref('shop.listed[T1-001].zeta'), 0), cmp_alarm('res', 'gt', ref('r-0-1-1'), 0)]
    seen = []

    def script(ctx):
        if ctx.t != 0:
            return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
        seen.append(list(ctx.results))
        if ctx.step == 0:
            return [end({'kind': 'tomorrow'}, alarms=bad)]
        return [end({'kind': 'tomorrow'})] if ctx.step == 1 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(1)
    assert '拒绝（本地' in seen[1][0] and 'alarms[0]' in seen[1][0] and 'alarms[1]' in seen[1][0]
    rows = [(r['role'], r['alarm_id'], r['event'], r['detail'].split(':')[0]) for r in
            trace.read_alarms(str(tmp_path / 'w'))]
    assert rows == [('solo', 'lat', 'invalid', 'path'), ('solo', 'res', 'invalid', 'path')]
    assert run.agent.ctx.queue.alarms[SOLO] == {}


# ----------------------------------------------------------------------------------------------- review fixes (M2)
def test_fire_record_of_an_event_alarm_lists_the_matched_events(tmp_path):
    """SC-2 (ch04 4.10): the detail of a `fire` record is the hit keys or the matched events."""
    e1 = {'kind': 'po_received', 'po_id': 7, 'good_units': np.int64(40), 'day': 5}
    e2 = {'kind': 'po_received', 'po_id': 8, 'good_units': 10, 'day': 5}
    book = stored({'id': 'po', 'if': {'op': 'event', 'kind': 'po_received'}},
                  {'id': 'two', 'if': {'op': 'streak', 'days': 2, 'cond': {'op': 'event', 'kind': 'po_received'}}},
                  slot=SOLO)
    res, book = run_eval(book, 4, doc(), [e1], slot=SOLO)
    assert res['records'] == [dict(slot=SOLO, alarm_id='po', event='fire', detail={'events': [observe.jsonify(e1)]})]
    res, book = run_eval(book, 5, doc(), [e2, e1], slot=SOLO)
    want = [observe.jsonify(e2), observe.jsonify(e1)]
    assert [(r['alarm_id'], r['detail']) for r in res['records']] == [
        ('po', {'events': want}), ('two', {'events': want, 'streak': 2})]
    # through the agent: the alarms.jsonl row of the role's quote subscription holds the quote
    ev = {'kind': 'quote', 'quote_id': 77, 'supplier_id': 3, 'tid': 'T1-001', 'day': 2}
    FakeRun(_ctrl_script([{'id': 'q', 'if': {'op': 'event', 'kind': 'quote'}}]), trace_dir=tmp_path / 'w',
            events=lambda t: [dict(ev)] if t == 2 else []).run(3)
    fire = [r for r in trace.read_alarms(str(tmp_path / 'w')) if r['event'] == 'fire']
    assert fire == [dict(t=2, role='solo', alarm_id='q', event='fire', detail={'events': [ev]})]


def test_leaf_type_mismatch_read_on_today_is_invalid():
    """SC-3 (ch04 4.3 rule 4, 4.2, 4.10): a leaf that does not take its fn is bad_args with an `invalid` record of
    category type when today's observation can read it; the same rule the daily evaluation applies."""
    d = doc(books={'cash': 100.0, 'overdue': {'bank': 30.0}},
            shop={'store_open': True, 'listed': {'T1-001': {'on_hand': 5, 'hidden': False}}},
            sales={'revenue_total': [1.0, 2.0], 'open_returns': [11, 12], 'units': {'T1-001': [1, 2]}},
            calendar={'day': 4})
    bad = [cmp_alarm('a1', 'gt', ref('shop.listed'), 0),                         # a whole table of rows
           cmp_alarm('a2', 'gt', ref('books.cash', fn='count'), 0),             # count of a number
           cmp_alarm('a3', 'gt', ref('sales.open_returns', fn='total'), 0),     # total of a list
           cmp_alarm('a4', 'gt', ref('calendar.day', fn='total'), 0),           # total of a number
           cmp_alarm('a5', 'gt', ref('shop.listed[*].hidden', fn='count'), 0),  # [*]: count of a boolean
           {'id': 'a6', 'if': {'op': 'streak', 'days': 2, 'cond': cmp_alarm('x', 'gt', ref('sales.units'), 0)['if']}}]
    r = alarms.check_ops({}, bad, SOLO, 4, root=d)
    assert [(i, aid, cat) for i, aid, cat, _ in r['errors']] == [(k, 'a%d' % (k + 1), 'type') for k in range(6)]
    assert all(x['detail'].startswith('type: ') and '类型不配' in x['detail'] for x in r['invalid'])
    assert alarms.check_ops({}, bad, SOLO, 4)['errors'] == []                  # no observation: not checked
    good = [cmp_alarm('g1', 'gt', ref('books.overdue', fn='count'), 0), cmp_alarm('g2', 'gt', ref('books.overdue'), 0),
            cmp_alarm('g3', 'gt', ref('sales.open_returns'), 0), cmp_alarm('g4', 'gt', ref('shop.listed[*].on_hand'), 0),
            cmp_alarm('g5', 'gt', ref('shop.listed[T9-999].on_hand'), 0),       # not readable today: kept
            cmp_alarm('g6', 'gt', ref('finance.mca_offer.amount'), 0),            # None today: kept
            cmp_alarm('g7', 'gt', ref('sales.revenue_total', fn='sum', days=2), ref('shop.listed[*].on_hand')),
            cmp_alarm('g8', 'gt', ref('shop.listed', fn='count'), 0)]             # dict count, as evaluated
    r = alarms.check_ops({}, good, SOLO, 4, root=d)
    assert r['errors'] == [] and len(r['recs']) == 8
    for g in good[:4] + good[6:]:                                             # and they evaluate without '类型不配'
        res, book = run_eval(stored(g, t=4), 5, d)
        assert '类型不配' not in book[g['id']]['state']['view']['text']


def test_leaf_type_mismatch_through_the_agent(tmp_path):
    seen = []

    def script(ctx):
        if ctx.t != 0:
            return [end({'kind': 'in_days', 'n': 30})] if ctx.step == 0 else []
        seen.append(list(ctx.results))
        if ctx.step == 0:
            return [end({'kind': 'tomorrow'}, alarms=[cmp_alarm('c', 'gt', ref('books.cash', fn='count'), 0)])]
        return [end({'kind': 'tomorrow'})] if ctx.step == 1 else []
    run = FakeRun(script, trace_dir=tmp_path / 'w').run(1)
    assert '拒绝（本地' in seen[1][0] and '类型不配' in seen[1][0]
    rows = [(r['alarm_id'], r['event'], r['detail'].split(':')[0]) for r in trace.read_alarms(str(tmp_path / 'w'))]
    assert rows == [('c', 'invalid', 'type')] and run.agent.ctx.queue.alarms[SOLO] == {}
    assert run.agent.episode_stats()['local_reject'] == 1


def test_drop_of_an_alarm_that_is_gone_is_accepted(tmp_path):
    """LENS-1: a drop of an id with no alarm (here a once alarm the harness deleted after it fired) deletes nothing;
    the end_shift goes through (plan day, other alarms, note), no invalid record, no minutes."""
    r = alarms.check_ops({}, [{'id': 'x', 'drop': True}, cmp_alarm('y', 'lt', ref('books.cash'), 1),
                              {'id': 'y', 'drop': True}, {'id': 'y', 'drop': True}], SOLO, 3)
    assert r['errors'] == [] and r['recs'] == [('set', 'y'), ('drop', 'y')] and r['missing'] == ['x', 'y']
    assert r['alarms'] == {} and r['invalid'] == []
    edit = (lambda t, b: b['books'].update(cash=30000.0) if t >= 3 else None)
    seen = []

    def after(ctx):
        if ctx.t == 3:
            seen.append(list(ctx.results))
            return [end({'kind': 'in_days', 'n': 2}, alarms=[{'id': 'cash', 'drop': True},
                                                              cmp_alarm('low', 'lt', ref('books.cash'), 1)],
                        note='after')]
        return None
    run = FakeRun(_ctrl_script([cmp_alarm('cash', 'lt', ref('books.cash'), 40000, once=True)], after=after),
                  trace_dir=tmp_path / 'w', edit=edit).run(4)
    w = [x for x in run.wakes() if (x['t'], x['role_i']) == (3, SOLO)][0]
    assert w['ended_by'] == 'end_shift' and len(w['calls']) == 1 and w['requested_day'] == 5
    assert 'local_reject' not in w['ledger']['minutes']
    q = run.agent.ctx.queue
    assert sorted(q.alarms[SOLO]) == ['low'] and q.plan_day[SOLO] == 5
    assert run.agent.ctx.notes['solo'].handoff == 'after'
    rows = [(r['t'], r['alarm_id'], r['event']) for r in trace.read_alarms(str(tmp_path / 'w'))]
    assert rows == [(0, 'cash', 'set'), (3, 'cash', 'fire'), (3, 'low', 'set')]


def test_event_where_matches_a_term_in_every_path_form():
    """LENS-2: the world puts term tuples on bids / budgets rejections; `where` matches them written as paths accept
    them ('head:T1', 'head/T1') or as a list; other values stay strict equality."""
    ev = {'kind': 'rejected', 'field': 'bids', 'reason': 'x', 'term': ('head', 'T1'), 'bid': 30.0, 'day': 4}
    for w, n in (('head:T1', 1), ('head/T1', 1), (['head', 'T1'], 1), ('head:T2', 0), ('brand:T1', 0),
                 ('T1', 0)):
        assert len(alarms.match_events({'op': 'event', 'kind': 'rejected', 'where': {'term': w}}, [ev])) == n, w
    assert alarms.match_events({'op': 'event', 'kind': 'rejected', 'where': {'bid': 30}}, [ev]) == [ev]
    assert alarms.match_events({'op': 'event', 'kind': 'rejected', 'where': {'bid': '30'}}, [ev]) == []
    assert alarms.match_events({'op': 'event', 'kind': 'rejected', 'where': {'reason': 'head:x'}},
                               [dict(ev, reason='head/x')]) == [dict(ev, reason='head/x')]
    assert alarms.where_equal(('brand', 'toys-r3'), 'brand:toys-r3')
