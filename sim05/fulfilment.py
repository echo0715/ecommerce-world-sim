"""sim05.fulfilment -- 3PL, inventory lots and outbound shipping for our firm (owner WP3).

s5 / s10: the 3PL is mandatory (no self-fulfilment); one of the 3 public quotes, onboarding U{7..14} days from the chosen
start (Purpose.THREEPL); before go-live the store takes no orders and paid ads do not run; goods arriving before go-live
are received on the go-live day and stored at 2x the storage rate meanwhile.  Fees: setup + integration (one-off, dr
setup_fees / cr bank on signing), pick-pack per order + per item, storage per pallet-month by lot age (D17), inbound per
pallet or carton (cheaper), returns per item, monthly minimum topped up at month end; billed on the first day of each
month for the previous month (payables, D77).  The contract cannot be terminated (the spec has no such action; stop-and-
hold keeps paying the minimum, D85).
Inventory: FIFO lots per (c, j) with channel ('A' / 'B'), unit landed cost, defect rate (A lots) and arrival day.
Outbound (T7): handling 1 day; transit by zone (v04 table), late ~ Bernoulli(pi_late[t]) x Exponential(2.5 days);
delivery day = ship day + handling + transit + late; postage at the ship day's list (fulfilment cost) and region.

Ledger (s10 table): ship: dr deferred_rev / cr revenue (amount paid); dr cogs / cr inv_onhand (FIFO lot cost);
dr fulfilment / cr ap[threepl] (pick-pack + postage).  Inbound, returns handling and the minimum top-up: dr fulfilment /
cr ap[threepl]; storage: dr storage / cr ap[threepl] daily; resellable return: dr inv_onhand / cr cogs, unsellable:
dr inventory_loss / cr cogs.  Monthly bill: Payables.bill('threepl', previous month's total, due = the 1st).
Bills go to FirmFinance's Payables (fin.payables, or the `payables` keyword); without one, the bill is paid at once via
fin.pay_mandatory(amount, 'ap', t, 'threepl').
"""
import math
from dataclasses import dataclass

import numpy as np

from . import common as C
from . import logistics
from .constants import INVENTED, SPEC

MODULE_INVENTED = {
    'storage_days_per_month': (30.0, 'daily storage = monthly pallet rate / 30 (v04); s10 gives a monthly rate'),
    'storage_by_cuft': ('storage charged on the lot volume in cubic feet (rate / 60 cu ft per pallet), not on whole '
                        'pallet positions', 'D17 fixes 60 cu ft per pallet; s10 does not say how part pallets bill'),
    'inbound_rule': ('per lot: min(ceil(cu ft / 1.5) x carton fee, ceil(cu ft / 60) x pallet fee)',
                     's10 "入库 $8.75/托盘 或 $2.25/箱" -- whichever is cheaper (INVENTED carton_cuft 1.5)'),
    'minimum_prorated': ('the monthly minimum of the go-live month is prorated by live days / days in the month',
                         's5 "每月最低消费从上线日算" without the partial-month rule'),
    'minimum_excludes_postage': ('postage is passed through and does not count toward the monthly minimum',
                                 's10 "活动费不够就补齐" does not say whether carrier postage is activity'),
    'held_storage_no_age_tier': ('pre-live held lots pay 2x the base rate without age tiers',
                                 's10 gives only the 2x rule'),
    'b_lot_defect_rate': ('wholesale lots carry the category theta_def_rival (D67) as defect rate',
                          's9.2 "次品损失按 0 计" refers to our loss; customers still receive defective units'),
    'b_defect_exchange': ('a returned defective unit of a wholesale (B) lot is exchanged by the wholesaler at no cost: '
                          'a replacement unit enters stock on the return day at the shipped lot\'s unit cost and defect '
                          'rate (dr inv_onhand / cr cogs, as a resellable return); no inventory_loss, no freight',
                          's9.2 table "可退换，次品损失约为 0" / "次品可退换，次品损失按 0 计" without the exchange '
                          'timing or freight (audit S3)'),
    'returned_unit_lot': ('a resellable returned unit becomes a new lot (arrival = return day, defect rate 0)',
                          's5 FIFO lots; s6 resellable returns are non-defective'),
    'order_info_keep_days': (180, 'per-order lot cost / channel kept 180 days for return look-ups'),
}
MODULE_NOT_IMPLEMENTED = [
    's5 / s10: one warehouse; no termination or change of the 3PL after signing (D85).',
    's10 frozen tail "T 时没有上线的 3PL，尾段也不开": freeze_onboarding() cancels a pending go-live; held lots stay '
    'held (2x storage) and no monthly minimum is billed (the minimum counts from go-live); the contract stays signed.',
    's5: one unit per order (v1 has no multi-item orders, s13).',
]
MODULE_SPEC_NOTES = [
    's5: an order shipped late because the 3PL was suspended keeps its purchase day: late days = deliver day - purchase '
    'day - promise days; its SHIP draws stay keyed by the purchase day and the order uid (D60).',
    's10: the monthly 3PL bill (previous month incl. the minimum top-up) is due on the first of the month and paid at '
    'T10 by FirmFinance (D77); suspension (> 7 days overdue) stops shipping, picked orders wait in a backlog with their '
    'stock already taken.',
    's6 / s10 (WP1 contract in finance.py): AfterSales posts and bills its return labels on ap[threepl] itself; ThreePL '
    'bills only what it posted (pick-pack, outbound postage, inbound, storage, returns handling, minimum top-up), so '
    'nothing is billed twice.  receive_return(...) posts the returns-handling fee and the stock / loss entries.',
    's10 liquidation equity "可售库存" (audit F6 / S10): valuation_lots() is every unit we own at the 3PL -- stored '
    'lots, lots held for go-live (already in inv_onhand, s5 "上线之前送到的货按上线日入库") and units picked into the '
    'backlog (taken from the lots but not shipped; their deferred revenue is still a liability) -- so the equity never '
    'drops stock the ledger carries.  stock_units() (on hand + held) is the D93 listing-gate stock.',
]

_IN3_CUFT = 1.0 / 1728.0


@dataclass
class Lot:
    c: str
    j: int
    qty: int
    unit_cost: float
    channel: str
    defect_rate: float
    arrive_day: int
    lot_id: int
    source: str = ''                 # added by WP3: 'po:<id>' / 'ws:<order id>' / 'return' (book-keeping only)


class Inventory:
    """FIFO lots by (c, j).  on_hand(c) -> int array [n]; take(c, j, q) -> list of (lot, units) consumed (COGS at lot
    cost); put_back(c, j, q, unit_cost) for resellable returns."""

    def __init__(self, world):
        self.n = {c: int(cw.items.n) for c, cw in world.cats.items()}
        self.cats = sorted(world.cats)
        self._lots = {c: {} for c in self.cats}
        self._oh = {c: np.zeros(self.n[c], np.int64) for c in self.cats}
        self._by_id = {}
        self._next = 1

    def new_lot_id(self):
        i = self._next
        self._next += 1
        return i

    def add(self, lot: Lot):
        if lot.lot_id is None or int(lot.lot_id) <= 0:
            lot.lot_id = self.new_lot_id()
        else:
            self._next = max(self._next, int(lot.lot_id) + 1)
        if int(lot.qty) <= 0:
            return lot.lot_id
        lot.qty = int(lot.qty)
        self._lots[lot.c].setdefault(int(lot.j), []).append(lot)
        self._oh[lot.c][int(lot.j)] += lot.qty
        self._by_id[lot.lot_id] = lot
        return lot.lot_id

    def on_hand(self, c):
        return self._oh[c].copy()

    def on_hand_j(self, c, j):
        return int(self._oh[c][int(j)])

    def take(self, c, j, q):
        j, need = int(j), int(q)
        lots = self._lots[c].get(j, [])
        out = []
        while need > 0 and lots:
            lot = lots[0]
            k = min(need, lot.qty)
            lot.qty -= k
            need -= k
            out.append((lot, k))
            if lot.qty == 0:
                lots.pop(0)
                self._by_id.pop(lot.lot_id, None)
        self._oh[c][j] -= sum(k for _, k in out)
        return out

    def take_from_lot(self, lot_id, q):
        """take q units from one specific lot (wholesale returns); returns the units taken."""
        lot = self._by_id.get(lot_id)
        if lot is None:
            return 0
        k = min(int(q), lot.qty)
        lot.qty -= k
        self._oh[lot.c][lot.j] -= k
        if lot.qty == 0:
            self._lots[lot.c][lot.j].remove(lot)
            self._by_id.pop(lot_id, None)
        return k

    def lot(self, lot_id):
        return self._by_id.get(lot_id)

    def put_back(self, c, j, q, unit_cost, t, channel='A', defect_rate=0.0):
        return self.add(Lot(c=c, j=int(j), qty=int(q), unit_cost=float(unit_cost), channel=channel,
                            defect_rate=float(defect_rate), arrive_day=int(t), lot_id=None, source='return'))

    def lots(self, c=None):
        cs = self.cats if c is None else [c]
        return [lot for cc in cs for j in sorted(self._lots[cc]) for lot in self._lots[cc][j]]

    def mean_cost(self, c, j):
        lots = self._lots[c].get(int(j), [])
        q = sum(lot.qty for lot in lots)
        return float('nan') if q == 0 else sum(lot.qty * lot.unit_cost for lot in lots) / q

    def value(self):
        """book value of all lots ($)."""
        return float(sum(lot.qty * lot.unit_cost for lot in self.lots()))


class ThreePL:
    """Selected provider, onboarding, live flag, billing and storage accrual; owns an Inventory."""

    def __init__(self, world, run_seed, ledger, fin, paths, payables=None):
        self.W, self.ws, self.rs = world, int(world.seed), int(run_seed)
        self.L, self.fin, self.paths = ledger, fin, paths
        self.payables = payables if payables is not None else getattr(fin, 'payables', None)
        self.quotes = [dict(q) for q in world.threepl_quotes]
        self.inventory = Inventory(world)
        self.provider = None
        self.sign_day = self.start_day = self._live_day = None
        self._live = False
        self.frozen = False
        self.return_loss = {}            # {c: $} cumulative write-off of unsellable returns (sim contribution margin)
        self.held = []
        self.backlog = []
        self.month_activity = 0.0
        self.month_total = 0.0
        self.bills = []
        self.events = []
        self.order_info = {}
        self.stats = dict(shipped=0, postage=0.0, pick=0.0, storage=0.0, inbound=0.0, returns_fee=0.0, top_up=0.0,
                          b_exchanged=0)
        self._vol = {c: np.asarray(cw.items.vol_in3, float) for c, cw in world.cats.items()}
        self._wt = {c: np.asarray(cw.items.weight_lb, float) for c, cw in world.cats.items()}
        self._tid = {c: [str(x) for x in cw.items.tid] for c, cw in world.cats.items()}
        tr = np.array(INVENTED['transit'], float)
        self._zone = np.array(INVENTED['zone_by_region'], int)
        self._tr_base = tr[self._zone - 1, 0].astype(int)
        self._tr_c1 = tr[self._zone - 1, 1]
        self._tr_c2 = tr[self._zone - 1, 2]
        self._age = INVENTED['storage_age_mult']

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def chosen(self):
        return self.provider is not None

    def _ev(self, t, kind, **kw):
        e = dict(kind=kind, day=int(t), source='threepl')
        e.update({('%s_' % k if k in e else k): v for k, v in kw.items()})
        self.events.append(e)
        return e

    def _q(self):
        return self.quotes[self.provider]

    def _fee(self, line, amount, cat, t, activity=True, memo=None):
        if amount <= 0:
            return
        self.L.post(line, 'ap', float(amount), cat=cat, memo=memo, creditor='threepl')
        self.month_total += float(amount)
        if activity:
            self.month_activity += float(amount)

    def _suspended(self, t):
        p = self.payables
        return bool(p.suspended('threepl', t)) if p is not None else False

    def _bill(self, amount, due, t, memo):
        if amount <= 0:
            return
        if self.payables is not None:
            self.payables.bill('threepl', float(amount), int(due), int(t), memo=memo)
        else:
            self.fin.pay_mandatory(float(amount), 'ap', t, 'threepl', memo=memo)

    # ------------------------------------------------------------------------------------------ contract
    def choose(self, provider, start_day, t):
        """T0: sign with provider (0..2) starting onboarding at start_day (>= t); v1: no change of provider later.
        Returns the list of events (one 'threepl_signed' or 'rejected')."""
        if self.provider is not None:
            return [self._ev(t, 'rejected', what='threepl', reason='a provider is already chosen (v1: no change)')]
        try:
            p = int(provider)
        except (TypeError, ValueError):
            p = -1
        if not 0 <= p < len(self.quotes):
            return [self._ev(t, 'rejected', what='threepl', reason='unknown provider %r' % (provider,))]
        sd = int(t) if start_day is None else int(start_day)
        if sd < t:
            return [self._ev(t, 'rejected', what='threepl', reason='start day in the past')]
        q = self.quotes[p]
        fee = float(q.get('setup', 0.0)) + float(q.get('integration', 0.0))
        if fee > 0 and not self.fin.pay_optional(fee, 'setup_fees', t, creditor='threepl', memo='3PL setup + integration'):
            return [self._ev(t, 'rejected', what='threepl', reason='setup fees unaffordable')]
        u = float(C.uniforms(C.stream_key(self.ws, self.rs, 0, C.Purpose.THREEPL, p), np.zeros(1))[0])
        lo, hi = SPEC['threepl_onboard']
        days = lo + min(int(u * (hi - lo + 1)), hi - lo)
        self.provider, self.sign_day, self.start_day, self._live_day = p, int(t), sd, sd + days
        return [self._ev(t, 'threepl_signed', provider=p, start_day=sd, live_day=self._live_day, setup_fees=fee)]

    def step(self, t):
        """T2d: go-live; receipts held for go-live are booked in.  Returns events."""
        out = []
        if not self._live and self._live_day is not None and t >= self._live_day:
            self._live = True
            for lot in self.held:
                lot.arrive_day = int(t)
                self._inbound_fee(lot, t)
                self.inventory.add(lot)
            n_held = len(self.held)
            self.held = []
            out.append(self._ev(t, 'threepl_live', provider=self.provider, lots_booked_in=n_held))
        return out

    @property
    def live(self):
        return self._live

    def live_day(self):
        return self._live_day

    def freeze_onboarding(self, t):
        """s10 frozen tail: a 3PL that is not live at T never goes live (its pending go-live is cancelled; held lots
        stay held; no monthly minimum, which counts from go-live).  Returns the events."""
        if self._live or self._live_day is None:
            return []
        old, self._live_day = self._live_day, None
        self.frozen = True
        return [self._ev(t, 'threepl_onboarding_frozen', provider=self.provider, planned_live_day=old)]

    # ------------------------------------------------------------------------------------------ inbound
    def _inbound_fee(self, lot, t):
        q = self._q()
        cuft = lot.qty * self._vol[lot.c][lot.j] * _IN3_CUFT
        cartons = math.ceil(cuft / INVENTED['carton_cuft'] - 1e-12)
        pallets = math.ceil(cuft / INVENTED['pallet_cuft'] - 1e-12)
        fee = min(cartons * q['inbound_carton'], pallets * q['inbound_pallet'])
        self.stats['inbound'] += fee
        self._fee('fulfilment', fee, lot.c, t, memo='inbound')

    def receive_lot(self, lot: Lot, t):
        """inbound (from procurement / wholesale): inbound fee, into Inventory (held if not live).  The caller has
        already posted dr inv_onhand.  Returns the lot id."""
        if lot.lot_id is None or int(lot.lot_id) <= 0:
            lot.lot_id = self.inventory.new_lot_id()
        if self._live:
            self._inbound_fee(lot, t)
            self.inventory.add(lot)
        else:
            self.held.append(lot)
        self._ev(t, 'lot_received', lot_id=lot.lot_id, tid=self._tid[lot.c][lot.j], qty=int(lot.qty),
                 channel=lot.channel, held=not self._live)
        return lot.lot_id

    def lot_units(self, lot_id):
        """units still on hand of one lot (stored or held before go-live); 0 if gone."""
        lot = self.inventory.lot(lot_id)
        if lot is not None:
            return lot.qty
        return sum(x.qty for x in self.held if x.lot_id == lot_id)

    def take_lot_units(self, lot_id, q):
        """take q units of one lot (wholesale returns); returns (units taken, unit cost)."""
        lot = self.inventory.lot(lot_id)
        if lot is not None:
            uc = lot.unit_cost
            return self.inventory.take_from_lot(lot_id, q), uc
        for x in self.held:
            if x.lot_id == lot_id:
                k = min(int(q), x.qty)
                x.qty -= k
                if x.qty == 0:
                    self.held.remove(x)
                return k, x.unit_cost
        return 0, 0.0

    def held_on_hand(self, c):
        out = np.zeros(self.inventory.n[c], np.int64)
        for lot in self.held:
            if lot.c == c:
                out[lot.j] += lot.qty
        return out

    def stock_units(self, c):
        """units we own at the 3PL per template [n]: stored + held for go-live (D93 listing gate)."""
        return self.inventory.on_hand(c) + self.held_on_hand(c)

    def valuation_lots(self, c=None):
        """[(qty, unit_cost, channel, c, j)] of every unit we own at the 3PL (s10 liquidation equity): stored lots,
        lots held for go-live and units picked into the backlog (taken from stock, not shipped yet)."""
        cs = self.inventory.cats if c is None else [c]
        out = []
        for cc in cs:
            for lot in self.inventory.lots(cc):
                if lot.qty > 0:
                    out.append((int(lot.qty), float(lot.unit_cost), lot.channel, cc, int(lot.j)))
            for lot in self.held:
                if lot.c == cc and lot.qty > 0:
                    out.append((int(lot.qty), float(lot.unit_cost), lot.channel, cc, int(lot.j)))
            for o in self.backlog:
                if o['c'] == cc and int(o.get('units', 1)) > 0:
                    out.append((int(o.get('units', 1)), float(o['unit_cost']), o.get('channel', 'A'), cc, int(o['j'])))
        return out

    # ------------------------------------------------------------------------------------------ outbound
    def ship_orders(self, t, orders, market_by_cat):
        """T7: orders = list of dict(order_id, c, j, cust, region, amount, shipfee, promise_days); FIFO take, COGS and
        revenue recognition (dr deferred_rev / cr revenue; dr cogs / cr inv_onhand; dr fulfilment / cr ap), transit and
        late draws (Purpose.SHIP).  Returns list of dict(order_id, ship_day, deliver_day, late_days, lot_defect_rate,
        postage) for aftersales and the delivery-performance rings.

        Optional order keys: 'day' (purchase day, default t), 'units' (default 1).  Stock is taken at once; while the
        3PL is suspended or not live the picked orders wait in self.backlog and ship (oldest first) when it can ship.
        Each returned dict also carries c, j, units, unit_cost, cogs, channel, purchase_day."""
        for o in orders:
            c, j = o['c'], int(o['j'])
            units = int(o.get('units', 1))
            taken = self.inventory.take(c, j, units)
            got = sum(k for _, k in taken)
            if got < units:
                for lot, k in taken:
                    self.inventory.add(Lot(c=c, j=j, qty=k, unit_cost=lot.unit_cost, channel=lot.channel,
                                           defect_rate=lot.defect_rate, arrive_day=lot.arrive_day, lot_id=None,
                                           source=lot.source))
                self._ev(t, 'ship_failed', order_id=int(o['order_id']), reason='no stock at the 3PL')
                continue
            cogs = sum(lot.unit_cost * k for lot, k in taken)
            dr = sum(lot.defect_rate * k for lot, k in taken) / units
            self.backlog.append(dict(o, units=units, cogs=float(cogs), unit_cost=float(cogs) / units,
                                     lot_defect_rate=float(dr), channel=taken[0][0].channel,
                                     purchase_day=int(o.get('day', t))))
        if not self.backlog or not self._live or self._suspended(t):
            return []
        todo, self.backlog = self.backlog, []
        q = self._q()
        key, div = self.paths.postage_table(t)
        pi_late = float(self.paths.at(t)['pi_late'])
        n = len(todo)
        region = np.array([int(o['region']) for o in todo])
        wt = np.array([self._wt[o['c']][int(o['j'])] for o in todo])
        vol = np.array([self._vol[o['c']][int(o['j'])] for o in todo])
        post = np.asarray(logistics.outbound_postage(wt, vol, region, key, div), float).reshape(n)
        uid = np.array([int(o['order_id']) for o in todo], dtype=np.uint64)
        pday = np.array([o['purchase_day'] for o in todo], dtype=np.int64)
        uT = np.empty(n)
        hL = np.empty(n, dtype=np.uint64)
        for d in np.unique(pday).tolist():
            m = pday == d
            uT[m] = C.uniforms(C.stream_key(self.ws, self.rs, d, C.Purpose.SHIP, 0), uid[m])
            hL[m] = C.hashes(C.stream_key(self.ws, self.rs, d, C.Purpose.SHIP, 1), uid[m])
        transit = self._tr_base[region] + (uT > self._tr_c1[region]) + (uT > self._tr_c2[region])
        late_on = C._u32hi(hL) < pi_late
        extra = np.where(late_on, np.ceil(-INVENTED['late_mean'] * np.log(1.0 - C._u32lo(hL) + 1e-12)), 0.0)
        deliver = t + int(INVENTED['handling_days']) + transit + extra.astype(np.int64)
        prom = np.array([int(o.get('promise_days', 5)) for o in todo])
        late_days = np.maximum(0, deliver - pday - prom)
        units = np.array([o['units'] for o in todo])
        pick = q['pick_order'] + q['pick_item'] * units
        rev, cogs, ful, act = {}, {}, {}, {}
        out = []
        for i, o in enumerate(todo):
            c = o['c']
            rev[c] = rev.get(c, 0.0) + float(o['amount'])
            cogs[c] = cogs.get(c, 0.0) + o['cogs']
            ful[c] = ful.get(c, 0.0) + float(pick[i] + post[i])
            act[c] = act.get(c, 0.0) + float(pick[i])
            self.order_info[int(o['order_id'])] = (c, int(o['j']), o['unit_cost'], o['channel'], o['lot_defect_rate'], t)
            out.append(dict(order_id=int(o['order_id']), ship_day=int(t), deliver_day=int(deliver[i]),
                            late_days=float(late_days[i]), lot_defect_rate=o['lot_defect_rate'], postage=float(post[i]),
                            c=c, j=int(o['j']), units=int(units[i]), unit_cost=o['unit_cost'], cogs=o['cogs'],
                            channel=o['channel'], purchase_day=int(pday[i])))
        for c in sorted(rev):
            self.L.post('deferred_rev', 'revenue', rev[c], cat=c, memo='orders shipped')
            self.L.post('cogs', 'inv_onhand', cogs[c], cat=c, memo='orders shipped')
            self.L.post('fulfilment', 'ap', ful[c], cat=c, memo='pick-pack + postage', creditor='threepl')
            self.month_total += ful[c]
            self.month_activity += act[c]
        self.stats['shipped'] += n
        self.stats['postage'] += float(post.sum())
        self.stats['pick'] += float(pick.sum())
        return out

    def cancel_orders(self, order_ids, t):
        """seller cancellation of picked but unshipped orders (backlog): units go back to stock.  Returns the ids."""
        ids = set(int(x) for x in order_ids)
        keep, done = [], []
        for o in self.backlog:
            if int(o['order_id']) in ids:
                self.inventory.add(Lot(c=o['c'], j=int(o['j']), qty=o['units'], unit_cost=o['unit_cost'],
                                       channel=o['channel'], defect_rate=o['lot_defect_rate'], arrive_day=int(t),
                                       lot_id=None, source='cancel'))
                done.append(int(o['order_id']))
            else:
                keep.append(o)
        self.backlog = keep
        return sorted(done)

    def receive_return(self, c, j, resellable, unit_cost, t, qty=1, order_id=None, channel=None, defective=False,
                       lot_defect_rate=None):
        """returns fee per item; resellable units back to inventory, others dr inventory_loss.
        Optional: qty (units), order_id (looks up the shipped lot's channel and defect rate), channel, defective (the
        unit was defective), lot_defect_rate (defect rate of the shipped lot).  A defective unit of a wholesale (B) lot
        is exchanged by the wholesaler at no loss (s9.2, INVENTED b_defect_exchange): a replacement unit with the lot's
        cost and defect rate goes back to stock.  Returns 'restocked' | 'exchanged' | 'lost'."""
        qty = int(qty)
        if self.provider is not None:
            fee = self._q()['returns_item'] * qty
            self.stats['returns_fee'] += fee
            self._fee('fulfilment', fee, c, t, memo='returns handling')
        info = self.order_info.get(int(order_id)) if order_id is not None else None
        ch = channel or (info[3] if info else 'A')
        amt = float(unit_cost) * qty
        if resellable:
            if amt > 0:
                self.L.post('inv_onhand', 'cogs', amt, cat=c, memo='resellable return')
            self.inventory.put_back(c, j, qty, unit_cost, t, channel=ch, defect_rate=0.0)
            return 'restocked'
        if defective and ch == 'B':
            th = lot_defect_rate if lot_defect_rate is not None else (info[4] if info else 0.0)
            th = float(th) if th is not None and math.isfinite(float(th)) else 0.0
            if amt > 0:
                self.L.post('inv_onhand', 'cogs', amt, cat=c, memo='defective B unit exchanged by the wholesaler')
            if math.isfinite(amt):
                self.inventory.put_back(c, j, qty, unit_cost, t, channel='B', defect_rate=th)
            self.stats['b_exchanged'] += qty
            return 'exchanged'
        if amt > 0:
            self.L.post('inventory_loss', 'cogs', amt, cat=c, memo='unsellable return')
            self.return_loss[c] = self.return_loss.get(c, 0.0) + amt
        return 'lost'

    # ------------------------------------------------------------------------------------------ accrual and billing
    def _bill_month(self, t):
        q = self._q()
        top = 0.0
        ms = C.month_start(t - 1)
        dim = t - ms
        if self._live_day is not None and self._live_day < t:
            live_days = max(0, min(dim, t - max(ms, self._live_day)))
            minimum = float(q['monthly_min']) * live_days / dim
            top = max(0.0, minimum - self.month_activity)
            if top > 0:
                self.L.post('fulfilment', 'ap', top, cat=None, memo='3PL monthly minimum top-up', creditor='threepl')
                self.stats['top_up'] += top
        total = self.month_total + top
        self.bills.append(dict(day=int(t), activity=self.month_activity, total=total, top_up=top))
        self._bill(total, t, t, memo='3PL bill for the month starting day %d' % ms)
        if total > 0:
            self._ev(t, 'bill', creditor='threepl', amount=total, top_up=top, due_day=int(t))
        self.month_activity = self.month_total = 0.0
        cut = t - MODULE_INVENTED['order_info_keep_days'][0]
        self.order_info = {k: v for k, v in self.order_info.items() if v[5] >= cut}

    def accrue_storage(self, t):
        """T9: storage by lot age (x2 before go-live); month-end minimum top-up and monthly bill (on the first of the
        month, for the previous month, before today's storage)."""
        if self.provider is None:
            return
        if C.month_start(t) == t and t > self.sign_day:
            self._bill_month(t)
        q = self._q()
        rate = q['storage_pallet_mo'] / INVENTED['pallet_cuft'] / MODULE_INVENTED['storage_days_per_month'][0]
        amt = {}
        for lot in self.inventory.lots():
            age = t - lot.arrive_day
            mult = next(m for lim, m in self._age if age <= lim)
            amt[lot.c] = amt.get(lot.c, 0.0) + lot.qty * self._vol[lot.c][lot.j] * _IN3_CUFT * rate * mult
        for lot in self.held:
            amt[lot.c] = amt.get(lot.c, 0.0) + lot.qty * self._vol[lot.c][lot.j] * _IN3_CUFT * rate \
                * SPEC['threepl_prelive_storage_mult']
        for c in sorted(amt):
            if amt[c] > 0:
                self.stats['storage'] += amt[c]
                self._fee('storage', amt[c], c, t, memo='storage')

    # ------------------------------------------------------------------------------------------ observation
    def view(self, t):
        """observation: provider, status, live day, stock by tid, lots (qty, unit cost, channel)."""
        status = 'none' if self.provider is None else ('live' if self._live else
                                                      ('frozen' if self.frozen else 'onboarding'))
        stock, held, lots = {}, {}, []
        for lot in self.inventory.lots():
            tid = self._tid[lot.c][lot.j]
            stock[tid] = stock.get(tid, 0) + lot.qty
            lots.append(dict(tid=tid, qty=lot.qty, unit_cost=lot.unit_cost, channel=lot.channel,
                             arrive_day=lot.arrive_day, lot_id=lot.lot_id))
        for lot in self.held:
            tid = self._tid[lot.c][lot.j]
            held[tid] = held.get(tid, 0) + lot.qty
        return dict(provider=self.provider, quote=None if self.provider is None else dict(self._q()), status=status,
                    sign_day=self.sign_day, start_day=self.start_day, live_day=self._live_day, stock=stock, held=held,
                    lots=lots, backlog=len(self.backlog),
                    month_to_date=dict(activity=self.month_activity, total=self.month_total),
                    bills=list(self.bills[-12:]), suspended=self._suspended(t) if self.provider is not None else False)
