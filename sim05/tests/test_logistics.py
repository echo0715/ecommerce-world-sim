"""WP2 tests of sim05.logistics.

The oracle is checks/v05_landed_cost_examples_output.txt: every line before "Appendix A" (appendices A/B are supplier
pool statistics, WP3) is regenerated here with the sim05.logistics functions and compared character by character, i.e.
to the cent."""
import math
import os

import numpy as np
import pytest

from sim05 import logistics as L
from sim05 import common as C
from sim05 import paths as P
from sim05.constants import SPEC, INVENTED, CATS
from sim05.fakes import tiny_world

CHECKS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORACLE = os.path.join(CHECKS, 'v05_landed_cost_examples_output.txt')
MODES3 = ('express', 'air', 'lcl')
FAX = SPEC['FAX']


# --------------------------------------------------------------------------------------------- oracle reproduction
def _landed(units, fob, tariff, kg, cbm, n_hts=1):
    """the reference script's landed() via sim05.logistics.landed_cost (n_hts > 1: units split over n_hts lines with
    distinct codes)."""
    if n_hts == 1:
        lines = [dict(qty=units, unit_price=fob, kg_unit=kg / units, cbm_unit=cbm / units, hts='h0', duty_rate=tariff)]
    else:
        q = units // n_hts
        assert q * n_hts == units
        lines = [dict(qty=q, unit_price=fob, kg_unit=kg / units, cbm_unit=cbm / units, hts='h%d' % i, duty_rate=tariff)
                 for i in range(n_hts)]
    rows = {}
    for md in MODES3:
        r = L.landed_cost(lines, md)
        if r['refused']:
            rows[md] = None
            continue
        e = r['entries']
        assert len(e) == 1
        rows[md] = dict(total=r['total'], unit=r['total'] / units, freight=r['freight'], customs=r['customs'],
                        entry=e[0]['entry'], breakdown=e[0]['breakdown'])
    return rows


def _show(out, name, units, fob, tariff, kg, cbm, n_hts=1, note=""):
    r = _landed(units, fob, tariff, kg, cbm, n_hts)
    out.append(f"\n{name}: {units} units x ${fob:.2f} FOB, tariff {tariff*100:.1f}%, {kg:.0f} kg, {cbm:.2f} CBM, HTS codes {n_hts} {note}")
    out.append(f"  goods+duty = ${units*fob*(1+tariff):,.2f}")
    for mode, x in r.items():
        if x is None:
            out.append(f"  {mode:8s} not offered (chargeable > {SPEC['express_cap_kg']:.0f} kg)")
            continue
        bd = ", ".join(f"{k} {v:.2f}" for k, v in x["breakdown"].items())
        out.append(f"  {mode:8s} total ${x['total']:>10,.2f}  per unit ${x['unit']:.2f}  freight ${x['freight']:,.2f}  "
                   f"customs ${x['customs']:.2f} ({x['entry']}: {bd})")
    best = min((m for m in r if r[m]), key=lambda m: r[m]["total"])
    out.append(f"  cheapest: {best}")
    return r


def render_examples():
    out = []
    ex_k = SPEC['express_mult']
    out.append("=== Rates used ===")
    out.append(f"express ${ex_k*FAX:.3f}/kg (1.3 x FAX ${FAX}); air ${FAX+SPEC['air_add']:.2f}/kg + ${SPEC['air_fixed']:.0f}, "
               f"min {SPEC['air_min_kg']:.0f} kg; LCL ${SPEC['lcl_rate']:.0f}/CBM + ${SPEC['lcl_origin']+SPEC['lcl_dest']:.0f}")
    out.append("\n=== Per-shipment fixed costs (customs side), by entry type ===")
    for mode in MODES3:
        for value, tariff in ((500, 0.128), (2500, 0.128), (3000, 0.128), (10000, 0.128), (20000, 0.0)):
            cu, b, et = L.customs_fees(mode, value, value * tariff)
            out.append(f"  {mode:8s} value ${value:>6,}  {et:8s}  customs-side ${cu:7.2f}  "
                       f"({', '.join(f'{k} {v:.2f}' for k, v in b.items())})")
    out.append(f"  LCL origin + CFS-to-warehouse: ${SPEC['lcl_origin']+SPEC['lcl_dest']:.0f}; air per-shipment fee "
               f"${SPEC['air_fixed']:.0f}")
    out.append("\n=== Express / air crossover (dense goods, chargeable = actual) ===")
    ex_fee = L.customs_fees('express', 500, 64)[0]
    air_fee = L.customs_fees('air', 500, 64)[0]
    for et, e_f, a_f in (("informal", ex_fee, air_fee), ("formal (same customs both)", 0.0, 0.0)):
        w = (SPEC['air_fixed'] + a_f - e_f) / (ex_k * FAX - (FAX + SPEC['air_add']))
        out.append(f"  {et}: express cheaper than air below {w:.1f} kg")
    _show(out, "E1 phone case, first order", 500, 1.00, 0.128, 25, 0.13)
    _show(out, "T1 plush, first order", 500, 3.00, 0.0, 100, 1.9)
    _show(out, "E1 phone case, larger order", 3000, 1.00, 0.128, 150, 0.78)
    r20 = _show(out, "Consolidated: 20 E1 templates x 500", 10000, 1.00, 0.128, 500, 2.6,
                note="(same HTS; vs 20 separate 500-unit shipments)")
    sep = _landed(500, 1.00, 0.128, 25, 0.13)
    sep_best = min((m for m in sep if sep[m]), key=lambda m: sep[m]["total"])
    FEU = SPEC['fbx_feu']
    out.append(f"  20 separate shipments by {sep_best}: per unit ${sep[sep_best]['unit']:.2f}; "
               f"consolidated LCL per unit ${r20['lcl']['unit']:.2f}; FCL freight lower bound ${FEU:,.0f} alone = ${FEU/10000:.2f}/unit")
    out.append("\n=== Illustrative: median toy rival, one month consolidated (c_D,j basis) ===")
    rev, aov, ship = 750_000, 45.6, 8.0
    units = round(rev / 12 / aov)
    kg_u = 1.3 * 0.4536
    cbm_u = 1.3 / 9.4 * 0.0283168
    landed_target = 0.46 * (aov - ship)
    # fixed point of the reference script (50 iterations), via the c0 inversion helper of logistics
    c0, alloc, best = L.invert_c0_shipment(np.full(3, landed_target), np.full(3, kg_u), np.full(3, cbm_u),
                                           np.full(3, units / 3), np.zeros(3), ['a', 'b', 'c'], iters=50, modes=MODES3)
    # the reference loop's last iteration used the c0 of the 49th step for `alloc` and printed the 50th c0
    fob = float(c0[0])
    _show(out, "Rival toy store, monthly", units, fob, 0.0, units * kg_u, units * cbm_u, n_hts=3,
          note=f"(rev $0.75M/yr, AOV ${aov}, 1.3 lb, 9.4 lb/ft3; target landed ${landed_target:.2f})")
    out.append(f"  allocated freight + fees per unit by {best}: ${float(alloc[0]):.2f}; FCL freight lower bound alone "
               f"${FEU/units:.2f}/unit")
    out.append("\n=== Cheapest mode by batch weight (dense: 192 kg/CBM, $20 FOB/kg, like phone cases; bulky: 53 kg/CBM, "
               "$15 FOB/kg, like plush; tariff 12.8%) ===")
    for dens, label, val_per_kg in ((192, "dense", 20.0), (53, "bulky", 15.0)):
        kgs = (10, 25, 50, 75, 100, 150, 200, 300, 500, 1000)
        g = L.mode_grid(kgs, [dens], val_per_kg, 0.128, modes=MODES3)[:, 0]
        # cross-check the batched grid against the line-level cheapest_mode
        for kg, mg in zip(kgs, g):
            md, _ = L.cheapest_mode([dict(qty=1, unit_price=val_per_kg * kg, kg_unit=kg, cbm_unit=kg / dens, hts='x',
                                          duty_rate=0.128)], modes=MODES3)
            assert md == mg
        out.append(f"  {label:6s} " + "  ".join(f"{kg}kg:{m}" for kg, m in zip(kgs, g)))
    out.append("\n  transitions of the cheapest mode by density (kg/CBM), 5 kg steps, FOB $15/kg, tariff 12.8%:")
    kgs = np.arange(5, 1001, 5)
    for dens in (30, 53, 100, 150, 192, 300):
        g = L.mode_grid(kgs, [dens], 15.0, 0.128, modes=MODES3)[:, 0]
        trans, prev = [], None
        for kg, best in zip(kgs, g):
            if best != prev:
                trans.append(f"from {kg}kg ({kg/dens:.2f} CBM): {best}")
                prev = best
        out.append(f"    {dens:>3} kg/CBM  " + "; ".join(trans))
    out.append("  air is cheapest only in a narrow band of bulky goods (about 0.35-0.65 CBM, lighter than about 150 kg/CBM); "
               "otherwise it is the fast option above the express cap")
    c = (SPEC['air_fixed'] + air_fee - ex_fee) / (ex_k * FAX * SPEC['express_dim'] - (FAX + SPEC['air_add']) * SPEC['air_dim'])
    out.append(f"  bulky goods (volumetric weight dominates): express cheaper than air below {c:.2f} CBM; express cap 300 kg = "
               f"{300/SPEC['express_dim']:.2f} CBM")
    return "\n".join(out).split("\n")


def test_reproduces_landed_cost_examples_to_the_cent():
    ref = open(ORACLE).read().split("\n")
    cut = next(i for i, ln in enumerate(ref) if ln.startswith("=== Appendix A"))
    ref = ref[:cut]
    while ref and ref[-1] == "":
        ref.pop()
    got = render_examples()
    assert len(got) == len(ref), (len(got), len(ref))
    for i, (a, b) in enumerate(zip(got, ref)):
        assert a == b, 'line %d:\n got %r\n ref %r' % (i + 1, a, b)


# --------------------------------------------------------------------------------------------- rules
def test_informal_formal_threshold_on_aggregated_value():
    # two POs of the same supplier arriving 3 days apart: one entry, value 1,500 + 1,500 > 2,500 -> formal
    lines = [dict(supplier_id=7, po_id=1, arrive_day=10, mode='air'), dict(supplier_id=7, po_id=2, arrive_day=13, mode='air')]
    assert L.form_entries(lines) == [[0, 1]]
    # 8 days apart and different POs: two entries; same PO: one entry whatever the dates
    lines2 = [dict(supplier_id=7, po_id=1, arrive_day=10, mode='air'), dict(supplier_id=7, po_id=2, arrive_day=18, mode='air')]
    assert L.form_entries(lines2) == [[0], [1]]
    lines3 = [dict(supplier_id=7, po_id=1, arrive_day=10, mode='air'), dict(supplier_id=7, po_id=1, arrive_day=40, mode='air')]
    assert L.form_entries(lines3) == [[0, 1]]
    # other supplier: separate entry
    lines4 = [dict(supplier_id=7, po_id=1, arrive_day=10, mode='air'), dict(supplier_id=8, po_id=2, arrive_day=10, mode='air')]
    assert L.form_entries(lines4) == [[0], [1]]
    # anchor window, not chaining: days 0, 5, 10 -> {0, 5} and {10}
    lines5 = [dict(supplier_id=1, po_id=i, arrive_day=d, mode='lcl') for i, d in enumerate((0, 5, 10))]
    assert L.form_entries(lines5) == [[0, 1], [2]]
    # landed_cost: one supplier, 2 lines of $1,500 -> one formal entry
    ln = [dict(qty=1500, unit_price=1.0, kg_unit=0.01, cbm_unit=0.0001, hts='a', duty_rate=0.1, supplier_id=1, po_id=1),
          dict(qty=1500, unit_price=1.0, kg_unit=0.01, cbm_unit=0.0001, hts='a', duty_rate=0.1, supplier_id=1, po_id=2)]
    r = L.landed_cost(ln, 'air')
    assert len(r['entries']) == 1 and r['entries'][0]['entry'] == 'formal'
    # audit S1: two suppliers of $1,500 in ONE booking are ONE (formal) entry (s9.3 "合成一票，不论供应商"); as two
    # bookings (shipment ids) they are two informal entries
    ln[1]['supplier_id'] = 2
    r2 = L.landed_cost(ln, 'air')
    assert [e['entry'] for e in r2['entries']] == ['formal']
    r3 = L.landed_cost([dict(x, shipment_id=k) for k, x in enumerate(ln)], 'air')
    assert [e['entry'] for e in r3['entries']] == ['informal', 'informal']
    # boundary: exactly $2,500 is informal
    assert L.customs_fees('express', 2500.0, 0.0)[2] == 'informal'
    assert L.customs_fees('express', 2500.01, 0.0)[2] == 'formal'


def test_express_300kg_cap_aggregated():
    assert L.freight('express', 300.0, 0.1) is not None
    assert L.freight('express', 300.01, 0.1) is None
    assert L.freight('express', 10.0, 1.51) is None              # volumetric 302 kg
    # same supplier, two POs of 200 kg within 7 days: one entry of 400 kg -> express refused
    ln = [dict(qty=200, unit_price=1.0, kg_unit=1.0, cbm_unit=0.001, hts='a', duty_rate=0.0, supplier_id=1, po_id=1),
          dict(qty=200, unit_price=1.0, kg_unit=1.0, cbm_unit=0.001, hts='a', duty_rate=0.0, supplier_id=1, po_id=2,
               arrive_day=5)]
    assert L.landed_cost(ln, 'express')['refused']
    md, r = L.cheapest_mode(ln)
    assert md != 'express' and not r['refused']
    # audit S1: two suppliers of 200 kg in one booking are one 400 kg entry -> refused; two bookings -> accepted
    ln[1]['supplier_id'] = 2
    assert L.landed_cost(ln, 'express')['refused']
    assert not L.landed_cost([dict(x, shipment_id=k) for k, x in enumerate(ln)], 'express')['refused']


def test_consolidated_booking_is_one_entry_and_d45_joins():
    """audit S1: a booking carrying POs of several suppliers is ONE customs entry; D45 only joins a later booking of a
    shared supplier within 7 days of the entry's anchor (or the same PO); entries from an earlier call keep their
    grouping; a booking that links two open entries merges them; no chaining beyond the anchor window."""
    def ln(sid, po, day, sh, mode='lcl', **kw):
        return dict(supplier_id=sid, po_id=po, arrive_day=day, shipment_id=sh, mode=mode, **kw)
    # one LCL booking with 12 suppliers -> one entry; per (supplier, mode) it was 12
    assert L.form_entries([ln(s, s, 10, 1) for s in range(12)]) == [list(range(12))]
    # a later booking of supplier 3 within 7 days joins it; of supplier 99 does not; supplier 3 after 8 days does not
    lines = [ln(s, s, 10, 1) for s in range(3)] + [ln(2, 50, 15, 2), ln(99, 51, 12, 3), ln(1, 52, 18, 4)]
    assert L.form_entries(lines) == [[0, 1, 2, 3], [4], [5]]
    # other mode never joins
    assert L.form_entries([ln(1, 1, 10, 1), ln(1, 2, 11, 2, mode='air')]) == [[0], [1]]
    # anchor window, not chaining: weekly bookings of one supplier on days 0, 5, 10 -> {0, 5}, {10}
    assert L.form_entries([ln(7, i, d, i) for i, d in enumerate((0, 5, 10))]) == [[0, 1], [2]]
    # seeded entries (lines with an entry id from an earlier call) are kept and joined, never split or re-anchored
    seeded = [ln(1, 1, 10, 1, entry='e1'), ln(2, 2, 10, 1, entry='e1'), ln(3, 3, 9, 2, entry='e2')]
    assert L.form_entries(seeded + [ln(2, 9, 14, 7)]) == [[0, 1, 3], [2]]
    # a booking carrying suppliers of two open entries merges them (anchor = the earliest, day 9)
    out = L.form_entries(seeded + [ln(1, 9, 14, 7), ln(3, 10, 14, 7)])
    assert out == [[0, 1, 2, 3, 4]]
    assert L.form_entries(seeded + [ln(1, 9, 14, 7), ln(3, 10, 14, 7), ln(1, 11, 17, 8)]) == [[0, 1, 2, 3, 4], [5]]
    # landed cost of the consolidated 12-supplier LCL booking: one set of per-entry fees (s9.1 20-template example)
    lines = [dict(qty=300, unit_price=3.0, kg_unit=0.2, cbm_unit=0.0015, hts='9503', duty_rate=0.0, supplier_id=s,
                  po_id=s) for s in range(12)]
    r = L.landed_cost(lines, 'lcl')
    one = L.customs_fees('lcl', 12 * 900.0, 0.0, n_hts=1)[0]
    assert len(r['entries']) == 1 and abs(r['customs'] - one) < 1e-9
    split = L.landed_cost([dict(x, shipment_id=k) for k, x in enumerate(lines)], 'lcl')
    assert abs(split['customs'] - 12 * L.customs_fees('lcl', 900.0, 0.0)[0]) < 1e-9 and split['customs'] > 8 * one


def test_customs_details():
    # > 3 HTS codes: +$15 each
    t3 = L.customs_fees('air', 1000, 0, n_hts=3)[0]
    t5 = L.customs_fees('air', 1000, 0, n_hts=5)[0]
    assert abs(t5 - t3 - 30.0) < 1e-9
    # continuous bond: no per-entry premium
    s = L.customs_fees('lcl', 5000, 500)
    c = L.customs_fees('lcl', 5000, 500, bond='continuous')
    assert abs(s[0] - c[0] - s[1]['bond']) < 1e-9 and 'bond' not in c[1]
    # FCL uses the ocean rules
    assert L.customs_fees('fcl', 5000, 500) == L.customs_fees('lcl', 5000, 500)
    # MPF clip
    assert L.customs_fees('air', 1e6, 0)[1]['MPF'] == SPEC['mpf_formal'][2]


def test_fcl_and_transit():
    assert L.freight('fcl', 1000, 10.0) == SPEC['fbx_feu'] + INVENTED['fcl_drayage']
    assert L.freight('fcl', 1000, 70.0) == 2 * SPEC['fbx_feu'] + INVENTED['fcl_drayage']
    assert L.transit_days_range('fcl') == (SPEC['L_door'] + 3, SPEC['L_door'] + 7)
    assert L.transit_days_range('express') == (3, 7) and L.transit_days_range('lcl') == (40, 55)


def test_r69_grid_every_mode_wins_and_air_shock_comoves():
    kg = np.array([5, 20, 40, 60, 100, 300, 1000, 3000, 6000])
    dens = np.array([30, 53, 100, 192, 300])
    g = L.mode_grid(kg, dens, 15.0, 0.128)
    assert set(g.ravel()) == set(L.MODES)
    # an air-freight shock (FAX x 2.5) multiplies express and air freight exactly by the same factor
    for k, cb in ((25.0, 0.1), (120.0, 0.9)):
        assert abs(L.freight('express', k, cb, fax=FAX * 2.5) / L.freight('express', k, cb) - 2.5) < 1e-12
        fa0 = L.freight('air', k, cb) - SPEC['air_fixed']
        fa1 = L.freight('air', k, cb, fax=FAX * 2.5) - SPEC['air_fixed']
        assert abs(fa1 / fa0 - (FAX * 2.5 + 1) / (FAX + 1)) < 1e-12
    # under the shock the cheapest mode moves away from air / express somewhere
    g2 = L.mode_grid(kg, dens, 15.0, 0.128, rates=dict(fax=FAX * 2.5))
    assert (g2 != g).any()


def test_reference_landed_cost_and_inversion():
    rng = np.random.default_rng(3)
    n = 30
    kg_u = rng.uniform(0.1, 1.0, n)
    cbm_u = kg_u / rng.uniform(80, 250, n)
    qty = rng.uniform(20, 200, n)
    m = rng.uniform(4, 20, n)
    duty = rng.choice([0.0, 0.128, 0.24], n)
    hts = ['h%d' % (i % 5) for i in range(n)]
    c0, alloc, mode = L.invert_c0_shipment(m, kg_u, cbm_u, qty, duty, hts, iters=60)
    pu, al = L.reference_landed_cost(kg_u, cbm_u, qty, c0, duty, hts, {})
    assert np.allclose(pu, m, atol=1e-9)
    assert np.allclose(L.invert_c0(m, al, duty), c0, atol=1e-9)
    # equals landed_cost of the same shipment at the same mode (one supplier, one entry)
    lines = [dict(qty=qty[i], unit_price=c0[i], kg_unit=kg_u[i], cbm_unit=cbm_u[i], hts=hts[i], duty_rate=duty[i])
             for i in range(n)]
    md, r = L.cheapest_mode(lines)
    assert md == mode and np.allclose(r['per_unit'], pu, atol=1e-9)
    # reserve template added alone to a base shipment
    base = dict(kg=float((qty * kg_u).sum()), cbm=float((qty * cbm_u).sum()), value=float((qty * c0).sum()),
                duty=float((qty * c0 * duty).sum()), hts=set(hts))
    mj = np.array([5.0, 12.0])
    c0j, alj = L.invert_c0_added(base, mj, np.array([0.3, 0.8]), np.array([0.002, 0.01]), np.array([40, 10]),
                                 np.array([0.0, 0.3]), ['h0', 'new'], iters=60)
    for i in range(2):
        q = [40, 10][i]
        ln = lines + [dict(qty=q, unit_price=c0j[i], kg_unit=[0.3, 0.8][i], cbm_unit=[0.002, 0.01][i],
                           hts=['h0', 'new'][i], duty_rate=[0.0, 0.3][i])]
        _, rr = L.cheapest_mode(ln)
        assert abs(rr['per_unit'][-1] - mj[i]) < 1e-8


def test_postage_functions():
    w = np.array([0.2, 0.9, 3.0, 2.0])
    vol = np.array([50.0, 300.0, 1000.0, 2500.0])        # the last one above 1,728 in^3 -> dimensional weight
    zones = np.array(INVENTED['zone_by_region'])
    full = C.postage(w, vol, zones, '2023-07-09', 166.0)
    for g in range(4):
        assert np.allclose(L.outbound_postage(w, vol, np.full(4, g), '2023-07-09', 166.0), full[:, g])
    assert np.allclose(L.population_postage(w, vol, '2023-07-09', 166.0), full @ np.array(SPEC['w_region']))
    # dimensional rule: 2,500 / 139 = 18.0 lb billable under the new divisor
    assert C.billable_lb(2.0, 2500.0, 139.0) == pytest.approx(2500.0 / 139.0)
    assert L.fastest_transit(0) == INVENTED['transit'][INVENTED['zone_by_region'][0] - 1][0]
    assert list(L.fastest_transit(np.arange(4))) == [INVENTED['transit'][z - 1][0] for z in INVENTED['zone_by_region']]


def test_threepl_quotes():
    q = L.threepl_quotes(5)
    assert len(q) == 3 and q == L.threepl_quotes(5) and q != L.threepl_quotes(6)
    sv = SPEC['threepl_survey']
    for d in q:
        assert set(d) == set(sv)
        for k, v in d.items():
            if k == 'setup' and v == 0.0:
                continue
            assert 0.3 * sv[k] < v < 3.0 * sv[k]
    # setup zero share ~ 0.45 and log-sd ~ 0.2 over many worlds
    zs, lz = [], []
    for s in range(400):
        for d in L.threepl_quotes(s):
            zs.append(d['setup'] == 0.0)
            lz.append(math.log(d['pick_order'] / sv['pick_order']))
    assert abs(np.mean(zs) - 0.45) < 0.05 and abs(np.std(lz) - 0.2) < 0.02


# --------------------------------------------------------------------------------------------- cost paths
class StubPaths(P.Paths):
    """local stand-in for WP1's Paths (build_paths not implemented yet): CPI trend, freight AR(1) noise, tariffs."""

    def __init__(self, world_seed, d0, d1, fax_mult=None, tariff_add=None):
        super().__init__(world_seed=world_seed, d0=d0, d1=d1, days=np.arange(d0, d1))
        n = d1 - d0
        rng = np.random.default_rng(world_seed + 77)
        e = C._lfilter_ar1(0.99, rng.normal(0, 0.01, n))
        self.s = dict(fax=SPEC['FAX'] * np.exp(e) * (fax_mult if fax_mult is not None else 1.0),
                      lcl=SPEC['lcl_rate'] * np.exp(e), fbx=SPEC['fbx_feu'] * np.exp(e), fob_index=np.ones(n),
                      cpi=1.025 ** (np.arange(d0, d1) / 365.0))
        self.tariff_add = tariff_add or {}

    def ix(self, t):
        return int(np.clip(t - self.d0, 0, self.d1 - self.d0 - 1))

    def tariff(self, hts, duty0, t):
        add = self.tariff_add.get('*', (10 ** 9, 0.0))
        return duty0 + (add[1] if t >= add[0] else 0.0)


def _first_of_months(d0, d1):
    starts = np.r_[0, np.cumsum(C.MONTH_DAYS)[:-1]]
    return [t for t in range(d0, d1) if (t % 365) in set(starts.tolist())]


def _calibrated_fake(seed=0):
    w = tiny_world(seed)
    for c in CATS:
        it = w.cats[c].items
        it.c0[:] = it.m / (1 + it.duty0) * 0.8
    return w


def test_cost_paths_equal_reference_landed_cost(monkeypatch):
    monkeypatch.setattr(C, 'first_of_months', _first_of_months)
    w = _calibrated_fake()
    pth = StubPaths(w.seed, -91, 400, tariff_add={'*': (200, 0.2)})
    cp = L.cost_paths(w, pth, -91, 400)
    for c in CATS:
        cw = w.cats[c]
        it, sh = cw.items, cw.shops
        ms, cD = cp[c]['month_start'], cp[c]['cD']
        assert list(ms) == _first_of_months(-91, 400) and cD.shape == (len(ms), it.n)
        assert np.all(np.isfinite(cD)) and np.all(cD > 0)
        kg_u, cbm_u = it.weight_lb * L.LB_KG, it.vol_in3 * L.IN3_CBM
        sm = L._median_rival(sh)
        for mi, t in enumerate(ms):
            i = pth.ix(t)
            rates = dict(fax=pth.s['fax'][i], lcl=pth.s['lcl'][i], fbx=pth.s['fbx'][i])
            tar = np.array([pth.tariff(h, d, t) for h, d in zip(it.hts, it.duty0)])
            for s in range(1, sh.S):
                js = np.flatnonzero(it.owner == s)
                pu, _ = L.reference_landed_cost(kg_u[js], cbm_u[js], 30 * it.units_ref[js], it.c0[js], tar[js],
                                                [it.hts[j] for j in js], rates)
                assert np.allclose(cD[mi, js], pu, rtol=1e-12)
            # reserve template added alone to the median rival's shipment
            js = np.flatnonzero(it.owner == sm)
            for j in np.flatnonzero(it.owner == -1)[:3]:
                jj = np.r_[js, j]
                pu, _ = L.reference_landed_cost(kg_u[jj], cbm_u[jj], 30 * it.units_ref[jj], it.c0[jj], tar[jj],
                                                [it.hts[x] for x in jj], rates)
                assert abs(cD[mi, j] - pu[-1]) < 1e-9 * pu[-1]
    # tariff step (+20 points from day 200) against the no-shock twin: identical before, >= +0.2 c0 after (the bond
    # premium also rises with the duty, never falls)
    cp0 = L.cost_paths(w, StubPaths(w.seed, -91, 400), -91, 400)
    for c in CATS:
        it = w.cats[c].items
        ms = cp[c]['month_start']
        d = cp[c]['cD'] - cp0[c]['cD']
        assert np.all(d[ms < 200] == 0.0)
        assert np.all(d[ms >= 200] >= 0.2 * it.c0[None, :] - 1e-9)
        assert np.all(d[ms >= 200] <= 0.2 * it.c0[None, :] + 0.02 * cp0[c]['cD'][ms >= 200])


def test_invert_and_trivial():
    assert np.allclose(L.invert_c0([10.0, 5.0], [2.0, 1.0], [0.25, 0.0]), [6.4, 4.0])
