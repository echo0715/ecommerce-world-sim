"""sim05.logistics -- pure pricing functions for inbound freight, customs, landed cost, outbound postage and 3PL quotes
(owner WP2).  No state; used by catalogue / calibrate (c0 inversion, c_D,j(t)), procurement (runtime costs), fulfilment
(postage), policies (baseline landed-cost rules) and tools (freight quotes).

Reference implementation for express / air / LCL and customs: checks/v05_landed_cost_examples.py (its output file is the
unit-test oracle).  Units here: kg and CBM for freight (1 lb = 0.45359237 kg, 1 in^3 = 1.6387064e-5 CBM), $.

Modes (s9.1): express max(kg, 200 CBM) x 1.3 FAX, not above 300 kg (aggregated, D45), 3-7 days door to door;
air (FAX + 1) x max(45, kg, 167 CBM) + $150, 8-12 days; LCL 630 x max(1, CBM) + 100 + 200, 40-55 days door;
FCL FBX x ceil(CBM / 66.5) + $300 drayage (INVENTED), L_door + inland 3-7 days.
Customs per entry: informal (aggregated value <= $2,500) MPF $2.77, broker express 30 / air 130 / ocean 150; formal MPF
clip(0.3464 %, 34.58, 670.86), broker 130 / 130 / 150, handling $25; ocean entries always: ISF $50, HMF 0.125 %, handling
$25 and bond; > 3 HTS codes +$15 each; single bond max(54.17, 0.4917 % x (value + duty (+10,000 ocean))) or continuous
($442 / yr, chosen by the agent).

Implementation notes (WP2):
* Every fee formula exists once, in the vectorised cores `_freight_vec` / `_customs_vec` (arrays of shipments / entries);
  the scalar public functions call them, so scalar and batched results agree bit for bit.  The operation order follows
  the reference script (so the worked examples reproduce to the cent, tests/test_logistics.py).
* `landed_cost` prices ONE shipment (one booking) as one customs entry whatever its suppliers (s9.3, audit S1).
  Aggregation across shipments (a later booking of the same supplier arriving within 7 days, D45) is the caller's job
  (procurement): it calls `form_entries` on the lines of the open entries plus the new lines and `customs_fees` per
  entry.
* c_D,j(t) (`cost_paths`, `reference_landed_cost`) and the c0 inversion helpers (`invert_c0_shipment`,
  `invert_c0_added`) share one batched cheapest-mode core (`shipment_cost`).
"""
import math

import numpy as np

from . import common as C
from .constants import SPEC, INVENTED, CATS

MODULE_INVENTED = {
    'fcl_feu_cbm': (INVENTED['fcl_feu_cbm'], 'architect INVENTED (v04 FEU 2,350 cu ft): CBM per container for ceil(CBM/66.5)'),
    'fcl_drayage': (INVENTED['fcl_drayage'], 'architect INVENTED: s9.1 gives FCL freight (FBX) only; origin + delivery $300'),
    'fcl_customs_as_ocean': ('lcl rules', 's9.1 lists customs per mode for express / air / "ocean"; FCL entries use the '
                                          'ocean broker fee, ISF, HMF, handling and bond like LCL'),
    'express_per_entry_parcels': (True, 's9.1 / D45 "the 300 kg express cap uses the same aggregation": the cap and the '
                                        'express freight are evaluated per customs entry (one entry = one booking, or '
                                        'several bookings joined by D45); air / LCL / FCL freight is charged once per '
                                        'shipment (one booking)'),
    'allocation': ('volume share', 's9.1 says freight and per-shipment fees are allocated by volume share; customs fees of '
                                   'an entry are allocated over that entry\'s lines, freight over all lines of the shipment'),
    'median_rival': ('lower median of Rev_target among active rivals',
                     's9.1 "the rival with the median annual revenue" -- for an even R the lower-middle one'),
    'reserve_qty_fallback': ('custom_moq', 'cost_paths: a template without a finite units_ref (not yet calibrated) is '
                                           'added to the median rival shipment with its custom MOQ as the monthly quantity'),
    'threepl_round_cents': (True, 's10 fee draws (survey mean x LN(0, 0.2^2)) are rounded to the cent as quoted prices'),
    'threepl_setup_only_zero': (True, 's10 "55 % charge a setup fee": only the setup fee can be zero; the integration fee '
                                      'is always charged'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.1: forwarder quote validity (FCL 2 weeks, LCL to month end, air 7 days) is not priced; freight is computed at the '
    'rates passed in (the booking day\'s, s9.1 "price locked when the goods enter the port" read as the booking day).',
    's9.1: container weight limits and FCL multi-container mixes (20 ft / 40 ft) are not modelled: FCL = whole FEUs.',
    's9.1: the continuous bond ($442/yr) premium itself is a subscription-like cost of the firm (finance); customs_fees '
    'with bond="continuous" only omits the per-entry single-bond premium.',
]
MODULE_SPEC_NOTES = [
    's9.1 / s9.3 / D45 (audit S1, corrected reading): the booking is the primary grouping -- all lines of one shipment '
    'form ONE customs entry whatever their suppliers (s9.3 "同一周里货好的所有渠道 A 订单合成一票，不论供应商…运费和每票费用'
    '按体积份额分到各商品"; the s9.1 c_D reference and its 20-template example price the consolidated shipment as one '
    'entry).  The s9.1 / D45 same-supplier rule ("同一供应商的货，属于同一张采购单或在 7 天内到港的，算一票") is an '
    'anti-splitting rule: it only JOINS a later shipment to an earlier entry of the same mode that holds the same PO, or '
    'shares a supplier and was anchored (its earliest arrival) at most 7 days before (anchor window, not single-linkage '
    'chaining, so a weekly stream does not chain into one giant entry; a block linking several entries merges them).  '
    'The rev-1 reading (one entry per (supplier, mode) inside a consolidated booking) charged every supplier the full '
    'per-entry fees and is withdrawn.  Different modes never share an entry (different carriers file separate entries).',
    's9.1: ocean entries pay handling and the bond even when informal (spec "非正式的海运票也收杂费 $25 和保证金"), as in '
    'checks/v05_landed_cost_examples.py.',
]

MODES = ('express', 'air', 'lcl', 'fcl')
LB_KG = 0.45359237
IN3_CBM = 1.6387064e-5
_OCEAN = {'express': False, 'air': False, 'lcl': True, 'fcl': True}
_BROKER_KEY = {'express': 'express', 'air': 'air', 'lcl': 'ocean', 'fcl': 'ocean'}


def _rates(fax=None, lcl=None, fbx=None):
    return (SPEC['FAX'] if fax is None else float(fax), SPEC['lcl_rate'] if lcl is None else float(lcl),
            SPEC['fbx_feu'] if fbx is None else float(fbx))


# ===================================================================================================== vectorised cores
def _freight_vec(mode, kg, cbm, fax, lcl, fbx):
    """freight [$] of shipments (arrays broadcast); inf where the mode refuses the shipment (express above 300 kg)."""
    kg = np.asarray(kg, dtype=np.float64)
    cbm = np.asarray(cbm, dtype=np.float64)
    if mode == 'express':
        ch = np.maximum(kg, cbm * SPEC['express_dim'])
        fr = SPEC['express_mult'] * np.asarray(fax, dtype=np.float64) * ch
        return np.where(ch > SPEC['express_cap_kg'], np.inf, fr)
    if mode == 'air':
        ch = np.maximum(np.maximum(SPEC['air_min_kg'], kg), cbm * SPEC['air_dim'])
        return (np.asarray(fax, dtype=np.float64) + SPEC['air_add']) * ch + SPEC['air_fixed']
    if mode == 'lcl':
        return np.asarray(lcl, dtype=np.float64) * np.maximum(1.0, cbm) + SPEC['lcl_origin'] + SPEC['lcl_dest']
    if mode == 'fcl':
        n = np.maximum(1.0, np.ceil(cbm / INVENTED['fcl_feu_cbm'] - 1e-12))
        return np.asarray(fbx, dtype=np.float64) * n + INVENTED['fcl_drayage']
    raise ValueError('unknown mode %r' % (mode,))


def _customs_vec(mode, value, duty, n_hts=1, bond='single', parts=False):
    """customs-side fees of entries (arrays broadcast).  parts=True also returns the ordered breakdown arrays."""
    value = np.asarray(value, dtype=np.float64)
    duty = np.asarray(duty, dtype=np.float64)
    n_hts = np.asarray(n_hts)
    ocean = _OCEAN[mode]
    bk = _BROKER_KEY[mode]
    formal = value > SPEC['informal_max']
    lo, hi = SPEC['mpf_formal'][1], SPEC['mpf_formal'][2]
    mpf = np.where(formal, np.minimum(np.maximum(SPEC['mpf_formal'][0] * value, lo), hi), SPEC['mpf_informal'])
    broker = np.where(formal, SPEC['broker_formal'][bk], SPEC['broker_informal'][bk])
    extra = np.where(n_hts > SPEC['free_hts'], SPEC['extra_hts_fee'] * (n_hts - SPEC['free_hts']), 0.0)
    has_hb = formal | ocean
    handling = np.where(has_hb, SPEC['handling_fee'], 0.0)
    if bond == 'single':
        base = value + duty + (SPEC['bond_ocean_add'] if ocean else 0.0)
        bondfee = np.where(has_hb, np.maximum(SPEC['bond_single'][0], SPEC['bond_single'][1] * base), 0.0)
    elif bond == 'continuous':
        bondfee = np.zeros_like(value)
    else:
        raise ValueError('bond must be single or continuous')
    isf = SPEC['isf_fee'] if ocean else 0.0
    hmf = SPEC['hmf_rate'] * value if ocean else np.zeros_like(value)
    # summation order of the reference script: MPF, broker, extra HTS, handling, bond, ISF, HMF
    tot = mpf + broker
    tot = tot + extra
    tot = tot + handling
    tot = tot + bondfee
    tot = tot + isf
    tot = tot + hmf
    if not parts:
        return tot
    return tot, dict(MPF=mpf, broker=broker, extra_hts=extra, handling=handling, bond=bondfee,
                     ISF=np.broadcast_to(isf, np.shape(tot)), HMF=hmf, formal=formal)


def shipment_cost(kg, cbm, value, duty, n_hts=1, modes=MODES, fax=None, lcl=None, fbx=None, bond='single'):
    """batched cheapest mode of single-entry shipments (one supplier / one consolidated rival shipment per element).

    All arrays broadcast.  Returns dict(cost = freight + customs of the cheapest accepted mode, mode_idx (into `modes`),
    by_mode [len(modes), ...] (inf = refused)).  Ties go to the earlier mode in `modes`."""
    fax = np.asarray(SPEC['FAX'] if fax is None else fax, float)
    lcl = np.asarray(SPEC['lcl_rate'] if lcl is None else lcl, float)
    fbx = np.asarray(SPEC['fbx_feu'] if fbx is None else fbx, float)
    rows = []
    for md in modes:
        fr = _freight_vec(md, kg, cbm, fax, lcl, fbx)
        cu = _customs_vec(md, value, duty, n_hts, bond)
        rows.append(fr + cu)
    by = np.stack(np.broadcast_arrays(*rows))
    idx = np.argmin(by, axis=0)
    cost = np.take_along_axis(by, idx[None], axis=0)[0]
    return dict(cost=cost, mode_idx=idx, by_mode=by)


# ===================================================================================================== public scalars
def freight(mode, kg, cbm, fax=None, lcl=None, fbx=None):
    """$ freight of one shipment (None if the mode refuses it, e.g. express above 300 kg).  fax / lcl / fbx: the day's
    rates (default the day-0 SPEC values)."""
    fx, lc, fb = _rates(fax, lcl, fbx)
    v = float(_freight_vec(mode, float(kg), float(cbm), fx, lc, fb))
    return None if not math.isfinite(v) else v


def transit_days_range(mode, L_door=None):
    """(lo, hi) door-to-door days of a mode (FCL: L_door + inland 3-7)."""
    if mode == 'express':
        return tuple(SPEC['express_days'])
    if mode == 'air':
        return tuple(SPEC['air_days'])
    if mode == 'lcl':
        return tuple(SPEC['lcl_door_days'])
    if mode == 'fcl':
        ld = SPEC['L_door'] if L_door is None else float(L_door)
        return (ld + SPEC['inland_days'][0], ld + SPEC['inland_days'][1])
    raise ValueError('unknown mode %r' % (mode,))


def customs_fees(mode, value, duty_amount, n_hts=1, bond='single'):
    """(total $, breakdown dict, 'informal'|'formal') for one entry (s9.1).  value = aggregated goods value of the entry;
    bond 'continuous' -> no per-entry bond premium."""
    tot, p = _customs_vec(mode, float(value), float(duty_amount), int(n_hts), bond, parts=True)
    formal = bool(p['formal'])
    b = dict(MPF=float(p['MPF']), broker=float(p['broker']))
    if n_hts > SPEC['free_hts']:
        b['extra_hts'] = float(p['extra_hts'])
    if formal or _OCEAN[mode]:
        b['handling'] = float(p['handling'])
        if bond == 'single':
            b['bond'] = float(p['bond'])
    if _OCEAN[mode]:
        b['ISF'] = float(p['ISF'])
        b['HMF'] = float(p['HMF'])
    return float(tot), b, ('formal' if formal else 'informal')


def form_entries(lines, aggregate_days=7):
    """s9.1 / s9.3 / D45 customs entries: lines = [dict(supplier_id, po_id, arrive_day, mode, value, kg, cbm, hts,
    duty_rate; optional shipment_id, entry)] -> list of entries (sorted lists of line indices, ordered by first index).

    Reading (SPEC_NOTES, audit S1):
    * a block is the lines of one shipment (same shipment_id and mode): one booking is ONE entry whatever its suppliers
      (s9.3 "合成一票，不论供应商", and the c_D reference of s9.1, which prices the whole consolidated shipment as one
      entry); a line without shipment_id forms a block with the other lines of its PO (same supplier, po_id), else alone;
    * lines carrying an `entry` key (an entry formed by an earlier call) start as that entry and are never split;
    * blocks are taken by (earliest arrival, first index).  A block joins every entry of the same mode that holds one of
      its POs or shipments, or shares a supplier with it and whose anchor (earliest arrival) is within `aggregate_days`
      of the block's arrival (D45 "同一供应商…属于同一张采购单或在 7 天内到港的，算一票"); several such entries merge
      into one (anchor = the earliest).  Otherwise the block opens a new entry anchored at its arrival.  The anchor window
      (not pairwise single linkage) keeps a weekly stream of one supplier from chaining into one giant entry.
    Without shipment ids every block has one supplier and this is the per-(supplier, mode) anchor-window rule.
    Missing keys: supplier_id 0, po_id = own index, arrive_day 0, mode None."""
    W = float(aggregate_days)
    arr = [float(ln.get('arrive_day', 0)) for ln in lines]
    mode = [str(ln.get('mode', None)) for ln in lines]
    sup = [ln.get('supplier_id', 0) for ln in lines]
    pok = [(sup[i], ln.get('po_id', ('line', i))) for i, ln in enumerate(lines)]
    shp = [ln.get('shipment_id', None) for ln in lines]
    ents = []                                   # dict(idx, anchor, mode, sup, po, sh); None once merged away
    seeds, blocks = {}, {}
    for i, ln in enumerate(lines):
        e = ln.get('entry', None)
        if e is not None:
            seeds.setdefault(e, []).append(i)
        elif shp[i] is not None:
            blocks.setdefault(('s', shp[i], mode[i]), []).append(i)
        else:
            blocks.setdefault(('p', pok[i], mode[i]), []).append(i)

    def _info(idx):
        return dict(idx=list(idx), anchor=min(arr[i] for i in idx), mode=mode[idx[0]],
                    sup=set(sup[i] for i in idx), po=set(pok[i] for i in idx),
                    sh=set(shp[i] for i in idx if shp[i] is not None))
    for k in sorted(seeds, key=lambda k: min(seeds[k])):
        ents.append(_info(seeds[k]))
    for b in sorted(blocks.values(), key=lambda b: (min(arr[i] for i in b), min(b))):
        x = _info(b)
        hit = [k for k, e in enumerate(ents) if e is not None and e['mode'] == x['mode']
               and ((e['po'] & x['po']) or (e['sh'] & x['sh'])
                    or ((e['sup'] & x['sup']) and abs(x['anchor'] - e['anchor']) <= W))]
        if not hit:
            ents.append(x)
            continue
        tgt = ents[hit[0]]
        for k in hit[1:]:
            e = ents[k]
            tgt['idx'] += e['idx']
            tgt['anchor'] = min(tgt['anchor'], e['anchor'])
            for f in ('sup', 'po', 'sh'):
                tgt[f] |= e[f]
            ents[k] = None
        tgt['idx'] += x['idx']
        tgt['anchor'] = min(tgt['anchor'], x['anchor'])
        for f in ('sup', 'po', 'sh'):
            tgt[f] |= x[f]
    out = [sorted(e['idx']) for e in ents if e is not None]
    out.sort(key=lambda e: e[0])
    return out


def landed_cost(lines, mode, fax=None, lcl=None, fbx=None, bond='single', tariff_fn=None):
    """Landed cost of one shipment of several lines with one mode: unit price x qty x (1 + tariff) + freight and customs
    allocated by volume share (s9.1, s9.3 consolidation).  lines: [dict(j, qty, unit_price, kg_unit, cbm_unit, hts,
    duty_rate, supplier_id)].  Returns dict(total, per_unit [len(lines)], freight, customs, entries, refused).

    The lines are ONE booking, so they form ONE customs entry whatever their suppliers (s9.3, audit S1); optional line
    keys shipment_id (lines of several bookings: entries by form_entries / D45), po_id, arrive_day.  tariff_fn(line) ->
    tariff rate overrides duty_rate (e.g. paths.tariff on the entry day).  Refused shipments (express entry above 300 kg
    chargeable) return refused=True, total=inf and per_unit nan."""
    fx, lc, fb = _rates(fax, lcl, fbx)
    n = len(lines)
    qty = np.array([float(ln['qty']) for ln in lines])
    up = np.array([float(ln['unit_price']) for ln in lines])
    tar = np.array([float(tariff_fn(ln)) if tariff_fn is not None else float(ln.get('duty_rate', 0.0)) for ln in lines])
    kg = qty * np.array([float(ln['kg_unit']) for ln in lines])
    cbm = qty * np.array([float(ln['cbm_unit']) for ln in lines])
    val = qty * up
    duty = val * tar
    ent_lines = [dict(supplier_id=ln.get('supplier_id', 0), po_id=ln.get('po_id', ('line', i)),
                      arrive_day=ln.get('arrive_day', 0), mode=mode, shipment_id=ln.get('shipment_id', 0))
                 for i, ln in enumerate(lines)]
    entries = form_entries(ent_lines)
    ent_out, cust_alloc = [], np.zeros(n)
    refused = False
    fr_express = 0.0
    customs_total = 0.0
    for e in entries:
        ev, ed = float(val[e].sum()), float(duty[e].sum())
        ek, ec = float(kg[e].sum()), float(cbm[e].sum())
        nh = len(set(str(lines[i].get('hts', '')) for i in e))
        if mode == 'express':
            f_e = float(_freight_vec('express', ek, ec, fx, lc, fb))
            if not math.isfinite(f_e):
                refused = True
            fr_express += f_e
        tot, b, et = customs_fees(mode, ev, ed, nh, bond)
        customs_total += tot
        w = cbm[e] / ec if ec > 0 else val[e] / max(ev, 1e-300)
        cust_alloc[e] += tot * w
        ent_out.append(dict(lines=list(e), value=ev, duty=ed, kg=ek, cbm=ec, n_hts=nh, customs=tot, entry=et,
                            breakdown=b))
    if mode == 'express':
        fr = fr_express
    else:
        fr = float(_freight_vec(mode, float(kg.sum()), float(cbm.sum()), fx, lc, fb))
    if refused or not math.isfinite(fr):
        return dict(total=math.inf, per_unit=np.full(n, np.nan), freight=None, customs=customs_total, entries=ent_out,
                    refused=True, mode=mode)
    tc = float(cbm.sum())
    wf = cbm / tc if tc > 0 else val / max(float(val.sum()), 1e-300)
    alloc = fr * wf + cust_alloc
    with np.errstate(divide='ignore', invalid='ignore'):
        per_unit = np.where(qty > 0, up * (1.0 + tar) + alloc / qty, np.nan)
    total = float(val.sum()) + float(duty.sum()) + fr + customs_total
    return dict(total=total, per_unit=per_unit, freight=fr, customs=customs_total, entries=ent_out, refused=False,
                mode=mode, value=float(val.sum()), duty=float(duty.sum()), alloc=alloc)


def cheapest_mode(lines, modes=MODES, **rates):
    """(mode, landed_cost result) with the lowest total among the modes that accept the shipment."""
    best = None
    for md in modes:
        r = landed_cost(lines, md, **rates)
        if r['refused']:
            continue
        if best is None or r['total'] < best[1]['total']:
            best = (md, r)
    if best is None:
        return None, None
    return best


def reference_landed_cost(items_kg, items_cbm, qty, unit_price, duty, hts, rates, modes=MODES, full=False):
    """s9.1 / D16 c_D,j(t): one rival's monthly consolidated shipment (all its items, `qty` = 30-day calibration-state
    units; unit price at the tier of q_r,j = max(custom MOQ, 30-day units), D71) at the cheapest mode, freight and fees
    allocated by volume share.  Returns per-unit landed cost [n_items] and the
    per-unit allocated freight + fees (used to invert c0_j).

    items_kg, items_cbm: PER UNIT (kg, CBM); qty [n] units in the month; unit_price [n] FOB $; duty [n] tariff rates of
    the entry day; hts [n] codes (distinct codes count for the > 3 HTS fee); rates dict(fax, lcl, fbx, bond).  The whole
    shipment is one entry (one rival = one supplier side).  The per-unit allocation of an item is (freight + fees) x
    its unit volume / shipment volume, so it is defined for qty 0 too.  full=True returns a dict with mode and totals."""
    kg_u = np.asarray(items_kg, float)
    cbm_u = np.asarray(items_cbm, float)
    q = np.asarray(qty, float)
    up = np.asarray(unit_price, float)
    du = np.asarray(duty, float)
    rates = dict(rates or {})
    kg, cbm = float((q * kg_u).sum()), float((q * cbm_u).sum())
    value = float((q * up).sum())
    dty = float((q * up * du).sum())
    nh = len(set(str(h) for h in hts))
    r = shipment_cost(kg, cbm, value, dty, nh, modes=modes, fax=rates.get('fax'), lcl=rates.get('lcl'),
                      fbx=rates.get('fbx'), bond=rates.get('bond', 'single'))
    cost = float(r['cost'])
    alloc = cost * cbm_u / cbm if cbm > 0 else np.zeros_like(cbm_u)
    per_unit = up * (1.0 + du) + alloc
    if full:
        return dict(per_unit=per_unit, alloc=alloc, mode=modes[int(r['mode_idx'])], fees=cost, kg=kg, cbm=cbm,
                    value=value, duty=dty, n_hts=nh)
    return per_unit, alloc


def invert_c0(m, alloc_per_unit, duty):
    """s11.1 step 5: c0_j = (m_j - alloc_j) / (1 + duty0_j)."""
    return (np.asarray(m, float) - np.asarray(alloc_per_unit, float)) / (1.0 + np.asarray(duty, float))


def invert_c0_shipment(m, kg_unit, cbm_unit, qty, duty, hts, rates=None, iters=50, modes=MODES):
    """helper for calibrate.solve_c0 (s11.1 step 5): c0 of ONE rival's monthly shipment so that its cheapest-mode
    landed unit cost equals m_j for every item; the customs fees depend on the goods value, so the inversion is the
    fixed point c0 = (m - alloc(c0)) / (1 + duty) (iterated `iters` times, as checks/v05_landed_cost_examples.py does).
    Returns (c0 [n], alloc [n], mode)."""
    m = np.asarray(m, float)
    du = np.asarray(duty, float)
    c0 = m / (1.0 + du)
    res = None
    for _ in range(int(iters)):
        res = reference_landed_cost(kg_unit, cbm_unit, qty, c0, du, hts, rates or {}, modes=modes, full=True)
        c0 = invert_c0(m, res['alloc'], du)
    return c0, res['alloc'], res['mode']


def invert_c0_added(base, m, kg_unit, cbm_unit, qty, duty, hts, rates=None, iters=50, modes=MODES):
    """helper for calibrate.solve_c0, reserve templates (s9.1): each template j is added ALONE to the median rival's
    monthly shipment `base` = dict(kg, cbm, value, duty, hts (set or list of codes)) with qty_j units; c0_j solves
    c0 = (m - alloc(c0)) / (1 + duty), vectorised over templates.  Returns (c0 [n], alloc [n])."""
    m = np.asarray(m, float)
    du = np.asarray(duty, float)
    kg_u, cbm_u, q = np.asarray(kg_unit, float), np.asarray(cbm_unit, float), np.asarray(qty, float)
    base_hts = set(str(h) for h in base.get('hts', ()))
    nh = len(base_hts) + np.array([0 if str(h) in base_hts else 1 for h in hts])
    rates = dict(rates or {})
    c0 = m / (1.0 + du)
    alloc = np.zeros_like(m)
    for _ in range(int(iters)):
        kg = base['kg'] + q * kg_u
        cbm = base['cbm'] + q * cbm_u
        val = base['value'] + q * c0
        dty = base['duty'] + q * c0 * du
        r = shipment_cost(kg, cbm, val, dty, nh, modes=modes, fax=rates.get('fax'), lcl=rates.get('lcl'),
                          fbx=rates.get('fbx'), bond=rates.get('bond', 'single'))
        alloc = r['cost'] * cbm_u / cbm
        c0 = invert_c0(m, alloc, du)
    return c0, alloc


def _median_rival(shops):
    riv = [s for s in range(1, shops.S) if shops.kind[s] == 'rival' and np.isfinite(shops.Rev_target[s])]
    if not riv:
        return None
    riv.sort(key=lambda s: (float(shops.Rev_target[s]), s))
    return riv[(len(riv) - 1) // 2]


def cost_paths(world, paths, d0, d1, items_by_cat=None):
    """critique 27: c_D,j(t) of every item of every category on the first day of each calendar month in [d0, d1) (D16,
    constant within the month) for one set of paths (base or shocked), computed ONCE (world.cost_base for the base
    paths; the Sim recomputes it at start only when its paths carry shocks).  Unit price = c0_j x fob_index at the
    tier of q_r,j; quantities = the rivals' 30-day calibration-state units (reserve templates: added to the median
    rival's shipment).  Returns {c: dict(month_start [M], cD [M, n])}.

    Uses common.first_of_months (month starts), paths.s['fax'/'lcl'/'fbx'/'fob_index'] at paths.ix(t) and
    paths.tariff(hts, duty0, t).  Every shop s >= 1 with a positive 30-day quantity ships its own items as one entry;
    reserve templates (owner -1) and items of shops without calibrated units are each added ALONE to the median rival's
    shipment.  items_by_cat {c: index array}: restrict the computation to those items (other columns nan)."""
    ms = np.asarray(C.first_of_months(int(d0), int(d1)), dtype=np.int64)
    M = len(ms)
    ix = [paths.ix(int(t)) for t in ms]
    fax = np.array([paths.s['fax'][i] for i in ix], float)
    lcl = np.array([paths.s['lcl'][i] for i in ix], float)
    fbx = np.array([paths.s['fbx'][i] for i in ix], float)
    fob = np.array([paths.s['fob_index'][i] for i in ix], float) if 'fob_index' in paths.s else np.ones(M)
    out = {}
    for c in CATS:
        if c not in world.cats:
            continue
        cw = world.cats[c]
        it, sh = cw.items, cw.shops
        n = it.n
        sel = np.ones(n, bool)
        if items_by_cat is not None and c in items_by_cat:
            sel = np.zeros(n, bool)
            sel[np.asarray(items_by_cat[c], int)] = True
        kg_u = np.asarray(it.weight_lb, float) * LB_KG
        cbm_u = np.asarray(it.vol_in3, float) * IN3_CBM
        c0 = np.asarray(it.c0, float)
        units = np.asarray(it.units_ref, float)
        q30 = np.where(np.isfinite(units), 30.0 * units, np.nan)
        # CD2 (round 5): rival shipments carry the calibration-state sales of calibrate.solve_c0 (items.q_ship: 30 x
        # units_ref inside the K_vis window, 0 outside); reserve templates / entrants keep 30 x their template units
        qs = getattr(it, 'q_ship', None)
        q_ship = q30 if qs is None else np.where(np.isfinite(np.asarray(qs, float)), np.asarray(qs, float), np.nan)
        # tariff per (hts, duty0) and month -- grouped (paths.tariff is a scalar call)
        tar = np.zeros((M, n))
        keys = {}
        for j in range(n):
            keys.setdefault((str(it.hts[j]), float(it.duty0[j])), []).append(j)
        for (h, d0_), js in sorted(keys.items()):
            col = np.array([float(paths.tariff(h, d0_, int(t))) for t in ms])
            tar[:, js] = col[:, None]
        up = c0[None, :] * fob[:, None]                                  # [M, n]
        cD = np.full((M, n), np.nan)
        own = np.asarray(it.owner, int)
        fallback = []
        base_of = {}
        for s in range(1, sh.S):
            js = np.flatnonzero(own == s)
            if not len(js):
                continue
            q = q_ship[js]
            if not np.all(np.isfinite(q)) or q.sum() <= 0:
                fallback.extend(js.tolist())
                continue
            kg = float((q * kg_u[js]).sum())
            cbm = float((q * cbm_u[js]).sum())
            val = (q[None, :] * up[:, js]).sum(1)
            dty = (q[None, :] * up[:, js] * tar[:, js]).sum(1)
            hset = set(str(it.hts[j]) for j in js[q > 0])
            r = shipment_cost(kg, cbm, val, dty, len(hset), fax=fax, lcl=lcl, fbx=fbx)
            base_of[s] = dict(kg=kg, cbm=cbm, value=val, duty=dty, hts=hset)
            if sel[js].any():
                cD[:, js] = up[:, js] * (1.0 + tar[:, js]) + r['cost'][:, None] * cbm_u[js][None, :] / cbm
        sm = _median_rival(sh)
        res = np.flatnonzero((own < 1) | np.isin(np.arange(n), fallback))
        res = res[sel[res]]
        if len(res) and sm is not None and sm in base_of:
            B = base_of[sm]
            q = np.where(np.isfinite(q30[res]) & (q30[res] > 0), q30[res],
                         np.maximum(1.0, np.asarray(it.custom_moq, float)[res]))
            nh = len(B['hts']) + np.array([0 if str(it.hts[j]) in B['hts'] else 1 for j in res])
            kg = B['kg'] + q * kg_u[res]                                  # [r]
            cbm = B['cbm'] + q * cbm_u[res]
            val = B['value'][:, None] + q[None, :] * up[:, res]          # [M, r]
            dty = B['duty'][:, None] + q[None, :] * up[:, res] * tar[:, res]
            r = shipment_cost(kg[None, :], cbm[None, :], val, dty, nh[None, :], fax=fax[:, None], lcl=lcl[:, None],
                              fbx=fbx[:, None])
            cD[:, res] = up[:, res] * (1.0 + tar[:, res]) + r['cost'] * cbm_u[res][None, :] / cbm[None, :]
        cD[:, ~sel] = np.nan
        out[c] = dict(month_start=ms.copy(), cD=cD)
    return out


# ===================================================================================================== outbound (s5)
def outbound_postage(weight_lb, vol_in3, region, list_key, divisor):
    """s5 single-parcel USPS Ground Advantage commercial price for a customer region (zone by INVENTED zone_by_region),
    billable weight with the dimensional rule above 1,728 in^3.  Vectorised over parcels."""
    zones = np.asarray(INVENTED['zone_by_region'], int)[np.asarray(region, int)]
    row = C.postage_row(C.billable_lb(np.asarray(weight_lb, float), np.asarray(vol_in3, float), float(divisor)))
    return C.RATE_TABLES[list_key][row, zones - 1]


def population_postage(weight_lb, vol_in3, list_key, divisor):
    """population-weighted mean postage over regions (rivals' ship fee and ship_ref, s5)."""
    zones = np.asarray(INVENTED['zone_by_region'], int)
    post = C.postage(np.asarray(weight_lb, float), np.asarray(vol_in3, float), zones, list_key, float(divisor))
    return post @ np.asarray(SPEC['w_region'], float)


def fastest_transit(region):
    """minimum transit days to a region's zone (promise floor of s13; fast promise D39)."""
    zones = np.asarray(INVENTED['zone_by_region'], int)[np.asarray(region, int)]
    base = np.array([row[0] for row in INVENTED['transit']], int)
    out = base[zones - 1]
    return int(out) if np.ndim(out) == 0 else out


# ===================================================================================================== 3PL (s5, s10)
_THREEPL_KEYS = ('monthly_min', 'setup', 'integration', 'storage_pallet_mo', 'inbound_pallet', 'inbound_carton',
                 'pick_order', 'pick_item', 'returns_item')


def threepl_quotes(seed):
    """s5 / s10: three 3PL quotes, every fee = survey mean x LN(0, 0.2^2), setup fee 0 w.p. 0.45; onboarding is drawn at
    runtime.  Returns list of 3 dicts (monthly_min, setup, integration, storage_pallet_mo, inbound_pallet, inbound_carton,
    pick_order, pick_item, returns_item)."""
    rng = C.gen(seed, 'threepl')
    sv = SPEC['threepl_survey']
    out = []
    for _ in range(3):
        z = rng.normal(0.0, SPEC['threepl_sd'], len(_THREEPL_KEYS))
        zero_setup = rng.random() < SPEC['threepl_setup_zero_p']
        q = {k: round(float(sv[k] * math.exp(z[i])), 2) for i, k in enumerate(_THREEPL_KEYS)}
        if zero_setup:
            q['setup'] = 0.0
        out.append(q)
    return out


def mode_grid(batch_kg, density_kg_cbm, unit_value_per_kg, duty, rates=None, modes=MODES):
    """R69: cheapest mode for each (batch, density) cell -> array of mode names."""
    kg = np.asarray(batch_kg, float)[:, None]
    dens = np.asarray(density_kg_cbm, float)[None, :]
    cbm = kg / dens
    value = np.asarray(unit_value_per_kg, float) * kg
    if np.ndim(value) < 2:
        value = np.broadcast_to(value, np.broadcast(kg, dens).shape)
    dty = value * float(duty)
    rates = dict(rates or {})
    r = shipment_cost(kg, cbm, value, dty, 1, modes=modes, fax=rates.get('fax'), lcl=rates.get('lcl'),
                      fbx=rates.get('fbx'), bond=rates.get('bond', 'single'))
    return np.array(modes, dtype=object)[r['mode_idx']]
