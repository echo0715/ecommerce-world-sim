"""sim05.econ -- the newcomer levers of our shop and of the s9.5 rule baseline.  Defaults = spec v0.6 (E+, adopted
2026-11-26).  Option set 'v05' restores spec v0.5 (round 1) bit for bit.

v0.6 defaults (WORLD_DEFAULTS / POLICY_DEFAULTS = the E+ option 'Eplus_tuned' of checks/econ_whatif_plus): our organic
reach pinned at kappa_org_med from day 0 (floor_org_us = org_cap_us = 1.0; rivals keep 0.03 / 1.5), an awareness head
start in the additive form (aw_floor_us = h_aw = 1.35, aw_form 'add': a constant stock G0 that is never written into
shops.G and does not depreciate), and the s9.5 rule fixes P1 (break-even floor at a 10 % margin), P2 'observed', P3, P4
(promise 6 days) and Phx (hoard keeps its day-0 custom order).  The D89 constants live in sim05/policy_params.json
(EPLUS_PARAMS; frozen by the user).  WORLD_OFF / POLICY_OFF / V05_TUNED (= OPTION_SETS['v05']) switch every lever off
and restore the round-1 constants: the v0.5 simulator and rule baseline bit for bit (finalize_eplus/portcheck.py
--legacy reproduces round-1 run|1|0|baseline).

Every lever below is a named switch RELATIVE TO THE v0.6 DEFAULTS: an option set or lever dict is merged over
WORLD_DEFAULTS / POLICY_DEFAULTS ('Eplus' and 'Eplus_tuned' equal the defaults); a v0.5-relative what-if is written
'v05+<lever>' (e.g. 'v05+P1m10').  The lever descriptions keep their round-5 / round-6 wording (s-references are to
spec v0.5, where the lever was defined).

World-side levers (OUR shop only; rival calibration, the bank worlds and every rival code path are untouched).  They go
through the run option `econ` (popped in Sim.__init__, so the recorded options of a run are unchanged; None / {} = the
v0.6 defaults) and are stored per category in MarketState.extra['econ_us'] (ONLY in Sim._init_state: calibration, the
NF / RO twins and world building never see it), which ads.organic_reach, ads.awareness_reach and demand._utility read:
  W1 floor_org_us     our organic-reach floor (spec s2 floor_org = 0.03, applied to us and rivals alike); a value
                      replaces 0.03 for shop 0 only: a_org_us = kappa_org_med max(floor_org_us, min(1.5, (Zd/Zd_med)^.92))
  W2 zd0_mult         newcomer demand-stock head start: when our FIRST item of category c is listed, Zd_us[c] +=
                      zd0_mult x Zd_med[c]; it then decays with delta_Z (19 %/yr) like any demand stock.  Anchors:
                      FHS 2016 (s2's own source: entrants sell 41 % of mature plants at equal prices, elasticity 0.92)
                      -> zd0_mult = 0.41^(1/0.92) = 0.379; D22 entrant parity (rival entrants start at Zd_med) -> 1.0.
                      zd0_when = 'list' (default; first listing in c) or 'day0'.
     g0_mult          (implemented, not used in option sets) awareness head start G_us[c] += g0_mult x median rival G
                      at the first listing.  No anchor: D22 entrants start at G = 0.
  W3 beta0_mult_us    multiplier on the s3 zero-review penalty beta_0 exp(-nrev_total/2) of OUR items (1 = spec)
     new_store_mult_us multiplier on the s3 new-store term 0.081 exp(-orders_total/150) of OUR shop (1 = spec)
  E+ org_cap_us       our organic cap in kappa units (v0.6: 1.0; with floor_org_us = 1.0 our reach is kappa_org_med)
     aw_floor_us      h_aw (v0.6: 1.35): aw_ref[c] = median over active rivals of a_max (1 - exp(-psi G[s])) on the
                      warm-end state (Sim init, stored once); 'add' (v0.6): G0_us = -ln(1 - min(0.99, h_aw aw_ref /
                      a_max)) / psi and a_aw[0] = a_max (1 - exp(-psi max(0, G[0] + G0))); 'max': a floor min(a_max,
                      h_aw aw_ref).  G0 is never written into shops.G and does not depreciate; it acts only where we
                      have a listed, in-stock item (demand.prepare_state multiplies awareness by eligibility)
     eplus_theta ...  V3 ramp (not adopted; off)
  F5 vt_credit        (finalize_eplus F5, R15; v0.6: False = off by default, option (c) D154) the s2 7-day view-through report also credits the awareness
                      route: ads.accrue keeps a 7-day ring of our G increments, s7 = sum_a lambda_G^a inc_{t-a} / (G[0] +
                      G0); a new buyer of ours who came by awareness (via 'aw') and was not shown our ad today is
                      reported under the head term of his subcategory w.p. s7 (SLOT VT_CREDIT).  Changes B0 runs (its
                      click conversion reads the reported orders), so it is OFF by default; econ=dict(vt_credit=True)

Policy-side levers (RuleBaseline params, key 'econ' -> dict; strategies built through make(name, world, params=...)
inherit them, and so does the frozen tail through the run option tail_policy = econ.tail_factory(params)):
  P1 p1_floor         price floor at break-even from public data: P >= (F_j + den x own landed cost) / (keep - p1_margin)
                      (keep = 1 - ret_c - card rate, den = 1 - ret_c + ret_c u_nr, F_j = s9.5 per-order cost); applied on
                      top of the 1.35 x cost floor and only where the policy has a cost floor at all (cheap5 / cheapq
                      keep their stated "no landed-cost floor" deviation)
  P2 p2_channel       'ab': s9.3's own volume clause "365 Fc < MOQ -> B only" applied at selection (prior Fc = 0.5/day),
                      i.e. BEFORE the compulsory first custom order: such two-channel items open on the wholesaler and
                      are not sampled; the 28-day review moves them to A / AB (sampling, first custom order) once the
                      Holt-Winters forecast covers the MOQ.  'ab+spot': also A-only items with 365 Fc < MOQ are kept on
                      SPOT factory orders (express, re-ordered at each 28-day review up to S = Fc(LT_spot + 28) + z_A
                      sigma, LT_spot = 15 days) until the forecast covers the custom MOQ.  'observed' ("sized by
                      observed sales"): EVERY item opens on B (two-channel) or spot (A-only), whatever its MOQ, and moves
                      to custom only at a 28-day review at which its forecast rests on >= 28 days of its own listed sales
                      and 365 x forecast/day >= custom MOQ.  Spot-mode items keep spot re-orders in the s10 tail.
  P3 p3_sales         day-180 expansion only in subcategories whose listed items sell: 365 x mean forecast/day per
                      listed item >= the subcategory's median custom MOQ (the s9.3 volume clause) and forecast-weighted
                      first-order contribution > 0; the cash >= 50 % K0 test is kept
  P4 promise_days     delivery promise (spec 5) -> 6 = slowest zone floor (handling 1 + zone-8 transit floor 4) + 1
  P5 p5_insp_share    pre-shipment inspection of a custom lot only when the $298 fee <= share x lot FOB (e.g. 0.05)
  P6 p6_bid           'ltv': bid = min(keyword p80, p6_m x LTV_c x first-order contribution x click CR), LTV_c = 1 +
                      expected 3-year repeats from s9.5's own note (toys 1.8, apparel 1.8, accessories 1.4), p6_m the
                      demand-stock / awareness multiplier (tuned); 'p80pos': bid = keyword p80 whenever the
                      forecast-weighted first-order contribution is > 0.  Both keep "no bid when contribution <= 0".
"""
import copy
import math

LTV = dict(toys=1.8, apparel=1.8, accessories=1.4)     # s9.5 note: 1 + expected repeats in 3 years (mid parameters)
FHS_ZD0 = 0.41 ** (1.0 / 0.92)                          # 0.379: (Zd0 / Zd_med)^0.92 = 0.41

WORLD_DEFAULTS = dict(floor_org_us=1.0,        # v0.6 (D141): our organic reach pinned at kappa_org_med (floor = cap = 1)
                      zd0_mult=0.0, zd0_when='list', g0_mult=0.0, beta0_mult_us=1.0,
                      new_store_mult_us=1.0,
                      # ---- round-6 E+ (OPTIONS_PLUS.md); v0.6 = V2 at h_aw 1.35
                      org_cap_us=1.0,           # our organic cap in kappa units (None = SPEC org_cap 1.5)
                      aw_floor_us=1.35,         # h_aw: our awareness head start = h_aw x warm-end rival-median a_aw (None = off)
                      aw_form='add',            # 'max' (floor) | 'add' (constant awareness stock G0); read only with aw_floor_us
                      eplus_theta=None,         # V3 ramp: newcomer stock X time constant in years (None = off)
                      eplus_x0=FHS_ZD0,         # V3: X at our first listing in c (FHS 41 % -> 0.379)
                      eplus_xcap=1.0, eplus_elast=0.92, eplus_inflow='units_disc',
                      # ---- finalize_eplus F5 (R15): view-through credit of the awareness route in our 7-day ad report.
                      # v0.6 option (c), 2026-11-26 (D154): OFF by default, so that the default simulator equals the
                      # E+ records the user adopted bit for bit (B0's click conversion reads reported orders, so the
                      # credit changes B0's bids); econ=dict(vt_credit=True) switches it on
                      vt_credit=False)
# every world lever off = spec v0.5 (world_levers() returns None: no econ_us is stored, every v0.5 code path runs)
WORLD_OFF = dict(WORLD_DEFAULTS, floor_org_us=None, org_cap_us=None, aw_floor_us=None, aw_form='max', vt_credit=False)
POLICY_DEFAULTS = dict(p1_floor=True, p1_margin=0.10, p2_channel='observed', p3_sales=True, promise_days=6,
                       p5_insp_share=None, p6_bid=None, p6_m=None,
                       p2_hoard_exempt=True)    # E+ Phx: hoard (R51) keeps its day-0 hoarding order when p2_channel is set
# every policy lever off = the s9.5 rule baseline of spec v0.5 (promise 5 days)
POLICY_OFF = dict(p1_floor=False, p1_margin=0.0, p2_channel=None, p3_sales=False, promise_days=5,
                  p5_insp_share=None, p6_bid=None, p6_m=None, p2_hoard_exempt=False)
# the round-1 (v0.5) D89 constants (checks/snapshot_v05r1/sim05/policy_params.json 'chosen')
V05_TUNED = dict(ad_day0=250.0, bid_mult=3.0, ad_rev_share=0.05, cand_ratio=2.2, price_floor_mult=1.35,
                 alpha_BS=0.8, z_A=0.5, z_B=2.0)

# ------------------------------------------------------------------------------------------------- single levers
LEVERS = {
    'W1a': dict(world=dict(floor_org_us=0.1)),
    'W1b': dict(world=dict(floor_org_us=0.3)),
    'W1c': dict(world=dict(floor_org_us=1.0)),
    'W2fhs': dict(world=dict(zd0_mult=FHS_ZD0)),
    'W2par': dict(world=dict(zd0_mult=1.0)),
    'W3off': dict(world=dict(beta0_mult_us=0.0, new_store_mult_us=0.0)),
    'P1': dict(policy=dict(p1_floor=True)),
    'P1m10': dict(policy=dict(p1_floor=True, p1_margin=0.10)),
    'P1m18': dict(policy=dict(p1_floor=True, p1_margin=0.18)),
    'P2ab': dict(policy=dict(p2_channel='ab')),
    'P2spot': dict(policy=dict(p2_channel='ab+spot')),
    'P2obs': dict(policy=dict(p2_channel='observed')),
    'P3': dict(policy=dict(p3_sales=True)),
    'P4': dict(policy=dict(promise_days=6)),
    'P5': dict(policy=dict(p5_insp_share=0.05)),
    'P6ltv': dict(policy=dict(p6_bid='ltv', p6_m=3.0)),
    'P6p80': dict(policy=dict(p6_bid='p80pos')),
    'P6m15': dict(policy=dict(p6_bid='ltv', p6_m=1.5)),        # tuning grid of p6_m (x LTV_c 1.8 / 1.4)
    'P6m3': dict(policy=dict(p6_bid='ltv', p6_m=3.0)),
    'P6m6': dict(policy=dict(p6_bid='ltv', p6_m=6.0)),
}



def _combo(*names):
    out = dict(world={}, policy={})
    for n in names:
        for k in ('world', 'policy'):
            out[k].update(copy.deepcopy(LEVERS[n].get(k) or {}))
    return out


# pilot shorthands: the s9.5 fixes without a bid change (break-even / 10 %-margin floor)
LEVERS['Pfix'] = _combo('P1', 'P2spot', 'P3', 'P4', 'P5')
LEVERS['Pfixm'] = _combo('P1m10', 'P2spot', 'P3', 'P4', 'P5')
# without P5 (pilot: skipping inspection let a defective apparel supplier through in world 14, returns 0.49 vs 0.28)
LEVERS['Pb'] = _combo('P1', 'P2spot', 'P3', 'P4')
LEVERS['Pm'] = _combo('P1m10', 'P2spot', 'P3', 'P4')
LEVERS['Pn'] = _combo('P1m18', 'P2spot', 'P3', 'P4')
LEVERS['Po'] = _combo('P1m10', 'P2obs', 'P3', 'P4')
LEVERS['Pob'] = _combo('P1', 'P2obs', 'P3', 'P4')

# ------------------------------------------------------------------------------------------------- option sets
# filled in after the pilot (OPTIONS.md gives the spec-level argument of each set).  Since v0.6 every set merges over
# the v0.6 defaults: 'spec' / 'v06' = the defaults, 'v05' = every switch off + the round-1 constants (round 1 bit for bit)
OPTION_SETS = {
    'spec': dict(),
    'v06': dict(),
    'v05': dict(world=dict(WORLD_OFF), policy=dict(POLICY_OFF), tuned=dict(V05_TUNED)),
    # A: s9.5 / s9.3 consistency fixes only, world unchanged
    'A_rule': _combo('P1m10', 'P2obs', 'P3', 'P4'),
    # B: cold start only (FHS-anchored demand-stock head start), s9.5 unchanged
    'B_cold': _combo('W2fhs'),
    # C: moderate -- FHS head start + the minimal rule fixes (break-even floor, no margin)
    'C_moderate': _combo('W2fhs', 'P1', 'P2obs', 'P3', 'P4'),
    # D: strong -- D22 entrant parity (our demand stock enters at Zd_med) + the rule fixes
    'D_strong': _combo('W2par', 'P1m10', 'P2obs', 'P3', 'P4'),
    # E: FHS-anchored cold start + the rule fixes
    'E_fhs_rule': _combo('W2fhs', 'P1m10', 'P2obs', 'P3', 'P4'),
}


# ------------------------------------------------------------------------------------------------- round-6 E+ levers
# (OPTIONS_PLUS.md).  World: our organic reach pinned at 1.0 kappa (V1 / V2) or a sales-fed newcomer stock X capped at
# 1.0 (V3); an awareness head start of h_aw x the warm-end rival-median a_aw (max-form floor, or additive stock G0).
# 'Waw<h x 100>' is parsed on the fly (e.g. 'Waw150' -> aw_floor_us = 1.50).  Policy: 'Phx' keeps hoard's (R51) day-0
# order under P2.  'T89' = the D89 re-tuned s9.5 constants of EPLUS_PARAMS (top-level RuleBaseline params).
import json as _json
import os as _os
import re as _re

EPLUS_PARAMS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'policy_params.json')   # v0.6: sim05's own file
TUNED_KEYS = ('ad_day0', 'bid_mult', 'ad_rev_share', 'cand_ratio', 'price_floor_mult', 'alpha_BS', 'z_A', 'z_B')

LEVERS['Wpin'] = dict(world=dict(floor_org_us=1.0, org_cap_us=1.0))
LEVERS['Wadd'] = dict(world=dict(aw_form='add'))
LEVERS['Wramp'] = dict(world=dict(org_cap_us=1.0, eplus_theta=0.1, eplus_x0=FHS_ZD0))
LEVERS['Phx'] = dict(policy=dict(p2_hoard_exempt=True))


def _lever(n):
    """LEVERS entry, or a parametric E+ lever: 'Waw<int>' (h_aw = int / 100), 'K:<k>=<v>,...' (top-level tuned s9.5
    constants), 'T89' (the tuned constants of EPLUS_PARAMS)."""
    if n in LEVERS:
        return LEVERS[n]
    m = _re.fullmatch(r'Waw(\d+)', n)
    if m:
        return dict(world=dict(aw_floor_us=int(m.group(1)) / 100.0))
    if n.startswith('K:'):
        kv = {}
        for part in n[2:].split(','):
            k, v = part.split('=')
            if k not in TUNED_KEYS:
                raise ValueError('K: only the D89 constants %s, not %r' % (TUNED_KEYS, k))
            kv[k] = float(v)
        return dict(tuned=kv)
    if n == 'T89':
        with open(EPLUS_PARAMS) as f:
            ch = _json.load(f)['chosen']
        return dict(tuned={k: float(ch[k]) for k in TUNED_KEYS if k in ch})
    m = _re.fullmatch(r'Eplus_(V1|V2|V3|V3add)@h(\d+)', n)     # a variant at an explicit h_aw (calibration runs)
    if m:
        return _eplus_set(m.group(1), int(m.group(2)) / 100.0)
    if n in OPTION_SETS:
        return OPTION_SETS[n]
    raise KeyError('unknown lever / option set %r' % n)


EPLUS_POLICY = ('P1m10', 'P2obs', 'P3', 'P4', 'Phx')
# calibrated h_aw per variant (prior worlds 901 / 903 / 906 x seeds 0-1, OPTIONS_PLUS.md s4) and the variant chosen by
# the judge's selection rule (s6): V2 = pinned organic reach + additive awareness stock G0 at h_aw 1.35
EPLUS_H = dict(V1=1.50, V2=1.35, V3=1.35)
EPLUS_CHOSEN = 'V2'


def _eplus_set(v, h=None):
    h = EPLUS_H[v] if h is None else h
    tag = 'Waw%d' % int(round(100 * h))
    if v == 'V1':
        names = ('Wpin', tag) + EPLUS_POLICY
    elif v == 'V2':
        names = ('Wpin', tag, 'Wadd') + EPLUS_POLICY
    elif v == 'V3':
        names = ('Wramp', tag) + EPLUS_POLICY
    elif v == 'V3add':
        names = ('Wramp', tag, 'Wadd') + EPLUS_POLICY
    else:
        raise KeyError(v)
    out = dict(world={}, policy={}, tuned={})
    for n in names:
        for k in ('world', 'policy', 'tuned'):
            out[k].update(copy.deepcopy(_lever(n).get(k) or {}))
    return out


OPTION_SETS['Eplus_V1'] = _eplus_set('V1')
OPTION_SETS['Eplus_V2'] = _eplus_set('V2')
OPTION_SETS['Eplus_V3'] = _eplus_set('V3')
OPTION_SETS['Eplus'] = _eplus_set(EPLUS_CHOSEN)         # untuned: the chosen variant at the current s9.5 constants


def merge(*parts):
    """merge lever dicts {'world': {...}, 'policy': {...}, 'tuned': {...}} left to right."""
    out = dict(world={}, policy={}, tuned={})
    for p in parts:
        if isinstance(p, str):
            p = _lever(p)
        for k in ('world', 'policy', 'tuned'):
            out[k].update(copy.deepcopy((p or {}).get(k) or {}))
    return out


def resolve(name):
    """option-set or lever-combination name -> {'world': {...}, 'policy': {...}, 'tuned': {...}}; 'A+B' combines
    (sets or levers).  'Eplus_tuned' = 'Eplus' + 'T89' (policy constants from sim05/policy_params.json) = the v0.6
    defaults; 'v05' = spec v0.5; 'v05+P1m10' = a v0.5-relative what-if."""
    if name == 'Eplus_tuned':
        return merge(OPTION_SETS['Eplus'], 'T89')
    if name in OPTION_SETS:
        return merge(OPTION_SETS[name])
    return merge(*[x for x in name.split('+') if x])   # (parametric names 'Waw150', 'Eplus_V1@h150', 'K:...', 'T89')


def world_levers(d):
    """normalised world-lever dict over the v0.6 defaults (None / {} = the defaults, NOT off), or None when every world
    switch is off (spec v0.5: then no econ_us is stored and every v0.5 code path runs)."""
    w = dict(WORLD_DEFAULTS)
    unknown = sorted(set(d or {}) - set(w))
    if unknown:
        raise ValueError('unknown econ world levers: %s' % unknown)
    w.update(d or {})
    if w['aw_form'] not in ('max', 'add'):
        raise ValueError('aw_form must be max or add: %r' % (w['aw_form'],))
    off = (w['floor_org_us'] is None and not w['zd0_mult'] and not w['g0_mult'] and w['beta0_mult_us'] == 1.0
           and w['new_store_mult_us'] == 1.0 and w['org_cap_us'] is None and w['aw_floor_us'] is None
           and not w['eplus_theta'] and not w.get('vt_credit'))
    return None if off else w


def policy_params(d, tuned=None):
    """RuleBaseline params dict for the policy levers over the v0.6 defaults (None / {} = the defaults): always
    {'econ': full lever dict, 'promise_days': int (omitted when the lever is None), **tuned}; `tuned` (E+ 'T89' / 'K:',
    V05_TUNED) adds top-level s9.5 constants (tuning.GRID keys) that override sim05/policy_params.json."""
    out = {}
    if tuned:
        bad = sorted(set(tuned) - set(TUNED_KEYS))
        if bad:
            raise ValueError('unknown tuned constants: %s' % bad)
        out.update({k: float(v) for k, v in tuned.items()})
    p = dict(POLICY_DEFAULTS)
    unknown = sorted(set(d or {}) - set(p))
    if unknown:
        raise ValueError('unknown econ policy levers: %s' % unknown)
    p.update(d or {})
    out['econ'] = p
    if p.get('promise_days') is not None:
        out['promise_days'] = int(p['promise_days'])
    return out


class TailFactory:
    """picklable run option tail_policy: the frozen s10 tail baseline with the option set's s9.5 changes."""

    def __init__(self, params):
        self.params = dict(params or {})
        self.__name__ = 'econ_tail'

    def __call__(self, world, tail_prices):
        from .policies.baseline import RuleBaseline
        return RuleBaseline(world, params=copy.deepcopy(self.params), tail=True, tail_prices=tail_prices)


def tail_factory(params):
    return TailFactory(params) if params else None


def ltv(c):
    return float(LTV.get(c, 1.8))
