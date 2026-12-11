"""sim05.paths -- s11.5 exogenous paths (owner WP1).

Daily series over absolute days [d0, d1), world-level (identical in every run of a world; s11.2 puts exogenous paths at
the world layer).  Built once per Sim (and for the warm-up / rival-only twins) from the world seed and the twin `shocks`.

Base paths (D40: no historical series offline -> trend + synthetic AR(1) residuals, INVENTED parameters):
  cpi[t]          CPI / CPI_0, trend +2.5 %/yr                                         (s3 pbar[j,t])
  X[t]            macro demand index, AR(1) around 1                                    (s1)
  Z[c][t]         ln Z AR(1) (phi_Z, sigma_Z), world-level, fixed span so day t never depends on the run length (s1)
  cpc_index[t]    1 at day 0, trend U(0, 8 %)/yr (world draw) x AR(1) noise             (s2, s11.5 item 6)
  fax[t]          air index $/kg (9.25 at day 0) x ln-AR(1)                             (s9.1)
  lcl[t]          $/CBM (630 at day 0), fbx[t] $/FEU (8,460), same freight residual     (s9.1)
  L_door[t]       FCL door lead days (51), inland 3-7 added per shipment                (s9.1)
  pi_late[t]      0.08, 0.15 in Nov-Dec (v04)                                           (s5)
  r_f[t]          4.18 % / 365 constant; prime[t] 7.00 %                                (s10)
  fob_index[t]    1 (supplier quotes x this, D14)
  tariff_extra[hts][t]  'other surcharges' of s9.1: 0 on the scored track + shocks
  postage_list[t] index into SPEC postage_lists (D2, D41); dim_divisor[t] 166 / 139
  ocean_shock[t]  bool: freight above 1.5 x base or a declared ocean shock (s9.2 in-stock regime)
  demand_mult[c][t] 1 (+ demand shocks)
Shocks: [{'series', 'day', 'end', 'mult' | 'add' | 'value' | 'days' | 'trend', 'cat', 'hts', shape}], e.g. the +20-point
tariff of s8/s9.4: {'series': 'tariff_extra', 'day': 540, 'add': 0.20}.  Used by twins (R27, R28, R54, R69) and by the
report-only shock track (D88): catalogue_shocks(world_seed) draws events of constants.SHOCK_CATALOGUE (DD 3.4 magnitudes
and durations, INVENTED shapes) with world-keyed random starts (common.gen(seed, 'shocks')), Poisson(1.5 / yr) events
over the horizon, at most one per series at a time.  The main acceptance round uses base paths ("no-shock worlds").

Implementation notes (WP1)
* Units: r_f is a DAILY rate (r_f_yr / 365); prime is an ANNUAL rate (0.07); cpi, X, Z, cpc_index, fob_index are
  indices; fax $/kg, lcl $/CBM, fbx $/FEU; L_door days; tariff_extra is an additive tariff rate (0.20 = +20 points).
* tariff_extra['*'] holds the surcharges that apply to every HTS line (shocks without 'hts'); tariff_extra[code] the
  line-specific ones.  Paths.tariff(hts, duty0, t) = duty0 + tariff_extra['*'][t] + tariff_extra[hts][t].
* Two shock forms.  Step form: {'series', 'day', 'end' (None = open), one of 'mult' | 'add' | 'value' | 'days' |
  'trend', optional 'cat' (Z / demand_mult), 'hts' (tariff_extra)}: the effect applies on [day, end).  Catalogue form
  (catalogue_shocks): {'series', 'day', 'kind', 'value', 'ramp_days', 'hold_days', 'decay_days', optional 'spike',
  'lead', 'end'}: a piecewise-linear profile f (ramp 0 -> 1, hold 1, decay 1 -> 0) scales the effect.  Effects: mult
  x(1 + (v - 1) f); add / days + v f; value: blend to v; trend: an extra growth of v per year while f > 0 whose level
  persists afterwards (CPI 2022).  Series: any name of SERIES, 'tariff_extra' (alias 'tariff'), 'Z', 'demand_mult',
  'freight' (fax + lcl + fbx together); 'postage' is accepted and ignored (postage follows postage_schedule()).
* ocean_shock = declared ocean_shock shock, or lcl / fbx above 1.5 x the same day's unshocked value.
"""
import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import common as C
from .constants import CATS, SPEC, INVENTED, SHOCK_CATALOGUE

MODULE_INVENTED = {
    'cpi_residual': (0.0, 'D40 gives CPI a +2.5 %/yr trend and no residual parameters; the monthly CPI is smooth, so the '
                          'CPI path is the deterministic trend (shocks aside)'),
    'freight_residuals': ('air (fax) and ocean (lcl, fbx) residuals are two independent ln-AR(1) series with the D40 '
                          'parameters (phi 0.99, sigma 0.01/day); lcl and fbx share the ocean one',
                          'D40 gives one "freight ln-deviation"; s9.1 has separate air and ocean indices'),
    'freight_trend': (0.0, 'D40 / s11.5 item 2: freight is a ln-deviation from a slow trend; no trend is given, so the '
                           'level is flat in expectation'),
    'index_normalisation': ('cpi, cpc_index, fax, lcl, fbx equal their s9.1 / s2 day-0 levels exactly on day 0; X and '
                            'Z are AR(1) around 1 without normalisation', 's11.5: "the price lists are the day-0 levels"'),
    'ocean_shock_mult': (1.5, 's9.2 says "during an ocean shock" without a threshold; v04 W_shock_freight_mult 1.5 '
                              '(lcl or fbx above 1.5 x the unshocked path)'),
    'shock_profile': ('piecewise linear: ramp_days linear 0 -> 1, hold_days at 1, decay_days linear 1 -> 0; spikes add '
                      'on [day + start, day + start + days); lead effects use the main profile',
                      'D88: DD 3.4 gives magnitude and duration only'),
    'shock_placement': ('events drawn without replacement from SHOCK_CATALOGUE; an event overlapping an earlier-placed '
                        'event on the same series moves to the day after that event ends; dropped if that is >= d1; '
                        'tariff events apply to every HTS line',
                        'D88 / s11.5 item 4 "at most one per series at a time"'),
    'paths_rng': ('common.gen(seed, "paths", series_id[, ci]) over the fixed SPAN (-2200, 1500)',
                  'DESIGN 1.4 world-generation families; SPAN covers the 5-year backcast and T + 183 <= 1,278'),
}
MODULE_NOT_IMPLEMENTED = [
    's11.5 items 1-3 (D40): no weekly grid and no block bootstrap of historical residuals (no historical series '
    'offline); synthetic AR(1) residuals with INVENTED parameters stand in.',
    's11.5 item 8 / DD 3.4: the 2026 Section 122 surcharge exempts some electronics in reality; the catalogue event '
    'applies to every HTS line (the exemption annex was not read, s11.5).',
    's11.5: the replay track (real 2018-2025 history) is not implemented.',
]
MODULE_SPEC_NOTES = [
    's10 / s14: the design test list says the do-nothing fee FV is $1,806-2,129; with $47 billed on every first of a '
    'month (day 0 included) and r_f = 4.18 %/365 compounded daily to T + 182 in [1,094, 1,277] the closed form is '
    '$1,805.76-2,176.48 (36 and 43 bills).  The lower end matches; the upper end of the list is $47 short of one '
    'compounded bill; the spec text says "about $1.8k-2.1k".  Tests use the exact closed form.',
    'D2 / D41: after the 2026-10-04 peak window (days 1,006-1,112) the 2026-07-12 list is in force again (the last '
    'non-peak list is held).',
]

SPAN = (-2200, 1500)                 # fixed span of every AR(1) path (warm-up + 5-year backcast handled by tools)
SERIES = ('cpi', 'X', 'cpc_index', 'fax', 'lcl', 'fbx', 'L_door', 'pi_late', 'r_f', 'prime', 'fob_index',
          'postage_list', 'dim_divisor', 'ocean_shock')
_SID = dict(X=1, cpc_index=2, fax=3, ocean=4, Z=10)       # paths RNG series ids (separate seed elements)
_EFFECT_KEYS = ('mult', 'add', 'value', 'days', 'trend')


@dataclass
class Paths:
    """Arrays indexed by i = t - d0 (use .ix(t)).  `s[name]` world series; `cat[c][name]` (Z, demand_mult);
    `tariff_extra[hts_code]` arrays (missing code = zeros)."""
    world_seed: int
    d0: int
    d1: int
    days: np.ndarray
    s: Dict[str, np.ndarray] = field(default_factory=dict)
    cat: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    tariff_extra: Dict[str, np.ndarray] = field(default_factory=dict)
    shocks: List[dict] = field(default_factory=list)

    def ix(self, t):
        """array index of absolute day t (clipped to the span)."""
        return min(max(int(t) - self.d0, 0), self.d1 - self.d0 - 1)

    def at(self, t):
        """dict of every world series' value on day t (T1 of s12)."""
        i = self.ix(t)
        out = {k: (bool(v[i]) if k == 'ocean_shock' else int(v[i]) if k == 'postage_list' else float(v[i]))
               for k, v in self.s.items()}
        out['postage_key'] = SPEC['postage_lists'][int(self.s['postage_list'][i])]
        out['tariff_all'] = float(self.tariff_extra['*'][i]) if '*' in self.tariff_extra else 0.0
        out['Z'] = {c: float(self.cat[c]['Z'][i]) for c in self.cat}
        out['demand_mult'] = {c: float(self.cat[c]['demand_mult'][i]) for c in self.cat}
        return out

    def tariff(self, hts, duty0, t):
        """total tariff rate of an HTS line on day t: duty0 (MFN + 301 list) + tariff_extra[hts][t] (s9.1)."""
        i = self.ix(t)
        x = duty0 + (self.tariff_extra['*'][i] if '*' in self.tariff_extra else 0.0)
        a = self.tariff_extra.get(hts)
        return x + a[i] if a is not None else x

    def tariff_vec(self, hts_list, duty0, t):
        """vectorised tariff over items: hts_list (list of str), duty0 [n] -> [n] (added by WP1 for logistics)."""
        i = self.ix(t)
        x = np.asarray(duty0, dtype=float) + (self.tariff_extra['*'][i] if '*' in self.tariff_extra else 0.0)
        if len(self.tariff_extra) > ('*' in self.tariff_extra):
            x = x + np.array([self.tariff_extra[h][i] if (h in self.tariff_extra and h != '*') else 0.0
                              for h in hts_list])
        return x

    def postage_table(self, t):
        """(USPS list key, dimensional divisor) in force on day t (D2, D41)."""
        i = self.ix(t)
        return SPEC['postage_lists'][int(self.s['postage_list'][i])], float(self.s['dim_divisor'][i])

    def compound_rf(self, a, b):
        """prod_{a < t <= b} (1 + r_f[t]) (s10 score: K0 compounding and the bankruptcy roll-forward)."""
        a, b = int(a), int(b)
        if b <= a:
            return 1.0
        cum = self.__dict__.get('_cum')
        if cum is None:
            cum = np.concatenate([[0.0], np.cumsum(np.log1p(self.s['r_f']))])
            self.__dict__['_cum'] = cum
        r0 = SPEC['r_f_yr'] / 365.0
        lo, hi = max(a, self.d0 - 1), min(b, self.d1 - 1)          # in-span part (lo, hi]
        ln = 0.0
        if hi > lo:
            ln += cum[hi - self.d0 + 1] - cum[lo - self.d0 + 1]
        n_out = (b - a) - max(0, hi - lo)                         # days outside the span: constant SPEC r_f
        return math.exp(ln) * (1.0 + r0) ** n_out


def _profile(sh, days):
    """effect profile f in [0, 1] of one shock over `days`."""
    a = int(sh['day'])
    tau = days - a
    end = sh.get('end')
    if 'kind' in sh:
        r, h, dcy = int(sh.get('ramp_days', 0)), int(sh.get('hold_days', 0)), int(sh.get('decay_days', 0))
        f = np.zeros(len(days))
        if r > 0:
            m = (tau >= 0) & (tau < r)
            f[m] = (tau[m] + 1.0) / r
        m = (tau >= r) & (tau < r + h)
        f[m] = 1.0
        if dcy > 0:
            m = (tau >= r + h) & (tau < r + h + dcy)
            f[m] = 1.0 - (tau[m] - r - h + 1.0) / dcy
    else:
        f = (tau >= 0).astype(float)
    if end is not None:
        f[days >= int(end)] = 0.0
    return f


def _apply_effect(arr, kind, v, f):
    if kind == 'mult':
        arr *= 1.0 + (float(v) - 1.0) * f
    elif kind in ('add', 'days'):
        arr += float(v) * f
    elif kind == 'value':
        arr += (float(v) - arr) * f
    elif kind == 'trend':
        arr *= np.exp(math.log1p(float(v)) / 365.0 * np.cumsum(f))
    else:
        raise ValueError('unknown shock kind %r' % kind)


def _targets(P, series, sh, n):
    """arrays a shock acts on."""
    if series in ('tariff_extra', 'tariff'):
        key = sh.get('hts') or '*'
        if key not in P.tariff_extra:
            P.tariff_extra[key] = np.zeros(n)
        return [P.tariff_extra[key]]
    if series in ('Z', 'demand_mult'):
        cats = [sh['cat']] if sh.get('cat') else list(CATS)
        return [P.cat[c][series] for c in cats]
    if series == 'freight':
        return [P.s['fax'], P.s['lcl'], P.s['fbx']]
    if series == 'postage':
        return []
    if series == 'ocean_shock':
        return [P.__dict__['_declared_ocean']]
    if series in P.s and series not in ('postage_list', 'dim_divisor'):
        return [P.s[series]]
    raise ValueError('unknown shock series %r' % series)


def _apply_shock(P, sh, days):
    n = len(days)
    f = _profile(sh, days)
    if 'kind' in sh:
        kind, v = sh['kind'], sh['value']
    else:
        ks = [k for k in _EFFECT_KEYS if k in sh]
        if len(ks) != 1:
            raise ValueError('a step shock needs exactly one of %s: %r' % (_EFFECT_KEYS, sh))
        kind, v = ks[0], sh[ks[0]]
    if not f.any():
        return
    for arr in _targets(P, sh['series'], sh, n):
        _apply_effect(arr, kind, v, f)
    sp = sh.get('spike')
    if sp:
        a = int(sh['day']) + int(sp['start'])
        g = ((days >= a) & (days < a + int(sp['days']))).astype(float)
        for arr in _targets(P, sh['series'], sh, n):
            _apply_effect(arr, 'add' if kind in ('add', 'days', 'value') else kind, sp['value'], g)
    ld = sh.get('lead')
    if ld:
        for arr in _targets(P, ld['series'], ld, n):
            _apply_effect(arr, 'days', ld.get('add_days', ld.get('value', 0.0)), f)


def _ar1_span(seed, sid, phi, sigma, *parts):
    rng = C.gen(seed, 'paths', sid, *parts)
    e = sigma * rng.standard_normal(SPAN[1] - SPAN[0])
    return C._lfilter_ar1(phi, e)


def build_paths(world, d0, d1, shocks=(), z_neutral=False):
    """Build the exogenous paths of `world` over [d0, d1).

    world: state.World (uses world.seed, world.targets['cpc_trend']); shocks: list of shock dicts (module docstring);
    z_neutral: Z = 1 (run option for the s14 December-index row).  Deterministic in (world.seed, shocks)."""
    d0, d1 = int(d0), int(d1)
    if d0 < SPAN[0] or d1 > SPAN[1] or d1 <= d0:
        raise ValueError('paths span [%d, %d) outside the fixed span %s' % (d0, d1, SPAN))
    seed = int(world.seed)
    days = np.arange(d0, d1)
    n = len(days)
    a, b = d0 - SPAN[0], d1 - SPAN[0]
    i0 = 0 - SPAN[0]                                               # span index of day 0
    I = INVENTED
    s = {}
    s['cpi'] = (1.0 + I['cpi_trend_yr']) ** (days / 365.0)
    rX = _ar1_span(seed, _SID['X'], I['X_phi'], I['X_sigma'])
    s['X'] = np.exp(rX[a:b])
    trend = float((getattr(world, 'targets', None) or {}).get('cpc_trend', 0.0))
    rc = _ar1_span(seed, _SID['cpc_index'], I['cpc_phi'], I['cpc_sigma'])
    s['cpc_index'] = (1.0 + trend) ** (days / 365.0) * np.exp(rc[a:b] - rc[i0])
    ra = _ar1_span(seed, _SID['fax'], I['freight_phi'], I['freight_sigma'])
    ro = _ar1_span(seed, _SID['ocean'], I['freight_phi'], I['freight_sigma'])
    s['fax'] = SPEC['FAX'] * np.exp(ra[a:b] - ra[i0])
    s['lcl'] = SPEC['lcl_rate'] * np.exp(ro[a:b] - ro[i0])
    s['fbx'] = SPEC['fbx_feu'] * np.exp(ro[a:b] - ro[i0])
    s['L_door'] = np.full(n, float(SPEC['L_door']))
    s['pi_late'] = np.where(days % 365 >= C.MONTH_START_DOY[10], I['pi_late_peak'], I['pi_late']).astype(float)
    s['r_f'] = np.full(n, SPEC['r_f_yr'] / 365.0)
    s['prime'] = np.full(n, SPEC['prime_yr'])
    s['fob_index'] = np.ones(n)
    plist = np.zeros(n, dtype=np.int8)
    divs = np.full(n, SPEC['dim_divisor_2023'])
    keys = list(SPEC['postage_lists'])
    for day, key, div in postage_schedule():
        m = days >= day
        plist[m] = keys.index(key)
        divs[m] = div
    s['postage_list'] = plist
    s['dim_divisor'] = divs
    cat = {}
    for ci, c in enumerate(CATS):
        if z_neutral:
            z = np.ones(n)
        else:
            z = np.exp(_ar1_span(seed, _SID['Z'], I['phi_Z'], I['sigma_Z'], ci)[a:b])
        cat[c] = dict(Z=z, demand_mult=np.ones(n))
    P = Paths(world_seed=seed, d0=d0, d1=d1, days=days, s=s, cat=cat, tariff_extra={'*': np.zeros(n)},
              shocks=[copy.deepcopy(x) for x in (shocks or ())])
    lcl_base, fbx_base = s['lcl'].copy(), s['fbx'].copy()
    P.__dict__['_declared_ocean'] = np.zeros(n)
    for sh in P.shocks:
        _apply_shock(P, sh, days)
    if z_neutral:
        for c in CATS:
            P.cat[c]['Z'][:] = 1.0
    om = MODULE_INVENTED['ocean_shock_mult'][0]
    s['ocean_shock'] = (P.__dict__.pop('_declared_ocean') > 0) | (s['lcl'] > om * lcl_base) | (s['fbx'] > om * fbx_base)
    return P


def postage_schedule():
    """[(first day, list key, divisor)] of D2 / D41 (2023-07-09 at day 0; 2024-07-14 day 194; 2025-07-13 day 558;
    2026-01-18 day 747; 2026-07-12 day 922 with divisor 139; peak table days 1,006-1,112)."""
    lists = SPEC['postage_lists']
    pdays = INVENTED['postage_days']
    sw = INVENTED['dim_divisor_switch_day']
    div = lambda d: SPEC['dim_divisor_now'] if d >= sw else SPEC['dim_divisor_2023']   # noqa: E731
    out = [(int(pdays[k]), k, float(div(pdays[k]))) for k in lists if k in pdays]
    a, b = INVENTED['peak_window']
    peak = [k for k in lists if k not in pdays][0]                 # '2026-10-04_peak'
    out.append((int(a), peak, float(div(a))))
    held = max((x for x in out if x[0] <= b + 1 and x[1] != peak), key=lambda x: x[0])
    out.append((int(b) + 1, held[1], float(div(b + 1))))
    return sorted(out)


def catalogue_shocks(world_seed, d0=0, d1=1277, rate_yr=None):
    """D88: list of shock dicts drawn from constants.SHOCK_CATALOGUE for one world (stored in world.shocks): number of
    events ~ Poisson(rate_yr x years), events drawn without replacement, uniform random starts in [d0, d1), at most one
    active event per series at a time (a draw that overlaps is moved to the next free start).  Deterministic in world_seed."""
    rate = INVENTED['shock_rate_yr'] if rate_yr is None else float(rate_yr)
    rng = C.gen(world_seed, 'shocks')
    years = (int(d1) - int(d0)) / 365.0
    n = int(min(rng.poisson(rate * years), len(SHOCK_CATALOGUE)))
    pick = rng.choice(len(SHOCK_CATALOGUE), size=n, replace=False) if n else []
    starts = rng.integers(int(d0), int(d1), size=n) if n else []
    placed = {}                                                    # series -> [(start, end)]
    out = []
    for e, st in zip(list(pick), list(starts)):
        ev = SHOCK_CATALOGUE[int(e)]
        length = int(ev['ramp_days']) + int(ev['hold_days']) + int(ev['decay_days'])
        if ev.get('spike'):
            length = max(length, int(ev['spike']['start']) + int(ev['spike']['days']))
        st = int(st)
        ser = ev['series']
        moved = True
        while moved:
            moved = False
            for (a, b) in placed.get(ser, []):
                if st < b and a < st + length:                    # overlap -> next free start
                    st = b
                    moved = True
        if st >= int(d1):
            continue
        placed.setdefault(ser, []).append((st, st + length))
        sh = copy.deepcopy(ev)
        sh['day'] = st
        sh['end'] = None if int(ev['hold_days']) >= 10 ** 6 else st + length
        out.append(sh)
    return sorted(out, key=lambda x: (x['day'], x['name']))
