"""sim05.run -- running policies, results, twins, branch runs, the do-nothing closed form, CLI (owner WP7).
Interfaces frozen (rev 2).

    python3 -m sim05.run --world 1 --policy baseline --seed 0            # from checks/
    python3 -m sim05.run --world 1 --policy cheap5 --seed 0 --json out.json

Result fields (frozen; accept_v05 reads them):
  world_seed, run_seed, policy, options, T, days_run, score, score_raw (liquidation equity at T+182 or at bankruptcy),
  bankrupt_day (None), liq_series (daily liquidation equity if record_daily else monthly), liq_at {day: L} (days asked
  in options['liq_days']; branch arms), ledger (final balances), ledger_max_gap, pl_by_cat {c: {line: $}},
  revenue_by_year [4], revenue_month (array), orders_day / units_day / revenue_day per category (daily arrays when
  record_daily), first_listing_day, first_ad_day, first_order_day, threepl_live_day, customers {c: dict(born_day [..],
  n_orders [..])} (R19, R44), repeat_cohort {c: dict(realised, expected)} (R19: customers born days 0-365, realised
  52-week repeats and their expectation from their own (lam, p, lapse, mult) at the shop's realised acceptance), ads
  {term: dict(spend, clicks, impressions, reported_orders, reported_revenue)} daily, budget_throttle (R18),
  stockout_encounters {c: own, rival, none, wait}, returns (count, rate by c), chargebacks, reserve_events, credit (draws,
  applications, decisions), lots (channel, landed unit cost, c_D at arrival) (R68), rival_events (per world-week counts of
  item-price changes >= $0.01 and their |d ln p| sizes, promotions, entries, exits) (R25, R26, R29), fixed_fees_fv
  (future value at T+182 of the uncancellable fees from each branch day, R84), burned (probe-only burn_cash total), hooks
  {name: dict} (D96), runtime_s, step_profile (seconds per T-step, timing gates), series_hash (R02), provenance.

WP7 notes on the layout of Result.data (all JSON-able through Result.to_json):
  liq_series: daily array with record_daily, else dict(days, values) on the last day of each month and the final day;
  orders_day / units_day / revenue_day {c: daily array} with record_daily, else orders_month / units_month /
  revenue_month_cat {c: monthly array} (and per_cat {c: {...}}); ads / budget_throttle keyed 'head:T1' / 'brand:us';
  hooks {name: {day: hook result}}; series_hash = digest of every day, series_hash_at {d: digest of days 0..d-1} every
  50 days (R02 compares series_hash_at[600]); repeat_cohort {c: dict(n, realised_share, realised_repeats, expected=None)}
  (the expectation is the accept_v05 hook r19_expectation, D96); rival_events {c: dict(item_weeks, item_weeks_changed,
  share_changed, sizes, median_size, promo_starts, entries, exits, events)}; step_profile {T-step: s} and
  step_ms_per_day.
"""
import argparse
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from . import common as C
from .constants import SPEC

MODULE_INVENTED = {
    'json_round': (6, 'Result.to_json rounds every float to 1e-6 (dollar amounts are therefore exact to the cent)'),
    'branch_burn_day': ('arm burn_cash entries with day <= d - 1 are executed at the end of day d - 1, right after the '
                        'snapshot and before the arm\'s first T11', 'D87 burns "on day d - 1"; the snapshot is taken '
                        'after T10 of that day'),
}
MODULE_NOT_IMPLEMENTED = []
MODULE_SPEC_NOTES = [
    's10 / D50: do_nothing_liq is the closed form K0 prod_{0<=t<=E}(1 + r_f[t]) - sum over first days of months m in '
    '[0, E] of $47 prod_{m<t<=E}(1 + r_f[t]) (state fee + agent billed at T10 of the first of each month, after the day\'s '
    'T9 interest), E = T + 182.',
]

DEFAULT_OPTIONS = dict(
    fixed_T=None,            # int: scoring day T instead of the Purpose.T_DRAW draw
    horizon=None,            # int: plain run of exactly `horizon` days (no frozen tail), score = equity at the end
    z_neutral=False,         # Z = 1
    ads_off=False,           # every bid of ours forced to 0 (R15, R66)
    no_rival_reaction=False,  # rival prices frozen
    rival_only=False,        # our shop absent (equivalent to do-nothing on the demand side)
    shocks=(),               # paths shocks
    catalogue=False,         # use world.shocks (report-only shock track, D88)
    tariff_step=None,        # (day, add) on every HTS line (R54)
    freight_mult=None,       # (day, mult) on FAX / LCL / FBX
    K0=None,                 # starting cash (default SPEC K0)
    unlimited_stock=False,
    record_daily=False,
    liq_days=(),             # days whose liquidation equity goes into Result.data['liq_at']
    burn_cash=(),            # PROBE-ONLY [(day, $)] (D87)
    hooks=(),                # [(day, name, fn)] (D96)
    check_ledger=True,
    compute_do_nothing=True,
    probe=None,              # dict passed to probes (T known to the probe, start days)
    tail_policy=None,        # added by WP7: factory(world, tail_prices {tid: P}) -> frozen-tail policy (default
                             #   policies.baseline.RuleBaseline(world, tail=True, tail_prices=...)); tests and probes
    keep_journal=False,      # added by WP7: Ledger journal (tests)
)


def _js(x):
    """JSON-able copy: numpy -> lists, floats rounded to 1e-6, non-finite floats -> None, tuple keys -> 'a:b'."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if isinstance(k, tuple):
                k = ':'.join(str(p) for p in k)
            elif isinstance(k, np.integer):
                k = int(k)
            elif not isinstance(k, (str, int, float, bool)) and k is not None:
                k = str(k)
            out[k] = _js(v)
        return out
    if isinstance(x, np.ndarray):
        if x.dtype.kind == 'f':
            a = np.round(x.astype(np.float64), 6)
            return [None if not math.isfinite(v) else v for v in a.ravel().tolist()] if x.ndim <= 1 else \
                [_js(r) for r in a]
        return _js(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(x, (int, str)) or x is None:
        return x
    if hasattr(x, '__dataclass_fields__'):
        return _js({k: getattr(x, k) for k in x.__dataclass_fields__})
    if callable(x):
        return getattr(x, '__name__', repr(x))
    return repr(x)


def options_json(opt):
    """the run options as a JSON-able dict (hook functions and factories by name)."""
    o = dict(opt)
    o['hooks'] = [(int(d), str(n)) for d, n, _ in (opt.get('hooks') or ())]
    if o.get('tail_policy') is not None:
        o['tail_policy'] = getattr(o['tail_policy'], '__name__', repr(o['tail_policy']))
    return _js(o)


@dataclass
class Result:
    world_seed: int
    run_seed: int
    policy: str
    options: Dict[str, Any]
    T: Optional[int] = None
    days_run: int = 0
    score: float = float('nan')
    score_raw: float = float('nan')
    bankrupt_day: Optional[int] = None
    data: Dict[str, Any] = field(default_factory=dict)      # every other field of the module docstring

    def to_json(self):
        """JSON-able dict (numpy arrays -> lists, rounded to cents / 1e-6); accept_v05 caches this."""
        return _js(dict(world_seed=int(self.world_seed), run_seed=int(self.run_seed), policy=str(self.policy),
                        options=self.options, T=None if self.T is None else int(self.T), days_run=int(self.days_run),
                        score=self.score, score_raw=self.score_raw,
                        bankrupt_day=None if self.bankrupt_day is None else int(self.bankrupt_day), data=self.data))


def run_policy(world, policy, run_seed=0, **options):
    """Sim(world, policy, run_seed, options).run() -> Result."""
    from .sim import Sim
    return Sim(world, policy, run_seed, options).run()


def branch_run(world, base_policy, d, arms, run_seed=0, **options):
    """D85-D87 branch job: run `base_policy` on days 0..d-1 ONCE, snapshot, then for every arm (name -> dict(policy,
    burn_cash=[(day, $)] or None, liq_days)) continue from the snapshot to the end.  Also returns the base state's
    liquidation equity at d (L_d), L_b (unshipped supplier deposits at 0) and the FV of the uncancellable fees from d
    (3PL minimum, state fee, agent) for the R84 construction check.  Returns {arm: Result, '_base': dict}.
    WP7: an arm with policy None continues the snapshot's own copy of the base policy (equality checks)."""
    from .sim import Sim
    d = int(d)
    sim = Sim(world, base_policy, run_seed, options)
    res0 = sim.run(until=d)
    out = {}
    if res0 is not None:                           # the base run ended (bankruptcy) before day d: every arm = the base
        base = dict(d=d, T=sim.T, ended_before_d=True, L_d=float(res0.score_raw), L_b=float(res0.score_raw),
                    fixed_fees_fv=0.0)
        out['_base'] = base
        for name in sorted(arms):
            out[name] = res0
        return out
    base = dict(d=d, T=sim.T, ended_before_d=False, L_d=sim.liquidation_equity(d - 1),
                L_b=sim.liquidation_equity(d - 1, bankrupt=True), fixed_fees_fv=sim.fixed_fees_fv(d),
                threepl=sim.threepl_chosen)
    out['_base'] = base
    for name in sorted(arms):
        arm = arms[name]
        s2 = sim.snapshot()
        if arm.get('policy') is not None:              # policy None: the arm continues the (deep-copied) base policy
            s2.set_policy(arm['policy'])
        burns = tuple(tuple(x) for x in (arm.get('burn_cash') or ()))
        now = [x for x in burns if int(x[0]) <= d - 1]
        later = [x for x in burns if int(x[0]) > d - 1]
        for _, amt in now:
            s2.burn(float(amt), d - 1)
        if later:
            s2.opt['burn_cash'] = tuple(s2.opt['burn_cash']) + tuple(later)
        if arm.get('liq_days'):
            s2.opt['liq_days'] = tuple(sorted(set(s2.opt['liq_days']) | set(int(x) for x in arm['liq_days'])))
        res = s2.run()
        res.data['fixed_fees_fv'] = base['fixed_fees_fv']
        res.data['branch'] = dict(d=d, arm=name, L_d=base['L_d'], L_b=base['L_b'])
        out[name] = res
    return out


def do_nothing_liq(world, T, K0=None, end=None, paths=None):
    """closed-form liquidation equity of the do-nothing policy at T+182 (D50): K0 compounded at r_f minus the future
    value of the state fee + registered agent ($47 / month on the first day of each month).
    WP7 keywords: end (score day; default T + 182), paths (paths.Paths to read r_f from; default built here)."""
    from . import paths as pathsmod
    E = int(T) + int(SPEC['tail_days']) if end is None else int(end)
    K0 = float(K0 if K0 is not None else world.targets.get('K0', SPEC['K0']))
    P = paths if paths is not None else pathsmod.build_paths(world, -1, E + 2)
    fee = float(SPEC['subs']['state_fee'] + SPEC['subs']['agent'])
    L = K0 * float(P.compound_rf(-1, E))
    for m in C.first_of_months(0, E + 1):
        L -= fee * float(P.compound_rf(int(m), E))
    return float(L)


def do_nothing_score(world, T, K0=None, end=None, paths=None):
    """= do_nothing_liq - K0 prod(1 + r_f) (R36 closed form)."""
    from . import paths as pathsmod
    E = int(T) + int(SPEC['tail_days']) if end is None else int(end)
    K0 = float(K0 if K0 is not None else world.targets.get('K0', SPEC['K0']))
    P = paths if paths is not None else pathsmod.build_paths(world, -1, E + 2)
    return do_nothing_liq(world, T, K0, end=E, paths=P) - K0 * float(P.compound_rf(-1, E))


def draw_T(world, run_seed):
    """T ~ U{912..1095} from Purpose.T_DRAW (same T for every policy of the same (world, run seed))."""
    lo, hi = SPEC['T_range']
    key = C.stream_key(int(world.seed), int(run_seed), 0, C.Purpose.T_DRAW)
    u = float(C.uniforms(key, np.zeros(1, np.uint64))[0])
    return int(lo + min(hi - lo, int(u * (hi - lo + 1))))


def main(argv=None):
    ap = argparse.ArgumentParser(description='run one policy on one world of the bank')
    ap.add_argument('--world', type=int, required=True)
    ap.add_argument('--policy', default='baseline')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fixed-T', type=int, default=None)
    ap.add_argument('--horizon', type=int, default=None)
    ap.add_argument('--record-daily', action='store_true')
    ap.add_argument('--folder', default=None, help='world bank folder (default checks/worlds_v05)')
    ap.add_argument('--json', default=None, help='write Result.to_json() here')
    a = ap.parse_args(argv)
    from . import world as worldmod
    from .policies import make_policy
    w = worldmod.load_world(a.world, folder=a.folder)
    pol = make_policy(a.policy, w)
    opts = dict(record_daily=a.record_daily)
    if a.fixed_T is not None:
        opts['fixed_T'] = a.fixed_T
    if a.horizon is not None:
        opts['horizon'] = a.horizon
    res = run_policy(w, pol, a.seed, **opts)
    prof = res.data.get('step_ms_per_day', {})
    print('world %d seed %d policy %s: T %s, days %d, score %.2f, raw %.2f, bankrupt %s, runtime %.1f s'
          % (a.world, a.seed, res.policy, res.T, res.days_run, res.score, res.score_raw, res.bankrupt_day,
             res.data.get('runtime_s', float('nan'))))
    print('ms per day: ' + ', '.join('%s %.2f' % (k, v) for k, v in prof.items()))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res.to_json(), f)


if __name__ == '__main__':
    main()
