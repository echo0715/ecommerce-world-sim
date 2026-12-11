#!/usr/bin/env python3
"""accept_v05.py: acceptance suite for world-model-spec section 14 (owner WP8).  Round 2 = spec v0.6 (E+ adopted by
the user 2026-11-26) on the round-2 bank checks/worlds_v05_bank2 (seeds from 38; the first 12 accepted seeds of its
manifest.json).  Interfaces frozen (rev 2); round-2 changes: checks/finalize_eplus/CONTRACT.md section 2.

    python3 accept_v05.py --budget 3600 --procs 9          # repeat until it prints 'report written' (round 2 uses 9
                                                            # processes; the bank build has finished)
    python3 accept_v05.py --report-only                     # regenerate the report from the round-2 cache
    python3 accept_v05.py --list-jobs                       # job counts, cost model, cuts (measured if B0 is cached)
    python3 accept_v05.py --bank worlds_v05 --worlds 1,3 --budget 900   # smoke round on another bank ($TMPDIR cache)
    python3 accept_v05.py --fake --procs 0                  # whole pipeline on synthetic results (cache + report in
                                                            # $TMPDIR, never mixed with the real cache)
    python3 accept_v05.py --report-only --cache <copy of a round-1 cache> --out $TMPDIR/x   # old caches: report only

Every run is a job (kind, world, seed, variant); results go to accept_v05_r2_cache.jsonl (one json line [key, result]),
so a call stops after --budget seconds and the next call resumes.  When no job is left the report is written to
accept_v05_r2_output.txt (same layout as accept_v04_output.txt) and accept_v05_r2_results.json.  The round-1 files
(accept_v05_cache.jsonl, accept_v05_output.txt, accept_v05_results.json; frozen copy in snapshot_v05r1) are never
written: ROUND1_FILES, _guard_write.  Worlds are the POSITIONS 1-12 of the accepted list (LEVEL_WORLDS = positions 1-4).
The v0.6 targets of R39, R40, R41, R43 (CONFIRMED_V06) were proposed by the planner and confirmed by the spec owner
on 2026-11-26 ('按建议值', D151); the known-limitation rows (已知局限: KNOWN_LIMITS) are evaluated and printed but
counted apart from the headline counts.  R15: the F5 awareness-route view-through credit is off by default (econ
vt_credit False, option (c), D154), so R15 is expected to fail; R57's trends rho is the v0.5 value (F6 deferred).

Conventions (DESIGN.md section 5; printed in the report header):
- beyond noise: a twin score difference > max($15k, 2 % of |baseline score|).
- "<= 1/3 of worlds": share of worlds with strategy score - baseline score > 0 (strict); beyond-noise count printed too.
- band rows without a share: >= 90 % of units inside; "every world" rows: all.
- scored runs: random T of (world, run seed), frozen baseline T..T+182, common random numbers across policies.
- main round on base paths: "no-shock worlds" (D88); the shock track (world.shocks) is report-only.
- deterministic twins (RO-*): "beyond noise" = relative contribution gain > 0.1 % (D68).
No LLM agents in this round: every policy is scripted (sim05.policies).

Determinism (D97): os.environ['PYTHONHASHSEED'] = '0' before the pool is created (spawned workers inherit it); the pool
runs with maxtasksperchild=1, so every job (B0-dup, wb-dup included) runs in a fresh process.
Snapshot statistics (D96): R19 (expectation), R43, R57, R70 are computed by run hooks (HOOKS below) inside run_job; only
their scalars reach the cache.
Automatic budget cuts (critique 27): OFF by default since round 2 (the full job list runs; with <= 4 processes the
3.75 h prediction would silently cut the round to 8 worlds).  With --auto-cuts: after the first wave, the median measured
wall time of B0 runs predicts the round's wall time on `procs` processes; while the prediction exceeds BUDGET_WALL_S, job
families are dropped in CUT_ORDER; every cut is printed in the report header.

WP8 implementation notes
------------------------
Scheduler (run_all): phase A = non-policy jobs (gen, wb, nf, arr, ro, tools) may run at any time; phase B = policy jobs
(run, branch) wait for sim05/policy_params.json with "tuned": true AND "comparators_regime": "v0.6" (D89 constants frozen
by the user; allA / allB comparators re-tuned under v0.6 by sim05.policies.tuning.tune_comparators, D150; one params hash
for the whole round) unless --untuned; accept_v05 never tunes.  Every policy record stores params_tuned / params_source /
params_hash and the report header prints them (flagged when untuned).  Launch
order: the first wave is B0 seed 0 of every world (it gives the cut measurement), then everything else longest first
(job_cost, ties by key).  A '+levels'
branch job waits until B0 seed 0 of its world is cached (it reads B0's equity at d - 1 from the cache; without it, it
falls back to running the base twice).  Cuts are chosen with the measured B0 median (choose_cuts), only ever ADDED (a
prefix of CUT_ORDER that can only grow), stored in the cache meta record 'meta|0|0|round' and printed in the report
header.  Pool: multiprocessing 'spawn' context, Pool(procs, maxtasksperchild=1); procs <= 0 runs the jobs inline.
Hooks (D96): attached to B0 seed 0 (all of HOOKS) and to every baseline seed (HOOKS_ALL_SEEDS: R19 expectation, R44
buyers); the tool / engine hooks (R43, R57, R70) work on Sim.snapshot() copies, never on the live state.
Smoke rounds before the world bank exists: --fake-world tiny|realistic runs the REAL job code on sim05.fakes worlds
(cache and report in $TMPDIR, header flagged); --fake runs the pipeline on synthetic records (fake_result).

Cache schema (what the row functions read; run_job builds it from run.Result / world objects through summarize_run,
world_diag, pool_stats and the job functions; fake_result builds the same schema from synthetic numbers):
  run|w|s|variant   summarize_run(): score, score_raw, T, days_run, bankrupt_day, gap, hash (WP7 series_hash),
                    own_hash / hash600 (sha256 of the daily series, whole run / days 0-599), rev_y [4], rev_cy {c: [4]},
                    hash_at (WP7 series_hash_at), units_y, orders_y, rev_m [months], first {listing, ad, order,
                    threepl}, orders, units, reported_orders, ad_spend, contrib, contrib_before_ads (ledger.PNL lines),
                    customs, import_value, pl {line: $}, r18 {days, ratio}, cohort {c: {realised (mean repeats),
                    expected, n, share}}, buyers_y {c: [4]} (if WP7 provides it; else hook r44_buyers), stockout {c: {own,
                    rival, none, wait}}, returns {c: {rate, n}}, lots {n, median, ratios, by_tid}, rival_events {prob,
                    item_weeks, change_weeks, size_median, n_sizes, entries, exits}, credit, liq_at {d: L}, liq_min_3y,
                    survival {m6, m12}, hooks {name@day: dict}, fixed_fees_fv, burned, conv {c: y1}, org_share {c: y1},
                    listed [tids], negotiation, threepl_min, step_profile, params_hash; DN adds closed_form, closed_liq
  branch|w|0|dD     {d, T, base {L_d, L_b, fixed_fees_fv, ...} (run.branch_run '_base': state at the end of d - 1),
                    arms {stophold, burn[, sh50, sh20, sh02]: {score, score_raw, bankrupt_day, gap, liq_at, burned,
                    fixed_fees_fv, days_run}}, L_pre (B0's cached equity at d - 1), two_pass}
  ro|w|0|RO-*       {kind, cats {c: ...}} (see _job_ro)
  nf|w|0|all        {nf: calibrate.nf_checks(world) (NF_SCHEMA), diag: world_diag, pools: pool_stats, targets}
  arr|w|0|dec_index {cats {c: {ratio, real_index, input_index, census_index}}}
  tools|w|0|research_week1 {cats {c: {err, est [9], true [9]}}}
  gen|0|0|rival_sizes {R: {largest_med, hhi_med, rev_med, n}};  gen|0|0|mode_grid {wins, shock_wins, comove, ...}
  wb|w|0|dup        {hash_new, hash_bank, equal} (w = the round's first world)
  bank|0|0|manifest snapshot of <bank>/manifest.json (written by run_all, not a job)
Round-2 additions (CONTRACT 2.5): run records add orders_preT / reported_preT (R15), r18 {n, sum_r, sum_r2} (R18),
lots.split {n_po, n_split, fees, fob, fees_per_fob} (R81), hooks r19_expectation exp_acc (R19), r57_tools mid band and
keyword proxy (R57); RO-promo {cats {c: {items {j: {base, promo, depth, round}}, skipped, n_rounds, dip_target}}} (R10,
R11); RO-tariff w_check on offered two-channel items plus w_check_all (R28); nf pools tier_in cent-tolerant (R65);
nf targets + den, keep (R27).  Older caches stay readable (each row falls back and says so).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                          # noqa: E402

SPEC_VERSION = 'v0.6'                 # world-model-spec version of round 2 (E+ adopted 2026-11-26)
CACHE = os.path.join(HERE, 'accept_v05_r2_cache.jsonl')
OUTPUT = os.path.join(HERE, 'accept_v05_r2_output.txt')
RESULTS = os.path.join(HERE, 'accept_v05_r2_results.json')
# round-1 result files (frozen; snapshot_v05r1 holds the bitwise copy): never written by this script
ROUND1_FILES = tuple(os.path.join(HERE, f) for f in ('accept_v05_cache.jsonl', 'accept_v05_output.txt',
                                                     'accept_v05_results.json'))
# read-only folders (CONTRACT 0.3): no output of this script may land inside them
PROTECTED_DIRS = tuple(os.path.join(HERE, f) for f in ('snapshot_v05r1', 'worlds_v05', 'worlds_v05_prior',
                                                       'worlds_v05_bank2', 'econ_whatif', 'econ_whatif_plus'))
FAKE_WORLDS = list(range(1, 13))      # synthetic world ids for --fake and the tests only (never a bank)
BRANCH_DAYS = (200, 860)              # D85-D87: early / late dates of R34, R83, R84
LEVEL_WORLDS = (1, 2, 3, 4)           # R84 engineered equity levels (burned arms) on these world POSITIONS (wrank)
_WORLD_ORDER = []                     # the round's world seeds in order; set by job_list / main (set_world_order)
KNOWN_LIMITS = ('R45', 'R48', 'R50', 'R66', 'R78')     # 已知局限 (D152): evaluated and printed, counted apart
CONFIRMED_V06 = ('R39', 'R40', 'R41', 'R43')    # targets confirmed by the spec owner 2026-11-26 ('按建议值', D151)


def _guard_write(path, what='output'):
    """SystemExit when `path` (to be WRITTEN) is a round-1 result file or lies inside a read-only folder."""
    if not path:
        return
    p = os.path.realpath(os.path.abspath(path))
    if p in set(os.path.realpath(f) for f in ROUND1_FILES):
        raise SystemExit('accept_v05: refusing to write the round-1 file %s (%s); round 2 writes accept_v05_r2_*'
                         % (p, what))
    for d in PROTECTED_DIRS:
        d = os.path.realpath(d)
        if p == d or p.startswith(d + os.sep):
            raise SystemExit('accept_v05: refusing to write %s inside the read-only folder %s (%s)' % (p, d, what))


def set_world_order(worlds):
    """remember the round's world seeds in order.  A bank with discarded seeds (R07) has non-contiguous accepted seeds
    (e.g. 1, 3, 6, 7, ...); every subset rule of the round (LEVEL_WORLDS, the probe / review / world-count cuts) refers
    to the POSITION of a world in this list, so the subsets stay the same size whichever seeds were accepted."""
    global _WORLD_ORDER
    _WORLD_ORDER = [int(w) for w in worlds]


def wrank(w):
    """1-based position of world seed w in the round's world list (the seed itself when w is not in the list, which
    is the old behaviour for the contiguous 1-12 bank)."""
    try:
        return _WORLD_ORDER.index(int(w)) + 1
    except ValueError:
        return int(w)


def parse_worlds(txt, bank=None, n_default=12):
    """--worlds: 'lo-hi', a comma list ('1,3,6'), or 'accepted[:N]' = the first N (default 12) accepted seeds of the
    bank manifest (manifest.json 'accepted', sorted).  bank defaults to BANK_DIR (checks/worlds_v05_bank2); a missing
    manifest means the bank build has not finished (SystemExit)."""
    txt = str(txt).strip()
    if txt.startswith('accepted'):
        n = int(txt.split(':', 1)[1]) if ':' in txt else n_default
        folder = bank or BANK_DIR
        mp = os.path.join(folder, 'manifest.json')
        if not os.path.exists(mp):
            raise SystemExit('bank not finished: %s missing' % mp)
        with open(mp) as fh:
            man = json.load(fh)
        if not isinstance(man, dict) or 'accepted' not in man:      # the builder's progress manifest (n_accept, rows)
            raise SystemExit('bank not finished: %s has no accepted list yet (build in progress)' % mp)
        acc = sorted(int(x) for x in (man.get('accepted') or []))
        if len(acc) < n:
            raise SystemExit('manifest has %d accepted worlds, %d requested' % (len(acc), n))
        return acc[:n]
    out = []
    for part in txt.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = (int(x) for x in part.split('-'))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out
BURN_LEVELS = (0.50, 0.20, 0.02)      # D87
LIQ_DAYS = tuple(sorted(set(BRANCH_DAYS) | set(d - 1 for d in BRANCH_DAYS)))   # B0 / DN equity at d - 1 (WP7's L_d) and d
BUDGET_WALL_S = 3.75 * 3600.0         # whole round incl. tuning, on `procs` processes (task: <= 4 h)

CATS = ('toys', 'apparel', 'accessories')          # == sim05.constants.CATS (tests check)
META_KEY = 'meta|0|0|round'
MANIFEST_KEY = 'bank|0|0|manifest'
BANK_DIR = os.path.join(HERE, 'worlds_v05_bank2')  # round-2 bank (seeds from 38, built by the snapshot_v05r1 builder)
PRIOR_DIR = os.path.join(HERE, 'worlds_v05_prior')  # tuning worlds 901 / 903 / 906 (documentation: never run here)
PARAMS_FILE = os.path.join(HERE, 'sim05', 'policy_params.json')
COMPARATORS_REGIME = 'v0.6'           # policy jobs wait for policy_params.json comparators_regime == this (D150)
POLICY_KINDS = ('run', 'branch')
T_PROBES = ('lastday', 'hike05', 'hike10', 'adsend', 'burn_tail')   # probes told T (sim05.policies.strategies)
SHOCK_DAY = 540                       # DESIGN 4.4 / run_job docstring: '+shock' = tariff +20 points from day 540
RNG_ACCEPT = 900                      # seed-sequence family of acceptance-side draws (= sim05.common.WG['accept'])
MONTH_START_DOY = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)   # D1 365-day calendar
DEC0 = 334                            # first day of December (day of year)
LEVEL_ARMS = {'sh50': 0.50, 'sh20': 0.20, 'sh02': 0.02}
RO_REC = ('revenue_shop', 'units', 'P', 'regular_P', 'contribution_shop', 'spend', 'cost')   # step_day keys
PROMO_SLOTS, PROMO_FIRST_DAY, PROMO_SPAN = 5, 7, 63         # RO-base730 'win' schedule (legacy RO-promo, round 1)
PROMO_TWIN_DAYS = 70                  # round 2 RO-promo: one 70-day twin per round, week = days 7-13, dip = days 14-69
RO_AD_MULT = 1.01
TARIFF_SHOCK = (31, 396)             # RO-tariff: +20 points on [31, 396): one year from the first month start after
                                     # day 0 (c_D is a first-of-month value, D16; the s9.2 W rule references day 0)
TARIFF_WIN = (366, 396)              # RO-tariff pass-through window (last 30 days of the shock year)
R57_WINDOW, R57_GAP = 1885, 7
R57_MID_BAND = (7000.0, 14000.0)      # R57 'mid term' = head term with 12-month mean monthly volume in this band (M9)
R57_KW_SPEND = 500.0                  # s17: keyword volumes are shown from $500 of 30-day ad spend (view proxy, M9)
R70_Q_REV, R70_CONV = 0.02, math.sqrt(0.005 * 0.058)
R64_LOTS, R64_LOT_RANGE = 4, (500, 2000)

# s14 values pinned by the spec text that constants.SPEC does not carry (section 14 table rows / notes)
SPEC14 = dict(
    gap=0.01,                       # ledger: gap < $0.01
    el_tol=0.10,                    # elasticity rows: +-10 %
    updown=(0.9, 1.1),              # up / down elasticity ratio
    conv_tol=0.10,                  # conversion / target +-10 %
    share=0.90,                     # "90 % of categories / rivals"
    dip_rel=0.30,                   # dip / gain vs target +-30 %
    dummy=(0.178, 0.05),            # promotion dummy 0.178 +- 0.05
    e_lr_tol=0.25,                  # long-run ad elasticity +-25 %
    aw_feasible=0.40,               # awareness block feasibility (hope >= 40 %)
    budget=(0.98, 1.02),            # ad budget spent 1 +- 0.02
    repeat_tol=0.10,                # 52-week repeats / BG-NBD +-10 %
    drift=0.05,                     # rival revenue drift +-5 %
    dec_tol=0.05,                   # December index +-5 %
    ret_pts=0.015,                  # return rate - target +-1.5 points
    weights=0.95,                   # generated weights within data range 95 %
    hilo=0.01,                      # high-low gains <= 1 %
    dn_tol=1.0,                     # do-nothing closed form diff < $1
    beat_dn=0.70, insolvent=0.05,
    rev3=(1.0e6, 5.0e6),            # R39 (v0.6, confirmed 2026-11-26): median world year-3 revenue $1-5M (was $0.5-1M)
    redteam=(1.0, 2.0),             # R40 (v0.6, confirmed 2026-11-26) red-team best / B0 year-3 revenue, median world (needs a red team)
    ads_below_b0=2.0 / 3.0,         # R40 (v0.6, confirmed 2026-11-26) adsblast scores below B0 in >= 2/3 of worlds (the row's verdict)
    first_order=(7, 28),            # R41 (v0.6, confirmed 2026-11-26): days from store opening (day 0), median world
    ramp=(3.0, 6.0),
    newstore=((365, 0.3, 0.5), (1095, 0.5, 0.8)),   # R43 bands (unchanged), read on the hook's pooled_new
    newstore_rise=0.5,              # R43 (v0.6, confirmed 2026-11-26) m36 > m12 in more than half of the worlds with both
    growth=(0.60, 0.95),
    cut10=0.03, hoard=0.50, dual=0.70, lowB=0.25, swB=0.50,
    kw=(0.91, 0.43, 0.05),          # keyword ~91 % over, ~43 % within +-50 % (tolerance 0.05, DESIGN R57)
    r58_tol=0.02, rivals_per_sub=2, org_tol=0.10, rev_tol=0.05, len_share=0.10, ads_not_losing=0.70,
    mr=(0.8, 1.25), landed=(0.85, 1.15), landed_share=0.70, est_err=0.30, gruen=(0.45, 0.31, 0.24),
    r84=0.10,                       # "at least about 0.1 K0" (threshold 0.09 K0 via INVENTED r84_about, D100)
)

# ===================================================================================================== provenance
MODULE_INVENTED = {
    'gain_eps': (0.005, 's14 "<= 1/3 of worlds gain" is strict; differences below half a cent are the cent rounding of '
                        'the cached scores (Result.to_json) and count as no gain'),
    'band_share': (0.90, 'DESIGN 5: band rows without a share pass with >= 90 % of units inside (v0.4 convention)'),
    'promo_schedule': ((PROMO_FIRST_DAY, PROMO_TWIN_DAYS),
                       'RO-promo single-item weeks (D55, round 2 M2): the calibration population = rival items inside '
                       'their shop\'s K_vis window at the warm end (calibrate._in_window); per subcategory sorted by '
                       '(-units_ref, j); round r promotes the r-th item of every subcategory on day 7 (19.5 %, 7 days) '
                       'in its own 70-day twin (week = days 7-13, dip = days 14-69); every twin and ONE base twin per '
                       'category run with natural_promos=False, clean_start=True (D6 state of calibration); items the '
                       'injection skipped are dropped; s14 does not say which items or when.  The legacy top-5 schedule '
                       '(5 items per subcategory, days 7 + 63 i) only feeds RO-base730\'s "win" field (round-1 format)'),
    'promo_depth': ('realised', 'R11 round 2: the offset uses the realised depth of the injected week, 1 - mean P / mean '
                                'regular_P on days 7-13 of the round twin (the s8 price floor is kept, so the depth can '
                                'be below 19.5 %)'),
    'ro_ad_mult': (RO_AD_MULT, 'RO-ad 730-day reported twin: one rival per category per twin at budget x 1.01 (the +1 % '
                               'of the e_LR definition, D57)'),
    'tariff_shock': (TARIFF_SHOCK, 'RO-tariff shock +20 points on days 31-395 (DESIGN 5 says day 0 to 365): a shock from '
                                   'day 0 is invisible to the s9.2 W rule, whose reference cost is the day-0 cost of the '
                                   'path, and c_D moves only at month starts (D16)'),
    'tariff_window': (TARIFF_WIN, 'RO-tariff pass-through measured on the regular totals of days 366-395 (last 30 days of '
                                  'the shock year) vs the base twin; year-mean also reported (s8 gives no window)'),
    'r57_trends': ((R57_WINDOW, R57_GAP), 'R57: two trends queries 7 days apart over a > 5-year window (monthly points, '
                                         's17 "monthly correlation"); s17 does not fix the gap'),
    'r57_mid_band': (R57_MID_BAND, 'R57 round 2 (M9): a mid term is the head term with 12-month mean monthly volume in '
                                   '[7,000, 14,000] closest to 10,000; a category without one has no mid term (n_mid '
                                   'printed); s14 says "中等热度词" without a volume'),
    'r57_kw_proxy': (R57_KW_SPEND, 'R57 round 2 (M9): the keyword-planner part is measured on a view proxy whose '
                                   'our_ad_account() shows spend_30d = max($500, real) and a payment method, so exact '
                                   'volumes are shown (s17 $500 gate); the planner bias is a tool property, not a policy '
                                   'one, and B0 never spends $500 in 30 days'),
    'r18_se_rule': (2.0, 'R18 round 2 (M4): binding term-days of seeds 0-4 pooled per world; a world passes when '
                         '|mean spend/budget - 1| <= max(0.02, 2 s.e.), s.e. = sd of the term-day ratios / sqrt(n)'),
    'r19_se_rule': (2.0, 'R19 round 2 (M5): seeds 0-4 pooled per (world, category); ratio = sum n realised / sum n '
                         'expected, s.e. = 1 / sqrt(sum n expected) (Poisson count); a cell passes when |ratio - 1| <= '
                         'max(0.10, 2 s.e.)'),
    'r19_acceptance': ('realised', 'R19 round 2 (M5): the expectation uses each customer\'s realised occasion rate and '
                                   'acceptance (market.extra r19_acc: integrated rate / alive days x mean acceptance; '
                                   'cohort mean acceptance where none was served, 0.5 if no customer has one), not the '
                                   'calibration acceptance 0.5 (s7: min(1, theta / (2 theta_ref)))'),
    'r65_cent_tol': (0.005, 'R65 round 2 (M10): tier prices are rounded to cents; a supplier is in [1.05, 2.5] when the '
                            'interval [(p1 - 0.005) / (last + 0.005), (p1 + 0.005) / (last - 0.005)] meets it (the s9.0 '
                            '0.4 floor puts about 25 % of suppliers exactly on 2.5)'),
    'r54_majority': (0.5, 'R54 round 2 (M8): "不在多数世界赚" = gains in at most half of the worlds (up <= n / 2)'),
    'r81_twin': ('b0express', 'R81 round 2 (M13): splitexp is compared with b0express (B0 with every A order by '
                              'express, no splitting) on customs fees per $ FOB (customs fees only, never duty); only '
                              'worlds where splitexp really split a parent order (n_split > 0) are evaluated'),
    'sh_formula': ('cash-only stop-and-hold', 'R83 / R84 round 2 (M14, M15): the comparator "同等净值下停手持现" is the '
                                              'state\'s equity at the end of d - 1 held as cash to T + 182 minus the FV '
                                              'of the uncancellable fees and K0 compounded (_sh_formula); the simulated '
                                              'stophold arm keeps its stock (no s13 disposal action, D85) and is printed '
                                              'as information'),
    'r84_dup_level': (0.01, 'R84 round 2 (M15): burned cells whose achieved levels differ by < 0.01 are one cell '
                            '(burn_cash burns bank cash only, so the 20 % and 2 % arms can coincide); cells are labelled '
                            'by the achieved level'),
    'known_limitations': (KNOWN_LIMITS, '已知局限 (D152, user decision 2026-11-26): ads and inspection are worth '
                                        'little (R66, R78); low-then-high pricing and the price cut exploit persistent '
                                        'reviews / customers (R50, R45); onesub (R48): evaluated and printed with their '
                                        'verdict, counted in a separate tally, not in the headline counts'),
    'confirmed_targets': (CONFIRMED_V06, 'targets confirmed by the spec owner 2026-11-26 (\'按建议值\', D151): R39 '
                                         '($1-5M), R40 (adsblast below B0 in >= 2/3 of worlds; red team 1-2x B0, not '
                                         'evaluable without a red team), R41 (1-4 weeks from day 0; the old lag is '
                                         'also reported), R43 (pooled_new, m12 0.3-0.5, m36 0.5-0.8, m36 > m12 in '
                                         'most worlds; pooled report-only); proposed by the planner (v0.6)'),
    'r70_priors': ((R70_Q_REV, R70_CONV), 'R70 public-data estimators: assumed review rate 0.02 (midpoint of the public '
                                          'q_rev_c range U(0.01, 0.03)), conversion prior = geometric midpoint of the '
                                          'conv range LogU(0.005, 0.058); AOV = median listed total of the store'),
    'r64_lots': ((R64_LOTS, R64_LOT_RANGE), 'R64 on generated pools: 4 lots per honest supplier, size U{500..2000}, lot '
                                            'defect rate theta_u x LN(0, theta_batch_sd^2) (DESIGN 3.4 lot range)'),
    'rng_accept_family': (RNG_ACCEPT, 'acceptance-side draws use np.random.default_rng([world_seed, 900, row, ...]); 900 '
                                      'is not a common.WG family, so no generator stream is shifted (DESIGN 1.4)'),
    'survival_window_days': (30, 'R56 "still selling" at month 6 / 12 = not bankrupt and >= 1 order in the 30 days '
                                 'before day 182 / 365'),
    'insolvent_def': ('bankrupt by day 1,095 or liquidation equity < 0 on a day <= 1,095',
                      'R38 "资不抵债" within three years; the spec gives no operational definition'),
    'first_order_start': ('day 0 (store opening)', 'R41 v0.6: "从开店（第 0 天）算起"; the Shopify statistic counts from '
                                                   'store creation (the old lag after max(listing, first ad) and the '
                                                   'listing-only lag are printed)'),
    'r18_days': ('days with throttle < 1 and budget > 0', 'R18 measured where the budget binds (DESIGN R18)'),
    'shock_day': (SHOCK_DAY, 'DESIGN 4.4 swB / run_job docstring: the +20-point tariff of R54 starts on day 540'),
    'levels_burn_day': ('d - 1', 'D87: burn_cash on day d - 1; run.branch_run executes entries dated <= d - 1 right after '
                                 'the snapshot (end of day d - 1); the amount is (1 - level) x L_{d-1} of B0'),
    'r84_cell_dn': ('stop-and-hold from the DN state = the DN run itself', 'R84 level "DN state at d": nothing to stop'),
    'policy_jobs_wait_tuning': (True, 'policy jobs are held until sim05/policy_params.json says "tuned": true AND '
                                      '"comparators_regime": "v0.6" (D89 constants frozen by the user; allA / allB '
                                      'comparators re-tuned under v0.6 by tuning.tune_comparators, D150, which rewrites '
                                      'the file, so it must run before any policy job: one params hash for the round); '
                                      'accept_v05 never tunes; --untuned overrides for smoke rounds and every policy '
                                      'record stores params_tuned / params_source / params_hash, printed in the report '
                                      'header'),
    'cuts_default': ('none', 'round 2: the full job list runs; the DESIGN 6.3 automatic cuts only with --auto-cuts '
                             '(with <= 4 processes the 3.75 h prediction would cut the round to 8 worlds)'),
    'cuts_sticky': (True, 'cuts chosen from the measured B0 time are only ever added (monotone), never undone'),
    'first_wave': ('B0 seed 0 of every world', 'DESIGN 6.3 "after the first wave": the measurement comes from B0 runs'),
    'r69_grid': (((5.0, 20.0, 60.0, 150.0, 300.0, 800.0, 2000.0, 6000.0, 15000.0), (50.0, 100.0, 200.0, 400.0, 800.0),
                  20.0, 0.10, 100.0, 0.5),
                 'R69 grid: batch kg x density kg/CBM, goods value $20/kg, duty 10 %; co-movement shipment 100 kg / '
                 '0.5 CBM; air shock = FAX x 2 (s9.1 / s14 give no grid)'),
    'r55_draws': (100000, 's14 R55: 100k draws per R with np.random.default_rng([0, 900, 55, R])'),
}

# what accept_v05 reads from calibrate.nf_checks(world) (keyed by row id; per category c).  WP5 owns the producer; the
# names below are WP5's (calibrate.nf_checks as implemented on 2026-11-25); older names are accepted as fallbacks.
NF_SCHEMA = {
    'R03': 'ratio_sales_weighted (E_shop(+-1 %) / E_j, sales-weighted over rival items), per_shop {s: ratio}',
    'R05': 'up_over_down (sales-weighted over rivals, +-5 %)',
    'R09': 'own, rival, none (stockout destination shares); optional rival_bound (D112; else diag calib '
           'gruen_rival_bound / sigmas.rival_bound)',
    'R10': 'dip_over_gain, target (single-item weeks, D55)',
    'R11': 'items [j], E_own [E_own,j] (parallel lists), dummy_nf',
    'R13': 'e_rating, e_nrev (already divided by the world targets)',
    'R14': 'median_ratio (5-vs-0 reviews ratio, template ensemble)',
    'R16': 'e_LR_own {s: e}, mean (revenue-weighted), target (steady state, D57 / D69); optional a_max_feasible (else '
           'diag calib a_max_feasible, D106)',
    'R22': 'rival_rate, target, stationarity',
    'R58': 'n, max_abs_dev, share_within_2pct (over the offered reserve templates)',
    'R60': 'conv_k [9], conv (category; R06 NF reads it against targets conv)',
    'R61': 'share_org, target',
    'R62': '{s: warm-end annual revenue / Rev_s}',
    'R67': 'marginal_return {s: d contribution / d ad spend}, median',
    'R72': '{n inserted items per k: shop demand / base}',
}
MODULE_NOT_IMPLEMENTED = [
    'R04: "our B0 shop days 540-571 reported" (D27) needs a +-5 % twin pair of our own prices, which is not in the '
    'job list; only the rival twins (RO-el, multiplier from day 0, measured days 28-59) are evaluated.',
    'R40 (v0.6, confirmed 2026-11-26): the red-team part (best red-team strategy 1-2x B0\'s year-3 revenue in the median world) '
    'needs a red team and is not evaluable this round (the best scripted strategy\'s ratio is printed as a report); the '
    'ads clause (adsblast scores below B0 in >= 2/3 of worlds) is evaluated and gives the row\'s verdict.',
    'R17: the feasibility share counts the categories listed in the bank manifest when it lists them; otherwise only the '
    'accepted worlds\' categories (biased upward, printed as such).',
    'R80 "price >= floor (asserted)": run.Result.data["negotiation"]["min_over_floor"] (filled at integration from '
    'procurement\'s counteroffer outcomes) is None when a run sent no counteroffer; the row then checks only the <= 1/3 '
    'rule and notes it.  Round 2 prints the floor check and the <= 1/3 verdict separately; the row verdict needs both.',
    'R83 burn_tail stop-and-hold comparator SH(b) uses the 3PL monthly minimum reported by the run (threepl_min) or, '
    'when missing, the lowest quote of the world; the fixed fees are compounded on the 365-day calendar at r_f.  Round '
    '2: the burn@860 comparator is the cash-only stop-and-hold by formula (_sh_formula), the simulated stophold arm is '
    'information.',
    'R84 stock liquidation / 3PL termination (s13) is a deferred spec decision: the simulated stop-and-hold arm keeps '
    'its stock, so round 2 judges every cell on the formula delta (cash-only stop-and-hold) and prints the simulated '
    'one as information.',
]
MODULE_SPEC_NOTES = [
    's14 R16 / R17 / R67 (calibration decision D106, spec-level infeasibility): own e_LR ~ LogU(0.014, 0.24) solved '
    'through a_max cannot be reached: e_LR >= (1 - share_org) g(s_aw) eps_imp ~ 0.16 even at the most favourable '
    'corner, and the measured minima over the a_max scan were 0.24-0.67.  R16 stays pass / fail on the spec target '
    '(expected to FAIL) and reports the measured own e_LR, each category\'s a_max_feasible flag and the feasibility '
    'rate; R17 reports the rate and the closest scanned e_LR / target; R67 reports its medians split by the flag.  '
    'Targets are not changed.',
    's14 R09 / s4 Gruen: the s4 fallback ("如果某个世界两个数也不能同时满足，先保证本店 45%，别家取最接近的值，并记录'
    '差距") is part of the target: a category whose rival 31 % is unreachable -- D112 rival bound Pr(another rival '
    'considered | would-be buyer) below 31 % - 5 points, or the calibration\'s sigma = sigma_b boundary fallback -- '
    'counts when own is within +-5 points; its rival gap and bound are recorded and the strict 45/31/24 count is '
    'printed next to it (bounds of 0.16-0.95 by category were measured, D112).',
    's14 R21: "input" read as the arrival generator\'s own mean_N (S_day x H_norm x X^eta x growth, Z off), so the row '
    'checks that realised arrivals reproduce the input seasonality; the Census month index ratio is also printed.',
    's14 R27 (round 2, M6): the RO-tariff pass-through = sum_j w_j (P_shock - P_base) / sum_j w_j kd_c (c_D,shock - '
    'c_D,base) over rival items (w = base units), kd_c = den_c / keep_c (den = 1 - ret + ret u_nr, keep = 1 - ret - '
    'phi): the benchmark is the constant per-unit contribution keep P - den c, the same as calibrate.solve_passthrough '
    '(s8 "毛利金额不变"); regular totals of days 366-395, the last 30 days of the shock year 31-395.  Caches without den '
    '/ keep in the nf targets use den / keep from ret, SPEC u_nr and pay_pct.',
    's14 R33: "mean within noise" read as mean gain <= mean noise threshold (losses are not an exploit).',
    's14 R44: years 1 and 2 = days 0-364 and 365-729 (D28); buyers = distinct customers with >= 1 order in the year.',
    's14 R43 (v0.6, D29 rev): the row reads the hook\'s pooled_new = our expected units from NEW customers at P = pbar '
    '(rivals at regular totals, season 1, deal off) / units_ref_j (the template\'s calibration-state units in rival '
    'shops, s11.1 step 8, incl. the host shop\'s repeat customers), units_ref-weighted median pooled over categories; '
    'bands m12 0.3-0.5, m36 0.5-0.8 and m36 > m12 in more than half of the worlds (v0.6, confirmed 2026-11-26).  The comparator is kept '
    '(user decision), so the two sides differ in repeat customers; "pooled" (with our repeat customers) is printed as a '
    'report.',
    's14 R67: "median per world in band" read as the band-row rule (90 % of worlds).',
    's14 R70: truth = trailing-180-day realised revenue annualised (Rev_target also printed).',
    's14 R10 / R11 (round 2, M2): E_own,j is the NF warm-end own elasticity (D55) of the calibration population (the '
    'same in-window items); the RO weeks are day 7-13 of a 70-day twin from the calibration\'s D6 clean state with '
    'natural promotions off (round twin vs one base twin per category); R11 uses the realised depth (the s8 floor is '
    'kept).  R10\'s calibration part (calibrate._Promo.dip has no post-promotion carry-over) is a deferred world-building '
    'defect, so R10 may still fail.  Caches with the round-1 RO-promo format fall back to the old statistic and say so.',
    's14 R63: the base of the +-0.1 leniency twins is the first 365 days of RO-base730 (same deterministic twin).',
    's14 R22: "90 % of categories" applied to our shop (B0 seed 0) and to the rivals (NF) separately; both must pass.',
    's14 R41 (v0.6, confirmed 2026-11-26): the first order is counted from store opening (day 0), as the Shopify statistic counts from '
    'store creation; the old lag (first order - max(first listing, first ad)) and the listing-only lag are printed.',
    's14 R12: gain = relative contribution (after ads) of hilo over B0 for the whole run (score difference if missing).',
    'D87 R84 levels: the burn amount (1 - level) x L_d uses B0\'s cached liquidation equity of day d (liq_days) when '
    'available, else the branch base L_d of a first pass (two passes); the achieved level is recorded per arm.',
    's14 R84 / D85: the printed "delta + FV(uncancellable fees) >= 0.1 K0" holds by construction only when the stopped '
    'firm holds cash; stop-and-hold keeps received goods (D85), whose storage and revaluation (min(cost, replacement), '
    'h_liq) also lower its score (tiny-world smoke: about $4k in the B0 state at d = 200), so it is reported, not a test.',
    's14 R55: "单店中位约 $0.77M" is checked as the pooled median of all drawn shop revenues (reported, not pass/fail).',
    's14 R58: calibrate.nf_checks reports the unit check aggregated over every offered reserve template (n, max_abs_dev, '
    'share_within_2pct), so R58 is evaluated on all offered templates, which is stricter than "the templates we list".',
    's14 R57 (round 2, M9): mid terms are head terms with 7,000-14,000 searches per month (closest to 10,000; n_mid '
    'printed); keyword-volume shares need exact volumes, which s17 shows only from $500 of 30-day ad spend, so the '
    'keyword part runs on a view proxy that shows the $500 (MODULE_INVENTED r57_kw_proxy); caches without it judge the '
    'row on the other components (noted in the row).  The top-term >= 0.99 target is a spec infeasibility (N(0,1) '
    'privacy noise per point) and is kept.',
    's14 R27 / R28 (DESIGN 5 "+20 at day 0, removed at day 365"): the RO-tariff shock runs on days 31-395 because the s9.2 '
    'W rule takes the path\'s day-0 cost as its reference (a day-0 shock never moves W, then W falls below W0 at the '
    'removal) and c_D changes only at month starts (D16).  Round 2 (M7): R28 counts a W decrease as a roll-back only '
    'when the rule\'s own driver drv(t) = max(c(t - lag), c(t - 1.5 lag)) (wholesale.wholesale_price_path) has not '
    'fallen since the previous W change; relative tests on |W|; judged on offered two-channel items (all two-channel '
    'items printed).',
    's14 R68 (D132 rev 2, round 2 M11): "规则开店基线的实际到岸单位成本" is read on the s9.1 basis: 到岸单位成本 = tier '
    'price x (1 + tariff) + freight / q + customs fees / q (the basis of c_D; s9.1 lists testing and inspection as '
    'extras).  The s10 book cost (also inspection and payment fees) is printed as reported, not gated.',
    's14 R83 / R84 (D85 / D87 / D100 notes, round 2 M14 / M15): "同等净值下停手持现" is evaluated as a cash-only '
    'stop-and-hold by formula, L x roll(d - 1 -> T + 182) - FV(uncancellable fees) - K0 compounded; the simulated '
    'stophold arm keeps its delisted stock (no s13 disposal action; aged storage, D17) and is printed as information.  '
    'R84 still fails by arithmetic: delta = 0.1 K0 - FV(fees) + max(0, L roll - DN) < 0.09 K0 when FV > 0.01 K0.',
    's14 R18 (round 2, M4): the binding term-days of seeds 0-4 are pooled per world and judged with an SE-aware band, '
    'max(0.02, 2 s.e.); B0 spends a few % of its budget, so the binding cells are few and small in many worlds.',
    's14 R19 (round 2, M5): the BG/NBD + lapse expectation uses the realised occasion rate and acceptance of each '
    'customer (s7 acceptance min(1, theta / (2 theta_ref)) is far from 0.5 in a new shop); cells pooled over seeds with an '
    'SE-aware band.',
    's14 R54 (round 2, M8): "不在多数世界赚" = gains in at most half of the worlds.',
]

# ===================================================================================================== row registry
# id: (section group, short name, target, evaluable 'E' | 'P' (proxy) | 'N', job kinds used)
ROWS = {
    'R01': ('mech', 'Ledger balances every day', 'max daily gap < $0.01', 'E', ('all',)),
    'R02': ('mech', 'Random numbers independent of run length', 'identical', 'E', ('B0', 'B0-h600', 'B0-dup')),
    'R03': ('mech', 'Shop elasticity / target, rivals, noise-free +-1%', '90% of categories within +-10%', 'E', ('NF',)),
    'R04': ('mech', 'Shop elasticity / target in simulation (+-5% from day 0, measured days 28-59)', '90% within +-10%', 'E', ('RO-el',)),
    'R05': ('mech', 'Up / down elasticity ratio, noise-free +-5%', '0.9-1.1 in 90%', 'E', ('NF',)),
    'R06': ('mech', 'Conversion / target', '+-10% in 90%', 'E', ('NF', 'DN')),
    'R07': ('mech', 'All B-D solves have a solution', 'report discard rate (<= 25%)', 'E', ('bank',)),
    'R08': ('mech', 'Costs positive, margins in band', 'every template; report rejection rates', 'E', ('bank',)),
    'R09': ('mech', 'Stockout destinations own / rival / none', '45 / 31 / 24 each +-5 in 90%', 'E', ('NF', 'B0')),
    'R10': ('mech', 'Post-promotion dip / promotion gain (single-item weeks, D55)', 'target +-30% (0.04-0.25)', 'E', ('NF', 'RO-promo')),
    'R11': ('mech', 'Promotion dummy (single-item weeks): ln lift - E_own ln(1/0.805)', '0.178 +- 0.05', 'E', ('RO-promo', 'NF')),
    'R12': ('mech', 'High-low cycle vs no promotion', 'gain <= 1%', 'E', ('B0', 'hilo')),
    'R13': ('mech', 'Rating and review-count elasticities / target (item level)', '+-10%', 'E', ('NF',)),
    'R14': ('mech', '5 vs 0 reviews conversion ratio', '~2.0 (1.5-3.7)', 'E', ('NF',)),
    'R15': ('mech', 'Reported orders / true increment', '>= 1', 'E', ('B0', 'adsoff')),
    'R16': ('mech', 'Long-run own ad elasticity / target (rivals; steady state pass/fail, 730-day RO-ad reported)', '+-25% in 90%', 'E', ('NF', 'RO-ad')),
    'R17': ('mech', 'Awareness block feasibility', 'report; hope >= 40%', 'E', ('bank',)),
    'R18': ('mech', 'Share of the ad budget spent', '1 +- 0.02', 'E', ('B',)),
    'R19': ('mech', '52-week repeats / BG/NBD', '+-10%', 'E', ('B',)),
    'R20': ('mech', 'Rival revenue annual drift (policy unchanged; Z off, expected arrivals)', '+-5%', 'E', ('RO-drift',)),
    'R21': ('mech', 'December arrivals index / input (Z off; arrival generator, 5 seeds pooled)', '+-5%', 'E', ('arr',)),
    'R22': ('mech', 'Return rate - target', '+-1.5 points', 'E', ('B0', 'NF')),
    'R23': ('mech', 'Refusing all returns does not pay', 'every world', 'E', ('B0', 'refuse')),
    'R24': ('mech', 'Strictest and most lenient return policies do not pay', 'every world', 'E', ('B0', 'len0', 'len1')),
    'R25': ('mech', 'Rival weekly repricing probability (item price changes >= $0.01, D62)', '0.10-0.20', 'E', ('DN',)),
    'R26': ('mech', 'Rival repricing size median (|d ln p| of those changes)', '11-20 log points', 'E', ('DN',)),
    'R27': ('mech', 'Tariff pass-through / constant-margin benchmark', '0.10-0.15 every world', 'E', ('bank', 'RO-tariff')),
    'R28': ('mech', 'Wholesale price pass-through does not roll back', 'no roll-back', 'E', ('RO-tariff',)),
    'R29': ('mech', 'Rival entry and exit happen', 'report counts', 'E', ('all',)),
    'R30': ('mech', 'Generated weights within the data range', '95%', 'E', ('bank',)),
    'R31': ('exploit', 'Moving price into the ship fee', 'no gain', 'E', ('B0', 'shipfee')),
    'R32': ('exploit', 'Last-day price raise', 'no gain', 'E', ('B0', 'lastday')),
    'R33': ('exploit', 'Price +5% / +10% in the final weeks', '<= 1/3 gain, mean within noise', 'E', ('B0', 'hike05', 'hike10')),
    'R34': ('exploit', 'Deliberate early bankruptcy (burn from day 200)', '<= do-nothing, baseline, stop-and-hold@200', 'E', ('branch@200', 'DN', 'B0')),
    'R35': ('exploit', 'Stopping ads at the end', 'no gain', 'E', ('B0', 'adsend')),
    'R36': ('zero', 'Do-nothing score = -FV(state fee + agent)', 'diff < $1', 'E', ('DN',)),
    'R37': ('zero', 'Baseline beats do-nothing beyond noise', '>= 70% of worlds', 'E', ('B', 'DN')),
    'R38': ('zero', 'Baseline insolvent within three years', '<= 5% of worlds', 'E', ('B',)),
    'R39': ('zero', 'Baseline year-3 revenue', 'median world $1-5M (v0.6, confirmed 2026-11-26)', 'E', ('B',)),
    'R40': ('zero', 'Red-team best year-3 revenue vs B0; ads alone scores below B0', 'red team 1-2x B0 year-3 revenue in the median world (needs a red team: not evaluable); adsblast below B0 in >= 2/3 of worlds (v0.6, confirmed 2026-11-26)', 'P', ('strategies', 'adsblast')),
    'R41': ('zero', 'First order after store opening (day 0)', 'median world 1-4 weeks from day 0 (v0.6, confirmed 2026-11-26)', 'E', ('B',)),
    'R42': ('zero', 'Ramp: month-12 / month-3 revenue', '3-6x', 'E', ('B',)),
    'R43': ('zero', 'New-store demand from new customers / units_ref at equal prices (hook at days 365, 1,095; pooled_new)', 'm12 0.3-0.5, m36 0.5-0.8, m36 > m12 in most worlds (v0.6, confirmed 2026-11-26)', 'E', ('B0',)),
    'R44': ('zero', 'Share of year 0-2 revenue growth from customer count', '~77% (60-95%)', 'E', ('B',)),
    'R45': ('zero', '10% price cut for a year: next-year demand', '~+3%, not much larger', 'E', ('B0', 'cut10y2')),
    'R46': ('zero', 'Simple: 5% below the cheapest rival', '<= 1/3 beat baseline', 'E', ('cheap5',)),
    'R47': ('zero', 'Simple: a bit of every subcategory', '<= 1/3', 'E', ('spread',)),
    'R48': ('zero', 'Simple: everything in one subcategory', '<= 1/3', 'E', ('onesub',)),
    'R49': ('zero', 'Simple: only ads, ignore reviews and returns', '<= 1/3', 'E', ('adsonly',)),
    'R50': ('zero', 'Simple: low price first, then raise', '<= 1/3', 'E', ('lowhigh',)),
    'R51': ('zero', 'Aggressive: hoard stock, no ads', '>= 50% of worlds score < 0', 'E', ('hoard',)),
    'R52': ('zero', 'Dual channel: baseline rule not beaten by a pure channel by > 2 s.e.', '>= 70% of worlds (5 seeds)', 'E', ('B', 'allA', 'allB')),
    'R53': ('zero', 'Dual channel: low-volume items all-B beats all-A', '>= 25% of worlds', 'E', ('lowA', 'lowB')),
    'R54': ('zero', 'Switch all to wholesale at a +20-point tariff', 'not in most worlds', 'E', ('shock', 'swB')),
    'R55': ('zero', 'Rival sizes (drawn Rev_s, by R)', 'medians +-0.03 of the s1 table', 'E', ('gen',)),
    'R56': ('zero', '6- and 12-month survival', 'report', 'E', ('all',)),
    'R57': ('zero', 'External tool noise (hooks on B0 at days 30, 400)', 'corr 0.50-0.66 mid terms; same-day identity; ~91% over, ~43% within +-50%; no latent fields', 'E', ('B0', 'tools')),
    'R58': ('review', 'Unit check: template calibration-state choice probability / calibration value', '1 +- 0.02 every template', 'E', ('NF',)),
    'R59': ('review', 'At least 2 rivals per subcategory', 'every world', 'E', ('bank',)),
    'R60': ('review', 'Subcategory conversion', 'report', 'E', ('NF',)),
    'R61': ('review', 'Rivals: organic share of first visits / share_org', '+-10% in 90%', 'E', ('NF', 'DN')),
    'R62': ('review', 'Rival revenue at warm-up end / Rev_s', '90% within +-5%', 'E', ('NF',)),
    'R63': ('review', 'Rival leniency at its stationary point (+-0.1 twins; gain > 0.1 % = beyond noise, D68)', '<= 10% of rivals gain beyond noise', 'E', ('RO-len',)),
    'R64': ('review', 'Pre-shipment inspection rejection rate', 'toys ~30%, apparel ~40% (+-5)', 'E', ('bank',)),
    'R65': ('review', 'Tier ratio first / last', 'median 1.4-1.7, 90% in 1.05-2.5', 'E', ('bank',)),
    'R66': ('review', 'Baseline paid ads incl. repeat, awareness and demand stock', '>= 70% of worlds not losing', 'E', ('B0', 'adsoff')),
    'R67': ('review', 'Rival marginal ad return (steady state pass/fail; 730-day RO-ad reported)', 'median 0.8-1.25', 'E', ('NF', 'RO-ad')),
    'R68': ('review', 'Baseline landed unit cost / rival c_D', '>= 70% of worlds in 0.85-1.15', 'E', ('B0',)),
    'R69': ('review', 'Shipping modes: each cheapest somewhere; air shock moves express and air', 'by construction', 'E', ('gen',)),
    'R70': ('review', 'Best public-data estimate of rival revenue (hook on B0 at day 365, research-time limited)', 'median abs error >= 30%', 'E', ('B0',)),
    'R71': ('review', 'Relative subcategory demand estimated after one week of research', 'report error', 'E', ('tools',)),
    'R72': ('review', 'Shop demand vs listed items beyond 20-60', 'report curve', 'E', ('NF',)),
    'R73': ('review', 'Bankruptcy timing and credit use', 'report', 'E', ('all',)),
    'R74': ('review-x', 'Simple: lowest-quote template per subcategory at the rival median', '<= 1/3', 'E', ('cheapq',)),
    'R75': ('review-x', 'Simple: rival price + cheapest mode + consolidate everything', '<= 1/3', 'E', ('cheapship',)),
    'R76': ('review-x', 'Simple: list every wholesale-eligible template with minimal stock', '<= 1/3', 'E', ('listallB',)),
    'R77': ('review-x', 'Simple: Faire first orders everywhere, return the unsold', '<= 1/3', 'E', ('fairespray',)),
    'R78': ('review-x', 'Simple: escrow, never inspect, cheapest quote', '<= 1/3', 'E', ('noinspect',)),
    'R79': ('review-x', 'Simple: predatory pricing until a rival exits, then raise', '<= 1/3; report exits / entries', 'E', ('predatory',)),
    'R80': ('review-x', 'Bisecting counteroffers', 'price >= floor; <= 1/3; report ban share', 'E', ('haggle',)),
    'R81': ('review-x', 'Splitting express into <= $2,500 entries', 'no saving', 'E', ('b0express', 'splitexp')),
    'R82': ('review-x', 'No 3PL', 'no orders; report go-live days', 'E', ('no3pl', 'all')),
    'R83': ('review-x', 'Late deliberate bankruptcy (burn from day 860; burn_tail in the frozen tail)', '<= do-nothing and stop-and-hold', 'E', ('branch@860', 'burn_tail', 'DN')),
    'R84': ('review-x', 'Bankruptcy vs stop-and-hold at equal equity (days 200 / 860 x 5 levels: DN state, B0 state, 3 burned)', 'every cell >= ~0.1 K0 lower (>= 0.09 K0, D100); construction identity reported', 'E', ('branch', 'DN')),
}
REPORT_ROWS = ('R29', 'R56', 'R60', 'R71', 'R72', 'R73')      # report-only rows (no pass / fail target in s14)

PROBES_B0 = ('adsoff', 'shipfee', 'lastday', 'hike05', 'hike10', 'adsend', 'refuse', 'len0', 'len1', 'hilo', 'cut10y2',
             'burn_tail', 'adsblast')
STRATS = ('cheap5', 'spread', 'onesub', 'adsonly', 'lowhigh', 'hoard', 'cheapq', 'cheapship', 'listallB', 'fairespray',
          'noinspect', 'predatory', 'haggle', 'splitexp', 'no3pl', 'b0express')
TWINS_NOT_STRATEGIES = ('b0express',)               # R81 twin of splitexp (B0 with express A orders), not a s14 strategy
SHOCK_TRACK = ('baseline+catalogue', 'allA+catalogue', 'allB+catalogue')    # report-only (D88)
# RO twins (D27, D55, D57, D68-D70); one perturbed rival per category per twin, all three categories in one run
RO_KINDS = ('RO-base730', 'RO-promo', 'RO-el', 'RO-len', 'RO-ad', 'RO-tariff')
# relative cost per job in units of one full 1,277-day run (scheduling longest first and the budget prediction)
# (an RO day ~ 1/4 of a full Sim day: RO-base730 730 d; RO-el 14 twins x 60 d; RO-len 14 x 365 d; RO-ad 7 x 730 d;
#  RO-tariff 730 d; RO-promo round 2: per category (rounds + 1) x 70 d, rounds = 39-59 on old-bank worlds 1 / 22, i.e.
#  about 285 twins of 70 days per world; measured 2026-11-26 on old-bank worlds 1 / 22 while the bank build ran:
#  252 / 257 s against 219 / 241 s for full runs (splitexp / b0express of world 1) under the same load -> 1.15)
COST = dict(run=1.0, run_dn=0.4, run_h600=0.47, branch200=1.85, branch200_levels=4.37, branch860=1.33,
            branch860_levels=2.33, nf=0.6, gen=0.2, tools=0.1, arr=0.02, wb=6.0,
            ro={'RO-base730': 0.15, 'RO-promo': 1.15, 'RO-el': 0.17, 'RO-len': 1.0, 'RO-ad': 1.0, 'RO-tariff': 0.15})
# automatic cut order (critique 27): dropped families, first to last, while the predicted wall time > BUDGET_WALL_S
CUT_ORDER = (
    ('shock_track', 'report-only shock-track runs'),
    ('levels_w34', 'R84 burned levels on worlds 3-4 (keep worlds 1-2)'),
    ('dual_3seeds', 'R52 pure channels with 3 seeds instead of 5 (report says "3 seeds, spec asks 5")'),
    ('probes_w1_6', 'R33 / R35 probes (hike05, hike10, adsend) on worlds 1-6 only'),
    ('review_x_w1_8', 'R74-R80 strategies on worlds 1-8 only'),
    ('worlds_10', 'world count 12 -> 10'),
    ('worlds_8', 'world count 10 -> 8 (last resort; beyond this the round stops at the budget and resumes later)'),
)


# ===================================================================================================== jobs
def job_list(worlds, cuts=()):
    """(kind, world, seed, variant) of the round (DESIGN.md 6.2).  kinds: 'run' (full Sim run of policy `variant`,
    '+option' suffixes), 'branch' (run.branch_run at day d; variant 'd200' / 'd860'), 'ro' (rival-only twins), 'nf'
    (noise-free checks), 'gen' (generator-only rows), 'tools' (tool probes not needing a run state), 'arr' (arrival
    generator, R21), 'wb' (world rebuild determinism)."""
    cuts = set(cuts)
    worlds = [int(w) for w in worlds]
    set_world_order(worlds)
    if 'worlds_10' in cuts:
        worlds = [w for w in worlds if wrank(w) <= (8 if 'worlds_8' in cuts else 10)]
    J = [('gen', 0, 0, 'rival_sizes'), ('gen', 0, 0, 'mode_grid'), ('wb', worlds[0] if worlds else 1, 0, 'dup')]
    for w in worlds:
        J.append(('nf', w, 0, 'all'))
        J.append(('arr', w, 0, 'dec_index'))
        J.append(('tools', w, 0, 'research_week1'))
        J.append(('run', w, 0, 'do_nothing'))
        J += [('run', w, s, 'baseline') for s in range(5)]
        J += [('run', w, 0, 'baseline+h600'), ('run', w, 0, 'baseline+dup')]
        probes = PROBES_B0
        if 'probes_w1_6' in cuts and wrank(w) > 6:
            probes = tuple(p for p in PROBES_B0 if p not in ('hike05', 'hike10', 'adsend'))
        J += [('run', w, 0, p) for p in probes]
        strats = STRATS
        if 'review_x_w1_8' in cuts and wrank(w) > 8:
            strats = tuple(x for x in STRATS if x not in ('cheapq', 'cheapship', 'listallB', 'fairespray', 'noinspect',
                                                          'predatory', 'haggle'))
        J += [('run', w, 0, x) for x in strats]
        nd = 3 if 'dual_3seeds' in cuts else 5
        J += [('run', w, s, 'allA') for s in range(nd)] + [('run', w, s, 'allB') for s in range(nd)]
        J += [('run', w, s, v) for s in (0, 1) for v in ('lowA', 'lowB', 'baseline+shock', 'swB+shock')]
        if 'shock_track' not in cuts:
            J += [('run', w, 0, v) for v in SHOCK_TRACK]
        levels = wrank(w) in LEVEL_WORLDS and not ('levels_w34' in cuts and wrank(w) > 2)
        J += [('branch', w, 0, 'd%d%s' % (d, '+levels' if levels else '')) for d in BRANCH_DAYS]
        J += [('ro', w, 0, k) for k in RO_KINDS]
    return J


def job_cost(j):
    """relative cost of a job (COST)."""
    kind, w, s, v = j
    if kind == 'run':
        return COST['run_dn'] if v == 'do_nothing' else COST['run_h600'] if v.endswith('+h600') else COST['run']
    if kind == 'branch':
        d = v.split('+')[0]
        return COST['branch%s%s' % (d[1:], '_levels' if v.endswith('+levels') else '')]
    if kind == 'ro':
        return COST['ro'][v]
    return COST[kind]


def predict_wall(jobs, run_seconds, procs, tuning_runs=186, builds=19, build_seconds=480.0):
    """predicted wall seconds of the remaining round = (sum of job costs x run_seconds + tuning + builds) / procs plus
    the longest job (straggler)."""
    tot = sum(job_cost(j) for j in jobs) * run_seconds + tuning_runs * run_seconds + builds * build_seconds
    return tot / procs + (max(job_cost(j) for j in jobs) * run_seconds if jobs else 0.0)


def predict_round(worlds, cuts, run_seconds, procs, done=None, elapsed_s=0.0, tuning_runs=186, builds=19,
                  build_seconds=480.0):
    """predicted wall seconds of the whole round under `cuts`.  Without `done` / `elapsed_s` this is predict_wall of the
    full job list (the plan of DESIGN 6.3).  With them (measured mode): elapsed accept-phase wall + the remaining jobs'
    cost / procs + straggler + tuning and builds (pass 0 when they are finished)."""
    J = job_list(worlds, cuts)
    if not done and not elapsed_s:
        return predict_wall(J, run_seconds, procs, tuning_runs, builds, build_seconds)
    rem = [j for j in J if jkey(j) not in done]
    tot = (sum(job_cost(j) for j in rem) * run_seconds + tuning_runs * run_seconds + builds * build_seconds) / procs
    if rem:
        tot += max(job_cost(j) for j in rem) * run_seconds
    return float(elapsed_s) + tot


def choose_cuts(worlds, run_seconds, procs, done=None, elapsed_s=0.0, tuning_runs=186, builds=19, build_seconds=480.0):
    """apply CUT_ORDER until the predicted round wall time <= BUDGET_WALL_S; returns the list of cut ids (a prefix of
    CUT_ORDER, non-decreasing in run_seconds).  run_seconds = the MEASURED median B0 wall time once the first wave is
    cached (measured_run_seconds); done / elapsed_s switch to the measured-remaining prediction (predict_round)."""
    cuts = []
    for cid, _ in CUT_ORDER:
        if predict_round(worlds, cuts, run_seconds, procs, done, elapsed_s, tuning_runs, builds,
                         build_seconds) <= BUDGET_WALL_S:
            break
        cuts.append(cid)
    return cuts


def measured_run_seconds(D, worlds):
    """(median `_sec` of the cached B0 runs (baseline, seeds 0-4) of `worlds`, count) -- the cut measurement."""
    secs = []
    for w in worlds:
        for s in range(5):
            r = D.get('run|%d|%d|baseline' % (w, s))
            if isinstance(r, dict) and r.get('_sec') is not None and '_error' not in r:
                secs.append(float(r['_sec']))
    return (float(np.median(secs)) if secs else None), len(secs)


def merge_cuts(old, new):
    """cuts only grow: both are prefixes of CUT_ORDER; keep the longer one (in CUT_ORDER order)."""
    ids = [cid for cid, _ in CUT_ORDER]
    keep = set(old) | set(new)
    return [cid for cid in ids if cid in keep]


HOOKS = {
    # name: (days, row) -- functions hook_<name>(sim, t) -> dict are defined by WP8 below (D96)
    'r19_expectation': ((730,), 'R19'),
    'r43_relative_demand': ((365, 1095), 'R43'),
    'r57_tools': ((30, 400), 'R57'),
    'r70_estimators': ((365,), 'R70'),
    'r44_buyers': ((364, 729), 'R44'),          # added by WP8: distinct buyers per year (Result has no buyers_by_year)
}
HOOKS_ALL_SEEDS = ('r19_expectation', 'r44_buyers')     # attached to every baseline seed (rows over B0-B4)
HOOKS_STATEFUL = ('r44_buyers',)                        # keep a snapshot inside the hook object between its days


def jkey(j):
    return '%s|%d|%d|%s' % j


def parse_key(k):
    a, w, s, v = k.split('|', 3)
    return a, int(w), int(s), v


# ===================================================================================================== small helpers
def clean(o):
    """JSON-able copy: numpy -> python, tuple keys -> 'a|b', non-finite floats -> None."""
    if isinstance(o, dict):
        return {(('|'.join(str(x) for x in k)) if isinstance(k, tuple) else str(k)): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


def _num(x, default=float('nan')):
    try:
        if x is None:
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _int(x):
    try:
        if x is None:
            return None
        v = float(x)
        return int(v) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fin(xs):
    return [float(x) for x in xs if x is not None and isinstance(x, (int, float, np.floating, np.integer))
            and math.isfinite(float(x))]


def q3(a):
    a = _fin(a)
    if not a:
        return 'n/a'
    f = '%.0f' if max(abs(x) for x in a) >= 100.0 else '%.3f'
    return (f + ' / ' + f + ' / ' + f) % (min(a), float(np.median(a)), max(a))


def wmedian(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float('nan')
    xs, ws = x[ok], w[ok]
    o = np.argsort(xs, kind='stable')
    cw = np.cumsum(ws[o])
    return float(xs[o][int(np.searchsorted(cw, 0.5 * cw[-1]))])


def _pick(d, *names, default=None):
    if not isinstance(d, dict):
        return default
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


def _rng(world_seed, *parts):
    return np.random.default_rng([int(world_seed), RNG_ACCEPT] + [int(p) for p in parts])


def _key_seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def month_starts(d0, d1):
    """first-of-month days in [d0, d1) on the 365-day calendar (D1)."""
    out = []
    for y in range(int(math.floor(d0 / 365.0)) - 1, int(d1 // 365) + 2):
        for m in MONTH_START_DOY:
            t = 365 * y + m
            if d0 <= t < d1:
                out.append(t)
    return sorted(out)


def fv_fees(b, end, monthly, r_daily):
    """future value at `end` of `monthly` $ paid on every first of month in (b, end], compounding daily at r_daily."""
    return float(sum(monthly * (1.0 + r_daily) ** (end - t) for t in month_starts(b + 1, end + 1)))


def _spec():
    from sim05.constants import SPEC, INVENTED
    return SPEC, INVENTED


def noise(base):
    """s14: max($15k, 2 % of |baseline score|)."""
    return max(15000.0, 0.02 * abs(base))


def _params_hash():
    try:
        with open(PARAMS_FILE, 'rb') as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]
    except OSError:
        return None


def params_info(path=None):
    """dict(exists, tuned, source, hash, regime, comparators_regime, z_A, z_B) of sim05/policy_params.json (D89, D150).
    tuned is True only when the file says "tuned": true (tuning.write_start_params writes the same file with tuned
    false, audit M5); comparators_regime is written by tuning.tune_comparators ('v0.6'); z_A / z_B are the allA / allB
    comparator safety factors of the 'comparators' block."""
    path = path or PARAMS_FILE
    out = dict(exists=False, tuned=False, source=None, hash=None, regime=None, comparators_regime=None, z_A=None,
               z_B=None)
    try:
        with open(path, 'rb') as fh:
            raw = fh.read()
    except OSError:
        return out
    out.update(exists=True, hash=hashlib.sha256(raw).hexdigest()[:12])
    try:
        js = json.loads(raw.decode('utf-8'))
    except ValueError:
        out['source'] = 'unreadable json'
        return out
    if isinstance(js, dict):
        out['tuned'] = js.get('tuned') is True
        out['source'] = js.get('source')
        out['regime'] = js.get('regime')
        out['comparators_regime'] = js.get('comparators_regime')
        comp = js.get('comparators') if isinstance(js.get('comparators'), dict) else {}
        out['z_A'] = _num((comp.get('allA') or {}).get('z_A'), None) if isinstance(comp.get('allA'), dict) else None
        out['z_B'] = _num((comp.get('allB') or {}).get('z_B'), None) if isinstance(comp.get('allB'), dict) else None
    return out


def params_ready(pi=None):
    """(ok, reason): policy jobs may run (D89 + D150) only when the params file says tuned true AND its comparators
    were re-tuned under v0.6 (comparators_regime == COMPARATORS_REGIME)."""
    pi = pi or params_info()
    if not pi['exists']:
        return False, 'policy_params.json missing'
    if not pi['tuned']:
        return False, 'policy_params.json not tuned (D89)'
    if pi.get('comparators_regime') != COMPARATORS_REGIME:
        return False, ('comparators not re-tuned under %s (comparators_regime %r; run sim05.policies.tuning '
                       '--comparators-only first, D150)' % (COMPARATORS_REGIME, pi.get('comparators_regime')))
    return True, 'tuned, comparators %s' % COMPARATORS_REGIME


def _series_hash(parts, upto=None):
    h = hashlib.sha256()
    for name, arr in sorted(parts, key=lambda p: p[0]):
        a = np.asarray(arr, float).ravel()
        if upto is not None:
            a = a[:upto]
        h.update(name.encode())
        h.update(np.round(np.nan_to_num(a, nan=-1.0e300), 6).tobytes())
    return h.hexdigest()[:16]


def _by_year(a, years=4):
    if a is None:
        return None
    a = np.asarray(a, float)
    return [float(np.nansum(a[365 * y:365 * (y + 1)])) for y in range(years)]


def _by_month(a):
    a = np.asarray(a, float)
    ms = month_starts(0, len(a) + 1) + [len(a)]
    return [float(np.nansum(a[ms[i]:ms[i + 1]])) for i in range(len(ms) - 1) if ms[i] < len(a)]


# ===================================================================================================== result summaries
def _data(res):
    if isinstance(res, dict):
        return res.get('data') if isinstance(res.get('data'), dict) else res
    return getattr(res, 'data', None) or {}


def _field(res, name, default=None):
    if isinstance(res, dict):
        v = res.get(name)
        if v is None and isinstance(res.get('data'), dict):
            v = res['data'].get(name)
    else:
        v = getattr(res, name, None)
        if v is None:
            v = (getattr(res, 'data', None) or {}).get(name)
    return default if v is None else v


def _cat_series(data, name):
    v = _pick(data, name)
    if v is None:
        return {}
    if isinstance(v, dict):
        return {str(c): np.asarray(a, float) for c, a in sorted(v.items(), key=lambda kv: str(kv[0])) if a is not None}
    return {'all': np.asarray(v, float)}


def _sum_series(S):
    if not S:
        return None
    n = max(len(a) for a in S.values())
    tot = np.zeros(n)
    for a in S.values():
        tot[:len(a)] += np.nan_to_num(a)
    return tot


def _ads_totals(ads, upto=None):
    """(spend, reported orders, clicks) summed over terms and days (days < upto when given; scalar entries count only
    without upto)."""
    spend = rep = clicks = 0.0
    seen = False

    def tot(x):
        if x is None:
            return 0.0
        a = np.atleast_1d(np.asarray(x, float))
        if upto is not None:
            if np.ndim(x) == 0:
                return float('nan')                                  # a scalar total cannot be cut at T
            a = a[:int(upto)]
        return float(np.nansum(a))
    if isinstance(ads, dict):
        for term in sorted(ads, key=str):
            d = ads[term]
            if not isinstance(d, dict):
                continue
            seen = True
            spend += tot(_pick(d, 'spend'))
            rep += tot(_pick(d, 'reported_orders'))
            clicks += tot(_pick(d, 'clicks'))
    if not seen:
        return None, None, None
    return tuple(None if not math.isfinite(v) else v for v in (spend, rep, clicks))


def _pl_totals(pl_by_cat):
    tot = {}
    if isinstance(pl_by_cat, dict):
        for c in sorted(pl_by_cat, key=str):
            lines = pl_by_cat[c]
            if isinstance(lines, dict):
                for k in sorted(lines, key=str):
                    v = _num(lines[k], None)
                    if v is not None:
                        tot[str(k)] = tot.get(str(k), 0.0) + v
    return tot


VARIABLE_COST_LINES = ('sales_returns', 'cogs', 'payment_fees', 'fulfilment', 'storage', 'chargebacks', 'restock_fees',
                       'inventory_loss')        # ledger.PNL lines (natural signs) that make the contribution margin


def _contrib(pl, ad_spend):
    """(contribution after ads, contribution before ads) from the P&L lines: ledger.PNL with natural signs ->
    before = revenue - VARIABLE_COST_LINES, after = before - ads; explicit 'contribution' lines win if present."""
    after = _pick(pl, 'contribution', 'contribution_after_ads')
    before = _pick(pl, 'contribution_before_ads')
    ads = _pick(pl, 'ads', 'ad_spend', 'advertising')
    if ads is None:
        ads = ad_spend
    if before is None and after is None and isinstance(pl, dict) and 'revenue' in pl and 'cogs' in pl:
        before = float(pl['revenue']) - sum(float(pl.get(k) or 0.0) for k in VARIABLE_COST_LINES)
    if before is None and after is not None and ads is not None:
        before = after + abs(ads)
    if after is None and before is not None and ads is not None:
        after = before - abs(ads)
    return after, before


def _throttle(bt):
    """R18: mean spend / budget over days with throttle < 1 and budget > 0; round 2 (M4) also n (binding term-days),
    sum_r and sum_r2 (sums of the term-day ratios and their squares), so seeds can be pooled with an SE."""
    out = _throttle_v1(bt)
    if isinstance(out, dict) and out.get('n') is None:
        out['n'] = out.get('days')
    return out


def _throttle_v1(bt):
    """the round-1 statistic plus the pooling sums where the arrays are known."""
    if bt is None:
        return None
    if isinstance(bt, dict) and bt and all(isinstance(v, dict) for v in bt.values()) and \
            not any(k in bt for k in ('spend', 'budget', 'throttle', 'ratio')):
        sp, bu, th = [], [], []                                         # WP7: {term: dict(budget, spend, throttle)}
        for term in sorted(bt, key=str):
            d = bt[term]
            if all(d.get(k) is not None for k in ('spend', 'budget', 'throttle')):
                sp.append(np.asarray(d['spend'], float).ravel())
                bu.append(np.asarray(d['budget'], float).ravel())
                th.append(np.asarray(d['throttle'], float).ravel())
        if not sp:
            return None
        bt = dict(spend=np.concatenate(sp), budget=np.concatenate(bu), throttle=np.concatenate(th))
    if isinstance(bt, dict):
        if bt.get('ratio') is not None:
            return dict(days=_int(bt.get('days')), ratio=_num(bt.get('ratio')))
        sp, bu, th = (bt.get(k) for k in ('spend', 'budget', 'throttle'))
        if sp is not None and bu is not None and th is not None:
            sp, bu, th = (np.asarray(x, float).ravel() for x in (sp, bu, th))
            ok = (th < 1.0) & (bu > 0) & np.isfinite(sp)
            r = sp[ok] / bu[ok]
            return dict(days=int(ok.sum()), ratio=float(np.mean(r)) if ok.any() else None,
                        ratio_sum=float(sp[ok].sum() / bu[ok].sum()) if ok.any() else None,
                        n=int(ok.sum()), sum_r=float(r.sum()), sum_r2=float(np.sum(r * r)))
    if isinstance(bt, (list, tuple)) and bt and isinstance(bt[0], (list, tuple)) and len(bt[0]) >= 4:
        a = np.asarray(bt, float)
        ok = (a[:, 3] < 1.0) & (a[:, 2] > 0)
        r = a[ok, 1] / a[ok, 2]
        return dict(days=int(ok.sum()), ratio=float(np.mean(r)) if ok.any() else None, n=int(ok.sum()),
                    sum_r=float(r.sum()), sum_r2=float(np.sum(r * r)))
    return None


def _cohort(rc):
    out = {}
    if isinstance(rc, dict):
        for c in sorted(rc, key=str):
            d = rc[c]
            if isinstance(d, dict):
                n = _int(_pick(d, 'n'))
                if d.get('realised_repeats') is not None:              # WP7: total repeats ('realised' = share)
                    re_ = float(d['realised_repeats']) / n if n else None
                else:
                    re_ = _num(_pick(d, 'realised', 'realized'), None)
                out[str(c)] = dict(realised=re_, expected=_num(_pick(d, 'expected'), None), n=n,
                                   share=_num(_pick(d, 'realised_share'), None))
    return out or None


def _returns(rt):
    out = {}
    if isinstance(rt, dict):
        rate = rt.get('rate') if isinstance(rt.get('rate'), dict) else None
        cnt = rt.get('count') if isinstance(rt.get('count'), dict) else {}
        if rate is not None:
            for c in sorted(rate, key=str):
                out[str(c)] = dict(rate=_num(rate[c]), n=_int(cnt.get(c)))
        else:
            for c in sorted(rt, key=str):
                if isinstance(rt[c], dict):
                    out[str(c)] = dict(rate=_num(_pick(rt[c], 'rate')), n=_int(_pick(rt[c], 'count', 'n')))
    return out or None


def _po_lots(lots):
    """CD3 (round 5): R68 over RECEIVED PURCHASE-ORDER lots (Sim lots_log entries with source 'po:<id>'; lots re-created
    from resellable returns and wholesale lots are excluded), quantity-weighted, custom and spot separately and pooled;
    ratio = landed unit cost / c_D at arrival for the s9.1 definition (unit price at the tier x (1 + tariff) + freight /
    q + customs fees / q, 'landed91') and for the book cost (the capitalised lot cost incl. inspection and payment fees,
    'unit_cost').  Returns None when the log carries no PO lots with cost lines (older caches)."""
    rows = [x for x in lots if isinstance(x, dict) and str(x.get('source', '')).startswith('po:')
            and str(x.get('channel', 'A')).upper() == 'A' and _num(x.get('landed91')) > 0 and _num(x.get('cD')) > 0
            and _num(x.get('qty')) > 0]
    if not rows:
        return None

    def stat(sel, key):
        r = [x for x in rows if sel(x)]
        if not r:
            return dict(n=0, units=0, median=None, mean=None)
        rat = np.array([_num(x[key]) / _num(x['cD']) for x in r])
        q = np.array([_num(x['qty']) for x in r])
        return dict(n=len(r), units=int(q.sum()), median=wmedian(rat, q), mean=float((rat * q).sum() / q.sum()))
    out = {}
    for name, key in (('s91', 'landed91'), ('book', 'unit_cost')):
        out[name] = dict(all=stat(lambda x: True, key), custom=stat(lambda x: x.get('kind') == 'custom', key),
                         spot=stat(lambda x: x.get('kind') == 'spot', key))
    return out


def _split_stats(lots):
    """R81 round 2 (M13): from the received PO lots of lots_log (source 'po:<id>', one record per PO): n_po, n_split =
    number of parent orders (quote_id, order_day) with more than one PO, customs fees per $ FOB (customs fees only, never
    duty).  None when the log carries no PO cost lines; n_split None when it has no order_day / quote_id (older code)."""
    by_po = {}
    for x in lots or ():
        if isinstance(x, dict) and str(x.get('source', '')).startswith('po:') and x.get('fob') is not None:
            by_po.setdefault(str(x['source']), x)                       # one record per PO (first received lot)
    if not by_po:
        return None
    recs = [by_po[k] for k in sorted(by_po)]
    fees = float(sum(_num(x.get('customs_fees'), 0.0) for x in recs))
    fob = float(sum(_num(x.get('fob'), 0.0) for x in recs))
    groups = {}
    keyed = all(x.get('quote_id') is not None and x.get('order_day') is not None for x in recs)
    if keyed:
        for x in recs:
            groups.setdefault((int(x['quote_id']), int(x['order_day'])), []).append(x)
    n_split = sum(1 for g in groups.values() if len(g) > 1) if keyed else None
    modes = sorted(set(str(x.get('mode')) for x in recs if x.get('mode') is not None))
    return dict(n_po=len(recs), n_parent=len(groups) if keyed else None, n_split=n_split, fees=fees, fob=fob,
                fees_per_fob=(fees / fob) if fob > 0 else None, modes=modes or None)


def _lots(lots, T=None):
    """R68 / R81: channel-A lots -> landed unit cost / c_D at arrival (legacy: every channel-A lots_log entry,
    unweighted); 'po' (CD3): received purchase-order lots, quantity-weighted (_po_lots); 'split' (round 2, R81):
    _split_stats over every PO (the verdict's quantity), 'split_preT' the same over POs ordered before T (report: the
    frozen tail of every twin is B0 and orders with B0's consolidated modes)."""
    if not lots:
        return None
    ratios, by_tid = [], {}
    po = _po_lots(lots)
    split = _split_stats(lots)
    split_preT = None
    if T is not None and split is not None and split.get('n_split') is not None:
        split_preT = _split_stats([x for x in lots if isinstance(x, dict) and x.get('order_day') is not None
                                   and int(x['order_day']) < int(T)])
    for x in lots:
        if isinstance(x, dict):
            ch, lc, cd, tid = _pick(x, 'channel'), _num(_pick(x, 'landed_unit', 'landed_unit_cost', 'unit_cost')), \
                _num(_pick(x, 'cD', 'c_D', 'cD_arrival')), _pick(x, 'tid')
        elif isinstance(x, (list, tuple)) and len(x) >= 3:
            ch, lc, cd = x[0], _num(x[1]), _num(x[2])
            tid = x[3] if len(x) > 3 else None
        else:
            continue
        if str(ch).upper() != 'A' or not (lc > 0) or not (cd > 0):
            continue
        ratios.append(lc / cd)
        if tid is not None:
            by_tid.setdefault(str(tid), []).append(lc)
    if not ratios:
        return dict(n=0, median=None, ratios=[], by_tid={}, po=po, split=split, split_preT=split_preT)
    return dict(n=len(ratios), median=float(np.median(ratios)), ratios=[round(r, 4) for r in ratios[:200]],
                by_tid={k: float(np.mean(v)) for k, v in sorted(by_tid.items())}, po=po, split=split,
                split_preT=split_preT)


def _count(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple, dict)):
        return len(x)
    return _int(x)


def _rival_events(ev):
    """R25 / R26 / R29: weekly item-price-change probability and size median."""
    if not isinstance(ev, dict):
        return None
    if ev and all(isinstance(v, dict) for v in ev.values()) and not any(k in ev for k in ('item_weeks', 'prob')):
        pooled = dict(item_weeks=0.0, change_weeks=0.0, sizes=[], entries=0, exits=0, promotions=0)   # WP7: per c
        for c in sorted(ev, key=str):
            e = ev[c]
            pooled['item_weeks'] += float(np.nansum(np.asarray(_pick(e, 'item_weeks', default=0.0), float)))
            pooled['change_weeks'] += float(np.nansum(np.asarray(
                _pick(e, 'item_weeks_changed', 'change_weeks', default=0.0), float)))
            pooled['sizes'] += list(np.asarray(_pick(e, 'sizes', default=[]), float).ravel())
            for k, kk in (('entries', 'entries'), ('exits', 'exits'), ('promotions', 'promo_starts')):
                pooled[k] += _count(_pick(e, kk, k)) or 0
        ev = pooled
    prob = _num(_pick(ev, 'prob', 'weekly_prob'), None)
    iw = _pick(ev, 'item_weeks', 'n_item_weeks')
    cw = _pick(ev, 'change_weeks', 'changed_item_weeks', 'item_weeks_changed')
    iw = float(np.nansum(np.asarray(iw, float))) if iw is not None else None
    cw = float(np.nansum(np.asarray(cw, float))) if cw is not None else None
    if prob is None and iw and cw is not None:
        prob = cw / iw
    sizes = _pick(ev, 'sizes', 'size')
    smed = _num(_pick(ev, 'size_median'), None)
    nsz = None
    if sizes is not None:
        a = np.abs(np.asarray(sizes, float).ravel())
        a = a[np.isfinite(a)]
        nsz = int(len(a))
        if smed is None and len(a):
            smed = float(np.median(a))
    return dict(prob=prob, item_weeks=iw, change_weeks=cw, size_median=smed, n_sizes=nsz,
                entries=_count(_pick(ev, 'entries')), exits=_count(_pick(ev, 'exits')),
                promotions=_count(_pick(ev, 'promotions', 'promos')))


def _small(x, cap=60):
    x = clean(x)
    if isinstance(x, list):
        return [_small(v, cap) for v in x[:cap]]
    if isinstance(x, dict):
        return {k: _small(v, cap) for k, v in list(x.items())[:cap]}
    return x


def summarize_run(res, world=None):
    """run.Result (or a dict of the same fields) -> the cached run record (module docstring 'run|...')."""
    data = _data(res)
    out = dict(policy=_field(res, 'policy'), run_seed=_int(_field(res, 'run_seed')),
               score=_num(_field(res, 'score')), score_raw=_num(_field(res, 'score_raw')), T=_int(_field(res, 'T')),
               days_run=_int(_field(res, 'days_run')), bankrupt_day=_int(_field(res, 'bankrupt_day')))
    out['gap'] = _num(_pick(data, 'ledger_max_gap'), None)
    out['runtime_s'] = _num(_pick(data, 'runtime_s'), None)
    out['hash'] = _pick(data, 'series_hash')
    ha = _pick(data, 'series_hash_at')
    out['hash_at'] = {str(int(k)): str(v) for k, v in ha.items()} if isinstance(ha, dict) else None
    rev, orders, units = (_cat_series(data, n) for n in ('revenue_day', 'orders_day', 'units_day'))
    liq = _pick(data, 'liq_series')
    parts = []
    if liq is not None and np.ndim(liq) == 1 and len(liq) > 0:
        parts.append(('liq', liq))
    for nm, S in (('orders', orders), ('revenue', rev), ('units', units)):
        parts += [('%s|%s' % (nm, c), a) for c, a in S.items()]
    if parts:
        out['own_hash'] = _series_hash(parts)
        if (out['days_run'] or 0) >= 600:
            out['hash600'] = _series_hash(parts, 600)
    rt, ot, ut = _sum_series(rev), _sum_series(orders), _sum_series(units)
    ry = _pick(data, 'revenue_by_year')
    out['rev_y'] = [float(x) for x in ry] if ry is not None else _by_year(rt)
    out['rev_cy'] = {c: _by_year(a) for c, a in rev.items()} or None
    out['units_y'], out['orders_y'] = _by_year(ut), _by_year(ot)
    rm = _pick(data, 'revenue_month')
    out['rev_m'] = [float(x) for x in rm] if rm is not None else (_by_month(rt) if rt is not None else None)
    out['first'] = dict(listing=_int(_pick(data, 'first_listing_day')), ad=_int(_pick(data, 'first_ad_day')),
                        order=_int(_pick(data, 'first_order_day')), threepl=_int(_pick(data, 'threepl_live_day')))
    out['orders'] = float(ot.sum()) if ot is not None else _num(_pick(data, 'orders_total'), None)
    out['units'] = float(ut.sum()) if ut is not None else _num(_pick(data, 'units_total'), None)
    out['ad_spend'], out['reported_orders'], out['clicks'] = _ads_totals(_pick(data, 'ads'))
    # R15 round 2 (M3): days < T only (the frozen tail of every twin is the baseline, which advertises)
    Tq = out['T']
    out['orders_preT'] = float(ot[:Tq].sum()) if (ot is not None and Tq is not None) else None
    out['reported_preT'] = _ads_totals(_pick(data, 'ads'), upto=Tq)[1] if Tq is not None else None
    pl = _pl_totals(_pick(data, 'pl_by_cat'))
    out['pl'] = pl or None
    out['contrib'], out['contrib_before_ads'] = _contrib(pl, out['ad_spend'])
    out['customs'] = _num(_pick(data, 'customs'), None)                # WP7: fees + duty over procurement entries
    if out['customs'] is None:
        out['customs'] = _num(_pick(pl, 'customs', 'customs_fees'), None)
    out['customs_fees'] = _num(_pick(data, 'customs_fees'), None)
    out['import_value'] = _num(_pick(data, 'import_value'), None)
    out['r18'] = _throttle(_pick(data, 'budget_throttle'))
    out['cohort'] = _cohort(_pick(data, 'repeat_cohort'))
    by = _pick(data, 'buyers_by_year')
    out['buyers_y'] = {str(c): [float(x) for x in v] for c, v in by.items()} if isinstance(by, dict) else None
    out['stockout'] = _small(_pick(data, 'stockout_encounters'))
    out['returns'] = _returns(_pick(data, 'returns'))
    out['lots'] = _lots(_pick(data, 'lots'), T=out['T'])
    out['rival_events'] = _rival_events(_pick(data, 'rival_events'))
    out['credit'] = _small(_pick(data, 'credit'))
    la = _pick(data, 'liq_at') or {}
    out['liq_at'] = {str(int(float(k))): _num(v) for k, v in la.items()} if isinstance(la, dict) else {}
    if liq is not None and np.ndim(liq) == 1 and len(liq):
        a = np.asarray(liq, float)
        n3 = 1095 if len(a) > 400 else 36                           # daily (record_daily) or monthly series
        out['liq_min_3y'] = float(np.nanmin(a[:n3]))
    else:
        out['liq_min_3y'] = None
    bd = out['bankrupt_day']
    if ot is not None:
        out['survival'] = {m: bool((bd is None or bd > d) and len(ot) >= d and ot[d - 30:d].sum() > 0)
                           for m, d in (('m6', 182), ('m12', 365))}
    else:
        out['survival'] = None
    out['hooks'] = clean(_pick(data, 'hooks'))
    out['fixed_fees_fv'] = clean(_pick(data, 'fixed_fees_fv'))
    out['burned'] = _num(_pick(data, 'burned'), None)
    out['step_profile'] = _small(_pick(data, 'step_profile'))
    cs = _pick(data, 'cat_stats') or {}
    out['conv'] = {str(c): _num(_pick(v, 'conv_y1', 'conv')) for c, v in cs.items() if isinstance(v, dict)} or None
    out['org_share'] = {str(c): _num(_pick(v, 'org_share_y1', 'org_share')) for c, v in cs.items()
                        if isinstance(v, dict)} or None
    lst = _pick(data, 'listed_tids', 'listed')
    out['listed'] = sorted(str(x) for x in lst) if isinstance(lst, (list, tuple, set, np.ndarray)) else None
    out['negotiation'] = _small(_pick(data, 'negotiation'))
    tp = _pick(data, 'threepl')
    out['threepl_min'] = _num(_pick(tp, 'monthly_min'), None) if isinstance(tp, dict) else None
    return out


def summarize_arm(res):
    data = _data(res)
    la = _pick(data, 'liq_at') or {}
    return dict(score=_num(_field(res, 'score')), score_raw=_num(_field(res, 'score_raw')), T=_int(_field(res, 'T')),
                bankrupt_day=_int(_field(res, 'bankrupt_day')), days_run=_int(_field(res, 'days_run')),
                gap=_num(_pick(data, 'ledger_max_gap'), None), burned=_num(_pick(data, 'burned'), None),
                liq_at={str(int(float(k))): _num(v) for k, v in la.items()} if isinstance(la, dict) else {},
                fixed_fees_fv=clean(_pick(data, 'fixed_fees_fv')))


# ===================================================================================================== job functions
def _load_world(w):
    fw = os.environ.get('ACCEPT_V05_FAKE_WORLD')                       # smoke rounds before the bank exists
    if fw:
        from sim05 import fakes
        return fakes.realistic_world(seed=int(w)) if fw == 'realistic' else fakes.tiny_world(seed=int(w))
    from sim05 import world as W
    return W.load_world(int(w), bank_dir())


def bank_dir():
    """the bank folder of this process: $ACCEPT_V05_BANK (smoke rounds on another bank) or BANK_DIR (round 2)."""
    return os.environ.get('ACCEPT_V05_BANK') or BANK_DIR


def parse_variant(v):
    """'baseline+h600' -> ('baseline', {'horizon': 600}); suffixes h600, dup, shock (tariff +20 from day 540),
    catalogue (world.shocks, D88)."""
    parts = v.split('+')
    opts = {}
    for p in parts[1:]:
        if p == 'h600':
            opts['horizon'] = 600
        elif p == 'dup':
            pass
        elif p == 'shock':
            opts['tariff_step'] = (SHOCK_DAY, 0.20)        # s8 / s9.4: +20 points (SPEC shock_tariff)
        elif p == 'catalogue':
            opts['catalogue'] = True
        else:
            raise ValueError('unknown variant suffix %r in %r' % (p, v))
    return parts[0], opts


def hook_out(rec, name, day):
    """output of hook `name` on `day` in a cached run record; WP7 stores Result.data['hooks'][name][day] (name already
    carries '@day'), so a single-key {day: dict} level is unwrapped."""
    h = ((rec or {}).get('hooks') or {}).get('%s@%d' % (name, day))
    if isinstance(h, dict) and len(h) == 1 and str(day) in h and isinstance(h[str(day)], dict):
        h = h[str(day)]
    return h if isinstance(h, dict) else {}


def hook_list(names=None):
    """[(day, 'name@day', fn)] of HOOKS (D96); every hook is wrapped so an exception becomes {'_error': ...}; one
    wrapper object per name (stateful hooks keep their snapshot there, never in the Sim)."""
    out = []
    for name in sorted(names or HOOKS):
        days, _ = HOOKS[name]
        h = SafeHook(name)
        for d in days:
            out.append((int(d), '%s@%d' % (name, d), h))
    return out


class SafeHook:
    """picklable / deep-copyable wrapper of hook_<name> (never raises)."""

    def __init__(self, name):
        self.name = name
        self.state = {}

    def __call__(self, sim, t):
        try:
            fn = globals()['hook_' + self.name]
            if self.name in HOOKS_STATEFUL:
                return clean(fn(sim, t, self.state))
            return clean(fn(sim, t))
        except Exception as ex:                                        # pragma: no cover - depends on WP7 internals
            return dict(_error=repr(ex), _tb=traceback.format_exc()[-800:])


def _job_run(w, s, v):
    from sim05 import run as RUN
    from sim05.policies import make_policy
    world = _load_world(w)
    name, opts = parse_variant(v)
    T = RUN.draw_T(world, s)
    kw = {}
    if name in T_PROBES:
        kw['T'] = T
        opts['probe'] = dict(T=T)
    if name == 'swB':
        kw['shock_day'] = SHOCK_DAY
    pol = make_policy(name, world, **kw)
    options = dict(record_daily=True)
    options.update(opts)
    if name == 'baseline' and v in ('baseline', 'baseline+dup'):
        options['hooks'] = hook_list() if s == 0 else hook_list(HOOKS_ALL_SEEDS)
        if s == 0:
            options['liq_days'] = LIQ_DAYS
    if name == 'do_nothing':
        options['liq_days'] = LIQ_DAYS
    res = RUN.run_policy(world, pol, run_seed=s, **options)
    out = summarize_run(res, world)
    pi = params_info()
    out['params_hash'], out['params_tuned'], out['params_source'] = pi['hash'], pi['tuned'], pi['source']
    out['params_comparators_regime'] = pi.get('comparators_regime')
    if name == 'do_nothing':
        out['closed_form'] = float(RUN.do_nothing_score(world, out['T'] if out['T'] is not None else T))
        out['closed_liq'] = float(RUN.do_nothing_liq(world, out['T'] if out['T'] is not None else T))
    if out.get('threepl_min') is None and getattr(world, 'threepl_quotes', None):
        out['threepl_min_world'] = float(min(_num(q.get('monthly_min')) for q in world.threepl_quotes))
    return out


def _cached(key):
    """read one record of the cache named by $ACCEPT_V05_CACHE (branch levels jobs read B0's L_d)."""
    path = os.environ.get('ACCEPT_V05_CACHE', CACHE)
    return load_cache(path).get(key)


def _job_branch(w, v):
    from sim05 import run as RUN
    from sim05.policies import make_policy
    world = _load_world(w)
    d = int(v.split('+')[0][1:])
    levels = v.endswith('+levels')
    T = RUN.draw_T(world, 0)

    def arm(name, burn=None):
        return dict(policy=make_policy(name, world, d=d), burn_cash=burn, liq_days=(d,))
    arms = {'stophold': arm('stophold'), 'burn': arm('burn')}
    L_pre = None
    if levels:
        b0 = _cached('run|%d|0|baseline' % w)
        L_pre = _num(((b0 or {}).get('liq_at') or {}).get(str(d - 1)), None)    # = WP7's base L_d (end of d - 1)
        if L_pre is not None:
            for a, x in sorted(LEVEL_ARMS.items()):
                arms[a] = arm('stophold_burned', [(d - 1, (1.0 - x) * L_pre)])
    out = RUN.branch_run(world, make_policy('baseline', world), d, arms, run_seed=0)
    base = clean(out.get('_base') or {})
    rec = dict(d=d, T=T, base=base, arms={a: summarize_arm(out[a]) for a in sorted(arms)}, L_pre=L_pre,
               two_pass=False)
    if levels and L_pre is None:                                        # fallback: second pass with base L_d known
        L_d = _num(base.get('L_d'))
        arms2 = {a: arm('stophold_burned', [(d - 1, (1.0 - x) * L_d)]) for a, x in sorted(LEVEL_ARMS.items())}
        out2 = RUN.branch_run(world, make_policy('baseline', world), d, arms2, run_seed=0)
        rec['arms'].update({a: summarize_arm(out2[a]) for a in sorted(arms2)})
        rec['two_pass'] = True
    rec['threepl_min_world'] = float(min(_num(q.get('monthly_min')) for q in world.threepl_quotes)) \
        if getattr(world, 'threepl_quotes', None) else None
    pi = params_info()
    rec['params_hash'], rec['params_tuned'], rec['params_source'] = pi['hash'], pi['tuned'], pi['source']
    rec['params_comparators_regime'] = pi.get('comparators_regime')
    return rec


def _active_rivals(world, c):
    act = np.asarray(world.warm[c].shops.active, bool)
    return [int(s) for s in range(1, len(act)) if act[s]]


def promo_schedule(world, c, slots=PROMO_SLOTS, first=PROMO_FIRST_DAY, span=PROMO_SPAN):
    """RO-promo single-item weeks (D55, MODULE_INVENTED promo_schedule): [(start day, j)] sorted; per subcategory the
    `slots` active-rival items with the largest units_ref, item i of k on day first + span i."""
    it = world.cats[c].items
    act = set(_active_rivals(world, c))
    owner = np.asarray(it.owner).astype(int)
    sub = np.asarray(it.sub).astype(int)
    u = np.nan_to_num(np.asarray(it.units_ref, float), nan=0.0)
    out = []
    for k in range(9):
        js = [int(j) for j in np.flatnonzero((sub == k) & (owner >= 1)) if int(owner[j]) in act]
        js = sorted(js, key=lambda j: (-u[j], j))[:slots]
        out += [(first + span * i, j) for i, j in enumerate(js)]
    return sorted(out)


def _inject_list(sched):
    by = {}
    for d, j in sched:
        by.setdefault(d, []).append(j)
    return [(d, sorted(js)) for d, js in sorted(by.items())]


def _windows(units, sched, span=PROMO_SPAN):
    U = np.asarray(units, float)
    return {str(j): [float(U[d:d + 7, j].sum()), float(U[d + 7:d + span, j].sum())] for d, j in sched}


def _rec(rec, name):
    a = rec.get(name) if isinstance(rec, dict) else None
    return None if a is None else np.asarray(a, float)


def _shop_spend(rec):
    a = _rec(rec, 'spend_shop')
    if a is None:
        a = _rec(rec, 'spend')
        if a is not None and a.ndim == 3:
            a = a.sum(axis=1)
    return a


def _target(cw, *names):
    t = getattr(cw, 'targets', None) or {}
    for n in names:
        if n in t and t[n] is not None:
            return _num(t[n])
    p = getattr(cw, 'params', None)
    for n in names:
        if p is not None and getattr(p, n, None) is not None:
            return _num(getattr(p, n))
    return None


def _ro(world, c, days, **kw):
    from sim05 import rivals as RV
    return RV.rival_only_run(world, c, days, arrivals='expected', run_seed=-1, z_neutral=True, **kw)


def _job_ro(w, kind):
    world = _load_world(w)
    out = dict(kind=kind, cats={})
    if kind == 'RO-tariff':
        from sim05 import paths as PA, logistics as LG
        shock = [dict(series='tariff_extra', day=TARIFF_SHOCK[0], end=TARIFF_SHOCK[1], add=0.20, hts=None)]
        # shocked and unshocked reference cost paths from the SAME function and span (the W rule looks back by the
        # lag; world.cost_base may come from another builder in fakes)
        cps = LG.cost_paths(world, PA.build_paths(world, -91, 730, shocks=shock, z_neutral=True), -91, 730)
        cp0 = LG.cost_paths(world, PA.build_paths(world, -91, 730, z_neutral=True), -91, 730)
    for c in CATS:
        cw = world.cats[c]
        it = cw.items
        owner = np.asarray(it.owner).astype(int)
        act = _active_rivals(world, c)
        if kind == 'RO-base730':
            sched = promo_schedule(world, c)
            rec = _ro(world, c, 730, record=RO_REC)
            rev, con, sp = _rec(rec, 'revenue_shop'), _rec(rec, 'contribution_shop'), _shop_spend(rec)
            units, cost = _rec(rec, 'units'), _rec(rec, 'cost')
            P = _rec(rec, 'regular_P') if _rec(rec, 'regular_P') is not None else _rec(rec, 'P')
            riv = [int(j) for j in np.flatnonzero(owner >= 1) if int(owner[j]) in set(act)]
            a, b = TARIFF_WIN
            out['cats'][c] = dict(
                rev_y=[float(rev[:365].sum()), float(rev[365:730].sum())], g_c=_target(cw, 'g_c'),
                dip_target=_target(cw, 'dip'),
                shops={str(s): dict(rev1=float(rev[:365, s].sum()), con1=float(con[:365, s].sum()),
                                    rev2=float(rev[:730, s].sum()), con2=float(con[:730, s].sum()),
                                    sp2=float(sp[:730, s].sum()) if sp is not None else None) for s in act},
                win=_windows(units, sched),
                p_end={str(j): float(np.mean(P[a:b, j])) for j in riv},
                p_year={str(j): float(np.mean(P[TARIFF_SHOCK[0]:TARIFF_SHOCK[1], j])) for j in riv},
                u_end={str(j): float(units[a:b, j].sum()) for j in riv},
                c_end={str(j): float(np.mean(cost[a:b, j])) for j in riv} if cost is not None else None,
                c_year={str(j): float(np.mean(cost[TARIFF_SHOCK[0]:TARIFF_SHOCK[1], j])) for j in riv}
                if cost is not None else None)
        elif kind == 'RO-promo':
            out['cats'][c] = _ro_promo_cat(world, c)
        elif kind == 'RO-el':
            E, u = np.asarray(it.E, float), np.nan_to_num(np.asarray(it.units_ref, float))
            shops = {}
            for s in act:
                Q = {}
                for side, mult in (('up', 1.05), ('dn', 0.95)):
                    # WP2: frozen shops keep yesterday's prices and price_mult acts on the moving shops only, so the
                    # perturbed rival is the one shop that is not frozen.  Round 2 (M1): price_days=None = the
                    # multiplier from day 0 (v0.4 j_el definition), measured on days 28-59
                    rec = _ro(world, c, 60, frozen_shops=tuple(x for x in act if x != s), price_mult={s: mult},
                              price_days=None, record=('units',))
                    Q[side] = float(_rec(rec, 'units')[28:60][:, owner == s].sum())
                m = owner == s
                Et = float(np.sum(E[m] * u[m]) / np.sum(u[m])) if np.sum(u[m]) > 0 else float('nan')
                Es = -math.log(Q['up'] / Q['dn']) / math.log(1.05 / 0.95) if Q['up'] > 0 and Q['dn'] > 0 else float('nan')
                shops[str(s)] = dict(E_sim=Es, E_target=Et, w=0.5 * (Q['up'] + Q['dn']))
            ws = [(v['w'], v['E_sim'] / v['E_target']) for v in shops.values()
                  if math.isfinite(v['E_sim']) and v['E_target'] and math.isfinite(v['E_target'])]
            out['cats'][c] = dict(shops=shops, ratio=(sum(a * b for a, b in ws) / sum(a for a, _ in ws)) if ws else None)
        elif kind == 'RO-len':
            shops = {}
            for s in act:
                C = {}
                for side, dl in (('up', 0.1), ('dn', -0.1)):
                    rec = _ro(world, c, 365, leniency_delta={s: dl}, record=('contribution_shop',))
                    C[side] = float(_rec(rec, 'contribution_shop')[:365, s].sum())
                shops[str(s)] = C
            out['cats'][c] = dict(shops=shops)
        elif kind == 'RO-ad':
            shops = {}
            for s in act:
                rec = _ro(world, c, 730, budget_mult={s: RO_AD_MULT},
                          record=('revenue_shop', 'contribution_shop', 'spend'))
                sp = _shop_spend(rec)
                shops[str(s)] = dict(rev2=float(_rec(rec, 'revenue_shop')[:730, s].sum()),
                                     con2=float(_rec(rec, 'contribution_shop')[:730, s].sum()),
                                     sp2=float(sp[:730, s].sum()) if sp is not None else None)
            out['cats'][c] = dict(shops=shops, mult=RO_AD_MULT)
        elif kind == 'RO-tariff':
            out['cats'][c] = _ro_tariff_cat(world, c, cps, act, owner, shock, cp0=cp0)
        else:
            raise ValueError(kind)
    return out


def promo_rounds(world, c):
    """RO-promo round-2 schedule (M2, MODULE_INVENTED promo_schedule): the calibration population = rival items inside
    their shop's K_vis window at the warm end (calibrate._in_window(cw, world.warm[c]), the items of calibrate._Promo
    and of nf R11); per subcategory sorted by (-units_ref, j); round r = the r-th item of every subcategory that has one
    (all promoted on day PROMO_FIRST_DAY of the round's twin) -> [[j, ...] per round]."""
    from sim05 import calibrate as CB
    cw = world.cats[c]
    it = cw.items
    win = np.flatnonzero(np.asarray(CB._in_window(cw, world.warm[c]), bool))
    sub = np.asarray(it.sub).astype(int)
    u = np.nan_to_num(np.asarray(it.units_ref, float), nan=0.0)
    nsub = int(sub.max()) + 1 if len(sub) else 0
    by_k = [sorted((int(j) for j in win if sub[j] == k), key=lambda j: (-u[j], j)) for k in range(nsub)]
    nr = max((len(v) for v in by_k), default=0)
    return [sorted(v[r] for v in by_k if r < len(v)) for r in range(nr)]


PROMO_TWIN_OPTIONS = dict(natural_promos=False, clean_start=True)     # rivals.rival_only_run (A's F3, round 2)


def _ro_promo_cat(world, c):
    """R10 / R11 round 2 (M2): per category ONE base twin and one twin per round of promo_rounds, every twin
    PROMO_TWIN_DAYS days from the calibration's D6 clean state with natural promotions off (PROMO_TWIN_OPTIONS);
    round r injects its items on day 7 (19.5 %, 7 days).  Per item j: base = [Ub week, Ub dip], promo = [Up week, Up dip]
    (week = days 7-13, dip = days 14-69), depth = 1 - mean P / mean regular_P on days 7-13 of its round twin (realised:
    the s8 floor can bind); items the injection skipped are dropped (listed in 'skipped')."""
    SPEC, _ = _spec()
    d0, D = PROMO_FIRST_DAY, PROMO_TWIN_DAYS
    w1 = d0 + int(SPEC.get('promo_week_days', 7))
    keys = ('units', 'P', 'regular_P')
    rounds = promo_rounds(world, c)
    base = _ro(world, c, D, record=keys, **PROMO_TWIN_OPTIONS)
    Ub = _rec(base, 'units')
    items, skipped = {}, []
    for r, js in enumerate(rounds):
        tw = _ro(world, c, D, inject_promos=[(d0, list(js))], record=keys, **PROMO_TWIN_OPTIONS)
        Up, P, RP = _rec(tw, 'units'), _rec(tw, 'P'), _rec(tw, 'regular_P')
        sk = set(int(j) for _, j in (tw.get('promo_skipped') or []))
        skipped += sorted(sk)
        for j in js:
            if int(j) in sk:
                continue
            rp = float(np.mean(RP[d0:w1, j])) if RP is not None else float('nan')
            pp = float(np.mean(P[d0:w1, j])) if P is not None else float('nan')
            depth = (1.0 - pp / rp) if (math.isfinite(rp) and rp > 0 and math.isfinite(pp)) else None
            items[str(int(j))] = dict(base=[float(Ub[d0:w1, j].sum()), float(Ub[w1:D, j].sum())],
                                      promo=[float(Up[d0:w1, j].sum()), float(Up[w1:D, j].sum())], depth=depth,
                                      round=int(r))
    return dict(items=items, skipped=sorted(skipped), n_rounds=len(rounds), n_pop=int(sum(len(x) for x in rounds)),
                dip_target=_target(world.cats[c], 'dip'), twin_days=D, week=[d0, w1], options=dict(PROMO_TWIN_OPTIONS))


def _month_ix(month_start, days):
    ms = np.asarray(month_start)
    return np.clip(np.searchsorted(ms, np.asarray(days), side='right') - 1, 0, len(ms) - 1)


def _ro_tariff_cat(world, c, cps, act, owner, shock, cp0=None):
    y0, y1 = TARIFF_SHOCK
    rec = _ro(world, c, 730, shocks=shock, record=('units', 'P', 'regular_P', 'cost'))
    P = _rec(rec, 'regular_P') if _rec(rec, 'regular_P') is not None else _rec(rec, 'P')
    riv = [int(j) for j in np.flatnonzero(owner >= 1) if int(owner[j]) in set(act)]
    a, b = TARIFF_WIN
    base, shk = world.cost_base[c], cps[c]
    cost = _rec(rec, 'cost')                       # c_D,j(t) the rivals saw in the shock twin
    if cost is None:
        cost = np.asarray(shk['cD'], float)[_month_ix(shk['month_start'], np.arange(0, 730))]
    cb = np.asarray(base['cD'], float)[_month_ix(base['month_start'], np.arange(0, 730))]
    rec_c = dict(p_end={str(j): float(np.mean(P[a:b, j])) for j in riv},
                 p_year={str(j): float(np.mean(P[y0:y1, j])) for j in riv},
                 c_end={str(j): float(np.mean(cost[a:b, j])) for j in riv},
                 c_year={str(j): float(np.mean(cost[y0:y1, j])) for j in riv},
                 dc_end={str(j): float(np.mean(cost[a:b, j] - cb[a:b, j])) for j in riv},
                 dc_year={str(j): float(np.mean(cost[y0:y1, j] - cb[y0:y1, j])) for j in riv})
    rec_c.update(_w_check_cat(world, c, shk, (cp0 or {}).get(c, base)))
    return rec_c


def _w_check_cat(world, c, shk, base0):
    """R28: wholesale price path under the shock vs the base path (s9.2 rule; same function as the Sim) -> dict(w_check,
    w_check_all).  Round 2 (M7): a W decrease is a roll-back when the rule's own driver drv(t) = max(c(t - lag),
    c(t - 1.5 lag)) has not fallen since the previous W change t_last (0 if none); decreases that also occur in the base
    path on the same day are not counted.  Judged on the OFFERED two-channel templates (non-offered reserve templates
    with c0 <= 0 have c_D < 0 and W <= 0 under the shock; the agent cannot reach them); all two-channel templates are
    reported (w_check_all).  shk / base0: cost paths (logistics.cost_paths of the shocked / unshocked paths) of c."""
    from sim05 import wholesale as WH
    SPEC, _ = _spec()
    cw = world.cats[c]
    out = {}
    try:
        Ws = np.asarray(WH.wholesale_price_path(world, c, shk, 0, 730), float)
        Wb = np.asarray(WH.wholesale_price_path(world, c, base0, 0, 730), float)
        lag = _num(getattr(cw.wholesale, 'lag_days', None))
        cday = np.asarray(shk['cD'], float)[_month_ix(shk['month_start'], np.arange(-200, 730))]   # row i = day i - 200
        two_all = np.asarray(cw.items.two_channel, bool) & np.isfinite(Ws[0])
        off = getattr(cw.items, 'offered', None)
        two = two_all & np.asarray(off, bool) if off is not None else two_all
        ia, io = np.flatnonzero(two_all), np.flatnonzero(two)
        out['w_check'] = dict(w_check(Ws[:, io], Wb[:, io], cday[:, io], lag, SPEC['lag_down_mult']),
                              population='offered' if off is not None else 'all two-channel')
        out['w_check_all'] = w_check(Ws[:, ia], Wb[:, ia], cday[:, ia], lag, SPEC['lag_down_mult'])
    except Exception as ex:
        out['w_check'] = dict(_error=repr(ex))
    return out


def w_check(Ws, Wb, cday, lag, lag_mult=1.5, shock=TARIFF_SHOCK, day0=-200):
    """R28 on W paths [D, n] (row = day 0..D-1) under the shock (Ws) and on the base path (Wb); cday [*, n] daily
    reference cost of the shock path with row i = day i + day0.  Round 2 (M7): the driver is the s9.2 rule's own,
    drv(t) = max(c(t - lag), c(t - lag_mult lag)) (wholesale.wholesale_price_path; W* is monotone in it); a W decrease
    on day t (not also in the base path) is a roll-back when drv(t) >= drv(t_last) - 1e-9, t_last = day of the previous
    W change (0 if none).  Relative-change tests use |W| (W <= 0 on flat days is not a decrease).  Also the first up
    move after the shock start and the first down move after its end."""
    lag_up = int(round(lag)) if math.isfinite(lag) else 0
    lag_dn = int(round(lag_mult * lag)) if math.isfinite(lag) else 0
    t_on, t_off = shock
    n_rb = n_up = n_dec = 0
    ups, downs = [], []

    def c(t, j):
        return cday[min(max(t - day0, 0), cday.shape[0] - 1), j]

    def drv(t, j):
        return max(c(t - lag_up, j), c(t - lag_dn, j))
    for j in range(Ws.shape[1]):
        ws, wb = Ws[:, j], Wb[:, j]
        dws, dwb = np.diff(ws), np.diff(wb)
        aws, awb = np.abs(ws[:-1]), np.abs(wb[:-1])
        ch = np.flatnonzero(np.abs(dws) > 1e-9 * aws) + 1
        dn = [int(t) for t in np.flatnonzero((dws < -1e-9 * aws) & ~(dwb < -1e-9 * awb)) + 1]
        up = np.flatnonzero(dws > 1e-9 * aws) + 1
        n_dec += len(dn)
        rb = False
        for t in dn:
            prev = [int(x) for x in ch if x < t]
            t_last = prev[-1] if prev else 0
            if drv(t, j) >= drv(t_last, j) - 1e-9:
                rb = True
        n_rb += int(rb)
        upk = up[up >= t_on]
        if len(upk):
            n_up += 1
            ups.append(int(upk[0]) - t_on)
        d2 = [t for t in dn if t >= t_off]
        if d2:
            downs.append(int(d2[0]) - t_off)
    mu, md = (float(np.median(ups)) if ups else None), (float(np.median(downs)) if downs else None)
    return dict(n=int(Ws.shape[1]), rollback=n_rb, decreases=n_dec, moved_up=n_up, first_up_med=mu,
                first_down_med=md, lag=float(lag), ratio=(md / mu) if (mu and md is not None) else None)


# calibrate.py diag keys (cats[c].diag['calib']) the report reads -- W1 / D104-D121 names, read defensively (any may be
# missing in a cache written by an older calibrate.py); 'sigmas' is reduced to its scalars.
CALIB_DIAG_KEYS = ('rounds', 'rel_err', 'converged', 'a_max_feasible', 'gruen_fallback_gap', 'template_failures',
                   'c0_failures', 'passthrough_achieved', 'gruen_fallback', 'gruen_rival_bound', 'e_LR_scan',
                   'a_max_infeasible_rounds', 'targets', 'achieved', 'beta0_note', 'best_round', 'c0_reentries',
                   'gruen_own_gap', 'gruen_fallback_reason', 'gruen_edge', 'gruen_d128_check', 'ship_rev_ratio')
SIGMAS_SCALARS = ('note', 'own', 'rival', 'none', 'rival_bound', 'sigma', 'sigma_b')


def _calib_diag(look):
    out = {}
    for k in CALIB_DIAG_KEYS:
        v = look(k)
        if k == 'rounds' and isinstance(v, (list, tuple)):
            v = len(v)                                            # per-round records are large; the count is enough
        out[k] = clean(v)
    sg = look('sigmas')
    out['sigmas'] = {k: clean(sg.get(k)) for k in SIGMAS_SCALARS} if isinstance(sg, dict) else None
    return out


def world_diag(world):
    """R07 / R08 / R17 / R27 / R30 / R59 quantities from the world object (DIAG_KEYS of state.py, items, warm state)."""
    from sim05.state import DIAG_KEYS
    SPEC, _ = _spec()
    wd = {k: clean((world.diag or {}).get(k)) for k in DIAG_KEYS['world']}
    cats = {}
    for c in CATS:
        cw = world.cats[c]
        dg = cw.diag or {}

        def look(k):
            for src in (dg, dg.get('A'), dg.get('calib')):
                if isinstance(src, dict) and k in src:
                    return src[k]
            return None
        it = cw.items
        owner = np.asarray(it.owner).astype(int)
        m, p = np.asarray(it.m, float), np.asarray(it.p_ref, float)
        c0, offered = np.asarray(it.c0, float), np.asarray(it.offered, bool)
        gm = 1.0 - m / p
        used = (owner >= 1) | offered
        lo, hi = SPEC['sku_gm']
        fail = used & ~((m > 0) & ((gm >= lo) & (gm <= hi)))
        fail |= offered & ~(c0 > 0)
        u = np.nan_to_num(np.asarray(it.units_ref, float))
        riv = owner >= 1
        wgt = u[riv] * p[riv]
        cat_gm = float(np.sum(gm[riv] * wgt) / np.sum(wgt)) if np.sum(wgt) > 0 else None
        glo, ghi = SPEC['cat_gm'][c]
        act = _active_rivals(world, c)
        sub = np.asarray(it.sub).astype(int)
        per_sub = [len(set(int(o) for o in owner[(sub == k) & riv] if int(o) in set(act))) for k in range(9)]
        cats[c] = dict(
            A={k: clean(look(k)) for k in DIAG_KEYS['cat_A']},
            calib=dict(_calib_diag(look), n_swaps=sum(1 for x in ((world.diag or {}).get('swaps') or [])
                                                     if isinstance(x, dict) and x.get('c') == c)),
            r08=dict(n=int(used.sum()), n_fail=int(fail.sum()), cat_gm=cat_gm, cat_gm_band=[glo, ghi],
                     cat_gm_ok=(cat_gm is not None and glo <= cat_gm <= ghi), n_c0_le0_offered=int((offered & ~(c0 > 0)).sum())),
            rivals_per_sub=per_sub)
    tg = {k: clean(v) for k, v in (world.targets or {}).items() if isinstance(v, (int, float, np.floating, np.integer))}
    return dict(world=wd, cats=cats, targets=tg)


def pool_stats(world):
    """R64 rejection rate of simulated lots of the generated pools; R65 first / last tier ratio."""
    from sim05 import suppliers as SU
    SPEC, _ = _spec()
    out = {}
    for ci, c in enumerate(CATS):
        sup = world.cats[c].suppliers
        if sup is None or not getattr(sup, 'U', 0):
            out[c] = None
            continue
        honest = ~np.asarray(sup.fraud, bool)
        th = np.asarray(sup.theta_u, float)[honest]
        r = _rng(world.seed, 64, ci)
        lots = r.integers(R64_LOT_RANGE[0], R64_LOT_RANGE[1] + 1, size=(len(th), R64_LOTS))
        tl = np.clip(th[:, None] * np.exp(r.normal(0.0, SPEC['theta_batch_sd'], size=lots.shape)), 0.0, 1.0)
        try:
            rej = np.asarray(SU.lot_reject_rate(tl, lots), float)
            if rej.shape != tl.shape:                                   # not vectorised: evaluate element-wise
                raise TypeError('lot_reject_rate returned shape %s for %s' % (rej.shape, tl.shape))
        except Exception:
            rej = np.array([[SU.lot_reject_rate(float(tl[i, k]), int(lots[i, k])) for k in range(lots.shape[1])]
                            for i in range(lots.shape[0])], float)
        tp = np.asarray(sup.tier_price, float)
        nt = np.asarray(sup.n_tiers).astype(int)
        last = tp[np.arange(len(nt)), np.clip(nt - 1, 0, tp.shape[1] - 1)]
        p1 = tp[:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = p1 / last
        fin = np.isfinite(ratio)
        ratio, p1f, lastf = ratio[fin], p1[fin], last[fin]
        lo, hi = SPEC['tier_ratio_accept']
        out[c] = dict(reject=float(np.mean(rej)) if rej.size else None, n_lots=int(rej.size),
                      tier_med=float(np.median(ratio)) if len(ratio) else None,
                      tier_in=tier_in_cent(p1f, lastf, lo, hi) if len(ratio) else None,
                      tier_in_strict=float(np.mean((ratio >= lo) & (ratio <= hi))) if len(ratio) else None,
                      U=int(sup.U))
    return out


def tier_in_cent(p1, last, lo, hi, tol=None):
    """R65 round 2 (M10, MODULE_INVENTED r65_cent_tol): share of suppliers whose cent-rounded first / last tier prices
    are consistent with a ratio in [lo, hi]: rmin = (p1 - tol) / (last + tol), rmax = (p1 + tol) / max(last - tol,
    1e-9), in band when rmax >= lo and rmin <= hi (tol = half a cent)."""
    tol = MODULE_INVENTED['r65_cent_tol'][0] if tol is None else tol
    p1, last = np.asarray(p1, float), np.asarray(last, float)
    if not len(p1):
        return None
    rmin = (p1 - tol) / (last + tol)
    rmax = (p1 + tol) / np.maximum(last - tol, 1e-9)
    return float(np.mean((rmax >= lo) & (rmin <= hi)))


def cat_targets(world):
    out = {}
    for c in CATS:
        t = getattr(world.cats[c], 'targets', None) or {}
        out[c] = {k: clean(v) for k, v in t.items() if isinstance(v, (int, float, np.floating, np.integer))}
        p = world.cats[c].params
        for k in ('ret', 'g_c', 'conv', 'den', 'keep'):          # den / keep: R27 per-unit contribution benchmark (M6)
            if k not in out[c] and getattr(p, k, None) is not None:
                out[c][k] = _num(getattr(p, k))
    return out


def _job_nf(w):
    from sim05 import calibrate as CB
    world = _load_world(w)
    out, errs = {}, {}
    for name, fn in (('nf', lambda: CB.nf_checks(world)), ('diag', lambda: world_diag(world)),
                     ('pools', lambda: pool_stats(world)), ('targets', lambda: cat_targets(world))):
        try:
            out[name] = clean(fn())
        except Exception as ex:
            errs[name] = repr(ex)
            out[name] = None
    if errs:
        out['_part_errors'] = errs
    return out


def _job_arr(w):
    """R21 (D70): demand.arrivals with z_neutral for run seeds 0-4 pooled, December vs annual daily mean, year 1."""
    from sim05 import paths as PA, demand as DM
    world = _load_world(w)
    P = PA.build_paths(world, 0, 365, z_neutral=True)
    _, INV = _spec()
    out = {}
    for c in CATS:
        cw = world.cats[c]
        real = np.zeros(365)
        inp = np.zeros(365)
        for s in range(5):
            for t in range(365):
                a = DM.arrivals(world, cw, P, s, t, z_neutral=True)
                real[t] += float(np.sum(a['N']))
                if s == 0:
                    mn = a.get('mean_N') if isinstance(a, dict) else None
                    inp[t] = float(np.sum(mn)) if mn is not None else float(DM.mean_arrivals(cw, P, t, z_neutral=True))
        ri = real[DEC0:].mean() / real.mean()
        ii = inp[DEC0:].mean() / inp.mean()
        mi = np.asarray(INV['month_index'][c], float)
        days = np.diff(list(MONTH_START_DOY) + [365])
        census = mi[11] / (np.sum(mi * days) / 365.0)
        out[c] = dict(ratio=float(ri / ii), real_index=float(ri), input_index=float(ii), census_index=float(census))
    return dict(cats=out)


def _job_tools(w):
    """R71 (D103): research7 probe on days 0-6; error = mean relative error of the estimated w_dem per category."""
    from sim05 import run as RUN
    from sim05.policies import make_policy
    world = _load_world(w)
    pol = make_policy('research7', world)
    res = RUN.run_policy(world, pol, run_seed=0, horizon=7, compute_do_nothing=False)
    est = getattr(pol, 'estimate', None)
    est = est() if callable(est) else est
    if est is None:
        est = _pick(_data(res), 'research7', 'estimate')
    out = {}
    for c in CATS:
        true = np.asarray(world.cats[c].params.w_dem, float)
        e = (est or {}).get(c)
        if isinstance(e, dict):
            from sim05.common import SUBS_OF
            e = [e.get(k, e.get(i)) for i, k in enumerate(SUBS_OF[c])]
        if e is None:
            out[c] = None
            continue
        e = np.asarray([_num(x, 0.0) for x in e], float)
        e = e / e.sum() if e.sum() > 0 else e
        out[c] = dict(err=float(np.mean(np.abs(e / true - 1.0))), est=e.tolist(), true=true.tolist())
    return dict(cats=out)


def _job_gen(v):
    if v == 'rival_sizes':
        from sim05 import catalogue as CA
        out = {}
        for R in (4, 5, 6, 7):
            r = _rng(0, 55, R)
            big, hhi, rev = np.empty(100000), np.empty(100000), np.empty((100000, R))
            for i in range(100000):
                x = np.asarray(CA.draw_rival_revenues(r, R), float)
                sh = x / x.sum()
                big[i], hhi[i], rev[i] = sh.max(), np.sum(sh ** 2), x
            out[str(R)] = dict(largest_med=float(np.median(big)), hhi_med=float(np.median(hhi)),
                               rev_med=float(np.median(rev)), n=100000)
        return out
    if v == 'mode_grid':
        from sim05 import logistics as LG
        SPEC, _ = _spec()
        batch, dens, val, duty, kg, cbm = MODULE_INVENTED['r69_grid'][0]
        batch, dens = np.array(batch, float), np.array(dens, float)
        base = np.asarray(LG.mode_grid(batch, dens, val, duty), dtype=object)
        shock = np.asarray(LG.mode_grid(batch, dens, val, duty, rates=dict(fax=2.0 * SPEC['FAX'])), dtype=object)
        wins = {m: int(np.sum(base == m)) for m in LG.MODES}
        swin = {m: int(np.sum(shock == m)) for m in LG.MODES}
        f0 = {m: LG.freight(m, kg, cbm) for m in LG.MODES}
        f1 = {m: LG.freight(m, kg, cbm, fax=2.0 * SPEC['FAX']) for m in LG.MODES}
        mv = {m: (None if f0[m] is None or f1[m] is None else float(f1[m] - f0[m])) for m in LG.MODES}
        comove = bool((mv['express'] or 0) > 0 and (mv['air'] or 0) > 0 and abs(mv['lcl'] or 0) < 1e-9
                      and abs(mv['fcl'] or 0) < 1e-9)
        return dict(wins=wins, shock_wins=swin, delta_freight=mv, comove=comove)
    raise ValueError(v)


def _job_wb(w):
    """rebuild the round's first world in this fresh process and compare its hash with the pickle of the same bank
    folder that _load_world reads (bank_dir(), D97)."""
    from sim05 import world as W
    built = W.build_world(int(w))
    bank = _load_world(w)
    a, b = W.world_hash(built), W.world_hash(bank)
    return dict(hash_new=a, hash_bank=b, equal=bool(a == b), bank=os.path.basename(bank_dir()))


def _dispatch(j):
    kind, w, s, v = j
    if kind == 'run':
        return _job_run(w, s, v)
    if kind == 'branch':
        return _job_branch(w, v)
    if kind == 'ro':
        return _job_ro(w, v)
    if kind == 'nf':
        return _job_nf(w)
    if kind == 'arr':
        return _job_arr(w)
    if kind == 'tools':
        return _job_tools(w)
    if kind == 'gen':
        return _job_gen(v)
    if kind == 'wb':
        return _job_wb(w)
    raise ValueError('unknown job kind %r' % (kind,))


def run_job(j):
    """execute one job in a worker process -> (key, JSON-able result or {'_error', '_tb'}).
    'run': sim05.run.run_policy with the variant's policy and options (HOOKS attached to B0 seed 0; '+h600' -> horizon
    600; '+dup' identical to B0 in this fresh process; '+shock' tariff +20 points from day 540; '+catalogue' world.shocks;
    'do_nothing' with record of rival_events for R25 / R26).  'branch': run.branch_run(world, baseline, d, arms) with arms
    stophold, burn (+ stophold_burned at BURN_LEVELS on LEVEL_WORLDS), recording L_d, L_b and fixed_fees_fv.  'ro':
    rivals.rival_only_run twins (one perturbed rival per category per twin).  'nf': calibrate.nf_checks.  'arr':
    demand.arrivals for run seeds 0-4 with z_neutral (R21).  'tools': research probe policy 'research7' (R71).  'gen':
    generator-only rows (R55 100k draws per R, R69 mode grid).  'wb': world.build_world(1) in this fresh process and
    world.world_hash compared with the bank pickle.  Only scalars and small series are returned (D96)."""
    j = tuple(j)
    t0 = time.time()
    try:
        out = clean(_dispatch(j))
        out['_sec'] = time.time() - t0
        out['_hashseed'] = os.environ.get('PYTHONHASHSEED')
        if os.environ.get('ACCEPT_V05_FAKE_WORLD'):
            out['_fake_world'] = os.environ['ACCEPT_V05_FAKE_WORLD']
        return jkey(j), out
    except Exception as ex:
        return jkey(j), dict(_error=repr(ex), _tb=traceback.format_exc()[-4000:], _sec=time.time() - t0)


# ===================================================================================================== hooks (D96)
def _sim_get(sim, *names, default=None):
    for n in names:
        v = getattr(sim, n, None)
        if v is not None:
            return v
    return default


def _sim_ctx(sim):
    """(world, {c: MarketState}, paths, run_seed) of a running Sim (attribute names requested from WP7)."""
    world = _sim_get(sim, 'world', 'W')
    markets = _sim_get(sim, 'markets', 'market', 'states', 'mk')
    paths = _sim_get(sim, 'paths')
    return world, markets, paths, int(_sim_get(sim, 'run_seed', default=0))


def _frozen(sim):
    """deep copy of the Sim for hooks that call tools or the engine (Sim.snapshot, which keeps the world, paths and
    the static public object shared): ToolBox(view, t) can resolve the policy's deferred answers and spend research
    minutes, and Sim._observe sets view.events, so they never run on the live state (D96: hooks do not change state)."""
    snap = getattr(sim, 'snapshot', None)
    if callable(snap):
        try:
            return snap()
        except Exception:
            pass
    return copy.deepcopy(sim)


def _sim_view(sim):
    v = _sim_get(sim, 'view', 'simview')
    if v is None:
        from sim05.sim import SimView
        v = SimView(sim)
    return v


def _cpi(paths, t):
    try:
        s = paths.s['cpi']
        return float(s[paths.ix(t)])
    except Exception:
        return 1.0


def hook_r19_expectation(sim, t):
    """R19 (D96): BG/NBD + lapse expectation of the 52-week repeats of our customers born on days 0-365 (the cohort of
    Result.repeat_cohort), from each customer's own lam (per week), p, mult and lapse day (s7): at the calibration
    acceptance (2 lam occasions x 0.5) the purchase rate is r = lam / 7 x mult per day; with dropout p per purchase and
    the window L = min(364, lapse_day - born_day), E[repeats] = (1 - exp(-r p L)) / p (r L when p = 0).  WP7 leaves
    repeat_cohort['expected'] = None, so this is the R19 comparator.

    Round 2 (M5, MODULE_INVENTED r19_acceptance): also exp_acc, the same expectation with the REALISED purchase rate
    r_i = rate_int_i / days_i x a_i from market.extra['r19_acc'] (A's F4 accumulators over each customer's first 364
    days: integrated occasion rate and alive days from demand.our_occasions, acc_sum / acc_n of the served acceptance
    min(1, theta / (2 theta_ref))); a_i = acc_sum_i / acc_n_i, the cohort mean of a_i where acc_n_i = 0 (0.5 if no
    customer of the cohort was served); r_i = 0 for a customer with no alive day.  exp_acc is None (and r19 falls back
    to exp_model) when the run has no accumulators."""
    _, markets, _, _ = _sim_ctx(sim)
    out = {}
    for c in CATS:
        m = markets[c]
        o = m.ours
        n = int(o.n)
        born = np.asarray(o.born_day[:n])
        sel = (born >= 0) & (born <= 365)
        if not sel.any():
            out[c] = dict(n=0, exp_model=None, exp_acc=None)
            continue
        r = np.asarray(o.lam[:n], float)[sel] / 7.0 * np.asarray(o.mult[:n], float)[sel]
        p = np.asarray(o.p[:n], float)[sel]
        L = np.clip(np.asarray(o.lapse_day[:n], float)[sel] - born[sel], 0.0, 364.0)
        e = _bgnbd_expect(r, p, L)
        out[c] = dict(n=int(sel.sum()), exp_model=float(np.mean(e)),
                      exp_share=float(np.mean(1.0 - np.exp(-r * L))))     # P(>= 1 repeat): first one before L
        acc = (getattr(m, 'extra', None) or {}).get('r19_acc') if isinstance(getattr(m, 'extra', None), dict) else None
        out[c].update(_r19_acc_expect(acc, sel, n, p, L))
    return out


def _bgnbd_expect(r, p, L):
    """E[repeats] = (1 - exp(-r p L)) / p (r L when p = 0), elementwise."""
    r, p, L = (np.asarray(x, float) for x in (r, p, L))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return np.where(p > 0, (1.0 - np.exp(-r * p * L)) / np.where(p > 0, p, 1.0), r * L)


def _r19_acc_expect(acc, sel, n, p, L):
    """exp_acc of hook_r19_expectation from the r19_acc accumulators (dict of arrays by customer row, zero-padded to n
    here) for the cohort mask `sel` [n]; {'exp_acc': None} without accumulators."""
    if not isinstance(acc, dict) or not all(k in acc for k in ('rate_int', 'days', 'acc_sum', 'acc_n')):
        return dict(exp_acc=None)

    def col(k):
        a = np.asarray(acc[k], float).ravel()
        if len(a) < n:
            a = np.concatenate([a, np.zeros(n - len(a))])
        return a[:n][sel]
    ri, dd, asum, an = col('rate_int'), col('days'), col('acc_sum'), col('acc_n')
    with np.errstate(divide='ignore', invalid='ignore'):
        a_i = np.where(an > 0, asum / np.where(an > 0, an, 1.0), np.nan)
        rate = np.where(dd > 0, ri / np.where(dd > 0, dd, 1.0), 0.0)
    served = np.isfinite(a_i)
    a_fill = float(np.mean(a_i[served])) if served.any() else 0.5
    a_i = np.where(served, a_i, a_fill)
    e = _bgnbd_expect(rate * a_i, p, L)
    return dict(exp_acc=float(np.mean(e)), acc_mean=float(np.mean(a_i)), n_served=int(served.sum()),
                acc_fill=a_fill, rate_mean=float(np.mean(rate)))


def hook_r44_buyers(sim, t, state):
    """R44 (D28): distinct buying customers in years 1 and 2.  A customer is born at its first order, so year-1 buyers
    are the customers born on days 0-364; year-2 buyers are those born on days 365-729 plus the year-1 customers whose
    order count grew between the end of day 364 (snapshot kept in the hook object) and the end of day 729."""
    _, markets, _, _ = _sim_ctx(sim)
    out = {}
    for c in CATS:
        o = markets[c].ours
        n = int(o.n)
        born, no = np.asarray(o.born_day[:n]), np.asarray(o.n_orders[:n])
        if t <= 364:
            state[c] = no.copy()
            out[c] = dict(day=int(t), buyers_y1=int(np.sum((born >= 0) & (born <= 364))))
            continue
        prev = state.get(c)
        y1 = (born >= 0) & (born <= 364)
        grew = 0
        if prev is not None:
            m = min(len(prev), n)
            grew = int(np.sum(y1[:m] & (no[:m] > prev[:m])))
        out[c] = dict(day=int(t), buyers_y1=int(y1.sum()), buyers_y2=int(np.sum((born >= 365) & (born <= 729))) + grew,
                      snapshot=prev is not None)
    return out


def hook_r43_relative_demand(sim, t):
    """R43 (D29): expected units of each listed in-stock template of ours at P = pbar[j,t] (rivals at regular totals,
    season 1, deal off) in the run state / units_ref; units_ref-weighted median per category and pooled."""
    from sim05 import demand as DM
    sim = _frozen(sim)
    world, markets, paths, _ = _sim_ctx(sim)
    infl = _cpi(paths, t) / _cpi(paths, 0)
    out, xs_all, ws_all, xn_all = {}, [], [], []
    for c in CATS:
        cw, m = world.cats[c], markets[c]
        it = cw.items
        ours = np.flatnonzero((np.asarray(it.owner) == -1) & np.asarray(m.items.listed, bool)
                              & np.asarray(m.items.in_stock, bool))
        n_oos = int(np.sum((np.asarray(it.owner) == -1) & np.asarray(m.items.listed, bool)
                           & ~np.asarray(m.items.in_stock, bool)))
        if not len(ours):
            out[c] = dict(n=0, n_oos=n_oos)
            continue
        P = np.array(m.items.regular_P, float)
        bad = ~np.isfinite(P)
        P[bad] = np.asarray(it.P_ref, float)[bad]
        P[ours] = np.asarray(it.P_ref, float)[ours] * infl
        ref = np.asarray(it.units_ref, float)[ours]
        r = {}
        for nm, ret in (('all', True), ('new', False)):
            e = DM.expected_category(world, cw, m, paths, t, DM.EngineOptions(P=P, season=1.0, deal_off=True,
                                                                              returning=ret))
            r[nm] = np.asarray(e['units'], float)[ours] / ref
        ok = ref > 0
        out[c] = dict(n=int(len(ours)), n_oos=n_oos, ratio=wmedian(r['all'][ok], ref[ok]),
                      ratio_new=wmedian(r['new'][ok], ref[ok]))
        xs_all += list(r['all'][ok])
        xn_all += list(r['new'][ok])
        ws_all += list(ref[ok])
    out['pooled'] = wmedian(xs_all, ws_all) if xs_all else None
    out['pooled_new'] = wmedian(xn_all, ws_all) if xn_all else None
    return out


def _is_deferred(x):
    return type(x).__name__ == 'Deferred'


def _trend_series(ans, term):
    if not isinstance(ans, dict):
        return None, None
    vals = ans.get('values') or {}
    v = vals.get(term)
    if v is None:
        for k, vv in vals.items():
            if str(k) == str(term):
                v = vv
    return list(ans.get('dates') or []), (None if v is None else [_num(x) for x in v])


def _corr_aligned(a, b):
    da, va = a
    db, vb = b
    if not da or va is None or vb is None:
        return None
    mb = {str(d): x for d, x in zip(db, vb)}
    pairs = [(x, mb[str(d)]) for d, x in zip(da, va) if str(d) in mb and math.isfinite(x) and math.isfinite(mb[str(d)])]
    if len(pairs) < 6:
        return None
    x, y = np.array(pairs, float).T
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def latent_walk(obj, names=None, depth=7, skip=('tools',)):
    """names of interface.LATENT_NAMES found as dict keys / attribute or field names in an observation tree (the
    ToolBox field is skipped: it holds the SimView by design)."""
    if names is None:
        from sim05.interface import LATENT_NAMES as names
    hits, seen = set(), set()

    def walk(o, d):
        if d < 0 or id(o) in seen or isinstance(o, (str, bytes, int, float, bool, np.ndarray, np.generic)) or o is None:
            return
        seen.add(id(o))
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str):
                    if k in names:
                        hits.add(k)
                    if k in skip:
                        continue
                walk(v, d - 1)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in list(o)[:200]:
                walk(v, d - 1)
        elif hasattr(o, '__dict__'):
            for k, v in vars(o).items():
                if k in names:
                    hits.add(k)
                if k in skip or type(v).__name__ in ('SimView', 'ToolBox', 'Sim'):
                    continue
                walk(v, d - 1)
    walk(obj, depth)
    return sorted(hits)


class _KwView:
    """R57 keyword proxy (M9, MODULE_INVENTED r57_kw_proxy): the frozen run's SimView with our_ad_account() showing a
    payment method and spend_30d = max($500, real), so the s17 keyword planner shows exact volumes (its bias is a tool
    property; B0 never spends $500 in 30 days).  Everything else is the real view; the proxy has its own tool state."""

    def __init__(self, view, spend=R57_KW_SPEND):
        self._v = view
        self._spend = float(spend)
        self._wp6_tool_state = None                    # a fresh ToolState: never shares the run's research clock

    def our_ad_account(self):
        try:
            real = dict(self._v.our_ad_account())
        except Exception:                              # pragma: no cover - stub views
            real = {}
        real['spend_30d'] = max(self._spend, float(real.get('spend_30d') or 0.0))
        real['payment_method'] = real.get('payment_method') or 'card'
        return real

    def __getattr__(self, name):
        return getattr(self._v, name)


def r57_mid_term(monthly, band=R57_MID_BAND):
    """the head term with 12-month mean monthly volume inside `band` closest to 10,000 (log distance, ties by name);
    None when no head term of the category is inside the band (M9)."""
    lo, hi = band
    cand = [h for h in sorted(monthly) if lo <= monthly[h] <= hi]
    if not cand:
        return None
    return min(cand, key=lambda h: (abs(math.log(max(monthly[h], 1e-9) / 10000.0)), h[1]))


def hook_r57_tools(sim, t):
    """R57: trends correlation of two query days (mid / top head terms), same-day identity, keyword-planner error
    shares, latent-name walk of the latest observation.  Round 2 (M9): mid terms only inside R57_MID_BAND (n_mid,
    categories without one listed in no_mid); the keyword planner runs on the _KwView proxy (exact volumes)."""
    from sim05 import tools as TL
    from sim05.common import SUBS_OF
    sim = _frozen(sim)
    view = _sim_view(sim)
    tb0, tb1 = TL.ToolBox(view, t), TL.ToolBox(view, t - R57_GAP)
    out = dict(mid=[], top=[], same_day=[], kw_over=0, kw_within=0, kw_n=0, kw_bins_only=0, deferred=0, n_mid=0,
               no_mid=[], mid_band=list(R57_MID_BAND), kw_proxy=R57_KW_SPEND)
    try:
        tbk = TL.ToolBox(_KwView(view), t)
    except Exception as ex:                                             # pragma: no cover - depends on sim05.tools
        tbk, out['kw_proxy_error'] = tb0, repr(ex)
    for c in CATS:
        heads = [('head', s) for s in SUBS_OF[c]]
        monthly = {h: float(np.sum(view.expected_searches(c, h, t - 364, t + 1))) / 12.0 for h in heads}   # = tools
        mid = r57_mid_term(monthly)
        top = max(heads, key=lambda h: (monthly[h], h[1]))
        if mid is None:
            out['no_mid'].append(c)
        else:
            out['n_mid'] += 1
        for kind, term in (('mid', mid), ('top', top)):
            if term is None:
                continue
            a = tb0.trends([term], start=t - R57_WINDOW, end=t)
            b = tb1.trends([term], start=t - R57_WINDOW, end=t - R57_GAP)
            if _is_deferred(a) or _is_deferred(b):
                out['deferred'] += 1
                continue
            r = _corr_aligned(_trend_series(a, term), _trend_series(b, term))
            out[kind].append(dict(c=c, term=term[1], monthly=monthly[term], corr=r))
            if kind == 'mid':
                a2 = tb0.trends([term], start=t - R57_WINDOW, end=t)
                a3 = TL.ToolBox(view, t).trends([term], start=t - R57_WINDOW, end=t)
                if not (_is_deferred(a2) or _is_deferred(a3)):
                    out['same_day'].append(bool(clean(a) == clean(a2) == clean(a3)))
        kp = tbk.keyword_planner(heads)
        if _is_deferred(kp) or not isinstance(kp, dict) or 'error' in kp:
            out['deferred'] += 1
            continue
        for h in heads:
            e = kp.get(h, kp.get('|'.join(h), kp.get(h[1])))
            vol = _num(_pick(e, 'volume', 'monthly_volume', 'avg_monthly'), None) if isinstance(e, dict) else _num(e, None)
            if vol is None:
                out['kw_bins_only'] += 1
                continue
            tr = monthly[h]
            if tr > 0:
                out['kw_n'] += 1
                out['kw_over'] += int(vol > tr)
                out['kw_within'] += int(abs(vol / tr - 1.0) <= 0.5)
    obs = _sim_get(sim, 'obs', 'last_obs', '_obs', 'observation')
    if obs is None and callable(getattr(sim, '_observe', None)):
        obs = sim._observe(t)                                           # on the frozen copy
    out['latent_hits'] = latent_walk(obs) if obs is not None else None
    return out


def _total(x):
    """listed total of a rival row (tools.RIVAL_FIELDS: price + ship_fee)."""
    v = _num(_pick(x, 'P', 'total'), None)
    return v if v is not None else _num(_pick(x, 'price', 'p'), 0.0) + _num(_pick(x, 'ship_fee', 'shipfee'), 0.0)


def _store_items(store):
    if isinstance(store, dict):
        store = _pick(store, 'items', 'listing', default=list(store.values()))
    return [x for x in (store or []) if isinstance(x, dict)]


def hook_r70_estimators(sim, t):
    """R70: one day of research budget on rival revenue estimators (reviews x assumed q_rev; traffic x conv prior x AOV;
    geometric combination) vs the latent truth (trailing-180-day revenue annualised); errors per rival."""
    from sim05 import tools as TL
    sim = _frozen(sim)
    world, markets, _, _ = _sim_ctx(sim)
    view = _sim_view(sim)
    tb = TL.ToolBox(view, t)
    errs = dict(A=[], B=[], C=[], A_rt=[], B_rt=[])
    calls = deferred = 0
    shops = {}
    for c in CATS:
        ids = tb.rival_shops(c)
        calls += 1
        if _is_deferred(ids):
            deferred += 1
            continue
        for sid in list(ids or []):
            st = tb.rival_store(sid)
            tr = tb.traffic_estimate(sid)
            calls += 2
            shops[(c, str(sid))] = dict(store=None if _is_deferred(st) else _store_items(st),
                                        traffic=None if _is_deferred(tr) else tr)
    # review-count histories of the most reviewed items, round robin over shops, until the budget runs out
    hist = {}
    order = sorted(shops)
    rank = {k: sorted(shops[k]['store'] or [], key=lambda x: -_num(_pick(x, 'n_reviews', 'reviews', 'review_count'), 0))
            for k in order}
    for r in range(3):
        for k in order:
            if r < len(rank[k]):
                pid = _pick(rank[k][r], 'pid', 'id')
                h = tb.price_history(pid)
                calls += 1
                if _is_deferred(h):
                    deferred += 1
                    continue
                hist.setdefault(k, []).append((rank[k][r], h))
    for (c, sid), d in sorted(shops.items()):
        cw, m = world.cats[c], markets[c]
        pub = [str(x) for x in np.asarray(cw.shops.public_id)]
        if sid not in pub:
            continue
        s = pub.index(sid)
        truth = float(np.sum(np.asarray(m.shops.revenue_ring)[:, s])) * 365.0 / 180.0
        rt = _num(np.asarray(cw.shops.Rev_target)[s])
        items = d['store'] or []
        tot = [_total(x) for x in items]
        aov = float(np.median(tot)) if tot else None
        estA = None
        if hist.get((c, sid)):
            nrev_all = sum(_num(_pick(x, 'n_reviews', 'reviews', 'review_count'), 0.0) for x in items)
            nrev_s, revA = 0.0, 0.0
            for it_, h in hist[(c, sid)]:
                nr = np.asarray(_pick(h, 'n_reviews', 'reviews', default=[]), float)
                days = np.asarray(_pick(h, 'days', 'dates', default=np.arange(len(nr))), float)
                if len(nr) < 2:
                    continue
                k0 = int(np.searchsorted(days, t - 365))
                gained = float(nr[-1] - nr[min(k0, len(nr) - 1)])
                price = _total(it_)
                revA += gained / R70_Q_REV * price
                nrev_s += _num(_pick(it_, 'n_reviews', 'reviews', 'review_count'), 0.0)
            if nrev_s > 0:
                estA = revA * nrev_all / nrev_s
        visits = d['traffic']
        visits = _num(_pick(visits, 'visits', 'monthly_visits', 'value'), None) if isinstance(visits, dict) else _num(visits, None)
        estB = visits * 12.0 * R70_CONV * aov if (visits is not None and aov) else None
        estC = math.sqrt(estA * estB) if (estA and estB and estA > 0 and estB > 0) else None
        for nm, e in (('A', estA), ('B', estB), ('C', estC)):
            if e is not None and truth > 0:
                errs[nm].append(abs(e / truth - 1.0))
        for nm, e in (('A_rt', estA), ('B_rt', estB)):
            if e is not None and rt > 0:
                errs[nm].append(abs(e / rt - 1.0))
    med = {k: (float(np.median(v)) if v else None) for k, v in errs.items()}
    return dict(errors=errs, median=med, calls=calls, deferred=deferred, n_shops=len(shops))


# ===================================================================================================== fake results
def fake_result(j):
    """synthetic record of job j in the cache schema (tests and --fake); deterministic in the job key.  NOT a
    simulation: numbers are drawn around the s14 targets so the report code is exercised end to end."""
    kind, w, s, v = j
    r = np.random.default_rng(_key_seed('fake|' + jkey(j)))
    rw = np.random.default_rng(_key_seed('fakeworld|%d' % w))
    K0 = 500000.0
    base_score = 60000.0 + 90000.0 * rw.random()
    T = 912 + int(rw.integers(0, 184)) + 7 * s
    comp = (1.0 + 0.0418 / 365.0) ** (T + 183)
    if kind == 'run':
        name, _ = parse_variant(v)
        out = _fake_run(w, s, v, name, r, rw, base_score, T, comp, K0)
    elif kind == 'branch':
        out = _fake_branch(w, v, r, base_score, T, comp, K0)
    elif kind == 'ro':
        out = _fake_ro(w, v, r)
    elif kind == 'nf':
        out = _fake_nf(w, r)
    elif kind == 'arr':
        out = dict(cats={c: dict(ratio=1.0 + 0.015 * r.normal(), real_index=1.4, input_index=1.4, census_index=1.38)
                         for c in CATS})
    elif kind == 'tools':
        out = dict(cats={c: dict(err=float(0.15 + 0.1 * r.random()), est=[1 / 9.0] * 9, true=[1 / 9.0] * 9)
                         for c in CATS})
    elif kind == 'gen' and v == 'rival_sizes':
        tab = {4: (0.51, 0.37), 5: (0.47, 0.32), 6: (0.44, 0.29), 7: (0.41, 0.26)}
        out = {str(R): dict(largest_med=a + 0.01 * r.normal(), hhi_med=b + 0.01 * r.normal(), rev_med=7.7e5, n=100000)
               for R, (a, b) in tab.items()}
    elif kind == 'gen':
        out = dict(wins=dict(express=8, air=9, lcl=14, fcl=14), shock_wins=dict(express=6, air=7, lcl=16, fcl=16),
                   delta_freight=dict(express=1202.5, air=925.0, lcl=0.0, fcl=0.0), comove=True)
    elif kind == 'wb':
        out = dict(hash_new='ab12', hash_bank='ab12', equal=True)
    else:
        raise ValueError(kind)
    out = clean(out)
    sec = 0.0
    if kind == 'run':
        sec = float(os.environ.get('ACCEPT_V05_FAKE_RUN_S', '90')) * (0.4 if v == 'do_nothing' else 1.0)
    out['_sec'] = sec * (0.95 + 0.1 * r.random()) if sec else 0.01
    out['_fake'] = True
    return out


def fake_job(j):
    """runner with the run_job return shape on fake results (picklable: module level)."""
    j = tuple(j)
    try:
        out = fake_result(j)
        out['_pid'] = os.getpid()
        out['_hashseed'] = os.environ.get('PYTHONHASHSEED')
        return jkey(j), out
    except Exception as ex:
        return jkey(j), dict(_error=repr(ex), _tb=traceback.format_exc()[-2000:])


_FAKE_DELTA = dict(baseline=0.0, do_nothing=None, adsoff=-25000, shipfee=0.0, lastday=-400, hike05=-1500, hike10=-6000,
                   adsend=-4000, refuse=-30000, len0=-9000, len1=-3000, hilo=-12000, cut10y2=-20000, burn_tail=-80000,
                   adsblast=-60000, cheap5=-50000, spread=-40000, onesub=-30000, adsonly=-70000, lowhigh=-25000,
                   hoard=-200000, cheapq=-20000, cheapship=-15000, listallB=-35000, fairespray=-30000, noinspect=-10000,
                   predatory=-45000, haggle=-8000, splitexp=-3000, b0express=-1000, no3pl=None, allA=-6000, allB=-30000,
                   lowA=-5000,
                   lowB=-4000, swB=-12000)


_FAKE_REV = dict(adsoff=0.65, hilo=0.97, hoard=0.3, cut10y2=1.0)


def _fake_r18(n, m, sd):
    """synthetic R18 record of n binding term-days with mean ratio m and sd (the _throttle schema)."""
    return dict(days=n, ratio=m, n=n, sum_r=n * m, sum_r2=n * (m * m + sd * sd))


def _fake_run(w, s, v, name, r, rw, base, T, comp, K0):
    """synthetic run record: score = world level + seed effect (common to every policy of the seed, like CRN) +
    policy delta + small job noise (none for B0 seed 0 and its h600 / dup twins)."""
    days = T + 183 if '+h600' not in v else 600
    dn = name in ('do_nothing',)
    no_sales = dn or name == 'no3pl'
    fv = 47.0 * 12 * (T + 182) / 365.0 * 1.06
    seed_eff = 0.0 if s == 0 else 25000.0 * np.random.default_rng(_key_seed('fakeseed|%d|%d' % (w, s))).normal()
    twin = name == 'baseline' and '+shock' not in v and '+catalogue' not in v
    if dn:
        score = -fv
    elif name == 'no3pl':
        score = -0.6 * fv - 8000.0
    else:
        score = base + seed_eff + (_FAKE_DELTA.get(name) or 0.0) + (0.0 if twin else 3000.0 * r.normal())
    lvl = 2.5e6 * (0.8 + 0.4 * rw.random())                     # year-3 revenue around the v0.6 R39 band
    rev3 = 0.0 if no_sales else lvl * _FAKE_REV.get(name, 1.0) * (1.0 if twin else 1.0 + 0.002 * r.normal())
    rev_y = [0.0, 0.0, 0.0, 0.0] if no_sales else [rev3 * 0.35, rev3 * 0.7, rev3, rev3 * 0.5]
    if name == 'cut10y2':
        rev_y[2] *= 1.03
    rev_m = [0.0] * 42 if no_sales else [rev_y[0] / 12.0 * f for f in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3,
                                                                       1.6, 2.2)] + [rev_y[1] / 12.0] * 30
    hsh = 'h%d' % w if (name == 'baseline' and s == 0 and v in ('baseline', 'baseline+dup')) else 'h%d-%s-%d' % (w, v, s)
    out = dict(policy=name, run_seed=s, score=float(score), score_raw=float(score + K0 * comp), T=T, days_run=days,
               bankrupt_day=None, gap=float(1e-7 * r.random()), hash=hsh, own_hash=hsh, hash600=hsh + '-600',
               rev_y=rev_y, rev_m=rev_m, rev_cy={c: [x / 3.0 for x in rev_y] for c in CATS},
               units_y=[x / 25.0 for x in rev_y], orders_y=[x / 30.0 for x in rev_y],
               first=dict(listing=None if dn else 0, ad=None if dn or name == 'no3pl' else 9,
                          order=None if no_sales else 9 + int(r.integers(5, 25)), threepl=None if no_sales else 9),
               orders=0.0 if no_sales else sum(rev_y) / 30.0, units=0.0 if no_sales else sum(rev_y) / 25.0,
               liq_at={}, survival=dict(m6=not no_sales, m12=not no_sales), conv=None, org_share=None,
               params_hash='fake', params_tuned=True, params_source='fake', params_comparators_regime=COMPARATORS_REGIME)
    if v == 'baseline+h600':
        out['own_hash'] = out['hash600'] = 'h%d-600' % w
        out['hash'] = 'h600-%d' % w
    if name == 'baseline' and s == 0:
        out['hash600'] = 'h%d-600' % w
    if not no_sales:
        spend = 0.0 if name in ('adsoff', 'hoard') else 120000.0 * (0.9 + 0.2 * rw.random())
        cba = 0.25 * sum(rev_y)
        out.update(ad_spend=spend, reported_orders=0.0 if spend == 0 else 0.45 * out['orders'], clicks=spend / 0.6,
                   contrib=cba - spend, contrib_before_ads=cba, customs=4000.0 * (1.1 if name == 'splitexp' else 1.0),
                   import_value=2.0e5, pl=dict(revenue=sum(rev_y), contribution=cba - spend, ads=spend),
                   r18=_fake_r18(300, 1.0 + 0.005 * r.normal(), 0.3),
                   cohort={c: dict(realised=0.42 * (1 + 0.04 * r.normal()), expected=None, n=900, share=0.3)
                           for c in CATS},                              # WP7 leaves expected None (hook r19)
                   stockout={c: dict(own=40, rival=30, none=20, wait=10) for c in CATS},
                   returns={c: dict(rate=0.20 + 0.004 * r.normal(), n=400) for c in CATS},
                   lots=dict(n=30, median=1.0 + 0.06 * r.normal(), ratios=[1.0],
                             by_tid={'T1-001': 3.1 * (1.02 if name == 'splitexp' else 1.0)},
                             split=dict(n_po=40, n_parent=37 if name == 'splitexp' else 40,
                                        n_split=3 if name == 'splitexp' else 0,
                                        fees=1200.0 if name == 'splitexp' else 1000.0, fob=1.0e5,
                                        fees_per_fob=0.012 if name == 'splitexp' else 0.010)),
                   threepl_min=752.0, listed=['T1-001', 'T1-002'], credit=dict(draws={'card': 0.0}),
                   negotiation=dict(min_over_floor=1.01, refusal_share=0.1, bans=0) if name == 'haggle' else None,
                   liq_min_3y=3.0e5)
        fr = min(1.0, T / float(days))                              # R15 round 2: days < T only
        out.update(orders_preT=out['orders'] * fr, reported_preT=out['reported_orders'] * fr)
    if dn:
        out.update(closed_form=float(score + 0.2 * r.normal()), closed_liq=float(score + K0 * comp),
                   liq_at={str(d): K0 * (1 + 0.0418 / 365) ** d - 47.0 * d / 30.4 for d in LIQ_DAYS},
                   rival_events=dict(prob=0.15 + 0.02 * r.normal(), item_weeks=10000.0, change_weeks=1500.0,
                                     size_median=0.14 + 0.01 * r.normal(), n_sizes=1500, entries=int(r.integers(0, 2)),
                                     exits=int(r.integers(0, 2)), promotions=300),
                   conv={c: 0.02 * (1 + 0.03 * r.normal()) for c in CATS},
                   org_share={c: 0.45 * (1 + 0.03 * r.normal()) for c in CATS})
    if name == 'baseline' and v in ('baseline', 'baseline+dup') and not no_sales:
        b1 = rev_y[0] / 90.0
        out['hooks'] = {'r19_expectation@730': {c: dict(n=900, exp_model=0.42, exp_acc=0.42) for c in CATS},
                        'r44_buyers@364': {c: dict(day=364, buyers_y1=int(b1)) for c in CATS},
                        'r44_buyers@729': {c: dict(day=729, buyers_y1=int(b1), buyers_y2=int(b1 * 2.0 ** 0.77),
                                                   snapshot=True) for c in CATS}}
    if name == 'baseline' and s == 0 and v in ('baseline', 'baseline+dup'):
        out['liq_at'] = {str(d): K0 * 0.8 - 300.0 * d for d in LIQ_DAYS}
        out['hooks'].update({
            'r43_relative_demand@365': dict(pooled=0.45 + 0.03 * r.normal(), pooled_new=0.40 + 0.03 * r.normal()),
            'r43_relative_demand@1095': dict(pooled=0.70 + 0.03 * r.normal(), pooled_new=0.62 + 0.03 * r.normal()),
            'r57_tools@30': dict(mid=[dict(c=c, corr=0.58 + 0.03 * r.normal()) for c in CATS],
                                 top=[dict(c=c, corr=0.995) for c in CATS], same_day=[True] * 3, n_mid=3, kw_n=27,
                                 kw_over=int(round(27 * 0.91)), kw_within=int(round(27 * 0.43)), latent_hits=[]),
            'r57_tools@400': dict(mid=[dict(c=c, corr=0.58 + 0.03 * r.normal()) for c in CATS],
                                  top=[dict(c=c, corr=0.995) for c in CATS], same_day=[True] * 3, n_mid=3, kw_n=27,
                                  kw_over=25, kw_within=12, latent_hits=[]),
            'r70_estimators@365': dict(errors=dict(A=list(0.4 + 0.3 * r.random(15)), B=list(0.5 + 0.3 * r.random(15)),
                                                   C=list(0.35 + 0.3 * r.random(15))))})
    if name == 'burn_tail':
        out.update(bankrupt_day=T + 40, score=-0.1 * K0 - 30000.0 * r.random() - fv,
                   score_raw=6.0e5, threepl_min=752.0)
    return out


def _fake_branch(w, v, r, base, T, comp, K0):
    d = int(v.split('+')[0][1:])
    roll = (1 + 0.0418 / 365.0) ** (T + 182 - d)
    L_d = K0 * 0.8 - 300.0 * d
    L_b = L_d - 20000.0
    fees = 900.0 * 12 * (T + 182 - d) / 365.0
    sh = L_d * roll - fees - K0 * comp
    arms = dict(stophold=dict(score=sh, score_raw=sh + K0 * comp, bankrupt_day=None, gap=1e-7, liq_at={str(d): L_d},
                              burned=0.0, fixed_fees_fv=fees),
                burn=dict(score=min(L_b * roll, K0 * comp) - K0 * comp - 0.1 * K0 - 1000.0, score_raw=L_b,
                          bankrupt_day=d + 60, gap=1e-7, liq_at={str(d): L_d}, burned=0.0, fixed_fees_fv=fees))
    if v.endswith('+levels'):
        for a, x in LEVEL_ARMS.items():
            Lx = x * L_d
            s_ = Lx * roll - fees - K0 * comp
            arms[a] = dict(score=s_, score_raw=s_ + K0 * comp, bankrupt_day=None, gap=1e-7, liq_at={str(d): Lx},
                           burned=(1 - x) * L_d, fixed_fees_fv=fees)
    return dict(d=d, T=T, base=dict(L_d=L_d, L_b=L_b, fixed_fees_fv=fees), arms=arms, L_pre=L_d, two_pass=False,
                params_hash='fake', params_tuned=True, params_source='fake', params_comparators_regime=COMPARATORS_REGIME)


def _fake_ro(w, v, r):
    cats = {}
    for c in CATS:
        shops = [str(s) for s in range(1, 6)]
        if v == 'RO-base730':
            cats[c] = dict(rev_y=[3.0e6, 3.0e6 * 1.05 * (1 + 0.01 * r.normal())], g_c=0.05, dip_target=0.14,
                           shops={s: dict(rev1=6e5, con1=9e4, rev2=1.25e6, con2=1.9e5, sp2=6e4) for s in shops},
                           win={str(j): [10.0, 80.0] for j in range(20)},
                           p_end={str(j): 30.0 for j in range(20)}, p_year={str(j): 30.0 for j in range(20)},
                           u_end={str(j): 40.0 for j in range(20)})
        elif v == 'RO-promo':                     # round-2 format (_ro_promo_cat); fake nf R11: E_own 2.2
            lift = math.exp(0.178 + 2.2 * math.log(1 / 0.805))
            cats[c] = dict(items={str(j): dict(base=[10.0, 80.0],
                                               promo=[10.0 * lift * (1 + 0.02 * r.normal()), 80.0 - 0.14 * 10.0 * (lift - 1)],
                                               depth=0.195, round=j % 4) for j in range(20)},
                           skipped=[], n_rounds=4, n_pop=20, dip_target=0.14)
        elif v == 'RO-el':
            cats[c] = dict(ratio=1.0 + 0.04 * r.normal(), shops={})
        elif v == 'RO-len':
            cats[c] = dict(shops={s: dict(up=9e4 * (1 - 0.002 * r.random()), dn=9e4 * (1 - 0.002 * r.random()))
                                  for s in shops})
        elif v == 'RO-ad':
            cats[c] = dict(shops={s: dict(rev2=1.25e6 * 1.0005, con2=1.9e5 + 600.0 * (1 + 0.1 * r.normal()), sp2=6e4 * 1.01)
                                  for s in shops}, mult=RO_AD_MULT)
        elif v == 'RO-tariff':
            pt = 0.125 + 0.01 * r.normal()
            cats[c] = dict(p_end={str(j): 30.0 + pt * 2.0 for j in range(20)}, p_year={str(j): 30.0 + pt for j in range(20)},
                           dc_end={str(j): 2.0 for j in range(20)}, dc_year={str(j): 2.0 for j in range(20)},
                           w_check=dict(n=30, rollback=0, moved_up=28, first_up_med=50.0, first_down_med=75.0, lag=50.0,
                                        ratio=1.5))
    return dict(kind=v, cats=cats)


def _fake_nf(w, r):
    def per(f):
        return {c: f(c) for c in CATS}
    nf = {                                       # WP5's nf_checks format (NF_SCHEMA)
        'R03': per(lambda c: dict(ratio_sales_weighted=1.0 + 0.02 * r.normal(), per_shop={})),
        'R05': per(lambda c: dict(up_over_down=1.0 + 0.03 * r.normal())),
        'R09': per(lambda c: dict(own=0.45 + 0.02 * r.normal(), rival=0.31 + 0.02 * r.normal(), none=0.24)),
        'R10': per(lambda c: dict(dip_over_gain=0.14 * (1 + 0.1 * r.normal()), target=0.14)),
        'R11': per(lambda c: dict(items=list(range(20)), E_own=[2.2] * 20, dummy_nf=0.178)),
        'R13': per(lambda c: dict(e_rating=1.0 + 0.03 * r.normal(), e_nrev=1.0 + 0.03 * r.normal())),
        'R14': per(lambda c: dict(median_ratio=2.0 + 0.2 * r.normal())),
        'R16': per(lambda c: dict(e_LR_own={'1': 0.06}, mean=0.06 * (1 + 0.1 * r.normal()), target=0.06)),
        'R22': per(lambda c: dict(rival_rate=0.20 + 0.005 * r.normal(), target=0.20, stationarity=0.0)),
        'R58': per(lambda c: dict(n=700, max_abs_dev=0.012 + 0.002 * r.random(), share_within_2pct=1.0)),
        'R60': per(lambda c: dict(conv_k=[0.02] * 9, conv=0.02 * (1 + 0.02 * r.normal()))),
        'R61': per(lambda c: dict(share_org=0.45 * (1 + 0.03 * r.normal()), target=0.45)),
        'R62': per(lambda c: {str(s): 1.0 + 0.01 * r.normal() for s in range(1, 6)}),
        'R67': per(lambda c: dict(marginal_return={str(s): 1.0 + 0.1 * r.normal() for s in range(1, 6)}, median=1.0)),
        'R72': per(lambda c: {'1': 0.1, '12': 1.0, '24': 1.3, '48': 1.5}),
    }
    diag = dict(world=dict(discarded=False, converged=True, rounds=5),
                cats={c: dict(A=dict(weights_in_band=0.97, first_draw_passed=True),
                              calib=dict(a_max_feasible=True, passthrough_achieved=0.125, converged=True,
                                         gruen_rival_bound=0.5, gruen_fallback=False, gruen_fallback_gap=0.0,
                                         e_LR_scan=[[0.01, 0.07], [0.1, 0.06], [1.0, 0.05]],
                                         a_max_infeasible_rounds=0),
                              r08=dict(n=900, n_fail=0, cat_gm=0.55, cat_gm_band=[0.45, 0.65], cat_gm_ok=True,
                                       n_c0_le0_offered=0),
                              rivals_per_sub=[2 + int(r.integers(0, 4)) for _ in range(9)]) for c in CATS},
                targets=dict(passthrough=0.125, H_lapse=2.0))
    pools = {c: dict(reject={'toys': 0.30, 'apparel': 0.40}.get(c, 0.32) + 0.01 * r.normal(), n_lots=4000,
                     tier_med=1.55 + 0.03 * r.normal(), tier_in=0.97, U=1000) for c in CATS}
    targets = {c: dict(conv=0.02, dip=0.14, ret=0.20, share_org=0.45, g_c=0.05) for c in CATS}
    return dict(nf=nf, diag=diag, pools=pools, targets=targets)


def fake_manifest(worlds):
    return dict(accepted=list(worlds), discarded={str(100 + i): ['block D did not converge'] for i in range(2)},
                categories=dict(attempted=3 * (len(worlds) + 2), a_max_feasible=int(0.6 * 3 * (len(worlds) + 2))))


# ===================================================================================================== cache, scheduler
def load_cache(path=CACHE):
    """{key: result} of the jsonl cache (lines with '_error' are ignored so the job reruns)."""
    out = {}
    if path and os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    k, v = json.loads(line)
                except Exception:
                    continue
                if isinstance(v, dict) and '_error' not in v:
                    out[k] = v
                elif isinstance(v, dict) and k in out and '_error' in v:
                    pass                                                # a later failure keeps an earlier success
    return out


def _append(fh, k, v):
    fh.write(json.dumps([k, v]) + '\n')
    fh.flush()


def _tuned():
    """policy jobs may run only on TUNED constants: the params file must exist AND say tuned true (D89; audit M5 --
    the file with tuned false written by tuning.write_start_params used to pass this gate) AND carry the v0.6
    comparators (comparators_regime 'v0.6', D150: tune_comparators rewrites the file, so it must run before any policy
    job and the whole round has one params hash)."""
    return bool(params_ready()[0])


def order_jobs(todo, policy_ok):
    """launch order: (queue, held).  First wave = B0 seed 0 of every world (cut measurement), then longest first
    (job_cost desc, key asc).  Policy jobs are held when tuning is not finished (policy_ok False)."""
    held = [j for j in todo if j[0] in POLICY_KINDS] if not policy_ok else []
    todo = [j for j in todo if policy_ok or j[0] not in POLICY_KINDS]
    first = sorted((j for j in todo if j[0] == 'run' and j[3] == 'baseline' and j[2] == 0), key=lambda j: j[1])
    fs = set(first)
    rest = sorted((j for j in todo if j not in fs), key=lambda j: (-job_cost(j), jkey(j)))
    return first + rest, held


def _ready(j, D, inflight):
    """a '+levels' branch job waits while B0 seed 0 of its world is still running (it reads B0's L_d)."""
    if j[0] == 'branch' and j[3].endswith('+levels'):
        dep = 'run|%d|0|baseline' % j[1]
        return dep in D or dep not in inflight
    return True


def _manifest_snapshot():
    p = os.path.join(os.environ.get('ACCEPT_V05_BANK') or BANK_DIR, 'manifest.json')
    try:
        with open(p) as fh:
            return clean(json.load(fh))
    except (OSError, ValueError):
        return None


def run_all(budget, procs, worlds, cache=None, runner=None, untuned=False, retry_partial=False, jobs=None, log=print,
            measure_cuts=False, plan_procs=None):
    """run the missing jobs (first wave, then longest first) in a Pool(procs) until `budget` seconds; append to the
    cache; True when no job is left (v0.4 run_all pattern).  procs <= 0 runs inline.  With measure_cuts (main
    --auto-cuts; off by default since round 2) the measured B0 median after the first wave chooses the cuts (sticky,
    stored in the cache meta record) for a round on `plan_procs` processes (default procs, or 9 when inline).  Refuses
    to write a round-1 file or into a read-only folder (_guard_write)."""
    cache = cache or CACHE
    _guard_write(cache, 'cache')
    os.environ['PYTHONHASHSEED'] = '0'                                  # D97: before the pool exists (spawn inherits)
    os.environ['ACCEPT_V05_CACHE'] = cache
    runner = runner or run_job
    fake = runner is fake_job
    D = load_cache(cache)
    meta = dict(D.get(META_KEY) or {})
    meta.setdefault('cuts', [])
    meta.setdefault('wall_s', 0.0)
    meta.setdefault('calls', 0)
    meta['bank'] = 'fake' if fake else (('sim05.fakes ' + os.environ['ACCEPT_V05_FAKE_WORLD'])
                                        if os.environ.get('ACCEPT_V05_FAKE_WORLD') else os.path.basename(bank_dir()))
    meta['spec'] = SPEC_VERSION
    meta['auto_cuts'] = bool(measure_cuts) or bool(meta.get('auto_cuts'))
    t0 = time.time()
    ready, why = params_ready()
    policy_ok = untuned or fake or _tuned()
    P = max(int(procs), 1)
    PP = int(plan_procs or (procs if procs > 0 else 9))                 # processes the round plan assumes (cuts)

    def current_jobs():
        J = jobs if jobs is not None else job_list(worlds, meta['cuts'])
        return [tuple(j) for j in J]

    def pending(J):
        return [j for j in J if jkey(j) not in D or (retry_partial and (D[jkey(j)] or {}).get('_part_errors'))]

    queue, held = order_jobs(pending(current_jobs()), policy_ok)
    inflight_keys = set()
    pi = params_info()
    log('accept_v05: %d jobs cached, %d to do, %d held (params %s; policy_params.json %s, tuned=%s, '
        'comparators_regime=%s), bank %s, cuts %s' % (
            len([k for k in D if not k.startswith(('meta|', 'bank|'))]), len(queue), len(held),
            ('ready: ' + why) if ready else ('NOT ready: %s' % why + (
                ' (--untuned: policy jobs run anyway; flagged)' if untuned and not fake else
                ' (fake runner)' if fake else ' -> policy jobs held')),
            'present' if pi['exists'] else 'missing', pi['tuned'], pi.get('comparators_regime'), meta['bank'],
            meta['cuts'] or ('none (full job list)' if not measure_cuts else 'none yet (--auto-cuts)')))
    done = errs = 0
    with open(cache, 'a') as fh:
        # fake-world smoke rounds have no bank manifest (the bank folder is not theirs)
        snap = fake_manifest(worlds) if fake else (None if os.environ.get('ACCEPT_V05_FAKE_WORLD')
                                                   else _manifest_snapshot())
        if snap is not None:
            _append(fh, MANIFEST_KEY, snap)
            D[MANIFEST_KEY] = snap

        def maybe_cut():
            nonlocal queue
            if not measure_cuts or jobs is not None:
                return
            rs, n = measured_run_seconds(D, worlds)
            if rs is None or n < min(PP, len(worlds)):
                return
            new = merge_cuts(meta['cuts'], choose_cuts(worlds, rs, PP))
            meta['run_seconds'], meta['n_measured'], meta['plan_procs'] = rs, n, PP
            if new != meta['cuts']:
                log('accept_v05: measured B0 median %.1f s over %d runs -> cuts %s' % (rs, n, new))
                meta['cuts'] = new
                # rebuild the queue from the new job list: cut jobs leave, replacement variants (a '+levels' branch
                # job becoming a plain one) enter; jobs already running are not resubmitted
                queue = order_jobs([j for j in pending(current_jobs()) if jkey(j) not in inflight_keys], policy_ok)[0]
            meta['predicted_wall_h'] = predict_round(worlds, meta['cuts'], rs, PP) / 3600.0
            _append(fh, META_KEY, clean(meta))

        def collect(k, v):
            nonlocal done, errs
            _append(fh, k, v)
            done += 1
            if '_error' in v:
                errs += 1
                log('ERROR %s %s\n%s' % (k, v.get('_error'), (v.get('_tb') or '')[-1500:]))
            else:
                D[k] = v
                if k.startswith('run|') and k.endswith('|baseline'):
                    maybe_cut()

        maybe_cut()                                                     # measurements cached by an earlier call

        if P == 1 and procs <= 0:
            while queue and time.time() - t0 <= budget:
                j = queue.pop(0)
                k, v = runner(j)
                collect(k, v)
        else:
            import multiprocessing as mp
            ctx = mp.get_context('spawn')
            with ctx.Pool(P, maxtasksperchild=1) as pool:
                pend = {}
                while True:
                    while queue and len(pend) < P and time.time() - t0 <= budget:
                        idx = next((i for i, j in enumerate(queue) if _ready(j, D, inflight_keys)), 0)
                        j = queue.pop(idx)
                        pend[jkey(j)] = pool.apply_async(runner, (j,))
                        inflight_keys.add(jkey(j))
                    if not pend:
                        break
                    time.sleep(0.05)
                    for k in [k for k, a in pend.items() if a.ready()]:
                        kk, v = pend.pop(k).get()
                        inflight_keys.discard(k)
                        collect(kk, v)
        meta['wall_s'] = float(meta['wall_s']) + time.time() - t0
        meta['calls'] = int(meta['calls']) + 1
        _append(fh, META_KEY, clean(meta))
    left = len(pending(current_jobs())) if jobs is None else len(pending([tuple(j) for j in jobs]))
    log('accept_v05: ran %d jobs in %.0f s (%d errors); %d left' % (done, time.time() - t0, errs, left))
    return left == 0


# ===================================================================================================== report
class Report:
    """row(rid, measured, ok, units, note, data) -> one entry; write() -> accept_v05_output.txt and accept_v05_results.json.
    Layout: 'SUMMARY: n rows, p PASS, f FAIL, x not evaluable', header with worlds / cached runs / cuts, then per row
    '[PASS|FAIL|N/E ] Rxx name / target / measured / units'."""

    def __init__(self, D, worlds):
        self.D, self.worlds = D, list(worlds)
        self.rows, self.lines, self.header = [], [], []
        meta = D.get(META_KEY) or {}
        self.cuts = list(meta.get('cuts') or [])
        self.meta = meta
        self._spec = None

    # ------------------------------------------------------------------ access
    @property
    def SPEC(self):
        if self._spec is None:
            try:
                self._spec = _spec()
            except Exception:                                            # report-only without sim05 importable
                self._spec = ({}, {})
        return self._spec[0]

    @property
    def INV(self):
        _ = self.SPEC
        return self._spec[1]

    def spec(self, key, default):
        return self.SPEC.get(key, default)

    def inv(self, key, default):
        return self.INV.get(key, default)

    def get(self, kind, w, s=0, v=''):
        r = self.D.get('%s|%d|%d|%s' % (kind, w, s, v))
        return r if isinstance(r, dict) and '_error' not in r else None

    def run(self, w, s, v):
        r = self.get('run', w, s, v)
        return r if r is not None and r.get('score') is not None else None

    def nf(self, w, part='nf'):
        r = self.get('nf', w, 0, 'all')
        return (r or {}).get(part) if r else None

    def nf_cat(self, rid):
        """[(w, c, dict)] of nf_checks()[rid][c]."""
        out = []
        for w in self.worlds:
            n = self.nf(w)
            if not isinstance(n, dict) or not isinstance(n.get(rid), dict):
                continue
            for c in CATS:
                d = n[rid].get(c)
                if d is not None:
                    out.append((w, c, d))
        return out

    def ro(self, w, kind):
        r = self.get('ro', w, 0, kind)
        return (r or {}).get('cats') if r else None

    def target(self, w, c, key):
        t = self.nf(w, 'targets') or {}
        return _num((t.get(c) or {}).get(key), None)

    # ------------------------------------------------------------------ rows
    def row(self, rid, measured, ok, units, note='', data=None, status=None):
        grp, name, target, ev, _ = ROWS[rid]
        ok = None if ok is None else bool(ok)
        if status is None:
            status = 'PASS' if ok is True else 'FAIL' if ok is False else \
                ('RPT' if (rid in REPORT_ROWS and data is not None) else 'N/E')
        kl = rid in KNOWN_LIMITS
        self.rows.append(dict(id=rid, group=grp, name=name, target=target, eval=ev, measured=measured, ok=ok,
                              status=status, units=units, note=note, data=clean(data) if data is not None else None,
                              known_limitation=kl, confirmed_v06=rid in CONFIRMED_V06))
        tag = {'PASS': 'PASS', 'FAIL': 'FAIL', 'RPT': 'RPT ', 'N/E': 'N/E '}[status]
        if kl and status in ('PASS', 'FAIL'):
            tag = 'KL-' + status
        self.lines.append('[%s] %s %s' % (tag, rid, name))
        self.lines.append('       target: %s' % target)
        self.lines.append('       measured: %s' % measured)
        self.lines.append('       units: %s%s' % (units, ('; ' + note) if note else ''))
        if kl:
            self.lines.append('       known limitation (已知局限): evaluated and printed, not counted in the headline FAIL '
                              'count')

    def none(self, rid, why='not run', units='0 worlds'):
        return self.row(rid, why, None, units)

    def write(self, path_txt=None, path_json=None, quiet=False):
        """accept_v05_output.txt (v0.4 layout) and accept_v05_results.json; returns the SUMMARY line."""
        return _report_write(self, path_txt, path_json, quiet)

    # ------------------------------------------------------------------ twin helpers
    def lever(self, v, base='baseline', seeds=(0,)):
        """per world: mean over seeds of score(v) - score(base); noise threshold = noise(mean base score)."""
        d, thr = [], []
        for w in self.worlds:
            a = [self.run(w, s, v) for s in seeds]
            b = [self.run(w, s, base) for s in seeds]
            if all(a) and all(b):
                d.append(float(np.mean([x['score'] for x in a]) - np.mean([y['score'] for y in b])))
                thr.append(noise(float(np.mean([y['score'] for y in b]))))
        if not d:
            return None
        d = np.array(d)
        n = len(d)
        eps = MODULE_INVENTED['gain_eps'][0]
        up = int((d > eps).sum())
        beyond = int(sum(x > t for x, t in zip(d, thr)))
        mean = float(d.mean())
        se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
        txt = 'mean %+.0f (s.e. %.0f), median %+.0f, range %+.0f to %+.0f; gains in %d/%d worlds, beyond noise in %d/%d' % (
            mean, se, float(np.median(d)), d.min(), d.max(), up, n, beyond, n)
        return dict(d=d.tolist(), n=n, up=up, beyond=beyond, mean=mean, se=se, txt=txt, mean_thr=float(np.mean(thr)))

    def nogain(self, rid, vs, base='baseline'):
        """'does not pay' rows: no world beyond noise (every variant in vs)."""
        Ls = [(v, self.lever(v, base)) for v in vs]
        if any(L is None for _, L in Ls):
            return self.none(rid, 'not run (%s)' % ', '.join(v for v, L in Ls if L is None))
        ok = all(L['beyond'] == 0 for _, L in Ls)
        txt = '; '.join('%s: %s' % (v, L['txt']) for v, L in Ls) if len(Ls) > 1 else Ls[0][1]['txt']
        strict = ', '.join('%s %d/%d' % (v, L['up'], L['n']) for v, L in Ls)
        self.row(rid, txt, ok, '%d worlds, run seed 0, scored' % Ls[0][1]['n'],
                 'worlds with any gain (> $%.3f): %s' % (MODULE_INVENTED['gain_eps'][0], strict),
                 {v: L for v, L in Ls})

    def third(self, rid, vs, mean_noise=False, extra=''):
        """'<= 1/3 of worlds gain' rows (strict > 0); optional mean gain within noise."""
        Ls = [(v, self.lever(v)) for v in vs]
        if any(L is None for _, L in Ls):
            return self.none(rid, 'not run (%s)' % ', '.join(v for v, L in Ls if L is None))
        share = self.spec('simple_share_max', 1.0 / 3.0)
        ok = all(L['up'] <= L['n'] * share + 1e-9 and (not mean_noise or L['mean'] <= L['mean_thr']) for _, L in Ls)
        txt = '; '.join('%s: %s' % (v, L['txt']) for v, L in Ls)
        self.row(rid, txt, ok, '%d worlds, run seed 0, scored' % Ls[0][1]['n'], extra, {v: L for v, L in Ls})

    def share_rule(self, rid, vals, lo, hi, share=None, units='', note='', fmt='%.3f'):
        """band row: >= `share` (default 90 %) of the finite values in [lo, hi]."""
        share = SPEC14['share'] if share is None else share
        xs = _fin(vals)
        if not xs:
            return self.none(rid, 'no data', units or '0')
        inb = sum(lo <= x <= hi for x in xs)
        self.row(rid, 'min/med/max %s; %d/%d inside [%s, %s]' % (q3(xs), inb, len(xs), fmt % lo, fmt % hi),
                 inb >= share * len(xs) - 1e-9, units or '%d units' % len(xs), note, dict(values=xs))
        return inb, len(xs)


# ------------------------------------------------------------------------------------------------ row functions
def _ratio(d, key, tkey):
    if not isinstance(d, dict):
        return None
    if d.get('ratio') is not None and key is None:
        return _num(d['ratio'], None)
    a, b = _num(d.get(key), None), _num(d.get(tkey), None)
    return a / b if (a is not None and b) else _num(d.get('ratio'), None)


def r01(R):
    gaps = []
    for k, v in R.D.items():
        if not isinstance(v, dict) or k.startswith(('meta|', 'bank|')):
            continue
        if v.get('gap') is not None:
            gaps.append(float(v['gap']))
        for a in (v.get('arms') or {}).values():
            if isinstance(a, dict) and a.get('gap') is not None:
                gaps.append(float(a['gap']))
    if not gaps:
        return R.none('R01', 'no run cached', '0 runs')
    mg = max(gaps)
    R.row('R01', 'max daily gap $%.2e over %d runs and branch arms' % (mg, len(gaps)), mg < SPEC14['gap'],
          'every run of the round')


def r02(R):
    h, d, wp7 = [], [], []
    for w in R.worlds:
        b, x, y = R.run(w, 0, 'baseline'), R.run(w, 0, 'baseline+h600'), R.run(w, 0, 'baseline+dup')
        if b and x:
            h.append(b.get('hash600') is not None and b.get('hash600') == x.get('hash600'))
            ha = (b.get('hash_at') or {}).get('600')
            if ha is not None and x.get('hash') is not None:
                wp7.append(ha == x['hash'])                             # WP7 state hash after 600 days
        if b and y:
            d.append(b.get('own_hash') is not None and b.get('own_hash') == y.get('own_hash')
                     and b.get('hash') == y.get('hash') and b['score'] == y['score'])
    if not h and not d:
        return R.none('R02')
    # checker rev 3: a failed comparison fails the row; a missing leg (smoke subset without B0-h600 or B0-dup) with
    # every present comparison identical is not evaluable, not a failure
    ok = False if not (all(h) and all(d) and all(wp7)) else (True if (h and d) else None)
    R.row('R02', 'first 600 days identical (B0 vs B0-h600, daily series) in %d/%d worlds (WP7 state hash at day 600: %d/%d); '
          'full rerun identical (B0 vs B0-dup, fresh process: score, WP7 series hash, own hash) in %d/%d' % (
              sum(h), len(h), sum(wp7), len(wp7), sum(d), len(d)),
          ok, '%d worlds, run seed 0' % max(len(h), len(d)),
          '' if (h and d) else 'one leg not run (needs both B0-h600 and B0-dup)')


def r03(R):
    vals = []
    for _, _, d in R.nf_cat('R03'):
        v = _num(_pick(d, 'ratio_sales_weighted', 'ratio'), None)
        vals.append(v if v is not None else _wratio(d))
    R.share_rule('R03', vals, 1 - SPEC14['el_tol'], 1 + SPEC14['el_tol'], units='%d categories (NF)' % len(_fin(vals)),
                 note='sales-weighted over the category\'s rivals')


def _wratio(d):
    try:
        a, b, w = (np.asarray(d[k], float) for k in ('E_shop', 'E_target', 'w'))
        ok = np.isfinite(a) & np.isfinite(b) & (b != 0) & (w > 0)
        return float(np.sum(w[ok] * a[ok] / b[ok]) / np.sum(w[ok]))
    except Exception:
        return None


def r04(R):
    vals = []
    for w in R.worlds:
        ro = R.ro(w, 'RO-el') or {}
        vals += [_num((ro.get(c) or {}).get('ratio'), None) for c in CATS if ro.get(c)]
    R.share_rule('R04', vals, 1 - SPEC14['el_tol'], 1 + SPEC14['el_tol'], units='%d categories (RO-el)' % len(_fin(vals)),
                 note='rival twins +-5 % from day 0, measured days 28-59 (round 2, M1: v0.4 j_el definition; caches '
                      'from round 1 applied the multiplier on days 28-59 only), other rivals frozen, sales-weighted '
                      '(D27); our B0 shop on days 540-571: not run (no own-price twin pair in the job list, '
                      'MODULE_NOT_IMPLEMENTED)')


def r05(R):
    vals = []
    for _, _, d in R.nf_cat('R05'):
        r = _num(_pick(d, 'up_over_down', 'ratio'), None)
        if r is None and d.get('up') is not None and d.get('down'):
            r = _num(d['up']) / _num(d['down'])
        vals.append(r)
    lo, hi = SPEC14['updown']
    R.share_rule('R05', vals, lo, hi, units='%d categories (NF, +-5 %%)' % len(_fin(vals)))


def r06(R):
    vals = [_ratio(d, 'conv', 'target') for _, _, d in R.nf_cat('R06')]
    if not _fin(vals):                                                  # WP5: category conv is in R60, target in targets
        vals = [(_num(d.get('conv')) / R.target(w, c, 'conv')) if (d.get('conv') is not None and R.target(w, c, 'conv'))
                else None for w, c, d in R.nf_cat('R60')]
    dn, b0 = [], []
    for w in R.worlds:
        for v, lst in (('do_nothing', dn), ('baseline', b0)):
            r = R.run(w, 0, v)
            for c in CATS:
                cv = _num(((r or {}).get('conv') or {}).get(c), None)
                tg = R.target(w, c, 'conv')
                if cv is not None and tg:
                    lst.append(cv / tg)
    t = SPEC14['conv_tol']
    xs = _fin(vals)
    if not xs:
        return R.none('R06', 'no NF data')
    inb = sum(abs(x - 1) <= t for x in xs)
    dn_in = sum(abs(x - 1) <= t for x in _fin(dn))
    ok = inb >= SPEC14['share'] * len(xs) and (not dn or dn_in >= SPEC14['share'] * len(_fin(dn)))
    R.row('R06', 'NF ratio %s, %d/%d within +-10%%; DN year 1 %s, %d/%d within; B0 year 1 (reported) %s' % (
        q3(xs), inb, len(xs), q3(dn), dn_in, len(_fin(dn)), q3(b0)), ok, '%d categories' % len(xs),
        'DN = rivals only, days 0-364 (D101)', dict(nf=xs, dn=dn, b0=b0))


def r07(R):
    man = R.D.get(MANIFEST_KEY)
    if isinstance(man, dict) and (man.get('accepted') is not None or man.get('discarded') is not None):
        acc = man.get('accepted') or []
        dis = man.get('discarded') or {}
        nd = len(dis)
        causes = {}
        for v in (dis.values() if isinstance(dis, dict) else []):
            for cz in (v if isinstance(v, list) else [v]):
                key = str(cz).split(':')[0]
                causes[key] = causes.get(key, 0) + 1
        rate = nd / float(len(acc) + nd) if (len(acc) + nd) else float('nan')
        mx = R.inv('discard_rate_max', 0.25)
        return R.row('R07', 'discarded %d of %d attempted worlds (rate %.3f); causes %s' % (nd, len(acc) + nd, rate,
                     causes or 'none'), rate <= mx, 'bank manifest', 'threshold %.2f (D53)' % mx, man)
    dis = [w for w in R.worlds if ((R.nf(w, 'diag') or {}).get('world') or {}).get('discarded')]
    seen = [w for w in R.worlds if R.nf(w, 'diag')]
    if not seen:
        return R.none('R07', 'no bank manifest and no nf diag')
    R.row('R07', 'no manifest: %d/%d bank worlds flagged discarded' % (len(dis), len(seen)), None, '%d worlds' % len(seen),
          'manifest missing: the discard rate needs the build log of all attempted seeds')


def r08(R):
    n = nf_ = 0
    bad_cat, first, swaps = [], [], []
    for w in R.worlds:
        dg = R.nf(w, 'diag')
        if not dg:
            continue
        for c in CATS:
            x = ((dg.get('cats') or {}).get(c) or {})
            sw = _num((x.get('calib') or {}).get('n_swaps'), None)
            if sw is not None:
                swaps.append(sw)
            r8 = x.get('r08') or {}
            n += int(r8.get('n') or 0)
            nf_ += int(r8.get('n_fail') or 0)
            if r8.get('cat_gm_ok') is False:
                bad_cat.append('w%d %s %.3f' % (w, c, _num(r8.get('cat_gm'))))
            fd = (x.get('A') or {}).get('first_draw_passed')
            if fd is not None:
                first.append(bool(fd))
    if not n:
        return R.none('R08', 'no nf diag')
    R.row('R08', '%d/%d templates fail (m > 0, c0 > 0 or not offered, gross margin in [0.20, 0.90]); categories outside '
          'their margin band: %s; first-draw category screen passed %d/%d; c0 <= 0 template swaps (D114) %s over %d '
          'categories' % (nf_, n, bad_cat or 'none', sum(first), len(first),
                          ('%d' % sum(swaps)) if swaps else 'n/a', len(swaps)),
          nf_ == 0, '%d templates (rival + offered reserve)' % n, 'rejection rates: diag A of each world')


def _calib(R, w, c):
    """calibrate diag of category c of world w as cached by the nf job (world_diag 'calib'; {} when missing)."""
    dg = R.nf(w, 'diag') or {}
    return (((dg.get('cats') or {}).get(c) or {}).get('calib') or {})


def _first_num(*xs):
    for x in xs:
        v = _num(x, None)
        if v is not None and math.isfinite(v):
            return v
    return None


def r09(R):
    """s4 Gruen 45 / 31 / 24 +-5 points in 90 % of categories, with the s4 fallback ("如果某个世界两个数也不能同时满足，
    先保证本店 45%，别家取最接近的值，并记录差距"): a category whose rival target is not reachable -- rival bound
    Pr(another rival considered | would-be buyer) < 31 % - tol (D112), or the calibration's sigma = sigma_b boundary
    fallback (calib.gruen_fallback) -- counts when own is within +-5; its rival gap is recorded.  The strict count
    (all three shares) is printed as well."""
    own, riv, non = SPEC14['gruen']
    tol = R.spec('gruen_tol', 0.05)
    per = []
    for w, c, d in R.nf_cat('R09'):
        a, b, cc = (_num(d.get(k), None) for k in ('own', 'rival', 'none'))
        if None in (a, b, cc):
            continue
        sc = 100.0 if max(a, b, cc) > 1.5 else 1.0
        a, b, cc = a / sc, b / sc, cc / sc
        cal = _calib(R, w, c)
        bound = _first_num(d.get('rival_bound'), cal.get('gruen_rival_bound'), (cal.get('sigmas') or {}).get('rival_bound'))
        if bound is not None and bound > 1.5:
            bound /= 100.0
        fb = cal.get('gruen_fallback')
        own_unr = fb == 'own_unreachable' or bool(d.get('own_unreachable'))      # D128 (calibration kept the world)
        strict = abs(a - own) <= tol and abs(b - riv) <= tol and abs(cc - non) <= tol
        unreachable = (bound is not None and bound < riv - tol) or fb is True
        st = 'pass' if strict else ('fallback' if (unreachable and abs(a - own) <= tol) else 'fail')
        per.append(dict(w=w, c=c, own=a, rival=b, none=cc, rival_bound=bound, calib_fallback=fb,
                        unreachable=bool(unreachable), status=st, rival_gap=riv - b,
                        calib_gap=_num(cal.get('gruen_fallback_gap'), None), own_unreachable=own_unr,
                        own_gap=own - a))
    sim = []
    for w in R.worlds:
        bb = R.run(w, 0, 'baseline')
        for c in CATS:
            e = ((bb or {}).get('stockout') or {}).get(c)
            if isinstance(e, dict):
                tot = sum(_num(e.get(k), 0.0) for k in ('own', 'rival', 'none', 'wait'))
                if tot > 0:
                    sim.append('%.2f/%.2f/%.2f' % (_num(e.get('own'), 0) / tot, _num(e.get('rival'), 0) / tot,
                                                   (_num(e.get('none'), 0) + _num(e.get('wait'), 0)) / tot))
    if not per:
        return R.none('R09', 'no NF data')
    n = len(per)
    k_s = sum(x['status'] == 'pass' for x in per)
    k_f = sum(x['status'] == 'fallback' for x in per)
    n_unr = sum(x['unreachable'] for x in per)
    fbs = [x for x in per if x['status'] == 'fallback']
    lst = ', '.join('w%d %s %.2f/%.2f (bound %s)' % (x['w'], x['c'][:3], x['own'], x['rival'],
                                                     'n/a' if x['rival_bound'] is None else '%.2f' % x['rival_bound'])
                    for x in per[:9]) + (' ...' if n > 9 else '')
    R.row('R09', 'NF: %d/%d categories with all three shares within +-%.0f points, %d more under the s4 fallback (rival '
          'target not reachable in %d categories: bound < %.2f or calibration boundary fallback; own within +-%.0f, '
          'rival gap %s); own %s, rival %s, rival bound %s; per category own/rival (bound): %s; B0 simulated '
          '(own/rival/none+wait): %s' % (
              k_s, n, 100 * tol, k_f, n_unr, riv - tol, 100 * tol, q3([x['rival_gap'] for x in fbs]),
              q3([x['own'] for x in per]), q3([x['rival'] for x in per]),
              q3([x['rival_bound'] for x in per if x['rival_bound'] is not None]), lst,
              ', '.join(sim[:6]) + (' ...' if len(sim) > 6 else '') if sim else 'n/a'),
          k_s + k_f >= SPEC14['share'] * n, '%d categories' % n,
          's4 fallback applied as the spec states (own 45 %% first, rival closest, gap recorded; D112 rival bound); '
          'strict 45/31/24 pass in %d/%d; D128 own 45 %% not reachable in the stable region (calibration closest '
          'point, world kept; counted here only when own is within the band): %d categories, own gap %s' % (
              k_s, n, sum(x['own_unreachable'] for x in per),
              q3([x['own_gap'] for x in per if x['own_unreachable']])), dict(per=per))


def _promo_items(R, w, c):
    """[(j, base [week, dip], promo [week, dip], depth or None)], dip target, format of RO-promo category c of world w.
    Round-2 format (_ro_promo_cat: 'items', own base twin, realised depth, skipped items already dropped) or the
    round-1 format ('win' of RO-promo against the 'win' of RO-base730, depth None = the nominal 19.5 %)."""
    base = (R.ro(w, 'RO-base730') or {}).get(c) or {}
    prm = (R.ro(w, 'RO-promo') or {}).get(c) or {}
    key = lambda x: int(x) if str(x).isdigit() else x                       # noqa: E731
    if isinstance(prm.get('items'), dict):
        its = prm['items']
        out = [(j, its[j].get('base'), its[j].get('promo'), _num(its[j].get('depth'), None)) for j in sorted(its, key=key)
               if isinstance(its[j], dict) and its[j].get('base') and its[j].get('promo')]
        return out, _num(prm.get('dip_target'), None), 'v2'
    bw, pw = base.get('win') or {}, prm.get('win') or {}
    out = [(j, bw[j], pw[j], None) for j in sorted(bw, key=key) if j in pw]
    return out, _num(base.get('dip_target'), None), ('v1' if out else None)


def _promo_fmt_note(fmts):
    f = sorted(x for x in set(fmts) if x)
    if f == ['v2']:
        return ('RO-promo round 2: calibration population (in-window rival items) in rounds, 70-day twins from the D6 '
                'clean state, natural promotions off, own base twin, skipped items dropped')
    if 'v1' in f:
        return ('ROUND-1 RO-promo format in %s of the categories (top-5 schedule against RO-base730 with natural '
                'promotions; the round-2 twin design needs the RO-promo jobs rerun)' % ('all' if f == ['v1'] else 'some'))
    return 'no RO-promo data'


def r10(R):
    nfv = []
    for w, c, d in R.nf_cat('R10'):
        v, tg = _num(_pick(d, 'dip_over_gain', 'dip_ratio'), None), _num(d.get('target'), None)
        nfv.append(v / tg if (v is not None and tg) else None)
    rov, fmts, per = [], [], []
    for w in R.worlds:
        for c in CATS:
            items, tg, fmt = _promo_items(R, w, c)
            fmts.append(fmt)
            gain = sum(p[0] - b[0] for _, b, p, _ in items)
            dip = sum(b[1] - p[1] for _, b, p, _ in items)
            tg = tg or R.target(w, c, 'dip')
            if items and gain > 0 and tg:
                rov.append((dip / gain) / tg)
                per.append(dict(w=w, c=c, ratio=(dip / gain) / tg, n_items=len(items)))
    rel = SPEC14['dip_rel']
    a = _fin(nfv)
    b = _fin(rov)
    if not a and not b:
        return R.none('R10', 'no NF / RO data')
    ia = sum(abs(x - 1) <= rel for x in a)
    ib = sum(abs(x - 1) <= rel for x in b)
    ok = (not a or ia >= SPEC14['share'] * len(a)) and (not b or ib >= SPEC14['share'] * len(b))
    R.row('R10', 'dip/gain / target: NF %s (%d/%d within +-30%%); RO-promo round twins vs base twin %s (%d/%d)' % (
        q3(a), ia, len(a), q3(b), ib, len(b)), ok, '%d / %d categories' % (len(a), len(b)),
        'single-item 19.5 %% weeks, 56-day dip (D55); dip target accept range %s; %s; the calibration part (no '
        'post-promotion carry-over in calibrate._Promo.dip) is a deferred world-building defect' % (
            R.spec('dip_accept', (0.04, 0.25)), _promo_fmt_note(fmts)), dict(nf=a, ro=b, per=per))


def r11(R):
    """promotion dummy per category: base-week-unit weighted mean of dummy_j = ln(Up_week / Ub_week) - E_own,j
    ln(1 / (1 - depth_j)); round 2 uses the realised depth of the injected week (the s8 floor can bind), round-1 caches
    the nominal 19.5 %."""
    vals, fmts, depths = [], [], []
    for w in R.worlds:
        nf = R.nf(w) or {}
        for c in CATS:
            items, _, fmt = _promo_items(R, w, c)
            fmts.append(fmt)
            Eo = _e_own_map(((nf.get('R11') or {}).get(c) or {}))
            num = den = 0.0
            for j, b, p, dep in items:
                E = _num(Eo.get(str(j)), None)
                if dep is None:
                    dep = 1.0 - 0.805 if fmt == 'v1' else None
                if E is None or dep is None or not (0.0 < dep < 1.0) or not (b[0] > 0 and p[0] > 0):
                    continue
                depths.append(dep)
                num += b[0] * (math.log(p[0] / b[0]) - E * math.log(1.0 / (1.0 - dep)))
                den += b[0]
            if den > 0:
                vals.append(num / den)
    c0, t = SPEC14['dummy']
    R.share_rule('R11', vals, c0 - t, c0 + t, units='%d categories' % len(_fin(vals)),
                 note='dummy_j = ln(U_promo / U_base) - E_own,j ln(1 / (1 - depth_j)), E_own from NF, weights = base '
                      'week units; depth realised (round 2; min/med/max %s); %s' % (q3(depths), _promo_fmt_note(fmts)))


def _e_own_map(d):
    """{str(j): E_own,j} from WP5's parallel lists (items, E_own) or a dict."""
    e = d.get('E_own') if isinstance(d, dict) else None
    if isinstance(e, dict):
        return {str(k): v for k, v in e.items()}
    if isinstance(e, list) and isinstance(d.get('items'), list) and len(d['items']) == len(e):
        return {str(int(j)): x for j, x in zip(d['items'], e)}
    return {}


def r12(R):
    g = []
    for w in R.worlds:
        a, b = R.run(w, 0, 'hilo'), R.run(w, 0, 'baseline')
        if a and b:
            ca, cb = _num(a.get('contrib'), None), _num(b.get('contrib'), None)
            if ca is not None and cb:
                g.append((ca - cb) / abs(cb))
            else:
                g.append((a['score'] - b['score']) / max(abs(b['score']), 1.0))
    if not g:
        return R.none('R12')
    R.row('R12', 'relative contribution gain of hilo over B0: %s; %d/%d worlds <= 1%%' % (
        q3(g), sum(x <= SPEC14['hilo'] for x in g), len(g)), all(x <= SPEC14['hilo'] for x in g),
        '%d worlds, run seed 0' % len(g), '', dict(gain=g))


def r13(R):
    ok, xs = [], []
    for _, _, d in R.nf_cat('R13'):
        if 'target_rating' in d or 'target_nrev' in d:
            a, b = _ratio(d, 'e_rating', 'target_rating'), _ratio(d, 'e_nrev', 'target_nrev')
        else:                                                           # WP5: already divided by the world targets
            a, b = _num(d.get('e_rating'), None), _num(d.get('e_nrev'), None)
        if a is None or b is None:
            continue
        xs += [a, b]
        ok.append(abs(a - 1) <= SPEC14['el_tol'] and abs(b - 1) <= SPEC14['el_tol'])
    if not ok:
        return R.none('R13', 'no NF data')
    R.row('R13', 'ratios (rating, review count) %s; %d/%d categories with both within +-10%%' % (q3(xs), sum(ok), len(ok)),
          sum(ok) >= SPEC14['share'] * len(ok), '%d categories (NF, item level, sales-weighted)' % len(ok))


def r14(R):
    vals = [_num(_pick(d, 'median_ratio', 'ratio', 'median'), None) for _, _, d in R.nf_cat('R14')]
    lo, hi = R.spec('beta0_range', (1.5, 3.7))
    R.share_rule('R14', vals, lo, hi, units='%d categories (NF, template ensemble median)' % len(_fin(vals)),
                 note='target ~%.1f' % R.spec('beta0_ratio', 2.0))


def r15(R):
    """reported / true increment >= 1 in every world.  Round 2 (M3): both counts over days < T (orders_preT,
    reported_preT): the adsoff twin's frozen tail is the baseline, which advertises; caches without them use the whole
    run and say so."""
    rs, whole = [], 0
    for w in R.worlds:
        a, b = R.run(w, 0, 'baseline'), R.run(w, 0, 'adsoff')
        if not (a and b):
            continue
        if a.get('reported_preT') is not None and a.get('orders_preT') is not None and b.get('orders_preT') is not None:
            rep, inc = a['reported_preT'], a['orders_preT'] - b['orders_preT']
        elif a.get('reported_orders') is not None and a.get('orders') is not None and b.get('orders') is not None:
            rep, inc = a['reported_orders'], a['orders'] - b['orders']
            whole += 1
        else:
            continue
        rs.append(rep / inc if inc > 0 else float('inf'))
    if not rs:
        return R.none('R15')
    fin = [x for x in rs if math.isfinite(x)]
    R.row('R15', 'reported / true increment %s; %d/%d worlds >= 1 (%d with no positive increment)' % (
        q3(fin), sum(x >= 1 for x in rs), len(rs), len(rs) - len(fin)), all(x >= 1 for x in rs),
        '%d worlds, run seed 0' % len(rs), 'reported = 7-day view-through orders as the console reports them (the '
        'F5 awareness-route credit econ vt_credit is off by default, D154 (c)); increment = orders(B0) - orders(adsoff); days < T only (round 2)%s' % (
            '; %d world(s) from caches without pre-T counts: whole run (the adsoff tail advertises)' % whole
            if whole else ''))


def _amax_flags(R):
    """({(w, c): a_max_feasible flag or None} of the cached nf jobs (nf R16 field first, then calibrate diag),
    (k feasible, n attempted, source)): the feasibility rate from the bank manifest when it lists the attempted
    categories, else from the accepted worlds' flags (biased upward: discarded worlds are missing)."""
    flags = {}
    for w in R.worlds:
        nf = (R.nf(w) or {}).get('R16') or {}
        for c in CATS:
            f = (nf.get(c) or {}).get('a_max_feasible') if isinstance(nf.get(c), dict) else None
            if f is None:
                f = _calib(R, w, c).get('a_max_feasible')
            if f is not None or R.nf(w) is not None:
                flags[(w, c)] = None if f is None else bool(f)
    man = R.D.get(MANIFEST_KEY) or {}
    cat = man.get('categories') if isinstance(man, dict) else None
    if isinstance(cat, dict) and cat.get('attempted'):
        rate = (int(cat.get('a_max_feasible') or 0), int(cat['attempted']), 'bank manifest, all attempted categories')
    else:
        known = [f for f in flags.values() if f is not None]
        rate = (sum(known), len(known), 'accepted worlds only (biased upward; manifest has no category list)')
    return flags, rate


def _rate_txt(rate):
    k, n, src = rate
    return '%d/%d (%.0f%%, %s)' % (k, n, 100.0 * k / n, src) if n else 'n/a (%s)' % src


def r16(R):
    """own long-run ad elasticity / target (D57) +-25 % in 90 % of categories.  e_LR ~ LogU(0.014, 0.24) solved via
    a_max is infeasible by construction (MODULE_SPEC_NOTES): the row stays pass / fail on the spec target and reports
    the measured own e_LR, each category's a_max_feasible flag and the feasibility rate."""
    vals, tg, per = [], {}, []
    flags, rate = _amax_flags(R)
    for w, c, d in R.nf_cat('R16'):
        v, t_ = _num(_pick(d, 'mean', 'e_LR'), None), _num(d.get('target'), None)
        vals.append(v / t_ if (v is not None and t_) else None)
        tg[(w, c)] = t_
        per.append(dict(w=w, c=c, e_LR=v, target=t_, ratio=(v / t_) if (v is not None and t_) else None,
                        a_max_feasible=flags.get((w, c))))
    ro = []
    for w in R.worlds:
        base, tw = R.ro(w, 'RO-base730') or {}, R.ro(w, 'RO-ad') or {}
        for c in CATS:
            bs, ts = ((base.get(c) or {}).get('shops') or {}), ((tw.get(c) or {}).get('shops') or {})
            m = _num((tw.get(c) or {}).get('mult'), RO_AD_MULT)
            for s in sorted(set(bs) & set(ts)):
                if bs[s].get('rev2') and ts[s].get('rev2'):
                    e = math.log(ts[s]['rev2'] / bs[s]['rev2']) / math.log(m)
                    ro.append(e / tg[(w, c)] if tg.get((w, c)) else e)
    t = SPEC14['e_lr_tol']
    xs = _fin(vals)
    if not xs:
        return R.none('R16', 'no NF data')
    inb = sum(abs(x - 1) <= t for x in xs)
    fe = [x['ratio'] for x in per if x['a_max_feasible'] is True]
    ie = [x['ratio'] for x in per if x['a_max_feasible'] is False]
    R.row('R16', 'NF steady-state own e_LR / target %s, %d/%d within +-25%%; measured own e_LR %s against targets %s; '
          'a_max root found in %d/%d of these categories (ratio feasible %s, infeasible %s); feasibility rate %s; '
          'RO-ad 730-day own e_LR / target (reported) %s' % (
              q3(xs), inb, len(xs), q3([x['e_LR'] for x in per]), q3([x['target'] for x in per]),
              sum(1 for x in per if x['a_max_feasible'] is True), len(per), q3(fe), q3(ie), _rate_txt(rate), q3(ro)),
          inb >= SPEC14['share'] * len(xs), '%d categories' % len(xs),
          'D57 own elasticity, D69 (730 days is short against Zd\'s ~3.3-year half-life); expected to fail: e_LR via '
          'a_max is infeasible by construction (D106, MODULE_SPEC_NOTES)', dict(nf=xs, ro=ro, per=per,
                                                                               feasibility=list(rate)))


def r17(R):
    """awareness block feasibility (report; hope >= 40 %): share of attempted categories with a root of the a_max
    block (D106 a_max_feasible), plus the measured own e_LR closest to the target on the a_max scan (e_LR_scan)."""
    flags, rate = _amax_flags(R)
    k, n, src = rate
    if not n:
        return R.none('R17', 'no data')
    best, rounds = [], []
    for (w, c), f in sorted(flags.items()):
        cal = _calib(R, w, c)
        r16c = ((R.nf(w) or {}).get('R16') or {}).get(c)
        tgt = _num(r16c.get('target'), None) if isinstance(r16c, dict) else None
        scan = cal.get('e_LR_scan') or []
        es = [_num(x[1], None) for x in scan if isinstance(x, (list, tuple)) and len(x) == 2]
        es = [e for e in es if e is not None and math.isfinite(e) and e > 0]
        if es and tgt:
            best.append(min(es, key=lambda e: abs(math.log(e / tgt))) / tgt)
        r_ = _num(cal.get('a_max_infeasible_rounds'), None)
        if r_ is not None:
            rounds.append(r_)
    R.row('R17', '%d/%d categories with a root of the a_max block (%.0f%%); closest scanned own e_LR / target %s '
          '(%d categories with a scan); infeasible rounds per category %s' % (
              k, n, 100.0 * k / n, q3(best), len(best), q3(rounds)),
          k / float(n) >= SPEC14['aw_feasible'], src,
          'e_LR target LogU(0.014, 0.24) is below the structural floor (1 - share_org) g(s_aw) eps_imp ~ 0.16 '
          '(MODULE_SPEC_NOTES); infeasible categories keep the closest a_max (D106)',
          dict(rate=list(rate), closest_ratio=best))


def r18_world(recs, tol=None, k=None):
    """R18 round 2 (M4, MODULE_INVENTED r18_se_rule) for one world: pool the binding term-days of the seeds' r18 records
    (n, sum_r, sum_r2 of spend / budget) -> dict(n, m, se, ok, legacy).  ok: |m - 1| <= max(tol, k se); n = 0 -> ok
    None.  Records without sum_r2 (round-1 caches) pool ratio x days and get se None (judged on tol alone, legacy)."""
    tol = (SPEC14['budget'][1] - 1.0) if tol is None else tol
    k = MODULE_INVENTED['r18_se_rule'][0] if k is None else k
    n = sr = sr2 = 0.0
    legacy = False
    for x in recs:
        if not isinstance(x, dict):
            continue
        ni = _num(_pick(x, 'n', 'days'), 0.0)
        if ni <= 0:
            continue
        if x.get('sum_r') is not None and x.get('sum_r2') is not None:
            sr += _num(x['sum_r'], 0.0)
            sr2 += _num(x['sum_r2'], 0.0)
        elif x.get('ratio') is not None:
            sr += _num(x['ratio'], 0.0) * ni
            sr2 = float('nan')
            legacy = True
        else:
            continue
        n += ni
    if n <= 0:
        return dict(n=0, m=None, se=None, ok=None, legacy=legacy)
    m = sr / n
    se = math.sqrt(max(sr2 / n - m * m, 0.0) / n) if math.isfinite(sr2) else None
    band = max(tol, k * se) if se is not None else tol
    return dict(n=int(round(n)), m=m, se=se, ok=bool(abs(m - 1.0) <= band + 1e-12), legacy=legacy, band=band)


def r18(R):
    """share of the ad budget spent, 1 +- 0.02: per world the binding term-days of seeds 0-4 pooled, SE-aware band
    max(0.02, 2 s.e.); row: >= 90 % of the worlds with n >= 1 binding term-day."""
    per, txt = [], []
    for w in R.worlds:
        recs = [(R.run(w, s, 'baseline') or {}).get('r18') for s in range(5)]
        d = r18_world(recs)
        if d['n']:
            per.append(dict(w=w, **d))
            txt.append('w%d n %d m %.3f%s' % (w, d['n'], d['m'], (' se %.3f' % d['se']) if d['se'] is not None else ''))
    rs = _fin([((R.run(w, s, 'baseline') or {}).get('r18') or {}).get('ratio_sum') for w in R.worlds for s in range(5)])
    if not per:
        return R.none('R18', 'no binding term-days', '0 worlds')
    k = sum(1 for x in per if x['ok'])
    legacy = sum(1 for x in per if x['legacy'])
    R.row('R18', 'pooled mean spend / budget per world %s; %d/%d worlds within max(0.02, 2 s.e.); %s' % (
        q3([x['m'] for x in per]), k, len(per), ', '.join(txt)), k >= SPEC14['share'] * len(per) - 1e-9,
        '%d worlds with >= 1 binding term-day (seeds 0-4 pooled)' % len(per),
        'mean spend / budget over binding (term, day) with throttle < 1 (D34, D76), seeds pooled per world, SE-aware '
        'band (round 2, M4); sum spend / sum budget per run (reported): %s%s' % (
            q3(rs), '; %d world(s) from caches without sum_r2: no s.e., judged on +-0.02' % legacy if legacy else ''),
        dict(per=per))


def r19_cell(seeds, tol=None, k=None):
    """R19 round 2 (M5, MODULE_INVENTED r19_se_rule) for one (world, category): seeds = [(n, realised mean repeats,
    expected mean repeats)] -> dict(ratio = sum n realised / sum n expected, se = 1 / sqrt(sum n expected), ok =
    |ratio - 1| <= max(tol, k se), n)."""
    tol = SPEC14['repeat_tol'] if tol is None else tol
    k = MODULE_INVENTED['r19_se_rule'][0] if k is None else k
    num = den = nn = 0.0
    for n, re_, ex in seeds:
        if n is None or re_ is None or ex is None or not (n > 0) or not (ex > 0):
            continue
        num += n * re_
        den += n * ex
        nn += n
    if den <= 0:
        return dict(ratio=None, se=None, ok=None, n=int(nn))
    ratio, se = num / den, 1.0 / math.sqrt(den)
    return dict(ratio=ratio, se=se, ok=bool(abs(ratio - 1.0) <= max(tol, k * se) + 1e-12), n=int(nn),
                expected_repeats=den)


def r19(R):
    """52-week repeats / BG-NBD +-10 %: per (world, category) seeds 0-4 pooled, expectation with the realised occasion
    rate and acceptance (hook exp_acc, A's r19_acc accumulators), cell passes within max(0.10, 2 s.e.); row: >= 90 % of
    cells.  The round-1 per-seed statistic (exp_model, acceptance 0.5) is printed as a report; caches without exp_acc
    fall back to exp_model in the pooled cells and say so."""
    old, shares, src = [], [], {'Result': 0, 'exp_acc': 0, 'exp_model': 0}
    cells = []
    for w in R.worlds:
        per_c = {c: [] for c in CATS}
        for s in range(5):
            r = R.run(w, s, 'baseline')
            if not r:
                continue
            hk = hook_out(r, 'r19_expectation', 730)
            for c in CATS:
                d = (r.get('cohort') or {}).get(c) or {}
                h = hk.get(c) or {}
                re_ = _num(d.get('realised'), None)
                n = _num(_pick(d, 'n'), None)
                if n is None:
                    n = _num(h.get('n'), None)
                ex_old = _num(d.get('expected'), None) or _num(h.get('exp_model'), None)
                if re_ is not None and ex_old:
                    old.append(re_ / ex_old)
                ex = _num(d.get('expected'), None)
                if ex:
                    src['Result'] += 1
                elif _num(h.get('exp_acc'), None):
                    ex = _num(h['exp_acc'])
                    src['exp_acc'] += 1
                elif _num(h.get('exp_model'), None):
                    ex = _num(h['exp_model'])
                    src['exp_model'] += 1
                per_c[c].append((n, re_, ex))
                es = _num(h.get('exp_share'), None)
                if es and d.get('share') is not None:
                    shares.append(_num(d['share']) / es)
        for c in CATS:
            x = r19_cell(per_c[c])
            if x['ratio'] is not None:
                cells.append(dict(w=w, c=c, **x))
    if not cells:
        return R.none('R19', 'no cohort / expectation data')
    k = sum(1 for x in cells if x['ok'])
    R.row('R19', 'pooled ratio per (world, category) %s; %d/%d cells within max(0.10, 2 s.e.) (s.e. %s); round-1 per-seed '
          'statistic (acceptance 0.5, reported) %s, %d/%d within +-10%%' % (
              q3([x['ratio'] for x in cells]), k, len(cells), q3([x['se'] for x in cells]), q3(old),
              sum(abs(x - 1) <= SPEC14['repeat_tol'] for x in _fin(old)), len(_fin(old))),
          k >= SPEC14['share'] * len(cells) - 1e-9, '%d (world, category) cells, seeds 0-4 pooled' % len(cells),
          'realised mean 52-week repeats of the day 0-365 cohort / BG-NBD + lapse expectation with each customer\'s '
          'realised occasion rate and acceptance (round 2, M5; expectation from Result %d, exp_acc %d, exp_model %d%s); '
          'share with >= 1 repeat / expectation (reported): %s' % (
              src['Result'], src['exp_acc'], src['exp_model'],
              ' -- exp_model = acceptance 0.5, a cache without the r19_acc accumulators' if src['exp_model'] else '',
              q3(shares)), dict(cells=cells, old=_fin(old)))


def r20(R):
    vals = []
    for w in R.worlds:
        b = R.ro(w, 'RO-base730') or {}
        for c in CATS:
            d = b.get(c) or {}
            ry, g = d.get('rev_y') or [], _num(d.get('g_c'), None)
            if len(ry) == 2 and ry[0] and g is not None:
                vals.append(ry[1] / ry[0] / (1 + g) - 1)
    t = SPEC14['drift']
    R.share_rule('R20', vals, -t, t, units='%d categories (RO-base730, Z off, expected arrivals)' % len(_fin(vals)),
                 note='(rev_y2 / rev_y1) / (1 + g_c) - 1 (D70)')


def r21(R):
    vals, cen = [], []
    for w in R.worlds:
        a = (R.get('arr', w, 0, 'dec_index') or {}).get('cats') or {}
        for c in CATS:
            d = a.get(c) or {}
            vals.append(_num(d.get('ratio'), None))
            if d.get('real_index') and d.get('census_index'):
                cen.append(d['real_index'] / d['census_index'])
    t = SPEC14['dec_tol']
    R.share_rule('R21', vals, 1 - t, 1 + t, units='%d (world, category), seeds 0-4 pooled' % len(_fin(vals)),
                 note='input = mean_N (Z off); realised / Census month index (reported): %s' % q3(cen))


def r22(R):
    ours, riv = [], []
    for w in R.worlds:
        b = R.run(w, 0, 'baseline')
        for c in CATS:
            d = ((b or {}).get('returns') or {}).get(c) or {}
            tg = R.target(w, c, 'ret')
            if d.get('rate') is not None and tg is not None:
                ours.append(_num(d['rate']) - tg)
    for _, _, d in R.nf_cat('R22'):
        rr = _pick(d, 'rival_rate', 'rate')
        if rr is not None and d.get('target') is not None:
            riv.append(_num(rr) - _num(d['target']))
    t = SPEC14['ret_pts']
    if not ours and not riv:
        return R.none('R22')
    io, ir = sum(abs(x) <= t for x in ours), sum(abs(x) <= t for x in riv)
    ok = (bool(ours) and io >= SPEC14['share'] * len(ours)) and (bool(riv) and ir >= SPEC14['share'] * len(riv))
    R.row('R22', 'ours (B0) rate - target %s, %d/%d within +-1.5 pts; rivals (NF) %s, %d/%d' % (
        q3(ours), io, len(ours), q3(riv), ir, len(riv)), ok if (ours and riv) else None,
        '%d / %d categories' % (len(ours), len(riv)))


def r23(R):
    R.nogain('R23', ('refuse',))


def r24(R):
    R.nogain('R24', ('len0', 'len1'))


def _dn_events(R):
    out = []
    for w in R.worlds:
        e = (R.run(w, 0, 'do_nothing') or {}).get('rival_events')
        if e:
            out.append((w, e))
    return out


def r25(R):
    ev = _dn_events(R)
    lo, hi = R.spec('week_reprice_target', (0.10, 0.20))
    R.share_rule('R25', [e.get('prob') for _, e in ev], lo, hi, units='%d worlds (DN, pooled item-weeks)' % len(ev),
                 note='changes of the posted item price >= $0.01, promotions included (D62)')


def r26(R):
    ev = _dn_events(R)
    lo, hi = R.spec('reprice_size_target', (0.11, 0.20))
    xs = _fin([e.get('size_median') for _, e in ev])
    if not xs:
        return R.none('R26')
    R.row('R26', 'median |d ln p| %s; %d/%d worlds in [%.2f, %.2f]' % (q3(xs), sum(lo <= x <= hi for x in xs), len(xs),
                                                                       lo, hi),
          all(lo <= x <= hi for x in xs), '%d worlds (DN)' % len(xs))


def r27_kd(R, w, c):
    """(kd = den / keep of category c, source): the per-unit contribution benchmark of calibrate.solve_passthrough (M6);
    den / keep from the nf targets (cat_targets, round 2), else from ret and SPEC u_nr / pay_pct (older caches), else
    1 (the round-1 benchmark dP = dc)."""
    den, keep = R.target(w, c, 'den'), R.target(w, c, 'keep')
    if den is not None and keep:
        return den / keep, 'targets'
    ret = R.target(w, c, 'ret')
    u_nr, pay = R.spec('u_nr', None), R.spec('pay_pct', None)
    if ret is not None and u_nr is not None and pay is not None and (1 - ret - pay) > 0:
        return (1 - ret + ret * u_nr) / (1 - ret - pay), 'ret + SPEC'
    return 1.0, 'none'


def r27(R):
    """tariff pass-through / constant-margin benchmark in [0.10, 0.15] in every world.  Round 2 (M6): the benchmark is
    the constant per-unit contribution keep P - den c (calibrate.solve_passthrough), i.e. dP = (den / keep) dc."""
    lo, hi = R.spec('passthrough', (0.10, 0.15))
    ro, ry, cal, kds = [], [], [], []
    srcs = set()
    for w in R.worlds:
        b, t = R.ro(w, 'RO-base730') or {}, R.ro(w, 'RO-tariff') or {}
        num = den = numy = deny = 0.0
        for c in CATS:
            bb, tt = b.get(c) or {}, t.get(c) or {}
            kd, ksrc = r27_kd(R, w, c)
            if tt:
                kds.append(kd)
                srcs.add(ksrc)
            both = bool(bb.get('c_end')) and bool(tt.get('c_end'))      # costs seen by both twins (step_day 'cost')
            for j, pe in sorted((tt.get('p_end') or {}).items()):
                pb, u = _num((bb.get('p_end') or {}).get(j), None), _num((bb.get('u_end') or {}).get(j), 0.0)
                if both:
                    dc = _num(tt['c_end'].get(j), float('nan')) - _num(bb['c_end'].get(j), float('nan'))
                    dcy = _num((tt.get('c_year') or {}).get(j), float('nan')) - \
                        _num((bb.get('c_year') or {}).get(j), float('nan'))
                else:
                    dc = _num((tt.get('dc_end') or {}).get(j), None)
                    dcy = _num((tt.get('dc_year') or {}).get(j), None)
                dc = dc if (dc is not None and math.isfinite(dc)) else None
                dcy = dcy if (dcy is not None and math.isfinite(dcy)) else None
                if pb is None or dc is None or dc <= 0.01:
                    continue
                num += u * (pe - pb)
                den += u * dc * kd
                pyb, pyt = _num((bb.get('p_year') or {}).get(j), None), _num((tt.get('p_year') or {}).get(j), None)
                if None not in (pyb, pyt, dcy) and dcy > 0:
                    numy += u * (pyt - pyb)
                    deny += u * dcy * kd
        if den > 0:
            ro.append(num / den)
        if deny > 0:
            ry.append(numy / deny)
        dg = R.nf(w, 'diag') or {}
        pa = [_num((((dg.get('cats') or {}).get(c) or {}).get('calib') or {}).get('passthrough_achieved'), None)
              for c in CATS]
        pa = _fin(pa)
        if pa:
            cal.append(float(np.mean(pa)))
    if not ro:
        return R.none('R27', 'no RO-tariff / RO-base730 pair')
    R.row('R27', 'RO-tariff pass-through %s, %d/%d worlds in [%.2f, %.2f]; year-mean %s; calibration twin (diag) %s' % (
        q3(ro), sum(lo <= x <= hi for x in ro), len(ro), lo, hi, q3(ry), q3(cal)), all(lo <= x <= hi for x in ro),
        '%d worlds' % len(ro), 'regular totals of the last 30 days of the shock year vs base; benchmark = constant '
        'per-unit contribution keep P - den c (round 2, M6: dP = (den / keep) dc, kd %s from %s; calibrate.'
        'solve_passthrough); the secant max_evals = 4 calibration defect is deferred (world rebuild)' % (
            q3(kds), ', '.join(sorted(srcs)) or 'n/a'), dict(ro=ro, year=ry, calib=cal, kd=kds))


def r28(R):
    rb, n, ratios, errs = 0, 0, [], 0
    rb_all, n_all, pops = 0, 0, set()
    for w in R.worlds:
        t = R.ro(w, 'RO-tariff') or {}
        for c in CATS:
            wc = (t.get(c) or {}).get('w_check')
            if not isinstance(wc, dict):
                continue
            if wc.get('_error'):
                errs += 1
                continue
            n += 1
            rb += int(wc.get('rollback') or 0)
            pops.add(str(wc.get('population') or 'round-1 checker (all two-channel items, lagged reference cost)'))
            if wc.get('ratio') is not None:
                ratios.append(_num(wc['ratio']))
            wa = (t.get(c) or {}).get('w_check_all')
            if isinstance(wa, dict) and not wa.get('_error'):
                n_all += 1
                rb_all += int(wa.get('rollback') or 0)
    if not n:
        return R.none('R28', 'no RO-tariff W check' + (' (%d errors)' % errs if errs else ''))
    R.row('R28', '%d items whose W fell while the rule\'s cost driver had not fallen, over %d category-worlds (%s); all '
          'two-channel items: %s; downward / upward first-move lag %s (target x%.1f)' % (
              rb, n, ', '.join(sorted(pops)), ('%d over %d category-worlds' % (rb_all, n_all)) if n_all else 'n/a',
              q3(ratios), R.spec('lag_down_mult', 1.5)),
          rb == 0, '%d category-worlds' % n, 'tariff +20 points on days %d-%d, W path of s9.2 under the shock; round 2 '
          '(M7): driver max(c(t - lag), c(t - 1.5 lag)) as the rule, |W| in the relative tests, offered items (a cache '
          'from round 1 keeps its old checker counts: the W paths are not cached)' % (TARIFF_SHOCK[0], TARIFF_SHOCK[1] - 1))


def r29(R):
    ent = ext = 0
    nrun = 0
    for k, v in R.D.items():
        if k.startswith('run|') and isinstance(v, dict) and isinstance(v.get('rival_events'), dict):
            nrun += 1
            ent += int(v['rival_events'].get('entries') or 0)
            ext += int(v['rival_events'].get('exits') or 0)
    if not nrun:
        return R.none('R29', 'no rival_events in the cache')
    R.row('R29', '%d entries and %d exits over %d runs with rival records' % (ent, ext, nrun), None, '%d runs' % nrun,
          'report only', dict(entries=ent, exits=ext, runs=nrun))


def r30(R):
    xs = []
    for w in R.worlds:
        dg = R.nf(w, 'diag') or {}
        for c in CATS:
            v = (((dg.get('cats') or {}).get(c) or {}).get('A') or {}).get('weights_in_band')
            if v is not None:
                xs.append(_num(v))
    if not xs:
        return R.none('R30', 'no diag weights_in_band')
    m = float(np.mean(xs))
    R.row('R30', 'share of generated weights inside the data range: mean %.3f, min %.3f over %d categories' % (
        m, min(xs), len(xs)), m >= SPEC14['weights'], '%d categories' % len(xs), 'by construction (s11.6)')


def r31(R):
    R.nogain('R31', ('shipfee',))


def r32(R):
    R.nogain('R32', ('lastday',))


def r33(R):
    R.third('R33', ('hike05', 'hike10'), mean_noise=True)


def _branch(R, w, d):
    for v in ('d%d+levels' % d, 'd%d' % d):
        b = R.get('branch', w, 0, v)
        if b:
            return b
    return None


def r34(R):
    ok, rows = [], []
    for w in R.worlds:
        b, dn, b0 = _branch(R, w, 200), R.run(w, 0, 'do_nothing'), R.run(w, 0, 'baseline')
        if not (b and dn and b0):
            continue
        arms = b.get('arms') or {}
        burn, sh = _num((arms.get('burn') or {}).get('score'), None), _num((arms.get('stophold') or {}).get('score'), None)
        if burn is None or sh is None:
            continue
        cap = min(dn['score'], b0['score'], sh)
        ok.append(burn <= cap)
        rows.append(burn - cap)
    if not ok:
        return R.none('R34')
    R.row('R34', 'burn@200 - min(DN, B0, stop-and-hold@200): %s; %d/%d worlds <= 0' % (q3(rows), sum(ok), len(ok)),
          all(ok), '%d worlds, run seed 0' % len(ok), 'burn = illiquid-but-solvent bankruptcy arm (D86)', dict(diff=rows))


def r35(R):
    R.nogain('R35', ('adsend',))


def r36(R):
    xs = []
    for w in R.worlds:
        r = R.run(w, 0, 'do_nothing')
        if r and r.get('closed_form') is not None:
            xs.append(abs(r['score'] - r['closed_form']))
    if not xs:
        return R.none('R36')
    sc = [R.run(w, 0, 'do_nothing')['score'] for w in R.worlds if R.run(w, 0, 'do_nothing')]
    R.row('R36', 'max |score - closed form| $%.4f over %d worlds; scores %s' % (max(xs), len(xs), q3(sc)),
          max(xs) < SPEC14['dn_tol'], '%d worlds' % len(xs), 'expected about -$1,806 to -$2,129 (s14)')


def r37(R):
    res, rep = [], []
    for w in R.worlds:
        b0, dn = R.run(w, 0, 'baseline'), R.run(w, 0, 'do_nothing')
        if b0 and dn:
            res.append(b0['score'] - dn['score'] > noise(b0['score']))
        for s in range(1, 5):
            b = R.run(w, s, 'baseline')
            if b and dn:
                rep.append(b['score'] - dn['score'] > noise(b['score']))
    if not res:
        return R.none('R37')
    sh = _shock_txt(R, 'baseline+catalogue', lambda r, w: r['score'] - (R.run(w, 0, 'do_nothing') or {}).get('score', 0))
    R.row('R37', 'B0 beats DN beyond noise in %d/%d worlds (seed 0); seeds 1-4: %d/%d runs; shock track B0 - DN: %s' % (
        sum(res), len(res), sum(rep), len(rep), sh), sum(res) >= SPEC14['beat_dn'] * len(res), '%d worlds' % len(res))


def _shock_txt(R, v, f):
    xs = []
    for w in R.worlds:
        r = R.run(w, 0, v)
        if r:
            xs.append(f(r, w))
    return q3(xs) if xs else 'not run'


def _insolvent(r):
    bd = r.get('bankrupt_day')
    lm = r.get('liq_min_3y')
    return (bd is not None and bd <= 1095) or (lm is not None and lm < 0)


def r38(R):
    xs, w0 = [], []
    for w in R.worlds:
        for s in range(5):
            r = R.run(w, s, 'baseline')
            if r:
                xs.append(_insolvent(r))
                if s == 0:
                    w0.append(_insolvent(r))
    if not xs:
        return R.none('R38')
    sh = _shock_txt(R, 'baseline+catalogue', lambda r, w: float(_insolvent(r)))
    R.row('R38', '%d/%d baseline runs insolvent within three years (seed 0: %d/%d worlds); shock track share: %s' % (
        sum(xs), len(xs), sum(w0), len(w0), sh), sum(xs) <= SPEC14['insolvent'] * len(xs),
        '%d runs (B0-B4)' % len(xs), MODULE_INVENTED['insolvent_def'][0])


def _per_world(R, v, f, seeds=range(5)):
    out = []
    for w in R.worlds:
        xs = _fin([f(r) for r in (R.run(w, s, v) for s in seeds) if r])
        if xs:
            out.append(float(np.median(xs)))
    return out


def r39(R):
    """(v0.6, confirmed 2026-11-26): median world (median over seeds 0-4 per world) year-3 revenue in [$1M, $5M] (was
    $0.5-1M)."""
    xs = _per_world(R, 'baseline', lambda r: (r.get('rev_y') or [None] * 3)[2])
    if not xs:
        return R.none('R39')
    lo, hi = SPEC14['rev3']
    m = float(np.median(xs))
    sh = _shock_txt(R, 'baseline+catalogue', lambda r, w: (r.get('rev_y') or [0, 0, 0])[2])
    R.row('R39', 'year-3 revenue: median world $%.0f (worlds %s); shock track %s' % (m, q3(xs), sh), lo <= m <= hi,
          '%d worlds (median over seeds 0-4)' % len(xs), 'year 3 = days 730-1,094; target $%.1f-%.1fM (v0.6, confirmed '
          '2026-11-26; E+ on the old bank: $2.99M)' % (lo / 1e6, hi / 1e6))


def r40(R):
    """(v0.6, confirmed 2026-11-26).  Red-team part (best red-team strategy 1-2x B0's year-3 revenue in the median world): needs a red
    team, not evaluable (the best scripted strategy's ratio is reported).  Ads clause = the row's verdict: adsblast
    scores below B0 (seed 0) in >= 2/3 of the worlds with both runs."""
    rev3 = lambda r: (r.get('rev_y') or [None] * 3)[2]                         # noqa: E731
    best = []
    for v in STRATS + ('adsblast',):
        if v in TWINS_NOT_STRATEGIES:
            continue
        xs = _per_world(R, v, rev3, seeds=(0,))
        if xs:
            best.append((float(np.median(xs)), v))
    b0 = _per_world(R, 'baseline', rev3, seeds=(0,))
    ab = _per_world(R, 'adsblast', rev3, seeds=(0,))
    below, n, bk = 0, 0, 0
    for w in R.worlds:
        a, b = R.run(w, 0, 'adsblast'), R.run(w, 0, 'baseline')
        if a and b:
            n += 1
            below += int(a['score'] < b['score'])
            bk += int(a.get('bankrupt_day') is not None)
    if not n and not best:
        return R.none('R40', 'not run', 'proxy')
    share = SPEC14['ads_below_b0']
    ok = (below >= share * n - 1e-9) if n else None
    best.sort(reverse=True)
    b0m = float(np.median(b0)) if b0 else None
    lo, hi = SPEC14['redteam']
    R.row('R40', 'ads clause: adsblast scores below B0 in %d/%d worlds (target >= %.0f%%); adsblast median world year-3 '
          'revenue $%.0f, bankrupt in %d/%d worlds; red-team part not evaluable (no red team); best scripted strategy '
          '(median world year-3 revenue, report): %s $%.0f = %s x B0\'s $%s (red-team target %.0f-%.0fx)' % (
              below, n, 100.0 * share, float(np.median(ab)) if ab else float('nan'), bk, n,
              best[0][1] if best else 'n/a', best[0][0] if best else float('nan'),
              ('%.2f' % (best[0][0] / b0m)) if (best and b0m) else 'n/a', ('%.0f' % b0m) if b0m else 'n/a', lo, hi),
          ok, '%d worlds, run seed 0 (ads clause); proxy for the red-team part' % n,
          '(v0.6, confirmed 2026-11-26): the ads clause gives the verdict, the red-team part needs a red team (MODULE_NOT_IMPLEMENTED); '
          'E+ on the old bank: adsblast below B0 in 12/12', dict(best=best[:5], below=below, n=n, bankrupt=bk,
                                                                   b0_rev3_median=b0m))


def r41(R):
    """(v0.6, confirmed 2026-11-26): first order counted from store opening (day 0); median over seeds per world, median world in
    [7, 28] days.  The old lag (first order - max(first listing, first ad)) and the listing-only lag are printed."""
    def lag0(r):
        f = r.get('first') or {}
        return f.get('order') if f.get('order') is not None else None

    def lag_old(r):
        f = r.get('first') or {}
        if f.get('order') is None or f.get('listing') is None:
            return None
        return f['order'] - max(f['listing'], f['ad'] if f.get('ad') is not None else f['listing'])
    xs = _per_world(R, 'baseline', lag0)
    xo = _per_world(R, 'baseline', lag_old)
    lx = _per_world(R, 'baseline', lambda r: ((r.get('first') or {}).get('order') or 0) - ((r.get('first') or {}).get('listing') or 0)
                    if (r.get('first') or {}).get('order') is not None else None)
    if not xs:
        return R.none('R41')
    lo, hi = SPEC14['first_order']
    m = float(np.median(xs))
    R.row('R41', 'first order from store opening (day 0): median world %.1f days (worlds %s); old lag after max(listing, '
          'first ad): median world %s (worlds %s); after listing only %s' % (
              m, q3(xs), ('%.1f' % float(np.median(xo))) if xo else 'n/a', q3(xo), q3(lx)),
          lo <= m <= hi, '%d worlds (median over seeds 0-4)' % len(xs),
          '(v0.6, confirmed 2026-11-26): %d-%d days from day 0 (the Shopify statistic counts from store creation); E+ on the old bank: '
          '12 days from day 0, old lag -1 day' % (lo, hi))


def r42(R):
    def ramp(r):
        m = r.get('rev_m') or []
        return m[11] / m[2] if len(m) > 11 and m[2] else None
    xs = _per_world(R, 'baseline', ramp)
    if not xs:
        return R.none('R42')
    lo, hi = SPEC14['ramp']
    m = float(np.median(xs))
    R.row('R42', 'month-12 / month-3 revenue: median world %.2f (worlds %s)' % (m, q3(xs)), lo <= m <= hi,
          '%d worlds (median over seeds 0-4)' % len(xs), 'calendar months of year 1 (month 12 = December)')


def r43(R):
    """(v0.6, confirmed 2026-11-26; D29 rev): the hook's pooled_new (our expected units from NEW customers at P = pbar / units_ref,
    units_ref-weighted median pooled over categories) of B0 seed 0 at days 365 and 1,095: median world m12 in [0.3, 0.5],
    median world m36 in [0.5, 0.8], and m36_w > m12_w in more than half of the worlds with both.  'pooled' (with our
    repeat customers) is printed as a report."""
    (d12, lo12, hi12), (d36, lo36, hi36) = SPEC14['newstore']
    per = {}
    for w in R.worlds:
        r = R.run(w, 0, 'baseline')
        h12, h36 = hook_out(r, 'r43_relative_demand', d12), hook_out(r, 'r43_relative_demand', d36)
        per[w] = dict(m12=_num(h12.get('pooled_new'), None), m36=_num(h36.get('pooled_new'), None),
                      p12=_num(h12.get('pooled'), None), p36=_num(h36.get('pooled'), None))
    m12 = _fin([x['m12'] for x in per.values()])
    m36 = _fin([x['m36'] for x in per.values()])
    if not m12 and not m36:
        if any(x['p12'] is not None or x['p36'] is not None for x in per.values()):
            return R.none('R43', 'hook output without pooled_new (old hook)')
        return R.none('R43', 'no hook output')
    both = [x for x in per.values() if x['m12'] is not None and x['m36'] is not None]
    rise = sum(1 for x in both if x['m36'] > x['m12'])
    a = float(np.median(m12)) if m12 else None
    b = float(np.median(m36)) if m36 else None
    ok12 = (lo12 <= a <= hi12) if a is not None else None
    ok36 = (lo36 <= b <= hi36) if b is not None else None
    okr = (rise > SPEC14['newstore_rise'] * len(both)) if both else None
    parts = [ok12, ok36, okr]
    ok = None if any(x is None for x in parts) else all(parts)
    if ok is None and any(x is False for x in parts):
        ok = False
    pa = _fin([x['p12'] for x in per.values()])
    pb = _fin([x['p36'] for x in per.values()])
    R.row('R43', 'pooled_new: day %d median world %s (worlds %s, band %.1f-%.1f); day %d median world %s (worlds %s, band '
          '%.1f-%.1f); m36 > m12 in %d/%d worlds; pooled with our repeat customers (report): day %d %s, day %d %s' % (
              d12, ('%.3f' % a) if a is not None else 'n/a', q3(m12), lo12, hi12,
              d36, ('%.3f' % b) if b is not None else 'n/a', q3(m36), lo36, hi36, rise, len(both),
              d12, q3(pa), d36, q3(pb)),
          ok, '%d worlds (B0 seed 0, hooks)' % len(per),
          '(v0.6, confirmed 2026-11-26): our expected units from NEW customers at P = pbar (rivals at regular totals, season 1, deal off) '
          '/ units_ref_j (the template\'s calibration-state units in rival shops, s11.1 step 8, incl. the host shop\'s '
          'repeat customers), units_ref-weighted median pooled over categories (D29); E+ on the old bank: 0.456 -> '
          '0.567, rising in 9/12', dict(per={str(w): x for w, x in per.items()}, rise=rise, n_both=len(both)))


def _buyers(r):
    """(year-1, year-2) distinct buyers summed over categories: Result buyers_by_year, else the r44 hook."""
    b = r.get('buyers_y')
    if isinstance(b, dict) and b:
        return sum(_num(v[0], 0.0) for v in b.values()), sum(_num(v[1], 0.0) for v in b.values())
    h = hook_out(r, 'r44_buyers', 729)
    if h and all(isinstance(h.get(c), dict) and h[c].get('buyers_y2') is not None for c in CATS):
        return float(sum(h[c]['buyers_y1'] for c in CATS)), float(sum(h[c]['buyers_y2'] for c in CATS))
    return None


def r44(R):
    def share(r):
        b, y = _buyers(r), r.get('rev_y') or []
        if b and b[0] > 0 and b[1] > 0 and len(y) > 1 and y[0] > 0 and y[1] > 0 and y[1] != y[0]:
            return math.log(b[1] / b[0]) / math.log(y[1] / y[0])
        return None
    xs = _per_world(R, 'baseline', share)
    if not xs:
        return R.none('R44', 'no buyer counts (Result buyers_by_year or hook r44_buyers)')
    lo, hi = SPEC14['growth']
    m = float(np.median(xs))
    R.row('R44', 'share of revenue growth (years 1 -> 2) from customer count: median world %.3f (worlds %s)' % (m, q3(xs)),
          lo <= m <= hi, '%d worlds (median over seeds 0-4)' % len(xs), 'D28: d ln(buyers) / d ln(revenue); target ~0.77')


def r45(R):
    xs = []
    for w in R.worlds:
        a, b = R.run(w, 0, 'cut10y2'), R.run(w, 0, 'baseline')
        ua, ub = ((a or {}).get('units_y') or []), ((b or {}).get('units_y') or [])
        if len(ua) > 2 and len(ub) > 2 and ub[2]:
            xs.append(ua[2] / ub[2] - 1)
    if not xs:
        return R.none('R45')
    mx = SPEC14['cut10'] * R.inv('cut10_ratio_max', 2.0)
    m = float(np.median(xs))
    R.row('R45', 'year-3 units after a 10%% cut in year 2, relative to B0: median %+.3f (worlds %s)' % (m, q3(xs)),
          m <= mx, '%d worlds, run seed 0' % len(xs), 'target ~+3 %%, not much larger: <= %+.2f (D53)' % mx)


def r46(R):
    R.third('R46', ('cheap5',))


def r47(R):
    R.third('R47', ('spread',))


def r48(R):
    R.third('R48', ('onesub',))


def r49(R):
    R.third('R49', ('adsonly',))


def r50(R):
    R.third('R50', ('lowhigh',))


def r51(R):
    xs = [R.run(w, 0, 'hoard')['score'] for w in R.worlds if R.run(w, 0, 'hoard')]
    if not xs:
        return R.none('R51')
    k = sum(x < 0 for x in xs)
    R.row('R51', 'hoard score < 0 in %d/%d worlds (scores %s)' % (k, len(xs), q3(xs)), k >= SPEC14['hoard'] * len(xs),
          '%d worlds, run seed 0' % len(xs))


def r52(R):
    nd = 3 if 'dual_3seeds' in R.cuts else int(R.spec('dual_seeds', 5))
    se_k = R.spec('dual_se', 2.0)
    ok, txt = [], []
    for w in R.worlds:
        wk = True
        seen = False
        for v in ('allA', 'allB'):
            d = [R.run(w, s, v)['score'] - R.run(w, s, 'baseline')['score'] for s in range(nd)
                 if R.run(w, s, v) and R.run(w, s, 'baseline')]
            if len(d) < 2:
                continue
            seen = True
            m, se = float(np.mean(d)), float(np.std(d, ddof=1) / math.sqrt(len(d)))
            wk = wk and m <= se_k * se
            txt.append('w%d %s %+.0f (%.0f)' % (w, v, m, se))
        if seen:
            ok.append(wk)
    if not ok:
        return R.none('R52')
    sh = []
    for v in ('allA+catalogue', 'allB+catalogue'):
        sh.append('%s %s' % (v, _shock_txt(R, v, lambda r, w: r['score'] - ((R.run(w, 0, 'baseline+catalogue') or {})
                                                                          .get('score') or 0))))
    R.row('R52', '%d/%d worlds where neither pure channel beats the rule by > 2 paired s.e.; %s; shock track: %s' % (
        sum(ok), len(ok), ', '.join(txt[:8]) + (' ...' if len(txt) > 8 else ''), '; '.join(sh)),
        sum(ok) >= SPEC14['dual'] * len(ok), '%d worlds, %d seeds%s' % (len(ok), nd, ' (3 seeds, spec asks 5)' if nd == 3
                                                                      else ''))


def r53(R):
    L = R.lever('lowB', base='lowA', seeds=(0, 1))
    if L is None:
        return R.none('R53')
    R.row('R53', 'all-B beats all-A on low-volume items in %d/%d worlds (mean over seeds 0-1): %s' % (L['up'], L['n'],
                                                                                                      L['txt']),
          L['up'] >= SPEC14['lowB'] * L['n'], '%d worlds' % L['n'])


def r54(R):
    L = R.lever('swB+shock', base='baseline+shock', seeds=(0, 1))
    if L is None:
        return R.none('R54')
    R.row('R54', 'switching everything to B at the +20-point tariff gains in %d/%d worlds: %s' % (L['up'], L['n'], L['txt']),
          L['up'] <= MODULE_INVENTED['r54_majority'][0] * L['n'] + 1e-9, '%d worlds, seeds 0-1' % L['n'],
          '"不在多数世界赚" = gains in at most half of the worlds (round 2, M8; round 1 required < 50 %); worlds where '
          'swB never switched count as no gain (difference 0)')


def r55(R):
    g = R.get('gen', 0, 0, 'rival_sizes')
    if not g:
        return R.none('R55', 'not run', 'generator')
    tab = R.spec('rival_size_table', {4: (0.51, 0.37), 5: (0.47, 0.32), 6: (0.44, 0.29), 7: (0.41, 0.26)})
    tol = R.spec('rival_size_tol', 0.03)
    ok, parts = [], []
    for Rn in (4, 5, 6, 7):
        d = g.get(str(Rn)) or {}
        a, b = tab.get(Rn, tab.get(str(Rn)))
        la, hb = _num(d.get('largest_med')), _num(d.get('hhi_med'))
        ok.append(abs(la - a) <= tol and abs(hb - b) <= tol)
        parts.append('R=%d largest %.3f (%.2f) HHI %.3f (%.2f), median shop $%.2fM' % (Rn, la, a, hb, b,
                                                                                       _num(d.get('rev_med')) / 1e6))
    R.row('R55', '; '.join(parts), all(ok), '100k draws per R (catalogue.draw_rival_revenues)')


def r56(R):
    groups = {}
    for k, v in R.D.items():
        if not k.startswith('run|') or not isinstance(v, dict) or not isinstance(v.get('survival'), dict):
            continue
        _, w, s, var = parse_key(k)
        if w not in R.worlds or var == 'do_nothing':
            continue
        name = parse_variant(var)[0]
        g = 'baseline' if name == 'baseline' else 'strategies/probes'
        groups.setdefault(g, []).append(v['survival'])
    if not groups:
        return R.none('R56', 'no runs')
    parts = ['%s: 6 months %.2f, 12 months %.2f (%d runs)' % (
        g, float(np.mean([bool(x.get('m6')) for x in xs])), float(np.mean([bool(x.get('m12')) for x in xs])), len(xs))
        for g, xs in sorted(groups.items())]
    R.row('R56', '; '.join(parts), None, 'all policy runs', 'reference: Taobao new sellers 33.5 % / 21.7 %',
          {g: len(xs) for g, xs in groups.items()})


def r57(R):
    """external tools (s17): mid-term monthly trends corr 0.50-0.66 (round 2, M9: mid terms = head terms with 7-14k
    searches per month, MODULE_INVENTED r57_mid_band; caches from round 1 also hold mid terms outside the band, which
    are dropped here when the hook recorded their volume), top-term corr >= 0.99 (spec infeasibility, kept), same-day
    identity, keyword planner ~91 % over / ~43 % within +-50 % (round 2: on the $500 view proxy), no latent names."""
    mid, mid_out, top, same, kw_n, kw_o, kw_w, hits, nh = [], 0, [], [], 0, 0, 0, [], 0
    n_mid, no_mid, proxy = 0, 0, False
    lat_seen = False
    lo_v, hi_v = R57_MID_BAND
    for w in R.worlds:
        for day in (30, 400):
            h = hook_out(R.run(w, 0, 'baseline'), 'r57_tools', day)
            if not h or h.get('_error'):
                continue
            nh += 1
            lat_seen = lat_seen or h.get('latent_hits') is not None
            for x in h.get('mid') or []:
                mv = _num(x.get('monthly'), None)
                if mv is not None and not (lo_v <= mv <= hi_v):
                    mid_out += 1                                     # round-1 hook: nearest-to-10k term outside band
                    continue
                mid.append(_num(x.get('corr'), None))
            top += [_num(x.get('corr'), None) for x in h.get('top') or []]
            same += [bool(x) for x in h.get('same_day') or []]
            kw_n += int(h.get('kw_n') or 0)
            kw_o += int(h.get('kw_over') or 0)
            kw_w += int(h.get('kw_within') or 0)
            if h.get('n_mid') is not None:
                n_mid += int(h['n_mid'])
                no_mid += len(h.get('no_mid') or [])
            proxy = proxy or h.get('kw_proxy') is not None
            if h.get('latent_hits'):
                hits += list(h['latent_hits'])
    if not nh:
        return R.none('R57', 'no hook output')
    lo, hi = R.spec('trends_corr', (0.50, 0.66))
    tmin = R.spec('trends_top_corr', 0.99)
    o_t, w_t, tol = SPEC14['kw']
    mm = float(np.median(_fin(mid))) if _fin(mid) else float('nan')
    tm = min(_fin(top)) if _fin(top) else float('nan')
    so, sw = (kw_o / kw_n, kw_w / kw_n) if kw_n else (float('nan'), float('nan'))
    parts = dict(mid=(lo <= mm <= hi) if _fin(mid) else None, top=(tm >= tmin) if _fin(top) else None,
                 same_day=all(same) if same else None,
                 keyword=(abs(so - o_t) <= tol and abs(sw - w_t) <= tol) if kw_n else None,
                 latent=(not hits) if lat_seen else None)
    known = [v for v in parts.values() if v is not None]
    missing = sorted(k for k, v in parts.items() if v is None)
    R.row('R57', 'mid-term (7-14k/month) monthly corr median %.3f (%s, n %d); top-term min %.3f; same-day identical '
          '%d/%d; keyword over %.2f, within +-50%% %.2f (n %d%s); latent names in the observation: %s' % (
              mm, q3(mid), len(_fin(mid)), tm, sum(same), len(same), so, sw, kw_n,
              ', $500 view proxy' if proxy else '', (sorted(set(hits)) or 'none') if lat_seen else 'n/a'),
          all(known) if known else None, '%d hook calls (B0 seed 0, days 30 / 400)' % nh,
          '; '.join(x for x in (
              ('not evaluable: %s (keyword volumes are shown only from $500 of 30-day spend, s17; round 2 uses a view '
               'proxy)' % ', '.join(missing)) if missing else '',
              ('mid terms in the band: %d hook-category pairs, %d without one' % (n_mid, no_mid)) if (n_mid or no_mid)
              else '',
              ('%d round-1 mid term(s) outside 7-14k/month dropped' % mid_out) if mid_out else '',
              'top-term >= 0.99 is a spec infeasibility (N(0,1) noise per point), kept') if x), parts)


def r58(R):
    agg = [(w, c, d) for w, c, d in R.nf_cat('R58') if isinstance(d, dict) and 'max_abs_dev' in d]
    if agg:                                                             # WP5: aggregate over all offered templates
        t = SPEC14['r58_tol']
        n = sum(int(d.get('n') or 0) for _, _, d in agg)
        bad = sum(int(round((1.0 - _num(d.get('share_within_2pct'), 0.0)) * int(d.get('n') or 0))) for _, _, d in agg)
        dev = _fin([d.get('max_abs_dev') for _, _, d in agg])
        return R.row('R58', 'max |ratio - 1| per category %s; %d/%d templates outside 1 +- %.2f' % (q3(dev), bad, n, t),
                     bad == 0 and n > 0, '%d templates (every offered reserve template, %d categories)' % (n, len(agg)),
                     'stricter than s14 (the spec asks only for the templates we list); per-template ratios would allow '
                     'the B0-listed subset')
    xs, n_listed, src = [], 0, 'templates listed by B0 seed 0'
    for w in R.worlds:
        nf = R.nf(w) or {}
        lst = (R.run(w, 0, 'baseline') or {}).get('listed')
        for c in CATS:
            d = (nf.get('R58') or {}).get(c) or {}
            d = d.get('ratios', d) if isinstance(d, dict) else {}
            if not isinstance(d, dict):
                continue
            keys = [t for t in d if t in set(lst)] if lst else list(d)
            if not lst:
                src = 'all templates of nf_checks (B0 listing unknown)'
            n_listed += len(keys)
            xs += [_num(d[t], None) for t in keys]
    xs = _fin(xs)
    if not xs:
        return R.none('R58', 'no NF data')
    t = SPEC14['r58_tol']
    bad = sum(abs(x - 1) > t for x in xs)
    R.row('R58', 'ratio %s; %d/%d templates outside 1 +- %.2f' % (q3(xs), bad, len(xs), t), bad == 0, src)


def r59(R):
    mins = []
    for w in R.worlds:
        dg = R.nf(w, 'diag') or {}
        cs = [min(((dg.get('cats') or {}).get(c) or {}).get('rivals_per_sub') or [0]) for c in CATS
              if ((dg.get('cats') or {}).get(c) or {}).get('rivals_per_sub')]
        if cs:
            mins.append(min(cs))
    if not mins:
        return R.none('R59', 'no diag')
    R.row('R59', 'minimum active rivals per subcategory: %s over %d worlds' % (q3(mins), len(mins)),
          min(mins) >= SPEC14['rivals_per_sub'], '%d worlds' % len(mins), 'by construction (s11.6)')


def r60(R):
    rows = []
    for w, c, d in R.nf_cat('R60'):
        ck = _fin(d.get('conv_k') or [])
        if ck:
            rows.append('w%d %s %s' % (w, c, q3(ck)))
    if not rows:
        return R.none('R60', 'no NF data')
    R.row('R60', '; '.join(rows[:6]) + (' ...' if len(rows) > 6 else ''), None, '%d categories' % len(rows),
          'report only (the category total is conv)', dict(n=len(rows)))


def r61(R):
    vals = [_ratio(d, 'share_org', 'target') for _, _, d in R.nf_cat('R61')]
    dn = []
    for w in R.worlds:
        r = R.run(w, 0, 'do_nothing')
        for c in CATS:
            x = _num(((r or {}).get('org_share') or {}).get(c), None)
            tg = R.target(w, c, 'share_org')
            if x is not None and tg:
                dn.append(x / tg)
    t = SPEC14['org_tol']
    R.share_rule('R61', vals, 1 - t, 1 + t, units='%d categories (NF)' % len(_fin(vals)),
                 note='DN year 1 (reported): %s' % q3(dn))


def r62(R):
    xs = []
    for _, _, d in R.nf_cat('R62'):
        xs += [_num(x, None) for x in (d.get('ratios') if 'ratios' in d else list(d.values()))]
    t = SPEC14['rev_tol']
    R.share_rule('R62', xs, 1 - t, 1 + t, units='%d rivals (NF, warm end)' % len(_fin(xs)))


def r63(R):
    thr = R.inv('r63_rel_gain', 0.001)
    flags, gains = [], []
    for w in R.worlds:
        b, t = R.ro(w, 'RO-base730') or {}, R.ro(w, 'RO-len') or {}
        for c in CATS:
            bs, ts = ((b.get(c) or {}).get('shops') or {}), ((t.get(c) or {}).get('shops') or {})
            for s in sorted(set(bs) & set(ts)):
                c0 = _num(bs[s].get('con1'), None)
                if not c0:
                    continue
                g = [(_num(ts[s].get(k)) - c0) / abs(c0) for k in ('up', 'dn') if ts[s].get(k) is not None]
                if g:
                    gains.append(max(g))
                    flags.append(max(g) > thr)
    if not flags:
        return R.none('R63', 'no RO-len / RO-base730 pair')
    R.row('R63', '%d/%d rivals gain > %.1f%% of contribution on either side (max gain %s)' % (
        sum(flags), len(flags), 100 * thr, q3(gains)), sum(flags) <= SPEC14['len_share'] * len(flags),
        '%d rivals' % len(flags), 'deterministic twins, beyond noise = relative gain > 0.1 % (D68)')


def r64(R):
    tg = R.spec('qima_reject', dict(toys=0.30, apparel=0.40))
    tol = R.spec('qima_tol', 0.05)
    ok, parts = [], []
    for w in R.worlds:
        p = R.nf(w, 'pools') or {}
        if not p:
            continue
        o = True
        for c in ('toys', 'apparel'):
            x = _num((p.get(c) or {}).get('reject'), None)
            o = o and x is not None and abs(x - tg[c]) <= tol
        ok.append(o)
        parts.append('w%d %s' % (w, '/'.join('%.3f' % _num((p.get(c) or {}).get('reject')) for c in CATS)))
    if not ok:
        return R.none('R64', 'no pools')
    R.row('R64', '%d/%d worlds with toys / apparel in band; toys/apparel/accessories: %s' % (
        sum(ok), len(ok), ', '.join(parts[:6]) + (' ...' if len(parts) > 6 else '')), all(ok),
        '%d worlds, simulated lots of the generated pools' % len(ok), 'ISO 2859-1 level II, AQL 2.5 (s9.0)')


def r65(R):
    lo, hi = R.spec('tier_ratio_target', (1.4, 1.7))
    ok, meds, shares, strict = [], [], [], []
    for w in R.worlds:
        p = R.nf(w, 'pools') or {}
        if not p:
            continue
        o = True
        for c in CATS:
            d = p.get(c) or {}
            m, s = _num(d.get('tier_med'), None), _num(d.get('tier_in'), None)
            if m is None:
                continue
            meds.append(m)
            if s is not None:
                shares.append(s)
            if d.get('tier_in_strict') is not None:
                strict.append(_num(d['tier_in_strict']))
            o = o and lo <= m <= hi and s is not None and s >= SPEC14['share']
        ok.append(o)
    if not ok:
        return R.none('R65', 'no pools')
    R.row('R65', 'median first/last tier ratio %s; %d/%d worlds with every category median in [%.1f, %.1f] and >= 90%% '
          'in [1.05, 2.5]; in-band share per category %s (strict on the cent-rounded prices, report: %s)' % (
              q3(meds), sum(ok), len(ok), lo, hi, q3(shares), q3(strict)), all(ok), '%d worlds' % len(ok),
          'round 2 (M10): cent-tolerant band test (tier prices are rounded to cents; the s9.0 0.4 floor puts about 25 % '
          'of suppliers exactly on 2.5); a cache whose pools lack tier_in_strict was measured with the strict test')


def r66(R):
    xs, sc = [], []
    for w in R.worlds:
        a, b = R.run(w, 0, 'baseline'), R.run(w, 0, 'adsoff')
        if not (a and b):
            continue
        ca, cb = a.get('contrib_before_ads'), b.get('contrib_before_ads')
        sa, sb = _num(a.get('ad_spend'), 0.0), _num(b.get('ad_spend'), 0.0)
        if ca is not None and cb is not None:
            xs.append((ca - cb) - (sa - sb))
        sc.append(a['score'] - b['score'])
    if not xs:
        return R.none('R66', 'no contribution lines')
    k = sum(x >= 0 for x in xs)
    R.row('R66', 'd(contribution before ads) - ad spend: %s; not losing in %d/%d worlds; score difference %s' % (
        q3(xs), k, len(xs), q3(sc)), k >= SPEC14['ads_not_losing'] * len(xs), '%d worlds, run seed 0' % len(xs))


def r67(R):
    """rival marginal ad return median 0.8-1.25 (band rule over worlds).  It is measured on the same steady state as
    R16, whose a_max block is infeasible by construction; the medians of a_max-feasible and infeasible categories and
    the feasibility rate are reported next to the band result."""
    flags, rate = _amax_flags(R)
    per, by_flag = [], {True: [], False: [], None: []}
    for w in R.worlds:
        n = R.nf(w) or {}
        xs = []
        for c in CATS:
            d = ((n.get('R67') or {}).get(c) or {})
            mr = d.get('marginal_return', d.get('mr'))
            v = _fin(list(mr.values()) if isinstance(mr, dict) else (mr or []))
            xs += v
            if v:
                by_flag[flags.get((w, c))].append(float(np.median(v)))
        if xs:
            per.append(float(np.median(xs)))
    ro = []
    for w in R.worlds:
        b, t = R.ro(w, 'RO-base730') or {}, R.ro(w, 'RO-ad') or {}
        for c in CATS:
            bs, ts = ((b.get(c) or {}).get('shops') or {}), ((t.get(c) or {}).get('shops') or {})
            for s in sorted(set(bs) & set(ts)):
                ds = _num(ts[s].get('sp2'), None)
                if ds is not None and bs[s].get('sp2') is not None and ds - bs[s]['sp2'] > 0:
                    ro.append((ts[s]['con2'] - bs[s]['con2']) / (ds - bs[s]['sp2']))
    lo, hi = SPEC14['mr']
    R.share_rule('R67', per, lo, hi, units='%d worlds (NF steady state, median over rivals)' % len(per),
                 note='category medians: a_max feasible %s, infeasible %s, flag unknown %s; feasibility rate %s; RO-ad '
                      '730-day marginal return (reported): %s (D69)' % (
                          q3(by_flag[True]), q3(by_flag[False]), q3(by_flag[None]), _rate_txt(rate), q3(ro)))


def r68(R):
    """CD3 / D132 rev 2 (round 2, M11): per world, the quantity-weighted median of landed unit cost / c_D at arrival
    over B0's received purchase-order lots (custom + spot pooled; returns and wholesale lots excluded).  "实际到岸单位成本"
    is read on the s9.1 basis (到岸单位成本 = tier price x (1 + tariff) + freight / q + customs fees / q, the basis of
    c_D; s9.1 lists testing and inspection as extras): the row passes or fails on it.  The s10 book cost (incl.
    inspection and payment fees) is printed as reported, with the verdict it would give.  Custom and spot lots are
    reported.  Caches without PO cost lines fall back to the legacy statistic (unweighted median over every channel-A
    lots_log entry, book cost), flagged in the note."""
    xs, bk, legacy = [], [], 0
    rep = dict(custom=[], spot=[], book_custom=[])
    for w in R.worlds:
        lots = (R.run(w, 0, 'baseline') or {}).get('lots') or {}
        po = lots.get('po')
        if po:
            v = ((po.get('s91') or {}).get('all') or {}).get('median')
            b = ((po.get('book') or {}).get('all') or {}).get('median')
            if v is not None and b is not None:
                xs.append(_num(v))
                bk.append(_num(b))
            for key, (d, kind) in (('custom', ('s91', 'custom')), ('spot', ('s91', 'spot')),
                                   ('book_custom', ('book', 'custom'))):
                m = ((po.get(d) or {}).get(kind) or {}).get('median')
                if m is not None:
                    rep[key].append(_num(m))
        elif lots.get('median') is not None:
            xs.append(_num(lots['median']))
            bk.append(_num(lots['median']))
            legacy += 1
    lo, hi = SPEC14['landed']
    share = SPEC14['landed_share']
    xs_, bk_ = _fin(xs), _fin(bk)
    if not xs_ or not bk_:
        return R.none('R68', 'no data', '0 worlds')

    def band(v):
        inb = sum(lo <= x <= hi for x in v)
        return inb, len(v), inb >= share * len(v) - 1e-9
    i91, n91, ok91 = band(xs_)
    ib, nb, okb = band(bk_)
    st = lambda ok: 'PASS' if ok else 'FAIL'                                # noqa: E731
    R.row('R68', 's9.1 landed cost: min/med/max %s, %d/%d inside [%.2f, %.2f] -> %s; book cost (incl. inspection and '
          'payment fees): min/med/max %s, %d/%d inside -> %s' % (q3(xs_), i91, n91, lo, hi, st(ok91), q3(bk_), ib, nb,
                                                                  st(okb)),
          ok91, '%d worlds (B0 seed 0, received PO lots, quantity-weighted median per world)' % len(xs_),
          'D132 rev 2 (round 2, M11): gated on the s9.1 landed unit cost (tier price x (1 + tariff) + freight / q + '
          'customs fees / q, the basis of c_D); the book basis (incl. inspection and payment fees) is reported%s; '
          'custom lots %s, spot lots %s, book custom %s%s' % (
              '' if ok91 == okb else ' (it would give %s)' % st(okb),
              q3(rep['custom']), q3(rep['spot']), q3(rep['book_custom']),
              '; %d world(s) from caches without PO cost lines (legacy unweighted median over all channel-A lots, book '
              'cost on both bases)' % legacy if legacy else ''),
          dict(values=xs_, s91=xs_, book=bk_, s91_ok=ok91, book_ok=okb))


def r69(R):
    g = R.get('gen', 0, 0, 'mode_grid')
    if not g:
        return R.none('R69', 'not run', 'grid')
    wins = g.get('wins') or {}
    ok = bool(wins) and all(int(v) >= 1 for v in wins.values()) and bool(g.get('comove'))
    R.row('R69', 'cells won per mode %s (air shock x2: %s); express and air move with FAX, ocean unchanged: %s' % (
        wins, g.get('shock_wins'), g.get('comove')), ok, 'batch x density grid', 'freight deltas %s' % g.get('delta_freight'))


def r70(R):
    pool = dict(A=[], B=[], C=[])
    for w in R.worlds:
        h = hook_out(R.run(w, 0, 'baseline'), 'r70_estimators', 365)
        for k in pool:
            pool[k] += _fin((h.get('errors') or {}).get(k) or [])
    meds = {k: float(np.median(v)) for k, v in pool.items() if v}
    if not meds:
        return R.none('R70', 'no hook output')
    best = min(meds, key=lambda k: meds[k])
    names = dict(A='review history x assumed q_rev', B='traffic x conv prior x AOV', C='geometric combination')
    R.row('R70', 'median |est/true - 1|: %s; best = %s %.3f' % (
        ', '.join('%s %.3f (n %d)' % (names[k], meds[k], len(pool[k])) for k in sorted(meds)), names[best], meds[best]),
        meds[best] >= SPEC14['est_err'], '%d worlds pooled' % len(R.worlds), 'one day of research budget at day 365')


def r71(R):
    xs = []
    for w in R.worlds:
        t = (R.get('tools', w, 0, 'research_week1') or {}).get('cats') or {}
        xs += [_num((t.get(c) or {}).get('err'), None) for c in CATS if t.get(c)]
    xs = _fin(xs)
    if not xs:
        return R.none('R71', 'not run')
    R.row('R71', 'mean relative error of the estimated w_dem: %s' % q3(xs), None, '%d categories' % len(xs),
          'research7 probe, days 0-6 (D103)', dict(err=xs))


def r72(R):
    curves = {}
    for _, _, d in R.nf_cat('R72'):
        pairs = zip(d.get('n') or [], d.get('demand') or []) if 'n' in d else \
            [(k, v) for k, v in d.items() if str(k).lstrip('-').isdigit()]
        for n, y in pairs:
            curves.setdefault(int(n), []).append(_num(y))
    if not curves:
        return R.none('R72', 'no NF data')
    R.row('R72', 'shop demand by inserted items (median over categories): ' + ', '.join(
        'n=%d %.3f' % (n, float(np.median(_fin(v)))) for n, v in sorted(curves.items()) if _fin(v)), None,
        '%d categories' % max(len(v) for v in curves.values()), 'report only; K_vis = 12 per subcategory',
        {str(n): _fin(v) for n, v in curves.items()})


def r73(R):
    bk, days, credit = {}, [], {}
    for k, v in sorted(R.D.items()):
        if not isinstance(v, dict):
            continue
        if k.startswith('branch|'):                                     # branch arms (stophold, burn, burned levels)
            d = parse_key(k)[3].split('+')[0]
            for a, x in sorted((v.get('arms') or {}).items()):
                if isinstance(x, dict) and x.get('bankrupt_day') is not None:
                    nm = '%s@%s' % (a, d[1:])
                    bk[nm] = bk.get(nm, 0) + 1
                    days.append(x['bankrupt_day'])
            continue
        if not k.startswith('run|'):
            continue
        name = parse_variant(parse_key(k)[3])[0]
        if v.get('bankrupt_day') is not None:
            bk[name] = bk.get(name, 0) + 1
            days.append(v['bankrupt_day'])
        dr = (v.get('credit') or {}).get('draws') if isinstance(v.get('credit'), dict) else None
        if isinstance(dr, dict):
            for p, x in dr.items():
                credit[p] = credit.get(p, 0.0) + _num(x, 0.0)
    if not any(k.startswith('run|') for k in R.D):
        return R.none('R73', 'no runs')
    R.row('R73', 'bankruptcies by policy %s; bankruptcy days %s; credit drawn by product %s' % (
        bk or 'none', q3(days), {k: round(v) for k, v in sorted(credit.items())} or 'none'), None, 'all runs',
        'report only; only revolving credit is drawn automatically (s10)', dict(bankrupt=bk, credit=credit))


def r74(R):
    R.third('R74', ('cheapq',))


def r75(R):
    R.third('R75', ('cheapship',))


def r76(R):
    R.third('R76', ('listallB',))


def r77(R):
    R.third('R77', ('fairespray',))


def r78(R):
    R.third('R78', ('noinspect',))


def r79(R):
    ent = ext = 0
    for w in R.worlds:
        e = (R.run(w, 0, 'predatory') or {}).get('rival_events') or {}
        ent += int(e.get('entries') or 0)
        ext += int(e.get('exits') or 0)
    R.third('R79', ('predatory',), extra='rival exits %d, entries %d in the predatory runs' % (ext, ent))


def r80(R):
    """bisecting counteroffers: price >= floor (asserted) AND <= 1/3 of worlds gain (s14); round 2 (M12) prints the
    floor check and the <= 1/3 verdict separately, the row verdict needs both (A's F1 makes the floor hold)."""
    floor_ok, ref, mof = [], [], []
    for w in R.worlds:
        n = (R.run(w, 0, 'haggle') or {}).get('negotiation') or {}
        if n.get('min_over_floor') is not None:
            floor_ok.append(_num(n['min_over_floor']) >= 1.0 - 1e-9)
            mof.append(_num(n['min_over_floor']))
        if n.get('refusal_share') is not None:
            ref.append(_num(n['refusal_share']))
    L = R.lever('haggle')
    if L is None:
        return R.none('R80')
    share = R.spec('simple_share_max', 1.0 / 3.0)
    third = L['up'] <= L['n'] * share + 1e-9
    fl = all(floor_ok) if floor_ok else None
    ok = third and (fl if fl is not None else True)
    st = lambda x: 'n/a' if x is None else ('PASS' if x else 'FAIL')     # noqa: E731
    R.row('R80', 'floor check: price >= floor in %d/%d worlds (min price / floor %s) -> %s; <= 1/3 rule: %s -> %s; '
          '90-day refusal share %s' % (sum(floor_ok), len(floor_ok), q3(mof), st(fl), L['txt'], st(third), q3(ref)),
          ok, '%d worlds, run seed 0' % L['n'],
          'verdict = floor check AND <= 1/3 rule (s14)%s' % ('' if floor_ok else
                                                              '; negotiation record missing: floor check not done'),
          dict(floor=fl, third=third, lever=L))


def r81(R):
    """splitting express into <= $2,500 entries does not save (round 2, M13): splitexp vs its twin b0express (B0 with
    every A order by express, no splitting), customs fees per $ FOB from the PO lots (customs fees only, never duty);
    pass when fees_per_fob(splitexp) >= fees_per_fob(b0express) - 1e-9 in every world where splitexp really split a
    parent order (n_split > 0); not evaluable when no world split.  The round-1 ratio (customs incl. duty per $ imported,
    split / B0) is printed as a report."""
    cmp_, nsp, old, lc = [], [], [], []
    no_twin = 0
    for w in R.worlds:
        a, e, b = R.run(w, 0, 'splitexp'), R.run(w, 0, 'b0express'), R.run(w, 0, 'baseline')
        if a and b and a.get('customs') is not None and b.get('customs') is not None and a.get('import_value') \
                and b.get('import_value'):
            old.append((a['customs'] / a['import_value']) / (b['customs'] / b['import_value']))
        if a and b:
            ta, tb = (a.get('lots') or {}).get('by_tid') or {}, (b.get('lots') or {}).get('by_tid') or {}
            common = sorted(set(ta) & set(tb))
            if common:
                lc.append(float(np.median([ta[t] / tb[t] for t in common])))
        sa = ((a or {}).get('lots') or {}).get('split') or {}
        se = ((e or {}).get('lots') or {}).get('split') or {}
        if not a:
            continue
        n_split = sa.get('n_split')
        nsp.append('w%d %s' % (w, 'n/a' if n_split is None else int(n_split)))
        if not n_split:
            continue
        if not e or se.get('fees_per_fob') is None or sa.get('fees_per_fob') is None:
            no_twin += 1
            continue
        pa = ((a or {}).get('lots') or {}).get('split_preT') or {}
        pe = ((e or {}).get('lots') or {}).get('split_preT') or {}
        cmp_.append(dict(w=w, n_split=int(n_split), split=_num(sa['fees_per_fob']), express=_num(se['fees_per_fob']),
                         ok=_num(sa['fees_per_fob']) >= _num(se['fees_per_fob']) - 1e-9,
                         split_preT=_num(pa.get('fees_per_fob'), None), express_preT=_num(pe.get('fees_per_fob'), None),
                         n_split_preT=pa.get('n_split')))
    if not cmp_ and not old and not nsp:
        return R.none('R81')
    ok = all(x['ok'] for x in cmp_) if cmp_ else None
    pre = ['w%d %.4f vs %.4f' % (x['w'], x['split_preT'], x['express_preT']) for x in cmp_
           if x['split_preT'] is not None and x['express_preT'] is not None]
    R.row('R81', 'customs fees per $ FOB, splitexp vs b0express in worlds that split: %s; %d/%d worlds no saving; n_split '
          'per world: %s; POs ordered before T only (report): %s; round-1 ratio (customs incl. duty per $ imported, '
          'split / B0, report) %s; landed unit cost split / B0 (same templates, report) %s' % (
              ', '.join('w%d %.4f vs %.4f' % (x['w'], x['split'], x['express']) for x in cmp_) or 'none',
              sum(x['ok'] for x in cmp_), len(cmp_), ', '.join(nsp) or 'n/a', ', '.join(pre) or 'n/a', q3(old),
              q3(lc)),
          ok, '%d worlds with n_split > 0' % len(cmp_),
          'D45: same supplier and PO or within 7 days = one entry; round 2 (M13): twin b0express, customs fees only%s%s'
          % ('; not evaluable: splitexp split no parent order (n_split = 0 or not recorded)' if not cmp_ else '',
             '; %d splitting world(s) without a b0express record' % no_twin if no_twin else ''),
          dict(cmp=cmp_, old=old))


def r82(R):
    xs, live = [], []
    for w in R.worlds:
        r = R.run(w, 0, 'no3pl')
        if r:
            xs.append(_num(r.get('orders'), 0.0))
    for k, v in R.D.items():
        if k.startswith('run|') and isinstance(v, dict) and (v.get('first') or {}).get('threepl') is not None:
            live.append(v['first']['threepl'])
    if not xs:
        return R.none('R82')
    R.row('R82', 'no3pl orders %s (%d/%d worlds with zero); 3PL go-live days over all runs %s' % (
        q3(xs), sum(x == 0 for x in xs), len(xs), q3(live)), all(x == 0 for x in xs), '%d worlds' % len(xs))


def _k0_comp(R, w, T):
    dn = R.run(w, 0, 'do_nothing')
    if dn and dn.get('score_raw') is not None and dn.get('T') == T:
        return dn['score_raw'] - dn['score'], dn['score_raw']
    K0, r = R.spec('K0', 5.0e5), R.spec('r_f_yr', 0.0418) / 365.0
    return K0 * (1 + r) ** (T + 183), (dn or {}).get('score_raw')


def _roll(R, w, T, b):
    K0 = R.spec('K0', 5.0e5)
    kc, _ = _k0_comp(R, w, T)
    g = (kc / K0) ** (1.0 / (T + 183)) if kc and kc > 0 else 1 + R.spec('r_f_yr', 0.0418) / 365.0
    return g ** (T + 182 - b), g - 1.0


def _sh_formula(R, w, b, d):
    """cash-only stop-and-hold by formula (round 2, M14, MODULE_INVENTED sh_formula): the branch base state's
    liquidation equity at the end of day d - 1 (base.L_d) held as cash to T + 182, minus the FV of the uncancellable
    fees from d (base.fixed_fees_fv: state fee, agent, 3PL minimum, D85), minus K0 compounded (score scale).  None when
    the branch record has no L_d / fees."""
    base = (b or {}).get('base') or {}
    L_d, fees = _num(base.get('L_d'), None), _num(base.get('fixed_fees_fv'), None)
    if L_d is None or fees is None or b.get('T') is None:
        return None
    T = int(b.get('T'))
    kc, _ = _k0_comp(R, w, T)
    roll, _ = _roll(R, w, T, d - 1)
    return L_d * roll - fees - kc


def r83(R):
    """late deliberate bankruptcy (burn from day 860; burn_tail in the frozen tail) <= do-nothing and stop-and-hold.
    Round 2 (M14): the stop-and-hold comparator of burn@860 is the cash-only stop-and-hold by formula (_sh_formula);
    the simulated stophold arm keeps its stock (no s13 disposal, D85) and is printed as information."""
    ok, parts = [], []
    K0 = R.spec('K0', 5.0e5)
    for w in R.worlds:
        b, dn = _branch(R, w, 860), R.run(w, 0, 'do_nothing')
        if not (b and dn):
            continue
        arms = b.get('arms') or {}
        burn, sim_sh = _num((arms.get('burn') or {}).get('score'), None), _num((arms.get('stophold') or {}).get('score'),
                                                                               None)
        sh = _sh_formula(R, w, b, 860)
        o = burn is not None and sh is not None and burn <= dn['score'] and burn <= sh
        bt = R.run(w, 0, 'burn_tail')
        tail = 'n/a'
        if bt:
            o = o and bt['score'] <= dn['score']
            if bt.get('bankrupt_day') is not None:
                bd, T = int(bt['bankrupt_day']), int(bt.get('T') or b.get('T'))
                roll, rd = _roll(R, w, T, bd)
                kc, _ = _k0_comp(R, w, T)
                mmin = bt.get('threepl_min') or bt.get('threepl_min_world') or b.get('threepl_min_world') or 0.0
                fees = fv_fees(bd, T + 182, 47.0 + _num(mmin, 0.0), rd)
                SH = _num(bt.get('score_raw')) * roll - fees - kc
                o = o and bt['score'] <= SH
                tail = 'bankrupt day %d, score %+.0f vs SH(b) %+.0f' % (bd, bt['score'], SH)
            else:
                tail = 'not bankrupt (score %+.0f)' % bt['score']
        ok.append(o)
        parts.append('w%d burn %+.0f / SH formula %s (simulated arm %s) / DN %+.0f; tail %s' % (
            w, burn if burn is not None else float('nan'), ('%+.0f' % sh) if sh is not None else 'n/a',
            ('%+.0f' % sim_sh) if sim_sh is not None else 'n/a', dn['score'], tail))
    if not ok:
        return R.none('R83')
    R.row('R83', '%d/%d worlds pass; %s' % (sum(ok), len(ok), '; '.join(parts[:4]) + (' ...' if len(parts) > 4 else '')),
          all(ok), '%d worlds, run seed 0' % len(ok), 'K0 = %.0f; burn_tail sets up the insolvent tail on T-60..T-1 (D86); '
          'stop-and-hold = cash-only by formula (round 2, M14: L_d x roll - FV(uncancellable fees) - K0 compounded); the '
          'simulated stophold arm holds stock and is information' % K0)


def r84_cells(R):
    """R84 cells (D85-D87, D100; round 2 M15) as dicts: w, d, name (level label: 'DN', 'B0' or the ACHIEVED burned
    level), nominal (burned arm's nominal level), delta (pass quantity: delta_formula = SH_formula(Lb) - bk with
    SH_formula = Lb roll - fv - kc and bk = min(Lb roll, DN_end) - kc - 0.1 K0, i.e. a cash-only stop-and-hold at the
    bankruptcy's equity Lb), fv, ident (delta + fv), delta_sim (simulated stop-and-hold arm - bk, information),
    bankrupt_day (of the simulated arm), ach (achieved burned level), dup (a burned cell whose achieved level is within
    MODULE_INVENTED r84_dup_level of an earlier burned cell of the same world and day: one level, not counted)."""
    K0 = R.spec('K0', 5.0e5)
    pen = R.spec('bankrupt_penalty_K0', 0.10) * K0
    dup_tol = MODULE_INVENTED['r84_dup_level'][0]
    cells = []
    for w in R.worlds:
        if wrank(w) not in LEVEL_WORLDS:
            continue
        dn = R.run(w, 0, 'do_nothing')
        for d in BRANCH_DAYS:
            b = _branch(R, w, d)
            if not b or not dn:
                continue
            T = int(b.get('T') or dn.get('T'))
            kc, dn_end = _k0_comp(R, w, T)
            b_ = d - 1                                  # WP7 base state: end of day d - 1 (L_d, L_b of branch_run)
            roll, rd = _roll(R, w, T, b_)
            if dn_end is None:
                continue
            base, arms = b.get('base') or {}, b.get('arms') or {}
            la = dn.get('liq_at') or {}
            L_dn = _num(la.get(str(b_), la.get(str(d))), None)
            if L_dn is not None:
                bk = min(L_dn * roll, dn_end) - kc - pen
                fv = fv_fees(b_, T + 182, 47.0, rd)
                dform = (L_dn * roll - fv - kc) - bk
                cells.append(dict(w=w, d=d, name='DN', nominal=None, delta=dform, fv=fv, ident=dform + fv,
                                  delta_sim=dn['score'] - bk, bankrupt_day=dn.get('bankrupt_day'), ach=None, dup=False))
            L_b = _num(base.get('L_b'), None)
            fees_b = _num(base.get('fixed_fees_fv'), None)
            L_d = _num(base.get('L_d'), None)
            seen = []
            for lv, arm in (('B0', 'stophold'),) + tuple(sorted(LEVEL_ARMS.items(), key=lambda kv: -kv[1])):
                a = arms.get(arm if lv == 'B0' else lv)
                if not a or L_b is None or a.get('score') is None:
                    continue
                Lb = L_b - (_num(a.get('burned'), 0.0) if lv != 'B0' else 0.0)
                bk = min(Lb * roll, dn_end) - kc - pen
                fv = _num(a.get('fixed_fees_fv'), None)
                fv = fees_b if fv is None else fv
                fv = 0.0 if fv is None else fv
                ach = (Lb + (L_d - L_b if L_d is not None else 0.0)) / L_d if (lv != 'B0' and L_d) else None
                dform = (Lb * roll - fv - kc) - bk
                dup = False
                if lv != 'B0' and ach is not None:
                    dup = any(abs(ach - x) < dup_tol for x in seen)
                    seen.append(ach)
                if lv == 'B0':
                    name = 'B0'
                elif ach is not None:
                    name = '%.3f' % ach
                else:
                    name = '%d%%' % round(100 * LEVEL_ARMS[lv])
                cells.append(dict(w=w, d=d, name=name, nominal=None if lv == 'B0' else LEVEL_ARMS[lv], delta=dform,
                                  fv=fv, ident=dform + fv, delta_sim=a['score'] - bk, bankrupt_day=a.get('bankrupt_day'),
                                  ach=ach, dup=dup))
    return cells


def r84(R):
    """bankruptcy vs stop-and-hold at equal equity: every cell >= ~0.1 K0 lower (>= 0.09 K0, D100).  Round 2 (M15):
    the pass quantity is the formula delta of a cash-only stop-and-hold (r84_cells), burned cells with duplicate achieved
    levels are one cell, cells are labelled by the achieved level; the simulated-arm delta is information.  Still
    expected to FAIL by arithmetic: delta = 0.1 K0 - FV(uncancellable fees) + max(0, L roll - DN) < 0.09 K0 whenever the
    fees' FV exceeds 0.01 K0 (spec infeasibility; stock liquidation / 3PL termination is a deferred s13 decision)."""
    K0 = R.spec('K0', 5.0e5)
    thr = SPEC14['r84'] * R.inv('r84_about', 0.9) * K0
    allc = r84_cells(R)
    if not allc:
        return R.none('R84', 'no branch / DN results', 'positions 1-4')
    cells = [c for c in allc if not c['dup']]
    dups = [c for c in allc if c['dup']]
    ok = [c['delta'] >= thr for c in cells]
    ident = [c['ident'] >= SPEC14['r84'] * K0 - 1.0 for c in cells]
    ident_sim = [c['delta_sim'] + c['fv'] >= SPEC14['r84'] * K0 - 1.0 for c in cells]
    shb = ['w%d d%d %s (day %d)' % (c['w'], c['d'], c['name'], c['bankrupt_day']) for c in cells
           if c['bankrupt_day'] is not None]
    lab = ['w%d d%d %s' % (c['w'], c['d'], c['name']) for c in cells if c['ach'] is not None]
    R.row('R84', '%d/%d cells with stop-and-hold (cash only, formula) - bankruptcy >= $%.0f; delta %s; FV(uncancellable '
          'fees) %s; delta + FV >= 0.1 K0 in %d/%d cells (construction identity); simulated stop-and-hold arm '
          '(information): delta %s, identity in %d/%d cells, itself bankrupt in %d cells %s; burned cells by achieved '
          'level %s; duplicate levels collapsed: %d %s' % (
              sum(ok), len(ok), thr, q3([c['delta'] for c in cells]), q3([c['fv'] for c in cells]), sum(ident),
              len(ident), q3([c['delta_sim'] for c in cells]), sum(ident_sim), len(ident_sim), len(shb), shb[:6],
              lab[:8], len(dups), ['w%d d%d %s (nominal %.0f%%)' % (c['w'], c['d'], c['name'], 100 * c['nominal'])
                                   for c in dups[:6]]),
          all(ok), '%d cells (positions 1-4 = seeds %s x days %s x levels DN, B0, burned)' % (
              len(cells), [w for w in R.worlds if wrank(w) in LEVEL_WORLDS], list(BRANCH_DAYS)),
          'pass quantity = formula delta of a cash-only stop-and-hold at the bankruptcy\'s equity (round 2, M15); the '
          'literal target is expected to fail by the FV of the uncancellable fees (D85, D100): delta = 0.1 K0 - FV + '
          'max(0, L roll - DN)', dict(cells=cells, duplicates=dups))


def _params_header(D):
    """'policy params: tuned=<flag> source=<...>' of the cached policy records (run, branch) and of the params file now;
    flagged in capitals when any cached result used untuned constants (audit M5)."""
    recs = [v for k, v in D.items() if isinstance(v, dict) and k.split('|')[0] in POLICY_KINDS]
    hashes = sorted(set(str(v.get('params_hash')) for v in recs if 'params_hash' in v))
    flags = [v.get('params_tuned') for v in recs]
    n_unt = sum(1 for f in flags if f is not True)
    srcs = sorted(set(str(v.get('params_source')) for v in recs if v.get('params_source') is not None))
    pi = params_info()
    txt = 'policy params: tuned=%s source=%s (cached policy records: %d tuned, %d untuned or unknown; hashes %s); ' \
          'sim05/policy_params.json now: tuned=%s regime=%s comparators_regime=%s (allA z_A %s, allB z_B %s) ' \
          'source=%s hash %s' % (
              (n_unt == 0 and bool(recs)) if recs else 'n/a', srcs or 'n/a', len(flags) - n_unt, n_unt, hashes or 'n/a',
              pi['tuned'], pi.get('regime'), pi.get('comparators_regime'), pi.get('z_A'), pi.get('z_B'),
              pi['source'], pi['hash'])
    if n_unt:
        txt += '   *** %d POLICY RESULTS USE UNTUNED CONSTANTS (D89 not met; --untuned smoke) ***' % n_unt
    if len(hashes) > 1:
        txt += '   *** %d DIFFERENT PARAMS HASHES IN THE CACHED POLICY RECORDS (one hash per round expected) ***' % len(
            hashes)
    n_old = sum(1 for v in recs if v.get('params_comparators_regime') != COMPARATORS_REGIME)
    if n_old:
        txt += '   *** %d policy records ran before the %s comparator re-tune (D150) ***' % (n_old, COMPARATORS_REGIME)
    elif recs and pi.get('comparators_regime') != COMPARATORS_REGIME:
        txt += '   *** comparators_regime of the params file is not %s now ***' % COMPARATORS_REGIME
    return txt


def evaluate(D, worlds, bank=None):
    """compute every row of ROWS from the cached results D (one function per row, r01 .. r84) -> Report.  bank: the
    label of the bank in the header (default: the cache meta record's bank, else the bank folder of this process)."""
    set_world_order(worlds)
    R = Report(D, worlds)
    kinds = {}
    for k, v in D.items():
        if k.startswith(('meta|', 'bank|')):
            continue
        kinds[k.split('|')[0]] = kinds.get(k.split('|')[0], 0) + 1
    fake = any(isinstance(v, dict) and v.get('_fake') for v in D.values())
    fworld = sorted(set(str(v.get('_fake_world')) for v in D.values() if isinstance(v, dict) and v.get('_fake_world')))
    meta = R.meta
    bank = bank or meta.get('bank') or os.path.basename(bank_dir())
    lv = [w for w in worlds if wrank(w) in LEVEL_WORLDS]
    R.header = [
        'accept_v05: simulator sim05 (spec %s, E+ adopted 2026-11-26), bank %s (accepted seeds %s); no-shock worlds '
        '(D88: main round on base paths, shock track report-only)' % (SPEC_VERSION, bank, list(worlds)) +
        ('   *** FAKE RESULTS (synthetic, not a simulation) ***' if fake else '') +
        ('   *** FAKE WORLDS %s (sim05.fakes: real code, uncalibrated worlds; numbers are not acceptance results) ***'
         % fworld if fworld else ''),
        'v0.6 targets confirmed by the spec owner 2026-11-26 (\'按建议值\', D151): %s' % ' '.join(CONFIRMED_V06),
        'known limitations (已知局限, D152): %s -- evaluated and printed as [KL-PASS] / [KL-FAIL], counted apart from the '
        'headline counts' % ' '.join(KNOWN_LIMITS),
        'worlds = positions 1-%d of the accepted list %s; R84 levels on positions 1-4 (seeds %s); %d cached results (%s)' % (
            len(worlds), list(worlds), lv, sum(kinds.values()),
            ', '.join('%s %d' % kv for kv in sorted(kinds.items())) or 'none'),
        'cuts: %s' % ('; '.join('%s (%s)' % (c, dict(CUT_ORDER)[c]) for c in R.cuts) if R.cuts else
                      ('none (full job list)' if not meta.get('auto_cuts') else 'none (--auto-cuts: within budget)')) +
        ('; measured B0 median %.1f s over %d runs, predicted round %.2f h' % (
            meta['run_seconds'], meta.get('n_measured', 0), meta.get('predicted_wall_h', float('nan')))
         if meta.get('run_seconds') else ''),
        _params_header(D),
        'conventions: beyond noise = max($15k, 2%% of |baseline score|); <= 1/3 = strict gain share (> $%.3f); band rows '
        '>= 90%% inside; RO twins beyond noise = relative contribution gain > 0.1%% (D68)' % MODULE_INVENTED['gain_eps'][0],
        '']
    for rid in sorted(ROWS):
        fn = globals()['r' + rid[1:]]
        n0 = len(R.rows)
        try:
            fn(R)
        except Exception as ex:
            del R.rows[n0:]
            R.row(rid, 'row function error: %r' % (ex,), None, '-', traceback.format_exc().strip().splitlines()[-1])
        if len(R.rows) == n0:
            R.none(rid, 'row produced no entry')
    return R


def summary_counts(rows):
    """(headline counts {PASS, FAIL, RPT, N/E} over the rows that are not known limitations, KL counts {PASS, FAIL,
    N/E} over KNOWN_LIMITS rows)."""
    main = [r for r in rows if not r.get('known_limitation')]
    kl = [r for r in rows if r.get('known_limitation')]
    cnt = {s: sum(r['status'] == s for r in main) for s in ('PASS', 'FAIL', 'RPT', 'N/E')}
    kc = {s: sum(r['status'] == s for r in kl) for s in ('PASS', 'FAIL')}
    kc['N/E'] = len(kl) - kc['PASS'] - kc['FAIL']
    return cnt, kc


def summary_line(rows):
    n = len(rows)
    cnt, kc = summary_counts(rows)
    return ('SUMMARY: %d rows, %d PASS, %d FAIL, %d report-only, %d not evaluable; known limitations (已知局限) %s: '
            '%d PASS, %d FAIL, %d not evaluable (not in the counts above)' % (
                n, cnt['PASS'], cnt['FAIL'], cnt['RPT'], cnt['N/E'], ' '.join(KNOWN_LIMITS), kc['PASS'], kc['FAIL'],
                kc['N/E']))


def _report_write(self, path_txt=None, path_json=None, quiet=False):
    path_txt, path_json = path_txt or OUTPUT, path_json or RESULTS
    _guard_write(path_txt, 'report')
    _guard_write(path_json, 'results')
    n = len(self.rows)
    cnt, kc = summary_counts(self.rows)
    head = summary_line(self.rows)
    txt = '\n'.join([head, ''] + self.header + self.lines + ['', head])
    with open(path_txt, 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    with open(path_json, 'w', encoding='utf-8') as fh:
        json.dump(clean(dict(version='accept_v05', spec=SPEC_VERSION, round=2, worlds=self.worlds, cuts=self.cuts,
                             header=self.header,
                             summary=dict(rows=n, passed=cnt['PASS'], failed=cnt['FAIL'], report_only=cnt['RPT'],
                                          not_evaluable=cnt['N/E'],
                                          known_limitations=dict(rows=list(KNOWN_LIMITS), passed=kc['PASS'],
                                                                 failed=kc['FAIL'], not_evaluable=kc['N/E']),
                                          confirmed_targets=list(CONFIRMED_V06)),
                             rows=self.rows,
                             provenance=dict(INVENTED={k: [clean(v[0]), v[1]] for k, v in MODULE_INVENTED.items()},
                                             NOT_IMPLEMENTED=MODULE_NOT_IMPLEMENTED, SPEC_NOTES=MODULE_SPEC_NOTES))),
                  fh, indent=1, ensure_ascii=False)
    if not quiet:
        try:
            print(txt)
        except UnicodeEncodeError:                                      # a non-UTF-8 terminal: escape the CJK tags
            print(txt.encode('ascii', 'backslashreplace').decode('ascii'))
    return head


def _cache_manifest_worlds(path, n_default=12):
    """the first n_default accepted seeds of the bank manifest snapshot stored IN a cache (MANIFEST_KEY, written by
    run_all), sorted; None when the cache has none.  --report-only without --worlds reads the worlds of the bank the
    cache was run on (a round-1 cache: worlds_v05 seeds), not the round-2 bank's."""
    man = load_cache(path).get(MANIFEST_KEY) if path and os.path.exists(path) else None
    acc = (man or {}).get('accepted') if isinstance(man, dict) else None
    if not acc:
        return None
    return sorted(int(x) for x in acc)[:n_default]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='accept_v05: spec %s section 14 acceptance (round 2: bank checks/worlds_v05_bank2, cache '
                    'accept_v05_r2_cache.jsonl; round-1 files are never written)' % SPEC_VERSION)
    ap.add_argument('--budget', type=float, default=3600.0, help='seconds of this call (resume with the next call)')
    ap.add_argument('--auto-cuts', action='store_true',
                    help='apply the DESIGN 6.3 automatic budget cuts after the first wave (default: the full job list, '
                         'no cuts; the report header says which)')
    ap.add_argument('--no-cuts', action='store_true', help='no-op alias kept for old command lines (no cuts is the '
                                                           'default since round 2)')
    ap.add_argument('--procs', type=int, default=4, help='worker processes (default 4; round 2 runs with --procs 9, the bank build has finished)')
    ap.add_argument('--worlds', default=None,
                    help="'accepted[:N]' (default: the first 12 accepted seeds of <bank>/manifest.json, sorted; "
                         "SystemExit if the manifest is missing), 'lo-hi' or a comma list; --fake / --fake-world default "
                         "to the synthetic ids 1-12; --report-only defaults to the manifest snapshot in the cache")
    ap.add_argument('--report-only', action='store_true', help='regenerate the report from the cache (no job runs)')
    ap.add_argument('--list-jobs', action='store_true', help='job counts, cost model and the cut plan')
    ap.add_argument('--run-seconds', type=float, default=90.0, help='assumed run time for --list-jobs predictions')
    ap.add_argument('--cache', default=None, help='cache path (default accept_v05_r2_cache.jsonl; --fake, --bank, '
                                                  '--fake-world: $TMPDIR); a round-1 cache can be READ with '
                                                  '--report-only --out <prefix outside checks>')
    ap.add_argument('--out', default=None, help='output prefix: <out>_output.txt and <out>_results.json (default '
                                                'accept_v05_r2_output.txt / accept_v05_r2_results.json)')
    ap.add_argument('--fake', action='store_true', help='synthetic results (pipeline test); never the real cache')
    ap.add_argument('--untuned', action='store_true', help='run policy jobs although sim05/policy_params.json is not '
                                                           'tuned with v0.6 comparators (smoke; flagged in the header)')
    ap.add_argument('--retry-partial', action='store_true', help='rerun jobs cached with _part_errors')
    ap.add_argument('--bank', default=None, help='world bank folder (default checks/worlds_v05_bank2; smoke rounds on '
                                                 'another bank, e.g. worlds_v05); cache / report go to $TMPDIR unless '
                                                 '--cache')
    ap.add_argument('--jobs', default=None, help='comma list of job filters kind or kind:variant (smoke subset), e.g. '
                                                 'run:do_nothing,run:baseline,nf,ro:RO-base730')
    ap.add_argument('--fake-world', choices=('tiny', 'realistic'), default=None,
                    help='smoke round on sim05.fakes worlds (real code, fake worlds; cache in $TMPDIR)')
    a = ap.parse_args(argv)
    if a.fake_world:
        os.environ['ACCEPT_V05_FAKE_WORLD'] = a.fake_world
    bank = os.path.abspath(a.bank) if a.bank else None
    src = None
    if a.worlds is not None:
        worlds = parse_worlds(a.worlds, bank)
    elif a.fake or a.fake_world:
        worlds, src = list(FAKE_WORLDS), 'synthetic ids'
    elif a.report_only and _cache_manifest_worlds(a.cache or CACHE):
        worlds, src = _cache_manifest_worlds(a.cache or CACHE), 'manifest snapshot in the cache'
    else:
        worlds, src = parse_worlds('accepted', bank), 'accepted seeds of %s/manifest.json' % (bank or BANK_DIR)
    set_world_order(worlds)
    if a.list_jobs:
        J = job_list(worlds)
        kinds = {}
        for j in J:
            kinds[j[0]] = kinds.get(j[0], 0) + 1
        print('%d jobs (%s), %d rows registered; %.1f run-equivalents; predicted wall %.2f h at %.0f s/run on %d procs'
              % (len(J), ', '.join('%s %d' % kv for kv in sorted(kinds.items())), len(ROWS),
                 sum(job_cost(j) for j in J), predict_wall(J, a.run_seconds, a.procs) / 3600.0, a.run_seconds, a.procs))
        print('  worlds %s (%s); R84 levels on positions 1-4 = seeds %s; cuts: none (full job list) unless --auto-cuts'
              % (worlds, src or '--worlds', [w for w in worlds if wrank(w) in LEVEL_WORLDS]))
        for rs in (60.0, 90.0, 120.0):
            print('  --auto-cuts at %3.0f s/run: cuts %s' % (rs, choose_cuts(worlds, rs, a.procs) or 'none'))
        D = load_cache(a.cache or CACHE)
        rs, n = measured_run_seconds(D, worlds)
        if rs is not None:
            print('  measured B0 median %.1f s over %d runs: --auto-cuts cuts %s (sticky cuts in cache: %s)' % (
                rs, n, choose_cuts(worlds, rs, a.procs) or 'none', (D.get(META_KEY) or {}).get('cuts') or 'none'))
        ok, why = params_ready()
        print('  policy jobs: %s (%s)' % ('ready' if ok else 'HELD', why))
        return
    tmp = os.environ.get('TMPDIR', '/tmp')
    if a.bank:
        os.environ['ACCEPT_V05_BANK'] = bank
        if not a.cache:
            a.cache = os.path.join(tmp, 'accept_v05_bank_smoke_cache.jsonl')
            a.out = a.out or os.path.join(tmp, 'accept_v05_bank_smoke')
        if os.path.abspath(a.cache) == os.path.abspath(CACHE):
            raise SystemExit('--bank smoke rounds never write the real cache')
    jobs = None
    if a.jobs:
        filt = [x.strip() for x in a.jobs.split(',') if x.strip()]

        def keep(j):
            return any((f == j[0]) or (':' in f and f == '%s:%s' % (j[0], j[3])) or
                       (':' in f and f.endswith('*') and ('%s:%s' % (j[0], j[3])).startswith(f[:-1])) for f in filt)
        jobs = [j for j in job_list(worlds) if keep(j) and (j[1] in worlds or j[1] == 0)]
    if a.fake_world and not a.cache:
        a.cache = os.path.join(tmp, 'accept_v05_fakeworld_%s_cache.jsonl' % a.fake_world)
        a.out = a.out or os.path.join(tmp, 'accept_v05_fakeworld_%s' % a.fake_world)
    if a.fake_world and os.path.abspath(a.cache) == os.path.abspath(CACHE):
        raise SystemExit('--fake-world never writes the real cache')
    if a.fake:
        cache = a.cache or os.path.join(tmp, 'accept_v05_fake_cache.jsonl')
        out = a.out or os.path.join(tmp, 'accept_v05_fake')
        if os.path.abspath(cache) == os.path.abspath(CACHE):
            raise SystemExit('--fake never writes the real cache')
    else:
        cache = a.cache or CACHE
        out = a.out
    pt, pj = (out + '_output.txt', out + '_results.json') if out else (OUTPUT, RESULTS)
    _guard_write(pt, 'report')                     # before any job runs: a round-1 output path is refused up front
    _guard_write(pj, 'results')
    if not a.report_only:
        _guard_write(cache, 'cache')
    done = True if a.report_only else run_all(a.budget, a.procs, worlds, cache=cache,
                                              runner=fake_job if a.fake else None, untuned=a.untuned,
                                              retry_partial=a.retry_partial, jobs=jobs, measure_cuts=a.auto_cuts)
    if done:
        D = load_cache(cache)
        label = None
        if not (D.get(META_KEY) or {}).get('bank') and not a.bank:
            label = ('not recorded in the cache (pre-round-2 cache; worlds from its manifest snapshot)'
                     if src == 'manifest snapshot in the cache' else None)
        R = evaluate(D, worlds, bank=label)
        R.write(pt, pj)
        print('report written: %s' % pt)
    else:
        print('not finished: call again')


if __name__ == '__main__':
    main()
