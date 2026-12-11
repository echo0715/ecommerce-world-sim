"""sim05.calibrate -- s11.3 solve loop and post-convergence steps (owner WP5).  Algorithm: DESIGN.md section 3.2.
Interfaces frozen (rev 2).

Per category, round r = 1..10: steady_state -> warm_up (days -91..-1, rivals only, expected values) -> measure (warm-end
state, regular prices, deal 0, pref = P, season 1; D6) -> stop if all targets within tolerance, else block_B, block_C,
block_D on the frozen warm-end state.  Not converged after 10 rounds -> world discarded (diag lists target and error).
Post-convergence: solve_templates (s11.1 step 8), solve_c0 (step 5; c0 <= 0 on a rival item swaps it and re-enters the
loop), suppliers.generate_pools, solve_passthrough (secant, <= 4 evaluations), backcast_params, warm history, cost_base,
freeze world.warm.

All perturbation solves use demand.EngineOptions batch axes (dv, avail, q_override, a_org / a_aw, paid, state overrides,
extra_items) on ONE MarketState -- never one MarketState copy per perturbation (critique 4).  The only exception is the
analytic steady state of the own-budget perturbations (e_LR, D57): each perturbed row is its own fixed point (Zd, G,
reviews and the customer grid of every shop move), solved by the same WP4 pipeline from a warm start.

Ports from sim_v04 World: _inner/_solve_level/_E_items (1474-1556), _gruen/_solve_sigmas (1558-1773), _beta_resp/
_solve_betas (1776-1849), _promo/_solve_deal/_dip/_solve_loss (1851-1934), _ads_*/_block_C/_block_D (1936-2160),
_repeat_setup (1356-1403).

Every engine call goes through the adapter functions of section 1 (_eng, _ss_eval, _own_el, ...) so that a contract
mismatch with WP2 / WP4 is fixed in one place.  calibrate mutates cw.items.alpha / delta, cw.shops.u_s and cw.params
between engine calls; the engine must read them live (cross-package contract, see MODULE_SPEC_NOTES).
"""
import copy
import json
import math
import os
import time

import numpy as np
from scipy.special import ndtr as _ndtr

from . import common as C
from . import state as S
from .constants import CATS, SPEC, INVENTED, DELTA_Z_DAY
from . import demand, ads, rivals, logistics, suppliers, wholesale
from . import paths as paths_mod

MODULE_INVENTED = {
    'level_fd': (0.01, 'utility step of the d_level finite difference for d logit(conv) / d d_level (s3 gives no step)'),
    'u_fd': (0.01, 'utility step of the block-D derivative d ln Rev_new / d u_s (D65 gives no step)'),
    'len_fd': (0.01, 'leniency step of the d contribution / d leniency finite difference (s6 rho_pol stationarity)'),
    'alpha_conv_gate': (0.1, 'solve_alpha_level: alpha is updated only while conv is within 10 % of its target '
                             '(level-only Newton steps before, as v0.4 solved the level first)'),
    'tol_conv_inner': (1e-7, 'relative tolerance of conv inside solve_alpha_level (v0.4 solved the logit to 1e-10)'),
    'engine_chunk': (48, 'batch rows per demand.expected_category call (memory bound; results are row-independent)'),
    'beta0_templates_per_sub': (8, 's3 beta_0: 5-vs-0-review ratio median over the first 8 offered reserve templates per '
                                   'subcategory in platform list order (stratified sample instead of all ~860)'),
    'beta0_arms': ((5, 0), 's3: nrev365 = nrev_total = 5 vs 0 for the template; rating = host median in both arms'),
    'template_tol': (1e-5, 's11.1 step 8: relative tolerance of the template elasticity E_j in the calibration state'),
    'template_max_iter': (40, 's11.1 step 8: safeguarded-secant iterations per batch of templates'),
    'ss_max_iter': (150, 'analytic steady state: maximum fixed-point iterations'),
    'ss_resort_iters': (12, 'analytic steady state: display order re-sorted by expected units in the first 12 iterations'),
    'ss_ds_iters': (12, 'analytic steady state (integration fix): plain damped steps in the first 12 iterations, Anderson '
                        'acceleration afterwards'),
    'ss_iter_mult_ctrl': (4, 'analytic steady state with DS budgets and / or the size control: iteration cap 4 x '
                             'ss_max_iter'),
    'ss_tol_ctrl': (1e-5, 'analytic steady state with DS budgets and / or the size control: max |d ln x| tolerance (the '
                          'Anderson iteration of the controlled map stalls at ~1e-5; the steady state is the warm-up '
                          'start and the base of the defect ratios, both far less sensitive than the 1 % tolerances)'),
    'ss_bid_tol': (1e-9, 'ln-bid tolerance of ads.solve_rival_bids inside the steady state (its default 1e-4 left ~1e-4 '
                         'noise in G between iterations, so the +-1 % own-budget rows never reached elr_tol)'),
    'ss_u_gain': (0.5, 'round-1 steady state: u_s step = 0.5 l1 x log share error per fixed-point iteration'),
    'ss_bid_newton': (4, 'D35 rev 3: joint rival-bid Newton iterations per steady-state evaluation (warm-started from the '
                         'previous evaluation; the outer fixed point converges the bids with the state)'),
    'ss_anderson': (5, 'depth of the Anderson acceleration of the steady-state fixed point'),
    'ss_damp': (INVENTED['state_damp'], 'v04 state_damp: damping of the log state in the steady-state fixed point'),
    'ss_tol': (INVENTED['tol_state'], 'v04 tol_state: max |d ln x| of the steady state'),
    'elr_tol': (1e-8, 'steady state of the +-1 % own-budget rows: max |d ln x| (the +-1 % response is ~1e-4)'),
    'elr_skip_nonconv': (True, 'D106: no +-1 % rows around an a_max trial whose controlled base did not converge (e_LR = '
                               'nan, the trial counts as failed: rows around a non-fixed point measure nothing)'),
    'elr_plain_iters': (0, 'D120: the +-1 % rows (fixed budgets, no re-sort, started at the converged '
                           'base) use Anderson from the first step (ss_ds_iters = 12 plain steps were meant for the DS '
                           'budget / display phase); same fixed point, |d e_LR| <= 3e-8 on world 1'),
    'newton_u_clip': (0.5, 'block D: max |du_s| per round 0.5 (safeguard of the D65 Newton step)'),
    'ss_u_gain_pin': (1.0, 'D107: u_s step = 1.0 l1 x (log revenue error - mean log error) per iteration of the pinned '
                           'controlled steady state (frozen-state Newton; Anderson mixing on top)'),
    'ss_track_theta': (True, 'D115 (verified variant): every round\'s controlled steady state also tracks theta_ref_shop '
                             '(acceptance 0.5 at the steady state as at the measurement); with the measurement-only sync '
                             'Rev stalled at 1.07-1.09 % on world 1 toys in rounds 8-9'),
    'sigma_b_search_max': (0.85, 'open problem 1 (W1): upper bound of sigma_b (and sigma) in the Gruen search (v0.4 '
                                 'sigma_b_max 0.95 stays the hard bound): at sigma_b >= 0.9 (l2 <= 0.1) world 1 '
                                 'accessories had overflowing steady states, a sign-flipped beta_r and a 5-vs-0 ratio of '
                                 '1e52; own 45 % was reached at 0.79 there and at 0.74-0.8 on world 2'),
    'review_gain_max': (0.6, 'D128 (round 5): stable region of the Gruen search -- a trial (sigma, sigma_b) whose predicted '
                             'review-loop gain g = beta_n / (1 - sigma_b) after solve_betas (g x e_nrev target / e_nrev '
                             'at the trial) exceeds 0.6 is outside it.  Within a (shop, sub) cell nrev365 ~ units, so '
                             'ln(w_j / w_k) (1 - g) = (v_j - v_k) / l2 without reviews: g >= 1 has no interior steady '
                             'state, and g rises with the concentration that solve_betas answers.  Evidence (fixed '
                             'sigma = sigma_b runs, worlds 2 toys / 5 apparel / 6 toys): stable fixed points at g 0.50-0.68 '
                             '(own 0.40-0.43); runs that lost the fixed point passed g 0.66-0.86 and ended at g 1.0-1.9, '
                             'within-cell share 0.89-1.0, own 0.11-0.25; 2026-11-25 bank: converged categories g 0.30-0.71, '
                             'collapsed ones 0.90-2.1'),
    'd128_own_floor': (0.05, 'D128 rev 1 (round-5 review P2): an own_unreachable category counts Gruen as met only while '
                             'the measured own gap |own - 45 %| is within 0.05, the +-5-point band of the s14 R09 row; a '
                             'larger gap is not the s4 fallback ("先保证本店 45%" fails) and stays unmet (s11.3: the '
                             'category goes on to 10 rounds and the world is discarded with cause gruen).  Without a '
                             'floor a category converged with own 0.042 (round-5 test build v2_partial, world 4 '
                             'accessories)'),
    'sigma_trust': (1.5,'open problem 1 (W1): per-round trust region of the Gruen search, l2 in [l2_entry / 1.5, '
                         'l2_entry x 1.5]'),
    'alpha_hold_size': (True, 'D127 (W1): solve_alpha_level holds every rival\'s revenue at its entry value (measured u_s '
                              'Newton step per iteration); without it block B moved the shop sizes of world 1 '
                              'accessories from [0.97, 0.98, 0.99, 0.99] x target to [2.2, 0.23, 0.37, 0.24] and E_j was '
                              'fitted at those sizes (next warm end: median E error 16 %, p90 60 %)'),
    'alpha_hold_gain': (0.7, 'D127 (W1): damping of the size-hold step (x l1 x relative log revenue error)'),
    'b_reject_E': (0.25, 'D110: block B is discarded for the round when the final alpha / conv solve leaves a max relative '
                         'E_j error >= 25 % (diverged run)'),
    'b_offset': (False, 'D111: residual offsets of the single-item promotion dummy (abs, clipped +-0.02) and dip (log, '
                        'clipped +-0.1) targets of the frozen solves, updated only in rounds where E, conv and Rev meet '
                        'tolerance; off unless the deal / dip targets keep a persistent bias after D115 (see '
                        'MODULE_SPEC_NOTES)'),
    'rep0': (0.35, 's1 example value: starting repeat share of rival revenue before the first steady state'),
    'start_values': (dict(sigma=0.5, sigma_b=0.7, beta_rn_ratio=0.24, beta_0=0.5, beta_deal=0.5, lambda_loss=0.0,
                          beta_len=0.1, rho_pol=0.3, a_max=0.2, kappa_org_med=0.10, d_level=-4.0),
                     'starting values only (calibrate docstring; v04 ratios for beta_r / beta_n, v04 rho_pol0, '
                     'beta_len, lambda_loss)'),
    'alpha_start': ('E (1 - sigma)', 'Lerner start: E_shop ~ alpha (P/pbar) / l1 for small shares'),
    'star_model_rival': ('tickets answered; late parcels late by late_mean days (min(10, .)/3 in the satisfaction)',
                         's6 satisfaction for rivals: the spec gives no rival service process (D32 gives on-time 0.92 '
                         'and late mean 2.5)'),
    'review_history': ('Poisson counts by inverse CDF (world-keyed uniforms, Purpose.RIVAL_REVIEW, day -92), ages '
                       'uniform in the window, stars by inverse CDF of the item star pmf',
                       's8 "评论历史...各自在区间里均匀抽天龄"; the count distribution is not given'),
    'c_residual': (True, 'D122: block C solves mu_bid, psi and kappa_org_med in residual form against the measured warm '
                         'end (frozen-state CPC / G / share_org corrected by the warm / frozen ratio of the round)'),
    'c_residual_clip': (3.0, 'D122: the warm / frozen factor of one round is clipped to [1/3, 3]'),
    'E_residual': (False, 'D133 (round 5; implemented, NOT USED -- the three test categories did not converge with it '
                          'either): block B fits E_j on the frozen state against E_j x f_j, f_j updated from the '
                         'measured warm-end E_j (f_j <- f_j E_j / E_warm,j) in rounds whose max E_j error is below '
                         'E_resid_gate; the frozen state does not carry the next steady state\'s concentration, display '
                         'order and integer review counts, so the max E_j error stalled at 1-4 % (worlds 3 / 4 apparel, '
                         '1 accessories with sigma fixed: 0.038 in rounds 5-7 with alpha unchanged, 903 / 8 apparel of '
                         'the 2026-11-25 bank)'),
    'E_resid_gate': (0.1, 'D133: the residual factors are updated only when the measured max E_j error is < 10 %'),
    'E_resid_step': (1.03, 'D133: per-round change of a residual factor clipped to [1/1.03, 1.03]'),
    'E_resid_clip': (1.1, 'D133: residual factors clipped to [1/1.1, 1.1]'),
    'kappa_damp': (0.5, 'D129 (round 5): when the warm-end share_org error changed sign since the previous round, the '
                        'ln kappa_org_med step of block C (v) is halved (residual-form overshoot: world 903 apparel '
                        'alternated kappa 0.56 / 0.35 and share_org errors -0.2 / +0.2 for 10 rounds)'),
    'b_partial_keep': (True, 'D130 (round 5): a block B discarded by the D110 last resort keeps the state after its '
                             'FIRST alpha_level solve (alpha, u_s, d_level; sigmas and betas at the round start) when '
                             'that solve is within b_reject_E or improved on the round\'s measured E error, and runs '
                             'deal / loss / returns / a_rate on it; the full discard repeated the same round (worlds '
                             '904 toys rounds 3-10, 4 accessories 5-10, 902 apparel 3-10: identical measurements)'),
    'a_max_tol': (1e-3, 'block C (iv): relative tolerance of the own e_LR secant (target tolerance 1 %)'),
    'a_max_bracket': ((1e-6, 1.0), 's2 / D57: a_max root searched in (0, 1]'),
    'a_max_grid': ((0.01, 0.1, 1.0), 'D106: coarse ln-grid of the own-e_LR scan of block C (iv) on the controlled '
                                     'base; a sign change is refined by the ln-a secant, otherwise the grid point with the '
                                     'smallest |ln(e_LR / target)| is kept (awareness block infeasible, R17)'),
    'a_max_fallback_min': (0.1, 'D106 rev (round 5): the infeasible-e_LR fallback keeps the closest grid point among a_max '
                                '>= 0.1 (e_LR counts as met there anyway).  At a_max = 0.01 the awareness channel is off, '
                                'per-shop consideration ~0.01-0.025 (world 904 toys), a large rival reaches its revenue '
                                'only with P(buy | considered) ~0.4 and its shop-wide E_j is compressed by (1 - P(buy)): '
                                'all in-window items of that shop at 0.53-0.62 x E target, alpha_level diverged; 3 of the '
                                '4 a_max = 0.01 categories of the 2026-11-25 bank failed on E_j (904 toys 1.96, 902 apparel '
                                '1.08, 5 accessories 0.026), none of the a_max >= 0.1 ones did for this reason'),
    'a_max_fallback_max': (0.2, 'D106 rev 2 (round 5): ... and among a_max <= 0.2 (the start value).  Without a root a_max '
                                'is not identified by e_LR (grid points 2-13 % apart in e_LR, the target 8-20 x below '
                                'them, e_LR counts as met anyway); at a_max = 1 the round-5 test builds converged in 1 of '
                                '6 categories (own share 0.04-0.29 at the closest point, E_j and the B targets '
                                'oscillating), at a_max 0.1 / 0.2 in 12 of 12'),
    'a_max_rescan_gap': (1.5, 'D106: when an earlier round found e_LR(a_max) farther than a factor 1.5 from the '
                              'target at every grid point, later rounds keep a_max (one own-e_LR evaluation)'),
    'elr_ctl_track': (('u', 'level', 'kappa', 'psi'), 'D105: the base of every own-e_LR trial is the CONTROLLED '
                      'steady state at that a_max (u_s, d_level, M, kappa_org_med, psi follow Rev_s, conv, share_org, '
                      's_aw); the uncontrolled base of rev 2 collapses to one rival at non-calibrated parameters'),
    'a_max_evals': (10, 'block C (iv): at most 10 own-e_LR evaluations per round (each is a controlled steady state plus '
                        '2R perturbed ones, 2-5 s; the unbounded search took 100-180 s per category and round on world 1 '
                        'and e_LR(a_max) is not monotone there, see MODULE_SPEC_NOTES)'),
    'defect_clip': ((0.67, 1.5), 'per-round steady-state / warm-end defect ratios are clipped to [0.67, 1.5] and skipped '
                                 'when the round\'s steady state did not converge (otherwise they compounded: conv defect '
                                 '0.89 -> 0.06 in 6 rounds on world 1)'),
    'kappa_bracket': ((1e-4, 0.66), 's2: kappa_org_med root bracket (1.5 kappa <= 1)'),
    'mu_tol': (1e-3, 'block C (i): |ln(CPC / target)| tolerance of the mu_bid secant (target tolerance 1 %; the rival '
                     'bid solver itself is accurate to ~1e-4)'),
    'mu_newton_iter': (20, 'block C (i): secant evaluations on mu_bid (ln CPC is ~linear in mu)'),
    'secant_max': (16, 'scalar secant / bisection evaluations of beta_deal, lambda_loss, beta_len, beta_0, kappa, a_max'),
    'passthrough_cost_lag': (0, 's8 closed form: days between the tariff step and the first cost change (monthly '
                                'c_D, D16); v04 used 75'),
    'passthrough_days': (365, 's8 / DESIGN 3.2 step 8: one-year tariff twin; regular totals compared on its last day'),
    'passthrough_rel_tol': (0.02, 'DESIGN 3.2 step 8: secant target rel < 2 %'),
    'passthrough_shock': ({'series': 'tariff_extra', 'day': 0, 'add': 0.20}, 's8: +20-point tariff on every HTS line'),
    'dip_tol': (1e-3, 'D55: relative tolerance of the lambda_loss secant on the dip ratio (target tolerance is 1 %)'),
    'r72_n': ((1, 2, 4, 8, 12, 16, 24, 32, 48), 'R72 curve: n inserted reserve templates per subcategory'),
    'gruen_iter': ((10, 12), 'v04 max_gruen_iter_broyden 10; secant evaluations per 1-d Gruen search 12 (v04 25)'),
    'tol_alpha_search': (1e-3, 'inner alpha / level tolerance while sigma, sigma_b are searched (full tol_alpha at the '
                               'reported point)'),
    'gruen_population': ('all', 'D112: Gruen destinations over new shoppers AND returning customers (s4 second rule; '
                                "'new' / 'rep' for diagnostics)"),
    'c0_check_from_round': (2, 'D114: provisional rival c0 check (and swap) from loop round 2 on'),
    'c0_reentries': (3, 'D114: post-convergence swap + loop re-entries before the world is discarded (c0_rival)'),
}
MODULE_NOT_IMPLEMENTED = [
    's6 expected stars of rivals (steady state): E[min(late days, 10)] is approximated by min(late_mean, 10).',
    's3 beta_0: the 5-vs-0 ratio median is taken over a stratified template sample (MODULE_INVENTED '
    'beta0_templates_per_sub), not every template.',
    's8 pass-through: rho_cp and rho_a are per SHOP (state.ShopStatic), the revenue-weighted mean of the per-item closed '
    'forms; the spec defines the closed form per item.',
]
MODULE_SPEC_NOTES = [
    's11.3 / s1: Rev_s and new-customer revenue are measured per M arrivals (365 x revenue x M / expected arrivals of '
    'the day), the spec\'s "到客和收入按当天的季节指数和大促日乘数折成全年平均再比"; with season = 1 the factor is X^eta Z (1 + g)^(t/365) of day '
    '-1 and is recorded in diag.',
    'D57 e_LR: "others fixed" is read as the other shops\' BUDGETS fixed; every rival\'s bid is re-solved jointly as '
    'the lowest spending bid (D35 rev 3) at each steady-state iteration, so the own elasticity includes the auction '
    "response of the others' bids; all carry-over channels (repeat, G, Zd, reviews) are free (D57 clarification).",
    'D65 / DESIGN 3.2 D (finding): on the WP5 reference engine with a rival repeat share of ~0.55 the rev-1 size update '
    '(Newton on total revenue, frozen derivative) does NOT diverge as DESIGN states; it plateaus at ~0.4 % share error, '
    'because repeat acceptance min(1, theta_t / 2 theta_ref) responds to u_s in the frozen state, so the frozen '
    'total-revenue derivative is not (1 - rep) x the long-run one.  D65 converges to 1e-7 in 6 rounds (test).',
    "D65: block D is the frozen-state Newton of the design; the long-run response enters through the next round's "
    'controlled steady state (u_s on the long-run new-revenue shares with the warm-end defect correction).',
    'Steady-state solver (integration rev): the Anderson fixed-point vector carries the log state, the controlled '
    "parameters (u_s, d_level, ln M) and the ln DS budgets of the rivals; the rival bids are solved for the vector's "
    "budgets at every evaluation to 1e-9 in ln bid.  The WP5 iteration re-solved the bids from the iterate's own "
    'revenue (tolerance 1e-4) and moved the control parameters outside the mixed vector: on world 1 (toys) the '
    'controlled steady state ran into a 20-iteration limit cycle (max |d ln x| 0.74 after 150 iterations) and the +-1 % '
    'own-budget rows never reached elr_tol, so every steady state ran to its iteration cap.',
    'D57 / R67: the marginal ad return of a rival = d(steady-state contribution before ads) / d(ad spend) over the same '
    '+-1 % own-budget rows.',
    's11.1 step 8: template calibration state -- each (template, host) pair is its own instance in a batch row; one row '
    'packs pairs of different subcategories (they do not interact: new shoppers and repeat occasions choose within k); '
    "the shop-wide +-1 % price change perturbs the host's items of k(j) and j (the host's other subcategories do not "
    "move j's units).  Host weights = the host shop's expected visits (到客数) at the frozen state; units_ref and "
    'theta_ref are the same weighted means.',
    "s11.1 step 8 / D48: rival items outside their shop's K_vis window get the template method with dv = -u_owner (the "
    'calibration state has u_s = 0).',
    's3 lift_len: revenue-weighted mean over rivals of ln(units_s(len = 1) / units_s(len = 0)) (v0.4 used the ln '
    'ratio).',
    'D55 dip: sum over single-item weeks of the 56-day post-promotion dip / sum of the promotion gains; lambda_loss is '
    'applied per item as min(lambda_loss, 0.74 alpha_j); if the target is not reachable at lambda_loss = 0.74 max alpha '
    'the cap binds and the target counts as met (v0.4 rule), recorded in diag.',
    'D55: the deal and loss terms of the promotion weeks are added through EngineOptions.dv with deal_off = True; the '
    'pref recursion of s3 (w_ref = (1 - rho_ref) min(1, units[t-1] / units_ref), 1.3 cap) and deal_days_90 are iterated '
    'here (port of v0.4 _promo).',
    'D6: every measurement uses P = regular_P of the warm-end state (rivals in a natural promotion at day -1 are '
    'measured at their regular price).',
    's8 / D16: inside the loop the warm-up uses c_D,j(t) = m_j (= c_D,j(0) by construction), because c0 (hence the cost '
    'path) is solved after convergence; world.cost_base starts at day -91 for the tools only.',
    's2: Zd_med = median warm-end Zd and psi = -ln(1 - s_aw) / G_med are taken at the warm end (block C); in the first '
    'steady state (no warm end yet) they, d_level (conv) and theta_ref_shop track the fixed point.  Every steady state '
    'tracks Zd_med = median(Zd_ss) x (last warm-end median / last steady-state median): Zd is proportional to M, so '
    'a_org stays scale-free when block D moves M; at convergence this equals the warm-end median of s2.',
    's8 pass-through: measured on regular totals of rival items on day 364 of the one-year twin, pooled ratio sum(w '
    'dP/P) / sum(w benchmark), w = units_ref P_ref (v0.4 R31 method).',
    's11.1 step 5 (D131, round 5): rival shipments carry 30 x units_ref of the shop\'s items inside the K_vis window '
    'and 0 of the items outside it (rev 3 shipped those at their template-state units_ref, D48).',
    'Block B: solve_alpha_level is repeated after solve_betas / solve_beta0 (v0.4 inner_after_betas) so that the '
    'promotion and return solves see E_j and conv at their targets.',
    'D64 / s7: theta_ref_shop is set from the engine theta [3, S, 9] at the warm-end state (season 1). D115: measure() '
    'first sets theta_ref_shop to the theta of the warm-end state it measures (acceptance 0.5 at the calibration '
    'point).',
    "Rounds (2026-11-25): EVERY round's steady state is a controlled fixed point (track Zd_med, level, u; round 1 also "
    'psi and theta_ref); u_s, d_level and M are solved inside it with the revenue-driven state pinned at the targets '
    '(D107) and the residual warm-end corrections of D108 (the rev-2 note "later rounds track only Zd_med" was wrong).',
    'D105 / D106: own-e_LR trials around the controlled base at each a_max (u, level, kappa, psi tracked); grid {0.01, '
    '0.1, 1} + current a_max, ln-a secant inside a sign change, else the closest grid point (a_max_feasible = False, '
    'e_LR counts as met); no rows around a base that did not converge (e_LR = nan).  Spec-level infeasibility (targets '
    'unchanged): e_LR >= (1 - share_org) g(s_aw) eps_imp ~ 0.16 at the most favourable corner of the spec box; measured '
    'e_LR on the 2026-11-25 world builds 0.6-0.7 (world 1) against the world target 0.059.',
    'D107 / D108 / D109 / D110 (loop prototype) and D112-D119 (measurement prototype) as in DESIGN.md section 8.  D111 '
    '(deal / dip residual offsets) is implemented behind MODULE_INVENTED b_offset and not used (False).',
    'Merge fix (2026-11-25, W1): solve_sigmas resets alpha, d_level AND u_s to the entry values in every evaluation '
    '(D109 moves u_s with alpha; the measurement prototype reset only alpha / d_level, so each evaluation added its own '
    'u_s compensation: |u_s| 18, d_level -14.7 after one block B on world 1 toys) and compensates the l1 scaling of '
    'alpha.',
    'D122 (W1, 2026-11-25; block C in residual form, DESIGN 8): the frozen state of block C re-solves the rival bids '
    "for season-1 DS budgets, while the measured warm end carries the warm-up's bids (Q4 trailing revenue); with D35 "
    'rev 3 every budget is spent, so impressions, G and CPC scale with the budgets and the frozen / warm gap became '
    'large (world 1 toys: s_aw measured 0.52-0.72 for a 0.32 target, CPC +-30 %).  mu_bid and kappa_org_med are solved '
    'on the frozen state against target x (frozen / warm) of the round (same parameters), psi against the predicted '
    'warm-end G = warm-end G x (frozen G at the new bids / at the old bids); factors clipped to [1/3, 3].  Same fixed '
    'point (the warm end hits the targets when the factor is stable).',
    'D123 (W1, 2026-11-25, Gruen search): (a) the s4 fallback is classified with the ACCEPTANCE tolerance of the own '
    'share (0.01), not the solver tolerance tol_gruen 0.0015 (world 1 accessories ended at own 0.4531 "not reachable"); '
    '(b) never-worse guard: a sigma search that ends worse (own first, then rival) than the entry sigmas keeps them; '
    '(c) open problem 1: a search evaluation whose inner E_j / conv solve fails (E_dev >= 1 %, strong nesting) is not a '
    'valid point of the Gruen map (treated as non-finite, own_at moves to weaker nesting); (d) the search stays at '
    'sigma_b <= 0.85 (sigma_b_search_max) and in a per-round trust region l2 / 1.5 .. 1.5 l2; (e) inside the search the '
    "loop templates' alpha follows the in-window alpha / E ratio (D113 scaled approximation, exact at the result); "
    'beta_r, beta_n stay positive.',
    'D126 (W1, 2026-11-25): a numerical exception inside block B / C / D (e.g. a math domain error at extreme trial '
    'parameters, world 1 accessories: beta_0 ratio <= 0) restores the round-start values of the block and is recorded '
    "in diag failures (block + '_exc'), like non-finite parameters; solve_beta0 treats a non-positive ratio as a failed "
    'evaluation.',
    'S11 (audit): theta_def_rival = suppliers.theta_def_rival_for(c) (W_DEM-weighted textile mix; apparel 0.0354 '
    'instead of the non-textile 0.0314).',
    "D124 (W1, D115 verified variant): every round's controlled steady state tracks theta_ref_shop (MODULE_INVENTED "
    'ss_track_theta): world 1 toys converged in round 7 (Rev stalled at 1.07-1.09 % in rounds 8-9 with the '
    'measurement-only sync, converged in round 10).',
    "D125 (W1): after a D114 swap both exchanged rows start from alpha = E x the units-weighted alpha / E of the host's "
    'in-window items (category-wide for the reserve row); with the exchanged start alpha the swapped-in template took '
    "over its shop at strong nesting (world 1 accessories round 2: conv 0.048 -> 0.137, the host's revenue x 17).",
    "D127 (W1, open problem 1): solve_alpha_level holds the rivals' RELATIVE revenues at their entry values (measured "
    'u_s Newton step per iteration, gain 0.7 l1; the common level stays with d_level and conv); world 1 accessories: '
    'block B moved the shop sizes from [0.97, 0.98, 0.99, 0.99] to [2.2, 0.23, 0.37, 0.24] x target without it and E_j '
    'missed by 16 % (median) / 91 % (max) at the next warm end, 0.5 % / 5 % with it.',
    'D128 (round 5, adopted): s11.3 step 4 "Gruen 两个数同时够不着时按第 4 节的退路，不算不收敛" and s4 "先保证本店 45%" are '
    'silent when own 45 % itself cannot be reached.  Gruen unreachability never counts as non-convergence: when no '
    'valid search point reaches own 45 % (+-0.01), the closest reachable point of the STABLE region (sigma_b <= '
    'sigma_b_search_max, predicted review-loop gain <= review_gain_max, inner E_j solve converged) is taken -- own '
    'closest, then rival closest among the points within 0.005 of that own gap --, gruen_fallback = '
    "'own_unreachable' with both gaps and the reason in diag, and Gruen counts as met; declared only at the edge of the "
    'stable region (the per-round trust region only defers the search).  Rev 1 (round-5 review): this EXTENDS the s4 '
    'fallback of s11.3 step 4 (which presumes own 45 % secured) and is listed here for the spec owner; it counts as met '
    'only while the measured own gap is within d128_own_floor = 0.05 (the s14 R09 band) and the flag belongs to the '
    'kept (sigma, sigma_b) -- a point whose full-tolerance E_j solve fails is not declared, and every parameter '
    'restore of block B / the loop restores the Gruen diag keys with the parameters.  Gaps beyond 0.05 are non-'
    'convergence (world discarded, cause gruen).  diag gruen_edge.by names the bounding constraint (sigma_b_bound, '
    'review_gain, E_solve, gruen_nonfinite).  Rev 1 (d): when own is ABOVE 45 % at every valid point the edge is '
    'mirrored to the weak-nesting side (l2 bound 0.98 or an invalid point at weaker nesting).',
    'D123 rev 2 (round-5 review rebuild, search defects): every solve_sigmas evaluation resets theta_ref_shop to its '
    'entry value (like alpha, u_s, d_level; solve_alpha_level syncs theta to its iterate, so a failed evaluation left a '
    'theta from which later evaluations failed), and in the own secant on a ray an invalid point counts as beyond the '
    'root seen from the start (own too high on the strong-nesting side as in v04, too low on the weak side); world 8 '
    'apparel walked to stronger nesting from own 0.58 and kept its entry point for 8 rounds before.',
    'D131 (round 5, CD2): s11.1 step 5 "每月件数 = 对手在校准状态下的预期月销量" -- rival items outside their K_vis window '
    'sell nothing in the calibration state, so they ship 0 units (q_ship) and are costed at the shipment\'s freight + fees '
    'per CBM; their template-method units_ref (D48) serves alpha and theta_ref only.  Rev 3 shipped them at their '
    'template-state units (shipment up to 8.4 x Rev_target).',
    'Stopping rule (open problem 4, W1): the loop stops at the first round in which every target is within tolerance '
    "(s11.3 step 4); no 'two consecutive rounds' rule.  On the 2026-11-25 builds the D114 re-entries after convergence "
    'stayed within tolerance in their first or second round (world 1 toys: share_org 1.01 % once, then converged), and '
    'the stall above 1 % that motivated the question came from the measurement-only theta_ref sync (fixed by D124).',
]

TARGETS = ('E', 'conv', 'Rev', 'gruen', 'e_rating', 'e_nrev', 'beta0_ratio', 'deal', 'dip', 'return_rate', 'len_stat',
           'lift_len', 'repeat52', 'cpc', 's_aw', 'e_LR', 'share_org')

TOL = dict(E=('rel', SPEC['tol_rel']), conv=('rel', SPEC['tol_rel']), Rev=('rel', SPEC['tol_rel']),
           gruen=('abs', 0.01), e_rating=('rel', SPEC['tol_rel']), e_nrev=('rel', SPEC['tol_rel']),
           beta0_ratio=('rel', SPEC['tol_rel']), deal=('abs', 0.002), dip=('rel', SPEC['tol_rel']),
           return_rate=('abs', 0.0015), len_stat=('rel', 0.001), lift_len=('rel', SPEC['tol_rel']),
           repeat52=('abs', 1e-6), cpc=('rel', SPEC['tol_rel']), s_aw=('rel', SPEC['tol_rel']),
           e_LR=('rel', SPEC['tol_rel']), share_org=('rel', SPEC['tol_rel']))

HEAD = 9
_SS_LOG = None                       # diagnostics only: list of steady-state histories
_PRIV = '_wp5'                       # key of calibrate's private cache in MarketState.extra (removed at freeze)


def _mi(key):
    return MODULE_INVENTED[key][0]


# =====================================================================================================================
# 1. adapters to other packages (single place for contract details)
# =====================================================================================================================
_BATCH_KEYS = ('units', 'units_new', 'units_rep', 'buyers', 'conv', 'conv_k', 'revenue_shop', 'orders_shop',
               'new_customers', 'visits_org', 'visits_paid', 'visits_aw', 'visits', 'theta', 'no_buy')


def _opts(**kw):
    """calibration defaults (D6): season 1, deal 0 / pref = P, rivals only, repeat purchases on."""
    o = dict(season=1.0, deal_off=True, include_us=False, returning=True)
    o.update(kw)
    return demand.EngineOptions(**o)


def _eng(world, cw, market, paths, t, _st=None, **kw):
    """one demand.expected_category call with calibration defaults (no chunking).  _st (speed): the caller's DayState of
    the same market and options (prepare_state is then not repeated inside the engine)."""
    f = demand.expected_category
    if _st is not None and _accepts_kw(f, '_st'):
        res = f(world, cw, market, paths, t, _opts(**kw), _st=_st)
    else:
        res = f(world, cw, market, paths, t, _opts(**kw))
    if isinstance(res, np.ndarray):
        res = dict(units=res)
    return res


def _eng_rows(world, cw, market, paths, t, B, row_kw=None, chunk=None, **kw):
    """expected_category over B batch rows in chunks.  row_kw: dict of option -> array with leading axis B (or a list
    of length B for extra_items); kw: options shared by every row.  Batch outputs (_BATCH_KEYS) are concatenated along
    axis 0; the other outputs come from the first chunk."""
    row_kw = row_kw or {}
    chunk = int(chunk or _mi('engine_chunk'))
    out = None
    for a in range(0, B, chunk):
        b = min(B, a + chunk)
        sub = {k: (v[a:b] if not isinstance(v, list) else v[a:b]) for k, v in row_kw.items()}
        r = _eng(world, cw, market, paths, t, **sub, **kw)
        if out is None:
            out = {k: ([np.asarray(v)] if k in _BATCH_KEYS else v) for k, v in r.items()}
        else:
            for k in _BATCH_KEYS:
                if k in r:
                    out[k].append(np.asarray(r[k]))
    for k in _BATCH_KEYS:
        if k in out:
            out[k] = np.concatenate([np.atleast_1d(x) for x in out[k]], axis=0)
    return out


_KW_OK = {}


def _accepts_kw(f, name):
    """whether f takes keyword `name` (the speed options diag= / _st= are absent in the WP5 reference engine of the
    tests)."""
    key = (id(f), name)
    ok = _KW_OK.get(key)
    if ok is None:
        import inspect
        try:
            ok = name in inspect.signature(f).parameters
        except (TypeError, ValueError):
            ok = False
        _KW_OK[key] = ok
    return ok


def _solve_bids(cw, market, aucs, bud, sexp, **kw):
    """ads.solve_rival_bids without its diagnostics (speed: the residual term_stats calls are skipped)."""
    f = ads.solve_rival_bids
    if _accepts_kw(f, 'diag'):
        kw['diag'] = False
    return f(cw, market, aucs, bud, sexp, **kw)


def _own_el(world, cw, market, paths, t, items, step=None, opts=None):
    """D55 E_own,j (positive magnitudes) via demand.own_elasticity."""
    step = INVENTED['fd_step'] if step is None else step
    e = demand.own_elasticity(world, cw, market, paths, t, np.asarray(items, int), step=step,
                              opts=opts if opts is not None else _opts(P=_preg(cw, market)))
    return np.abs(np.asarray(e, float).reshape(-1))


def _ret_rate_items(cw):
    """D67 rivals' return probability per item at their own leniency [n] (nan off rival items)."""
    n = cw.items.n
    out = np.full(n, np.nan)
    for s in _rival_shops_static(cw):
        r = np.asarray(rivals.rival_return_rate(cw, int(s)), float)
        m = cw.items.owner == s
        if r.shape == (n,):
            out[m] = r[m]
        elif r.size == int(m.sum()):
            out[m] = r.reshape(-1)
        elif r.size == 1:
            out[m] = float(r)
    return out


def _contribution(cw, market, units, leniency=None):
    """D67 per-shop contribution [.., S] of rival units at the shops' return rate (rivals.rival_contribution)."""
    cost = market.rival_cost if market.rival_cost is not None else cw.items.m
    return np.asarray(rivals.rival_contribution(cw, market, units, cost, leniency), float)


def _grid_nodes(cw):
    par = cw.params
    return rivals.grid_nodes(par.bg_r, par.a_rate, par.bg_a, par.bg_b, INVENTED['grid_nL'], INVENTED['grid_nP'])


def _offline():
    """supplier offline constants (theta_med, kappa_med, m_n, theta_accepted_mean); computed by WP3 if missing."""
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), suppliers.OFFLINE_FILE)
    if not os.path.exists(fn):
        suppliers.calibrate_theta_med()
        suppliers.calibrate_kappa_med()
    with open(fn) as fh:
        return json.load(fh)


# =====================================================================================================================
# 2. small helpers on the category state
# =====================================================================================================================
def _rival_shops_static(cw):
    return np.array([s for s in range(cw.shops.S) if cw.shops.kind[s] == 'rival'], int)


def _rival_shops(cw, market):
    return np.array([s for s in _rival_shops_static(cw) if bool(market.shops.active[s])], int)


def _rival_items(cw, market):
    """listed items of active rival shops (bool [n])."""
    act = np.zeros(cw.shops.S, bool)
    act[_rival_shops(cw, market)] = True
    own = cw.items.owner
    return (own >= 1) & act[np.maximum(own, 0)] & market.items.listed


def _preg(cw, market):
    """D6 regular totals: regular_P of listed rival items, P_ref elsewhere."""
    it, dy = cw.items, market.items
    reg = np.where(np.isfinite(dy.regular_P), dy.regular_P, it.P_ref)
    return np.where(_rival_items(cw, market), reg, it.P_ref).astype(float)


def _in_window(cw, market):
    """rival items inside their shop's K_vis display window (rivals always in stock, D5) -> bool [n]."""
    K = int(SPEC['K_vis'])
    win = np.zeros(cw.items.n, bool)
    riv = _rival_items(cw, market)
    for (s, k), idx in market.display.items():
        if s < 1:
            continue
        idx = np.asarray(idx, int)
        idx = idx[riv[idx]]
        win[idx[:K]] = True
    return win


def _set_delta(cw):
    """delta = d_level + u_owner + zeta (reserve templates: d_level + zeta; our shop / entrants u_s = 0 by state)."""
    it, sh, par = cw.items, cw.shops, cw.params
    u = np.where(it.owner >= 0, sh.u_s[np.maximum(it.owner, 0)], 0.0)
    it.delta[:] = par.d_level + np.nan_to_num(u) + it.zeta


def _rating_eff(market):
    dy = market.items
    m, pr = SPEC['rating_m'], SPEC['rating_prior']
    return (m * pr + dy.rate_ws) / (m + dy.rate_w)


def _scale(res, par):
    """M / expected arrivals of the call (D6 annualisation factor)."""
    arr = float(np.sum(np.asarray(res.get('arrivals', [par.M]), float)))
    return float(par.M) / arr if arr > 0 else 1.0


def _sync_theta(cw, theta):
    """D64: the calibration point has repeat acceptance 0.5 in every (shop, k, segment), so while block B moves the
    parameters theta_ref_shop follows the base state's theta (FD rows of the same call see the previous value)."""
    if theta is None:
        return
    th = np.asarray(theta, float).reshape(S.NSEG, cw.shops.S, S.NSUB)
    cw.params.theta_ref_shop = np.transpose(th, (1, 2, 0)).copy()


def _logit(p):
    p = min(max(float(p), 1e-14), 1 - 1e-14)
    return math.log(p / (1 - p))


def _wmean(x, w):
    w = np.asarray(w, float)
    return float(np.sum(np.asarray(x, float) * w) / np.sum(w)) if np.sum(w) > 0 else float('nan')


def _bisect(f, lo, hi, n=60, flo=None):
    """bisection for a root of a monotone (increasing or decreasing) scalar function on [lo, hi]."""
    flo = f(lo) if flo is None else flo
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm < 0) == (flo < 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _secant(f, x0, x1, lo=-np.inf, hi=np.inf, tol=1e-10, max_evals=None, f0=None):
    """safeguarded secant / bisection for an increasing or decreasing scalar root.  Returns (x, fx, evals, ok)."""
    max_evals = max_evals or _mi('secant_max')
    xa, fa = x0, (f(x0) if f0 is None else f0)
    ev = 1 if f0 is None else 0
    if not np.isfinite(fa):
        return xa, fa, ev, False
    if abs(fa) < tol:
        return xa, fa, ev, True
    if not np.isfinite(x1):
        x1 = x0
    xb = min(max(x1, lo), hi)
    fb = f(xb)
    ev += 1
    brk = None
    side = None
    if fa * fb < 0:
        brk = (xa, fa, xb, fb) if xa < xb else (xb, fb, xa, fa)
    best = (abs(fa), xa, fa) if abs(fa) < abs(fb) else (abs(fb), xb, fb)
    while ev < max_evals and best[0] >= tol:
        if brk is not None:
            a, fa_, b, fb_ = brk
            xn = b - fb_ * (b - a) / (fb_ - fa_) if fb_ != fa_ else 0.5 * (a + b)
            if not (min(a, b) < xn < max(a, b)) or abs(xn - a) < 1e-3 * abs(b - a) or abs(b - xn) < 1e-3 * abs(b - a):
                xn = 0.5 * (a + b)
        else:
            xn = xb - fb * (xb - xa) / (fb - fa) if fb != fa else xb + (xb - xa)
            xn = min(max(xn, lo), hi)
            if xn == xb:
                break
        fn = f(xn)
        ev += 1
        if not np.isfinite(fn):
            break
        if abs(fn) < best[0]:
            best = (abs(fn), xn, fn)
        if brk is not None:
            a, fa_, b, fb_ = brk
            if fa_ * fn < 0:                                 # Illinois: the retained end's value is halved when the
                brk = (a, fa_ * (0.5 if side == 'a' else 1.0), xn, fn)   # same end is kept twice in a row
                side = 'a'
            else:
                brk = (xn, fn, b, fb_ * (0.5 if side == 'b' else 1.0))
                side = 'b'
        else:
            if fb * fn < 0:
                brk = (xb, fb, xn, fn) if xb < xn else (xn, fn, xb, fb)
            xa, fa, xb, fb = xb, fb, xn, fn
    return best[1], best[2], ev, best[0] < tol


# =====================================================================================================================
# 3. s6 expected stars (steady state of rivals) -- port of v0.4 _exp_stars_service
# =====================================================================================================================
def _star_pmf(q, p_late, late_days, theta_def):
    """[n, 5] star pmf of a review: satisfaction q - tau_late min(late, 10)/3 late - tau_def def + tau_cs (answered
    ticket) + N(0, 1) cut at INVENTED star_thr; mixture over late / defect / ticket states."""
    I = INVENTED
    thr = np.array(I['star_thr'], float)
    q = np.asarray(q, float)
    pl = np.broadcast_to(np.asarray(p_late, float), q.shape)
    dl = np.minimum(np.broadcast_to(np.asarray(late_days, float), q.shape), 10.0)
    th = float(theta_def)
    pmf = np.zeros(q.shape + (5,))
    for late in (0, 1):
        w_l = np.where(late, pl, 1 - pl)
        for de in (0, 1):
            w_d = th if de else 1 - th
            pt = np.minimum(1.0, I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * de)
            base = q - I['tau_late'] * dl / 3.0 * late - I['tau_def'] * de
            for tk, w_t in ((0, 1 - pt), (1, pt)):
                mu = base + (I['tau_cs'] if tk else 0.0)
                cdf = np.asarray(_ndtr(thr[None, :] - np.atleast_1d(mu)[:, None]), float)
                p = np.diff(np.concatenate([np.zeros(cdf.shape[:-1] + (1,)), cdf,
                                            np.ones(cdf.shape[:-1] + (1,))], axis=-1), axis=-1)
                pmf += (w_l * w_d * w_t)[..., None] * p
    return pmf


def _exp_stars(cw):
    it, sh, par = cw.items, cw.shops, cw.params
    own = np.maximum(it.owner, 0)
    q = np.nan_to_num(it.quality)
    th = par.theta_def_rival if np.isfinite(par.theta_def_rival) else 0.0
    pmf = _star_pmf(q, 1 - sh.ontime[own], sh.late_mean[own], th)
    return pmf, pmf @ np.arange(1, 6)


# =====================================================================================================================
# 4. initial values (s11.3: starting values of the solved parameters)
# =====================================================================================================================
def init_params(world, c):
    """starting values of the solved parameters (alpha from the Lerner relation alpha ~ E / (P/pbar) / l-factor, d_level
    from conv, u_s = 0, sigma 0.5, sigma_b 0.7, betas from v0.4 ratios, mu_bid from cpc_ref, psi, a_max, kappa_org_med,
    M from the s1 formula with rep 0.35 and AOV from P_ref; thin_bound after kappa_org_med and a_max are known)."""
    cw = world.cats[c]
    it, sh, par, T = cw.items, cw.shops, cw.params, world.targets
    sv = _mi('start_values')

    def nanset(name, v):
        if not np.isfinite(getattr(par, name)):
            setattr(par, name, float(v))
    nanset('sigma', sv['sigma'])
    nanset('sigma_b', sv['sigma_b'])
    nanset('d_level', sv['d_level'])
    nanset('beta_r', float(T.get('e_rating', SPEC['e_rating'])) * sv['beta_rn_ratio'])
    nanset('beta_n', float(T.get('e_nrev', SPEC['e_nrev'])) * sv['beta_rn_ratio'])
    nanset('beta_0', sv['beta_0'])
    nanset('beta_deal', sv['beta_deal'])
    nanset('lambda_loss', sv['lambda_loss'])
    nanset('beta_len', sv['beta_len'])
    nanset('beta_d', float(T.get('beta_d', 0.01)))
    nanset('rho_pol', sv['rho_pol'])
    nanset('a_max', sv['a_max'])
    nanset('kappa_org_med', sv['kappa_org_med'])
    nanset('sigma_bid', INVENTED['sigma_bid'])
    nanset('kbar', INVENTED['kbar'])
    nanset('eta', INVENTED['eta'])
    ret = SPEC['return_rate'][c]
    nanset('ret', ret)
    nanset('keep', 1 - par.ret - SPEC['pay_pct'])
    nanset('den', 1 - par.ret + par.ret * SPEC['u_nr'])
    nanset('cpc_ref', SPEC['cpc0'][c])
    nanset('mu_bid', math.log(par.cpc_ref))
    nanset('rep', _mi('rep0'))
    if not np.isfinite(par.theta_def_rival):
        # S11 (audit): D67 theta_def_rival per category = the W_DEM-weighted textile mix of the accepted-lot means
        # (suppliers.theta_def_rival_for); rev 2 gave every category the non-textile mean (apparel 0.0314 vs 0.0354)
        par.theta_def_rival = float(suppliers.theta_def_rival_for(c, _offline()))
    riv = (it.owner >= 1) & np.isin(it.owner, _rival_shops_static(cw))
    lenm = float(np.nanmean(sh.leniency[_rival_shops_static(cw)])) if riv.any() else 0.5
    nanset('rho0', _logit(par.ret) - par.rho_pol * lenm)
    # items: alpha (Lerner start), u_s = 0
    a0 = it.E * (1 - par.sigma)
    it.alpha[:] = np.where(np.isfinite(it.alpha), it.alpha, a0)
    sh.u_s[:] = np.where(np.isfinite(sh.u_s), sh.u_s, 0.0)
    sh.u_s[0] = 0.0
    for s in range(sh.S):
        if sh.kind[s] != 'rival':
            sh.u_s[s] = 0.0
    sh.rho_cp[:] = np.where(np.isfinite(sh.rho_cp), sh.rho_cp, 0.5)
    sh.rho_a[:] = np.where(np.isfinite(sh.rho_a), sh.rho_a, 0.5)
    _set_delta(cw)
    # repeat purchase (closed form)
    solve_a_rate(world, c)
    # market size from the s1 formula
    rs = _rival_shops_static(cw)
    aov = float(np.mean(it.P_ref[riv])) if riv.any() else float(np.mean(it.P_ref))
    nanset('AOV', aov)
    conv = float(cw.targets['conv'])
    if not np.isfinite(par.conv):
        par.conv = conv
    nanset('M', float(np.sum(sh.Rev_target[rs])) * (1 - par.rep) / (365.0 * par.AOV * conv))
    if par.rep_shop is None:
        par.rep_shop = np.full(sh.S, par.rep)
    if par.e_LR_own is None:
        par.e_LR_own = np.full(sh.S, np.nan)
    _set_thin_bound(cw)
    cw.diag.setdefault('calib', dict(rounds=[], track=True))
    return par


def _set_thin_bound(cw):
    par = cw.params
    q1 = min(1.0, 1.5 * float(par.kappa_org_med))
    q2 = (1 - q1) * float(par.a_max)
    q3 = (1 - q1) * (1 - float(par.a_max)) * min(1.0, SPEC['brand_quality_own'] * INVENTED['ctr1'])
    par.thin_bound = (q1, q2, q3)


# =====================================================================================================================
# 5. analytic steady state (DESIGN 3.2 step 1)
# =====================================================================================================================
def _month_starts(d0=-365, d1=1460):
    md = np.asarray(C.MONTH_DAYS, int)
    first = np.concatenate([[0], np.cumsum(md)[:-1]])
    out = []
    for y in range(int(math.floor(d0 / 365.0)), int(math.ceil(d1 / 365.0)) + 1):
        out.extend((y * 365 + first).tolist())
    out = np.array(sorted(x for x in out if d0 <= x < d1), int)
    return out


def _loop_cost_paths(cw):
    """warm-up cost path inside the loop: c_D,j(t) = m_j (SPEC_NOTE)."""
    ms = _month_starts(-365, 1460)
    return dict(month_start=ms, cD=np.tile(np.asarray(cw.items.m, float), (len(ms), 1)))


def _new_market(world, cw, t):
    """an empty MarketState of the category with the rivals listed at their reference prices (steady-state start)."""
    it, sh, par = cw.items, cw.shops, cw.params
    n, Sn = it.n, sh.S
    act = np.array([k == 'rival' for k in sh.kind])
    riv = (it.owner >= 1) & act[np.maximum(it.owner, 0)]
    dy = S.ItemDyn.alloc(n)
    dy.p[:] = it.p_ref
    dy.shipfee[:] = it.ship_ref
    dy.P[:] = it.P_ref
    dy.regular_P[:] = it.P_ref
    dy.pref[:] = it.P_ref
    dy.listed[:] = riv
    dy.in_stock[:] = riv
    A = np.where(np.isfinite(it.A_years), it.A_years, 1.0)
    dy.list_day[:] = np.where(riv, int(t) - np.round(A * 365).astype(int), -10 ** 6)
    dy.cost_last[:] = it.m
    dy.anchor0[:] = it.P_ref
    dy.cost0[:] = it.m
    sd = S.ShopDyn.alloc(Sn)
    sd.active[:] = act
    sd.leniency[:] = np.where(np.isfinite(sh.leniency), sh.leniency, 0.5)
    sd.promise_days[:] = sh.promise_days
    sd.ontime_90[:] = sh.ontime
    sd.late_mean_90[:] = sh.late_mean
    sd.d_eff[:] = (np.clip(sh.promise_days, *SPEC['promise']) + (1 - sh.ontime) * sh.late_mean)[:, None]
    sd.store_open[:] = True
    sd.store_open[0] = False
    terms = [('head', code) for code in C.SUBS_OF[cw.c]] + [('brand', pid) for pid in sh.public_id]
    ab = S.AdBook.alloc(terms, Sn)
    lam, p, w = _grid_nodes(cw)
    cg = S.CustomerGrid.alloc(Sn, len(lam), len(p))
    cg.lam[:], cg.p[:], cg.w[:] = lam, p, w
    cg.reg_w[:] = np.asarray(SPEC['w_region'], float)[None, :] / np.sum(SPEC['w_region'])
    mk = S.MarketState(c=cw.c, day=int(t), items=dy, shops=sd, ads=ab, rcust=cg, ours=S.OurCustomers.alloc(64),
                       display={}, rival_cost=np.asarray(it.m, float).copy())
    return mk


def _clone(market):
    """deep copy of a MarketState without the private cache."""
    ex = market.extra
    market.extra = {k: v for k, v in ex.items() if k != _PRIV}
    try:
        out = copy.deepcopy(market)
    finally:
        market.extra = ex
    return out


def _set_display(cw, market, units, riv):
    it = cw.items
    disp = {}
    for s in _rival_shops(cw, market):
        for k in range(S.NSUB):
            idx = np.flatnonzero(riv & (it.owner == s) & (it.sub == k))
            if len(idx):
                disp[(int(s), int(k))] = idx[np.lexsort((idx, -np.asarray(units)[idx]))]
    market.display = disp


def _write_ss_state(world, cw, market, x, stars):
    """write the steady-state variables x (units [n], Zd [S], G [S], mass [S,nL,nP], seg_w [S,3], rev [S], orders [S])
    into the MarketState with EXPECTED (fractional) review sums."""
    it, sh, dy, sd = cw.items, cw.shops, market.items, market.shops
    riv = _rival_items(cw, market)
    u = np.where(riv, x['units'], 0.0)
    dy.units_ring[:] = u[None, :]
    dy.units_yday[:] = u
    qr = np.nan_to_num(it.q_rev)
    n365 = qr * u * 365.0
    A = np.where(np.isfinite(it.A_years), np.maximum(it.A_years, 1.0), 1.0)
    dy.nrev_ring[:] = (n365 / 365.0)[None, :]
    dy.nrev365[:] = n365
    dy.nrev_total[:] = n365 * A
    tau = SPEC['rating_tau']
    W = qr * u * tau * (1 - np.exp(-A * 365.0 / tau))
    dy.rate_w[:] = W
    dy.rate_ws[:] = W * stars
    sd.Zd[:] = x['Zd']
    sd.G[:] = x['G']
    sd.orders_total[:] = x['orders'] * 365.0 * np.nan_to_num(sh.age_years)
    sd.revenue_ring[:] = x['rev'][None, :]
    market.rcust.mass[:] = x['mass']
    market.rcust.seg_w[:] = x['seg_w']
    if True:
        # bug fix (stale nmed cache): demand.update_memory runs once per day (demand_mem_day) and caches nmed (median nrev365 per
        # subcategory) keyed by the day; every steady-state evaluation is on day -92, and _clone carries the cache
        # into the next round, so the review-count term used the nmed of round 1's cold start in every steady state
        market.extra['demand_nmed'] = (int(market.day), demand._nmed(cw, market))


def _acceptance(cw, market, theta):
    """per-shop mean repeat acceptance min(1, theta / (2 theta_ref)) over listed k (w_dem) and segments (seg_w)."""
    par, it = cw.params, cw.items
    Sn = cw.shops.S
    acc = np.full(Sn, 0.5)
    tr = par.theta_ref_shop
    if tr is None or theta is None:
        return acc
    th = np.asarray(theta, float)                             # [3, S, 9]
    riv = _rival_items(cw, market)
    w_dem = np.asarray(par.w_dem, float)
    for s in _rival_shops(cw, market):
        ks = np.unique(it.sub[riv & (it.owner == s)]).astype(int)
        if not len(ks):
            continue
        wk = w_dem[ks] / w_dem[ks].sum()
        sw = market.rcust.seg_w[s]
        with np.errstate(divide='ignore', invalid='ignore'):
            a = np.minimum(1.0, th[:, s, ks] / (SPEC['occ_mult'] * np.asarray(tr)[s, ks, :].T))
        a = np.where(np.isfinite(a), a, 0.5)
        acc[s] = float(np.einsum('g,gk,k->', sw, a, wk))
    return acc


def _ds_budgets(world, cw, market, sexp):
    """DS budgets [nterm, S] of the rivals at the state's trailing revenue and contribution margin (D83)."""
    rev = market.shops.revenue_ring.mean(0)
    u = market.items.units_ring.mean(0)
    contrib = _contribution(cw, market, u)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm = np.where(rev > 0, contrib / np.where(rev > 0, rev, 1.0), 0.0)
    return ads.rival_budgets(cw, market, rev, cm, float(world.targets.get('e_LR', 0.05)), sexp)


def _ss_eval(world, cw, market, paths, t, budgets_fixed=None, solve_bids=True):
    """one evaluation of the steady-state map with the WP4 pipeline: prepare_state -> DS budgets (or fixed) and
    lowest spending bids -> prepare_ads (no weekly re-solve) -> expected_category -> impressions_head.

    solve_bids=False keeps the market's current rival bids (frozen-bid inner iterations of _ss_iterate); the budgets
    are still written, so the throttles follow them."""
    par = cw.params
    o = _opts(P=_preg(cw, market))
    st = demand.prepare_state(world, cw, market, paths, t, C.WORLD_SCOPE, o)
    sexp = np.asarray(st.searches_exp, float)
    aucs = ads.make_auctions(cw, paths, t)
    ds = _ds_budgets(world, cw, market, sexp)
    bud = ds if budgets_fixed is None else np.asarray(budgets_fixed, float)
    rs = _rival_shops(cw, market)
    if solve_bids:
        bids, _ = _solve_bids(cw, market, aucs, bud, sexp, bids0=market.ads.bid.copy(), tol=float(_mi('ss_bid_tol')),
                              newton_iter=int(_mi('ss_bid_newton')))
        market.ads.bid[:HEAD, rs] = bids[:HEAD, rs]
    market.ads.budget[:HEAD, rs] = bud[:HEAD, rs]
    da = ads.prepare_ads(world, cw, market, paths, t, st, 1.0, False, resolve_bids=False, record_stats=False)
    res = _eng(world, cw, market, paths, t, _st=st, P=_preg(cw, market), dayads=da)
    sx = np.asarray(res.get('searches_exp', sexp), float)
    ads.impressions_head(da, sx[:HEAD])
    res['_impressions_w'] = np.asarray(da.impressions_w, float).copy()
    res['_budgets'] = bud
    res['_ds_budgets'] = ds
    return res


def _ss_target(world, cw, market, res, stars, track=()):
    """the steady-state map's image of the current state."""
    par, sh = cw.params, cw.shops
    Sn = sh.S
    rs = _rival_shops(cw, market)
    units = np.asarray(res['units'], float).reshape(-1)
    rev = np.asarray(res['revenue_shop'], float).reshape(-1)
    orders = np.asarray(res.get('orders_shop', rev / max(par.AOV, 1e-9)), float).reshape(-1)
    newc = np.asarray(res['new_customers'], float).reshape(Sn, -1)
    arr = float(np.sum(np.asarray(res['arrivals'], float)))
    imp = res['_impressions_w'][:HEAD].sum(0)
    lamG = float(world.targets['lambda_G'])
    G = imp / max(arr, 1e-300) / (1 - lamG)
    Zd = rev / DELTA_Z_DAY
    theta = res.get('theta')
    if 'theta' in track and theta is not None:
        par.theta_ref_shop = np.transpose(np.asarray(theta, float), (1, 2, 0)).copy()
    acc = _acceptance(cw, market, theta)
    inflow = newc.sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        segw = np.where(inflow[:, None] > 0, newc / np.where(inflow[:, None] > 0, inflow[:, None], 1.0),
                        1.0 / S.NSEG)
    lam = market.rcust.lam
    rate = SPEC['occ_mult'] * acc[:, None] * lam[None, :] / 7.0
    mass = np.asarray(rivals.stationary_mass(inflow, market.rcust, par.lapse_daily, rate), float)
    mask = np.zeros(Sn, bool)
    mask[rs] = True
    mass = np.where(mask[:, None, None], mass, 0.0)
    x = dict(units=units, Zd=np.where(mask, Zd, 0.0), G=np.where(mask, G, 0.0), mass=mass, seg_w=segw,
             rev=np.where(mask, rev, 0.0), orders=np.where(mask, orders, 0.0))
    return x


def _ss_floors(cw, x, riv, rs):
    """additive floors of the log state (tiny components must not dominate the convergence test): units 1e-6 x the
    mean listed units, Zd 1e-6 x the median, G at an awareness resolution of 1e-4 (psi G), mass 1e-9 x the total."""
    par = cw.params
    u = x['units'][riv]
    fu = 1e-6 * max(float(np.mean(u)) if len(u) else 0.0, 1e-12)
    fz = 1e-6 * max(float(np.median(x['Zd'][rs])) if len(rs) else 0.0, 1e-12)
    psi = float(par.psi) if np.isfinite(par.psi) and par.psi > 0 else 1.0
    fg = 1e-4 / psi
    fm = 1e-9 * max(float(x['mass'][rs].sum()) if len(rs) else 0.0, 1e-12)
    return fu, fz, fg, fm


def _ss_pack(x, riv, rs, fl):
    """log state vector of the steady-state fixed point: units (listed rival items), Zd, G, alive mass (rival cells)."""
    fu, fz, fg, fm = fl
    return np.concatenate([np.log(x['units'][riv] + fu), np.log(x['Zd'][rs] + fz), np.log(x['G'][rs] + fg),
                           np.log(x['mass'][rs].ravel() + fm)])


def _ss_unpack(v, x, riv, rs, cw, fl):
    """inverse of _ss_pack into a copy of x; revenue and orders follow from the units (one unit per order)."""
    fu, fz, fg, fm = fl
    out = {k: np.array(val, float, copy=True) for k, val in x.items() if not k.startswith('_')}
    nu, nr = int(riv.sum()), len(rs)
    out['units'] = np.zeros_like(out['units'])
    out['units'][riv] = np.maximum(np.exp(v[:nu]) - fu, 0.0)
    out['Zd'][rs] = np.maximum(np.exp(v[nu:nu + nr]) - fz, 0.0)
    out['G'][rs] = np.maximum(np.exp(v[nu + nr:nu + 2 * nr]) - fg, 0.0)
    cells = out['mass'][rs].shape
    out['mass'][rs] = np.maximum(np.exp(v[nu + 2 * nr:]) - fm, 0.0).reshape(cells)
    P = np.asarray(cw.items.P_ref, float)
    owner = np.maximum(cw.items.owner, 0)
    Sn = cw.shops.S
    out['rev'] = np.bincount(owner, weights=out['units'] * P * riv, minlength=Sn)
    out['orders'] = np.bincount(owner, weights=out['units'] * riv, minlength=Sn)
    return out


def _ss_iterate(world, cw, market, paths, t, x0=None, budgets_fixed=None, track=(), max_iter=None, tol=None,
                resort=True, n_plain=None):
    """fixed point of the steady-state map on `market` (in place): damped Anderson acceleration (depth
    MODULE_INVENTED ss_anderson) on the log state (units, Zd, G, alive mass).  Returns (x, res, info).

    Integration rev (MODULE_SPEC_NOTES): the fixed-point vector also carries
    - the controlled parameters ('u' / 'level' in track): u_s of the rivals, d_level, ln M; their image is the control
      update (_track_size, level step), so the Anderson mixing sees a map of the vector alone;
    - the ln DS budgets of the rivals (budgets_fixed None): the budgets of an evaluation are taken from the vector and
      their image is the DS budget of the evaluated state; the rival bids are re-solved for the vector's budgets at
      every evaluation with ln-bid tolerance ss_bid_tol (deterministic in the budgets).  Re-solving the bids from the
      iterate's own revenue (and solving them to 1e-4 only) left the map discontinuous and noisy (limit cycles of the
      controlled steady state on world 1).
    With budgets_fixed the bids are solved once (they depend on the budgets, the expected searches and our bid)."""
    par, sh = cw.params, cw.shops
    max_iter = int(max_iter or _mi('ss_max_iter'))
    tol = float(tol or _mi('ss_tol'))
    om = float(_mi('ss_damp'))
    mA = int(_mi('ss_anderson'))
    n_plain = int(_mi('ss_ds_iters') if n_plain is None else n_plain)
    riv = _rival_items(cw, market)
    rs = _rival_shops(cw, market)
    nr = len(rs)
    pmf, stars = _exp_stars(cw)
    if x0 is None:
        x0 = _ss_guess(world, cw, market)
    cold = bool(x0.get('_cold'))
    x = {k: np.array(v, float, copy=True) for k, v in x0.items() if not k.startswith('_')}
    ctrl = bool(set(track) & {'u', 'level'})
    fixed = budgets_fixed is not None
    if ctrl or not fixed:
        tol = max(tol, float(_mi('ss_tol_ctrl')))
        max_iter = int(max_iter * float(_mi('ss_iter_mult_ctrl')))

    kap = 'kappa' in track                                       # D105: kappa_org_med follows share_org
    ctrl = ctrl or kap

    def get_p():
        if not ctrl:
            return np.zeros(0)
        pk = [math.log(float(par.kappa_org_med))] if kap else []
        # bug fix (math domain error, world 1 accessories round 8): M <= 0 / nan after a bad step is a failed iterate;
        # the log is guarded and the Anderson step below is bounded (|step| < 5 in ln units)
        lm = math.log(float(par.M)) if np.isfinite(par.M) and par.M > 0 else float('nan')
        return np.concatenate([np.asarray(sh.u_s, float)[rs], [float(par.d_level), lm], pk])

    def set_p(pv):
        if not ctrl:
            return
        sh.u_s[rs] = pv[:nr]
        par.d_level = float(pv[nr])
        par.M = float(math.exp(pv[nr + 1]))
        if kap:
            par.kappa_org_med = float(math.exp(pv[nr + 2]))
        _set_delta(cw)
    X, Rs = [], []
    hist = []
    res = None
    Bfix = None if not fixed else np.asarray(budgets_fixed, float)
    bmask = None                                                  # budget entries in the vector (positive at start)
    lB = np.zeros(0)
    pcur = get_p()
    Bcur = None
    pin_rev = None                                                # D107: pinned revenue of the controlled steady state
    failed = False
    x_last_ok, p_last_ok = x, pcur
    for it in range(max_iter):
        if np.all(np.isfinite(pcur)):
            x_last_ok, p_last_ok = x, pcur
        if resort and it < _mi('ss_resort_iters'):
            _set_display(cw, market, x['units'], riv)
        if pin_rev is not None:
            x['rev'][rs] = pin_rev[rs]
            x['Zd'][rs] = pin_rev[rs] / DELTA_Z_DAY
        _write_ss_state(world, cw, market, x, stars)
        set_p(pcur)
        if 'Zd_med' in track:
            par.Zd_med = float(np.median(x['Zd'][rs])) * float(cw.diag.get('calib', {}).get('zd_ratio', 1.0))
        if 'psi' in track:
            gm = float(np.median(x['G'][rs]))
            if gm > 0:
                par.psi = -math.log(1 - float(cw.targets['s_aw'])) / gm
        if fixed:
            res = _ss_eval(world, cw, market, paths, t, Bfix, solve_bids=(it == 0))
        elif Bcur is None:                                        # first evaluation: DS budgets of the start state
            res = _ss_eval(world, cw, market, paths, t, None, solve_bids=True)
            Bcur = np.asarray(res['_budgets'], float).copy()
            bmask = Bcur > 0
            lB = np.log(Bcur[bmask])
        else:
            res = _ss_eval(world, cw, market, paths, t, Bcur, solve_bids=True)
        if 'level' in track:
            cv = float(np.asarray(res['conv']).reshape(-1)[0])
            dfc = cw.diag.get('calib', {}).get('defect', {})
            ct = float(cw.targets['conv']) * float(dfc.get('conv', 1.0))
            par.d_level += om * (_logit(ct) - _logit(cv))
            _set_delta(cw)
        if 'u' in track:
            pin_rev = _track_size_pinned(world, cw, market, res, rs)
        if kap:
            # D105: kappa_org_med follows share_org (D116 definition: new shoppers' considerations only)
            so = _share_org_rs(res, rs)
            if np.isfinite(so) and so > 0:
                # d ln share_org / d ln kappa ~ (1 - share_org): Newton-like damped step on ln kappa
                lk = math.log(float(par.kappa_org_med)) + om * math.log(float(cw.targets['share_org']) / so) / \
                    max(1 - so, 0.2)
                par.kappa_org_med = float(math.exp(min(max(lk, math.log(_mi('kappa_bracket')[0])),
                                                       math.log(_mi('kappa_bracket')[1]))))
        pimg = get_p()
        if not fixed:
            Bimg = np.asarray(res['_ds_budgets'], float)
            lBimg = np.log(np.maximum(Bimg[bmask], 1e-300))
        else:
            lBimg = lB
        y = _ss_target(world, cw, market, res, stars, track)
        if pin_rev is not None:
            y['rev'][rs] = pin_rev[rs]
            y['Zd'][rs] = pin_rev[rs] / DELTA_Z_DAY
        fl = _ss_floors(cw, x, riv, rs)
        xs, ys = _ss_pack(x, riv, rs, fl), _ss_pack(y, riv, rs, fl)
        nx, npar = len(xs), len(pcur)
        xv = np.concatenate([xs, pcur, lB])
        yv = np.concatenate([ys, pimg, lBimg])
        r = yv - xv
        ch = float(np.max(np.abs(r))) if len(r) else 0.0
        hist.append(ch)
        if ch < tol:
            break
        if not np.isfinite(ch):
            failed = True                                         # bug fix: a non-finite iterate (M <= 0, overflow)
            break
        if (cold and it == 0) or (resort and it < _mi('ss_resort_iters')) or (track and it < _mi('ss_resort_iters')) \
                or it < n_plain:
            nv = xv + (1.0 if cold and it == 0 else om) * r        # plain damped steps while the display moves
            X, Rs = [], []
        else:
            X.append(xv)
            Rs.append(r)
            if len(X) > mA + 1:
                X.pop(0)
                Rs.pop(0)
            nv = xv + om * r
            if len(X) > 1:
                dX = np.array([X[i + 1] - X[i] for i in range(len(X) - 1)]).T
                dR = np.array([Rs[i + 1] - Rs[i] for i in range(len(Rs) - 1)]).T
                try:
                    gam = np.linalg.lstsq(dR, r, rcond=None)[0]
                    cand = nv - (dX + om * dR) @ gam
                    if np.all(np.isfinite(cand)) and np.max(np.abs(cand - xv)) < 5.0:
                        nv = cand
                    else:
                        X, Rs = [], []
                except np.linalg.LinAlgError:
                    X, Rs = [], []
            if len(hist) > 2 and hist[-1] > 10 * min(hist[:-1]):
                X, Rs = [], []
        seg = y['seg_w']
        x = _ss_unpack(nv[:nx], x, riv, rs, cw, fl)
        x['seg_w'] = seg
        pcur = nv[nx:nx + npar]
        if not fixed:
            lB = nv[nx + npar:]
            Bcur = np.zeros_like(Bcur)
            Bcur[bmask] = np.exp(lB)
    if failed:
        x, pcur = x_last_ok, p_last_ok                            # last finite iterate
    _write_ss_state(world, cw, market, x, stars)
    set_p(pcur)
    conv = bool(hist and hist[-1] < tol) and not failed
    info = dict(iterations=len(hist), change=hist[-1] if hist else 0.0, converged=conv, failed=failed)
    if _SS_LOG is not None:                                       # diagnostics: convergence histories
        _SS_LOG.append(dict(c=cw.c, fixed=fixed, ctrl=ctrl, track=list(track), tol=tol, max_iter=max_iter,
                            iterations=len(hist), converged=conv, hist=[float(h) for h in hist]))
    if res is not None:
        res['_budgets'] = Bfix if fixed else Bcur
    return x, res, info


def _size_stats(cw, market, res):
    """(new-customer revenue [S], repeat revenue [S], conv, new units) of an engine result at season 1."""
    P = _preg(cw, market)
    riv = _rival_items(cw, market)
    owner = np.maximum(cw.items.owner, 0)
    un = np.asarray(res['units_new'], float).reshape(-1)
    ur = np.asarray(res.get('units_rep', np.zeros_like(un)), float).reshape(-1)
    Sn = cw.shops.S
    rn = np.bincount(owner, weights=np.nan_to_num(un * P) * riv, minlength=Sn)
    rr = np.bincount(owner, weights=np.nan_to_num(ur * P) * riv, minlength=Sn)
    return rn, rr, float(np.asarray(res['conv']).reshape(-1)[0]), float(np.sum(un * riv))


def _track_size_pinned(world, cw, market, res, rs):
    """D107 controlled steady state with the revenue-driven state pinned at the targets: per-shop TOTAL revenue (new +
    repeat, per M arrivals) -> want_s = Rev_s x shop correction (D108).  M takes the total (exact: revenue per arrival
    does not depend on M), u_s the relative errors (frozen-state Newton, gain ss_u_gain_pin x l1), median of u_s shifted
    into d_level.  Returns the pinned daily revenue [S] (want_s / (365 x M / arrivals)) for Zd and the DS budgets."""
    par, sh = cw.params, cw.shops
    dfc = cw.diag.get('calib', {}).get('defect', {})
    rn, rr, cv, nu = _size_stats(cw, market, res)
    sc = _scale(res, par)
    ach = 365.0 * (rn + rr) * sc
    corr = np.asarray(dfc.get('shop', np.ones(sh.S)), float)
    want = np.asarray(sh.Rev_target, float) * corr
    out = np.zeros(sh.S)
    out[rs] = want[rs] / (365.0 * sc)
    if np.all(ach[rs] > 0) and np.isfinite(par.M):
        e = np.log(want[rs] / ach[rs])
        par.M *= float(np.sum(want[rs]) / np.sum(ach[rs]))
        if len(rs) > 1:
            step = np.clip(_mi('ss_u_gain_pin') * (1 - par.sigma) * (e - e.mean()), -0.5, 0.5)
            sh.u_s[rs] += step
            med = float(np.median(sh.u_s[rs]))
            sh.u_s[rs] -= med
            par.d_level += med
            _set_delta(cw)
    if nu > 0:
        par.AOV = float(rn[rs].sum()) / nu
    return out


def _defects_residual(cw, warm_res, warm_mk, ss_converged=True):
    """D108: corrections of the controlled steady state's targets from the warm-end residuals: shop_s *= Rev_s /
    Rev_s,warm (total revenue per M arrivals, as measured), conv *= conv / conv_warm; factors clipped to defect_clip;
    kept when the round's steady state did not converge."""
    par = cw.params
    rs = _rival_shops(cw, warm_mk)
    D = cw.diag.setdefault('calib', {})
    old = D.get('defect', {})
    shop = np.asarray(old.get('shop', np.ones(cw.shops.S)), float).copy()
    conv = float(old.get('conv', 1.0))
    if ss_converged:
        lo_c, hi_c = _mi('defect_clip')
        rn_w, rr_w, cv_w, _ = _size_stats(cw, warm_mk, warm_res)
        rev_w = 365.0 * (rn_w + rr_w) * _scale(warm_res, par)
        tgt = np.asarray(cw.shops.Rev_target, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            f = np.where(rev_w > 0, tgt / np.where(rev_w > 0, rev_w, 1.0), 1.0)
        shop[rs] *= np.clip(f[rs], lo_c, hi_c)
        conv *= float(np.clip(float(cw.targets['conv']) / cv_w if cv_w > 0 else 1.0, lo_c, hi_c))
    D['defect'] = dict(shop=shop, conv=conv, share=np.ones(cw.shops.S), rev=1.0)
    return D['defect']


def _defects(cw, ss_res, ss_mk, warm_res, warm_mk, ss_converged=True):
    """D108: warm-end corrections of the next round's controlled steady state (residual update, _defects_residual).
    ss_res / ss_mk are unused (rev 2 multiplied the ratios steady state / warm end into a running correction, which
    compounds the persistent warm-up transient every round and has no fixed point)."""
    return _defects_residual(cw, warm_res, warm_mk, ss_converged)


def _ss_guess(world, cw, market):
    """cold start of the fixed point: rival revenue at Rev_s / 365 spread over the shop's items, Zd = rev / delta_Z,
    G such that the median rival has a_aw = a_max s_aw (psi tracked in round 1), no customers."""
    it, sh, par = cw.items, cw.shops, cw.params
    Sn = sh.S
    riv = _rival_items(cw, market)
    rev = np.where(np.isfinite(sh.Rev_target), sh.Rev_target, 0.0) / 365.0 * (1 - par.rep)
    cnt = np.bincount(np.maximum(it.owner, 0), weights=riv.astype(float), minlength=Sn)
    units = np.where(riv, rev[np.maximum(it.owner, 0)] / np.maximum(cnt[np.maximum(it.owner, 0)], 1) / it.P_ref, 0.0)
    Zd = rev / DELTA_Z_DAY
    G = np.where(rev > 0, 1.0, 0.0)
    if np.isfinite(par.psi) and par.psi > 0:
        G = G * (-math.log(1 - float(cw.targets['s_aw'])) / par.psi)
    nL, nP = len(market.rcust.lam), len(market.rcust.p)
    return dict(units=units, Zd=Zd, G=G, mass=np.zeros((Sn, nL, nP)), seg_w=np.full((Sn, S.NSEG), 1.0 / S.NSEG),
                rev=rev, orders=rev / np.maximum(par.AOV, 1e-9), _cold=True)


def _materialise_reviews(world, cw, market, t):
    """s8 / D51: integer review history at the warm-up start -- nrev365 ~ Poisson(q_rev 365 units), older reviews
    ~ Poisson(q_rev 365 units (A_j - 1)), ages uniform, stars by inverse CDF of the item's star pmf (world-keyed)."""
    it, dy = cw.items, market.items
    riv = _rival_items(cw, market)
    ci = CATS.index(cw.c)
    pmf, _ = _exp_stars(cw)
    cdf = np.cumsum(pmf, axis=1)
    u = dy.units_ring[0]
    qr = np.nan_to_num(it.q_rev)
    A = np.where(np.isfinite(it.A_years), np.maximum(it.A_years, 1.0), 1.0)
    ids = np.flatnonzero(riv)
    key = lambda slot: C.stream_key(world.seed, C.WORLD_SCOPE, -92, C.Purpose.RIVAL_REVIEW, ci, 900 + slot)
    u1 = C.uniforms(key(0), ids)
    u2 = C.uniforms(key(1), ids)
    lam1 = qr[ids] * u[ids] * 365.0
    lam2 = lam1 * (A[ids] - 1.0)
    n1 = np.asarray(C._poisson_ppf(u1, lam1), int)
    n2 = np.asarray(C._poisson_ppf(u2, lam2), int)
    ring = np.zeros_like(dy.nrev_ring)
    rate_w = np.zeros(it.n)
    rate_ws = np.zeros(it.n)
    tau = SPEC['rating_tau']
    for a, j in enumerate(ids):
        nn = int(n1[a] + n2[a])
        if nn == 0:
            continue
        rid = (np.uint64(j) << np.uint64(24)) + np.arange(nn, dtype=np.uint64)
        ua = C.uniforms(key(2), rid)
        us = C.uniforms(key(3), rid)
        age = np.where(np.arange(nn) < n1[a], ua * 365.0, 365.0 + ua * 365.0 * (A[j] - 1.0))
        age_d = np.floor(age).astype(int)
        stars = 1 + np.searchsorted(cdf[j], us, side='right')
        stars = np.minimum(stars, 5)
        rec = age_d < 365
        np.add.at(ring[:, j], (int(t) - age_d[rec]) % 365, 1.0)
        wv = np.exp(-age / tau)
        rate_w[j] = wv.sum()
        rate_ws[j] = (wv * stars).sum()
    dy.nrev_ring[:] = ring
    dy.nrev365[:] = ring.sum(0)
    tot = np.zeros(it.n)
    tot[ids] = n1 + n2
    dy.nrev_total[:] = np.where(riv, tot, 0.0)
    dy.rate_w[:] = rate_w
    dy.rate_ws[:] = rate_ws


def steady_state(world, c, paths, opts=None, batch_shops=None, budget_mult=None, init=None, track=None,
                 materialise=True, max_iter=None):
    """analytic rival steady state at season 1 (DESIGN.md 3.2 step 1) -> state.MarketState at day -92 (end of day).
    Zd_s = rev_s,day / constants.DELTA_Z_DAY (D98), G_s = impressions flow / (1 - lambda_G), customer-grid stationary mass,
    expected reviews and stars.  batch_shops / budget_mult: one perturbed shop per batch row (own long-run ad elasticity
    e_LR, D57; R16 / R67 pass-fail statistics, D69) -- returns the batched steady-state revenue and contribution.

    Optional (WP5): init = a MarketState to warm-start from (its state is the fixed-point start; in batch mode the
    converged base); track = parameters that follow the fixed point (round 1: 'Zd_med', 'psi', 'theta');
    materialise = draw the integer review history (warm-up start)."""
    cw = world.cats[c]
    par = cw.params
    t = -92
    if batch_shops is not None:
        return _ss_batch(world, cw, paths, t, init, batch_shops, budget_mult)
    if track is None:
        track = ('Zd_med', 'psi', 'theta', 'level', 'u') if cw.diag.get('calib', {}).get('track', False) \
            else (('Zd_med', 'theta', 'level', 'u') if _mi('ss_track_theta') else ('Zd_med', 'level', 'u'))
    if init is None:
        mk = _new_market(world, cw, t)
        x0 = None
    else:
        mk = _clone(init)
        mk.day = t
        x0 = _x_of(cw, mk)
    x, res, info = _ss_iterate(world, cw, mk, paths, t, x0=x0, track=track,
                               max_iter=None if max_iter is None else int(max_iter))
    # repeat share per shop (D65) and the expected-state copy for warm starts
    P = _preg(cw, mk)
    ur = np.asarray(res.get('units_rep', np.zeros(cw.items.n)), float).reshape(-1)
    owner = np.maximum(cw.items.owner, 0)
    rr = np.bincount(owner, weights=np.nan_to_num(ur * P) * _rival_items(cw, mk), minlength=cw.shops.S)
    rt = np.asarray(res['revenue_shop'], float).reshape(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rep = np.where(rt > 0, rr / np.where(rt > 0, rt, 1.0), np.nan)
    par.rep_shop = rep
    rs = _rival_shops(cw, mk)
    par.rep = float(np.sum(rr[rs]) / max(np.sum(rt[rs]), 1e-300))
    expected = _clone(mk)
    if materialise:
        _materialise_reviews(world, cw, mk, t)
    mk.extra[_PRIV] = dict(ss_expected=expected, ss_x=x, ss_info=info, budgets=np.asarray(res['_budgets']).copy(),
                           ss_res={k: res[k] for k in ('units_new', 'units_rep', 'conv', 'arrivals', 'revenue_shop')
                                   if k in res})
    cw.diag.setdefault('calib', {}).setdefault('steady_state', []).append(info)
    return mk


def _x_of(cw, market):
    """state vector of a MarketState (inverse of _write_ss_state for the expected representation)."""
    sd = market.shops
    return dict(units=np.asarray(market.items.units_ring.mean(0), float), Zd=sd.Zd.copy(), G=sd.G.copy(),
                mass=market.rcust.mass.copy(), seg_w=market.rcust.seg_w.copy(), rev=sd.revenue_ring.mean(0),
                orders=sd.orders_total / np.maximum(365.0 * np.nan_to_num(cw.shops.age_years), 1e-9))


def _ss_batch(world, cw, paths, t, base, batch_shops, budget_mult):
    """rows of own-budget perturbations: shop batch_shops[r]'s head-term budgets x budget_mult[r], every other budget
    fixed at the base; each row a steady state warm-started from `base` (the converged expected steady state)."""
    if base is None:
        raise ValueError('batch steady state needs init= (the converged base steady state)')
    priv = base.extra.get(_PRIV, {})
    b0 = np.asarray(priv.get('budgets', base.ads.budget), float)
    B = len(batch_shops)
    Sn = cw.shops.S
    rev = np.zeros((B, Sn))
    contrib = np.zeros((B, Sn))
    spend = np.zeros((B, Sn))
    iters = []
    x0 = _x_of(cw, base)
    memo = {}                                                     # D120: identical budget rows solved once
    for r in range(B):
        s = int(batch_shops[r])
        bud = b0.copy()
        bud[:HEAD, s] *= float(budget_mult[r])
        key = bud.tobytes()
        if key in memo:                                           # e.g. a shop without head budget: +-1 % rows equal
            rev[r], contrib[r], spend[r], it_ = memo[key]         # the unperturbed row (bitwise-identical problem)
            iters.append(0)
            continue
        mk = _clone(base)
        mk.day = t
        xs = x0
        x, res, info = _ss_iterate(world, cw, mk, paths, t, x0=xs, budgets_fixed=bud, tol=_mi('elr_tol'),
                                   resort=False, n_plain=_mi('elr_plain_iters'))
        iters.append(info['iterations'])
        rev[r] = np.asarray(res['revenue_shop'], float).reshape(-1)
        u = np.asarray(res['units'], float).reshape(-1)
        contrib[r] = _contribution(cw, mk, u).reshape(-1)
        sp = res.get('spend')
        spend[r] = np.asarray(sp, float)[:HEAD].sum(0) if sp is not None else bud[:HEAD].sum(0)
        memo[key] = (rev[r].copy(), contrib[r].copy(), spend[r].copy(), info['iterations'])
    return dict(revenue=rev, contribution=contrib, spend=spend, iterations=iters)


def own_e_LR(world, c, base, paths, step=0.01):
    """D57: each active rival's own long-run ad elasticity (+-1 % own budgets, others fixed, analytic steady state) and
    its marginal ad return (R67).  base: converged expected steady-state MarketState.  Returns dict."""
    cw = world.cats[c]
    rs = _rival_shops(cw, base)
    shops = np.repeat(rs, 2)
    mult = np.tile([1 + step, 1 - step], len(rs))
    out = steady_state(world, c, paths, batch_shops=shops, budget_mult=mult, init=base)
    den = math.log(1 + step) - math.log(1 - step)
    e = np.full(cw.shops.S, np.nan)
    mr = np.full(cw.shops.S, np.nan)
    for i, s in enumerate(rs):
        rp, rm = out['revenue'][2 * i, s], out['revenue'][2 * i + 1, s]
        e[s] = (math.log(rp) - math.log(rm)) / den if rp > 0 and rm > 0 else np.nan
        dsp = out['spend'][2 * i, s] - out['spend'][2 * i + 1, s]
        dpi = out['contribution'][2 * i, s] - out['contribution'][2 * i + 1, s]
        mr[s] = dpi / dsp if abs(dsp) > 1e-12 else np.nan
    w = np.asarray(base.shops.revenue_ring.mean(0), float)
    ok = np.isfinite(e[rs])
    mean = _wmean(e[rs][ok], w[rs][ok]) if ok.any() else float('nan')
    return dict(e=e, mean=mean, marginal_return=mr, iterations=out['iterations'])


# =====================================================================================================================
# 6. warm-up (DESIGN 3.2 step 2)
# =====================================================================================================================
def warm_up(world, c, state, paths, record_history=True, cost_paths=None):
    """days -91..-1 with rivals.RivalMarket.step_day (world-keyed events) -> MarketState at the end of day -1, and the
    state.WarmHistory of the warm-up (public-page series, S_t, visits, first-slot CPC samples).

    Optional (WP5): cost_paths dict(month_start, cD) for the rivals' c_D,j(t) (default: the loop path c_D = m_j)."""
    cw = world.cats[c]
    it = cw.items
    mk = _clone(state)
    if _PRIV in state.extra:
        mk.extra[_PRIV] = state.extra[_PRIV]
    cp = cost_paths if cost_paths is not None else _loop_cost_paths(cw)
    rm = rivals.RivalMarket(world, cw, paths, cost_paths=cp)
    days = np.arange(-int(SPEC['warmup_days']), 0)
    ridx = np.flatnonzero(it.owner > 0)
    wh = S.WarmHistory.alloc(days, ridx, len(mk.ads.terms), cw.shops.S) if record_history else None
    for i, t in enumerate(days):
        rec = rm.step_day(mk, int(t), arrivals='expected', run_seed=C.WORLD_SCOPE) or {}
        mk.day = int(t)
        if wh is not None:
            _record_day(cw, mk, wh, i, int(t), rec)
    return mk, wh


def _record_day(cw, mk, wh, i, t, rec):
    dy = mk.items
    r = wh.rival_idx
    wh.p[i] = dy.p[r]
    wh.shipfee[i] = dy.shipfee[r]
    promo = dy.promo_until[r] >= t
    wh.strike[i] = np.where(promo, dy.regular_P[r] - dy.shipfee[r], np.nan)
    wh.in_stock[i] = dy.in_stock[r]
    wh.rating1[i] = np.round(_rating_eff(mk)[r], 1)
    wh.n_reviews[i] = np.round(dy.nrev_total[r]).astype(np.int32)
    wh.searches[i] = np.round(np.asarray(mk.ads.searches_exp, float))
    v = rec.get('visits')
    if isinstance(v, dict):
        v = v.get('visits')
    if v is not None:
        wh.visits[i] = np.asarray(v, float).reshape(-1)[:wh.visits.shape[1]]
    rv = rec.get('revenue_shop')
    if rv is not None:
        wh.revenue[i] = np.asarray(rv, float).reshape(-1)
    fs = rec.get('first_slot_cpc')
    for k in range(len(mk.ads.terms)):
        a = None
        if isinstance(fs, dict):
            a = fs.get(k)
        elif isinstance(fs, (list, tuple)) and k < len(fs):
            a = fs[k]
        elif mk.ads.first_slot_cpc and k < len(mk.ads.first_slot_cpc) and len(mk.ads.first_slot_cpc[k]):
            last = mk.ads.first_slot_cpc[k][-1]                 # WP4 stores (day, samples) entries
            if isinstance(last, tuple) and len(last) == 2:
                a = last[1] if int(last[0]) == int(t) else None
            else:
                a = last
        wh.first_slot_cpc[k].append(np.asarray(a if a is not None else [], float).reshape(-1))


# =====================================================================================================================
# 7. measurement primitives (expected values, frozen state, D6)
# =====================================================================================================================
def _ctx(world, c, market):
    cw = world.cats[c]
    it = cw.items
    rs = _rival_shops(cw, market)
    riv = _rival_items(cw, market)
    win = _in_window(cw, market)
    return dict(cw=cw, it=it, sh=cw.shops, par=cw.params, n=it.n, Sn=cw.shops.S, rs=rs, riv=riv, win=win,
                owner=np.asarray(it.owner, int), sub=np.asarray(it.sub, int), P=_preg(cw, market), t=int(market.day))


def _base(world, c, market, paths, **kw):
    x = _ctx(world, c, market)
    return x, _eng(world, x['cw'], market, paths, x['t'], P=x['P'], **kw)


def _shop_fd_rows(x, h):
    """P rows [2R, n]: shop s's totals x (1 + h), x (1 - h) (one shop per pair of rows)."""
    P = np.tile(x['P'], (2 * len(x['rs']), 1))
    for i, s in enumerate(x['rs']):
        m = x['owner'] == s
        P[2 * i, m] *= 1 + h
        P[2 * i + 1, m] *= 1 - h
    return P


def _E_from_rows(x, u, h, row0=0):
    den = math.log(1 + h) - math.log(1 - h)
    E = np.full(x['n'], np.nan)
    for i, s in enumerate(x['rs']):
        m = x['win'] & (x['owner'] == s)
        up, um = u[row0 + 2 * i, m], u[row0 + 2 * i + 1, m]
        with np.errstate(divide='ignore', invalid='ignore'):
            E[m] = -(np.log(up) - np.log(um)) / den
    return E


def shop_elasticities(world, c, market, paths, h=None):
    """E_j (shop-wide symmetric +-h difference of j's units, new + repeat) for in-window rival items; nan elsewhere."""
    h = INVENTED['fd_step'] if h is None else h
    x = _ctx(world, c, market)
    P = _shop_fd_rows(x, h)
    r = _eng_rows(world, x['cw'], market, paths, x['t'], len(P), row_kw=dict(P=P), units_only=True)
    return _E_from_rows(x, np.asarray(r['units']), h)


def _gruen_next(x, market):
    """m'_j [n]: the rival item that enters the K_vis window of (s, k) when in-window item j is out (the first item after
    the window in the display order; rivals are always in stock, D5); -1 when the cell holds <= K_vis items."""
    K = int(SPEC['K_vis'])
    nxt = np.full(x['n'], -1, np.int64)
    for (s, k), idx in market.display.items():
        if s < 1:
            continue
        idx = np.asarray(idx, np.int64)
        idx = idx[x['riv'][idx]]
        if len(idx) > K:
            nxt[idx[:K]] = idx[K]
    return nxt


def _gruen_rows(world, c, market, paths, chunk=None):
    """engine rows of the D112 decomposition: row 0 = C (all in), rows 1..nj = C'_j (j out, window refilled),
    then one row W_j = C + m'_j (m'_j forced into the window, j in) for every j whose cell is full.  Returns the per-row
    units_new, in-stock inclusive values Ab, Ib, the base consideration marginals, repeat purchases per (seg, s, k), the
    stock-blind inclusive values and e = exp(v / l2) of the base row."""
    x = _ctx(world, c, market)
    n = x['n']
    js = np.flatnonzero(x['win'])
    nxt = _gruen_next(x, market)
    wj = np.flatnonzero(nxt[js] >= 0)                       # positions in js with a refill item
    nj, nw = len(js), len(wj)
    B = 1 + nj + nw
    av = np.ones((B, n), bool)
    av[1 + np.arange(nj), js] = False
    fw = np.zeros((B, n), bool)
    fw[1 + nj + np.arange(nw), nxt[js[wj]]] = True
    wrow = np.zeros(nj, np.int64)                           # W row of each j (0 = C when no refill)
    wrow[wj] = 1 + nj + np.arange(nw)
    chunk = int(chunk or _mi('engine_chunk'))
    Un, Ab, Ib = [], [], []
    base = None
    for a in range(0, B, chunk):
        b = min(B, a + chunk)
        r = _eng(world, x['cw'], market, paths, x['t'], P=x['P'][None, :], avail=av[a:b], force_win=fw[a:b])
        Un.append(np.asarray(r['units_new'], float))
        tb = r.get('tables')
        rep = r.get('repeat')
        if tb is None or rep is None or rep.get('pur') is None:
            # an engine without the consideration tables (the WP5 reference engine of the tests): new shoppers only
            Ab.append(None)
            if base is None:
                base = dict(pur=None)
            continue
        Ab.append(np.asarray(tb.extra['Ab'], float))
        Ib.append(np.asarray(tb.extra['Ib'], float))
        if base is None:
            base = dict(qb=np.asarray(tb.extra['qb'], float)[0], Ib_all=np.asarray(tb.extra['Ib_all'], float)[0],
                        pur=np.asarray(rep['pur'], float)[0], units_rep=np.asarray(r['units_rep'], float)[0],
                        l1=float(tb.extra['l1']), l2=float(tb.extra['l2']), region=bool(tb.extra['region']))
    if base.get('pur') is None or any(a is None for a in Ab):
        base['pur'] = None
        return x, js, wrow, nxt, np.concatenate(Un, 0), None, None, base
    v = demand.utility(x['cw'], market, paths, x['t'], -1, _opts(P=x['P']), world=world, xi=False)
    base['e'] = np.exp(np.asarray(v, float) / base['l2'])                                 # [3, n]
    return x, js, wrow, nxt, np.concatenate(Un, 0), np.concatenate(Ab, 0), np.concatenate(Ib, 0), base


def _gruen_parts(world, c, market, paths, population='all'):
    """D112 stockout destinations of the shoppers who would have bought in-window rival item j, item out one at a
    time, weighted by j's units (D37), split by population.

    s4 shows the shopper the shop without j and with the next item m' of the display order inside the K_vis window.
    The s4 formula [Pr(m | j out) - Pr(m | j in)] / Pr(j | j in) is then a NET flow: m' also draws shoppers who would
    not have bought j, so the 'own' term can exceed 1 and the rival / none terms turn negative.  The would-be buyers
    of j are followed exactly (any RUM): with W = C + m', j's buyers in C are (a) j's buyers in W, who re-choose by the
    removal flows Pr(a | C') - Pr(a | W) (a in C' = W - j), and (b) the buyers of m' in W who would pick j in C, mass
    Pr(j | C) - Pr(j | W), who stay at m'.  Every flow is >= 0 and they add up to Pr(j | C); without a refill item
    W = C and this is the s4 formula.

    New shoppers: the flows are linear in the engine's expected units (rows C, C'_j, W_j).  Returning customers (s4
    second rule): j is chosen in the shop's stock-blind window, then a rival consideration set R is drawn with the new
    shoppers' marginals and the same decomposition is applied in {s} + R per R (ratio per R, weight q(R)).
    Returns dict(own, rival, none, new=(own, rival, none, weight), rep=(...), net_spec=(own, rival) (the s4 net formula
    on new shoppers, for the record), n_refill, w_refill)."""
    x, js, wrow, nxt, Un, Ab, Ib, base = _gruen_rows(world, c, market, paths)
    own_s = x['owner']
    riv = x['riv']
    nj = len(js)
    oj = own_s[js]
    kj = x['sub'][js]
    rows = 1 + np.arange(nj)
    same = own_s[None, :] == oj[:, None]
    notj = np.arange(x['n'])[None, :] != js[:, None]
    dC = Un[rows] - Un[wrow]                                                               # [nj, n] C' - W
    own_new = (Un[0, js] - Un[wrow, js]) + (dC * (same & notj)).sum(1)
    riv_new = (dC * (~same & riv[None, :])).sum(1)
    w_new = Un[0, js]
    # s4 net formula (C' - C) on new shoppers, as the rev-2 measurement did
    dN = Un[rows] - Un[0][None, :]
    net_own = float((dN * (same & notj)).sum() / max(w_new.sum(), 1e-300))
    net_riv = float((dN * (~same & riv[None, :])).sum() / max(w_new.sum(), 1e-300))
    # returning customers
    own_rep = np.zeros(nj)
    riv_rep = np.zeros(nj)
    w_rep = np.zeros(nj)
    bnd = np.zeros(2)                      # sum of would-be-buyer mass with another rival shop in the set (new, rep)
    pur = base['pur']
    if population in ('all', 'rep') and pur is not None:
        l1, l2 = base['l1'], base['l2']
        qb, Iall, e = base['qb'], base['Ib_all'], base['e']
        Sn = x['Sn']
        for i, j in enumerate(js.tolist()):
            s, k = int(oj[i]), int(kj[i])
            r1, rw = 1 + i, int(wrow[i])
            others = [t for t in range(1, Sn) if t != s and qb[t, k] > 0 and Ab[0, 0, t, k] > 0]
            m = len(others)
            bm = ((np.arange(2 ** m)[:, None] >> np.arange(m)[None, :]) & 1).astype(bool)          # [2^m, m]
            qo = qb[others, k] if m else np.zeros(0)
            pR = np.prod(np.where(bm, qo[None, :], 1 - qo[None, :]), axis=1) if m else np.ones(1)
            nonempty = bm.any(1) if m else np.zeros(1, bool)
            for g in range(S.NSEG):
                if Iall[g, s, k] <= 0 or pur[g, s, k] <= 0:
                    continue
                wg = pur[g, s, k] * e[g, j] / Iall[g, s, k]                  # would-be buyers of j (stock-blind)
                Dr = (bm * Ab[0, g, others, k][None, :]).sum(1) if m else np.zeros(1)
                AC, Ac, AW = Ab[0, g, s, k], Ab[r1, g, s, k], Ab[rw, g, s, k]
                IC, IW = Ib[0, g, s, k], Ib[rw, g, s, k]
                ej = e[g, j]
                # rival-share bound: a would-be buyer can only go to another rival that is in his set
                with np.errstate(divide='ignore', invalid='ignore'):
                    DCb = AC + Dr
                    pjb = (DCb ** l1 / (1 + DCb ** l1)) * AC / DCb * ej / IC * pR
                if np.isfinite(pjb).all() and pjb.sum() > 0:
                    bnd[0] += float(w_new[i]) / S.NSEG * float((pjb * nonempty).sum() / pjb.sum())
                bnd[1] += wg * float(pR @ nonempty)

                def pi(D):
                    Dl = np.where(D > 0, D, 0.0) ** l1
                    return Dl / (1 + Dl)
                DC, Dc, DW = AC + Dr, Ac + Dr, AW + Dr
                with np.errstate(divide='ignore', invalid='ignore'):
                    pjC = pi(DC) * AC / DC * ej / IC
                    pjW = pi(DW) * AW / DW * ej / IW
                    oc = np.where(Dc > 0, pi(Dc) * Ac / Dc, 0.0)                 # own others in C' (j absent)
                    ow = pi(DW) * AW / DW * (IW - ej) / IW
                    rc = np.where(Dc > 0, pi(Dc) * Dr / Dc, 0.0)
                    rw_ = pi(DW) * Dr / DW
                    # exact flows are in [0, 1] (RUM); the clip only removes cancellation noise of items whose
                    # within-shop share is ~1e-15 (strong nesting), where (oc - ow) / pjC amplifies rounding
                    fo = np.clip(np.where(pjC > 0, (pjC - pjW + oc - ow) / pjC, 0.0), 0.0, 1.0)
                    fr = np.clip(np.where(pjC > 0, (rc - rw_) / pjC, 0.0), 0.0, 1.0 - fo)
                own_rep[i] += wg * float(pR @ fo)
                riv_rep[i] += wg * float(pR @ fr)
                w_rep[i] += wg

    def tri(o, r, w):
        W = float(w.sum())
        if W <= 0:
            return (float('nan'),) * 3 + (0.0,)
        return (float(o.sum()) / W, float(r.sum()) / W, 1 - float(o.sum() + r.sum()) / W, W)
    new = tri(own_new, riv_new, w_new)
    rep = tri(own_rep, riv_rep, w_rep)
    if population == 'new':
        tot = new
    elif population == 'rep':
        tot = rep
    else:
        tot = tri(own_new + own_rep, riv_new + riv_rep, w_new + w_rep)
    refill = nxt[js] >= 0
    wtot = w_new + w_rep
    wn, wr_ = float(w_new.sum()), float(w_rep.sum())
    rival_bound = float((bnd[0] + bnd[1]) / (wn + wr_)) if (pur is not None and wn + wr_ > 0) else float('nan')
    return dict(own=tot[0], rival=tot[1], none=tot[2], new=new, rep=rep, net_spec=(net_own, net_riv),
                rival_bound=rival_bound,
                n_refill=int(refill.sum()), w_refill=float(wtot[refill].sum() / max(wtot.sum(), 1e-300)),
                units_rep_check=float(base['units_rep'][js].sum()) if 'units_rep' in base else float('nan'),
                w_rep_sum=float(w_rep.sum()))


def _gruen(world, c, market, paths):
    """D37 / D112 stockout destinations (own, rival, none) of rivals' would-be buyers (new + returning customers)."""
    g = _gruen_parts(world, c, market, paths, population=_mi('gruen_population'))
    return g['own'], g['rival'], g['none']


def _beta_responses(world, c, market, paths, h=None):
    """item-level symmetric responses (s3, You 2015 at the item level): rating x (1 +- h) and nrev365 x (1 +- h) of one
    item per row through dv at the current beta_r / beta_n.  Returns (e_rating, e_nrev, base units)."""
    h = INVENTED['fd_step'] if h is None else h
    x = _ctx(world, c, market)
    par, n = x['par'], x['n']
    js = np.flatnonzero(x['win'])
    nj = len(js)
    n0 = SPEC['n0']
    nr = np.asarray(market.items.nrev365, float)[js]
    dv = np.zeros((1 + 4 * nj, n))
    ar = np.arange(nj)
    dv[1 + 4 * ar, js] = par.beta_r * math.log(1 + h)
    dv[2 + 4 * ar, js] = par.beta_r * math.log(1 - h)
    dv[3 + 4 * ar, js] = par.beta_n * (np.log(n0 + nr * (1 + h)) - np.log(n0 + nr))
    dv[4 + 4 * ar, js] = par.beta_n * (np.log(n0 + nr * (1 - h)) - np.log(n0 + nr))
    r = _eng_rows(world, x['cw'], market, paths, x['t'], len(dv), row_kw=dict(dv=dv), P=x['P'][None, :],
                  units_only=True)
    u = np.asarray(r['units'], float)
    den = math.log(1 + h) - math.log(1 - h)
    base = u[0, js]
    with np.errstate(divide='ignore', invalid='ignore'):
        rr = (np.log(u[1 + 4 * ar, js]) - np.log(u[2 + 4 * ar, js])) / den
        rn = (np.log(u[3 + 4 * ar, js]) - np.log(u[4 + 4 * ar, js])) / den
    ok = np.isfinite(rr) & np.isfinite(rn) & (base > 0)
    return _wmean(rr[ok], base[ok]), _wmean(rn[ok], base[ok]), base


def _pbar(cw, paths, t):
    try:
        cpi = paths.s['cpi']
        return np.asarray(cw.items.P_ref, float) * float(cpi[paths.ix(t)]) / float(cpi[paths.ix(0)])
    except (AttributeError, KeyError, TypeError):
        return np.asarray(cw.items.P_ref, float)


class _Promo:
    """D55 single-item promotion weeks of every in-window rival item (one item per batch row), noise-free; the pref
    recursion and deal_days_90 of s3 are iterated here and the deal / loss terms enter through dv (port of v0.4 _promo)."""

    def __init__(self, world, c, market, paths):
        self.world, self.c, self.market, self.paths = world, c, market, paths
        x = self.x = _ctx(world, c, market)
        self.js = np.flatnonzero(x['win'])
        self.nj = len(self.js)
        self.pbar = _pbar(x['cw'], paths, x['t'])[self.js]
        r = _eng(world, x['cw'], market, paths, x['t'], P=x['P'], units_only=True)
        self.u0 = np.asarray(r['units'], float).reshape(-1)[self.js]
        self.P0 = x['P'][self.js]
        self._week = None

    def _day(self, Pj, ex):
        x = self.x
        nj, n = self.nj, x['n']
        P = np.tile(x['P'], (nj, 1))
        P[np.arange(nj), self.js] = Pj
        dv = np.zeros((nj, n))
        dv[np.arange(nj), self.js] = ex
        r = _eng_rows(self.world, x['cw'], self.market, self.paths, x['t'], nj, row_kw=dict(P=P, dv=dv),
                      units_only=True)
        return np.asarray(r['units'], float)[np.arange(nj), self.js]

    def _step_pref(self, lpref, Pj, q):
        rho = float(self.world.targets['rho_ref'])
        w = (1 - rho) * np.minimum(1.0, q / np.maximum(self.u0, 1e-300))
        return (1 - w) * lpref + w * np.log(np.minimum(Pj, SPEC['pref_cap'] * np.exp(lpref)))

    def _deal(self, Pj, lpref):
        dmin, dref = INVENTED['d_min'], SPEC['d_ref']
        dp = np.maximum(0.0, 1 - Pj / np.exp(lpref))
        return np.where(dp >= dmin - 1e-12, np.minimum(1.0, (dp - dmin) / (dref - dmin)), 0.0)

    def week(self, beta_deal):
        """the 7 promotion days at beta_deal -> (units [7, nj], end state (lpref, ddays))."""
        Sp = SPEC
        lpref = np.log(self.P0)
        dd = np.zeros(self.nj)
        out = []
        Pj = self.P0 * (1 - Sp['promo_week_depth'])
        for d in range(int(Sp['promo_week_days'])):
            deal = self._deal(Pj, lpref)
            ex = beta_deal * deal * np.exp(-INVENTED['f_deal'] * dd)
            q = self._day(Pj, ex)
            out.append(q)
            dd += deal > 0
            lpref = self._step_pref(lpref, Pj, q)
        return np.array(out), (lpref, dd)

    def dummy(self, beta_deal, E_own):
        u, _ = self.week(beta_deal)
        lift = u.sum(0) / (u.shape[0] * self.u0)
        d = np.log(lift) - E_own * math.log(1 / (1 - SPEC['promo_week_depth']))
        ok = np.isfinite(d) & (self.u0 > 0)
        return _wmean(d[ok], self.u0[ok]), d

    def dip(self, beta_deal, lam, week=None):
        """post-promotion dip (56 days) / promotion gain, summed over the items; lambda per item min(lam, 0.74 alpha)."""
        u, (lpref, dd) = self.week(beta_deal) if week is None else week
        gain = float((u - self.u0[None, :]).sum())
        alpha = np.asarray(self.x['cw'].items.alpha, float)[self.js]
        lam_j = np.minimum(lam, SPEC['lam_loss_cap'] * alpha)
        dip = 0.0
        for d in range(int(INVENTED['dip_post_days'])):
            ex = -lam_j * np.maximum(0.0, (self.P0 - np.exp(lpref)) / self.pbar)
            q = self._day(self.P0, ex)
            dip += float((self.u0 - q).sum())
            lpref = self._step_pref(lpref, self.P0, q)
        return dip / gain if gain > 0 else float('nan')


def _len_rows(x, market, vals):
    """leniency override rows [2R, S]: shop s at vals[0] / vals[1] (callable of the base value or a number)."""
    L0 = np.asarray(market.shops.leniency, float)
    rows = np.tile(L0, (2 * len(x['rs']), 1))
    for i, s in enumerate(x['rs']):
        for a in (0, 1):
            v = vals[a]
            rows[2 * i + a, s] = v(L0[s]) if callable(v) else v
    return rows


def _lift_len(world, c, market, paths):
    x = _ctx(world, c, market)
    L = _len_rows(x, market, (1.0, 0.0))
    r = _eng_rows(world, x['cw'], market, paths, x['t'], len(L), row_kw=dict(leniency=L), P=x['P'][None, :],
                  units_only=True)
    u = np.asarray(r['units'], float)
    lifts, w = [], []
    for i, s in enumerate(x['rs']):
        m = x['riv'] & (x['owner'] == s)
        a, b = float(u[2 * i, m].sum()), float(u[2 * i + 1, m].sum())
        if a > 0 and b > 0:
            lifts.append(math.log(a / b))
            w.append(float(np.nan_to_num(x['sh'].Rev_target[s])))
    return _wmean(lifts, w)


def _return_stats(world, c, market, paths, units=None, len_units=None):
    """(mean rival return rate (units-weighted), stationarity statistic sum w dpi/dlen / sum w pi) at the current rho0 /
    rho_pol.  units / len_units (the +-len_fd rows) may be passed to avoid engine calls."""
    x = _ctx(world, c, market)
    cw = x['cw']
    eps = _mi('len_fd')
    if units is None:
        units = np.asarray(_eng(world, cw, market, paths, x['t'], P=x['P'], units_only=True)['units'], float)
    units = np.asarray(units, float).reshape(-1)
    L = _len_rows(x, market, (lambda v: v + eps, lambda v: v - eps))
    if len_units is None:
        r = _eng_rows(world, cw, market, paths, x['t'], len(L), row_kw=dict(leniency=L), P=x['P'][None, :],
                      units_only=True)
        len_units = np.asarray(r['units'], float)
    rr = _ret_rate_items(cw)
    m = x['riv'] & np.isfinite(rr)
    rate = _wmean(rr[m], units[m])
    pi = _contribution(cw, market, len_units, L)                         # [2R, S]
    pi0 = _contribution(cw, market, units).reshape(-1)
    w = np.nan_to_num(np.asarray(x['sh'].Rev_target, float))
    num = den = 0.0
    for i, s in enumerate(x['rs']):
        num += w[s] * (pi[2 * i, s] - pi[2 * i + 1, s]) / (2 * eps)
        den += w[s] * pi0[s]
    return rate, (num / den if den != 0 else float('nan')), units, len_units


def _template_pairs(x, market, js):
    """(j, host, k) for every template j and every active rival shop with listed items in k(j)."""
    hosts = {}
    for s in x['rs']:
        for k in np.unique(x['sub'][x['riv'] & (x['owner'] == s)]):
            hosts.setdefault(int(k), []).append(int(s))
    pairs = []
    for j in js:
        k = int(x['sub'][j])
        for h in hosts.get(k, []):
            pairs.append((int(j), h, k))
    return pairs


def _pack(pairs):
    """rows of (j, host) pairs, at most one pair per subcategory per row.  Returns (rows, row_of_pair)."""
    byk = {}
    for i, (j, h, k) in enumerate(pairs):
        byk.setdefault(k, []).append(i)
    nrow = max((len(v) for v in byk.values()), default=0)
    rows = [[] for _ in range(nrow)]
    row_of = np.zeros(len(pairs), int)
    for k in sorted(byk):
        for r, i in enumerate(byk[k]):
            rows[r].append(i)
            row_of[i] = r
    return rows, row_of


class _TemplateState:
    """s11.1 step 8 calibration state of a set of templates: each (j, host) pair inserted first in the host's display of
    k(j) (extra_items), u_s = 0 (dv = -u_owner for rival items), P = P_ref, rating / reviews = host median of k, no
    cold-start terms (unless cold_start=True)."""

    def __init__(self, world, c, market, paths, js):
        self.world, self.c, self.market, self.paths = world, c, market, paths
        x = self.x = _ctx(world, c, market)
        self.js = np.asarray(js, int)
        self.pairs = _template_pairs(x, market, self.js)
        self.rows, self.row_of = _pack(self.pairs)
        self.nrow = len(self.rows)
        n = x['n']
        dy = market.items
        rat = _rating_eff(market)
        self.base_rating, self.base_n365, self.base_ntot = rat, np.asarray(dy.nrev365, float), \
            np.asarray(dy.nrev_total, float)
        med, sbar = {}, {}
        for (j, h, k) in self.pairs:
            if (h, k) not in med:
                m = x['riv'] & (x['owner'] == h) & (x['sub'] == k)
                med[(h, k)] = (float(np.median(rat[m])), float(np.median(dy.nrev365[m])),
                               float(np.median(dy.nrev_total[m])))
                mw = m & (np.asarray(dy.rate_w, float) > 0)
                sbar[(h, k)] = float(np.median(np.asarray(dy.rate_ws, float)[mw] / np.asarray(dy.rate_w, float)[mw])) \
                    if mw.any() else SPEC['rating_prior']
        self.med, self.sbar = med, sbar
        r0 = _eng(world, x['cw'], market, paths, x['t'], P=x['P'])
        vis = np.asarray(r0.get('visits', np.ones(x['Sn'])), float).reshape(-1)
        self.w_pair = np.array([max(vis[h], 0.0) for (j, h, k) in self.pairs])
        self.extra = [[(self.pairs[i][0], self.pairs[i][1]) for i in row] for row in self.rows]
        self.j_idx = np.array([p[0] for p in self.pairs], int)
        self.h_idx = np.array([p[1] for p in self.pairs], int)
        self.k_idx = np.array([p[2] for p in self.pairs], int)
        # where each template's pairs are
        self.tpl_of_pair = np.searchsorted(self.js, self.j_idx) if len(self.js) else np.zeros(0, int)

    def _rows_kw(self, mult=None, nrev=None):
        x = self.x
        n, B = x['n'], self.nrow
        it, sh = x['cw'].items, x['cw'].shops
        P = np.tile(x['P'], (B, 1))
        dv = np.zeros((B, n))
        rat = np.tile(self.base_rating, (B, 1))
        n365 = np.tile(self.base_n365, (B, 1))
        ntot = np.tile(self.base_ntot, (B, 1))
        for i, (j, h, k) in enumerate(self.pairs):
            r = self.row_of[i]
            P[r, j] = it.P_ref[j]
            if mult is not None:
                m = x['riv'] & (x['owner'] == h) & (x['sub'] == k)
                P[r, m] *= mult
                P[r, j] *= mult
            if it.owner[j] >= 1:
                dv[r, j] = -float(np.nan_to_num(sh.u_s[it.owner[j]]))
            a, b, cc = self.med[(h, k)]
            if nrev is None:
                rat[r, j] = a
            else:
                # D117: s3 rating_eff of an item with nrev fresh reviews = (m 4.0 + nrev sbar) / (m + nrev), sbar = the
                # host's median mean star of k (0 reviews -> the prior 4.0 exactly)
                mr, pr = SPEC['rating_m'], SPEC['rating_prior']
                rat[r, j] = (mr * pr + nrev * self.sbar[(h, k)]) / (mr + nrev)
            n365[r, j] = b if nrev is None else nrev
            ntot[r, j] = cc if nrev is None else nrev
        return dict(P=P, dv=dv, rating_eff=rat, nrev365=n365, nrev_total=ntot, extra_items=list(self.extra))

    def evaluate(self, mult=None, nrev=None, cold_start=False, full=False):
        """units of every pair [n_pairs] (and theta [n_pairs, 3] when full)."""
        x = self.x
        kw = self._rows_kw(mult, nrev)
        r = _eng_rows(self.world, x['cw'], self.market, self.paths, x['t'], self.nrow, row_kw=kw,
                      cold_start=cold_start, units_only=not full)
        u = np.asarray(r['units'], float)[self.row_of, self.j_idx]
        if not full:
            return u
        th = np.asarray(r['theta'], float)                               # [B, 3, S, 9]
        thp = th[self.row_of, :, self.h_idx, self.k_idx]                  # [n_pairs, 3]
        return u, thp

    def per_template(self, v):
        """host-weighted mean of a pair quantity v [n_pairs, ...] per template -> [len(js), ...]."""
        v = np.asarray(v, float)
        out = np.zeros((len(self.js),) + v.shape[1:])
        wsum = np.zeros(len(self.js))
        np.add.at(out, self.tpl_of_pair, v * self.w_pair.reshape((-1,) + (1,) * (v.ndim - 1)))
        np.add.at(wsum, self.tpl_of_pair, self.w_pair)
        with np.errstate(invalid='ignore', divide='ignore'):
            return out / wsum.reshape((-1,) + (1,) * (v.ndim - 1))

    def elasticity(self, h=None):
        """arrival-weighted shop-wide elasticity per template [len(js)]."""
        h = INVENTED['fd_step'] if h is None else h
        up = self.evaluate(1 + h)
        um = self.evaluate(1 - h)
        den = math.log(1 + h) - math.log(1 - h)
        with np.errstate(divide='ignore', invalid='ignore'):
            e = -(np.log(up) - np.log(um)) / den
        return self.per_template(np.where(np.isfinite(e), e, np.nan))


def _beta0_sample(cw):
    it = cw.items
    per = int(_mi('beta0_templates_per_sub'))
    out = []
    for k in range(S.NSUB):
        js = np.flatnonzero((it.owner == -1) & (it.sub == k))
        js = js[np.argsort(np.asarray(it.list_rank)[js], kind='stable')]
        out.extend(js[:per].tolist())
    return np.array(sorted(out), int)


def _beta0_ratio(world, c, market, paths, ts=None):
    """median over the template sample of units(nrev = 5) / units(nrev = 0) in the calibration state with cold-start
    terms on (s3 beta_0 target 2.0)."""
    cw = world.cats[c]
    if ts is None:
        ts = _TemplateState(world, c, market, paths, _beta0_sample(cw))
    if not len(ts.pairs):
        return float('nan'), ts
    a5, a0 = _mi('beta0_arms')
    u5 = ts.per_template(ts.evaluate(nrev=a5, cold_start=True))
    u0 = ts.per_template(ts.evaluate(nrev=a0, cold_start=True))
    with np.errstate(divide='ignore', invalid='ignore'):
        rr = u5 / u0
    rr = rr[np.isfinite(rr)]
    return (float(np.median(rr)) if len(rr) else float('nan')), ts


# =====================================================================================================================
# 8. measure (DESIGN 3.2 step 3)
# =====================================================================================================================
def _entry(name, target, achieved, ok_override=None):
    kind, tol = TOL[name]
    if isinstance(target, tuple):
        err = float(max(abs(a - b) for a, b in zip(achieved, target)))
    elif kind == 'rel':
        err = abs(float(achieved) / float(target) - 1) if target else abs(float(achieved))
    else:
        err = abs(float(achieved) - float(target))
    ok = bool(np.isfinite(err) and err < tol)
    if ok_override is not None:
        ok = bool(ok_override)
    return (target, achieved, err, ok)


def _ss_base(world, c, market, paths):
    """the round's converged expected steady state (private cache), or a fresh one."""
    priv = market.extra.get(_PRIV, {})
    base = priv.get('ss_expected')
    if base is None:
        ss = steady_state(world, c, paths, init=market, track=(), materialise=False)
        base = ss.extra[_PRIV]['ss_expected']
        base.extra[_PRIV] = dict(budgets=ss.extra[_PRIV]['budgets'])
        market.extra.setdefault(_PRIV, {})['ss_expected'] = base
    else:
        base.extra.setdefault(_PRIV, {}).setdefault('budgets', priv.get('budgets', base.ads.budget))
    return base


def measure(world, c, state, paths):
    """all targets of TARGETS on the warm-end state with expected values (DESIGN.md 3.2 table).  Returns dict
    name -> (target, achieved, rel_err, ok)."""
    cw = world.cats[c]
    par, T = cw.params, world.targets
    # D115: s7 theta_ref (rivals) is "the value at the end of the warm-up" -- of THIS warm-end state, so every
    # measurement sees repeat acceptance 0.5 at the calibration point (block B's solves already sync it, D64).  Rev 2
    # measured round r + 1 with the theta_ref set at the end of round r's block B on the previous frozen state
    # (world 1 occasion-weighted acceptance 0.53 / 0.46 / 0.82, deal dummy biased by up to 0.05)
    x0, r00 = _base(world, c, state, paths)
    _sync_theta(cw, r00.get('theta'))
    x, r0 = _base(world, c, state, paths)
    out = {}
    # E_j
    E = shop_elasticities(world, c, state, paths)
    state.extra.setdefault(_PRIV, {})['E_warm'] = E.copy()          # D133 residual form (read by the loop)
    m = x['win'] & np.isfinite(E)
    rel = np.abs(E[m] / cw.items.E[m] - 1) if m.any() else np.array([np.inf])
    out['E'] = (1.0, float(np.max(rel)), float(np.max(rel)), bool(np.max(rel) < SPEC['tol_rel']))
    # conversion, revenue
    conv = float(np.asarray(r0['conv']).reshape(-1)[0])
    out['conv'] = _entry('conv', float(cw.targets['conv']), conv)
    sc = _scale(r0, par)
    rev = 365.0 * np.asarray(r0['revenue_shop'], float).reshape(-1) * sc
    rr = np.abs(rev[x['rs']] / cw.shops.Rev_target[x['rs']] - 1)
    out['Rev'] = (1.0, float(np.max(rr)), float(np.max(rr)), bool(np.max(rr) < SPEC['tol_rel']))
    # Gruen
    tg = (float(cw.targets.get('gruen_own', SPEC['gruen_own'])), float(cw.targets.get('gruen_rival', SPEC['gruen_rival'])))
    g = _gruen(world, c, state, paths)
    fb = cw.diag.get('calib', {}).get('gruen_fallback', False)
    e_g = _entry('gruen', tg, g[:2])
    flagged, d128_ok, d128_why = _d128_check(cw, float(g[0]))
    cw.diag.setdefault('calib', {})['gruen_d128_check'] = d128_why
    if flagged and d128_ok:
        # D128: own 45 % not reachable in the stable region -> closest point, Gruen counts as met (s11.3 step 4) while
        # the warm end reproduces that point and the own gap is within d128_own_floor (rev 1); the warm-end own gap is
        # the reported error
        e_g = (e_g[0], e_g[1], abs(g[0] - tg[0]), True)
    elif flagged and not d128_why.startswith('stale'):
        e_g = (e_g[0], e_g[1], abs(g[0] - tg[0]), False)        # D128 rev 1: own gap beyond the floor -> not met
    elif flagged:
        pass                                                    # stale flag: strict measurement (both shares)
    elif fb:
        e_g = (e_g[0], e_g[1], abs(g[0] - tg[0]), bool(abs(g[0] - tg[0]) < TOL['gruen'][1]))
    out['gruen'] = e_g
    # rating / review-count elasticities
    er, en, _ = _beta_responses(world, c, state, paths)
    out['e_rating'] = _entry('e_rating', float(T['e_rating']), er)
    out['e_nrev'] = _entry('e_nrev', float(T['e_nrev']), en)
    # beta_0 ratio
    b0, _ = _beta0_ratio(world, c, state, paths)
    bound = float(par.beta_0) == 0.0 and np.isfinite(b0) and b0 >= SPEC['beta0_ratio']
    out['beta0_ratio'] = _entry('beta0_ratio', SPEC['beta0_ratio'], b0,
                                ok_override=bool(b0 <= SPEC['beta0_range'][1]) if bound else None)   # D118
    # promotion dummy and dip (single-item weeks, D55)
    pr = _Promo(world, c, state, paths)
    E_own = _own_el(world, cw, state, paths, x['t'], pr.js)
    dm, _ = pr.dummy(par.beta_deal, E_own)
    out['deal'] = _entry('deal', SPEC['deal_coef'], dm)
    capped = cw.diag.get('calib', {}).get('loss_note', 'solved') != 'solved'
    dip = pr.dip(par.beta_deal, par.lambda_loss)
    out['dip'] = _entry('dip', float(cw.targets['dip']), dip, ok_override=True if capped else None)
    # returns, leniency stationarity, lift
    rate, stat, _, _ = _return_stats(world, c, state, paths, units=np.asarray(r0['units']).reshape(-1))
    out['return_rate'] = _entry('return_rate', float(par.ret), rate)
    out['len_stat'] = (0.0, stat, abs(stat), bool(abs(stat) < TOL['len_stat'][1]))
    out['lift_len'] = _entry('lift_len', float(T['lift_len']), _lift_len(world, c, state, paths))
    # repeat52
    out['repeat52'] = _entry('repeat52', float(cw.targets['repeat52']), _repeat52(cw))
    # click-weighted head-term CPC of rivals
    out['cpc'] = _entry('cpc', float(par.cpc_ref) * _cidx(paths, x['t']), _rival_cpc(x, r0))
    # awareness saturation
    gmed = float(np.median(state.shops.G[x['rs']]))
    out['s_aw'] = _entry('s_aw', float(cw.targets['s_aw']), 1 - math.exp(-float(par.psi) * gmed))
    # own long-run ad elasticity (steady state, D57)
    base = _ss_base(world, c, state, paths)
    el = own_e_LR(world, c, base, paths)
    par.e_LR_own = el['e']
    # D106: an infeasible awareness block (no root of e_LR(a_max) on the controlled base) keeps the closest a_max and
    # counts as met, like the Gruen fallback; s14 "认知块可行率" reports the rate (R17)
    infeas = not cw.diag.get('calib', {}).get('a_max_feasible', True)
    out['e_LR'] = _entry('e_LR', float(T['e_LR']), el['mean'], ok_override=True if infeas else None)
    # organic share
    out['share_org'] = _entry('share_org', float(cw.targets['share_org']), _share_org(x, r0))
    return out


def _cidx(paths, t):
    try:
        return float(paths.s['cpc_index'][paths.ix(t)])
    except (AttributeError, KeyError, TypeError):
        return 1.0


def _rival_cpc(x, res):
    cl = np.asarray(res.get('clicks', np.zeros((HEAD, x['Sn']))), float)[:HEAD][:, x['rs']]
    sp = np.asarray(res.get('spend', np.zeros((HEAD, x['Sn']))), float)[:HEAD][:, x['rs']]
    return float(sp.sum() / cl.sum()) if cl.sum() > 0 else float('nan')


def _share_org(x, res):
    """D116 s2: among the times rivals are considered by NEW shoppers, the share drawn by the organic path (measure,
    block C kappa solve, R61)."""
    return _share_org_rs(res, x['rs'])


def _share_org_rs(res, rs):
    """D116: share_org of an engine result over the rival shops rs.  The engine's 'visits' adds the returning
    customers' occasions (repeat['occasions_shop']), which are not new shoppers' considerations, so they are taken out
    of the denominator (world 1: 0.306 / 0.510 / 0.481 with them vs 0.329 / 0.581 / 0.487 without)."""
    vo = np.asarray(res['visits_org'], float).reshape(-1)[rs]
    vv = np.asarray(res['visits'], float).reshape(-1)[rs]
    rep = res.get('repeat')
    if rep is not None and rep.get('occasions_shop') is not None:
        vv = vv - np.asarray(rep['occasions_shop'], float).reshape(-1)[rs]
    return float(vo.sum() / vv.sum()) if vv.sum() > 0 else float('nan')


def _repeat52(cw):
    par = cw.params
    lam, p, w = _grid_nodes(cw)
    g = S.CustomerGrid.alloc(1, len(lam), len(p))
    g.lam[:], g.p[:], g.w[:] = lam, p, w
    return float(rivals.repeat52(g, par.lapse_daily, 0.5))


# =====================================================================================================================
# 9. block B
# =====================================================================================================================
def _E_resid(cw):
    """D133: per-item factor of the frozen-state E_j target (1 = the true E_j)."""
    f = cw.diag.get('calib', {}).get('E_resid')
    if f is None or len(f) != cw.items.n:
        return np.ones(cw.items.n)
    return np.asarray(f, float)


def _update_E_resid(cw, market, E_warm, e_err):
    """D133: after a measurement whose max E_j error is below E_resid_gate, f_j <- f_j x E_j / E_warm,j for the
    in-window items (step clipped to E_resid_step, total to E_resid_clip): the frozen alpha solve then aims at E_j x f_j
    so that the next warm end hits E_j when the warm / frozen ratio of the item is stable.  Returns max |ln f|."""
    D = cw.diag.setdefault('calib', {})
    f = _E_resid(cw).copy()
    if E_warm is not None and np.isfinite(e_err) and e_err < _mi('E_resid_gate'):
        Ew = np.asarray(E_warm, float)
        m = _in_window(cw, market) & np.isfinite(Ew) & (Ew > 0) & np.isfinite(cw.items.E)
        st, tot = math.log(_mi('E_resid_step')), math.log(_mi('E_resid_clip'))
        lf = np.log(f[m]) + np.clip(np.log(np.asarray(cw.items.E, float)[m] / Ew[m]), -st, st)
        f[m] = np.exp(np.clip(lf, -tot, tot))
        D['E_resid'] = f
    return float(np.max(np.abs(np.log(f)))) if len(f) else 0.0


def solve_alpha_level(world, c, state, paths, tol=None, max_iter=None, R_hold=None):
    """alpha per rival item (shop-wide elasticity = E_j) and d_level (conv), at fixed sigma, sigma_b, betas (v0.4 _inner).
    D127 (W1): the rivals' revenues are held at R_hold [S] (default: their values at entry) by a measured Newton step on
    u_s in every iteration (on top of the D109 predictive compensation), so E_j is fitted at the shop sizes the next steady
    state reproduces."""
    cw = world.cats[c]
    par, it = cw.params, cw.items
    tol = INVENTED['tol_alpha'] if tol is None else tol
    max_iter = int(max_iter or INVENTED['max_inner'])
    h = INVENTED['fd_step']
    eps = _mi('level_fd')
    tolc = _mi('tol_conv_inner')
    x = _ctx(world, c, state)
    rs, win, own = x['rs'], x['win'], x['owner']
    n = x['n']
    Pfd = _shop_fd_rows(x, h)
    P = np.vstack([x['P'][None, :], x['P'][None, :], Pfd])
    dv = np.zeros((len(P), n))
    dv[1] = eps
    l2 = 1 - par.sigma_b
    tgt = _logit(float(cw.targets['conv']))
    Et = np.asarray(it.E, float) * _E_resid(cw)             # D133: frozen-state target in residual form
    pbar = _pbar(cw, paths, x['t'])
    dev = cdev = np.inf
    best = None
    gam, lerr = {}, {}
    hold = bool(_mi('alpha_hold_size'))
    Rh = None if R_hold is None else np.asarray(R_hold, float)
    sdev = 0.0
    for k in range(max_iter):
        _set_delta(cw)
        r = _eng_rows(world, cw, state, paths, x['t'], len(P), row_kw=dict(P=P, dv=dv))
        u = np.asarray(r['units'], float)
        cv = np.asarray(r['conv'], float).reshape(-1)
        E = _E_from_rows(x, u, h, row0=2)
        R0 = np.asarray(r['revenue_shop'], float).reshape(len(P), -1)[0]
        if Rh is None:
            Rh = R0.copy()
        with np.errstate(divide='ignore', invalid='ignore'):
            le_s = np.where((R0 > 0) & (Rh > 0), np.log(Rh / np.where(R0 > 0, R0, 1.0)), 0.0)
        # relative sizes only: the common level is d_level's (conv target), not u_s's
        sdev = float(np.max(np.abs(le_s[rs] - np.median(le_s[rs])))) if len(rs) else 0.0
        th_prev = par.theta_ref_shop
        _sync_theta(cw, np.asarray(r['theta'])[0] if 'theta' in r else None)
        th_moved = th_prev is None or not np.allclose(th_prev, par.theta_ref_shop, rtol=tol, atol=0)
        ok = win & np.isfinite(E)
        dev = float(np.max(np.abs(E[ok] / Et[ok] - 1))) if ok.any() else np.inf
        cdev = abs(cv[0] / float(cw.targets['conv']) - 1)
        if not np.isfinite(cdev):
            dev = np.inf
        if dev < tol and cdev < tolc and not th_moved and (not hold or sdev < tol):
            break
        if hold and len(rs) > 1 and np.all(np.isfinite(le_s[rs])):
            # D127: measured size hold -- Newton-like step on u_s (d ln R_s / d u_s ~ 1 / l1), median into d_level
            l1 = 1 - par.sigma
            cw.shops.u_s[rs] += np.clip(_mi('alpha_hold_gain') * l1 * (le_s[rs] - np.median(le_s[rs])), -0.5, 0.5)
            med = float(np.median(cw.shops.u_s[rs]))
            cw.shops.u_s[rs] -= med
            par.d_level += med
            _set_delta(cw)
        if True:
            # D109 safeguard: remember the best iterate (max E error with conv met); a diverging run (E infeasible at
            # these sigmas: alpha and the u_s compensation run away) is reset to it at the end
            score = dev if cdev < 1e-3 else np.inf
            if best is None or score < best[0]:
                best = (score, k, it.alpha.copy(), cw.shops.u_s.copy(), float(par.d_level),
                        None if par.theta_ref_shop is None else np.array(par.theta_ref_shop, copy=True))
            elif k - best[1] > 60 or not np.isfinite(dev):
                break
        slope = (_logit(cv[1]) - _logit(cv[0])) / eps
        par.d_level += min(max((tgt - _logit(cv[0])) / max(slope, 0.05), -2.0), 2.0)
        if cdev > _mi('alpha_conv_gate'):
            continue                                       # level only until conv is close (v0.4 solved it first)
        damp = 1.0 if k < 60 else 0.5
        q = u[0]
        a_old = it.alpha.copy()
        for s in rs:
            m = ok & (own == s)
            if not m.any():
                continue
            w = q[m] / q[m].sum()
            Ea, Eg, al = E[m], Et[m], it.alpha[m]
            Eab, Egb, ab = float(w @ Ea), float(w @ Eg), float(w @ al)
            if Eab > 0:
                # D109: per-shop step exponent, halved when the shop's mean E error changes sign (overshoot)
                le = math.log(Egb / Eab)
                if s in lerr and lerr[s] * le < 0:
                    gam[s] = max(0.125, 0.5 * gam.get(s, 1.0))
                lerr[s] = le
                ab_new = ab * math.exp(min(max(gam.get(s, 1.0) * le, -math.log(2.0)), math.log(2.0)))
            else:
                ab_new = ab * min(max(Egb / Eab, 0.5), 2.0) if Eab > 0 else ab * 2.0
            d_new = (al - ab) + damp * l2 * ((Eg - Egb) - (Ea - Eab))
            it.alpha[m] = np.maximum(ab_new + d_new, 0.05 * ab_new)
        # predictive level compensation: the price term moves by a_bar dalpha P / pbar (v0.4 kept a_bar alpha inside
        # delta for the same reason), so the conv Newton step below only removes the remaining error.  D109: per SHOP
        # (u_s), so that every rival's utility level -- hence its share, which E depends on through s_shop -- is held
        # while its alpha moves; the median shift goes into d_level (gauge of s3)
        _alpha_comp(world, cw, x, a_old, np.where(ok, q, 0.0), ok, pbar)
    conv_ok = bool(dev < tol and cdev < tolc)
    if not conv_ok and best is not None and best[0] < dev:
        it.alpha[:] = best[2]
        cw.shops.u_s[:] = best[3]
        par.d_level = best[4]
        par.theta_ref_shop = best[5]
        dev, cdev = best[0], 1e-3
    _set_delta(cw)
    return dict(converged=conv_ok, iterations=k + 1, E_dev=dev, conv_dev=cdev, size_dev=sdev)


def _alpha_comp(world, cw, x, a_old, wq, ok, pbar):
    """D109 per-shop compensation of an alpha change: u_s += a_bar sum_j wq_j (alpha_j - a_old_j) P_j / pbar_j / sum wq
    over the shop's items in `ok`, median of u_s shifted into d_level."""
    par, it = cw.params, cw.items
    rs, own = x['rs'], x['owner']
    abar = float(np.asarray(world.params.get('a_seg_norm', SPEC['a_seg']), float) @ np.asarray(
        world.targets.get('w_seg', np.full(S.NSEG, 1.0 / S.NSEG)), float))
    xr = x['P'] / pbar
    for s in rs:
        m = ok & (own == s)
        if m.any() and wq[m].sum() > 0:
            cw.shops.u_s[s] += abar * float(np.sum(wq[m] * (it.alpha[m] - a_old[m]) * xr[m]) / wq[m].sum())
    if len(rs):
        med = float(np.median(cw.shops.u_s[rs]))
        cw.shops.u_s[rs] -= med
        par.d_level += med


def solve_sigmas(world, c, state, paths):
    """sigma, sigma_b (sigma_b >= sigma) on Gruen own 45 % / rival 31 % (D37, avail-mask batch: one item out per row);
    fallback: own 45 %, rival closest; returns (sigma, sigma_b, gap).

    Coordinates (l2 = 1 - sigma_b, rho = l2 / l1), constraint l2 <= rho <= 1 (port of v0.4 _solve_sigmas).  The
    rival share is largest on the boundary rho = 1 for a given own share, so the boundary is checked first when the
    previous round fell back (or in the first round): own = 45 % on rho = 1 by secant in l2; rival below target there ->
    s4 fallback.  Otherwise Broyden from the current point, then a nested secant (rho outside, l2 inside).  Inner
    alpha / level solves use a loose tolerance during the search and the full tolerance at the reported point."""
    cw = world.cats[c]
    par = cw.params
    D = cw.diag.setdefault('calib', {})
    tgt = np.array([float(cw.targets.get('gruen_own', SPEC['gruen_own'])),
                    float(cw.targets.get('gruen_rival', SPEC['gruen_rival']))])
    tol = INVENTED['tol_gruen']
    # open problem 1 (W1): the search stays in l2 >= 1 - sigma_b_search_max and within a per-round trust region
    # l2_entry / tr .. l2_entry x tr around the entry (the frozen-state Gruen map moves with the next warm end; jumps of
    # sigma_b from 0.79 to 0.95 in one round made the next steady state overflow on world 1 accessories)
    l2_e = 1 - par.sigma_b
    tr_ = float(_mi('sigma_trust'))
    l2cap = 1 - min(INVENTED['sigma_b_max'], _mi('sigma_b_search_max'))     # global bound of the search (D123)
    gmax = _mi('review_gain_max')                                            # D128 stable region (None: off)
    gains = {}
    invalid = {}                                # D128 rev 1: why a search point is outside the stable region
    l2min = max(l2cap, l2_e / tr_)
    l2max = min(0.98, max(l2_e * tr_, l2min + 1e-3))
    nb, nn = _mi('gruen_iter')
    tol_s = _mi('tol_alpha_search')
    cache = {}
    evals = [0]
    # every evaluation warm-starts alpha / d_level from the values at entry scaled by l1 (E_shop ~ alpha x / l1 for small
    # shares), not from the previous evaluation: a secant step to an extreme sigma_b otherwise leaves an alpha vector
    # from which solve_alpha_level does not return (world 1 apparel: E dev 1.14 after the search)
    a_entry, d_entry, l1_entry = cw.items.alpha.copy(), float(par.d_level), 1 - par.sigma
    # ... and u_s from the entry values too (D109 moves u_s with alpha; rev-1 merge: every evaluation added its own u_s
    # compensation on top of the previous one, so u_s and d_level drifted by 10-20 utility units over a search)
    u_entry = cw.shops.u_s.copy()
    # ... and theta_ref_shop (round-5 review rebuild): solve_alpha_level syncs it to its iterate (D64), so a FAILED
    # evaluation left its theta behind and every later evaluation started from it (world 8 apparel: after one failed
    # step the entry point itself failed its E_j solve, E_dev 2.8e-7 -> 0.86)
    th_entry = None if par.theta_ref_shop is None else np.array(par.theta_ref_shop, copy=True)
    R_entry = None
    # D113 scaled approximation: each loop template keeps its entry alpha / (E x in-window ratio) factor
    jt0 = _loop_templates(cw, state)
    t_rel = np.ones(cw.items.n)
    r_e0 = _alpha_ratio(cw, state, None)
    if len(jt0) and r_e0 > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            f_ = np.asarray(cw.items.alpha, float)[jt0] / (np.asarray(cw.items.E, float)[jt0] * r_e0)
        t_rel[jt0] = np.where(np.isfinite(f_) & (f_ > 0), f_, 1.0)
    x_e, r_e = _base(world, c, state, paths)
    R_entry = np.asarray(r_e['revenue_shop'], float).reshape(-1).copy()     # D127: sizes held at the search entry
    q_e = np.asarray(r_e['units'], float).reshape(-1)
    ok_e = x_e['win'] & (q_e > 0)
    pbar_e = _pbar(cw, paths, x_e['t'])

    def setz(l2, rho):
        l2_old = 1 - par.sigma_b
        par.beta_r *= l2 / l2_old                           # item-level reading: beta / l2 kept while searching (v04)
        par.beta_n *= l2 / l2_old
        par.sigma_b = 1 - l2
        par.sigma = 1 - l2 / rho

    def F(z, final=False):
        l2, rho = float(z[0]), float(z[1])
        key = (round(l2, 10), round(rho, 10), final)
        if key in cache and not final:                      # a final evaluation always re-solves (state = result)
            return cache[key]
        setz(l2, rho)
        cw.shops.u_s[:] = u_entry
        par.d_level = d_entry
        par.theta_ref_shop = None if th_entry is None else th_entry.copy()
        cw.items.alpha[:] = a_entry * ((1 - par.sigma) / l1_entry)
        _alpha_comp(world, cw, x_e, a_entry, np.where(ok_e, q_e, 0.0), ok_e, pbar_e)
        _set_delta(cw)
        res = solve_alpha_level(world, c, state, paths, tol=None if final else tol_s, R_hold=R_entry)
        if final:
            _loop_template_alpha(world, c, state, paths)           # D113: refill items' alpha, exact at the result
        else:
            # D113 / open problem 3: inside the search the loop templates' alpha follows the in-window alpha / E ratio
            # (the scaled approximation the decision allows); the exact template solve runs at the final point
            jt = _loop_templates(cw, state)
            if len(jt):
                cw.items.alpha[jt] = np.asarray(cw.items.E, float)[jt] * _alpha_ratio(cw, state, None) * t_rel[jt]
                _set_delta(cw)
        evals[0] += 1
        g = _gruen(world, c, state, paths)
        f = np.array(g[:2]) - tgt
        if not np.all(np.isfinite(f)):
            f = np.array([np.nan, np.nan])
            invalid[key] = 'gruen_nonfinite'
        e_dev = float(res.get('E_dev', np.inf)) if isinstance(res, dict) else np.inf
        if not final and not (np.isfinite(e_dev) and e_dev < SPEC['tol_rel']):
            # open problem 1: an evaluation whose inner E_j / conv solve failed (strong nesting, world 1 accessories
            # at sigma = sigma_b >= 0.9) is not a valid point of the Gruen map -- its own share comes from an
            # unconverged alpha; it is reported as non-finite (own_at moves to weaker nesting)
            f = np.array([np.nan, np.nan])
            invalid[key] = 'E_solve'
        gp = float('nan')
        if np.all(np.isfinite(f)) and gmax is not None:
            # D128 stable region: the within-shop review loop (nrev365 ~ units, utility beta_n ln nrev) has the gain
            # g = beta_n / l2 that solve_betas will set for e_nrev at this point, g = (beta_n / l2) x e_nrev target /
            # e_nrev here (beta_n / l2 is held during the search); above review_gain_max the next steady states
            # concentrate every (shop, sub) cell on one item (the 2026-11-25 bank: own 0.02-0.24, 5-vs-0 ratio up to
            # 22) -- such a point is outside the stable region (non-finite, like an E_j failure)
            try:
                en = float(_beta_responses(world, c, state, paths)[1])
            except (ValueError, FloatingPointError, ZeroDivisionError):
                en = float('nan')
            gp = float(par.beta_n / (1 - par.sigma_b) * float(world.targets['e_nrev']) / en) if en > 0 else np.inf
            if not final and not gp <= gmax:
                f = np.array([np.nan, np.nan])
                invalid[key] = 'review_gain'
        gains[key] = gp
        out = (f, res, g)
        cache[key] = out
        return out

    def clip(z):
        l2 = min(max(z[0], l2min), l2max)
        return np.array([l2, min(max(z[1], l2), 1.0)])

    def done(f):
        return bool(np.all(np.isfinite(f)) and np.abs(f).max() < tol)

    def own_at(rho, l2_0):
        lo, hi = l2min, min(rho, l2max)
        x0 = min(max(l2_0, lo), hi)

        def fo(l2):
            v = F((l2, rho))[0][0]
            if np.isfinite(v):
                return v
            # an invalid point (inner E_j solve failed, review-loop gain above the cap, Gruen not finite) is treated
            # as lying BEYOND the root as seen from the start x0, so the secant brackets and bisects back toward the
            # valid region: own too high on the strong-nesting side (l2 < x0, the v04 rule), own too low on the weak
            # side (D123 rev 2, round-5 review rebuild: world 8 apparel started at own 0.58, the first step to weaker
            # nesting failed its E_j solve, the v04 rule read it as "own too high" and the secant walked to STRONGER
            # nesting -- own 0.60-0.69 -- so every round kept the entry point, rounds 3-10)
            return -1.0 if l2 > x0 + 1e-12 else 1.0
        f0 = fo(x0)
        x1 = min(max(x0 + f0 / 0.5, lo), hi)          # d own / d l2 ~ -0.5 (v04)
        if x1 == x0:
            x1 = min(max(x0 + (0.02 if f0 > 0 else -0.02), lo), hi)
        xs, _, _, _ = _secant(fo, x0, x1, lo, hi, tol=0.5 * tol, max_evals=nn, f0=f0)
        return (xs,) + F((xs, rho))

    z = clip(np.array([1 - par.sigma_b, (1 - par.sigma_b) / (1 - par.sigma)]))
    z_entry = z.copy()
    note = None
    # the boundary rho = 1 first after a rival fallback (or in the first round); after a D128 own_unreachable round the
    # search starts from the current point (the closest point may be interior, rho < 1)
    boundary_first = D.get('gruen_fallback', True) is True or 'sigmas' not in D
    # D112: rival share <= Pr(another rival shop in the would-be buyer's consideration set); below the target the s4
    # fallback is certain, so the 2-D search is skipped
    bound = _gruen_parts(world, c, state, paths).get('rival_bound', float('nan'))
    D['gruen_rival_bound'] = bound
    infeasible = bool(np.isfinite(bound) and bound < tgt[1] - tol)
    boundary_first = boundary_first or infeasible
    if boundary_first:
        l2b, fb, rb, gb = own_at(1.0, float(z[0]))
        if abs(fb[0]) < tol and (fb[1] < -tol or infeasible):
            z, note = np.array([l2b, 1.0]), 'fallback'
        elif done(fb):
            z, note = np.array([l2b, 1.0]), 'solved on the boundary sigma = sigma_b'
        else:
            z = clip(np.array([l2b, 0.98]))
    if note is None:
        f, res, g = F(z)
        if np.all(np.isfinite(f)):
            s_ = max(min(1 - g[1] / max(z[1] - z[0], 1e-3), 0.95), 0.05)
            J = np.array([[-s_, -(1 - s_)], [-(1 - s_), (1 - s_)]])
            for _ in range(nb):
                if done(f):
                    break
                try:
                    step = -np.linalg.solve(J, f)
                except np.linalg.LinAlgError:
                    step = -f
                lam = 1.0
                for _ in range(4):
                    zn = clip(z + lam * step)
                    fn, resn, gn = F(zn)
                    if np.all(np.isfinite(fn)) and np.abs(fn).max() < np.abs(f).max():
                        break
                    lam *= 0.5
                if not np.all(np.isfinite(fn)):
                    break
                dz, df = zn - z, fn - f
                if float(dz @ dz) > 1e-14:
                    J = J + np.outer(df - J @ dz, dz) / float(dz @ dz)
                stalled = np.abs(fn).max() >= np.abs(f).max() and lam < 0.2
                z, f, res, g = zn, fn, resn, gn
                if stalled:
                    break
        if done(f):
            note = 'solved'
        else:
            l2b, fb, rb, gb = own_at(1.0, float(z[0]))
            if fb[1] < -tol or abs(fb[0]) >= tol:
                z = np.array([l2b, 1.0])
                note = 'fallback' if abs(fb[0]) < tol else 'own share not reachable on the boundary'
            else:
                def fr(rho):
                    v = own_at(rho, float(z[0]))[1][1]
                    return v if np.isfinite(v) else -1.0
                lo_r = max(l2b + 1e-3, min(float(z[1]), 0.999))
                rho_s, _, _, _ = _secant(fr, lo_r, 1.0, l2b + 1e-3, 1.0, tol=0.5 * tol, max_evals=max(nn // 4, 4))
                l2s = own_at(rho_s, float(z[0]))[0]
                z = np.array([l2s, rho_s])
                note = 'solved (nested)'
    tol_acc = TOL['gruen'][1]
    # D128 (round 5): s11.3 step 4 "Gruen 两个数同时够不着时按第 4 节的退路，不算不收敛"; s4 secures own 45 % first.  When
    # own 45 % is not reached at any valid point of the search, the search region is probed at its strong-nesting edge
    # (rho grid at the smallest l2) and the closest reachable point is taken: own closest to 45 %, then, among the
    # points within tol_acc / 2 of that own gap, rival closest to 31 %.  It is declared 'own_unreachable' (Gruen met,
    # gaps recorded) only when that point lies on the edge of the STABLE region -- the global bound sigma_b <=
    # sigma_b_search_max, or next to an invalid point at stronger nesting (E_j solve failed or review-loop gain above
    # review_gain_max) -- not when the per-round trust region stopped it (the next round continues the search).
    own_unr = False

    def valid_pts():
        return [(k, v[0]) for k, v in cache.items() if not k[2] and np.all(np.isfinite(v[0]))]
    vp = valid_pts()
    if vp and min(abs(fv[0]) for _, fv in vp) >= tol_acc:
        lo_k = min(k[0] for k, _ in vp)
        if not any(abs(k[0] - lo_k) < 1e-9 and k[1] < 0.999 for k, _ in vp):
            for rho_ in (0.8, 0.6):                         # interior points at the strong-nesting edge
                F(clip(np.array([lo_k, rho_])))
        vp = valid_pts()
        b_own = min(abs(fv[0]) for _, fv in vp)
        kb = min(((abs(fv[1]), k) for k, fv in vp if abs(fv[0]) <= b_own + 0.5 * tol_acc), key=lambda x: x[0])[1]
        fbest = cache[kb][0]
        edge_by = None
        if fbest[0] < 0:
            # D128 rev 1 (review P2): record WHICH constraint bounds the stable region here -- the global sigma_b bound,
            # or the invalid point at stronger nesting closest to the kept point (review-loop gain above
            # review_gain_max, failed inner E_j solve, non-finite Gruen map)
            inv = sorted(((k[0], invalid.get(k, 'gruen_nonfinite')) for k, v in cache.items()
                          if k[0] < kb[0] - 1e-9 and not k[2] and not np.all(np.isfinite(v[0]))), reverse=True)
            if kb[0] <= l2cap + 1e-9:
                edge_by = 'sigma_b_bound'
            elif inv:
                edge_by = inv[0][1]
            edge = edge_by is not None
            n_by = {r_: sum(1 for _, x_ in inv if x_ == r_) for r_ in sorted(set(x_ for _, x_ in inv))}
        else:
            # own above the target at every valid point: the edge is on the WEAK-nesting side (D128 rev 1 (d), same
            # reading mirrored) -- the l2 bound 0.98, or an invalid point at weaker nesting next to the kept point
            # (world 8 apparel: the inner E_j solve fails below sigma_b ~0.496, own 0.46-0.47 there)
            inv = sorted((k[0], invalid.get(k, 'gruen_nonfinite')) for k, v in cache.items()
                         if k[0] > kb[0] + 1e-9 and not k[2] and not np.all(np.isfinite(v[0])))
            if kb[0] >= 0.98 - 1e-9:
                edge_by = 'weakest_nesting'
            elif inv:
                edge_by = inv[0][1]
            edge = edge_by is not None
            n_by = {r_: sum(1 for _, x_ in inv if x_ == r_) for r_ in sorted(set(x_ for _, x_ in inv))}
        z = np.array([kb[0], kb[1]])
        if edge:
            own_unr = True
            note = 'own_unreachable'
            if D.get('gruen_fallback') == 'own_unreachable' and not np.allclose(z, z_entry):
                # D128 hysteresis: the previous round's point is kept while it is still valid and the new closest
                # point improves the own gap by less than tol_acc / 2 (the edge of the stable region moves a little
                # with every warm end; following it kept the a_max = 1 categories of the test builds oscillating)
                fe = F(z_entry)[0]
                if np.all(np.isfinite(fe)) and abs(fe[0]) - abs(fbest[0]) < 0.5 * tol_acc:
                    z = z_entry.copy()
        else:
            note = 'own share not reached inside this round\'s region'

    def score(fv):
        """s4 order: own first (within the acceptance tolerance counts as secured), then the rival gap."""
        if not np.all(np.isfinite(fv)):
            return (np.inf, np.inf)
        return (abs(fv[0]) if abs(fv[0]) >= tol_acc else 0.0, abs(fv[1]))
    if not np.allclose(z, z_entry):
        # never-worse guard (2026-11-25, W1): a search that ends worse than the entry sigmas (strong-nesting region,
        # world 1 accessories: own 0.14 at sigma = sigma_b = 0.95 against 0.43 at the entry) keeps the entry values;
        # compared at the search tolerance (cached evaluations), the final solve follows
        fz = F(z)[0]
        fe = F(z_entry)[0]
        if score(fe) < score(fz):
            z = z_entry
            note = 'fallback (entry kept)' if fv_fallback_ok(fe, tol_acc, tgt, infeasible) else \
                ((note or '') + ' -> entry sigmas kept (search ended worse)')
    f, res, g = F(z, final=True)
    if own_unr and abs(f[0]) < tol_acc:
        own_unr = False                                     # the full-tolerance solve reached it after all
        note = 'solved'
    e_fin = float(res.get('E_dev', np.inf)) if isinstance(res, dict) else np.inf
    d128_invalid = None
    if own_unr and not (np.isfinite(e_fin) and e_fin < SPEC['tol_rel']):
        # D128 rev 1 (review P1): the closest point must lie in the stable region, which includes a converged inner
        # E_j solve; when the FULL-tolerance solve at that point fails, the point is invalid -- not declared (Gruen is
        # then measured strictly; block B's D110 guard rejects the update when E_j held at the entry)
        own_unr = False
        d128_invalid = e_fin
        note = 'own_unreachable point not valid: full-tolerance E_j solve failed there (E_dev %.3g)' % e_fin
    if note.startswith('fallback'):
        note = ('rival target not reachable with sigma <= sigma_b: own share secured on the boundary sigma = sigma_b, '
                'rival gap %.4f' % f[1])
    elif note.startswith('solved') and not done(f):
        note = 'not reached (gap own %.4f, rival %.4f)' % (f[0], f[1])
    # the s4 fallback is classified with the ACCEPTANCE tolerance of the own share (0.01), not the solver tolerance
    # tol_gruen (0.0015): world 1 accessories ended at own 0.4531 "not reachable" although the target counts it as met
    if not note.startswith('rival target not reachable') and fv_fallback_ok(f, tol_acc, tgt, infeasible):
        note = ('rival target not reachable with sigma <= sigma_b: own share secured within %.3g, rival gap %.4f'
                % (tol_acc, f[1]))
    fallback = note.startswith('rival target not reachable') and abs(f[0]) < tol_acc
    gap = float(f[1])
    if own_unr:
        side = 'stronger' if f[0] < 0 else 'weaker'
        if edge_by == 'sigma_b_bound' or (f[0] < 0 and z[0] <= l2cap + 1e-9):
            why = 'sigma_b at the search bound %.3f' % (1 - l2cap)
        elif edge_by == 'review_gain':
            why = '%s nesting outside the stable region: predicted review-loop gain > %s' % (side, gmax)
        elif edge_by == 'E_solve':
            why = '%s nesting outside the stable region: inner E_j solve failed' % side
        elif edge_by == 'weakest_nesting':
            why = 'own above the target at the weakest nesting searched (sigma_b = 0.02)'
        else:
            why = '%s nesting outside the stable region: Gruen map not finite' % side
        note = ('own_unreachable: own 45 %% not reachable in the stable region (%s): own gap %.4f, rival gap %.4f'
                % (why, f[0], f[1]))
        D['gruen_fallback'] = 'own_unreachable'
        D['gruen_fallback_gap'] = gap
        D['gruen_own_gap'] = float(f[0])
        D['gruen_fallback_reason'] = why
        D['gruen_edge'] = dict(by=edge_by, invalid_stronger=n_by)
    else:
        D['gruen_fallback'] = bool(fallback)
        D['gruen_fallback_gap'] = gap if fallback else 0.0
        D['gruen_own_gap'] = float(f[0]) if np.isfinite(f[0]) else float('nan')
        D.pop('gruen_fallback_reason', None)
        D.pop('gruen_edge', None)
    kz = (round(float(z[0]), 10), round(float(z[1]), 10), True)
    D['sigmas'] = dict(note=note, own=g[0], rival=g[1], none=g[2], evals=evals[0], sigma=par.sigma,
                       sigma_b=par.sigma_b, inner=res, rival_bound=bound, review_gain=gains.get(kz),
                       review_gain_max=gmax, sigma_b_bound=1 - l2cap, d128_invalid_E=d128_invalid)
    return par.sigma, par.sigma_b, gap


def _d128_check(cw, own_now):
    """D128 rev 1 (round-5 review P1 / P2): does the own_unreachable flag apply to the CURRENT parameters with the
    measured own share `own_now`?  Returns (flagged, met, why).  flagged: diag says own_unreachable; met: the flag
    belongs to the kept point (sigma, sigma_b of the D128 solve equal the current ones), the measured own share is
    within the acceptance tolerance (0.01) of the own share recorded at that point, and the own gap is within
    d128_own_floor (s14 R09 band).  A flag that fails the first two checks is stale: Gruen is then measured strictly."""
    D = cw.diag.get('calib', {})
    if D.get('gruen_fallback') != 'own_unreachable':
        return False, False, None
    par = cw.params
    sg = D.get('sigmas') or {}
    tg = float(cw.targets.get('gruen_own', SPEC['gruen_own']))
    tol = TOL['gruen'][1]
    try:
        same = (abs(float(sg.get('sigma')) - float(par.sigma)) < 1e-9 and
                abs(float(sg.get('sigma_b')) - float(par.sigma_b)) < 1e-9)
    except (TypeError, ValueError):
        same = False
    if not same:
        return True, False, 'stale: sigma / sigma_b differ from the D128 point'
    own_d = float(sg.get('own', np.nan)) if sg.get('own') is not None else float('nan')
    if not (np.isfinite(own_now) and np.isfinite(own_d) and abs(own_now - own_d) < tol):
        return True, False, 'stale: own %.4f is not the D128 point\'s own %.4f' % (own_now, own_d)
    if not abs(own_now - tg) <= float(_mi('d128_own_floor')) + 1e-12:
        return True, False, 'own gap %.4f beyond the D128 floor %.3g' % (own_now - tg, _mi('d128_own_floor'))
    return True, True, None


def fv_fallback_ok(f, tol_acc, tgt, infeasible):
    """s4 fallback situation: own share within its acceptance tolerance and the rival share below target (or the
    D112 rival bound below the target)."""
    return bool(np.all(np.isfinite(f)) and abs(f[0]) < tol_acc and (f[1] < -tol_acc or infeasible))


def solve_betas(world, c, state, paths):
    """beta_r = e_rating / g_r, beta_n = e_nrev / g_n with item-level FD responses g at unit coefficients (dv batch).

    The response at beta is beta x g(beta) (g moves a little with beta through the base shares), so the two
    coefficients are iterated together: the first step is the ratio update beta e / response, then a secant per
    coefficient (both responses come from one batched call per iteration)."""
    cw = world.cats[c]
    par, T = cw.params, world.targets
    tr, tn = float(T['e_rating']), float(T['e_nrev'])
    hist = []
    er = en = float('nan')
    for i in range(12):
        er, en, _ = _beta_responses(world, c, state, paths)
        hist.append((par.beta_r, par.beta_n, er, en))
        if abs(er / tr - 1) < 1e-7 and abs(en / tn - 1) < 1e-7:
            break
        if not (np.isfinite(er) and np.isfinite(en) and er > 0 and en > 0):
            break
        if len(hist) < 2:
            par.beta_r *= tr / er
            par.beta_n *= tn / en
            continue
        (br0, bn0, er0, en0), (br1, bn1, er1, en1) = hist[-2], hist[-1]
        par.beta_r = br1 + (tr - er1) * (br1 - br0) / (er1 - er0) if er1 != er0 and br1 != br0 else br1 * tr / er1
        par.beta_n = bn1 + (tn - en1) * (bn1 - bn0) / (en1 - en0) if en1 != en0 and bn1 != bn0 else bn1 * tn / en1
        # W1 (2026-11-25): the s3 coefficients are positive; a secant step through zero (strong nesting, world 1
        # accessories: beta_r -3.5 with e_rating -0.035) falls back to the ratio update, at most 4x per step
        if not (np.isfinite(par.beta_r) and par.beta_r > 0):
            par.beta_r = br1 * min(max(tr / er1, 0.25), 4.0)
        if not (np.isfinite(par.beta_n) and par.beta_n > 0):
            par.beta_n = bn1 * min(max(tn / en1, 0.25), 4.0)
    return dict(beta_r=par.beta_r, beta_n=par.beta_n, e_rating=er, e_nrev=en, iterations=len(hist))


def solve_beta0(world, c, state, paths):
    """beta_0 so that the 5-vs-0-reviews conversion ratio of templates in the calibration state = 2.0 (median;
    nrev_total / nrev365 overrides with extra_items)."""
    cw = world.cats[c]
    par = cw.params
    ts = _TemplateState(world, c, state, paths, _beta0_sample(cw))
    if not len(ts.pairs):
        return dict(beta_0=par.beta_0, ratio=float('nan'), note='no templates')
    tgt = math.log(SPEC['beta0_ratio'])

    def f(b):
        par.beta_0 = max(float(b), 0.0)
        r, _ = _beta0_ratio(world, c, state, paths, ts)
        # a non-positive / non-finite ratio (template units underflow at extreme parameters) is a failed evaluation
        return math.log(r) - tgt if np.isfinite(r) and r > 0 else float('nan')
    D = cw.diag.setdefault('calib', {})
    f_zero = f(0.0)
    if np.isfinite(f_zero) and f_zero >= 0.0:
        # D118: the review-count term alone already gives a 5-vs-0 ratio >= 2.0 (strong nesting, small template
        # shares); a zero-review BONUS (beta_0 < 0) is not a model of s3, so beta_0 = 0 and the ratio is accepted
        # inside the s3 range 1.5-3.7 (recorded)
        par.beta_0 = 0.0
        r0 = math.exp(f_zero + tgt)
        D['beta0_note'] = 'bound: ratio %.3f at beta_0 = 0' % r0
        return dict(beta_0=0.0, log_ratio_err=f_zero, evals=1, converged=bool(r0 <= SPEC['beta0_range'][1]),
                    note=D['beta0_note'])
    D['beta0_note'] = 'solved'
    b0 = max(float(par.beta_0), 0.0)
    f0 = f(b0)
    l2 = 1 - par.sigma_b
    b, fb, ev, ok = _secant(f, b0, max(b0 - f0 * l2 * 2.0, 0.0), 0.0, 50.0, tol=1e-7, f0=f0)
    par.beta_0 = max(float(b), 0.0)
    return dict(beta_0=par.beta_0, log_ratio_err=fb, evals=ev, converged=bool(ok))


def solve_deal(world, c, state, paths):
    """beta_deal on SINGLE-ITEM 7-day 19.5 % promotion weeks (D55): for every rival item j inside its window, ln lift_j
    (units of j in the promo week / without it, new + repeat at warm-end proportions) - E_own,j ln(1/0.805), where
    E_own,j = demand.own_elasticity (own price only, other items fixed, same state); the sales-weighted mean of this
    dummy = 0.178 (bisection on beta_deal; abs tol 0.002)."""
    cw = world.cats[c]
    par = cw.params
    pr = _Promo(world, c, state, paths)
    E_own = _own_el(world, cw, state, paths, pr.x['t'], pr.js)
    tgt = SPEC['deal_coef'] + float(cw.diag.get('calib', {}).get('b_offset', {}).get('deal', 0.0))

    def f(b):
        return pr.dummy(b, E_own)[0] - tgt
    b0 = float(par.beta_deal)
    f0 = f(b0)
    b, fb, ev, ok = _secant(f, b0, b0 - f0 * (1 - par.sigma_b), -5.0, 20.0, tol=1e-6, f0=f0)
    par.beta_deal = float(b)
    cw.diag.setdefault('calib', {})['deal'] = dict(beta_deal=par.beta_deal, dummy_err=fb, evals=ev,
                                                   E_own_mean=_wmean(E_own, pr.u0))
    return dict(beta_deal=par.beta_deal, dummy=fb + tgt, evals=ev, converged=bool(ok), E_own=E_own, _promo=pr)


def solve_loss(world, c, state, paths, promo=None):
    """lambda_loss on the same single-item weeks (D55): post-promotion dip (56 days) / promotion gain = drawn target,
    lambda_loss <= 0.74 alpha_j per item."""
    cw = world.cats[c]
    par = cw.params
    pr = promo if promo is not None else _Promo(world, c, state, paths)
    tgt = float(cw.targets['dip']) * math.exp(float(cw.diag.get('calib', {}).get('b_offset', {}).get('dip', 0.0)))
    week = pr.week(par.beta_deal)
    cap = SPEC['lam_loss_cap'] * float(np.max(np.asarray(cw.items.alpha, float)[pr.js])) if pr.nj else 0.0
    d0 = pr.dip(par.beta_deal, 0.0, week)
    if d0 >= tgt:
        par.lambda_loss, note = 0.0, 'dip at lambda_loss = 0 already above target'
    else:
        dcap = pr.dip(par.beta_deal, cap, week)
        if dcap < tgt:
            par.lambda_loss, note = cap, 'capped at 0.74 alpha: dip target not reachable'
        else:
            def f(lam):
                return pr.dip(par.beta_deal, max(lam, 0.0), week) - tgt
            l1 = min(max(float(par.lambda_loss), 1e-3 * cap), cap)
            lam, fl, ev, ok = _secant(f, 0.0, l1, 0.0, cap, tol=_mi('dip_tol') * tgt, f0=d0 - tgt)
            par.lambda_loss, note = float(lam), 'solved'
    cw.diag.setdefault('calib', {})['loss_note'] = note
    return dict(lambda_loss=par.lambda_loss, note=note, cap=cap)


def solve_returns(world, c, state, paths):
    """rho0 (mean rival return rate at the warm-end covariates incl. theta_def_rival = ret_c, D67) and rho_pol
    (revenue-weighted mean d contribution / d leniency = 0 with contribution at r(len), rivals.rival_contribution), plus
    beta_len from lift_len."""
    cw = world.cats[c]
    par, T = cw.params, world.targets
    # beta_len from the lift 0 -> 1 (the response is ~ linear in beta_len)
    tgt = float(T['lift_len'])

    def fl(b):
        par.beta_len = float(b)
        return _lift_len(world, c, state, paths) - tgt
    b0 = max(float(par.beta_len), 1e-3)
    f0 = fl(b0)
    b1 = b0 * tgt / (f0 + tgt) if (f0 + tgt) > 0 else 2 * b0
    bl, _, _, okl = _secant(fl, b0, b1, -2.0, 10.0, tol=1e-6 * tgt, f0=f0)
    par.beta_len = float(bl)
    # units at the shops' leniency +- len_fd (independent of rho0 / rho_pol)
    _, _, units, len_units = _return_stats(world, c, state, paths)
    x = _ctx(world, c, state)
    ret = float(par.ret)

    def rate_at(r0):
        par.rho0 = float(r0)
        rr = _ret_rate_items(cw)
        m = x['riv'] & np.isfinite(rr)
        return _wmean(rr[m], units[m]) - ret

    def solve_rho0():
        r0 = float(par.rho0) if np.isfinite(par.rho0) else _logit(ret)
        f0 = rate_at(r0)
        r1 = r0 - f0 / max(ret * (1 - ret), 1e-3)
        rv, fv, _, ok = _secant(rate_at, r0, r1, -15.0, 10.0, tol=1e-10, f0=f0)
        if not ok:
            rv = _bisect(rate_at, -15.0, 10.0, 80)
        par.rho0 = float(rv)
        return par.rho0

    def h(rp):
        par.rho_pol = float(rp)
        solve_rho0()
        return _return_stats(world, c, state, paths, units, len_units)[1]
    rp0 = float(par.rho_pol)
    h0 = h(rp0)
    rp, hv, ev, ok = _secant(h, rp0, rp0 + 0.25, -5.0, 10.0, tol=0.05 * TOL['len_stat'][1], f0=h0)
    note = 'solved' if ok else 'stationarity not reached (statistic %.2e)' % hv
    par.rho_pol = float(rp)
    solve_rho0()
    rate, stat, _, _ = _return_stats(world, c, state, paths, units, len_units)
    return dict(rho0=par.rho0, rho_pol=par.rho_pol, beta_len=par.beta_len, return_rate=rate, stationarity=stat,
                note=note, lift_ok=bool(okl), evals=ev)


def solve_a_rate(world, c):
    """a_rate: 52-week repeat share = target (closed form with lapse, v0.4 _repeat_setup); fills bg_*, lapse_daily."""
    cw = world.cats[c]
    par = cw.params
    bg = SPEC['bgnbd']
    if not np.isfinite(par.bg_r):
        par.bg_r, par.bg_a, par.bg_b = bg['r'], bg['a'], bg['b']
    par.lapse_daily = math.log(2.0) / (365.0 * float(world.targets['H_lapse']))
    tgt = float(cw.targets['repeat52'])

    def f(la):
        par.a_rate = math.exp(la)
        return _repeat52(cw) - tgt
    lo, hi = math.log(1e-3), math.log(1e5)
    la = _bisect(f, lo, hi, 120)
    par.a_rate = math.exp(la)
    return dict(a_rate=par.a_rate, achieved=_repeat52(cw), target=tgt)


def _b_targets_ok(world, c, state, paths):
    """D119: same-state check of the block-B targets after a sweep (Gruen own / rival or the s4 fallback, e_rating,
    e_nrev, 5-vs-0 ratio or the D118 bound).  Returns (all within tolerance, dict of errors)."""
    cw = world.cats[c]
    par, T = cw.params, world.targets
    D = cw.diag.get('calib', {})
    err = {}
    tg = (float(cw.targets.get('gruen_own', SPEC['gruen_own'])), float(cw.targets.get('gruen_rival', SPEC['gruen_rival'])))
    g = _gruen(world, c, state, paths)
    flagged, d128_ok, d128_why = _d128_check(cw, float(g[0]))
    if flagged and d128_ok:
        err['gruen'] = 0.0                                  # D128: counts as met (kept point, own gap within the floor)
    elif flagged and not d128_why.startswith('stale'):
        err['gruen'] = abs(g[0] - tg[0])                    # D128 rev 1: own gap beyond the floor (>= 0.05: not met)
    elif flagged:
        err['gruen'] = max(abs(g[0] - tg[0]), abs(g[1] - tg[1]))     # stale flag: strict
    elif D.get('gruen_fallback', False):
        err['gruen'] = abs(g[0] - tg[0])
    else:
        err['gruen'] = max(abs(g[0] - tg[0]), abs(g[1] - tg[1]))
    er, en, _ = _beta_responses(world, c, state, paths)
    err['e_rating'] = abs(er / float(T['e_rating']) - 1)
    err['e_nrev'] = abs(en / float(T['e_nrev']) - 1)
    b0, _ = _beta0_ratio(world, c, state, paths)
    if float(par.beta_0) == 0.0 and np.isfinite(b0) and b0 >= SPEC['beta0_ratio']:
        err['beta0_ratio'] = 0.0 if b0 <= SPEC['beta0_range'][1] else abs(b0 / SPEC['beta0_range'][1] - 1)
    else:
        err['beta0_ratio'] = abs(b0 / SPEC['beta0_ratio'] - 1)
    ok = all(np.isfinite(v) for v in err.values()) and err['gruen'] < TOL['gruen'][1] and \
        err['e_rating'] < TOL['e_rating'][1] and err['e_nrev'] < TOL['e_nrev'][1] and \
        err['beta0_ratio'] < TOL['beta0_ratio'][1]
    return bool(ok), err


def block_B(world, c, state, paths):
    """the B updates of DESIGN.md 3.2 on the frozen warm-end state; at the end theta_ref_shop [S, 9, 3] = frozen-state
    theta per (s, k, seg) (D64; the next measurement re-syncs it to its own warm end, D115).

    D119 sweep: alpha_level -> templates (D113) -> sigmas -> betas -> templates -> beta0 -> alpha_level, run twice or
    until the same-state B targets are within tolerance (_b_targets_ok); then deal, loss, returns, a_rate.
    D110 guards: a solve_sigmas update is rejected (snapshot after alpha_level restored) when the full-tolerance E_j
    solve at the new (sigma, sigma_b) misses by >= 1 % while it held before; the same check after alpha_level_2 (then
    betas, beta0 and alpha_level_2 are re-run at the restored sigmas); if E_dev >= b_reject_E at the end of the sweeps
    the whole block B is discarded for the round (round-start parameters kept)."""
    cw = world.cats[c]
    par = cw.params
    tm = {}
    out = {}
    D = cw.diag.setdefault('calib', {})
    tolr = SPEC['tol_rel']

    def run(name, fn, *a, **k):
        t0 = time.time()
        out[name] = fn(*a, **k)
        tm[name] = tm.get(name, 0.0) + time.time() - t0
        return out[name]

    def edev(name):
        v = out.get(name)
        return float(v.get('E_dev', np.inf)) if isinstance(v, dict) else np.inf
    snap = _param_snapshot(cw)
    sweeps = []
    snap_1 = None
    for sw in range(2):
        run('alpha_level', solve_alpha_level, world, c, state, paths)
        e1 = edev('alpha_level')
        run('templates_1', _loop_template_alpha, world, c, state, paths)
        snap_s = _param_snapshot(cw)
        if sw == 0:
            snap_1 = (snap_s, e1)                               # D130: state after the first alpha_level
        run('sigmas', solve_sigmas, world, c, state, paths)
        inner = D.get('sigmas', {}).get('inner') or {}
        e_dev = float(inner.get('E_dev', np.inf)) if isinstance(inner, dict) else np.inf
        rejected = None
        if not (np.isfinite(e_dev) and e_dev < tolr) and e1 < tolr:
            # D110: the E_j / conv inner solve failed at the new (sigma, sigma_b) although it held at the entry values:
            # reject the update (E_j is a target without fallback, Gruen has the s4 fallback)
            _param_restore(cw, snap_s)
            rejected = dict(E_dev=e_dev, sigma=par.sigma, sigma_b=par.sigma_b, after='sigmas')
            D.setdefault('sigma_rejections', []).append(e_dev)
        run('betas', solve_betas, world, c, state, paths)
        run('templates_2', _loop_template_alpha, world, c, state, paths)
        run('beta0', solve_beta0, world, c, state, paths)
        run('alpha_level_2', solve_alpha_level, world, c, state, paths)
        if rejected is None and not edev('alpha_level_2') < tolr and e1 < tolr:
            # D110 (second check): E_j lost after the betas moved at the new sigmas -> back to the entry sigmas
            _param_restore(cw, snap_s)
            rejected = dict(E_dev=edev('alpha_level_2'), sigma=par.sigma, sigma_b=par.sigma_b, after='alpha_level_2')
            D.setdefault('sigma_rejections', []).append(rejected['E_dev'])
            run('betas', solve_betas, world, c, state, paths)
            run('templates_2', _loop_template_alpha, world, c, state, paths)
            run('beta0', solve_beta0, world, c, state, paths)
            run('alpha_level_2', solve_alpha_level, world, c, state, paths)
        run('templates_3', _loop_template_alpha, world, c, state, paths)
        rec = dict(sweep=sw + 1, E_dev=edev('alpha_level_2'), sigma=par.sigma, sigma_b=par.sigma_b,
                   rejected=rejected)
        if not (np.isfinite(rec['E_dev']) and rec['E_dev'] < _mi('b_reject_E')):
            sweeps.append(rec)
            break
        if sw == 0:
            t0 = time.time()
            ok_b, errs = _b_targets_ok(world, c, state, paths)
            tm['b_check'] = time.time() - t0
            rec['check'] = errs
            sweeps.append(rec)
            if ok_b:
                break
        else:
            sweeps.append(rec)
    out['sweeps'] = sweeps
    e2 = edev('alpha_level_2')
    if not (np.isfinite(e2) and e2 < _mi('b_reject_E')):
        # D110 (last resort): the E_j / conv solve failed outright -> this round's block B is discarded (round-start
        # parameters kept); the warm-end corrections (D108) still move the next steady state
        e_meas = D.get('last_E_err')
        keep = (_mi('b_partial_keep') and snap_1 is not None and np.isfinite(snap_1[1]) and
                (snap_1[1] < _mi('b_reject_E') or (e_meas is not None and snap_1[1] < e_meas)))
        if keep:
            # D130: keep the state after the first alpha_level (E_j moved toward the target; sigmas, betas, beta_0 at
            # the round start) and continue with the promotion / return / repeat solves on it
            _param_restore(cw, snap_1[0])
            p0 = snap['p']
            for k_ in ('sigma', 'sigma_b', 'beta_r', 'beta_n', 'beta_0'):
                setattr(par, k_, p0[k_])
            _set_delta(cw)
            out['restored'] = ('block B partly kept (D130): final E_j solve failed (E_dev %.3g); state after the first '
                               'alpha_level (E_dev %.3g) kept' % (e2, snap_1[1]))
            D.setdefault('failures', []).append('B_E_partial')
        else:
            _param_restore(cw, snap)
            out['restored'] = 'block B discarded: E_j solve failed (E_dev %.3g)' % e2
            D.setdefault('failures', []).append('B_E')
            out['timing'] = tm
            return out
    d = run('deal', solve_deal, world, c, state, paths)
    run('loss', solve_loss, world, c, state, paths, promo=d.pop('_promo'))
    d.pop('E_own', None)
    run('returns', solve_returns, world, c, state, paths)
    run('a_rate', solve_a_rate, world, c)
    if not _params_finite(cw):
        _param_restore(cw, snap)
        out['restored'] = 'non-finite parameters after block B: restored the values of the round start'
        D.setdefault('failures', []).append('B')
    x, r0 = _base(world, c, state, paths)
    th = r0.get('theta')
    if th is not None and np.all(np.isfinite(th)):
        par.theta_ref_shop = np.transpose(np.asarray(th, float).reshape(S.NSEG, x['Sn'], S.NSUB), (1, 2, 0)).copy()
    out['timing'] = tm
    return out


_SNAP_PARAMS = ('d_level', 'sigma', 'sigma_b', 'beta_r', 'beta_n', 'beta_0', 'beta_deal', 'lambda_loss', 'beta_len',
                'rho0', 'rho_pol', 'mu_bid', 'psi', 'a_max', 'kappa_org_med', 'Zd_med', 'M', 'AOV')


# D128 rev 1 (round-5 review P1): the Gruen classification of solve_sigmas belongs to the (sigma, sigma_b) it was made
# at; every restore of the parameters (D110 rejection, D130 partial keep, B_E discard, non-finite / exception restores,
# best-round restore) restores these diag keys with them
_GRUEN_DIAG = ('gruen_fallback', 'gruen_fallback_gap', 'gruen_own_gap', 'gruen_fallback_reason', 'gruen_edge', 'sigmas',
               'gruen_rival_bound')


def _gruen_diag_snapshot(cw):
    D = cw.diag.get('calib', {})
    return {k: copy.copy(D[k]) for k in _GRUEN_DIAG if k in D}


def _gruen_diag_restore(cw, gd):
    """keys absent from the snapshot are removed (they did not exist at the snapshot)."""
    if gd is None:
        return
    D = cw.diag.setdefault('calib', {})
    for k in _GRUEN_DIAG:
        if k in gd:
            D[k] = copy.copy(gd[k])
        else:
            D.pop(k, None)


def _param_snapshot(cw):
    par = cw.params
    return dict(p={k: getattr(par, k) for k in _SNAP_PARAMS}, alpha=cw.items.alpha.copy(), u=cw.shops.u_s.copy(),
                th=None if par.theta_ref_shop is None else np.array(par.theta_ref_shop, copy=True),
                gd=_gruen_diag_snapshot(cw))


def _params_finite(cw):
    par = cw.params
    ok = all(np.isfinite(getattr(par, k)) for k in _SNAP_PARAMS if getattr(par, k) is not None)
    riv = cw.items.owner >= 1
    return bool(ok and np.all(np.isfinite(cw.items.alpha[riv])) and np.all(np.isfinite(cw.shops.u_s)))


def _param_restore(cw, snap):
    par = cw.params
    for k, v in snap['p'].items():
        setattr(par, k, v)
    cw.items.alpha[:] = snap['alpha']
    cw.shops.u_s[:] = snap['u']
    par.theta_ref_shop = snap['th']
    _gruen_diag_restore(cw, snap.get('gd'))                 # D128 rev 1: the Gruen classification goes with sigma
    _set_delta(cw)


# =====================================================================================================================
# 10. blocks C and D
# =====================================================================================================================
def _cm(cw, market, units, P=None):
    """contribution margin per shop (D67 contribution / revenue) at units [n]."""
    P = _preg(cw, market) if P is None else P
    riv = _rival_items(cw, market)
    owner = np.maximum(cw.items.owner, 0)
    rev = np.bincount(owner, weights=np.nan_to_num(units * P) * riv, minlength=cw.shops.S)
    con = _contribution(cw, market, units).reshape(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(rev > 0, con / np.where(rev > 0, rev, 1.0), 0.0), rev


def _resolve_bids(world, cw, market, paths, t, units=None):
    """DS budgets (trailing revenue = the season-1 expected daily revenue of the frozen state, D6) and the lowest
    spending bids at the season-1 expected searches (ads.rival_budgets / ads.solve_rival_bids) -> market.ads."""
    o = _opts(P=_preg(cw, market))
    st = demand.prepare_state(world, cw, market, paths, t, C.WORLD_SCOPE, o)
    sexp = np.asarray(st.searches_exp, float)
    if units is None:
        units = np.asarray(_eng(world, cw, market, paths, t, P=_preg(cw, market), units_only=True)['units'],
                           float).reshape(-1)
    cm, rev = _cm(cw, market, units)
    bud = ads.rival_budgets(cw, market, rev, cm, float(world.targets.get('e_LR', 0.05)), sexp)
    bids, _ = _solve_bids(cw, market, ads.make_auctions(cw, paths, t), bud, sexp, bids0=market.ads.bid.copy())
    rs = _rival_shops(cw, market)
    market.ads.budget[:HEAD, rs] = bud[:HEAD, rs]
    market.ads.bid[:HEAD, rs] = bids[:HEAD, rs]
    return bud, bids


def _impressions(world, cw, market, paths, t):
    """expected slot-weighted head-term impressions per shop [S] and expected arrivals of the frozen state (season 1)."""
    o = _opts(P=_preg(cw, market))
    st = demand.prepare_state(world, cw, market, paths, t, C.WORLD_SCOPE, o)
    da = ads.prepare_ads(world, cw, market, paths, t, st, 1.0, False, resolve_bids=False, record_stats=False)
    r = _eng(world, cw, market, paths, t, P=_preg(cw, market), dayads=da)
    sx = np.asarray(r.get('searches_exp', st.searches_exp), float)
    ads.impressions_head(da, sx[:HEAD])
    return np.asarray(da.impressions_w, float)[:HEAD].sum(0), float(np.sum(np.asarray(r['arrivals'], float)))


def _e_lr_at(world, c, state, paths, a_max, init=None):
    """D105: revenue-weighted own e_LR of the rivals at a_max, measured around the CONTROLLED steady state
    at that a_max (u_s, d_level, M follow Rev_s / conv as in round 1, kappa_org_med follows share_org, psi follows s_aw;
    MODULE_INVENTED elr_ctl_track), warm-started from `init` (default: the round's steady state).  The +-1 % own-budget
    rows (own_e_LR) keep every parameter fixed.  Rev 2 used the UNcontrolled steady state at the round's parameters:
    away from the calibration point it is winner-take-all (world 1 toys, a_max 1e-4: rival revenue/day 4, 3381, 3, 8, 2),
    so e_LR was measured on a different market and jumped with a_max."""
    cw = world.cats[c]
    cw.params.a_max = float(a_max)
    priv = state.extra.setdefault(_PRIV, {})
    if init is None:
        init = priv.get('ss_expected')
    ss = steady_state(world, c, paths, init=init if init is not None else state, track=tuple(_mi('elr_ctl_track')),
                      materialise=False)
    base = ss.extra[_PRIV]['ss_expected']
    base.extra[_PRIV] = dict(budgets=ss.extra[_PRIV]['budgets'])
    if _mi('elr_skip_nonconv') and not ss.extra[_PRIV]['ss_info'].get('converged', True):
        # D106: no +-1 % rows around a base that is not a fixed point (e_LR = nan, the trial counts as failed)
        S_ = cw.shops.S
        el = dict(e=np.full(S_, np.nan), mean=float('nan'), marginal_return=np.full(S_, np.nan), iterations=[])
        return el['mean'], base, el
    el = own_e_LR(world, c, base, paths)
    return el['mean'], base, el


def block_C(world, c, state, paths, a_max_search=True):
    """mu_bid (rivals' click-weighted head-term CPC = cpc_ref cpc_index; rival bids by ads.solve_rival_bids with warm
    starts), rival G at the new bids, psi from s_aw, a_max from e_LR -- each rival's OWN long-run elasticity in the
    analytic steady state, one shop perturbed per batch row, revenue-weighted mean (D57; feasibility recorded) --,
    kappa_org_med from share_org; thin_bound refreshed (D58)."""
    cw = world.cats[c]
    par, T = cw.params, world.targets
    x = _ctx(world, c, state)
    rs, t = x['rs'], x['t']
    out, tm = {}, {}
    # warm-end measurements of this round (D122: residual form of the ad-block solves; see MODULE_SPEC_NOTES)
    wme = cw.diag.get('calib', {}).get('last_meas') or {}
    resid = bool(_mi('c_residual')) and bool(wme)
    G_w = np.array(state.shops.G, float, copy=True)               # warm-end G (warm-up recursion)
    # (i) mu_bid: ln CPC is ~ linear in mu (every bid scales with the outsiders' level)
    t0 = time.time()
    tgt = float(par.cpc_ref) * _cidx(paths, t)
    units = np.asarray(_eng(world, cw, state, paths, t, P=x['P'], units_only=True)['units'], float).reshape(-1)

    def lcpc_f(mu):
        par.mu_bid = float(mu)
        _resolve_bids(world, cw, state, paths, t, units)
        c_ = _rival_cpc(x, _eng(world, cw, state, paths, t, P=x['P']))
        return math.log(c_ / tgt) if np.isfinite(c_) and c_ > 0 else float('nan')
    mu0 = float(par.mu_bid)
    f0f = lcpc_f(mu0)
    # D122: the frozen CPC (bids re-solved for season-1 DS budgets) and the measured warm-end CPC (warm-up bids from
    # the seasonal trailing revenue) differ by a persistent factor; the secant aims the frozen CPC at target x
    # frozen / warm (same mu), so the next warm end hits the target when the factor is stable
    off_c = 0.0
    cw_ = float(wme.get('cpc', float('nan'))) if resid else float('nan')
    if resid and np.isfinite(cw_) and cw_ > 0 and np.isfinite(f0f):
        off_c = math.log(cw_ / tgt) - f0f
    off_c = float(np.clip(off_c, -math.log(_mi('c_residual_clip')), math.log(_mi('c_residual_clip'))))

    def lcpc(mu):
        v = lcpc_f(mu)
        return v + off_c if np.isfinite(v) else v
    imp0, arr0 = _impressions(world, cw, state, paths, t)          # frozen relation at mu0 (re-solved bids)
    G_f0 = imp0 / max(arr0, 1e-300) / (1 - float(T['lambda_G']))
    f0 = f0f + off_c
    mu, fm, i, okm = _secant(lcpc, mu0, mu0 - f0, mu0 - 10.0, mu0 + 10.0, tol=_mi('mu_tol'),
                             max_evals=int(_mi('mu_newton_iter')), f0=f0)
    lcpc(mu)
    cpc = tgt * math.exp(fm) if np.isfinite(fm) else float('nan')
    out['mu_bid'] = dict(mu_bid=par.mu_bid, cpc=cpc, target=tgt, iterations=i + 1, residual_offset=off_c)
    tm['mu_bid'] = time.time() - t0
    # (ii) G at the new bids (steady-state relation G = impressions flow / (1 - lambda_G)), (iii) psi
    imp, arr = _impressions(world, cw, state, paths, t)
    G_f1 = imp / max(arr, 1e-300) / (1 - float(T['lambda_G']))
    if resid and np.all(np.isfinite(G_w[rs])) and np.all(G_w[rs] > 0):
        # D122: predicted warm-end G at the new bids = warm-end G x frozen-relation change (new / old bids)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(G_f0 > 0, G_f1 / np.where(G_f0 > 0, G_f0, 1.0), 1.0)
        state.shops.G[rs] = G_w[rs] * ratio[rs]
    else:
        state.shops.G[rs] = G_f1[rs]
    gmed = float(np.median(state.shops.G[rs]))
    if gmed > 0:
        par.psi = -math.log(1 - float(cw.targets['s_aw'])) / gmed
    out['psi'] = dict(psi=par.psi, G_med=gmed, G_med_frozen=float(np.median(G_f1[rs])), residual=resid)
    # (iv) a_max on the own long-run elasticity (D57); a_max_search=False keeps a_max (diagnostics only)
    skip = False
    if a_max_search:
        t0 = time.time()
        lo, hi = _mi('a_max_bracket')
        e_t = float(T['e_LR'])
        cache = {}
        snap0 = _param_snapshot(cw)
        rep0 = (par.rep, None if par.rep_shop is None else np.array(par.rep_shop, copy=True))
        last = {'base': None}

        def f(a):
            """ln(e_LR(a) / target) on the controlled base (D105); warm start from the last evaluated base."""
            a = min(max(float(a), lo), hi)
            if a not in cache:
                _param_restore(cw, snap0)
                par.rep, par.rep_shop = rep0[0], None if rep0[1] is None else rep0[1].copy()
                e, base, el = _e_lr_at(world, c, state, paths, a, init=last['base'])
                last['base'] = base
                v = math.log(e / e_t) if np.isfinite(e) and e > 0 else float('nan')
                cache[a] = (v, base, el, _param_snapshot(cw),
                            (par.rep, None if par.rep_shop is None else np.array(par.rep_shop, copy=True)), e)
            return cache[a][0]
        prev = cw.diag.get('calib', {}).get('e_LR_scan')
        skip = bool(prev) and not cw.diag['calib'].get('a_max_feasible', True) and \
            min([abs(math.log(e / e_t)) for _, e in prev if e > 0] or [0.0]) > math.log(float(_mi('a_max_rescan_gap')))
        grid = [] if skip else sorted(set([min(max(float(par.a_max), lo), hi)] + [float(g) for g in _mi('a_max_grid')]))
        vals = [(a, f(a)) for a in grid]
        ok, a_best, ev = False, None, len(vals)
        for (a1, v1), (a2, v2) in zip(vals[:-1], vals[1:]):
            if np.isfinite(v1) and np.isfinite(v2) and v1 * v2 <= 0:
                g = lambda la: f(math.exp(la))                                       # noqa: E731
                la, fa, ev2, ok = _secant(g, math.log(a1), math.log(a2), math.log(a1), math.log(a2),
                                          tol=_mi('a_max_tol'), f0=v1, max_evals=int(_mi('a_max_evals')) - ev)
                ev += ev2
                a_best = math.exp(la)
                break
        if skip:
            # D106: infeasible by more than a_max_rescan_gap in an earlier round -> keep a_max (no evaluation; measure()
            # reports the round's own e_LR)
            out['a_max'] = dict(a_max=float(par.a_max), e_LR=float('nan'), target=e_t, evals=0, feasible=False,
                                scan=prev, kept=True)
            tm['a_max'] = time.time() - t0
        if not ok and not skip:
            # D106: no root on the grid -> keep the point closest to the target in ln e_LR (awareness block infeasible);
            # round 5: among the grid points a_max >= a_max_fallback_min (with a_max = 0.01 the large rivals reach
            # their revenue through ~2 % consideration, buy with probability ~0.4 once considered and their shop-wide
            # E_j is compressed by (1 - Pb): 3 of the 4 such categories of the 2026-11-25 bank failed on E_j)
            # round 5 (D106 rev 2): ... and at most a_max_fallback_max -- without a root a_max is not identified by its
            # target (the grid points differ by 2-13 % in e_LR against a target 8-20 x lower), while a_max = 1 makes the
            # consideration sets so large that the demand block stops converging (test builds: 1 of 6 a_max = 1
            # categories converged, 12 of 12 at a_max 0.1 / 0.2)
            cand = [(abs(v), a) for a, v in vals if np.isfinite(v)]
            lo_f, hi_f = _mi('a_max_fallback_min') - 1e-12, _mi('a_max_fallback_max') + 1e-12
            cand_hi = [cv for cv in cand if lo_f <= cv[1] <= hi_f]
            a_best = min(cand_hi or cand)[1] if cand else min(max(float(par.a_max), lo_f), hi_f)
    if a_max_search and not skip:
        feasible = bool(ok)
        a = min(max(float(a_best), lo), hi)
        f(a)
        _, base, el, snap_a, rep_a, e_a = cache[a]
        _param_restore(cw, snap_a)                                # the controlled base's u_s, d_level, M, kappa, psi at a
        par.rep, par.rep_shop = rep_a[0], None if rep_a[1] is None else rep_a[1].copy()
        par.a_max = a
        par.psi = float(snap0['p']['psi'])                        # s2: psi from s_aw at the WARM-END G_med (step iii);
        #                                                           the tracked psi only held s_aw on the e_LR bases
        state.extra.setdefault(_PRIV, {})['ss_expected'] = base
        par.e_LR_own = el['e']
        D = cw.diag.setdefault('calib', {})
        D['a_max_feasible'] = feasible
        D['e_LR_scan'] = [(float(k), float(v[5])) for k, v in sorted(cache.items())]
        out['a_max'] = dict(a_max=a, e_LR=e_a, target=e_t, evals=len(cache), feasible=feasible,
                            scan=D['e_LR_scan'])
        tm['a_max'] = time.time() - t0
    # (v) kappa_org_med on share_org (Zd_med = median warm-end Zd)
    par.Zd_med = float(np.median(state.shops.Zd[rs]))
    so_t = float(cw.targets['share_org'])

    def g_f(lk):
        par.kappa_org_med = math.exp(lk)
        r = _eng(world, cw, state, paths, t, P=x['P'])
        so = _share_org(x, r)
        return math.log(so / so_t) if np.isfinite(so) and so > 0 else float('nan')
    klo, khi = _mi('kappa_bracket')
    lk0 = math.log(min(max(float(par.kappa_org_med), klo), khi))
    g0f = g_f(lk0)
    # D122: residual form as for the CPC (frozen state with season-1 re-solved bids vs the measured warm end)
    off_k = 0.0
    sw_ = float(wme.get('share_org', float('nan'))) if resid else float('nan')
    if resid and np.isfinite(sw_) and sw_ > 0 and np.isfinite(g0f):
        off_k = math.log(sw_ / so_t) - g0f
    off_k = float(np.clip(off_k, -math.log(_mi('c_residual_clip')), math.log(_mi('c_residual_clip'))))

    def g(lk):
        v = g_f(lk)
        return v + off_k if np.isfinite(v) else v
    g0 = g0f + off_k
    lk, gk, evk, okk = _secant(g, lk0, lk0 - g0, math.log(klo), math.log(khi), tol=1e-6, f0=g0)
    # D129 (round 5): the warm-end share_org error flipped sign since the previous round -> the residual step
    # overshot (frozen sensitivity below the round-to-round one: world 903 apparel alternated kappa 0.56 / 0.35 for 10
    # rounds, warm-end errors -0.2 / +0.2 damped by only ~0.9 per round); take the step at kappa_damp
    D_ = cw.diag.setdefault('calib', {})
    e_w = math.log(sw_ / so_t) if (np.isfinite(sw_) and sw_ > 0) else float('nan')
    e_prev = D_.get('share_org_werr')
    damp_k = 1.0
    if np.isfinite(e_w) and e_prev is not None and np.isfinite(e_prev) and e_w * e_prev < 0 and \
            abs(e_w) >= SPEC['tol_rel']:
        damp_k = float(_mi('kappa_damp'))
        lk = lk0 + damp_k * (lk - lk0)
    D_['share_org_werr'] = e_w
    par.kappa_org_med = math.exp(lk)
    out['kappa'] = dict(kappa_org_med=par.kappa_org_med, err=gk, evals=evk, converged=bool(okk), residual_offset=off_k,
                        damp=damp_k)
    # (vi) thinning bound (D58)
    _set_thin_bound(cw)
    out['timing'] = tm
    return out


def _solve_level(world, c, state, paths, max_iter=30, sync_theta=True):
    cw = world.cats[c]
    par = cw.params
    x = _ctx(world, c, state)
    eps = _mi('level_fd')
    tgt = _logit(float(cw.targets['conv']))
    dv = np.zeros((2, x['n']))
    dv[1] = eps
    for i in range(max_iter):
        _set_delta(cw)
        r = _eng_rows(world, cw, state, paths, x['t'], 2, row_kw=dict(dv=dv), P=x['P'][None, :])
        cv = np.asarray(r['conv'], float).reshape(-1)
        if sync_theta and 'theta' in r:
            _sync_theta(cw, np.asarray(r['theta'])[0])
        err = tgt - _logit(cv[0])
        if abs(cv[0] / float(cw.targets['conv']) - 1) < _mi('tol_conv_inner'):
            break
        slope = (_logit(cv[1]) - _logit(cv[0])) / eps
        par.d_level += min(max(err / max(slope, 0.05), -2.0), 2.0)
    _set_delta(cw)
    return float(cv[0])


def _new_revenue(x, r):
    un = np.asarray(r['units_new'], float)
    un = un.reshape((-1, x['n']))
    w = np.nan_to_num(un * x['P'][None, :]) * x['riv'][None, :]
    owner = np.maximum(x['owner'], 0)
    out = np.zeros((un.shape[0], x['Sn']))
    for b in range(un.shape[0]):
        out[b] = np.bincount(owner, weights=w[b], minlength=x['Sn'])
    units = np.zeros((un.shape[0], x['Sn']))
    for b in range(un.shape[0]):
        units[b] = np.bincount(owner, weights=un[b] * x['riv'], minlength=x['Sn'])
    return out, units


def block_D(world, c, state, paths):
    """u_s per rival by Newton on NEW-customer revenue (D65): target Rev_s (1 - rep_s) with rep_s = the shop's
    steady-state repeat share, step du = ln(target / achieved_new) / (d ln Rev_new / du) on the frozen state (equivalently
    the long-run response); median shift into d_level; re-solve d_level (conv); M = sum Rev (1 - rep) / (365 AOV conv).

    (The next round's steady state is a controlled fixed point that moves u_s, d_level and M further on the long-run
    response with the warm-end defect corrections, see _track_size.)"""
    cw = world.cats[c]
    par, sh = cw.params, cw.shops
    x = _ctx(world, c, state)
    rs = x['rs']
    eps = _mi('u_fd')
    dv = np.zeros((1 + len(rs), x['n']))
    for i, s in enumerate(rs):
        dv[1 + i, x['owner'] == s] = eps
    r = _eng_rows(world, cw, state, paths, x['t'], len(dv), row_kw=dict(dv=dv), P=x['P'][None, :])
    rn, _ = _new_revenue(x, r)
    sc = _scale(r, par)
    rep = np.asarray(par.rep_shop if par.rep_shop is not None else np.full(x['Sn'], par.rep), float)
    rep = np.where(np.isfinite(rep), rep, par.rep)
    steps = {}
    clipv = float(_mi('newton_u_clip'))
    for i, s in enumerate(rs):
        ach = 365.0 * rn[0, s] * sc
        tgt = float(sh.Rev_target[s]) * (1 - rep[s])
        der = (math.log(rn[1 + i, s]) - math.log(rn[0, s])) / eps if rn[1 + i, s] > 0 and rn[0, s] > 0 else 1.0
        du = math.log(tgt / ach) / max(der, 1e-3) if ach > 0 else clipv
        du = min(max(du, -clipv), clipv)
        sh.u_s[s] += du
        steps[int(s)] = du
    med = float(np.median(sh.u_s[rs]))
    sh.u_s[rs] -= med
    par.d_level += med
    _set_delta(cw)
    conv = _solve_level(world, c, state, paths)
    r = _eng(world, cw, state, paths, x['t'], P=x['P'])
    rn, un = _new_revenue(x, r)
    aov = float(rn[0, rs].sum() / un[0, rs].sum()) if un[0, rs].sum() > 0 else float(par.AOV)
    par.AOV = aov
    par.conv = float(cw.targets['conv'])
    M_old = float(par.M)
    par.M = float(np.sum(sh.Rev_target[rs] * (1 - rep[rs]))) / (365.0 * aov * float(cw.targets['conv']))
    return dict(du=steps, median_shift=med, conv=conv, AOV=aov, M=par.M, M_change=par.M / M_old - 1)


# =====================================================================================================================
# 11. post-convergence
# =====================================================================================================================
def solve_templates(world, c, state, paths):
    """s11.1 step 8 for every reserve template and every rival item outside its shop's K_vis window: alpha_j, units_ref_j,
    theta_ref_j [3] in the calibration state (batched bisection over extra_items; DESIGN.md 3.2 step 5)."""
    cw = world.cats[c]
    it, par = cw.items, cw.params
    x, r0 = _base(world, c, state, paths)
    win = x['win']
    # in-window rival items: warm-end calibration values
    u0 = np.asarray(r0['units'], float).reshape(-1)
    it.units_ref[win] = u0[win]
    tr = par.theta_ref_shop
    if tr is not None:
        it.theta_ref[win] = np.asarray(tr)[x['owner'][win], x['sub'][win], :]
    # templates: reserve, rival items beyond the window, dormant entrants' items (D48, D22)
    js = np.flatnonzero(~win & ((it.owner == -1) | (it.owner >= 1)))
    return _template_alpha(world, c, state, paths, js, x=x, r0=r0, units_ref=True)


def _loop_template_alpha(world, c, state, paths, tol=None, max_iter=None):
    """D113: template-method alpha (s11.1 step 8, D48) of the loop templates at the current parameters."""
    cw = world.cats[c]
    return _template_alpha(world, c, state, paths, _loop_templates(cw, state), tol=tol, max_iter=max_iter)


def _loop_templates(cw, market, x=None):
    """D113: the template-method items whose alpha the loop's measurements use -- rival items outside their K_vis window
    (they enter the window in the Gruen rows, D112) and the beta_0 template sample."""
    x = _ctx_static(cw, market) if x is None else x
    out = np.flatnonzero(x['riv'] & ~x['win'])
    return np.union1d(out, _beta0_sample(cw)).astype(int)


def _ctx_static(cw, market):
    riv = _rival_items(cw, market)
    return dict(riv=riv, win=_in_window(cw, market))


def _template_alpha(world, c, state, paths, js, x=None, r0=None, units_ref=False, tol=None, max_iter=None):
    """s11.1 step 8 alpha_j of the templates js in their calibration state (batched safeguarded secant); with
    units_ref also units_ref_j and theta_ref_j.  Used by solve_templates (post-convergence, all templates) and, D113,
    inside block B for the loop templates."""
    cw = world.cats[c]
    it, par = cw.items, cw.params
    if x is None or r0 is None:
        x, r0 = _base(world, c, state, paths)
    win = x['win']
    u0 = np.asarray(r0['units'], float).reshape(-1)
    js = np.asarray(js, int)
    if not len(js):
        return dict(n=0, failures=[])
    ts = _TemplateState(world, c, state, paths, js)
    a_prev = np.asarray(it.alpha, float)[js].copy()
    has = np.zeros(len(js), bool)
    has[np.unique(ts.tpl_of_pair)] = True
    Et = np.asarray(it.E, float)[js]
    okr = win & np.isfinite(it.alpha) & (u0 > 0)
    ratio = float(np.sum(u0[okr] * it.alpha[okr]) / np.sum(u0[okr] * it.E[okr])) if okr.any() else (1 - par.sigma)
    xa = np.log(np.maximum(Et * ratio, 1e-3))
    tol = math.log(1 + (_mi('template_tol') if tol is None else tol))

    def evalE(xv):
        it.alpha[js] = np.exp(xv)
        e = ts.elasticity()
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.log(e) - np.log(Et)
    fa = evalE(xa)
    xb = xa - np.where(np.isfinite(fa), fa, 0.0)
    fb = evalE(xb)
    lo = np.full(len(js), -np.inf)
    hi = np.full(len(js), np.inf)
    for x_, f_ in ((xa, fa), (xb, fb)):
        lo = np.where(f_ < 0, np.maximum(lo, x_), lo)
        hi = np.where(f_ > 0, np.minimum(hi, x_), hi)
    k = 0
    for k in range(int(max_iter or _mi('template_max_iter'))):
        done = ~has | (np.abs(fb) < tol)
        if done.all():
            break
        with np.errstate(divide='ignore', invalid='ignore'):
            xn = xb - fb * (xb - xa) / (fb - fa)
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        mid = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), np.where(np.isfinite(lo), lo + 0.5,
                                                                                     hi - 0.5))
        xn = np.where(bad, mid, xn)
        xn = np.where(done, xb, xn)
        fn = evalE(xn)
        lo = np.where(fn < 0, np.maximum(lo, xn), lo)
        hi = np.where(fn > 0, np.minimum(hi, xn), hi)
        xa, fa, xb, fb = xb, fb, xn, fn
    a_new = np.exp(xb)
    keep = ~np.isfinite(a_new) | (a_new <= 0)
    if keep.any():
        # no finite root in this evaluation (e.g. overflow at an extreme sigma_b of the sigma search): keep the
        # previous alpha of those templates (D113 robustness; they are re-solved at the next call)
        a_new[keep] = a_prev[keep]
    it.alpha[js] = a_new
    if units_ref:
        u, th = ts.evaluate(full=True)
        it.units_ref[js] = ts.per_template(u)
        it.theta_ref[js] = ts.per_template(th)
    fail = js[~has | ~(np.abs(fb) < tol)].tolist()
    _set_delta(cw)
    return dict(n=len(js), iterations=k + 1, failures=fail, max_err=float(np.nanmax(np.abs(fb[has]))) if has.any()
                else float('nan'), pairs=len(ts.pairs), rows=ts.nrow)


def _median_rival(sh):
    riv = [s for s in range(1, sh.S) if sh.kind[s] == 'rival' and np.isfinite(sh.Rev_target[s])]
    if not riv:
        return None
    riv.sort(key=lambda s: (float(sh.Rev_target[s]), s))
    return riv[(len(riv) - 1) // 2]


def _ship_units(cw, state):
    """CD2 (round 5) / s11.1 step 5 "每月件数 = 对手在校准状态下的预期月销量": monthly units of every rival item in its shop's
    consolidated shipment = 30 x units_ref inside the shop's K_vis window of `state` and 0 outside it (an item outside
    the window sells nothing in the calibration state; its template-method units_ref serves alpha and theta_ref only,
    D48); nan for reserve templates and dormant entrants' items (each added alone to the median rival's shipment).
    Rev 3 shipped every rival item at 30 x units_ref, out-of-window items at their template-state units (world 1
    apparel median rival: 6.06 x Rev_target, FCL; in-window only: 1.000 x, LCL).  state None (unit tests without a
    market state of the category): every rival item ships its 30-day units_ref."""
    it = cw.items
    own = np.asarray(it.owner, int)
    u = np.asarray(it.units_ref, float)
    riv = np.isin(own, _rival_shops_static(cw))
    win = riv if state is None else (_in_window(cw, state) & riv)
    q = np.full(it.n, np.nan)
    q[riv] = np.where(win[riv], 30.0 * u[riv], 0.0)
    return q


def solve_c0(world, c, state, paths, rivals_only=False):
    """s11.1 step 5 / s9.1 reference FOB at the tier of q_r,j = max(custom_moq_j, 30-day calibration-state units) (D71):
    monthly consolidated rival shipments of the calibration-state sales (CD2: in-window items at 30 x units_ref, items
    outside the K_vis window at 0, _ship_units); reserve templates (and dormant entrants' items) added alone to the
    median rival's shipment at 30 x their template-state units_ref.  Fills items.q_r, q_ship and c0.
    Returns (rival failures (swap list), reserve not offered count)."""
    cw = world.cats[c]
    it, sh = cw.items, cw.shops
    n = it.n
    kg = np.asarray(it.weight_lb, float) * logistics.LB_KG
    cbm = np.asarray(it.vol_in3, float) * logistics.IN3_CBM
    du = np.asarray(it.duty0, float)
    m = np.asarray(it.m, float)
    hts = [str(h) for h in it.hts]
    q30 = np.where(np.isfinite(it.units_ref), 30.0 * np.asarray(it.units_ref, float), np.nan)
    ship = _ship_units(cw, state)
    moq = np.asarray(it.custom_moq, float) if it.custom_moq is not None else np.ones(n)
    q_tier = np.where(np.isfinite(ship), ship, q30)               # 30-day calibration-state units (D71 tier)
    at0 = paths.at(0)
    rates = dict(fax=at0['fax'], lcl=at0['lcl'], fbx=at0['fbx'])
    own = np.asarray(it.owner, int)
    c0 = np.full(n, np.nan)

    def fixed_point(idx, qty):
        # the shipment holds the items with q > 0 (value, kg, CBM, distinct HTS codes: an item at q = 0 is listed with
        # a shipped item's code); every item of the shop is costed at the shipment's freight + fees per CBM (volume
        # share, defined for q = 0 too)
        h0 = hts[int(idx[np.argmax(qty > 0)])]
        hs = [hts[j] if qty[i] > 0 else h0 for i, j in enumerate(idx)]
        cc = m[idx] / (1 + du[idx])
        for _ in range(60):
            pu, al = logistics.reference_landed_cost(kg[idx], cbm[idx], qty, cc, du[idx], hs, rates)
            new = logistics.invert_c0(m[idx], al, du[idx])
            if np.all(np.abs(new - cc) < 1e-12):
                cc = new
                break
            cc = new
        return cc
    fallback = []
    for s in range(1, sh.S):
        js = np.flatnonzero(own == s)
        if not len(js):
            continue
        q = ship[js]
        if not np.all(np.isfinite(q)) or q.sum() <= 0:
            fallback.extend(js.tolist())
            continue
        c0[js] = fixed_point(js, q)
    if rivals_only:
        # D114 provisional check inside the loop: rival rows only, nothing written to the items
        bad = (own >= 1) & ~(np.isfinite(c0) & (c0 > 0)) & ~np.isin(np.arange(n), fallback)
        return np.flatnonzero(bad).tolist(), c0
    it.q_r[:] = np.maximum(moq, np.nan_to_num(q_tier, nan=0.0))
    it.q_ship = ship.copy()
    sm = _median_rival(sh)
    res = np.flatnonzero((own < 1) | np.isin(np.arange(n), fallback))
    if len(res) and sm is not None:
        base = np.flatnonzero((own == sm) & (np.nan_to_num(ship) > 0))
        qb = ship[base]
        for j in res:
            idx = np.r_[base, j]
            qj = q30[j] if np.isfinite(q30[j]) and q30[j] > 0 else max(1.0, moq[j])
            q = np.r_[qb, qj]
            cc = np.r_[c0[base], m[j] / (1 + du[j])]
            for _ in range(60):
                pu, al = logistics.reference_landed_cost(kg[idx], cbm[idx], q, cc, du[idx], [hts[i] for i in idx],
                                                         rates)
                new = float(logistics.invert_c0(m[j], al[-1], du[j]))
                if abs(new - cc[-1]) < 1e-12:
                    cc[-1] = new
                    break
                cc[-1] = new
            c0[j] = cc[-1]
    it.c0[:] = c0
    bad = ~np.isfinite(c0) | (c0 <= 0)
    riv_fail = np.flatnonzero(bad & (own >= 1)).tolist()
    it.offered[:] = (own == -1) & ~bad
    n_not = int(np.sum(bad & (own == -1)))
    # CD2 check: the shipment base reproduces each rival's annual revenue (365 x sum of in-window units x regular total)
    if state is not None:
        P = _preg(cw, state)
        rr = {}
        for s in _rival_shops_static(cw):
            js = np.flatnonzero((own == s) & np.isfinite(ship))
            tgt = float(sh.Rev_target[s])
            if len(js) and np.isfinite(tgt) and tgt > 0:
                rr[int(s)] = float(365.0 / 30.0 * np.sum(ship[js] * P[js]) / tgt)
        cw.diag.setdefault('calib', {})['ship_rev_ratio'] = rr
    return riv_fail, n_not


def _shop_rate_per_cbm(cw, s, c0=None, market=None):
    """$ of freight + per-shipment fees per CBM of rival s's monthly consolidated shipment (s9.1 / s11.1 step 5, day-0
    rates and scored-track tariffs) of its calibration-state sales (CD2: in-window items at 30 x units_ref, others 0;
    _ship_units on `market`); c0 <= 0 / nan items enter at m / (1 + duty)."""
    it = cw.items
    js = np.flatnonzero(np.asarray(it.owner) == s)
    q = np.nan_to_num(_ship_units(cw, market)[js])
    if not (q > 0).any():
        # a shop without a calibration-state shipment (the dormant entrant, D22): its items are costed alone on the
        # median rival's shipment (solve_c0 fallback), so the swap candidates are screened at that shipment's rate
        sm = _median_rival(cw.shops)
        if sm is not None and int(sm) != int(s):
            return _shop_rate_per_cbm(cw, sm, c0=c0, market=market)
    else:
        js, q = js[q > 0], q[q > 0]
    kg = np.asarray(it.weight_lb, float)[js] * logistics.LB_KG
    cbm = np.asarray(it.vol_in3, float)[js] * logistics.IN3_CBM
    du = np.asarray(it.duty0, float)[js]
    cc = np.asarray(it.c0 if c0 is None else c0, float)[js]
    cc = np.where(np.isfinite(cc) & (cc > 0), cc, np.asarray(it.m, float)[js] / (1 + du))
    r = logistics.reference_landed_cost(kg, cbm, q, cc, du, [str(it.hts[j]) for j in js], _c0_rates(), full=True)
    return float(r['fees']) / max(float(r['cbm']), 1e-12)


_C0_RATES = {}


def _c0_rates(paths=None):
    if paths is not None:
        at0 = paths.at(0)
        _C0_RATES['r'] = dict(fax=at0['fax'], lcl=at0['lcl'], fbx=at0['fbx'])
    return _C0_RATES['r']


def _reset_market_row(cw, market, j):
    """D114: dynamic row j of a MarketState after a template swap (reference prices, costs; the steady state of the next
    loop round rewrites units, reviews and stars)."""
    if market is None:
        return
    it, dy = cw.items, market.items
    dy.p[j], dy.shipfee[j], dy.P[j] = it.p_ref[j], it.ship_ref[j], it.P_ref[j]
    dy.regular_P[j] = dy.pref[j] = dy.anchor0[j] = it.P_ref[j]
    dy.cost_last[j] = dy.cost0[j] = it.m[j]
    dy.promo_until[j] = -1
    if market.rival_cost is not None:
        market.rival_cost[j] = it.m[j]
    priv = market.extra.get(_PRIV, {}) if market.extra else {}
    if priv.get('ss_expected') is not None:
        _reset_market_row(cw, priv['ss_expected'], j)


def swap_c0_failures(world, c, state, paths, fail, attempt=0):
    """D114 (s11.1 step 5): every rival item with c0 <= 0 takes another template of its subcategory
    (catalogue.swap_template; candidate drawn among the reserve templates whose predicted c0 at the host's shipment
    rate is >= catalogue.SWAP_MARGIN x m).  Returns the list of (row, shop, old tid, new tid, rate) and the rows that
    found no candidate (kept; the world is then discarded with cause 'c0_rival' as before)."""
    from . import catalogue
    cw = world.cats[c]
    it = cw.items
    _c0_rates(paths)
    tried = {str(d['old']) for d in world.diag.get('swaps', []) if d['c'] == c}
    done, stuck = [], []
    for j in sorted(int(v) for v in fail):
        s = int(it.owner[j])
        rate = _shop_rate_per_cbm(cw, s, market=state)
        tried.add(str(it.tid[j]))
        cand, c0p = catalogue.swap_candidates(cw, j, rate, tried)
        if not len(cand):
            stuck.append(j)
            continue
        rng = C.gen(world.seed, 'swap', cw.ci, j, attempt)
        r = int(cand[int(rng.integers(len(cand)))])
        ratio_s = _alpha_ratio(cw, state, s)
        ratio_c = _alpha_ratio(cw, state, None)
        old, new = catalogue.swap_template(world, c, j, r)
        fr = cw.diag.get('calib', {}).get('E_resid')
        if fr is not None and len(fr) == it.n:
            fr[j] = fr[r] = 1.0                                  # D133: the exchanged rows start without a residual
        # W1 (2026-11-25): the exchanged alpha is the other row's (reserve templates keep their start value until the
        # post-convergence solve) -- at strong nesting a swapped-in template with the start alpha took over its shop
        # (world 1 accessories round 2: conv 0.048 -> 0.137, the host's revenue x 17); both rows start from
        # E x (units-weighted alpha / E of the host's in-window items, category-wide for the reserve row), the D113 /
        # block-B solves take it from there
        it.alpha[j] = float(it.E[j]) * ratio_s
        it.alpha[r] = float(it.E[r]) * ratio_c
        _reset_market_row(cw, state, j)
        _reset_market_row(cw, state, r)
        done.append((j, s, old, new, rate))
    _set_delta(cw)
    return done, stuck


def _alpha_ratio(cw, market, s=None):
    """units-weighted alpha / E of the in-window rival items of shop s (all rivals for s None) in `market`."""
    it = cw.items
    win = _in_window(cw, market)
    u = np.asarray(market.items.units_ring.mean(0), float)
    al, E = np.asarray(it.alpha, float), np.asarray(it.E, float)
    base = win & np.isfinite(al) & np.isfinite(E) & (E > 0) & (u > 0)
    m = base & (np.asarray(it.owner) == s) if s is not None else base & (np.asarray(it.owner) >= 1)
    if not m.any():
        m = base & (np.asarray(it.owner) >= 1)
    if not m.any():
        return float(1 - cw.params.sigma)
    return float(np.sum(u[m] * al[m]) / np.sum(u[m] * E[m]))


def _twin_one(world, c, paths, cost_paths_c, market, days):
    cw = world.cats[c]
    mk = _clone(market)
    rm = rivals.RivalMarket(world, cw, paths, cost_paths=cost_paths_c)
    for t in range(0, days):
        rm.step_day(mk, t, arrivals='expected', run_seed=C.WORLD_SCOPE)
    return np.asarray(mk.items.regular_P, float).copy()


def _twin_job(args):
    """category process (D121): one category's one-year rival-only twin (categories do not interact in the twin)."""
    world, c, paths, cp, mk, days = args
    return c, _twin_one(world, c, paths, cp, mk, days)


def _passthrough_twin(world, paths, cost_paths, markets, days=None, pool=None):
    """regular totals of every category's items on the last day of a one-year rival-only twin (expected arrivals).
    pool (D121): a process pool -- the three categories run in parallel (identical results)."""
    days = int(days or _mi('passthrough_days'))
    out = {}
    if pool is not None:
        for c, rp in pool.imap(_twin_job, [(world, c, paths, cost_paths[c], markets[c], days) for c in CATS]):
            out[c] = rp
        return out
    for c in CATS:
        out[c] = _twin_one(world, c, paths, cost_paths[c], markets[c], days)
    return out


def solve_passthrough(world, paths, markets=None, procs=1):
    """closed-form rho_cp, rho_a per rival item, then one world-level multiplier on both by SECANT (critique 27): <= 4
    evaluations of the one-year +20-point tariff rival-only twin, the no-shock twin computed once; target mean
    pass-through / constant-margin benchmark = drawn target (rel < 2 %).  Records the evaluations in diag.

    Optional (WP5): markets {c: warm-end MarketState} (default world.warm)."""
    markets = markets or world.warm
    pt = float(world.targets['passthrough'])
    add = float(_mi('passthrough_shock')['add'])
    lag = float(_mi('passthrough_cost_lag'))
    base_rho = {}
    bench, wts, riv = {}, {}, {}
    for c in CATS:
        cw = world.cats[c]
        it, sh, par = cw.items, cw.shops, cw.params
        own = np.asarray(it.owner, int)
        mk = markets[c]
        r = _rival_items(cw, mk)
        dc = add * np.asarray(it.c0, float)
        xr = dc / np.asarray(it.m, float)
        b = par.den * dc / (par.keep * np.asarray(it.P_ref, float))
        tg = pt * b
        h = np.asarray(sh.hazard, float)[np.maximum(own, 0)]
        p_rep = 1 - (1 - np.nan_to_num(h)) ** max(365 - lag, 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ra = np.where(xr > 0, np.log1p(tg) / np.log1p(xr), 0.0)
            rc = np.where((xr > 0) & (p_rep > 0), np.log1p(np.minimum(tg / p_rep, 10.0)) / np.log1p(xr), 0.0)
        w = np.nan_to_num(np.asarray(it.units_ref, float) * np.asarray(it.P_ref, float)) * r
        rho_cp, rho_a = np.zeros(sh.S), np.zeros(sh.S)
        for s in range(1, sh.S):
            msk = (own == s)
            ws = w[msk]
            if ws.sum() > 0:
                rho_cp[s] = float(np.sum(ws * np.nan_to_num(rc[msk])) / ws.sum())
                rho_a[s] = float(np.sum(ws * np.nan_to_num(ra[msk])) / ws.sum())
            elif msk.any():
                rho_cp[s] = float(np.nanmean(rc[msk]))
                rho_a[s] = float(np.nanmean(ra[msk]))
        base_rho[c] = (rho_cp, rho_a)
        bench[c], wts[c], riv[c] = b, w, r
    for c in CATS:                                        # the single no-shock twin runs at the closed forms (mult 1)
        sh = world.cats[c].shops
        sh.rho_cp[:] = base_rho[c][0]
        sh.rho_a[:] = base_rho[c][1]
    shock_paths = paths_mod.build_paths(world, int(paths.d0), int(paths.d1), shocks=[dict(_mi('passthrough_shock'))])
    cp_base = logistics.cost_paths(world, paths, 0, 366)
    cp_shock = logistics.cost_paths(world, shock_paths, 0, 366)
    pool = _pool(min(int(procs), len(CATS))) if procs and int(procs) > 1 else None
    try:
        return _solve_passthrough_rest(world, paths, markets, pt, base_rho, bench, wts, riv, shock_paths, cp_base,
                                       cp_shock, pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def _solve_passthrough_rest(world, paths, markets, pt, base_rho, bench, wts, riv, shock_paths, cp_base, cp_shock,
                            pool):
    p_base = _passthrough_twin(world, paths, cp_base, markets, pool=pool)
    evals = []

    def achieved(mult):
        for c in CATS:
            sh = world.cats[c].shops
            sh.rho_cp[:] = mult * base_rho[c][0]
            sh.rho_a[:] = mult * base_rho[c][1]
        p_sh = _passthrough_twin(world, shock_paths, cp_shock, markets, pool=pool)
        num = den = 0.0
        for c in CATS:
            chg = p_sh[c] / p_base[c] - 1
            sel = riv[c] & np.isfinite(chg) & np.isfinite(bench[c]) & (bench[c] > 0)
            num += float(np.sum(wts[c][sel] * chg[sel]))
            den += float(np.sum(wts[c][sel] * bench[c][sel]))
        a = num / den if den > 0 else float('nan')
        evals.append((mult, a))
        return a

    def f(mult):
        return achieved(mult) / pt - 1
    m0 = 1.0
    f0 = f(m0)
    a0 = (f0 + 1) * pt
    m1 = m0 * pt / a0 if a0 > 0 else 2.0
    mult, fm, ev, ok = _secant(f, m0, m1, 0.0, 50.0, tol=_mi('passthrough_rel_tol'), max_evals=4, f0=f0)
    if evals[-1][0] != mult:
        for c in CATS:
            sh = world.cats[c].shops
            sh.rho_cp[:] = mult * base_rho[c][0]
            sh.rho_a[:] = mult * base_rho[c][1]
    ach = (fm + 1) * pt
    d = dict(multiplier=mult, achieved=ach, target=pt, evals=[list(e) for e in evals], converged=bool(ok))
    world.diag['passthrough'] = d
    for c in CATS:
        cd = world.cats[c].diag.setdefault('calib', {})
        cd['passthrough_achieved'] = ach
        cd['passthrough_evals'] = len(evals)
    return d


def backcast_params(world, c, state, paths=None):
    """s11.5 item 9: h[c,k] = warm-end expected head-term searches / (mean_N w_dem); rival brand-term factors.

    Optional (WP5): paths for mean_N of day -1 (demand.mean_arrivals); default M (season and multipliers 1)."""
    cw = world.cats[c]
    par = cw.params
    t = int(state.day)
    sx = np.asarray(state.ads.searches_exp, float)
    mN = float(demand.mean_arrivals(cw, paths, t)) if paths is not None else float(par.M)
    w = np.asarray(par.w_dem, float)
    h = sx[:HEAD] / np.maximum(mN * w, 1e-300)
    brand = {}
    for i, term in enumerate(state.ads.terms[HEAD:]):
        if term[1] != 'us':
            brand[str(term[1])] = float(sx[HEAD + i])
    par.h_backcast = h
    world.backcast[c] = dict(h=h, brand_end=brand, mean_N_end=mN, day=t)
    return world.backcast[c]


def _cost_base(world, paths):
    d0, d1 = -92, 1460
    cp = logistics.cost_paths(world, paths, d0, d1)
    out = {}
    for c in CATS:
        ms = np.asarray(cp[c]['month_start'], int)
        W = np.asarray(wholesale.wholesale_price_path(world, c, cp[c], d0, d1), float)
        out[c] = dict(month_start=ms, cD=np.asarray(cp[c]['cD'], float), W=W[ms - d0])
    return out


# =====================================================================================================================
# 12. the whole procedure
# =====================================================================================================================
def _log(log, msg):
    if log is None:
        return
    if callable(log):
        log(msg)
    else:
        log.write(msg + '\n')
        log.flush()


def _zd_ratio(cw, ss, wm):
    """ratio of the warm-end median Zd to the expected steady state's (the steady state tracks Zd_med with it)."""
    base = ss.extra.get(_PRIV, {}).get('ss_expected', ss)
    rs = _rival_shops(cw, wm)
    a, b = float(np.median(wm.shops.Zd[rs])), float(np.median(base.shops.Zd[rs]))
    if a > 0 and b > 0:
        cw.diag.setdefault('calib', {})['zd_ratio'] = a / b


def _provisional_c0(world, c, wm, paths):
    """D114: rival rows whose c0 would be <= 0 at the warm-end units of this round (no item field is written except
    units_ref of the rival rows, which solve_templates overwrites after convergence)."""
    cw = world.cats[c]
    it = cw.items
    x, r0 = _base(world, c, wm, paths)
    u0 = np.asarray(r0['units'], float).reshape(-1)
    win = x['win']
    it.units_ref[win] = u0[win]
    out = x['riv'] & ~win
    if out.any():
        _template_alpha(world, c, wm, paths, np.flatnonzero(out), x=x, r0=r0, units_ref=True)
    fail, _ = solve_c0(world, c, wm, paths, rivals_only=True)
    return fail


def _calibrate_category(world, c, paths, max_rounds, log, init=None):
    cw = world.cats[c]
    D = cw.diag.setdefault('calib', {})
    D.setdefault('rounds', [])
    if init is None:
        D['rounds'] = []
    prev = init
    infeasible = 0
    meas, wm, wh = {}, None, None
    best = None
    for r in range(max_rounds):
        tr = {}
        t0 = time.time()
        D['track'] = (r == 0 and init is None)                  # round-1 tracking only on a cold start (D114 re-entry)
        ss = steady_state(world, c, paths, init=prev)
        tr['steady_state'] = time.time() - t0
        t0 = time.time()
        wm, wh = warm_up(world, c, ss, paths)
        tr['warm_up'] = time.time() - t0
        _zd_ratio(cw, ss, wm)
        t0 = time.time()
        meas = measure(world, c, wm, paths)
        tr['measure'] = time.time() - t0
        D['last_meas'] = {k: meas[k][1] for k in ('cpc', 's_aw', 'share_org') if k in meas}
        D['last_E_err'] = float(meas['E'][2]) if 'E' in meas and np.isfinite(meas['E'][2]) else None   # D130
        if _mi('E_residual') and 'E' in meas and not meas['E'][3]:
            # D133: frozen-state E_j targets in residual form (only near the fixed point, E error < E_resid_gate)
            D['E_resid_max'] = _update_E_resid(cw, wm, (wm.extra.get(_PRIV) or {}).get('E_warm'),
                                               float(meas['E'][2]))
        _x, _r0 = _base(world, c, wm, paths)
        _defects(cw, ss.extra[_PRIV]['ss_res'], ss.extra[_PRIV]['ss_expected'], _r0, wm,
                 ss_converged=bool(ss.extra[_PRIV]['ss_info'].get('converged', True)))
        if _mi('b_offset') and r >= 1 and all(meas[k][3] for k in ('E', 'conv', 'Rev')):
            # only near the fixed point (E, conv, Rev met): the residual is then the systematic frozen / warm-end bias
            # D111: the frozen single-item-week solves aim at target + offset, offset += warm-end residual (abs for the
            # dummy, log for the dip ratio), bounded; the frozen state of block B differs systematically from the next
            # warm end (theta_ref_shop of the post-B frozen state, level re-solved by the steady state)
            bo = D.setdefault('b_offset', {})
            if np.isfinite(meas['deal'][1]):
                bo['deal'] = float(np.clip(bo.get('deal', 0.0) + meas['deal'][0] - meas['deal'][1], -0.02, 0.02))
            if np.isfinite(meas['dip'][1]) and meas['dip'][1] > 0 and meas['dip'][0] > 0:
                bo['dip'] = float(np.clip(bo.get('dip', 0.0) + math.log(meas['dip'][0] / meas['dip'][1]), -0.1, 0.1))
        ok = all(v[3] for v in meas.values())
        score = _round_score(meas)
        if best is None or score < best[0]:
            best = (score, r + 1, _round_snapshot(cw), meas, wm, wh)
        rec = dict(round=r + 1, ok=ok, targets={k: v[0] for k, v in meas.items()},
                   achieved={k: v[1] for k, v in meas.items()}, rel_err={k: v[2] for k, v in meas.items()},
                   met={k: v[3] for k, v in meas.items()}, timing=tr, M=cw.params.M, d_level=cw.params.d_level,
                   ss=ss.extra[_PRIV]['ss_info'],
                   gruen=dict(fb=D.get('gruen_fallback'), d128_check=D.get('gruen_d128_check'),
                              sigma=cw.params.sigma, sigma_b=cw.params.sigma_b))
        D['rounds'].append(rec)
        bad = sorted(k for k, v in meas.items() if not v[3])
        _log(log, '%s round %d: %s (%.1f s)' % (c, r + 1, 'converged' if ok else 'not met: ' + ', '.join(
            '%s %.3g' % (k, meas[k][2]) for k in bad), sum(tr.values())))
        if ok:
            break
        if r + 1 >= int(_mi('c0_check_from_round')):
            # D114: provisional s11.1 step 5 check of the rival items at this round's warm-end units (in-window: the
            # expected units; outside the window: template-state units_ref of D113), swap now so that the remaining
            # rounds converge with the final assortment; the exact check after convergence stays
            pf = _provisional_c0(world, c, wm, paths)
            if pf:
                done, stuck = swap_c0_failures(world, c, wm, paths, pf, attempt=r)
                rec['swaps'] = [(int(a), int(b), o, n_) for (a, b, o, n_, _) in done]
                D.setdefault('swaps', []).extend(rec['swaps'])
        for name, fn in (('B', block_B), ('C', block_C), ('D', block_D)):
            t0 = time.time()
            snap = _param_snapshot(cw)
            snap_r = _round_snapshot(cw)
            try:
                rec[name] = _jsonable(fn(world, c, wm, paths))
            except (ValueError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
                # a numerical failure inside a block (e.g. a math domain error at extreme trial parameters) is treated
                # like non-finite parameters: the block's updates of this round are discarded and recorded
                _round_restore(cw, snap_r)
                rec[name] = dict(restored='exception: %r' % (e,))
                D.setdefault('failures', []).append(name + '_exc')
                _log(log, '%s round %d block %s failed: %r (round-start values restored)' % (c, r + 1, name, e))
            if not _params_finite(cw):
                _param_restore(cw, snap)
                rec[name]['restored'] = 'non-finite parameters: restored'
                D.setdefault('failures', []).append(name)
            tr[name] = time.time() - t0
        _log(log, '%s round %d blocks: B %.1f s, C %.1f s, D %.1f s (ss %.1f, warm %.1f, measure %.1f)' % (
            c, r + 1, tr.get('B', 0), tr.get('C', 0), tr.get('D', 0), tr['steady_state'], tr['warm_up'],
            tr['measure']))
        prev = wm.extra[_PRIV].get('ss_expected')
        infeasible = infeasible + 1 if not D.get('a_max_feasible', True) else 0
        # D106: an infeasible awareness block keeps its fallback a_max and e_LR counts as met, so the
        # rev-2 early stop after infeasible_rounds_stop rounds is gone (it ended every category at round 3)
        D['a_max_infeasible_rounds'] = infeasible
    conv = bool(meas) and all(v[3] for v in meas.values())
    if not conv and best is not None and best[1] != len(D['rounds']):
        # not converged: keep the round with the fewest missed targets (then the smallest log errors) -- its parameters
        # and its warm-end state belong together (integration: the last round's parameters had been moved by B-D after
        # its warm-up, so a non-converged world was inconsistent)
        _round_restore(cw, best[2])
        meas, wm, wh = best[3], best[4], best[5]
        D['best_round'] = best[1]
    elif not conv and best is not None:
        _round_restore(cw, best[2])                             # last round measured, then B-D moved the parameters
        D['best_round'] = best[1]
    conv = bool(meas) and all(v[3] for v in meas.values())
    D['converged'] = conv
    D['targets'] = {k: v[0] for k, v in meas.items()}
    D['achieved'] = {k: v[1] for k, v in meas.items()}
    D['rel_err'] = {k: v[2] for k, v in meas.items()}
    D['e_LR_own'] = None if cw.params.e_LR_own is None else np.asarray(cw.params.e_LR_own).tolist()
    D['rep_shop'] = None if cw.params.rep_shop is None else np.asarray(cw.params.rep_shop).tolist()
    D.setdefault('gruen_fallback_gap', 0.0)
    D.setdefault('gruen_fallback', False)                       # state.DIAG_KEYS cat_calib (round-5 review)
    D.setdefault('gruen_own_gap', float('nan'))
    D.setdefault('a_max_feasible', True)
    return conv, meas, wm, wh


def _round_score(meas):
    """(number of missed targets, sum of log1p relative errors of the missed ones) -- smaller is better."""
    miss = [k for k, v in meas.items() if not v[3]]
    err = 0.0
    for k in miss:
        e = meas[k][2]
        try:
            e = float(np.max(np.abs(np.asarray(e, float))))
        except (TypeError, ValueError):
            e = 1e3
        err += math.log1p(e) if np.isfinite(e) else 1e3
    return (len(miss), err)


def _round_snapshot(cw):
    return dict(params=copy.deepcopy(cw.params), alpha=cw.items.alpha.copy(), delta=cw.items.delta.copy(),
                u=cw.shops.u_s.copy(), rho_cp=cw.shops.rho_cp.copy(), rho_a=cw.shops.rho_a.copy(),
                gd=_gruen_diag_snapshot(cw))


def _round_restore(cw, snap):
    cw.params = copy.deepcopy(snap['params'])
    cw.items.alpha[:] = snap['alpha']
    cw.items.delta[:] = snap['delta']
    cw.shops.u_s[:] = snap['u']
    cw.shops.rho_cp[:] = snap['rho_cp']
    cw.shops.rho_a[:] = snap['rho_a']
    _gruen_diag_restore(cw, snap.get('gd'))                 # D128 rev 1


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size < 64 else dict(shape=list(o.shape), mean=float(np.nanmean(o)))
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def _build_procs(procs):
    """D121: number of category processes of one build (env SIM05_CAT_PROCS, default 1).  A daemonic
    process (a multiprocessing.Pool worker, e.g. the bank builder) cannot have children: always 1 there."""
    import multiprocessing as mp
    if procs is None:
        procs = int(os.environ.get('SIM05_CAT_PROCS', '1') or 1)
    if mp.current_process().daemon:
        return 1
    return max(1, min(int(procs), len(CATS)))


def _post_category(world, c, wm, wh, paths, max_rounds, log):
    """post-convergence steps of one category (serial or in a category process): solve_templates (s11.1 step 8) and
    solve_c0 (step 5); D114: rival c0 <= 0 -> template swap and loop re-entry (warm start from the converged expected
    state), at most c0_reentries times.  Reads / writes world.cats[c] and world.diag['swaps'] only.  Returns dict(tres,
    fail, n_not, reentry, warm, hist, causes)."""
    cw = world.cats[c]
    tres = solve_templates(world, c, wm, paths)
    fail, n_not = solve_c0(world, c, wm, paths)
    reentry, causes = 0, []
    while fail and reentry < int(_mi('c0_reentries')):
        # D114 / s11.1 step 5: swap and back to the loop (warm start from the converged expected state)
        reentry += 1
        done, stuck = swap_c0_failures(world, c, wm, paths, fail, attempt=100 + reentry)
        cw.diag['calib'].setdefault('swaps_post', []).extend([(int(a), int(b), o, n_) for (a, b, o, n_, _) in done])
        if stuck:
            break
        prev_ss = wm.extra.get(_PRIV, {}).get('ss_expected') if wm.extra else None
        conv_c, meas_c, wm, wh = _calibrate_category(world, c, paths, max_rounds, log, init=prev_ss)
        if not conv_c:
            causes.extend((c, k, float(v[2])) for k, v in sorted(meas_c.items()) if not v[3])
            break
        tres = solve_templates(world, c, wm, paths)
        fail, n_not = solve_c0(world, c, wm, paths)
    return dict(tres=tres, fail=fail, n_not=n_not, reentry=reentry, warm=wm, hist=wh, causes=causes)


def _cat_job(args):
    """category process (D121): the s11.3 loop of one category on its own copy of the block-A world, then its
    post-convergence steps (_post_category) on a copy, so that the main process can keep the loop-end category when
    the world is discarded.  The loop and the post steps read world.targets / world.seed / world.params and write
    world.cats[c] and world.diag['swaps'] (entries of c) only, so the merged result equals the serial build."""
    world, c, max_rounds, progress = args
    import time as _t
    t0, c0 = _t.time(), _t.process_time()
    paths = paths_mod.build_paths(world, -92, 1460)
    msgs = []
    if progress:
        # optional progress file per category (diagnostics of long builds; the messages are also returned)
        def _msg(m, _f=os.path.join(progress, 'progress_%03d_%s.txt' % (int(world.seed), c))):
            msgs.append(m)
            with open(_f, 'a') as fh:
                fh.write('%8.1f %s\n' % (_t.time() - t0, m))
    else:
        _msg = msgs.append
    nsw = len(world.diag.get('swaps', []))
    init_params(world, c)
    conv, meas, wm, wh = _calibrate_category(world, c, paths, max_rounds, _msg)
    dt_loop = _t.time() - t0
    world.cats[c].diag.setdefault('calib', {})['proc_cpu'] = _t.process_time() - c0
    loop = (copy.deepcopy(world.cats[c]), conv, meas, wm, wh, list(world.diag.get('swaps', [])[nsw:]), dt_loop)
    t1 = _t.time()
    nsw2 = len(world.diag.get('swaps', []))
    try:
        post = _post_category(world, c, wm, wh, paths, max_rounds, _msg)
        post_ = (world.cats[c], post, list(world.diag.get('swaps', [])[nsw2:]), _t.time() - t1)
    except Exception as e:                                       # noqa: BLE001 -- reported, the serial path would raise
        post_ = (None, repr(e), [], _t.time() - t1)
    return c, loop, post_, msgs


def _pool(n):
    import multiprocessing as mp
    return mp.get_context('spawn').Pool(processes=n, maxtasksperchild=1)


def calibrate_world(world, log=None, max_rounds=None, force_post=False, procs=None, progress=None):
    """the whole s11.3 procedure for a block-A world (catalogue.generate_block_A); fills params, items (alpha, delta,
    units_ref, theta_ref, c0, q_r, offered), suppliers, warm, warm_history, cost_base (logistics.cost_paths and
    wholesale.wholesale_price_path on the base paths), backcast, diag (DIAG_KEYS of state.py).  Returns world.
    procs (D121): category processes for the loop and the per-category post steps (default env SIM05_CAT_PROCS or 1;
    always 1 inside a daemonic process); the results are identical to the serial build (world_hash).  progress
    (optional): a folder for per-category progress files of the category processes."""
    T0 = time.time()
    max_rounds = int(max_rounds or SPEC['max_rounds'])
    np_ = _build_procs(procs)
    D = world.diag
    D.setdefault('timing', {})
    D['discard_causes'] = []
    D['discarded'] = False
    D['cat_procs'] = np_
    paths = paths_mod.build_paths(world, -92, 1460)
    warm, hist = {}, {}
    rounds = {}
    par_res = {}
    if np_ > 1:
        with _pool(np_) as pool:
            for c, loop, post_, msgs in pool.imap(_cat_job, [(world, c, max_rounds, progress) for c in CATS]):
                par_res[c] = (loop, post_, msgs)
    for c in CATS:
        t0 = time.time()
        if np_ > 1:
            (cw, conv, meas, wm, wh, sw, dt), _, msgs = par_res[c]
            world.cats[c] = cw
            D.setdefault('swaps', []).extend(sw)
            for m in msgs:
                _log(log, m)
        else:
            init_params(world, c)
            conv, meas, wm, wh = _calibrate_category(world, c, paths, max_rounds, log)
        warm[c], hist[c] = wm, wh
        rounds[c] = len(world.cats[c].diag['calib']['rounds'])
        D['timing']['loop_' + c] = time.time() - t0 if np_ == 1 else dt
        if not conv:
            for k, v in sorted(meas.items()):
                if not v[3]:
                    D['discard_causes'].append((c, k, float(v[2])))
    D['rounds'] = rounds
    D['converged'] = not D['discard_causes']
    world.warm = warm
    world.warm_history = hist
    if D['discard_causes']:
        D['discarded'] = True
        if not force_post:
            _finish(world, warm)
            D['timing']['calibrate'] = time.time() - T0
            return world
        # force_post (integration diagnostics): run the post-convergence steps on the non-converged state so that the
        # world can be simulated; diag['discarded'] stays True and the bank never accepts it
        D['forced_post'] = True
    # post-convergence steps (templates, c0, D114 swaps and re-entries)
    for c in CATS:
        t0 = time.time()
        if np_ > 1:
            cwp, post, sw, dt = par_res[c][1]
            if cwp is None:
                raise RuntimeError('post-convergence steps of %s failed in the category process: %s' % (c, post))
            world.cats[c] = cwp
            D.setdefault('swaps', []).extend(sw)
        else:
            post = _post_category(world, c, warm[c], hist[c], paths, max_rounds, log)
            dt = time.time() - t0
        cw = world.cats[c]
        warm[c], hist[c] = post['warm'], post['hist']
        tres, fail, n_not = post['tres'], post['fail'], post['n_not']
        D['discard_causes'].extend(post['causes'])
        rounds[c] = len(cw.diag['calib']['rounds'])
        cw.diag['calib']['template_failures'] = tres['failures']
        cw.diag['calib']['templates'] = _jsonable({k: v for k, v in tres.items() if k != 'failures'})
        cw.diag['calib']['c0_reentries'] = post['reentry']
        cw.diag['calib']['c0_failures'] = fail
        cw.diag['calib']['reserve_not_offered'] = n_not
        if fail:
            D['discard_causes'].append((c, 'c0_rival', float(len(fail))))
        D['timing']['templates_c0_' + c] = dt
    world.warm = warm
    world.warm_history = hist
    D['rounds'] = rounds
    if D['discard_causes'] and not force_post:
        D['discarded'] = True
        D['converged'] = False
        _finish(world, warm)
        D['timing']['calibrate'] = time.time() - T0
        return world
    if D['discard_causes']:
        D['discarded'] = True
        D['converged'] = False
    t0 = time.time()
    off = _offline()
    for c in CATS:
        cw = world.cats[c]
        cw.suppliers = suppliers.generate_pools(world.seed, c, cw.items, off)
    D['timing']['pools'] = time.time() - t0
    t0 = time.time()
    solve_passthrough(world, paths, warm, procs=np_)
    D['timing']['passthrough'] = time.time() - t0
    for c in CATS:
        backcast_params(world, c, warm[c], paths)
    t0 = time.time()
    world.cost_base = _cost_base(world, paths)
    D['timing']['cost_base'] = time.time() - t0
    _finish(world, warm)
    D['timing']['calibrate'] = time.time() - T0
    return world


def _finish(world, warm):
    for c, mk in warm.items():
        if mk is not None:
            mk.extra.pop(_PRIV, None)
        cd = world.cats[c].diag.setdefault('calib', {})
        cd.pop('track', None)
        for k in S.DIAG_KEYS['cat_calib']:
            cd.setdefault(k, None)
        cd['timing'] = {k: v for r in cd.get('rounds', []) for k, v in r.get('timing', {}).items()}
    world.diag.setdefault('pi_cb_refuse', world.params.get('pi_cb_refuse'))


# =====================================================================================================================
# 13. noise-free acceptance quantities
# =====================================================================================================================
def nf_checks(world):
    """noise-free acceptance quantities on the calibrated world (rows R03, R05, R09, R10 (NF part), R13, R14, R16 / R67
    (steady state, D69), R22 (rivals), R58 (templates), R60, R61, R62, R72, and E_own per item for R11).
    Returns a JSON-able dict keyed by row id."""
    paths = paths_mod.build_paths(world, -92, 1460)
    out = {r: {} for r in ('R03', 'R05', 'R09', 'R10', 'R11', 'R13', 'R14', 'R16', 'R22', 'R58', 'R60', 'R61', 'R62',
                           'R67', 'R72')}
    for c in CATS:
        cw = world.cats[c]
        it, sh, par, T = cw.items, cw.shops, cw.params, world.targets
        mk = world.warm[c]
        x, r0 = _base(world, c, mk, paths)
        u0 = np.asarray(r0['units'], float).reshape(-1)
        win = x['win']
        # R03 shop-wide elasticity (+-1 %), R05 up/down (+-5 %)
        E = shop_elasticities(world, c, mk, paths)
        m = win & np.isfinite(E)
        out['R03'][c] = dict(ratio_sales_weighted=_wmean(E[m] / it.E[m], u0[m]),
                             per_shop={int(s): _wmean(E[m & (x['owner'] == s)] / it.E[m & (x['owner'] == s)],
                                                      u0[m & (x['owner'] == s)]) for s in x['rs']})
        h5 = 0.05
        P = _shop_fd_rows(x, h5)
        rr = _eng_rows(world, cw, mk, paths, x['t'], len(P), row_kw=dict(P=P), units_only=True)
        u5 = np.asarray(rr['units'], float)
        up_, dn_ = [], []
        for i, s in enumerate(x['rs']):
            ms = win & (x['owner'] == s)
            up_.append(-math.log(u5[2 * i, ms].sum() / u0[ms].sum()) / math.log(1 + h5))
            dn_.append(-math.log(u5[2 * i + 1, ms].sum() / u0[ms].sum()) / math.log(1 - h5))
        w_s = np.array([u0[win & (x['owner'] == s)].sum() for s in x['rs']])
        out['R05'][c] = dict(up_over_down=_wmean(np.array(up_) / np.array(dn_), w_s))
        # R09 stockout destinations
        g = _gruen_parts(world, c, mk, paths, population=_mi('gruen_population'))     # = _gruen + the D112 bound
        cd_ = cw.diag.get('calib', {})
        out['R09'][c] = dict(own=g['own'], rival=g['rival'], none=g['none'], rival_bound=g['rival_bound'],
                             own_unreachable=cd_.get('gruen_fallback') == 'own_unreachable',
                             own_unreachable_met=bool(_d128_check(cw, float(g['own']))[1]),
                             review_gain=float(par.beta_n / (1 - par.sigma_b)),           # D128
                             edge=(cd_.get('gruen_edge') or {}).get('by'))                 # D128 rev 1
        # R10 / R11 single-item weeks (NF part), E_own per item
        pr = _Promo(world, c, mk, paths)
        E_own = _own_el(world, cw, mk, paths, x['t'], pr.js)
        dm, d_items = pr.dummy(par.beta_deal, E_own)
        out['R10'][c] = dict(dip_over_gain=pr.dip(par.beta_deal, par.lambda_loss), target=float(cw.targets['dip']))
        out['R11'][c] = dict(items=pr.js.tolist(), E_own=E_own.tolist(), dummy_nf=dm)
        # R13 rating / review-count elasticities
        er, en, _ = _beta_responses(world, c, mk, paths)
        out['R13'][c] = dict(e_rating=er / float(T['e_rating']), e_nrev=en / float(T['e_nrev']))
        # R14 5-vs-0 reviews ratio
        b0, _ = _beta0_ratio(world, c, mk, paths)
        out['R14'][c] = dict(median_ratio=b0)
        # R16 / R67 own long-run ad elasticity and marginal ad return (steady state, D69)
        ss = steady_state(world, c, paths, init=mk, track=(), materialise=False)
        base = ss.extra[_PRIV]['ss_expected']
        base.extra[_PRIV] = dict(budgets=ss.extra[_PRIV]['budgets'])
        el = own_e_LR(world, c, base, paths)
        out['R16'][c] = dict(e_LR_own={int(s): float(el['e'][s]) for s in x['rs']}, mean=el['mean'],
                             target=float(T['e_LR']),
                             a_max_feasible=(None if ((cw.diag or {}).get('calib') or {}).get('a_max_feasible') is None
                                             else bool(cw.diag['calib']['a_max_feasible'])))   # D106
        out['R67'][c] = dict(marginal_return={int(s): float(el['marginal_return'][s]) for s in x['rs']},
                             median=float(np.nanmedian(el['marginal_return'][x['rs']])))
        # R22 rival return rate
        rate, stat, _, _ = _return_stats(world, c, mk, paths, units=u0)
        out['R22'][c] = dict(rival_rate=rate, target=float(par.ret), stationarity=stat)
        # R58 template calibration-state unit check (offered reserve templates)
        js = np.flatnonzero((it.owner == -1) & np.asarray(it.offered, bool))
        if len(js):
            ts = _TemplateState(world, c, mk, paths, js)
            u = ts.per_template(ts.evaluate())
            ratio = u / it.units_ref[js]
            out['R58'][c] = dict(n=len(js), max_abs_dev=float(np.nanmax(np.abs(ratio - 1))),
                                 share_within_2pct=float(np.mean(np.abs(ratio - 1) <= 0.02)))
        # R60 subcategory conversion, R61 organic share, R62 revenue
        out['R60'][c] = dict(conv_k=np.asarray(r0.get('conv_k', np.full(S.NSUB, np.nan)), float).reshape(-1).tolist(),
                             conv=float(np.asarray(r0['conv']).reshape(-1)[0]))
        out['R61'][c] = dict(share_org=_share_org(x, r0), target=float(cw.targets['share_org']))
        sc = _scale(r0, par)
        rev = 365.0 * np.asarray(r0['revenue_shop'], float).reshape(-1) * sc
        out['R62'][c] = {int(s): float(rev[s] / sh.Rev_target[s]) for s in x['rs']}
        # R72 shop demand vs listed items: n reserve templates per k inserted into the median rival
        sm = _median_rival(sh)
        curve = {}
        if sm is not None:
            base_u = float(u0[x['owner'] == sm].sum())
            for nn in _mi('r72_n'):
                ex = []
                for k in range(S.NSUB):
                    if not np.any(x['riv'] & (x['owner'] == sm) & (x['sub'] == k)):
                        continue
                    cand = np.flatnonzero((it.owner == -1) & (it.sub == k))[:nn]
                    ex.extend((int(j), int(sm)) for j in cand)
                Pn = x['P'].copy()
                rr = _eng(world, cw, mk, paths, x['t'], P=Pn, extra_items=[ex], cold_start=False, units_only=True)
                uu = np.asarray(rr['units'], float).reshape(-1)
                ins = np.array([j for j, _ in ex], int)
                curve[int(nn)] = float((uu[x['owner'] == sm].sum() + uu[ins].sum()) / base_u) if base_u > 0 else None
        out['R72'][c] = curve
    return _jsonable(out)
