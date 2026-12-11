#!/usr/bin/env python3
"""sim_v04.py -- the market simulator of world-model-spec.md v0.4: world generation and calibration (s11.3 blocks
A-D, builder 1), the daily simulator, policies, block E and the world bank (builder 2).

BUILDER 2 API (daily simulation; see the section 'BUILDER 2' below and the docstrings there)
    from sim_v04 import (make_world, load_world, save_world, build_world, block_E, prehistory, Sim, Result,
        BaselinePolicy, DoNothingPolicy, AllDirectPolicy, AllWholesalePolicy, TwinPolicy, run_policy, DEFAULT_OPTIONS,
        POLICY_PARAMS, SIM_SPEC, SIM_INVENTED, NOT_IMPLEMENTED, SPEC_NOTES, CATS)
    w = load_world(3)                                  # calibrated world from checks/worlds_v04 (blocks A-E, takeover state)
    r = Sim(w, BaselinePolicy(w), horizon_days=730, run_seed=0, options=None).run()
        options['takeover'] True (default): T drawn in [640, 820] from (seed, run_seed) or options['fixed_T']; the policy
        acts on days 0..T-1, the frozen baseline from T with full state and the trailing-182-day prices; r.score =
        liquidation equity at the end of day T+181 (bankruptcy: min(own, do-nothing raw) - 10% |takeover equity|).
        options['takeover'] False: exactly horizon_days days with the policy; r.score = liquidation equity at the end.
    r.series (daily arrays), r.ledger, r.pl_by_cat, r.score, r.bankrupt_day, r.summary(), r.sku_index [(cat, j)]
    policy.act(day, obs) -> actions for day + 1 (prices, shipfee, bids, budgets, promise_days, leniency, refunds,
        tickets, po_A, po_B, return_B); obs = Sim._obs (public information only, plus the firm's own books).
The v0.2 simulator this one was ported from stays in sim_v02.py (audited); its legacy copy was removed from this file.

Builder 1 of 2.  Started from sim_v02.py: the counter-based random numbers, inverse-normal and Gamma tables,
seasonal interpolation, FOB discount integral, ISO 2859 table, the generalised-second-price auction statistics and
the three-level nested logit are carried over (generalised to many shops and batched).

    from sim_v04 import make_world, split_costs, set_m_Wc, new_product, World, CATS, SUBCATS, TEMPLATES, \
        INVENTED, SPEC, NOT_IMPLEMENTED, SPEC_NOTES

    w = make_world(seed, overrides=None)          # blocks A-D, a few tens of seconds
        w.targets     world- and category-level drawn targets (w.targets['cat'][c][...])
        w.params      solved parameters (w.params['cat'][c][...]: alpha[], delta[], sigma, sigma_b, beta_*, lambda_loss,
                      a_rate, theta_ref[], cpc_ref, mu_bid, bid0, budget0, G0, psi, a_max, q_us, M, V, rho0, ...)
        w.diag        achieved vs target for every solve, convergence flags, redraw / discard counters by cause
        w.catalogue   per category: arrays over items (our shop first, then rival shops) + names, templates, reserve
        w.cat[c]      CatMarket: the noise-free demand system of category c (vectorised nested logit, batched)
        w.expected_shares(c, P=None, ...)   noise-free choice probabilities over the real population
        w.shop_elasticity(c, shop=0, step=0.01, side='both')
        w.customers[c] the pre-simulated 5-year customer base alive at takeover (lam per week, p, seg, reg, age, ...)
    split_costs(w, f)       re-split m into c_D and W for given f (scalar, {c: array over our items}, or array)
    set_m_Wc(w, c, m)       true elasticities with a long-run correction m_Wc (s11.1 step 7); then w.resolve()
    new_product(w, c, tid)  draw a launch from a reserve template by the same s11.1 rule (steps 1-7)

overrides: any key of w.targets (world level) or {'cat': {c: {key: value}}}; 'invented': {...}; 'spec': {...};
           'n_ours': int, 'n_rivals': int, 'sigma': float, 'sigma_b': float (fix instead of solving); 'stop_after_A': True

DATA LAYOUT (for the daily simulator).  Per category c, the active items (our shop = shop 0 first, then rival shops
1..K, contiguous) are w.params['cat'][c]['items'] (indices into w.catalogue[c] arrays); w.cat[c] holds the same order:
  mk.P, mk.pbar, mk.alpha, mk.delta, mk.E_target, mk.st (nrev, rating, d_eff, len), mk.shop, mk.shop_start, mk.Jo, mk.K,
  mk.Bm / mk.piR (2^K rival consideration subsets and their probabilities), mk.w_new (segment weights), mk.a (a_seg),
  mk.wbuy (segment mix of our customers), mk.theta_ref [T] (acceptance = min(1, theta / (2 theta_ref))), mk.q_us,
  mk.vr (returning occasions per new shopper), mk.M (new shoppers per day, season 1).
  v = World._util(mk, P, st, extra) -> [T, n];  r = mk.nl(v, 1 - sigma, 1 - sigma_b, avail) gives e, I, A, Dr [T, 2^K],
  within-shop shares w, theta; one call is ~0.1 ms, so per-day tables cost nothing.  Sample only shoppers who consider
  us (Binomial(N, q_us)) and our returning occasions (customers' 2*lam/7*season hazard); rival sales can stay expected
  values from r['new_out'] / r['new_in'] (as in v0.2).  Stockout re-choice: port V02Sim._rechoice with Dr drawn from
  mk.Bm for returning customers (s4); World._gruen is the noise-free version of that rule.
"""
import json
import math
import os
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ('toys', 'apparel', 'accessories')
CAT_ID = dict(toys=0, apparel=1, accessories=2)

# =====================================================================================================
# Values stated by spec v0.4 (section in the comment) or by table 3.2 of the design doc
# =====================================================================================================
SPEC = dict(
    # s1, s11.6 world structure
    revenue_target=2.0e6, cat_share_conc=10.0,                                       # s10 ($2M), s1 Dirichlet(10*(1/3,1/3,1/3))
    n_ours=(30, 40), n_rivals=(4, 7), rival_items=(20, 60), templates_per_sub=120, sub_conc=20.0,   # s11.6, s8
    # s11.1 step 1: category log-normal of price (Amazon 2023) and the 50th..99th percentile band
    cat_price=dict(toys=(2.96, 0.71), apparel=(3.19, 0.58), accessories=(2.77, 0.77)), band_z=2.326,
    share99_apparel=0.54, share99_E9=0.688,                                          # s11.6 (E9 = cell-accessories total 68%)
    pack_lb=dict(toys=0.15, apparel=0.15, accessories=0.06),                         # s11.6 (marked [assumption] there)
    weight_rule=dict(apparel=dict(p50=23.75, w50=0.55, w25=0.26, w75=1.00, rho=0.36, beta=0.20),
                     E9=dict(p50=13.99, w50=0.11, w25=0.05, w75=0.20, rho=0.28, beta=0.15)),   # s11.6
    density_med=dict(apparel=10.0, E9=12.0),                                         # s11.6 [assumption there]
    cube_in3=1728.0, dim_divisor=166.0, dim_divisor_now=139.0, postage_list='2023-07-09',   # s5
    pick_pack=2.95, pay_pct=0.029, pay_fix=0.30, cb_fee=15.0, cb_base=1.6e-4,        # s5 / s6 / table 3.2
    return_rate=dict(toys=0.193, apparel=0.244, accessories=0.193),                  # s6 (NRF online, Coresight apparel)
    u_nr=0.3, noresale=0.20,                                                         # s6 / s11.1
    L_centre=4.0, sd_aW=0.20, sd_bWc=0.15, sd_vj=0.15,                               # s11.1 steps 3-4
    sku_gm=(0.20, 0.90), bWc_redraws=20,                                             # s11.1 steps 5-6
    cat_gm=dict(toys=(0.45, 0.60), apparel=(0.50, 0.72), accessories=(0.45, 0.65)),
    sd_eWc=0.25, sd_ej=0.15, E_floor=1.5, opt_mult=(0.80, 1.25),                     # s11.1 step 7
    # s9.1 / s9.3
    K_A=150.0, q_ref_days=60.0, pi_star=0.07, pi_star_apparel=0.12,
    # s9.2 wholesaler
    kW=dict(apparel=0.50, toys=0.55, accessories=0.60),
    mu_floor=dict(apparel=0.22, accessories=0.17, toys=0.18),
    mu_max=dict(apparel=0.78, toys=0.46, accessories=0.60),
    sd_eps_W=0.10, card_fee_W=0.03, lead_B=(2, 5), lead_B_mode=3,
    instock=(0.90, 0.98), instock_mode=0.95, instock_shock=(0.70, 0.90), instock_shock_mode=0.80, toys_q4_drop=(0.05, 0.10),
    oos_weeks=(3.0, 12.0), toys_first_moq=250.0, toys_later_moq=(0.0, 100.0), acc_moq=(100.0, 150.0),
    apparel_small_order=(50.0, 5.0), free_ship_W=200.0, case_pack=(6, 12),
    credit_W=dict(orders=3, days=90, limit_mult=1.5, net=30, late_monthly=0.015, cancel_days=30),
    restock_fee=0.20, return_days_W=30, delta_W=(0.10, 0.20), s_W=(0.7, 1.0),
    lag_W_weeks=dict(apparel=(8, 10), toys=(6, 12), accessories=(4, 6)), lag_down_mult=1.5,
    W_reprice_threshold=0.03, W_reprice_min_days=182,
    # s3
    conv=(0.005, 0.058), a_seg=(0.75, 1.0, 1.3),
    e_rating=0.417, e_nrev=0.236, beta_d=(0.005, 0.03), deal_coef=0.178, d_ref=0.195, promo_days=7,
    rating_m=10.0, rating_prior=4.0, rating_tau=180.0, pref_cap=1.3, lam_loss_cap=0.74, dip=(0.04, 0.25),
    # s4
    gruen_own=0.45, gruen_rival=0.31, pi_wait=0.6, kappa_oos=0.22, oos_window_days=395,
    # s2
    lambda_G=(0.83, 0.985), e_LR=(0.014, 0.24), s_aw=(0.3, 0.7), kappa_cpc=(0.4, 2.5), sd_u_ad=0.5,
    ad_share_cap=0.10, slots=4, brand_quality_us=2.5, brand_quality_rival=0.5, budget_step=0.10,
    # s7
    bgnbd=dict(r=0.243, a=0.793, b=2.426), repeat52=dict(toys=(0.20, 0.30), apparel=(0.20, 0.30), accessories=(0.10, 0.20)),
    H_lapse=(1.5, 3.0), occ_mult=2.0, hist_years=5.0,
    # s8
    hazard=(1 / 270.0, 1 / 110.0), b_k=(0.0, 0.8), passthrough=(0.10, 0.15), shock_tariff=0.20,
    rival_promo_start=(0.05, 0.10), rival_promo_depth=dict(toys=0.180, apparel=0.131, accessories=0.137),
    rival_promo_sd=0.3, rival_promo_len=(5, 14), exit_days=180, exit_share=0.01, entry_days=60, entry_margin_mult=1.5,
    # s6
    pi_cb_margin=0.05, pi_cb_cap=0.98,
    # s10
    net_margin=(0.03, 0.10), wages_hourly=(21.53, 24.36, 37.36, 37.87, 50.85), hours=2080.0, fte_min=0.25,
    cash_share=0.08, credit_share=0.10, apr=0.115, takeover_days=182, haircut=0.8,
    # s13
    price_cap_mult=5.0, bid_cap_mult=20.0, promise=(1, 30),
    # s11.3
    max_rounds=10, tol_rel=0.01,
    # Census regions NE, MW, S, W
    w_region=(0.174, 0.208, 0.381, 0.237),
)

# ISO 2859-1, general inspection level II, single sampling, normal, AQL 2.5: (max lot size, n, Ac)   [from sim_v02]
ISO2859 = [(8, 2, 0), (15, 3, 0), (25, 5, 0), (50, 8, 0), (90, 13, 1), (150, 20, 1), (280, 32, 2), (500, 50, 3),
           (1200, 80, 5), (3200, 125, 7), (10000, 200, 10), (35000, 315, 14), (150000, 500, 21), (10 ** 12, 800, 21)]

# =====================================================================================================
# Every value the spec does NOT pin (one dict; override per world with overrides={'invented': {...}}).
# "v02" = carried over unchanged from sim_v02.INVENTED.
# =====================================================================================================
INVENTED = dict(
    # ---- world structure
    n_entrants=1,                 # dormant rival shops per category that can enter later (s8 entry rule needs a pool)
    zone_by_region=(4, 3, 5, 8),  # v02: one warehouse; USPS zone of regions NE, MW, S, W
    start_doy=0, weekday0=0,      # v02: day 0 is 1 January, a Monday
    sub_weight='equal',           # s11.6: "raw weights ... equal before fitting" -> equal weights 1/9 (spec says so for now)
    template_seed=2026112204,     # fixed seed of the shared template catalogue
    size_words=dict(toys=('Mini', 'Medium', 'Large'), apparel=('Lightweight', 'Midweight', 'Heavyweight'),
                    accessories=('Compact', 'Standard', 'Large')),   # s11.6 size word by weight tercile (words invented)
    density_sd_apparel='mean_of_category_totals',   # s11.6: apparel dispersion "of the category total" does not exist;
                                                    # we use the mean of the toys and cell-accessories totals' ln-sd
    max_price_draws=10000,        # guard for the joint subcategory/price redraw loop
    max_sku_redraws=200,          # guard for one SKU's step-5 redraws
    max_cat_restarts=50,          # guard for step-6 category restarts
    max_rival_shop_redraws=50,    # rival shop whose own category margin is outside the band: redraw the shop's items
    max_ej_draws=64,              # candidate e_j draws per item for the step-7 multiplier screen
    # ---- s9.1 landed cost (base year 2023)
    freight_feu_2023=1800.0,      # $/FEU China->US, 2023 average (Drewry WCI composite ~1.7-2.0k; FBX ~1k in spring 2023)
    feu_cuft=2350.0,              # v02: usable cubic feet of an FEU
    moq_min=100, moq_days=21,     # v02: MOQ = max(100, round(21 days of sales / 50) * 50)
    kappa_q=0.05, fob_floor=0.80, # v02: incremental quantity discount
    theta_beta=(2.0, 60.0),       # v02: defect rate of a factory lot ~ Beta(2, 60)
    # ---- s3 utility
    sd_shop_lnshare=0.6,          # v02: delta shop component (ln shop attractiveness, times l1)
    sd_item_lnshare=1.0,          # v02 had 0.5 for 3-5 SKUs; 1.0 gives a long tail over 30-60 items (s15: unspecified)
    seg_conc=8.0,                 # v02: Dirichlet concentration of segment shares (world level)
    sig_xi=0.05,                  # v02: sd of the item-day demand shock xi[j,t] (builder 2)
    sd_lit=0.20,                  # v02: ln-sd of per-world draws of the rating / review-count elasticity targets
    n0=5.0,                       # v02: review-count offset in ln((n0+n)/(n0+median))
    q_rev=0.05,                   # v02: Pr(review | order), all categories
    rating_rival=(3.9, 4.6),      # v02: takeover rating_eff of rival items
    f_deal=0.05, d_min=0.05,      # v02: deal fatigue per deal-day in the last 90; minimum depth for the deal flag
    rho_ref=(0.85, 0.95),         # v02: reference-price memory (daily), uniform, world level
    dip_post_days=56,             # v02: post-promotion window used to solve lambda_loss
    lam_cap_rule='min_alpha',     # lambda_loss <= 0.74 * alpha: applied with the smallest alpha of our shop's items
    lift_len=(0.05, 0.15),        # v02: ln demand lift of our shop from leniency 0 -> 1 (Janakiraman gives only the sign)
    base_leniency=0.5, rival_leniency=0.5, base_promise=6, rival_d_eff=(4.0, 8.0),   # v02
    fd_step=0.01,                 # symmetric finite-difference step (+-1% of price) for the shop-wide elasticity
    # ---- s2 consideration and ads
    a_org=(0.04, 0.12),           # v02: organic consideration of our shop (drawn per category)
    a_rival=(0.15, 0.55),         # v02: consideration probability of each rival shop
    pi_brand=0.5,                 # v02: Pr(aware new shopper searches the brand term); also used for returning occasions
    kbar=2.0, sigma_bid=0.5,      # v02: extra rival bidders K = 4 + Poisson(kbar); ln-sd of rival bids
    r_min_frac=0.05,              # v02: reserve price = 5% of cpc_ref
    ctr1=0.06, ctr_decay=0.7,     # v02: click probability of slot 1 and geometric decay d
    quality_generic=(0.7, 1.2),   # v02: our ad quality on the generic term (drawn per category)
    brand_budget0=0.0,            # takeover brand-term budget (brand ads have zero increment, so 0 is the stationary point)
    cpc_sample=40000,             # v02: auctions sampled (fixed stream) for the click-weighted rival price at mu = 0
    a_max_hi=1.0,                 # upper end of the a_max search (a probability)
    max_ad_redraws=200,           # redraws of (kappa_cpc, u_ad) before the world is flagged as discarded
    # ---- s5 fulfilment (v02)
    handling_days=1,
    transit=((2, .7, 1.0), (2, .7, 1.0), (2, .3, .9), (2, .3, .9), (3, .4, .9), (3, .4, .9), (4, .5, 1.0), (4, .5, 1.0)),
    pi_late=0.08, pi_late_peak=0.15, late_mean=2.5,
    storage_tiers=((180, 0.78), (365, 2.40), (10 ** 9, 6.90)),
    # ---- s6 after-sales (v02, except rho_pol0)
    rho_late=0.5, rho_def=2.5, rho_fast=0.3,
    rho_pol0=0.3,                 # starting value only; s6 says rho_pol is solved by twin runs (block E, builder 2), in [0.1, 0.5]
    pi_inr=0.05, pi_ign=0.03, p_ticket0=0.03, p_ticket_late=0.25, p_ticket_def=0.40,
    tau_late=0.8, tau_def=2.0, tau_cs=0.3, tau_ign=0.8, tau_refuse=1.5,
    star_thr=(-2.2, -1.6, -1.0, -0.2), quality_scale=0.5, ret_lag=(3, 21), cb_lag=30, rev_lag=5,
    # ---- s7 repeat purchase
    pre_sim_quad=(4000, 400),     # quantile grid (lambda, p) for the analytic 5-year base expectations
    # ---- s8 rivals (v02)
    share_algo=(0.3, 0.7), tau_k=(1, 7), mmin=0.05, cost_lag=75,
    # ---- s1 market size (v02)
    k_N=20.0, phi_Z=0.98, sigma_Z=0.02, eta=0.5,
    month_index=dict(
        toys=(.84, .80, .94, .90, .92, .92, .92, .92, .90, 1.00, 1.30, 1.64),
        apparel=(.80, .82, .98, .97, 1.00, .95, .93, 1.02, .93, .97, 1.07, 1.56),
        accessories=(.93, .88, .96, .92, .95, .96, .97, .99, .96, .98, 1.18, 1.32)),
    peak_days={329: 1.5, 330: 2.8, 331: 1.8, 332: 1.8, 333: 3.4},
    # ---- s9.2 wholesaler (category level, the spec gives ranges with [assumption] marks)
    instock_toys_q4_months=(10, 11, 12),
    instock_draw_sd=(0.02, 0.04), # sd of the normal draws of the in-stock rate (normal, shock) around the spec modes, clipped
    b_k_lo=0.05,                  # v02: lower end of the algorithmic rivals' b_k draw (spec: b_k in (0, 0.8))
    # ---- reading of You 2015 (s15 lists it as open): 'item' = each item's sales on its own rating / review count;
    #      'shop' = our shop's sales when all our items move together (v02 reading).  With nrev365 proportional to trailing
    #      sales the 'shop' reading gives an item's own-review gain of about beta_n / (1 - sigma_b) > 1 in most worlds, and
    #      the takeover state degenerates to one item per shop (see the build report), so 'item' is the default.
    review_elasticity_level='item',
    # ---- customer base
    pool_chunk=100000,            # the 5-year base is the first n = A * 5 * 365 draws of a fixed per-category stream
    # ---- solver numerics
    tol_alpha=2e-5, max_inner=400, tol_gruen=0.0015, max_gruen_iter=25, max_gruen_iter_broyden=10, sigma_b_max=0.95,
    state_damp=0.7, tol_state=1e-6,
)

NOT_IMPLEMENTED = [
    "s11.3 block E (m_Wc twin runs, f_j from the s9.3 steady state, rho_pol twin runs, FTE from the 730-day baseline): needs "
    "the daily simulator (builder 2).  Hooks: set_m_Wc(), split_costs(), World.resolve(), World.set_rho_pol().",
    "Daily dynamics, policies, ledger, supply (both channels), rivals' repricing and promotions, after-sales: not in this "
    "builder's scope; the audited v0.2 code is kept below as V02Sim etc. (not wired to the v0.4 World).",
    "s11.5 exogenous paths (bootstrap, shock catalogue, postage index, CPI, cpc_index, freight, tariffs over time): only the "
    "seasonal index (v02 month indices, Census December) is built (World.season).",
    "s9.3 takeover inventory, pipeline and the measured channel split f_j: the world is built with f_j = 0 for every item.",
    "s1/s10 M is solved on the noise-free expected first-year revenue at the takeover state (season mean 1), not on a "
    "365-day baseline run.",
    "s2 e_LR is measured on the noise-free steady state (awareness at its new steady level, bid reset to the lowest bid that "
    "spends the budget); not on the second year of a simulated run.  Returning occasions also search and can click.",
    "s3 beta_deal / lambda_loss are solved on a noise-free simulated whole-shop promotion week (expected units, no xi, no "
    "stockouts); the Hitsch-style regression check is left to builder 2.",
    "s11.3 worlds that do not converge are kept and flagged (diag['converged'], diag['converged_by_solve']), not discarded.",
    "s11.6 category screen of step 6: applied to our shop (b_Wc redraws, then restart) and separately to each rival shop "
    "(redraw that shop's items); see SPEC_NOTES.",
    "s11.6 template names: invented word lists; the size word is per world (weight tercile of the subcategory).",
    "s9.1 c0 > 0 screen in block A at q = MOQ_min (most conservative); c0 recomputed at the solved q_ref.",
    "Regions enter only costs at the takeover state (one promise everywhere, dreg = 0); expected_shares accepts dreg.",
    "Dormant entrant shops are generated (items, E, alpha by the active rivals' alpha/E ratio) but are outside the "
    "takeover consideration mixture.",
    "Rival items' rating_eff is drawn (v02 rule), not built from a review history; rivals have no customer base.",
    "Customers belong to the category in which they were acquired; awareness G, budgets, bids and auctions are per category.",
    "Agent launches: new_product() draws steps 1-7 for a reserve template; alpha, delta and q of a launch are left to builder 2.",
    "Per-SKU CPSC testing fee for toys / baby apparel launches (s11.6, amount not sourced) is not modelled.",
]

SPEC_NOTES = [
    "s3/s15 You 2015 shop vs item level: with nrev365 proportional to trailing sales, the shop-level reading gives an item's "
    "own-review gain of about beta_n/(1-sigma_b) (0.6-7 in the smoke test) and the takeover state degenerates to one item per "
    "shop; the item-level reading (default here) keeps the gain at about 0.24.",
    "s3 takeover review state has several fixed points (a winner-take-all one is self-consistent); the solver starts from the "
    "uniform state, which is a selection rule the spec does not state.",
    "s4 Gruen 45/31 needs sigma > sigma_b in about a quarter of the categories (our share of the considered set is too high); "
    "the s4 fallback (own 45%, closest rival) then puts sigma = sigma_b.",
    "s2 the 'awareness effect positive' feasibility holds for 14-24% of (kappa_cpc, u_ad) draws per category, about 9% jointly "
    "for the three categories of a world, against the spec's ~40% estimate.",
    "s6 pi_cb_refuse as a world-level max over ~105 items is 0.84-0.98 (cap binds in 28% of worlds), above the spec's 0.64-0.76.",
    "s3 lambda_loss <= 0.74*alpha with a per-SKU alpha: under min alpha the dip target is unreachable in ~9% of categories.",
    "s14 up/down shop elasticity ratio at +-10% is 1.03-1.41 (median ~1.08) because linear-in-price logit elasticity rises "
    "with price; at +-1% it is 1.00-1.04.",
]

# =====================================================================================================
# helpers carried over from sim_v02: counter-based random numbers, distributions
# =====================================================================================================
_U64 = np.uint64
_MASK = (1 << 64) - 1
_C1, _C2, _C3 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_SQ2 = math.sqrt(2.0)


def _key(*parts):
    x = 0x243F6A8885A308D3
    for p in parts:
        x = ((x ^ (int(p) & _MASK)) * _C1) & _MASK
        x ^= x >> 30
        x = (x * _C2) & _MASK
        x ^= x >> 27
        x = (x * _C3) & _MASK
        x ^= x >> 31
    return x


def _h64(ids, key):
    """splitmix64 of (id, key): the same (customer, purpose) gives the same number in every run."""
    with np.errstate(over='ignore'):
        x = ids * _U64(_C1) + _U64(key)
        x ^= x >> _U64(30)
        x *= _U64(_C2)
        x ^= x >> _U64(27)
        x *= _U64(_C3)
        x ^= x >> _U64(31)
    return x


def _u53(h):
    return (h >> _U64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _u32hi(h):
    return (h >> _U64(32)).astype(np.float64) * (1.0 / 4294967296.0)


def _u32lo(h):
    return (h & _U64(0xFFFFFFFF)).astype(np.float64) * (1.0 / 4294967296.0)


def _u16(h, k):
    return ((h >> _U64(16 * k)) & _U64(0xFFFF)).astype(np.float64) * (1.0 / 65536.0)


def _ndtri(p):
    """inverse normal CDF (Acklam), vectorised"""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    x = np.empty_like(p)
    lo = p < 0.02425
    hi = p > 1 - 0.02425
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    x[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    x[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p[mid] - 0.5
    r = q * q
    x[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
             (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    return x


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / _SQ2))


def _logit(p):
    return math.log(p / (1.0 - p))


def _gamma_qtable(shape, n=4000):
    """(cdf grid, ln x grid) of Gamma(shape, 1) for inverse-CDF sampling"""
    lx = np.linspace(math.log(1e-60), math.log(80.0), n)
    x = np.exp(lx)
    term = np.ones_like(x) / math.gamma(shape + 1.0)
    s = term.copy()
    for k in range(1, 400):
        term = term * x / (shape + k)
        s += term
    cdf = np.minimum(np.exp(shape * lx - x) * s, 1.0)
    return np.maximum.accumulate(cdf), lx


def _gamma_q(u, tab):
    return np.exp(np.interp(u, tab[0], tab[1]))


MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_DAYS)


def daily_from_monthly(idx):
    """s1: daily index, piecewise linear, continuous at month boundaries, each month's daily mean = monthly index"""
    idx = np.asarray(idx, float)
    ends = np.cumsum(MONTH_DAYS)
    mids = ends - MONTH_DAYS / 2.0
    xp = np.r_[mids[-1] - 365, mids, mids[0] + 365]
    d = np.arange(365) + 0.5

    def interp(k):
        return np.interp(d, xp, np.r_[k[-1], k, k[0]])
    A = np.zeros((12, 12))
    for m in range(12):
        u = np.zeros(12)
        u[m] = 1.0
        y = interp(u)
        A[:, m] = [y[MONTH_OF_DOY == mm].mean() for mm in range(12)]
    return interp(np.linalg.solve(A, idx))


def peak_norm(peaks):
    """s1: peak-day multiplier normalised to mean 1 inside each month"""
    h = np.ones(365)
    for d, v in peaks.items():
        h[int(d) % 365] = v
    for m in range(12):
        sel = MONTH_OF_DOY == m
        h[sel] /= h[sel].mean()
    return h


def fob_total(c0, q, moq, kappa_q, floor):
    """s9: incremental quantity discount  c0 * int_0^q max(floor, 1 - kappa*ln(max(x,MOQ)/MOQ)) dx"""
    q = float(q)
    if q <= moq:
        return c0 * q
    xf = moq * math.exp((1.0 - floor) / kappa_q)
    qq = min(q, xf)
    tot = moq + (qq - moq) * (1 + kappa_q) - kappa_q * qq * math.log(qq / moq)
    if q > xf:
        tot += floor * (q - xf)
    return c0 * tot


def iso_plan(q):
    for mx, n, ac in ISO2859:
        if q <= mx:
            return min(n, int(q)), ac
    return 800, 21


def _loguniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _bisect(f, lo, hi, n=60, tol=0.0):
    """root of an increasing function on [lo, hi] (f(lo) < 0 < f(hi) assumed)"""
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


# =====================================================================================================
# data tables: USPS rates, fitted subcategory parameters, subcategory table and templates (s5, s11.6)
# =====================================================================================================
_RATES = json.load(open(os.path.join(HERE, 'pl_usps_rates.json')))
_FIT = json.load(open(os.path.join(HERE, 'amz_fit_results.json')))
_RATE_KEYS = ['4 oz', '8 oz', '12 oz', '15.999 oz'] + [str(i) for i in range(1, 71)]
RATE_TABLES = {lst: np.array([[_RATES[lst]['commercial'][k][str(z)] for z in range(1, 10)] for k in _RATE_KEYS])
               for lst in _RATES}                     # [74 weight rows, zones 1..9]


def postage_row(bill_lb):
    """s5 tiers: 4 / 8 / 12 / 15.999 oz, then whole pounds rounded up (row index into RATE_TABLES)"""
    lb = np.asarray(bill_lb, float)
    oz = lb * 16.0
    idx = np.where(oz <= 4, 0, np.where(oz <= 8, 1, np.where(oz <= 12, 2, np.where(oz <= 15.999, 3, 3 + np.ceil(lb - 1e-9)))))
    return np.clip(idx.astype(int), 0, len(_RATE_KEYS) - 1)


def billable_lb(w_lb, vol_in3, divisor=None):
    """s5: dimensional weight only above 1 cu ft (DMM 283, 2023-07-09: divisor 166)"""
    d = SPEC['dim_divisor'] if divisor is None else divisor
    return np.where(np.asarray(vol_in3) > SPEC['cube_in3'], np.maximum(w_lb, np.asarray(vol_in3) / d), w_lb)


def postage(w_lb, vol_in3, zones, lst=None, divisor=None):
    """table postage of a single parcel for each zone in `zones` -> array [..., len(zones)]"""
    tab = RATE_TABLES[lst or SPEC['postage_list']]
    row = postage_row(billable_lb(w_lb, vol_in3, divisor))
    return tab[row[..., None], np.asarray(zones)[None, :] - 1] if np.ndim(row) else tab[row, np.asarray(zones) - 1]


# subcategory table (s11.6): HTS options are (code, MFN, Section 301 list, total now incl. the 2026-07-24 12.5%)
_H = lambda code, mfn, s301, now: (code, mfn, s301, now)     # noqa: E731
SUBCATS = {
    'T1': dict(cat='toys', name='plush toys', channel='A', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T2': dict(cat='toys', name='building bricks and magnetic tiles', channel='A', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T3': dict(cat='toys', name='jigsaw puzzles', channel='A', hts=[_H('9503.00.00.90', 0.0, 0.0, 0.125), _H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T4': dict(cat='toys', name='board and card games', channel='A', hts=[_H('9504.90.60', 0.0, 0.0, 0.125), _H('9504.40', 0.0, 0.0, 0.125)]),
    'T5': dict(cat='toys', name='infant and toddler learning toys', channel='AB', hts=[_H('9503.00.00.71', 0.0, 0.0, 0.125)]),
    'T6': dict(cat='toys', name='unpowered toy vehicles and trains', channel='AB', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T7': dict(cat='toys', name='pretend play sets (small)', channel='AB', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T8': dict(cat='toys', name='dolls and accessories (unlicensed)', channel='A', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125)]),
    'T9': dict(cat='toys', name='fidget and sensory toys', channel='AB', hts=[_H('9503.00.00.73', 0.0, 0.0, 0.125), _H('9503.00.00.90', 0.0, 0.0, 0.125)]),
    'A1': dict(cat='apparel', name='adult cotton T-shirts', channel='AB', hts=[_H('6109.10.00.12', 0.165, 0.075, 0.365), _H('6109.10.00.40', 0.165, 0.075, 0.365)]),
    'A2': dict(cat='apparel', name='hoodies (mainly cotton)', channel='AB', hts=[_H('6110.20.20.41', 0.165, 0.075, 0.365), _H('6110.20.20.46', 0.165, 0.075, 0.365)]),
    'A3': dict(cat='apparel', name="women's leggings (synthetic with spandex)", channel='A', hts=[_H('6104.63.20.06', 0.282, 0.075, 0.482)]),
    'A4': dict(cat='apparel', name='socks (multipacks)', channel='AB', hts=[_H('6115.95.90', 0.135, 0.075, 0.335), _H('6115.96.90', 0.146, 0.0, 0.271)]),
    'A5': dict(cat='apparel', name='adult sleepwear and loungewear (cotton knit)', channel='A', hts=[_H('6108.31.00.10', 0.085, 0.075, 0.285), _H('6107.21.00.10', 0.089, 0.075, 0.289)]),
    'A6': dict(cat='apparel', name='baseball caps (cotton twill)', channel='AB', hts=[_H('6505.00.20.60', 0.075, 0.25, 0.45)]),
    'A7': dict(cat='apparel', name="women's knit tops and tanks (synthetic)", channel='A', hts=[_H('6109.90.10', 0.32, 0.075, 0.52)]),
    'A8': dict(cat='apparel', name="men's polo shirts (cotton)", channel='AB', hts=[_H('6105.10.00.10', 0.197, 0.075, 0.397)]),
    'A9': dict(cat='apparel', name='baby bodysuits and sets (cotton)', channel='AB', hts=[_H('6111.20.60', 0.081, 0.075, 0.281)]),
    'E1': dict(cat='accessories', name='phone cases (PC / TPU / silicone)', channel='AB', hts=[_H('3926.90.99.89', 0.053, 0.075, 0.253)]),
    'E2': dict(cat='accessories', name='tempered-glass screen protectors', channel='AB', hts=[_H('7007.19.00.00', 0.05, 0.25, 0.175)]),
    'E3': dict(cat='accessories', name='USB-C cables', channel='AB', hts=[_H('8544.42.90.90', 0.026, 0.25, 0.401)]),
    'E4': dict(cat='accessories', name='USB wall chargers (<= 65 W)', channel='AB', hts=[_H('8504.40.95', 0.0, 0.25, 0.375)]),
    'E5': dict(cat='accessories', name='car chargers', channel='AB', hts=[_H('8504.40.95.10', 0.0, 0.25, 0.375)]),
    'E6': dict(cat='accessories', name='wireless charging pads and stands (plug-in)', channel='AB', hts=[_H('8504.40.85.00', 0.0, 0.25, 0.375)]),
    'E7': dict(cat='accessories', name='phone stands, rings, car mounts (plastic)', channel='AB', hts=[_H('3926.90.99.89', 0.053, 0.075, 0.253), _H('3926.30.50', 0.053, 0.075, 0.253)]),
    'E8': dict(cat='accessories', name='smartwatch bands', channel='AB', hts=[_H('9113.90.80', 0.018, 0.075, 0.218), _H('9113.90.40', 0.072, 0.0, 0.197)]),
    'E9': dict(cat='accessories', name='laptop and tablet sleeves', channel='A', hts=[_H('4202.12.81.70', 0.176, 0.25, 0.551)]),
}
SUBS_OF = {c: [s for s in SUBCATS if SUBCATS[s]['cat'] == c] for c in CATS}

# template words: (nouns, materials, colours, themes); a material may carry the HTS option index after '|'
_WORDS = {
    'T1': (['Plush Bear', 'Plush Bunny', 'Plush Kitten', 'Plush Puppy', 'Plush Fox', 'Plush Owl', 'Plush Penguin', 'Plush Elephant',
            'Plush Dinosaur', 'Plush Whale', 'Plush Sloth', 'Plush Octopus'], ['Velour', 'Minky', 'Faux-Fur', 'Cotton-Knit'],
           ['Cream', 'Gray', 'Brown', 'Blush', 'Sky', 'Mint', 'Lilac', 'Honey'], ['Forest', 'Ocean', 'Safari', 'Arctic', 'Meadow', 'Starry']),
    'T2': (['Brick Building Set', 'Magnetic Tile Set', 'Brick Vehicle Kit', 'Brick House Kit', 'Magnetic Stick Set', 'Brick Robot Kit'],
           ['ABS', 'Magnetic ABS', 'Compatible-Brick'], ['Classic', 'Pastel', 'Neon', 'Primary', 'Earth-Tone', 'Monochrome'],
           ['City', 'Space', 'Farm', 'Castle', 'Harbor', 'Garden', 'Robot']),
    'T3': (['Jigsaw Puzzle 500 pc', 'Jigsaw Puzzle 1000 pc', 'Floor Puzzle', 'Panorama Puzzle', 'Mini Jigsaw Puzzle'],
           ['Cardboard|0', 'Recycled-Board|0', 'Wooden|1'], ['Watercolor', 'Vintage', 'Vivid', 'Muted', 'Sepia', 'Pastel'],
           ['Landscape', 'Botanical', 'World Map', 'Seascape', 'Cityscape', 'Animal', 'Abstract']),
    'T4': (['Strategy Board Game', 'Party Card Game', 'Family Board Game', 'Word Card Game', 'Trivia Game', 'Playing Card Deck'],
           ['Boxed', 'Tin-Box', 'Travel'], ['Classic', 'Deluxe', 'Pocket', 'Junior', 'Two-Player', 'Party'],
           ['Dungeon', 'Island', 'Railway', 'Space', 'Garden', 'Pirate', 'Number']),
    'T5': (['Shape Sorter', 'Stacking Rings', 'Activity Cube', 'Busy Board', 'Bead Maze', 'Pull-Along Toy'],
           ['Wooden', 'BPA-Free Plastic', 'Silicone', 'Fabric'], ['Rainbow', 'Pastel', 'Natural', 'Primary', 'Ocean', 'Sunny'],
           ['Animal', 'Farm', 'Number', 'Color', 'Shape', 'Garden']),
    'T6': (['Wooden Train Set', 'Push Car Set', 'Toy Truck', 'Fire Engine', 'Train Track Expansion', 'Toy Tractor'],
           ['Wooden', 'Plastic', 'Bamboo'], ['Red', 'Blue', 'Natural', 'Yellow', 'Green', 'Multicolor'],
           ['City', 'Farm', 'Harbor', 'Mountain', 'Rescue', 'Construction']),
    'T7': (['Play Food Set', 'Tea Party Set', 'Doctor Kit', 'Tool Set', 'Toy Cash Register Set', 'Baking Set'],
           ['Wooden', 'Plastic', 'Felt'], ['Pastel', 'Bright', 'Natural', 'Pink', 'Blue', 'Mint'],
           ['Kitchen', 'Picnic', 'Cafe', 'Bakery', 'Garden', 'Market']),
    'T8': (['Fashion Doll', 'Baby Doll', 'Rag Doll', 'Doll Clothes Set', 'Dollhouse Furniture Set', 'Doll Stroller'],
           ['Vinyl', 'Cloth', 'Wooden'], ['Rose', 'Lavender', 'Cream', 'Sky', 'Coral', 'Mint'],
           ['Garden', 'Ballet', 'Picnic', 'Seaside', 'Cottage', 'Explorer']),
    'T9': (['Fidget Popper', 'Stress Ball', 'Squishy Toy', 'Fidget Spinner', 'Sensory Tube', 'Stretch String Set'],
           ['Silicone|0', 'Foam|0', 'TPR|1', 'Metal-Bearing|0'], ['Rainbow', 'Glow', 'Pastel', 'Neon', 'Marble', 'Galaxy'],
           ['Animal', 'Fruit', 'Geometric', 'Bubble', 'Ocean', 'Planet']),
    'A1': (["Men's Crew Neck T-Shirt|0", "Men's V-Neck T-Shirt|0", "Men's Pocket T-Shirt|0", "Women's Crew Neck T-Shirt|1",
            "Women's V-Neck T-Shirt|1", "Women's Long Sleeve T-Shirt|1"], ['100% Cotton', 'Ring-Spun Cotton', 'Combed Cotton', 'Slub Cotton'],
           ['Black', 'White', 'Heather Gray', 'Navy', 'Olive', 'Sand', 'Maroon', 'Forest'],
           ['Plain', 'Striped', 'Minimal Graphic', 'Garment-Dyed', 'Pigment-Dyed']),
    'A2': (["Men's Pullover Hoodie|0", "Men's Zip Hoodie|0", "Women's Pullover Hoodie|1", "Women's Cropped Hoodie|1"],
           ['Cotton Fleece', 'Cotton-Rich Fleece', 'French Terry'], ['Black', 'Heather Gray', 'Navy', 'Oatmeal', 'Sage', 'Rust', 'Charcoal'],
           ['Plain', 'Embroidered', 'Color-Block', 'Washed', 'Minimal Print']),
    'A3': (['High-Waist Leggings', 'Capri Leggings', 'Pocket Leggings', 'Ribbed Leggings'], ['Nylon-Spandex', 'Polyester-Spandex', 'Brushed Poly-Spandex'],
           ['Black', 'Charcoal', 'Navy', 'Plum', 'Olive', 'Mocha', 'Teal'], ['Solid', 'Marled', 'Seamless', 'Contour', 'Tie-Dye']),
    'A4': (['Crew Socks 6-Pack', 'Ankle Socks 6-Pack', 'No-Show Socks 6-Pack', 'Quarter Socks 6-Pack', 'Dress Socks 3-Pack'],
           ['Combed Cotton|0', 'Cotton Blend|0', 'Polyester Performance|1', 'Nylon Stretch|1'], ['Black', 'White', 'Gray', 'Navy', 'Assorted', 'Earth-Tone'],
           ['Solid', 'Striped', 'Argyle', 'Cushioned', 'Athletic']),
    'A5': (["Women's Pajama Set|0", "Women's Lounge Pants|0", "Women's Sleep Shirt|0", "Men's Pajama Set|1", "Men's Lounge Pants|1", "Men's Lounge Set|1"],
           ['Cotton Knit', 'Organic Cotton Knit', 'Cotton Jersey'], ['Heather Gray', 'Navy', 'Blush', 'Sage', 'Charcoal', 'Ivory'],
           ['Solid', 'Plaid Print', 'Dot Print', 'Striped', 'Botanical Print']),
    'A6': (['Baseball Cap', 'Dad Hat', 'Low-Profile Cap', 'Curved-Brim Cap'], ['Cotton Twill', 'Washed Cotton Twill', 'Brushed Cotton Twill'],
           ['Black', 'Khaki', 'Navy', 'Olive', 'Stone', 'Burgundy', 'White'], ['Plain', 'Embroidered', 'Distressed', 'Two-Tone', 'Patch']),
    'A7': (['Knit Tank Top', 'Fitted Tee', 'Cami Top', 'Ribbed Knit Top', 'Wrap Top'], ['Polyester Jersey', 'Rib-Knit Polyester', 'Viscose-Spandex'],
           ['Black', 'Ivory', 'Dusty Rose', 'Sage', 'Cobalt', 'Taupe'], ['Solid', 'Square-Neck', 'Scoop-Neck', 'Racerback', 'Twist-Front']),
    'A8': (['Pique Polo', 'Jersey Polo', 'Pocket Polo', 'Long Sleeve Polo'], ['Cotton Pique', 'Combed Cotton', 'Pima-Style Cotton'],
           ['Navy', 'White', 'Black', 'Sky', 'Forest', 'Heather Gray', 'Red'], ['Solid', 'Tipped', 'Striped', 'Classic Fit', 'Slim Fit']),
    'A9': (['Baby Bodysuit 3-Pack', 'Baby Romper', 'Baby Pants Set', 'Baby Coverall', 'Baby Bodysuit 5-Pack'],
           ['Organic Cotton', 'Cotton Interlock', 'Cotton Rib'], ['Oatmeal', 'Sage', 'Sky', 'Blush', 'Ivory', 'Mustard'],
           ['Solid', 'Animal Print', 'Striped', 'Dot', 'Botanical']),
    'E1': (['Phone Case', 'Slim Phone Case', 'Rugged Phone Case', 'Clear Phone Case', 'Grip Phone Case'], ['TPU', 'Polycarbonate', 'Silicone', 'PC-TPU Hybrid'],
           ['Black', 'Clear', 'Navy', 'Lavender', 'Sage', 'Coral', 'Sand'], ['Matte', 'Glitter', 'Marble', 'Solid', 'Frosted', 'Geometric']),
    'E2': (['Screen Protector 2-Pack', 'Screen Protector 3-Pack', 'Privacy Screen Protector', 'Matte Screen Protector', 'Camera Lens Protector Set'],
           ['9H Tempered Glass', 'Anti-Glare Tempered Glass', 'Blue-Light Tempered Glass'], ['Clear', 'Black-Edge', 'Frosted', 'HD-Clear'],
           ['Case-Friendly', 'Edge-to-Edge', 'With Install Frame', 'Bubble-Free', 'Ultra-Thin']),
    'E3': (['USB-C to USB-C Cable', 'USB-A to USB-C Cable', 'Right-Angle USB-C Cable', 'Coiled USB-C Cable', 'USB-C Cable 2-Pack'],
           ['Braided Nylon', 'TPE', 'Silicone'], ['Black', 'White', 'Gray', 'Blue', 'Red', 'Beige'], ['1 ft', '3 ft', '6 ft', '10 ft', '3-Pack Mixed']),
    'E4': (['USB-C Wall Charger 20W', 'Dual-Port Wall Charger 30W', 'GaN Wall Charger 45W', 'GaN Wall Charger 65W', 'USB-A Wall Charger 12W'],
           ['PC Housing', 'Fire-Retardant PC', 'Matte PC'], ['White', 'Black', 'Gray', 'Blue'], ['Foldable Plug', 'Compact', 'Travel', 'Dual-Port', 'Slim']),
    'E5': (['Dual USB-C Car Charger', 'USB-A and USB-C Car Charger', 'Car Charger with Coiled Cable', 'Fast Car Charger 48W'],
           ['Aluminum', 'PC', 'Zinc-Alloy'], ['Black', 'Silver', 'Gray', 'Blue'], ['Flush-Fit', 'LED-Ring', 'Compact', 'Pull-Ring', 'Dual-Port']),
    'E6': (['Wireless Charging Pad', 'Wireless Charging Stand', '3-in-1 Wireless Charging Station', 'Magnetic Wireless Charger'],
           ['Aluminum', 'ABS', 'Fabric-Top', 'Silicone-Top'], ['Black', 'White', 'Gray', 'Walnut-Look'], ['Slim', 'Foldable', 'Desk', 'Bedside', 'Travel']),
    'E7': (['Phone Stand|0', 'Phone Ring Holder|0', 'Car Vent Mount|1', 'Dashboard Phone Mount|1', 'Adjustable Desk Stand|0'],
           ['ABS Plastic', 'Polycarbonate', 'Silicone-Padded ABS'], ['Black', 'White', 'Gray', 'Pink', 'Blue'], ['Foldable', 'Rotating', 'Compact', 'Adjustable', 'Low-Profile']),
    'E8': (['Sport Band', 'Loop Band', 'Woven Band', 'Slim Band', 'Two-Tone Band'], ['Silicone|0', 'Liquid Silicone|0', 'Nylon Fabric|1', 'Woven Polyester|1'],
           ['Black', 'Midnight', 'Starlight', 'Sage', 'Rose', 'Orange'], ['20 mm', '22 mm', '38-41 mm', '42-45 mm', 'Multi-Size']),
    'E9': (['Laptop Sleeve 13 in', 'Laptop Sleeve 15 in', 'Tablet Sleeve 11 in', 'Laptop Sleeve with Pocket', 'Padded Laptop Sleeve'],
           ['Polyester Felt', 'Neoprene', 'Water-Resistant Polyester'], ['Gray', 'Black', 'Navy', 'Charcoal', 'Sand', 'Olive'],
           ['Slim', 'Zip', 'Magnetic Flap', 'Quilted', 'Minimal']),
}


def _build_templates(seed):
    """s11.6: fixed catalogue of 120 templates per subcategory, shared by all worlds (unbranded generated names)"""
    rng = np.random.default_rng(seed)
    out = {}
    for s, (nouns, mats, cols, thms) in _WORDS.items():
        combos = [(a, b, c, d) for a in range(len(nouns)) for b in range(len(mats)) for c in range(len(cols)) for d in range(len(thms))]
        pick = rng.choice(len(combos), SPEC['templates_per_sub'], replace=False)
        lst = []
        for k, ci in enumerate(sorted(pick)):
            a, b, c, d = combos[ci]
            noun, mat = nouns[a], mats[b]
            opt = 0
            for wrd in (noun, mat):
                if '|' in wrd:
                    opt = int(wrd.split('|')[1])
            noun, mat = noun.split('|')[0], mat.split('|')[0]
            h = SUBCATS[s]['hts'][min(opt, len(SUBCATS[s]['hts']) - 1)]
            name = '%s %s %s %s' % (cols[c], mat, thms[d], noun)
            case = int(rng.choice(SPEC['case_pack'])) if SUBCATS[s]['cat'] != 'apparel' else 1
            lst.append(dict(tid='%s-%03d' % (s, k + 1), sub=s, cat=SUBCATS[s]['cat'], base_name=name, hts=h[0], mfn=h[1],
                            s301=h[2], duty_2023=h[1] + h[2], duty_now=h[3], channel=SUBCATS[s]['channel'], case_pack=case))
        out[s] = lst
    return out


TEMPLATES = _build_templates(INVENTED['template_seed'])
TEMPLATE_BY_ID = {t['tid']: t for s in TEMPLATES for t in TEMPLATES[s]}


def _sub_price_params(s):
    """(mu, sd, share_99) of a subcategory: fitted values (s11.6), apparel and E9 use the category values"""
    c = SUBCATS[s]['cat']
    f = _FIT.get(s)
    if f and 'mu' in f:
        return f['mu'], f['sd'], f['share_99']
    mu, sd = SPEC['cat_price'][c]
    # FIX t5 F12: E9 uses the fitted cell-accessories total (amz_fit_results CAT_CELL share_99 = 0.6813, the spec's 68%),
    # not the hard-coded 0.688
    return mu, sd, (SPEC['share99_apparel'] if c == 'apparel' else float(_FIT['CAT_CELL']['share_99']))


def _density_params(s):
    """(ln median, ln sd) of lb per cu ft from package dimensions (s11.6)"""
    f = _FIT.get(s)
    if f and 'density_pkg_p50' in f:
        return math.log(f['density_pkg_p50']), math.log(f['density_pkg_p75'] / f['density_pkg_p25']) / 1.349
    tot = {'toys': _FIT['CAT_TOYS'], 'accessories': _FIT['CAT_CELL']}
    sd_t = {k: math.log(v['density_pkg_p75'] / v['density_pkg_p25']) / 1.349 for k, v in tot.items()}
    if s == 'E9':
        return math.log(SPEC['density_med']['E9']), sd_t['accessories']
    return math.log(SPEC['density_med']['apparel']), 0.5 * (sd_t['toys'] + sd_t['accessories'])


def draw_price(s, rng, n=1):
    """s11.1 step 1 / s11.6: ln p ~ N(mu_s, sd_s), share_99 of prices rounded up to x.99, the rest to the cent"""
    mu, sd, s99 = _sub_price_params(s)
    x = np.exp(mu + sd * rng.standard_normal(n))
    r99 = rng.random(n) < s99
    return np.where(r99, np.ceil(x - 0.99) + 0.99, np.round(x, 2))


def draw_weight_density(s, p, rng):
    """s11.6: weight (lb, incl. pack) and package density; p array"""
    p = np.asarray(p, float)
    c = SUBCATS[s]['cat']
    pack = SPEC['pack_lb'][c]
    n = p.size
    f = _FIT.get(s)
    if f and 'resid_q' in f:
        u = rng.uniform(0.01, 0.99, n)
        res = np.interp(u, np.linspace(0.01, 0.99, 99), np.array(f['resid_q']))
        w = np.exp(f['mean_lnw'] + f['b_direct'] * (np.log(p) - f['mean_lnp_pw']) + res) + pack
    else:
        r = SPEC['weight_rule']['E9' if s == 'E9' else 'apparel']
        b = r['rho'] ** 2 / r['beta']
        sdw = math.log(r['w75'] / r['w25']) / 1.349 * math.sqrt(1 - r['rho'] ** 2)
        w = r['w50'] * (p / r['p50']) ** b * np.exp(sdw * rng.standard_normal(n)) + pack
    lm, ls = _density_params(s)
    dens = np.exp(lm + ls * rng.standard_normal(n))
    return w, dens


def _band(c):
    mu, sd = SPEC['cat_price'][c]
    return math.exp(mu), math.exp(mu + SPEC['band_z'] * sd)


def _size_terciles():
    """weight terciles of each subcategory under the generation rule, prices inside the category band"""
    rng = np.random.default_rng(INVENTED['template_seed'] + 1)
    out = {}
    for s in SUBCATS:
        lo, hi = _band(SUBCATS[s]['cat'])
        p = draw_price(s, rng, 60000)
        p = p[(p >= lo) & (p <= hi)][:20000]
        if len(p) < 200:
            p = np.exp(rng.uniform(math.log(lo), math.log(hi), 20000))
        w, _ = draw_weight_density(s, p, rng)
        out[s] = tuple(np.quantile(w, (1 / 3, 2 / 3)))
    return out


SIZE_TERCILES = _size_terciles()


# =====================================================================================================
# auction statistics (from sim_v02 World.auction_stats / auction_sample), one object per category and term
# =====================================================================================================
_GLX, _GLW = np.polynomial.legendre.leggauss(16)
_GLX, _GLW = 0.5 * (_GLX + 1), 0.5 * _GLW


class Auction:
    """s2 generalised second price: our ad against K = S + Poisson(kbar) rival scores ~ LogNormal(mu, sigma)."""

    def __init__(self, mu, sigma, quality, kbar, ctr1, decay, r_min, slots=4):
        Kmax = 24
        Kv = np.arange(Kmax + 1)
        pm = np.zeros(Kmax + 1)
        for k in range(Kmax + 1 - slots):
            pm[k + slots] = math.exp(-kbar) * kbar ** k / math.factorial(k)
        pm /= pm.sum()
        self.a = dict(pmf=pm, cumpmf=np.cumsum(pm), Kv=Kv, comb=np.array([[math.comb(int(K), k) if K >= k else 0 for K in Kv]
                                                                            for k in range(slots)], float),
                      mu=mu, sigma=sigma, quality=quality, ctr1=ctr1, decay=decay, r_min=r_min, slots=slots)
        self._cache = {}
        self._grid = None

    def stats(self, score, cidx=1.0):
        """expected outcome of one search for our ad at `score` = bid * quality"""
        a = self.a
        ls = math.log(max(score, 1e-12) / cidx)
        key = round(ls, 5)
        st = self._cache.get(key)
        if st is not None:
            return st
        mu, sg, S = a['mu'], a['sigma'], a['slots']
        F = min(max(_phi((ls - mu) / sg), 1e-12), 1 - 1e-12)
        p = 1 - F
        Kv, pm = a['Kv'], a['pmf']
        B = np.zeros((S, len(Kv)))
        for k in range(S):
            B[k] = a['comb'][k] * p ** k * F ** np.maximum(Kv - k, 0) * (Kv >= k)
        Pk = B @ pm
        m = np.arange(1, len(Kv))[:, None]
        val = np.exp(mu + sg * _ndtri(F * _GLX[None, :] ** (1.0 / m)))
        floor_ = a['r_min'] * a['quality']
        Emax = np.r_[floor_, np.maximum(val, floor_) @ _GLW]
        En = np.array([(pm * B[k] * Emax[np.maximum(Kv - k, 0)]).sum() / max(Pk[k], 1e-300) for k in range(S)])
        cpc = En / a['quality']
        ctr = np.minimum(1.0, a['ctr1'] * a['decay'] ** np.arange(S) * a['quality'])
        wslot = a['decay'] ** np.arange(S)                       # s2: impressions weighted by slot CTR, slot 1 = 1
        st = dict(F=F, Pk=Pk, cpc=cpc, ctr=ctr, sps=float((Pk * ctr * cpc).sum()), cps=float((Pk * ctr).sum()),
                  pslot=float(Pk.sum()), reach_w=float((Pk * wslot).sum()), cumB=np.cumsum(B, axis=0).T.copy())
        if len(self._cache) > 20000:
            self._cache.clear()
        self._cache[key] = st
        return st

    def sample(self, st, h, cidx=1.0):
        """per-shopper auction draw from one 64-bit hash: slot (0..3, 4 = not shown) and price per click"""
        a = self.a
        K = np.minimum(np.searchsorted(a['cumpmf'], _u16(h, 0), side='right'), len(a['Kv']) - 1)
        slot = (_u16(h, 1)[:, None] >= st['cumB'][K]).sum(1)
        m = K - slot
        nxt = np.where(m > 0, np.exp(a['mu'] + a['sigma'] * _ndtri(st['F'] * _u32hi(h) ** (1.0 / np.maximum(m, 1)))), 0.0)
        return slot, np.maximum(nxt / a['quality'], a['r_min']) * cidx

    def grid(self, lo_bid, hi_bid, n=500):
        """monotone tables of (ln bid, sps, cps, reach_w) for fast inversion"""
        lb = np.linspace(math.log(lo_bid), math.log(hi_bid), n)
        q = self.a['quality']
        rows = [self.stats(math.exp(x) * q) for x in lb]
        self._grid = dict(lb=lb, sps=np.maximum.accumulate(np.array([r['sps'] for r in rows])),
                          cps=np.array([r['cps'] for r in rows]), reach=np.array([r['reach_w'] for r in rows]))
        return self._grid


# =====================================================================================================
# one category's demand system at the takeover state
# =====================================================================================================
class CatMarket:
    """Noise-free three-level nested logit (outside | shops | items) for one category, over the consideration-set
    mixture of the K active rival shops, the 3 alpha segments (types), new shoppers and our returning customers.

    Items are ordered by shop: our shop (shop 0) first, then rival shops 1..K, contiguous.  Every method works on a
    utility array v[..., T, n] (any leading batch axes), so a batch of price scenarios costs one numpy call."""

    def __init__(self, n_items_by_shop, a_rival, w_seg, a_seg):
        cnt = np.asarray(n_items_by_shop, int)
        self.K = len(cnt) - 1
        self.n = int(cnt.sum())
        self.Jo = int(cnt[0])
        self.shop_start = np.r_[0, np.cumsum(cnt)[:-1]]
        self.shop = np.repeat(np.arange(self.K + 1), cnt)
        self.a_rival = np.asarray(a_rival, float)
        K = self.K
        self.Bm = ((np.arange(2 ** K)[:, None] >> np.arange(K)[None, :]) & 1).astype(np.float64)   # [2^K, K]
        self.BmT = self.Bm.T.copy()
        self.piR = np.prod(np.where(self.Bm > 0, self.a_rival[None, :], 1 - self.a_rival[None, :]), axis=1)
        self.w_new = np.asarray(w_seg, float)               # type weights of new shoppers
        self.a = np.asarray(a_seg, float)                   # relative price sensitivity per type
        self.T = len(self.w_new)
        self.ours = self.shop == 0
        self.masks = [self.shop == s for s in range(K + 1)]

    # ------------------------------------------------------------------ nested logit
    def nl(self, v, l1, l2, avail=None):
        """v[..., T, n] -> choice probabilities.  new_in: Pr(buy item | new shopper who considers us), new_out: same for one
        who does not consider us, w_us: within-our-shop shares, theta: Pr(buy | only our shop considered)."""
        e = np.exp(v / l2)
        if avail is not None:
            e = e * avail
        I = np.add.reduceat(e, self.shop_start, axis=-1)                      # [..., T, K+1]
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(I > 0, I ** (l2 / l1), 0.0)
            Aus = A[..., 0]
            Ar = A[..., 1:]
            Dr = Ar @ self.BmT                                                 # [..., T, 2^K]
            D1 = Aus[..., None] + Dr
            D1l = D1 ** l1
            Pb1 = D1l / (1 + D1l)
            r1 = np.where(D1 > 0, self.piR * Pb1 / np.where(D1 > 0, D1, 1.0), 0.0)
            Drl = Dr ** l1
            Pb0 = Drl / (1 + Drl)
            r0 = np.where(Dr > 0, self.piR * Pb0 / np.where(Dr > 0, Dr, 1.0), 0.0)
            shop_in = np.concatenate([(r1.sum(-1) * Aus)[..., None], (r1 @ self.Bm) * Ar], axis=-1)
            shop_out = np.concatenate([np.zeros(Aus.shape + (1,)), (r0 @ self.Bm) * Ar], axis=-1)
            w = e / np.where(I > 0, I, 1.0)[..., self.shop]
            Iu = I[..., 0]
            Iul = Iu ** l2
            theta = Iul / (1 + Iul)
        return dict(e=e, I=I, A=A, Dr=Dr, Pb1=Pb1, w=w, w_us=w[..., :self.Jo],
                    new_in=shop_in[..., self.shop] * w, new_out=shop_out[..., self.shop] * w,
                    pb_in=(self.piR * Pb1).sum(-1), pb_out=(self.piR * Pb0).sum(-1), theta=theta, l1=l1, l2=l2)

    def agg(self, r, q_us, vr, wbuy, theta_ref):
        """population per new shopper (M = 1): q[i] expected purchases of item i per day, including our returning
        customers' purchase occasions (vr occasions per new shopper; acceptance min(1, theta / (2 theta_ref)), s7)."""
        new = q_us * r['new_in'] + (1 - q_us) * r['new_out']
        qn = np.einsum('...tn,t->...n', new, self.w_new)
        acc = np.minimum(1.0, r['theta'] / (SPEC['occ_mult'] * theta_ref))
        qr = np.einsum('...tj,t->...j', acc[..., None] * r['w_us'], wbuy)
        q = qn.copy()
        q[..., :self.Jo] += vr * qr
        conv = np.einsum('...t,t->...', q_us * r['pb_in'] + (1 - q_us) * r['pb_out'], self.w_new)
        return dict(q=q, qn=qn, qr=vr * qr, conv=conv, acc=acc)


# =====================================================================================================
# World
# =====================================================================================================
class World:
    """One generated v0.4 world: three categories, our shop with 30-40 items per category, 4-7 rival shops per
    category with 20-60 items each.  .targets, .params, .diag, .catalogue, .cat[c] (CatMarket), .customers[c]."""

    def __init__(self, seed, overrides=None):
        t0 = time.time()
        self.seed = int(seed)
        ov = self.overrides = dict(overrides or {})
        self.inv = I = dict(INVENTED)
        I.update(ov.get('invented', {}))
        self.spec = Sp = dict(SPEC)
        Sp.update(ov.get('spec', {}))
        self.cats = CATS
        T = self.targets = dict(cat={c: {} for c in CATS})
        D = self.diag = dict(converged=True, flags=[], discarded=False, discard_causes=[], timing={},
                             cat={c: dict(counters={}) for c in CATS}, rounds=[])
        self.params = dict(cat={c: {} for c in CATS})
        rng = np.random.default_rng([self.seed, 1, 20261122])
        # ------------------------------------------------------------ world-level draws (fixed order)
        T['cat_share'] = rng.dirichlet(np.full(3, Sp['cat_share_conc'] / 3.0))
        T['revenue'] = Sp['revenue_target']
        T['a_W'] = rng.normal(0, Sp['sd_aW'])
        T['lambda_G'] = rng.uniform(*Sp['lambda_G'])
        T['e_LR'] = _loguniform(rng, *Sp['e_LR'])
        T['kappa_cpc'] = _loguniform(rng, *Sp['kappa_cpc'])
        T['u_ad'] = rng.normal(0, Sp['sd_u_ad'])
        T['beta_d'] = _loguniform(rng, *Sp['beta_d'])
        T['e_rating'] = Sp['e_rating'] * math.exp(rng.normal(0, I['sd_lit']))
        T['e_nrev'] = Sp['e_nrev'] * math.exp(rng.normal(0, I['sd_lit']))
        T['H_lapse'] = rng.uniform(*Sp['H_lapse'])
        T['net_margin'] = rng.uniform(*Sp['net_margin'])
        T['passthrough'] = rng.uniform(*Sp['passthrough'])
        T['share_algo'] = rng.uniform(*I['share_algo'])
        T['rho_ref'] = rng.uniform(*I['rho_ref'])
        T['lift_len'] = rng.uniform(*I['lift_len'])
        ws = rng.dirichlet(np.full(3, I['seg_conc']))
        T['w_seg'] = ws
        for k in list(T):
            if k in ov and k != 'cat':
                T[k] = ov[k] if isinstance(ov[k], (list, tuple, np.ndarray)) else float(ov[k])
        T['w_seg'] = np.asarray(T['w_seg'], float)
        T['cat_share'] = np.asarray(T['cat_share'], float)
        a_seg = np.array(Sp['a_seg'], float)
        self.w_seg = T['w_seg']
        self.a_seg = a_seg / float(T['w_seg'] @ a_seg)
        self.w_reg = np.array(Sp['w_region'], float)
        self.zone = np.array(I['zone_by_region'], int)
        # category-level targets
        for ci, c in enumerate(CATS):
            r = np.random.default_rng([self.seed, 2, ci])
            Tc = T['cat'][c]
            Tc['b_Wc'] = r.normal(0, Sp['sd_bWc'])
            Tc['e_Wc'] = r.normal(0, Sp['sd_eWc'])
            Tc['conv'] = _loguniform(r, *Sp['conv'])
            Tc['repeat52'] = r.uniform(*Sp['repeat52'][c])
            Tc['dip'] = r.uniform(*Sp['dip'])
            Tc['s_aw'] = r.uniform(*Sp['s_aw'])
            Tc['a_org'] = r.uniform(*I['a_org'])
            Tc['quality_generic'] = r.uniform(*I['quality_generic'])
            Tc['n_rivals'] = int(r.integers(Sp['n_rivals'][0], Sp['n_rivals'][1] + 1))
            Tc['n_ours'] = int(r.integers(Sp['n_ours'][0], Sp['n_ours'][1] + 1))
            Tc['return_rate'] = Sp['return_rate'][c]
            Tc['revenue'] = T['revenue'] * T['cat_share'][ci]
            Tc['gruen_own'], Tc['gruen_rival'] = Sp['gruen_own'], Sp['gruen_rival']
            for k in list(Tc):
                if k in ov.get('cat', {}).get(c, {}):
                    Tc[k] = ov['cat'][c][k]
            if 'n_ours' in ov:
                Tc['n_ours'] = int(ov['n_ours'])
            if 'n_rivals' in ov:
                Tc['n_rivals'] = int(ov['n_rivals'])
            Tc['m_Wc'] = 0.0
        # ------------------------------------------------------------ block A: catalogue, prices, costs, elasticities
        tA = time.time()
        self.catalogue = {}
        self._used = {s: set() for s in SUBCATS}
        for ci, c in enumerate(CATS):
            self._block_A(c, ci)
        self._pi_cb_refuse()
        D['timing']['block_A'] = time.time() - tA
        if ov.get('stop_after_A'):
            return
        # ------------------------------------------------------------ blocks B-D
        self.cat = {}
        for ci, c in enumerate(CATS):
            self._setup_market(c, ci)
        self._ad_rng = np.random.default_rng([self.seed, 60])
        self.resolve()
        D['timing']['total'] = time.time() - t0

    # =================================================================================================
    # block A (s11.1 steps 1-7, s11.6, s9.1, s9.2)
    # =================================================================================================
    def _keep(self, c):
        return 1.0 - self.targets['cat'][c]['return_rate'] - self.spec['pay_pct']

    def _den(self, c):
        r = self.targets['cat'][c]['return_rate']
        return 1.0 - r + r * self.spec['u_nr']

    def _parcel(self, c, w, dens):
        """postage of a single-item parcel: per zone of each region, population-weighted mean, dim-weight flag"""
        vol_in3 = w / dens * 1728.0
        post = postage(w, vol_in3, self.zone)                                  # [n, R]
        ship = post @ self.w_reg
        bill = billable_lb(w, vol_in3)
        return vol_in3, post, ship, bill

    def _new_slot(self, c, wshop, rng, cnt, keep_sub=None):
        """s11.1 step 1 for one product slot: subcategory from the shop's Dirichlet shares, price with the joint
        (subcategory, price) redraw against the category band, .99 rounding, then a template without replacement."""
        lo, hi = _band(c)
        subs = SUBS_OF[c]
        for _ in range(self.inv['max_price_draws']):
            s = keep_sub if keep_sub is not None else subs[int(rng.choice(len(subs), p=wshop))]
            p = float(draw_price(s, rng)[0])
            if not (lo <= p <= hi):
                cnt['price_band_redraw'] = cnt.get('price_band_redraw', 0) + 1
                continue
            if keep_sub is not None:
                return s, None, p
            free = [t for t in TEMPLATES[s] if t['tid'] not in self._used[s]]
            if not free:
                cnt['template_exhausted_redraw'] = cnt.get('template_exhausted_redraw', 0) + 1
                continue
            t = free[int(rng.integers(len(free)))]
            self._used[s].add(t['tid'])
            return s, t['tid'], p
        raise RuntimeError('price draw did not land in the band')

    def _attrs(self, c, s, p, rng):
        """weight, density, parcel, F and v_j of one item at price p"""
        w, dens = draw_weight_density(s, np.array([p]), rng)
        vol, post, ship, bill = self._parcel(c, w, dens)
        F = self.spec['pick_pack'] + self.spec['pay_fix'] + ship + self.targets['cat'][c]['return_rate'] * ship
        return dict(w=float(w[0]), dens=float(dens[0]), vol_in3=float(vol[0]), post=post[0].copy(), ship=float(ship[0]),
                    bill=float(bill[0]), F=float(F[0]), v=float(rng.normal(0, self.spec['sd_vj'])))

    def _cost(self, c, p, a, L_c):
        """s11.1 step 5: m = [keep P (1 - 1/L) - F] / (1 - ret + ret u_nr), P = p + ship"""
        P = p + a['ship']
        L = L_c * math.exp(a['v'])
        m = (self._keep(c) * P * (1 - 1 / L) - a['F']) / self._den(c)
        return L, m

    def _c0_at(self, m, vol_in3, duty, q):
        """s9.1 inverted: FOB unit price c0 from the landed unit cost m at order size q (base year 2023)"""
        I = self.inv
        disc = fob_total(1.0, q, float(I['moq_min']), I['kappa_q'], I['fob_floor']) / q
        fr = I['freight_feu_2023'] * (vol_in3 / 1728.0) / I['feu_cuft']
        return (m - fr - self.spec['K_A'] / q) / ((1 + duty) * disc)

    def _sku_fail(self, c, p, m, vol_in3, duty):
        if m <= 0:
            return 'm_nonpositive'
        gm = 1 - m / p
        lo, hi = self.spec['sku_gm']
        if gm < lo:
            return 'gm_below_0.20'
        if gm > hi:
            return 'gm_above_0.90'
        if self._c0_at(m, vol_in3, duty, float(self.inv['moq_min'])) <= 0:
            return 'c0_nonpositive'
        return None

    def _draw_shop(self, c, n_items, L_c, rng, cnt, tag):
        """items of one shop: Dirichlet subcategory shares, slots, SKU screens (s11.1 step 5) with redraws"""
        subs = SUBS_OF[c]
        wbase = np.full(len(subs), 1.0 / len(subs))
        wshop = rng.dirichlet(self.spec['sub_conc'] * wbase)
        items = []
        for _ in range(n_items):
            s, tid, p = self._new_slot(c, wshop, rng, cnt)
            items.append(dict(sub=s, tid=tid, p=p, a=self._attrs(c, s, p, rng)))
        self._screen_items(c, items, L_c, rng, cnt, tag)
        return items, wshop

    def _screen_items(self, c, items, L_c, rng, cnt, tag):
        for it in items:
            for k in range(self.inv['max_sku_redraws']):
                L, m = self._cost(c, it['p'], it['a'], L_c)
                why = self._sku_fail(c, it['p'], m, it['a']['vol_in3'], TEMPLATE_BY_ID[it['tid']]['duty_2023'])
                if why is None:
                    it['L'], it['m'] = L, m
                    break
                key = '%s_sku_redraw_%s' % (tag, why)
                cnt[key] = cnt.get(key, 0) + 1
                _, _, p = self._new_slot(c, None, rng, cnt, keep_sub=it['sub'])   # same template: price, weight, v_j
                it['p'] = p
                it['a'] = self._attrs(c, it['sub'], p, rng)
            else:
                it['L'], it['m'] = L, m
                cnt['%s_sku_screen_gave_up' % tag] = cnt.get('%s_sku_screen_gave_up' % tag, 0) + 1

    @staticmethod
    def _gm(items):
        return 1 - sum(it['m'] for it in items) / sum(it['p'] for it in items)

    def _release(self, items):
        for it in items:
            self._used[it['sub']].discard(it['tid'])

    def _block_A(self, c, ci):
        Sp, I, T = self.spec, self.inv, self.targets
        Tc = T['cat'][c]
        cnt = self.diag['cat'][c]['counters']
        rng = np.random.default_rng([self.seed, 20, ci])
        gm_lo, gm_hi = Sp['cat_gm'][c]
        # ---- our shop: steps 1-6 with b_Wc redraws and category restarts
        b_rng = np.random.default_rng([self.seed, 21, ci])
        accepted = False
        b_Wc = Tc['b_Wc']
        for restart in range(I['max_cat_restarts']):
            if restart > 0:
                cnt['category_restart'] = cnt.get('category_restart', 0) + 1
                b_Wc = b_rng.normal(0, Sp['sd_bWc'])
            L_c = math.exp(math.log(Sp['L_centre']) + T['a_W'] + b_Wc)
            n_start = sum(v for k_, v in cnt.items() if k_.startswith('ours_sku_redraw'))
            ours, wshop = self._draw_shop(c, Tc['n_ours'], L_c, rng, cnt, 'ours')
            for att in range(Sp['bWc_redraws'] + 1):
                n_before = sum(v for k_, v in cnt.items() if k_.startswith('ours_sku_redraw'))
                if att > 0:
                    cnt['bWc_redraw'] = cnt.get('bWc_redraw', 0) + 1
                    b_Wc = b_rng.normal(0, Sp['sd_bWc'])
                    L_c = math.exp(math.log(Sp['L_centre']) + T['a_W'] + b_Wc)
                    self._screen_items(c, ours, L_c, rng, cnt, 'ours')
                gm = self._gm(ours)
                if gm_lo <= gm <= gm_hi:
                    accepted = True
                    if att == 0:
                        n_before = n_start                                      # first attempt: count the initial screen
                    cnt['accepted_attempt_ours_sku_redraws'] = sum(v for k_, v in cnt.items() if k_.startswith('ours_sku_redraw')) - n_before
                    break
            if accepted:
                break
            self._release(ours)
        if not accepted:
            self.diag['flags'].append('%s: category screen never passed' % c)
        cnt['ours_category_gm_attempts'] = cnt.get('bWc_redraw', 0) + cnt.get('category_restart', 0) + 1
        self.diag['cat'][c]['screen'] = dict(first_draw_passed=bool(cnt['ours_category_gm_attempts'] == 1), accepted=accepted,
                                             b_Wc_draws=cnt.get('bWc_redraw', 0) + cnt.get('category_restart', 0) + 1,
                                             category_restarts=cnt.get('category_restart', 0), gm=gm, band=(gm_lo, gm_hi),
                                             b_Wc_first=Tc['b_Wc'], b_Wc_used=b_Wc)
        Tc['b_Wc_used'] = b_Wc
        Tc['L_c'] = L_c
        Tc['gm_ours'] = gm
        # ---- rival shops (active) and dormant entrants: same rule, f = 0; shop-level margin screen
        shops = [dict(kind='ours', items=ours, wshop=wshop)]
        for k in range(Tc['n_rivals'] + I['n_entrants']):
            tag = 'rival' if k < Tc['n_rivals'] else 'entrant'
            n_it = int(rng.integers(Sp['rival_items'][0], Sp['rival_items'][1] + 1))
            for att in range(I['max_rival_shop_redraws']):
                its, ws_ = self._draw_shop(c, n_it, L_c, rng, cnt, tag)
                g = self._gm(its)
                if gm_lo <= g <= gm_hi:
                    break
                cnt['%s_shop_redraw_gm' % tag] = cnt.get('%s_shop_redraw_gm' % tag, 0) + 1
                self._release(its)
            else:
                cnt['%s_shop_gm_gave_up' % tag] = cnt.get('%s_shop_gm_gave_up' % tag, 0) + 1
            shops.append(dict(kind=tag, items=its, wshop=ws_))
        # ---- step 7: true elasticities (latent), candidate e_j draws kept for set_m_Wc
        er = np.random.default_rng([self.seed, 30, ci])
        allit = [it for sh in shops for it in sh['items']]
        n = len(allit)
        e_cand = er.normal(0, Sp['sd_ej'], (n, I['max_ej_draws']))
        # ---- s9.2 channel split draws
        eps_W = np.random.default_rng([self.seed, 80, ci]).normal(0, Sp['sd_eps_W'], n)
        # ---- assemble arrays
        cat = dict(c=c, n=n, n_by_shop=[len(sh['items']) for sh in shops], shop_kind=[sh['kind'] for sh in shops],
                   shop_sub_shares=[sh['wshop'] for sh in shops])
        cat['shop'] = np.repeat(np.arange(len(shops)), cat['n_by_shop'])
        for key, f in (('sub', lambda it: it['sub']), ('tid', lambda it: it['tid'])):
            cat[key] = [f(it) for it in allit]
        tm = [TEMPLATE_BY_ID[t] for t in cat['tid']]
        cat['hts'] = [t['hts'] for t in tm]
        cat['duty_2023'] = np.array([t['duty_2023'] for t in tm])
        cat['duty_now'] = np.array([t['duty_now'] for t in tm])
        cat['channel'] = [t['channel'] for t in tm]
        cat['two_channel'] = np.array([t['channel'] == 'AB' for t in tm])
        cat['case_pack'] = np.array([t['case_pack'] for t in tm])
        cat['p'] = np.array([it['p'] for it in allit])
        for k in ('w', 'dens', 'vol_in3', 'ship', 'bill', 'F', 'v'):
            cat[k] = np.array([it['a'][k] for it in allit])
        cat['post_by_region'] = np.array([it['a']['post'] for it in allit])
        cat['weight_lb'] = cat.pop('w')
        cat['dim_weight_binds'] = cat['bill'] > cat['weight_lb'] + 1e-9
        cat['P'] = cat['p'] + cat['ship']                       # total price paid = item price + customer-paid shipping
        cat['shipfee'] = cat['ship'].copy()                      # s5: shipfee[j,0] = population-weighted table postage
        cat['pbar'] = cat['P'].copy()                            # s3: pbar[j,0] = P[j,0]
        cat['return_postage'] = cat['ship'].copy()
        cat['L'] = np.array([it['L'] for it in allit])
        cat['m'] = np.array([it['m'] for it in allit])
        cat['gm_sku'] = 1 - cat['m'] / cat['p']
        keep, den = self._keep(c), self._den(c)
        cat['pi'] = keep * cat['P'] - cat['F'] - den * cat['m']   # contribution per order
        cat['keep'], cat['den'] = keep, den
        # names: base name + size word by the weight tercile of the subcategory
        words = I['size_words'][c]
        cat['size_word'] = [words[int(np.searchsorted(SIZE_TERCILES[s], w))] for s, w in zip(cat['sub'], cat['weight_lb'])]
        cat['name'] = ['%s %s' % (sw, TEMPLATE_BY_ID[t]['base_name']) for sw, t in zip(cat['size_word'], cat['tid'])]
        cat['e_cand'] = e_cand
        cat['eps_W'] = eps_W
        r_ = np.clip(cat['p'] * Sp['kW'][c] * np.exp(eps_W) / cat['m'], 1 + Sp['mu_floor'][c], 1 + Sp['mu_max'][c])
        cat['r'] = r_
        cat['r_floor_binds'] = r_ <= 1 + Sp['mu_floor'][c] + 1e-12
        cat['r_cap_binds'] = r_ >= 1 + Sp['mu_max'][c] - 1e-12
        cat['f'] = np.zeros(n)
        self.catalogue[c] = cat
        self._set_E(c)
        self._split(c, np.zeros(n))
        # reserve for launches: templates of this category not used in this world
        cat['reserve'] = {s: [t['tid'] for t in TEMPLATES[s] if t['tid'] not in self._used[s]] for s in SUBS_OF[c]}
        # rivals' own parameters (s8), shop level and item level
        rr = np.random.default_rng([self.seed, 40, ci])
        nsh = len(shops)
        Tsh = dict(a_rival=rr.uniform(*I['a_rival'], nsh), z_shop=rr.standard_normal(nsh),
                   algo=rr.random(nsh) < T['share_algo'], hazard=rr.uniform(*Sp['hazard'], nsh),
                   b_k=rr.uniform(max(Sp['b_k'][0], I['b_k_lo']), Sp['b_k'][1], nsh), tau_k=rr.integers(I['tau_k'][0], I['tau_k'][1] + 1, nsh),
                   promo_start=rr.uniform(*Sp['rival_promo_start'], nsh), phase=rr.integers(0, 7, nsh),
                   d_eff=rr.uniform(*I['rival_d_eff'], nsh))
        Tsh['a_rival'][0] = np.nan
        Tsh['algo'][0] = False
        cat['shops'] = Tsh
        cat['z_item'] = rr.standard_normal(n)
        cat['quality'] = I['quality_scale'] * cat['z_item']          # v02: q[j] shares the item draw of delta (correlated)
        cat['rating_rival'] = rr.uniform(*I['rating_rival'], n)
        cat['active'] = np.array([k == 'ours' or k == 'rival' for k in cat['shop_kind']])[cat['shop']]

    def _set_E(self, c):
        """s11.1 step 7: ln E = ln L + m_Wc + e_Wc + e_j, E >= 1.5; e_j redrawn while 1 - 1/L + 1/E is outside [0.80, 1.25]"""
        Sp = self.spec
        cat = self.catalogue[c]
        Tc = self.targets['cat'][c]
        L = cat['L']
        lo, hi = Sp['opt_mult']
        lnE = np.log(L)[:, None] + Tc['m_Wc'] + Tc['e_Wc'] + cat['e_cand']
        Ec = np.maximum(np.exp(lnE), Sp['E_floor'])
        mult = 1 - 1 / L[:, None] + 1 / Ec
        ok = (mult >= lo) & (mult <= hi)
        first = np.where(ok.any(1), ok.argmax(1), np.abs(np.clip(mult, lo, hi) - mult).argmin(1))
        idx = np.arange(cat['n'])
        cat['E'] = Ec[idx, first]
        cat['e_j'] = cat['e_cand'][idx, first]
        cat['opt_mult'] = mult[idx, first]
        cnt = self.diag['cat'][c]['counters']
        cnt['ej_redraws'] = int(first.sum())
        cnt['ej_screen_failed'] = int((~ok.any(1)).sum())
        cnt['E_floor_binds'] = int((np.exp(lnE[idx, first]) < Sp['E_floor']).sum())

    def _split(self, c, f):
        """s9.2 ratio form: c_D = m / (1 - f + f r), W = r c_D; direct-only items f = 0 and no W"""
        cat = self.catalogue[c]
        f = np.where(cat['two_channel'], np.clip(np.broadcast_to(np.asarray(f, float), (cat['n'],)), 0, 1), 0.0)
        cat['f'] = f.copy()
        cat['c_D'] = cat['m'] / (1 - f + f * cat['r'])
        cat['W'] = np.where(cat['two_channel'], cat['r'] * cat['c_D'], np.nan)
        if 'q_ref' in cat:
            self._c0(c)

    def _c0(self, c):
        """s9.1: q_ref = max(MOQ, 60 days of expected sales); c0 from c_D at q_ref (2023 tariff and freight)"""
        I = self.inv
        cat = self.catalogue[c]
        c0 = np.zeros(cat['n'])
        for j in range(cat['n']):
            q, moq = float(cat['q_ref'][j]), float(cat['moq'][j])
            disc = fob_total(1.0, q, moq, I['kappa_q'], I['fob_floor']) / q
            fr = I['freight_feu_2023'] * (cat['vol_in3'][j] / 1728.0) / I['feu_cuft']
            c0[j] = (cat['c_D'][j] - fr - self.spec['K_A'] / q) / ((1 + cat['duty_2023'][j]) * disc)
        cat['c0'] = c0
        cat['freight_unit_2023'] = I['freight_feu_2023'] * (cat['vol_in3'] / 1728.0) / I['feu_cuft']
        bad = int((c0[cat['shop'] == 0] <= 0).sum())
        if bad:
            self.diag['flags'].append('%s: %d of our items have c0 <= 0 at q_ref' % (c, bad))

    def _pi_cb_refuse(self):
        """s6: pi_cb_refuse = max_j (P_j + return postage_j - (1 - u_nr) cost_j) / (P_j + 15) + 0.05, cap 0.98 (our items)"""
        vals = {}
        for c in CATS:
            cat = self.catalogue[c]
            o = cat['shop'] == 0
            x = (cat['P'] + cat['return_postage'] - (1 - self.spec['u_nr']) * cat['m']) / (cat['P'] + self.spec['cb_fee'])
            vals[c] = float(x[o].max())
        v = min(self.spec['pi_cb_cap'], max(vals.values()) + self.spec['pi_cb_margin'])
        self.params['pi_cb_refuse'] = v
        self.diag['pi_cb_refuse'] = dict(by_category_max=vals, value=v, cap_binds=bool(max(vals.values()) + self.spec['pi_cb_margin'] > self.spec['pi_cb_cap']))

    # =================================================================================================
    # set-up of the demand system (state at takeover)
    # =================================================================================================
    def _p_late(self, promise, pi_late):
        """v02: Pr(delivery later than promised) over regions"""
        I = self.inv
        tr = np.array(I['transit'])[self.zone - 1]
        p = 0.0
        for g in range(len(self.w_reg)):
            prom = max(promise, I['handling_days'] + int(tr[g, 0]))
            for extra, pr in ((0, tr[g, 1]), (1, tr[g, 2] - tr[g, 1]), (2, 1 - tr[g, 2])):
                slack = prom - (I['handling_days'] + int(tr[g, 0]) + extra)
                p_l = 1.0 if slack < 0 else pi_late * math.exp(-slack / I['late_mean'])
                p += self.w_reg[g] * pr * p_l
        return p

    def _exp_stars(self, q, shift=0.0):
        thr = np.array(self.inv['star_thr'])
        return float(1 + sum(1 - _phi(t - q - shift) for t in thr))

    def _exp_stars_service(self, q, p_late):
        """v02 FIX AUD-6c: expected stars under baseline service (late parcels, defects, answered tickets)"""
        I = self.inv
        th = I['theta_beta'][0] / sum(I['theta_beta'])
        dl = min(self.late_days_mean, 10.0)
        tot = 0.0
        for late, pl in ((0, 1 - p_late), (1, p_late)):
            for de, pd in ((0, 1 - th), (1, th)):
                pt = min(1.0, I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * de)
                base = -I['tau_late'] * dl / 3.0 * late - I['tau_def'] * de
                tot += pl * pd * ((1 - pt) * self._exp_stars(q, base) + pt * self._exp_stars(q, base + I['tau_cs']))
        return tot

    def _solve_rho0(self, c, rho_pol):
        """s6: rho0 so that the takeover return rate equals the category target (baseline service, leniency 0.5)"""
        I = self.inv
        th = I['theta_beta'][0] / sum(I['theta_beta'])
        p_late = self.p_late_ref
        # FIX t5 RET-2: once a prehistory exists, use the takeover covariate distribution it produced (units-weighted defect
        # rate of the shipped lots after inspection / rework, and the realised late share incl. the Nov-Dec pi_late); as
        # built: pre-inspection mean theta and the off-peak late probability in every world
        cov = self.params['cat'][c].get('rho0_cov')
        if cov:
            th, p_late = float(cov['theta']), float(cov['p_late'])
        tgt = self.targets['cat'][c]['return_rate']

        def rate(r0):
            tot = 0.0
            for late, pl in ((0, 1 - p_late), (1, p_late)):
                for de, pd in ((0, 1 - th), (1, th)):
                    z = r0 + I['rho_late'] * late + I['rho_def'] * de + rho_pol * I['base_leniency']
                    tot += pl * pd / (1 + math.exp(-z))
            return tot
        r0 = _bisect(lambda x: rate(x) - tgt, -10.0, 5.0, 80)
        # model-implied share of returns that cannot be resold (s6: defective + 20% of the rest)
        z_def = r0 + I['rho_late'] * p_late + I['rho_def'] + rho_pol * I['base_leniency']
        def_share = th * (1 / (1 + math.exp(-z_def))) / max(tgt, 1e-9)
        return r0, dict(target=tgt, achieved=rate(r0), rho_pol=rho_pol, converged=True,
                        u_nr_model_implied=def_share + (1 - def_share) * self.spec['noresale'], u_nr_used_in_cost_rule=self.spec['u_nr'])

    def set_rho_pol(self, rho_pol):
        """block E hook: re-solve rho0 for a new rho_pol (the cost rule keeps u_nr = 0.3)"""
        for c in CATS:
            r0, d = self._solve_rho0(c, rho_pol)
            self.params['cat'][c]['rho0'] = r0
            self.params['cat'][c]['rho_pol'] = rho_pol
            self.diag['cat'][c]['rho0'] = d

    def _setup_market(self, c, ci):
        I, Sp, T = self.inv, self.spec, self.targets
        cat = self.catalogue[c]
        Tc, Pc = T['cat'][c], self.params['cat'][c]
        act = cat['active']
        ia = np.flatnonzero(act)
        self._ia = getattr(self, '_ia', {})
        self._ia[c] = ia
        kinds = [k for k in cat['shop_kind'] if k in ('ours', 'rival')]
        nby = [n_ for n_, k in zip(cat['n_by_shop'], cat['shop_kind']) if k in ('ours', 'rival')]
        mk = CatMarket(nby, cat['shops']['a_rival'][1:len(kinds)], self.w_seg, self.a_seg)
        self.cat[c] = mk
        # takeover service state
        tr = np.array(I['transit'])[self.zone - 1]
        self.late_days_mean = 1.0 / (1.0 - math.exp(-1.0 / I['late_mean']))
        self.p_late_ref = self._p_late(I['base_promise'], I['pi_late'])
        n = mk.n
        sh = cat['shop'][ia]
        d_eff = np.where(sh == 0, I['base_promise'] + self.p_late_ref * self.late_days_mean, cat['shops']['d_eff'][sh])
        lenv = np.where(sh == 0, I['base_leniency'], I['rival_leniency'])
        stars = np.array([self._exp_stars_service(q, self.p_late_ref) for q in cat['quality'][ia][:mk.Jo]])
        mk.stars = stars
        rating = cat['rating_rival'][ia].copy()
        mk.st = dict(nrev=np.full(n, I['q_rev'] * 365.0), rating=rating, d_eff=d_eff, len=lenv)
        mk.st['rating'][:mk.Jo] = self._rating_ours(mk, np.ones(mk.Jo))
        # parameters
        mk.P = cat['P'][ia].copy()
        mk.pbar = cat['pbar'][ia].copy()
        mk.x = mk.P / mk.pbar
        mk.E_target = cat['E'][ia].copy()
        mk.z_shop = cat['shops']['z_shop'][sh]
        mk.z_item = cat['z_item'][ia]
        mk.alpha = mk.E_target * 0.35
        mk.level = -4.0
        mk.abar = 1.0
        mk.sigma, mk.sigma_b = 0.68, 0.76
        item_lvl = I['review_elasticity_level'] == 'item'
        mk.beta_r = T['e_rating'] * (0.24 if item_lvl else 0.7)               # starting values near the solution scale
        mk.beta_n = T['e_nrev'] * (0.24 if item_lvl else 0.7)
        mk.beta_len = 0.1
        mk.beta_d = T['beta_d']
        mk.beta_deal, mk.lambda_loss = 0.3, 0.0
        mk.q_us = Tc['a_org'] + 0.03
        mk.wbuy = self.w_seg.copy()
        mk.vr = 0.0
        mk.theta_ref = np.full(mk.T, 1e-3)
        mk.conv_target = Tc['conv']
        mk.rho_ref = T['rho_ref']
        mk.rev_target = Tc['revenue']
        mk.solve_state = True
        mk.M = 1.0
        # repeat purchase: a_rate from the 52-week target, rho_rep from the 5-year base (analytic expectation)
        self._repeat_setup(c)
        r0, d = self._solve_rho0(c, I['rho_pol0'])
        Pc['rho0'], Pc['rho_pol'] = r0, I['rho_pol0']
        self.diag['cat'][c]['rho0'] = d

    def _rating_ours(self, mk, units):
        """s3 rating_eff at takeover: (m*4 + sum w*stars) / (m + sum w), w = exp(-age/180), reviews at q_rev*units/day
        over the 5-year history"""
        Sp = self.spec
        H = Sp['hist_years'] * 365.0
        Wt = self.inv['q_rev'] * units * Sp['rating_tau'] * (1 - math.exp(-H / Sp['rating_tau']))
        return (Sp['rating_m'] * Sp['rating_prior'] + Wt * mk.stars) / (Sp['rating_m'] + Wt)

    def _repeat_setup(self, c):
        """s7: BG/NBD with exogenous lapse; a_rate solved for Pr(>= 1 repeat within 52 weeks) = target; rho_rep =
        purchases per day of the alive 5-year base per acquisition per day (analytic expectation of the pre-simulation)"""
        Sp, I, T = self.spec, self.inv, self.targets
        Tc, Pc = T['cat'][c], self.params['cat'][c]
        bg = Sp['bgnbd']
        nl_, npq = I['pre_sim_quad']
        gt = _gamma_qtable(bg['r'])
        g = _gamma_q((np.arange(nl_) + 0.5) / nl_, gt)                      # Gamma(r, 1) quantiles
        mu_w = math.log(2.0) / (T['H_lapse'] * 365.0 / 7.0)                 # weekly lapse hazard

        def p52(a_rate):
            lam = g / a_rate
            return float(np.mean(lam / (lam + mu_w) * (1 - np.exp(-(lam + mu_w) * 52.0))))
        lo, hi = 1e-3, 1e4
        for _ in range(100):
            mid = math.sqrt(lo * hi)
            if p52(mid) > Tc['repeat52']:
                lo = mid
            else:
                hi = mid
        a_rate = math.sqrt(lo * hi)
        lam = g / a_rate                                                     # per week
        # Beta(a, b) quantiles of p by inverse CDF on a grid
        pg = np.linspace(0.5 / 20000, 1 - 0.5 / 20000, 20000)
        dens = pg ** (bg['a'] - 1) * (1 - pg) ** (bg['b'] - 1)
        cdf = np.cumsum(dens)
        cdf /= cdf[-1]
        pq = np.interp((np.arange(npq) + 0.5) / npq, cdf, pg)
        H = Sp['hist_years'] * 365.0
        mu_d = mu_w / 7.0
        ld = lam[:, None] / 7.0
        k = ld * pq[None, :] + mu_d
        rho_rep = float(np.mean(ld * (1 - np.exp(-k * H)) / k))              # E[lam/7 * int_0^H alive(a) da] / 1 per day
        alive_per_acq = float(np.mean((1 - np.exp(-k * H)) / k))            # alive customers per acquisition per day
        T2 = 730.0
        n2 = float(np.mean(ld * (1 - np.exp(-k * T2)) / k))                  # expected repeats within 2 years of a new customer
        Pc.update(a_rate=a_rate, bg_r=bg['r'], bg_a=bg['a'], bg_b=bg['b'], lapse_daily=mu_d)
        self.cat[c].rho_rep = rho_rep
        self.cat[c].rho_rep_expected = rho_rep
        self.cat[c].n_repeat_2y = n2
        self.cat[c].alive_per_acq = alive_per_acq
        self.diag['cat'][c]['a_rate'] = dict(target_repeat52=Tc['repeat52'], achieved=p52(a_rate), a_rate=a_rate,
                                             converged=bool(abs(p52(a_rate) - Tc['repeat52']) < 1e-6),
                                             rho_rep_expected=rho_rep, alive_per_acquisition_day=alive_per_acq, repeats_2y=n2)
        self._pools = getattr(self, '_pools', {})
        self._pools[c] = dict(rng=np.random.default_rng([self.seed, 70, CAT_ID[c]]), n=0, cols={})

    def _pool(self, c, n):
        """the first n candidates of the fixed 5-year acquisition stream (age ~ U(0, 5y), lambda, p, repeats so far,
        lapse time, alive flag); extended in chunks so the first n never depend on how many are drawn"""
        P = self._pools[c]
        Sp, T, Pc = self.spec, self.targets, self.params['cat'][c]
        H = Sp['hist_years'] * 365.0
        bg = Sp['bgnbd']
        while P['n'] < n:
            rng, k = P['rng'], self.inv['pool_chunk']
            age = rng.uniform(0, H, k)
            lam = rng.gamma(bg['r'], 1.0 / Pc['a_rate'], k)                  # per week
            p = rng.beta(bg['a'], bg['b'], k)
            kd = rng.geometric(np.maximum(p, 1e-12))
            nrep = rng.poisson(lam * age / 7.0)
            lapse = rng.exponential(T['H_lapse'] * 365.0 / math.log(2.0), k)
            u_seg, u_reg = rng.random(k), rng.random(k)
            new = dict(age=age, lam=lam, p=p, n_rep=nrep, alive=(nrep < kd) & (lapse > age), u_seg=u_seg, u_reg=u_reg)
            for key, val in new.items():
                P['cols'][key] = np.r_[P['cols'].get(key, val[:0]), val]
            P['n'] += k
        return {key: val[:n] for key, val in P['cols'].items()}

    def _rho_rep_sample(self, c, A):
        """purchases per day of the sampled alive base per acquisition per day, for A acquisitions per day"""
        n = int(round(A * self.spec['hist_years'] * 365.0))
        if n < 1:
            return self.cat[c].rho_rep_expected, 0
        b = self._pool(c, n)
        return float(b['lam'][b['alive']].sum() / 7.0 / A), n

    # =================================================================================================
    # utilities and the population at the takeover state
    # =================================================================================================
    def _set_delta(self, mk):
        I = self.inv
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        mk.delta = (mk.level + l1 * I['sd_shop_lnshare'] * mk.z_shop + l2 * I['sd_item_lnshare'] * mk.z_item
                    + mk.abar * mk.alpha * 1.0)

    def _vbase(self, mk, st=None, extra=None):
        """utility without the price term (s3)"""
        I = self.inv
        st = mk.st if st is None else st
        med = np.median(st['nrev'][mk.Jo:])
        v = (mk.delta + mk.beta_r * np.log(st['rating'] / self.spec['rating_prior'])
             + mk.beta_n * np.log((I['n0'] + st['nrev']) / (I['n0'] + med))
             - mk.beta_d * st['d_eff'] + mk.beta_len * st['len'])
        return v if extra is None else v + extra

    def _util(self, mk, P=None, st=None, extra=None):
        """v[T, n] = vbase - alpha * a_T * P / pbar"""
        x = mk.x if P is None else P / mk.pbar
        return self._vbase(mk, st, extra)[None, :] - mk.a[:, None] * (mk.alpha * x)[None, :]

    def _base(self, mk, update=True):
        """base state: nested logit at the takeover prices; updates wbuy, abar, vr, theta_ref (calibration only)"""
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        v = self._util(mk)
        r = mk.nl(v, l1, l2)
        if update:
            us = mk.w_new * mk.q_us * r['new_in'][:, :mk.Jo].sum(1)
            mk.wbuy = us / us.sum()
            mk.acq = float(us.sum())                                         # acquisitions per new shopper
            mk.vr = SPEC['occ_mult'] * mk.rho_rep * mk.acq                   # returning occasions per new shopper
            mk.theta_ref = r['theta'].copy()
            pbs = mk.w_new * (mk.q_us * r['pb_in'] + (1 - mk.q_us) * r['pb_out'])
            mk.abar = float(pbs @ mk.a / pbs.sum())
        g = mk.agg(r, mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)
        return v, r, g

    def _solve_level(self, mk):
        """delta level so that conversion of new category shoppers = conv[c] (s3)"""
        tgt = _logit(mk.conv_target)
        for _ in range(60):
            self._set_delta(mk)
            v, r, g = self._base(mk)
            err = tgt - _logit(min(max(float(g['conv']), 1e-14), 1 - 1e-14))
            if abs(err) < 1e-10:
                break
            mk.level += err
        return v, r, g, err

    def _E_items(self, mk, v=None, h=None):
        """shop-wide elasticity of every item (symmetric difference, +-h on the prices of the item's own shop)"""
        h = self.inv['fd_step'] if h is None else h
        if v is None:
            v = self._util(mk)
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        dv = -mk.a[:, None] * (mk.alpha * mk.x)[None, :]                   # dv / d ln(price scale)
        K1 = mk.K + 1
        sgn = np.array([1.0, -1.0])
        mask = np.stack(mk.masks).astype(float)                              # [K+1, n]
        vb = v[None, None] + (sgn[:, None, None, None] * h) * (mask[None, :, None, :] * dv[None, None])
        rb = mk.nl(vb, l1, l2)
        qb = mk.agg(rb, mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q']         # [2, K+1, n]
        den = math.log(1 + h) - math.log(1 - h)
        qp = qb[0, mk.shop, np.arange(mk.n)]
        qm = qb[1, mk.shop, np.arange(mk.n)]
        E = -(np.log(qp) - np.log(qm)) / den
        Es = np.array([-(math.log(qb[0, s][m].sum()) - math.log(qb[1, s][m].sum())) / den for s, m in enumerate(mk.masks)])
        return E, Es

    def _state_target(self, mk, g):
        """takeover state implied by the expected sales (s3): nrev365 = q_rev x trailing 365 days of sales of every
        active item, our rating_eff from the 5-year review history.  M is eliminated: M = Rev_c / (365 sum_ours P q)."""
        Jo = mk.Jo
        units = mk.rev_target / (365.0 * float(g['q'][:Jo] @ mk.P[:Jo])) * g['q']
        return self.inv['q_rev'] * 365.0 * units, self._rating_ours(mk, units[:Jo])

    def _state_update(self, mk, g, omega=None):
        """damped fixed-point step of the takeover state; returns the largest change of ln(n0 + nrev) and ln rating"""
        omega = self.inv['state_damp'] if omega is None else omega
        n0 = self.inv['n0']
        nr, rt = self._state_target(mk, g)
        old_n, old_r = mk.st['nrev'], mk.st['rating'][:mk.Jo]
        ln_new = (1 - omega) * np.log(n0 + old_n) + omega * np.log(n0 + nr)
        ch = float(max(np.abs(np.log(n0 + nr) - np.log(n0 + old_n)).max(), np.abs(np.log(rt / old_r)).max()))
        mk.st['nrev'] = np.exp(ln_new) - n0
        mk.st['rating'][:mk.Jo] = np.exp((1 - omega) * np.log(old_r) + omega * np.log(rt))
        return ch

    def _inner(self, mk, tol=None, maxit=None):
        """alpha[j] per item (root of the purchase-weighted response of item j to a common price move of its shop =
        E[j]) and the delta level (conversion), at given sigma, sigma_b, betas; the takeover review / rating state is
        iterated to its fixed point in the same loop.  v02 quasi-Newton update for alpha."""
        tol = self.inv['tol_alpha'] if tol is None else tol
        maxit = self.inv['max_inner'] if maxit is None else maxit
        Et = mk.E_target
        l2 = 1 - mk.sigma_b
        dev = 1.0
        for it in range(maxit):
            v, r, g, cerr = self._solve_level(mk)
            q = g['q']
            E, Es = self._E_items(mk, v)
            rel = E / Et - 1.0
            dev = float(np.abs(rel).max())
            sch = self._state_update(mk, g) if mk.solve_state else 0.0
            mk._state_change = sch
            if dev < tol and sch < self.inv['tol_state']:
                mk._E, mk._Es = E, Es
                return True, it + 1, dev
            damp = 1.0 if it < 60 else 0.5
            for m in mk.masks:
                w = q[m] / q[m].sum()
                Ea, Eg, al = E[m], Et[m], mk.alpha[m]
                Eab, Egb, ab = float(w @ Ea), float(w @ Eg), float(w @ al)
                ab_new = ab * min(max(Egb / Eab, 0.5), 2.0) if Eab > 0 else ab * 2.0
                d_new = (al - ab) + damp * l2 * ((Eg - Egb) - (Ea - Eab))
                mk.alpha[m] = np.maximum(ab_new + d_new, 0.05 * ab_new)
        v, r, g, cerr = self._solve_level(mk)
        mk._E, mk._Es = self._E_items(mk, v)
        return False, maxit, float(np.abs(mk._E / Et - 1).max()), 'state change %.2e' % mk._state_change

    # ------------------------------------------------------------------ s4 stockout destinations
    def _gruen(self, mk, detail=False):
        """destinations after a stockout of one of our items (conditional re-choice formula of s4), weighted by the
        purchases of each item, over new shoppers who consider us (their own rival sets) and returning customers (a
        rival consideration set is drawn when the intended item is out).  Returns (own, rival, none_or_wait)."""
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        v = self._util(mk)
        r = mk.nl(v, l1, l2)
        Jo = mk.Jo
        e = r['e'][:, :Jo]                                                   # [T, Jo]
        Iu = r['I'][:, 0]                                                    # [T]
        Dr = r['Dr']                                                         # [T, R]
        Ij = np.maximum(Iu[:, None] - e, 1e-300)                             # [T, Jo]
        A = Iu ** (l2 / l1)
        Aj = Ij ** (l2 / l1)
        D = A[:, None] + Dr                                                  # [T, R]
        Dj = Aj[:, :, None] + Dr[:, None, :]                                 # [T, Jo, R]
        Pb = D ** l1 / (1 + D ** l1)
        Pbj = Dj ** l1 / (1 + Dj ** l1)
        sj = (e / Iu[:, None])[:, :, None]
        Pj = Pb[:, None, :] * (A[:, None] / D)[:, None, :] * sj              # Pr(choose j | set R)
        own_b = Pb[:, None, :] * (A[:, None] / D)[:, None, :] * (1 - sj)
        own_a = Pbj * Aj[:, :, None] / Dj
        d_own = own_a - own_b
        d_riv = Pbj * Dr[:, None, :] / Dj - (Pb * Dr / D)[:, None, :]
        d_none = Pb[:, None, :] - Pbj
        piR = mk.piR
        Wn = (mk.w_new * mk.q_us)[:, None, None] * piR[None, None, :]        # new shoppers who consider us
        den_n = float((Wn * Pj).sum())
        own_n, riv_n, none_n = float((Wn * d_own).sum()), float((Wn * d_riv).sum()), float((Wn * d_none).sum())
        acc = np.minimum(1.0, r['theta'] / (SPEC['occ_mult'] * mk.theta_ref))
        Wr = (mk.wbuy * mk.vr * acc)[:, None] * r['w_us']                    # returning encounters per (T, j)
        fo = (d_own / Pj * piR).sum(-1)
        fr = (d_riv / Pj * piR).sum(-1)
        fn = (d_none / Pj * piR).sum(-1)
        den_r = float(Wr.sum())
        own_r, riv_r, none_r = float((Wr * fo).sum()), float((Wr * fr).sum()), float((Wr * fn).sum())
        tot = den_n + den_r
        out = ((own_n + own_r) / tot, (riv_n + riv_r) / tot, (none_n + none_r) / tot)
        if detail:
            return dict(own=out[0], rival=out[1], none_or_wait=out[2], new=(own_n / den_n, riv_n / den_n, none_n / den_n),
                        returning=(own_r / den_r, riv_r / den_r, none_r / den_r) if den_r > 0 else None,
                        returning_share_of_encounters=den_r / tot)
        return out

    def _solve_sigmas(self, mk, c):
        """sigma, sigma_b jointly from the Gruen targets (own 45%, rival 31%) on the simulated population, with the
        alpha / delta / takeover-state solve inside.  Coordinates (l2 = 1 - sigma_b, rho = l2 / l1); the constraint
        0 <= sigma <= sigma_b is l2 <= rho <= 1.  Broyden first; if it fails, a nested search: on the boundary rho = 1
        (sigma = sigma_b) solve own = 45% and check whether rival >= 31% is reachable at all (s4: if not, keep own 45%
        and the closest rival share); otherwise a bracketed search on rho with an inner own-share solve in l2.
        With the item-level reading of You 2015 the betas are rescaled with l2 while searching (beta / l2 fixed)."""
        I = self.inv
        Tc = self.targets['cat'][c]
        ov = self.overrides
        tgt = np.array([Tc['gruen_own'], Tc['gruen_rival']])
        tol = I['tol_gruen']
        if 'sigma' in ov and 'sigma_b' in ov:
            mk.sigma, mk.sigma_b = float(ov['sigma']), float(ov['sigma_b'])
            res = self._inner(mk)
            g = self._gruen(mk)
            return dict(note='override', own=g[0], rival=g[1], none_or_wait=g[2], inner=res, converged=True, own_ok=True,
                        both_met=False, evals=1, sigma=mk.sigma, sigma_b=mk.sigma_b)
        l2min = 1 - I['sigma_b_max']
        scale_betas = I['review_elasticity_level'] == 'item'
        evals = [0]
        cache = {}

        def F(z):
            l2, rho = float(z[0]), float(z[1])
            key = (round(l2, 10), round(rho, 10))
            if key in cache:
                return cache[key]
            l2_old = 1 - mk.sigma_b
            if scale_betas:
                mk.beta_r *= l2 / l2_old
                mk.beta_n *= l2 / l2_old
            mk.sigma_b = 1 - l2
            mk.sigma = 1 - l2 / rho
            res = self._inner(mk)
            evals[0] += 1
            g = self._gruen(mk)
            out = (np.array(g[:2]) - tgt, res, g)
            cache[key] = out
            return out

        def clip(z):
            l2 = min(max(z[0], l2min), 0.98)
            rho = min(max(z[1], l2), 1.0)
            return np.array([l2, rho])

        def done(f):
            return bool(np.abs(f).max() < tol)
        z = clip(np.array([1 - mk.sigma_b, (1 - mk.sigma_b) / (1 - mk.sigma)]))
        f, res, g = F(z)
        method = 'broyden'
        # ---- 1. Broyden with the small-share Jacobian: none ~ l2, rival ~ (1 - s)(rho - l2)
        s_ = max(min(1 - g[1] / max(z[1] - z[0], 1e-3), 0.95), 0.05)
        J = np.array([[-s_, -(1 - s_)], [-(1 - s_), (1 - s_)]])
        for it in range(I['max_gruen_iter_broyden']):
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
                if np.abs(fn).max() < np.abs(f).max():
                    break
                lam *= 0.5
            dz, df = zn - z, fn - f
            if float(dz @ dz) > 1e-14:
                J = J + np.outer(df - J @ dz, dz) / float(dz @ dz)
            if np.abs(fn).max() >= np.abs(f).max() and lam < 0.2:
                z, f, res, g = zn, fn, resn, gn
                break
            z, f, res, g = zn, fn, resn, gn
        note = 'solved'
        if not done(f):
            method = 'nested'

            def own_at(rho, l2_0):
                """l2 in [l2min, min(rho, 0.98)] with own(l2, rho) = 45% (own falls with l2); safeguarded secant"""
                lo, hi = l2min, min(rho, 0.98)
                x0 = min(max(l2_0, lo), hi)
                f0, r0, g0 = F((x0, rho))
                best = (abs(f0[0]), x0, f0, r0, g0)
                x1 = min(max(x0 + f0[0] / 0.5, lo), hi)                     # d own / d l2 ~ -0.5
                if x1 == x0:
                    x1 = min(max(x0 + (0.01 if f0[0] > 0 else -0.01), lo), hi)
                brk = None
                for _ in range(I['max_gruen_iter']):
                    f1, r1, g1 = F((x1, rho))
                    if abs(f1[0]) < best[0]:
                        best = (abs(f1[0]), x1, f1, r1, g1)
                    if abs(f1[0]) < 0.5 * tol:
                        break
                    if f0[0] * f1[0] < 0:
                        brk = (x0, f0[0], x1, f1[0]) if x0 < x1 else (x1, f1[0], x0, f0[0])
                    if brk is not None:
                        a, fa, b, fb = brk
                        xn = b - fb * (b - a) / (fb - fa) if fb != fa else 0.5 * (a + b)
                        if not (a < xn < b):
                            xn = 0.5 * (a + b)
                    else:
                        xn = x1 - f1[0] * (x1 - x0) / (f1[0] - f0[0]) if f1[0] != f0[0] else x1 + 0.02
                        xn = min(max(xn, lo), hi)
                        if xn in (lo, hi) and xn == x1:
                            break                                              # own target outside [lo, hi]
                    fx, rx, gx = F((xn, rho))
                    if brk is not None:
                        a, fa, b, fb = brk
                        if fa * fx[0] < 0:
                            brk = (a, fa, xn, fx[0])
                        else:
                            brk = (xn, fx[0], b, fb)
                    x0, f0, x1 = x1, f1, xn
                    f1, r1, g1 = fx, rx, gx
                    if abs(fx[0]) < best[0]:
                        best = (abs(fx[0]), xn, fx, rx, gx)
                    if abs(fx[0]) < 0.5 * tol:
                        break
                return best[1], best[2], best[3], best[4]
            # boundary rho = 1: the largest rival share compatible with own 45%
            l2b, fb, rb, gb = own_at(1.0, float(z[0]))
            if fb[1] < -tol or abs(fb[0]) >= tol:
                # rival target not reachable (or own not reachable on the boundary): s4 fallback, keep own 45%
                z, f, res, g = np.array([l2b, 1.0]), fb, rb, gb
                note = ('rival target not reachable with sigma <= sigma_b: own share secured on the boundary sigma = sigma_b, '
                        'rival gap %.3f' % f[1]) if abs(fb[0]) < tol else 'own share not reachable on the boundary sigma = sigma_b'
            else:
                # interior solution: rival increases in rho; bracket [rho_lo, 1]
                hi_r, f_hi, l2_hi = 1.0, fb, l2b
                lo_r = max(l2b + 1e-3, min(float(z[1]), 0.999))
                l2_lo, f_lo, r_lo, g_lo = own_at(lo_r, l2b)
                k = 0
                while f_lo[1] > 0 and k < 8:
                    lo_r = max(l2_lo + 1e-3, l2_lo + 0.5 * (lo_r - l2_lo))
                    l2_lo, f_lo, r_lo, g_lo = own_at(lo_r, l2_lo)
                    k += 1
                cur = (lo_r, l2_lo, f_lo, r_lo, g_lo) if abs(f_lo[1]) < abs(f_hi[1]) else (hi_r, l2_hi, fb, rb, gb)
                for _ in range(I['max_gruen_iter']):
                    if abs(cur[2][1]) < tol and abs(cur[2][0]) < tol:
                        break
                    if f_lo[1] >= 0:
                        break
                    rn = lo_r + (0 - f_lo[1]) * (hi_r - lo_r) / (f_hi[1] - f_lo[1])
                    rn = min(max(rn, lo_r + 0.05 * (hi_r - lo_r)), hi_r - 0.05 * (hi_r - lo_r))
                    l2n, fn, rnn, gn = own_at(rn, cur[1])
                    if fn[1] < 0:
                        lo_r, f_lo, l2_lo = rn, fn, l2n
                    else:
                        hi_r, f_hi, l2_hi = rn, fn, l2n
                    if abs(fn[1]) < abs(cur[2][1]) or abs(cur[2][0]) >= tol:
                        cur = (rn, l2n, fn, rnn, gn)
                z, f, res, g = np.array([cur[1], cur[0]]), cur[2], cur[3], cur[4]
                if not done(f):
                    note = 'not reached (interior search)'
            # make the market state match the reported point
            f, res, g = F(z) if (round(float(z[0]), 10), round(float(z[1]), 10)) not in cache else cache[(round(float(z[0]), 10), round(float(z[1]), 10))]
            l2_old = 1 - mk.sigma_b
            if scale_betas:
                mk.beta_r *= float(z[0]) / l2_old
                mk.beta_n *= float(z[0]) / l2_old
            mk.sigma_b, mk.sigma = 1 - float(z[0]), 1 - float(z[0]) / float(z[1])
            res = self._inner(mk)
            g = self._gruen(mk)
            f = np.array(g[:2]) - tgt
        own_ok = bool(abs(f[0]) < tol)
        both = done(f)
        fallback = note.startswith('rival target not reachable')
        return dict(note=note, method=method, own=g[0], rival=g[1], none_or_wait=g[2], sigma=mk.sigma, sigma_b=mk.sigma_b,
                    rival_gap=float(f[1]), inner=res, converged=bool(both or (fallback and own_ok)), own_ok=own_ok, both_met=both,
                    evals=evals[0])

    # ------------------------------------------------------------------ betas
    def _resp(self, mk, extra_p, extra_m):
        """symmetric response of our shop's units to two utility shifts (arrays over items), alpha/level fixed"""
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        v = self._util(mk)
        vb = np.stack([v + extra_p[None, :], v + extra_m[None, :]])
        q = mk.agg(mk.nl(vb, l1, l2), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q'][:, :mk.Jo].sum(-1)
        return math.log(q[0]) - math.log(q[1])

    def _resp_items(self, mk, dp, dm):
        """item-level symmetric response: scenario j shifts only our item j by dp[j] / dm[j]; returns the
        sales-weighted mean over our items of d ln q_j (alpha/level fixed)"""
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        Jo = mk.Jo
        v = self._util(mk)
        base = mk.agg(mk.nl(v, l1, l2), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q'][:Jo]
        eye = np.zeros((Jo, mk.n))
        eye[np.arange(Jo), np.arange(Jo)] = 1.0
        vb = np.stack([v[None] + (eye * dp[:, None])[:, None, :], v[None] + (eye * dm[:, None])[:, None, :]])   # [2, Jo, T, n]
        q = mk.agg(mk.nl(vb, l1, l2), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q']
        dq = np.log(q[0, np.arange(Jo), np.arange(Jo)]) - np.log(q[1, np.arange(Jo), np.arange(Jo)])
        return float(base @ dq / base.sum())

    def _beta_resp(self, mk, which, beta=None, level=None):
        """measured elasticity of sales to rating ('r') or review count ('n') at coefficient beta, or the ln lift of our
        shop from leniency 0 -> 1 ('len').  level 'shop': all our items move together, response of our shop's units;
        level 'item': each item's own variable moves, sales-weighted mean of the items' own responses."""
        h = self.inv['fd_step']
        Jo = mk.Jo
        z = np.zeros(mk.n)
        den = math.log(1 + h) - math.log(1 - h)
        level = self.inv['review_elasticity_level'] if level is None else level
        if level == 'item' and which in ('r', 'n'):
            b = (mk.beta_r if which == 'r' else mk.beta_n) if beta is None else beta
            if which == 'r':
                dp, dm = np.full(Jo, b * math.log(1 + h)), np.full(Jo, b * math.log(1 - h))
            else:
                n0, nr = self.inv['n0'], mk.st['nrev'][:Jo]
                dp = b * (np.log(n0 + nr * (1 + h)) - np.log(n0 + nr))
                dm = b * (np.log(n0 + nr * (1 - h)) - np.log(n0 + nr))
            return self._resp_items(mk, dp, dm) / den
        if which == 'r':
            b = mk.beta_r if beta is None else beta
            ep, em = z.copy(), z.copy()
            ep[:Jo], em[:Jo] = b * math.log(1 + h), b * math.log(1 - h)
            return self._resp(mk, ep, em) / den
        if which == 'n':
            b = mk.beta_n if beta is None else beta
            n0, nr = self.inv['n0'], mk.st['nrev'][:Jo]
            ep, em = z.copy(), z.copy()
            ep[:Jo] = b * (np.log(n0 + nr * (1 + h)) - np.log(n0 + nr))
            em[:Jo] = b * (np.log(n0 + nr * (1 - h)) - np.log(n0 + nr))
            return self._resp(mk, ep, em) / den
        b = mk.beta_len if beta is None else beta                           # leniency 0 -> 1 from 0.5
        ep, em = z.copy(), z.copy()
        ep[:Jo], em[:Jo] = b * (1 - mk.st['len'][:Jo]), b * (0 - mk.st['len'][:Jo])
        return self._resp(mk, ep, em)

    def _solve_betas(self, mk):
        """beta_r, beta_n: root of the measured elasticity (finite differences, s3); beta_len: ln lift 0 -> 1"""
        T = self.targets
        out = {}
        for which, tgt, name in (('r', T['e_rating'], 'beta_r'), ('n', T['e_nrev'], 'beta_n'), ('len', T['lift_len'], 'beta_len')):
            b0 = max(getattr(mk, name), 1e-3)
            for _ in range(8):                                                # secant from the linear guess
                e0 = self._beta_resp(mk, which, b0)
                b1 = b0 * tgt / e0 if e0 > 0 else b0 * 2
                e1 = self._beta_resp(mk, which, b1)
                if abs(e1 / tgt - 1) < 1e-6:
                    break
                b0 = b1 + (tgt - e1) * (b1 - b0) / (e1 - e0) if e1 != e0 else b1
            setattr(mk, name, b1)
            out[name] = dict(target=tgt, achieved=e1, value=b1, converged=bool(abs(e1 / tgt - 1) < 1e-4))
        return out

    # ------------------------------------------------------------------ promotion week (beta_deal, lambda_loss)
    def _promo(self, mk, beta_deal, lam, n_post=0):
        """noise-free simulated whole-shop promotion: 7 days at 19.5% off P, then n_post days at the regular price.
        Returns daily units of our shop's items [days, Jo] and the base daily units q0 [Jo]."""
        Sp, I = self.spec, self.inv
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        Jo = mk.Jo
        v0 = self._util(mk)
        q0 = mk.agg(mk.nl(v0, l1, l2), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q'][:Jo]
        P0 = mk.P[:Jo]
        lpref = np.log(P0)
        ddays = np.zeros(Jo)
        out = []
        depth0 = Sp['d_ref']
        for t in range(Sp['promo_days'] + n_post):
            P = P0 * (1 - depth0) if t < Sp['promo_days'] else P0
            pref = np.exp(lpref)
            dp = np.maximum(0.0, 1 - P / pref)
            deal = np.where(dp >= I['d_min'] - 1e-12, np.minimum(1.0, (dp - I['d_min']) / (Sp['d_ref'] - I['d_min'])), 0.0)
            ex = beta_deal * deal * np.exp(-I['f_deal'] * ddays) - lam * np.maximum(0.0, (P - pref) / mk.pbar[:Jo])
            v = v0.copy()
            v[:, :Jo] += -mk.a[:, None] * (mk.alpha[:Jo] * (P - P0) / mk.pbar[:Jo])[None, :] + ex[None, :]
            q = mk.agg(mk.nl(v, l1, l2), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q'][:Jo]
            out.append(q)
            ddays += deal > 0
            w = (1 - mk.rho_ref) * np.minimum(1.0, q / q0)
            lpref = (1 - w) * lpref + w * np.log(np.minimum(P, Sp['pref_cap'] * pref))
        return np.array(out), q0

    def _solve_deal(self, mk):
        """beta_deal: ln lift of the simulated whole-shop 7-day 19.5% promotion week = E_shop ln(1/0.805) + 0.178"""
        Sp = self.spec
        Es = float(mk._Es[0])
        tgt = Es * math.log(1 / (1 - Sp['d_ref'])) + Sp['deal_coef']

        def lift(b):
            u, q0 = self._promo(mk, b, 0.0)
            return math.log(u.sum() / (Sp['promo_days'] * q0.sum()))
        l0 = lift(0.0)
        if l0 >= tgt:
            mk.beta_deal = 0.0
            return dict(target_lift=tgt, achieved_lift=l0, lift_price_only=l0, E_shop=Es, beta_deal=0.0,
                        dummy_achieved=l0 - Es * math.log(1 / 0.805), note='price effect alone exceeds target', converged=False)
        hi = 0.5
        while lift(hi) < tgt and hi < 20:
            hi *= 2
        b = _bisect(lambda x: lift(x) - tgt, 0.0, hi, 50, 1e-7)
        mk.beta_deal = b
        la = lift(b)
        return dict(target_lift=tgt, achieved_lift=la, lift_price_only=l0, E_shop=Es, beta_deal=b,
                    dummy_achieved=la - Es * math.log(1 / (1 - Sp['d_ref'])), dummy_target=Sp['deal_coef'],
                    note='solved', converged=bool(abs(la - tgt) < 1e-5))

    def _dip(self, mk, lam):
        Sp = self.spec
        u, q0 = self._promo(mk, mk.beta_deal, lam, self.inv['dip_post_days'])
        n1 = Sp['promo_days']
        Q, Q0 = u.sum(1), q0.sum()
        gain = float((Q[:n1] - Q0).sum())
        dip = float((Q0 - Q[n1:]).sum())
        return dip / max(gain, 1e-300)

    def _solve_loss(self, mk, c):
        Sp = self.spec
        tgt = self.targets['cat'][c]['dip']
        cap = Sp['lam_loss_cap'] * float(mk.alpha[:mk.Jo].min())
        d0, dcap = self._dip(mk, 0.0), self._dip(mk, cap)
        if dcap < tgt:
            mk.lambda_loss = cap
            note = 'capped at 0.74 * min alpha: dip target not reachable'
        elif d0 >= tgt:
            mk.lambda_loss = 0.0
            note = 'dip at lambda_loss = 0 already above target'
        else:
            mk.lambda_loss = _bisect(lambda x: self._dip(mk, x) - tgt, 0.0, cap, 40, 1e-7 * cap)
            note = 'solved'
        ach = self._dip(mk, mk.lambda_loss)
        q = mk.agg(mk.nl(self._util(mk), 1 - mk.sigma, 1 - mk.sigma_b), mk.q_us, mk.vr, mk.wbuy, mk.theta_ref)['q'][:mk.Jo]
        cap_mean = Sp['lam_loss_cap'] * float(q @ mk.alpha[:mk.Jo] / q.sum())
        extra = dict(cap_with_sales_weighted_mean_alpha=cap_mean, dip_at_cap_mean_alpha=self._dip(mk, cap_mean)) if note.startswith('capped') else {}
        return dict(target_dip=tgt, achieved_dip=ach, dip_at_zero=d0, dip_at_cap=dcap, lambda_loss=mk.lambda_loss, cap=cap, **extra,
                    cap_rule=self.inv['lam_cap_rule'], note=note, converged=bool(note == 'solved' and abs(ach - tgt) < 1e-4))

    # =================================================================================================
    # block C (s2): V2, c1 -> cpc_ref, mu_bid -> takeover budget and bid -> G0, psi, a_max
    # =================================================================================================
    def _ads_inputs(self, c):
        """quantities of block B that block C needs (per new shopper, scale free)"""
        mk = self.cat[c]
        v, r, g = self._base(mk, update=False)
        Jo = mk.Jo
        pi = self.catalogue[c]['pi'][self._ia[c]][:Jo]
        P = mk.P[:Jo]
        new_in = np.einsum('tj,t->j', r['new_in'][:, :Jo], mk.w_new)        # per new shopper who considers us
        c1 = float(new_in.sum())
        ret = np.einsum('tj,t->j', r['w_us'], mk.wbuy)                       # returning order mix
        c_first = float(new_in @ pi / new_in.sum())
        c_rep = float(ret @ pi / ret.sum())
        V2 = c_first + mk.n_repeat_2y * c_rep
        q = g['q'][:Jo]
        rev = float(q @ P)                                                   # revenue per new shopper per day
        cm = float(q @ pi) / rev
        return dict(c1=c1, V2=V2, c_first=c_first, c_rep=c_rep, rev_per_M=rev, cm=cm, units_per_M=float(q.sum()))

    def _ads_category(self, c, kappa, u_ad, inp):
        """solve block C for one category given world-level kappa_cpc and u_ad.  Returns (dict, cause or None)."""
        I, Sp, T = self.inv, self.spec, self.targets
        Tc = T['cat'][c]
        mk = self.cat[c]
        ci = CAT_ID[c]
        cpc_ref = kappa * inp['V2'] * inp['c1']
        r_min = I['r_min_frac'] * cpc_ref
        qg = Tc['quality_generic']
        mu_n, Gn = self._auction_norm(c)
        mu = mu_n + math.log(cpc_ref)
        bid_cap = Sp['bid_cap_mult'] * cpc_ref
        G = dict(lb=Gn['lb'] + math.log(cpc_ref), sps=Gn['sps'] * cpc_ref, cps=Gn['cps'], reach=Gn['reach'])
        share_raw = T['e_LR'] * inp['cm'] * math.exp(u_ad)
        share = min(Sp['ad_share_cap'], share_raw)
        Bm = share * inp['rev_per_M']                                        # daily budget per new shopper (season 1)
        pib, lamG, s_aw, a_org = I['pi_brand'], T['lambda_G'], Tc['s_aw'], Tc['a_org']
        vr = mk.vr

        def bid_for(B, a_aw):
            """lowest bid that spends B (theta = 1): n_s * sps(b) = B"""
            ns = (1 - a_aw * pib) + vr * (1 - pib)
            need = B / ns
            if need > G['sps'][-1]:
                return None, ns
            if need <= G['sps'][0]:
                return float(G['lb'][0]), ns
            return float(np.interp(need, G['sps'], G['lb'])), ns

        def at_bid(lb, a_aw, B, ns):
            cps = float(np.interp(lb, G['lb'], G['cps']))
            reach_w = float(np.interp(lb, G['lb'], G['reach']))
            th = min(1.0, B / max(ns * float(np.interp(lb, G['lb'], G['sps'])), 1e-300))
            return th * cps, (1 - a_aw * pib) * th * reach_w, th

        def takeover(a_max):
            a_aw = a_max * s_aw
            lb, ns = bid_for(Bm, a_aw)
            if lb is None:
                return None
            a_paid, reach, th = at_bid(lb, a_aw, Bm, ns)
            G0 = reach / (1 - lamG)
            psi = -math.log(1 - s_aw) / G0 if G0 > 0 else float('inf')
            q = 1 - (1 - a_org) * (1 - a_paid) * (1 - a_aw)
            return dict(lb=lb, a_aw=a_aw, a_paid=a_paid, reach=reach, G0=G0, psi=psi, q_us=q, theta=th, ns=ns)

        def steady(B, a_max, psi):
            a_aw = a_max * s_aw
            for _ in range(200):
                lb, ns = bid_for(B, a_aw)
                if lb is None:
                    lb = float(G['lb'][-1])
                a_paid, reach, th = at_bid(lb, a_aw, B, ns)
                a_new = a_max * (1 - math.exp(-psi * reach / (1 - lamG)))
                if abs(a_new - a_aw) < 1e-13:
                    break
                a_aw = 0.5 * (a_aw + a_new)
            return 1 - (1 - a_org) * (1 - a_paid) * (1 - a_aw)

        def e_lr(a_max):
            tk = takeover(a_max)
            if tk is None:
                return None, None
            st = Sp['budget_step']
            if a_max <= 0:
                def qf(B):
                    lb, ns = bid_for(B, 0.0)
                    lb = float(G['lb'][-1]) if lb is None else lb
                    a_paid, _, _ = at_bid(lb, 0.0, B, ns)
                    return 1 - (1 - a_org) * (1 - a_paid)
            else:
                def qf(B):
                    return steady(B, a_max, tk['psi'])
            q0, qu, qd = tk['q_us'], qf(Bm * (1 + st)), qf(Bm * (1 - st))
            eu = math.log(qu / q0) / math.log(1 + st)
            ed = math.log(q0 / qd) / (-math.log(1 - st))
            return 0.5 * (eu + ed), dict(up=eu, down=ed)
        base = dict(cpc_ref=cpc_ref, r_min=r_min, mu_bid=mu, share_raw=share_raw, share=share, share_cap_binds=bool(share_raw > Sp['ad_share_cap']),
                    budget_per_M=Bm, kappa_cpc=kappa, u_ad=u_ad, c1=inp['c1'], V2=inp['V2'], cm=inp['cm'], bid_cap=bid_cap,
                    cost_per_first_order_at_cpc_ref=cpc_ref / max(inp['c1'], 1e-300))
        tk0 = takeover(1e-9)
        if tk0 is None:
            return base, 'budget_unspendable_at_bid_cap'
        e0, _ = e_lr(0.0)
        tgt = T['e_LR']
        base['e_LR_direct'] = e0
        if e0 >= tgt:
            return base, 'direct_click_effect_exceeds_e_LR'
        e1, _ = e_lr(I['a_max_hi'])
        if e1 is None:
            return base, 'budget_unspendable_at_bid_cap'
        base['e_LR_at_amax_hi'] = e1
        if e1 < tgt:
            return base, 'needs_a_max_above_%g' % I['a_max_hi']
        a_max = _bisect(lambda a: e_lr(a)[0] - tgt, 1e-9, I['a_max_hi'], 60, 1e-12)
        e_ach, sides = e_lr(a_max)
        tk = takeover(a_max)
        base.update(a_max=a_max, e_LR_target=tgt, e_LR_achieved=e_ach, e_LR_sides=sides, bid0=math.exp(tk['lb']),
                    G0=tk['G0'], psi=tk['psi'], a_aw0=tk['a_aw'], a_paid0=tk['a_paid'], q_us=tk['q_us'], theta_ads=tk['theta'],
                    n_generic_searches_per_M=tk['ns'], s_aw=s_aw, a_org=a_org, quality_generic=qg)
        return base, None

    def _auction_norm(self, c):
        """the generic-term auction in units of cpc_ref (every auction quantity scales with cpc_ref because the reserve
        is a fixed share of it): mu_bid - ln cpc_ref, and monotone tables of spend, clicks and slot-weighted reach"""
        if not hasattr(self, '_auc_n'):
            self._auc_n = {}
        if c in self._auc_n:
            return self._auc_n[c]
        I, Sp = self.inv, self.spec
        rng = np.random.default_rng([self.seed, 99, CAT_ID[c]])
        n = I['cpc_sample']
        Kr = Sp['slots'] + rng.poisson(I['kbar'], n)
        sc = np.exp(I['sigma_bid'] * rng.standard_normal((n, int(Kr.max()))))
        sc[np.arange(sc.shape[1])[None, :] >= Kr[:, None]] = 0.0
        sc = -np.sort(-sc, axis=1)[:, :Sp['slots'] + 1]
        wv = I['ctr1'] * I['ctr_decay'] ** np.arange(Sp['slots'])
        r_min = I['r_min_frac']
        mu = -math.log(float((wv[None, :] * sc[:, 1:]).sum() / (wv.sum() * n)))
        for _ in range(50):                                                   # reserve inside the expectation
            ach = float((wv[None, :] * np.maximum(math.exp(mu) * sc[:, 1:], r_min)).sum() / (wv.sum() * n))
            mu -= math.log(ach)
            if abs(ach - 1) < 1e-12:
                break
        self._mu_check = ach
        gen = Auction(mu, I['sigma_bid'], self.targets['cat'][c]['quality_generic'], I['kbar'], I['ctr1'], I['ctr_decay'],
                      r_min, Sp['slots'])
        G = gen.grid(r_min * 0.999, Sp['bid_cap_mult'], 700)
        self._auc_n[c] = (mu, G)
        return self._auc_n[c]

    def _make_auctions(self, c):
        """Auction objects at the solved cpc_ref for the daily simulator (generic and brand term)"""
        I, Sp, Pc = self.inv, self.spec, self.params['cat'][c]
        qg = self.targets['cat'][c]['quality_generic']
        mu, r_min = Pc['mu_bid'], Pc['r_min']
        Pc['auction_generic'] = Auction(mu, I['sigma_bid'], qg, I['kbar'], I['ctr1'], I['ctr_decay'], r_min, Sp['slots'])
        Pc['auction_brand'] = Auction(mu + math.log(Sp['brand_quality_rival']), I['sigma_bid'], qg * Sp['brand_quality_us'],
                                      I['kbar'], I['ctr1'], I['ctr_decay'], r_min, Sp['slots'])

    def _block_C(self):
        """all three categories with the world-level (kappa_cpc, u_ad); redraw both when any category has no
        solution (s2), counting discards by cause"""
        I, T, D = self.inv, self.targets, self.diag
        inp = {c: self._ads_inputs(c) for c in CATS}
        kappa, u_ad = self.targets['kappa_cpc_used'], self.targets['u_ad_used']
        causes = D.setdefault('ad_discards', {})
        for att in range(I['max_ad_redraws'] + 1):
            res, bad = {}, []
            for c in CATS:
                rc, why = self._ads_category(c, kappa, u_ad, inp[c])
                res[c] = rc
                if why:
                    bad.append((c, why))
            if not bad:
                break
            for c, why in bad:
                causes['%s:%s' % (c, why)] = causes.get('%s:%s' % (c, why), 0) + 1
            causes['draws_rejected'] = causes.get('draws_rejected', 0) + 1
            kappa = _loguniform(self._ad_rng, *self.spec['kappa_cpc'])
            u_ad = self._ad_rng.normal(0, self.spec['sd_u_ad'])
        else:
            D['discarded'] = True
            D['discard_causes'].append('block C: no (kappa_cpc, u_ad) draw solves all categories in %d redraws' % I['max_ad_redraws'])
        self.targets['kappa_cpc_used'], self.targets['u_ad_used'] = kappa, u_ad
        D['ad_feasible'] = not bad
        D['ad_unsolved'] = bad
        for c in CATS:
            rc = res[c]
            Pc = self.params['cat'][c]
            for k in ('cpc_ref', 'r_min', 'mu_bid', 'share', 'budget_per_M', 'a_max', 'bid0', 'G0', 'psi', 'a_aw0', 'a_paid0'):
                if k in rc:
                    Pc[k] = rc[k]
            self._make_auctions(c)
            if 'q_us' in rc:
                self.cat[c].q_us = rc['q_us']
            dd = dict(rc)
            dd['converged'] = bool('e_LR_achieved' in rc and abs(rc['e_LR_achieved'] / T['e_LR'] - 1) < 1e-4)
            D['cat'][c]['ads'] = dd
        return not bad

    # =================================================================================================
    # block D (s1, s10): M per category from its revenue share; then the takeover state (reviews, ratings)
    # =================================================================================================
    def _block_D(self):
        for c in CATS:
            mk = self.cat[c]
            Tc, Pc = self.targets['cat'][c], self.params['cat'][c]
            v, r, g = self._base(mk, update=False)
            rev_M = float(g['q'][:mk.Jo] @ mk.P[:mk.Jo])
            # builder 2: block E multiplies the noise-free target by M_adj so that the simulated first-year baseline
            # revenue equals the target (s1: M from the baseline's first-year revenue); 1.0 until block E runs
            M = Tc['revenue'] * Tc.get('M_adj', 1.0) / (365.0 * rev_M)
            Pc['M'] = M
            Pc['V'] = mk.vr * M
            mk.M = M
            mk.units = M * g['q']                                             # expected daily units of every active item
            # the returning-occasion volume of the next round comes from the sampled 5-year base at this acquisition rate
            rho_s, n_base = self._rho_rep_sample(c, mk.acq * M)
            rho_change = abs(rho_s / mk.rho_rep - 1)
            mk.rho_rep = rho_s
            self.diag['cat'][c]['M'] = dict(target_revenue=Tc['revenue'], achieved_revenue=365.0 * M * rev_M, M=M,
                                            returning_occasions_per_day=mk.vr * M, acquisitions_per_day=mk.acq * M,
                                            repeat_share_of_units=float(g['qr'].sum() / g['q'][:mk.Jo].sum()), converged=True,
                                            rho_rep_sampled=rho_s, rho_rep_expected=mk.rho_rep_expected, base_candidates=n_base,
                                            rho_rep_change=rho_change)

    def _update_state(self):
        """residual of the takeover review / rating state (solved inside block B) at the current parameters"""
        ch = 0.0
        for c in CATS:
            mk = self.cat[c]
            v, r, g = self._base(mk, update=False)
            nr, rt = self._state_target(mk, g)
            n0 = self.inv['n0']
            ch = max(ch, float(np.abs(np.log((n0 + nr) / (n0 + mk.st['nrev']))).max()),
                     float(np.abs(np.log(rt / mk.st['rating'][:mk.Jo])).max()))
        return ch

    # =================================================================================================
    # the B-C-D loop (s11.3)
    # =================================================================================================
    def _block_B(self, c, first):
        mk = self.cat[c]
        out = {}
        t = time.time()
        if first:
            # warm-up: the takeover review state has several fixed points (a winner-take-all one is self-consistent);
            # start from the uniform state with the state frozen, solve the betas there, then let the state move
            mk.solve_state = False
            out['warmup'] = self._inner(mk)
            out['warmup_betas'] = self._solve_betas(mk)
            mk.solve_state = True
        out['sigmas'] = self._solve_sigmas(mk, c)
        out['betas'] = self._solve_betas(mk)
        out['inner_after_betas'] = self._inner(mk)
        out['deal'] = self._solve_deal(mk)
        out['loss'] = self._solve_loss(mk, c)
        out['seconds'] = time.time() - t
        return out

    def _errors(self):
        """relative errors of every block B-D target at the current parameters (no solving)"""
        T, Sp = self.targets, self.spec
        err = {}
        for c in CATS:
            mk = self.cat[c]
            Tc = T['cat'][c]
            v, r, g = self._base(mk, update=False)
            E, Es = self._E_items(mk)
            mk._E, mk._Es = E, Es
            e = dict(E_max=float(np.abs(E / mk.E_target - 1).max()), conv=abs(float(g['conv']) / Tc['conv'] - 1))
            gr = self._gruen(mk)
            sd = self.diag['cat'][c].get('B', {}).get('sigmas', {})
            gruen_reachable = not sd.get('note', '').startswith('rival target not reachable')
            e['gruen_own'] = abs(gr[0] / Tc['gruen_own'] - 1)
            e['gruen_rival'] = abs(gr[1] / Tc['gruen_rival'] - 1) if gruen_reachable else 0.0
            e['e_rating'] = abs(self._beta_resp(mk, 'r') / T['e_rating'] - 1)
            e['e_nrev'] = abs(self._beta_resp(mk, 'n') / T['e_nrev'] - 1)
            e['lift_len'] = abs(self._beta_resp(mk, 'len') / T['lift_len'] - 1)
            u, q0 = self._promo(mk, mk.beta_deal, 0.0)
            lift = math.log(u.sum() / (Sp['promo_days'] * q0.sum()))
            tgt = float(Es[0]) * math.log(1 / (1 - Sp['d_ref'])) + Sp['deal_coef']
            e['deal_lift'] = abs(lift / tgt - 1)
            ld = self.diag['cat'][c].get('B', {}).get('loss', {})
            e['dip'] = abs(self._dip(mk, mk.lambda_loss) / Tc['dip'] - 1) if ld.get('note', 'solved') == 'solved' else 0.0
            rev = 365.0 * mk.M * float(g['q'][:mk.Jo] @ mk.P[:mk.Jo])
            e['revenue'] = abs(rev / (Tc['revenue'] * Tc.get('M_adj', 1.0)) - 1)
            nr, rt = self._state_target(mk, g)
            e['review_state'] = float(max(np.abs(np.log((self.inv['n0'] + nr) / (self.inv['n0'] + mk.st['nrev']))).max(),
                                          np.abs(np.log(rt / mk.st['rating'][:mk.Jo])).max()))
            acq = float((mk.w_new * mk.q_us * r['new_in'][:, :mk.Jo].sum(1)).sum())
            e['returning_volume'] = abs(SPEC['occ_mult'] * mk.rho_rep * acq / mk.vr - 1)
            err[c] = e
        # ads: e_LR and q_us consistency at the current block B state
        inp = {c: self._ads_inputs(c) for c in CATS}
        for c in CATS:
            rc, why = self._ads_category(c, self.targets['kappa_cpc_used'], self.targets['u_ad_used'], inp[c])
            if why is None:
                err[c]['e_LR'] = abs(rc['e_LR_achieved'] / T['e_LR'] - 1)
                err[c]['q_us_state'] = abs(rc['q_us'] / self.cat[c].q_us - 1)
            else:
                err[c]['e_LR'] = float('inf')
                err[c]['q_us_state'] = float('inf')
        return err

    def resolve(self, max_rounds=None):
        """run blocks B-D in a loop until every target is within 1% (s11.3, at most 10 rounds)"""
        Sp, D = self.spec, self.diag
        max_rounds = Sp['max_rounds'] if max_rounds is None else max_rounds
        self.targets.setdefault('kappa_cpc_used', self.targets['kappa_cpc'])
        self.targets.setdefault('u_ad_used', self.targets['u_ad'])
        D['rounds'] = []
        D['converged'] = True
        D['flags'] = [f for f in D['flags'] if not f.startswith('B-C-D loop')]
        ok = False
        for rd in range(max_rounds):
            t = time.time()
            for c in CATS:
                D['cat'][c]['B'] = self._block_B(c, rd == 0)
            tb = time.time() - t
            self._block_C()
            self._block_D()
            ch = self._update_state()
            err = self._errors()
            mx = max(v for e in err.values() for v in e.values())
            D['rounds'].append(dict(round=rd + 1, max_rel_err=mx, state_change=ch, seconds=time.time() - t, block_B_seconds=tb,
                                    worst={c: max(e, key=e.get) for c, e in err.items()}))
            if mx < Sp['tol_rel']:
                ok = True
                break
        D['converged_BCD'] = ok
        D['errors_final'] = err
        if not ok:
            D['converged'] = False
            D['flags'].append('B-C-D loop did not reach 1%% in %d rounds (max rel err %.4f)' % (max_rounds, mx))
        self._finalise()
        return ok

    # =================================================================================================
    # final state: parameters, catalogue columns, customer base, diagnostics
    # =================================================================================================
    def _finalise(self):
        I, Sp, T, D = self.inv, self.spec, self.targets, self.diag
        self.customers = {}
        for ci, c in enumerate(CATS):
            mk = self.cat[c]
            cat = self.catalogue[c]
            Pc, Dc = self.params['cat'][c], D['cat'][c]
            ia = self._ia[c]
            self._set_delta(mk)
            v, r, g = self._base(mk, update=False)
            E, Es = self._E_items(mk)
            mk._E, mk._Es = E, Es
            # catalogue columns for the active items; dormant entrants get alpha by the active rivals' alpha/E ratio
            riv = mk.shop > 0
            ratio = float((g['q'][riv] * mk.alpha[riv]).sum() / (g['q'][riv] * mk.E_target[riv]).sum())
            for k in ('alpha', 'delta', 'units_day', 'E_achieved', 'nrev365', 'rating_eff', 'd_eff', 'leniency'):
                cat[k] = np.full(cat['n'], np.nan)
            cat['alpha'][ia], cat['delta'][ia], cat['units_day'][ia], cat['E_achieved'][ia] = mk.alpha, mk.delta, mk.M * g['q'], E
            cat['nrev365'][ia], cat['rating_eff'][ia], cat['d_eff'][ia], cat['leniency'][ia] = mk.st['nrev'], mk.st['rating'], mk.st['d_eff'], mk.st['len']
            dorm = ~cat['active']
            cat['alpha'][dorm] = cat['E'][dorm] * ratio
            l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
            cat['delta'][dorm] = (mk.level + l1 * I['sd_shop_lnshare'] * cat['shops']['z_shop'][cat['shop'][dorm]]
                                  + l2 * I['sd_item_lnshare'] * cat['z_item'][dorm] + mk.abar * cat['alpha'][dorm])
            # s9.1 MOQ, q_ref, c0 at the solved sales (rivals too: their cost path follows their own HTS)
            u = np.where(np.isnan(cat['units_day']), np.nanmedian(cat['units_day'][cat['shop'] > 0]), cat['units_day'])
            cat['moq'] = np.maximum(I['moq_min'], np.round(I['moq_days'] * u / 50.0) * 50.0)
            cat['q_ref'] = np.maximum(cat['moq'], np.round(Sp['q_ref_days'] * u))
            self._c0(c)
            # s8 rivals: pass-through exponents (closed form, block A) and the price floor
            self._rival_rules(c)
            # params
            Pc.update(alpha=mk.alpha.copy(), delta=mk.delta.copy(), E=mk.E_target.copy(), items=ia.copy(),
                      P=mk.P.copy(), pbar=mk.pbar.copy(), shop=mk.shop.copy(), state={k: v.copy() for k, v in mk.st.items()},
                      sigma=mk.sigma, sigma_b=mk.sigma_b, level=mk.level, abar=mk.abar, beta_r=mk.beta_r, beta_n=mk.beta_n,
                      beta_len=mk.beta_len, beta_d=mk.beta_d, beta_deal=mk.beta_deal, lambda_loss=mk.lambda_loss,
                      rho_ref=mk.rho_ref, theta_ref=mk.theta_ref.copy(), wbuy=mk.wbuy.copy(), vr=mk.vr, q_us=mk.q_us,
                      a_org=T['cat'][c]['a_org'], L_c=T['cat'][c]['L_c'], a_seg=mk.a.copy(), w_seg=mk.w_new.copy(),
                      a_rival=mk.a_rival.copy(), acq_per_day=mk.acq * mk.M, n0=I['n0'], q_rev=I['q_rev'],
                      f_deal=I['f_deal'], d_min=I['d_min'], d_ref=Sp['d_ref'], wholesaler=self._wholesaler(c, ci))
            # diagnostics measured, not solved
            Dc['elasticity'] = self._elasticity_report(c)
            Dc['gruen'] = self._gruen(mk, detail=True)
            Dc['conversion'] = dict(target=mk.conv_target, achieved=float(g['conv']))
            Dc['stockout_sigma'] = dict(sigma=mk.sigma, sigma_b=mk.sigma_b, constraint_ok=bool(0 <= mk.sigma <= mk.sigma_b))
            Dc['takeover'] = dict(units_per_day_ours=float(mk.units[:mk.Jo].sum()), aov=float(g['q'][:mk.Jo] @ mk.P[:mk.Jo] / g['q'][:mk.Jo].sum()),
                                  contribution_margin=float(g['q'][:mk.Jo] @ cat['pi'][ia][:mk.Jo] / (g['q'][:mk.Jo] @ mk.P[:mk.Jo])),
                                  our_share_of_category_units=float(g['q'][:mk.Jo].sum() / g['q'].sum()),
                                  item_units_p10_50_90=np.percentile(mk.units[:mk.Jo], (10, 50, 90)).tolist(),
                                  top_item_share=float(mk.units[:mk.Jo].max() / mk.units[:mk.Jo].sum()))
            self.customers[c] = self._customer_base(c, ci)
        D['converged_by_solve'] = self._conv_flags()
        D['converged'] = D['converged'] and all(D['converged_by_solve'].values())
        self.params['M'] = {c: self.params['cat'][c]['M'] for c in CATS}
        self.season = {c: daily_from_monthly(I['month_index'][c]) * peak_norm(I['peak_days']) for c in CATS}

    def _conv_flags(self):
        out = {}
        for c in CATS:
            Dc = self.diag['cat'][c]
            B = Dc['B']
            out['%s:alpha' % c] = bool(B['inner_after_betas'][0])
            out['%s:sigmas' % c] = bool(B['sigmas']['converged'])
            for k in ('beta_r', 'beta_n', 'beta_len'):
                out['%s:%s' % (c, k)] = bool(B['betas'][k]['converged'])
            out['%s:beta_deal' % c] = bool(B['deal']['converged'])
            out['%s:lambda_loss' % c] = bool(B['loss']['converged'])
            out['%s:a_rate' % c] = bool(Dc['a_rate']['converged'])
            out['%s:ads' % c] = bool(Dc['ads']['converged'])
        out['BCD_loop'] = bool(self.diag['converged_BCD'])
        return out

    def _elasticity_report(self, c):
        mk = self.cat[c]
        Jo = mk.Jo
        w = mk.units[:Jo]
        out = dict(target_shop=float(w @ mk.E_target[:Jo] / w.sum()))
        for nm, h, side in (('fd1_both', 0.01, 'both'), ('up10', 0.10, 'up'), ('down10', 0.10, 'down'), ('up1', 0.01, 'up'), ('down1', 0.01, 'down')):
            Es, Ej = self.shop_elasticity(c, 0, h, side, items=True)
            out[nm] = dict(shop=Es, shop_over_target=Es / out['target_shop'],
                           item_ratio_p5_50_95=np.percentile(Ej / mk.E_target[:Jo], (5, 50, 95)).tolist(),
                           share_items_within_10pct=float((np.abs(Ej / mk.E_target[:Jo] - 1) <= 0.10).mean()))
        out['up_over_down_10'] = out['up10']['shop'] / out['down10']['shop']
        E = mk._E
        riv = mk.shop > 0
        out['rival_items_max_rel_err'] = float(np.abs(E[riv] / mk.E_target[riv] - 1).max())
        out['our_items_max_rel_err'] = float(np.abs(E[:Jo] / mk.E_target[:Jo] - 1).max())
        # small-seller benchmarks: new vs returning
        out['returning_share_of_units'] = float(self.diag['cat'][c]['M']['repeat_share_of_units'])
        return out

    def _rival_rules(self, c):
        """s8 closed forms: rho_a, rho_k per item from the pass-through target on the constant-dollar-margin
        benchmark of a +20-point tariff; price floor (F + den cost) / keep (1 + mmin); algorithmic anchor0 = P0"""
        I, Sp, T = self.inv, self.spec, self.targets
        cat = self.catalogue[c]
        keep, den = cat['keep'], cat['den']
        fob_land = np.maximum(cat['c_D'] - cat['freight_unit_2023'] - Sp['K_A'] / cat['q_ref'], 0.0)
        dcost = Sp['shock_tariff'] * fob_land / (1 + cat['duty_2023'])
        x = dcost / cat['c_D']
        bench = den * dcost / (keep * cat['P'])
        tgt = T['passthrough'] * bench
        h = cat['shops']['hazard'][cat['shop']]
        p_rep = 1 - (1 - h) ** max(365 - I['cost_lag'], 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            cat['rho_a'] = np.where(x > 0, np.log1p(tgt) / np.log1p(x), 0.0)
            cat['rho_k'] = np.where(x > 0, np.log1p(np.minimum(tgt / p_rep, 10)) / np.log1p(x), 0.0)
        cat['cost_rise_20pt'] = x
        cat['passthrough_bench'] = bench
        cat['price_floor'] = (cat['F'] + den * cat['c_D']) / keep * (1 + I['mmin'])
        cat['anchor0'] = cat['P'].copy()
        cat['rival_promo_depth_c'] = Sp['rival_promo_depth'][c]

    def _wholesaler(self, c, ci):
        """s9.2 category-level wholesaler parameters (draws inside the stated ranges)"""
        Sp = self.spec
        r = np.random.default_rng([self.seed, 90, ci])
        lag = r.uniform(*Sp['lag_W_weeks'][c]) * 7.0
        out = dict(kW=Sp['kW'][c], mu_floor=Sp['mu_floor'][c], mu_max=Sp['mu_max'][c], delta=r.uniform(*Sp['delta_W']),
                   s=r.uniform(*Sp['s_W']), lag_days=lag, lag_down_days=lag * Sp['lag_down_mult'],
                   instock=float(np.clip(r.normal(Sp['instock_mode'], self.inv['instock_draw_sd'][0]), *Sp['instock'])),
                   instock_shock=float(np.clip(r.normal(Sp['instock_shock_mode'], self.inv['instock_draw_sd'][1]), *Sp['instock_shock'])),
                   oos_weeks_mean=r.uniform(*Sp['oos_weeks']), lead_days=(Sp['lead_B'], Sp['lead_B_mode']),
                   card_fee=Sp['card_fee_W'], free_ship=Sp['free_ship_W'], restock_fee=Sp['restock_fee'], credit=Sp['credit_W'])
        if c == 'toys':
            out.update(first_order_min=Sp['toys_first_moq'], order_min=r.uniform(*Sp['toys_later_moq']),
                       q4_instock_drop=r.uniform(*Sp['toys_q4_drop']))
        elif c == 'accessories':
            out.update(first_order_min=None, order_min=r.uniform(*Sp['acc_moq']))
        else:
            out.update(first_order_min=None, order_min=0.0, small_order=Sp['apparel_small_order'])
        return out

    def _customer_base(self, c, ci):
        """s7: the 5-year pre-simulated base at constant acquisition, alive at takeover (sampled draws)"""
        Sp, T, I = self.spec, self.targets, self.inv
        mk, Pc = self.cat[c], self.params['cat'][c]
        H = Sp['hist_years'] * 365.0
        A = mk.acq * mk.M
        n = int(round(A * H))
        b = self._pool(c, n)
        al = b['alive']
        k = int(al.sum())
        seg = np.minimum(np.searchsorted(np.cumsum(mk.wbuy), b['u_seg'][al], side='right'), mk.T - 1)
        reg = np.minimum(np.searchsorted(np.cumsum(self.w_reg), b['u_reg'][al], side='right'), len(self.w_reg) - 1)
        out = dict(lam=b['lam'][al], p=b['p'][al], seg=seg, reg=reg, age=b['age'][al], n_repeats=b['n_rep'][al], n_acquired=n,
                   id=np.arange(k, dtype=np.int64), lam_unit='purchases per week at the takeover state (occasions at twice the rate)')
        ach = float(out['lam'].sum() / 7.0)
        used = mk.rho_rep * A
        self.diag['cat'][c]['customer_base'] = dict(acquired_5y=n, alive=k, expected_alive=mk.alive_per_acq * A,
                                                    purchase_rate_per_day=ach, rate_used_in_calibration=used,
                                                    rate_analytic_expectation=mk.rho_rep_expected * A,
                                                    ratio_base_over_calibration=ach / used if used > 0 else float('nan'),
                                                    ratio_sampled_over_expected=ach / (mk.rho_rep_expected * A),
                                                    segment_mix=np.bincount(seg, minlength=mk.T) / max(k, 1), wbuy=mk.wbuy.copy())
        return out

    # =================================================================================================
    # public noise-free interface
    # =================================================================================================
    def expected_shares(self, c, P=None, avail=None, state=None, extra=None, q_us=None, dreg=None):
        """Noise-free expected choice probabilities in category c, over the consideration-set mixture, the 3 alpha
        segments, new shoppers and our returning customers' purchase occasions (s7 acceptance rule), regions optional.
          P      total prices (item price + ship fee) of the active items [n]; default takeover prices
          avail  [n] availability mask (stockouts); for the returning customers' intended choice use avail=None
          state  dict overriding nrev, rating, d_eff, len (arrays over the active items)
          extra  [n] utility shift (deal flag, loss term, xi)
          dreg   [R] utility shift of our items by region (promise differences); then types = segments x regions
        Returns dict: q (expected units per day of every active item = M x per-new-shopper probabilities, with
        returning purchases on our items), q_new, q_ret, conv (Pr a new category shopper buys), theta [T] and acc [T]
        (returning acceptance), per_new_shopper (q / M)."""
        mk = self.cat[c]
        l1, l2 = 1 - mk.sigma, 1 - mk.sigma_b
        st = dict(mk.st)
        if state:
            st.update(state)
        v = self._util(mk, P=None if P is None else np.asarray(P, float), st=st, extra=extra)
        q_us = mk.q_us if q_us is None else float(q_us)
        if dreg is None:
            r = mk.nl(v, l1, l2, avail)
            g = mk.agg(r, q_us, mk.vr, mk.wbuy, mk.theta_ref)
        else:
            dreg = np.asarray(dreg, float)
            R = len(dreg)
            vv = np.repeat(v[:, None, :], R, axis=1)
            vv[:, :, :mk.Jo] += dreg[None, :, None]
            r = mk.nl(vv.reshape(mk.T * R, mk.n), l1, l2, avail)
            wn = (mk.w_new[:, None] * self.w_reg[None, :]).ravel()
            wb = (mk.wbuy[:, None] * self.w_reg[None, :]).ravel()
            th = np.repeat(mk.theta_ref, R)
            new = q_us * r['new_in'] + (1 - q_us) * r['new_out']
            acc = np.minimum(1.0, r['theta'] / (SPEC['occ_mult'] * th))
            qn = wn @ new
            qr = mk.vr * (wb @ (acc[:, None] * r['w_us']))
            q = qn.copy()
            q[:mk.Jo] += qr
            g = dict(q=q, qn=qn, qr=qr, conv=float(wn @ (q_us * r['pb_in'] + (1 - q_us) * r['pb_out'])), acc=acc)
        M = getattr(mk, 'M', 1.0)
        return dict(q=M * g['q'], q_new=M * g['qn'], q_ret=M * g['qr'], conv=float(g['conv']), theta=r['theta'], acc=g['acc'],
                    per_new_shopper=g['q'], M=M, V=mk.vr * M)

    def shop_elasticity(self, c, shop=0, step=0.01, side='both', items=False):
        """elasticity of a shop's total units to a common proportional move of all its prices (s3 'shop-wide' concept):
        side 'both' symmetric log difference, 'up' = -ln(Q(1+h)/Q)/ln(1+h), 'down' = -ln(Q(1-h)/Q)/ln(1-h)"""
        mk = self.cat[c]
        m = mk.masks[shop]
        P0 = mk.P.copy()

        def Q(scale):
            P = P0.copy()
            P[m] *= scale
            q = self.expected_shares(c, P=P)['q']
            return q[m]
        q0 = Q(1.0)
        if side == 'both':
            qp, qm = Q(1 + step), Q(1 - step)
            den = math.log(1 + step) - math.log(1 - step)
            Es, Ej = -(math.log(qp.sum()) - math.log(qm.sum())) / den, -(np.log(qp) - np.log(qm)) / den
        elif side == 'up':
            qp = Q(1 + step)
            Es, Ej = -math.log(qp.sum() / q0.sum()) / math.log(1 + step), -np.log(qp / q0) / math.log(1 + step)
        else:
            qm = Q(1 - step)
            Es, Ej = -math.log(qm.sum() / q0.sum()) / math.log(1 - step), -np.log(qm / q0) / math.log(1 - step)
        return (float(Es), Ej) if items else float(Es)

    def summary(self):
        """compact achieved-vs-target report (JSON-friendly) used by the smoke test"""
        D, T, P = self.diag, self.targets, self.params
        out = dict(seed=self.seed, seconds=round(D['timing'].get('total', float('nan')), 2), converged=bool(D['converged']),
                   discarded=bool(D['discarded']), rounds=len(D['rounds']), max_rel_err=D['rounds'][-1]['max_rel_err'] if D['rounds'] else None,
                   ad_feasible=bool(D.get('ad_feasible')), ad_draws_rejected=int(D.get('ad_discards', {}).get('draws_rejected', 0)),
                   ad_discard_causes={k: v for k, v in D.get('ad_discards', {}).items() if k != 'draws_rejected'},
                   kappa_cpc=(T['kappa_cpc'], T['kappa_cpc_used']), u_ad=(T['u_ad'], T['u_ad_used']), e_LR_target=T['e_LR'],
                   pi_cb_refuse=P['pi_cb_refuse'], cat_share=list(T['cat_share']), flags=list(D['flags']), cat={})
        for c in CATS:
            Dc, Pc, Tc, cat = D['cat'][c], P['cat'][c], T['cat'][c], self.catalogue[c]
            o = cat['shop'] == 0
            el = Dc['elasticity']
            B = Dc['B']
            a = Dc['ads']
            out['cat'][c] = dict(
                n_ours=int(o.sum()), n_rival_shops=int(Tc['n_rivals']), n_rival_items=int((cat['active'] & ~o).sum()),
                screen_first_pass=Dc['screen']['first_draw_passed'], b_Wc_draws=Dc['screen']['b_Wc_draws'],
                restarts=Dc['screen']['category_restarts'], gm_ours=Dc['screen']['gm'],
                counters={k: v for k, v in Dc['counters'].items() if v},
                E_target_shop=el['target_shop'], E_fd1=el['fd1_both']['shop'], E_up10=el['up10']['shop'], E_down10=el['down10']['shop'],
                E_up1=el['up1']['shop'], E_down1=el['down1']['shop'], up_over_down_10=el['up_over_down_10'],
                E_items_max_rel_err_ours=el['our_items_max_rel_err'], E_items_max_rel_err_rivals=el['rival_items_max_rel_err'],
                E_items_within10_up10=el['up10']['share_items_within_10pct'], E_items_within10_down10=el['down10']['share_items_within_10pct'],
                conv_target=Dc['conversion']['target'], conv=Dc['conversion']['achieved'],
                gruen=(Dc['gruen']['own'], Dc['gruen']['rival'], Dc['gruen']['none_or_wait']), gruen_note=B['sigmas']['note'],
                gruen_both_met=bool(B['sigmas'].get('both_met')), gruen_method=B['sigmas'].get('method'),
                dip_at_cap_mean_alpha=B['loss'].get('dip_at_cap_mean_alpha'),
                gruen_new=Dc['gruen']['new'], gruen_returning=Dc['gruen']['returning'],
                sigma=Pc['sigma'], sigma_b=Pc['sigma_b'],
                beta_r=Pc['beta_r'], beta_n=Pc['beta_n'], beta_len=Pc['beta_len'], beta_deal=Pc['beta_deal'],
                promo_dummy=B['deal']['dummy_achieved'], promo_lift=B['deal']['achieved_lift'], lift_price_only=B['deal']['lift_price_only'],
                lambda_loss=Pc['lambda_loss'], dip=B['loss']['achieved_dip'], dip_target=Tc['dip'], dip_note=B['loss']['note'],
                lam_cap=B['loss']['cap'], a_rate=Pc['a_rate'], repeat52=Tc['repeat52'],
                returning_share_units=el['returning_share_of_units'],
                cpc_ref=Pc.get('cpc_ref'), ad_share=Pc.get('share'), bid0=Pc.get('bid0'), a_max=Pc.get('a_max'), psi=Pc.get('psi'),
                a_aw0=Pc.get('a_aw0'), a_paid0=Pc.get('a_paid0'), q_us=Pc['q_us'], a_org=Tc['a_org'], e_LR=a.get('e_LR_achieved'),
                e_LR_direct=a.get('e_LR_direct'), V2=a.get('V2'), c1=a.get('c1'),
                M=Pc['M'], revenue_target=Tc['revenue'], revenue=Dc['M']['achieved_revenue'], aov=Dc['takeover']['aov'],
                contribution_margin=Dc['takeover']['contribution_margin'], units_day=Dc['takeover']['units_per_day_ours'],
                top_item_share=Dc['takeover']['top_item_share'], item_units_p10_50_90=Dc['takeover']['item_units_p10_50_90'],
                our_share_of_category_units=Dc['takeover']['our_share_of_category_units'],
                customers_alive=Dc['customer_base']['alive'], base_rate_ratio_sampled_over_expected=Dc['customer_base']['ratio_sampled_over_expected'],
                rho0=Pc['rho0'], u_nr_model=Dc['rho0']['u_nr_model_implied'])
        return out

    def items_table(self, c, shop=None):
        """list of dicts, one per item of category c (optionally one shop)"""
        cat = self.catalogue[c]
        keys = ('shop', 'sub', 'tid', 'name', 'hts', 'duty_2023', 'duty_now', 'channel', 'p', 'ship', 'P', 'weight_lb', 'vol_in3',
                'bill', 'F', 'L', 'm', 'gm_sku', 'r', 'f', 'c_D', 'W', 'c0', 'q_ref', 'moq', 'E', 'alpha', 'delta', 'quality',
                'units_day', 'nrev365', 'rating_eff', 'case_pack', 'active')
        out = []
        for j in range(cat['n']):
            if shop is not None and cat['shop'][j] != shop:
                continue
            out.append({k: (cat[k][j] if not isinstance(cat[k], list) else cat[k][j]) for k in keys if k in cat})
        return out


# =====================================================================================================
# module-level API
# =====================================================================================================
def make_world(seed, overrides=None):
    """Draw targets, generate the catalogue (block A), solve blocks B-D, build the takeover state.  See World."""
    return World(seed, overrides)


def split_costs(world, f):
    """s9.2 ratio-form split of m_j into c_D and W for given f (fraction bought from the wholesaler):
    f scalar, or {category: array over our items}, or array over all our items (categories in CATS order).
    Direct-only items keep f = 0.  Updates world.catalogue[c] columns f, c_D, W, c0 and returns them for our items."""
    out = {}
    pos = 0
    for c in CATS:
        cat = world.catalogue[c]
        o = cat['shop'] == 0
        no = int(o.sum())
        full = np.zeros(cat['n'])
        if isinstance(f, dict):
            if c in f:
                full[o] = np.asarray(f[c], float)
        elif np.ndim(f) == 0:
            full[o] = float(f)
        else:
            full[o] = np.asarray(f, float)[pos:pos + no]
        pos += no
        world._split(c, full)
        out[c] = dict(f=cat['f'][o].copy(), c_D=cat['c_D'][o].copy(), W=cat['W'][o].copy(), c0=cat['c0'][o].copy())
    return out


def set_m_Wc(world, c, m_Wc, resolve=False):
    """s11.1 step 7 with a long-run correction m_Wc (block E): E_j = L_j exp(m_Wc + e_Wc + e_j), same e_j candidates.
    The demand system keeps the old alpha until world.resolve() is called (resolve=True does it here)."""
    world.targets['cat'][c]['m_Wc'] = float(m_Wc)
    world._set_E(c)
    world.cat[c].E_target = world.catalogue[c]['E'][world._ia[c]].copy()
    if resolve:
        world.resolve()
    return world.catalogue[c]['E']


def new_product(world, c, tid=None, seed=0, n_try=200):
    """s13: a launch drawn from a reserve template by the same s11.1 rule (price within the subcategory and the band,
    weight, density, F, L_j with the world's L_c, cost screen, E_j).  alpha, delta, q are left to the simulator."""
    cat = world.catalogue[c]
    rng = np.random.default_rng([world.seed, 500, CAT_ID[c], seed])
    if tid is None:
        pool = [t for s in cat['reserve'] for t in cat['reserve'][s]]
        tid = pool[int(rng.integers(len(pool)))]
    t = TEMPLATE_BY_ID[tid]
    s = t['sub']
    Tc = world.targets['cat'][c]
    cnt = {}
    for _ in range(n_try):
        _, _, p = world._new_slot(c, None, rng, cnt, keep_sub=s)
        a = world._attrs(c, s, p, rng)
        L, m = world._cost(c, p, a, Tc['L_c'])
        if world._sku_fail(c, p, m, a['vol_in3'], t['duty_2023']) is None:
            break
    lo, hi = world.spec['opt_mult']
    for _ in range(64):
        E = max(world.spec['E_floor'], L * math.exp(Tc['m_Wc'] + Tc['e_Wc'] + rng.normal(0, world.spec['sd_ej'])))
        if lo <= 1 - 1 / L + 1 / E <= hi:
            break
    P = p + a['ship']
    rr = float(np.clip(p * world.spec['kW'][c] * math.exp(rng.normal(0, world.spec['sd_eps_W'])) / m,
                       1 + world.spec['mu_floor'][c], 1 + world.spec['mu_max'][c]))
    return dict(tid=tid, sub=s, name='%s %s' % (world.inv['size_words'][c][int(np.searchsorted(SIZE_TERCILES[s], a['w']))], t['base_name']),
                hts=t['hts'], duty_2023=t['duty_2023'], channel=t['channel'], p=p, ship=a['ship'], P=P, pbar=P,
                weight_lb=a['w'], vol_in3=a['vol_in3'], F=a['F'], L=L, m=m, E=E, r=rr, c_D=m, W=rr * m if t['channel'] == 'AB' else float('nan'),
                screen_redraws=cnt)



# #####################################################################################################
# BUILDER 2: the daily simulator (s12 tick order), policies, block E (s11.3) and the world bank.
# Carried over from sim_v02.Sim (audited): the ledger primitives and mandatory / optional payment logic, FIFO lots,
# the factory PO state machine with ISO 2859 inspection, per-shopper hash streams keyed by (seed, run, day, shopper,
# purpose), the s4 conditional re-choice (_rechoice) and the wait queue, the delivery / return / review / chargeback
# event chain, the GSP auction draw with per-shopper budget throttling and the liquidation-equity formula.
# Changed to v0.4: three categories and ~100 own products, rival shops with full assortments, two supply channels,
# the v0.4 ledger rows, the s10 bankruptcy / suspension / score rules, the processor rule, purchase occasions, lapse.
# #####################################################################################################
import copy
import pickle

SIM_SPEC = dict(
    L_prod_median=42.0, L_door=51.0, L_inland=(3, 7), air_mult=13.0, air_days=(5, 10),        # s9.1
    rework_days=14, deposit=0.30, balance_due_days=7, balance_cancel_days=30, supplier_ban_days=180,   # s9.1
    settle_bdays=2,                                                                          # s6
    overdue_monthly=0.015, suspend_days=7, bankrupt_window=60, bankrupt_days=30,              # s10
    cb_hold_rate=0.01, reserve_share=0.10, reserve_days=90, cb_close_rate=0.02,               # s6 processor rule
    T_range=(640, 820),                                                                      # s10
    review_days=28, alpha_A_range=(0.6, 1.0), z_A=1.0, z_B=2.0,                               # s9.3
    alldirect_z_range=(-0.5, 3.0), allwholesale_z_range=(0.0, 5.0),                          # s14
    twin_price_step=0.05, twin_leniency_step=0.25, E_rounds=3, fte_days=730,                 # s11.3 block E, s10
    fte_full_time=float(sum(SPEC['wages_hourly']) * SPEC['hours']),                          # s10: 5 seats = $358k / yr
    cancel_late_days=10,                                                                     # s6 seller cancellation
)

SIM_INVENTED = dict(
    hist_days_obs=90,              # days of pre-takeover sales history shown to policies (from the prehistory run)
    inspect_fee=50.0,              # the part of K_A ($150 per factory order) that is the inspection fee; the other $100 is
                                   # customs / drayage / documents paid at customs (s9.3 lists inspection inside K_A)
    sd_Lprod=0.21, reliability=0.78, e_sd=(3.0, 10.0), ocean_2019_feu=1500.0,     # v02
    wait_max_days=60, k_speed=0.03,                                               # v02
    bill_cycle=dict(threepl=14, ads=7, wages=14, interest=30),                    # v02
    cash_buffer_days=30,                                                          # v02 sweep of the credit line
    W_zone=5, W_parcel_lb=50.0,    # wholesaler shipments below the free-freight threshold: zone 5 parcels of <= 50 lb
    W_lead_tri=(2, 3, 5),          # wholesaler lead time when in stock: triangular(2, 3, 5) days (spec: 2-5, mode 3)
    W_credit_window=90,            # credit limit = 1.5 x monthly average purchases over the trailing 90 days
    W_receivable_days=30,          # a receivable not used against a payable is refunded 30 days after the return
    W_card_on_prepay=True,         # prepaid orders (before net 30) are paid by card (+3%); net-30 invoices by transfer
    W_unfilled='cancel',           # lines that are out of stock at the wholesaler are not backordered (partial shipment)
    W_shock_freight_mult=1.5,      # ocean-freight shock state: freight path above 1.5 x the base-year rate
    fc_window=56, fc_min_instock=14, fc_prior_days=7.0, fc_level_err=0.15,       # baseline forecast (s9.3 F, sigma)
    lead_A_prior=100.0, lead_B_prior=3.0, lead_obs=8,                            # rolling-median lead times
    alpha_A=0.8,                   # s9.3 alpha in [0.6, 1.0]; frozen (tune_policies on prior worlds can change it)
    alldirect_z=1.0, allwholesale_z=2.0,         # s14 comparators' safety factors (tune_policies)
    review_stagger=True,           # each SKU has its own 28-day review day (global SKU index mod 28)
    prehistory_days=730, cold_cover_A=130, cold_cover_B=14, run_seed_hist=-1,
    occ_cap=50,                    # numerical guard: purchase occasions per customer per day
    k_N_public=20.0,               # dispersion used by the baseline forecast's sigma (= k_N, a prior constant)
    ws_init_instock='stationary',
    store_closed_rule='no_sales',  # 3PL suspended or processor account closed: our shop takes no orders
)
for _k, _v in SIM_INVENTED.items():
    INVENTED.setdefault(_k, _v)

TAKEOVER_DAYS = SPEC['takeover_days']
# frozen policy parameters (s9.3: alpha and the two safety factors; s14: the comparators' safety factors), chosen by
# simulation on prior worlds (tune_v04_policies.py, seeds 901-903) and stored in v04_policy_params.json
POLICY_PARAMS_FILE = os.path.join(HERE, 'v04_policy_params.json')
POLICY_PARAMS = dict(baseline=dict(alpha_A=INVENTED['alpha_A'], z_A=SIM_SPEC['z_A'], z_B=SIM_SPEC['z_B']),
                     all_A=dict(z_A=INVENTED['alldirect_z']), all_B=dict(z_B=INVENTED['allwholesale_z']),
                     source='defaults: spec 9.3 values z_A = 1, z_B = 2, alpha = 0.8 (not tuned)')
if os.path.exists(POLICY_PARAMS_FILE):
    _pp = json.load(open(POLICY_PARAMS_FILE))
    for _m in ('baseline', 'all_A', 'all_B'):
        POLICY_PARAMS[_m].update(_pp['chosen'].get(_m, {}))
    POLICY_PARAMS['source'] = _pp.get('source', POLICY_PARAMS_FILE)
_OFF = 100000                       # day offset for seeds (days can be negative in the prehistory)
_ZSPAN = (-2000, 4000)              # fixed span of the AR(1) paths so that day t never depends on the run length
WORLD_DIR = os.path.join(HERE, 'worlds_v04')
OOS_BUCKET_DAYS = 30                       # t5 F10: s4 13-month out-of-stock window = 13 complete 30-day buckets
OOS_NB = int(round(SPEC['oos_window_days'] / OOS_BUCKET_DAYS)) + 1          # + the current one (14 buckets)


def _rs(x):
    return int(x) & 0xFFFFFFFF


def _lfilter_ar1(phi, e):
    """z[i] = phi z[i-1] + e[i], z[0] = e[0] (pure Python: importing scipy.signal costs ~2 s per process)"""
    z = np.empty(len(e))
    acc = 0.0
    for i, x in enumerate(e.tolist()):
        acc = phi * acc + x
        z[i] = acc
    return z


def _wmedian(x, w):
    """weighted median of x with weights w (w >= 0)"""
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    if cw[-1] <= 0:
        return float(np.median(x))
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


# =====================================================================================================
# s11.5 exogenous paths (constant base-year levels; shocks only from Sim options; see NOT_IMPLEMENTED)
# =====================================================================================================
PATH_SERIES = ('cpi', 'X', 'fob', 'freight', 'tariff', 'L_door', 'reliability', 'air_index', 'cpc_index', 'pi_late',
               'ocean_shock', 'demand', 'instock')


class Paths:
    """Daily exogenous series over absolute days [d0, d1).  Base: CPI = X = FOB index = cpc_index = 1, freight =
    2023 $/FEU, tariff adder 0 (2023 base: MFN + 301 lists), L_door 51 days, pi_late 0.08 (0.15 Nov-Dec), postage table
    2023-07-09 with the dim divisor 166.  Z[c] is AR(1) (s1), drawn once per world on a fixed span; the daily common
    shock gamma[c] is drawn per run seed (in Sim._init_draws).  shocks: [{'series', 'day', 'end', 'mult' | 'add' | 'value', 'cat'}]."""

    def __init__(self, world, run_seed, d0, d1, shocks=(), postage_schedule=None):
        I = dict(INVENTED)
        I.update(world.inv)
        self.d0, self.d1 = int(d0), int(d1)
        days = np.arange(self.d0, self.d1)
        n = len(days)
        self.days = days
        self.doy = days % 365
        self.weekday = (I['weekday0'] + days) % 7
        base = dict(cpi=1.0, X=1.0, fob=1.0, freight=I['freight_feu_2023'], tariff=0.0, L_door=SIM_SPEC['L_door'],
                    reliability=I['reliability'], air_index=1.0, cpc_index=1.0, ocean_shock=0.0)
        self.s = {k: np.full(n, float(v)) for k, v in base.items()}
        self.s['pi_late'] = np.where(self.doy >= 304, I['pi_late_peak'], I['pi_late']).astype(float)
        self.cat = {c: dict(tariff=np.zeros(n), demand=np.ones(n), instock=np.full(n, np.nan)) for c in CATS}
        for ci, c in enumerate(CATS):
            # Z[c] is a category-level property of the world (s11.2), the same path in every run of the world
            rng = np.random.default_rng([world.seed, 12, ci])
            e = I['sigma_Z'] * rng.standard_normal(_ZSPAN[1] - _ZSPAN[0])
            z = _lfilter_ar1(I['phi_Z'], e)
            a, b = self.d0 - _ZSPAN[0], self.d1 - _ZSPAN[0]
            if a < 0 or b > len(z):
                raise ValueError('run outside the fixed path span')
            self.cat[c]['Z'] = np.exp(z[a:b])
        for sh in (shocks or []):
            nm = sh['series']
            a = max(int(sh['day']) - self.d0, 0)
            b = n if sh.get('end') is None else max(min(int(sh['end']) - self.d0, n), 0)
            if a >= n or b <= a:
                continue
            cats = [sh['cat']] if sh.get('cat') else list(CATS)
            if nm in ('tariff', 'demand', 'instock'):
                for c in cats:
                    arr = self.cat[c][nm]
                    if 'value' in sh:
                        arr[a:b] = sh['value']
                    if 'mult' in sh:
                        arr[a:b] *= sh['mult']
                    if 'add' in sh:
                        arr[a:b] += sh['add']
            elif nm in self.s:
                arr = self.s[nm]
                if 'value' in sh:
                    arr[a:b] = sh['value']
                if 'mult' in sh:
                    arr[a:b] *= sh['mult']
                if 'add' in sh:
                    arr[a:b] += sh['add']
            elif nm != 'postage':
                raise ValueError('unknown shock series %r' % nm)
        self.ocean = (self.s['ocean_shock'] > 0) | (self.s['freight'] > I['W_shock_freight_mult'] * base['freight'])
        sched = postage_schedule or [(-10 ** 7, SPEC['postage_list'], SPEC['dim_divisor'])]
        self.postage_schedule = sorted([(int(d), k, float(v)) for d, k, v in sched])

    def ix(self, t):
        return min(max(int(t) - self.d0, 0), len(self.days) - 1)

    def table_at(self, t):
        k = 0
        for i, (d, _, _) in enumerate(self.postage_schedule):
            if t >= d:
                k = i
        return k


class _Market:
    """active-shop structure of one category for the nested logit: catalogue indices of the active items (our shop
    first, then the active rival shops in catalogue order), shop starts, rival consideration subsets 2^K."""

    def __init__(self, cat, active_shops):
        shops = np.flatnonzero(active_shops)
        assert shops[0] == 0
        self.shops = shops
        idx = np.concatenate([np.flatnonzero(cat['shop'] == s) for s in shops])
        self.idx = idx
        self.n = len(idx)
        cnt = np.array([int((cat['shop'] == s).sum()) for s in shops])
        self.Jo = int(cnt[0])
        self.K = len(shops) - 1
        self.shop_start = np.r_[0, np.cumsum(cnt)[:-1]]
        self.shop_local = np.repeat(np.arange(len(shops)), cnt)
        a = np.asarray(cat['shops']['a_rival'], float)[shops[1:]]
        self.a_rival = a
        K = self.K
        Bm = ((np.arange(2 ** K)[:, None] >> np.arange(K)[None, :]) & 1).astype(np.float64)
        self.Bm, self.BmT = Bm, Bm.T.copy()
        self.piR = np.prod(np.where(Bm > 0, a[None, :], 1 - a[None, :]), axis=1)
        self.cum_piR = np.cumsum(self.piR)
        self.cum_piR[-1] = 1.0


# =====================================================================================================
# the daily simulator
# =====================================================================================================
DEFAULT_OPTIONS = dict(
    takeover=True,            # True: T drawn in [640, 820] (or fixed_T); policy acts on days 0..T-1, the frozen baseline
                              # runs days T..T+181 with full state, score = liquidation equity at the end of day T+181.
                              # False: run exactly horizon_days days with the policy; score = liquidation equity at the end.
    fixed_T=None,             # int: fixed T (days after the start) instead of the random draw
    start_day=0,              # absolute first day (the prehistory runs days -730..-1)
    ads_off=False,            # all bids forced to 0 (the awareness stock still decays from G0)
    unlimited_stock=False,    # stock never binds; units are bought at today's replacement cost when shipped; no POs
    no_rival_reaction=False,  # rival prices frozen (no repricing, no promotions, no entry or exit)
    tariff_step=None,         # (day, add): tariff adder on every HTS rises by `add` from that day (0.20 = +20 points)
    cost_step=None,           # (day, mult): FOB price index multiplied by `mult` from that day (us and rivals)
    shocks=None,              # [{'series': one of PATH_SERIES, 'day', 'end', 'mult' | 'add' | 'value', 'cat'}]
    postage_schedule=None,    # [(day, USPS list key, dim divisor)]; default the 2023-07-09 list with divisor 166 throughout
    scripted=None,            # [(day, actions)]: actions applied at T0 of that day on top of the policy's
    cold_start=False,         # ignore world.takeover (prehistory snapshot) and start from a cold stock (no pipeline)
    unconstrained_cash=False, # optional payments always succeed (used by the prehistory run only)
    no_bankruptcy=False,      # never stop on the s10 bankruptcy rule (prehistory only)
    do_nothing_liq=None,      # raw liquidation equity of the do-nothing run (s10 bankruptcy score); computed if None
    compute_do_nothing=True,  # run the do-nothing twin when this run goes bankrupt (False for the twin itself)
    record_liq_daily=True,    # liquidation equity every day (else only on scoring days)
    baseline_factory=None,    # policy class used as the frozen baseline from T (default BaselinePolicy)
    snapshot_at_end=False,    # keep the state needed for world.takeover (prehistory)
    cash0=None,               # opening cash (default 8% of the revenue target)
    check_ledger=True,
    # t5 demonstration options for proposed spec changes (opt-in; the defaults are the spec v0.4 rules)
    throttle_expected=False,  # ADS-2: budget throttle min(1, budget / expected spend at the day's EXPECTED search volume)
    z_neutral=False,          # SEAS-1 / DRIFT-1: demand without the AR(1) market path Z (Z = 1)
    takeover_total=False,     # firmred F1: from T the total price is P-bar exactly; ship fee = min(last, P-bar - 0.01)
)
ACCTS_A = ('bank', 'processor', 'reserve', 'prepaid_supplier', 'receivable_W', 'inv_transit', 'inv_onhand')
ACCTS_L = ('ap', 'accrued', 'deferred_rev', 'tax_payable', 'loan')
PNL = ('revenue', 'sales_returns', 'cogs', 'payment_fees', 'fulfilment', 'storage', 'ads', 'wages', 'interest',
       'chargebacks', 'deposit_loss', 'restock_fees', 'other')
PNL_CAT = ('revenue', 'sales_returns', 'cogs', 'payment_fees', 'fulfilment', 'storage', 'ads', 'chargebacks',
           'deposit_loss', 'restock_fees', 'other')


_CREDITOR = dict(threepl='threepl', ads='ads', other='other', wages='payroll', interest='bank',
                 **{'W_' + _c: 'W_' + _c for _c in CATS})


def _auc_draw(auc, st, h, cidx, u_c):
    """Auction.sample split in two: slot for every participant, the price per click only for those who click (same
    hash bits, so identical numbers); returns (shown mask, click mask, cpc of the clicks)"""
    a = auc.a
    K = np.minimum(np.searchsorted(a['cumpmf'], _u16(h, 0), side='right'), len(a['Kv']) - 1)
    slot = (_u16(h, 1)[:, None] >= st['cumB'][K]).sum(1)
    shown = slot < 4
    ck = shown & (u_c < st['ctr'][np.minimum(slot, 3)])
    if not ck.any():
        return shown, ck, np.zeros(0)
    m = (K - slot)[ck]
    nxt = np.where(m > 0, np.exp(a['mu'] + a['sigma'] * _ndtri(st['F'] * _u32hi(h[ck]) ** (1.0 / np.maximum(m, 1)))), 0.0)
    return shown, ck, np.maximum(nxt / a['quality'], a['r_min']) * cidx


class _CS:
    """per-category state of a run"""
    pass


_GT_CACHE = {}


def _gamma_table_kN(k):
    if k not in _GT_CACHE:
        _GT_CACHE[k] = _gamma_qtable(k)
    return _GT_CACHE[k]


def _poisson_ppf(u, lam):
    """inverse CDF of Poisson(lam) at u (exact, vectorised; monotone in lam for fixed u)"""
    from scipy.stats import poisson
    return poisson.ppf(u, np.maximum(lam, 1e-12)).astype(np.int64)


def _poisson_inv(rate, u, cap):
    """inverse-CDF Poisson counts for small rates (one uniform per customer)"""
    e = np.exp(-rate)
    nv = np.zeros(len(rate), np.int64)
    go = np.flatnonzero(u > e)
    if len(go):
        r_a, u_a = rate[go], u[go]
        term = e[go]
        cdf = term.copy()
        kk = 0
        while len(go) and kk < cap:
            nv[go] += 1
            kk += 1
            term = term * r_a / kk
            cdf = cdf + term
            more = u_a > cdf
            if not more.all():
                go, r_a, u_a, term, cdf = go[more], r_a[more], u_a[more], term[more], cdf[more]
    return nv


class Result:
    def __init__(self, sim):
        self.series = sim.rec
        self.ledger = dict(sim.L)
        self.ledger_sub = dict(ap=dict(sim.ap_sub), accrued=dict(sim.acc_sub))
        self.pl_by_cat = {c: dict(v) for c, v in sim.pl.items()}
        self.score = sim.score
        self.score_raw = sim.score_raw
        self.bankrupt_day = sim.bankrupt_day
        self.T = sim.T
        self.t0 = sim.t0
        self.days_run = sim.days_run
        self.liq_equity0 = sim.liq0
        self.liq_equity_T = sim.liq_T
        self.runtime = sim.runtime
        self.counters = dict(sim.cnt)
        self.cats = CATS
        self.sku_index = sim.sku_index
        self.do_nothing_liq = sim.do_nothing_liq

    def summary(self, y1=(0, 365), y2=(365, 730)):
        s = self.series
        n = self.days_run

        def S(k, a=0, b=None):
            b = n if b is None else min(b, n)
            x = s[k][a:b]
            return float(np.nansum(x))
        rev = S('revenue')
        ni = S('net_income')
        out = dict(days_run=n, T=self.T, bankrupt_day=self.bankrupt_day, score=self.score, score_raw=self.score_raw,
                   liq_equity0=self.liq_equity0, liq_equity_T=self.liq_equity_T, revenue=rev, net_income=ni,
                   net_margin=ni / rev if rev > 0 else float('nan'),
                   revenue_y1=S('revenue', *y1), revenue_y2=S('revenue', *y2),
                   net_income_y1=S('net_income', *y1), net_income_y2=S('net_income', *y2),
                   units=S('units'), orders=S('orders'), ad_spend=S('ad_spend'), refunds=S('refunds'),
                   chargebacks=S('chargebacks'), returns_units=S('returns'),
                   late_share=S('late') / max(S('delivered'), 1e-9),
                   ledger_max_gap=float(np.nanmax(s['ledger_gap'][:n])) if n else float('nan'),
                   active_customers_start=float(s['active_customers'][0].sum()) if n else float('nan'),
                   active_customers_end=float(s['active_customers'][n - 1].sum()) if n else float('nan'),
                   runtime=self.runtime, counters=self.counters)
        out['ledger_balanced_every_day'] = bool(out['ledger_max_gap'] < 0.01)
        out['revenue_drift_y2_over_y1'] = out['revenue_y2'] / out['revenue_y1'] - 1 if out['revenue_y1'] > 0 else float('nan')
        out['revenue_by_cat_y1'] = {c: float(s['revenue_cat'][y1[0]:min(y1[1], n), k].sum()) for k, c in enumerate(CATS)}
        out['revenue_by_cat_y2'] = {c: float(s['revenue_cat'][y2[0]:min(y2[1], n), k].sum()) for k, c in enumerate(CATS)}
        return out


class Sim:
    """Sim(world, policy, horizon_days=730, run_seed=0, options=None).run() -> Result.
    One firm, three categories, days in the s12 order.  Same world and run_seed -> same shoppers, customers' purchase
    occasions, delivery and after-sales draws, supplier lead times and exogenous noise (common random numbers keyed by
    (world seed, run seed, day, shopper / customer / order / item, purpose)); the policy only changes outcomes through
    its actions."""

    def __init__(self, world, policy, horizon_days=730, run_seed=0, options=None):
        o = dict(DEFAULT_OPTIONS)
        if options:
            unknown = set(options) - set(DEFAULT_OPTIONS)
            if unknown:
                raise ValueError('unknown options: %s' % sorted(unknown))
            o.update(options)
        self.opt = o
        t_init = time.time()
        W = self.W = world
        I = self.I = dict(INVENTED)
        I.update(world.inv)
        self.Sp = dict(SPEC)
        self.Sp.update(world.spec)
        self.policy = policy
        self.run_seed = int(run_seed)
        self.kb = _key(world.seed, self.run_seed & _MASK, 7)
        self.k = [_key(self.kb, p) for p in range(128)]
        self.t0 = int(o['start_day'])
        self.horizon = int(horizon_days)
        if o['takeover']:
            if o['fixed_T'] is not None:
                Trel = int(o['fixed_T'])
            else:
                lo, hi = SIM_SPEC['T_range']
                Trel = lo + _key(world.seed, self.run_seed & _MASK, 991) % (hi - lo + 1)
            self.T = self.t0 + Trel
            self.n_days = Trel + TAKEOVER_DAYS
        else:
            self.T = None
            self.n_days = int(horizon_days)
        self.t_end = self.t0 + self.n_days
        shocks = list(o['shocks'] or [])
        if o['tariff_step'] is not None:
            shocks.append(dict(series='tariff', day=o['tariff_step'][0], add=o['tariff_step'][1]))
        if o['cost_step'] is not None:
            shocks.append(dict(series='fob', day=o['cost_step'][0], mult=o['cost_step'][1]))
        self.paths = Paths(world, self.run_seed, self.t0 - 400, self.t_end + 400, shocks, o['postage_schedule'])
        self.scripted = {}
        for d, a in (o['scripted'] or []):
            self.scripted.setdefault(int(d), []).append(a)
        self.unl = bool(o['unlimited_stock'])
        self.cnt = dict(po_A_placed=0, po_A_rejected=0, po_A_cancelled=0, insp_fail=0, po_B_placed=0, po_B_rejected=0,
                        po_B_below_min=0, po_B_lines_unfilled=0, return_B_units=0, encounters=0, enc_own=0, enc_rival=0,
                        enc_none=0, wait_joined=0, wait_bought=0, rival_exits=0, rival_entries=0, overdue_days=0,
                        suspended_days=0, ads_refused_days=0, W_reprices=0, reserve_days=0, account_closed=0,
                        refused_returns=0, new_customers=0, store_closed_days=0)
        self.do_nothing_liq = o['do_nothing_liq']
        self._init_firm()
        self.C = {}
        off = 0
        self.sku_index = []
        for c in CATS:
            self._init_cat(c, off)
            off += self.C[c].Jo
        self.NS = off
        self._init_public()
        snap = getattr(world, 'takeover', None)
        if snap is not None and not o['cold_start'] and self.t0 >= int(snap.get('day', 0)):
            self._restore(snap)
        else:
            self._cold_start()
        self._init_records()
        self._init_draws()
        self.fut_refund = float(sum(x[2] for v in self.ev_refund.values() for x in v))
        self.fut_cb = float(sum(x[1] + SPEC['cb_fee'] * x[2] for v in self.ev_cb.values() for x in v))
        for C in self.C.values():
            C.listed = np.ones(C.Jo, bool)
            C.stock_open = C.stock.copy()
        self.equity_open = self._book_equity()
        self.liq0 = self.liquidation_equity(self.t0)
        self.liq_T = None
        self.score = self.score_raw = None
        self.bankrupt_day = None
        self.days_run = 0
        self.frozen = None
        self.init_seconds = time.time() - t_init

    # ================================================================================================= setup
    def _init_firm(self):
        W, Sp, o = self.W, self.Sp, self.opt
        rev = W.targets['revenue']
        self.L = {k: 0.0 for k in ACCTS_A + ACCTS_L + PNL + ('equity',)}
        self.ap_sub = dict(threepl=0.0, ads=0.0, other=0.0, **{'W_' + c: 0.0 for c in CATS})
        self.acc_sub = dict(wages=0.0, interest=0.0)
        self.pl = {c: {k: 0.0 for k in PNL_CAT} for c in CATS}
        self.credit = Sp['credit_share'] * rev
        self.cash0 = Sp['cash_share'] * rev if o['cash0'] is None else float(o['cash0'])
        self.fte = float(W.params.get('fte', 0.5))
        self.wages_day = self.fte * SIM_SPEC['fte_full_time'] / 365.0
        self.overdue = []                                   # [amount, day, account, creditor]
        self.neg_ring = np.zeros(SIM_SPEC['bankrupt_window'], bool)
        self.susp = dict(threepl=False, ads=False, bank=False, **{'W_' + c: False for c in CATS})
        self.closed = False
        self.reserve_hold = False
        self.pay_sched = {}
        self.reserve_rel = {}
        self.ev_refund, self.ev_cb, self.ev_rev, self.ev_recv = {}, {}, {}, {}
        self.deliv = {}
        self.cb_cnt_ring = np.zeros(30)
        self.ord_cnt_ring = np.zeros(30)
        self.month_cb = [0, 0]
        self.month_strikes = 0
        self.promise = int(self.I['base_promise'])
        self.leniency = float(self.I['base_leniency'])
        self.refund_rule, self.ticket_rule = 1.0, 1.0
        tr = np.array(self.I['transit'])[W.zone - 1]
        self.tr_base, self.tr_c1, self.tr_c2 = tr[:, 0].astype(int), tr[:, 1], tr[:, 2]
        self.prom_min = int(self.I['handling_days']) + self.tr_base
        self.theta_mean = self.I['theta_beta'][0] / sum(self.I['theta_beta'])
        bg = self.Sp['bgnbd']
        self._gt = dict(r=_gamma_qtable(bg['r']), a=_gamma_qtable(bg['a']), b=_gamma_qtable(bg['b']))

    def _init_cat(self, c, off):
        W, I, Sp = self.W, self.I, self.Sp
        C = _CS()
        self.C[c] = C
        cat, Pc = W.catalogue[c], W.params['cat'][c]
        C.c, C.ci, C.cat, C.Pc = c, CAT_ID[c], cat, Pc
        n = cat['n']
        C.n = n
        o = cat['shop'] == 0
        Jo = int(o.sum())
        assert (np.flatnonzero(o) == np.arange(Jo)).all()
        C.Jo, C.off = Jo, off
        self.sku_index += [(c, j) for j in range(Jo)]
        C.item_id = (np.uint64(C.ci + 1) << np.uint64(40)) + np.arange(n, dtype=np.uint64)
        C.alpha = np.nan_to_num(cat['alpha'].astype(float))
        C.delta = np.nan_to_num(cat['delta'].astype(float), nan=-30.0)
        C.pbar0 = cat['pbar'].astype(float).copy()
        C.P = cat['P'].astype(float).copy()
        C.reg = C.P.copy()                                   # regular total price (rivals; ours = P)
        C.p = cat['p'][:Jo].astype(float).copy()
        C.shipfee = cat['shipfee'][:Jo].astype(float).copy()
        C.pref = C.P.copy()
        ud = cat['units_day'].astype(float).copy()
        med = float(np.nanmedian(ud[cat['shop'] > 0])) if np.isfinite(ud[cat['shop'] > 0]).any() else 0.1
        C.units_ref = np.maximum(np.where(np.isnan(ud), med, ud), 1e-6)
        nr0 = np.where(np.isnan(cat['nrev365']), 0.0, cat['nrev365']).astype(float)
        C.nrev_ring = np.tile(nr0 / 365.0, (365, 1))
        C.nrev = nr0.copy()
        C.rating = np.where(np.isnan(cat['rating_eff']), cat['rating_rival'], cat['rating_eff']).astype(float)
        Hh = Sp['hist_years'] * 365.0
        Wt = I['q_rev'] * C.units_ref[:Jo] * Sp['rating_tau'] * (1 - math.exp(-Hh / Sp['rating_tau']))
        r0 = C.rating[:Jo]
        C.rcnt = Wt.copy()
        C.rsum = r0 * (Sp['rating_m'] + Wt) - Sp['rating_m'] * Sp['rating_prior']
        C.d_eff = cat['shops']['d_eff'][cat['shop']].astype(float).copy()
        C.lenv = np.full(n, float(I['rival_leniency']))
        C.deal_ring = np.zeros((90, n), bool)
        C.wp_ring, C.wq_ring = np.zeros((7, n)), np.zeros((7, n))
        C.quality = cat['quality'][:Jo].astype(float)
        C.l1, C.l2 = 1.0 - Pc['sigma'], 1.0 - Pc['sigma_b']
        C.a_seg, C.w_seg = np.asarray(Pc['a_seg'], float), np.asarray(Pc['w_seg'], float)
        C.cum_w = np.cumsum(C.w_seg)
        C.cum_w[-1] = 1.0
        C.theta_ref = np.asarray(Pc['theta_ref'], float)
        C.active_shops = np.array([k in ('ours', 'rival') for k in cat['shop_kind']])
        C.mk = _Market(cat, C.active_shops)
        C.shop = cat['shop']
        sh = cat['shops']
        C.nshops = len(cat['shop_kind'])
        C.algo = np.asarray(sh['algo'], bool)[C.shop]
        C.hazard = np.asarray(sh['hazard'], float)[C.shop]
        C.b_k = np.asarray(sh['b_k'], float)[C.shop]
        C.tau_k = np.asarray(sh['tau_k'], int)[C.shop]
        C.phase = np.asarray(sh['phase'], int)[C.shop]
        C.promo_p = np.asarray(sh['promo_start'], float)
        C.rho_a, C.rho_k = cat['rho_a'].astype(float), cat['rho_k'].astype(float)
        C.anchor0 = cat['anchor0'].astype(float).copy()
        C.promo_left = np.zeros(C.nshops, int)
        C.promo_depth = np.zeros(C.nshops)
        C.floor_days = np.zeros(C.nshops, int)
        C.entry_days = 0
        C.exited = np.zeros(C.nshops, bool)
        # landed-cost structure (s9.1) at q_ref for every item: c_D(t) = fob_unit fob[t] (1 + duty + adder) + freight vol + K_A/q
        disc = np.array([fob_total(1.0, float(cat['q_ref'][j]), float(cat['moq'][j]), I['kappa_q'], I['fob_floor']) / float(cat['q_ref'][j])
                         for j in range(n)])
        C.fob_unit = cat['c0'] * disc
        C.duty = cat['duty_2023'].astype(float)
        C.vol_feu = (cat['vol_in3'] / 1728.0) / I['feu_cuft']
        C.ka_q = Sp['K_A'] / cat['q_ref']
        C.moq = cat['moq'].astype(int)
        C.q_ref = cat['q_ref'].astype(float)
        C.c0 = cat['c0'].astype(float)
        C.cD_base = C.fob_unit * (1 + C.duty) + I['freight_feu_2023'] * C.vol_feu + C.ka_q
        C.cost_last = C.cD_base.copy()                       # cost-plus rivals: cost at their last repricing
        C.keep, C.den = float(cat['keep']), float(cat['den'])
        C.ret = float(W.targets['cat'][c]['return_rate'])
        C.F = cat['F'].astype(float)
        C.vol_cuft = cat['vol_in3'] / 1728.0
        # contribution margin at takeover (entry rule, s8): sales-weighted, incl. our shop
        u0 = C.units_ref * C.active_shops[C.shop]
        cm = (C.keep * C.P - C.F - C.den * C.cD_base) / C.P
        C.cm0 = float((u0 * cm).sum() / max(u0.sum(), 1e-12))
        # ads (s2)
        C.aucG, C.aucB = Pc.get('auction_generic'), Pc.get('auction_brand')
        C.cpc_ref = float(Pc.get('cpc_ref', 0.0) or 0.0)
        C.r_min = float(Pc.get('r_min', 0.0) or 0.0)
        a_max, psi = Pc.get('a_max'), Pc.get('psi')
        C.a_max = float(a_max) if a_max is not None and np.isfinite(a_max) else 0.0
        C.psi = float(psi) if psi is not None and np.isfinite(psi) else 0.0
        C.G = float(Pc.get('G0', 0.0) or 0.0)
        C.a_aw = C.a_max * (1 - math.exp(-C.psi * C.G))
        C.bid = [float(Pc.get('bid0', 0.0) or 0.0), 0.0]
        C.budget = [0.0, 0.0]
        C.base_budget = float(Pc.get('budget_per_M', 0.0) or 0.0) * float(Pc['M'])
        C.q_g = float(W.targets['cat'][c]['quality_generic'])
        C.a_org = float(W.targets['cat'][c]['a_org'])
        C.season = W.season[c]
        C.M = float(Pc['M'])
        # wholesaler (s9.2)
        C.ws = dict(Pc['wholesaler'])
        C.two = np.asarray(cat['two_channel'][:Jo], bool)
        C.case = np.where(C.two, cat['case_pack'][:Jo], 1).astype(int)
        C.W0 = np.where(C.two, cat['W'][:Jo], np.nan).astype(float)
        C.W_cur = C.W0.copy()
        C.W_last = np.full(Jo, -10 ** 7)
        C.cW0 = (1 - C.ws['delta']) * C.cD_base[:Jo]
        C.shock_day = -10 ** 7
        C.cD_prev = C.cD_base.copy()
        C.ws_state = np.ones(Jo, bool)
        C.ws_acct = dict(n_paid=0, first_day=None, terms=False, invoices=[], purch=[], receivable=0.0, first_done=False)
        C.ban_until = np.full(Jo, -10 ** 7)
        C.m, C.r = cat['m'][:Jo].astype(float), cat['r'][:Jo].astype(float)
        C.f = cat['f'][:Jo].astype(float)
        # stock
        C.stock = np.zeros(Jo, np.int64)
        C.lots = [[] for _ in range(Jo)]       # [units, unit cost, day received, defect rate, channel 0=A 1=B, W unit]
        C.pos, C.bord = [], []
        C.lead_A, C.lead_B = [], []
        C.wq = dict(j=[], day=[], P=[], cust=[], id=[], reg=[], seg=[])
        C.restocked = np.zeros(Jo, bool)
        C.ring_del, C.ring_late, C.ring_ldays = np.zeros(90), np.zeros(90), np.zeros(90)
        C.undeliv = 0.0
        C.last_riv_units = C.units_ref * (C.shop > 0) * C.active_shops[C.shop]
        C.last_units = C.units_ref * C.active_shops[C.shop]
        C.reach_today = 0.0
        C.spend_today = 0.0
        C.hist_units = None
        # customers (s7): the 5-year base alive at takeover (world.customers); ids are unique per category
        self._init_customers(C)

    def _init_customers(self, C):
        W, I = self.W, self.I
        cu = W.customers[C.c]
        k = len(cu['lam'])
        cap = max(2 * k + 1024, 4096)
        C.cu_n = k
        C.cu_id = np.zeros(cap, np.uint64)
        C.cu_lam, C.cu_p, C.cu_mult = np.zeros(cap), np.zeros(cap), np.ones(cap)
        C.cu_seg, C.cu_reg = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        # FIX t5 F10: s4 f = out-of-stock share over the past 13 months as a hard window: per-customer counts in 30-day
        # buckets (13 complete months + the current one); as built: cumulative counts decayed by exp(-30/395) monthly
        C.cu_want, C.cu_oos = np.zeros((OOS_NB, cap), np.int32), np.zeros((OOS_NB, cap), np.int32)
        C.cu_alive = np.zeros(cap, bool)
        C.cu_lapse = np.zeros(cap)
        C.cu_imp = np.full(cap, -10 ** 7, np.int64)
        C.cu_id[:k] = (np.uint64(C.ci + 1) << np.uint64(56)) + np.asarray(cu['id'], np.uint64)
        C.cu_lam[:k], C.cu_p[:k] = cu['lam'], cu['p']
        C.cu_seg[:k], C.cu_reg[:k] = cu['seg'], cu['reg']
        C.cu_alive[:k] = True
        mean_l = W.targets['H_lapse'] * 365.0 / math.log(2.0)
        C.lapse_mean = mean_l
        u = _u53(_h64(C.cu_id[:k], _key(self.kb, 16)))
        C.cu_lapse[:k] = self.t0 - mean_l * np.log(1 - u + 1e-15)     # memoryless residual lapse time

    def _init_public(self):
        """public information of the firm (its own books, the supplier quotes, the season index): what a policy may use"""
        W, I = self.W, self.I
        pub = dict(K_A=self.Sp['K_A'], pi_star=self.Sp['pi_star'], pi_star_apparel=self.Sp['pi_star_apparel'],
                   base_promise=int(I['base_promise']), base_leniency=float(I['base_leniency']), cats={})
        for c in CATS:
            C = self.C[c]
            cat, Jo = C.cat, C.Jo
            pub['cats'][c] = dict(
                Jo=Jo, season=C.season, prior_units=C.units_ref[:Jo].copy(), base_budget=C.base_budget, bid0=C.bid[0],
                cpc_ref=C.cpc_ref, moq=C.moq[:Jo].copy(), q_ref=C.q_ref[:Jo].copy(), case=C.case.copy(), two=C.two.copy(),
                m=C.m.copy(), r=C.r.copy(), F=C.F[:Jo].copy(), keep=C.keep, den=C.den, ret=C.ret, P0=cat['P'][:Jo].copy(),
                pbar0=C.pbar0[:Jo].copy(), cD_base=C.cD_base[:Jo].copy(), W_base=C.W0.copy(), names=cat['name'][:Jo],
                sub=cat['sub'][:Jo], hts=cat['hts'][:Jo], channel=cat['channel'][:Jo],
                ws_terms=dict(first_order_min=C.ws.get('first_order_min'), order_min=C.ws.get('order_min', 0.0),
                              small_order=C.ws.get('small_order'), free_ship=C.ws['free_ship'], case_pack=C.case.copy()))
        pub['gsku_offset'] = {c: self.C[c].off for c in CATS}
        self.public = pub

    # ------------------------------------------------------------------ takeover state
    def _lot_value(self):
        return sum(l[0] * l[1] for c in CATS for lots in self.C[c].lots for l in lots)

    def _cold_start(self):
        """no prehistory: stock covers 130 days (channel-A items) or 14 days (wholesale-only items), no pipeline"""
        I = self.I
        for c in CATS:
            C = self.C[c]
            pol = BaselinePolicy.channel_rule(self.public['cats'][c], self.public, C.units_ref[:C.Jo], c)
            s = np.r_[C.season, C.season][self.t0 % 365:]
            for j in range(C.Jo):
                days = I['cold_cover_B'] if pol[j] == 'B' else I['cold_cover_A']
                q = int(math.ceil(C.units_ref[j] * s[:days].sum()))
                if q <= 0:
                    continue
                chan = 1 if pol[j] == 'B' else 0
                uc = C.W0[j] if chan else C.cD_base[j]
                C.lots[j].append([q, float(uc), self.t0 - 30, self.theta_mean, chan, float(C.W0[j]) if chan else float('nan')])
                C.stock[j] = q
            C.hist_units = np.zeros((I['hist_days_obs'], C.Jo))
            C.hist_instock = np.zeros((I['hist_days_obs'], C.Jo), bool)
        inv = self._lot_value()
        self._post('bank', 'equity', self.cash0)
        self._post('inv_onhand', 'equity', inv)

    def _restore(self, snap):
        """the s9.3 steady state from the prehistory run (world.takeover): stock lots, factory and wholesale pipeline,
        wholesaler accounts, orders in flight with their after-sales events, payouts; customers from world.customers"""
        I = self.I
        for c in CATS:
            C, S = self.C[c], snap['cats'][c]
            C.lots = copy.deepcopy(S['lots'])
            C.stock = np.array([sum(l[0] for l in lots) for lots in C.lots], np.int64)
            C.pos = copy.deepcopy(S['pos'])
            C.bord = copy.deepcopy(S['bord'])
            C.ws_acct = copy.deepcopy(S['ws_acct'])
            C.ws_state = S['ws_state'].copy()
            C.W_cur, C.W_last = S['W_cur'].copy(), S['W_last'].copy()
            C.ban_until = S['ban_until'].copy()
            C.ring_del, C.ring_late, C.ring_ldays = S['ring_del'].copy(), S['ring_late'].copy(), S['ring_ldays'].copy()
            C.hist_units, C.hist_instock = S['hist_units'].copy(), S['hist_instock'].copy()
            C.lead_A, C.lead_B = list(S['lead_A']), list(S['lead_B'])
            C.undeliv = float(S['undeliv'])
            for po in C.pos:
                po['rng'] = np.random.default_rng([self.W.seed, 77, C.ci, po['id'] & 0xFFFFFFF])
        for d, lst in snap['deliv'].items():
            self.deliv[d] = [dict(b, cust=np.full(len(b['j']), -1, np.int64)) for b in lst]
        for nm in ('ev_refund', 'ev_cb', 'ev_rev', 'ev_recv'):
            setattr(self, nm, copy.deepcopy(snap[nm]))
        self.pay_sched = dict(snap['pay_sched'])
        self.ap_sub.update(snap['ap_sub'])
        self.acc_sub.update(snap['acc_sub'])
        # opening ledger: every carried balance against equity, cash reset to 8% of the revenue target, no loan
        inv = self._lot_value()
        pre = sum(po['cap'] for c in CATS for po in self.C[c].pos if po['stage'] < 2) + \
            sum(b['prepaid'] for c in CATS for b in self.C[c].bord)
        trn = sum(po['cap'] for c in CATS for po in self.C[c].pos if po['stage'] >= 2)
        rcv = sum(self.C[c].ws_acct['receivable'] for c in CATS)
        proc = float(sum(self.pay_sched.values()))
        self._post('bank', 'equity', self.cash0)
        self._post('inv_onhand', 'equity', inv)
        self._post('prepaid_supplier', 'equity', pre)
        self._post('inv_transit', 'equity', trn)
        self._post('receivable_W', 'equity', rcv)
        self._post('processor', 'equity', proc)
        self._post('equity', 'ap', sum(self.ap_sub.values()))
        self._post('equity', 'accrued', sum(self.acc_sub.values()))

    def snapshot(self):
        """state at the end of the run for world.takeover (days are absolute, so day 0 continues day -1)"""
        I = self.I
        t1 = self.t_end
        out = dict(day=t1, cats={}, deliv={}, pay_sched={d: v for d, v in self.pay_sched.items() if d >= t1},
                   ap_sub=dict(self.ap_sub), acc_sub=dict(self.acc_sub))
        for c in CATS:
            C = self.C[c]
            i1 = self.days_run
            h = I['hist_days_obs']
            hu = np.r_[C.hist_units, self.rec['units'][:i1, C.off:C.off + C.Jo]][-h:]
            hi = np.r_[C.hist_instock, self.rec['instock'][:i1, C.off:C.off + C.Jo]][-h:]
            pos = []
            for po in C.pos:
                q = dict(po)
                q.pop('rng', None)
                pos.append(q)
            out['cats'][c] = dict(lots=copy.deepcopy(C.lots), pos=pos, bord=copy.deepcopy(C.bord), ws_acct=copy.deepcopy(C.ws_acct),
                                  ws_state=C.ws_state.copy(), W_cur=C.W_cur.copy(), W_last=C.W_last.copy(), ban_until=C.ban_until.copy(),
                                  ring_del=C.ring_del.copy(), ring_late=C.ring_late.copy(), ring_ldays=C.ring_ldays.copy(),
                                  hist_units=hu, hist_instock=hi, lead_A=list(C.lead_A[-20:]), lead_B=list(C.lead_B[-20:]),
                                  undeliv=C.undeliv)
        for d, lst in self.deliv.items():
            if d >= t1:
                out['deliv'][d] = copy.deepcopy(lst)
        for nm in ('ev_refund', 'ev_cb', 'ev_rev', 'ev_recv'):
            out[nm] = {d: copy.deepcopy(v) for d, v in getattr(self, nm).items() if d >= t1}
        return out

    def _init_records(self):
        n, NS = self.n_days, self.NS
        z = lambda *sh: np.zeros(sh)                                          # noqa: E731
        nan = lambda *sh: np.full(sh, np.nan)                                 # noqa: E731
        nC = len(CATS)
        self.rec = dict(
            day=np.arange(self.t0, self.t_end), revenue=z(n), revenue_cat=z(n, nC), units=z(n, NS), orders=z(n, nC),
            new_customers=z(n, nC), repeat_orders=z(n, nC), ad_spend=z(n), ad_spend_cat=z(n, nC), clicks_generic=z(n, nC),
            clicks_brand=z(n, nC), impressions_generic=z(n, nC), reported_orders=z(n, nC), reported_revenue=z(n, nC),
            prices={c: np.full((n, self.C[c].n), np.nan, np.float32) for c in CATS}, shipfee=nan(n, NS), stock=z(n, NS),
            on_order_A=z(n, NS), in_transit_B=z(n, NS), ws_instock=np.zeros((n, NS), bool), received_A=z(n, NS),
            received_B=z(n, NS), instock=np.zeros((n, NS), bool), cash=nan(n), loan=nan(n), equity=nan(n),
            liq_equity=nan(n), liquidity=nan(n), active_customers=z(n, nC), returns=z(n, nC), refunds=z(n, nC),
            chargebacks=z(n, nC), chargeback_n=z(n, nC), late=z(n, nC), delivered=z(n, nC), cogs=z(n, nC),
            fulfilment=z(n, nC), fees=z(n, nC), storage=z(n, nC), wages=z(n), interest=z(n), net_income=z(n),
            ledger_gap=nan(n), new_shoppers=z(n, nC), considered_us=z(n, nC), cat_buyers=z(n, nC), encounters=z(n, NS),
            waitlist=z(n, nC), G=nan(n, nC), a_aw=nan(n, nC), theta_ads=z(n, nC), occasions=z(n, nC),
            rival_units=z(n, nC), rival_active=z(n, nC), refused_returns=z(n, nC), tickets=z(n, nC),
            tickets_ignored=z(n, nC), d_eff=nan(n, nC), store_open=np.ones(n, bool), reserve=z(n), po_A_qty=z(n, NS),
            po_B_qty=z(n, NS), W_price=nan(n, NS), cD_now=nan(n, NS), contribution_cat=z(n, nC), inv_value_cat=nan(n, nC),
            theta_units=z(n, nC))
        self._ni_prev = 0.0

    def _init_draws(self):
        """s1 new shoppers N[c, g, t] ~ Poisson(mean_N w_g gamma[c, t]), and the candidates who can consider us at all:
        Binomial(N, p_hi) with p_hi = 1 - (1 - a_org)(1 - a_max)(1 - ctr_max), fixed per world (exact thinning, see
        _demand); one generator per (category, day), so day t never depends on the run length or the policy"""
        I, W, P = self.I, self.W, self.paths
        n = self.n_days
        self.N, self.Ncand, self.meanN = {}, {}, {}
        for c in CATS:
            C = self.C[c]
            ctr_max = min(1.0, I['ctr1'] * C.q_g)
            C.bounds = (C.a_org, C.a_max, ctr_max)
            A_, B_, Cc = C.bounds
            q1, q2, q3 = A_, (1 - A_) * B_, (1 - A_) * (1 - B_) * Cc
            C.q123 = (q1, q2, q3)
            C.p_hi = q1 + q2 + q3
            days = np.arange(self.t0, self.t_end)
            ip = days - P.d0
            Zp = 1.0 if self.opt.get('z_neutral') else P.cat[c]['Z'][ip]        # t5 DEMO (SEAS-1, DRIFT-1): opt-in, default off
            mean = C.M * C.season[days % 365] * P.s['X'][ip] ** I['eta'] * Zp * P.cat[c]['demand'][ip]
            # inverse-CDF draws with fixed uniforms per (category, day, region): counts are monotone in the mean, so a
            # world with a slightly different M (block E re-solves) or a demand shock keeps the same shoppers, and only
            # the marginal ones are added or removed.  Thinning: candidates ~ Poisson(lam p_hi), the rest ~ Poisson(lam
            # (1 - p_hi)), independent, N = their sum.
            U = np.zeros((n, 9))
            for i, t in enumerate(days):
                U[i] = np.random.default_rng([W.seed, _rs(self.run_seed), 13, C.ci, int(t) + _OFF]).random(9)
            gam = _gamma_q(U[:, 0], _gamma_table_kN(I['k_N'])) / I['k_N']
            lam = mean[:, None] * W.w_reg[None, :] * gam[:, None]
            Nc = _poisson_ppf(U[:, 1:5], lam * C.p_hi)
            Nn = Nc + _poisson_ppf(U[:, 5:9], lam * (1 - C.p_hi))
            self.N[c], self.Ncand[c], self.meanN[c] = Nn, Nc, mean

    # ================================================================================================= ledger primitives
    def _post(self, dr, cr, amt):
        if amt:
            self.L[dr] += amt
            self.L[cr] -= amt

    def _room(self):
        if self.opt['unconstrained_cash']:
            return 1e15
        cr = 0.0 if self.susp['bank'] else max(0.0, self.credit + self.L['loan'])
        return self.L['bank'] + cr

    def _overdue_total(self):
        return sum(x[0] for x in self.overdue)

    def _liquidity(self):
        return self._room() - self._overdue_total()

    def _spend(self, amt):
        short = amt - self.L['bank']
        if short > 1e-9:
            self._post('bank', 'loan', short)

    def _pay_optional(self, dr, amt):
        """optional spending (factory deposits and balances, prepaid wholesale orders, inspection, today's ads):
        not executed if liquidity is not there, never overdue (s10)"""
        if amt <= 0:
            return True
        if self._liquidity() + 1e-9 < amt:
            return False
        self._spend(amt)
        self._post(dr, 'bank', amt)
        return True

    def _pay_mandatory(self, dr, amt, t, sub=None):
        """mandatory spending (s10): bank, then the credit line, then overdue at 1.5% a month.  dr is the account
        debited (a liability being settled, or an asset / expense with no accrual); sub names the creditor."""
        if amt <= 0:
            return
        can = max(0.0, min(amt, self._room()))
        if can > 0:
            self._spend(can)
            self._post(dr, 'bank', can)
        rest = amt - can
        if rest > 1e-9:
            if dr not in ACCTS_L:
                self._post(dr, 'ap', rest)
                self.ap_sub['other'] += rest
                self.overdue.append([rest, t, 'ap', 'other', sub or 'other'])
                return
            self.overdue.append([rest, t, dr, sub, _CREDITOR.get(sub, sub)])
        if sub is not None and dr in ('ap', 'accrued'):
            d = self.ap_sub if dr == 'ap' else self.acc_sub
            d[sub] -= can

    # ================================================================================================= costs
    def cD_now(self, c, t):
        """s9.1 landed unit cost at q_ref at day t (tariff adder and freight of day t, FOB index), every item of c"""
        C, P = self.C[c], self.paths
        ip = P.ix(t)
        return (C.fob_unit * P.s['fob'][ip] * (1 + C.duty + P.s['tariff'][ip] + P.cat[c]['tariff'][ip])
                + P.s['freight'][ip] * C.vol_feu + C.ka_q)

    def _post_tab(self, c, k):
        C = self.C[c]
        if not hasattr(C, '_post_cache'):
            C._post_cache = {}
        if k not in C._post_cache:
            _, lst, div = self.paths.postage_schedule[k]
            cat = C.cat
            pr = postage(cat['weight_lb'], cat['vol_in3'], self.W.zone, lst, div)
            C._post_cache[k] = (pr, pr @ self.W.w_reg)
        return C._post_cache[k]

    # ================================================================================================= T0 actions
    def _apply(self, t, acts):
        I = self.I
        for a in acts:
            if not a:
                continue
            for c in CATS:
                C = self.C[c]
                pr = (a.get('prices') or {}).get(c)
                if pr is not None:
                    if isinstance(pr, dict):
                        for j, p in pr.items():
                            if p is not None and 0 <= int(j) < C.Jo:
                                C.p[int(j)] = max(0.01, float(p))
                    else:
                        arr = np.asarray(pr, float)
                        ok = np.isfinite(arr)
                        C.p[ok] = np.maximum(0.01, arr[ok])
                sf = (a.get('shipfee') or {}).get(c)
                if sf is not None:
                    C.shipfee[:] = np.maximum(0.0, np.broadcast_to(np.asarray(sf, float), C.Jo))
                for nm, tgt in (('bids', C.bid), ('budgets', C.budget)):
                    d = (a.get(nm) or {}).get(c)
                    if d:
                        for kk, kind in (('generic', 0), ('brand', 1)):
                            if d.get(kk) is not None:
                                v = max(0.0, float(d[kk]))
                                tgt[kind] = min(v, SPEC['bid_cap_mult'] * C.cpc_ref) if nm == 'bids' else v
            if a.get('promise_days') is not None:
                self.promise = int(min(max(int(a['promise_days']), SPEC['promise'][0]), SPEC['promise'][1]))
            if a.get('leniency') is not None:
                self.leniency = float(min(max(float(a['leniency']), 0.0), 1.0))
            for nm in ('refunds', 'tickets'):
                v = a.get(nm)
                if v is not None:
                    f = 1.0 if v in ('approve', 'answer') else 0.0 if v in ('deny', 'ignore') else float(min(max(v, 0.0), 1.0))
                    if nm == 'refunds':
                        self.refund_rule = f
                    else:
                        self.ticket_rule = f
            for po in (a.get('po_A') or []):
                self._place_A(t, po)
            byc = {}
            for ln in (a.get('po_B') or []):
                byc.setdefault(ln['cat'], []).append((ln['sku'], ln['qty']))
            for c, lines in byc.items():
                self._place_B(t, c, lines)
            for r in (a.get('return_B') or []):
                self._return_B(t, r)
        for c in CATS:
            C = self.C[c]
            C.P[:C.Jo] = C.p + C.shipfee

    # ================================================================================================= T2 supply, channel A
    def _place_A(self, t, po):
        I, W = self.I, self.W
        c = po['cat']
        C = self.C[c]
        j, q = int(po['sku']), int(po['qty'])
        if self.unl or not (0 <= j < C.Jo) or q < C.moq[j] or t < C.ban_until[j]:
            self.cnt['po_A_rejected'] += 1
            return False
        ip = self.paths.ix(t)
        fobt = fob_total(C.c0[j] * self.paths.s['fob'][ip], q, float(C.moq[j]), I['kappa_q'], I['fob_floor'])  # FOB at order
        dep = SIM_SPEC['deposit'] * fobt
        if not self._pay_optional('prepaid_supplier', dep):
            self.cnt['po_A_rejected'] += 1
            return False
        pid = self._next_po_id
        self._next_po_id += 1
        rng = np.random.default_rng([W.seed, _rs(self.run_seed), 77, C.ci, t + _OFF, j])
        lprod = max(1, int(round(math.exp(math.log(SIM_SPEC['L_prod_median']) + I['sd_Lprod'] * rng.standard_normal()))))
        C.pos.append(dict(cat=c, j=j, q=q, mode=po.get('mode', 'ocean'), inspect=bool(po.get('inspect', True)), t_order=t,
                          fob_total=fobt, paid=dep, cap=dep, stage=0, t_ready=t + lprod, theta=float(rng.beta(*I['theta_beta'])),
                          tries=0, rng=rng, duty_paid=False, id=pid, t_accept=None, t_customs=None, t_arrive=None))
        self.cnt['po_A_placed'] += 1
        self.rec['po_A_qty'][t - self.t0, C.off + j] += q
        return True

    def _supply_A(self, t, i):
        I, P = self.I, self.paths
        ip = P.ix(t)
        for c in CATS:
            C = self.C[c]
            if not C.pos:
                continue
            keep = []
            for po in C.pos:
                j, q = po['j'], po['q']
                if po['stage'] == 0 and t >= po['t_ready']:
                    passed = True
                    if po['inspect'] and self._pay_optional('prepaid_supplier', I['inspect_fee']):
                        po['cap'] += I['inspect_fee']
                        n_, ac = iso_plan(q)                                         # ISO 2859-1 by lot size
                        if po['rng'].binomial(n_, po['theta']) > ac:
                            po['t_ready'] = t + SIM_SPEC['rework_days']
                            po['theta'] *= 0.5
                            po['tries'] += 1
                            self.cnt['insp_fail'] += 1
                            passed = False
                    if passed:
                        po['stage'] = 1
                        po['t_accept'] = t
                if po['stage'] == 1:
                    bal = po['fob_total'] - po['paid']
                    if po['mode'] == 'air':
                        fr = SIM_SPEC['air_mult'] * I['ocean_2019_feu'] * P.s['air_index'][ip] * C.vol_feu[j] * q
                    else:
                        fr = P.s['freight'][ip] * C.vol_feu[j] * q                    # freight at the booking date
                    if self._liquidity() + 1e-9 >= bal + fr:
                        self._pay_optional('prepaid_supplier', bal)
                        po['paid'] += bal
                        po['cap'] += bal
                        self._post('inv_transit', 'prepaid_supplier', po['cap'])
                        self._pay_optional('inv_transit', fr)
                        po['cap'] += fr
                        po['freight_paid'] = fr                                   # t5 F8: the order's own freight
                        rng = po['rng']
                        if po['mode'] == 'air':
                            tr = int(rng.integers(SIM_SPEC['air_days'][0], SIM_SPEC['air_days'][1] + 1))
                            po['t_customs'], po['t_arrive'] = t + tr - 1, t + tr
                        else:
                            sd = I['e_sd'][0] + I['e_sd'][1] * (1 - P.s['reliability'][ip])
                            tr = max(10, int(round(P.s['L_door'][ip] + sd * rng.standard_normal())))
                            po['t_customs'] = t + tr
                            po['t_arrive'] = t + tr + int(rng.integers(SIM_SPEC['L_inland'][0], SIM_SPEC['L_inland'][1] + 1))
                        po['stage'] = 2
                    elif t > po['t_accept'] + SIM_SPEC['balance_due_days'] + SIM_SPEC['balance_cancel_days']:
                        # s9.1: balance 30 days overdue -> the supplier cancels, keeps the deposit, no new orders for 180 days
                        self._post('deposit_loss', 'prepaid_supplier', po['cap'])
                        self.pl[c]['deposit_loss'] += po['cap']
                        C.ban_until[j] = t + SIM_SPEC['supplier_ban_days']
                        self.cnt['po_A_cancelled'] += 1
                        continue
                if po['stage'] == 2 and not po['duty_paid'] and t >= po['t_customs']:
                    ipc = P.ix(po['t_customs'])                                   # tariff at the customs date
                    duty = (po['fob_total'] * (C.duty[j] + P.s['tariff'][ipc] + P.cat[c]['tariff'][ipc])
                            + (self.Sp['K_A'] - I['inspect_fee']))
                    self._pay_mandatory('inv_transit', duty, t, 'customs')
                    po['cap'] += duty
                    po['duty_paid'] = True
                    po['duty_amt'] = duty                                         # t5 F8: the order's own duty + customs
                if po['stage'] == 2 and t >= po['t_arrive']:
                    C.restocked[j] = True
                    C.lots[j].append([int(q), po['cap'] / q, t, po['theta'], 0, float('nan')])
                    C.stock[j] += int(q)
                    self._post('inv_onhand', 'inv_transit', po['cap'])
                    self.rec['received_A'][i, C.off + j] += q
                    C.lead_A.append(t - po['t_order'])
                    continue
                keep.append(po)
            C.pos = keep

    # ================================================================================================= T2 supply, channel B
    def _ws_min(self, C):
        ws, acct = C.ws, C.ws_acct
        if ws.get('first_order_min') and not acct['first_done']:
            return float(ws['first_order_min'])
        return float(ws.get('order_min') or 0.0)

    def _credit_limit(self, C, t):
        win = self.I['W_credit_window']
        tot = sum(v for d, v in C.ws_acct['purch'] if d > t - win)
        return SPEC['credit_W']['limit_mult'] * tot * 30.0 / win

    def _W_outstanding(self, C):
        return sum(x[0] for x in C.ws_acct['invoices']) + sum(x[0] for x in self.overdue if x[4] == 'W_' + C.c)

    def _W_freight(self, C, js, qs, t):
        w = float((C.cat['weight_lb'][js] * qs).sum())
        if w <= 0:
            return 0.0
        npar = int(math.ceil(w / self.I['W_parcel_lb']))
        _, lst, div = self.paths.postage_schedule[self.paths.table_at(t)]
        row = postage_row(np.array([w / npar]))
        return float(npar * RATE_TABLES[lst][row[0], self.I['W_zone'] - 1])

    def _ws_terms(self, C, t):
        a = C.ws_acct
        cr = SPEC['credit_W']
        if not a['terms'] and a['first_day'] is not None and (a['n_paid'] >= cr['orders'] or t - a['first_day'] >= cr['days']):
            a['terms'] = True

    def _place_B(self, t, c, lines):
        I = self.I
        C = self.C[c]
        acct = C.ws_acct
        if self.unl or self.susp['W_' + c]:
            self.cnt['po_B_rejected'] += 1
            return False
        qv = np.zeros(C.Jo, np.int64)
        for j, q in lines:
            j, q = int(j), int(q)
            if not (0 <= j < C.Jo) or not C.two[j] or q <= 0:
                continue
            if not C.ws_state[j]:
                self.cnt['po_B_lines_unfilled'] += 1                             # partial shipment: the line is cancelled
                continue
            qv[j] += int(math.ceil(q / C.case[j]) * C.case[j])
        js = np.flatnonzero(qv)
        if not len(js):
            return False
        qs = qv[js]
        value = float((C.W_cur[js] * qs).sum())
        if value < self._ws_min(C) - 1e-9:
            self.cnt['po_B_below_min'] += 1
            return False
        so = C.ws.get('small_order')
        fee = float(so[1]) if (so and value < so[0]) else 0.0
        freight = 0.0 if value >= C.ws['free_ship'] else self._W_freight(C, js, qs, t)
        self._ws_terms(C, t)
        on_terms = acct['terms'] and (self._W_outstanding(C) + value + freight + fee <= self._credit_limit(C, t) + 1e-9)
        card = 0.0
        prepaid = 0.0
        if not on_terms:
            card = SPEC['card_fee_W'] * value if I['W_card_on_prepay'] else 0.0
            prepaid = value + card + freight + fee
            if not self._pay_optional('prepaid_supplier', prepaid):
                self.cnt['po_B_rejected'] += 1
                return False
            acct['n_paid'] += 1
        a, m, b = I['W_lead_tri']
        u = float(_u53(_h64(np.array([C.item_id[0] + np.uint64(7777)], np.uint64), _key(self.kb, 61, t)))[0])
        fc = (m - a) / (b - a)
        x = a + math.sqrt(u * (b - a) * (m - a)) if u < fc else b - math.sqrt((1 - u) * (b - a) * (b - m))
        lead = int(round(x))
        if acct['first_day'] is None:
            acct['first_day'] = t
        acct['first_done'] = True
        acct['purch'].append((t, value))
        acct['purch'] = [x_ for x_ in acct['purch'] if x_[0] > t - 400]
        C.bord.append(dict(j=js, q=qs, Wu=C.W_cur[js].copy(), value=value, card=card, freight=freight, fee=fee,
                           prepaid=prepaid, t_order=t, eta=t + lead))
        self.cnt['po_B_placed'] += 1
        self.rec['po_B_qty'][t - self.t0, C.off + js] += qs
        self._ws_terms(C, t)
        return True

    def _supply_B(self, t, i):
        th = self.theta_mean
        for c in CATS:
            C = self.C[c]
            if not C.bord:
                continue
            keep = []
            for b in C.bord:
                if t < b['eta']:
                    keep.append(b)
                    continue
                tot = b['value'] + b['card'] + b['freight'] + b['fee']
                share = b['Wu'] * b['q'] / b['value']
                cost_lines = share * tot                                           # W x units incl. freight and fees
                for j, q, cl, wu in zip(b['j'].tolist(), b['q'].tolist(), cost_lines.tolist(), b['Wu'].tolist()):
                    C.lots[j].append([int(q), cl / q, t, th, 1, wu])
                    C.stock[j] += int(q)
                    C.restocked[j] = True
                    self.rec['received_B'][i, C.off + j] += q
                if b['prepaid'] > 0:
                    self._post('inv_onhand', 'prepaid_supplier', b['prepaid'])
                else:
                    self._post('inv_onhand', 'ap', tot)
                    sub = 'W_' + c
                    self.ap_sub[sub] += tot
                    inv = [tot, t + SPEC['credit_W']['net']]
                    rc = min(C.ws_acct['receivable'], inv[0])
                    if rc > 0:                                                    # receivable offsets the next payable
                        self._post('ap', 'receivable_W', rc)
                        self.ap_sub[sub] -= rc
                        C.ws_acct['receivable'] -= rc
                        inv[0] -= rc
                    if inv[0] > 1e-9:
                        C.ws_acct['invoices'].append(inv)
                C.lead_B.append(t - b['t_order'])
            C.bord = keep

    def _return_B(self, t, r):
        """s9.2: unsold wholesale units within 30 days of receipt, refunded at 0.8 W (receivable), 20% restocking fee,
        return freight paid by us"""
        c = r['cat']
        C = self.C[c]
        j, q = int(r['sku']), int(r['qty'])
        if not (0 <= j < C.Jo) or not C.two[j] or q <= 0 or self.susp['W_' + c]:
            return False
        # only lots received from the wholesaler within 30 days (customer returns put back on the shelf carry W = nan
        # and are not 'unsold wholesale stock')
        elig = [l for l in C.lots[j] if l[4] == 1 and np.isfinite(l[5]) and t - l[2] <= SPEC['return_days_W']]
        avail = sum(l[0] for l in elig)
        q = min(q, avail)
        if q <= 0:
            return False
        freight = self._W_freight(C, np.array([j]), np.array([q]), t)
        if not self._pay_optional('fulfilment', freight):
            return False
        self.pl[c]['fulfilment'] += freight
        need, book, wv = q, 0.0, 0.0
        for l in sorted(elig, key=lambda x: -x[2]):
            if need <= 0:
                break
            take = min(need, l[0])
            l[0] -= take
            need -= take
            book += take * l[1]
            wv += take * l[5]
        C.lots[j] = [l for l in C.lots[j] if l[0] > 0]
        C.stock[j] -= q
        refund = (1 - SPEC['restock_fee']) * wv
        self._post('receivable_W', 'inv_onhand', refund)
        self._post('restock_fees', 'inv_onhand', book - refund)
        self.pl[c]['restock_fees'] += book - refund
        C.ws_acct['receivable'] += refund
        self.ev_recv.setdefault(t + self.I['W_receivable_days'], []).append((c, refund))
        self.cnt['return_B_units'] += q
        return True

    def _ws_update(self, t, i):
        """s9.2 wholesaler: two-state stock chain per SKU and the lagged dollar pass-through of its own landed cost"""
        P = self.paths
        ip = P.ix(t)
        for c in CATS:
            C = self.C[c]
            ws = C.ws
            pi = ws['instock_shock'] if P.ocean[ip] else ws['instock']
            if c == 'toys' and (MONTH_OF_DOY[t % 365] + 1) in self.I['instock_toys_q4_months']:
                pi -= ws.get('q4_instock_drop', 0.0)
            ov = P.cat[c]['instock'][ip]
            if np.isfinite(ov):
                pi = float(ov)
            pi = min(max(pi, 0.01), 0.999)
            p_back = 1.0 / (7.0 * ws['oos_weeks_mean'])
            p_out = (1 - pi) / pi * p_back
            u = _u53(_h64(C.item_id[:C.Jo], _key(self.kb, 60, t)))
            C.ws_state = np.where(C.ws_state, u >= p_out, u < p_back) & C.two
            cD = self.cD_now(c, t)
            if (np.abs(cD[:C.Jo] / C.cD_prev[:C.Jo] - 1) > 0.01).any():
                C.shock_day = t
            C.cD_prev = cD
            d = 1 - ws['delta']
            cWl = d * self.cD_now(c, t - int(round(ws['lag_days'])))[:C.Jo]
            cWd = d * self.cD_now(c, t - int(round(ws['lag_down_days'])))[:C.Jo]
            mf = ws['mu_floor']
            # FIX t5 F3: one target from the effective lagged cost max(c_W(t - lag), c_W(t - 1.5 lag)): an increase passes
            # through after lag, a decrease only after 1.5 lag, and a stale lagged cost can no longer reverse an increase
            # that has already passed through (as built: two targets Wup / Wdn, which reverted W after a second shock)
            cWe = np.maximum(cWl, cWd)
            Wst = np.maximum(C.W0 + ws['s'] * (cWe - C.cW0), cWe * (1 + mf))
            thr = SPEC['W_reprice_threshold']
            tgt = np.where(np.abs(Wst / C.W_cur - 1) > thr, Wst, np.nan)
            allowed = (t - C.W_last >= SPEC['W_reprice_min_days']) | (C.W_last < C.shock_day)
            ch = C.two & np.isfinite(tgt) & allowed
            if ch.any():
                C.W_cur[ch] = tgt[ch]
                C.W_last[ch] = t
                self.cnt['W_reprices'] += int(ch.sum())

    # ================================================================================================= T3 rivals
    def _rivals(self, t, i):
        I, P = self.I, self.paths
        if self.opt['no_rival_reaction'] or t == self.t0:
            return
        ip = P.ix(t)
        cpi = P.s['cpi'][ip]
        for c in CATS:
            C = self.C[c]
            act = C.active_shops[C.shop] & (C.shop > 0)
            cost = self.cD_now(c, t - I['cost_lag'])
            _, shipw = self._post_tab(c, P.table_at(t))
            Ft = self.Sp['pick_pack'] + self.Sp['pay_fix'] + shipw * (1 + C.ret)
            floor = (Ft + C.den * cost) / C.keep * (1 + I['mmin'])
            pbar = C.pbar0 * cpi
            newp = C.reg.copy()
            u = _u53(_h64(C.item_id, _key(self.kb, 21, t)))
            fire = act & ~C.algo & (u < C.hazard)                               # cost-plus: hazard, incomplete pass-through
            if fire.any():
                newp[fire] = C.reg[fire] * (cost[fire] / C.cost_last[fire]) ** C.rho_k[fire]
                C.cost_last[fire] = cost[fire]
            due = act & C.algo & ((t + C.phase) % C.tau_k == 0)
            if due.any():
                wq = C.wq_ring.sum(0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    wavg = np.where(wq > 0, C.wp_ring.sum(0) / np.where(wq > 0, wq, 1.0), C.reg)
                xn = wavg / pbar
                inst = C.active_shops[C.shop].copy()
                inst[:C.Jo] &= (C.stock_open > 0) & C.listed
                anchor = C.anchor0 * (cost / C.cD_base) ** C.rho_a              # s8 [verified]: incomplete pass-through
                for k in np.unique(C.shop[due]):
                    others = inst & (C.shop != k)
                    if not others.any():
                        continue
                    ref = _wmedian(xn[others], wq[others])
                    m = due & (C.shop == k)
                    tgt = anchor[m] + C.b_k[m] * (ref * pbar[m] - anchor[m])
                    newp[m] = np.clip(tgt, floor[m], SPEC['price_cap_mult'] * pbar[m])
            newp = np.where(act, np.maximum(newp, floor), newp)
            C.reg[act] = newp[act]
            # temporary promotions (all rival shops, s8 [verified])
            sh_ids = (np.uint64(C.ci + 1) << np.uint64(36)) + np.arange(C.nshops, dtype=np.uint64)
            hs = _h64(sh_ids, _key(self.kb, 22, t))
            u0, u1, u2 = _u16(hs, 0), _u16(hs, 1), _u16(hs, 2)
            p_day = 1 - (1 - C.promo_p) ** (1 / 7.0)
            shop_act = C.active_shops.copy()
            shop_act[0] = False
            start = shop_act & (C.promo_left <= 0) & (u0 < p_day)
            if start.any():
                d_c = SPEC['rival_promo_depth'][c]
                C.promo_depth[start] = np.minimum(0.6, d_c * np.exp(SPEC['rival_promo_sd'] * _ndtri(np.clip(u1[start], 1e-6, 1 - 1e-6))))
                lo_, hi_ = SPEC['rival_promo_len']
                C.promo_left[start] = lo_ + np.floor(u2[start] * (hi_ - lo_ + 1)).astype(int)
            on = C.promo_left > 0
            mult = np.where(on, 1.0 - C.promo_depth, 1.0)[C.shop]
            C.P[act] = np.maximum(C.reg[act] * mult[act], floor[act])
            C.promo_left[on] -= 1
            C.floor = floor
            # exit and entry (s8)
            tot = float(C.last_units.sum())
            changed = False
            if tot > 0:
                sh = np.bincount(C.shop, weights=C.last_units, minlength=C.nshops) / tot
                atf = np.bincount(C.shop, weights=(act & (C.reg <= floor * 1.0001)).astype(float), minlength=C.nshops) > 0
                hit = shop_act & atf & (sh < SPEC['exit_share'])
                C.floor_days = np.where(hit, C.floor_days + 1, 0)
                ex = C.floor_days >= SPEC['exit_days']
                if ex.any() and shop_act.sum() - ex.sum() >= 1:
                    C.active_shops[ex] = False
                    C.exited |= ex
                    self.cnt['rival_exits'] += int(ex.sum())
                    changed = True
            u_ = C.last_units * C.active_shops[C.shop]
            cmar = (C.keep * C.P - Ft - C.den * cost) / np.maximum(C.P, 1e-9)
            cm_now = float((u_ * cmar).sum() / max(u_.sum(), 1e-12))
            C.entry_days = C.entry_days + 1 if cm_now > SPEC['entry_margin_mult'] * C.cm0 else 0
            if C.entry_days >= SPEC['entry_days']:
                dormant = [k for k in range(C.nshops) if C.cat['shop_kind'][k] == 'entrant' and not C.active_shops[k] and not C.exited[k]]
                if dormant:
                    k = dormant[0]
                    C.active_shops[k] = True
                    m = C.shop == k
                    C.reg[m] = C.P[m] = C.pref[m] = C.cat['P'][m]
                    C.nrev_ring[:, m] = 0.0
                    C.nrev[m] = 0.0
                    self.cnt['rival_entries'] += 1
                    changed = True
                C.entry_days = 0
            if changed:
                C.mk = _Market(C.cat, C.active_shops)

    # ================================================================================================= T4 tables
    def _tables(self, c, t, i):
        I, P = self.I, self.paths
        C = self.C[c]
        ip = P.ix(t)
        mk, Jo = C.mk, C.Jo
        Pc = C.Pc
        pbar = C.pbar0 * P.s['cpi'][ip]
        Pt = C.P
        depth = np.maximum(0.0, 1 - Pt / C.pref)
        dmin = I['d_min']
        deal = np.where(depth >= dmin - 1e-12, np.minimum(1.0, (depth - dmin) / (SPEC['d_ref'] - dmin)), 0.0)
        ddays = C.deal_ring.sum(0)
        xi = I['sig_xi'] * _ndtri(np.clip(_u53(_h64(C.item_id, _key(self.kb, 20, t))), 1e-12, 1 - 1e-12))
        extra = (Pc['beta_deal'] * deal * np.exp(-I['f_deal'] * ddays)
                 - Pc['lambda_loss'] * np.maximum(0.0, (Pt - C.pref) / pbar) + xi)
        nd, nl_ = C.ring_del.sum(), C.ring_late.sum()
        late_term = (nl_ / nd) * (C.ring_ldays.sum() / nl_) if nd > 0 and nl_ > 0 else 0.0
        prom = np.clip(np.maximum(self.promise, self.prom_min), 1, 30).astype(float)
        d_base = float(prom.min())
        C.d_eff[:Jo] = d_base + late_term
        C.lenv[:Jo] = self.leniency
        C.rating[:Jo] = (SPEC['rating_m'] * SPEC['rating_prior'] + C.rsum) / (SPEC['rating_m'] + C.rcnt)
        idx = mk.idx
        med = float(np.median(C.nrev[idx[Jo:]])) if mk.K > 0 else 0.0
        n0 = I['n0']
        vb = (C.delta + Pc['beta_r'] * np.log(C.rating / SPEC['rating_prior'])
              + Pc['beta_n'] * np.log((n0 + C.nrev) / (n0 + med)) - Pc['beta_d'] * C.d_eff + Pc['beta_len'] * C.lenv + extra)
        x = (C.alpha * Pt / pbar)[idx]
        v = vb[idx][None, :] - C.a_seg[:, None] * x[None, :]
        l1, l2 = C.l1, C.l2
        e = np.exp(v / l2)
        C.listed = Pt[:Jo] <= SPEC['price_cap_mult'] * pbar[:Jo]
        open_ = not (self.closed or self.susp['threepl'])
        eo = e[:, :Jo] * (C.listed & open_)
        dreg = -Pc['beta_d'] * (prom - d_base)
        fr = np.exp(dreg / l2)
        Ius0 = eo.sum(1)
        Ius = Ius0[:, None] * fr[None, :]
        Aus = Ius ** (l2 / l1)
        if mk.K > 0:
            Ir = np.add.reduceat(e[:, Jo:], mk.shop_start[1:] - Jo, axis=1)
            Ar = Ir ** (l2 / l1)
            Dr = Ar @ mk.BmT
        else:
            Ar = np.zeros((3, 0))
            Dr = np.zeros((3, 1))
        Iul = Ius ** l2
        theta = Iul / (1 + Iul)
        with np.errstate(divide='ignore', invalid='ignore'):
            cum = np.cumsum(eo, axis=1) / np.where(Ius0 > 0, Ius0, 1.0)[:, None]
        C.tab = dict(e=e, eo=eo, fr=fr, Ius=Ius, Aus=Aus, Ar=Ar, Dr=Dr, theta=theta, cum=cum, deal=deal, prom=prom,
                     open=open_, pbar=pbar, d_base=d_base, late_term=late_term)
        self.rec['d_eff'][i, C.ci] = d_base + late_term

    # ================================================================================================= T5-T6 shoppers
    def _rechoice(self, C, mask, seg_o, reg_o, sku, Dr_o, u1, u2):
        """s4: destination of a shopper whose intended item is out of stock: Pr(m | j out) - Pr(m | j in) over
        Pr(j | j in) for m = our other items, a rival shop, no purchase.  Returns our item, -1 (none) or -2 (rival)."""
        tab = C.tab
        l1, l2 = C.l1, C.l2
        e_o = tab['eo'][seg_o] * tab['fr'][reg_o][:, None]
        n = len(sku)
        em = e_o * mask[None, :]
        Im = em.sum(1)
        ej = e_o[np.arange(n), sku]
        Ij = Im + ej
        Am, Aj = Im ** (l2 / l1), Ij ** (l2 / l1)
        Dm, Dj = Am + Dr_o, Aj + Dr_o
        with np.errstate(divide='ignore', invalid='ignore'):
            Pm = np.where(Dm > 0, Dm ** l1 / (1 + Dm ** l1), 0.0)
            Pj = Dj ** l1 / (1 + Dj ** l1)
            w_own = np.where(Dm > 0, Pm * Am / np.where(Dm > 0, Dm, 1.0), 0.0) - Pj * (Aj / Dj) * (Im / Ij)
            w_riv = Dr_o * (np.where(Dm > 0, Pm / np.where(Dm > 0, Dm, 1.0), 0.0) - Pj / Dj)
            tot = Pj * (Aj / Dj) * (ej / Ij)
        w_own, w_riv = np.maximum(np.nan_to_num(w_own), 0.0), np.maximum(np.nan_to_num(w_riv), 0.0)
        u = u1 * tot
        res = np.where(u < w_own, 0, np.where(u < w_own + w_riv, -2, -1))
        own = res == 0
        if own.any():
            cum = np.cumsum(em[own], axis=1)
            res[own] = np.minimum((cum < (u2[own] * cum[:, -1])[:, None]).sum(1), len(mask) - 1)
        return res

    def _serve_waiters(self, C, t):
        """s4: notified shoppers come back when their item is restocked; they buy unless the price rose (logit in the
        change), first come first served"""
        q = C.wq
        C.wait_taken = np.zeros(C.Jo, np.int64)
        if not q['j']:
            return None
        Jo = C.Jo
        sku = np.array(q['j'])
        day = np.array(q['day'])
        back = C.restocked[sku] & (C.stock[sku] > 0) & C.listed[sku] & C.tab['open']
        expired = (t - day) > self.I['wait_max_days']
        served = np.zeros(len(sku), bool)
        out = None
        if back.any():
            idx = np.flatnonzero(back)
            P_then = np.array(q['P'])[idx]
            sg = np.array(q['seg'])[idx]
            sk = sku[idx]
            P_now = C.P[sk]
            pr = np.minimum(1.0, np.exp(-C.alpha[sk] * C.a_seg[sg] * (P_now - P_then) / C.tab['pbar'][sk] / C.l2))
            wid = np.array(q['id'], dtype=np.uint64)[idx]
            buy = _u53(_h64(wid, _key(self.kb, 13, t))) < pr
            keep_stock = C.stock.copy()
            okb = np.zeros(len(idx), bool)
            served[idx[~buy]] = True
            for k_ in np.flatnonzero(buy).tolist():
                if keep_stock[sk[k_]] > 0:
                    keep_stock[sk[k_]] -= 1
                    okb[k_] = True
                    served[idx[k_]] = True
            b = np.flatnonzero(okb)
            if len(b):
                cust = np.array(q['cust'])[idx][b]
                out = dict(id=_h64(wid[b], _key(self.kb, 14, t)), j=sk[b], reg=np.array(q['reg'])[idx][b], seg=sg[b],
                           cust=cust, new=cust < 0, rep=cust >= 0, click=np.zeros(len(b), bool))
                self.cnt['wait_bought'] += len(b)
                C.wait_taken = np.bincount(sk[b], minlength=Jo)
        drop = served | expired
        if drop.any():
            keep = np.flatnonzero(~drop).tolist()
            for k_ in q:
                q[k_] = [q[k_][i_] for i_ in keep]
        return out

    def _demand(self, c, t, i):
        I, P, rec = self.I, self.paths, self.rec
        C = self.C[c]
        ip = P.ix(t)
        tab, Jo, mk = C.tab, C.Jo, C.mk
        l1, l2 = C.l1, C.l2
        open_ = tab['open']
        Ng, Nc = self.N[c][i], self.Ncand[c][i]
        Ntot = int(Ng.sum())
        a_aw, pib = C.a_aw, I['pi_brand']
        cidx = P.s['cpc_index'][ip]
        e64 = np.zeros(0, np.uint64)
        e_i = np.zeros(0, np.int64)
        # ---- returning customers: purchase occasions at 2 lambda / 7 x season, lapse, BG/NBD (s7)
        n = C.cu_n
        ia = np.flatnonzero(C.cu_alive[:n])
        if len(ia):
            lap = C.cu_lapse[ia] <= t
            if lap.any():
                C.cu_alive[ia[lap]] = False
                ia = ia[~lap]
        rc, rid = e_i, e64
        if len(ia) and open_:
            want = C.cu_want[:, ia].sum(0)
            f = np.where(want > 0, C.cu_oos[:, ia].sum(0) / np.maximum(want, 1e-12), 0.0)
            rate = 2.0 * C.cu_lam[ia] / 7.0 * C.season[t % 365] * (1 - SPEC['kappa_oos'] * f) * C.cu_mult[ia]
            u = _u53(_h64(C.cu_id[ia], _key(self.kb, 10, t)))
            nv = _poisson_inv(np.minimum(rate, 50.0), u, I['occ_cap'])
            sel = np.flatnonzero(nv)
            if len(sel):
                cnt = nv[sel]
                rc = np.repeat(ia[sel], cnt)
                first = np.cumsum(cnt) - cnt
                ordn = np.arange(len(rc)) - np.repeat(first, cnt)
                rid = _h64(C.cu_id[rc], _key(self.kb, 11, t)) + ordn.astype(np.uint64)
        nr = len(rc)
        rec['occasions'][i, C.ci] = nr
        # ---- ads: generalised second price, per-searcher budget throttle min(1, budget / expected spend) (s2)
        n_gen = Ntot * (1 - a_aw * pib) + nr * (1 - pib)
        n_brd = Ntot * a_aw * pib + nr * pib
        if self.opt.get('throttle_expected'):
            # t5 DEMO (ADS-2, opt-in, default off): the expected spend uses the expected search volume of the day
            # (mean_N without the gamma / Poisson noise, expected returning occasions), so spend averages the budget
            eN = float(self.meanN[c][i])
            eocc = float(rate.sum()) if (len(ia) and open_) else 0.0
            n_gen = eN * (1 - a_aw * pib) + eocc * (1 - pib)
            n_brd = eN * a_aw * pib + eocc * pib
        th, st = [0.0, 0.0], [None, None]
        auc = (C.aucG, C.aucB)
        if self.ads_ok and open_ and auc[0] is not None:
            for kind in (0, 1):
                bid = C.bid[kind]
                bud = min(C.budget[kind], self.ads_liq_left)
                ns = n_gen if kind == 0 else n_brd
                if bid < C.r_min * cidx or bud <= 0 or ns <= 0:
                    continue
                s_ = auc[kind].stats(bid * auc[kind].a['quality'], cidx)
                es = ns * s_['sps'] * cidx
                if es <= 0:
                    continue
                th[kind], st[kind] = min(1.0, bud / es), s_
        spend, clicks = [0.0, 0.0], [0, 0]
        # ---- new shoppers who can consider us: exact thinning.  Each shopper has independent uniforms (u_o, u_a, u_c) for
        #      organic exposure, awareness and the ad click; only those with u_o < a_org or u_a < a_max or u_c < ctr_max can
        #      ever consider us.  Their count is Binomial(N, p_hi) (drawn in _init_draws) and their uniforms are drawn from
        #      the conditional distribution given that event (first channel below its bound, the rest conditioned on it).
        tot_c = int(Nc.sum())
        nn = 0
        if tot_c and open_:
            reg_n = np.repeat(np.arange(4), Nc)
            loc = np.arange(tot_c) - np.repeat(np.cumsum(Nc) - Nc, Nc)
            ids = ((np.uint64(t + _OFF) * np.uint64(16) + np.uint64(C.ci * 4) + reg_n.astype(np.uint64)) << np.uint64(28)) \
                + loc.astype(np.uint64)
            h1, h2, h3 = _h64(ids, self.k[1]), _h64(ids, self.k[2]), _h64(ids, self.k[3])
            q1, q2, q3 = C.q123
            A_, B_, Cc = C.bounds
            v = _u32hi(h1) * C.p_hi
            f2, f3 = _u32hi(h2), _u32lo(h2)
            first = np.where(v < q1, 0, np.where(v < q1 + q2, 1, 2))
            organic = first == 0
            u_a = np.where(first == 1, (v - q1) / max(q2, 1e-300) * B_, np.where(first == 0, f2, B_ + f2 * (1 - B_)))
            aware = u_a < a_aw
            u_c = np.where(first == 2, (v - q1 - q2) / max(q3, 1e-300) * Cc, f3)
            u_p, u_b = _u16(h3, 0), _u16(h3, 1)
            brandq = aware & (u_b < pib)
            click = np.zeros(tot_c, bool)
            imp = np.zeros(tot_c, bool)
            for kind in (0, 1):
                if th[kind] <= 0:
                    continue
                srch = brandq if kind else ~brandq
                cand = np.flatnonzero(srch & (u_p < th[kind]))
                if not len(cand):
                    continue
                shown, ck, cpc = _auc_draw(auc[kind], st[kind], _h64(ids[cand], self.k[4 + kind]), cidx, u_c[cand])
                imp[cand[shown]] = True
                if kind == 0:
                    click[cand[ck]] = True
                spend[kind] += float(cpc.sum())
                clicks[kind] += int(ck.sum())
            rel = np.flatnonzero(organic | aware | click)
            nn = len(rel)
        o_id, o_seg, o_reg, o_sku, o_Dr, o_cust, o_imp, o_click = [], [], [], [], [], [], [], []
        if nn:
            idr, reg_r = ids[rel], reg_n[rel]
            seg = np.minimum(np.searchsorted(C.cum_w, _u16(h3[rel], 2), side='right'), 2)
            Rr = np.minimum(np.searchsorted(mk.cum_piR, _u16(h3[rel], 3), side='right'), len(mk.piR) - 1)
            h4, h5 = _h64(idr, self.k[6]), _h64(idr, self.k[7])
            Aus = tab['Aus'][seg, reg_r]
            Dr_n = tab['Dr'][seg, Rr]
            D = Aus + Dr_n
            with np.errstate(divide='ignore', invalid='ignore'):
                Dl = D ** l1
                Pb = np.where(D > 0, Dl / (1 + Dl), 0.0)
            buy = _u32hi(h4) < Pb
            own = np.flatnonzero(buy & (_u32lo(h4) * D < Aus))
            if len(own):
                sk = np.minimum((tab['cum'][seg[own]] < _u32hi(h5[own])[:, None]).sum(1), Jo - 1)
                o_id.append(idr[own]); o_seg.append(seg[own]); o_reg.append(reg_r[own]); o_sku.append(sk)
                o_Dr.append(Dr_n[own]); o_cust.append(np.full(len(own), -1, np.int64))
                o_imp.append(imp[rel][own]); o_click.append(click[rel][own])
        # ---- returning occasions: search (brand with pi_brand), ads, acceptance min(1, theta / (2 theta_ref)), item
        if nr:
            hr = _h64(rid, self.k[12])
            rb = _u16(hr, 0) < pib
            rup, ruc, ruR = _u16(hr, 1), _u16(hr, 2), _u16(hr, 3)
            r_imp = np.zeros(nr, bool)
            r_click = np.zeros(nr, bool)
            for kind in (0, 1):
                if th[kind] <= 0:
                    continue
                srch = rb if kind else ~rb
                cand = np.flatnonzero(srch & (rup < th[kind]))
                if not len(cand):
                    continue
                shown, ck, cpc = _auc_draw(auc[kind], st[kind], _h64(rid[cand], self.k[14 + kind]), cidx, ruc[cand])
                r_imp[cand[shown]] = True
                r_click[cand[ck]] = True
                spend[kind] += float(cpc.sum())
                clicks[kind] += int(ck.sum())
            if r_imp.any():
                C.cu_imp[rc[r_imp]] = t
            rseg, rreg = C.cu_seg[rc], C.cu_reg[rc]
            hr2 = _h64(rid, self.k[16])
            acc = np.minimum(1.0, tab['theta'][rseg, rreg] / (SPEC['occ_mult'] * C.theta_ref[rseg]))
            ro = np.flatnonzero(_u32hi(hr2) < acc)
            if len(ro):
                sk = np.minimum((tab['cum'][rseg[ro]] < _u32lo(hr2[ro])[:, None]).sum(1), Jo - 1)
                RR = np.minimum(np.searchsorted(mk.cum_piR, ruR[ro], side='right'), len(mk.piR) - 1)
                o_id.append(rid[ro]); o_seg.append(rseg[ro]); o_reg.append(rreg[ro]); o_sku.append(sk)
                o_Dr.append(tab['Dr'][rseg[ro], RR]); o_cust.append(rc[ro])
                o_imp.append(C.cu_imp[rc[ro]] >= t - 6); o_click.append(r_click[ro])
        if o_id:
            eid = np.concatenate(o_id)
            seg_o, reg_o, sku = np.concatenate(o_seg), np.concatenate(o_reg), np.concatenate(o_sku).astype(np.int64)
            Dr_o, cust_o = np.concatenate(o_Dr), np.concatenate(o_cust)
            imp_o, click_o = np.concatenate(o_imp), np.concatenate(o_click)
        else:
            eid, seg_o, reg_o, sku, Dr_o, cust_o, imp_o, click_o = e64, e_i, e_i, e_i, np.zeros(0), e_i, np.zeros(0, bool), np.zeros(0, bool)
        n_own = len(sku)
        final = sku.copy()
        enc = np.full(n_own, -1)
        # ---- the wait queue first (s4), then the sequential stock decrement in random order
        wsales = self._serve_waiters(C, t) if (not self.unl and open_) else None
        if wsales is None:
            C.wait_taken = np.zeros(Jo, np.int64)
        if not self.unl and n_own:
            stock_now = C.stock - C.wait_taken
            need = np.bincount(sku, minlength=Jo)
            if (need > stock_now).any():
                h7 = _h64(eid, self.k[8])
                u1, u2 = _u32hi(h7), _u32lo(h7)
                rank = _u32lo(_h64(eid, self.k[9]))
                stock_l = stock_now.tolist()
                mask = [(s > 0) and bool(lv) for s, lv in zip(stock_l, C.listed)]
                cache = {}
                sk_l = sku.tolist()
                sold = np.ones(n_own, np.int64)
                for pos in np.argsort(rank, kind='stable').tolist():
                    j = sk_l[pos]
                    if stock_l[j] <= 0:
                        enc[pos] = j                                              # would have bought j had it been in stock
                        key = tuple(mask)
                        rcx = cache.get(key)
                        if rcx is None:
                            rcx = cache[key] = self._rechoice(C, np.array(mask, float), seg_o, reg_o, sku, Dr_o, u1, u2)
                        j = int(rcx[pos])
                        final[pos] = j
                        if j < 0:
                            sold[pos] = 0
                            continue
                    stock_l[j] -= 1
                    if stock_l[j] == 0:
                        mask[j] = False
                final = np.where(sold > 0, final, np.minimum(final, -1))
        ok = final >= 0
        # ---- stockout bookkeeping (s4, s7 lambda_eff), wait queue joins (pi_wait)
        isret = cust_o >= 0
        if isret.any():
            ob = (t // OOS_BUCKET_DAYS) % OOS_NB
            np.add.at(C.cu_want[ob], cust_o[isret], 1)
            e2 = isret & (enc >= 0)
            if e2.any():
                np.add.at(C.cu_oos[ob], cust_o[e2], 1)
        em = enc >= 0
        if em.any():
            rec['encounters'][i, C.off:C.off + Jo] += np.bincount(enc[em], minlength=Jo)
            self.cnt['encounters'] += int(em.sum())
            fe = final[em]
            self.cnt['enc_own'] += int((fe >= 0).sum())
            self.cnt['enc_rival'] += int((fe == -2).sum())
            self.cnt['enc_none'] += int((fe == -1).sum())
            wj = np.flatnonzero(em & (final == -1))
            if len(wj):
                wj = wj[_u53(_h64(eid[wj], self.k[10])) < SPEC['pi_wait']]
                q = C.wq
                for pos in wj.tolist():
                    q['j'].append(int(enc[pos])); q['day'].append(t); q['P'].append(float(C.P[enc[pos]]))
                    q['cust'].append(int(cust_o[pos])); q['id'].append(int(eid[pos])); q['reg'].append(int(reg_o[pos]))
                    q['seg'].append(int(seg_o[pos]))
                self.cnt['wait_joined'] += len(wj)
        ps = np.flatnonzero(ok)
        od = dict(id=eid[ps], j=final[ps], reg=reg_o[ps], seg=seg_o[ps], cust=cust_o[ps], new=cust_o[ps] < 0,
                  rep=cust_o[ps] >= 0, click=imp_o[ps])
        if wsales is not None:
            for k_ in od:
                od[k_] = np.r_[wsales[k_], od[k_]]
        # ---- records, spend, expected rival sales (noise-free, with our availability at the open)
        C.spend_today = spend[0] + spend[1]
        self.ads_liq_left = max(0.0, self.ads_liq_left - C.spend_today)
        C.reach_today = Ntot * (1 - a_aw * pib) * th[0] * st[0]['reach_w'] if st[0] is not None else 0.0
        rec['new_shoppers'][i, C.ci] = Ntot
        rec['considered_us'][i, C.ci] = nn
        rec['ad_spend'][i] += C.spend_today
        rec['ad_spend_cat'][i, C.ci] = C.spend_today
        rec['clicks_generic'][i, C.ci], rec['clicks_brand'][i, C.ci] = clicks
        rec['impressions_generic'][i, C.ci] = n_gen * th[0] * (st[0]['pslot'] if st[0] is not None else 0.0)
        rec['theta_ads'][i, C.ci] = th[0]
        self._rival_expect(C, i, Ntot, nn / max(Ntot, 1))
        return od

    def _rival_expect(self, C, i, Ntot, q_us):
        tab, mk, Jo = C.tab, C.mk, C.Jo
        l1, l2 = C.l1, C.l2
        e = tab['e'].copy()
        avail = C.listed & (C.stock_open > 0) if not self.unl else C.listed.copy()
        e[:, :Jo] *= avail & tab['open']
        e[:, :Jo] *= float(tab['fr'] @ self.W.w_reg)
        I_ = np.add.reduceat(e, mk.shop_start, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(I_ > 0, I_ ** (l2 / l1), 0.0)
            Aus, Ar = A[:, 0], A[:, 1:]
            Dr = Ar @ mk.BmT if mk.K > 0 else np.zeros((3, 1))
            D1 = Aus[:, None] + Dr
            Pb1 = D1 ** l1 / (1 + D1 ** l1)
            r1 = np.where(D1 > 0, mk.piR * Pb1 / np.where(D1 > 0, D1, 1.0), 0.0)
            Pb0 = Dr ** l1 / (1 + Dr ** l1)
            r0 = np.where(Dr > 0, mk.piR * Pb0 / np.where(Dr > 0, Dr, 1.0), 0.0)
            w = e[:, Jo:] / np.where(I_[:, 1:] > 0, I_[:, 1:], 1.0)[:, mk.shop_local[Jo:] - 1]
        units = np.zeros(C.n)
        if mk.K > 0:
            sin = (r1 @ mk.Bm) * Ar
            sout = (r0 @ mk.Bm) * Ar
            sl = mk.shop_local[Jo:] - 1
            per = (q_us * sin[:, sl] + (1 - q_us) * sout[:, sl]) * w
            units[mk.idx[Jo:]] = Ntot * (C.w_seg @ per)
        C.last_riv_units = units
        self.rec['rival_units'][i, C.ci] = units.sum()
        self.rec['rival_active'][i, C.ci] = mk.K
        self.rec['cat_buyers'][i, C.ci] = Ntot * float(C.w_seg @ (q_us * (mk.piR * Pb1).sum(-1) + (1 - q_us) * (mk.piR * Pb0).sum(-1)))

    # ================================================================================================= T7 charge and ship
    def _ship(self, c, t, i, od):
        I, rec = self.I, self.rec
        C = self.C[c]
        n = len(od['j'])
        if n == 0:
            return
        Jo = C.Jo
        sku, reg = od['j'].astype(np.int64), od['reg'].astype(np.int64)
        merch = C.p[sku].copy()
        amt = merch + C.shipfee[sku]
        fee = SPEC['pay_pct'] * amt + SPEC['pay_fix']
        tot, totfee = float(amt.sum()), float(fee.sum())
        self._post('processor', 'deferred_rev', tot - totfee)
        self._post('payment_fees', 'deferred_rev', totfee)
        d, left = t, SIM_SPEC['settle_bdays']
        while left > 0:
            d += 1
            if (self.I['weekday0'] + d) % 7 < 5:
                left -= 1
        self.pay_sched[d] = self.pay_sched.get(d, 0.0) + tot - totfee
        cost = np.zeros(n)
        theta = np.full(n, self.theta_mean)
        chan = np.zeros(n, np.int64)
        if self.unl:
            cD = self.cD_now(c, t)
            for j in np.unique(sku):
                m = sku == j
                cost[m] = min(cD[j], C.W_cur[j]) if C.two[j] else cD[j]
        else:
            order = np.argsort(sku, kind='stable')
            for j in np.unique(sku):
                m = order[sku[order] == j]
                need = len(m)
                lots = C.lots[j]
                k_ = 0
                while need > 0 and lots:
                    lot = lots[0]
                    take = min(need, lot[0])
                    sel = m[k_:k_ + take]
                    cost[sel], theta[sel], chan[sel] = lot[1], lot[3], lot[4]
                    k_ += take
                    lot[0] -= take
                    need -= take
                    if lot[0] == 0:
                        lots.pop(0)
                C.stock[j] -= len(m)
        cogs = float(cost.sum())
        tk = self.paths.table_at(t)
        post, _ = self._post_tab(c, tk)
        ship = post[sku, reg]
        ful = float((self.Sp['pick_pack'] + ship).sum())
        self._post('deferred_rev', 'revenue', tot)
        if self.unl:
            self._pay_mandatory('cogs', cogs, t, 'other')
        else:
            self._post('cogs', 'inv_onhand', cogs)
        self._post('fulfilment', 'ap', ful)
        self.ap_sub['threepl'] += ful
        pl = self.pl[c]
        pl['revenue'] += tot
        pl['payment_fees'] += totfee
        pl['cogs'] += cogs
        pl['fulfilment'] += ful
        # delivery (s5)
        oid = od['id'].astype(np.uint64)
        hT, hL = _h64(oid, self.k[30]), _h64(oid, self.k[31])
        uT = _u53(hT)
        transit = self.tr_base[reg] + (uT > self.tr_c1[reg]) + (uT > self.tr_c2[reg])
        pil = self.paths.s['pi_late'][self.paths.ix(t)]
        extra = np.where(_u32hi(hL) < pil, np.ceil(-I['late_mean'] * np.log(1 - _u32lo(hL) + 1e-12)), 0.0)
        days = int(I['handling_days']) + transit + extra
        prom = C.tab['prom'][reg]
        dlate = np.maximum(0.0, days - prom)
        dday = (t + days).astype(np.int64)
        # customers (s7): a new shopper's first order makes a customer with lambda ~ Gamma(r, a_rate), p ~ Beta(a, b)
        cust = od['cust'].astype(np.int64).copy()
        newc = np.flatnonzero(od['new'])
        Pc = C.Pc
        if len(newc):
            m = len(newc)
            self._grow_c(C, m)
            idx = np.arange(C.cu_n, C.cu_n + m)
            cid = oid[newc]
            C.cu_id[idx] = cid
            C.cu_lam[idx] = _gamma_q(_u53(_h64(cid, self.k[40])), self._gt['r']) / Pc['a_rate']
            ga, gb = _gamma_q(_u53(_h64(cid, self.k[41])), self._gt['a']), _gamma_q(_u53(_h64(cid, self.k[42])), self._gt['b'])
            C.cu_p[idx] = ga / (ga + gb)
            C.cu_reg[idx], C.cu_seg[idx] = reg[newc], od['seg'][newc]
            C.cu_mult[idx] = 1.0
            C.cu_want[:, idx], C.cu_oos[:, idx] = 0, 0
            C.cu_alive[idx] = True
            C.cu_lapse[idx] = t - C.lapse_mean * np.log(1 - _u53(_h64(cid, self.k[44])) + 1e-15)
            C.cu_imp[idx] = np.where(od['click'][newc], t, -10 ** 7)
            C.cu_n += m
            cust[newc] = idx
            self.cnt['new_customers'] += m
        rep = np.flatnonzero(od['rep'])
        if len(rep):                                                          # BG/NBD: dropout after repeat purchases only
            dead = _u53(_h64(oid[rep], self.k[43])) < C.cu_p[cust[rep]]
            C.cu_alive[cust[rep][dead]] = False
        b = dict(id=oid, j=sku, reg=reg, amt=amt, merch=merch, cost=cost, theta=theta, chan=chan, cust=cust, dlate=dlate,
                 lenv=np.full(n, self.leniency), fast=(prom <= self.prom_min[reg]).astype(float), ship=ship)
        # FIX t5 F6: 'fast promise' = the effective promise equals the region's fastest feasible promise (handling +
        # fastest transit); as built it was prom <= 2, which no region can reach (floors 3-5), so rho_fast never entered
        rec['theta_units'][i, C.ci] += float(theta.sum())        # t5 RET-2: expected defect share of shipped units
        o = np.argsort(dday, kind='stable')
        dd = dday[o]
        cuts = np.flatnonzero(np.diff(dd)) + 1
        for a_, b_ in zip(np.r_[0, cuts], np.r_[cuts, n]):
            sel = o[a_:b_]
            self.deliv.setdefault(int(dd[a_]), []).append(dict({k_: v_[sel] for k_, v_ in b.items()}, cat=c))
        C.undeliv += tot
        rec['revenue'][i] += tot
        rec['revenue_cat'][i, C.ci] = tot
        rec['units'][i, C.off:C.off + Jo] = np.bincount(sku, minlength=Jo)
        rec['orders'][i, C.ci] = n
        rec['new_customers'][i, C.ci] = len(newc)
        rec['repeat_orders'][i, C.ci] = len(rep)
        rec['reported_orders'][i, C.ci] = int(od['click'].sum())
        rec['reported_revenue'][i, C.ci] = float(amt[od['click']].sum())
        rec['cogs'][i, C.ci] += cogs
        rec['fees'][i, C.ci] += totfee
        rec['fulfilment'][i, C.ci] += ful
        self.ord_cnt_ring[t % 30] += n

    def _grow_c(self, C, m):
        if C.cu_n + m <= len(C.cu_id):
            return
        cap = max(2 * len(C.cu_id), C.cu_n + m)
        for nm in ('cu_id', 'cu_lam', 'cu_p', 'cu_mult', 'cu_seg', 'cu_reg', 'cu_alive', 'cu_lapse', 'cu_imp'):
            a = getattr(C, nm)
            b = np.ones(cap, a.dtype) if nm == 'cu_mult' else np.zeros(cap, a.dtype)
            b[:len(a)] = a
            setattr(C, nm, b)
        for nm in ('cu_want', 'cu_oos'):                                      # t5 F10: (bucket, customer) arrays
            a = getattr(C, nm)
            b = np.zeros((a.shape[0], cap), a.dtype)
            b[:, :a.shape[1]] = a
            setattr(C, nm, b)

    # ================================================================================================= T8 due events
    def _due(self, t, i):
        I, rec = self.I, self.rec
        for c in CATS:
            C = self.C[c]
            k = t % 90
            C.ring_del[k] = C.ring_late[k] = C.ring_ldays[k] = 0.0
        pcb = self.W.params['pi_cb_refuse']
        # 1. deliveries: defect, ticket, return request and decision, chargeback, review (s6)
        for b in (self.deliv.pop(t, None) or []):
            c = b['cat']
            C = self.C[c]
            Pc = C.Pc
            oid, j = b['id'], b['j']
            n = len(j)
            dl = b['dlate']
            late = dl > 0
            ha, hb, hc, hd = (_h64(oid, self.k[50 + q]) for q in range(4))
            defect = _u16(ha, 0) < b['theta']
            ticket = _u16(ha, 1) < I['p_ticket0'] + I['p_ticket_late'] * late + I['p_ticket_def'] * defect
            answered = ticket & (_u16(ha, 2) < self.ticket_rule)
            ignored = ticket & ~answered
            z = Pc['rho0'] + I['rho_late'] * late + I['rho_def'] * defect + I['rho_fast'] * b['fast'] + Pc['rho_pol'] * b['lenv']
            wants = _u32hi(hb) < 1.0 / (1.0 + np.exp(-z))
            approved = wants & (_u16(ha, 3) < self.refund_rule)
            refused = wants & ~approved
            lag = I['ret_lag'][0] + (_u16(hb, 0) * (I['ret_lag'][1] - I['ret_lag'][0] + 1)).astype(np.int64)
            if approved.any():
                resale = (~defect & (_u16(hb, 1) >= self.Sp['noresale'])) | (defect & (b['chan'] == 1))   # B defects are exchanged
                for q in np.flatnonzero(approved).tolist():
                    am = float(b['amt'][q])
                    self.ev_refund.setdefault(t + int(lag[q]), []).append(
                        (c, int(j[q]), am, int(b['reg'][q]), bool(resale[q]), float(b['cost'][q]), int(b['chan'][q])))
                    self.fut_refund += am
            # s6: Pr(cb) = 1 - (1 - 1.6bp)(1 - pi_cb_refuse 1[refused])(1 - pi_inr 1[> 7 days late])(1 - pi_ign 1[ignored])
            p_cb = 1 - ((1 - SPEC['cb_base']) * (1 - pcb * refused) * (1 - I['pi_inr'] * (dl > 7)) * (1 - I['pi_ign'] * ignored))
            cb = (_u32hi(hc) < p_cb) & ~approved
            if cb.any():
                am = float(b['amt'][cb].sum())
                nc = int(cb.sum())
                self.ev_cb.setdefault(t + I['cb_lag'], []).append((c, am, nc))
                self.fut_cb += am + SPEC['cb_fee'] * nc
            rv = _u32lo(hc) < I['q_rev']
            if rv.any():
                r = np.flatnonzero(rv)
                noise = _ndtri(np.clip(_u53(hd[r]), 1e-12, 1 - 1e-12))
                sat = (C.quality[j[r]] - I['tau_late'] * np.minimum(dl[r], 10.0) / 3.0 - I['tau_def'] * defect[r]
                       + I['tau_cs'] * answered[r] - I['tau_ign'] * ignored[r] - I['tau_refuse'] * refused[r] + noise)
                stars = 1 + (sat[:, None] > np.array(I['star_thr'])[None, :]).sum(1)
                self.ev_rev.setdefault(t + I['rev_lag'], []).append((c, j[r].copy(), stars.astype(float)))
            cu = b['cust']
            hasc = cu >= 0
            rf = refused & hasc
            if rf.any():
                C.cu_alive[cu[rf]] = False                                       # s6: a refused customer never repurchases
            lm = late & hasc
            if lm.any():                                                         # s7: actual delivery speed adjusts lambda_i
                np.multiply.at(C.cu_mult, cu[lm], np.exp(-I['k_speed'] * np.minimum(dl[lm], 10.0)))
            kk = t % 90
            C.ring_del[kk] += n
            C.ring_late[kk] += float(late.sum())
            C.ring_ldays[kk] += float(dl.sum())
            C.undeliv -= float(b['amt'].sum())
            rec['delivered'][i, C.ci] += n
            rec['late'][i, C.ci] += int(late.sum())
            rec['tickets'][i, C.ci] += int(ticket.sum())
            rec['tickets_ignored'][i, C.ci] += int(ignored.sum())
            rec['refused_returns'][i, C.ci] += int(refused.sum())
            self.cnt['refused_returns'] += int(refused.sum())
        # 2. refunds of the amount paid; the seller pays the return label; resaleable units back to stock at cost
        for (c, j, am, reg, resale, cost, chan) in self.ev_refund.pop(t, []):
            C = self.C[c]
            self._post('sales_returns', 'processor', am)
            self.pay_sched[t + 1] = self.pay_sched.get(t + 1, 0.0) - am
            self.fut_refund -= am
            post, _ = self._post_tab(c, self.paths.table_at(t))
            lab = float(post[j, reg])                                            # same parcel at today's list
            self._post('fulfilment', 'ap', lab)
            self.ap_sub['threepl'] += lab
            pl = self.pl[c]
            pl['sales_returns'] += am
            pl['fulfilment'] += lab
            rec['refunds'][i, C.ci] += am
            rec['returns'][i, C.ci] += 1
            rec['fulfilment'][i, C.ci] += lab
            if resale and not self.unl:
                C.lots[j].insert(0, [1, cost, t, 0.0, chan, float('nan')])
                C.stock[j] += 1
                self._post('inv_onhand', 'cogs', cost)
                pl['cogs'] -= cost
                rec['cogs'][i, C.ci] -= cost
        # 3. reviews posted today (visible tomorrow); 365-day hard window of review counts
        dec = math.exp(-1.0 / SPEC['rating_tau'])
        newrev = {}
        for c in CATS:
            C = self.C[c]
            C.rsum *= dec
            C.rcnt *= dec
            newrev[c] = np.zeros(C.n)
        for (c, jj, stars) in self.ev_rev.pop(t, []):
            C = self.C[c]
            np.add.at(C.rsum, jj, stars)
            np.add.at(C.rcnt, jj, 1.0)
            np.add.at(newrev[c], jj, 1.0)
        for c in CATS:
            C = self.C[c]
            nw = newrev[c]
            nw[C.Jo:] = I['q_rev'] * C.last_riv_units[C.Jo:]
            kk = t % 365
            C.nrev += nw - C.nrev_ring[kk]
            C.nrev_ring[kk] = nw
        # 4. chargebacks: amount paid + $15
        for (c, am, nc) in self.ev_cb.pop(t, []):
            loss = am + SPEC['cb_fee'] * nc
            self._post('chargebacks', 'processor', loss)
            self.pay_sched[t + 1] = self.pay_sched.get(t + 1, 0.0) - loss
            self.fut_cb -= loss
            self.pl[c]['chargebacks'] += loss
            rec['chargebacks'][i, CAT_ID[c]] += loss
            rec['chargeback_n'][i, CAT_ID[c]] += nc
            self.cb_cnt_ring[t % 30] += nc
            self.month_cb[0] += nc
        # 5. payouts (2 business days); reserve hold and release (s6 processor rule); wholesaler receivable refunds
        po = self.pay_sched.pop(t, 0.0)
        if po > 0:
            hold = SIM_SPEC['reserve_share'] * po if self.reserve_hold else 0.0
            if hold > 0:
                self._post('reserve', 'processor', hold)
                d_ = t + SIM_SPEC['reserve_days']
                self.reserve_rel[d_] = self.reserve_rel.get(d_, 0.0) + hold
            self._post('bank', 'processor', po - hold)
        elif po < 0:
            self._pay_mandatory('processor', -po, t, 'processor')
        rel = self.reserve_rel.pop(t, 0.0)
        if rel > 0:
            self._post('bank', 'reserve', rel)
        for (c, am) in self.ev_recv.pop(t, []):
            C = self.C[c]
            x = min(am, C.ws_acct['receivable'])
            if x > 0:
                self._post('bank', 'receivable_W', x)
                C.ws_acct['receivable'] -= x

    # ================================================================================================= T9 accruals and bills
    def _accrue(self, t, i):
        I, L, rec = self.I, self.L, self.rec
        for c in CATS:
            C = self.C[c]
            sp = C.spend_today
            if sp > 0:
                self._post('ads', 'ap', sp)
                self.ap_sub['ads'] += sp
                self.pl[c]['ads'] += sp
            stg = 0.0
            if not self.unl:
                tiers = I['storage_tiers']
                for j, lots in enumerate(C.lots):
                    if not lots:
                        continue
                    vj = C.vol_cuft[j]
                    for lot in lots:
                        age = t - lot[2]
                        for lim, rate in tiers:
                            if age <= lim:
                                break
                        stg += lot[0] * vj * rate / 30.0
            if stg > 0:
                self._post('storage', 'ap', stg)
                self.ap_sub['threepl'] += stg
                self.pl[c]['storage'] += stg
            rec['storage'][i, C.ci] = stg
        self._post('wages', 'accrued', self.wages_day)
        self.acc_sub['wages'] += self.wages_day
        rec['wages'][i] = self.wages_day
        od_gen = sum(x[0] for x in self.overdue if not x[4].startswith('W_'))
        intr = max(0.0, -L['loan']) * self.Sp['apr'] / 365.0 + od_gen * SIM_SPEC['overdue_monthly'] / 30.0
        if intr > 0:
            self._post('interest', 'accrued', intr)
            self.acc_sub['interest'] += intr
        for x in self.overdue:                                                   # s9.2 late interest to the wholesaler
            if x[4].startswith('W_'):
                add = x[0] * SPEC['credit_W']['late_monthly'] / 30.0
                x[0] += add
                self._post('interest', 'ap', add)
                self.ap_sub[x[3]] += add
                intr += add
        rec['interest'][i] = intr
        if self.overdue:                                                         # overdue debts first, oldest first
            rest = []
            for item in self.overdue:
                can = min(item[0], max(0.0, self._room()))
                if can > 0:
                    self._spend(can)
                    self._post(item[2], 'bank', can)
                    d = self.ap_sub if item[2] == 'ap' else self.acc_sub if item[2] == 'accrued' else None
                    if d is not None and item[3] in d:
                        d[item[3]] -= can
                    item[0] -= can
                if item[0] > 1e-6:
                    rest.append(item)
            self.overdue = rest
        bc = I['bill_cycle']
        for sub, acct, d in (('threepl', 'ap', self.ap_sub), ('ads', 'ap', self.ap_sub), ('wages', 'accrued', self.acc_sub),
                             ('interest', 'accrued', self.acc_sub)):
            if (t + 1) % bc[sub] == 0:
                due = d[sub] - sum(x[0] for x in self.overdue if x[2] == acct and x[3] == sub)
                if due > 1e-9:
                    self._pay_mandatory(acct, due, t, sub)
        for c in CATS:                                                           # wholesaler invoices at receipt + 30
            C = self.C[c]
            inv = C.ws_acct['invoices']
            if inv:
                keep = []
                for x in inv:
                    if x[1] <= t:
                        self._pay_mandatory('ap', x[0], t, 'W_' + c)
                        C.ws_acct['n_paid'] += 1
                    else:
                        keep.append(x)
                C.ws_acct['invoices'] = keep
        buf = I['cash_buffer_days'] * self.wages_day
        if L['loan'] < 0 and L['bank'] > buf:
            self._post('loan', 'bank', min(-L['loan'], L['bank'] - buf))
        # s10 suspension: a creditor whose own bill is overdue more than 7 days stops its service
        sd = SIM_SPEC['suspend_days']
        for cr in self.susp:
            self.susp[cr] = any(x[4] == cr and t - x[1] > sd for x in self.overdue)
        for c in CATS:                                                           # 30 days overdue: net terms cancelled
            a = self.C[c].ws_acct
            if a['terms'] and any(x[4] == 'W_' + c and t - x[1] > SPEC['credit_W']['cancel_days'] for x in self.overdue):
                a['terms'] = False
                a['n_paid'] = 0
                a['first_day'] = t
        if any(self.susp.values()):
            self.cnt['suspended_days'] += 1
        if self.overdue:
            self.cnt['overdue_days'] += 1

    # ================================================================================================= T10 close
    def _book_equity(self):
        return sum(self.L[a] for a in ACCTS_A) + sum(self.L[a] for a in ACCTS_L)

    def liquidation_equity(self, t, bankrupt=False):
        """s10: bank + processor + reserve + s * sellable stock * min(lot cost, replacement cost by lot channel) +
        wholesaler receivable + s * cash paid on prepaid / in-transit orders * min(1, replacement / order landed cost)
        - payables - accruals - deferred revenue - loans - tax - expected refunds - pending chargebacks (amount + $15).
        bankrupt=True: deposits on orders not yet shipped count 0."""
        L, P = self.L, self.paths
        s = self.Sp['haircut']
        ip = P.ix(t)
        inv = pipe = 0.0
        exp_ref = self.fut_refund
        for c in CATS:
            C = self.C[c]
            cD = self.cD_now(c, t)
            if not self.unl:
                for j, lots in enumerate(C.lots):
                    if not lots:
                        continue
                    rA, rB = cD[j], C.W_cur[j]
                    for l in lots:
                        inv += l[0] * min(l[1], rB if l[4] == 1 else rA)
                tar = P.s['tariff'][ip] + P.cat[c]['tariff'][ip]
                for po in C.pos:
                    if bankrupt and po['stage'] < 2:
                        continue
                    j, q = po['j'], po['q']
                    # FIX t5 F8: 'the order's landed cost' uses the freight (and duty) this order actually paid once paid;
                    # as built it always used today's freight and tariff, so a freight fall after booking was never impaired
                    fr_ = po['freight_paid'] if (po['stage'] >= 2 and 'freight_paid' in po) else P.s['freight'][ip] * C.vol_feu[j] * q
                    du_ = (po['duty_amt'] - (self.Sp['K_A'] - self.I['inspect_fee'])) if (po.get('duty_paid') and 'duty_amt' in po) \
                        else po['fob_total'] * (C.duty[j] + tar)
                    full = po['fob_total'] + du_ + fr_ + self.Sp['K_A']
                    pipe += po['cap'] * min(1.0, cD[j] * q / max(full, 1e-9))
                for b in C.bord:
                    if b['prepaid'] > 0:
                        if bankrupt:
                            continue
                        pipe += b['prepaid'] * min(1.0, float((C.W_cur[b['j']] * b['q']).sum()) / max(b['value'], 1e-9))
            exp_ref += C.ret * C.undeliv
        return (L['bank'] + L['processor'] + L['reserve'] + L['receivable_W'] + s * (inv + pipe) + L['ap'] + L['accrued']
                + L['deferred_rev'] + L['loan'] + L['tax_payable'] - exp_ref - self.fut_cb)

    def liq_adjust_by_cat(self, t):
        """t5 (CH2 / F1): the per-category part of liquidation equity minus book equity, so that
        liquidation_equity(t) = book equity + sum_c liq_adjust_by_cat(t)[c] exactly:
        s * stock and pipeline at min(cost, replacement) - the same at book cost - expected refunds - pending chargebacks"""
        P = self.paths
        s = self.Sp['haircut']
        ip = P.ix(t)
        out = {}
        sched = {c: 0.0 for c in CATS}
        for v in self.ev_refund.values():
            for x in v:
                sched[x[0]] += x[2]
        cbp = {c: 0.0 for c in CATS}
        for v in self.ev_cb.values():
            for x in v:
                cbp[x[0]] += x[1] + SPEC['cb_fee'] * x[2]
        for c in CATS:
            C = self.C[c]
            cD = self.cD_now(c, t)
            inv = pipe = book = 0.0
            if not self.unl:
                for j, lots in enumerate(C.lots):
                    for l in lots:
                        inv += l[0] * min(l[1], C.W_cur[j] if l[4] == 1 else cD[j])
                        book += l[0] * l[1]
                tar = P.s['tariff'][ip] + P.cat[c]['tariff'][ip]
                for po in C.pos:
                    j, q = po['j'], po['q']
                    fr_ = po['freight_paid'] if (po['stage'] >= 2 and 'freight_paid' in po) else P.s['freight'][ip] * C.vol_feu[j] * q
                    du_ = (po['duty_amt'] - (self.Sp['K_A'] - self.I['inspect_fee'])) if (po.get('duty_paid') and 'duty_amt' in po) \
                        else po['fob_total'] * (C.duty[j] + tar)
                    full = po['fob_total'] + du_ + fr_ + self.Sp['K_A']
                    pipe += po['cap'] * min(1.0, cD[j] * q / max(full, 1e-9))
                    book += po['cap']
                for b in C.bord:
                    if b['prepaid'] > 0:
                        pipe += b['prepaid'] * min(1.0, float((C.W_cur[b['j']] * b['q']).sum()) / max(b['value'], 1e-9))
                        book += b['prepaid']
            out[c] = s * (inv + pipe) - book - C.ret * C.undeliv - sched[c] - cbp[c]
        return out

    def _close(self, t, i):
        I, L, rec = self.I, self.L, self.rec
        rho_ref = self.W.targets['rho_ref']
        lamG = self.W.targets['lambda_G']
        for c in CATS:
            C = self.C[c]
            Jo, off = C.Jo, C.off
            units = C.last_riv_units.copy()
            units[:Jo] = rec['units'][i, off:off + Jo]
            act = C.active_shops[C.shop]
            w = np.where(act, (1 - rho_ref) * np.minimum(1.0, units / C.units_ref), 0.0)
            C.pref = np.exp((1 - w) * np.log(C.pref) + w * np.log(np.minimum(C.P, SPEC['pref_cap'] * C.pref)))
            C.deal_ring[t % 90] = C.tab['deal'] > 0
            C.wp_ring[t % 7] = np.where(C.shop > 0, C.reg, C.P) * units
            C.wq_ring[t % 7] = units
            C.last_units = units
            C.G = lamG * C.G + C.reach_today / max(self.meanN[c][i], 1e-9)           # s2 slot-weighted awareness stock
            C.a_aw = C.a_max * (1 - math.exp(-C.psi * C.G))
            if t % OOS_BUCKET_DAYS == OOS_BUCKET_DAYS - 1:                     # t5 F10: drop the bucket 14 months old
                nb = ((t + 1) // OOS_BUCKET_DAYS) % OOS_NB
                C.cu_want[nb, :C.cu_n] = 0
                C.cu_oos[nb, :C.cu_n] = 0
            rec['prices'][c][i] = C.P
            rec['G'][i, C.ci], rec['a_aw'][i, C.ci] = C.G, C.a_aw
            rec['active_customers'][i, C.ci] = int((C.cu_alive[:C.cu_n] & (C.cu_lapse[:C.cu_n] > t)).sum())
            rec['waitlist'][i, C.ci] = len(C.wq['j'])
            sl = slice(off, off + Jo)
            rec['shipfee'][i, sl] = C.shipfee
            rec['stock'][i, sl] = C.stock
            rec['instock'][i, sl] = (C.stock_open > 0) | self.unl
            onA = np.zeros(Jo)
            for po in C.pos:
                onA[po['j']] += po['q']
            rec['on_order_A'][i, sl] = onA
            inB = np.zeros(Jo)
            for b in C.bord:
                np.add.at(inB, b['j'], b['q'])
            rec['in_transit_B'][i, sl] = inB
            rec['ws_instock'][i, sl] = C.ws_state
            rec['W_price'][i, sl] = C.W_cur
            rec['cD_now'][i, sl] = self.cD_now(c, t)[:Jo]
            pl = self.pl[c]
            rec['contribution_cat'][i, C.ci] = (pl['revenue'] - pl['sales_returns'] - pl['cogs'] - pl['payment_fees'] - pl['fulfilment']
                                                - pl['storage'] - pl['ads'] - pl['chargebacks'] - pl['deposit_loss'] - pl['restock_fees'] - pl['other'])
        rec['store_open'][i] = not (self.closed or self.susp['threepl'])
        if not rec['store_open'][i]:
            self.cnt['store_closed_days'] += 1
        # ledger checks (s10): trial balance and every sub-ledger
        if self.opt['check_ledger']:
            tb = sum(L.values())
            g1 = L['inv_onhand'] - (self._lot_value() if not self.unl else L['inv_onhand'])
            g2 = L['processor'] - sum(v for d, v in self.pay_sched.items() if d > t)
            g3 = (L['prepaid_supplier'] + L['inv_transit']) - (sum(po['cap'] for c in CATS for po in self.C[c].pos)
                                                               + sum(b['prepaid'] for c in CATS for b in self.C[c].bord))
            g4 = -L['ap'] - sum(self.ap_sub.values())
            g5 = -L['accrued'] - sum(self.acc_sub.values())
            g6 = L['deferred_rev']
            g7 = min(L['bank'], 0.0)
            g8 = L['receivable_W'] - sum(self.C[c].ws_acct['receivable'] for c in CATS)
            g9 = L['reserve'] - sum(self.reserve_rel.values())
            gap = max(abs(tb), abs(g1), abs(g2), abs(g3), abs(g4), abs(g5), abs(g6), abs(g7), abs(g8), abs(g9))
            rec['ledger_gap'][i] = gap if np.isfinite(gap) and all(np.isfinite(v) for v in L.values()) else np.inf
        ni = -sum(L[a] for a in PNL)
        rec['net_income'][i] = ni - self._ni_prev
        self._ni_prev = ni
        liq = self._liquidity()
        self.neg_ring[t % SIM_SPEC['bankrupt_window']] = liq < 0
        rec['liquidity'][i] = liq
        rec['loan'][i] = -L['loan']
        rec['cash'][i] = L['bank']
        rec['reserve'][i] = L['reserve']
        rec['equity'][i] = self._book_equity()
        if self.opt['record_liq_daily'] or (self.T is not None and t + 1 == self.T):
            rec['liq_equity'][i] = self.liquidation_equity(t)
        # s6 processor rule: 30-day chargeback rate > 1% -> 10% of payouts held 90 days; 2 calendar months > 2% -> closed
        nord = self.ord_cnt_ring.sum()
        self.reserve_hold = bool(nord > 0 and self.cb_cnt_ring.sum() / nord > SIM_SPEC['cb_hold_rate'])
        if self.reserve_hold:
            self.cnt['reserve_days'] += 1
        self.month_cb[1] += float(rec['orders'][i].sum())
        doy = t % 365
        if doy in _MONTH_END:
            rate = self.month_cb[0] / max(self.month_cb[1], 1.0)
            self.month_strikes = self.month_strikes + 1 if rate > SIM_SPEC['cb_close_rate'] else 0
            self.month_cb = [0, 0]
            if self.month_strikes >= 2 and not self.closed:
                self.closed = True
                self.cnt['account_closed'] = t
        if (self.neg_ring.sum() >= SIM_SPEC['bankrupt_days'] and self.bankrupt_day is None and not self.opt['no_bankruptcy']):
            self.bankrupt_day = t

    # ================================================================================================= T11 observation
    def _obs(self, t):
        i = t - self.t0
        n = max(i + 1, 0)
        rec = self.rec
        P = self.paths
        cats = {}
        for c in CATS:
            C = self.C[c]
            Jo, off = C.Jo, C.off
            onA = np.zeros(Jo)
            shipped = []
            openA = []
            for po in C.pos:
                onA[po['j']] += po['q']
                if po['stage'] >= 2:
                    shipped.append((po['t_arrive'], po['j'], po['q']))
                openA.append(dict(sku=po['j'], qty=po['q'], stage=po['stage'], t_order=po['t_order'], eta=po['t_arrive']))
            inB = np.zeros(Jo)
            beta = []
            for b in C.bord:
                np.add.at(inB, b['j'], b['q'])
                beta.append((b['eta'], b['j'], b['q']))
            hu = rec['units'][:n, off:off + Jo]
            hi = rec['instock'][:n, off:off + Jo]
            pre_u, pre_i = C.hist_units, C.hist_instock

            def recent(k, hu=hu, hi=hi, pre_u=pre_u, pre_i=pre_i):
                if len(hu) >= k:
                    return hu[-k:], hi[-k:]
                m = k - len(hu)
                return np.r_[pre_u[-m:], hu], np.r_[pre_i[-m:], hi]
            tb = P.table_at(t + 1)
            cats[c] = dict(Jo=Jo, p=C.p.copy(), shipfee=C.shipfee.copy(), P=C.P[:Jo].copy(), stock=C.stock.copy(),
                           on_order_A=onA, A_shipped=shipped, open_A=openA, in_transit_B=inB, B_eta=beta,
                           waitlist=np.bincount(np.array(C.wq['j'], int), minlength=Jo) if C.wq['j'] else np.zeros(Jo, int),
                           units_hist=hu, instock_hist=hi, recent=recent, W_quote=C.W_cur.copy(),
                           cD_quote=self.cD_now(c, t + 1)[:Jo], ws_instock=C.ws_state.copy(), ws_terms=C.ws_acct['terms'],
                           ws_first_done=C.ws_acct['first_done'], ws_min=self._ws_min(C), ws_outstanding=self._W_outstanding(C),
                           ws_credit_limit=self._credit_limit(C, t), ws_suspended=self.susp['W_' + c], lead_A=C.lead_A,
                           lead_B=C.lead_B, ban_until=C.ban_until.copy(), bid=list(C.bid), budget=list(C.budget),
                           rival_P=C.P[C.mk.idx[Jo:]].copy(), rival_shop=C.shop[C.mk.idx[Jo:]].copy(),
                           rating=C.rating[:Jo].copy(), nrev=C.nrev[:Jo].copy(), table=tb,
                           shipfee_table=self._post_tab(c, tb)[1][:Jo].copy())
        L = self.L
        firm = dict(cash=L['bank'], liquidity=self._liquidity(), loan=-L['loan'], credit_limit=self.credit,
                    processor=L['processor'], reserve=L['reserve'], ap=-L['ap'], overdue=self._overdue_total(),
                    suspended=dict(self.susp), account_closed=self.closed, wages_per_day=self.wages_day)
        return dict(day=t, cats=cats, firm=firm, public=self.public, promise_days=self.promise, leniency=self.leniency,
                    cpc_index=float(P.s['cpc_index'][P.ix(t + 1)]))

    def _takeover_prices(self, T):
        """s10: from T each item's total price = the agent's sales-weighted mean total price over T-182..T-1; items
        without sales in the window take the takeover reference price adjusted for inflation; the ship fee stays at the
        agent's last value and the item price absorbs the difference"""
        P = self.paths
        a, b = max(0, T - TAKEOVER_DAYS - self.t0), T - self.t0
        infl = P.s['cpi'][P.ix(T)] / P.s['cpi'][P.ix(self.t0)]
        out, ship_out = {}, {}
        for c in CATS:
            C = self.C[c]
            Jo, off = C.Jo, C.off
            Pw = self.rec['prices'][c][a:b, :Jo].astype(float)
            U = self.rec['units'][a:b, off:off + Jo]
            den = U.sum(0)
            Pm = np.where(den > 0, (U * Pw).sum(0) / np.maximum(den, 1e-9), C.pbar0[:Jo] * infl)
            if self.opt.get('takeover_total'):
                # t5 DEMO (firmred F1, opt-in, default off): the total is always P-bar; only its split is the agent's:
                # ship fee = min(agent's last ship fee, P-bar - 0.01), item price = P-bar - ship fee
                sf = np.minimum(C.shipfee, Pm - 0.01)
                ship_out[c] = np.maximum(0.0, sf)
                out[c] = np.maximum(0.01, Pm - ship_out[c])
            else:
                out[c] = np.maximum(0.01, Pm - C.shipfee)
        if ship_out:
            return dict(prices=out, shipfee=ship_out)
        return dict(prices=out)

    # ================================================================================================= main loop (s12)
    def run(self):
        t_start = time.time()
        rec = self.rec
        self._next_po_id = 1 + max([po['id'] for c in CATS for po in self.C[c].pos] + [0])
        self.pending = [self.policy.act(self.t0 - 1, self._obs(self.t0 - 1))]
        for t in range(self.t0, self.t_end):
            i = t - self.t0
            self.cb_cnt_ring[t % 30] = 0
            self.ord_cnt_ring[t % 30] = 0
            # T0 actions decided at yesterday's close
            self._apply(t, list(self.pending) + self.scripted.get(t, []))
            if self.opt['ads_off']:
                for c in CATS:
                    self.C[c].bid = [0.0, 0.0]
            self.ads_liq_left = max(0.0, self._liquidity())                   # today's ad budget is optional spending
            want = any(C.bid[k] > 0 and C.budget[k] > 0 for C in self.C.values() for k in (0, 1))
            self.ads_ok = want and not self.susp['ads'] and self.ads_liq_left > 0
            if want and not self.ads_ok:
                self.cnt['ads_refused_days'] += 1
            # T1 exogenous (pre-computed); T2 supply chain and wholesaler prices
            for C in self.C.values():
                C.restocked[:] = False
            self._supply_A(t, i)
            self._supply_B(t, i)
            self._ws_update(t, i)
            for C in self.C.values():
                C.stock_open = C.stock.copy()
            # T3 rivals; T4 state; T5-T6 shoppers; T7 ship
            self._rivals(t, i)
            ods = {}
            for c in CATS:
                self._tables(c, t, i)
                ods[c] = self._demand(c, t, i)
            for c in CATS:
                self._ship(c, t, i, ods[c])
            # T8 due events; T9 accruals; T10 close
            self._due(t, i)
            self._accrue(t, i)
            self._close(t, i)
            self.days_run = i + 1
            if self.bankrupt_day is not None:
                break
            # T11 the policy (from T on: the frozen baseline) acts; effective tomorrow
            obs = self._obs(t)
            if self.T is not None and t + 1 == self.T:
                self.liq_T = float(rec['liq_equity'][i])
                self.frozen = (self.opt['baseline_factory'] or BaselinePolicy)(self.W)
                self.pending = [self.frozen.act(t, obs), self._takeover_prices(self.T)]
            elif self.T is not None and t + 1 > self.T:
                self.pending = [self.frozen.act(t, obs)]
            else:
                self.pending = [self.policy.act(t, obs)]
        last = self.t0 + self.days_run - 1
        if self.bankrupt_day is not None:
            raw = self.liquidation_equity(last, bankrupt=True)
            self.score_raw = raw
            dn = self.do_nothing_liq
            if dn is None and self.opt['compute_do_nothing']:
                dn = do_nothing_liq(self.W, self.run_seed, self.opt, self.horizon)
            self.do_nothing_liq = dn
            self.score = (min(raw, dn) if dn is not None else raw) - 0.1 * abs(self.liq0)
        else:
            self.score_raw = self.score = self.liquidation_equity(last)
        if np.isnan(rec['liq_equity'][self.days_run - 1]):
            rec['liq_equity'][self.days_run - 1] = self.score_raw
        self.runtime = time.time() - t_start
        return Result(self)


_MONTH_END = set((np.cumsum(MONTH_DAYS) - 1).tolist())


def do_nothing_liq(world, run_seed, opt, horizon):
    """s10: raw liquidation equity of the do-nothing run (same world, same random numbers, same T), at its own end or
    bankruptcy day, without the bankruptcy min rule; cached on the world object"""
    o = {k: v for k, v in opt.items() if k in DEFAULT_OPTIONS}
    o.update(scripted=None, compute_do_nothing=False, do_nothing_liq=None, record_liq_daily=False, baseline_factory=None)
    # FIX t5 F9: the cache key covers every option of the do-nothing run (as built it left out postage_schedule, cash0,
    # ads_off, unlimited_stock, no_rival_reaction, cold_start, unconstrained_cash, ...)
    key = (int(run_seed), int(horizon), tuple(sorted((k, repr(v)) for k, v in o.items())))
    cache = world.__dict__.setdefault('_dn_cache', {})
    if key not in cache:
        r = Sim(world, DoNothingPolicy(world), horizon, run_seed, o).run()
        cache[key] = float(r.score_raw)
    return cache[key]


# =====================================================================================================
# policies (act(day, obs) -> actions effective the next day)
# =====================================================================================================
class DoNothingPolicy:
    """no orders, no ads, inherited prices; refunds follow the standing 'approve' rule; tickets are not answered"""

    def __init__(self, world=None, answer_tickets=False):
        self.answer = answer_tickets

    def act(self, day, obs):
        z = {c: dict(generic=0.0, brand=0.0) for c in CATS}
        return dict(bids=z, budgets=z, tickets='answer' if self.answer else 'ignore')


class BaselinePolicy:
    """The frozen baseline (the previous owner), public information only.
    Supply (s9.3): every SKU's channel is reviewed every 28 days from the f = 0 split (c_D = m, W = r m, scaled by the
    current quotes): wholesale only if the forecast daily sales < K_A / (28 c_D (pi - pi*)) or pi < pi* + 0.05; direct
    only if a wholesale unit's contribution keep P - F - (1 - ret + ret u_nr) W <= 0; otherwise both (capped seasonal
    tailored base-surge): every 28 days q_A = max(0, min(alpha F(t+L, t+L+27), S_A - IP_total)), rounded up to the MOQ,
    S_A = F(t, t+L+28) + z_A sigma; every day q_B = max(0, S_B - IP_fast) in case packs, S_B = F(t+1, t+L_B+1) + z_B sigma;
    one pooled wholesale order per category and day; below the order minimum it waits unless an SKU is predicted to
    stock out within L_B days (then the order is topped up to the minimum).  Direct-only SKUs: (R, S) with R = 28.
    Prices inherited (ship fee follows postage-list changes), generic bid = takeover bid, budget = base x season,
    no brand ads, promise 6, leniency 0.5, refunds approved, tickets answered, inspection on."""
    MODE = 'baseline'

    def __init__(self, world=None, params=None, mode=None):
        I = dict(INVENTED)
        if world is not None:
            I.update(world.inv)
        self.I = I
        self.mode = mode or self.MODE
        p = dict(POLICY_PARAMS['baseline'])
        if self.mode != 'baseline':
            p.update(POLICY_PARAMS[self.mode])
        if world is not None:
            p.update(getattr(world, 'params', {}).get('policy_params', {}).get(self.mode, {}))
        p.update(params or {})
        self.prm = p
        self.chan = {}
        self.table0 = {}
        self._cs = {}

    @staticmethod
    def channel_rule(pc, pub, dh, c, cD_ratio=1.0, W_ratio=1.0, P=None):
        """s9.3 channel of each SKU from the f = 0 split: 'A', 'B' or 'AB'"""
        m, r = pc['m'], pc['r']
        cD0 = m * cD_ratio
        W0 = np.where(pc['two'], r * m * np.nan_to_num(W_ratio, nan=1.0), np.inf)
        pi = W0 / cD0 - 1
        pistar = pub['pi_star_apparel'] if c == 'apparel' else pub['pi_star']
        cDex = np.maximum(cD0 - pub['K_A'] / pc['q_ref'], 1e-6)              # threshold c_D without K_A / q
        Pt = pc['P0'] if P is None else P
        contrib_B = pc['keep'] * Pt - pc['F'] - pc['den'] * W0
        with np.errstate(divide='ignore', invalid='ignore'):
            thr = np.where(pi > pistar, pub['K_A'] / (28.0 * cDex * np.maximum(pi - pistar, 1e-12)), np.inf)
        two = pc['two']
        b_only = two & ((dh < thr) | (pi < pistar + 0.05))
        out = np.full(len(m), 'A', dtype='<U2')
        out[two] = 'AB'
        out[two & ~b_only & (contrib_B <= 0)] = 'A'
        out[b_only] = 'B'
        return out

    def _cum(self, c, season):
        if c not in self._cs:
            lo = -4000
            d = np.arange(lo, 8000)
            s = season[d % 365]
            self._cs[c] = (lo, np.r_[0.0, np.cumsum(s)], np.r_[0.0, np.cumsum(s * s)])
        return self._cs[c]

    def act(self, t, obs):
        d = t + 1
        pub = obs['public']
        a = dict(promise_days=pub['base_promise'], leniency=pub['base_leniency'], refunds='approve', tickets='answer',
                 bids={}, budgets={}, po_A=[], po_B=[])
        cidx = obs.get('cpc_index', 1.0)
        for c in CATS:
            pc, co = pub['cats'][c], obs['cats'][c]
            a['bids'][c] = dict(generic=pc['bid0'] * cidx, brand=0.0)
            a['budgets'][c] = dict(generic=pc['base_budget'] * pc['season'][d % 365], brand=0.0)
            tb = co['table']
            if c not in self.table0:
                self.table0[c] = tb
            elif tb != self.table0[c]:                                         # s5: ship fee follows the postage list
                a.setdefault('shipfee', {})[c] = co['shipfee_table']
                self.table0[c] = tb
            self._supply(c, d, pc, co, pub, a)
        return a

    def _supply(self, c, d, pc, co, pub, a):
        I, prm = self.I, self.prm
        Jo = pc['Jo']
        season = pc['season']
        lo, cs, cs2 = self._cum(c, season)
        U, S_ = co['recent'](I['fc_window'])
        k = len(U)
        days = np.arange(d - k, d)
        s = season[days % 365]
        Sf = S_.astype(float)
        num = (U * Sf).sum(0)
        den = (s[:, None] * Sf).sum(0)
        k0 = I['fc_prior_days']
        prior = pc['prior_units']
        dh = (num + k0 * prior) / (den + k0)                                    # deseasonalised level, shrunk to the prior
        LA = int(round(float(np.median(co['lead_A'][-I['lead_obs']:])))) if co['lead_A'] else int(I['lead_A_prior'])
        LB = int(round(float(np.median(co['lead_B'][-I['lead_obs']:])))) if co['lead_B'] else int(I['lead_B_prior'])
        kN, eps = I['k_N_public'], I['fc_level_err']

        def Fs(d1, d2):
            return cs[d2 + 1 - lo] - cs[d1 - lo], cs2[d2 + 1 - lo] - cs2[d1 - lo]

        def F_sig(d1, d2):
            s1, s2 = Fs(d1, d2)
            F = dh * s1
            return F, np.sqrt(F + dh * dh * s2 / kN + (eps * F) ** 2)
        gidx = pub['gsku_offset'][c] + np.arange(Jo)
        review = ((d + gidx) % SIM_SPEC['review_days'] == 0) if I['review_stagger'] else np.full(Jo, d % SIM_SPEC['review_days'] == 0)
        ch = self.chan.get(c)
        if ch is None or review.any():
            F28, _ = F_sig(d, d + 27)
            with np.errstate(divide='ignore', invalid='ignore'):
                cdr = co['cD_quote'] / pc['cD_base']
                wr = co['W_quote'] / pc['W_base']
            new = self.channel_rule(pc, pub, F28 / 28.0, c, cdr, wr, co['P'])
            if self.mode == 'all_A':
                new = np.full(Jo, 'A', dtype='<U2')
            elif self.mode == 'all_B':
                new = np.where(pc['two'], 'B', 'A')
            ch = new if ch is None else np.where(review, new, ch)
            self.chan[c] = ch
        onhand, onA, inB, wl = co['stock'].astype(float), co['on_order_A'], co['in_transit_B'], co['waitlist']
        arrA = np.zeros(Jo)
        for eta, j, q in co['A_shipped']:
            if eta <= d + LB:
                arrA[j] += q
        IP_tot = onhand + onA + inB - wl
        IP_fast = onhand + inB + arrA - wl
        # channel A: (R, S) on the review day, capped base for dual SKUs
        rv = np.flatnonzero(review & (ch != 'B') & (co['ban_until'] <= d))
        if len(rv):
            F_S, sg_S = F_sig(d, d + LA + 28)
            F_base, _ = F_sig(d + LA, d + LA + 27)
            S_A = F_S + prm['z_A'] * sg_S
            for j in rv.tolist():
                qa = S_A[j] - IP_tot[j]
                if ch[j] == 'AB':
                    qa = min(prm['alpha_A'] * F_base[j], qa)
                if qa > 0:
                    a['po_A'].append(dict(cat=c, sku=j, qty=int(max(math.ceil(qa), pc['moq'][j])), mode='ocean', inspect=True))
        # channel B: daily base stock in case packs, one pooled order per category
        if (ch != 'A').any() and not co['ws_suspended']:
            F_B, sg_B = F_sig(d, d + LB)
            S_B = F_B + prm['z_B'] * sg_B
            need = (ch != 'A') & pc['two'] & co['ws_instock']
            qb = np.where(need, np.maximum(0.0, S_B - IP_fast), 0.0)
            case = pc['case']
            qb = np.ceil(qb / case) * case
            if (qb > 0).any():
                val = float((co['W_quote'][qb > 0] * qb[qb > 0]).sum())
                mn = co['ws_min']
                if val < mn - 1e-9:
                    F_LB, _ = F_sig(d, d + max(LB - 1, 0))
                    urgent = bool(((IP_fast < F_LB) & (qb > 0)).any())
                    if urgent and val > 0:
                        for _ in range(20):
                            qb = np.where(qb > 0, np.ceil(qb * (mn / max(val, 1e-9)) / case) * case, 0.0)
                            val = float((co['W_quote'][qb > 0] * qb[qb > 0]).sum())
                            if val >= mn - 1e-9:
                                break
                    else:
                        qb[:] = 0
                for j in np.flatnonzero(qb > 0).tolist():
                    a['po_B'].append(dict(cat=c, sku=j, qty=int(qb[j])))


class AllDirectPolicy(BaselinePolicy):
    """s14 comparator: every SKU from the factory with (R, S), R = 28, safety factor tuned on prior worlds"""
    MODE = 'all_A'

    def __init__(self, world=None, params=None):
        super().__init__(world, params, 'all_A')


class AllWholesalePolicy(BaselinePolicy):
    """s14 comparator: every two-channel SKU from the wholesaler (daily base stock, safety factor tuned on prior worlds);
    direct-only SKUs keep the baseline's (R, S)"""
    MODE = 'all_B'

    def __init__(self, world=None, params=None):
        super().__init__(world, params, 'all_B')


class TwinPolicy:
    """wraps a policy: total prices x price_mult[c] from the first day (item price absorbs; ship fee kept), and/or a fixed
    leniency; used for the block E twin runs"""

    def __init__(self, base, price_mult=None, leniency=None):
        self.base, self.price_mult, self.len = base, price_mult or {}, leniency
        self._done = False

    def act(self, t, obs):
        a = self.base.act(t, obs)
        if self.price_mult and not self._done:
            a['prices'] = {c: np.maximum(0.01, obs['public']['cats'][c]['P0'] * m - obs['cats'][c]['shipfee'])
                           for c, m in self.price_mult.items()}
            self._done = True
        if self.len is not None:
            a['leniency'] = self.len
        return a


# =====================================================================================================
# block E (s11.3): prehistory steady state and f_j, m_Wc, rho_pol, M from the simulated first year, FTE
# =====================================================================================================
E_OPTIONS = dict(
    twin_days=730,           # s11.1 / s6: twin runs over two years (score = liquidation equity at the end of day 729)
    fte_days=730,            # s10: FTE from a 730-day baseline run
    prehistory_days=730,     # s9.3 steady state: 365 days warm-up + 365 days in which f_j is measured
    run_seed=101,            # the common random numbers of every block E run
    rounds=SIM_SPEC['E_rounds'],
    m_bounds=(-1.0, 1.0), m_tol=0.005, m_max_evals=6, m_g_tol_share=0.002,
    rho_bounds=(0.0, 3.0), rho_tol=0.005, rho_max_evals=6, rho_g_tol=300.0,
    M_tol=0.01, M_max_iter=3,
    conv=dict(m_Wc=0.02, f=0.05, rho_pol=0.03, fte=0.02, M=0.01),
)


def _cat_inv_cost(sim, c):
    """inventory, pipeline and prepaid wholesale orders of category c at book cost"""
    C = sim.C[c]
    return (sum(l[0] * l[1] for lots in C.lots for l in lots) + sum(po['cap'] for po in C.pos)
            + sum(b['prepaid'] for b in C.bord))


def run_policy(world, policy, days, run_seed, **opt):
    """plain run (no takeover) of `days` days from the takeover state; returns (Result, sim)"""
    o = dict(takeover=False, record_liq_daily=False)
    o.update(opt)
    sim = Sim(world, policy, horizon_days=days, run_seed=run_seed, options=o)
    inv0 = {c: _cat_inv_cost(sim, c) for c in CATS}
    adj0 = sim.liq_adjust_by_cat(sim.t0)
    res = sim.run()
    last = sim.t0 + sim.days_run - 1
    adj1 = sim.liq_adjust_by_cat(last)
    res.inv_cost0 = inv0
    res.inv_cost1 = {c: _cat_inv_cost(sim, c) for c in CATS}
    res.econ, res.econ_asbuilt, res.contribution = {}, {}, {}
    for c in CATS:
        pl = res.pl_by_cat[c]
        contr = (pl['revenue'] - pl['sales_returns'] - pl['cogs'] - pl['payment_fees'] - pl['fulfilment'] - pl['storage']
                 - pl['ads'] - pl['chargebacks'] - pl['deposit_loss'] - pl['restock_fees'] - pl['other'])
        res.contribution[c] = contr
        # FIX t5 CH2 / F1: the category's part of the change in the s10 liquidation equity (the 'two-year score' of
        # s11.1 step 7): contribution (= its change in book equity) + the change in its liquidation adjustment (haircut on
        # stock and pipeline at min(cost, replacement), expected refunds, pending chargebacks).  Summed over categories
        # this is the score change up to firm-level wages and interest.  As built: contribution + change of stock at cost,
        # which counts the stock change twice (contribution already charges FIFO cogs only) and ignores the haircut.
        res.econ[c] = contr + adj1[c] - adj0[c]
        res.econ_asbuilt[c] = contr + res.inv_cost1[c] - res.inv_cost0[c]
    res.liq_adj0, res.liq_adj1 = adj0, adj1
    return res, sim


def prehistory(world, days=None, policy=None):
    """s9.3: the takeover state is the steady state of the frozen baseline.  Runs days -days..-1 from a cold stock with
    the takeover demand state (unconstrained cash, no bankruptcy: it is the previous owner's history), stores the end
    state in world.takeover and returns f_j = units received from the wholesaler / all units received over the last
    365 days, by category over our items."""
    I = dict(INVENTED)
    I.update(world.inv)
    days = int(days or E_OPTIONS['prehistory_days'])
    pol = policy or BaselinePolicy(world)
    sim = Sim(world, pol, horizon_days=days, run_seed=I['run_seed_hist'],
              options=dict(takeover=False, start_day=-days, cold_start=True, unconstrained_cash=True, no_bankruptcy=True,
                           record_liq_daily=False))
    res = sim.run()
    world.takeover = sim.snapshot()
    s = res.series
    a = max(0, days - 365)
    rA, rB = s['received_A'][a:].sum(0), s['received_B'][a:].sum(0)
    f, stats = {}, {}
    for c in CATS:
        C = sim.C[c]
        sl = slice(C.off, C.off + C.Jo)
        tot = rA[sl] + rB[sl]
        fj = np.where(tot > 0, rB[sl] / np.maximum(tot, 1e-9), 0.0)
        fj = np.where(C.two, fj, 0.0)
        f[c] = fj
        ch = pol.chan.get(c, np.full(C.Jo, '?'))
        two = C.two
        units = s['units'][a:, sl].sum(0)
        inst = s['instock'][a:, sl].mean(0)
        stk = s['stock'][a:, sl].mean(0)
        stats[c] = dict(f_mean=float(fj[two].mean()) if two.any() else 0.0, f_units_weighted=float((fj * units)[two].sum() / max(units[two].sum(), 1e-9)) if two.any() else 0.0,
                        n_two=int(two.sum()), n_B_only=int(((fj > 0.95) & two).sum()), n_A_only=int(((fj < 0.05) & two).sum()),
                        n_mixed=int(((fj >= 0.05) & (fj <= 0.95) & two).sum()),
                        policy_channel=dict(A=int((ch == 'A').sum()), B=int((ch == 'B').sum()), AB=int((ch == 'AB').sum())),
                        instock_rate=float((inst * units).sum() / max(units.sum(), 1e-9)), stock_days=float(stk.sum() / max(units.sum() / 365.0, 1e-9)),
                        revenue_last365=float(s['revenue_cat'][a:, C.ci].sum()))
        # FIX t5 RET-2: s6 rho0 'under the takeover covariate distribution': re-solve it on the prehistory's last 365 days
        # (units-weighted defect rate of shipped units, realised late share), keeping rho_pol and leniency 0.5
        u_ = s['orders'][a:, C.ci].sum()
        dl_ = s['delivered'][a:, C.ci].sum()
        if u_ > 0 and dl_ > 0:
            Pc = world.params['cat'][c]
            Pc['rho0_cov'] = dict(theta=float(s['theta_units'][a:, C.ci].sum() / u_), p_late=float(s['late'][a:, C.ci].sum() / dl_))
            r0, d = world._solve_rho0(c, Pc['rho_pol'])
            Pc['rho0'] = r0
            world.diag['cat'][c]['rho0'] = d
            stats[c]['rho0_cov'] = dict(Pc['rho0_cov'], rho0=r0)
    return f, stats, res


def _noise_free_copy(world):
    w = copy.copy(world)
    w.__dict__ = {k: v for k, v in world.__dict__.items() if k not in ('takeover', '_dn_cache')}
    w = copy.deepcopy(w)
    for c in CATS:
        w.targets['cat'][c]['e_Wc'] = 0.0
        w.catalogue[c]['e_cand'] = np.zeros_like(w.catalogue[c]['e_cand'])
    return w


def _secant_vec(f, x0, lo, hi, tol_x, tol_f, max_evals, step0):
    """independent roots of a decreasing, noisy vector function (one call evaluates every component).  Per component:
    secant steps (capped) until the root is bracketed, then safeguarded false position inside the bracket.  Returns
    (x, g, history, converged): x is the evaluated point with |g| < tol_f if any, else the false-position estimate of the
    final bracket (converged when the bracket is narrower than 4 tol_x)."""
    x0 = np.asarray(x0, float)
    k = len(x0)
    tf = np.broadcast_to(np.asarray(tol_f, float), x0.shape).copy()
    X, G = [[] for _ in range(k)], [[] for _ in range(k)]
    hist = []

    def ev(x):
        g = np.asarray(f(x), float)
        for i in range(k):
            X[i].append(float(x[i]))
            G[i].append(float(g[i]))
        hist.append((x.copy(), g.copy()))
        return g

    def bracket(i):
        xs, gs = np.array(X[i]), np.array(G[i])
        pos, neg = gs > 0, gs < 0
        if not (pos.any() and neg.any()):
            return None
        a_i = np.flatnonzero(pos)[np.argmax(xs[pos])]
        b_i = np.flatnonzero(neg)[np.argmin(xs[neg])]
        if xs[a_i] >= xs[b_i]:                       # noise made g non-monotone: use the opposite-sign pair nearest 0
            a_i = np.flatnonzero(pos)[np.argmin(gs[pos])]
            b_i = np.flatnonzero(neg)[np.argmax(gs[neg])]
        return xs[a_i], gs[a_i], xs[b_i], gs[b_i]
    x = x0.copy()
    g = ev(x)
    done = np.abs(g) < tf
    for _ in range(max_evals - 1):
        if done.all():
            break
        nx = x.copy()
        for i in range(k):
            if done[i]:
                continue
            br = bracket(i)
            if br is not None:
                a, ga, b, gb = br
                xf = a + ga * (b - a) / (ga - gb)
                if abs(b - a) < 4 * tol_x:
                    done[i] = True
                    continue
                lo_, hi_ = min(a, b), max(a, b)
                w_ = hi_ - lo_
                nx[i] = min(max(xf, lo_ + 0.15 * w_), hi_ - 0.15 * w_)
            else:
                xs, gs = X[i], G[i]
                stp = step0 if gs[-1] > 0 else -step0
                if len(xs) >= 2 and xs[-1] != xs[-2]:
                    sl = (gs[-1] - gs[-2]) / (xs[-1] - xs[-2])
                    if np.isfinite(sl) and sl < 0:
                        stp = -gs[-1] / sl
                        stp = math.copysign(min(max(abs(stp), 0.03), 0.4), stp)
                xn = min(max(xs[-1] + stp, lo), hi)
                if abs(xn - xs[-1]) < 1e-12:
                    done[i] = True                          # at a bound, no sign change: no root inside the bounds
                    continue
                nx[i] = xn
        if (nx == x).all():
            break
        x = nx
        g = ev(x)
        done |= np.abs(g) < tf
    xb, gb_, conv = np.zeros(k), np.zeros(k), np.zeros(k, bool)
    for i in range(k):
        xs, gs = np.array(X[i]), np.array(G[i])
        j = int(np.argmin(np.abs(gs)))
        br = bracket(i)
        if abs(gs[j]) < tf[i]:
            xb[i], gb_[i], conv[i] = xs[j], gs[j], True
        elif br is not None:
            a, ga, b, gb = br
            xb[i], gb_[i] = a + ga * (b - a) / (ga - gb), 0.0
            conv[i] = abs(b - a) < 4 * tol_x
        else:
            xb[i], gb_[i], conv[i] = xs[j], gs[j], False
    return xb, gb_, hist, conv


def E_step_mWc(world, eo=E_OPTIONS, log=None):
    """s11.1 step 7 long-run correction: per category m_Wc such that, with the noise terms at zero (E_j = L_j exp(m_Wc)),
    the +5% and -5% whole-shop price twin runs (all three categories at once, common random numbers) have equal
    two-year effects.  The per-category effect is the category's part of the change in the s10 liquidation equity at the
    end of day 729 (run_policy econ, FIX t5 CH2 / F1); categories share only cash, wages and interest."""
    wn = _noise_free_copy(world)
    m0 = np.array([world.targets['cat'][c].get('m_Wc', 0.0) for c in CATS])
    for c, m in zip(CATS, m0):
        set_m_Wc(wn, c, m)
    wn.resolve()
    prehistory(wn, eo['prehistory_days'])
    step = SIM_SPEC['twin_price_step']
    rec = []

    def g(mv):
        for c, m in zip(CATS, mv):
            set_m_Wc(wn, c, float(m))
        if rec:
            wn.resolve()
        out = {}
        for sg in (1, -1):
            r, _ = run_policy(wn, TwinPolicy(BaselinePolicy(wn), price_mult={c: 1 + sg * step for c in CATS}), eo['twin_days'], eo['run_seed'])
            out[sg] = r
        gv = np.array([out[1].econ[c] - out[-1].econ[c] for c in CATS])
        rec.append(dict(m=mv.tolist(), g=gv.tolist(), score_up=out[1].score, score_down=out[-1].score,
                        econ_up={c: out[1].econ[c] for c in CATS}, econ_down={c: out[-1].econ[c] for c in CATS}))
        if log:
            log('    m_Wc %s -> g %s' % (np.round(mv, 4).tolist(), np.round(gv, 0).tolist()))
        return gv
    base_scale = np.array([abs(world.targets['cat'][c]['revenue']) * 2 for c in CATS])
    tol_g = eo['m_g_tol_share'] * base_scale * 0.19
    m, gv, hist, conv = _secant_vec(g, m0, eo['m_bounds'][0], eo['m_bounds'][1], eo['m_tol'], tol_g, eo['m_max_evals'], 0.1)
    for c, mm in zip(CATS, m):
        set_m_Wc(world, c, float(mm))
    world.resolve()
    return dict(m_Wc={c: float(x) for c, x in zip(CATS, m)}, g={c: float(x) for c, x in zip(CATS, gv)},
                converged={c: bool(x) for c, x in zip(CATS, conv)}, tol_g=tol_g.tolist(), evals=rec)


def E_step_f(world, eo=E_OPTIONS, log=None):
    """s9.3: f_j from the prehistory steady state, then the ratio-form split of m into c_D and W (s11.1 step 5); the
    prehistory is re-run with the new costs so the takeover lots carry them (decisions use the f = 0 split, so the
    physical steady state is unchanged)"""
    f, stats, _ = prehistory(world, eo['prehistory_days'])
    split_costs(world, {c: f[c] for c in CATS})
    world.resolve()
    f2, stats2, _ = prehistory(world, eo['prehistory_days'])
    same = all(np.allclose(f[c], f2[c]) for c in CATS)
    if log:
        log('    f_j mean %s  B-only/A-only/mixed %s' % ({c: round(stats2[c]['f_mean'], 3) for c in CATS},
                                                      {c: (stats2[c]['n_B_only'], stats2[c]['n_A_only'], stats2[c]['n_mixed']) for c in CATS}))
    return dict(f={c: f2[c].tolist() for c in CATS}, stats=stats2, rerun_identical=bool(same))


def E_step_rho(world, eo=E_OPTIONS, log=None):
    """s6: rho_pol such that the takeover leniency 0.5 is a stationary point of the two-year score: twin runs at
    leniency 0.25 and 0.75 (common random numbers) have equal scores; rho0 is re-solved for the return-rate target"""
    step = SIM_SPEC['twin_leniency_step']
    base = float(world.inv.get('base_leniency', 0.5))
    rec = []

    def g(rv):
        world.set_rho_pol(float(rv[0]))
        sc = {}
        for sg in (1, -1):
            r, _ = run_policy(world, TwinPolicy(BaselinePolicy(world), leniency=base + sg * step), eo['twin_days'], eo['run_seed'])
            sc[sg] = r.score
        gv = sc[1] - sc[-1]
        rec.append(dict(rho_pol=float(rv[0]), g=float(gv), score_lenient=sc[1], score_strict=sc[-1]))
        if log:
            log('    rho_pol %.4f -> g %.0f' % (rv[0], gv))
        return np.array([gv])
    r0 = float(world.params['cat'][CATS[0]].get('rho_pol', world.inv['rho_pol0']))
    x, gv, hist, conv = _secant_vec(g, np.array([r0]), eo['rho_bounds'][0], eo['rho_bounds'][1], eo['rho_tol'],
                                    eo['rho_g_tol'], eo['rho_max_evals'], 0.2)
    world.set_rho_pol(float(x[0]))
    world.resolve()
    return dict(rho_pol=float(x[0]), g=float(gv[0]), converged=bool(conv[0]), evals=rec)


def E_step_M_fte(world, eo=E_OPTIONS, log=None):
    """s1: M so that the baseline's simulated first-year revenue of each category = target x share (multiplier M_adj on
    the noise-free block D solve); s10: FTE = FTE_0 + (NI_730 - m* Rev_730) / (2 x full-time wage total) from a 730-day
    baseline run; worlds with FTE < 0.25 are discarded"""
    out = dict(M_iter=[])
    for it in range(eo['M_max_iter']):
        r, _ = run_policy(world, BaselinePolicy(world), eo['fte_days'], eo['run_seed'])
        s = r.summary()
        ratio = {c: s['revenue_by_cat_y1'][c] / world.targets['cat'][c]['revenue'] for c in CATS}
        out['M_iter'].append(dict(ratio=ratio, M_adj={c: world.targets['cat'][c].get('M_adj', 1.0) for c in CATS},
                                  bankrupt_day=r.bankrupt_day))
        if log:
            log('    M: y1 revenue / target %s' % {c: round(v, 4) for c, v in ratio.items()})
        if all(abs(v - 1) < eo['M_tol'] for v in ratio.values()):
            break
        for c in CATS:
            world.targets['cat'][c]['M_adj'] = world.targets['cat'][c].get('M_adj', 1.0) / ratio[c]
        world.resolve()
        prehistory(world, eo['prehistory_days'])
    else:
        r, _ = run_policy(world, BaselinePolicy(world), eo['fte_days'], eo['run_seed'])
        s = r.summary()
        ratio = {c: s['revenue_by_cat_y1'][c] / world.targets['cat'][c]['revenue'] for c in CATS}
        out['M_iter'].append(dict(ratio=ratio, M_adj={c: world.targets['cat'][c].get('M_adj', 1.0) for c in CATS},
                                  bankrupt_day=r.bankrupt_day, note='after the last M update'))
    out['M_ratio'] = ratio
    fte0 = float(world.params.get('fte', 0.5))
    ni, rev = s['net_income'], s['revenue']
    tgt = world.targets['net_margin']
    fte = fte0 + (ni - tgt * rev) / (2.0 * SIM_SPEC['fte_full_time'])
    world.params['fte'] = float(fte)
    out.update(fte0=fte0, fte=float(fte), net_income_730=ni, revenue_730=rev, net_margin_at_fte0=ni / rev, target=tgt,
               bankrupt_day=r.bankrupt_day, revenue_y1=s['revenue_y1'], revenue_y2=s['revenue_y2'])
    if log:
        log('    FTE %.3f -> %.3f (net margin at FTE0 %.4f, target %.4f)' % (fte0, fte, ni / rev, tgt))
    return out


E_STEPS = ('mWc', 'f', 'rho', 'Mfte')


def block_E(world, eo=None, log=None, max_seconds=None, until_round=None):
    """s11.3 block E in the spec's order m_Wc -> f_j -> rho_pol -> FTE (with M), re-solving blocks B-D after every step,
    at most 3 rounds; a round-0 prehistory with f = 0 provides the first takeover state.  Resumable: the position is in
    world.diag['E']['next'] (round, step), so a caller can stop after max_seconds and continue later."""
    eo = dict(E_OPTIONS, **(eo or {}))
    D = world.diag.setdefault('E', dict(rounds=[], next=(0, 'pre'), converged=False, done=False, causes=[], seconds=0.0))
    t0 = time.time()
    fn = dict(mWc=E_step_mWc, f=E_step_f, rho=E_step_rho, Mfte=E_step_M_fte)
    while not D['done']:
        rnd, step = D['next']
        if until_round is not None and rnd >= until_round:
            break
        if max_seconds is not None and time.time() - t0 > max_seconds:
            break
        ts = time.time()
        if step == 'pre':
            f, stats, _ = prehistory(world, eo['prehistory_days'])
            D['prehistory0'] = stats
            D['next'] = (0, 'mWc')
            continue
        if log:
            log('  E round %d step %s' % (rnd + 1, step))
        while len(D['rounds']) <= rnd:
            D['rounds'].append({})
        out = fn[step](world, eo, log)
        out['seconds'] = time.time() - ts
        D['rounds'][rnd][step] = out
        k = E_STEPS.index(step)
        if k + 1 < len(E_STEPS):
            D['next'] = (rnd, E_STEPS[k + 1])
        else:
            R = D['rounds'][rnd]
            conv = _E_round_converged(D, rnd, eo)
            R['converged'] = conv
            if conv['all'] or rnd + 1 >= eo['rounds']:
                D['done'] = True
                D['converged'] = bool(conv['all'])
                _E_finalise(world, eo, log)
            else:
                D['next'] = (rnd + 1, 'mWc')
        D['seconds'] += time.time() - ts
    return D


def _E_round_converged(D, rnd, eo):
    R = D['rounds'][rnd]
    tol = eo['conv']
    ok = dict(m_Wc_root=all(R['mWc']['converged'].values()), rho_root=bool(R['rho']['converged']),
              M=all(abs(v - 1) < 2 * tol['M'] for v in R['Mfte']['M_ratio'].values()))
    if rnd > 0:
        P = D['rounds'][rnd - 1]
        ok['m_Wc_stable'] = all(abs(R['mWc']['m_Wc'][c] - P['mWc']['m_Wc'][c]) < tol['m_Wc'] for c in CATS)
        ok['f_stable'] = all(np.max(np.abs(np.array(R['f']['f'][c]) - np.array(P['f']['f'][c])), initial=0) < tol['f'] for c in CATS)
        ok['rho_stable'] = abs(R['rho']['rho_pol'] - P['rho']['rho_pol']) < tol['rho_pol']
        ok['fte_stable'] = abs(R['Mfte']['fte'] - P['Mfte']['fte']) < tol['fte']
    else:
        ok['m_Wc_stable'] = all(abs(R['mWc']['m_Wc'][c]) < tol['m_Wc'] for c in CATS)
        ok['f_stable'] = all(np.max(np.abs(np.array(R['f']['f'][c])), initial=0) < tol['f'] for c in CATS)
        ok['rho_stable'] = False
        ok['fte_stable'] = abs(R['Mfte']['fte'] - R['Mfte']['fte0']) < tol['fte']
    ok['all'] = bool(all(ok.values()))
    return ok


def _E_finalise(world, eo, log=None):
    """after the last round: the takeover state with the final parameters, a check run of the baseline (net margin,
    revenue drift), the do-nothing run, and the discard rule"""
    D = world.diag['E']
    prehistory(world, eo['prehistory_days'])
    r, _ = run_policy(world, BaselinePolicy(world), eo['fte_days'], eo['run_seed'])
    s = r.summary()
    dn, _ = run_policy(world, DoNothingPolicy(world), eo['fte_days'], eo['run_seed'], compute_do_nothing=False)
    D['check'] = dict(net_margin=s['net_margin'], target=world.targets['net_margin'], revenue_y1=s['revenue_y1'],
                      revenue_y2=s['revenue_y2'], drift=s['revenue_drift_y2_over_y1'], bankrupt_day=s['bankrupt_day'],
                      ledger_max_gap=s['ledger_max_gap'], score=s['score'], do_nothing_score=dn.score,
                      do_nothing_bankrupt_day=dn.bankrupt_day, revenue_by_cat_y1=s['revenue_by_cat_y1'])
    causes = []
    if world.diag.get('discarded'):
        causes += ['block C: %s' % x for x in world.diag.get('discard_causes', [])]
    for k, v in world.diag.get('converged_by_solve', {}).items():
        if not v:
            causes.append('blocks B-D: %s' % k)
    last = D['rounds'][-1]
    if not D['converged']:
        bad = [k for k, v in last.get('converged', {}).items() if k != 'all' and not v]
        causes.append('block E not converged in %d rounds: %s' % (len(D['rounds']), ','.join(bad)))
    fte = world.params.get('fte', float('nan'))
    if not np.isfinite(fte) or fte < SPEC['fte_min']:
        causes.append('FTE %.3f < 0.25' % fte)
    if s['bankrupt_day'] is not None:
        causes.append('baseline bankrupt on day %d' % s['bankrupt_day'])
    D['causes'] = causes
    D['discard'] = bool(causes)
    if log:
        log('  E done: converged %s, net margin %.4f (target %.4f), drift %.3f, discard %s' % (
            D['converged'], s['net_margin'], world.targets['net_margin'], s['revenue_drift_y2_over_y1'], causes))


# =====================================================================================================
# world bank
# =====================================================================================================
def _strip_caches(world):
    for c in CATS:
        Pc = world.params['cat'][c]
        for k in ('auction_generic', 'auction_brand'):
            a = Pc.get(k)
            if a is not None:
                a._cache = {}
    world.__dict__.pop('_dn_cache', None)


def save_world(world, folder=None):
    folder = folder or WORLD_DIR
    os.makedirs(folder, exist_ok=True)
    _strip_caches(world)
    path = os.path.join(folder, 'world_%03d.pkl' % world.seed)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump(world, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def load_world(seed, folder=None):
    """a fully calibrated world from the bank (blocks A-E, takeover state in world.takeover); see
    worlds_v04/manifest.json for discards by cause"""
    folder = folder or WORLD_DIR
    with open(os.path.join(folder, 'world_%03d.pkl' % int(seed)), 'rb') as fh:
        return pickle.load(fh)


def build_world(seed, folder=None, eo=None, log=None, max_seconds=None, resume=True):
    """make_world + block E, saved after every call (resumable when max_seconds stops it early)"""
    folder = folder or WORLD_DIR
    path = os.path.join(folder, 'world_%03d.pkl' % int(seed))
    if resume and os.path.exists(path):
        w = load_world(seed, folder)
    else:
        w = make_world(seed)
        w.diag.setdefault('E', dict(rounds=[], next=(0, 'pre'), converged=False, done=False, causes=[], seconds=0.0))
        save_world(w, folder)
    if not w.diag['E']['done']:
        block_E(w, eo, log, max_seconds)
        save_world(w, folder)
    return w


# =====================================================================================================
# builder 2: what is not implemented, what is invented, what the spec leaves open (merged into the module lists)
# =====================================================================================================
_B1_DONE = ('s11.3 block E', 'Daily dynamics, policies', 's9.3 takeover inventory')
NOT_IMPLEMENTED[:] = [x for x in NOT_IMPLEMENTED if not x.startswith(_B1_DONE)] + [
    "s11.5 exogenous paths: no bootstrap and no shock catalogue.  Paths are constant at base-year levels (CPI = X = FOB "
    "index = cpc_index = 1, freight $1,800/FEU, tariff adder 0 over MFN + 301, L_door 51 days, reliability 0.78, "
    "pi_late 0.08 / 0.15 Nov-Dec, USPS list 2023-07-09 with divisor 166); Z[c] is AR(1) per world and gamma[c, t] per "
    "run seed.  Shocks only through Sim options (tariff_step, cost_step, shocks on the PATH_SERIES, postage_schedule for "
    "dated USPS lists or the 139 divisor; the 2026 peak list exists in the rate file but no 2023 peak surcharge).",
    "Agent actions not wired: product launches (new_product exists, no 'launch' action), factory order changes or "
    "cancellation (s9.1 re-quote), explicit credit-line draws (the line is drawn automatically and swept back), seller "
    "order cancellation (so the s6 '10 days late' rule never fires), per-ticket or per-refund decisions (rules only).",
    "Rivals have no stockouts and no customer base; their sales are noise-free expected values (as v0.2).",
    "At the takeover the wait list is empty, the customer base is world.customers (builder 1's 5-year base), the "
    "rating / review state is builder 1's takeover state, and orders in flight from the prehistory keep their events but "
    "lose the link to a customer.  Bank = 8% of target revenue, loan 0, P&L closed to equity.",
    "Income tax, multiple warehouses, oversize-parcel surcharges, CPSC testing fees: not modelled.",
    "s14 per-SKU channel attribution ('change one SKU's channel at a time') and the other acceptance rows are not run "
    "here; the smoke test runs the whole-policy comparators only.",
]
SPEC_NOTES.extend([
    "builder 2, s9.3/s14: the dual-channel baseline loses to all-direct in 12/12 bank worlds ($21-52k over 730 days, 5 run "
    "seeds, > 10 se) and beats all-wholesale in 12/12; the B-only threshold sends 69-79% of two-channel SKUs to the wholesaler.",
    "builder 2, s11.1 step 7: m_Wc roots are -0.30 to -0.85 (true elasticity 0.43-0.74 x book), not 'slightly below 4'; with one "
    "seed and +-5% two-year twins the objective is flat in small categories and m_Wc moves 0.05 (median) between E rounds.",
    "builder 2, s11.3: block E has no tolerance and no seed count; f_j of mixed SKUs is a noisy steady-state statistic.",
    "builder 2, s1/s11.3: M from the simulated first year differs from the noise-free block D value by -4% to +10%.",
    "builder 2, s2: 'lowest bid that spends the budget' at expected searches under-spends under daily noise (awareness drifts down).",
    "builder 2, s12: common random numbers across worlds with different M need count draws monotone in the mean (done here by "
    "inverse-CDF Poisson); the spec keys numbers by customer but does not define new shoppers' identity when N changes.",
])
