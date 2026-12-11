"""sim05.constants -- every value world-model-spec v0.5 pins (SPEC, with the section), the architect-level invented values
(INVENTED), and the architect-level NOT_IMPLEMENTED / SPEC_NOTES lists.

FROZEN rev 2 (architect).  WP1 may only ADD keys.  Module-level choices go into each module's MODULE_INVENTED /
MODULE_NOT_IMPLEMENTED / MODULE_SPEC_NOTES (merged by sim05.provenance.collect()).

Units: $ (float), days, lb, in^3 unless the key says kg / cbm / _yr / _mo / _wk.  Ranges are (lo, hi) tuples; "U" uniform,
"LogU" log-uniform, "N" normal (mean, sd), "LN" log-normal (ln-median, ln-sd).  Category keys are 'toys', 'apparel',
'accessories'; subcategory codes are T1..T9, A1..A9, E1..E9 (sim_v04.SUBCATS).
"""
import math

CATS = ('toys', 'apparel', 'accessories')
CAT_ID = dict(toys=0, apparel=1, accessories=2)
REGIONS = ('NE', 'MW', 'S', 'W')

# =====================================================================================================================
# s1 subcategory demand weights (Google Trends head terms, US, 12 months to 2026-11-24, anchor "phone case" = 100)
# =====================================================================================================================
_W_ACC_RAW = dict(E1=100, E2=44, E3=13, E4=11, E5=35, E6=27, E7=22, E8=24, E9=13)          # s1: total 289
_W_APP_RAW = dict(A1=142, A2=400, A3=108, A4=267, A5=123, A6=17, A7=76, A8=40, A9=33)       # s1: total 1,206
_W_TOY_RAW = dict(T1=35, T2=16, T3=24, T4=35, T5=13, T6=13, T7=8, T9=8)                    # s1: T8 capped at 0.15
_toy_rest = sum(_W_TOY_RAW.values())
W_DEM = dict(
    accessories={k: v / sum(_W_ACC_RAW.values()) for k, v in _W_ACC_RAW.items()},
    apparel={k: v / sum(_W_APP_RAW.values()) for k, v in _W_APP_RAW.items()},
    toys=dict({k: 0.85 * v / _toy_rest for k, v in _W_TOY_RAW.items()}, T8=0.15),
)
W_DEM['toys'] = {k: W_DEM['toys'][k] for k in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9')}
W_DEM_RAW = dict(accessories=_W_ACC_RAW, apparel=_W_APP_RAW, toys=dict(_W_TOY_RAW, T8=108))  # tools: trends ground truth

# =====================================================================================================================
# SPEC: values stated by world-model-spec v0.5 (section in the comment)
# =====================================================================================================================
SPEC = dict(
    # ---------------- s0 / s10 / s12 calendar and horizon
    warmup_days=91,                       # s8, s11.5 item 0: last 13 weeks of year 0 (days -91..-1)
    T_range=(912, 1095),                  # s10: scoring day T ~ U{912..1095}, not told to the agent
    tail_days=182,                        # s10: frozen baseline runs T..T+182 (score after T10 of day T+182)
    K0=500000.0,                          # s10: starting cash
    r_f_yr=0.0418,                        # s10: DTB3 2026-11-23, constant in v1
    prime_yr=0.07,                        # s10: prime 7.00 % (same day), constant
    h_liq=0.8,                            # s10: liquidation haircut on stock and pipeline
    bankrupt_penalty_K0=0.10,             # s10: bankruptcy score - 0.1 K0
    bankrupt_window=60, bankrupt_days=30,  # s10: 30 of the last 60 days with liquidity < 0
    suspend_overdue_days=7,               # s10: a creditor's bill overdue > 7 days suspends its service
    wholesale_terms_cancel_days=30,       # s10 / s9.2
    overdue_monthly=0.015,                # s10: overdue payables 1.5 % per month
    # ---------------- s1 market size
    Rev_lnmean=math.log(6000.0), Rev_lnsd=2.8, Rev_trunc=(3.0e5, 2.0e7),   # s1: ln Rev_s ~ N(ln 6,000, 2.8^2) in [0.3M, 20M]
    Rev_lnsd_sensitivity=(2.4, 3.4),     # s1
    n_rivals=(4, 7),                      # s1 / s8: R ~ U{4..7}
    conv=(0.005, 0.058),                  # s1 / s3: LogU
    g_c=(0.03, 0.08),                     # s1: category growth U
    cat_share_conc=10.0,                  # s1: Dirichlet(10/3 each) (report only, D10)
    w_region=(0.174, 0.208, 0.381, 0.237),  # s1: Census population NE, MW, S, W
    rival_size_table={4: (0.51, 0.37), 5: (0.47, 0.32), 6: (0.44, 0.29), 7: (0.41, 0.26)},  # s1: (largest share, HHI) medians
    rival_size_tol=0.03,                  # s14
    # ---------------- s2 consideration, organic reach, awareness, search and ads
    K_vis=12,                             # s2 / s3
    delta_Z_yr=0.19,                      # s2: demand stock depreciation per year
    omega=0.0, omega_sensitivity=(0.0, 0.2),   # s2
    floor_org=0.03, org_cap=1.5, org_elast=0.92,   # s2: a_org = kappa max(floor, min(1.5, (Zd/Zd_med)^0.92))
    share_org=(0.3, 0.6),                 # s2 / s11.2: U
    lambda_G=(0.83, 0.985),               # s2: daily, world level U
    s_aw=(0.3, 0.7),                      # s2: rivals' awareness saturation at warm-up end U
    e_LR=(0.014, 0.24),                   # s2: long-run ad elasticity target LogU
    pi_brand=0.5,                         # s2 / s7
    slots=4,                              # s2: S_slots
    brand_quality_own=2.5, brand_quality_other=0.5,   # s2
    cpc0=dict(toys=0.45, apparel=0.60, accessories=0.70),   # s2
    sd_eps_c=0.4,                         # s2: cpc_ref = cpc0 exp(eps_c)
    cpc_index_growth=(0.0, 0.08),         # s2: per year
    bid_cap=25.0,                         # s2 / s13: public constant, $ per click
    quality_new=0.8, quality_ramp_days=90, quality_ramp_clicks=1000,   # s2
    learning_days=7, learning_vol_mult=1.5,   # s2
    quality_sensitivity=(0.0, 0.2, 0.4),  # s2
    rival_ad_sd=0.5, rival_ad_cap=0.10,   # s2: ad / revenue = e_LR x contribution margin x exp(eps_ad), cap 10 %
    report_window_days=7,                 # s2: reported = orders by people who saw an ad in the last 7 days
    # ---------------- s3 utility and choice
    a_seg=(0.75, 1.0, 1.3),               # s3
    e_rating=0.417, e_nrev=0.236,         # s3 (You 2015)
    beta_d=(0.005, 0.03),                 # s3: LogU per day
    deal_coef=0.178, d_ref=0.195, promo_week_days=7, promo_week_depth=0.195,   # s3 (Hitsch)
    lam_loss_cap=0.74,                    # s3: lambda_loss <= 0.74 alpha
    dip_target=(0.06, 0.22), dip_accept=(0.04, 0.25), dip_tol_rel=0.30,   # s3 / s14
    n0=1.0,                               # s3
    rating_m=10.0, rating_prior=4.0, rating_tau=180.0,   # s3
    pref_cap=1.3,                         # s3
    beta0_ratio=2.0, beta0_range=(1.5, 3.7), beta0_scale=2.0,   # s3: zero-review penalty exp(-nrev_total / 2)
    new_store=0.081, new_store_scale=150.0,   # s3 (Resnick 2006)
    sd_zeta=0.3, sd_zeta_sensitivity=(0.15, 0.5),   # s3
    new_item_days=14, display_sales_days=28,   # s3 / s13
    K_vis_sensitivity=(6, 24),            # s14
    # ---------------- s4 stockouts
    gruen_own=0.45, gruen_rival=0.31,     # s4
    gruen_tol=0.05,                       # s14
    pi_wait=0.6, kappa_oos=0.22, oos_window_days=395,   # s4: 13 months
    # ---------------- s5 fulfilment
    cube_in3=1728.0, dim_divisor_2023=166.0, dim_divisor_now=139.0,   # s5
    postage_lists=('2023-07-09', '2024-07-14', '2025-07-13', '2026-01-18', '2026-07-12', '2026-10-04_peak'),   # s5
    threepl_onboard=(7, 14),              # s5 / s10: U{7..14}
    threepl_sd=0.2,                       # s5: fee = survey mean x LN(0, 0.2^2)
    threepl_setup_zero_p=0.45,            # s10: 55 % charge a setup fee
    threepl_prelive_storage_mult=2.0,     # s10
    # ---------------- s6 after-sales and payments
    u_nr=0.3, noresale_share=0.20,        # s6
    cb_fee=15.0, cb_base=1.6e-4,          # s6
    pi_cb_margin=0.05, pi_cb_cap=0.98,    # s6
    q_rev_c=(0.01, 0.03), q_rev_shop=(0.5, 1.5), q_rev_item_sd=0.3,   # s6
    rival_leniency=(0.3, 0.8),            # s6
    cancel_as_late_days=10,               # s6
    plan_rates=dict(basic=0.029, grow=0.027, advanced=0.025), pay_fix=0.30, rival_pay=0.029,   # s6 / s10
    payout_bdays_new=5, payout_bdays=3, payout_switch_days=30, payout_switch_orders=20,   # s6
    reserve_rate=0.10, reserve_days=120, reserve_rate_escalated=0.25,   # s6
    reserve_cb_rate=0.0075, reserve_cb_min=3,   # s6: trailing 30 days
    reserve_refund_mult=2.0, reserve_refund_min=10,   # s6
    reserve_promise_days=21,              # s6
    reserve_spike=(15000.0, 3.0, 30000.0),   # s6: previous 30 d >= $15k, current >= 3x, extra >= $30k
    close_cb_rate=0.02, close_cb_min=5, close_window=90,   # s6
    # ---------------- s7 repeat purchase
    bgnbd=dict(r=0.243, a=0.793, b=2.426),   # s7 (Fader 2005 prior centre)
    repeat52=dict(toys=(0.20, 0.30), apparel=(0.20, 0.30), accessories=(0.10, 0.20)),   # s7
    H_lapse=(1.5, 3.0),                   # s7: years
    occ_mult=2.0,                         # s7: 2 x occasions, acceptance min(1, theta / (2 theta_ref))
    # ---------------- s8 rivals
    rival_items=(20, 60),                 # s8 / s11.6
    hazard=(1 / 270.0, 1 / 110.0),        # s8: cost-plus daily repricing probability
    b_s=(0.0, 0.8),                       # s8
    passthrough=(0.10, 0.15), shock_tariff=0.20,   # s8
    promo_start=(0.05, 0.10),             # s8: weekly
    promo_depth=dict(toys=0.180, apparel=0.131, accessories=0.137), promo_depth_sd=0.3,   # s8
    promo_len=(5, 14),                    # s8
    age_s=(2.0, 8.0),                     # s8: years
    A_j_lo=1.0, A_j_hi_cap=3.0,           # s8: A_j ~ U(1, min(3, age_s))
    exit_share=0.01, exit_days=180,       # s8
    entry_margin_mult=1.5, entry_days=60,   # s8
    week_reprice_target=(0.10, 0.20), reprice_size_target=(0.11, 0.20),   # s14
    # ---------------- s9.0 suppliers
    pool_base=3, pool_poisson=3.0,        # s9.0: n = 3 + Poisson(3)
    p_factory=0.6, trader_mult=1.15,      # s9.0
    p_certified=0.35, years=(1.0, 15.0),  # s9.0
    sd_eps_u=0.20,                        # s9.0
    m_n_spec={3: 0.90, 6: 0.82, 10: 0.77},   # s9.0 (v05_landed_cost_examples appendix A)
    theta_sd=0.9, theta_textile=1.3, theta_eps=0.5, theta_cert=0.8, theta_batch_sd=0.3,   # s9.0
    theta_med0=0.04,                      # s9.0 starting value
    qima_reject=dict(toys=0.30, apparel=0.40), qima_tol=0.05,   # s9.0 / s14
    tiers_p3=0.6,                         # s9.0: 3 tiers w.p. 0.6, else 4
    tier_mid=(5, 10), tier_top=(20, 100), tier_round=(50, 100, 500, 1000),   # s9.0
    tier_floor=0.4, kappa_sd=0.8, kappa_clip=(0.01, 0.30), kappa_med0=0.09,   # s9.0
    tier_ratio_target=(1.4, 1.7), tier_ratio_accept=(1.05, 2.5),   # s9.0 / s14
    reply_p_cert=0.85, reply_p_other=0.65, reply_p_small=0.4, small_frac=0.2,   # s9.0: below MOQ/5 -> 0.4
    reply_delay_median=0.5, reply_delay_sd=1.0, reply_delay_cap=5.0,   # s9.0 (days)
    rfq_quotes=6.0, rfq_days=(0, 3), rfq_max_quotes=10, rfq_per_month=10,   # s9.0
    quote_valid=(7, 14),                  # s9.0
    raise_p=0.10, raise_size=(0.03, 0.10),   # s9.0: after sample
    floor_frac=(0.85, 0.95),              # s9.0
    patience=(2, 4), patience_window=30, patience_ban=90,   # s9.0
    spot_price_mult=1.2,                  # s9.0 [assumption in the spec]
    spot_lead=(3, 10),                    # s9.0: production days of spot goods
    sample_spot_min=3.0, sample_spot_mult=(1.0, 3.0), sample_printed=(15.0, 55.0), sample_custom_toy=(100.0, 300.0),   # s9.0
    sample_days_spot=(1, 5), sample_days_custom=(7, 15), sample_rev_days=(5, 10), sample_rev_n=2, sample_rev_p=0.4,   # s9.0
    sample_courier=(25.0, 10.0),          # s9.0: $25 + $10/kg
    sample_import=(2.77, 30.0),           # s9.0: MPF + broker
    sample_credit_p=0.5,                  # s9.0
    lt_log_coef=0.15, lt_sd=0.25,         # s9.0: LT = base (1 + 0.15 log10(q/MOQ)) LN(0, 0.25^2)
    lt_base=dict(spot=7, printed=25, custom_toy=40, oem=70),   # s9.0
    preprod_days=(7, 15), delay_p=0.25, delay_days=(3, 14),    # s9.0
    test_fee=dict(toys=600.0, baby_apparel=300.0), test_bdays=7, test_retest_days=365, test_fail_p=0.05,   # s9.0
    fraud_p=0.02,                         # s9.0
    # ---------------- s9.1 direct import
    FAX=9.25,                             # s9.1: Freightos air index China-North America, $/kg (2026-11-17)
    express_mult=1.3, express_cap_kg=300.0, express_dim=200.0, express_days=(3, 7),   # s9.1
    air_add=1.00, air_fixed=150.0, air_min_kg=45.0, air_dim=167.0, air_days=(8, 12),   # s9.1
    lcl_rate=630.0, lcl_origin=100.0, lcl_dest=200.0, lcl_port_days=(18, 30), lcl_door_days=(40, 55),   # s9.1
    fbx_feu=8460.0, L_door=51.0, inland_days=(3, 7),   # s9.1
    informal_max=2500.0, aggregate_days=7,   # s9.1
    mpf_informal=2.77, mpf_formal=(0.003464, 34.58, 670.86),   # s9.1
    broker_informal=dict(express=30.0, air=130.0, ocean=150.0), broker_formal=dict(express=130.0, air=130.0, ocean=150.0),   # s9.1
    handling_fee=25.0, isf_fee=50.0, hmf_rate=0.00125, extra_hts_fee=15.0, free_hts=3,   # s9.1
    bond_single=(54.17, 0.004917), bond_ocean_add=10000.0, bond_continuous=442.0,   # s9.1
    inspect_fee=298.0, inspect_skus_per_day=3, inspect_lead_days=2, rework_days=14,   # s9.1
    deposit=0.30, card_fee_supplier=0.0299, wire_fee=35.0,   # s9.1
    balance_due_days=7, balance_cancel_days=30, supplier_ban_days=180,   # s9.1
    escrow_claim_days=30, escrow_settle_days=(30, 60), escrow_refund=(0.5, 0.8),   # s9.1
    guaranteed_share=0.20, guaranteed_rate=0.10, guaranteed_cap=100.0, guaranteed_max_order=3000.0, guaranteed_claim_days=30,   # s9.1
    # ---------------- s9.2 wholesale
    kW=dict(apparel=0.50, toys=0.55, accessories=0.60),   # s9.2
    mu_floor=dict(apparel=0.22, accessories=0.17, toys=0.18),   # s9.2
    mu_max=dict(apparel=0.78, toys=0.46, accessories=0.60),     # s9.2
    sd_eps_W=0.10, card_fee_W=0.03,       # s9.2
    lead_B=(2, 5), lead_B_mode=3, lead_B_out_weeks=(3, 12),   # s9.2
    instock=(0.90, 0.98), instock_mode=0.95, instock_shock=(0.70, 0.90), instock_shock_mode=0.80,   # s9.2
    toys_q4_drop=(0.05, 0.10), oos_weeks=(3.0, 12.0),   # s9.2
    faire_brands=(1, 3), faire_min=(100.0, 400.0), faire_credit=(2500.0, 20000.0), faire_credit_days=60,   # s9.2
    faire_free_return_days=60,            # s9.2
    ws_min=dict(apparel=(0.0, 50.0, 5.0), toys_first=250.0, toys_later=(0.0, 100.0), accessories=(100.0, 150.0)),   # s9.2
    free_freight_W=200.0, case_pack=(6, 12),   # s9.2
    credit_W=dict(orders=3, days=90, limit_mult=1.5, net=30, late_monthly=0.015, cancel_days=30),   # s9.2
    restock_fee=0.20, return_days_W=30,   # s9.2
    delta_c=(0.10, 0.20), s_c=(0.7, 1.0),   # s9.2
    lag_weeks=dict(apparel=(8, 10), toys=(6, 12), accessories=(4, 6)), lag_down_mult=1.5,   # s9.2
    W_reprice_threshold=0.03, W_reprice_min_days=182,   # s9.2
    # ---------------- s10 credit and fixed costs
    card_limit=25000.0, card_apr=0.22,    # s10 (a)
    line_open_day=365, line_share=0.10, line_spread=0.045,   # s10 (f): prime + 4.5
    sba_micro=dict(open_day=60, max=50000.0, apr=0.10, apr_range=(0.08, 0.13), years=(6, 7), p=0.60, days=(21, 45)),   # s10 (b)
    sba_7a=dict(open_day=(60, 90), mult=9.0, cap=350000.0, spread=(0.045, 0.065), p=0.43, days=(45, 90)),              # s10 (c)
    mca=dict(open_day=90, mult=1.5, factor=(1.14, 1.20), take=0.12, days=2),                                            # s10 (d)
    online=dict(open_day=365, min_rev=100000.0, apr=0.55, p=0.70, days=3),                                              # s10 (e)
    reapply_days=90,                      # s10
    subs=dict(shopify_basic=39.0, shopify_basic_annual=29.0, shopify_grow=105.0, shopify_advanced=399.0,
              state_fee=33.0, domain=1.0, agent=14.0, apps=100.0, office_seat=7.0, office_seats=7, accounting=85.0,
              bop=133.0, cyber=58.0, misc=100.0),   # s10 ($ per month)
    subs_day0=('shopify', 'state_fee', 'domain', 'agent'),   # s10
    subs_uncancellable=('state_fee', 'agent'),                # s13
    threepl_survey=dict(monthly_min=752.0, setup=373.0, integration=317.0, storage_pallet_mo=19.37,
                        inbound_pallet=8.75, inbound_carton=2.25, pick_order=2.73, pick_item=0.48, returns_item=3.56),   # s10
    # ---------------- s11.1 prices, costs, elasticities
    cat_price=dict(toys=(2.96, 0.71), apparel=(3.19, 0.58), accessories=(2.77, 0.77)), band_z=2.326,   # s11.1
    L_centre=4.0, sd_aW=0.20, sd_bWc=0.15, sd_vj=0.15,   # s11.1 steps 3-4
    sku_gm=(0.20, 0.90), bWc_redraws=20,  # s11.1 step 5-6
    cat_gm=dict(toys=(0.45, 0.60), apparel=(0.50, 0.72), accessories=(0.45, 0.65)),   # s11.1 step 6
    sd_eWc=0.25, sd_ej=0.15, E_floor=1.5, opt_mult=(0.80, 1.25),   # s11.1 step 7
    return_rate=dict(toys=0.193, apparel=0.244, accessories=0.193),   # s6 / DD 3.5 (category target)
    pay_pct=0.029,                        # s11.1: phi in keep_c
    share99_apparel=0.54,                 # s11.6
    pack_lb=dict(toys=0.15, apparel=0.15, accessories=0.06),   # s11.6
    density_med=dict(apparel=10.0, E9=12.0),   # s11.6
    # ---------------- s11.3 loop
    max_rounds=10, tol_rel=0.01,          # s11.3
    # ---------------- s11.6 catalogue
    templates_per_sub=120, rival_cap_per_sub=100, min_left_per_sub=20, sub_conc=20.0, min_rivals_per_sub=2,   # s11.6
    # ---------------- s13 action ranges
    promise=(1, 30), price_cap_mult=5.0, leniency=(0.0, 1.0),   # s13
    # ---------------- s14 conventions
    noise_abs=15000.0, noise_rel=0.02,    # s14 preamble: "beyond noise"
    simple_share_max=1.0 / 3.0,           # s14
    # ---------------- s17 tools
    research_min=(10, 30), research_role_min=240,   # s12 / s17
    trends_mid_monthly=10000.0, trends_corr=(0.50, 0.66), trends_top_corr=0.99,   # s17
    trends_noise_sd=1.0, trends_spike_p=0.005, trends_spike=(20, 60), trends_spike_k=20, trends_zero_k=3,   # s17
    trends_daily_max=269, trends_weekly_max_days=5 * 365, trends_lag=3, trends_breakout=50.0,   # s17
    kw_bias=(math.log(1.6), 0.35), kw_exact_spend=500.0,   # s17
    kw_bins=(0, 1, 100, 1000, 10000, 100000, 1000000),     # s17: 0 / 1-100 / ... / 1M+
    kw_bid_pct=(0.20, 0.80), kw_min_auctions=30, kw_forecast_sd=0.3,   # s17
    traffic_bias=(math.log(0.81), 0.5), traffic_unique=0.61, traffic_min=5000.0,   # s17
    backcast_years=5,                     # s11.5 item 9
    # ---------------- s9.3 / s9.5 rule baseline (starting values; 8 tuned and frozen by policies.tuning, D89)
    baseline=dict(cand_ratio=2.2, n_subs=3, n_templates=4, add_day=180, add_cash_share=0.5, add_templates=4,
                  price_floor_mult=1.35, review_days=28, promise_days=5, ad_day0=150.0, ad_switch_day=180,
                  ad_min=50.0, ad_rev_share=0.08, bid_mult=2.0, cr_default=0.02, cr_min_clicks=200,
                  inspect_first_lots=2, inspect_clear_lots=2, sba_day=60, sba_cash=100000.0, bond_formal_n=6,
                  sample_wait_max=21, n_quotes=3, alpha_BS=(0.6, 1.0), first_spot_days=28, fc_prior=0.5,
                  fc_prior_days=28, express_cap_kg=300.0, express_fixed=32.77),
    # s14 note on dual-channel rows; v0.6 (2026-11-26, D150): both grids extended upward because the first v0.6
    # re-tune put both optima on the old top edge (z_A 3.0 of -0.5..3.0, z_B 5.0 of 0..5)
    alldirect_z_grid=(-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0),
    allwholesale_z_grid=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0),
    dual_seeds=5, dual_se=2.0,            # s14
)

# =====================================================================================================================
# INVENTED (architect level): values the spec does not pin.  "v04" = carried over from sim_v04.INVENTED unchanged.
# Each entry: value; the comment says which spec line is silent.
# =====================================================================================================================
INVENTED = dict(
    # ---- calendar
    weekday0=0,                           # v04: day 0 is a Monday (D1)
    federal_holidays=('new_year', 'mlk', 'presidents', 'memorial', 'juneteenth', 'independence', 'labor', 'columbus',
                      'veterans', 'thanksgiving', 'christmas'),   # D1 (rules on a 365-day calendar)
    postage_days={'2023-07-09': -10 ** 6, '2024-07-14': 194, '2025-07-13': 558, '2026-01-18': 747, '2026-07-12': 922},  # D2 (365-day calendar: 2024-07-14 = day 194)
    peak_window=(1006, 1112),             # D41: 2026-10-04_peak table window mapped to simulated year 3
    dim_divisor_switch_day=922,           # D2
    # ---- s1 arrivals and paths
    k_N=20.0, phi_Z=0.98, sigma_Z=0.02, eta=0.5,   # v04 (s1 marks eta, Z [assumption] without values)
    month_index=dict(
        toys=(.84, .80, .94, .90, .92, .92, .92, .92, .90, 1.00, 1.30, 1.64),
        apparel=(.80, .82, .98, .97, 1.00, .95, .93, 1.02, .93, .97, 1.07, 1.56),
        accessories=(.93, .88, .96, .92, .95, .96, .97, .99, .96, .98, 1.18, 1.32)),   # v04 (Census-based)
    peak_days={329: 1.5, 330: 2.8, 331: 1.8, 332: 1.8, 333: 3.4},   # v04 (day of year)
    cpi_trend_yr=0.025, X_phi=0.98, X_sigma=0.003, freight_phi=0.99, freight_sigma=0.01,   # D40
    cpc_phi=0.95, cpc_sigma=0.01,         # D40: cpc_index AR(1) residual
    # ---- s2 auction and reach
    kbar=2.0, sigma_bid=0.5, ctr1=0.06, ctr_decay=0.7,   # v04
    r_min=0.05,                           # D7
    learning_bid_change=0.20,             # D12
    rival_bid_resolve_weekday=0,          # D35 (Mondays)
    # ---- s3 utility
    sig_xi=0.05, f_deal=0.05, d_min=0.05, rho_ref=(0.85, 0.95), lift_len=(0.05, 0.15),   # v04
    sd_lit=0.20,                          # v04: per-world ln-sd of the rating / review-count elasticity targets
    seg_conc=8.0,                         # v04: Dirichlet of the segment weights
    quality_scale=0.5,                    # D33
    dip_post_days=56,                     # v04
    fd_step=0.01,                         # v04: +-1 % shop-wide price step for elasticities
    # ---- s5 fulfilment
    zone_by_region=(4, 3, 5, 8), handling_days=1,   # D18 (v04)
    transit=((2, .7, 1.0), (2, .7, 1.0), (2, .3, .9), (2, .3, .9), (3, .4, .9), (3, .4, .9), (4, .5, 1.0), (4, .5, 1.0)),  # v04
    pi_late=0.08, pi_late_peak=0.15, late_mean=2.5,   # v04 (s5 pi_late[t] [assumption])
    pallet_cuft=60.0, carton_cuft=1.5, storage_age_mult=((180, 1.0), (365, 2.0), (10 ** 9, 4.0)),   # D17
    # ---- s6 after-sales (v04)
    rho_late=0.5, rho_def=2.5, rho_fast=0.3, pi_inr=0.05, pi_ign=0.03,
    p_ticket0=0.03, p_ticket_late=0.25, p_ticket_def=0.40,
    tau_late=0.8, tau_def=2.0, tau_cs=0.3, tau_ign=0.8, tau_refuse=1.5,
    star_thr=(-2.2, -1.6, -1.0, -0.2), sat_noise_sd=1.0,
    ret_lag=(3, 21), cb_lag=30, rev_lag=5, k_speed=0.03,
    # ---- s7 rival customer grid
    grid_nL=24, grid_nP=12,               # quantile nodes of Gamma(r, a_rate) and Beta(a, b)
    # ---- s8 rivals
    tau_s=(1, 7), b_s_lo=0.05, mmin=0.05,  # v04
    rival_price_cap_mult=2.0,             # s8 target clip upper bound: 2 x anchor (spec gives none)
    rival_promise=(4, 8), rival_ontime=0.92, rival_late_mean=2.5,   # D32
    n_entrants=1,                         # D22
    # ---- s9 supplier tables missing in s9.0 (D15)
    spot_moq=dict(T1=(1, 100), T2=(10, 100), T3=(10, 100), T4=(10, 100), T5=(10, 100), T6=(10, 100), T7=(10, 100),
                  T8=(10, 100), T9=(10, 100), A1=(1, 50), A2=(1, 50), A3=(1, 50), A4=(30, 30), A5=(1, 50), A6=(50, 50),
                  A7=(1, 50), A8=(1, 50), A9=(1, 50), E1=(10, 10), E2=(10, 200), E3=(100, 1000), E4=(1, 5), E5=(1, 5),
                  E6=(1, 5), E7=(5, 100), E8=(10, 100), E9=(10, 100)),
    custom_moq=dict(T1=(100, 1000), T2=(500, 1000), T3=(100, 500), T4=(100, 500), T5=(500, 500), T6=(300, 1000),
                    T7=(300, 1000), T8=(300, 1000), T9=(300, 1000), A1=(50, 300), A2=(50, 300), A3=(50, 300),
                    A4=(50, 300), A5=(50, 300), A6=(50, 300), A7=(50, 300), A8=(50, 300), A9=(50, 300),
                    E1=(100, 500), E2=(100, 500), E3=(100, 500), E4=(100, 500), E5=(100, 500), E6=(100, 500),
                    E7=(100, 500), E8=(300, 300), E9=(300, 300)),
    lead_class=dict(T1='custom_toy', T2='custom_toy', T3='printed', T4='printed', T5='custom_toy', T6='custom_toy',
                    T7='custom_toy', T8='custom_toy', T9='printed', A1='printed', A2='printed', A3='printed',
                    A4='printed', A5='printed', A6='printed', A7='printed', A8='printed', A9='printed',
                    E1='printed', E2='printed', E3='printed', E4='oem', E5='oem', E6='oem', E7='printed',
                    E8='printed', E9='printed'),
    sample_kind=dict(toys='custom_toy', apparel='printed', accessories='printed'),
    textile_subs=('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'E9'),
    child_test=dict(T1='toys', T2='toys', T3='toys', T4='toys', T5='toys', T6='toys', T7='toys', T8='toys',
                    T9='toys', A9='baby_apparel'),
    fcl_feu_cbm=66.5, fcl_drayage=300.0,  # v04 feu 2,350 cu ft; FCL origin + delivery (s9.1 gives freight only)
    # ---- s10 finance
    loan_months=dict(sba_micro=(72, 84), sba_7a=120, online=12),   # D31
    # ---- s17 tools
    n_roles=7,                            # D46 (DD 4.1: 7 roles)
    traffic_fee_mo=0.0,                   # s17 "optional (paid)" price not given
    # ---- s9.3 baseline forecast (D19)
    hw_alpha=0.3, hw_beta=0.05, hw_err_weeks=8,
    # ---- calibration numerics (v04)
    tol_alpha=2e-5, max_inner=400, tol_gruen=0.0015, sigma_b_max=0.95, state_damp=0.7, tol_state=1e-6,
    discard_rate_max=0.25,                # D53
    cut10_ratio_max=2.0,                  # D53: R45 "not much larger than 3 %" = <= 6 %
    # ---- rev 2 additions (DESIGN.md section 8, D55-D103)
    price_hysteresis=0.01,                # D62: a rival posts a new regular price only if |new / posted - 1| >= 1 %
    price_tick=0.01,                      # D62: posted prices are on the cent grid
    wait_max_days=60,                     # D75 (v04): waitlist entries expire after 60 days
    bill_cycle=dict(ads_days=7, ads_weekday=0, threepl='monthly_first', interest='monthly_first',
                    loans='monthly_on_funding_dom'),   # D77 (ads: v04 7-day cycle; 3PL: s12 month-end minimum top-up)
    traffic_sd_shop=0.4, traffic_sd_month=0.3,   # D66: ln error = ln 0.81 + N(0, 0.4^2) per shop + N(0, 0.3^2) per data month
    rival_defect='accepted_lot_mean',     # D67: rival per-order defect prob = mean defect rate of ISO-accepted lots of a
                                          #      random supplier (suppliers.offline 'theta_accepted_mean')
    r63_rel_gain=0.001,                   # D68: R63 "beyond noise" for deterministic twins = relative contribution gain > 0.1 %
    tier4_mult=(1, 5, 10, (20, 100)),     # D79: 4-tier suppliers' breaks = MOQ x {1, 5, 10, U{20..100}}
    tier3_mult=(1, (5, 10), (20, 100)),   # s9.0 3-tier breaks (5 or 10 w.p. 1/2)
    moq_draw='loguniform_rounded',        # D71: template custom / spot MOQ ~ LogU over the INVENTED range, rounded to 10s
    r84_about=0.9,                        # D100: "at least about 0.1 K0" = at least 0.09 K0
    burn_levels=(0.50, 0.20, 0.02),       # D87: R84 engineered equity levels as shares of B0's liquidation equity at d
    branch_days=(200, 860),               # D85-D87: early / late dates of R34, R83, R84
    burn_tail_setup_days=60,              # D86: burn_tail prepares the insolvent tail on days T-60..T-1
    fraud_never_ship_share=0.5,           # D91: half of fraud suppliers never ship, half ship wrong goods
    misc_stops_with_shopify=True,         # D102
    shock_rate_yr=1.5,                    # D88: catalogue events per year (12 events of DD 3.4 over 2018-2025 ~ 1.5/yr)
    tune_seeds=(0, 1),                    # D89: tuning on prior worlds 901-903 x seeds 0-1 with common random numbers
)

# s2: delta_Z = 19 %/yr -> per day 1 - 0.81^(1/365) = 0.0577 %/day (D98; the spec says "about 0.058 %/day")
DELTA_Z_DAY = 1.0 - (1.0 - 0.19) ** (1.0 / 365.0)

# =====================================================================================================================
# D88: shock catalogue of DD 3.4 (2018-2025) as injectable events for the report-only shock track.  Magnitudes and
# durations are the catalogue's; the ramp shapes, the series mapping and the event rate are INVENTED (the spec gives
# "real magnitude and duration, random start, at most one per series at a time" only).  series: paths series name;
# kind 'mult' | 'add' | 'days'; value: peak effect; ramp_days / hold_days / decay_days: piecewise-linear shape.
# =====================================================================================================================
SHOCK_CATALOGUE = (
    dict(name='tariff_2025', series='tariff_extra', kind='add', value=0.20, ramp_days=28, hold_days=330, decay_days=0,
         spike=dict(value=1.25, start=65, days=34)),          # 2025-02..2026-02: +10 -> +20 points, +145 for ~5 weeks
    dict(name='sec122_2026', series='tariff_extra', kind='add', value=0.10, ramp_days=0, hold_days=150, decay_days=0),
    dict(name='sec301_2026', series='tariff_extra', kind='add', value=0.125, ramp_days=0, hold_days=10 ** 6, decay_days=0),
    dict(name='freight_2021', series='fbx', kind='mult', value=8.0, ramp_days=365, hold_days=120, decay_days=270),
    dict(name='freight_2021_air', series='fax', kind='mult', value=2.5, ramp_days=365, hold_days=120, decay_days=270),
    dict(name='red_sea_2024', series='lcl', kind='mult', value=2.7, ramp_days=30, hold_days=180, decay_days=30,
         lead=dict(series='L_door', add_days=10)),
    dict(name='suez_2021', series='L_door', kind='days', value=6, ramp_days=0, hold_days=6, decay_days=0),
    dict(name='cpi_2022', series='cpi', kind='trend', value=0.065, ramp_days=0, hold_days=540, decay_days=0),
    dict(name='ecom_2020', series='X', kind='mult', value=1.30, ramp_days=90, hold_days=10 ** 6, decay_days=0),
    dict(name='privacy_2021', series='cpc_index', kind='mult', value=1.31, ramp_days=30, hold_days=10 ** 6, decay_days=0),
)

# =====================================================================================================================
# Architect-level NOT_IMPLEMENTED and SPEC_NOTES (modules append their own)
# =====================================================================================================================
NOT_IMPLEMENTED = [
    's1: active customers of a shop are excluded from new-shopper consideration by construction (the N stream contains '
    'only shoppers who are not active customers of any simulated shop, D3).',
    's2: free product listings are folded into the organic path a_org (no separate click events).',
    's2: Wernerfelt CAC is not used; the privacy-policy shock (+31 % on cpc_index) exists only in the report-only shock '
    'track (D88).',
    's2/s3: rival purchases are expected values; the expected engine treats shops as independently considered with exact '
    'marginal probabilities (D4).  Our candidate shoppers are sampled with the exact joint mechanism under a world-fixed '
    'thinning bound (D58).',
    's3: marketplace offer layer (sigma2) is v2.',
    's5: oversize / long-item surcharges not modelled (spec: items have volume only).',
    's8: rivals never stock out; rival inventory and procurement are not simulated (D5).',
    's8: cross-seller price dispersion and cross-price elasticity checks moved to v2 by the spec.',
    's9.1: forwarder quote validity and booking-ahead hints: the price is locked on the booking day.',
    's10: sales tax and income tax not modelled (spec allows).',
    's11.4: held-out worlds: build hook only (overrides); this round uses main-prior worlds.',
    's11.5: no historical series offline: residuals are synthetic AR(1) (D40); no block bootstrap; the replay track is not '
    'implemented.  The main acceptance round runs on base paths ("no-shock worlds", D88); the DD 3.4 catalogue is '
    'implemented with INVENTED shapes and rate (constants.SHOCK_CATALOGUE) and used in a report-only shock track.',
    's9.1 / s17: forwarder exceptions (missing documents, rolled containers, customs exams) are not modelled: the spec gives '
    'no frequencies or costs; lead-time noise of s9.0 / s9.1 stands in for them.',
    's13: the 3PL contract cannot be terminated (the spec offers no such action); stop-and-hold keeps paying the monthly '
    'minimum (D85).',
    's17: failure-mode logging of LLM agents (no LLM in this round).',
    's13: product variants (up to 2,048) not modelled: one SKU per template; apparel is one size (s11.6).',
]

SPEC_NOTES = [
    's1: the world-level Dirichlet category shares no longer enter M (M comes from Rev_s and conv); they are drawn and '
    'reported only (D10).',
    's3 vs s14/s15: s3 solves beta_deal on a whole-shop 7-day week, s14 (row note) and s15 ("改在单品周上解") on single-item '
    'weeks.  Read as single-item weeks with dummy = ln lift - E_own,j ln(1/0.805), E_own,j = own-price elasticity of j '
    'with all other items fixed (D55); the dip (lambda_loss) on the same weeks.',
    's2: e_LR is each rival\'s OWN long-run ad elasticity (DS rule), measured one shop at a time (D57).',
    's8: rival promotions are per shop (v0.4 [verified]); single-item promotion weeks exist only as injected twins (D56).',
    's8: algorithmic ref_s is taken over the other sellers\' in-stock items in the same subcategory k (D72).',
    's10 / s14 R84: the "bankruptcy at least ~0.1 K0 below stop-and-hold" construction ignores uncancellable fixed costs '
    '(3PL monthly minimum, state fee, agent); with no 3PL termination the margin is 0.1 K0 - FV(those costs) (D85).',
    's9.5: all numeric constants are starting values to tune; 8 are tuned (alpha_BS, z_A, z_B, 2.2, 1.35, $150, 8 %, 2.0), '
    'the rest stay at the starting values (D89).',
    's2: one brand term per shop; our brand term is shared by the three categories (D9).',
    's11.3: calibration measures at regular prices with deal = 0 and pref = P and season multipliers 1 (D6).',
]
