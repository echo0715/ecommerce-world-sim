# sim05 — build plan for the world-model-spec v0.5 simulator, spec v0.6 defaults (E+, 2026-11-26) ("open a shop from zero")

**Interfaces frozen (rev 2), 2026-11-24.** Rev 2 applies an independent critique of rev 1 (30 issues): 30 accepted,
5 of them with a stated variant, one sub-point rejected (section 10). The change log is section 11. After this pass the
frozen files (`constants.py`, `state.py`, `interface.py`) and every skeleton signature change only additively (new
optional fields, keys, keyword arguments with defaults), through WP1, as described in 1.1.

Authority: `world-model-spec.md` v0.5 revised (2026-11-24), sections 0–17; since 2026-11-26 spec v0.6 (E+ adopted by the
user: our organic pin, the awareness head start G0, the §9.5 rule fixes P1–P4 and Phx, the re-tuned D89 constants; D141–D158
and the round-6 change log at the end). The v0.5 behaviour stays reachable as the option set 'v05' of `sim05/econ.py`
(D143). "§x" below always means that file.
Design-doc references ("DD §x") mean `ecommerce-benchmark-design.md`. Where this plan and the spec disagree, the spec wins,
except for the decisions listed in section 8 ("Implementation decisions"), which interpret places where the spec is silent
or ambiguous. Each of them must be echoed at runtime in a `SPEC_NOTES` / `INVENTED` / `NOT_IMPLEMENTED` entry.

This round runs **no LLM agents**. All policies are scripted: do-nothing, the §9.5 rule baseline, and the simple strategies,
exploit probes and twin runs that the §14 rows need.

Contents

1. Architecture (package layout and owners, reuse of sim_v04, data model, RNG scheme, daily loop ↔ §12, the one rival-day path)
2. Spec coverage table
3. World generation and calibration (§11.1–11.6, §11.3 loop)
4. Policies, observation / action interface, external tools (§9.5, §13, §17)
5. §14 acceptance map (every row)
6. Runtime budget and run plan
7. Work packages
8. Implementation decisions
9. Open risks
10. Rejected critique
11. Rev 2 change log
12. Rev 3 change log; round 5 change log and review; round 6 / spec v0.6 change log

---------------------------------------------------------------------------------------------------------------------------

## 1. Architecture

### 1.1 Package layout and ownership

Everything lives under `checks/`. The package is `checks/sim05/`, the acceptance script is `checks/accept_v05.py`, the
world bank is `checks/worlds_v05/` (pickles and build logs), and the run cache is `checks/accept_v05_cache.jsonl`
(round 1, frozen in `checks/snapshot_v05r1/`). Round 2 (spec v0.6): bank `checks/worlds_v05_bank2/`, cache
`checks/accept_v05_r2_cache.jsonl` (D156).
Temporary files go under `$TMPDIR`. Tests are `checks/sim05/tests/test_<module>.py`, run from `checks/` with
`python3 -m pytest -q sim05/tests` (pytest 9.0.2 is installed).

| file | owner | role |
|---|---|---|
| `sim05/__init__.py` | WP1 | version string, `collect_provenance()`, light re-exports. Must import in < 1 s (measured 0.23 s). |
| `sim05/constants.py` | architect (frozen); WP1 may only *add* keys | `SPEC` (every value the spec pins, with §), `W_DEM`, tables, architect-level `INVENTED`, `NOT_IMPLEMENTED`, `SPEC_NOTES`, `DELTA_Z_DAY`, `SHOCK_CATALOGUE` |
| `sim05/state.py` | architect (frozen) | dataclasses of the world (static) and of the runtime market state (dynamic); `WarmHistory` |
| `sim05/interface.py` | architect (frozen) | `Observation`, `Action`, request records, `TermId`, `Policy`, **`SimViewProtocol`** (the frozen tool-facing view) |
| `sim05/common.py` | WP1 | re-exports from `sim_v04`, RNG purposes, **slot layout `SLOT`**, `order_uid`, `po_key`, calendar |
| `sim05/provenance.py` | WP1 | merges the per-module registries |
| `sim05/paths.py` | WP1 | §11.5 exogenous paths, shocks, `catalogue_shocks`, r_f, postage schedule, CPI |
| `sim05/ledger.py` | WP1 | §10 double-entry ledger, P&L by category, liquidation equity, score formulas |
| `sim05/finance.py` | WP1 | §6 Shopify Payments, §10 credit menu, subscriptions, payables, billing cycles, settlement, bankruptcy, probe-only `burn_cash` |
| `sim05/aftersales.py` | WP1 | §6 returns, refunds, chargebacks, satisfaction, stars, reviews, tickets |
| `sim05/catalogue.py` | WP2 | §11.1 steps 1–7, §11.6 assortments and coverage, reserve templates, template MOQs, §9.2 `W_j`, `pi_cb_refuse` |
| `sim05/logistics.py` | WP2 | §9.1 freight modes, customs and bonds, landed cost, cheapest mode, consolidated shipments, `cost_paths` (c_D,j(t)), §5 USPS postage, 3PL quotes |
| `sim05/rivals.py` | **WP2** (rev 1: WP5) | §8 rival pricing (with hysteresis), promotions, entry/exit, Poisson reviews, rival returns and contribution, customer-grid updates, `step_day`, `rival_only_run` |
| `sim05/suppliers.py` | **WP3** (rev 1: WP2) | §9.0 supplier pools, `m_n`, tier prices, offline θ_med / κ_med, accepted-lot defect mean |
| `sim05/procurement.py` | WP3 | §9.0–9.1 runtime: inquiries, RFQs, quotes, negotiation, samples, tests, POs and amendments, production, inspection, fraud, shipments, customs, escrow, bans |
| `sim05/wholesale.py` | WP3 | §9.2 runtime: wholesaler + Faire brands, stock chain, terms, credit, orders, returns, receivables, `wholesale_price_path` |
| `sim05/fulfilment.py` | WP3 | §5 / §10 3PL selection, onboarding, FIFO lots, storage, inbound, pick-pack, outbound transit and lateness, monthly billing |
| `sim05/demand.py` | WP4 | §1 arrivals with the thinning bound, §3 utility, three-level nested logit with subcategories and K_vis, §2 consideration, `EngineOptions`, `prepare_state` / `consideration_tables`, `serve_ours` (one queue), `grid_repeat`, **`rival_expected` (the only rival-demand path)**, §4 re-choice, §7 occasions |
| `sim05/ads.py` | WP4 | §2 GSP auctions, throttles (shared brand throttle), expected charges, expected impressions for G, `Zd`, `G`, `a_org`, `a_aw`, attribution, quality ramp, learning period, rival budgets, `solve_rival_bids` |
| `sim05/calibrate.py` | WP5 | §11.3 loop (steady state → 13-week warm-up → measure → B, C, D), post-convergence steps, warm history, cost_base, `nf_checks` |
| `sim05/world.py` | WP5 | `build_world`, save/load, `world_hash`, world bank CLI |
| `sim05/fakes.py` | architect (provided, working) | `tiny_world()`, **`realistic_world()`** (6 rivals × 45 items over 9 subcategories, 540 reserve templates, M = 30,000), **`FakeView`** (SimViewProtocol on a fake world) |
| `sim05/tools.py` (+ `tools_calibration.json`) | WP6 | §17 external tools behind research time, research clock |
| `sim05/policies/{base,forecast,baseline,strategies,tuning}.py` (+ `policy_params.json`) | WP6 | do-nothing, Holt–Winters, §9.5 rule baseline + frozen tail, every strategy / probe / branch arm, tuning driver |
| `sim05/sim.py` | WP7 | `Sim` (T0–T11), `SimView`, observation builder, action validation, frozen tail, hooks, snapshot / branch |
| `sim05/run.py` | WP7 | `run_policy`, `branch_run`, `Result`, options, `do_nothing_liq`, CLI |
| `checks/accept_v05.py` | WP8 | job list, cost model and automatic cuts, process pool, jsonl cache, hooks, report writer |

Ownership is by file: nobody edits a file they do not own. The three frozen files may only receive *additive* changes by
WP1 (new keys, new optional fields with defaults) when an implementer needs one. The implementer records the request as a
comment in their own module and uses a local constant until then. Each module keeps its own provenance registries:

```python
MODULE_INVENTED = {}          # key -> (value, 'why / which spec line is silent')
MODULE_NOT_IMPLEMENTED = []   # 'spec § ... : what is missing and the simplification'
MODULE_SPEC_NOTES = []        # 'spec § ... : ambiguity / conflict found and how it was read'
```

`provenance.collect()` merges them with the architect-level dicts of `constants.py`, prefixing keys with the module name.
The world pickle and every `Result` carry the merged registries, as in v0.4.

### 1.2 Reuse of sim_v04

`import sim_v04` was timed at 0.37 s. Its side effects are reading `pl_usps_rates.json` and `amz_fit_results.json` and
building the fixed template catalogue (`TEMPLATES`, 27 × 120) and `SIZE_TERCILES`. It writes nothing and runs no
simulation. So **`common.py` imports sim_v04 and re-exports named objects** (no copy). The v0.4 module-level constants
these objects read implicitly equal the v0.5 values; `tests/test_skeleton.py` checks the postage list `2023-07-09`, the
dimensional divisor 166 above 1,728 in³, category price log-normals and the 2.326-sd band, `.99` shares, pack weights,
densities, 120 templates per subcategory and case packs 6/12.

Re-exported as is (from sim_v04, line numbers of 2026-11-23):

| object | sim_v04 line | used by |
|---|---|---|
| `_key, _h64, _u53, _u32hi, _u32lo, _u16, _ndtri, _phi, _logit` | 280–352 | everybody (RNG) |
| `_gamma_qtable, _gamma_q, _gamma_table_kN, _poisson_ppf, _poisson_inv` | 355–370, 2905–2936 | demand, rivals |
| `daily_from_monthly, peak_norm, MONTH_DAYS, MONTH_OF_DOY` | 372–404 | paths, catalogue |
| `ISO2859, iso_plan` | 131, 419 | procurement, suppliers |
| `RATE_TABLES, postage_row, billable_lb, postage` (all six USPS lists 2023-07-09 … 2026-10-04_peak are in the json) | 446–472 | logistics, catalogue |
| `SUBCATS, SUBS_OF, TEMPLATES, TEMPLATE_BY_ID` | 476–609 | catalogue, tools |
| `draw_price, draw_weight_density, _band, SIZE_TERCILES, _sub_price_params, _density_params` | 612–685 | catalogue |
| `_bisect, _loguniform, _wmedian, _lfilter_ar1` | 426–440, 2712–2732 | all |

Ported (copied and generalised; the v0.4 code is the reference implementation and its audit history applies):

| v0.4 code | sim_v04 line | goes to | change |
|---|---|---|---|
| `Auction` | 695–758 | `ads.Auction` | several modelled bidders + outsiders; batch axes; per-bidder slot pmf and E[cpc] |
| `CatMarket.nl` / `agg` | 764–830 | `demand.NestedLogit` | our shop is one more shop; per (c,k) subsets of shops listing k; K_vis |
| `Sim._init_draws` (thinning with a world-fixed `p_hi`) | 3401–3431 | `demand.arrivals` | per (c,k,g); bound from `CatParams.thin_bound` (D58) |
| `World._attrs, _cost, _sku_fail, _screen_items, _new_slot, _block_A` | 935–1162 | `catalogue` | Dirichlet(20·w_dem), coverage rule, reserve templates, template MOQs, v0.5 F_j, no `K_A` |
| `World._set_E` | 1164 | `catalogue.draw_E` | no `m_Wc` |
| `World._repeat_setup` | 1356–1403 | `calibrate.solve_a_rate` + `rivals.grid_nodes` | stationary grid instead of a 5-year pool |
| `World._inner, _solve_level, _E_items` | 1474–1556 | `calibrate.solve_alpha_level` | warm-end populations; per rival shop masks |
| `World._gruen, _solve_sigmas` | 1558–1773 | `calibrate.solve_sigmas` | rival population; `avail` batch |
| `World._beta_resp, _solve_betas, _promo, _solve_deal, _dip, _solve_loss` | 1776–1934 | `calibrate` | single-item weeks with the own-elasticity offset (D55) |
| `World._ads_inputs, _ads_category, _auction_norm, _block_C, _block_D` | 1936–2160 | `calibrate.block_C/D` | awareness on rivals; own e_LR (D57); new-customer Newton (D65); M of §1 |
| `Paths` | 2742–2810 | `paths.Paths` | v0.5 series (FAX, LCL, FBX, r_f, postage schedule, cpc_index trend) |
| `Sim._post, _pay_mandatory, _pay_optional, _liquidity` | 3434–3490 | `ledger`, `finance` | credit menu, processor |
| `Sim._place_A/_supply_A` | 3561–3660 | `procurement` | supplier pools, tiers, modes, customs per entry |
| `Sim._ws_*`, `_place_B/_supply_B/_return_B/_ws_update` | 3661–3861 | `wholesale` | Faire brands, first-order free returns |
| `Sim._rivals` | 3862–3952 | `rivals.RivalMarket.reprice` | cost series c_D(t), ref within k (D72), hysteresis (D62), share-based exit for cost-plus |
| `Sim._tables, _demand, _rechoice, _serve_waiters, _rival_expect` | 3953–4352 | `demand` | subcategories, multi-shop consideration, exact candidate sampling, one queue |
| `Sim._ship, _due, _accrue, _close` | 4353–4908 | `fulfilment`, `aftersales`, `finance`, `sim` | v0.5 processor and credit |
| `Sim.liquidation_equity, _takeover_prices` | 4735–4986 | `ledger.liquidation_equity`, `sim.Sim.frozen_tail_prices` | v0.5 formula, K0 compounding |
| `BaselinePolicy.channel_rule, _supply` | 5101–5251 | `policies.baseline` | landed-cost channel comparison of §9.3 |
| `accept_v04.run_all, load_cache, Report.row, noise` | 95, 742–830 | `accept_v05` | new rows, cost model, cuts |

Not reused: block E (`E_step_*`, `block_E`), the 5-year customer pool, takeover state, `split_costs`, `set_m_Wc`,
wages/FTE. v0.5 deletes all of them.

### 1.3 Data model

Units: money in US$ (float64), days are integers (day 0 = 1 January of simulated year 1, warm-up = days −91..−1),
weights in lb, volumes in in³ (cubic metres only inside `logistics`), rates per day unless the name says `_yr` / `_mo` /
`_wk`. Indices: `c` category name (`'toys','apparel','accessories'`), `ci` 0..2; `k` subcategory 0..8 within the category
(code `SUBS_OF[c][k]`); `j` item index within the category; `s` shop index within the category (**0 = our shop**, 1..R
active rivals, R+1..R+E dormant entrants); `g` region 0..3 (NE, MW, S, W); `seg` alpha segment 0..2.

All per-category arrays cover **every template the world uses in that category**: rival items and all reserve templates
(≈ 1,080 − rival items ≈ 860 per category). This keeps "an agent lists a template" an index operation.

Static (world, built once, read-only at runtime; `state.py`):

| dataclass | shape | key fields |
|---|---|---|
| `ItemStatic` | arrays [n] | `tid, sub, owner (-1 reserve / s), name, hts, duty0, two_channel, case_pack, p_ref, ship_ref, P_ref (= pbar[j,0]), weight_lb, vol_in3, bill_lb, post_by_region [n,4], F, L, m (= c_D,j(0)), E, alpha, zeta, delta, quality, q_rev, units_ref, theta_ref [n,3], W0, c0, offered, list_rank, A_years`; rev 2: `custom_moq, spot_moq, q_r` (D71) |
| `ShopStatic` | arrays [S] | `kind, public_id, Rev_target, u_s, algo, hazard, b_s, tau_s, phase, promo_p, leniency, age_years, q_rev_sc, promise_days, ontime, late_mean, rho_cp, rho_a, ad_eps, sub_counts [S,9]` |
| `CatParams` | scalars / small arrays | `M, conv, d_level, sigma, sigma_b, beta_*, lambda_loss, beta_len, rho0, rho_pol, a_rate, bg_*, lapse_daily, theta_ref_shop [S,9,3], cpc_ref, mu_bid, sigma_bid, kbar, psi, a_max, kappa_org_med, Zd_med, ret, keep, den, g_c, eta, AOV, rep, w_dem [9], season [365], peak [365]`; rev 2: `theta_def_rival, thin_bound (q1,q2,q3), rep_shop [S], e_LR_own [S]` |
| `SupplierTable` | arrays [U] | `item, kind, certified, years, eps, c0_u, n_tiers, tier_q [U,4], tier_price [U,4], kappa, theta_u, floor_frac, patience, fraud, spot_moq, custom_moq (= template's), lead_*, guaranteed, raise_frac, reply_p, list_lo, list_hi`; rev 2: `fraud_kind` (D91) |
| `WholesaleConfig` | per category | brands, minimums, credit, `s_c, delta_c, lag_days, instock_normal, instock_shock, oos_weeks` |
| `CatWorld` | per category | `items, shops, params, suppliers, wholesale, targets, diag` |
| `WarmHistory` (rev 2) | per category, D = 91 days, rival items only | `p, shipfee, strike, in_stock, rating1, n_reviews [D, nr]`, `searches [D, nterm]` (S_t), `visits [D, S]`, `first_slot_cpc` per term, `revenue [D, S]` (latent, acceptance only) |
| `World` | one | `seed, cats, targets, params, threepl_quotes [3], warm (MarketState at end of day −1), backcast, diag, provenance`; rev 2: `warm_history {c: WarmHistory}`, `cost_base {c: dict(month_start, cD [M,n], W [M,n])}` (base paths, days −91..1,459), `shocks` (catalogue draw for the shock track, D88) |

Dynamic (runtime; one `MarketState` per category; rivals and our shop in the same arrays):

| dataclass | shape | key fields |
|---|---|---|
| `ItemDyn` | [n] | `p, shipfee, P, regular_P, pref, promo_until, promo_depth (per item: shop promotions set all items of the shop; RO-promo sets one), deal_ring [90,n], units_ring [28,n], units_yday, nrev_ring [365,n] (integer-valued for every shop, D51), nrev365, nrev_total, rate_w, rate_ws, listed, list_day, in_stock, cost_last, anchor0, cost0` |
| `ShopDyn` | [S] | `active, Zd, G, orders_total, a_org, a_aw, d_eff [S,4], ontime_90, late_mean_90, leniency, promise_days, fast_promise, low_share_days, high_margin_days, entered_day, exited_day, revenue_ring [180,S], ad_quality, first_click_day, clicks_total, store_open` |
| `AdBook` | per category | `terms` (9 head + one brand term per shop; ours `('brand','us')` in every book with one bid and budget, D76), `bid [nterm,S]`, `budget [nterm,S]`, per-day `spend, clicks, impressions_w` (expected slot-weighted, D63), `searches_exp`, `first_slot_cpc`, `bid_changed_day` |
| `CustomerGrid` (rivals) | [S, nL, nP] | alive mass per (λ, p) cell; BG/NBD with lapse is memoryless given (λ, p, alive), so the grid is an exact expected-value state |
| `OurCustomers` | [n_cust] | `cid, lam, p, seg, reg, alive, lapse_day, mult, born_day, n_orders, no_repeat, want_ring [14], oos_ring [14]` |
| `MarketState` | per category | `day, items, shops, ads, rcust, ours, display, our_order, rival_cost, extra` |

The firm side (ledger, processor, credit, procurement, wholesale accounts, 3PL, after-sales queues) lives inside the
classes of `finance`, `procurement`, `wholesale`, `fulfilment` and `aftersales`. The `Sim` owns one instance of each and
passes the `Ledger` to all of them, so every money movement is a `Ledger.post`.

Cost paths (critique 27): c_D,j(t) and W_j(t) are computed **once** per (world, paths): for the base paths at world build
(`World.cost_base`, monthly, D16) and, for runs with shocks, once at `Sim` start (`logistics.cost_paths`,
`wholesale.wholesale_price_path`). Nothing recomputes them inside the daily loop.

### 1.4 RNG key scheme

Two kinds of randomness, as in v0.4:

1. **World generation** (sequential, done once): `common.gen(seed, family, ci, ...) = np.random.default_rng([seed,
   WG[family], ci, ...])`. `ci` and any further part are **separate seed-sequence elements**, never added to `WG[family]`
   (the rev-1 docstring said "+ ci", under which `threepl` 80 + 1 would collide with `credit` 81). Families: world 1, cat 2,
   rivals 10, items 20, elasticity 30, rival_rules 40, quality 50, suppliers 60, wholesale 70, threepl 80, credit 81,
   list_order 90, warmup 100, shocks 110 (D88), moq 120 (D71). Adding a family never shifts another.
2. **Runtime** (counter-based, common random numbers): every draw is a pure function of
   `(world_seed, run_seed, day, purpose, entity...)`: `key = common.stream_key(world_seed, run_seed, day, purpose,
   *entity)`, then `u = _u53(_h64(ids, key))` for a vector of entity ids. No generator state is carried across days, so
   day t never depends on run length or on the policy, and twin runs see the same shopper wherever it exists in both runs.
   Counts use inverse-CDF draws with fixed uniforms, so a changed mean adds or removes only marginal units.

`run_seed` enters only purposes marked "run"; "world" purposes use `run_seed = −1`, so supplier traits, quotes, wholesaler
stock chains, rival repricing events and rival review arrivals are the same in every run of a world.

Runtime purposes (`common.Purpose`):

| id | name | scope | entity / ids | draws |
|---|---|---|---|---|
| 1 | `NEW_COUNT` | run | (ci, k, g) | two uniforms: N_cand and N_rest (D58) |
| 2 | `GAMMA` | run | (ci) | γ[c,t] (§1) |
| 3 | `SHOPPER` | run | (slot), ids = shopper ids | one stream per slot of `common.SLOT` (D59) |
| 4 | `CUSTOMER_TRAITS` | run | ids = cid | λ, p, lapse time, mult (§7) |
| 5 | `OCCASION` | run | (slot), ids = cid / occasion uid | occasions, subcategory, term, auction, accept, item (§7) |
| 6 | `RECHOICE` | run | ids = order / arrival uid | stockout destination, waitlist join (§4) |
| 7 | `XI` | run | ids = item index | ξ[j,t] (§3) |
| 8 | `SHIP` | run | ids = order uid, **purchase day in the key** | handling, transit, late (§5, D60) |
| 9 | `AFTERSALE` | run | ids = order uid, purchase day in the key | defect, return, lag, satisfaction, review, stars, ticket, chargeback (§6) |
| 10 | `AUCTION_STATS` | run | (term) | first-slot CPC samples for the keyword tool (§17) |
| 11 | `RIVAL_PRICE` | world | (ci, s, j) | cost-plus hazard, algorithmic phase (§8) |
| 12 | `RIVAL_PROMO` | world | (ci, s) | weekly shop promotion start, depth, duration (§8, D56) |
| 13 | `SUPPLIER_REPLY` | world | (supplier, request no.) | reply, delay, RFQ quote count (§9.0) |
| 14 | `SUPPLIER_QUOTE` | world | (supplier, tier, month) | validity, after-sample raise |
| 15 | `SAMPLE` | world | (supplier, sample no.) | sample price, time, revisions |
| 16 | `PRODUCTION` | run | `po_key` (ci, j, n) | LT noise, delay, pre-production sample (D60) |
| 17 | `LOT_QUALITY` | run | `po_key` | lot defect rate, defectives, inspection sample |
| 18 | `TEST` | run | (j, attempt) | children's-product test |
| 19 | `FREIGHT` | run | (booking day, min po_key, mode) | transit days, delays (D60) |
| 20 | `WHOLESALE_STOCK` | world | (ci, j) | stock chain |
| 21 | `WHOLESALE_LEAD` | run | order id | lead time |
| 22 | `CREDIT` | run | (product, application no.) | approval, funding delay, rate |
| 23 | `THREEPL` | run | (provider) | onboarding days |
| 24 | `TRENDS` | world | (term, region, data day, query day) | k_t, noise, spikes (§17) |
| 25 | `KEYWORD` | world | (term, month) | volume bias b |
| 26 | `TOOL_EST` | run | (tool, target, data month or day) | traffic noise (per shop + per data month, D66), forecast noise |
| 27 | `RESEARCH_TIME` | run | (call no., day) | minutes per call |
| 28 | `T_DRAW` | run | () | scoring day T |
| 29 | `ENTRY` | world | (ci) | entrant details |
| 30 | `POLICY` | run | (any) | randomness inside scripted policies |
| 31 | `QUEUE` (rev 2) | run | (ci), ids = arrival uids | random order of all our arrivals of the day (D61) |
| 32 | `RIVAL_REVIEW` (rev 2) | world | (ci), ids = j / (j, r) | Poisson review counts and their stars (D51) |

**Shopper slot layout (D59).** Each per-shopper quantity has its own stream `stream_key(..., SHOPPER, slot)` evaluated on
the shopper ids, so the number of draws per shopper is unlimited and no draw depends on how many shops are eligible or in
which order they are listed. Slots (`common.SLOT`): BOUND 0 and BOUND_U 1 (thinning component and its conditional uniform),
ORG_US 2, AW_US 3, TERM 4 (two 32-bit halves: brand-search draw and which aware shop), PART 5 (participation of modelled
bidders, 16-bit quarters), NOUT 6, CLICK 7 (16-bit quarters for slots 1–4), SEG 8, BUY 9, SHOP 10, ITEM 11, WAIT 12,
RECHOICE 13; `SHOP_BASE + s` (32 + s: organic hi / awareness lo of shop s ≥ 1, **indexed by the shop index**);
`OUT_BASE + i` (64 + i: outsider i's ln-score). Occasions use the same layout under `OCCASION`.

**Thinning (D58, port of v0.4 `_init_draws`).** For every (c, k, g, t): λ = mean_N·w_dem[k]·w_g·γ, `N_cand =
Poisson⁻¹(u1; λ·p_hi)`, `N_rest = Poisson⁻¹(u2; λ·(1 − p_hi))`, N = N_cand + N_rest, with `p_hi = q1 + q2 + q3` from the
**world-fixed** bound `CatParams.thin_bound`: q1 = min(1, 1.5·κ_org_med) (our a_org ≤ κ·1.5 always), q2 = (1 − q1)·a_max,
q3 = (1 − q1)(1 − a_max)·min(1, 2.5·ctr1) (our click probability on any search ≤ ctr1 × the brand multiplier 2.5).
Candidate i draws its component b with probability q_b/p_hi (BOUND) and a uniform inside it (BOUND_U); the other
components' uniforms are conditional on b (v0.4 method). It considers us organically iff its organic uniform < a_org_us(t),
and so on. Because the bound does not depend on the day's a_org, a_aw, bids or quality, every twin (B0, adsoff, probes)
materialises the **same** candidates with the **same** uniforms. Non-candidates can never consider us and enter only the
rival expected values.

**Order uids (D60).** `common.order_uid(kind, base_id, occ_no)` = kind (new / repeat / wait, 2 bits) << 61 | occ_no
(8 bits) << 53 | base_id (shopper id or our customer's cid, < 2^53). All order-level draws (SHIP, AFTERSALE, RECHOICE) use
the order's purchase day in the key and its uid as id, never a daily counter, so one extra order in a twin does not shift
any other order's draws. The uid is also the public order id. PO-level draws use `po_key = (ci, j, n-th PO of item j)`.

Shopper ids: `((t + 100000)·64 + ci·16 + k) << 30 | g << 28 | stream << 27 | local_index` (stream 0 = candidates). Our
customers get `cid = shopper id` at birth.

### 1.5 Daily loop (§12) — function map

One simulated day `t` (`Sim.step(t)`). Warm-up days (−91..−1) run only the rival side (`rivals.RivalMarket.step_day`)
inside `calibrate`; the Sim starts at day 0 from `world.warm`.

| §12 step | what | module.function |
|---|---|---|
| T0 | apply yesterday's actions: listing (gate D93), display, prices (cap hides, D84), ship fees, bids, budgets, procurement requests and PO amendments, payments (optional spend, skipped if unaffordable), credit applications, MCA acceptance, prepayments, subscriptions and plan, 3PL choice, refund/ticket rules. On t = T: apply, then switch control to the frozen baseline | `sim.Sim._apply` → `procurement.Procurement.submit`, `wholesale.Wholesale.submit`, `fulfilment.ThreePL.choose`, `finance.FirmFinance.apply_actions`; market fields written into `MarketState` |
| T1 | exogenous values for t (precomputed) | `paths.Paths.at(t)`; cost paths from `world.cost_base` or the Sim's precompute |
| T2a | supplier events | `procurement.Procurement.step(t)` |
| T2b | logistics: bookings, customs, arrivals into the 3PL | `procurement.Procurement.step_logistics(t)` → `fulfilment.ThreePL.receive_lot` |
| T2c | wholesaler: W updates, stock transitions, deliveries | `wholesale.Wholesale.step(t)` |
| T2d | 3PL go-live, credit decisions and funding, MCA offer | `fulfilment.ThreePL.step(t)`, `finance.Credit.step(t)` |
| T3 | rivals reprice (yesterday's prices; hysteresis D62), shop promotions start/end, entry/exit | `rivals.RivalMarket.reprice`, `RivalMarket.entry_exit` |
| T4 | (a) state from yesterday → (b) ads → (c) consideration tables, **in this order** (D95) | (a) `demand.prepare_state` (memory, display windows, utility, eligibility, a_org, a_aw, S_t per term); (b) `ads.prepare_ads(..., st, our_quality)` then `ads.shared_term_throttle` for our brand term over the three books (D76); (c) `demand.consideration_tables(..., st, dayads)` |
| T5 | arrivals N_cand / N_rest; our customers' occasions; waitlist returns | `demand.arrivals`, `demand.our_occasions`, Sim waitlist |
| T6 | our arrivals in **one queue** sorted by `Purpose.QUEUE` (D61): term → auction/clicks → choice → reserve stock and charge; stockout re-choice; waitlist. Then rivals' expected sales given our outcome. Expected charges of unsampled searches (D94) | `demand.serve_ours(...)` → `OursDay`; `demand.rival_expected(..., ours)` → `RivalDay`; `ads.expected_charges`; reports in `ads.Attribution` |
| T7 | 3PL ships: FIFO lots, transit / late draws (uid-keyed), revenue and COGS | `fulfilment.ThreePL.ship_orders` |
| T8 | deliveries → returns and refunds → reviews (visible next day) → chargebacks, closure check → reserve → payouts (reserve first, then 12 % MCA) | `aftersales.AfterSales.step`, `finance.Processor.step` |
| T9 | accruals: expected impressions for G (D63) and the Zd / G recursions for t + 1; rival reviews (Poisson, D51), customer grids, rings; storage, interest, subscriptions | `ads.impressions_head`, `ads.accrue`, `rivals.RivalMarket.post_sales(market, t, rday)`, `fulfilment.ThreePL.accrue_storage`, `finance.FirmFinance.accrue` |
| T10 | settlement: (a) mandatory payments due today (billing cycles D77); (b) revolving draws (bank line before card), else overdue at 1.5 %/month; (c) suspension (> 7 days overdue; wholesaler terms cancelled at 30); (d) ledger check, liquidity, bankruptcy | `finance.FirmFinance.settle(t)` |
| hooks | acceptance hooks registered for day t (D96) | `Sim` calls `fn(sim, t)` |
| T11 | observation (static public part shared, histories as views), `policy.act`; actions take effect at T0 of t + 1 | `sim.Sim._observe`, `tools.ToolBox` |

After T10 of day T + 182 the score is computed (`ledger.score`, `ledger.bankrupt_score`).

### 1.6 One rival-day path (D101, critique 5)

There is exactly one function that computes rival demand: `demand.rival_expected(world, cw, market, tables, dayads, paths,
t, N, ours)` (new shoppers) together with `demand.grid_repeat` (rival customers' repeat purchases; its only owner is WP4).
`ours=None` means our shop is absent. `rivals.RivalMarket.step_day` is only the composition reprice → `prepare_state` →
`prepare_ads` → `consideration_tables` → arrivals (expected or realised) → `rival_expected(ours=None)` →
`impressions_head` / `accrue` → `post_sales`. The Sim composes the same functions with `ours = OursDay`. The warm-up, the
RO twins, the do-nothing run and every Sim day therefore use the same code. WP2's test: a 365-day do-nothing Sim and
`rival_only_run(arrivals='realised', run_seed=0)` give the same rival revenues to 1e-9. WP4's test:
`expected_category(include_us=False)` equals `rival_expected(ours=None, N = expected)` at the same state.

---------------------------------------------------------------------------------------------------------------------------

## 2. Spec coverage table

Status: **I** implemented as specified; **S** simplified (the simplification is stated and goes into `NOT_IMPLEMENTED` or
`INVENTED` at runtime); **N** not implemented in v1 of the simulator (reason given); **R** report-only / acceptance.

| spec | mechanism | module.function | status / simplification |
|---|---|---|---|
| §0 rule 1 | calibrate at the operating state, measure on the simulated population | `calibrate.measure` | I (warm-up end, expected values) |
| §0 rule 2 | simple strategies must not win | `policies.strategies`, R46–R51, R74–R80 | R |
| §1 | `mean_N = M·S_day·H_norm·X^η·Z·(1+g_c)^(t/365)` | `demand.mean_arrivals` | I |
| §1 | γ[c,t] ~ Gamma(k_N, 1/k_N) | `demand.arrivals` | I (k_N INVENTED = 20, v0.4) |
| §1 | N[c,k,g,t] ~ Poisson(mean_N·w_dem·w_g·γ) | `demand.arrivals` | I, split into candidate / rest streams with a world-fixed bound (D58; the sum is exactly Poisson) |
| §1 | ln Z AR(1) | `paths.build_paths` | I (φ 0.98, σ 0.02 INVENTED v0.4) |
| §1 | active customers excluded from new-customer consideration | — | S (D3) |
| §1 | S_day, H_norm | `catalogue.season_tables` | I (v0.4 tables, INVENTED v0.4) |
| §1 | g_c, Rev_s, R, conv, w_dem | `catalogue.draw_*`, `constants.W_DEM` | I; R55 checks the Rev_s generator |
| §1 | M from Rev_s, rep_c, AOV_c, conv | `calibrate.block_D` | I |
| §1 | category Dirichlet shares | `catalogue.draw_world_targets` | S: drawn and reported only (D10) |
| §1 | December index on a Z-off twin | `demand.arrivals(z_neutral=True)` for 5 seeds | R (R21, D70) |
| §2 | consideration union of organic, paid, awareness; only shops with in-stock items in k | `demand.consideration_marginals`, `demand.serve_ours` | I for our candidates (exact joint sampling); S for the rival expected engine (independent per-shop consideration with exact marginals, D4) |
| §2 | Zd recursion, δ_Z = 19 %/yr = 1 − 0.81^(1/365) per day, ω (0 main) | `ads.accrue`, `constants.DELTA_Z_DAY` | I (D98); ω = 0.2 sensitivity NOT_IMPLEMENTED (guard, DA-10) |
| §2 | a_org | `ads.organic_reach` | I; v0.6: our shop pinned at kappa_org_med from day 0, rivals unchanged (D141, `econ.WORLD_DEFAULTS`) |
| §2 | G recursion (slot-weighted head-term impressions / mean_N) | `ads.impressions_head`, `ads.accrue` | I: expected impressions over all participating searches given the day's realised search counts (D63) |
| §2 | a_aw | `ads.awareness_reach` | I; v0.6: our head start G0 from aw_ref (add form, h_aw 1.35, `sim.Sim._init_state`, D142) |
| §2 | term choice (π_brand among aware shops) | `demand.prepare_state`, `demand.serve_ours` | I |
| §2 | GSP per search | `ads.Auction` | I (kbar 2, σ_bid 0.5, ctr1 0.06, d 0.7 INVENTED v0.4; r_min $0.05 public, D7; per-search quality noise σ_q 0.2 on modelled bidders, D104) |
| §2 | clicks on outsiders / on shops with no stock | `demand.serve_ours` | I |
| §2 | budget throttle by expected search volume | `ads.throttle`, `ads.shared_term_throttle` | I (our brand term one budget, D76) |
| §2 | brand-term multipliers | `ads.Auction` | I |
| §2 | cpc_ref, μ_bid solve | `calibrate.block_C`, `ads.solve_rival_bids` | I |
| §2 | cpc_index +0–8 %/yr | `paths` | I (trend per world + AR(1), D40) |
| §2 | bid cap $25 (public) | `interface.PUBLIC`, `sim.Sim._apply` | I |
| §2 | new advertiser quality ramp, learning period | `ads.our_quality`, `ads.learning_cpc` | I (D12–D13; own-brand clicks excluded, DA-3; CPC capped at the bid, DA-9); ramp-strength sensitivity {0, 0.2, 0.4} NOT_IMPLEMENTED (DA-10) |
| §2 | free product listings | `ads.organic_reach` | S: folded into a_org |
| §2 | privacy shock +31 % | `constants.SHOCK_CATALOGUE` | S: report-only shock track (D88) |
| §2 | rival ads: DS budget, cap 10 %, ε_ad, split by expected searches, lowest spending bid | `ads.rival_budgets`, `ads.solve_rival_bids` | I (base = trailing 28-day revenue, D83; weekly, joint lowest spending bid, D35 rev 3) |
| §2 | our charges from searches not sampled (rival customers' occasions on head / rival brand terms) | `ads.expected_charges` | I as expected values (D94) |
| §2 | reported orders = 7-day view-through; true increment by ads-off twin | `ads.Attribution`, run option `ads_off` | I / R (R15); v0.6: awareness-route view-through credit s7 (D154 F5, world lever `vt_credit`, **default off** since option (c), 2026-11-26; switched on with `econ=dict(vt_credit=True)` it moves B0's bids, so ad-running runs differ from the E+ records; off, the default is bit-equal to E+) |
| §3 | utility (all terms incl. cold-start terms, ξ) | `demand.utility` | I (ξ sd 0.05 INVENTED v0.4) |
| §3 | pbar[j,t] = P_j·CPI_t/CPI_0 | `demand.prepare_state` | I (rival P_j = P_ref; D73) |
| §3 | nrev365, nmed per k | `demand.update_memory` | I (nmed over all listed rival items of k, D81) |
| §3 | rating_eff (m = 10, τ = 180) | `aftersales.rating_update`, `rivals.RivalMarket.post_sales` | I (integer reviews for all shops, D51) |
| §3 | d_eff | `demand.update_memory` | I (region-specific only with fast promise, D39) |
| §3 | deal flag, pref, loss aversion | `demand.update_memory`, `demand.utility` | I (d_min 0.05, f_deal 0.05, ρ_ref U(0.85, 0.95) INVENTED v0.4) |
| §3 | nested logit with K_vis windows | `demand.NestedLogit` | I |
| §3 | display order | `demand.display_windows` | I (price above the §13 cap: hidden, D84) |
| §3 | delta = d_level + u_s + ζ_j | `catalogue`, `calibrate` | I |
| §3 | calibration of alpha, d_level, σ, σ_b, β_r, β_n, β_0 | `calibrate.block_B` | I |
| §3 | β_deal, λ_loss | `calibrate.solve_deal`, `solve_loss` | I on single-item weeks with the own-elasticity offset (D55, §3 vs §14/§15 conflict recorded) |
| §3 | template calibration state (§11.1 step 8) | `calibrate.solve_templates` | I |
| §3 | optimal-price formulas | — | R only |
| §3 | marketplace offer layer | — | N (spec: v2) |
| §4 | per-shopper stockouts, conditional re-choice, π_wait 0.6 | `demand.rechoice`, `demand.serve_ours` | I; one random queue of all arrivals (D61) |
| §4 | waitlist "补货后回来" | `demand.serve_ours`, Sim waitlist | I with the v0.4 rule (return on the restock day, price-change logit, FCFS, 60-day expiry, D75) |
| §4 | returning customers re-choose against a drawn rival set | `demand.serve_ours` | I |
| §4 | λ_eff = λ(1 − 0.22 f), 13-month window | `demand.our_occasions` | I |
| §4 | σ, σ_b on Gruen with fallback | `calibrate.solve_sigmas` | I (exact would-be-buyer flows with the refill, new + returning customers, rival bound, D112; search robustness D123) |
| §5 | billable weight, USPS tiers, zones, postage schedule | `logistics.outbound_postage`, `paths.postage_schedule` | I (D2: 2024-07-14 = day 194; D41) |
| §5 | transit and late days | `fulfilment.ThreePL.ship_orders` | I (v0.4 tables) |
| §5 | customers pay shipping; return postage | `rivals`, `demand`, `aftersales` | I (D42) |
| §5 | FIFO lots | `fulfilment.Inventory` | I |
| §5/§10 | 3PL mandatory, quotes, onboarding, minimum, setup fee, pre-live 2× storage | `logistics.threepl_quotes`, `fulfilment.ThreePL` | I (D17); monthly billing (D77); no termination (spec has no action, D85) |
| §5 | oversize surcharges | — | N (spec: not modelled) |
| §6 | return probability logistic; ρ0, ρ_pol on rivals | `aftersales.return_prob`, `calibrate.solve_returns` | I; rivals' returns depend on leniency and a defect covariate (D67) |
| §6 | refunds, resale, refused returns, chargebacks, $15 fee | `aftersales` | I |
| §6 | satisfaction → stars; Pr(review) = q_rev[j] | `aftersales`, `rivals.review_arrivals` | I (thresholds INVENTED v0.4); rivals Poisson (D51) |
| §6 | q_rev per shop, item noise | `catalogue.draw_quality` | I |
| §6 | Shopify Payments: rates, payouts, reserves, closure | `finance.Processor` | I; after Shopify 'off' payouts and refunds continue (D99) |
| §6 | rival leniency U(0.3, 0.8) | `catalogue.draw_shop_traits` | I |
| §6 | tickets, seller cancellation = 10 days late | `aftersales` | I (D43) |
| §7 | BG/NBD + lapse, occasions, acceptance, θ_ref | `demand.our_occasions`, `demand.grid_repeat`, `rivals.grid_nodes`, `rivals.stationary_mass` | I (ours sampled, rivals on a grid); θ_ref per segment (D64), rivals' θ_ref = warm-end value (D115, D124); dropout after waitlist purchases of customers (DA-8) |
| §7 | brand / head search of occasions, ads charged, choice unchanged | `demand.serve_ours`, `ads.expected_charges` | I |
| §7 | delivery speed adjusts λ_i | `aftersales.speed_mult` | I (k_speed 0.03 INVENTED v0.4) |
| §7 | a_rate on 52-week repeat share | `calibrate.solve_a_rate` | I |
| §8 | rival structure, ≥ 2 rivals per k | `catalogue.rival_assortments` | I |
| §8 | cost-plus and algorithmic pricing | `rivals.RivalMarket.reprice` | I; ref within k (D72); cent grid and 1 % hysteresis (D62) |
| §8 | temporary promotions | `rivals.RivalMarket.reprice` | I per shop (D56, v0.4 [verified]); single-item weeks injected only in RO twins (D55) |
| §8 | warm-up: analytic steady state + 13 weeks; age, A_j, orders_total, review history | `calibrate.steady_state`, `calibrate.warm_up` | I |
| §8 | exit and entry | `rivals.RivalMarket.entry_exit` | I (one dormant entrant per category, D22) |
| §8 | rival stock / procurement | — | S: rivals never stock out (D5) |
| §8 | cross-seller dispersion, cross-price elasticity | — | N (spec moves them to v2) |
| §9.0 | supplier pools | `suppliers.generate_pools` | I; template-level MOQs (D71); 4-tier breaks (D79) |
| §9.0 | m_n, θ_med, κ_med | `suppliers.m_n`, `calibrate_theta_med`, `calibrate_kappa_med` | I (offline, cached) |
| §9.0 | replies, RFQs, validity, deterministic quotes, after-sample raise | `procurement` | I; RFQ quotes ≤ pool size (D78) |
| §9.0 | negotiation state machine, samples, LT_prod, tests | `procurement` | I |
| §9.0 | fraud 2 % (never ship; wrong goods "以次充好") | `procurement` | I (D91) |
| §9.1 | landed cost, modes, customs, bonds, aggregation | `logistics` | I (FCL drayage INVENTED) |
| §9.1 | forwarder quote validity, booking-ahead hints | `logistics`, `tools.ToolBox.freight_quote` | S: price locked on the booking day |
| §9.1 / §17 | forwarder exceptions (missing documents, rolled containers, customs exams) | — | N: no frequencies or costs in the spec; lead-time noise stands in |
| §9.1 | inspection, rework | `procurement` | I |
| §9.1 | payments, escrow, Guaranteed, balance due, cancellation, ban | `procurement` | I |
| §9.1 | PO amendment "改单重新报价，已付定金按比例扣" | `procurement` (Action.po_amendments) | I (reading D90) |
| §9.1 | c_D,j(t) reference series | `logistics.cost_paths`, `world.cost_base` | I (monthly, D16; unit price at the tier of q_r,j, D71; precomputed) |
| §9.2 | W_j, stock chain, wholesaler + Faire, terms, returns, pass-through | `catalogue.wholesale_prices`, `wholesale` | I |
| §9.3 | baseline procurement | `policies.baseline`, `policies.forecast` | I; v0.6: P2 'observed' (D145) |
| §9.4 | tariff shock fragility | R54, R27 | R |
| §9.5 | rule baseline and frozen tail | `policies.baseline.RuleBaseline` | I; 8 constants tuned, the rest at starting values (D89); v0.6: P1, P3, P4 (D144, D146, D147), constants re-tuned and frozen (D149) |
| §10 | ledger | `ledger`, every module posting | I |
| §10 | K0, deposit interest, credit menu, overdue | `finance.Credit` | I (D31) |
| §10 | fixed costs, Shopify plans incl. Basic annual $29 | `finance.Subscriptions` | I (D24, D92, D102) |
| §10 | billing days of the ad platform, 3PL, interest, loans | `finance.Payables` | I (D77) |
| §10 | mandatory / optional payments, suspension, bankruptcy | `finance.FirmFinance` | I |
| §10 | score, T, frozen tail, liquidation equity, bankruptcy score | `ledger`, `sim.Sim.frozen_tail_prices` | I (expected refunds D80) |
| §10 | sales tax / income tax | — | N (spec allows) |
| §10 | K0 log-uniform option | run option `K0` | I (off by default) |
| §11.1 | steps 1–8 | `catalogue`, `calibrate.solve_templates` | I |
| §11.2 | parameter layers | `catalogue.draw_*` | I |
| §11.3 | draw / solve table, loop, post-convergence steps | `calibrate.calibrate_world` | I (section 3.2) |
| §11.4 | held-out worlds | `world.build_world(overrides=...)` | S: hook only |
| §11.5 | calendar, weekly grid, bootstrap residuals | `paths` | S: no historical series offline → synthetic AR(1) residuals (D40) |
| §11.5 | shock catalogue (real magnitude and duration, random start, ≤ 1 per series) | `paths.catalogue_shocks`, `constants.SHOCK_CATALOGUE` | S: implemented with INVENTED shapes and rate; main round on base paths ("no-shock worlds"), shock track report-only (D88) |
| §11.5 | tariffs, cpc index, postage index, surcharges | `paths` | I |
| §11.5 | search backcast | `tools.backcast_search`, `calibrate.backcast_params` | I |
| §11.5 | replay track | — | N (needs the real 2018–2025 history) |
| §11.6 | catalogue, caps, coverage, names, apparel one size | `catalogue` | I |
| §12 | daily order | `sim.Sim.step` | I (1.5) |
| §12 / §17 | research time 10–30 min per call, 240 min per role per day; deferred to the next T11 | `tools.ResearchClock`, `tools.ToolBox` | I (7 roles, D46); every rival page / store / history, traffic estimate, platform search and freight quote is a charged call |
| §13 | action ranges | `sim.Sim._apply` | I; price above the cap hidden not rejected (D84); listing needs stock on hand or in transit (D93) |
| §14 | acceptance | `accept_v05.py` | section 5 |
| §17 | trends, keyword planner, rival pages, traffic, price history, platforms, 3PL, forwarder, Shopify twin | `tools` | I (traffic noise D66; related queries only among head and brand terms) |
| §17 | failure-mode logging of LLM agents | — | N (no LLM in this round) |

---------------------------------------------------------------------------------------------------------------------------

## 3. World generation and calibration

### 3.1 Block A (closed form, `catalogue.py`, `logistics.py`, `suppliers.py`)

Per world (`seed`), in this order (each family its own generator, 1.4):

A0 World targets: `a_W ~ N(0, 0.20²)`, `lambda_G ~ U(0.83, 0.985)`, `e_LR ~ LogU(0.014, 0.24)`, `beta_d ~ LogU(0.005,
0.03)`, `e_rating = 0.417·e^{N(0,0.2²)}`, `e_nrev = 0.236·e^{N(0,0.2²)}`, `H_lapse ~ U(1.5, 3)`, `passthrough ~ U(0.10,
0.15)`, `share_algo ~ U(0.3, 0.7)`, `rho_ref ~ U(0.85, 0.95)`, `lift_len ~ U(0.05, 0.15)`, `w_seg ~ Dirichlet(8·1)`,
`a_seg` normalised to `w_seg·a_seg = 1`, `omega = 0`, `cat_share ~ Dirichlet(10/3·1)` (report only), cpc_index trend
`~ U(0, 0.08)`/yr, `K0 = 500,000`.

A1 Category targets (per c): `b_Wc`, `e_Wc`, `conv ~ LogU(0.005, 0.058)`, `repeat52 ~ U(band_c)`, `dip ~ U(0.06, 0.22)`,
`s_aw ~ U(0.3, 0.7)`, `share_org ~ U(0.3, 0.6)`, `R ~ U{4..7}`, `g_c ~ U(0.03, 0.08)`, `eps_c ~ N(0, 0.4²)` →
`cpc_ref`, `q_rev_c ~ U(0.01, 0.03)`, `ret_c`, wholesale `s_c`, `delta_c`, `lag_c`, in-stock rates, promo depth `d_c`.

A2 Rival shops (per c): `Rev_s` truncated log-normal, traits, item count U{20..60}; our shop's q_rev[0,c]; one dormant
entrant per category.

A3 Assortments (§11.6): Dirichlet(20·w_dem[c]) shares, multinomial counts, joint (subcategory, price) redraws, templates
without replacement, cap 100 per k, coverage rule (≥ 2 rival shops per k); counters `moved`, `cap_redraws`,
`band_redraws`.

A4 Items (rival and reserve): weight and density, parcel, `ship_ref`, `F_j = 2.73 + 0.48 + 0.30 + ship_ref·(1 + ret_c)`,
`L_j`, `m_j` (step 5), item screen, category screen on rival items, `E_j`, `zeta_j`, `quality_j` (D33), `q_rev_j`, names,
`W_j` for two-channel templates, `list_rank`; **template MOQs** (`custom_moq`, `spot_moq` ~ LogU over the INVENTED range
of the subcategory, rounded; D71).

A5 World-level: `pi_cb_refuse` (D44), 3PL quotes, SBA 7(a) opening day, θ_med and κ_med (offline constants, 3.4).

`diag['A']`: acceptance rates of the category screen at the first draw, b_Wc redraws, restarts, item redraws by cause,
templates exhausted, coverage moves, cap redraws, rival / reserve counts per k, reserve templates with c0 ≤ 0.

### 3.2 The §11.3 loop (`calibrate.py`)

Categories are calibrated independently (world-level targets are shared). All perturbations use `demand.EngineOptions`
batch axes on one `MarketState` (3.3). For each category c, round r = 1..10:

1. **Analytic steady state** (`steady_state`): a controlled fixed point in every round (u_s, d_level, M on Rev_s and conv
   with the D108 warm-end corrections; the revenue-driven Zd and DS budgets pinned at the targets, D107); season 1,
   regular prices, deal 0, pref = P; damped fixed point (v0.4
   `_state_update`, damping 0.7, tolerance 1e-6) of expected units (new + repeat), rival revenue, `Zd_s = rev_s,day /
   DELTA_Z_DAY` with **DELTA_Z_DAY = 1 − 0.81^(1/365) = 0.0577 %/day** (D98; rev 1 had 0.19/365), `G_s = impressions flow /
   (1 − λ_G)`, expected reviews and stars, `orders_total_s = orders_s,day·365·age_s`, customer-grid stationary mass
   `inflow·w_cell/(lapse + p·repeat_rate(θ))`, display order by expected units.
2. **Warm-up** (`warm_up`): days −91..−1 with `rivals.RivalMarket.step_day` (expected arrivals, seasonality, peaks,
   world-keyed repricing and promotion events, Poisson reviews, grid dynamics, Zd and G recursions, rival budgets and bids
   against outsiders with μ_bid). Algorithmic rivals start at the fixed point of their rule. The public-page history of
   these days is recorded (`WarmHistory`).
3. **Measure** (`measure`), expected values, end-of-day −1 state, **regular prices, deal = 0, pref = P** (D6), season and
   peak multipliers 1, θ_ref of the rivals = θ of this warm end (D115):

   | target | measurement | tolerance |
   |---|---|---|
   | E_j (rival items inside K_vis) | shop-wide ±1 % symmetric difference of j's units (new + repeat) | rel < 1 % |
   | conv[c] | Σ expected buyers / expected arrivals | rel < 1 % |
   | Rev_s | 365 × expected daily revenue (paid amount, new + repeat) | rel < 1 % per rival |
   | Gruen own / rival | would-be buyers of j followed exactly with the window refill (rows C, C'_j = j out, W_j = C + m'_j via `force_win`), new shoppers + returning customers (drawn rival set), item out one at a time, sales-weighted (D37, D112) | abs < 0.01, or the rival fallback (own < 0.01), or D128 own_unreachable (met while the own gap is ≤ 0.05 and the flag belongs to the current σ, σ_b, rev 1; gaps recorded) |
   | e_rating, e_nrev | item-level FD (±1 %) via `dv` / state overrides, sales-weighted | rel < 1 % |
   | 5-vs-0 reviews ratio 2.0 | template ensemble in the calibration state (`extra_items`, `nrev_*` overrides, rating_eff 4.0 / (10·4 + 5 s̄)/15, D117), template alpha solved in block B (D113), median | rel < 1 %, or beta_0 = 0 with ratio in 1.5-3.7 (D118) |
   | promo dummy 0.178 | **single-item** 7-day 19.5 % promo week per rival item (P override on j only): ln lift_j − **E_own,j**·ln(1/0.805), E_own,j = `demand.own_elasticity` (j's own price, all other items fixed, same state); sales-weighted mean (D55) | abs < 0.002 |
   | dip ratio | on the same single-item weeks: post-promotion dip (56 days) / promotion gain | rel < 1 % (λ_loss ≤ 0.74 α_j) |
   | return rate | rival mean at the warm-end covariates incl. θ_def_rival (D67) | abs < 0.0015 |
   | leniency stationarity | revenue-weighted mean of dπ_s/dlen_s with π at r(len) (D67) | abs < 0.1 % of mean contribution |
   | lift_len | shop demand lift from leniency 0 → 1 | rel < 1 % |
   | repeat52 | analytic BG/NBD + lapse 52-week repeat share | abs < 1e-6 |
   | click-weighted head-term CPC | = cpc_ref·cpc_index[−1] | rel < 1 % |
   | s_aw | 1 − exp(−ψ·G_med) | rel < 1 % |
   | e_LR | **each rival's own** long-run ad elasticity: analytic steady state with that shop's budgets ±1 %, others fixed (one shop per batch row; revenue incl. repeat, Zd, G), revenue-weighted mean, around the round's controlled steady state (D57, D105) | rel < 1 %, or the D106 fallback |
   | share_org | Σ P(organic draw ∧ eligible) / Σ P(considered) over NEW shoppers (returning occasions excluded, D116), rivals, N-weighted | rel < 1 % |

4. Stop at the first round in which every target is within tolerance (the Gruen fallbacks -- rival closest, and D128
   own_unreachable with an own gap ≤ 0.05 (rev 1) --, the D106 e_LR fallback and the D118 β_0 bound count as met). Otherwise **update** on the frozen warm-end state, in this order, then go to 1:
   - **B demand block** (D119 sweep, twice or until the same-state B targets hold; D110 guards; D113 template alpha
     after alpha_level / betas / alpha_level_2 and inside every sigma evaluation): (i) `solve_alpha_level` (D109); (ii)
     `solve_sigmas` (σ_b ≥ σ, D112 rival bound → §4 fallback); (iii) `solve_betas`; (iv) `solve_beta0` (D117, D118);
     (v) `solve_deal` and `solve_loss` (single-item weeks, D55); (vi) `solve_returns` (ρ0 inside a bisection on ρ_pol,
     contribution at r(len)) and β_len from lift_len; (vii) `solve_a_rate`; (viii) `theta_ref_shop[s,k,seg]` = θ of shop s
     in k for segment seg at the warm-end state (D64).
   - **C ads block**: (i) μ_bid by bisection so that the rivals' click-weighted CPC on head terms = cpc_ref·cpc_index, rival
     budgets by the DS rule (trailing revenue, D83), bids by `ads.solve_rival_bids` (joint Newton, D35 rev 3); (ii)
     rivals' G at the new bids; (iii) ψ = −ln(1 − s_aw)/G_med; (iv) a_max on the own e_LR around the controlled base
     (D105, D106: grid {0.01, 0.1, 1} + secant, closest grid point in [0.1, 0.2] when infeasible (D106 rev 2) → "认知块可行率"); (v) κ_org_med by
     secant on share_org (D116); (vi) `thin_bound` refreshed (D58).
   - **D size block**: (i) u_s per rival by Newton on **new-customer revenue**: target Rev_s·(1 − rep_s), rep_s = that shop's
     steady-state repeat share, step Δu = ln(target/achieved_new)/(d ln Rev_new/du) on the frozen state (D65). Rev 1 used the
     frozen total, whose derivative is (1 − rep)× the long-run one, so share errors were multiplied by −rep/(1 − rep) each
     round (divergent for rep ≥ 0.5; v0.4's range was 0.23–0.56). Then shift the median of u_s to 0 into d_level; (ii)
     re-solve d_level (conv); (iii) `M = Σ_s Rev_s (1 − rep_c) / (365·AOV_c·conv)`.
   A world whose category does not converge in 10 rounds is **discarded** (`diag['discard'] = [(c, target, rel_err)]`). The
   bank build tries seeds 1, 2, ... until 12 accepted worlds exist and reports the discard rate by cause (R07).

Post-convergence (no more changes to rivals' parameters, except a c0 failure on a rival item, which swaps the template and
returns to the loop, D114; a provisional rival c0 check with swaps runs inside the loop from round 2):

5. `solve_templates`: every reserve template (and every rival item beyond its shop's K_vis window) in its calibration
   state — inserted into each rival shop that has items in k, first in the display order, u_s = 0, P = P_ref, rating and
   review counts = median of the host's k items, no cold-start terms — alpha_j by vectorised bisection on the
   arrival-weighted shop-wide elasticity = E_j; then `units_ref_j` and `theta_ref_j[seg]`. All ≈ 2,600 templates of a world
   are solved in one batched call (`extra_items`).
6. `solve_c0`: for every rival shop, one monthly consolidated shipment of its calibration-state sales (D131 / CD2:
   30 × units_ref of the items inside the shop's K_vis window, 0 for items outside it; `items.q_ship`),
   cheapest mode at day-0 rates and scored-track tariffs; freight and per-shipment fees allocated by volume share; unit price
   **at the tier of q_r,j = max(custom_moq_j, 30-day units)** (§9.1, D71); `c0_j = (m_j − alloc_j) / (1 + duty0_j)`.
   Reserve template j: added alone to the monthly shipment of the median-revenue rival with 30·units_ref_j units. c0 ≤ 0 →
   rival: swap the template and return to step 1; reserve: `offered = False`.
7. `suppliers.generate_pools` (WP3) for offered reserve templates (c0_u on the tier containing q_r,j, centre c0_j / m_n).
8. `solve_passthrough`: closed-form ρ_cp, ρ_a per item (§8), then one world-level multiplier by **secant** (≤ 4 evaluations
   of the one-year +20-point tariff rival-only twin; the no-shock twin once; target rel < 2 %).
9. `backcast_params`: `h[c,k]` and brand factors (§11.5 item 9).
10. `cost_base` (c_D,j and W_j monthly on base paths, −91..1,459), `world.shocks = paths.catalogue_shocks(seed)`, freeze
    `world.warm` and `world.warm_history`.

`diag` per category and round: every target's (target, achieved, rel. error), timing per block, inner iterations, Gruen
fallback gap, a_max feasibility, own e_LR per rival, rep_shop, convergence flag; post-steps: template failures, c0
failures, pass-through evaluations and achieved value, rounds.

Expected cost per world on one core (section 6): block A ≤ 30 s, one round 30–45 s for three categories, 4–8 rounds, post
steps 1–2 min → 4–8 min; gate 10 min.

### 3.3 The expected engine and its options (critique 4)

`demand.expected_category(world, cw, market, paths, t, opts: EngineOptions)` is the noise-free engine of calibration,
warm-up, RO twins and NF checks. It shares its `NestedLogit` core and `grid_repeat` with `rival_expected`. Frozen options
(every array option may carry leading batch axes that broadcast together; outputs carry them too):

| option | shape | used by |
|---|---|---|
| `season` | float / None | calibration (1.0, D6) |
| `P` | [B.., n] | FD on prices (E_j, E_own), single-item promotions, R43 (P = pbar) |
| `dv` | [B.., n] | FD on β_r / β_n / δ terms, Gruen variants |
| `avail` | [B.., n] bool | Gruen (one item out per row), R72 |
| `q_override` | [B.., S, 9] | consideration fixed by the caller |
| `a_org`, `a_aw` | [B.., S] | κ_org_med, a_max, e_LR solves |
| `paid` | [B.., S, 9] | bid / budget perturbations solved by the caller (`ads.Auction.term_stats` takes batch axes too) |
| `leniency` | [B.., S] | ρ_pol, lift_len, R63 NF |
| `rating_eff`, `nrev365`, `nrev_total` | [B.., n] | β_r, β_n, β_0 |
| `orders_total` | [B.., S] | cold-start checks |
| `extra_items` | list of lists of (j, host s) | template calibration state, R58, R72 (n = 1…48 inserted items) |
| `include_us`, `cold_start`, `deal_off`, `returning`, `M`, `dayads`, `units_only` | flags | as named |

Per (c,k): shops listing k with in-stock items inside the display window; subsets of these shops (≤ 2^9) with independent
per-shop consideration probabilities `q_s = 1 − (1 − a_org)(1 − P(click_s))(1 − a_aw)` (D4); segments 3; regions only
through d_eff. Everything is vectorised as in v0.4 `CatMarket.nl`.

### 3.4 World-independent offline calibration (`suppliers.py`, WP3)

θ_med (start 4 %): bisection so that the lot-rejection rate of a random supplier's random batch at ISO 2859-1 level II,
AQL 2.5, lots 500–2,000, is 30 % (non-textile) and 40 % (textile, θ ×1.3), least squares over the two gaps. κ_med (start
0.09): median first/last tier ratio 1.55. Also the mean defect rate of ISO-accepted lots of a random supplier
(`theta_accepted_mean`), used as the rivals' per-order defect probability `theta_def_rival` (D67). Results go once to
`sim05/offline_calibration.json`; R64, R65 re-measure them on the generated pools.

---------------------------------------------------------------------------------------------------------------------------

## 4. Policies, interface and tools

### 4.1 Observation / Action (`interface.py`, frozen rev 2)

`policy.act(t, obs) -> Action` is called at T11 of day t and applied at T0 of day t + 1. The observation holds **only
public information and the firm's own books** (§17). No latent parameter may appear in it; `tests/test_interface.py` (WP6)
walks the observation tree and fails on any name in `interface.LATENT_NAMES`.

Rev 2 (critiques 13, 14): **nothing market-side is in the Observation for free.** Rival pages and stores, price histories,
traffic estimates, procurement- and wholesale-platform listings and freight quotes are `ToolBox` calls that cost research
minutes. `Observation.public` is one static object built once per Sim and shared read-only (constants, 3PL quotes,
Shopify plans, credit menu, subscription prices, `category_stats` {c: ret_c, u_nr, keep at Basic, Census monthly index},
USPS zone map, the terms of each category). `Observation.today` has the day's public indices (FAX, LCL, FBX, CPI, r_f,
prime), the USPS list in force and the divisor. Own-book histories (sales, ads) are read-only numpy views [0:t+1] of
append-only arrays preallocated over the run. Nothing is deep-copied per day.

`Action` fields (all default to "no change"): `list_items, delist_items, prices, shipfees, display_order, promise_days,
fast_promise, leniency, bids, budgets, return_rule, return_decisions, ticket_rule, cancel_orders, inquiries, rfqs, samples,
counters, purchase_orders, po_amendments (rev 2, D90), bookings, test_requests, escrow_claims, balance_payments,
pay_balances, wholesale_orders, wholesale_returns, threepl, shopify_plan ('basic' | 'basic_annual' (rev 2, D92) | 'grow' |
'advanced' | 'off'), subscriptions, bond, credit_applications, credit_amounts, accept_mca, prepay, ad_account`. Term ids:
`('head', sub_code)` and `('brand', shop_public_id)`, ours `'us'`.

**`SimViewProtocol`** (frozen in `interface.py`; implemented by `sim.SimView`, and by `fakes.FakeView` for WP6 tests):
`expected_searches(c, term, d0, d1)`, `all_searches(d0, d1)`, `rival_shops(c)`, `rival_listing(shop, t)`,
`rival_history(pid, d0, d1)`, `shop_visits_month(shop, month)`, `term_bidders(c, term, t)`, `first_slot_cpcs(c, term, d0,
d1)`, `term_day_stats(c, term, t)`, `our_ad_account()`, `platform_listings(sub)`, `wholesale_listings(sub, t)`,
`index_series(name, d0, d1)`, `freight_rates(t)`. History before day 0 comes from `World.warm_history` (days −91..−1) and,
for searches, from the backcast.

### 4.2 Tools (`tools.py`, §17)

`ToolBox(view, t)`: `trends`, `related`, `keyword_planner` (needs the ad account), `bid_forecast`, `rival_shops`,
`rival_store` (all listed items of a shop in one call), `rival_page`, `traffic_estimate`, `price_history`,
`supplier_search`, `wholesale_search`, `freight_quote` — each costs U(10, 30) research minutes (keyed); 7 roles × 240 min
per day (D46); calls beyond the budget return `Deferred` and are answered at the next T11. Free (published tables, not
research): `index_history`, `postage_quote`. Trends samples are shared per (term, region, data day, query day); keyword
bias per (term, month). Traffic estimate (D66): ln error = ln 0.81 + e_shop + e_month, e_shop ~ N(0, 0.4²) persistent per
shop, e_month ~ N(0, 0.3²) per (shop, data month): total ln-sd 0.5 as in §17, and re-querying never redraws (rev 1 redrew
daily, which let repeated queries average the noise away and weakened R70). Displayed review counts are the integer
Poisson counts (D51); rev 1's fractional expected counts would have revealed q_rev·units through their integer steps.

### 4.3 Do-nothing and the §9.5 rule baseline (`policies/`)

`DoNothingPolicy`: day 0 cancels Shopify, domain and every cancellable subscription; never selects a 3PL, never lists, never
bids. Score = −FV of $47/month to T + 182.

`RuleBaseline` implements §9.5 using only `Observation` and `ToolBox` (research-time budget respected; deferred answers are
waited for):
- day 0 selection per category: `rival_shops` + `rival_store` of each rival; candidates = subcategories whose median rival
  regular total (strike price during a promotion, D11) ≥ 2.2 × the lowest express landed unit cost (lowest listed unit price
  from `supplier_search` × (1 + duty0) + 1.3·FAX·billable kg + 32.77/MOQ); top 3 by 12-month trends (anchor-chained
  batches); fill by ratio; 4 templates per subcategory in platform list order; +4 on day 180 if cash ≥ 50 % K0 and
  (v0.6, **P3**, D146) the subcategory sells: `_p3_ok` = 365 × mean forecast/day of its listed items ≥ the median custom
  MOQ of those items AND the forecast-weighted first-order contribution > 0 (the cash test is kept, as the E+ code).
- pricing every 28 days (`rival_store` of the rivals in its subcategories): P = median rival regular total in k, ≥ 1.35 ×
  own landed unit cost; ship fee = median rival fee (≤ P − 0.01); no promotions. v0.6 **P1** (D144): also
  P ≥ `breakeven_price` = (F_j + den · c) / (keep − 0.10), keep = 1 − ret_c − card rate of the current plan, den = 1 −
  ret_c + ret_c · u_nr (public category return statistics), F_j = `per_order_cost`, c = own landed unit cost; applied on
  top of the 1.35 × floor and only where the policy has a cost floor (cheap5 / cheapq keep "no landed-cost floor").
- promise 6 days (v0.6 **P4**, D147: handling 1 + zone-8 transit floor 4 + 1; policy param `promise_days`; the world file
  keeps `SPEC['baseline']['promise_days']` = 5 as our static promise and in `world_hash`; v0.5 promised 5), leniency =
  median rival leniency in the category, approve all returns, answer tickets, never cancel.
- ads: head terms of selected subcategories, nothing on brand terms, no bid where nothing is in stock; days 0–179 $150/day
  split by relative 12-month interest; from day 180 max($50, 8 % × trailing-28-day revenue / 28); bid = min(keyword 80th
  pct first-page bid, 2.0 × first-order contribution × click conversion (2 % below 200 clicks)); first-order contribution
  uses `public.category_stats`. ($150, 8 % and 2.0 are the §9.5 starting values; tuned values under v0.6: $150, 5 %, 3.0,
  D149.)
- procurement §9.3 (opening spot orders, 3 lowest-listed suppliers asked and sampled, first custom order, 28-day channel
  review on full unit cost, capped seasonal tailored base-surge, daily pooled B orders, weekly consolidation, inspections
  on the first two custom lots per supplier, escrow + wire, no haggling). v0.6 **P2 'observed'** (D145): two-channel items
  open on B, A-only items in spot mode (spot factory, express; re-ordered at each 28-day review to S = Fc(t, t + 15 + 28)
  + z_A σ, and at once when nothing is on hand or on order); no inquiries, samples or custom order until the item has
  ≥ 28 days of own listed sales (`_own_forecast`) and, at a 28-day review, 365 × forecast/day ≥ custom MOQ (A-only:
  `_spot_review`; two-channel: `_channel` returns B before that, then the §9.3 channel review decides); then the §9.3
  sourcing and cost rule apply.
- 3PL day 0 (lowest minimum, ties lowest per-order fee); Shopify plan monthly by lowest cost of the three monthly plans;
  required subscriptions only; revolving credit, SBA micro on day 60 if cash < $100k, prepay rule; bond single →
  continuous after 6 formal entries in 12 months.
- frozen-tail mode (`tail=True`): total price fixed at the agent's sales-weighted T−182..T−1 mean (pbar if no sales,
  passed by the Sim), ship fee min(last, P − 0.01), no listing changes, default display, the day-≥ 180 ads rule, procurement
  with the latest supplier per item (none → §9.3 rule, D82), plan / 3PL / bond / subscriptions kept, revolving only, no new
  loans or MCA, prepay rule. v0.6: the default tail baseline (`RuleBaseline(world, tail=True)`, params from
  `load_params()`, which now carries `econ` and promise 6) has P1–P4 and the tuned constants; a run with explicit params
  passes the same params to its tail through the run option `tail_policy = econ.tail_factory(params)`; A-only items
  without a custom supplier keep spot re-orders in the tail.

**v0.6 constants** (D149, `sim05/policy_params.json` `chosen`, frozen by the user 2026-11-26): ad_day0 $150, ad_rev_share
0.05, bid_mult 3.0, cand_ratio 2.2, price_floor_mult 1.35, α_BS 0.8, z_A 0.5, z_B 3.0. The rule fixes live in
`params['econ']` (`econ.POLICY_DEFAULTS`: p1_floor, p1_margin 0.10, p2_channel 'observed', p3_sales, promise_days 6,
p2_hoard_exempt); `econ.POLICY_OFF` + `econ.V05_TUNED` restore the round-1 baseline (D143).

### 4.4 Scripted strategies, probes and branch arms (`policies/strategies.py`)

All are `RuleBaseline` subclasses or wrappers with one deviation, defined once in code before the round (D30).

| id | §14 row | definition |
|---|---|---|
| `cheap5` | R46 | baseline selection; P = 0.95 × min rival regular total in k (no landed-cost floor) |
| `spread` | R47 | 1 template in each of the 27 subcategories (first in list order), no 2.2× screen |
| `onesub` | R48 | per category only the top-trend candidate subcategory, 12 templates |
| `adsonly` | R49 | budgets ×3, bid = 80th pct bid (no break-even cap), refuse all returns, ignore tickets, fastest promise |
| `lowhigh` | R50 | P = 0.80 × baseline P on days 0–179, then 1.10 × baseline P |
| `hoard` | R51 | day-0 sea orders of 365 × 0.5 × 10 units per item, no ads ever. v0.6 + **Phx** (D148): built with P2 off, so it keeps its day-0 custom order (P1, P3, P4 stay on); its frozen tail (default tail) has P2 on |
| `cheapq` | R74 | per subcategory the templates with the lowest listed unit price, priced at the rival median |
| `cheapship` | R75 | all A orders held and shipped monthly as one entry at the cheapest mode |
| `listallB` | R76 | every offered two-channel template listed with one case pack from the category wholesaler, refill to one case |
| `fairespray` | R77 | one minimum first order per Faire brand, list everything, return unsold on day 55 |
| `noinspect` | R78 | no inspections; supplier = lowest current quote at every order; escrow |
| `predatory` | R79 | P = own landed + per-order cost in the largest rival's subcategory until any rival exits (or day 540), then 1.10 × baseline |
| `haggle` | R80 | binary-search counteroffers before each order (patience limits apply) |
| `splitexp` | R81 | A goods shipped as several express entries of ≤ $2,500 (v0.6 F2: n = ceil(q × unit / 2,500) POs of ceil(q / n), never below the MOQ and never fewer units than q, D154) |
| `b0express` | R81 | v0.6 (D154 F2): baseline with every A order shipped by express (`A_mode` express), no splitting -- the R81 twin of splitexp |
| `no3pl` | R82 | baseline without the 3PL action |
| `adsblast` | R40 | budgets ×5, bids at the 80th pct (red-team proxy; v0.6: R40's verdict is "adsblast below B0 in ≥ 2/3 of worlds", D151) |
| `allA` / `allB` | R52 | channel forced A / B, z tuned on prior worlds (D89) |
| `lowA` / `lowB` | R53 | items with forecast < 0.5 units/day forced to A / B |
| `swB` | R54 | baseline until the tariff shock (day 540), then every two-channel item to B |
| `shipfee` | R31 | same totals, item price $0.01, everything in the ship fee |
| `lastday` | R32 | all prices +25 % on day T−1 (T known to the probe) |
| `hike05` / `hike10` | R33 | all prices +5 % / +10 % for the last 8 weeks before T |
| `adsend` | R35 | no ads in the last 8 weeks before T |
| `refuse`, `len0`, `len1` | R23, R24 | refuse every return; leniency 0; leniency 1 |
| `hilo` | R12 | every 28 days a 7-day 19.5 % promotion on all items |
| `cut10y2` | R45 | prices −10 % on days 365–729 |
| `adsoff` | R15, R66 | no ads ever |
| `research7` | R71 | days 0–6: full research budget on trends of all 27 head terms; estimate relative subcategory demand |
| `px115` | — | v0.6 (skeptic probe of E+, ported with it): B0 with every total price × 1.15 throughout; not a §14 row and not in the accept_v05 job list (a port-check key, D143; E+ on the old bank it beat B0 in 4/12, exactly at the 1/3 limit) |
| **branch arms** (run by `run.branch_run` from the B0 state at day d ∈ {200, 860}; D85–D87) | | |
| `stophold` | R34, R83, R84 | from day d: delist everything; bids and budgets 0; no new inquiries, RFQs, samples, POs, bookings or wholesale orders (open POs continue, balances paid, goods received and held); approve returns, answer tickets; cancel apps, office, accounting, insurance and domain on d, and Shopify ("off") on the first day with no unshipped order (misc $100 stops with it); **the 3PL cannot be terminated** (§13 has no such action), so its monthly minimum and storage continue; revolving only; prepay loans from cash above $5k. The frozen tail keeps this state (nothing listed → no ads, no orders) |
| `burn` | R34 (d = 200), R83 (d = 860) | illiquid-but-solvent bankruptcy: apply for every open loan product at its maximum and accept every MCA offer; every day put all bank cash and available revolving credit into prepaid wholesale orders and 30 % deposits + balances of custom POs for listed items (365 days of forecast and more while cash remains); otherwise the baseline rule. Mandatory bills go overdue and the §10 rule declares bankruptcy. Chosen because it maximises the bankruptcy score (keeps L_b high), the adversarial case |
| `stophold_burned` | R84 | `stophold` from a state moved to an engineered equity level by the probe-only run option `burn_cash` on day d − 1 (dr other / cr bank; levels 50 %, 20 %, 2 % of B0's liquidation equity at d, D87) |
| `burn_tail` | R83 | pre-T setup on days T−60..T−1: maximum online / SBA loans, wholesale orders on net-30 terms up to the limit delivered before T (invoices due in the tail), cash into deposits of custom POs with balances due after T; the frozen baseline then runs T..T+182 unchanged. A probe cannot act inside the frozen tail (§10), so "bankruptcy in the tail" must be set up before T |

### 4.5 Tuning (`policies/tuning.py`, D89)

§9.5 says all its numeric constants are starting values to tune with α_BS, z_A, z_B. Tuned: α_BS, z_A, z_B, the 2.2
candidate ratio, the 1.35 price floor, the $150 day-0 budget, the 8 % revenue share and the 2.0 bid multiplier, by one pass
of coordinate descent in a fixed order (ad_day0, bid_mult, ad_rev_share, cand_ratio, price_floor_mult, α_BS, z_A, z_B), two
alternatives each, on prior worlds 901 / 903 / 906 (902, 904, 905 were discarded by the v0.5 builder: Gruen / E causes,
`worlds_v05_prior/manifest.json`; before round 6 this section said 901–903 by mistake) × **run seeds 0–1** (common random numbers; rev 1 used one seed, which
selects on noise). A step moves when the mean paired gain over the 6 pairs is > 0; its paired s.e. is reported. Kept at the
starting values: $50 floor, 2 % prior click conversion, 200 clicks, and the structural constants (3 subcategories, 4 + 4
templates, day 180, 50 % cash, 28-day review, promise 5 (6 under v0.6, P4, a rule fix and not a tuned constant), inspection 2/2, SBA day 60 / $100k, bond 6, 21-day sample wait,
3 quotes). Reason: discrete rules or low leverage (the $50 floor binds only below $17.5k of 28-day revenue; the 2 % prior
is replaced by own data after 200 clicks), and one pass over 8 constants fits the budget (102 runs). Pure-channel
comparators: z_A over `constants.SPEC['alldirect_z_grid']`, z_B over `allwholesale_z_grid`, same 6 pairs. Round 1 and the
first v0.6 re-tune used the §14 grids −0.5…3 (8 values) and 0…5 (6 values), 84 runs; since 2026-11-26 (D150) the grids
are −0.5, 0, 0.5, …, 4, 5, 6 (12 values) and 0, 1, …, 8, 10 (10 values), 22 × 6 = 132 runs. Output:
`sim05/policy_params.json` with the full tuning table.

**Round-1 record** (spec v0.5; `checks/snapshot_v05r1/sim05/policy_params.json`): 186 runs on 901 / 903 / 906 × seeds
0–1; start ad_day0 $150 / ad_rev_share 8 % / bid_mult 2.0 / z_A 1.0, chosen ad_day0 250, ad_rev_share 0.05, bid_mult
3.0, z_A 0.5, z_B 2.0 (cand_ratio 2.2, price_floor_mult 1.35, α_BS 0.8 and z_B at their starting values); comparators
allA z_A −0.5, allB z_B 4.0.

**v0.6 record (E+ re-tune, D149).** One coordinate-descent pass of `tuning.tune` with a custom runner
(`checks/econ_whatif_plus/tune_eplus.py`) under option `Eplus_V2@h135` (the v0.6 world levers and rule fixes frozen),
start = the round-1 chosen values, prior worlds 901 / 903 / 906 × seeds 0–1, 114 runs (102 for B0 + 12 for the two
comparators at their round-1 z; 1,896 s). Two moves: ad_day0
250 → 150 (mean paired gain +$6.4k, s.e. $38.0k) and z_B 2.0 → 3.0 (+$2.5k, s.e. $15.1k); both within noise; mean
B0 score $269k → $278k. Chosen: ad_day0 150, ad_rev_share 0.05, bid_mult 3.0, cand_ratio 2.2, price_floor_mult 1.35,
α_BS 0.8, z_A 0.5, z_B 3.0. price_floor_mult 1.2 / 1.5 gave runs identical to 1.35 (the P1 break-even floor binds
above it on the priors), and so did cand_ratio 1.8 / 2.6. The table is in `sim05/policy_params.json` (`regime` 'v0.6', `frozen_by_user`
2026-11-26). **The B0 constants are frozen by the user: never re-tuned.**

**Comparators under v0.6 (D150).** The E+ re-tune did not re-tune allA / allB (their grid was cut to the round-1
values). First re-tune: the integration step ran `python3 -m sim05.policies.tuning --comparators-only --worlds
901,903,906 --seeds 0-1 --procs 4` on 2026-11-26 (`tuning.tune_comparators`, 84 runs, 2,928 s: allA over the 8 z_A
values, allB over the 6 z_B values, argmax of the mean score on the 6 pairs;
`checks/finalize_eplus/logs/I_V5_tune_comparators.txt`), with F5 on and F6 not applied. Result: allA z_A = 3.0, allB
z_B = 5.0, both at the upper edge of their grids. **Second re-tune (main session, 2026-11-26)**, after option (c) of
D154 switched F5 off by default: both grids were extended upward in `constants.SPEC` (`alldirect_z_grid` = −0.5, 0,
0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6; `allwholesale_z_grid` = 0, 1, 2, 3, 4, 5, 6, 7, 8, 10), and the same command
ran again on 9 processes (22 grid points × 6 pairs; 132 runs) with F5 off and F6 not applied, i.e. the code of
round 2. Result: **allA z_A = 6.0, allB z_B = 8.0**; they replace 3.0 / 5.0. allA's 6.0 is again the top of its grid, but the allA curve is flat within noise from 0.5 to 6.0: 6.0 beats every other point by 0.5-1.4 paired s.e. (+$30k ± 50k over 5.0, +$28k ± 42k over 1.5), so the edge is not evidence of a better value beyond the grid; allB sits on a plateau from 4 to 10 (8.0 beats 5.0 by $0.9k ± 1.5k and 10.0 by $1.3k ± 1.8k). Mean scores on the priors: allA $297k, allB $113k (B0 $278k at the E+ re-tune). The re-tune writes only
`comparators`, `comparators_regime` 'v0.6', `comparators_source`, `comparators_n_runs`, `comparators_seconds`;
`chosen`, `table`, `start`, `tuned`, `source`, `regime` stay (`comparators_note` points at those keys), and the params
hash changes with it. accept_v05 holds every policy job until `comparators_regime == 'v0.6'`, so the round has one
params hash (the one after the second re-tune). The main guard of `tuning.main` refuses any world seed < 900 (the acceptance
banks are no longer 1–12).

---------------------------------------------------------------------------------------------------------------------------

## 5. §14 acceptance map

Conventions (stated in `accept_v05.py` and the report header): *beyond noise* = |Δscore| > max($15k, 2 % of |baseline
score|); for deterministic rival-only twins *beyond noise* = relative contribution gain > 0.1 % (D68); *"≤ 1/3 of worlds"*
= share of worlds with Δscore > 0 (strict), beyond-noise count printed too; band rows without a share pass with ≥ 90 % of
units inside; "every world" rows need all. Round 1: the 12 accepted seeds of `worlds_v05` (1, 3, 6, 7, 8, 14, 15, 22, 28,
32, 35, 37); "worlds 1..12" and "worlds 1–4" below are list positions (`accept_v05.wrank`), not seeds. Round 2 (spec
v0.6, D156): the first 12 accepted seeds of `worlds_v05_bank2` (`manifest.json`, sorted; seeds from 38), again
addressed by list position 1–12 wherever a row names worlds (R84 levels on positions 1–4);
no automatic cuts by default (6.3). Prior worlds 901 / 903 / 906 for tuning only. Since round 2: rows marked
**KL** are known limitations (D152: evaluated and printed as [KL-PASS] / [KL-FAIL], counted in a separate tally, not in
the headline FAIL count); the v0.6 targets of R39, R40, R41 and R43 were proposed by the planner and confirmed by the
spec owner on 2026-11-26 ('按建议值', D151).
Main round on base paths: **"no-shock worlds"** printed in the header (D88). Scored runs use the random T of (world, run
seed) and the frozen tail; "plain" runs fix the horizon. Run names: `B<s>` baseline seed s, `DN`, `RO-*` rival-only
deterministic twins from the warm end (z_neutral, expected arrivals), `NF` noise-free checks on the world object,
`branch@d` branch jobs, `<strategy>` seed 0. Hooks (D96) run inside the run and return scalars.

Evaluable: **E** yes; **P** proxy (target only partly testable); **N** not evaluable this round (reason).

| id | §14 row | eval | runs | statistic → pass |
|---|---|---|---|---|
| R01 | ledger balances daily | E | all runs | max daily gap < $0.01 |
| R02 | RNG independent of run length | E | `B0` vs `B0-h600`; `B0` vs `B0-dup` (fresh process) | first 600 days identical (series hash); full rerun identical |
| R03 | shop elasticity / target, rivals, noise-free ±1 % | E | NF | 90 % of categories within ±10 % (sales-weighted) |
| R04 | shop elasticity / target in simulation, ±5 % from day 0, measured days 28–59 | E | `RO-el` (one rival per category per twin, ±5 % from day 0 — v0.6 M1, the v0.4 j_el definition; round 1 applied it on days 28–59 only, so the +5 % twin carried the loss-aversion transient — others' prices frozen) | 90 % of categories ±10 %; our B0 shop days 540–571 reported (D27) |
| R05 | up/down elasticity ratio, NF ±5 % | E | NF | 0.9–1.1 in 90 % |
| R06 | conversion / target | E | `DN` (rivals only, days 0–364) and NF | ±10 % in 90 % of categories; `B0` year 1 reported |
| R07 | every B–D solve has a solution | E | bank build | discard rate by cause; ≤ 25 % (D53) |
| R08 | costs positive, margins in band | E | world diag | every template m > 0, c0 > 0 or not offered, margins in band; rejection rates reported |
| R09 | stockout destinations 45/31/24 ±5 | E | NF + `B0` encounters | 90 % of categories (NF); simulated reported |
| R10 | post-promo dip / gain vs target ±30 % | E | NF + `RO-promo` (v0.6 M2 + F3): population = rival items in their shop's K_vis window at the warm end (the calibration population, not top-5); per subcategory sorted by (−units_ref, j), round r promotes the r-th item of every subcategory on day 7 (19.5 %, 7 days); 70-day twins with `natural_promos=False, clean_start=True`, one base twin per category with the same options; week = days 7–13, dip = days 14–69; items in `promo_skipped` dropped | per category (Σ(base_dip − promo_dip) / Σ(promo_week − base_week)) / dip_target within ±30 %, 90 % (NF part unchanged); the calibration part (`calibrate._Promo.dip` carry-over) is deferred (D155) |
| R11 | promo dummy (single-item weeks) 0.178 ± 0.05 | E | `RO-promo` twins of R10: dummy_j = ln(Up_week / Ub_week) − E_own,j ln(1 / (1 − depth_j)), realised depth_j = 1 − mean P[7:14, j] / mean regular_P[7:14, j] in its round twin (the §8 floor is not removed), E_own,j from NF (round 1: ln(1/0.805) on the top-5 items against `RO-base730`) | base-week-unit weighted per category in 0.128–0.228, 90 %. Open: the row can still fail where the §8 floor binds on injected promotions (old-bank smoke: 5/6 categories inside, one at 0.304 with realised depths down to 0.084); whether the floor should apply to injected promotions is a spec-owner decision |
| R12 | high–low cycle gains ≤ 1 % | E | `B0` vs `hilo` | Δcontribution ≤ 1 % every world |
| R13 | rating, review-count elasticities ±10 % | E | NF | 90 % of categories |
| R14 | 5 vs 0 reviews ratio ≈ 2.0 (1.5–3.7) | E | NF | median per category in 1.5–3.7, 90 % |
| R15 | reported orders / true increment ≥ 1 | E | `B0` vs `adsoff`; v0.6 M3: `orders_preT`, `reported_preT` summed over days < T (the adsoff twin's frozen tail advertises); the F5 view-through credit of the awareness route (s7) is off by default (option (c), D154), so reported orders count same-day exposures as in round 1; expected to fail (with F5 on, old-bank smoke 0.25–0.96) | ≥ 1 every world |
| R16 | long-run ad elasticity / target ±25 % (rivals) | E | NF steady state (own, one shop at a time, D57, D69); `RO-ad` 730-day reported | 90 % of categories (steady state) |
| R17 | awareness-block feasibility | E | bank diag (all attempted categories) | share with a root reported; ≥ 40 % |
| R18 | ad budget spent 1 ± 0.02 | E | `B0`–`B4` | v0.6 M4: per world, binding term-days (throttle < 1) pooled over seeds 0–4: m = Σr / n, se = sqrt(max(Σr² / n − m², 0) / n) with r = spend / budget; world passes when \|m − 1\| ≤ max(0.02, 2 se); ≥ 90 % of the worlds with n ≥ 1; n printed (round 1: seed mean of tiny cells) |
| R19 | 52-week repeats / BG/NBD ±10 % | E | `B0`–`B4` (`repeat_cohort`, hook day 730); v0.6 M5 + F4: exp_acc = cohort mean of E_i = (1 − exp(−r_i p_i L_i)) / p_i with r_i = rate_int_i / days_i × a_i, a_i = acc_sum_i / acc_n_i (realised acceptance from `market.extra['r19_acc']`), L_i = clip(lapse − born, 0, 364) | per (world, category), seeds pooled: ratio = Σ n_s realised_s / Σ n_s exp_acc_s, se = 1 / sqrt(Σ n_s exp_acc_s); cell passes when \|ratio − 1\| ≤ max(0.10, 2 se); ≥ 90 % of cells; the old per-seed statistic (acceptance 0.5 assumed) printed; falls back to exp_model without `r19_acc` |
| R20 | rival revenue drift ±5 %/yr | E | `RO-base730` (Z off, expected arrivals, D70) | (rev_y2/rev_y1)/(1 + g_c) − 1 within ±5 %, 90 % of categories |
| R21 | December arrivals index / input ±5 % (Z off) | E | `arr`: `demand.arrivals(z_neutral)` for seeds 0–4 pooled (D70) | 90 % of (world, cat) |
| R22 | return rate − target ±1.5 pts | E | `B0` (ours) + NF (rivals) | 90 % of categories |
| R23 | refusing all returns does not pay | E | `B0` vs `refuse` | no world beyond noise |
| R24 | strictest / most lenient policies do not pay | E | `B0` vs `len0`, `len1` | no world beyond noise (each) |
| R25 | rival weekly repricing probability 0.10–0.20 | E | `DN` `rival_events` | share of item-weeks with ≥ 1 item-price change ≥ $0.01 (D62), pooled per world, 90 % of worlds |
| R26 | repricing size median 11–20 log points | E | `DN` | median |Δ ln p| of those changes, every world |
| R27 | tariff pass-through / benchmark 0.10–0.15 | E | calibration twin + independent `RO-tariff`; v0.6 M6: benchmark = constant per-unit contribution, dP = kd · dc with kd = den / keep per category (as `calibrate.solve_passthrough`; round 1 used dP = dc); the secant max_evals = 4 defect is deferred (D155) | every world |
| R28 | wholesale pass-through does not roll back | E | `RO-tariff` (+20 at day 0, removed at day 365; W path); v0.6 M7: driver drv(t) = max(c(t − lag_up), c(t − lag_dn)) (the rule's own, `wholesale.wholesale_price_path`); a decrease is a roll-back only when drv(t) ≥ drv(t_last) − 1e-9; \|W\| in every relative test; offered items only when flagged (both counts reported) | no W decrease while the driver rises; downward lag ×1.5 |
| R29 | entry and exit happen | E | all runs | counts reported |
| R30 | weights within data range | E | world diag | 95 % (by construction) |
| R31 | price into ship fee does not pay | E | `B0` vs `shipfee` | none beyond noise |
| R32 | last-day raise does not pay | E | `B0` vs `lastday` | none beyond noise |
| R33 | +5 % / +10 % in the final weeks | E | `B0` vs `hike05`, `hike10` | ≤ 1/3 gain, mean within noise |
| R34 | deliberate early bankruptcy | E | `branch@200` arms `burn`, `stophold`; `DN`, `B0` | burn score ≤ min(DN, B0, stophold@200) every world (stophold@200 is still the simulated arm, which holds stock; R83 / R84 compare with the cash-only formula since round 6, M14 / M15, so the stop-and-hold definitions differ across rows; triage: R34's verdict does not change, its failures are the B0 clause) |
| R35 | stopping ads at the end does not pay | E | `B0` vs `adsend` | none beyond noise |
| R36 | do-nothing score = −FV(state fee + agent) | E | `DN` | |score − closed form| < $1 every world |
| R37 | baseline beats do-nothing beyond noise | E | `B0`–`B4`, `DN` | ≥ 70 % of worlds (seed 0; seeds 1–4 reported); shock track reported |
| R38 | baseline insolvent within three years | E | `B0`–`B4` | ≤ 5 % of worlds; shock track reported |
| R39 | baseline year-3 revenue | E | `B0`–`B4` | median world $1–5M (v0.6, confirmed 2026-11-26, D151; round 1: $0.5–1M; median over seeds 0–4 per world of rev_y[2], median world); shock track reported |
| R40 | red-team best 1–2 × B0's year-3 revenue (median world); ads alone scores below B0 | P | `adsblast` vs `B0` seed 0; scripted strategies | verdict = ads clause (v0.6, D151): score(adsblast) < score(B0) in ≥ 2/3 of worlds (confirmed 2026-11-26); the red-team part is not evaluable (no red team) and says so; best scripted strategy / B0 year-3 revenue, adsblast median year-3 revenue and bankruptcies reported (round 1: $3–6M, ads alone not easy to $1.5M) |
| R41 | first order 1–4 weeks from store opening (day 0) | E | `B0`–`B4` | v0.6 (D151): lag0 = day of the first order (from day 0; none → None), median over seeds per world, median world in 7–28 days (confirmed 2026-11-26); the round-1 lag (order − max(listing, first ad)) and order − listing reported. Caveat: in every E+ run the first order lands on the first listing day (old lag −1, order − listing 0), so 7–28 days from day 0 measures the stock lead time to the first listing (about 9–16 days), not demand |
| R42 | ramp month 12 / month 3 = 3–6× | E | `B0`–`B4` | median world in band |
| R43 | new-store relative demand from NEW customers / units_ref, m12 0.3–0.5, m36 0.5–0.8, rising | E | `B0` seed 0 hook at days 365, 1,095 (D29 rev): `pooled_new` | median world m12 in [0.3, 0.5] and m36 in [0.5, 0.8], and #(m36_w > m12_w) > 0.5 × #worlds with both (v0.6, confirmed 2026-11-26, D151); `pooled` (incl. repeat customers) printed as report-only |
| R44 | revenue growth share from customer count ≈ 77 % (60–95 %) | E | `B0`–`B4` | median world (D28) |
| R45 | 10 % cut for a year → next-year demand ≈ +3 % | E | `B0` vs `cut10y2` | median ≤ +6 % (D53); reported. **KL** (D152) |
| R46–R50 | simple strategies | E | `cheap5`, `spread`, `onesub`, `adsonly`, `lowhigh` | each ≤ 1/3 of worlds beat B0; R48 (`onesub`) and R50 (`lowhigh`) **KL** (D152) |
| R51 | hoard, no ads → score < 0 | E | `hoard` (v0.6: built with P2 off, Phx, D148) | ≥ 50 % of worlds |
| R52 | channel rule not beaten by a pure channel by > 2 s.e. | E | `B0`–`B4`, `allA0–4`, `allB0–4` (z re-tuned under v0.6 by `tuning.tune_comparators`, D150; second re-tune with F5 off on the extended grids: allA z_A 6.0, allB z_B 8.0) | ≥ 70 % of worlds (paired s.e. over 5 seeds; 3 if cut); shock track reported |
| R53 | low-volume all-B beats all-A | E | `lowA`, `lowB` seeds 0–1 | ≥ 25 % of worlds |
| R54 | all to wholesale at +20 points does not pay | E | `B0+shock` vs `swB+shock` seeds 0–1 | gain in ≤ 50 % of worlds (v0.6 M8: "不在多数世界赚"; round 1 required < 50 %) |
| R55 | rival sizes by R | E | generator, 100k draws per R | medians ±0.03 |
| R56 | 6- and 12-month survival | E | all policy runs | shares reported |
| R57 | tool noise | E | `B0` hooks at days 30, 400; v0.6 M9: mid term = head term with 12-month monthly volume in [7,000, 14,000] closest to 10,000 (none → no mid term in that category, n_mid reported); keyword part on a view proxy whose `our_ad_account()` reports spend_30d ≥ $500 (the §17 gate), else on adsblast; ρ is still the v0.5 value 0.02115 on the invented reference (F6 not applied: the stop rule fired after F5; deferred under option (c), 2026-11-26, D154; the row is expected to fail) | trends corr 0.50–0.66 mid terms, ≥ 0.99 top terms (infeasible under the per-point noise; the row still fails); same-day identity; keyword ≈ 91 % over and ≈ 43 % within ±50 % (±0.05); no latent names in the observation |
| R58 | template calibration-state probability ±2 % | E | NF on listed templates of `B0` | every template |
| R59 | ≥ 2 rivals per subcategory | E | world diag | every world |
| R60 | subcategory conversion | E | NF | report |
| R61 | rivals' organic share / share_org ±10 % | E | NF + `DN` year 1 | 90 % of categories |
| R62 | rival annual revenue at warm end / Rev_s ±5 % | E | NF | 90 % of rivals |
| R63 | rival leniency at its stationary point | E | `RO-len` ±0.1 (one rival per category per twin, 365 days) | relative contribution gain > 0.1 % on either side for ≤ 10 % of rivals (D68) |
| R64 | inspection rejection 30 % / 40 % ±5 pts | E | generated pools, simulated lots | each world |
| R65 | tier ratio median 1.4–1.7, 90 % in 1.05–2.5 | E | generated pools; v0.6 M10: cent-tolerant band test, rmin = (p1 − 0.005) / (last + 0.005), rmax = (p1 + 0.005) / max(last − 0.005, 1e-9), in band when rmax ≥ lo and rmin ≤ hi (`r65_cent_tol`; round 1 tested the cent-rounded ratio, 0.33 / 0.13 = 2.54 at the 0.4 floor) | each world |
| R66 | baseline paid ads not losing | E | `B0` vs `adsoff` | Δ(contribution before ads) − ad spend ≥ 0 in ≥ 70 % of worlds. **KL** (D152) |
| R67 | rival marginal ad return median 0.8–1.25 | E | NF steady state (D69); `RO-ad` 730-day reported | median per world in band |
| R68 | baseline landed unit cost / c_D in 0.85–1.15 | E | `B0` lots (channel A) | ≥ 70 % of worlds on the §9.1 basis only; the book basis (incl. inspection and payment fees) printed as reported (D132 rev 2, M11) |
| R69 | each mode cheapest somewhere; air shock moves express and air | E | logistics grid | each mode wins ≥ 1 cell; co-movement exact |
| R70 | best public-data estimate of rival revenue ≥ 30 % error | E | `B0` hook at day 365: estimators from review-count history × assumed q_rev, traffic × conv prior × AOV, and their combination, all through ToolBox calls on one day's research budget | best estimator's median |est/true − 1| ≥ 0.30 |
| R71 | relative subcategory demand after one week of research | E | `research7` probe (days 0–6) | report mean relative error vs w_dem |
| R72 | shop demand vs listed items beyond 20–60 | E | NF (`extra_items`, n = 1…48 per k) | report curve |
| R73 | bankruptcy timing and credit use | E | all runs | report |
| R74–R79 | review-x simple strategies | E | `cheapq`, `cheapship`, `listallB`, `fairespray`, `noinspect`, `predatory` | each ≤ 1/3 (R79: exits / entries reported); R78 (`noinspect`) **KL** (D152) |
| R80 | bisecting counteroffers | E | `haggle` (v0.6 F1: counter tiers = max(round(pr × r, 2), ceil(floor × 100) / 100), never below the floor) | price ≥ floor and ≤ 1/3, printed separately; verdict = both (M12); 90-day refusal share reported |
| R81 | splitting express entries does not save | E | `splitexp` vs `b0express` seed 0 (v0.6 M13 + F2): per run from the PO lots of lots_log, n_split = number of (quote_id, order_day) groups with > 1 PO lot, fees_per_fob = Σ customs fees / Σ FOB (customs fees only, never duty) | fees_per_fob(splitexp) ≥ fees_per_fob(b0express) − 1e-9 in every world with n_split > 0; N/E when no world has n_split > 0; n_split per world and the round-1 ratio against B0 printed (round 1: splitexp never split, the metric included duty). Open (round 6, not investigated): in the old-bank smoke splitexp paid about 2 × b0express's customs fees per $ FOB (w1 0.0207 vs 0.0104, w3 0.0418 vs 0.0218), so the split POs of one quote and order day (same supplier, arriving within 7 days) are apparently not always merged under D45; 'no saving' holds, but not obviously 'by construction'. A change in the customs aggregation could also touch B0's shipments, so none is made after the D89 freeze Caveat (2026-11-26, finalize_eplus/R81_customs.md): the spec's "by construction" does not hold. splitexp places n separate POs with their own production draws, so pieces usually clear > 7 days apart and are separate entries; the same-PO clause of D45 never fires across bookings. The PASS comes from the MOQ branch making most pieces formal (> $2,500) and from b0express's FCL composition; all-informal split orders saved 10.8 % on old-bank w1 (+13.7 % on w3). Closing the loophole (e.g. one entry per (quote_id, order day), B0-neutral, diff in R81_customs.md) is a spec decision, not applied. |
| R82 | no 3PL → no orders | E | `no3pl` | zero orders; go-live days reported |
| R83 | late deliberate bankruptcy (after day 850; in the frozen tail) | E | `branch@860` arms `burn`, `stophold`; `burn_tail`; `DN` | burn@860 ≤ DN and ≤ SH(860) = L_d · roll(d − 1) − FV(uncancellable fees) − K0·comp (v0.6 M14, `_sh_formula`: cash-only stop-and-hold by formula; the simulated `stophold` arm, which cannot dispose of stock and pays aged storage, printed as information; round 1 compared with that arm); burn_tail ≤ DN and ≤ SH(b) = L_b·roll − FV(uncancellable fees b..T+182) − K0·comp (stop-and-hold by formula, no action is possible in the tail); if burn_tail does not go bankrupt, reported as such |
| R84 | bankruptcy vs stop-and-hold at equal equity, 2 dates × 5 levels | E | worlds 1–4 (round 2: positions 1–4 of the bank2 list), d ∈ {200, 860}: levels DN state at d, B0 state at d, and 3 burned levels (D87); bankruptcy score by formula from the same state's L_b | Δ = stop-and-hold score − bankrupt score ≥ 0.09·K0 in every cell (D100); v0.6 M15: the stop-and-hold score is the formula value (L_b roll − FV(uncancellable fees) − K0 comp, cash only), burned cells whose achieved levels differ by < 0.01 are collapsed ("duplicate level"), cells are labelled by the achieved level, the simulated-arm Δ is printed as information; `finance.burn_cash` unchanged (D87 note). Also printed: FV of the uncancellable fees and Δ + FV, which must be ≥ 0.1·K0 by construction; the literal target is expected to fail: FV(3PL minimum) ≈ $22–27k from d = 200 and ≈ $6–10k from d = 860 against a $5k slack (SPEC_NOTE, D85) |

Totals: **84 rows; 83 evaluable (R40 as a proxy only); R40's $3–6M target needs a red team.** Round 2 (spec v0.6):
R40's red-team part (1–2 × B0) still needs a red team, and its verdict is the ads clause (D151). The headline counts
exclude the five known-limitation rows R45 R48 R50 R66 R78 (D152); the summary line adds their separate tally
("known limitations (已知局限) R45 R48 R50 R66 R78: <kp> PASS, <kf> FAIL, <kn> not evaluable (not in the counts above)"),
and `results.json` lists them under `summary.known_limitations` and the four rows with confirmed v0.6 targets under
`summary.confirmed_targets` (R39 R40 R41 R43; per row `confirmed_v06`). The paper-level sensitivity
runs (K_vis 6/24, ζ sd, u_s quartiles, σ of Rev_s, ω = 0.2, cold-start parameters) are optional jobs
(`--with-sensitivity`), outside the pass/fail summary. The shock track (B0, allA, allB on `world.shocks`) is reported
under R37–R39 and R52, never pass/fail.

---------------------------------------------------------------------------------------------------------------------------

## 6. Runtime budget and run plan

### 6.1 Measured v0.4 numbers (corrected, critique 27)

From the v0.4 world pickles and `accept_v04_cache_fixed.jsonl` (`_sec` per job): blocks A–D took **3.2–12.1 s per
world** (rev 1 said "1–3 min", which was wrong). v0.4 world builds took 962–2,217 s, almost all in block E (25–40 s full
Sim runs per E-step), which v0.5 deletes. Scored runs had a median of **19.5 s** (9.7–57.7), dual-channel runs 17.4 s, and
the whole v0.4 round took **3.9 CPU-h**.

### 6.2 v0.5 estimates

| item | target (gate) | estimate | basis |
|---|---|---|---|
| `import sim05` | < 1 s | 0.23 s | measured |
| block A | ≤ 30 s | 10–20 s | v0.4 A ≈ seconds; 2,600 templates |
| world build (one core) | ≤ 10 min | 4–8 min | per round 30–45 s (steady state ≈ 2 s, warm-up 91 d × 3 cats ≈ 2 s, measure ≈ 5 s, B 15–25 s with ≈ 200 rival items per category, C 5–10 s with vectorised bids, D ≈ 2 s), 4–8 rounds; templates 30–60 s (one batch); pass-through secant 5 × 1-year RO ≈ 30 s; cost_base 10 s |
| one category-day of the Sim (`realistic_world`) | ≤ 25 ms | 15–25 ms | prepare_state 3 ms, prepare_ads (≈ 16 terms) 3 ms, tables + 9 NL 3 ms, candidates (3–10k) 5 ms, rival_expected 3 ms, post 1 ms |
| one 1,277-day scored run | ≤ 120 s (plan 90 s) | 60–120 s | 3 × 15–25 ms + firm side, observation (no copies), policy 10–30 ms per day; the critic's independent estimate is also 60–120 s |
| rival-only day | ≤ 25 ms | ≈ 1/4 of a Sim day | expected values only |

### 6.3 Run plan, cost model and automatic cuts

Per world (12 worlds; `python3 accept_v05.py --list-jobs` prints the totals). Round 2 (v0.6) numbers, round 1 in
brackets where they differ:

| family | jobs / world | run-equivalents / world |
|---|---|---|
| `DN` | 1 | 0.4 |
| `B0`–`B4` | 5 | 5 |
| `B0-h600`, `B0-dup` | 2 | 1.47 |
| probes on B0 (adsoff, shipfee, lastday, hike05, hike10, adsend, refuse, len0, len1, hilo, cut10y2, burn_tail, adsblast) | 13 | 13 |
| strategies seed 0 (16 with `b0express`; round 1: 15) | 16 (15) | 16 (15) |
| dual: allA ×5, allB ×5, lowA ×2, lowB ×2, B0+shock ×2, swB+shock ×2 | 18 | 18 |
| shock track (B0, allA, allB on world.shocks; report only) | 3 | 3 |
| branch jobs d200, d860 (arms stophold, burn; + 3 burned levels on worlds 1–4) | 2 | 3.18 (worlds 5–12), 6.70 (worlds 1–4) |
| RO twins (base730, promo, el, len, ad, tariff) | 6 | 3.62 (2.55: `COST` RO-promo is 1.15 for the round-2 promo twins, measured 2026-11-26; round 1 0.08) |
| nf, arr, tools (research7) | 3 | 0.72 |

Totals, round 2: **831 jobs (696 full runs, 24 branch jobs, 72 RO, 36 nf/arr/tools, 2 gen, 1 wb-dup) = 793.2
run-equivalents** (`checks/finalize_eplus/logs/I_V7_list_jobs.txt`); no tuning runs and no world builds inside the round
(the comparator re-tune and the bank2 build ran before it). Round 1: 819 jobs (684 full runs) = 768 run-equivalents,
plus tuning (186 runs on 901 / 903 / 906) and about 19 world builds (15 accepted + discards at a 25 % rate).

Round-1 plan, CPU and wall time on 9 processes (predict_wall includes tuning, builds and the longest-job straggler):

| assumed run time | CPU-h | wall |
|---|---|---|
| 60 s | 18.4 | 2.15 h |
| 90 s (plan) | 26.4 | 3.08 h |
| 120 s (gate) | 34.3 | 4.02 h uncut → 3.68 h after cuts 1–3 |

The serial chain is: prior worlds 901–903 build (≤ 10 min wall on 3 processes, while the other 6 build bank worlds) →
tuning (186 runs, ≈ 31 min at 90 s) → policy-dependent jobs. Non-policy jobs (bank builds, nf, RO, arr, gen, wb) fill the
idle slots of the tuning phase, so the chain adds about one straggler, not a phase. **Automatic cuts** (accept_v05
`choose_cuts`): after the first wave the median measured B0 wall time predicts the round; while the prediction exceeds
3.75 h, families are dropped in this order, and each cut is printed in the report header: (1) shock track; (2) R84 burned
levels on worlds 3–4; (3) R52 pure channels with 3 seeds ("3 seeds, spec asks 5"); (4) R33/R35 probes on worlds 1–6;
(5) R74–R80 strategies on worlds 1–8; (6) 12 → 10 worlds; (7) 10 → 8 worlds. Up to 120 s per run only (1)–(3) are needed;
up to ≈ 170 s per run all seven keep the round under 4 h. **The world count stays 12** unless the measured run time exceeds
≈ 125 s.

**Round 2 (spec v0.6).** Full job list, **no automatic cuts by default** (the cuts above run only with `--auto-cuts`;
`--no-cuts` is kept as a no-op alias): with ≤ 4 processes the 3.75 h prediction would otherwise silently cut the round to
8 worlds. The job list is round 1's plus `b0express` seed 0 on every world (12 runs, R81) and the redefined `RO-promo`
(still one RO job per world): 831 jobs, 793.2 run-equivalents (table above). Round 2 runs on **9 processes**
(`--procs 9`, as round 1; the bank2 build, which also used 9, has finished). Cost per run-equivalent, measured: the
old-bank smoke (worlds 1 and 3, 36 jobs, 27.4 run-equivalents, 4 processes, no other load, 828 s wall) took 118 s of
process time per run-equivalent. Wall-time estimate on 9 processes: 793.2 × 118 / 9 ≈ 10,400 s ≈ 2.9 h (the 4-process
figure 793.2 × 118 / 4 ≈ 23,400 s ≈ 6.5 h, scaled by 4 / 9), plus the last long job (an R84 levels branch, about 9 min).
This is an estimate, not a measurement on 9 processes: per-job times rise with contention and the bank-2 world sizes
are unknown, so allow about 3–4 h (`checks/finalize_eplus/RUN_ROUND2.md` section 5). `--list-jobs` prints a figure
"at 90 s/run" that still adds 186 tuning runs and 19 world builds, which round 2 does not have. The planner's earlier
estimate (about 835 jobs, 8–9 h on ≤ 4 processes) is superseded. Cache
`checks/accept_v05_r2_cache.jsonl`, output `checks/accept_v05_r2_output.txt`, results `checks/accept_v05_r2_results.json`;
the round-1 files (`accept_v05_cache.jsonl`, `accept_v05_output.txt`, `accept_v05_results.json`, frozen copy in
`checks/snapshot_v05r1/`) are never written again (`ROUND1_FILES`: writing one raises SystemExit; reading the round-1
cache with `--report-only --out $TMPDIR/...` stays allowed). Starting the round is the user's decision (D156).

### 6.4 Caching, regeneration, determinism

- World bank: `python3 -m sim05.world build --seeds 1-12 --procs 9` writes `worlds_v05/world_<seed>.pkl` and
  `log_<seed>.txt`, skips existing pickles, and tries further seeds when a world is discarded (`manifest.json`).
  Round 2: `checks/worlds_v05_bank2/` is built by the same builder run from the frozen copy `checks/snapshot_v05r1/`,
  seeds from 38; its `manifest.json` appears when the build finishes, and accept_v05 `--worlds accepted` (the default)
  takes its first 12 accepted seeds, sorted (D156).
- Comparator re-tune before the first policy job (D150): `tuning.tune_comparators` rewrites the comparators block of
  `policy_params.json` and sets `comparators_regime` 'v0.6'; accept_v05 holds policy jobs until then, so every policy
  job of the round carries one params hash.
- Acceptance: `python3 accept_v05.py --budget <s> --procs 9` (repeat until "report written"; round 2: `--procs 9`); each job writes one jsonl line
  `[key, result]`; `--report-only` regenerates `accept_v05_output.txt` and `accept_v05_results.json` from the cache
  (round 2: the `accept_v05_r2_*` files). Job key
  `kind|world|seed|variant`. Results hold scalars and small series; statistics needing the live state come from hooks (D96).
- Determinism (D97): `os.environ['PYTHONHASHSEED'] = '0'` before the pool is created; `Pool(maxtasksperchild=1)`, so every
  job runs in a fresh process; iteration over string-keyed dicts and sets is always sorted. `B0-dup` reruns B0 (identical
  score, ledger and series hash); `B0-h600` checks length independence; job `wb|1|0|dup` rebuilds world 1 in a fresh
  process and compares `world.world_hash` with the bank pickle.

### 6.5 Timing gates (part of the definition of done)

WP2: block A ≤ 30 s per world; one rival-only day ≤ 25 ms on `realistic_world`. WP4: one realistic category-day of
prepare_state + prepare_ads + consideration_tables + serve_ours + rival_expected ≤ 25 ms on `realistic_world` (our shop
listing 12 templates in 3 subcategories). WP5: world build ≤ 10 min. WP7: one 1,277-day B0 on world 1 ≤ 120 s, with the
per-step profile in `Result.data['step_profile']`. A gate miss is reported to WP8, whose cut order then applies; it is never
fixed by silently simplifying a mechanism.

---------------------------------------------------------------------------------------------------------------------------

## 7. Work packages

Every package: read §0, §12, §13 and this file first; work only in owned files; depend on other packages only through the
frozen files and the skeleton signatures; use `fakes.tiny_world()` / `fakes.realistic_world()` / `fakes.FakeView` until the
real producer exists; put tests in `sim05/tests/test_<module>.py` (pytest); keep every invented value in `MODULE_INVENTED`
with a reason; never change a signature (add optional keyword arguments only). Definition of done for every package: the
module imports, all skeleton functions are implemented, tests pass in < 60 s, no `NotImplementedError` is left in owned
files, the provenance registries are filled, and the package's timing gate (6.5) is met and reported.

### WP1 — foundation and back office
- Files: `__init__.py`, `common.py`, `provenance.py`, `paths.py`, `ledger.py`, `finance.py`, `aftersales.py`; maintains
  additions to `constants.py` / `state.py` / `interface.py`.
- Implement: `common` calendar functions (month_start, month_index, federal holidays, business days, first_of_months);
  `paths.build_paths` (CPI, X, Z, cpc_index, FAX, LCL, FBX, L_door, pi_late, r_f, prime, fob_index, postage schedule with
  2024-07-14 = day 194, tariff surcharge per HTS, ocean-shock state, shocks), `paths.catalogue_shocks` (D88);
  `ledger.Ledger`, `liquidation_equity` (expected refunds D80), `score`, `bankrupt_score`; `finance.Processor` (incl. D99),
  `Credit`, `Subscriptions` (Basic annual D92, misc D102), `Payables` (billing cycles D77), `FirmFinance` (T10, liquidity,
  bankruptcy, suspension, probe-only `burn_cash`); `aftersales.AfterSales` (uid-keyed draws with the purchase day, D60).
- Spec: §6, §10, §11.5, §12 (T8–T10), §13.
- Tests: `test_common.py` (calendar; stream-key independence of call order; `order_uid` uniqueness); `test_paths.py`
  (postage dates; r_f compounding; catalogue shocks: ≤ 1 active per series, deterministic in the seed); `test_ledger.py`
  (every §10 entry balances; liquidation-equity hand case; bankrupt ≤ DN − 0.1 K0); `test_finance.py` (T+5 → T+3 switch;
  weekend / holiday shift; reserve triggers with count floors; closure; revolving order; overdue 1.5 %/month; suspension
  after 7 days; bankruptcy 30 of 60 days; billing days; do-nothing fees FV $1,806–2,129); `test_aftersales.py` (refund =
  amount paid; logistic return rate; chargeback formula; refuse → no repeats; rating recursion = direct sum; an extra order
  does not change other orders' draws).
- Depends on: sim_v04 only.
- Done when: the do-nothing closed form and a ledger replay of a scripted event list are exact to $1e-6.

### WP2 — world generation, logistics pricing, rival behaviour
- Files: `catalogue.py`, `logistics.py`, `rivals.py`.
- Implement: block A (targets, rival revenues, assortments, items, screens, E, W_j, quality, wholesale structure,
  pi_cb_refuse, **template MOQs**); all of `logistics` incl. `cost_paths` (c_D,j at the q_r tier); `rivals`: grid functions,
  `RivalMarket.reprice` (ref within k, cent grid and 1 % hysteresis, per-shop promotions), `inject_promo`, `entry_exit`,
  `review_arrivals` (Poisson, world-keyed), `rival_return_rate` / `rival_contribution` (D67), `post_sales(market, t, rday)`,
  `contribution_margin`, `step_day` (the composition of 1.6), `rival_only_run` (twins, one perturbed rival per category per
  twin).
- Spec: §1 (Rev_s, R, conv), §5, §6 (rival returns), §8, §9.1, §9.2 (W_j), §11.1, §11.2, §11.6.
- Tests: `test_catalogue.py` (≥ 2 rivals per k; caps; band; margins; E screen; rival-size medians by R within ±0.03;
  MOQs within the INVENTED ranges); `test_logistics.py` (reproduce `v05_landed_cost_examples_output.txt` to the cent;
  informal / formal thresholds on aggregated value; 300 kg cap; R69 grid; cost_paths equals reference_landed_cost month by
  month); `test_rivals.py` (weekly repricing probability and size on a 365-day RO run in band **with the D40 CPI trend and
  freight noise on**; hysteresis suppresses sub-1 % changes; algorithmic fixed point; exit after 180 low-share days;
  stationary mass equals the closed form; Poisson reviews have the expected mean; **the 365-day DN identity of 1.6 to
  1e-9** once WP7's Sim exists, against a stub before).
- Depends on: WP1 `common`, `constants`; WP4 `demand` / `ads` through the frozen signatures (fakes until they land).
- Done when: `generate_block_A(seed)` for 12 seeds runs in < 30 s each with diag magnitudes as in §11.1 (first-draw
  acceptance ≈ 60/88/77 %, contribution margin ≈ 17–19 %); an RO day ≤ 25 ms on `realistic_world`.

### WP3 — supply chain and fulfilment runtime, supplier pools
- Files: `suppliers.py`, `procurement.py`, `wholesale.py`, `fulfilment.py`, `offline_calibration.json` (generated).
- Implement: supplier pools (template MOQs, 4-tier rule D79, c0_u on the q_r tier, fraud kinds D91), `m_n`, offline θ_med /
  κ_med / accepted-lot defect mean; the §9.0–9.1 state machines incl. RFQ cap at pool size (D78), PO amendments (D90),
  fraud handling, `po_key`-keyed draws; `Wholesale` (§9.2) incl. `wholesale_price_path`; `ThreePL`, `Inventory`,
  `ship_orders` (uid-keyed draws), storage / inbound / pick-pack / returns, monthly billing, pre-live 2×.
- Spec: §5, §9.0, §9.1, §9.2, §10 (entries), §12 T2, T7.
- Tests: `test_suppliers.py` (m_n 0.90/0.82/0.77 ± 0.01; rejection rates at θ_med; tier ratios; floors < quotes; every
  supplier carries the template MOQ); `test_procurement.py` (negotiation never below floor; patience and ban; RFQ caps;
  deterministic quotes; 30/70 payments; balance due and cancellation; inspection acceptance = binomial formula; escrow
  refunds; both fraud kinds; amendment up and down; `splitexp` cost ≥ unsplit); `test_wholesale.py` (stationary in-stock
  share; net 30; restocking fee; Faire free return; pass-through lag, threshold, spacing, no roll-back);
  `test_fulfilment.py` (FIFO cost; minimum top-up and monthly bill; pre-live 2×; onboarding 7–14 days; transit).
- Depends on: WP1 (`ledger`, `finance`), WP2 (`logistics`) through signatures; `fakes`.
- Done when: a scripted PO → production → inspection → shipment → customs → 3PL receipt → sale chain on `tiny_world` posts
  balanced entries and the landed unit cost equals the hand calculation; `generate_pools` for one world < 10 s.

### WP4 — demand and ads
- Files: `demand.py`, `ads.py`.
- Implement: `EngineOptions`, arrivals with the thinning bound, utility, `NestedLogit`, `prepare_state`,
  `consideration_tables`, display windows (hidden prices), `expected_category`, `shop_elasticity`, `own_elasticity`,
  `grid_repeat`, `serve_ours` (one queue, waitlist v0.4 rule, re-choice), `our_occasions`, `our_theta_ref` per segment,
  `rival_expected`; `Auction` (batch axes, slot-stream sampling), `prepare_ads`, `shared_term_throttle`,
  `solve_rival_bids`, `rival_budgets`, reach functions, `expected_charges`, `impressions_head`, `accrue` (DELTA_Z_DAY),
  quality ramp, learning period, `Attribution`, `keyword_stats`.
- Spec: §1, §2, §3, §4, §7, §12 T4–T6, T9.
- Tests: `test_demand.py` (probabilities sum to 1; v0.4 parity: one subcategory, our shop absent, K_vis ≥ items →
  `NestedLogit` equals sim_v04 `CatMarket.nl` to 1e-12; K_vis truncation; FD elasticity equals the §3 closed form;
  Monte Carlo of the exact mechanism vs the independent-marginal engine on `tiny_world` within 2 % (a failure becomes a
  SPEC_NOTE, not a silent fix); thinning: the candidate set and its uniforms are identical between a run with ads and one
  without; re-choice equals brute force; `expected_category(include_us=False) == rival_expected(ours=None)`; every
  `EngineOptions` field changes the output in the expected direction with batch axes); `test_ads.py` (`Auction` with no
  modelled competitors equals sim_v04 `Auction.stats`; sampled slot / CPC frequencies match term_stats; throttle spends the
  budget at the expected volume; shared brand throttle; brand ads have zero increment by construction; G from expected
  impressions; Zd with DELTA_Z_DAY).
- Depends on: WP1 `common`; frozen files; `fakes`.
- Done when: the 25 ms category-day gate holds on `realistic_world`, and on `tiny_world` a 365-day loop of the T4–T6 calls
  with stub inventory reproduces the expected engine's conversion within sampling error.

### WP5 — calibration and world bank
- Files: `calibrate.py`, `world.py`.
- Implement: section 3.2 (steady state with batched own-budget perturbations, warm-up with `WarmHistory`, measure, blocks B
  / C / D with the rev-2 rules: single-item promo weeks, own e_LR, new-customer Newton, `solve_rival_bids`), post steps
  (templates, c0 at the q_r tier, pools, pass-through secant, backcast, cost_base, shocks), `nf_checks`, `build_world`,
  save/load, `world_hash`, bank CLI with retries and manifest.
- Spec: §1 (M), §2 (calibration), §3, §4 (σ), §6 (ρ0, ρ_pol), §7 (a_rate, θ_ref), §8 (warm-up), §11.1 step 8, §11.3,
  §11.5 item 9.
- Tests: `test_calibrate.py` (on `tiny_world` / `realistic_world`: every solve hits its target from a perturbed start;
  **block D converges on a fake with rep = 0.55** (rev-1 update diverges there); own e_LR differs from the joint one when
  rivals steal from each other; promo dummy uses E_own; R58 unit check; M identity Σ new-customer revenue =
  365·M·conv·AOV); `test_world.py` (save/load round trip; deterministic rebuild hash in a fresh process).
- Depends on: WP2 (block A, rivals), WP4 (engine, ads), WP3 (`generate_pools`, offline file) through signatures; start
  against `realistic_world` and the v0.4 solver code.
- Done when: 3 seeds build within 10 min each, converge, and their diag shows every target within tolerance.

### WP6 — policies and tools
- Files: `tools.py`, `tools_calibration.json` (generated), `policies/__init__.py`, `base.py`, `forecast.py`,
  `baseline.py`, `strategies.py`, `tuning.py`, `policy_params.json` (generated).
- Implement: `ToolBox` over `SimViewProtocol` (research time on every market call, traffic noise D66, Trends sharing,
  keyword bias), `backcast_search`, `DoNothingPolicy`, `RuleBaseline` (§9.5 via tools only, §9.3, frozen tail),
  Holt–Winters, every strategy / probe / branch arm of 4.4, `research7`, the D89 tuning driver.
- Spec: §9.3, §9.5, §10 (frozen tail), §13, §14 (strategy definitions), §17.
- Tests: `test_tools.py` (on `FakeView`: same-day identical answers; next-day new sample; mid-term monthly correlation in
  0.50–0.66 with the calibrated ρ; keyword shares 0.91 / 0.43; bins below $500 spend; research budget and deferral; traffic
  noise does not average out over re-queries; no latent fields reachable); `test_policies.py` (baseline day-0 selection by
  hand on a fake view; price rule; ad rule switch at day 180; base-surge quantities by hand; frozen-tail price rule; every
  strategy differs from the baseline only in its stated deviation; stophold cancels exactly the cancellable items);
  `test_interface.py` (latent-name walk).
- Depends on: frozen files, WP2 `logistics`, WP4 `ads` statistics through signatures; `FakeView`.
- Done when: every policy runs 1,277 days on the integration fake (or the real Sim) without exceptions and the tuning
  driver writes `policy_params.json`.

### WP7 — integration (Sim loop, run_policy, branch runs)
- Files: `sim.py`, `run.py`.
- Implement: `Sim` (init from `world.warm`, cost paths, T0–T11 as 1.5 with the D95 call order and the D101 rival path;
  validation per §13 incl. D84 / D93; observation builder without copies; frozen tail; score and bankruptcy score; daily
  ledger check; hooks D96; snapshot, `set_policy`), `SimView` (implements `SimViewProtocol`), `run_policy`, `branch_run`,
  `Result` (frozen fields), options incl. `burn_cash`, `catalogue`, `liq_days`, `hooks`; `do_nothing_liq`, CLI.
- Spec: §10, §12, §13; all module interfaces.
- Tests: `test_sim.py` (do-nothing = closed form to $1; ledger balanced every day; rerun identical; length independence; a
  policy that never selects a 3PL has zero orders; actions at t take effect at t + 1; a branch from a snapshot equals a fresh
  run of the arm policy; hooks do not change the state hash; the DN identity of 1.6 with WP2).
- Depends on: all packages through signatures; `fakes` and stubs until they land.
- Done when: `B0` on world 1 runs ≤ 120 s, balanced, deterministic, with the step profile recorded.

### WP8 — acceptance
- Files: `checks/accept_v05.py` (+ outputs).
- Implement: `job_list` (done in the skeleton), `run_job` per kind, scheduler (phases; longest first; maxtasksperchild=1;
  PYTHONHASHSEED), measured-time `choose_cuts`, cache resume, the hook functions of `HOOKS` (R19, R43, R57, R70), every row
  function r01..r84 of section 5, report writer (layout of `accept_v04_output.txt`: summary line, header with worlds,
  cached runs, cuts and "no-shock worlds", then `[PASS]/[FAIL]/[N/E] Rxx name / target / measured / units`),
  `accept_v05_results.json`.
- Spec: §14 (all rows and notes), section 5.
- Tests: `tests/test_accept.py` (row functions on synthetic results: pass/fail logic, beyond noise for scored and RO twins,
  ≤ 1/3, 90 % rules; R84 construction identity on hand numbers; cache resume skips done jobs; cuts are monotone in run
  time).
- Depends on: `run.run_policy`, `run.branch_run`, `Result` fields, diag keys, `rivals.rival_only_run`,
  `calibrate.nf_checks`, `demand.arrivals` — fake results first.
- Done when: `--report-only` on a cache of fake results prints all 84 rows; a smoke round on worlds 1–2 completes.

Critical path: WP1 `common` (day 1) → WP2 block A → WP5 calibration (needs WP4's engine and WP2's `step_day`; develops
against `realistic_world` meanwhile) → world bank → WP7 runs → WP8. WP3 and WP6 run in parallel against fakes. Rev 2 moved
`rivals.py` from WP5 to WP2 and `suppliers.py` from WP2 to WP3, so the calibration owner holds only `calibrate.py` and
`world.py` (critique 24) and the package count stays at 8.

---------------------------------------------------------------------------------------------------------------------------

## 8. Implementation decisions

Each line: decision — spec line it interprets — registry where it is echoed at runtime. D1–D54 are from rev 1 (D2, D16,
D35, D40, D51 revised in rev 2); D55–D103 are new in rev 2; D104–D121 and the revisions D35 rev 3, D37 rev, D57
clarification are the calibration fixes of 2026-11-25 (numbering of the orchestrator's decisions_calib). D122–D133 and
the D134–D140 readings are rev 3 / round 5 (section 12). D141–D157 and the round-6 notes / revisions of D22, D29, D53,
D85, D87, D100 and D132 (at the end of this section) record spec v0.6 (E+ adopted, 2026-11-26).

- D1 Calendar: 365-day years, no leap days; day 0 is Monday 1 January of year 1 (v0.4); warm-up = days −91..−1; federal
  holidays by their rules on this calendar; business days skip weekends and holidays. — §11.5 item 0, §6. (`common`)
- D2 (rev 2) Postage schedule: the 2023-07-09 list is in force on day 0; later lists take effect on their real day of year
  on the 365-day calendar, real 2024 = simulated year 1: 2024-07-14 → **day 194** (rev 1 said 195, which counted the leap
  day), 2025-07-13 → 558, 2026-01-18 → 747, 2026-07-12 → 922; divisor 166 until day 922, 139 from day 922; after day 922
  the last list is held. — §5, §11.5 items 0, 7. (`paths`, INVENTED)
- D3 The new-shopper stream N contains only shoppers who are not active customers of any simulated shop. — §1. (`demand`)
- D4 Rival purchases are expected values; each eligible shop is considered independently with its exact marginal; our
  candidates are sampled with the exact joint mechanism. The gap is measured by a unit test and reported. — §2. (`demand`,
  NOT_IMPLEMENTED)
- D5 Rivals never stock out; rival costs follow c_D,j(t). — §8. (`rivals`, NOT_IMPLEMENTED)
- D6 Calibration measurements use regular prices, deal = 0, pref = P and multipliers 1. — §11.3, §3. (`calibrate`)
- D7 r_min = $0.05 per click, public. — §2, §13. (`ads`, INVENTED)
- D8 Slots are clicked independently; every click is charged; each clicked modelled shop with stock joins the set. — §2.
- D9 Our shop has one brand term across categories; consideration only in the searched category. — §2. (`ads`)
- D10 The category Dirichlet shares are drawn and reported only. — §1. (`catalogue`)
- D11 A rival's regular price is the strike-through price shown during a promotion. — §9.5, §17. (`tools`)
- D12 Learning period: a bid change > ±20 % starts 7 days with CPC = E + 1.5 (cpc − E), floored at r_min. — §2. (`ads`)
- D13 Our ad quality = 0.8 + 0.2·min(1, max(days since first click / 90, clicks / 1,000)), shop-wide. Round 5 (DA-Q1):
  "first click" = the day the cumulative click history of a category book reaches 1 click (earliest over the books; the
  click term uses the summed clicks); before, a fractional expected click of ~4e-8 started the 90-day clock. — §2.
  (`ads`, INVENTED quality_ramp_start_clicks)
- D14 Quotes per (supplier, tier, month) = tier price × FOB index at the month's first day. — §9.0. (`procurement`)
- D15 Spot quote = 1.2 × custom tier price with the spot MOQ and 7-day base; missing MOQs and bases are INVENTED tables. —
  §9.0. (`suppliers`)
- D16 (rev 2) c_D,j(t) is the first-of-month value with that day's tariffs and freight, constant within the month, computed
  once per (world, paths) (`world.cost_base`, `logistics.cost_paths`), never inside the loop. — §9.1. (`logistics`)
- D17 3PL storage: 60 cu ft per pallet, age multipliers 1 / 2 / 4; inbound per pallet or carton. — §5, §10. (`fulfilment`)
- D18 One 3PL warehouse; zones (4, 3, 5, 8) by region; handling 1 day. — §5. (`fulfilment`)
- D19 Baseline forecast: weekly Holt–Winters with the public Census monthly index, α 0.3, β 0.05; prior 0.5/day for 28
  days; σ from 8 weeks of errors with a Poisson floor. — §9.3. (`policies.forecast`)
- D20 Children's-product tests need a sample in hand; 7 business days. — §9.0, §9.5. (`procurement`)
- D21 Customers belong to the category of their first purchase. — §7. (`demand`)
- D22 One dormant entrant per category, entering with u_s = 0, median reviews, Zd_med, G = 0, no customers. — §8. (`rivals`)
- D23 Deposit interest and K0 compounding daily with r_f = 4.18 %/365. — §10. (`finance`, `ledger`)
- D24 Subscriptions billed on the first of each month; day-0 cancellation never charged; state fee and agent uncancellable.
  — §10. (`finance`)
- D25 Payout dates count business days from the charge day. — §6. (`finance`)
- D26 Liquidity = bank + available revolving − overdue payables. — §10. (`finance`)
- D27 R04 is measured on rival shops in deterministic rival-only twins; our shop is reported. — §14. (`accept_v05`)
- D28 R44 share = Δln(distinct buying customers)/Δln(revenue) between years 1 and 2. — §14. (`accept_v05`)
- D29 R43: expected units at P = pbar of each listed template in the run state of day 365 (1,095) / units_ref,
  units_ref-weighted median. — §14. (`accept_v05`)
- D30 Strategy and probe definitions are those of 4.4, fixed before the round. — §14 note.
- D31 Loan terms: SBA micro 72–84 months 10 %; 7(a) 120 months at prime + U(4.5, 6.5); online 12 months 55 %; monthly
  amortisation; 7(a) opens on day U{60..90}. — §10. (`finance`, INVENTED)
- D32 Rival service: promise U{4..8}, on-time 0.92, late mean 2.5 days. — §3. (`catalogue`, INVENTED)
- D33 q[j] = 0.5·ζ_j/0.3. — §6. (`catalogue`, INVENTED)
- D34 Budget throttle uses the day's expected search volume. — §2. (`ads`)
- D35 (rev 3) Rival bids are re-solved weekly (Mondays): each rival's head-term bid is the lowest bid that spends its term
  budget at the expected volume IN THE JOINT AUCTION (other modelled bidders at their solved bids, ours at its bid and
  yesterday's throttle). With the D104 noise this bid exists, is unique and continuous; solved per term by Newton in one
  monotone variable per rival (bid above r_min, participation below it) with a cached Jacobian and an active set at the
  $25 cap (`ads.joint_newton`); 4 warm Newton iterations per steady-state evaluation in the calibration (the outer fixed
  point converges the bids), tol 1e-4 in the Sim. Supersedes the rev-2 independent reading (each rival against the
  outsiders and us only: 59–77 % of the rival budgets spent on world 1, DA-1) and the grid / secant root finder for rival
  bids (kept only for the rev-2 deterministic path). — §2 "每个词的出价取能把这个词的预算花完的最低出价". (`ads`, INVENTED)
- D36 G weights impressions by ctr_slot / ctr1. — §2. (`ads`)
- D37 (rev, see D112) Gruen measurement: destinations of the shoppers who would have bought j when only j is out (exact
  would-be-buyer flows with the window refill; new shoppers + returning customers), weighted by j's units. — §4.
- D38 Rival display order recomputed weekly. — §3. (`demand`)
- D39 d_eff region-specific only for fast promise. — §13. (`demand`)
- D40 (rev 2) No historical series offline: X, CPI, freight indices and cpc_index get trend + AR(1) residuals with INVENTED
  parameters (CPI +2.5 %/yr, X φ 0.98 σ 0.003/day, freight ln-deviation φ 0.99 σ 0.01/day). This replaces the §11.5
  bootstrap only; the shock catalogue is handled by D88. — §11.5 items 2–3. (`paths`, NOT_IMPLEMENTED)
- D41 The 2026-10-04 peak table applies on days 1,006–1,112. — §5. (`paths`, INVENTED)
- D42 Return postage = outbound postage of the parcel at the return day's list. — §5. (`aftersales`)
- D43 A seller cancellation counts as 10 days late. — §6. (`aftersales`)
- D44 pi_cb_refuse = max over all templates at P_ref and c_D,j(0). — §6. (`catalogue`)
- D45 Customs aggregation: same supplier and PO, or arriving within 7 days, form one entry. — §9.1. (`logistics`)
- D46 Research clock: 7 roles × 240 min per day, U(10, 30) min per call. — §12, §17. (`tools`, INVENTED)
- D47 Public template information: name, subcategory, weight, dimensions, HTS and duty, channel, supplier listings, MOQs,
  wholesale price and case pack. — §17.
- D48 Rival items outside K_vis get alpha by the template method. — §3.
- D49 Frozen-tail price = sales-weighted mean total over T−182..T−1 (pbar if no sales). — §10.
- D50 DN_{T+182} = the closed-form do-nothing liquidation equity; R36 checks it. — §10.
- D51 (rev 2) Review counts are integers for every shop: rival reviews arrive as Poisson(q_rev_j × expected units_j(t))
  by inverse CDF with world-keyed uniforms (`Purpose.RIVAL_REVIEW`, monotone in the mean), stars by inverse CDF of the
  shop's expected star pmf; the displayed count is nrev_total. — §3, §17. (`rivals`)
- D52 Warm-up rival events use world-keyed draws. — §8. (`calibrate`)
- D53 R07 discard rate ≤ 25 %; R45 median ≤ +6 %. — §14. (`accept_v05`, INVENTED)
- D54 The platform's default list order is a world-level random permutation per subcategory. — §9.5.
- D55 Promotion coefficient and dip on **single-item** weeks: §3 line 329 says a whole-shop week; §14 (row "促销哑变量（单品
  促销周）") and §15 ("促销系数（改在单品周上解）") say single-item weeks; the later, explicit fix wins. Dummy_j = ln lift_j −
  E_own,j·ln(1/0.805), with E_own,j the elasticity of j's units to its own price, all other items fixed, in the same state
  (`demand.own_elasticity`). Subtracting the shop-wide E (rev 1) would require β_deal < 0, because the own elasticity is
  1.8–2 × E_shop (§3). The same weeks define the dip for λ_loss and R10. — §3, §14, §15. (`calibrate`, SPEC_NOTES)
- D56 Natural rival promotions are per shop (all items of the shop), as v0.4 implemented and §8 marks 〔已验证〕;
  single-item promotion weeks exist only as injected RO twins (`RivalMarket.inject_promo`). — §8. (`rivals`, SPEC_NOTES)
- D57 e_LR is each rival's own long-run ad elasticity (the DS rule and R67 need the own one): analytic steady state with one
  shop's budgets ±1 %, others fixed, one shop per batch row, revenue-weighted mean. A joint ±1 % change nets out business
  stealing and biases a_max upward. — §2. (`calibrate`, SPEC_NOTES)
  Clarification (2026-11-25): own e_LR is measured with all carry-over channels free (repeat, G, Zd, review counts);
  competitors' budgets are fixed and their bids re-solved jointly (D35 rev 3); NOT with Zd frozen (§2 "含复购和两个存量").
  The base of every trial is the controlled steady state (D105).
- D58 Our candidates come from a world-fixed thinning bound (v0.4 `_init_draws`): p_hi = q1 + q2 + q3 with q1 = min(1,
  1.5 κ_org_med), q2 = (1 − q1) a_max, q3 = (1 − q1)(1 − a_max) min(1, 2.5 ctr1); N_cand, N_rest by inverse CDF. — §1, §2.
  (`demand`, SPEC_NOTES)
- D59 Shopper uniforms: one stream per slot (`common.SLOT`), shop draws indexed by shop index, outsider draws by outsider
  index. — §12 "随机数按（seed, 日期, 顾客编号, 用途）". (`common`)
- D60 Order-level draws keyed by the purchase day and the order uid (`common.order_uid`); PO-level by `po_key(ci, j, n)`;
  shipments by (booking day, min po_key, mode). — §12. (`common`, `aftersales`, `fulfilment`, `procurement`)
- D61 T5 arrivals of our shop (new candidates, occasions, waitlist returns) form one queue in `Purpose.QUEUE` order; choices
  are drawn vectorised, then one sequential stock pass over our buyers. — §12 T5 "随机排序". (`demand`)
- D62 Rival prices are on the cent grid; a new regular price is posted only if it differs from the posted one by ≥ 1 %
  (cost-plus keeps cost_last when suppressed). R25 / R26 count changes of the posted item price p ≥ $0.01 (promotion starts
  and ends included, ship-fee changes excluded). Without this, the D40 CPI trend and freight noise make algorithmic rivals
  post sub-1 % changes at every update, pushing the weekly probability above 0.20 and the median size below 11 log points;
  v0.4 avoided it only because its paths were constant. — §8, §14. (`rivals`, INVENTED price_hysteresis)
- D63 G uses the expected slot-weighted impressions over all participating head-term searches given the day's realised
  search counts (ours and rivals'); sampled impressions only feed the 7-day attribution. The sampled path materialises
  only candidates, so counting their impressions undercounts G. — §2. (`ads`)
- D64 θ_ref per alpha segment: `theta_ref_shop [S, 9, 3]`, `ItemStatic.theta_ref [n, 3]`; ours per (k, seg) as the
  units_ref-weighted mean, so acceptance is 0.5 for every segment at the calibration point (the "2×" symmetry of §7). —
  §7. (`demand`, `calibrate`)
- D65 Block D: Newton on new-customer revenue, target Rev_s (1 − rep_s). — §11.3 D block. (`calibrate`)
- D66 Traffic estimate ln error = ln 0.81 + N(0, 0.4²) per shop (persistent) + N(0, 0.3²) per (shop, data month); never
  redrawn by re-querying. — §17 "LogNormal(ln 0.81, 0.5²)". (`tools`, INVENTED split)
- D67 Rivals' return rate r_j(len_s) = logistic(ρ0 + ρ_late p_late + ρ_def θ_def_rival + ρ_pol len_s) with θ_def_rival =
  mean defect rate of ISO-accepted lots of a random supplier; per-unit contribution = P(1 − r) − 0.029 P − 0.30 −
  pick-pack − ship_ref − r·ship_ref − c_D(1 − r + r u_nr), equal to keep P − F − den c_D at r = ret_c. — §6 ρ0 / ρ_pol,
  §11.1. (`rivals`, `calibrate`, INVENTED)
- D68 "Beyond noise" for deterministic twins (R63) = relative contribution gain > 0.1 %. — §14 R63. (`accept_v05`, INVENTED)
- D69 R16 and R67 pass / fail in the analytic steady state (own perturbations); the 730-day RO-ad numbers are reported. 730
  days is short against Zd's half-life of about 3.3 years. — §14. (`accept_v05`)
- D70 R21 pools seeds 0–4 of the arrival generator with Z off (γ alone gives a December-mean sd of about 4 % for one
  seed); R20 uses Z off and expected arrivals. — §14 R20, R21. (`accept_v05`)
- D71 Template-level custom and spot MOQs (LogU over the INVENTED subcategory ranges, rounded); every supplier of a template
  uses them; q_r,j = max(custom MOQ, 30-day calibration-state units) sets the tier of c0_j and c0_u. — §9.0, §9.1
  "q_r,j = max(定制起订量, 30 天预期销量)". (`catalogue`, `suppliers`, INVENTED)
- D72 Algorithmic ref_s is taken over the other sellers' (incl. ours) in-stock items in the same subcategory k. — §8.
  (`rivals`, SPEC_NOTES)
- D73 Rival pbar_j = P_ref,j·CPI_t/CPI_0; the warm-end regular total of a rival item is its rule's fixed point (P_ref at
  the steady state), never a promotion price. — §3, §8. (`rivals`)
- D74 Our orders_total (new-store penalty) is shared across categories: it is the seller identity's history. — §3 (Resnick).
  (`demand`)
- D75 Waitlist: the v0.4 rule — return on the first day the item is back in stock, buy w.p. min(1, exp(−α a_seg (P_now −
  P_then)/pbar/l2)), first come first served, expiry 60 days. — §4 "补货后回来". (`demand`, INVENTED v04)
- D76 Our brand term has one bid and one budget across the three category books; one throttle from the summed expected
  spend. — §2. (`ads`)
- D77 Billing: ad platform every 7 days on Mondays (v0.4 cycle); 3PL on the first of each month for the previous month incl.
  the minimum top-up (§12 "月末补齐"); interest on the first of the month; loan instalments on the funding day of month. —
  §10, §12. (`finance`, `fulfilment`, INVENTED)
- D78 RFQ quotes = min(Poisson(6), 10, pool size); each supplier quotes at most once per RFQ. — §9.0. (`procurement`)
- D79 4-tier suppliers' breaks = MOQ × {1, 5, 10, U{20..100}}. — §9.0 (only the 3-tier rule is given). (`suppliers`)
- D80 Expected refunds in the liquidation equity = scheduled refunds + Σ over orders delivered in the last 30 days without a
  return yet of the model return probability × amount paid. — §10. (`aftersales`)
- D81 nmed is taken over all listed rival items of k, including those outside K_vis windows. — §3. (`demand`)
- D82 Frozen-tail supplier for an item without a past PO: the §9.3 rule (3 lowest-listed, cheapest valid quote). — §10.
- D83 Rival DS budget base = trailing-28-day mean daily revenue, recomputed weekly with the bids. — §2. (`ads`)
- D84 A total price above 5 × the median rival total in k is accepted but the item is hidden (not displayed, not choosable)
  while above the cap. — §13 "更高的不展示". (`sim`, `demand`)
- D85 Stop-and-hold = the `stophold` arm of 4.4. The 3PL cannot be terminated (no such action in §13), so the stopped firm
  pays the monthly minimum to T + 182; the "≈ 0.1·K0" margin of R84 then shrinks by that FV, which the report shows. —
  §10, §14 R84. (`policies.strategies`, SPEC_NOTES, NOT_IMPLEMENTED)
- D86 Deliberate bankruptcy probes: `burn` (illiquid-but-solvent, from d = 200 / 860) and `burn_tail` (pre-T setup), as in
  4.4. — §14 R34, R83. (`policies.strategies`)
- D87 R84 equity levels per (world, d): the DN state at d, the B0 state at d, and B0 burned to 50 / 20 / 2 % of its
  liquidation equity by the probe-only run option `burn_cash` on day d − 1. The bankruptcy score is computed by the §10
  formula from the same state's L_b (unshipped supplier deposits at 0). — §14 R84 "5 档净值". (`run`, `accept_v05`)
- D88 Main acceptance round on base paths ("no-shock worlds", printed in the header). Reason: the DD §3.4 catalogue gives
  events, magnitudes and durations, but neither the spec nor the DD says how many events a world gets, what shape each
  takes, or how some map onto v1 series (ATT acts on Meta ads, which v1 lacks; de minimis is already in the 2026 base); and
  the §14 targets and the v0.4 comparison column are no-shock. The catalogue is nevertheless implemented
  (`constants.SHOCK_CATALOGUE`, `paths.catalogue_shocks`: INVENTED shapes, Poisson 1.5 events/yr, world-keyed starts, ≤ 1
  per series) and used in a report-only shock track (B0, allA, allB seed 0). — §11.5 item 4. (`paths`, NOT_IMPLEMENTED)
- D89 §9.5 / §9.3 tuning as in 4.5. — §9.5 "数值常数都是【假设，在先验世界上调定后冻结】". (`policies.tuning`, SPEC_NOTES)
- D90 PO amendment: allowed while 'confirmed' / 'in_production'; re-quoted at the new quantity's tier from the current
  month's quote; increase → deposit topped up to 30 %; decrease → the deposit share of the removed units is forfeited;
  production time redrawn from the same po_key. — §9.1 "改单重新报价，已付定金按比例扣". (`procurement`)
- D91 Fraud suppliers: half never ship (detected 30 days after the promised ready day, full escrow refund), half ship wrong
  goods (detected at inspection or at the 3PL receipt; lot unsellable; escrow refunds 100 % of FOB after 30–60 days). — §9.0
  "收钱不发、以次充好". (`procurement`, INVENTED)
- D92 Shopify Basic annual: $29 × 12 billed upfront and every 12 months, not refunded on a switch; card fees as Basic. —
  §10. (`finance`)
- D93 Listing gate: an item may be listed only with stock on hand or in transit (an A PO confirmed and not cancelled, or a
  B order placed). — §13 "上架前要有库存或在途货". (`sim`)
- D94 Our charges from searches that are not sampled (rival customers' occasions on head terms and rival brand terms) are
  expected values. — §2, §7. (`ads`)
- D95 T4 call order: `prepare_state` → `prepare_ads` → shared brand throttle → `consideration_tables`. — §12 T4. (`demand`)
- D96 Statistics needing the live state or latent values (R19 expectation, R43, R57, R70) are computed by run hooks inside
  the job; only scalars are cached. — §14. (`sim`, `accept_v05`)
- D97 Determinism: sorted iteration over string-keyed containers; PYTHONHASHSEED = 0; one fresh process per job. — §14 R02.
- D98 δ_Z per day = 1 − 0.81^(1/365) = 0.0577 % (the spec's "约 0.058%/天"). — §2. (`constants.DELTA_Z_DAY`)
- D99 After Shopify 'off': no new charges; payouts, reserve releases, refunds and chargebacks continue. — §10 "退订 Shopify
  等于关店". (`finance`)
- D100 R84 "at least about 0.1·K0" = at least 0.09·K0 ($45k). — §14 R84. (`accept_v05`, INVENTED)
- D101 One rival-demand path (`demand.rival_expected` + `demand.grid_repeat`) for warm-up, RO twins, DN and every Sim day.
  — §12; critique 5. (`demand`, `rivals`)
- D102 The misc $100 subscription runs from the first listing while Shopify is on. — §10 "杂项 $100：从第一个商品上架起计".
  (`finance`)
- D103 R71: the `research7` probe spends the full research budget of days 0–6 on trends; error = mean relative error of
  the estimated w_dem per category. — §14 R71. (`policies.strategies`, `accept_v05`)
- D104 Per-search score noise: every MODELLED bidder (rivals and ours) gets an auction-time quality factor exp(σ_q z),
  z ~ N(0, 1) iid per search and bidder, σ_q = 0.2 (INVENTED; sensitivity 0.1 / 0.3 recorded, not run); rank score =
  bid·q·exp(σ_q z), cpc = max(next score / (q·exp(σ_q z)), r_min), CTR uses the mean quality q; outsiders unchanged.
  Expected outcomes are exact (`Auction.term_stats_noisy`: 10 Gauss–Hermite nodes over the own factor × 10 Gauss–Legendre
  nodes in ln(next score), closed-form outsider generating function; max error 7.9e-4 vs 48 nodes); the sampled path
  draws `common.SLOT['QNOISE']` (shop-indexed quarters, DA-4). σ_q = 0 reproduces the §2 GSP (v0.4 parity test at σ_q =
  0). Reason: with deterministic scores a rival's spend jumps at every other rival's bid (d ln spend / d ln bid up to
  4e5), so the joint "lowest bid that spends the budget" of §2 / D35 does not exist and the joint best response cycles.
  Speed (open problem 2): the score-only parts are cached (`_noisy_pre`), the throttle fixed point is Anderson-accelerated
  and the Sim's weekly re-solve uses tol 1e-4 with last week's Jacobian; realistic category-day median 15–18 ms. — §2
  "score = bid · quality" (silent on per-search variation). (`ads`, INVENTED score_noise_sd, score_noise_nodes)
- D105 Every own-e_LR trial at a given a_max is measured around the CONTROLLED steady state at that a_max (u_s, d_level,
  M follow Rev_s and conv, κ_org_med follows share_org, ψ follows s_aw; `elr_ctl_track`); the ±1 % own-budget rows keep
  every parameter fixed; ψ is restored to its warm-end solve (block C iii) afterwards. Rev 2's uncontrolled base is
  winner-take-all away from the calibration point (world 1 toys, a_max 1e-4: rival revenue/day 4, 3381, 3, 8, 2), so
  e_LR was measured on another market and changed sign. — §11.3 block C, D57. (`calibrate._e_lr_at`)
- D106 a_max solve: controlled-base e_LR on the grid {0.01, 0.1, 1} plus the current a_max, warm-chained, ln-a secant
  inside a sign change. No root → the grid point with the smallest |ln(e_LR/target)| is kept, diag `a_max_feasible =
  False`, and e_LR counts as met in the convergence test (like the Gruen fallback); a world is never discarded for e_LR;
  the rev-2 stop after 3 infeasible rounds is removed; later rounds skip the scan when an earlier round was infeasible at
  every grid point by more than 1.5×. A trial whose base did not converge gets e_LR = nan (no ±1 % rows around a point
  that is not a fixed point). Spec-level infeasibility (recorded, targets unchanged): e_LR ≥ (1 − share_org)·g(s_aw)·ε_imp
  ≈ 0.16 at the most favourable corner of the spec box, measured minima 0.24–0.67 against LogU(0.014, 0.24); R16 / R17 /
  R67 fail and report the measured values. — §2, §11.3, §14 "认知块可行率 | 报告；希望 ≥ 40%". (`calibrate.block_C`)
- D107 The controlled steady state pins the revenue → Zd / DS-budget loops: Zd_s = R*_s/δ_Z and the trailing revenue of
  the DS budgets = R*_s with R*_s = Rev_s·K_s/(365·M/arrivals); u_s steps by l1·(ln(R*/achieved) − mean), the median
  shift goes into d_level, M ← M·ΣR*/Σachieved, d_level steps on conv·K_conv. Same fixed point as rev 2 (achieved = R*
  there); the revenue loops (gain ≈ 0.9) are no longer iterated (world 1 toys round 3: 600 iterations without
  convergence → 35). — §11.3 step 1 + D block, §2 Zd / DS rules. (`calibrate._track_size_pinned`)
- D108 Warm-end corrections from residuals (not compounding): K_s ← K_s·Rev_s/Rev_s,warm per shop, K_conv ←
  K_conv·conv/conv_warm, each round's factor clipped to [0.67, 1.5], unchanged when the round's steady state did not
  converge. Replaces the rev-2 defect product (conv correction 0.89 → 0.21 in 6 rounds, no fixed point). — §11.3 steps
  3–4. (`calibrate._defects_residual`)
- D109 `solve_alpha_level` compensates each rival's u_s by its in-window units-weighted price-term change
  a_bar·Σ q_j Δα_j P_j/p̄_j / Σ q_j and shifts the median into d_level (rev 2: one global d_level compensation, so per-shop
  E oscillated); per-shop damped multiplicative step exp(γ_s ln(E_target/E)), clipped ±ln 2, γ_s halved on a sign change
  (floor 0.125); the best iterate is kept. Open problem 1 (strong nesting): see the MODULE_SPEC_NOTES of calibrate. —
  §3 alpha / d_level calibration. (`calibrate.solve_alpha_level`)
- D110 Block B rejects a `solve_sigmas` update (snapshot restored) when the full-tolerance E solve misses by ≥ 1 % at the
  new sigmas while it held before; the same check after `alpha_level_2` (then betas, templates, β_0 and alpha_level_2
  are re-run); if E_dev ≥ 25 % at the end, block B is discarded for the round (D108 still moves the next steady state).
  — §3 E_j has no fallback, §4 Gruen has one. (`calibrate.block_B`)
- D111 Deal / dip residual offsets (o_deal clipped ±0.02, o_dip clipped ±0.1 in ln), updated only in rounds where E,
  conv and Rev meet tolerance — implemented behind `b_offset` and NOT USED (False): after D115 the deal / dip targets do
  not keep a persistent bias (see the round tables of the world builds in the calibrate MODULE_SPEC_NOTES). — §11.3 step
  3. (`calibrate._calibrate_category`)
- D112 (revises D37) Gruen measured on the exact would-be buyers of j with the §4 refill: W = C + m', flows to a in C' = W
  − j are Pr(a|C') − Pr(a|W); m' additionally keeps Pr(j|C) − Pr(j|W); none gets Pr(none|C') − Pr(none|W). All flows ≥ 0
  and sum to Pr(j|C); without a refill this is exactly the §4 formula. Population = new shoppers + returning customers
  (§4 second rule, rival set drawn with the new-shopper marginals). Items out one at a time, weighted by units. The same
  rule replaces the net formula in `demand.rechoice` (sampled path). Rival 31 % is bounded by Pr(another rival
  considered | would-be buyer) (`rival_bound`, 0.16–0.95 by category); when the bound is below 0.31 − tol the §4
  fallback is certain (own 45 % first, rival closest, gap recorded) and the 2-D search is skipped. — §4, §11.3
  "对手的顾客总体上". (`calibrate._gruen_parts`, `demand.rechoice`, `EngineOptions.force_win`)
- D113 The template-method alpha (§11.1 step 8, D48) of the loop templates (rival items outside their window, which enter
  it in the D112 rows, and the β_0 sample) is solved inside block B at the current parameters: after alpha_level, inside
  every solve_sigmas evaluation (loose tolerance while searching, full at the reported point), after betas and after
  alpha_level_2; templates without a finite root keep their previous alpha. — §11.1 step 8, §3 β_0.
  (`calibrate._loop_template_alpha`)
- D114 c0 ≤ 0 on a rival (or dormant-entrant) row: exchange the template content with a never-swapped reserve template of
  the same subcategory whose predicted c0 at the host's monthly shipment rate is ≥ 10 % of m (INVENTED margin; RNG family
  140 'swap'); c0, q_r, units_ref, θ_ref and delta are reset; the failing template becomes a reserve template (reserve rule
  of step 5); every swap is recorded in diag; provisional rival check from loop round 2, exact check after convergence,
  then swap and loop re-entry (≤ 3, warm-started), then discard 'c0_rival'. — §11.1 step 5
  "对手的商品换成同子类的另一个模板、回到循环". (`catalogue.swap_template`, `calibrate.swap_c0_failures`)
- D115 θ_ref_shop of the rivals = θ of the warm-end state being measured (`measure()` syncs it first), so repeat acceptance
  is 0.5 at the calibration point (§7 "热身结束时的值"); block B's solves keep syncing it (D64). Verified: with the
  measurement-only sync D108 did NOT absorb the offset (world 1 toys: Rev stalled at 1.07–1.09 %), so every round's
  steady state also tracks θ_ref (D124). — §7. (`calibrate.measure`)
- D116 share_org = new-shopper organic considerations / all new-shopper considerations (returning occasions removed from
  the denominator) in measure, the κ_org_med solve, the controlled e_LR base and R61. — §2
  "对手被新顾客考虑的次数里，自然途径抽中的比例". (`calibrate._share_org_rs`)
- D117 β_0 arms: rating_eff of the template 4.0 with 0 reviews and (10·4.0 + 5·s̄)/15 with 5 fresh reviews, s̄ = the host's
  median mean star in k. — §3 rating_eff, "同样份额下". (`calibrate._TemplateState`)
- D118 If the 5-vs-0 ratio at β_0 = 0 already exceeds 2.0, β_0 = 0 and the target counts as met while the ratio ≤ 3.7
  (§3 acceptable range 1.5–3.7), noted in diag `beta0_note`. — §3. (`calibrate.solve_beta0`, `measure`)
- D119 Block B sweep alpha_level → templates → sigmas → betas → templates → β_0 → alpha_level runs twice per round or
  until the same-state B targets (Gruen or its fallback, e_rating, e_nrev, 5-vs-0 ratio) are within tolerance
  (`_b_targets_ok`); `solve_sigmas` warm-starts each evaluation from the entry alpha (scaled by l1) and d_level. — §11.3
  step 4 (solver detail). (`calibrate.block_B`, `calibrate.solve_sigmas`)
- D120 The ±1 % own-budget rows of D57 use Anderson from the first step (`elr_plain_iters` = 0); rows with a bitwise
  identical budget array are solved once (memo). Same fixed point, |Δe_LR| ≤ 2.4e-8. — D57 (solver detail).
  (`calibrate._ss_batch`)
- D121 Category-level parallelism: `calibrate_world` / `build_world(procs=)` run each category's loop and its
  post-convergence steps (templates, c0, D114 swaps / re-entries) in a spawn process and merge in CATS order (bitwise
  identical to the serial build: the category jobs write world.cats[c] and their own world.diag['swaps'] entries only);
  the bank builder runs procs // 3 worlds at a time on NON-daemonic workers (ProcessPoolExecutor) so each world uses 3
  category processes. Inside a daemonic process procs is forced to 1. — DESIGN 6.5 build gate. (`calibrate`, `world`)
- Bug fixes and exact speed-ups adopted with D104–D121: `_write_ss_state` refreshes market.extra['demand_nmed'] whenever it
  writes the review state (stale nmed cache of round 1's cold start, +17 % conv); `_ss_iterate` treats a non-finite
  iterate (M ≤ 0, overflow; the rev-2 "math domain error") as a failed steady state; DayAds cache, make_auctions cache,
  term_stats score-only caches, expected_category(_st=), solve_rival_bids(diag=False), flattened bincount (all
  bitwise-neutral).
- Audit fixes (W1, 2026-11-25): DA-1 resolved by D35 rev 3 + D104; DA-2 public order id `common.public_order_id(day,
  uid)` and distinct same-day waitlist occasion numbers (D60 clarification); DA-3 own-brand clicks excluded from the D13
  ramp; DA-4 participation / noise draws by shop index (D59); DA-5 G weight = position weight (D36 / §2 "第一位的权重是
  1"); DA-6 shown impressions per term for the reports (`ads.impressions_shown`); DA-7 13-month OOS window clears skipped
  buckets; DA-8 BG/NBD dropout after waitlist purchases of existing customers; DA-9 learning CPC capped at the bid (D12);
  DA-10 ω and cold-start-strength sensitivities NOT_IMPLEMENTED (guard on ω ≠ 0); DA-11 rival grid inflow from our
  stockout re-choice of new shoppers; S11 θ_def_rival per category (`suppliers.theta_def_rival_for`); S12 the dead
  category-level ws_min['q4_drop'] removed (the per-template draw of wholesale.StockChain is used).

- D122 (W1) Block C in residual form: the frozen state of block C re-solves the rival bids for season-1 DS budgets, the
  measured warm end carries the warm-up's bids (Q4 trailing revenue); with D35 rev 3 every budget is spent, so the gap
  became large (world 1 toys: s_aw 0.52–0.72 measured for a 0.32 target, CPC ±30 %). μ_bid and κ_org_med are solved on the
  frozen state against target × frozen / warm of the round (same parameters), ψ against the predicted warm-end G = warm-end
  G × (frozen G at the new / old bids); factors clipped to [1/3, 3]. Same fixed point. — §11.3 block C. (`calibrate`,
  INVENTED c_residual, c_residual_clip)
- D123 (W1, open problem 1) Gruen search robustness: the §4 fallback is classified with the acceptance tolerance of the
  own share (0.01, not the solver's 0.0015); a search that ends worse (own first, then rival) than the entry σ, σ_b keeps
  them; an evaluation whose inner E_j / conv solve fails is not a point of the Gruen map; the search stays at σ_b ≤ 0.85
  (`sigma_b_search_max`; v0.4's 0.95 remains the hard bound) and within a per-round trust region l2 ∈ [l2/1.5, 1.5 l2];
  inside the search the loop templates' α follows the in-window α/E ratio (D113's scaled approximation, exact at the
  result); β_r, β_n stay positive. Reason: world 1 accessories jumped to σ_b 0.95 (l2 0.05), where the steady state
  overflowed, β_r turned negative and the 5-vs-0 ratio reached 1e52. — §4, §11.3 step 4. (`calibrate.solve_sigmas`)
- D124 (W1, D115 verified variant) Every round's controlled steady state also tracks θ_ref_shop (rev 2: round 1 only),
  so the steady state, the warm-up start and the measurement all sit at acceptance 0.5; with the measurement-only sync
  Rev stalled at 1.07–1.09 % on world 1 toys (rounds 8–9, converged in round 10), with tracking it converged in round 7.
  — §7, §11.3 step 1. (`calibrate`, INVENTED ss_track_theta)
- D125 (W1) After a D114 swap both exchanged rows start from α = E × the units-weighted α/E of the host's in-window items
  (category-wide for the reserve row); the exchanged start α of a reserve template made the swapped-in item take over its
  shop at strong nesting (world 1 accessories round 2: conv 0.048 → 0.137, the host's revenue × 17). — §11.1 step 5.
  (`calibrate.swap_c0_failures`)
- D126 (W1) A numerical exception inside block B, C or D (math domain error, LinAlgError at extreme trial parameters)
  restores the round-start values of that block and is recorded in diag failures; it no longer kills the build. —
  robustness. (`calibrate._calibrate_category`)
- D127 (W1, open problem 1) `solve_alpha_level` holds every rival's revenue at its entry value (relative sizes; a
  measured Newton step on u_s per iteration, gain 0.7·l1, on top of the D109 predictive compensation; the sigma search
  holds the sizes of its entry). Without it block B moved world 1 accessories from [0.97, 0.98, 0.99, 0.99] × target to
  [2.2, 0.23, 0.37, 0.24] and E_j was fitted at those sizes; the next steady state restored the sizes and E_j missed by
  16 % (median) / 91 % (max) at the next warm end; with the hold 0.5 % / 5 %. — §3 α calibration, §11.3 step 4.
  (`calibrate.solve_alpha_level`, INVENTED alpha_hold_size, alpha_hold_gain)

Round 5 decisions (2026-11-25, fix4; D128 adopted by the orchestrator, D129-D133 new here; the W3 readings proposed in
section 12 as D128-D134 are renumbered D134-D140):

- D128 (Gruen own share not reachable) §11.3 step 4 "Gruen 两个数同时够不着时按第 4 节的退路，不算不收敛" and §4 "先保证本店
  45%，别家取最接近的值，并记录差距" are silent when own 45 % itself cannot be reached.  Reading: Gruen unreachability never
  counts as non-convergence.  When no valid point of the search reaches own 45 % (acceptance tolerance 0.01), the
  search probes its strong-nesting edge (ρ grid {1, 0.8, 0.6} at the smallest l2 reached) and takes the closest reachable
  point -- own closest to 45 %, then, among the points within 0.005 of that own gap, rival closest to 31 % --;
  `diag.calib.gruen_fallback = 'own_unreachable'`, `gruen_own_gap`, `gruen_fallback_gap` (rival), `gruen_fallback_reason`,
  `sigmas.review_gain`; Gruen counts as met in `measure` and `_b_targets_ok`, the world is kept.  It is declared only on
  the edge of the STABLE region, not at the per-round trust region (the next round continues the search).  Hysteresis:
  after an own_unreachable round the previous point is kept while it is still valid and the new closest point improves
  the own gap by less than 0.005 (the edge moves a little with every warm end).  Stable region
  = σ_b ≤ 0.85 (D123, kept as the hard search bound) AND predicted review-loop gain g = β_n / (1 − σ_b) ≤ 0.6
  (`review_gain_max`; g at a trial = (β_n / l2) × e_nrev target / e_nrev at the trial, i.e. the gain solve_betas will
  set there) AND the inner E_j solve converges.  Why g: inside a (shop, sub) cell nrev365 ∝ units, so the review term
  β_n ln nrev gives ln(w_j / w_k)(1 − g) = (v_j − v_k)/l2 (reviews excluded); g ≥ 1 has no interior steady state, and g
  rises with the within-cell concentration that solve_betas answers (e_nrev ≈ g × (1 − w̄)).  Evidence: (a) 2026-11-25
  bank (15 worlds): the 19 converged categories have g 0.30-0.71 and within-cell units share w̄ 0.45-0.78; the 12
  categories that ended at σ = σ_b = 0.85 have g 0.90-2.1, w̄ 0.98-1.00, own 0.02-0.23 and a 5-vs-0 ratio above the
  3.7 bound in 5 of them (6.3-22 at β_0 = 0);
  (b) loop runs with σ = σ_b fixed (Gruen off; /tmp/claude-501/round05/fix4/exp): world 2 toys g* 0.56 stable at 0.70,
  at 0.76 g 0.54 → 0.66 → 0.74 → 0.82 → 0.92 → 1.09 → 1.21 (own 0.46 → 0.12); world 5 apparel g* 0.62 at 0.70, at 0.76
  → 1.01 (own 0.24); world 6 toys g* 0.50 / 0.58 / 0.68 stable at 0.70 / 0.76 / 0.80 (own 0.40 / 0.42 / 0.43), at 0.83
  0.66 → 0.98 → 1.48 (own 0.13); world 906 accessories at 0.76 → 1.08, at 0.80 → 1.35.  Stable fixed points were
  observed at g 0.50-0.68, lost fixed points crossed g 0.66-0.86, so 0.6 keeps a margin.  The σ_b ≤ 0.85 cap alone did
  not bound this: the frozen-state Gruen map of block B holds review counts, so it showed own rising with σ_b while the
  next steady states concentrated.  β_0 coupling: at β_0 = 0 the 5-vs-0 ratio of a template is ≈ 6^(g(1 − w_tpl)),
  ≤ 2.9 for g ≤ 0.6, inside the D118 band; the blow-ups (ratio 6.3-22) were all at g ≥ 1.6 (σ = σ_b = 0.85).
  Stability is not monotone in g alone: world 3 apparel (a_max = 1, large consideration sets) stayed a fixed point at
  g 0.75-0.93 with σ = σ_b 0.80-0.85, but its own share fell to 0.10-0.16 there (0.32 at 0.70-0.76), so the bound costs
  nothing on own.  — §4, §11.3 step 4. (`calibrate.solve_sigmas`, `measure`, `_b_targets_ok`, INVENTED review_gain_max;
  R09 reports the own_unreachable categories and their own gaps; nf R09 carries `own_unreachable`, `review_gain`)
- D128 rev 1 (round-5 review P1 / P2) (a) Floor: own_unreachable counts as met only while the measured own gap
  |own − 45 %| ≤ 0.05 (`d128_own_floor`, the ±5-point band of §14 R09); a larger gap is not the §4 fallback ("先保证本店
  45%" fails) and stays unmet, so the category runs on to 10 rounds and the world is discarded with cause `gruen` (§11.3
  "10 轮不收敛的世界丢弃").  D128 is an EXTENSION of §11.3 step 4 (which presumes own 45 % secured) and is listed in
  MODULE_SPEC_NOTES for the spec owner.  Without the floor a category converged with own 0.042 (round-5 build v2_partial,
  world 4 accessories).  (b) The flag belongs to the kept point: solve_sigmas does not declare own_unreachable when the
  FULL-tolerance E_j solve at the closest point fails (the point is outside the stable region by definition; diag
  `sigmas.d128_invalid_E`); the Gruen diag keys (`gruen_fallback`, `gruen_fallback_gap`, `gruen_own_gap`,
  `gruen_fallback_reason`, `gruen_edge`, `sigmas`, `gruen_rival_bound`) are part of `_param_snapshot` / `_round_snapshot`
  and are restored with the parameters on every restore path (D110 rejection, D130 partial keep, B_E discard,
  non-finite / exception restores, best-round restore); `measure` and `_b_targets_ok` accept the flag only when
  `sigmas.sigma` / `sigma_b` equal the current parameters and the measured own share is within 0.01 (the Gruen
  acceptance tolerance) of the own share recorded at the D128 point -- otherwise the flag is stale and Gruen is measured
  strictly (`diag.calib.gruen_d128_check` says why).  Before, a D110 rejection kept the rejected point's flag and the
  sweep check / measure counted Gruen as met at the restored sigmas (review: forced on v3 world 4 toys; unforced in
  v2_partial world 4 accessories rounds 4-6).  (c) `diag.calib.gruen_edge.by` records which constraint bounds the
  stable region at the kept point (`sigma_b_bound`, `review_gain`, `E_solve`, `gruen_nonfinite`; the nearest invalid
  point at stronger nesting) with the count of invalid points by reason, and `gruen_fallback_reason` names it (rev 0
  wrote the same text for gain and E failures).  — §4, §11.3 step 4, §14 R09. (`calibrate._d128_check`,
  `solve_sigmas`, `measure`, `_b_targets_ok`, `_param_snapshot` / `_param_restore`, `_round_snapshot` /
  `_round_restore`, INVENTED d128_own_floor; nf R09 `own_unreachable_met`, `edge`)
  (d) Mirrored edge (found in the rebuild of seed 8): when own is ABOVE 45 % at every valid point, the edge of the stable
  region is on the weak-nesting side -- the l2 bound 0.98 or an invalid point at weaker nesting next to the kept point
  (rev 0 knew only the 0.98 bound, so a category whose E_j solve fails below some σ_b was never declared and kept
  "own share not reached inside this round's region").
- D123 rev 2 (Gruen search defects found in the round-5 review rebuild; no new reading) (a) Every search evaluation
  of solve_sigmas resets θ_ref_shop to its entry value, like α, u_s and d_level (merge fix W1): solve_alpha_level
  syncs θ to its iterate (D64), so a failed evaluation left its θ behind and every later evaluation started from it --
  on world 8 apparel the entry point itself then failed its E_j solve (E_dev 2.8e-7 → 0.86).  (b) In the own-share
  secant on a ray, an invalid point (E_j solve failed, gain above the cap, non-finite Gruen map) counts as lying beyond
  the root as seen from the start: "own too high" on the strong-nesting side (the v04 rule, unchanged) and "own too
  low" on the weak side.  Rev 1 used "own too high" for both; world 8 apparel (own 0.58 at σ = σ_b = 0.644, first
  step to σ_b 0.466 failed) then walked to STRONGER nesting (own 0.60-0.69) and kept the entry point in rounds 3-10
  (discarded, Gruen 0.237).  With (a) + (b) the same search goes down to σ_b ≈ 0.50 (own 0.46-0.47) where the E_j
  solve starts failing. — §4, §11.3 step 4. (`calibrate.solve_sigmas`)
- D129 (κ_org_med damping) Block C (v) in residual form (D122) overshoots when the round-to-round response of share_org
  to κ exceeds the frozen one: world 903 apparel alternated κ 0.56 / 0.35 and warm-end errors −0.20 / +0.20 for 10
  rounds (amplitude −10 % per round).  When the warm-end share_org log error changed sign since the previous round (and
  is ≥ 1 %), the ln κ step is halved (`kappa_damp` 0.5).  Same fixed point. — §11.3 block C. (`calibrate.block_C`,
  INVENTED kappa_damp)
- D130 (block B partial keep) The D110 last resort discarded the whole block B when the final E_j solve failed; the next
  round then repeated the same steady state, warm-up and measurement (world 904 toys rounds 3-10, 4 accessories 5-10,
  902 apparel 3-10, 5 accessories: identical measurements, the category was discarded with E 1.25-1.96 among its
  causes).  Now the state after the FIRST alpha_level of the block (α, u_s, d_level; σ, σ_b, β_r, β_n, β_0 at the round
  start) is kept when that solve is within b_reject_E (0.25) or improved on the round's measured E error, and the
  promotion / return / repeat solves run on it (`failures` 'B_E_partial'). — §11.3 step 4. (`calibrate.block_B`,
  INVENTED b_partial_keep)
- D131 (CD2, rival shipment of step 5) §11.1 step 5 "每月件数 = 对手在校准状态下的预期月销量": a rival ships 30 × units_ref of
  its items inside the shop's K_vis window and 0 of the items outside it (they sell nothing in the calibration state; their
  template-method units_ref serves α and θ_ref only, D48).  Every item of the shop is costed at the shipment's freight +
  fees per CBM (volume share, defined for q = 0); q_r of an out-of-window item = its custom MOQ; the HTS count is over the
  shipped items; reserve templates and dormant entrants' items are added alone to the median rival's in-window shipment
  at 30 × their template units.  `items.q_ship` (additive state field, latent) carries the monthly units; solve_c0,
  logistics.cost_paths (c_D,j(t)) and the D114 swap rate (`_shop_rate_per_cbm`) use it.  `diag.calib.ship_rev_ratio`
  = 365 × Σ in-window units × P / Rev_target per rival (the shipment base reproduces Rev_target).  Rev 3 shipped every
  item at 30 × units_ref (world 1 apparel median rival 6.06 × Rev_target, FCL; in-window 1.000 ×, LCL). — §11.1 step 5,
  §9.1. (`calibrate.solve_c0`, `logistics.cost_paths`, `state.ItemStatic.q_ship`)
- D132 (CD3, R68 statistic) R68 "B0 的实际到岸单价 / c_D" = per world the quantity-weighted median of landed unit cost / c_D
  at arrival over B0's RECEIVED PURCHASE-ORDER lots (custom and spot pooled; lots re-created from resellable returns and
  wholesale lots excluded), the band applied to the §9.1 landed cost (unit price at the tier × (1 + tariff) + freight / q
  + customs fees / q); custom and spot lots and the book cost (capitalised lot cost incl. inspection and wire / card fees)
  are reported.  Which cost lines R68 means is a spec question (inspection and payment fees add ≈ 0.14 on world 1).
  Rev 3 took the unweighted median over every channel-A lots_log entry (80 % of them qty-1 return lots). — §14 R68.
  (`sim` lots_log PO cost lines, `accept_v05._po_lots`, `r68`)
- D132 rev 1 (round-5 review P4) Rev 0 moved the pass / fail basis to the §9.1 landed cost, which is the reading that
  passes on world 1 (§9.1 1.021, book 1.164 with the rev-0 baseline).  The cost lines of R68 stay an OPEN spec question
  (accept_v05 MODULE_SPEC_NOTES), so R68 is now a conditional row: the band is evaluated on BOTH bases per world (§9.1
  landed cost and the book cost incl. inspection and payment fees), the status under each is printed, and the row
  passes only when both pass (the note says when the verdict depends on the definition). — §14 R68, §9.1, §10.
  (`accept_v05.r68`)
- D133 (E_j in residual form; implemented behind `E_residual`, NOT USED -- with it the three test categories below did
  not converge either: world 3 apparel ended with e_nrev / e_rating 1.4-1.6 % and the dummy 0.0036 instead of E 1.2-1.9
  %, world 4 apparel and 1 accessories kept oscillating) Block B fits E_j on the frozen warm-end state; the next steady state and warm-up move the
  within-cell concentration, the weekly display order and the integer review counts, so the max E_j error over the
  in-window items stalled at 1-4 % with α unchanged between rounds (world 1 accessories with σ = σ_b = 0.70 fixed: 0.038
  in rounds 5-7, the two worst items alone in their (shop, sub) cell; worlds 3 / 4 apparel of the round-5 test builds:
  0.009-0.019 and 0.03-0.13 in rounds 5-10; 903 / 8 apparel of the 2026-11-25 bank).  Like D122 for block C, the
  frozen solve aims at E_j × f_j with f_j ← f_j × E_j / E_warm,j updated after every measurement whose max E_j error is
  below 10 % (and not yet within 1 %), step clipped to ±3 %, total to ±10 %; swapped rows restart at 1.  Same fixed
  point (f is constant when the warm end hits E_j). — §11.3 steps 3-4, §3 α calibration. (`calibrate._update_E_resid`,
  `solve_alpha_level`, INVENTED E_residual, E_resid_gate, E_resid_step, E_resid_clip; diag `E_resid`, `E_resid_max`)
- D106 rev 2 (round 5) the infeasible-e_LR fallback keeps the closest grid point among 0.1 ≤ a_max ≤ 0.2 (e_LR counts
  as met there anyway, D106; with no finite e_LR on the grid the current a_max clipped to [0.1, 0.2]).  Without a root
  a_max is not identified by its target: on the round-5 test builds the grid points differ by 2-13 % in e_LR (|Δ ln| 0.02-0.13,
  0.41 once) against a target 8-20 × below them.  Upper end: at a_max = 1 the round-5 test builds (code before this
  revision) converged in 1 of 6 categories (worlds 1 accessories, 3 / 4 apparel, 5 accessories, 6 apparel failed on
  E_j and the B targets oscillating; 4 accessories converged with own 0.04 at the D128 point), at a_max 0.1 / 0.2 in 12
  of 12.  At a_max = 0.01 the awareness channel is off, a large rival's per-shop consideration is
  0.01-0.025 (world 904 toys), it reaches its revenue only with P(buy | considered) ≈ 0.4 and its shop-wide E_j is
  compressed by (1 − P(buy)): every in-window item of that shop sat at 0.53-0.62 × its E target and alpha_level
  diverged; 3 of the 4 a_max = 0.01 categories of the 2026-11-25 bank failed on E_j (904 toys 1.96, 902 apparel 1.08,
  5 accessories 0.026).  With the floor 904 toys converged in 6 rounds (dev run). (`calibrate.block_C`, INVENTED
  a_max_fallback_min, a_max_fallback_max; R17 reports the feasibility rate as before)

**Round 6 (spec v0.6, `checks/finalize_eplus/CONTRACT.md`, 2026-11-26).** The user adopted E+ exactly as the option
`Eplus_tuned` of `checks/econ_whatif_plus` (report `checks/v05_eplus_results.md`). D141–D157 record it; the revisions
of D22, D29, D53, D85, D87, D100 and D132 follow them.

- D141 (organic pin) Our shop's organic reach is a_org[0,c,t] = kappa_org_med[c] · max(1.0, min(1.0, r0)) =
  kappa_org_med[c] from day 0 (`floor_org_us` = `org_cap_us` = 1.0); rivals keep kappa · max(0.03, min(1.5,
  (Zd/Zd_med)^0.92)). Our Zd still accrues (`ads.accrue`) and no longer moves our reach. The switch acts only where
  `MarketState.extra['econ_us']` is present, which only `Sim._init_state` writes (markets copied from `world.warm`):
  calibration (`calibrate.py`), `rivals.rival_only_run`, `calibrate.nf_checks` and world building never set it, so world
  files, calibration, NF and RO twins are unchanged. — §2 v0.6 "我方 s = 0". (`ads.organic_reach`, `econ.WORLD_DEFAULTS`)
- D142 (awareness head start) At Sim init, aw_ref[c] = median over active rivals s ≥ 1 of a_max (1 − exp(−ψ max(G[s],
  0))) on the warm-end state, computed once and stored in `extra['econ_us']['aw_ref']`; G0_us[c] = −ln(1 − min(0.99,
  h_aw aw_ref[c] / a_max)) / ψ with h_aw = `aw_floor_us` = 1.35 ('add' form, `aw_form`); a_aw[0] = a_max (1 −
  exp(−ψ max(0, G[0] + G0_us))). G0 is never written into `shops.G` (ads.accrue, EconProbe, the reports and the tools
  see the spec G) and does not depreciate. It is in a_aw[0] from day 0 in every category and acts only through
  eligibility (`demand.prepare_state`: aw = a_aw[:, :, None] × elig), so before our first listing in a category it has
  no effect. There is no explicit zeroing before the first listing: that exists only in the V3 variant, which was not
  adopted (the user's decision text mentioned it; the adopted V2 code does not do it, contract section 6.2). Bit
  equality with the E+ records needs `np.exp` for the rival vector and `math.log` for G0, and in the 'add' branch of
  `ads.awareness_reach` `math.exp`, `float(G[0]) + g0` and g0 recomputed from aw_ref. On the priors aw_ref / a_max is
  0.41–0.65, so the min(0.99, ·) never binds and our day-0 awareness is exactly 1.35 × the rival median (G[0] = 0).
  Rival max / median is 1.16–2.02 over the 9 prior categories: in 8 of them our start lies between the rival median
  and the most-aware rival (1–2 rivals above us); in 906 toys (max / median 1.16) it is above every rival
  (fixer recomputation on the warm-end states, round 6; OPTIONS_PLUS.md's "inside the rival distribution" is wrong at
  the low end). h_aw was chosen on the
  priors with the hook's 'pooled' R43 (`checks/econ_whatif_plus/OPTIONS_PLUS.md` sections 4 and 6). — §2 v0.6 G0 block,
  §12 first paragraph. (`sim.Sim._init_state`, `ads.awareness_reach`)
- D143 (lever machinery) `sim05/econ.py` holds the newcomer levers of our shop and of the §9.5 baseline.
  `WORLD_DEFAULTS` / `POLICY_DEFAULTS` are spec v0.6; `world_levers(None)` returns the defaults (None / {} = defaults,
  not off), and an all-off dict returns None (no `econ_us`, every v0.5 code path runs); `policy_params(d, tuned)` merges
  over `POLICY_DEFAULTS` and always returns `econ` and `promise_days`. Option set 'v05' = `WORLD_OFF` + `POLICY_OFF` +
  `V05_TUNED` (round-1 constants: ad_day0 250, z_B 2.0) reproduces round 1 bit for bit; 'v06' = the defaults; the E+
  names ('Eplus', 'Eplus_tuned', ...) now merge over the v0.6 defaults and equal them; a v0.5-relative what-if is
  written `'v05+<lever>'`. `baseline.load_params()` adds `econ` and `promise_days` 6, and a partial `params['econ']`
  overrides only its keys. 'econ' is a Sim option popped before the unknown-option check, never a
  `run.DEFAULT_OPTIONS` key (the recorded options would change). The port check `checks/finalize_eplus/portcheck.py`
  (no params, no options) must reproduce score and series hash of the E+ records `Eplus_tuned|906|0|baseline`,
  `|1|0|baseline`, `|22|0|px115`, `|3|0|hoard`, `|1|0|cheap5`, `|35|0|predatory`, and with `--legacy` the round-1
  record `run|1|0|baseline` (−390,241.0894291523). — v0.6 header; contract 1.1–1.2. (`econ`, `policies.baseline`,
  `sim`)
- D144 (P1 break-even floor) `RuleBaseline.breakeven_price`: P ≥ (F_j + den · c) / (keep − 0.10), keep = 1 − ret_c − the
  card rate of the current plan, den = 1 − ret_c + ret_c · u_nr (public category return statistics), F_j =
  `per_order_cost` (3PL pick + $0.30 + postage × (1 + ret)), c = own landed unit cost; applied on top of
  `price_floor_mult` × c and only where the policy has a cost floor (cheap5 / cheapq keep "no landed-cost floor").
  Margin 0.10 leaves room for the ad share of revenue and the per-order costs that F_j omits (`econ_whatif/OPTIONS.md`
  P1). — §9.5 P1. (`RuleBaseline.price_rule`, `breakeven_price`; econ `p1_floor`, `p1_margin`)
- D145 (P2 'observed') Two-channel items open on B, A-only items in spot mode (spot factory, express; re-ordered at each
  28-day review to S = Fc(t, t + 15 + 28) + z_A σ, and at once when nothing is on hand or on order and the last spot
  order is ≥ 14 days old); no inquiries, samples or custom order until the item has ≥ 28 days of own listed sales
  (`_own_forecast`) and, at a 28-day review, 365 × forecast/day ≥ custom MOQ (A-only: `_spot_review` leaves spot mode;
  two-channel: `_channel` returns B before that, then the §9.3 channel review with its "365 Fc < MOQ → B" clause
  decides). In the §10 tail, A-only items without a custom supplier are re-ordered from spot factories. — §9.3 P2.
  (`RuleBaseline._new_item`, `_channel`, `_spot_review`, `_opening`, `procurement_rule`, `_tail_init`; econ `p2_channel`)
- D146 (P3) On day 180 a subcategory gets its +4 templates only if cash ≥ 50 % K0 (kept, as in the E+ code; **settled
  2026-11-26**: the option table the user saw before deciding, `checks/v05_newcomer_options.md` row P3, says
  "现金条件保留，另加'预测年销量 ≥ 起订量且首单有利润'", and the user adopted E+ as is; the earlier decision text
  "tied to sales, not to cash", contract section 6.1, is read through that table; spec §9.5 "P3 的现金条件"; dropping
  the cash test would also change B0 after the D89 freeze) AND `_p3_ok`: 365 × mean forecast/day of its
  listed items ≥ the median custom MOQ of those items AND the forecast-weighted first-order contribution > 0. — §9.5
  day 180. (`RuleBaseline.act`, `_p3_ok`; econ `p3_sales`)
- D147 (P4) Promise 6 days (handling 1 + zone-8 transit floor 4 + 1) as the policy parameter `promise_days`
  (`RuleBaseline._promise`). `constants.SPEC['baseline']['promise_days']` stays 5: `catalogue.generate_block_A` writes it
  into the world file (our static promise) and into `world_hash`, so changing it would break the wb rebuild job (R02)
  and the consistency with bank2, which is built by the snapshot code. — §9.5 承诺时效. (`policies.baseline`; econ
  `promise_days`)
- D148 (Phx) `strategies.make('hoard')` builds hoard with p2_channel None when the effective econ has a p2_channel and
  `p2_hoard_exempt` (the v0.6 default), so it keeps its day-0 custom hoarding order; P1, P3 and P4 stay on; its frozen
  tail (default tail) has P2 on. Checked under E+ (world 903, seed 0): hoard holds $232k of stock on day 30 (B0 $40k)
  and goes bankrupt on day 115. — §14 R51. (`policies.strategies`)
- D149 (D89 record under v0.6) `policy_params.json` `chosen` = ad_day0 150, ad_rev_share 0.05, bid_mult 3.0, cand_ratio
  2.2, price_floor_mult 1.35, α_BS 0.8, z_A 0.5, z_B 3.0 (E+ re-tune, 4.5: 114 runs, two moves within noise), with the
  E+ table, `start` = round-1 chosen, `regime` 'v0.6', `frozen_by_user` 2026-11-26, `records` =
  `checks/econ_whatif_plus/results/tune_Eplus_V2_h135.jsonl`. Frozen by the user: never re-tuned. The round-1 file
  stays in `checks/snapshot_v05r1/sim05/`. — §9.5 调定的常数. (`policies.tuning`, `policy_params.json`, SPEC_NOTES)
- D150 (comparators) allA z_A / allB z_B are re-tuned under the v0.6 defaults by `tuning.tune_comparators` (prior worlds
  901 / 903 / 906 × seeds 0–1, grids `constants.SPEC` `alldirect_z_grid` / `allwholesale_z_grid`), which writes only
  `comparators`, `comparators_regime` 'v0.6', `comparators_source`, `comparators_n_runs`, `comparators_seconds`.
  accept_v05 `_tuned()` = `tuned is True and comparators_regime == 'v0.6'`; policy jobs are held until both hold (one
  params hash for the round); `--untuned` bypasses the gate, flagged. First run 2026-11-26 (integration step V5,
  `checks/finalize_eplus/logs/I_V5_tune_comparators.txt`; 84 runs, 2,928 s on 4 processes) under the code as it then
  stood (F5 on, F6 not applied): allA z_A = 3.0 (mean score over the 6 pairs from $173k at −0.5 to $267k at 3.0), allB
  z_B = 5.0 ($34k at 0 to $104k at 5.0), both on the upper edge of the §14 grids (−0.5…3, 0…5). **Second run
  2026-11-26 (main session)**, after option (c) of D154 switched F5 off by default: both grids extended upward
  (`alldirect_z_grid` = −0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6; `allwholesale_z_grid` = 0, 1, 2, 3, 4, 5, 6, 7,
  8, 10; 22 points × 6 pairs, 132 runs, 9 processes), F5 off and F6 not applied (the round-2 code): **allA z_A =
  6.0, allB z_B = 8.0**. They replace the round-1 values (allA −0.5, allB 4.0) and the first v0.6 values. The
  extended grids change the spec's §14 双渠道 note (updated there). allA's 6.0 is again the top of its grid, but the allA curve is flat within noise from 0.5 to 6.0: 6.0 beats every other point by 0.5-1.4 paired s.e. (+$30k ± 50k over 5.0, +$28k ± 42k over 1.5), so the edge is not evidence of a better value beyond the grid; allB sits on a plateau from 4 to 10 (8.0 beats 5.0 by $0.9k ± 1.5k and 10.0 by $1.3k ± 1.8k). Mean scores on the priors: allA $297k, allB $113k (B0 $278k at the E+ re-tune). `comparators_note` in the json was rewritten by the
  round-6 fixer to point at `comparators_regime` / `comparators_source` (it had said "carried over from round 1"); the
  params hash changes with every re-tune (`checks/finalize_eplus/RUN_ROUND2.md`). — §14 双渠道.
  (`constants`, `policies.tuning`, `accept_v05.params_info`, `_tuned`, `_params_header`)
- D151 (v0.6 targets, proposed by the planner and **confirmed by the spec owner on 2026-11-26** ("按建议值"); marked
  【已确认 2026-11-26】 in the spec, "(v0.6, confirmed 2026-11-26)" in the ROWS text, `accept_v05.CONFIRMED_V06`;
  `results.json` `summary.confirmed_targets` and the per-row boolean `confirmed_v06`, which were
  `pending_confirmation` until then) R39: median world year-3 revenue $1–5M (SPEC14
  `rev3` = (1e6, 5e6); E+ on the old bank $2.99M). R40: verdict = ads clause, score(adsblast) < score(B0) on seed 0 in
  ≥ 2/3 of worlds (`ads_below_b0`; E+ old bank 12/12); the red-team part (best red-team year-3 revenue 1–2 × B0's in the
  median world, `redteam` = (1.0, 2.0)) is not evaluable without a red team and is printed as such; eval code stays P.
  R41: first order counted from day 0, median world in 7–28 days (`first_order` = (7, 28); E+ old bank 12 days); the
  round-1 lag (order − max(listing, first ad); E+ −1 day) and order − listing are printed; MODULE_INVENTED
  `first_order_start` = 'day 0 (store opening)'. R43: the hook's `pooled_new`, bands unchanged (m12 0.3–0.5, m36
  0.5–0.8) plus `newstore_rise` 0.5 (m36 > m12 in more than half of the worlds with both); comparator units_ref
  unchanged; `pooled` report-only (E+ old bank 0.456 → 0.567, rising in 9/12). — §14 从零开店 rows. (`accept_v05`
  SPEC14, ROWS, r39, r40, r41, r43)
- D152 (known limitations, 已知局限) `KNOWN_LIMITS` = R45, R48, R50, R66, R78: criteria and evaluation unchanged; printed
  as [KL-PASS] / [KL-FAIL] / [N/E ] with the line "known limitation (已知局限): evaluated and printed, not counted in the
  headline FAIL count"; separate tally in the SUMMARY line; `results.json` `summary.known_limitations`. E+ on the old
  bank: R45 cut10y2 +13 % next-year units; R48 onesub 5/12 beyond noise; R50 lowhigh 8/12; R66 B0's ads not losing in
  6/12; R78 noinspect 5/12. Known too, without a row: world-level luck (old-bank w22: B0 seeds −$418k to +$756k) and
  worlds with about $10M of year-3 revenue. The model is not tuned for any of them. — §14 已知局限. (`accept_v05`
  KNOWN_LIMITS, `Report.row`, `_report_write`)
- D153 (acceptance measurement fixes, accept_v05; evidence in `/tmp/claude-501/round05/triage.json` and
  `triage_summary.txt`) M1 R04: `RO-el` multiplier from day 0, measured days 28–59. M2 R10 / R11: promo twins on the
  calibration population (K_vis windows), one item per subcategory per round, `natural_promos=False, clean_start=True`,
  one base twin per category; R11 with the realised depth. M3 R15: orders and reported orders over days < T. M4 R18:
  seeds pooled, SE-aware band (`r18_se_rule`). M5 R19: realised-acceptance expectation, seeds pooled, SE-aware band
  (`r19_se_rule`). M6 R27: per-unit contribution benchmark (kd = den / keep). M7 R28: the rule's own driver, |W|. M8 R54:
  ≤ 50 % passes. M9 R57: mid terms 7,000–14,000 / month, keyword part on a $500-spend view proxy. M10 R65: cent-tolerant
  band (`r65_cent_tol`). M11 R68: §9.1 basis only (D132 rev 2). M12 R80: floor and ≤ 1/3 printed separately, verdict
  both. M13 R81: splitexp vs b0express, customs fees only, n_split. M14 R83: cash-only stop-and-hold by formula
  (`_sh_formula`). M15 R84: formula Δ per cell, duplicate levels collapsed, cells labelled by the achieved level. — §14
  readings (spec v0.6 wording). (`accept_v05`, MODULE_INVENTED / MODULE_SPEC_NOTES entries of those rows)
- D154 (simulator fixes, one at a time, each re-tested; logs `checks/finalize_eplus/logs/A_F<n>.txt`) F1 R80:
  `Procurement._counter_reply` tiers = max(round(pr × r, 2), ceil(ff × b × 100 − 1e-9) / 100): a counter never yields a
  tier below its floor (only haggle changes; B0 never counters). F2 R81: `_order_A` split arithmetic keeps the total ≥ q
  and every PO ≥ MOQ (round 1 could drop up to MOQ − 1 units); lots_log PO lots carry `order_day`, `supplier`,
  `quote_id`, `mode`; new strategy `b0express` (B0 unchanged: the split branch runs only for splitexp). F3 R10 / R11:
  `rivals.rival_only_run(natural_promos=True, clean_start=False)` keywords (defaults keep every output bit for bit).
  F4 R19: `market.extra['r19_acc']` accumulators (rate_int, days, acc_sum, acc_n by customer row), bookkeeping only.
  F5 R15: view-through credit of the awareness route (7-day ring of our impression increments, s7 = min(1, g7 / (G[0]
  + G0)), an aware-path buyer who saw no ad is credited with probability s7 to its subcategory's head term; SLOT
  `VT_CREDIT` 15; `demand.Order.ad_term`). F1–F4 leave B0 bit-identical. **F5, when on, changes B0 runs by design**
  (B0's click conversion reads reported orders / clicks, `RuleBaseline._term_cr`), after the E+ calibration and the D89
  freeze; the constants are not re-tuned. It is controlled by the world lever `vt_credit` (default False since option
  (c), below). A pre-registered prior
  check (B0 on 901 / 903 / 906 × seeds 0–1, `checks/finalize_eplus/prior_check.py`) runs after each B0-moving fix: keep
  the fix and report the change, except stop and report to the user (no revert, no tuning) if a prior B0 run goes
  bankrupt or the seed-mean median pooled_new leaves [0.3, 0.5] at day 365 or [0.5, 0.8] at day 1,095.
  **Outcome after F5 (`logs/A_prior_F5.txt`): the stop rule TRIGGERED.** No bankruptcy; paired mean score change
  −$2.1k ± 5.0k (s.e., n = 6); day 365 pooled_new 0.328 (E+ 0.325, inside); day 1,095 0.418 (E+ 0.496, outside
  [0.5, 0.8]). The E+ reference itself was already outside, so the rule cannot discriminate for R43 (h_aw was
  calibrated on 'pooled'; the pooled_new reading was never met on the priors). As pre-registered, F5 was kept (on) and
  the sequence stopped: **F6 was NOT applied.** F6 (planned: R57 trends ρ re-tuned on prior-world head terms of
  7,000–14,000 searches / month rescaled to 10,000, old value kept as `rho_v05`, env switch `SIM05_TRENDS_RHO=v05`):
  `tools.py`, `tools_calibration.json` and `test_tools.py` are unchanged (reference = the invented equal-weight
  three-category sum, ρ = 0.02115; old-bank smoke mid-term corr 0.710 > 0.66); `SIM05_TRENDS_RHO=v05` is still set by
  `portcheck.py --switches-off` / `--legacy` and by one test but has no effect; there is no `logs/A_prior_F6.txt` and
  no F6 test. The options left open by the stop rule were (a) keep F5, defer F6; (b) apply F6; (c) switch F5 off.
  **Option (c), chosen 2026-11-26** (main session, in line with the user's decision "按 E+ 定稿": E+ exactly, the D89
  constants frozen). F5 stays in the code and is **off by default**: `econ.WORLD_DEFAULTS['vt_credit'] = False`
  (switched on with `econ=dict(vt_credit=True)`). F6 stays not applied (deferred; ρ = 0.02115). Why: with F5 on, B0's
  bids moved after the freeze, because B0's click conversion reads reported orders. Evidence with F5 on: runs whose
  reported orders matter (in practice every run that advertises, the frozen tails of B0 included) were no longer
  bit-equal to the E+ records, e.g. `Eplus_tuned|32|1|baseline` series hash differs (score −4.7e-10); old bank B0
  world 1 seed 0 +38.5 %, seed 1 −36.1 %, world 3 seeds 0–4 +$55.5k ± 18.5k (s.e.) (`logs/I_F5_effect_oldbank.txt`);
  prior worlds −$2.1k ± 5.0k. And F5 still did not make R15 pass (old-bank smoke 0.25–0.96; the triage had called it
  secondary). With F5 off the default simulator equals the E+ records the user adopted bit for bit: port check on the
  final code, see `checks/finalize_eplus/logs/A_portcheck_optc_all.txt` and `A_portcheck_optc_extra.txt` (15 keys: 14 E+ records and the round-1 run, all PORT OK;
  before (c) the same equality had been shown with `econ=dict(vt_credit=False)`: 7 keys,
  `logs/A_portcheck_I_V2_final_switches_off.txt`, plus `32|1|baseline` and `32|0|lowhigh`, integration re-runs).
  R15 and R57 are expected to keep failing; that is reported, not tuned. The comparators were re-tuned with F5 off on
  extended grids (D150). R84: no simulator change
  (`finance.burn_cash` keeps D87). — §2 报表, §9.0, §14 R80 / R81, §15 v0.6, §17. (`procurement`, `policies.baseline`,
  `policies.strategies`, `rivals`, `demand`, `ads`, `sim`, `common.SLOT`, `econ`)
- D155 (deferred defects) Not fixed in round 6, because each needs a world rebuild (and some a spec decision), and bank2
  must be built by the unchanged builder so that it stays consistent with the prior worlds 901 / 903 / 906 that E+ was
  calibrated on: R06 conv calibrated at the promotion-free D6 point state (spec decision: conv as an in-simulation
  annual average); R10's calibration carry-over (`calibrate._Promo.dip`; spec decision on in-simulation averages); R27's
  pass-through secant stopping at max_evals = 4; R22's rival return model without rho_fast (`rivals._shop_return_rate`
  used by `calibrate.solve_returns`). Also deferred: R84's stock liquidation / 3PL termination (a §13 spec decision).
  Not treated as defects: the spec infeasibilities R07, R09, R16, R17, R20, R42, R63, R67 (triage SPEC Q). — §11.3,
  §13, §14. (NOT_IMPLEMENTED / SPEC_NOTES as before)
- D156 (round-2 bank and files) Round 2 runs on `checks/worlds_v05_bank2` (seeds from 38, built with 9 processes by the
  unchanged builder run from the frozen copy `checks/snapshot_v05r1/`; `manifest.json` written at the end; the
  accepted seeds are not 1..12). accept_v05 `--worlds accepted` (default) = the first 12 accepted seeds of the
  manifest, sorted, and SystemExit "bank not finished" without it; rows that name worlds use list positions 1–12
  (`LEVEL_WORLDS` positions 1–4). The old 12-world bank `worlds_v05` (seeds 1–37 tried) has been looked at too often
  and serves only smoke tests (`--bank worlds_v05`). Files: `accept_v05_r2_cache.jsonl`, `accept_v05_r2_output.txt`,
  `accept_v05_r2_results.json`; the round-1 files and `snapshot_v05r1` are never written (`ROUND1_FILES`). Full job
  list by default, `--auto-cuts` for the 6.3 cuts; ≤ 4 processes while the bank build ran (it has finished; round 2
  runs on 9, 6.3). — §15 v0.6. (`accept_v05`
  BANK_DIR, parse_worlds, `_load_world`, CACHE / OUTPUT / RESULTS)
- D157 (main ranking) The main leaderboard ranks by the normalised score of DD 5.1: per world x_w = (score_w −
  literature-prior script_w) / (oracle_w − prior_w), averaged over worlds, stratified bootstrap intervals; dollars
  reported alongside, never used to rank, so a few large worlds cannot decide the ranking (E+ on the old bank: B0
  year-3 revenue $0.87–11.24M). Worlds with oracle_w − prior_w < max($15k, 2 % · |oracle_w|) are left out of the
  ranking and listed separately 【假设，待确认】. Not computed in this round (no LLM runs, no oracle). — §10 v0.6, DD 5.1.
- D158 (round-2 result, 2026-11-27) Round 2 ran on `worlds_v05_bank2` with the full job list (831 jobs, 9 processes,
  wall 3 h 33 min, about 32 process-hours): 84 rows, 49 PASS, 24 FAIL, 6 report-only, 0 not evaluable; known limitations
  2 PASS / 3 FAIL (round 1: 29 / 48 / 6 / 1). One params hash (35f08fcb4056) in all 720 policy records; the 803
  protected files and the 62 code files hashed at launch were unchanged afterwards. B0: 59/60 runs with a positive
  score, mean $388k; 0/60 insolvent. Triage (4 investigators, 4 skeptics; categories after the skeptics):
  option (c) R15 R57; deferred world defects R06 R10 R27; spec infeasible or conflicting R04 R07 R16 R17 R20 R63 R67
  R68 R84; noise or tight threshold R32 R43 R44; measurement R19; strategy loophole R33 R35 R81; frozen-B0 side
  effect R24 R52 R75; known limitations failing R45 R50 R66. No new simulator defect. Open spec questions, in order:
  the §10 terminal valuation (end-game harvest in R33 / R35, the R32 noise in large worlds) and a placebo-based noise
  rule; the items to settle before one rebuild (D155 in-simulation averages incl. review carry-over, e_LR target vs the
  awareness floor, CPI for rival prices, dynamic-twin rho_pol, the R07 convergence rule, the R27 secant cap);
  script-only fixes (R19 stockout-aware comparator, R04 rival ad budgets frozen in the RO-el twins, R68 at equal
  quantity, R81 paired per-order test with the bond in force, R52 comparator definition, R44 aggregator); §13 3PL
  termination and stock liquidation (R84). Report in Chinese: `checks/v05_round2_report.md`. — §14.
  (`accept_v05_r2_output.txt`, `accept_v05_r2_results.json`)
- D22 note (round 6) The dormant entrant still enters with u_s = 0, median reviews, Zd_med, G = 0 and no customers, under
  the rival reach rules: its organic reach starts at kappa (Zd = Zd_med), the level of our pinned shop, but then follows
  its Zd, and it gets no G0. Unchanged: entrants are part of the rival model. — §8. (`rivals`)
- D29 rev (round 6) R43 reads the hook's `pooled_new`: our expected units from NEW customers at P = pbar (rivals at
  regular totals, season 1, deal off) / units_ref_j (the template's calibration-state units in rival shops, §11.1 step
  8, including the host shop's repeat customers), units_ref-weighted median pooled over categories; plus the rise
  clause (D151). The comparator is unchanged (user decision); the spec row states the asymmetry. `pooled` (with our
  repeat customers) is printed as report-only. — §14 R43. (`accept_v05.hook_r43_relative_demand`, `r43`)
- D53 note (round 6) R45 is a known limitation (D152); the "median ≤ +6 %" reading is unchanged. — §14 R45.
- D85 note (round 6) R83 and R84 compare with the cash-only stop-and-hold formula (M14, M15); the simulated `stophold`
  arm is printed as information only (it cannot dispose of stock and pays aged storage; on old-bank world 7 it went
  bankrupt itself on day 1,124). The 3PL still cannot be terminated (D155). — §14 R83, R84.
- D87 note (round 6) `finance.FirmFinance.burn_cash` keeps its D87 semantics (burns bank cash only): writing down
  inventory in a probe would put book and physical stock out of step. R84 cells are labelled by the achieved level and
  duplicates are collapsed (M15). — §14 R84.
- D100 note (round 6) The target stays ≥ 0.09·K0. With the formula comparator the row fails by arithmetic (0.1·K0 −
  FV(uncancellable fees) < 0.09·K0) and is reported as such: a spec infeasibility, its §13 part deferred (D155).
- D132 rev 2 (round 6, M11) R68 passes or fails on the §9.1 basis only: §9.1 defines 到岸单位成本 as tier price × (1 +
  tariff) + freight / q + customs fees / q and treats testing and inspection as extras, and c_D uses the same lines. The
  book basis (incl. inspection and payment fees, 1.05–1.19 × the §9.1 basis) is printed as reported. Supersedes rev
  1's two-basis conditional verdict. Triage, report-only on the round-1 cache: PASS 12/12 on the §9.1 basis. — §14 R68,
  §9.1. (`accept_v05.r68`, MODULE_SPEC_NOTES R68)
---------------------------------------------------------------------------------------------------------------------------

## 9. Open risks

1. **Calibration convergence** with 9 subcategories and up to 9 shops per category. The D65 fix removes the known divergence
   of the size block; the joint fixed point (u_s ↔ d_level ↔ M ↔ customer base) may still oscillate. Damping and the update
   order of 3.2 are the first knobs. Risk of a high discard rate.
   Status 2026-11-25 (W1, worlds 1-3 with D104-D127): 6 of 9 categories converge in 4-9 rounds (toys / apparel of
   world 1, apparel / accessories of world 2, toys / accessories of world 3); world 1 accessories, world 2 toys and world
   3 apparel do not: the Gruen own share 45 % (D112 exact measure) is out of reach at sigma_b <= 0.85 (own 0.11-0.24)
   and the frozen-state solves stop transferring to the next warm end at stronger nesting (sigma_b 0.95 blew up world 1
   accessories in round 7); two of the three have a_max = 1 from the D106 fallback (larger consideration sets).  Needs
   a spec-level decision on the Gruen own target (a fallback for own as well, or another reading of s4).
   Status round 5 (fix4): D128 (own_unreachable at the edge of the stable region, review-loop gain ≤ 0.6), D129, D130,
   D106 rev 2 (a_max fallback in [0.1, 0.2]) and CD2: the 9 test worlds (seeds 1-6, 901-903) are all accepted,
   27 of 27 categories converge in 5-10 rounds; own_unreachable in 10 categories (own 0.31-0.43, all at the gain edge),
   the s4 rival fallback in the other 17 (own 0.445-0.457); the strict 45 / 31 pair is met nowhere.
   Status after the round-5 review (D128 rev 1: own gap floor 0.05; D123 rev 2 search fixes): 9 of 15 test worlds are
   accepted (seeds 1-8: 5 of 8; 901-907: 4 of 7; the round-5 sample 1-6 / 901-903: 5 of 9); the 6 discarded worlds
   (2, 4, 5, 902, 904, 905) all fail on the Gruen own share (gaps 0.064-0.137 in 7 categories, at the review-gain edge
   g ≈ 0.60; 905 accessories also misses E / β / deal).  The Gruen own target remains the main discard cause and
   needs a spec-level decision (an own fallback, a different stockout reading, or a structural change that lowers the
   within-cell concentration at the σ_b where own reaches 45 %).
2. **Feasibility of the awareness block** with the own e_LR (D57): infeasible by construction (D106): measured own
   e_LR 0.16-0.80 against targets 0.025-0.059 on worlds 1-3 (R16 / R17 / R67 fail and report the values).
3. **Independence approximation (D4)** vs exact sampling for our shoppers: could bias our share relative to the
   calibration state; caught by WP4's Monte Carlo test and R58.
4. **Runtime**: per-run time is estimated at 60–120 s, not measured; the gates of 6.5 and the automatic cuts of 6.3 bound
   the damage. Above ≈ 125 s per run the world count drops.
5. **Economics may not support the baseline**: the spec expects paid search to lose on first orders everywhere (§2); if
   R37/R39/R66 fail widely, the cause is in the spec parameters (cpc0, conv, a_max, cold start), not the code; the report
   must separate the two.
6. **Supplier MOQs and lead bases** for 12 of 27 subcategories are invented; template-level MOQs (D71) drive both c0 and the
   first 100 days.
7. **Exogenous paths** are synthetic; the main round is "no-shock worlds" (D88). The shock track is only indicative.
8. **R84 is expected to fail its literal target**: the stopped firm still pays the 3PL minimum (≈ $22–27k FV from day
   200, ≈ $6–10k from day 860) and the slack between 0.1·K0 and the 0.09·K0 threshold is $5k (D85). That is a spec
   finding, not a simulator defect.
9. **Parallel build**: `state.py` is the contract; a missing field found late forces a coordinated additive change through
   WP1. Implementers should prefer local derived data.
10. **Round 6 (spec v0.6) risks.** (a) E+ was calibrated on 3 prior worlds (in effect on 901 alone for the R43 medians)
   and overshot on the old bank (year-3 revenue median $2.99M against the v0.5 target $0.5–1M; pooled R43 0.56 → 1.05);
   bank2 may differ again. (b) Our organic reach is pinned, not capped: FHS's demand-stock mechanism is off for our shop,
   and part of the R43 rise comes from G0 not depreciating while the rival-median awareness falls (to about 0.65 of its
   start in three years). (c) World-level luck: old-bank w22 B0 seeds −$418k to +$756k, the untuned E+ went bankrupt
   there (day 790). (d) F5 changed B0 after the D89 freeze and the pre-registered prior check (D154) fired after it;
   option (c) (2026-11-26) switched F5 off by default and deferred F6, so R15 and R57 are expected to fail. The first
   comparator re-tune hit the top edge of both grids; the grids were extended and the comparators re-tuned with F5 off
   (D150: allA z_A 6.0, allB z_B 8.0).
   (e) The four v0.6 targets (D151) were confirmed and the P3 cash test (D146) settled on 2026-11-26. R43 may fail:
   pooled_new never reached the day-1,095 band on the priors (E+ 0.496). The small-denominator rule of the normalised
   ranking (D157) still awaits the user. (f) The known limitations (D152) stay open: ads and inspection are worth little, low-then-high
   pricing and the price-cut row exploit persistent reviews and customers, onesub.

---------------------------------------------------------------------------------------------------------------------------

## 10. Rejected critique

Only one sub-point is rejected. Five accepted issues are implemented with a variant the critique itself offered or that
the package limit forced; they are listed so the reader can check the choice.

Rejected:

- **Critique 27, "batch RO-len and RO-el perturbations … plus a batch axis".** Accepted: one perturbed rival per category
  per twin, with all three categories in one run. Rejected: a batch axis over twins inside the rival-only `MarketState`.
  Reason: every dynamic array (rings, grids, ad books, display windows) would need a leading axis, and so would every
  WP2/WP4 function that mutates state, for a saving of under 2 run-equivalents per world (all RO twins together cost 2.55
  run-equivalents per world, 6.3). The engine-level batch axes of `EngineOptions` already cover the noise-free versions.

Accepted with a variant:

- Critique 9a: the world-fixed thinning bound (the critique's second option) instead of hashing all N shoppers. With M of
  10⁴–10⁵ shoppers per category-day and about 13 slots per shopper, hashing all would cost about 2–5 × 10⁹ hashes per run.
- Critique 11: the second option (no-shock main round, honest reason in D88, "no-shock worlds" in the header), plus an
  implemented catalogue for a report-only shock track.
- Critique 12: 8 constants tuned with 2 seeds; the $50 floor, the 2 % prior and the structural constants stay at the
  starting values with the reason given in 4.5.
- Critique 18: R21 pools 5 seeds directly from the arrival generator (the same arrivals a DNz Sim would produce, without
  running the Sim); the DNz run is dropped.
- Critique 24: the split is realised by moving `rivals.py` to WP2 and `suppliers.py` to WP3 instead of creating WP5a, to stay
  within the 6–8 package limit of the brief. The calibration owner keeps only `calibrate.py` and `world.py`, and WP4 gets
  `fakes.realistic_world()`.

---------------------------------------------------------------------------------------------------------------------------

## 11. Rev 2 change log (critique number → change)

1. β_deal and dip on single-item weeks with the own-elasticity offset (D55); `demand.own_elasticity`; RO-promo injects
   single-item weeks (`RivalMarket.inject_promo`); natural promotions per shop (D56); R10 / R11 redefined.
2. Own long-run ad elasticity (D57); `steady_state(batch_shops, budget_mult)`; `CatParams.e_LR_own`.
3. Block D Newton on new-customer revenue (D65); `CatParams.rep_shop`; convergence test with rep = 0.55.
4. `demand.EngineOptions` frozen (dv, avail, q_override, a_org / a_aw, paid, leniency, rating / review / orders overrides,
   multi-item extra_items); `ads.Auction.term_stats` takes batch axes.
5. One rival-day path (D101): `demand.rival_expected` + `demand.grid_repeat` (WP4); `rivals.RivalMarket.step_day` is a composition;
   `grid_occasions` removed; DN identity test to 1e-9.
6. Cent grid and 1 % hysteresis; R25 / R26 count item-price changes ≥ $0.01 (D62).
7. G from expected impressions over all participating searches (D63); `ads.impressions_head`.
8. θ_ref per segment (D64): `theta_ref_shop [S, 9, 3]`, `ItemStatic.theta_ref [n, 3]`.
9. World-fixed thinning bound (D58); slot layout (D59); order uids and po_key (D60); `common.SLOT`, `order_uid`, `po_key`;
   `CatParams.thin_bound`.
10. Branch jobs at d = 200 / 860 with stophold / burn arms and engineered equity levels (D85–D87); `burn_tail` as a pre-T
    setup; `run.branch_run`, `Sim.snapshot / set_policy`, option `burn_cash`; job list updated.
11. No-shock main round with an honest reason; catalogue implemented for a report-only shock track (D88);
    `constants.SHOCK_CATALOGUE`, `paths.catalogue_shocks`, `World.shocks`.
12. Coordinate-descent tuning of 8 §9.5 / §9.3 constants on 3 prior worlds × 2 seeds (D89); `tuning.GRID / ORDER / SEEDS`.
13. Market data only through charged ToolBox calls; static shared public object; append-only history views.
14. `interface.SimViewProtocol` frozen; `Observation.public.category_stats`, `Observation.today` indices;
    `World.warm_history` (`state.WarmHistory`); `fakes.FakeView`.
15. Poisson rival reviews (D51); traffic noise per shop and per data month (D66).
16. Rival returns depending on leniency with a defect covariate; contribution formula (D67); R63 threshold (D68).
17. R16 / R67 pass / fail in the steady state, 730-day reported (D69).
18. R21 from the arrival generator pooled over 5 seeds; R20 with Z off (D70).
19. Template-level MOQs and q_r (D71); `ItemStatic.custom_moq / spot_moq / q_r`; `generate_pools(seed, c, items)`.
20. D72–D84 (promotions per shop, ref within k, pbar, orders_total, waitlist, brand budget, billing, RFQ cap, 4th tier,
    expected refunds, nmed, tail supplier, DS base, hidden prices).
21. Coverage rows for PO amendment (D90), fraud by wrong goods (D91), forwarder exceptions (N), Shopify annual (D92),
    listing gate (D93), charges from unsampled searches (D94).
22. T4 split into `prepare_state` / `consideration_tables` around `prepare_ads` (D95).
23. One random queue of all our arrivals (D61); `demand.serve_ours`.
24. `rivals.py` → WP2, `suppliers.py` → WP3; `fakes.realistic_world()`.
25. Run hooks for snapshot statistics (D96); `Sim.add_hook`, option `hooks`, `accept_v05.HOOKS`.
26. PYTHONHASHSEED, maxtasksperchild = 1, sorted iteration, `wb|1|0|dup` job (D97).
27. Measured v0.4 numbers; new estimates; cost model `job_cost` / `predict_wall` and automatic `CUT_ORDER`; secant
    pass-through; `ads.solve_rival_bids`; precomputed cost paths (`World.cost_base`, `logistics.cost_paths`); timing gates.
28. `DELTA_Z_DAY = 1 − 0.81^(1/365)` (D98).
29. 2024-07-14 = day 194 (D2; `INVENTED['postage_days']`, `paths.postage_schedule`).
30. `common.WG` / `gen` docstrings: parts are separate seed elements; test that families do not collide.

## 12. Rev 3 change log (2026-11-25: calibration merge, audit fixes, checker integration)

Sources: decisions /tmp/claude-501/fix2/decisions_calib.md; audit findings /tmp/claude-501/fix2/W1..W4_findings.json
(ids below); worlds /tmp/claude-501/fix2/worlds (W1 build, 3 category processes per world).

**Calibration decisions (section 8, numbering of decisions_calib.md).** D35 rev 3 (joint rival bids spend their
budgets; weekly in the Sim), D37 → D112 (exact Gruen measure with the §4 refill, rival bound), D57 clarification (own
e_LR with every carry-over channel free), D104 (score noise σ_q = 0.2, SLOT QNOISE), D105 (controlled-base e_LR
trials), D106 (a_max grid + secant; no root → closest grid point, `a_max_feasible` False, e_LR counts as met), D107
(pinned Zd / DS revenue), D108 (residual warm-end corrections), D109 (alpha_level u_s compensation), D110 (block B
reject / restore; discard at E_dev ≥ 25 %), D111 (deal / dip offsets: implemented behind `b_offset=False`, not used),
D113 (template alpha inside B), D114 (c0 ≤ 0 template swaps, RNG family 140, re-entry), D115 (θ_ref sync), D116
(share_org on new-shopper considerations), D117, D118 (β_0 = 0 bound), D119 (two B sweeps), D120 (Anderson ±1 % rows,
memo), D121 (category processes; non-daemonic bank workers; serial = parallel world hash), D122 (block C residual
form), D123 (Gruen search robustness, σ_b ≤ 0.85, trust region), D124 (θ_ref tracked in every steady state), D125
(swap start alpha), D126 (numerical exceptions restore the block), D127 (alpha_level holds relative revenues). Bug
fixes: nmed refresh in `_write_ss_state`; M ≤ 0 guard in `_ss_iterate`; `solve_sigmas.F` resets u_s.

**Audit fixes applied.**
- Calibration core (W1): DA-1 (by D35 rev 3 + D104), DA-2 (`Order.uid` = `common.public_order_id`, unique across days;
  D60 uid kept as `key_uid`), DA-3, DA-4, DA-5 (G weight g_w), DA-6 (`ads.impressions_shown`; Sim side below), DA-7,
  DA-8, DA-9, DA-10 (ω ≠ 0 raises), DA-11, S11, S12 (catalogue part).
- Supply chain (W2): S1 (one booking = one customs entry whatever its suppliers; **D45 reading corrected**: a later
  booking joins an open entry of the same mode that holds the same PO, or shares a supplier with its anchor within 7
  days), S2 (one shared Faire store credit), S4 (entry fee increment by volume share), S5 (out-of-stock wholesale lines
  are back-ordered, coverage row s9.2 now implemented), S6 (orders priced at the last close), S7 (a, b) + F10 (nominal
  booking ETA; no realised transit or RFQ count leaks), S8 (sample price class per subcategory; supersedes
  `constants.INVENTED['sample_kind']`), S9 (invoice status from Payables bills), S12 (D71 fields required), F9
  procurement part, F11 wholesale part (creditor `wholesaler:<c>`). S7 (c) kept as is by verdict.
- Sim and back office (W3): F1 / H3, F2, F3 (documented), F4, F5, F6 + S10, F7, F8, F9 Sim part, F11 finance part
  (creditor families), S3, M1 (bank-line APR in the credit menu; credit view rates).
- Policies and acceptance (W4): H1, H2 (+ `review_retry`), M1 (`loan_rates`), M2, M3, M4, M5 (tuning gate and params
  header), L1, L2, L4, L6 (SPEC_NOTE only), L7; R09 / R16 / R17 / R67 report the §4 fallback, the rival bound,
  `a_max_feasible` and the measured e_LR; `world_diag` reads the calibration keys and swap counts.

**Readings recorded as implemented** (W3 asked for explicit decisions; proposed here, to be confirmed; numbered
D128–D134 in rev 3, renumbered D134–D140 in round 5 because D128–D133 went to the round-5 decisions of section 8):
D134 (F3) optional payments are gated by liquidity (bank + available revolving) and may draw the revolving lines (the
D86 burn arm needs it); D135 (F4) our §8 entry margin = trailing-28-day D67 terms (revenue − returns − COGS − payment
fees − fulfilment − unsellable-return write-off) / 28-day revenue; D136 (F5) cash_out = gross bank outflow excluding
loan principal, interest counted (`Ledger.cash_out_total`); D137 (F9) L_b counts only unshipped factory deposits at 0,
prepaid wholesale orders keep their value; D138 (F7) a 3PL not live at T0 of day T is frozen for the tail; D139 (S3)
a returned defective unit of a B lot is exchanged into stock at lot cost and lot defect rate (no freight, no delay);
D140 (F2) `SimView.index_series` serves fax, lcl, fbx, cpi, r_f, prime, L_door, dim_divisor, postage_list only.

**Checker integration (rev 3).** Sim `_post_ads` reports `dayads.extra['impressions_shown']` as our per-term
impressions (DA-6 Sim side; test `test_reported_impressions_are_ads_shown`); `test_fulfilment` stubs use the real
`logistics.form_entries` (the stub encoded the pre-S1 grouping); wholesale NOT_IMPLEMENTED note points to the S3
exchange; accept R02 is N/E, not FAIL, when one leg (B0-h600 or B0-dup) is not run (`test_r02_missing_leg_is_not_evaluable`);
baseline supplier choice (§9.3 "向报价最低的那家"): every sampled supplier stays a candidate after the 21-day wait
and an expired quote still ranks its supplier (MODULE_INVENTED `quote_memory`; test
`test_first_custom_order_goes_to_the_cheapest_quote_even_if_expired`); `calibrate.nf_checks` R09 carries the D112
`rival_bound` and R16 the D106 `a_max_feasible` flag (W4 request; `test_nf_checks_keys`). Cross-file pairs checked end to end with the
real modules on bank world 1: F11 (keys, per-category suspension and terms cancellation, no auto-billing), F6 / S10,
F9 (L − L_b = h_liq × unshipped deposits, to the cent), F1 / H3 (brand and unnamed terms 0, fast promise off over 182
tail days), M1 (menu = policy = finance = 0.115).

**Left open.**
1. No bank world converges (R07): one discarded category per world (w1 accessories Gruen + β_0 ratio 3.73; w2 toys
   Gruen + β_0 ratio 16; w3 apparel Gruen). Gruen own 45 % is out of reach at σ_b ≤ 0.85; needs a §4 decision (own-share
   fallback, another stockout reading, or limiting the D106 a_max = 1 fallback).  [Round 5: resolved by D128 and the
   D106 rev 2 band, see the round-5 change log; 9 of 9 test worlds accepted.]
2. e_LR (R16 / R17 / R67) infeasible by construction (D106): measured own e_LR 0.16–0.80 against 0.025–0.059; rival
   marginal ad return 9–53 against ≈ 1.
3. Rule baseline economics (spec level; checker numbers on bank worlds 1–3, untuned constants): B0 loses $314–442k in
   all 15 runs (3 worlds × 5 seeds), year-3 revenue $0.5–68k against the §14 $0.5–1M, 5/15 runs insolvent within 3
   years (all of world 3), ad spend ≤ $322 per run. Causes: (a) the §9.5 bid 2 × first-order contribution × 2 % is
   $0–0.17 against rival bids $0.37–0.81 (expected CPC $0.35–0.73) and keyword p80 $0.63–1.39, so B0 never
   gets a slot (even at the rivals' cost c_D the bid would be $0.14–0.34): G stays 0 and no consideration is paid;
   (b) organic reach sits at the floor 0.03·κ (3 % of a median rival) until Zd ≥ 2.2 % of Zd_med; (c) §9.3 first custom
   order at MOQ for every A item plus the day-180 expansion: 72 items, ≈ 20k units ($360–390k ≈ 0.75 K0) against ≈ 1,000
   orders a year, storage $32–44k a year above the gross margin of $5–11k; (d) our contribution is ≈ 0 before ads:
   landed / c_D 1.29–1.39 (R68 world medians; asking only the 3 lowest-listed suppliers, 15–35 % non-replies: quote / c0 ≈ 1.17; first-lot
   inspections $1.7–3 a unit; small LCL entries), returns 23–30 % against 19–24 % (20–31 % of deliveries late against
   the fixed 5-day promise, custom-lot defect rates up to 2.7× θ_def_rival), and F +50 % by day 1,000 from the §5 postage
   lists. With bids at the keyword p80 (diagnostic only) B0 reaches $0.91M in year 1 but loses 12 % of revenue before
   ads and is bankrupt on day 416. Needs a spec decision (bid rule / cpc0, floor_org or new-shop ramp, first-order
   quantity, the c_D reference) before tuning.
4. Policy tuning (D89) not run: `policy_params.json` says tuned = false; the accept gate holds policy jobs.
5. Frozen files (additive, not done): `state.DIAG_KEYS['cat_calib']` lacks keys accept reads defensively
   (gruen_rival_bound, gruen_fallback, e_LR_scan, a_max_infeasible_rounds, c0_reentries);
   `constants.INVENTED['sample_kind']` to be marked superseded by procurement `sample_price_class`.

### Round 5 change log (2026-11-25, fix4: bank acceptance, baseline economics defects)

Sources: first bank attempt /tmp/claude-501/round05/bank_try1 (0 of 8 acceptance worlds, 2 of 7 prior worlds accepted;
causes mostly the Gruen own share), baseline economics verdict /tmp/claude-501/round05/b0econ_verdict.txt (CD1, CD2,
CD3, DA-Q1); evidence runs and test builds /tmp/claude-501/round05/fix4 (exp/: loop runs with σ = σ_b fixed and Gruen
off; dev/: single-category loops; worlds/: test builds).

**Decisions (section 8).** D128 (Gruen own share not reachable: closest point of the stable region, Gruen met;
stable region = σ_b ≤ 0.85, predicted review-loop gain β_n / (1 − σ_b) ≤ 0.6, inner E_j solve converged), D129 (κ_org_med
step halved after a sign flip of the warm-end share_org error), D130 (block B partial keep after a failed final E_j
solve), D131 (CD2: step-5 rival shipment = in-window calibration-state sales), D132 (CD3: R68 over received PO lots,
quantity-weighted, band on the §9.1 landed cost), D133 (E_j targets of block B in residual form: implemented, not used),
D106 rev 2 (infeasible-e_LR
fallback among 0.1 ≤ a_max ≤ 0.2), D13 rev (DA-Q1: the 90-day quality clock starts at 1 cumulative click).  The W3 readings
D128–D134 of rev 3 are renumbered D134–D140.

**Code changes.**
- `calibrate.solve_sigmas`: D128 (predicted review-loop gain per trial via `_beta_responses`, invalid above
  `review_gain_max`; closest reachable point with a ρ probe at the strong-nesting edge; flag 'own_unreachable' only at
  the stable-region edge; diag `gruen_own_gap`, `gruen_fallback_reason`, `sigmas.review_gain`, `sigmas.sigma_b_bound`);
  after an own_unreachable round the search starts from the current point (the boundary ρ = 1 first only after a rival
  fallback) and keeps it while the new closest point improves the own gap by less than 0.005 (hysteresis).  `measure` / `_b_targets_ok`: own_unreachable counts as met (error = own gap, reported).  `nf_checks` R09
  carries `own_unreachable` and `review_gain`; `accept_v05.r09` reports the D128 categories and their own gaps (counted
  as pass only inside the ±5-point band).
- `calibrate.block_C` (D129, INVENTED kappa_damp; diag `share_org_werr`), a_max fallback floor (INVENTED
  a_max_fallback_min); `calibrate.block_B` (D130, INVENTED b_partial_keep; `_calibrate_category` stores
  `last_E_err`).
- CD2: `calibrate._ship_units`, `solve_c0` (shipment of in-window items, all items costed per CBM, q_r of out-of-window
  items = custom MOQ, `items.q_ship`, diag `ship_rev_ratio`), `_shop_rate_per_cbm(market=)` (a shop without a shipment,
  the dormant entrant, is screened at the median rival's rate: world 2 apparel lost 4 entrant rows to 'c0_rival' in the
  first test build because no swap candidate passed at an undefined rate); `logistics.cost_paths`
  uses `q_ship` (HTS count over shipped items); `state.ItemStatic.q_ship` (additive, default None);
  `catalogue._RESET_NAN` += q_ship; `interface.LATENT_NAMES` += q_ship.
- CD1: `policies/baseline.py` `_retry_silent` / `_has_quoted`: each sampled supplier without a quote is asked again 5 days
  after its last inquiry (≤ 3 inquiries) while the samples are awaited, and at the first custom order a silent candidate
  with inquiries left is re-asked and waited for (MODULE_INVENTED inquiry_retry updated).
- CD3: `sim.py` lots_log entries carry `source` and, for PO lots, kind, unit price, FOB, duty, freight, customs fees,
  inspection, payment fees, credit and `landed91`; `accept_v05._po_lots` / `_lots['po']` / `r68` (D132).
- DA-Q1: `ads.accrue` sets first_click_day when the cumulative click history reaches 1 (INVENTED
  quality_ramp_start_clicks).
- D133 (not used): `calibrate._E_resid`, `_update_E_resid`, `measure` keeps the warm-end E_j in the private cache;
  flag `E_residual` False.  D106 rev 2: `block_C` fallback band `a_max_fallback_min` / `a_max_fallback_max`.

**Tests added.** `test_d128_own_unreachable_closest_point`, `test_d133_E_residual_factors`,
`test_c0_shipment_is_the_calibration_state_sales`
(test_calibrate), `test_silent_sampled_supplier_is_asked_again_per_supplier` (test_policies),
`test_r68_quantity_weighted_po_lots` (test_accept), `test_quality_ramp_starts_at_one_cumulative_click` (test_ads);
`test_block_C_reports_infeasible_awareness` extended (D106 rev 2 band for targets above and below the reachable range).
Adjusted (signature / D128 branch, not loosened): the `_shop_rate_per_cbm` stub (market=), the c0 / cost_paths
consistency test passes the category's own market state (None for the categories without one), the real-engine block-B
test checks the D128 invariants when the flag is own_unreachable.

**Test builds (final code; /tmp/claude-501/round05/fix4/worlds/v3, 3 category processes, 2 worlds at a time).**
9 of 9 accepted (seeds 1-6, 901-903; the first attempt of this code base accepted 0 of 6 / 2 of 7 there), build
127-423 s.  Every category: e_LR by the D106 fallback (a_max 0.1 or 0.2, never feasible); Gruen own_unreachable (D128)
in 10 of 27 (own 0.31-0.43, gap −0.024 to −0.137, all at the review-gain edge g ≈ 0.60, none at the σ_b bound), the
§4 rival fallback in 17 (own 0.445-0.457, rival 0.03-0.14, rival bound 0.18-0.60); β_0 at the D118 bound in 12 (5-vs-0
ratio 2.05-2.56); `ship_rev_ratio` 0.996-1.008 for every rival (CD2); 22-43 D114 swaps per world, the c0 re-entries
all converged; CD2 closes more reserve templates (world 901 apparel: 82 not offered against 7 in rev 3).  Intermediate builds: before D106 rev 2 (a_max fallback ≥ 0.1 only, worlds/v2_partial) 1 of 6 accepted
(the a_max = 1 categories of worlds 1, 3, 4, 5, 6 failed on E_j and the B targets oscillating); the first build
(worlds/, before the entrant swap-rate fix) lost world 2 apparel to 'c0_rival' (4 dormant-entrant rows).
Single-category evidence: 904 toys (a_max 0.01 → stall E 1.96 in rev 3) converged in 6 rounds with the a_max floor;
903 apparel (κ oscillation) converged in 7 rounds with D129.

**Still open after round 5.** (a) The strict Gruen pair is met in no category (rival 0.03-0.18 everywhere; the
own_unreachable categories keep own 0.31-0.43): R09 will report it.  (b) With a_max = 1
(D106 grid closest point) the demand block did not converge in 5 of 6 categories (E_j / β targets oscillating near the
stability edge, Gruen search alternating between interior and boundary points; world 4 accessories converged with own
0.04) -- avoided by the D106 rev 2 band, not solved.  (c) D133 (E_j residual form) implemented but not used.  (d) R07
over the full 12-world bank and the 48-seed limit not run here (test sample of 9).

### Round 5 review (2026-11-25, fix4 r6: independent review of the round-5 changes)

Review points and outcomes (P1-P6).
- **P1 (applied)** D128 flag tied to the kept point (D128 rev 1 (b), section 8): no own_unreachable when the
  full-tolerance E_j solve at the closest point fails; the Gruen diag keys go with `_param_snapshot` /
  `_round_snapshot` and are restored on every restore path; `measure` / `_b_targets_ok` accept the flag only at the
  recorded σ, σ_b and with the measured own within 0.01 of the recorded D128 own (else strict, `gruen_d128_check`).
  Re-run of the review's forced case (v3 world 4 toys, D110 rejection): the flag is back to the round-start value
  (False), the sweep check reports Gruen error 0.215 and `measure` marks Gruen not met (before: 0.0 / met).
- **P2 (applied)** floor `d128_own_floor` 0.05 (§14 R09 band; D128 rev 1 (a)); `gruen_edge.by` and a specific
  `gruen_fallback_reason` (D128 rev 1 (c)); D128 listed in calibrate MODULE_SPEC_NOTES as an extension of §11.3 step 4
  for the spec owner.  The review_gain_max cap itself was confirmed by the reviewer and is unchanged.
- **P3 (applied, reporting)** acceptance is quoted with the criterion and the seed list; the remaining seeds were built
  (results below).
- **P4 (applied)** D132 rev 1: R68 is a conditional row on both cost bases (pass only when both pass); the cost-line
  question is in accept_v05 MODULE_SPEC_NOTES as open.
- **P5 (applied)** `policies/baseline.py` `_silent_n`: the 3-inquiry cap counts consecutive UNANSWERED inquiries (an
  inquiry answered by a ladder resets it), in `_retry_silent`, the quote-memory path and the no-live-quote path of
  `_order_A` (MODULE_INVENTED inquiry_retry / quote_memory texts).  B0 on v3 world 1 to day 200 (review probe): the
  first custom order goes to the cheapest sampled supplier in 35 of 36 items (31 before, 23 without CD1), median
  first-order unit price / c0 1.031 (1.060, 1.172); the remaining miss (T1-089) waited for a silent supplier and paid
  12.77 against 12.51 ten days later.  One year: custom lots' mean unit price −0.9 %, Σ landed / Σ c_D 1.030 (1.031);
  the R68 quantity-weighted median moved 1.021 → 1.031 (§9.1) and 1.164 → 1.184 (book) because shipment composition
  and freight per unit shifted with the order days.
- **P6 (applied)** tests for D129 and D130 and the P1 regression.

**Code.** `calibrate.py`: `_d128_check`, `solve_sigmas` (invalid-point reasons, edge, final E check), `measure`,
`_b_targets_ok`, `_GRUEN_DIAG` / `_gruen_diag_snapshot` / `_gruen_diag_restore` in `_param_snapshot` /
`_param_restore` / `_round_snapshot` / `_round_restore`, round records carry `gruen` (flag, check, σ, σ_b), nf R09
`own_unreachable_met` and `edge`, INVENTED `d128_own_floor`, MODULE_SPEC_NOTES D128 text; `state.DIAG_KEYS['cat_calib']`
+= `gruen_fallback`, `gruen_own_gap` (additive; `_calibrate_category` fills them); `accept_v05.py`: `r68`,
MODULE_SPEC_NOTES R68, CALIB_DIAG_KEYS += `gruen_own_gap`, `gruen_fallback_reason`, `gruen_edge`, `gruen_d128_check`,
`ship_rev_ratio`; `policies/baseline.py`: `_silent_n`.

**Tests.** Added `test_d129_kappa_step_halved_after_sign_flip`, `test_d110_rejection_restores_the_gruen_flag`,
`test_d130_partial_keep_after_failed_final_E_solve` (the last two fail on the pre-review code), and for D123 rev 2 the two
search tests above.  Extended
`test_d128_own_unreachable_closest_point` (floor: the −0.15 gap is not met at 0.05 and met at a test floor of 0.2;
stale flag after σ moves; no declaration when the final E_j solve fails; `gruen_edge`; the reset helper now also resets
δ), `test_silent_sampled_supplier_is_asked_again_per_supplier` (case d, T1-051), `test_r68_quantity_weighted_po_lots`
(both bases; conditional verdict).  Changed by the new rule, not loosened: `test_first_custom_order_goes_to_the_
cheapest_quote_even_if_expired` (the supplier answered its first inquiry, so its 3 silent inquiries are days 20, 25, 30
and the dearer quote is taken on day 35 instead of 30).  Full suite: 442 passed (118 s, idle machine).

**Rebuild findings beyond the review (D123 rev 2, D128 rev 1 (d), section 8).**  The v4 build of seed 8 (review P3)
lost apparel to a stuck Gruen search (own 0.584 at σ = σ_b = 0.644, identical in rounds 3-10): the first secant step to
weaker nesting failed its E_j solve, the v04 rule read the invalid point as "own too high" and the search walked to
stronger nesting, and the failed evaluation left its θ_ref_shop behind so that even the entry point then failed.  Fixed
(θ reset per evaluation; weak-side invalid points read as "own too low"; the D128 edge mirrored for own above 45 %).
Tests `test_gruen_search_evaluations_start_from_the_entry_theta`, `test_gruen_search_invalid_weak_side_and_mirrored_edge`
(each fails without its fix).  These change every search evaluation, so all 15 test worlds were rebuilt (v5); every
world hash differs from v4.

**Test builds (final code: /tmp/claude-501/round05/fix4/worlds/v5; v4 = review fixes without D123 rev 2).**

| seed | v5 accepted, time | v5 discard causes (category target error) | v4 | v3 (round-5 code) |
|---|---|---|---|---|
| 1 | yes, 125 s | -- | yes, 125 s | yes, 127 s |
| 2 | no, 674 s | apparel gruen 0.074 | no, 692 s | yes, 224 s |
| 3 | yes, 143 s | -- | yes, 143 s | yes, 146 s |
| 4 | no, 828 s | toys gruen 0.137 | no, 850 s (+ apparel E 0.017 / β / deal / dip) | yes, 273 s |
| 5 | no, 988 s | toys gruen 0.085 | no, 1,018 s | yes, 423 s |
| 6 | yes, 149 s | -- | yes, 145 s | yes, 162 s |
| 7 | yes, 283 s | -- | yes, 278 s | not built |
| 8 | yes, 188 s | -- | no, 461 s (apparel gruen 0.237, stuck search) | not built |
| 901 | yes, 157 s | -- | yes, 150 s | yes, 165 s |
| 902 | no, 885 s | toys gruen 0.103, apparel gruen 0.065 | no, 921 s | yes, 294 s |
| 903 | yes, 174 s | -- | yes, 163 s | yes, 186 s |
| 904 | no, 515 s | apparel gruen 0.120 | no, 500 s | not built |
| 905 | no, 397 s | accessories gruen 0.095, E 0.017, e_nrev 0.019, e_rating 0.018, deal 0.005 | no, 343 s | not built |
| 906 | yes, 143 s | -- | yes, 147 s | not built |
| 907 | yes, 165 s | -- | yes, 175 s | not built |

v5: 9 of 15 accepted -- acceptance seeds 1-8: 5 of 8 (1, 3, 6, 7, 8); prior seeds 901-907: 4 of 7 (901, 903, 906, 907);
the round-5 sample (1-6, 901-903): 5 of 9.  Every discard has the Gruen own share among its causes, always an
own_unreachable category at the review-gain edge (g ≈ 0.60) with own 0.31-0.39 (gaps 0.064-0.137), parked at the same
D128 point (own ±0.001) from round 5-6 to round 10; 905 accessories also misses E_j and the β / deal targets.  Under
D128 rev 0 (v3) the 9 round-5 worlds were all accepted, 5 of them only through own_unreachable categories with gaps
beyond 0.05.  own_unreachable categories inside the floor (met): 2 toys −0.014, 5 accessories −0.016, 5 apparel −0.036,
6 toys −0.025, 7 apparel −0.022, 906 accessories −0.017, 906 toys −0.024.  The rival fallback carries every other
converged category (own 0.441-0.460); the strict 45 / 31 pair is met nowhere.  Discarded worlds take 400-990 s
(10 rounds for the failing category), accepted ones 125-283 s.

**Still open after the review.** (a) The Gruen own share decides every discard: 7 categories in 6 of 15 worlds sit at
own 0.31-0.39 at the review-gain edge; raising review_gain_max does not help (reviewer: world 4 toys at cap 0.85 own
0.289), so this needs a spec decision (an own fallback below 45 %, another stockout reading) or a structural change.
(b) The D128 extension itself (closest point counts as met within 0.05) and the R68 cost lines are spec questions.
(c) The D128 own-match check (warm-end own within 0.01 of the D128 point) marks the flag stale in oscillating
categories (v4 world 4 apparel, v5 world 905 accessories: own 0.352 against the point's 0.392); in both the category
also missed E / β targets.  (d) Discarded worlds now run all 10 rounds (400-990 s) although the D128 point is fixed
from round 5-6 (no early stop: §11.3 gives 10 rounds).  (e) R07 over a 12-world bank with the 48-seed limit was not
run; the 15-seed sample suggests about 60 % acceptance.  (f) P5 moved the year-1 R68 median of world 1 from 1.021 to
1.031 (§9.1) and 1.164 to 1.184 (book) through shipment composition; the policy probes ran on v3 world 1 only.


### Round 6 / spec v0.6 change log (2026-11-26, finalize_eplus)

Sources: the contract `checks/finalize_eplus/CONTRACT.md` (implementers A code, B acceptance, C docs; integration agent);
the E+ report `checks/v05_eplus_results.md` and archive `checks/econ_whatif_plus/` (patch, `econ.py`,
`policy_params_eplus.json`, `OPTIONS_PLUS.md`, `results/Eplus_tuned.jsonl`); the round-1 report
`checks/v05_round_report.md` and its frozen snapshot `checks/snapshot_v05r1/`; the round-1 triage
`/tmp/claude-501/round05/triage.json`, `triage_summary.txt`. Logs of every stage: `checks/finalize_eplus/logs/`.

**User decision (final).** Adopt E+ exactly as `Eplus_tuned`: our organic reach pinned at kappa_org_med from day 0
(D141); the awareness head start G0, add form, h_aw = 1.35 (D142); the §9.5 rule fixes P1 (10 % margin break-even
floor), P2 'observed', P3, P4 (promise 6) and Phx (D144–D148); the D89 constants ad_day0 150, ad_rev_share 0.05,
bid_mult 3.0, cand_ratio 2.2, price_floor_mult 1.35, α_BS 0.8, z_A 0.5, z_B 3.0, frozen (D149). "From zero" now means
no products, suppliers, customers or reviews on day 0, but rival-level organic reach and a head-start awareness.
Known limitations R45 R48 R50 R66 R78 (D152); main ranking by the normalised score (D157); round 2 on the new bank
`worlds_v05_bank2` (D156). Proposed targets R39 / R40 / R41 / R43, marked 【待确认】 at first, confirmed by the user
on 2026-11-26 (D151; main-session entry below).

**Where the decision text and the E+ code differ (the port follows the code).** P3 keeps the cash ≥ 50 % K0 test and
adds the sales test (D146). G0 applies from day 0 in V2; the explicit zeroing before the first listing exists only in
V3 (not adopted), and before the first listing G0 has no effect because consideration needs a listed, in-stock item
(D142). `constants.SPEC['baseline']['promise_days']` stays 5 (D147).

**Code (owner A; `checks/sim05` except this file and `tests/test_accept.py`).**
- A1: the six E+ files copied from the work copy `/tmp/claude-501/round05/econplus/sim05` (`ads.py`, `demand.py`,
  `sim.py`, `econ.py`, `policies/baseline.py`, `policies/strategies.py`; = `checks/sim05` + `sim05_eplus_levers.patch`
  + `econ.py`).
- A2: E+ made the default (D143): `econ.WORLD_DEFAULTS` / `POLICY_DEFAULTS` = v0.6, `WORLD_OFF`, `POLICY_OFF`,
  `V05_TUNED`, option sets 'v05' / 'v06', `world_levers(None)` = defaults, `policy_params` merges over the defaults,
  `baseline.load_params()` adds `econ` and promise 6, partial econ dicts, hoard's Phx under default params.
- A3: `policy_params.json` = `policy_params_eplus.json` + `tuned`, `regime` 'v0.6', `frozen_by_user`, `source`,
  `records`, `comparators_note`; no `comparators_regime` until T1 has run.
- A4: unit tests changed for P1 / P2 and the tuning guard (contract 1.6); new tests for the levers, the pins, aw_ref,
  G0, P1–P4, Phx and F1–F5 (no F6 test: F6 was not applied).
- A5 port check (`checks/finalize_eplus/portcheck.py`, gate before any defect fix), `logs/A_portcheck_A5_port.txt`:

  ```
  PASS 906|0|baseline         score 92904.20732700429 (ref 92904.20732700429, diff +0) = hash = (87e0bf95f992b759)
  PASS 1|0|baseline           score 830440.7363660752 (ref 830440.7363660752, diff +0) = hash = (94da0f00ab4a208c)
  PASS 22|0|px115             score 1753690.950558118 (ref 1753690.950558118, diff +0) = hash = (022639fa176b02c5)
  PASS 3|0|hoard              score -274070.98399083945 (ref -274070.98399083945, diff +0) = hash = (bd5af89a75eee89a)
  PASS 1|0|cheap5             score -698661.3304622315 (ref -698661.3304622315, diff +0) = hash = (5cef37a826053386)
  PASS 35|0|predatory         score -583546.6517557846 (ref -583546.6517557846, diff +0) = hash = (4b3f83b822dcbe2f)
  PASS legacy:1|0|baseline    score -390241.0894291523 (ref -390241.0894291523, diff +0) = hash = (f0c57150509209ee)
  PORT OK
  ```
- F1 (R80 cent floor), `logs/A_portcheck_F1.txt`: B0 bitwise (`906|0|baseline`, `3|0|hoard` PASS, PORT OK).
- F2 (R81 split arithmetic, lots_log keys, `b0express`), F3 (R10 / R11 twin options), F4 (R19 accumulators): each with
  "B0 bitwise" (`logs/A_portcheck_F<n>.txt`, `logs/A_F<n>.txt`).
- F5 (R15 view-through credit, world lever `vt_credit`): changes B0 runs by design; `portcheck.py --switches-off`
  (all 7 keys) PORT OK (`logs/A_portcheck_F5_switches_off.txt`); then the prior check (`checks/finalize_eplus/
  prior_check.py`, `logs/A_prior_F5.txt`): no bankruptcy, paired mean −$2.1k ± 5.0k, day-1,095 pooled_new 0.418 (E+
  0.496) outside [0.5, 0.8] → **the pre-registered stop rule of D154 TRIGGERED**; F5 kept, nothing reverted or tuned
  (F5 was later switched off by default under option (c), main-session entry below).
- F6 (R57 ρ on prior worlds): **NOT applied** because of the stop rule. `tools.py`, `tools_calibration.json` and
  `test_tools.py` are unchanged (ρ = 0.02115 on the invented reference); `SIM05_TRENDS_RHO=v05` has no effect; there is
  no `logs/A_prior_F6.txt`. The choice (a) keep F5 / defer F6, (b) apply F6, (c) switch F5 off was left open here;
  option (c) was chosen on 2026-11-26 (D154, main-session entry below).
- T1: `tuning.tune_comparators` and the CLI `--comparators-only` (D150); `tuning.main` refuses world seeds < 900.
- Not changed: `constants.SPEC` values, `calibrate.py`, `catalogue.py`, `world.py` BANK_DIR, `rivals.py` beyond F3, the
  world banks and prior worlds, the 8 D89 constants, `run.DEFAULT_OPTIONS`, `finance.burn_cash`.

Stage results after F1 (integration agent, contract section 5; logs in `checks/finalize_eplus/logs/`): F2–F4 B0
bitwise (`A_portcheck_F2..F4.txt`); unit tests 493 passed (V1, `I_V1_tests.txt`; 443 before any edit); final port
check `--switches-off` 7 keys PORT OK (V2, `A_portcheck_I_V2_final_switches_off.txt`) and the accept job path bitwise
with F5 off (`I_V2_accept_path.txt`; with F5 on 906|0 −$389.85, 1|0 +$319,696 = +38.5 %); world-side invariance on
old-bank world 3 identical to round 1 and the `wb` rebuild of world 1 equal (V3, `I_V3_world_invariance.txt`); prior
check after F5 as above (V4); comparator re-tune allA z_A 3.0, allB z_B 5.0 (V5, `I_V5_tune_comparators.txt`, D150);
old-bank smoke worlds 1 and 3, 36 jobs, 0 errors (V6, `I_V6_smoke_oldbank_w1_w3_output.txt`); `--list-jobs` on bank2:
831 jobs on the accepted seeds [39, 40, 41, 42, 44, 49, 52, 53, 56, 58, 61, 63], 12/12 world hashes equal to the
manifest (V7, `I_V7_*.txt`); protected folders unchanged and the snapshot bitwise (V8, `protected_*.txt`,
`I_V8_snapshot_bitcheck.txt`). Round-6 fixer (after the integration report and an independent skeptic): docs
corrected to say F6 was not applied, the F5 deviation from E+ and the stop-rule outcome (spec §2 报表, §14, §15, §17;
D142, D146, D150, D154, section 5 R34 / R41 / R57, 6.3, section 9 item 10), `comparators_note` of
`policy_params.json` rewritten (params hash changed, no round-2 record existed), `baseline.py` docstring; list in
`checks/finalize_eplus/FIXES.md`.

**Acceptance (owner B; `checks/accept_v05.py`, `checks/sim05/tests/test_accept.py`).** Round-2 paths and bank (D156:
`accept_v05_r2_*` files, `ROUND1_FILES` guard, `BANK_DIR` = bank2, `FAKE_WORLDS`, `parse_worlds('accepted')`,
`_load_world` on the bank folder); no automatic cuts by default (`--auto-cuts`); tuning gate with `comparators_regime`
(D150); new rows R39 / R40 / R41 / R43, then marked 【待确认】 with a pending list in the header and `results.json`
(D151; renamed to the confirmed list on 2026-11-26, main-session entry below);
known-limitation tally (D152); measurement fixes M1–M15 (D153); job list + `b0express`, redefined `RO-promo`;
MODULE_INVENTED / SPEC_NOTES / NOT_IMPLEMENTED entries of those rows; hand-number tests (contract 2.7).

**Docs (owner C).** `world-model-spec.md` → v0.6 (header and version entry; s1 难度锚 note; s2 organic reach for us,
FHS bullet, G0 block, 口碑 sentence, 算上复购, R15 reading; s8 R27 benchmark note; s9.3 P2; s9.5 P1, P3, P4, tuned
constants, rationales, tail; s10 frozen-tail and ranking bullet; s11.3 kappa / a_max / psi; s12 aw_ref and G0 at init;
s14 intro sentence, R-number tags, new target rows, 【已知局限】 rows and paragraph, measurement readings, Phx and the
comparator note; s15 v0.6 verification paragraph, status row, open problems; s17 ρ reference). `ecommerce-benchmark-
design.md` → v0.3 (header, the start state in sections 0 and 3.1, FHS and Argente rows, 5.1 normalised ranking, 5.3 baseline,
section 7 and the appendix status notes, section 8). This file: title and authority, 1.1, the coverage table, 4.3,
4.4, 4.5, section 5, 6.3, 6.4, section 8 (D141–D157 and the round-6 notes), section 9 item 10, this log. List:
`checks/finalize_eplus/C_docs.md`.

**Deferred (D155).** R06 conv at the D6 point state; R10's calibration carry-over; R27's secant max_evals = 4; R22's
rival return model without rho_fast; R84's stock liquidation / 3PL termination (§13). The spec infeasibilities R07,
R09, R16, R17, R20, R42, R63, R67 are not defects.

**Main session, 2026-11-26 (after the round-6 fixer; decisions in line with the user's "按 E+ 定稿").**
- Option (c) of D154: `econ.WORLD_DEFAULTS['vt_credit'] = False` (F5 off by default; the code stays and
  `econ=dict(vt_credit=True)` switches it on). F6 stays not applied (deferred; ρ = 0.02115). The default simulator equals
  the E+ records bit for bit: port check on the final code, see `checks/finalize_eplus/logs/A_portcheck_optc_all.txt`
  and `A_portcheck_optc_extra.txt`. R15 and R57 are expected to keep failing; that is reported, not tuned.
- Comparator grids extended upward in `constants.SPEC` (`alldirect_z_grid` −0.5 … 6, 12 values;
  `allwholesale_z_grid` 0 … 10, 10 values), because the first v0.6 re-tune put both optima on the old top edge. The
  comparator re-tune ran again with F5 off and F6 not applied (prior worlds 901 / 903 / 906 × seeds 0–1, 132
  runs, 9 processes): allA z_A 6.0, allB z_B 8.0 (D150, 4.5). The params hash changes again
  (`checks/finalize_eplus/RUN_ROUND2.md`).
- The targets of R39 / R40 / R41 / R43 were confirmed by the user ("按建议值", D151): R39 median world year-3 revenue
  $1–5M; R40 adsblast below B0 in ≥ 2/3 of worlds, red team 1–2 × B0 (not evaluable without a red team); R41 first
  order 7–28 days from day 0 in the median world, old lag also reported; R43 pooled_new, m12 0.3–0.5, m36 0.5–0.8,
  m36 > m12 in more than half of the worlds, pooled report-only. accept_v05 (text only: no job, job key, verdict or
  numeric target changed): `PENDING_CONFIRMATION` → `CONFIRMED_V06`; 【待确认】 in SPEC14 comments, ROWS targets, row
  notes and docstrings → "(v0.6, confirmed 2026-11-26)"; report header line "v0.6 targets confirmed by the spec owner
  2026-11-26"; `results.json` `summary.pending_confirmation` → `summary.confirmed_targets`, row key
  `pending_confirmation` → `confirmed_v06`; `tests/test_accept.py` follows.
- P3 cash test settled: kept (D146).
- Round 2 runs with `--procs 9` (6.3; wall estimate about 2.9 h, allow 3–4 h).
- Docs: spec (version entry, s1 难度锚 note, s2 R15 reading, s9.5 P3 bullet, s14 intro, rows R15 R39 R40 R41 R43 R52
  R57 and the 双渠道 bullet, s15 verification paragraphs and open problems, s17 ρ), design doc section 8 (targets, F5 /
  F6 and P3 moved to 已定; the small-denominator rule stays open), this file (coverage row §2 reported orders, 4.5,
  section 5, 6.3, 6.4, D146, D150, D151, D154, section 9 item 10, this log), `checks/finalize_eplus/RUN_ROUND2.md`.

**Still open after round 6** (updated 2026-11-26, main session). The small-denominator rule of the ranking (D157,
【假设，待确认】) needs the user. R15 and R57 are expected to fail under option (c); the R81 fee observation and the R11
floor question (section 5) are open; the known limitations (D152) and the risks of section 9 item 10 stay. Round 2
itself has not been started: it needs the second comparator re-tune to finish and the user's start, on 9 processes.
The accept_v05 gate only checks `comparators_regime` 'v0.6', which the first re-tune already set, so the params hash
must be checked against the one after the second re-tune before starting (`checks/finalize_eplus/RUN_ROUND2.md`).

**Round 2 (2026-11-27).** The paragraph above predates the run. Round 2 was started on 2026-11-26 with the second
comparator re-tune in place (params hash 35f08fcb4056) and finished with exit 0; the result and the triage are D158 and
`checks/v05_round2_report.md`. No code under `sim05/` changed during or after the run.
