"""sim05.fakes -- a small hand-made world with the full state.py shapes, for unit tests before the real producers exist
(architect; WORKING code).  Numbers are plausible, NOT calibrated: never use a fake world for acceptance numbers.

    from sim05.fakes import tiny_world
    w = tiny_world()          # 3 categories x (2 rivals + 1 entrant), 6 items per rival over subcategories 0-2,
                              # 6 offered reserve templates per category with 3 suppliers each, warm MarketState
    w = realistic_world()     # rev 2 (critique 24): realistic sizes for timing gates -- 6 rivals x 40 items over all 9
                              # subcategories, 540 reserve templates per category, M ~ 30,000 shoppers / day
    v = FakeView(w, t=0)      # interface.SimViewProtocol on a fake world (WP6 tool / policy tests)
"""
import math

import numpy as np

from . import common as C
from .constants import CATS, SPEC, INVENTED, W_DEM
from . import state as S


def _terms(c, public_ids):
    return [('head', s) for s in C.SUBS_OF[c]] + [('brand', p) for p in public_ids]


def tiny_world(seed=0, n_rivals=2, items_per_rival=6, n_reserve=6, n_subs=3, M=2000.0):
    rng = np.random.default_rng([seed, 4242])
    zones = np.array(INVENTED['zone_by_region'])
    w_reg = np.array(SPEC['w_region'])
    cats = {}
    warm = {}
    warm_hist = {}
    cost_base = {}
    for ci, c in enumerate(CATS):
        subs = C.SUBS_OF[c]
        R = n_rivals
        Sn = 1 + R + 1
        n = R * items_per_rival + n_reserve
        it = S.ItemStatic.alloc(n)
        owner = np.r_[np.repeat(np.arange(1, R + 1), items_per_rival), np.full(n_reserve, -1)]
        sub = np.r_[np.arange(R * items_per_rival) % n_subs, np.arange(n_reserve) % n_subs].astype(np.int8)
        used = {s: 0 for s in subs}
        ret = SPEC['return_rate'][c]
        keep = 1 - ret - SPEC['pay_pct']
        den = 1 - ret + ret * SPEC['u_nr']
        for j in range(n):
            code = subs[int(sub[j])]
            tpl = C.TEMPLATES[code][used[code]]
            used[code] += 1
            it.tid[j] = tpl['tid']
            it.name[j] = tpl['base_name']
            it.hts[j] = tpl['hts']
            it.child_test[j] = INVENTED['child_test'].get(code, '')
        it.sub[:] = sub
        it.owner[:] = owner
        it.duty0[:] = [C.TEMPLATE_BY_ID[t]['duty_2023'] for t in it.tid]
        it.two_channel[:] = [C.SUBCATS[subs[k]]['channel'] == 'AB' for k in sub]
        it.case_pack[:] = [C.TEMPLATE_BY_ID[t]['case_pack'] for t in it.tid]
        it.textile[:] = [subs[k] in INVENTED['textile_subs'] for k in sub]
        lo, hi = C.band(c)
        it.p_ref[:] = np.round(np.exp(rng.uniform(math.log(lo), math.log(min(hi, 3 * lo)), n)), 2)
        it.weight_lb[:] = rng.uniform(0.3, 2.0, n)
        dens = rng.uniform(5.0, 15.0, n)
        it.vol_in3[:] = it.weight_lb / dens * 1728.0
        it.bill_lb[:] = C.billable_lb(it.weight_lb, it.vol_in3, SPEC['dim_divisor_2023'])
        post = C.postage(it.weight_lb, it.vol_in3, zones, '2023-07-09', SPEC['dim_divisor_2023'])
        it.post_by_region[:] = post
        it.ship_ref[:] = np.round(post @ w_reg, 2)
        it.P_ref[:] = it.p_ref + it.ship_ref
        sv = SPEC['threepl_survey']
        it.F[:] = sv['pick_order'] + sv['pick_item'] + SPEC['pay_fix'] + it.ship_ref * (1 + ret)
        it.L[:] = 4.0 * np.exp(rng.normal(0, 0.15, n))
        it.m[:] = np.maximum((keep * it.P_ref * (1 - 1 / it.L) - it.F) / den, 0.15 * it.p_ref)
        it.gm[:] = 1 - it.m / it.p_ref
        it.E[:] = np.maximum(1.5, it.L * np.exp(rng.normal(0, 0.15, n)))
        it.alpha[:] = it.E * 1.3
        it.zeta[:] = rng.normal(0, SPEC['sd_zeta'], n)
        it.delta[:] = -4.0 + it.zeta
        it.quality[:] = INVENTED['quality_scale'] * it.zeta / SPEC['sd_zeta']
        it.q_rev[:] = 0.02 * np.exp(rng.normal(0, 0.3, n))
        it.units_ref[:] = rng.uniform(0.5, 3.0, n)
        it.theta_ref[:] = 0.3
        it.custom_moq[:] = 100
        it.spot_moq[:] = 10
        it.q_r[:] = np.maximum(it.custom_moq, 30 * it.units_ref)
        it.W0[:] = np.where(it.two_channel, it.m * 1.35, np.nan)
        it.c0[:] = it.m / (1 + it.duty0) * 0.8
        it.offered[:] = owner == -1
        it.list_rank[:] = np.arange(n)
        it.A_years[:] = np.where(owner > 0, rng.uniform(1, 3, n), np.nan)
        it.size_word[:] = ['Medium'] * n

        sh = S.ShopStatic.alloc(Sn, R)
        sh.public_id[:] = ['us'] + ['%s-r%d' % (c, s) for s in range(1, R + 1)] + ['%s-e1' % c]
        sh.Rev_target[1:] = rng.uniform(4e5, 2e6, Sn - 1)
        sh.u_s[1:] = rng.normal(0, 0.3, Sn - 1)
        sh.algo[1:] = rng.random(Sn - 1) < 0.5
        sh.hazard[:] = 1 / 180.0
        sh.b_s[:] = 0.4
        sh.tau_s[:] = 3
        sh.promo_p[:] = 0.07
        sh.leniency[:] = np.r_[0.5, rng.uniform(0.3, 0.8, Sn - 1)]
        sh.age_years[:] = np.r_[0.0, rng.uniform(2, 8, Sn - 1)]
        sh.q_rev_sc[:] = 0.02
        sh.promise_days[:] = np.r_[5, rng.integers(4, 9, Sn - 1)]
        sh.ontime[:] = np.r_[1.0, np.full(Sn - 1, INVENTED['rival_ontime'])]
        sh.late_mean[:] = np.r_[0.0, np.full(Sn - 1, INVENTED['rival_late_mean'])]
        sh.rho_cp[:] = 0.5
        sh.rho_a[:] = 0.5
        for s in range(1, R + 1):
            sh.sub_counts[s] = np.bincount(sub[owner == s], minlength=S.NSUB)

        mi = np.array(INVENTED['month_index'][c], float)
        par = S.CatParams(M=float(M), conv=0.02, d_level=-4.0, sigma=0.5, sigma_b=0.7, beta_r=1.0, beta_n=0.3, beta_0=0.5,
                          beta_deal=0.5, lambda_loss=1.0, beta_len=0.1, beta_d=0.01, rho0=-1.5, rho_pol=0.3, a_rate=4.4,
                          bg_r=SPEC['bgnbd']['r'], bg_a=SPEC['bgnbd']['a'], bg_b=SPEC['bgnbd']['b'],
                          lapse_daily=math.log(2) / (365 * 2.0), theta_ref_shop=np.full((Sn, S.NSUB, S.NSEG), 0.3),
                          cpc_ref=SPEC['cpc0'][c], mu_bid=math.log(0.5), sigma_bid=INVENTED['sigma_bid'],
                          kbar=INVENTED['kbar'], psi=1.0, a_max=0.2, kappa_org_med=0.1, Zd_med=1000.0, ret=ret, keep=keep,
                          den=den, g_c=0.05, eta=INVENTED['eta'], AOV=float(np.mean(it.P_ref)), rep=0.35,
                          w_dem=np.array([W_DEM[c][s] for s in subs]), season=C.daily_from_monthly(mi),
                          peak=C.peak_norm(INVENTED['peak_days']), month_index=mi, h_backcast=np.ones(S.NSUB),
                          pi_cb_refuse=0.8, theta_def_rival=0.03, thin_bound=(0.15, 0.17, 0.10),
                          rep_shop=np.full(Sn, 0.35), e_LR_own=np.full(Sn, 0.05))
        U = 3 * n_reserve
        sup = S.SupplierTable.alloc(U)
        res_idx = np.flatnonzero(owner == -1)
        sup.item[:] = np.repeat(res_idx, 3)
        sup.kind[:] = np.tile([0, 0, 1], n_reserve)
        sup.certified[:] = rng.random(U) < SPEC['p_certified']
        sup.years[:] = rng.uniform(1, 15, U)
        sup.eps[:] = rng.normal(0, SPEC['sd_eps_u'], U)
        sup.c0_u[:] = it.c0[sup.item] / 0.9 * np.exp(sup.eps) * np.where(sup.kind == 1, SPEC['trader_mult'], 1.0)
        sup.tier_q[:] = np.array([100, 500, 2000, 0])
        sup.tier_price[:, 0] = sup.c0_u * 1.2
        sup.tier_price[:, 1] = sup.c0_u
        sup.tier_price[:, 2] = sup.c0_u * 0.85
        sup.kappa[:] = SPEC['kappa_med0']
        sup.theta_u[:] = SPEC['theta_med0'] * np.exp(rng.normal(0, SPEC['theta_sd'], U))
        sup.floor_frac[:] = rng.uniform(*SPEC['floor_frac'], U)
        sup.patience[:] = rng.integers(2, 5, U)
        sup.fraud[:] = rng.random(U) < SPEC['fraud_p']
        sup.spot_moq[:] = it.spot_moq[sup.item]
        sup.custom_moq[:] = it.custom_moq[sup.item]
        sup.reply_p[:] = np.where(sup.certified, SPEC['reply_p_cert'], SPEC['reply_p_other'])
        sup.list_lo[:] = sup.tier_price[:, 2]
        sup.list_hi[:] = sup.tier_price[:, 0] * SPEC['spot_price_mult']

        ws = S.WholesaleConfig(brand_of_item=np.where(it.two_channel & (owner == -1), 0, -1), brand_min=np.array([200.0]),
                               brand_credit=5000.0, ws_min={}, s_c=0.85, delta_c=0.15, lag_days=56.0,
                               instock_normal=np.full(n, 0.95), instock_shock=np.full(n, 0.80), oos_weeks=np.full(n, 6.0))
        cw = S.CatWorld(c=c, ci=ci, items=it, shops=sh, params=par, suppliers=sup, wholesale=ws,
                        targets=dict(conv=0.02, repeat52=0.25, dip=0.12, s_aw=0.5, share_org=0.45, R=R),
                        diag=dict(fake=True))
        cats[c] = cw

        # ---- warm market state (end of day -1)
        dy = S.ItemDyn.alloc(n)
        dy.p[:] = it.p_ref
        dy.shipfee[:] = it.ship_ref
        dy.P[:] = it.P_ref
        dy.regular_P[:] = it.P_ref
        dy.pref[:] = it.P_ref
        riv = owner > 0
        dy.nrev365[:] = np.where(riv, 20.0, 0.0)
        dy.nrev_total[:] = np.where(riv, 40.0, 0.0)
        dy.nrev_ring[:, riv] = 20.0 / 365.0
        dy.rate_w[:] = np.where(riv, 15.0, 0.0)
        dy.rate_ws[:] = dy.rate_w * 4.2
        dy.listed[:] = riv
        dy.in_stock[:] = riv
        dy.units_ring[:, riv] = it.units_ref[riv]
        dy.units_yday[:] = np.where(riv, it.units_ref, 0.0)
        dy.cost_last[:] = it.m
        dy.anchor0[:] = it.P_ref
        dy.cost0[:] = it.m
        sd = S.ShopDyn.alloc(Sn)
        sd.active[:] = [False] + [True] * R + [False]
        sd.Zd[1:R + 1] = 1000.0
        sd.G[1:R + 1] = 0.7
        sd.orders_total[1:R + 1] = 50000.0
        sd.leniency[:] = sh.leniency
        sd.promise_days[:] = sh.promise_days
        sd.d_eff[:] = sh.promise_days[:, None].astype(float)
        terms = _terms(c, sh.public_id)
        ab = S.AdBook.alloc(terms, Sn)
        for s in range(1, R + 1):
            ks = np.flatnonzero(sh.sub_counts[s] > 0)
            ab.bid[ks, s] = 0.6
            ab.budget[ks, s] = 20.0
        cg = S.CustomerGrid.alloc(Sn, INVENTED['grid_nL'], INVENTED['grid_nP'])
        cg.lam[:] = np.exp(np.linspace(-6, 0, INVENTED['grid_nL']))
        cg.p[:] = np.linspace(0.05, 0.95, INVENTED['grid_nP'])
        cg.mass[1:R + 1] = 5000.0 * cg.w
        disp = {}
        for s in range(1, R + 1):
            for k in range(S.NSUB):
                idx = np.flatnonzero((owner == s) & (sub == k))
                if len(idx):
                    disp[(s, k)] = idx[np.argsort(-it.units_ref[idx])]
        warm[c] = S.MarketState(c=c, day=-1, items=dy, shops=sd, ads=ab, rcust=cg, ours=S.OurCustomers.alloc(64),
                                display=disp, rival_cost=it.m.copy())
        ridx = np.flatnonzero(riv)
        wh = S.WarmHistory.alloc(np.arange(-91, 0), ridx, len(terms), Sn)
        wh.p[:] = it.p_ref[ridx]
        wh.shipfee[:] = it.ship_ref[ridx]
        wh.in_stock[:] = True
        wh.rating1[:] = 4.2
        wh.n_reviews[:] = 40
        wh.searches[:, :S.NSUB] = (M * 0.5 * np.array([W_DEM[c][x] for x in subs]))[None, :]
        wh.visits[:, 1:R + 1] = M * 0.02
        wh.revenue[:, 1:R + 1] = sh.Rev_target[1:R + 1] / 365.0
        warm_hist[c] = wh
        cost_base[c] = dict(month_start=np.array([-91 + 30 * i for i in range(52)]), cD=np.tile(it.m, (52, 1)),
                            W=np.tile(it.W0, (52, 1)))

    w = S.World(seed=seed, version='fake', cats=cats,
                targets=dict(a_W=0.0, lambda_G=0.9, e_LR=0.05, beta_d=0.01, e_rating=0.417, e_nrev=0.236, H_lapse=2.0,
                             passthrough=0.12, share_algo=0.5, rho_ref=0.9, lift_len=0.1,
                             w_seg=np.array([0.3, 0.4, 0.3]), cat_share=np.ones(3) / 3, cpc_trend=0.04, K0=SPEC['K0']),
                params=dict(a_seg_norm=np.array(SPEC['a_seg']) / (np.array([0.3, 0.4, 0.3]) @ np.array(SPEC['a_seg'])),
                            omega=0.0, pi_cb_refuse=0.8, sba7a_open_day=75),
                threepl_quotes=[dict(SPEC['threepl_survey']) for _ in range(3)], warm=warm,
                backcast={c: dict(h=np.ones(S.NSUB)) for c in CATS}, diag=dict(fake=True), warm_history=warm_hist,
                cost_base=cost_base, shocks=[])
    return w


def realistic_world(seed=0):
    """realistic sizes (critique 24): 6 rivals x 40 items over all 9 subcategories (+ 1 entrant), 540 reserve templates
    per category (60 per subcategory, 3 suppliers each), M = 30,000 new category shoppers per day.  Not calibrated: for
    timing gates and shape tests only."""
    return tiny_world(seed=seed, n_rivals=6, items_per_rival=45, n_reserve=540, n_subs=9, M=30000.0)


class FakeView:
    """interface.SimViewProtocol over a fake world's warm state, frozen at day t (static: every day looks like day -1).
    Good enough for WP6 unit tests of tools and policies; never for numbers."""

    def __init__(self, world, t=0, run_seed=0):
        self.world, self.world_seed, self.run_seed, self.day = world, world.seed, run_seed, int(t)

    def _cw(self, c):
        return self.world.cats[c], self.world.warm[c]

    def _term_index(self, c, term):
        return self.world.warm[c].ads.terms.index(tuple(term))

    def expected_searches(self, c, term, d0, d1):
        if d1 > self.day + 1:
            raise ValueError('future days')
        wh = self.world.warm_history[c]
        return np.full(d1 - d0, float(wh.searches[-1, self._term_index(c, term)]))

    def all_searches(self, d0, d1):
        tot = sum(float(self.world.warm_history[c].searches[-1].sum()) for c in CATS)
        return np.full(d1 - d0, 20.0 * tot)

    def rival_shops(self, c):
        cw, m = self._cw(c)
        return [cw.shops.public_id[s] for s in range(1, cw.shops.S) if m.shops.active[s]]

    def _shop(self, public_id):
        for c, cw in self.world.cats.items():
            if public_id in cw.shops.public_id:
                return c, cw.shops.public_id.index(public_id)
        raise KeyError(public_id)

    def rival_listing(self, shop_public_id, t):
        c, s = self._shop(shop_public_id)
        cw, m = self._cw(c)
        it, dy = cw.items, m.items
        out = []
        for j in np.flatnonzero((it.owner == s) & dy.listed):
            out.append(dict(pid='%s/%s' % (shop_public_id, it.tid[j]), tid=str(it.tid[j]), sub=C.SUBS_OF[c][int(it.sub[j])],
                            name=it.name[j], price=float(dy.p[j]), ship_fee=float(dy.shipfee[j]), strike_price=None,
                            in_stock=bool(dy.in_stock[j]), rating=4.2, n_reviews=int(dy.nrev_total[j]),
                            leniency=float(m.shops.leniency[s]), promise_days=int(m.shops.promise_days[s])))
        return out

    def rival_history(self, pid, d0, d1):
        shop, tid = pid.split('/')
        row = [x for x in self.rival_listing(shop, self.day) if x['tid'] == tid][0]
        n = d1 - d0
        return dict(days=np.arange(d0, d1), p=np.full(n, row['price']), ship_fee=np.full(n, row['ship_fee']),
                    strike=np.full(n, np.nan), in_stock=np.ones(n, bool), rating=np.full(n, row['rating']),
                    n_reviews=np.full(n, row['n_reviews']))

    def shop_visits_month(self, shop_public_id, month_index):
        c, s = self._shop(shop_public_id)
        v = float(self.world.warm_history[c].visits[-1, s]) * 30.0
        return dict(visits=v, uniques=0.61 * v)

    def term_bidders(self, c, term, t):
        m = self.world.warm[c]
        return int((m.ads.bid[self._term_index(c, term), 1:] > 0).sum())

    def first_slot_cpcs(self, c, term, d0, d1):
        m = self.world.warm[c]
        i = self._term_index(c, term)
        base = max(float(m.ads.bid[i].max()), 0.05)
        return np.full(40 * (d1 - d0), base)

    def term_day_stats(self, c, term, t):
        return lambda bid: dict(click=0.03 * min(1.0, bid), cpc=min(bid, 0.6), spend=0.03 * min(1.0, bid) * min(bid, 0.6))

    def our_ad_account(self):
        return dict(payment_method=False, spend_30d=0.0, suspended=False)

    def platform_listings(self, sub_code):
        c, k = C.SUB_INDEX[sub_code]
        cw = self.world.cats[c]
        it, sp = cw.items, cw.suppliers
        out = []
        for j in np.flatnonzero((it.owner == -1) & it.offered & (it.sub == k)):
            rows = np.flatnonzero(sp.item == j)
            out.append(dict(tid=str(it.tid[j]), name=it.name[j], weight_lb=float(it.weight_lb[j]),
                            dims_in3=float(it.vol_in3[j]), hts=it.hts[j], duty0=float(it.duty0[j]),
                            channel='AB' if it.two_channel[j] else 'A', list_rank=int(it.list_rank[j]),
                            moq_spot=int(it.spot_moq[j]), moq_custom=int(it.custom_moq[j]),
                            suppliers=[dict(supplier_id=int(u), kind=int(sp.kind[u]), certified=bool(sp.certified[u]),
                                            years=float(sp.years[u]), price_lo=float(sp.list_lo[u]),
                                            price_hi=float(sp.list_hi[u]), reply_tag='high' if sp.reply_p[u] > 0.8 else 'mid',
                                            guaranteed=bool(sp.guaranteed[u])) for u in rows]))
        return sorted(out, key=lambda d: d['list_rank'])

    def wholesale_listings(self, sub_code, t):
        c, k = C.SUB_INDEX[sub_code]
        it = self.world.cats[c].items
        return [dict(tid=str(it.tid[j]), source='cat', W=float(it.W0[j]), case_pack=int(it.case_pack[j]), in_stock=True,
                     minimum=0.0) for j in np.flatnonzero((it.owner == -1) & it.two_channel & (it.sub == k))]

    def index_series(self, name, d0, d1):
        base = dict(fax=SPEC['FAX'], lcl=SPEC['lcl_rate'], fbx=SPEC['fbx_feu'], cpi=1.0, r_f=SPEC['r_f_yr'] / 365,
                    prime=SPEC['prime_yr'])[name]
        return np.full(d1 - d0, float(base))

    def freight_rates(self, t):
        return dict(fax=SPEC['FAX'], lcl=SPEC['lcl_rate'], fbx=SPEC['fbx_feu'], L_door=SPEC['L_door'],
                    postage_list=SPEC['postage_lists'][0], dim_divisor=SPEC['dim_divisor_2023'])
