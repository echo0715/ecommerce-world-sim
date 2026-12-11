"""sim05.ads -- s2 search terms, auctions, budgets, awareness and organic reach (owner WP4).  Interfaces frozen (rev 2).

GSP per search on one term: modelled bidders (our shop, rivals on head terms, us on any brand term) with scores
bid x quality x exp(sig_q z) (D104: a per-search quality factor, sig_q = 0.2, z ~ N(0, 1) iid per search and modelled
bidder; sig_q = 0 is the deterministic s2 GSP), plus n_out = 4 + Poisson(kbar) outside advertisers with scores
~ LN(mu_bid, sigma_bid) x quality (redrawn per search).  cpc = max(next score / own quality factor, r_min); CTR of slot
m = ctr1 d^(m-1) quality (mean quality; Bernoulli per slot, D8).  Brand term of shop b: b's quality x 2.5, everyone else (incl. outsiders) x 0.5; rivals never bid on brand terms.
Port of sim_v04 Auction (695-758): with no modelled competitors Auction.term_stats must equal v0.4 Auction.stats.

Stocks (s2):  Zd[s,c,t] = (1 - delta_Z) Zd[t-1] + revenue[s,c,t], delta_Z = constants.DELTA_Z_DAY = 1 - 0.81^(1/365)
              (D98);  Zd_eff = Zd + omega sum_{c' != c} Zd[c']
              a_org = kappa_org_med max(0.03, min(1.5, (Zd_eff / Zd_med)^0.92))
              G[s,c,t] = lambda_G G[t-1] + sum_k sum_slot (ctr_slot / ctr1) impressions[s,(c,k),slot,t-1] / mean_N[c,t-1]
              (head terms only), G_eff = G + omega sum G[c'], a_aw = a_max (1 - exp(-psi G_eff))
  impressions for G (D63, rev 2): EXPECTED slot-weighted impressions over ALL participating searches of the head term
  given the day's realised search counts = searches_k x throttle_s x g_w[s] (term_stats; g_w = sum_slot P(slot)
  d^(slot-1), DA-5), for us and rivals alike;
  the sampled impressions of our candidates are used only for the 7-day view-through attribution.
Budgets: each search participates w.p. min(1, budget / expected spend at the day's EXPECTED search volume) (D34).
  Our brand term ('brand', 'us') has ONE bid and ONE budget across the three category books; shared_term_throttle sets the
  same participation probability in all three from the summed expected spend (D76).
Ours: quality 0.8 -> 1.0 (D13), learning period (D12), no ads before the 3PL is live or while the ad platform is suspended.
  Charges of searches that are not sampled (rival customers' occasion searches on head terms and on rival brand terms)
  are expected values (expected_charges, D94).
Rivals: daily budget = trailing-28-day mean daily revenue x min(0.10, e_LR x contribution margin x exp(eps_ad)) split
  over their listed head terms by expected searches (D83); bid = lowest bid that spends the term budget at the expected
  volume IN THE JOINT AUCTION (D35 rev 3: joint Newton over the rivals of a term, ours fixed at its bid and yesterday's
  throttle), re-solved weekly on Mondays with warm starts (solve_rival_bids).
Billing (D77): our accrued ad spend is billed every 7 days (Mondays), mandatory (finance.Payables).
Reports (s2): reported orders = our orders by people who saw (impression, not only click) our ad within 7 days.

Implementation notes (WP4):
* term_stats_noisy (D104, sig_q > 0) is exact by Gauss-Hermite over the own quality factor x Gauss-Legendre in ln(next
  score) with the closed-form outsider generating function; the deterministic body below is the sig_q = 0 case.
* term_stats is exact for deterministic modelled scores with independent participation (throttles): the number of
  outsiders above a bidder is a Poisson-mixed binomial, the number of participating modelled bidders above it a
  Poisson-binomial; the price is E[max(highest outsider below, highest participating modelled bidder below, floor)] with
  the v0.4 16-point Gauss-Legendre quadrature over the order statistic of the outsiders below.
* DayAds.stats[i]['g_w'], ['reach_w'], ['click'], ['spend'] are per SEARCH and already include the bidder's own throttle
  (participation), so impressions_head uses searches x g_w (the docstring's "throttle x g_w" with g_w per participating
  search is the same number).
"""
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import common as C
from .constants import SPEC, INVENTED, DELTA_Z_DAY

from scipy.special import ndtr as _ndtr, ndtri as _sp_ndtri       # scipy is installed (v0.4 uses it too)

MODULE_INVENTED = {
    'kmax_outsiders': (24, 'v04 Auction: n_out = slots + Poisson(kbar) truncated at 24 and renormalised (s2 gives no cap)'),
    'gl_nodes': (16, 'v04 Auction: 16-point Gauss-Legendre quadrature of the expected next-score below'),
    'throttle_iter': (6, 'fixed-point passes of the per-term participation probabilities (each bidder\'s expected spend '
                         'depends on the others\' throttles; s2 does not say how the circularity is resolved); with the '
                         'Anderson step 4-5 passes reach throttle_tol on realistic_world (rev 2: 4 plain passes, ~1e-3)'),
    'throttle_anderson': (3, 'open problem 2: depth of the Anderson acceleration of the throttle fixed point'),
    'throttle_tol': (1e-4, 'convergence tolerance of the throttle fixed point (participation probability units); the '
                           'spend error it implies (<= 1e-4 relative) is far inside the R18 band 0.98-1.02'),
    'rival_bid_warm': (0.8, 'solve_rival_bids: warm start at 0.8 x last week\'s bids (below the solution, so the '
                            'best-response iteration of the strategic complements rises to the least fixed point); '
                            'cold start at r_min.  D35 says "lowest bid that spends the budget", not how it is found'),
    'rival_bid_window': (0.3, 'solve_rival_bids: initial ln-bid bracket half-width around the current bid'),
    'rival_bid_grid': (8, 'solve_rival_bids: points per nested-grid bracketing step'),
    'rival_bid_inner': (1e-3, 'speed: _bracket_root (rev-2 deterministic path) also evaluates x0 -+ 1e-3 (ln bid) in its first call '
                              '(warm starts of the steady-state iteration are usually that close to the root)'),
    'rival_bid_straddle': (3e-4, 'speed: each refinement step evaluates c -+ e, e = max(0.45 tol, 3e-4 x '
                                 'bracket width), around the secant / Illinois estimate c'),
    'rival_bid_floor_mult': (1.0, 'rival bids are floored at r_min (a bid below the reserve price is never placed)'),
    'score_noise_sd': (0.2, 'D104: per-search auction-time quality factor exp(sd z), z ~ N(0, 1) iid per search '
                            'and MODELLED bidder (ours and rivals; outsiders already draw their scores per search): rank '
                            'score = bid q exp(sd z), cpc = max(next score / (q exp(sd z)), r_min), CTR uses q.  Makes every '
                            'modelled bidder\'s expected spend continuous and strictly increasing in its bid, so the joint '
                            '"lowest bid that spends the budget" of s2 / D35 exists and is unique (deterministic scores: '
                            'spend jumps at every rival\'s bid and the joint best response cycles).  0 = the s2 GSP.'),
    'score_noise_nodes': (10, 'D104: Gauss-Hermite nodes over the own quality factor and Gauss-Legendre nodes in ln(next '
                              'score) of the exact expected-outcome formula: max relative spend error vs a 48-node '
                              'reference 7.9e-4 at sd 0.2 (12: 1.8e-4, 16: 1.5e-5); 4.6 ms per [9 terms x 8 bidders] '
                              'call (12: 6.8 ms, 16: 10.1 ms)'),
    'joint_bid_tol': (1e-8, 'D35 rev 3: |ln spend - ln budget| tolerance of the joint rival bid solve'),
    'sim_bid_tol': (1e-4, 'open problem 2: |ln spend - ln budget| tolerance of the Sim\'s weekly joint re-solve (prepare_ads; '
                          'the rev-2 weekly tolerance; calibration uses 1e-9)'),
    'joint_bid_iter': (40, 'D35 rev 3: maximum Newton iterations of the joint rival bid solve'),
    'auction_stats_per_term': (40, 'first-slot CPC samples recorded per term and day (Purpose.AUCTION_STATS) for the '
                                   'keyword tool (s17 "past 30 days of auctions"; the count of logged auctions is free)'),
    'auction_stats_window': (30, 's17 keyword planner: 30-day window of first-slot CPCs (s17) kept in the AdBook'),
    'learning_change': (INVENTED['learning_bid_change'], 'D12: a bid change of more than +-20 % starts a learning period'),
    'quality_ramp_start_clicks': (1.0, 'DA-Q1 (round 5) / D13: the 90-day clock of our ad-quality ramp starts on the day the '
                                       'cumulative (expected or sampled) click history of the category book reaches 1 '
                                       'click (s2 "约 90 天或 1,000 次点击后" gives no start rule); before, the first '
                                       'fractional expected click (~4e-8) started it'),
    'rival_cm_fallback': ('keep - (F + den m) / P at r = ret_c', 'used for the DS budget only when the caller does not pass '
                          'rivals.RivalMarket.contribution_margin (s11.1 identity of the D67 contribution at r = ret_c)'),
}
MODULE_NOT_IMPLEMENTED = [
    's2: free product listings are not separate click events (folded into a_org, architect level).',
    's2 / D12: the learning period widens the sampled CPC of our clicks (E + 1.5 (cpc - E), floored at r_min and capped '
    'at our bid, DA-9); expected charges of unsampled searches use E[cpc] (the widening has mean zero before the floor and '
    'the cap, so the floor / cap make the sampled charges not exactly mean-preserving relative to E[cpc], D94).',
]
MODULE_SPEC_NOTES = [
    'D104 / D35 rev 3: modelled bidders carry a per-search quality factor exp(0.2 z) (rank score and price, '
    'not CTR); expected outcomes are exact (term_stats_noisy) and the rivals\' head-term bids are the JOINT lowest '
    'spending bids (joint_newton).  World 1 round-2 states: the rev-2 independent solve spent 59 / 77 / 66 % of the '
    'rival budgets (toys / apparel / accessories; per rival 0-100 %) and the joint best response cycled with period 2-3; '
    'the joint Newton converges in 5-8 iterations from any start (same solution from bids 0.1 and 3.0) and every rival '
    'spends 100.0 % of its budget.  Rival budgets are 0.02-0.3 x the spend a rival can buy alone at the $25 cap and '
    '< 1 % of the joint capacity at the cap, so the cap never binds at DS budgets.',
    'D35 rev 3 supersedes the rev-2 independent reading (each rival solved against the outsiders and us only; DA-1 '
    '(audit): with deterministic scores the joint daily auction spent 0.63 / 0.78 / 0.73 of the rival DS budgets on world '
    '1, 9 of 14 rivals under 50 %).  With the D104 noise the joint "lowest spending bid" exists and is unique; '
    'solve_rival_bids(joint=False / True) keeps the rev-2 solves for sig_q = 0 (tests, v0.4 parity).',
    's2: r_min ($0.05, D7) is a dollar floor of the CPC and is NOT scaled by cpc_index (v0.4 scaled it with the index); '
    'with cpc_index = 1 both agree.',
    's2 / D36 / DA-5 (audit): the G weight is g_w = sum_slot P(slot) d^(slot-1) (position CTR / ctr1, "第一位的权重是 '
    '1"), as v0.4; rev 2 used reach_w = sum_slot P(slot) min(1, ctr1 d^(slot-1) quality) / ctr1, which carries the '
    'bidder\'s quality (our first slot weighed 0.8 during the D13 ramp).  reach_w stays in the stats (click-weighted '
    'reach); identical for quality 1 (rivals, calibration).',
    'DA-3 (audit) / D13: the click history of the quality ramp excludes our OWN brand term (row HEAD), so own-brand ads '
    'have zero increment by construction (s2, Blake 2015) also through the ramp; rival brand terms (conquesting) count.',
    'DA-Q1 (round 5) / D13: first_click_day of a category book is the day its cumulative click history reaches 1 '
    '(MODULE_INVENTED quality_ramp_start_clicks); our_quality takes the earliest such day over the books and the summed '
    'clicks (shop-wide).  Edge case: books that each stay below 1 click while their sum exceeds 1 start the day clock '
    'only when one book reaches 1 (the clicks / 1,000 term uses the sum throughout).',
    'DA-4 (audit) / D59: participation (throttle) and D104 quality-noise uniforms of the sampled auctions are keyed by '
    'the SHOP index (quarter s % 4 of hash s // 4), not by the bidder column, so a rival\'s draws do not move when our '
    'column appears or disappears (B0 vs the ads-off twin).',
    'DA-6 (audit): the shown impressions of the reports are impressions_shown (realised searches x sum_slot P(slot), all '
    'terms incl. brand, dayads.extra[\'impressions_shown\'], filled by demand.rival_expected); impressions_w is the D63 G '
    'quantity only (head terms, position-weighted; impressions_w / clicks was 1 / ctr1 by construction).',
    'DA-9 (audit) / D12: the learning-period CPC E + 1.5 (cpc - E) is clipped to [r_min, our bid] (GSP never charges '
    'more than the bid; bids <= $25).',
    'Open problem 2 (speed, D104): term_stats_noisy caches its score-only parts (_noisy_pre) and the throttle fixed '
    'point is Anderson-accelerated (4-5 passes to 1e-4); the Sim\'s weekly joint re-solve uses tol 1e-4 (sim_bid_tol) '
    'with the cached Jacobian of the previous week.  realistic_world category-day median 15-18 ms (25 ms gate), warm '
    'Mondays 29-35 ms, the cold first Monday 140 ms.',
    'D59: OUT_BASE + i carries the uniform of the i-th HIGHEST outsider score (sequential order statistics U_(1) = '
    'u_0^(1/n), U_(i+1) = U_(i) u_i^(1/(n-i))), so only the top `slots` outsiders are materialised; same distribution as '
    'drawing all n_out outsiders.  PART carries 4 bidders per hash (16-bit quarters); bidder index b >= 4 uses the hash '
    'of the stream key with the extra entity element b // 4.',
    's2: participation (throttle) draws are independent across the modelled bidders of a search; the throttles of a term '
    'are the fixed point min(1, budget / (E[spend per search | others\' throttles] x expected searches)).',
]

_GLX, _GLW = np.polynomial.legendre.leggauss(16)
_GLX, _GLW = 0.5 * (_GLX + 1), 0.5 * _GLW
KMAX = 24
_ZX, _ZW = np.polynomial.legendre.leggauss(32)
_ZX, _ZW = 0.5 * (_ZX + 1), 0.5 * _ZW
_ZPOW = np.arange(1, KMAX + 1)[:, None] * _ZX[None, :] ** (np.arange(1, KMAX + 1)[:, None] - 1)     # [KMAX, 32]
HEAD = 9                                                                # 9 head terms first in every AdBook (state.py)


_XPOW = _GLX[None, :] ** (1.0 / np.arange(1, KMAX + 1))[:, None]                     # [KMAX, 16]
_COMB = {}


def _comb_tables(S):
    """immutable binomial tables of the auction (computed once per slot count)."""
    t = _COMB.get(S)
    if t is None:
        Kv = np.arange(KMAX + 1)
        comb = np.array([[math.comb(int(K), x) if K >= x else 0 for K in Kv] for x in range(S)], float)   # [S, K]
        nidx = Kv[None, :] - np.arange(S)[:, None]
        Kx = np.arange(KMAX + 1)[None, :] + np.arange(S)[:, None]
        okK = Kx <= KMAX
        combK = np.array([[math.comb(int(k), int(x)) for k in row] for x, row in enumerate(Kx)], float)
        t = _COMB[S] = dict(comb=comb, nidx=np.clip(nidx, 0, KMAX), nvalid=nidx >= 0, okK=okK,
                            Kx_c=np.minimum(Kx, KMAX), combK=combK)
        for v in t.values():
            v.setflags(write=False)
    return t


def _ctr1():
    return float(INVENTED['ctr1'])


_NOISE_NODES = {}


def _noise_nodes(n):
    """(Gauss-Hermite nodes / weights over z, Gauss-Legendre nodes / weights on [0, 1]) for D104."""
    t = _NOISE_NODES.get(n)
    if t is None:
        zx, zw = np.polynomial.hermite_e.hermegauss(n)
        gv, gw = np.polynomial.legendre.leggauss(n)
        t = _NOISE_NODES[n] = (zx, zw / zw.sum(), 0.5 * (gv + 1), 0.5 * gw)
    return t


def _out_poly(S, kbar, p, F):
    """sum_K pm_K C(K, x) p^x F^(K - x) for x = 0..S-1 with K = S + Poisson(kbar): p^x / x! G^(x)(F), G(s) = s^S e^(kbar
    (s - 1)).  Returns [..., S]."""
    e = np.exp(kbar * (F - 1.0))
    out = []
    for x in range(S):
        acc = 0.0
        for j in range(min(x, S) + 1):
            acc = acc + math.comb(x, j) * (math.factorial(S) / math.factorial(S - j)) * F ** (S - j) * kbar ** (x - j)
        out.append(p ** x / math.factorial(x) * acc * e)
    return np.stack(out, -1)


# ===================================================================================================== auction
class Auction:
    """One term's GSP against outsiders.  mu, sigma: outsider ln-score distribution at cpc_index 1; kbar; ctr1, decay,
    r_min, slots.  Attribute q_out (1 head, 0.5 brand; set by make_auctions) is the outsiders' quality, used only to
    price an outsider holding slot 1 (keyword-tool first-slot CPCs)."""

    def __init__(self, mu, sigma, kbar, ctr1, decay, r_min, slots=4):
        self.mu, self.sigma, self.kbar = float(mu), float(sigma), float(kbar)
        self.ctr1, self.decay, self.r_min, self.slots = float(ctr1), float(decay), float(r_min), int(slots)
        self.q_out = 1.0
        self.sig_q = float(MODULE_INVENTED['score_noise_sd'][0])
        S = self.slots
        Kv = np.arange(KMAX + 1)
        pm = np.zeros(KMAX + 1)
        for k in range(KMAX + 1 - S):
            pm[k + S] = math.exp(-self.kbar) * self.kbar ** k / math.factorial(k)
        pm /= pm.sum()
        self.pm, self.cumpmf, self.Kv = pm, np.cumsum(pm), Kv
        tab = _comb_tables(S)
        self.comb, self.xpow, self.nidx, self.nvalid = tab['comb'], _XPOW, tab['nidx'], tab['nvalid']
        self.wdec = self.decay ** np.arange(S)
        self.pmcK = np.where(tab['okK'], self.pm[tab['Kx_c']] * tab['combK'], 0.0)       # K = n + x  [S, n]

    # ------------------------------------------------------------------------------------------ expected
    def term_stats(self, scores, qualities, cidx=1.0, part=None):
        """expected outcome per search for every modelled bidder.  scores, qualities: arrays [..., B] (leading batch axes
        allowed: calibration evaluates many bid vectors at once); part [..., B]: participation probabilities (throttles;
        default 1).  Returns dict(pslot [..., B, slots], ecpc [..., B, slots], ctr [..., B, slots], click [..., B] (per
        search), spend [..., B] (per search), reach_w [..., B] (sum_slot pslot ctr_slot / ctr1, click-weighted reach incl.
        the quality), g_w [..., B] (sum_slot pslot d^(slot-1), the s2 G weight, DA-5), top_cpc_dist
        (first-slot CPC distribution for the keyword tool))."""
        if self.sig_q > 0:
            return self.term_stats_noisy(scores, qualities, cidx, part)
        sc = np.asarray(scores, dtype=float)
        q = np.broadcast_to(np.asarray(qualities, dtype=float), sc.shape)
        pa = np.ones(sc.shape) if part is None else np.broadcast_to(np.asarray(part, dtype=float), sc.shape)
        S, mu, sg = self.slots, self.mu, self.sigma
        B = sc.shape[-1]
        cidx = float(cidx)
        xs = np.arange(S)
        Kv = self.Kv
        # speed (exact): F, Bx, PX and the outsider quadrature values `val` depend on the scores only (not on the
        # participation probabilities), so the throttle fixed point (_solve_throttles) and repeated calls at unchanged
        # bids reuse them (exact: the same arrays, bitwise-identical results)
        ckey = (mu, sg, self.kbar, S, cidx, sc.shape, sc.tobytes())
        pre = _TS_CACHE.get(ckey)
        if pre is None:
            with np.errstate(divide='ignore'):
                ls = np.log(np.maximum(sc, 1e-300) / cidx)                    # [..., B] in cidx = 1 units
            F = np.clip(_ndtr((ls - mu) / sg), 1e-12, 1 - 1e-12)
            p = 1.0 - F
            # outsiders above: P(X = x | K) = C(K, x) p^x F^(K - x)
            lp, lF = np.log(p)[..., None, None], np.log(F)[..., None, None]
            expo = xs[:, None] * lp + np.maximum(Kv[None, :] - xs[:, None], 0) * lF          # [..., B, S, K]
            Bx = self.comb * np.exp(expo) * (Kv[None, :] >= xs[:, None])
            PX = Bx @ self.pm                                                                 # [..., B, S]
            val = np.exp(mu + sg * C._ndtri(F[..., None, None] * self.xpow))                 # [..., B, KMAX, 16]
            pre = (F, Bx, PX, val)
            if len(_TS_CACHE) >= 32:
                _TS_CACHE.pop(next(iter(_TS_CACHE)))
            _TS_CACHE[ckey] = pre
        F, Bx, PX, val = pre
        # modelled bidders: order (higher score first; ties: lower index first)
        si = sc[..., :, None]
        so = sc[..., None, :]
        idx = np.arange(B)
        above = (so > si) | ((so == si) & (idx[None, :] < idx[:, None]))                # above[b, o]: o ranks above b
        above &= ~np.eye(B, dtype=bool)
        pao = pa[..., None, :] * above                                                    # [..., B(b), B(o)]
        # Poisson-binomial of participating modelled bidders above b (truncated at S)
        PY = np.zeros(sc.shape + (S,))
        PY[..., 0] = 1.0
        for o in range(B):
            po = pao[..., :, o][..., None]
            sh = np.concatenate([np.zeros(PY.shape[:-1] + (1,)), PY[..., :-1]], axis=-1)
            PY = PY * (1 - po) + sh * po
        # highest participating modelled bidder below b
        below = np.swapaxes(above, -1, -2)                                               # below[b, o]: o ranks below b
        l1p = np.log(np.clip(1.0 - pa, 1e-300, 1.0))                                     # [..., B]
        # Lsum[b, o] = sum_l below[b,l] above[o,l] log(1 - pa_l): bidders between o and b
        Lsum = np.einsum('...bl,...ol,...l->...bo', below.astype(float), above.astype(float), l1p)
        pM = below * pa[..., None, :] * np.exp(Lsum)                                     # [..., B, B]
        pnone = np.exp(np.einsum('...bl,...l->...b', below.astype(float), l1p))          # [..., B]
        floor_ = self.r_min * q / cidx                                                    # score units, cidx = 1
        cand = np.concatenate([np.maximum(sc[..., None, :] / cidx, floor_[..., :, None]), floor_[..., :, None]], axis=-1)
        pc = np.concatenate([pM, pnone[..., None]], axis=-1)                              # [..., B, B + 1]
        if B > 1:
            # keep only the support of the highest-modelled-below distribution that carries mass (sorted by value,
            # zero-probability entries last); with throttles of 1 this is one bidder + the floor
            key = np.where(pc > 0, -cand, np.inf)
            o = np.argsort(key, axis=-1, kind='stable')
            cand = np.take_along_axis(cand, o, axis=-1)
            pc = np.take_along_axis(pc, o, axis=-1)
            rem = 1.0 - np.cumsum(pc, axis=-1)
            need = int(np.max((rem > 1e-15).sum(-1), initial=0)) + 1
            L = min(need, pc.shape[-1])
            cand, pc = cand[..., :L], pc[..., :L]
        # E[max(O_n, c)] for n = 1..KMAX via quadrature; n = 0 -> c  (val: cached with the scores above)
        mx = np.maximum(val[..., None, :, :], cand[..., :, None, None])                  # [..., B, B+1, KMAX, 16]
        Hn = mx @ _GLW                                                                    # [..., B, B+1, KMAX]
        Hbar = np.concatenate([(pc * cand).sum(-1)[..., None], np.einsum('...c,...cn->...n', pc, Hn)], axis=-1)  # n=0..KMAX
        # EC[x] = sum_K pm[K] Bx[x, K] Hbar[K - x]
        Hsel = Hbar[..., self.nidx] * self.nvalid                                         # [..., B, S, K]
        EC = (Bx * Hsel) @ self.pm                                                        # [..., B, S]
        # slot m = x + y + 1 (m = 1..S): convolution of PX and PY (truncated)
        pslot = np.zeros(sc.shape + (S,))
        enext = np.zeros(sc.shape + (S,))
        for m in range(S):
            for x in range(m + 1):
                pslot[..., m] += PX[..., x] * PY[..., m - x]
                enext[..., m] += EC[..., x] * PY[..., m - x]
        pslot *= pa[..., None]
        enext *= pa[..., None]
        with np.errstate(divide='ignore', invalid='ignore'):
            ecpc = np.where(pslot > 0, enext / np.where(pslot > 0, pslot, 1.0), 0.0) / q[..., None] * cidx
        ctr = np.minimum(1.0, self.ctr1 * self.wdec * q[..., None])
        click = (pslot * ctr).sum(-1)
        spend = (pslot * ctr * ecpc).sum(-1)
        reach_w = (pslot * ctr).sum(-1) / self.ctr1
        g_w = (pslot * self.wdec).sum(-1)                  # DA-5: s2 G weight, position CTR / ctr1 (first slot 1)
        return dict(pslot=pslot, ecpc=ecpc, ctr=ctr, click=click, spend=spend, reach_w=reach_w, g_w=g_w,
                    top_cpc_dist=dict(p_first=pslot[..., 0], ecpc_first=ecpc[..., 0]), part=pa)

    # ------------------------------------------------------------------------------------------ D104 smooth auction
    def term_stats_noisy(self, scores, qualities, cidx=1.0, part=None, which=None):
        """D104: exact expected per-search outcome with the per-search quality factor exp(sig_q z) of every modelled
        bidder (same keys as term_stats).  For bidder b at own ln score u (Gauss-Hermite over z_b) every other bidder is
        independently above u (outsider 1 - F(u); modelled o: pa_o (1 - Phi((u - l_o) / sig_q))) or below with value
        <= y; P(A = a, max below <= y) = [x^a] G_out(x, y) prod_o (alpha_o x + beta_o(y)) with the closed-form outsider
        generating function (n_out = S + Poisson(kbar); the KMAX truncation removes < 1e-14 of the mass at kbar <= 3) and
        E[1{A = a} max(NB, f)] = f P(A = a) + int_f^{e^u} (P(A = a) - P(A = a, NB <= y)) dy (Gauss-Legendre in ln y).
        which [...] (optional): one bidder index per row -> dict(spend, click, pslot) of that bidder only."""
        sig = self.sig_q
        sc = np.asarray(scores, float)
        q = np.broadcast_to(np.asarray(qualities, float), sc.shape)
        pa = np.ones(sc.shape) if part is None else np.broadcast_to(np.asarray(part, float), sc.shape)
        S = self.slots
        B = sc.shape[-1]
        pre = self._noisy_pre(sc, q, cidx, which)
        Gu, Gy, POu, POy, wv, elf, eq, zw, selfm, wi, qb = pre
        if wi is not None:
            pab = np.take_along_axis(pa, wi, -1)
        else:
            pab = pa
        pao = np.where(selfm, 0.0, pa[..., None, :])                                    # [..., b, o]
        alpha = pao[..., None, :] * Gu                                                  # [..., b, Z, o]
        beta_y = 1.0 - pao[..., None, None, :] * Gy                                     # [..., b, Z, V, o]
        Cu = np.zeros(alpha.shape[:-1] + (S,))
        Cu[..., 0] = 1.0
        Cy = np.zeros(beta_y.shape[:-1] + (S,))
        Cy[..., 0] = 1.0
        bu = 1.0 - alpha
        for o in range(B):
            a = alpha[..., o]
            Cu[..., 1:] = Cu[..., 1:] * bu[..., o, None] + Cu[..., :-1] * a[..., None]
            Cu[..., 0] = Cu[..., 0] * bu[..., o]
            Cy[..., 1:] = Cy[..., 1:] * beta_y[..., o, None] + Cy[..., :-1] * a[..., None, None]
            Cy[..., 0] = Cy[..., 0] * beta_y[..., o]
        PA = np.zeros(Cu.shape)
        QA = np.zeros(Cy.shape)
        for m in range(S):
            for x in range(m + 1):
                PA[..., m] += POu[..., x] * Cu[..., m - x]
                QA[..., m] += POy[..., x] * Cy[..., m - x]
        Iy = ((PA[..., None, :] - QA) * wv[..., None]).sum(-2)
        EN = elf[..., None] * PA + Iy
        enext = (EN * eq[..., None] * zw[:, None]).sum(-2) * pab[..., None] * float(cidx)
        pslot = (PA * zw[:, None]).sum(-2) * pab[..., None]
        ctr = np.minimum(1.0, self.ctr1 * self.wdec * qb[..., None])
        click = (pslot * ctr).sum(-1)
        spend = (enext * ctr).sum(-1)
        if which is not None:
            return dict(spend=spend[..., 0], click=click[..., 0], pslot=pslot[..., 0, :])
        with np.errstate(divide='ignore', invalid='ignore'):
            ecpc = np.where(pslot > 0, enext / np.where(pslot > 0, pslot, 1.0), 0.0)
        return dict(pslot=pslot, ecpc=ecpc, ctr=ctr, click=click, spend=spend, reach_w=click / self.ctr1,
                    g_w=(pslot * self.wdec).sum(-1),
                    top_cpc_dist=dict(p_first=pslot[..., 0], ecpc_first=ecpc[..., 0]), part=pa)

    def _noisy_pre(self, sc, q, cidx, which):
        """D104 (open problem 2, speed): the score / quality-only parts of term_stats_noisy -- Gauss-Hermite / -Legendre
        grids, the outsider polynomials and the normal CDF terms of every other modelled bidder -- which do not depend on
        the participation probabilities; the throttle fixed point (_solve_throttles) evaluates the same scores 2-5 times
        per day.  Cached by the exact inputs (FIFO of 32): bitwise-identical results."""
        sig = self.sig_q
        n = int(MODULE_INVENTED['score_noise_nodes'][0])
        key = (sig, n, self.mu, self.sigma, self.kbar, self.slots, self.r_min, float(cidx), sc.shape, sc.tobytes(),
               np.ascontiguousarray(q).tobytes(), None if which is None else np.asarray(which).tobytes())
        hit = _TSN_CACHE.get(key)
        if hit is not None:
            return hit
        zx, zw, gv, gw = _noise_nodes(n)
        S, mu, sg, kb = self.slots, self.mu, self.sigma, self.kbar
        B = sc.shape[-1]
        lc = math.log(float(cidx))
        ls = np.log(np.maximum(sc, 1e-300)) - lc                                       # cidx = 1 units
        lq = np.log(np.maximum(q, 1e-300))
        if which is not None:
            wi = np.asarray(which)[..., None]
            lsb, lqb = np.take_along_axis(ls, wi, -1), np.take_along_axis(lq, wi, -1)
            qb = np.take_along_axis(q, wi, -1)
            selfm = (np.arange(B) == wi)[..., None, :]
        else:
            wi = None
            lsb, lqb, qb = ls, lq, q
            selfm = np.eye(B, dtype=bool)
        u = lsb[..., :, None] + sig * zx                                               # [..., b, Z]
        lqt = lqb[..., :, None] + sig * zx
        lf = math.log(self.r_min) - lc + lqt                                           # floor in score units
        span = np.maximum(u - lf, 0.0)
        v = lf[..., None] + span[..., None] * gv                                       # [..., b, Z, V]
        Fu = _ndtr((u - mu) / sg)
        p = 1.0 - Fu
        POu = _out_poly(S, kb, p, Fu)                                                  # [..., b, Z, S]
        POy = _out_poly(S, kb, p[..., None], _ndtr((v - mu) / sg))                      # [..., b, Z, V, S]
        lo = ls[..., None, :]
        Gu = 1.0 - _ndtr((u[..., None] - lo[..., None, :]) / sig)                     # [..., b, Z, o]
        Gy = 1.0 - _ndtr((v[..., None] - lo[..., None, None, :]) / sig)               # [..., b, Z, V, o]
        wv = np.exp(v) * gw * span[..., None]                                          # [..., b, Z, V]
        out = (Gu, Gy, POu, POy, wv, np.exp(lf), np.exp(-lqt), zw, selfm, wi, qb)
        if len(_TSN_CACHE) >= 32:
            _TSN_CACHE.pop(next(iter(_TSN_CACHE)))
        _TSN_CACHE[key] = out
        return out

    # ------------------------------------------------------------------------------------------ own spend (solver)
    def own_spend(self, x_ln, q_own, so, qo, po, cidx=1.0, prio=None):
        """expected spend per search of ONE bidder at full own participation for trial ln scores x_ln [T, G], others fixed
        (so [T, Bo] scores, 0 = absent; qo, po [T, Bo] qualities and participation).  Same model as term_stats; the
        next-score expectation uses a 32-node Gauss-Legendre rule over the mixed order statistic of the outsiders below
        (z = F(y) / F_own), so its error vs term_stats is ~1e-4 relative (used only inside solve_rival_bids, whose result
        is then priced by term_stats)."""
        S, mu, sg = self.slots, self.mu, self.sigma
        x = np.asarray(x_ln, float)
        T, G = x.shape
        cl = math.log(cidx)
        xs = x - cl
        F = np.clip(_ndtr((xs - mu) / sg), 1e-12, 1 - 1e-12)                            # [T, G]
        p = 1.0 - F
        # weights over n outsiders below for x outsiders above: pm[n + x] C(n + x, x) p^x F^n
        n_ = np.arange(KMAX + 1)
        xa = np.arange(S)
        lw = xa[:, None] * np.log(p)[..., None, None] + n_[None, :] * np.log(F)[..., None, None]   # [T, G, S, n]
        w = self.pmcK * np.exp(lw)
        PX = w.sum(-1)                                                                    # [T, G, S]
        # mixture density over z of the max of n outsiders below: sum_n w_n n z^(n-1)
        dz = w[..., 1:] @ _ZPOW                                                           # [T, G, S, 32]
        w0 = w[..., 0]                                                                    # [T, G, S]
        Q = np.exp(mu + sg * C._ndtri(F[..., None] * _ZX[None, None, :]))                 # [T, G, 32] (cidx=1 units)
        # modelled others above / below
        so_ = np.asarray(so, float)
        lso = np.where(so_ > 0, np.log(np.maximum(so_, 1e-300)) - cl, -np.inf)           # [T, Bo]
        pa = np.where(so_ > 0, np.asarray(po, float), 0.0)
        above = lso[:, None, :] > xs[:, :, None]                                          # [T, G, Bo]
        if prio is not None:                                                              # equal score: index order
            above |= (lso[:, None, :] == xs[:, :, None]) & np.asarray(prio, bool)[:, None, :]
        PY = np.zeros((T, G, S))
        PY[..., 0] = 1.0
        for o in range(so_.shape[1]):
            pp = (pa[:, None, o] * above[..., o])[..., None]
            sh = np.concatenate([np.zeros((T, G, 1)), PY[..., :-1]], axis=-1)
            PY = PY * (1 - pp) + sh * pp
        # highest participating modelled bidder below: others sorted by score (descending)
        order = np.argsort(-lso, axis=1, kind='stable')
        ls_s = np.take_along_axis(lso, order, 1)
        pa_s = np.take_along_axis(pa, order, 1)
        below = ls_s[:, None, :] < xs[:, :, None]                                         # [T, G, Bo]
        if prio is not None:
            pr_s = np.take_along_axis(np.asarray(prio, bool), order, 1)
            below |= (ls_s[:, None, :] == xs[:, :, None]) & ~pr_s[:, None, :]
        f = 1.0 - pa_s[:, None, :] * below
        prev = np.concatenate([np.ones((T, G, 1)), np.cumprod(f, axis=-1)[..., :-1]], axis=-1)
        pM = pa_s[:, None, :] * below * prev                                              # [T, G, Bo]
        pnone = np.prod(f, axis=-1)
        q = np.asarray(q_own, float)[:, None]
        floor_ = self.r_min * q / cidx                                                    # [T, 1]
        cand = np.broadcast_to(np.maximum(np.exp(ls_s)[:, None, :], floor_[..., None]), (T, G, ls_s.shape[1]))
        cand = np.concatenate([cand, np.broadcast_to(floor_[..., None], (T, G, 1))], axis=-1)
        pc = np.concatenate([pM, pnone[..., None]], axis=-1)                              # [T, G, Bo + 1]
        Hz = (pc[..., None] * np.maximum(Q[:, :, None, :], cand[..., None])).sum(-2)     # [T, G, 32]
        Ec = (pc * cand).sum(-1)                                                          # [T, G]
        EC = w0 * Ec[..., None] + (dz * Hz[:, :, None, :]) @ _ZW                          # [T, G, S]
        ctr = np.minimum(1.0, self.ctr1 * self.wdec[None, :] * q)                         # [T, S]
        sp = np.zeros((T, G))
        for m in range(S):
            en = np.zeros((T, G))
            for xx in range(m + 1):
                en = en + EC[..., xx] * PY[..., m - xx]
            sp = sp + en * ctr[:, m][:, None]
        return sp / q * cidx

    # ------------------------------------------------------------------------------------------ sampled
    def sample(self, h_part, h_nout, h_out, h_click, scores, qualities, part, cidx=1.0, u_click_override=None,
               override_bidder=None, groups=None, h_qn=None, shops=None):
        """per-search draws from the slot streams of common.SLOT (D59): participation [N, B], n_out, outsider ln-scores
        (OUT_BASE + i), slot clicks.  Returns slot of every modelled bidder [N, B] (0 = not shown), click [N, B] bool,
        cpc [N, B], first-slot cpc [N].  Consistent with term_stats in distribution (tests).

        h_part: sequence of uint64 hash arrays [N] (group g carries bidders 4g..4g+3 in its 16-bit quarters);
        h_nout [N]; h_out: sequence of `slots` uint64 arrays [N] (uniforms of the top outsider order statistics);
        h_click [N] (16-bit quarter m-1 = click draw of slot m); scores, qualities, part: [B] or [N, B].
        u_click_override [N] (optional): click uniform used for the slot held by bidder `override_bidder` (int, or [N]
        per-row column with -1 = none; our thinning component, D58).  groups [N] (optional): rows with equal group
        id have identical score rows (one term), so the static bidder order is computed once per group.
        shops [N, B] (optional, DA-4): shop index of every column (-1 pad); the participation and D104 noise uniforms of
        a column are then quarter s % 4 of hash s // 4 of the SHOP index s (D59 "shop draws indexed by shop index"), so
        a rival's draws do not move when our column appears or disappears; h_part / h_qn must then hold
        >= (max shop + 4) // 4 hashes.  None: by column index (legacy, tests)."""
        h_nout = np.asarray(h_nout)
        N = len(h_nout)
        S = self.slots
        sc = np.broadcast_to(np.asarray(scores, float), (N,) + np.shape(scores)[-1:])
        B = sc.shape[1]
        q = np.broadcast_to(np.asarray(qualities, float), sc.shape)
        pa = np.broadcast_to(np.asarray(part, float), sc.shape)
        if shops is not None and B:
            ent = np.broadcast_to(np.asarray(shops, np.int64), (N, B))
            ent = np.where(ent >= 0, ent, 0)
        else:
            ent = None
        if B:
            up = _quarters(h_part, ent, B, N)
            partic = up < pa
        else:
            partic = np.zeros((N, 0), bool)
        qt = q
        if self.sig_q > 0 and B:
            # D104: per-search quality factor of every modelled bidder (16-bit quarters of a QNOISE hash per 4 bidders;
            # default: re-hash of the PART hash -- the package version keys its own slot common.SLOT['QNOISE'])
            if h_qn is None:
                h_qn = [C._h64(np.asarray(h, dtype=np.uint64), 0x5EED0D104) for h in h_part]
            uq = _quarters(h_qn, ent, B, N) + 0.5 / 65536.0
            fac = np.exp(self.sig_q * _sp_ndtri(uq))
            sc = sc * fac
            qt = q * fac
            groups = None                                   # rows of one term no longer share the static order
        K = np.minimum(np.searchsorted(self.cumpmf, C._u53(h_nout), side='right'), KMAX)
        # top-S outsider order statistics in uniform space, then ln scores (exact inverse normal)
        lout = np.full((N, S), -np.inf)
        U = np.ones(N)
        lc = math.log(cidx)
        for i in range(S):
            ok = K > i
            ui = C._u53(h_out[i])
            U = U * np.where(ok, np.maximum(ui, 1e-300) ** (1.0 / np.maximum(K - i, 1)), 1.0)
            lv = self.mu + self.sigma * _sp_ndtri(np.clip(U, 1e-300, 1 - 1e-16)) + lc
            lout[:, i] = np.where(ok, lv, -np.inf)
        with np.errstate(divide='ignore'):
            lsc = np.log(np.maximum(sc, 1e-300))
        # static order of the modelled bidders per row (score descending, lower index first on ties)
        if not B:
            perm = np.zeros((N, 0), int)
            inv = perm
        elif groups is not None:
            gu, gi, ginv = np.unique(np.asarray(groups), return_index=True, return_inverse=True)
            pg = np.lexsort((np.broadcast_to(np.arange(B), (len(gu), B)), -lsc[gi]), axis=-1)
            perm = pg[ginv]
            inv = np.argsort(pg, axis=1)[ginv]
        else:
            perm = np.lexsort((np.broadcast_to(np.arange(B), sc.shape), -lsc), axis=-1)
            inv = np.argsort(perm, axis=1)
        ls_s = np.take_along_axis(lsc, perm, 1)
        pt_s = np.take_along_axis(partic, perm, 1)
        nab_s = np.cumsum(pt_s, axis=1) - pt_s                                           # participating above
        vals = np.where(pt_s, ls_s, -np.inf)
        if B:
            rev = np.maximum.accumulate(vals[:, ::-1], axis=1)[:, ::-1]                  # max over positions >= i
            mb_s = np.concatenate([rev[:, 1:], np.full((N, 1), -np.inf)], axis=1)         # max over positions > i
        else:
            mb_s = np.zeros((N, 0))
        mabove = np.take_along_axis(nab_s, inv, 1)
        mod_below = np.take_along_axis(mb_s, inv, 1)
        lscp = np.where(partic, lsc, -np.inf)
        nout_above = (lout[:, None, :] > lscp[:, :, None]).sum(-1)                        # [N, B]
        rank = nout_above + mabove
        shown = partic & (rank < S)
        slot = np.where(shown, rank + 1, 0)
        xo = np.minimum(nout_above, S - 1)
        out_below = np.take_along_axis(lout, xo, axis=1)
        out_below = np.where(nout_above < np.minimum(K[:, None], S), out_below, -np.inf)
        nxt = np.exp(np.maximum(out_below, mod_below))
        cpc = np.where(shown, np.maximum(nxt / qt, self.r_min), 0.0)
        # clicks per slot
        uc = np.stack([C._u16(h_click, m) for m in range(S)], axis=1)                     # [N, S]
        ucb = np.take_along_axis(uc, np.clip(slot - 1, 0, S - 1), axis=1)                # [N, B]
        if u_click_override is not None and override_bidder is not None and B:
            ov = np.asarray(u_click_override, float)
            ob = np.broadcast_to(np.asarray(override_bidder, np.int64), (N,))
            use = np.isfinite(ov) & (ob >= 0)
            if use.any():
                ucb = ucb.copy()
                r = np.flatnonzero(use)
                ucb[r, ob[r]] = ov[r]
        ctr = np.minimum(1.0, self.ctr1 * self.wdec[np.clip(slot - 1, 0, S - 1)] * q)
        click = shown & (ucb < ctr)
        # first-slot cpc (any occupant): top modelled if it is in slot 1, else the top outsider
        top_mod = (slot == 1)
        has_mod = top_mod.any(1)
        first_cpc = (cpc * top_mod).sum(1)
        best_mod = lscp.max(1) if B else np.full(N, -np.inf)
        o_next = np.exp(np.maximum(np.where(K > 1, lout[:, 1], -np.inf), best_mod))
        o_cpc = np.maximum(o_next / self.q_out, self.r_min)
        first_cpc = np.where(has_mod, first_cpc, np.where(K > 0, o_cpc, np.nan))
        return slot, click, cpc, first_cpc


def _quarters(hashes, ent, B, N):
    """[N, B] 16-bit uniforms: column b takes quarter e % 4 of hashes[e // 4] with e = b (ent None) or ent[:, b]."""
    if ent is None:
        return np.stack([C._u16(hashes[b // 4], b % 4) for b in range(B)], axis=1)
    H = np.stack([np.asarray(h, dtype=np.uint64) for h in hashes], axis=0)                 # [G, N]
    rows = np.arange(N)
    out = np.empty((N, B))
    for b in range(B):
        e = ent[:, b]
        h = H[e // 4, rows]
        out[:, b] = ((h >> (np.uint64(16) * (e % 4).astype(np.uint64))) & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
    return out


def _cidx(paths, t):
    if paths is None:
        return 1.0
    try:
        return float(paths.s['cpc_index'][paths.ix(t)])
    except (KeyError, AttributeError, TypeError):
        return 1.0


def make_auctions(cw, paths, t):
    """one Auction per term of the category for day t (mu_bid shifted by ln cpc_index[t])."""
    par = cw.params
    cidx = _cidx(paths, t)
    mu = float(par.mu_bid) + math.log(cidx)
    sg = float(par.sigma_bid) if np.isfinite(par.sigma_bid) else float(INVENTED['sigma_bid'])
    kb = float(par.kbar) if np.isfinite(par.kbar) else float(INVENTED['kbar'])
    ctr1, dec, rmin, sl = INVENTED['ctr1'], INVENTED['ctr_decay'], INVENTED['r_min'], SPEC['slots']
    # speed (exact): the two Auction objects are cached by their exact parameters (incl. the D104 noise sd read at
    # construction); Auction is never mutated after construction (q_out is set here), so the results are bitwise
    # identical
    key = (mu, sg, kb, float(ctr1), float(dec), float(rmin), int(sl), float(MODULE_INVENTED['score_noise_sd'][0]))
    pair = _AUC_CACHE.get(key)
    if pair is None:
        head = Auction(mu, sg, kb, ctr1, dec, rmin, sl)
        brand = Auction(mu + math.log(SPEC['brand_quality_other']), sg, kb, ctr1, dec, rmin, sl)
        brand.q_out = SPEC['brand_quality_other']
        if len(_AUC_CACHE) >= 64:
            _AUC_CACHE.clear()
        pair = _AUC_CACHE[key] = (head, brand)
    head, brand = pair
    nterm = HEAD + cw.shops.S
    return [head] * HEAD + [brand] * (nterm - HEAD)


_AUC_CACHE = {}
_TS_CACHE = {}                          # speed (exact): score-only parts of Auction.term_stats
_TSN_CACHE = {}                         # speed (exact): score-only parts of Auction.term_stats_noisy (D104)


def _term_of_shop(s):
    return HEAD + int(s)


def term_bidders(cw, market, term_idx, t, our_quality):
    """(shop indices [B], bids [B], qualities [B]) of the modelled bidders on a term (brand multipliers applied; ours only
    if the store can take orders)."""
    ab, sd = market.ads, market.shops
    i = int(term_idx)
    rmin = INVENTED['r_min']
    shops, bids, quals = [], [], []
    if i < HEAD:
        if bool(sd.store_open[0]) and ab.bid[i, 0] >= rmin and ab.budget[i, 0] > 0:
            shops.append(0), bids.append(float(ab.bid[i, 0])), quals.append(float(our_quality))
        for s in range(1, sd.S):
            if sd.active[s] and ab.bid[i, s] >= rmin and ab.budget[i, s] > 0:
                shops.append(s), bids.append(float(ab.bid[i, s])), quals.append(1.0)
    else:
        b = i - HEAD
        if bool(sd.store_open[0]) and ab.bid[i, 0] >= rmin and ab.budget[i, 0] > 0:
            mult = SPEC['brand_quality_own'] if b == 0 else SPEC['brand_quality_other']
            shops.append(0), bids.append(float(ab.bid[i, 0])), quals.append(float(our_quality) * mult)
    return np.array(shops, int), np.array(bids, float), np.array(quals, float)


@dataclass
class DayAds:
    """Per category per day (rev 2).  stats {term index: term_stats dict}; throttle [nterm, S]; searches_exp [nterm];
    bidders {term index: shop index array}; spend / clicks [nterm, S] accumulate during T6 (sampled charges of our
    candidates and occasions + expected charges of unsampled searches + rivals' expected charges); impressions_w
    [nterm, S] = expected slot-weighted impressions for G (D63), filled by impressions_head after T6;
    sampled_impressions [nterm] (ours, attribution only); extra."""
    stats: Dict[int, Any]
    throttle: np.ndarray
    searches_exp: np.ndarray
    bidders: Dict[int, np.ndarray]
    spend: np.ndarray
    clicks: np.ndarray
    impressions_w: np.ndarray
    sampled_impressions: np.ndarray
    extra: Dict[str, Any] = field(default_factory=dict)


def throttle(budget, spend_per_search, expected_searches):
    """min(1, budget / (spend_per_search x expected_searches)) (0 if no budget)."""
    b = np.asarray(budget, float)
    es = np.asarray(spend_per_search, float) * np.asarray(expected_searches, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        th = np.where(es > 0, np.minimum(1.0, b / np.where(es > 0, es, 1.0)), 1.0)
    th = np.where(b > 0, th, 0.0)
    return float(th) if th.ndim == 0 else th


def _stats_view(st, k, nb):
    """per-term dict view of a batched term_stats result (row k, first nb bidders)."""
    return dict(pslot=st['pslot'][k, :nb], ecpc=st['ecpc'][k, :nb], ctr=st['ctr'][k, :nb], click=st['click'][k, :nb],
                spend=st['spend'][k, :nb], reach_w=st['reach_w'][k, :nb], g_w=st['g_w'][k, :nb],
                part=st['part'][k, :nb])


def _bidder_table(cw, market, t, our_quality, ads_off, terms):
    """padded bidder arrays for a list of term indices: shops [T, Bmax] (-1 pad), scores, quals, budgets."""
    rows = []
    for i in terms:
        sh, bd, ql = term_bidders(cw, market, i, t, our_quality)
        if ads_off and len(sh):
            keep = sh != 0
            sh, bd, ql = sh[keep], bd[keep], ql[keep]
        rows.append((sh, bd, ql))
    Bm = max([len(r[0]) for r in rows] + [1])
    T = len(terms)
    shops = np.full((T, Bm), -1, int)
    sc = np.full((T, Bm), 1e-12)
    ql = np.ones((T, Bm))
    for a, (sh, bd, qq) in enumerate(rows):
        n = len(sh)
        shops[a, :n], sc[a, :n], ql[a, :n] = sh, bd * qq, qq
    return shops, sc, ql


def _solve_throttles(auc, shops, sc, ql, budgets, searches, cidx, part0=None, n_iter=None):
    """fixed point of the participation probabilities of a batch of terms (same auction parameters):
    pa_b = min(1, budget_b / (searches x E[spend per search of b at full own participation | others' pa])).
    Open problem 2 (speed): Anderson acceleration (depth throttle_anderson) of the plain iteration, whose contraction
    factor is 0.4-0.5 on realistic_world (4 plain passes left |d pa| ~ 1e-3 > throttle_tol); the stats are those of
    the returned participation."""
    n_iter = MODULE_INVENTED['throttle_iter'][0] if n_iter is None else n_iter
    mA = int(MODULE_INVENTED['throttle_anderson'][0])
    tol = MODULE_INVENTED['throttle_tol'][0]
    valid = shops >= 0
    pa = np.where(valid, 1.0, 0.0) if part0 is None else np.where(valid, part0, 0.0)
    st = None
    X, F = [], []
    for it in range(n_iter):
        st = auc.term_stats(sc, ql, cidx, part=pa)
        with np.errstate(divide='ignore', invalid='ignore'):
            sps_full = np.where(pa > 0, st['spend'] / np.where(pa > 0, pa, 1.0), 0.0)
        # spend at full own participation: recompute where the bidder is currently fully throttled out
        zero = valid & (pa <= 0)
        if zero.any():
            pa1 = np.where(zero, 1.0, pa)
            st1 = auc.term_stats(sc, ql, cidx, part=pa1)
            sps_full = np.where(zero, st1['spend'], sps_full)
        new = np.where(valid, throttle(budgets, sps_full, searches[:, None]), 0.0)
        res = new - pa
        if np.max(np.abs(res), initial=0.0) < tol:
            break
        X.append(pa[valid].copy())
        F.append(res[valid].copy())
        nxt = new[valid]
        if mA > 0 and len(X) > 1:
            k = min(mA, len(X) - 1)
            dX = np.array([X[-i] - X[-i - 1] for i in range(1, k + 1)]).T
            dF = np.array([F[-i] - F[-i - 1] for i in range(1, k + 1)]).T
            try:
                gam = np.linalg.lstsq(dF, F[-1], rcond=None)[0]
                cand = nxt - (dX + dF) @ gam
                if np.all(np.isfinite(cand)):
                    nxt = cand
            except np.linalg.LinAlgError:
                pass
        pa = pa.copy()
        pa[valid] = np.clip(nxt, 0.0, 1.0)
    else:
        st = auc.term_stats(sc, ql, cidx, part=pa)
    return pa, st


def prepare_ads(world, cw, market, paths, t, st, our_quality, ads_off=False, resolve_bids=True, rival_cm=None,
                record_stats=True, run_seed=None):
    """T4 step 2 (D95): bidders and term stats per term, throttles from budgets and expected spend at st.searches_exp,
    rival budgets and bids (weekly re-solve with solve_rival_bids).  st: demand.DayState.  Returns DayAds.

    Optional (WP4): resolve_bids=False is the pure mode (expected engine / calibration measurements): rival bids are
    not re-solved and nothing in the market is written;
    rival_cm [S] = rivals.RivalMarket.contribution_margin(market, t) for the DS budget (fallback: s11.1 identity);
    record_stats=False skips the first-slot CPC samples of the keyword tool; run_seed for Purpose.AUCTION_STATS
    (default st.extra['run_seed'])."""
    ab, sd = market.ads, market.shops
    S = sd.S
    nterm = len(ab.terms)
    aucs = make_auctions(cw, paths, t)
    cidx = 1.0                                                       # cpc_index is inside mu (make_auctions)
    sexp = np.asarray(st.searches_exp, float)
    if run_seed is None:
        run_seed = st.extra.get('run_seed', 0)
    # ---- weekly rival budgets and bids (D35, D83)
    if resolve_bids and C.weekday(t) == INVENTED['rival_bid_resolve_weekday'] and market.extra.get('ads_resolved_day') != t:
        R = np.arange(S)
        idx = (int(t) - 1 - np.arange(28)) % sd.revenue_ring.shape[0]
        rev28 = sd.revenue_ring[idx].mean(0)
        cm = _rival_cm(cw, market) if rival_cm is None else np.asarray(rival_cm, float)
        e_LR = float(world.targets.get('e_LR', 0.05)) if world is not None else 0.05
        bud = rival_budgets(cw, market, rev28, cm, e_LR, sexp)
        bids, diag = solve_rival_bids(cw, market, aucs, bud, sexp, bids0=ab.bid.copy(),
                                      tol=MODULE_INVENTED['sim_bid_tol'][0])
        riv = (R >= 1)
        ab.budget[:HEAD, riv] = bud[:HEAD, riv]
        ab.bid[:HEAD, riv] = bids[:HEAD, riv]
        market.extra['ads_resolved_day'] = t
        market.extra['ads_resolve_diag'] = diag
    # ---- learning period detection (D12; daily mode only -- resolve_bids=False never mutates the market)
    if resolve_bids:
        last = market.extra.get('ads_last_bid0')
        cur = ab.bid[:, 0].copy()
        if last is not None and len(last) == len(cur):
            with np.errstate(divide='ignore', invalid='ignore'):
                rel = np.where(last > 0, np.abs(cur / np.where(last > 0, last, 1.0) - 1.0),
                               np.where(cur > 0, np.inf, 0.0))
            ch = rel > INVENTED['learning_bid_change']
            ab.bid_changed_day[ch] = t
        market.extra['ads_last_bid0'] = cur
    learning = (int(t) - ab.bid_changed_day) < SPEC['learning_days']
    # ---- head terms (one batch, same auction parameters)
    heads = list(range(HEAD))
    sh_h, sc_h, ql_h = _bidder_table(cw, market, t, our_quality, ads_off, heads)
    bud_h = np.where(sh_h >= 0, ab.budget[np.arange(HEAD)[:, None], np.maximum(sh_h, 0)], 0.0)
    th_prev = market.extra.get('ads_th_prev')
    part0 = None
    if th_prev is not None and th_prev.shape == (nterm, S):
        part0 = np.where(sh_h >= 0, th_prev[np.arange(HEAD)[:, None], np.maximum(sh_h, 0)], 1.0)
        part0 = np.where(part0 > 0, part0, 1.0)
    pa_h, st_h = _solve_throttles(aucs[0], sh_h, sc_h, ql_h, bud_h, sexp[:HEAD], cidx, part0)
    pa_h = np.where(sh_h >= 0, pa_h, 0.0)
    thr = np.zeros((nterm, S))
    stats, bidders = {}, {}
    for k in heads:
        nb = int((sh_h[k] >= 0).sum())
        bidders[k] = sh_h[k, :nb].copy()
        stats[k] = _stats_view(st_h, k, nb)
        thr[k, sh_h[k, :nb]] = pa_h[k, :nb]
    # ---- brand terms with a bid of ours
    br = [i for i in range(HEAD, nterm) if ab.bid[i, 0] >= INVENTED['r_min'] and ab.budget[i, 0] > 0
          and bool(sd.store_open[0]) and not ads_off]
    brand_batch = None
    if br:
        sh_b, sc_b, ql_b = _bidder_table(cw, market, t, our_quality, ads_off, br)
        bud_b = np.where(sh_b >= 0, ab.budget[np.array(br)[:, None], np.maximum(sh_b, 0)], 0.0)
        pa_b, st_b = _solve_throttles(aucs[HEAD], sh_b, sc_b, ql_b, bud_b, sexp[br], cidx)
        for a, i in enumerate(br):
            nb = int((sh_b[a] >= 0).sum())
            bidders[i] = sh_b[a, :nb].copy()
            stats[i] = _stats_view(st_b, a, nb)
            thr[i, sh_b[a, :nb]] = pa_b[a, :nb]
        brand_batch = dict(terms=br, shops=sh_b, sc=sc_b, ql=ql_b, part=np.where(sh_b >= 0, pa_b, 0.0),
                           row={i: a for a, i in enumerate(br)})
    for i in range(nterm):
        if i not in stats:
            bidders[i] = np.zeros(0, int)
            stats[i] = None
    if resolve_bids:
        market.extra['ads_th_prev'] = thr.copy()
    da = DayAds(stats=stats, throttle=thr, searches_exp=sexp.copy(), bidders=bidders, spend=np.zeros((nterm, S)),
                clicks=np.zeros((nterm, S)), impressions_w=np.zeros((nterm, S)), sampled_impressions=np.zeros(nterm),
                extra=dict(auctions=aucs, cidx=cidx, learning=learning, our_quality=float(our_quality),
                           head_batch=dict(shops=sh_h, sc=sc_h, ql=ql_h, part=pa_h), brand_batch=brand_batch, day=int(t),
                           terms=list(ab.terms), ads_off=bool(ads_off)))
    if record_stats:
        _record_first_slot(world, cw, market, da, t, run_seed)
    return da


def _rival_cm(cw, market):
    """fallback contribution margin per shop (s11.1 identity: keep P - F - den c_D over P, sales-weighted)."""
    it, dy, par = cw.items, market.items, cw.params
    S = cw.shops.S
    shop = np.where(it.owner < 0, 0, it.owner)
    cost = market.rival_cost if market.rival_cost is not None else it.m
    keep = par.keep if np.isfinite(par.keep) else 1 - SPEC['return_rate'][cw.c] - SPEC['pay_pct']
    den = par.den if np.isfinite(par.den) else 1 - SPEC['return_rate'][cw.c] * (1 - SPEC['u_nr'])
    P = dy.regular_P if np.all(np.isfinite(dy.regular_P[dy.listed])) else dy.P
    w = dy.units_ring.sum(0) * dy.listed * (it.owner > 0)
    contrib = np.nan_to_num((keep * P - it.F - den * cost) * w)
    rev = np.nan_to_num(P * w)
    num = np.bincount(shop, weights=contrib, minlength=S)
    dn = np.bincount(shop, weights=rev, minlength=S)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(dn > 0, num / np.where(dn > 0, dn, 1.0), 0.0)


def _record_first_slot(world, cw, market, da, t, run_seed):
    """Purpose.AUCTION_STATS: sampled first-slot CPCs of every term with searches (keyword tool, s17); one batched
    sample call for the head terms and one for the brand terms."""
    n = MODULE_INVENTED['auction_stats_per_term'][0]
    ab = market.ads
    ws = int(world.seed) if world is not None else 0
    nterm = len(ab.terms)
    if len(ab.first_slot_cpc) != nterm:
        ab.first_slot_cpc = [[] for _ in range(nterm)]
    win = MODULE_INVENTED['auction_stats_window'][0]
    m = np.minimum(n, np.round(np.asarray(da.searches_exp, float))).astype(np.int64)
    m = np.maximum(m, 0)
    for grp in (np.arange(HEAD), np.arange(HEAD, nterm)):
        terms = grp[m[grp] > 0]
        if not len(terms):
            continue
        tt = np.repeat(terms, m[terms])
        loc = np.arange(len(tt)) - np.repeat(np.cumsum(m[terms]) - m[terms], m[terms])
        ids = (tt.astype(np.uint64) << np.uint64(20)) | loc.astype(np.uint64)
        key = C.stream_key(ws, run_seed, t, C.Purpose.AUCTION_STATS, 0)
        h = [C.hashes(key, ids * np.uint64(8) + np.uint64(r)) for r in range(8)]
        sc, ql, pa = _padded_rows(da, tt)
        shp = _padded_shops(da, tt)
        auc = da.extra['auctions'][int(terms[0])]
        # DA-4: participation / noise uniforms by shop index; groups beyond the first three are re-hashes
        ng = max((int(market.shops.S) + 3) // 4, 3)
        hp = [h[0], h[1], h[2]] + [C._h64(h[g % 3], 0x9A27 + g) for g in range(3, ng)]
        hq = [C._h64(x, 0x0D104) for x in hp]
        _, _, _, fc = auc.sample(hp, h[3], [h[4], h[5], h[6], h[7]], h[7] ^ h[0], sc, ql, pa,
                                 groups=tt, h_qn=hq, shops=shp)
        for i in terms.tolist():
            v = fc[tt == i]
            v = v[np.isfinite(v)]
            lst = ab.first_slot_cpc[i]
            lst.append((int(t), v.astype(np.float32)))
            while lst and lst[0][0] <= t - win:
                lst.pop(0)


def _padded_rows(da, terms):
    """per-search padded bidder tables (scores, qualities, participation) [N, Bmax] for an array of term indices that
    are all head terms or all brand terms (padding / terms without bidders: participation 0)."""
    terms = np.asarray(terms, np.int64)
    if len(terms) and terms[0] < HEAD:
        b = da.extra['head_batch']
        return b['sc'][terms], b['ql'][terms], b['part'][terms]
    bb = da.extra['brand_batch']
    N = len(terms)
    if bb is None:
        return np.full((N, 1), 1e-12), np.ones((N, 1)), np.zeros((N, 1))
    rowmap = bb['row']
    r = np.array([rowmap.get(int(i), -1) for i in terms.tolist()], np.int64)
    ok = r >= 0
    rr = np.maximum(r, 0)
    sc = np.where(ok[:, None], bb['sc'][rr], 1e-12)
    ql = np.where(ok[:, None], bb['ql'][rr], 1.0)
    pa = np.where(ok[:, None], bb['part'][rr], 0.0)
    return sc, ql, pa


def _padded_shops(da, terms):
    """[N, Bmax] shop index of every padded bidder column (-1 pad) for the rows of _padded_rows."""
    terms = np.asarray(terms, np.int64)
    if len(terms) and terms[0] < HEAD:
        return da.extra['head_batch']['shops'][terms]
    bb = da.extra['brand_batch']
    N = len(terms)
    if bb is None:
        return np.full((N, 1), -1, np.int64)
    r = np.array([bb['row'].get(int(i), -1) for i in terms.tolist()], np.int64)
    return np.where((r >= 0)[:, None], bb['shops'][np.maximum(r, 0)], -1)


def _quals_of(da, i, sh):
    """qualities of the bidders of term i (from the batched tables)."""
    if i < HEAD:
        b = da.extra['head_batch']
        return b['ql'][i, :len(sh)]
    bb = da.extra['brand_batch']
    a = bb['terms'].index(i)
    return bb['ql'][a, :len(sh)]


def _scores_of(da, i, sh):
    if i < HEAD:
        b = da.extra['head_batch']
        return b['sc'][i, :len(sh)]
    bb = da.extra['brand_batch']
    a = bb['terms'].index(i)
    return bb['sc'][a, :len(sh)]


def shared_term_throttle(dayads_by_cat, term, shop, budget):
    """D76: one participation probability for a term that lives in several category books (our brand term):
    min(1, budget / sum_c expected spend_c at full participation); written into every DayAds' throttle."""
    books = list(dayads_by_cat.values()) if isinstance(dayads_by_cat, dict) else list(dayads_by_cat)
    if isinstance(dayads_by_cat, dict):
        books = [dayads_by_cat[c] for c in sorted(dayads_by_cat)]
    tot = 0.0
    found = []
    for da in books:
        terms = da.extra.get('terms', [])
        if tuple(term) not in [tuple(x) for x in terms]:
            continue
        i = [tuple(x) for x in terms].index(tuple(term))
        sh = da.bidders.get(i, np.zeros(0, int))
        if shop not in list(sh):
            continue
        b = list(sh).index(shop)
        auc = da.extra['auctions'][i]
        sc, ql = _scores_of(da, i, sh), _quals_of(da, i, sh)
        pa = np.array(da.stats[i]['part'], float).copy()
        pa[b] = 1.0
        st1 = auc.term_stats(sc, ql, da.extra['cidx'], part=pa)
        tot += float(st1['spend'][b]) * float(da.searches_exp[i])
        found.append((da, i, b, sc, ql, pa))
    th = throttle(float(budget), tot, 1.0) if tot > 0 else (1.0 if budget > 0 else 0.0)
    for da, i, b, sc, ql, pa in found:
        pa = pa.copy()
        pa[b] = th
        st2 = da.extra['auctions'][i].term_stats(sc, ql, da.extra['cidx'], part=pa)
        da.stats[i] = dict(pslot=st2['pslot'], ecpc=st2['ecpc'], ctr=st2['ctr'], click=st2['click'], spend=st2['spend'],
                           reach_w=st2['reach_w'], g_w=st2['g_w'], part=st2['part'])
        da.throttle[i, shop] = th
        bb = da.extra.get('brand_batch') if i >= HEAD else da.extra.get('head_batch')
        if bb is not None:
            if i >= HEAD:
                bb['part'][bb['row'][i], b] = th
            else:
                bb['part'][i, b] = th
    return th


def bid_to_spend(auction, budget, expected_searches, other_scores, other_qualities, quality, cidx, bid_cap=25.0):
    """lowest bid whose expected spend at the expected volume reaches the budget (bisection on ln bid; capped).
    Scalar reference implementation (tests); production code uses solve_rival_bids."""
    rmin = auction.r_min
    os_, oq = np.asarray(other_scores, float), np.asarray(other_qualities, float)

    def spend(b):
        sc = np.r_[b * quality, os_]
        ql = np.r_[quality, oq]
        return float(auction.term_stats(sc, ql, cidx)['spend'][0]) * expected_searches

    if budget <= 0:
        return 0.0
    if spend(bid_cap) < budget:
        return float(bid_cap)
    if spend(rmin) >= budget:
        return float(rmin)
    lo, hi = math.log(rmin), math.log(bid_cap)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if spend(math.exp(mid)) < budget:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return math.exp(hi)


def _bid_part(v, lmin):
    """D35 rev 3: one monotone variable per rival and term: v >= ln r_min -> bid e^v at full participation; v < ln r_min
    -> bid r_min with participation e^(v - ln r_min) (the throttle continues the spend curve below the reserve)."""
    return np.exp(np.maximum(v, lmin)), np.exp(np.minimum(v - lmin, 0.0))


def joint_newton(auc, target, act, v0, fsc, fq, fpa, q=None, tol=None, max_iter=None, h=1e-5, jac_every=3, J0=None):
    """D35 rev 3: joint lowest spending bids of the rivals on a batch of terms (same auction).  target [T, B] budget per
    expected search; act [T, B] the solving rivals; fsc / fq / fpa [T, B] fixed bidders (our bid: score, quality,
    participation; 0 participation = absent).  Newton on F = ln spend - ln target in v (_bid_part) with the forward-
    difference Jacobian refreshed every `jac_every` iterations; active set at the $25 cap (v = ln 25 and F < 0).
    Returns v, info."""
    T, B = target.shape
    tol = MODULE_INVENTED['joint_bid_tol'][0] if tol is None else tol
    max_iter = MODULE_INVENTED['joint_bid_iter'][0] if max_iter is None else max_iter
    lmin, lmax = math.log(INVENTED['r_min']), math.log(SPEC['bid_cap'])
    q = np.ones((T, B)) if q is None else q
    ltg = np.log(np.where(act, np.maximum(target, 1e-300), 1.0))
    v = np.where(act, np.minimum(v0, lmax), 0.0)

    def build(vv, a_, q_, fs_, fq_, fp_):
        bid, th = _bid_part(vv, lmin)
        return np.where(a_, bid * q_, np.where(fp_ > 0, fs_, 1e-12)), np.where(a_, q_, fq_), np.where(a_, th, fp_)
    hist = []
    J = None if J0 is None or np.shape(J0) != (T, B, B) else np.array(J0, copy=True)
    fresh = J is None
    for it in range(max_iter):
        sc, qq, pa = build(v, act, q, fsc, fq, fpa)
        sp = auc.term_stats(sc, qq, 1.0, part=pa)['spend']
        F = np.where(act, np.log(np.maximum(sp, 1e-300)) - ltg, 0.0)
        capped = act & (v >= lmax - 1e-12) & (F < 0)
        free = act & ~capped
        err = float(np.max(np.abs(np.where(free, F, 0.0)), initial=0.0))
        hist.append(err)
        if err < tol:
            break
        stall = len(hist) > 1 and hist[-1] > 0.5 * hist[-2]
        if J is None or (fresh and it % jac_every == 0) or stall:
            fresh = True
            V = np.repeat(v[:, None, :], B, axis=1) + h * np.eye(B)[None]
            sc2, qq2, pa2 = build(V, act[:, None], q[:, None], fsc[:, None], fq[:, None], fpa[:, None])
            sp2 = auc.term_stats(sc2, qq2, 1.0, part=pa2)['spend']                       # [T, B(pert), B(resp)]
            J = np.swapaxes((np.log(np.maximum(sp2, 1e-300)) - np.log(np.maximum(sp, 1e-300))[:, None, :]) / h, 1, 2)
        dv = np.zeros((T, B))
        for t in range(T):
            fr = np.flatnonzero(free[t])
            if not len(fr):
                continue
            Jt = J[t][np.ix_(fr, fr)].copy()
            dg = np.diag(Jt)
            # own spend saturates in slot 1 (d ln spend / d ln bid -> 0): floor the own derivative so a rival whose
            # budget exceeds the top-slot spend walks to the $25 cap instead of stalling
            np.fill_diagonal(Jt, np.maximum(dg, 0.05))
            try:
                d = -np.linalg.solve(Jt, F[t, fr])
            except np.linalg.LinAlgError:
                d = -F[t, fr] / np.maximum(dg, 0.05)
            if not np.all(np.isfinite(d)):
                d = -F[t, fr] / np.maximum(dg, 0.05)
            dv[t, fr] = d
        dv = np.clip(dv, -1.0, 1.0)                                  # per-bidder step limit in ln bid
        v = np.where(act, np.minimum(v + dv, lmax), v)
    return v, dict(iterations=len(hist), err=hist[-1] if hist else 0.0, hist=hist, J=J)


def solve_rival_bids(cw, market, auctions, budgets, searches_exp, bids0=None, tol=None, max_iter=30, joint=None,
                     newton_iter=None, diag=True):
    """D35 rev 3: with the D104 smooth auction (sig_q > 0, joint None or 'smooth') every rival's head-term
    bid is the lowest bid that spends its term budget at the expected volume IN THE JOINT AUCTION with every other
    modelled bidder (other rivals at their solved bids, ours fixed at its bid and yesterday's throttle): one system per
    term, solved by joint_newton in v (bid, or participation below r_min), warm-started from market.extra
    ['ads_rival_v'].  Spend = budget (to tol) for every rival that is not at the $25 cap.  tol is the |ln spend - ln
    budget| tolerance (None: MODULE_INVENTED joint_bid_tol).  Writes market.extra ads_rival_v / ads_rival_part.
    joint=False / True: the rev-2 independent / best-response solves (deterministic scores)."""
    if joint is None:
        joint = 'smooth' if auctions[0].sig_q > 0 else False
    if joint != 'smooth':
        return _solve_rival_bids_rev2(cw, market, auctions, budgets, searches_exp, bids0, 1e-4 if tol is None else tol,
                                      max_iter, bool(joint), diag=diag)
    sd = market.shops
    S = sd.S
    nterm = len(market.ads.terms)
    auc = auctions[0]
    rmin, cap = INVENTED['r_min'], SPEC['bid_cap']
    lmin = math.log(rmin)
    bud = np.asarray(budgets, float)
    out = np.zeros((nterm, S)) if bids0 is None else np.array(bids0, float, copy=True)
    out[HEAD:, 1:] = 0.0
    sexp = np.asarray(searches_exp, float)[:HEAD]
    act = np.zeros((HEAD, S), bool)
    act[:, 1:] = (bud[:HEAD, 1:] > 0) & sd.active[None, 1:] & (sexp[:, None] > 0)
    ours = (market.ads.bid[:HEAD, 0] >= rmin) & (market.ads.budget[:HEAD, 0] > 0) & bool(sd.store_open[0])
    q0 = float(market.shops.ad_quality[0]) if np.isfinite(market.shops.ad_quality[0]) else 1.0
    th_prev = market.extra.get('ads_th_prev')
    p0 = np.ones(HEAD)
    if th_prev is not None and np.shape(th_prev) == (nterm, S):
        p0 = np.where(th_prev[:HEAD, 0] > 0, th_prev[:HEAD, 0], 1.0)
    fsc = np.zeros((HEAD, S))
    fq = np.ones((HEAD, S))
    fpa = np.zeros((HEAD, S))
    fsc[:, 0] = np.where(ours, market.ads.bid[:HEAD, 0] * q0, 0.0)
    fq[:, 0] = q0
    fpa[:, 0] = np.where(ours, p0, 0.0)
    v0 = market.extra.get('ads_rival_v')
    if v0 is None or np.shape(v0) != (HEAD, S):
        v0 = np.where(out[:HEAD] >= rmin, np.log(np.maximum(out[:HEAD], rmin)), math.log(0.5))
    v0 = np.where(np.isfinite(v0), v0, math.log(0.5))
    targ = np.where(act, bud[:HEAD] / np.maximum(sexp[:, None], 1e-300), 0.0)
    # open problem 2 (speed): the caller's tolerance is used as given -- the Sim's weekly re-solve (prepare_ads) passes
    # sim_bid_tol 1e-4 (|ln spend - ln budget| < 1e-4: spend within 0.01 % of the DS budget); the calibration steady
    # state passes ss_bid_tol 1e-9; None -> joint_bid_tol
    tol_ = MODULE_INVENTED['joint_bid_tol'][0] if tol is None else float(tol)
    v, info = joint_newton(auc, targ, act, v0, fsc, fq, fpa, tol=tol_, max_iter=newton_iter,
                           J0=market.extra.get('ads_rival_J'))
    market.extra['ads_rival_J'] = info['J']                     # chord Jacobian reused by the next (warm) solve
    bid, th = _bid_part(v, lmin)
    out[:HEAD, 1:] = np.where(act[:, 1:], bid[:, 1:], 0.0)
    vv = np.where(act, v, np.asarray(v0, float))
    market.extra['ads_rival_v'] = vv
    part = np.ones((HEAD, S))
    part[:, 0] = p0
    part = np.where(act, th, part)
    market.extra['ads_rival_part'] = part.copy()
    market.extra['ads_bids_solved'] = True
    return out, dict(iterations=info['iterations'], residual=info['err'], joint_underspend=0.0, at_jump=0,
                     max_change=0.0, part_change=0.0, warm=v0 is not None,
                     at_cap=int((act & (v >= math.log(cap) - 1e-12)).sum()),
                     below_floor=int((act & (v < lmin)).sum()), at_floor=int((act & (v < lmin)).sum()), hist=info['hist'])


def _solve_rival_bids_rev2(cw, market, auctions, budgets, searches_exp, bids0=None, tol=1e-4, max_iter=30, joint=False,
                           diag=True):
    """critique 27: all rivals' head-term bids at once -- vectorised bisection on ln bid over [terms, rivals] with warm
    starts bids0 (last week's bids), Gauss-Seidel over the rival-bid fixed point (each rival's spend depends on the others'
    bids) until max relative bid change < tol.  Returns bids [nterm, S] and a diag dict (iterations, residuals).

    WP4 implementation (see MODULE_SPEC_NOTES): by default (joint=False) every rival's bid on a head term is the LOWEST
    bid whose expected spend at full participation and the expected volume reaches its term budget against the
    outsiders and our (fixed) bid at yesterday's throttle -- the other rivals are not part of a rival's own solve.  This
    is one vectorised bracketing over all [terms, rivals] (Auction.own_spend), unique and continuous in mu_bid.  In the
    daily auctions the rivals do compete with each other; their throttles keep spend <= budget.
    joint=True: best-response iteration over [terms, rivals] including the other rivals at their bids and throttles,
    started below the solution (cold: r_min; warm: 0.8 x last week's bids).  With deterministic scores own spend jumps
    where ranks swap and this iteration can cycle (observed on fakes.realistic_world); it stops after max_iter sweeps.
    diag: iterations (sweeps), residual = largest relative error of the solved objective (exact term_stats; default:
    rival vs outsiders + us; joint: under-spend in the joint auction), joint_underspend = largest relative under-spend of
    a non-corner rival in the joint auction with every modelled bidder (the crowding-out of D35 in MODULE_SPEC_NOTES),
    at_jump = rivals whose spend in the joint auction exceeds 1.01 x budget (throttled daily), at_cap / at_floor,
    spend_rel_err (joint auction, per active (term, rival))."""
    sd = market.shops
    S = sd.S
    nterm = len(market.ads.terms)
    auc = auctions[0]
    rmin, cap = INVENTED['r_min'] * MODULE_INVENTED['rival_bid_floor_mult'][0], SPEC['bid_cap']
    lmin, lmax = math.log(rmin), math.log(cap)
    bud = np.asarray(budgets, float)
    out = np.zeros((nterm, S)) if bids0 is None else np.array(bids0, float, copy=True)
    out[HEAD:, 1:] = 0.0
    sexp = np.asarray(searches_exp, float)[:HEAD]
    act = np.zeros((HEAD, S), bool)
    act[:, 1:] = (bud[:HEAD, 1:] > 0) & sd.active[None, 1:] & (sexp[:, None] > 0)
    ours = (market.ads.bid[:HEAD, 0] >= INVENTED['r_min']) & (market.ads.budget[:HEAD, 0] > 0) & bool(sd.store_open[0])
    qual = np.ones(S)
    qual[0] = float(market.shops.ad_quality[0]) if np.isfinite(market.shops.ad_quality[0]) else 1.0
    th_prev = market.extra.get('ads_th_prev')
    part = np.ones((HEAD, S))
    if th_prev is not None and np.shape(th_prev) == (nterm, S):
        part[:, 0] = np.where(th_prev[:HEAD, 0] > 0, th_prev[:HEAD, 0], 1.0)
    warm = bool(market.extra.get('ads_bids_solved')) and bids0 is not None and joint
    start = MODULE_INVENTED['rival_bid_warm'][0]
    x = np.full((HEAD, S), lmin)
    if not joint:
        x = np.where(out[:HEAD] > 0, np.log(np.maximum(out[:HEAD], rmin)), math.log(0.5))
    elif warm:
        x = np.where(out[:HEAD] > 0, np.log(np.maximum(out[:HEAD] * start, rmin)), lmin)
    x[:, 0] = np.where(ours, np.log(np.maximum(market.ads.bid[:HEAD, 0], rmin)), -np.inf)
    targ = np.where(act, bud[:HEAD] / np.maximum(sexp[:, None], 1e-300), 0.0)            # spend per search
    kk, rr = np.nonzero(act)
    oth = np.array([[o for o in range(S) if o != r] for r in range(S)], np.int64)        # [S, S-1]
    prio = oth[rr] < rr[:, None] if len(rr) else np.zeros((0, S - 1), bool)          # ties: lower index ranks above
    G = MODULE_INVENTED['rival_bid_grid'][0]
    sweeps, chg = 0, np.inf
    live = act.copy()
    live[:, 0] = ours
    pch = 0.0
    if len(kk) and not joint:
        beta = targ[kk, rr]
        so = np.where(ours[kk], np.exp(np.where(np.isfinite(x[kk, 0]), x[kk, 0], lmin)) * qual[0], 0.0)[:, None]
        po = part[kk, 0][:, None]
        qo = np.full((len(kk), 1), qual[0])
        x0 = x[kk, rr]
        new = _bracket_root(auc, x0, lmin, lmax, beta, so, qo, po, G, tol, np.zeros((len(kk), 1), bool))
        chg = float(np.max(np.abs(new - x0)))
        x[kk, rr] = new
        sweeps = 1
    elif len(kk):
        beta = targ[kk, rr]
        for sweeps in range(1, max(1, int(max_iter)) + 1):
            xb = np.where(np.isfinite(x), np.exp(x), 0.0)
            sc_all = np.where(live, xb * qual[None, :], 0.0)                             # [HEAD, S]
            so = sc_all[kk[:, None], oth[rr]]                                             # [n, S-1]
            qo = qual[oth[rr]]
            po = part[kk[:, None], oth[rr]]
            x0 = x[kk, rr]
            new = _bracket_root(auc, x0, lmin, lmax, beta, so, qo, po, G, tol, prio)
            chg = float(np.max(np.abs(new - x0)))
            x[kk, rr] = new
            # rivals' throttles at the new bids (a rival at a rank jump is throttled and leaves its slot to the others)
            xb = np.exp(np.clip(x, lmin, lmax))
            sc_t = np.where(live, xb * qual[None, :], 1e-12)
            shp = np.where(live, np.arange(S)[None, :], -1)
            bud_t = np.where(live, np.where(np.arange(S)[None, :] == 0, market.ads.budget[:HEAD, 0][:, None],
                                            bud[:HEAD]), 0.0)
            pnew, _ = _solve_throttles(auc, shp, sc_t, np.broadcast_to(qual, sc_t.shape), bud_t, sexp, 1.0, part)
            pnew[:, 0] = part[:, 0]
            pch = float(np.max(np.abs(np.where(act, pnew - part, 0.0)), initial=0.0))
            part = np.where(act, pnew, part)
            if chg < tol and pch < MODULE_INVENTED['throttle_tol'][0]:
                break
    out[:HEAD, 1:] = np.where(act[:, 1:], np.exp(np.clip(x[:, 1:], lmin, lmax)), 0.0)
    market.extra['ads_bids_solved'] = True
    if not diag:                                         # speed (exact): callers that ignore the diag dict
        market.extra['ads_rival_part'] = part.copy()
        return out, dict(iterations=sweeps, max_change=chg, part_change=pch, warm=warm)
    # exact residual of the solution (term_stats at full rival participation)
    sc = np.where(out[:HEAD] > 0, out[:HEAD] * qual[None, :], 1e-12)
    sc[:, 0] = np.where(ours, market.ads.bid[:HEAD, 0] * qual[0], 1e-12)
    pa = np.where(out[:HEAD] > 0, part, 0.0)
    pa[:, 0] = np.where(ours, part[:, 0], 0.0)
    st = auc.term_stats(sc, np.broadcast_to(qual, sc.shape), 1.0, part=pa)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(act, st['spend'] / np.where(targ > 0, targ, 1.0) - 1.0, 0.0)
    inner = act & (out[:HEAD] > rmin * 1.0001) & (out[:HEAD] < cap * 0.9999)
    joint_under = float(np.max(np.maximum(0.0, -rel[inner]), initial=0.0))                # joint-auction under-spend
    at_jump = int((inner & (rel > 0.01)).sum())                                           # at a rank jump: throttled
    if joint:
        res = joint_under
    else:
        # residual of the own objective: rival r against the outsiders and our bid only (exact term_stats)
        res = 0.0
        if len(kk):
            sc2 = np.stack([np.where(ours[kk], market.ads.bid[kk, 0] * qual[0], 1e-12), out[kk, rr]], 1)
            q2 = np.stack([np.full(len(kk), qual[0]), np.ones(len(kk))], 1)
            p2 = np.stack([np.where(ours[kk], part[kk, 0], 0.0), np.ones(len(kk))], 1)
            sp2 = auc.term_stats(sc2, q2, 1.0, part=p2)['spend'][:, 1]
            ok2 = inner[kk, rr]
            if ok2.any():
                res = float(np.max(np.abs(sp2[ok2] / targ[kk, rr][ok2] - 1.0)))
    market.extra['ads_rival_part'] = part.copy()
    return out, dict(iterations=sweeps, residual=res, joint_underspend=joint_under, at_jump=at_jump, max_change=chg,
                     part_change=pch, warm=warm,
                     at_cap=int((act & (out[:HEAD] >= cap * 0.9999)).sum()),
                     at_floor=int((act & (out[:HEAD] <= rmin * 1.0001)).sum()),
                     spend_rel_err=rel[act].tolist())




def _bracket_root(auc, x0, lmin, lmax, beta, so, qo, po, G, tol, prio=None):
    """lowest ln bid x in [lmin, lmax] with own_spend(x) >= beta, per row.

    Speed (rev-2 deterministic path only; D35 rev 3 solves the D104 auction jointly): own_spend is non-decreasing in the own ln bid, so the root x* is unique and any bracketing
    method that returns the upper end `hi` of a bracket own_spend(lo) < beta <= own_spend(hi) with hi - lo < tol gives
    the nested-grid result (_bracket_root_grid) to within tol.  Phase 1 is the original +-w window (widened until it
    brackets, corners at r_min / cap as before) plus two inner points x0 -+ e0 (warm starts are usually within e0 of
    the root).  Phase 2 is a vectorised safeguarded secant on the active rows only: every step evaluates the two points
    c -+ e around the Illinois regula-falsi estimate c, with e = max(0.45 tol, min(w / 4, 2 |c - c_prev|)), and falls
    back to bisection when the bracket did not halve."""
    T = len(x0)
    q1 = np.ones(T)
    wd = MODULE_INVENTED['rival_bid_window'][0]
    x0 = np.clip(np.where(np.isfinite(x0), x0, lmin), lmin, lmax)
    d = 0.45 * float(tol)
    e0 = max(d, MODULE_INVENTED['rival_bid_inner'][0])
    efrac = MODULE_INVENTED['rival_bid_straddle'][0]
    lo, hi = np.maximum(x0 - wd, lmin), np.minimum(x0 + wd, lmax)
    # phase 1: window ends and two inner points around the warm start
    pi = np.stack([lo, np.clip(x0 - e0, lo, hi), np.clip(x0 + e0, lo, hi), hi], 1)
    spi = auc.own_spend(pi, q1, so, qo, po, prio=prio)
    sp = spi[:, [0, 3]]
    need_lo = (sp[:, 0] >= beta) & (lo > lmin)
    need_hi = (sp[:, 1] < beta) & (hi < lmax)
    for _ in range(6):
        if not need_lo.any() and not need_hi.any():
            break
        w = hi - lo
        lo = np.where(need_lo, np.maximum(lmin, lo - 3 * w), lo)
        hi = np.where(need_hi, np.minimum(lmax, hi + 3 * w), hi)
        sp = auc.own_spend(np.stack([lo, hi], 1), q1, so, qo, po, prio=prio)
        need_lo = (sp[:, 0] >= beta) & (lo > lmin)
        need_hi = (sp[:, 1] < beta) & (hi < lmax)
        spi = None
    if need_lo.any() or need_hi.any():                     # bracket not verified (never on the [ln r_min, ln 25] range)
        return _bracket_root_grid(auc, x0, lmin, lmax, beta, so, qo, po, G, tol, prio)
    at_floor = sp[:, 0] >= beta
    at_cap = sp[:, 1] < beta
    corner = at_floor | at_cap
    with np.errstate(divide='ignore', invalid='ignore'):
        lbeta = np.log(np.where(beta > 0, beta, 1e-300))
        flo = np.log(np.maximum(sp[:, 0], 1e-300)) - lbeta  # < 0 on non-corner rows (ln spend - ln budget/search)
        fhi = np.log(np.maximum(sp[:, 1], 1e-300)) - lbeta  # >= 0
    if spi is not None:                                     # tighten with the inner points (same window)
        f1 = np.log(np.maximum(spi[:, 1], 1e-300)) - lbeta
        f2 = np.log(np.maximum(spi[:, 2], 1e-300)) - lbeta
        for xp, fp in ((pi[:, 1], f1), (pi[:, 2], f2)):
            up = (fp < 0) & (xp > lo)
            lo, flo = np.where(up, xp, lo), np.where(up, fp, flo)
            dn = (fp >= 0) & (xp < hi)
            hi, fhi = np.where(dn, xp, hi), np.where(dn, fp, fhi)
    wlo, whi = flo.copy(), fhi.copy()                       # Illinois interpolation weights
    last = np.zeros(T, int)                                 # end moved in the previous step (-1 lo, +1 hi, 0 both)
    nfail = np.zeros(T, int)                                # consecutive steps that did not halve the bracket
    if spi is not None:                                     # last evaluated pair (secant ~ local Newton step)
        xa, xb, ga, gb = pi[:, 1].copy(), pi[:, 2].copy(), f1.copy(), f2.copy()
    else:
        xa, xb, ga, gb = lo.copy(), hi.copy(), flo.copy(), fhi.copy()
    so, qo, po = np.asarray(so, float), np.asarray(qo, float), np.asarray(po, float)
    pr = None if prio is None else np.asarray(prio, bool)
    for _ in range(100):
        w = hi - lo
        act = np.flatnonzero(~corner & (w >= tol))
        if not len(act):
            break
        la, ha, wa = lo[act], hi[act], w[act]
        e = np.maximum(d, efrac * wa)
        with np.errstate(divide='ignore', invalid='ignore'):
            dg = gb[act] - ga[act]
            csec = np.where(dg > 0, xa[act] - ga[act] * (xb[act] - xa[act]) / np.where(dg > 0, dg, 1.0), np.nan)
            den = whi[act] - wlo[act]
            cill = np.where(den > 0, la - wlo[act] * wa / np.where(den > 0, den, 1.0), 0.5 * (la + ha))
        use_sec = np.isfinite(csec) & (csec > la + e) & (csec < ha - e)
        c = np.where(use_sec, csec, cill)
        c = np.where((nfail[act] >= 2) | ~np.isfinite(c), 0.5 * (la + ha), c)
        c = np.clip(c, la + e, ha - e)
        pts = np.stack([c - e, c + e], 1)
        spr = auc.own_spend(pts, q1[act], so[act], qo[act], po[act], prio=None if pr is None else pr[act])
        ok0, ok1 = spr[:, 0] >= beta[act], spr[:, 1] >= beta[act]
        spa = np.log(np.maximum(spr, 1e-300)) - lbeta[act, None]
        nlo = np.where(ok0, la, np.where(ok1, pts[:, 0], pts[:, 1]))
        nflo = np.where(ok0, flo[act], np.where(ok1, spa[:, 0], spa[:, 1]))
        nhi = np.where(ok0, pts[:, 0], np.where(ok1, pts[:, 1], ha))
        nfhi = np.where(ok0, spa[:, 0], np.where(ok1, spa[:, 1], fhi[act]))
        moved_lo, moved_hi = nlo != la, nhi != ha
        nwlo = np.where(moved_lo, nflo, np.where(last[act] == 1, 0.5 * wlo[act], wlo[act]))
        nwhi = np.where(moved_hi, nfhi, np.where(last[act] == -1, 0.5 * whi[act], whi[act]))
        nfail[act] = np.where((nhi - nlo) > 0.5 * wa, nfail[act] + 1, 0)
        last[act] = np.where(moved_lo & ~moved_hi, -1, np.where(moved_hi & ~moved_lo, 1, 0))
        lo[act], hi[act], flo[act], fhi[act] = nlo, nhi, nflo, nfhi
        wlo[act], whi[act] = nwlo, nwhi
        xa[act], xb[act], ga[act], gb[act] = pts[:, 0], pts[:, 1], spa[:, 0], spa[:, 1]
    x = np.where(at_floor, lmin, np.where(at_cap, lmax, hi))
    return x


def _bracket_root_grid(auc, x0, lmin, lmax, beta, so, qo, po, G, tol, prio=None):
    """lowest ln bid x in [lmin, lmax] with own_spend(x) >= beta, per row (vectorised nested-grid bracketing; starts
    with a +-w window around x0 that is widened until it brackets the root)."""
    T = len(x0)
    q1 = np.ones(T)
    wd = MODULE_INVENTED['rival_bid_window'][0]
    x0 = np.clip(np.where(np.isfinite(x0), x0, lmin), lmin, lmax)
    lo, hi = np.maximum(x0 - wd, lmin), np.minimum(x0 + wd, lmax)
    for _ in range(6):
        sp = auc.own_spend(np.stack([lo, hi], 1), q1, so, qo, po, prio=prio)
        need_lo = (sp[:, 0] >= beta) & (lo > lmin)
        need_hi = (sp[:, 1] < beta) & (hi < lmax)
        if not need_lo.any() and not need_hi.any():
            break
        w = hi - lo
        lo = np.where(need_lo, np.maximum(lmin, lo - 3 * w), lo)
        hi = np.where(need_hi, np.minimum(lmax, hi + 3 * w), hi)
    at_floor = sp[:, 0] >= beta
    at_cap = sp[:, 1] < beta
    corner = at_floor | at_cap
    for _ in range(16):
        if float(np.max(np.where(corner, 0.0, hi - lo), initial=0.0)) < tol:
            break
        grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, G)[None, :]
        sp = auc.own_spend(grid, q1, so, qo, po, prio=prio)
        ok = sp >= beta[:, None]
        first = np.where(ok.any(1), ok.argmax(1), G - 1)
        first = np.maximum(first, 1)
        lo = np.where(corner, lo, grid[np.arange(T), first - 1])
        hi = np.where(corner, hi, grid[np.arange(T), first])
    x = np.where(at_floor, lmin, np.where(at_cap, lmax, hi))
    return x


def rival_budgets(cw, market, revenue_28d_daily, contribution_margin, e_LR, searches_exp):
    """[nterm, S] DS budgets of rivals (D83: base = trailing-28-day mean daily revenue; cap 10 %; split over listed head
    terms by expected searches)."""
    sd, sh = market.shops, cw.shops
    S = sd.S
    nterm = len(market.ads.terms)
    rev = np.asarray(revenue_28d_daily, float)
    cm = np.asarray(contribution_margin, float)
    eps = np.nan_to_num(np.asarray(sh.ad_eps, float))
    share = np.minimum(SPEC['rival_ad_cap'], np.maximum(e_LR * cm * np.exp(eps), 0.0))
    tot = rev * share
    tot[0] = 0.0
    tot = np.where(sd.active, tot, 0.0)
    it, dy = cw.items, market.items
    lists = np.zeros((S, HEAD), bool)
    riv = (it.owner > 0) & dy.listed
    np.logical_or.at(lists, (it.owner[riv].astype(int), it.sub[riv].astype(int)), True)
    sx = np.maximum(np.asarray(searches_exp, float)[:HEAD], 0.0)
    w = lists * sx[None, :]
    ws = w.sum(1)
    out = np.zeros((nterm, S))
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(ws[:, None] > 0, w / np.where(ws[:, None] > 0, ws[:, None], 1.0), 0.0)
    out[:HEAD] = (frac * tot[:, None]).T
    return out


def organic_reach(cw, market, Zd_other=None, omega=0.0):
    """a_org [S] (s2)."""
    par = cw.params
    Zd = np.asarray(market.shops.Zd, float)
    if Zd_other is not None and omega:
        Zd = Zd + omega * np.asarray(Zd_other, float)
    zm = float(par.Zd_med) if np.isfinite(par.Zd_med) and par.Zd_med > 0 else 1.0
    with np.errstate(divide='ignore'):
        r = np.power(np.maximum(Zd, 0.0) / zm, SPEC['org_elast'])
    out = float(par.kappa_org_med) * np.maximum(SPEC['floor_org'], np.minimum(SPEC['org_cap'], r))
    e = (getattr(market, 'extra', None) or {}).get('econ_us')
    if e is not None and len(out) and (e.get('floor_org_us') is not None or e.get('org_cap_us') is not None
                                       or e.get('eplus_theta')):
        # round-5 what-if W1 / round-6 E+ (sim05.econ): our floor and cap (kappa units) and the V3 newcomer stock h
        fl = SPEC['floor_org'] if e.get('floor_org_us') is None else float(e['floor_org_us'])
        cp = SPEC['org_cap'] if e.get('org_cap_us') is None else float(e['org_cap_us'])
        r0 = float(r[0])
        h = eplus_h(market)
        if h is not None:
            r0 = max(r0, h)
        out = np.array(out, float)
        out[0] = float(par.kappa_org_med) * max(fl, min(cp, r0))
    return out


def eplus_h(market):
    """E+ V3: h = min(1, X^elast) of our newcomer relative demand stock X in this category (None when V3 is off or
    before our first listing in c)."""
    ex = getattr(market, 'extra', None) or {}
    e, ep = ex.get('econ_us'), ex.get('eplus')
    if e is None or not ep or not e.get('eplus_theta'):
        return None
    return min(1.0, max(float(ep['X']), 0.0) ** float(e['eplus_elast']))


def awareness_reach(cw, market, G_other=None, omega=0.0):
    """a_aw [S] (s2)."""
    par = cw.params
    G = np.asarray(market.shops.G, float)
    if G_other is not None and omega:
        G = G + omega * np.asarray(G_other, float)
    out = float(par.a_max) * (1.0 - np.exp(-float(par.psi) * np.maximum(G, 0.0)))
    e = (getattr(market, 'extra', None) or {}).get('econ_us')
    if e is not None and e.get('aw_floor_us') is not None and np.ndim(out) and len(out):
        # round-6 E+ (sim05.econ): our awareness head start, ref = h_aw x the warm-end rival-median a_aw (aw_ref, fixed
        # in Sim.__init__); V3 scales it by h.  'max': a floor min(a_max, ref); 'add': a constant stock G0 with
        # a_max (1 - exp(-psi G0)) = min(0.99 a_max, ref) added to our G (never written into shops.G).
        amax, psi = float(par.a_max), float(par.psi)
        ref = float(e['aw_floor_us']) * float(e.get('aw_ref', 0.0))
        if e.get('eplus_theta'):
            h = eplus_h(market)
            ref = 0.0 if h is None else h * ref
        out = np.array(out, float)
        if e.get('aw_form', 'max') == 'add':
            g0 = -math.log(1.0 - min(0.99, ref / amax)) / psi if amax > 0 and psi > 0 else 0.0
            out[0] = amax * (1.0 - math.exp(-psi * max(0.0, float(G[0]) + g0)))
        else:
            out[0] = max(float(out[0]), min(amax, ref))
    return out


def expected_charges(dayads, searches_by_term, shop=0):
    """D94: expected clicks and spend of `shop` (ours by default) from searches that are not sampled (rival customers'
    occasion searches), added into dayads.spend / clicks.  searches_by_term [nterm]."""
    sx = np.asarray(searches_by_term, float)
    nterm = len(sx)
    clicks, spend = np.zeros(nterm), np.zeros(nterm)
    for i in range(nterm):
        if sx[i] <= 0:
            continue
        sh = dayads.bidders.get(i)
        if sh is None or shop not in list(sh):
            continue
        b = list(sh).index(shop)
        stt = dayads.stats[i]
        clicks[i] = sx[i] * float(stt['click'][b])
        spend[i] = sx[i] * float(stt['spend'][b])
    dayads.clicks[:, shop] += clicks
    dayads.spend[:, shop] += spend
    return clicks, spend


def impressions_head(dayads, head_searches):
    """D63: dayads.impressions_w[k, s] = head_searches[k] x throttle[k, s] x g_w[k][s] for every shop on the 9 head
    terms (head_searches: realised new-shopper head-term searches + occasion head-term searches of the day).
    (g_w of the stats already includes the throttle; the result is assigned, not accumulated.)  DA-5 (audit): the G
    weight is the position weight sum_slot P(slot) d^(slot-1) (s2 "曝光按广告位的点击率加权（第一位的权重是 1）"); rev 2
    used reach_w, which carries the bidder's quality (our first-slot weight 0.8 during the D13 ramp)."""
    hs = np.asarray(head_searches, float)
    dayads.impressions_w[:HEAD] = 0.0
    for k in range(HEAD):
        sh = dayads.bidders.get(k)
        if sh is None or not len(sh) or hs[k] <= 0:
            continue
        stt = dayads.stats[k]
        gw = stt.get('g_w', stt['reach_w'])
        dayads.impressions_w[k, sh] = hs[k] * np.asarray(gw, float)
    dayads.extra['head_searches'] = hs.copy()
    return dayads.impressions_w


def impressions_shown(dayads, searches_by_term):
    """DA-6 (audit): expected ad impressions SHOWN per term and shop for the reports (s2 / s17 ad platform report),
    dayads.extra['impressions_shown'][i, s] = searches_by_term[i] x sum_slot P(slot) (own throttle included) for every
    term with stats, brand terms included (the day's realised searches: new shoppers' head-term searches + occasion
    searches).  impressions_w stays the D63 G quantity (head terms only, position-weighted).  Returns the array."""
    sx = np.asarray(searches_by_term, float)
    nterm, S = dayads.impressions_w.shape
    out = np.zeros((nterm, S))
    for i in range(min(nterm, len(sx))):
        sh = dayads.bidders.get(i)
        stt = dayads.stats.get(i)
        if sh is None or not len(sh) or stt is None or sx[i] <= 0:
            continue
        out[i, sh] = sx[i] * np.asarray(stt['pslot'], float).sum(-1)
    dayads.extra['impressions_shown'] = out
    return out


def accrue(cw, market, t, revenue_today, dayads, mean_N_today, lambda_G):
    """T9: Zd and G recursions for every shop of the category (for day t + 1); G from dayads.impressions_w (D63)."""
    sd = market.shops
    rev = np.nan_to_num(np.asarray(revenue_today, float))
    sd.Zd[:] = (1.0 - DELTA_Z_DAY) * sd.Zd + rev
    imp = dayads.impressions_w[:HEAD].sum(0) if dayads is not None else np.zeros(sd.S)
    mN = float(mean_N_today) if mean_N_today and mean_N_today > 0 else 1.0
    sd.G[:] = float(lambda_G) * sd.G + imp / mN
    vt = (getattr(market, 'extra', None) or {}).get('vt7')
    if vt is not None:
        # finalize_eplus F5 (R15): share of our awareness stock built by the last 7 days (Sim markets with vt_credit)
        vt['ring'][1:] = vt['ring'][:-1].copy()
        vt['ring'][0] = float(imp[0]) / mN
        g7 = float(np.sum(vt['ring'] * float(lambda_G) ** np.arange(7)))
        e = market.extra.get('econ_us') or {}
        g0 = float(e.get('G0_us', 0.0)) if (e.get('aw_floor_us') is not None and e.get('aw_form') == 'add') else 0.0
        den = float(sd.G[0]) + g0
        vt['s7'] = min(1.0, g7 / den) if den > 1e-12 else 0.0
    if dayads is not None:
        # DA-3 (audit): our own brand term (row HEAD of every book) is excluded from the D13 click history -- s2
        # "品牌词广告的增量为 0（按构造成立）": own-brand clicks must not ramp the head-term quality; clicks on rival brand
        # terms (conquesting) are incremental and count
        ck = float(dayads.clicks[:, 0].sum() - dayads.clicks[HEAD, 0]) if dayads.clicks.shape[0] > HEAD else \
            float(dayads.clicks[:, 0].sum())
        if ck > 0:
            sd.clicks_total[0] += ck
            # DA-Q1 (round 5): the D13 90-day clock starts when the cumulative click history reaches ONE click, not on
            # the first fractional expected click (an expected 4e-8 click had started it, so the quality reached 1.0
            # after 90 days with essentially no clicks); s2 "随着积累自己的点击率历史"
            if sd.first_click_day[0] < 0 and sd.clicks_total[0] >= MODULE_INVENTED['quality_ramp_start_clicks'][0]:
                sd.first_click_day[0] = int(t)
        ab = market.ads
        ab.spend[:] = dayads.spend
        ab.clicks[:] = dayads.clicks
        ab.impressions_w[:] = dayads.impressions_w
        ab.searches_exp[:] = dayads.searches_exp
    return sd.Zd, sd.G


def our_quality(market, t):
    """D13: 0.8 + 0.2 min(1, max(days since first click / 90, clicks / 1,000)).
    `market` may also be a dict / list of the three categories' MarketStates (quality is shop-wide: clicks summed, the
    earliest first-click day)."""
    ms = list(market.values()) if isinstance(market, dict) else (list(market) if isinstance(market, (list, tuple))
                                                                   else [market])
    fc = [int(m.shops.first_click_day[0]) for m in ms if int(m.shops.first_click_day[0]) >= 0]
    clicks = sum(float(m.shops.clicks_total[0]) for m in ms)
    days = (int(t) - min(fc)) if fc else 0.0
    r = max(days / SPEC['quality_ramp_days'], clicks / SPEC['quality_ramp_clicks']) if fc or clicks else 0.0
    return SPEC['quality_new'] + (1.0 - SPEC['quality_new']) * min(1.0, r)


def learning_cpc(cpc, ecpc, active, bid=None):
    """D12: E[cpc] + 1.5 (cpc - E[cpc]) while a learning period is active, floored at r_min and (DA-9, audit) capped at
    our bid (GSP never charges more than the bid; bids are <= $25, the s2 cap).  bid [...] broadcastable; None = no cap
    (callers without the bid)."""
    cpc = np.asarray(cpc, float)
    ecpc = np.asarray(ecpc, float)
    w = np.where(np.asarray(active, bool), ecpc + SPEC['learning_vol_mult'] * (cpc - ecpc), cpc)
    w = np.maximum(w, INVENTED['r_min'])
    if bid is not None:
        cap = np.minimum(np.asarray(bid, float), SPEC['bid_cap'])
        w = np.where(np.asarray(active, bool), np.minimum(w, np.maximum(cap, INVENTED['r_min'])), w)
    return w


class Attribution:
    """7-day view-through report of our ads: last impression day per shopper / customer id and per term (sampled
    impressions only); reported orders and revenue per term per day."""

    def __init__(self):
        self.days = deque()                                   # (day, ids sorted uint64, terms aligned)
        self.window = SPEC['report_window_days']
        self.reported = {}                                    # day -> (orders [nterm] dict, revenue dict)

    def saw(self, ids, term_idx, t):
        ids = np.asarray(ids, dtype=np.uint64).ravel()
        if not len(ids):
            return
        tm = np.broadcast_to(np.asarray(term_idx, dtype=np.int64), ids.shape).copy()
        if self.days and self.days[-1][0] == int(t):
            d, a, b = self.days.pop()
            ids = np.r_[a, ids]
            tm = np.r_[b, tm]
        o = np.argsort(ids, kind='stable')
        self.days.append((int(t), ids[o], tm[o]))
        while self.days and self.days[0][0] <= int(t) - self.window:
            self.days.popleft()

    def last_seen(self, ids, t):
        """(seen within the window [bool], term of the latest impression [int, -1 none]) for ids."""
        ids = np.asarray(ids, dtype=np.uint64).ravel()
        seen = np.zeros(len(ids), bool)
        term = np.full(len(ids), -1, np.int64)
        for d, a, b in self.days:
            if d <= int(t) - self.window or d > int(t):
                continue
            pos = np.searchsorted(a, ids)
            pos = np.minimum(pos, max(len(a) - 1, 0))
            hit = (len(a) > 0) & (a[pos] == ids) if len(a) else np.zeros(len(ids), bool)
            seen |= hit
            term = np.where(hit, b[pos] if len(a) else -1, term)
        return seen, term

    def attribute(self, orders, t):
        """mark orders whose buyer saw one of our ads within 7 days; returns per-term reported orders / revenue."""
        out_o, out_r = {}, {}
        if not orders:
            self.reported[int(t)] = (out_o, out_r)
            return out_o, out_r
        sid = np.array([o.sid for o in orders], dtype=np.uint64)
        seen, term = self.last_seen(sid, t)
        for o, s, tm in zip(orders, seen.tolist(), term.tolist()):
            # F5 (R15): a buyer credited by the awareness-route view-through draw (demand.serve_ours) carries ad_term
            credited = (not s) and bool(o.saw_ad) and int(getattr(o, 'ad_term', -1)) >= 0
            o.saw_ad = bool(s) or bool(o.saw_ad)
            if s:
                out_o[tm] = out_o.get(tm, 0) + 1
                out_r[tm] = out_r.get(tm, 0.0) + float(o.amount)
            elif credited:
                k = int(o.ad_term)
                out_o[k] = out_o.get(k, 0) + 1
                out_r[k] = out_r.get(k, 0.0) + float(o.amount)
        self.reported[int(t)] = (out_o, out_r)
        return out_o, out_r


def keyword_stats(cw, market, term_idx, t, window=30):
    """first-slot CPCs of the term over the last 30 days -> (p20, p80, n_auctions) for tools.keyword_planner."""
    lst = market.ads.first_slot_cpc[int(term_idx)] if int(term_idx) < len(market.ads.first_slot_cpc) else []
    arrs = []
    for x in lst:
        if isinstance(x, tuple):
            d, a = x
            if int(t) - window < d <= int(t):
                arrs.append(np.asarray(a, float))
        else:
            arrs.append(np.asarray(x, float))
    v = np.concatenate(arrs) if arrs else np.zeros(0)
    v = v[np.isfinite(v)]
    n = int(len(v))
    if n < SPEC['kw_min_auctions']:
        return None, None, n
    return float(np.percentile(v, 20)), float(np.percentile(v, 80)), n
