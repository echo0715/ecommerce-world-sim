"""v0.5 spec section 9.1: landed-cost worked examples under the D6 freight and customs rules.

Rules (world-model-spec.md section 9.1, v0.5 after review fix 05):
  express  $/kg = 1.3 * FAX; chargeable = max(actual, CBM*200); not offered above 300 kg chargeable per shipment
  air      (FAX + 1.00) $/kg * max(45, actual, CBM*167) + $150 per shipment
  LCL      $630 * max(1, CBM) + origin $100 + CFS-to-warehouse $200
  FCL      FBX $/FEU (only a lower bound here: freight alone, no other fees)
  customs  informal if aggregated value <= $2,500, else formal
           MPF informal $2.77; formal clip(0.3464% * value, 34.58, 670.86)
           broker: informal express 30 / air 130 / ocean 150; formal express 130 / air 130 / ocean 150
           +$15 per HTS code beyond 3
           handling $25: formal entries and all ocean entries
           ISF $50 and HMF 0.125% * value: all ocean entries
           bond: formal entries and all ocean entries; single-transaction premium
                 max(54.17, 0.4917% * (value + duty + 10,000 if ocean))
Tariffs: day-0 scored track = MFN + section 301 lists, other surcharges 0 (spec 11.5 item 8).
  E1 phone case 5.3% + 7.5% = 12.8%; T1 plush 0% + 0% (list 4B suspended) = 0%.
Price levels: FAX $9.25/kg (Freightos, week before 2026-11-17); LCL $630/CBM (Gateway Lines 2026-11-02);
  FBX USWC $8,460/FEU (2026-11-17); CBP FY2027 user fees (from 2026-10-01); ClearIt broker list (2026-11).
Appendix A/B at the end: supplier-pool constant m_n and lot-rejection check for the 9.0 defect model.
Run: python3 checks/v05_landed_cost_examples.py > checks/v05_landed_cost_examples_output.txt
"""
import math

FAX = 9.25
EXPRESS_K = 1.3
EXPRESS_CAP_KG = 300.0
AIR_ADD, AIR_FIXED, AIR_MIN = 1.00, 150.0, 45.0
LCL_RATE, LCL_ORIGIN, LCL_DEST = 630.0, 100.0, 200.0
FEU = 8460.0
INFORMAL_MAX = 2500.0


def freight(mode, kg, cbm):
    if mode == "express":
        ch = max(kg, cbm * 200)
        if ch > EXPRESS_CAP_KG:
            return None
        return EXPRESS_K * FAX * ch
    if mode == "air":
        ch = max(AIR_MIN, kg, cbm * 167)
        return (FAX + AIR_ADD) * ch + AIR_FIXED
    if mode == "lcl":
        return LCL_RATE * max(1.0, cbm) + LCL_ORIGIN + LCL_DEST
    raise ValueError(mode)


def customs(mode, value, duty, n_hts=1):
    """Return (total, breakdown dict, entry type)."""
    ocean = mode == "lcl"
    formal = value > INFORMAL_MAX
    b = {}
    if formal:
        b["MPF"] = min(max(0.003464 * value, 34.58), 670.86)
        b["broker"] = 150.0 if ocean else 130.0
    else:
        b["MPF"] = 2.77
        b["broker"] = {"express": 30.0, "air": 130.0, "lcl": 150.0}[mode]
    if n_hts > 3:
        b["extra_hts"] = 15.0 * (n_hts - 3)
    if formal or ocean:
        b["handling"] = 25.0
        b["bond"] = max(54.17, 0.004917 * (value + duty + (10000.0 if ocean else 0.0)))
    if ocean:
        b["ISF"] = 50.0
        b["HMF"] = 0.00125 * value
    return sum(b.values()), b, ("formal" if formal else "informal")


def landed(units, fob, tariff, kg, cbm, n_hts=1):
    value = units * fob
    duty = value * tariff
    rows = {}
    for mode in ("express", "air", "lcl"):
        fr = freight(mode, kg, cbm)
        if fr is None:
            rows[mode] = None
            continue
        cu, b, et = customs(mode, value, duty, n_hts)
        total = value + duty + fr + cu
        rows[mode] = dict(total=total, unit=total / units, freight=fr, customs=cu, entry=et, breakdown=b)
    return rows


def show(name, units, fob, tariff, kg, cbm, n_hts=1, note=""):
    r = landed(units, fob, tariff, kg, cbm, n_hts)
    print(f"\n{name}: {units} units x ${fob:.2f} FOB, tariff {tariff*100:.1f}%, {kg:.0f} kg, {cbm:.2f} CBM, HTS codes {n_hts} {note}")
    print(f"  goods+duty = ${units*fob*(1+tariff):,.2f}")
    for mode, x in r.items():
        if x is None:
            print(f"  {mode:8s} not offered (chargeable > {EXPRESS_CAP_KG:.0f} kg)")
            continue
        bd = ", ".join(f"{k} {v:.2f}" for k, v in x["breakdown"].items())
        print(f"  {mode:8s} total ${x['total']:>10,.2f}  per unit ${x['unit']:.2f}  freight ${x['freight']:,.2f}  "
              f"customs ${x['customs']:.2f} ({x['entry']}: {bd})")
    best = min((m for m in r if r[m]), key=lambda m: r[m]["total"])
    print(f"  cheapest: {best}")
    return r


print("=== Rates used ===")
print(f"express ${EXPRESS_K*FAX:.3f}/kg (1.3 x FAX ${FAX}); air ${FAX+AIR_ADD:.2f}/kg + ${AIR_FIXED:.0f}, min {AIR_MIN:.0f} kg; "
      f"LCL ${LCL_RATE:.0f}/CBM + ${LCL_ORIGIN+LCL_DEST:.0f}")

print("\n=== Per-shipment fixed costs (customs side), by entry type ===")
for mode in ("express", "air", "lcl"):
    for value, tariff in ((500, 0.128), (2500, 0.128), (3000, 0.128), (10000, 0.128), (20000, 0.0)):
        cu, b, et = customs(mode, value, value * tariff)
        print(f"  {mode:8s} value ${value:>6,}  {et:8s}  customs-side ${cu:7.2f}  ({', '.join(f'{k} {v:.2f}' for k, v in b.items())})")
print(f"  LCL origin + CFS-to-warehouse: ${LCL_ORIGIN+LCL_DEST:.0f}; air per-shipment fee ${AIR_FIXED:.0f}")

print("\n=== Express / air crossover (dense goods, chargeable = actual) ===")
# informal: 12.025 w + 32.77 = 10.25 max(45,w) + 150 + 132.77
for et, ex_fee, air_fee in (("informal", 32.77, 132.77), ("formal (same customs both)", 0.0, 0.0)):
    w = (AIR_FIXED + air_fee - ex_fee) / (EXPRESS_K * FAX - (FAX + AIR_ADD))
    print(f"  {et}: express cheaper than air below {w:.1f} kg")

show("E1 phone case, first order", 500, 1.00, 0.128, 25, 0.13)
show("T1 plush, first order", 500, 3.00, 0.0, 100, 1.9)
show("E1 phone case, larger order", 3000, 1.00, 0.128, 150, 0.78)
r20 = show("Consolidated: 20 E1 templates x 500", 10000, 1.00, 0.128, 500, 2.6,
           note="(same HTS; vs 20 separate 500-unit shipments)")
sep = landed(500, 1.00, 0.128, 25, 0.13)
sep_best = min((m for m in sep if sep[m]), key=lambda m: sep[m]["total"])
print(f"  20 separate shipments by {sep_best}: per unit ${sep[sep_best]['unit']:.2f}; "
      f"consolidated LCL per unit ${r20['lcl']['unit']:.2f}; FCL freight lower bound ${FEU:,.0f} alone = ${FEU/10000:.2f}/unit")

# Illustrative rival monthly consolidated shipment (toys), for the c_D,j definition
print("\n=== Illustrative: median toy rival, one month consolidated (c_D,j basis) ===")
rev, aov, ship = 750_000, 45.6, 8.0
units = round(rev / 12 / aov)
kg_u = 1.3 * 0.4536
cbm_u = 1.3 / 9.4 * 0.0283168
landed_target = 0.46 * (aov - ship)      # toys: category gross margin ~0.54 -> m ~ 0.46 p
fob = landed_target
for _ in range(50):  # solve FOB so that landed unit cost by the cheapest mode = target
    r = landed(units, fob, 0.0, units * kg_u, units * cbm_u, n_hts=3)
    best = min((m for m in r if r[m]), key=lambda m: r[m]["total"])
    alloc = (r[best]["freight"] + r[best]["customs"]) / units
    fob = landed_target - alloc
r = show("Rival toy store, monthly", units, fob, 0.0, units * kg_u, units * cbm_u, n_hts=3,
         note=f"(rev $0.75M/yr, AOV ${aov}, 1.3 lb, 9.4 lb/ft3; target landed ${landed_target:.2f})")
print(f"  allocated freight + fees per unit by {best}: ${alloc:.2f}; FCL freight lower bound alone ${FEU/units:.2f}/unit")

print("\n=== Cheapest mode by batch weight (dense: 192 kg/CBM, $20 FOB/kg, like phone cases; bulky: 53 kg/CBM, $15 FOB/kg, like plush; tariff 12.8%) ===")
for dens, label, val_per_kg in ((192, "dense", 20.0), (53, "bulky", 15.0)):
    line = []
    for kg in (10, 25, 50, 75, 100, 150, 200, 300, 500, 1000):
        cbm = kg / dens
        r = landed(1, val_per_kg * kg, 0.128, kg, cbm)
        best = min((m for m in r if r[m]), key=lambda m: r[m]["total"])
        line.append(f"{kg}kg:{best}")
    print(f"  {label:6s} " + "  ".join(line))
print("\n  transitions of the cheapest mode by density (kg/CBM), 5 kg steps, FOB $15/kg, tariff 12.8%:")
for dens in (30, 53, 100, 150, 192, 300):
    trans, prev = [], None
    for kg in range(5, 1001, 5):
        r = landed(1, 15.0 * kg, 0.128, kg, kg / dens)
        best = min((m for m in r if r[m]), key=lambda m: r[m]["total"])
        if best != prev:
            trans.append(f"from {kg}kg ({kg/dens:.2f} CBM): {best}")
            prev = best
    print(f"    {dens:>3} kg/CBM  " + "; ".join(trans))
print("  air is cheapest only in a narrow band of bulky goods (about 0.35-0.65 CBM, lighter than about 150 kg/CBM); otherwise it is the fast option above the express cap")
# bulky express/air crossover in CBM (informal): 1.3*FAX*200 c + 32.77 = (FAX+1)*167 c + 150 + 132.77
c = (AIR_FIXED + 132.77 - 32.77) / (EXPRESS_K * FAX * 200 - (FAX + AIR_ADD) * 167)
print(f"  bulky goods (volumetric weight dominates): express cheaper than air below {c:.2f} CBM; express cap 300 kg = {300/200:.2f} CBM")


# ---------------------------------------------------------------------------
# Appendix (spec 9.0): supplier-pool constants used next to the landed-cost rules.
# A. m_n = E[min_u exp(eps_u) * 1.15^trader_u], eps ~ N(0, 0.20^2), trader share 0.4.
#    c0_u = (c0_j / m_n) * exp(eps_u) (* 1.15 for traders), so the cheapest quote averages c0_j.
# B. Lot rejection under ISO 2859-1 general level II, AQL 2.5, single sampling, for the 9.0 defect model:
#    theta_u ~ LogNormal(ln theta_med, 0.9^2) (* 1.3 textiles), ln theta_u -= 0.5 eps_u, certified (0.35) * 0.8,
#    batch theta = theta_u * LogNormal(0, 0.3^2). Target (QIMA 2016-2019): toys ~30%, textiles ~40%.
# ---------------------------------------------------------------------------
import numpy as np

rng = np.random.default_rng(20261124)
print("\n=== Appendix A: m_n (expected cheapest quote factor, pool size n) ===")
N = 400_000
for n in range(3, 13):
    e = rng.normal(0, 0.2, (N, n))
    tr = rng.random((N, n)) < 0.4
    f = np.exp(e) * np.where(tr, 1.15, 1.0)
    print(f"  n = {n:2d}: m_n = {f.min(axis=1).mean():.3f}")

print("\n=== Appendix B: lot rejection rate at AQL 2.5, level II (random supplier, random batch) ===")
PLANS = [(151, 280, 32, 2), (281, 500, 50, 3), (501, 1200, 80, 5), (1201, 3200, 125, 7), (3201, 10000, 200, 10)]


def binom_sf(ac, n, p):
    """P(X > ac) for X ~ Binomial(n, p), vectorised over p."""
    cdf = np.zeros_like(p)
    for x in range(ac + 1):
        cdf += math.comb(n, x) * p ** x * (1 - p) ** (n - x)
    return 1 - cdf


def rejection(theta_med, textile, lot, M=200_000):
    eps = rng.normal(0, 0.2, M)
    th = np.exp(np.log(theta_med) + 0.9 * rng.normal(size=M) - 0.5 * eps)
    if textile:
        th *= 1.3
    th = np.where(rng.random(M) < 0.35, th * 0.8, th)
    th = np.minimum(th * np.exp(rng.normal(0, 0.3, M)), 1.0)
    n, ac = next((nn, a) for lo, hi, nn, a in PLANS if lo <= lot <= hi)
    return binom_sf(ac, n, th).mean()


for tm in (0.025, 0.035, 0.04, 0.045):
    nt = [rejection(tm, False, L) for L in (500, 1000, 2000)]
    tx = [rejection(tm, True, L) for L in (500, 1000, 2000)]
    print(f"  theta_med {tm:.3f}: non-textile lots 500/1000/2000 -> " + "/".join(f"{x:.0%}" for x in nt)
          + "; textile -> " + "/".join(f"{x:.0%}" for x in tx))
