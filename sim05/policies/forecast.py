"""sim05.policies.forecast -- s9.3 demand forecast Fc(a, b) and its error sigma for the rule baseline (owner WP6).

Weekly Holt-Winters (D19): level and trend with alpha 0.3, beta 0.05 on weekly units, multiplicative seasonality from the
category's PUBLIC Census monthly index (the same table the spec cites; not a latent), a FLAT prior of 0.5 units/day before
the level exists (s9.3 "开店前和头 28 天每个商品按每天 0.5 件"; D19); censored weeks (stock-outs) are not used for the
level update; sigma from the trailing 8 weeks of forecast errors with a Poisson floor sqrt(Fc).

Implementation (WP6):
* season s(d) = daily_from_monthly(census index)[doy(d)] / mean (mean 1 over the year), the public Census table;
* the level L is in DESEASONALISED units / day; the trend b in units / day per week;
* until the level exists the forecast is prior_daily per day, flat (no season, audit L4); at the first update after
  the prior window the level starts at the mean deseasonalised rate of the uncensored weeks seen so far (prior if none),
  trend 0; afterwards L' = a y + (1 - a)(L + b), b' = beta (L' - L) + (1 - beta) b with y = week units / sum of s(d);
* a censored week (in-stock share < 1) does not update the level (L' = L + b) and gives no error sample;
* error samples e = week units - one-week-ahead forecast; sigma(a, b) = max(sd_week sqrt(h / 7), sqrt(Fc)), sd_week =
  RMS of the trailing 8 error samples (Poisson floor only while fewer than 2 samples exist).
"""
import math

import numpy as np

from .. import common as C

MODULE_INVENTED = {
    'hw_level_init': ('mean deseasonalised rate of the uncensored weeks seen in the prior window (prior 0.5 if none)',
                      's9.3 / D19 give no initialisation'),
    'hw_censored_share': (1.0, 'a week counts as censored if its in-stock share is below 1 (any stock-out day)'),
    'hw_trend_floor': ('forecast rate max(0, L + b h / 7)', 'linear trend extrapolation floored at 0'),
    'hw_sigma': ('max(RMS of trailing 8 one-week errors x sqrt(h / 7), sqrt(Fc))', 'D19 "sigma from 8 weeks of errors '
                 'with a Poisson floor"; sqrt-of-horizon scaling assumed'),
}
MODULE_NOT_IMPLEMENTED = [
    's9.3 forecast: Holt-Winters seasonal factors are not re-estimated from own sales (the public Census index is used '
    'throughout, D19).',
]
MODULE_SPEC_NOTES = [
    's9.3 / D19 prior: "开店前和头 28 天每个商品按每天 0.5 件" is a flat 0.5 units/day, so Fc(a, b) = 0.5 (b - a + 1) '
    'while the Holt-Winters level is not set (audit L4: the prior used to be 0.5 x the Census season, 0.36-0.48/day on '
    'the windows the baseline uses); the Census season multiplies the level only.',
]


def season_daily(season_monthly):
    """daily multiplicative season (mean 1) from a 12-month public index."""
    s = C.daily_from_monthly(np.asarray(season_monthly, float))
    return s / s.mean()


class HoltWinters:
    def __init__(self, season_monthly, alpha=0.3, beta=0.05, prior_daily=0.5, prior_days=28, start_day=0,
                 err_weeks=8):
        self.s = season_daily(season_monthly if season_monthly is not None else np.ones(12))
        self._cs = np.r_[0.0, np.cumsum(np.tile(self.s, 2))]
        self.alpha, self.beta = float(alpha), float(beta)
        self.prior_daily, self.prior_days = float(prior_daily), int(prior_days)
        self.start_day = int(start_day)
        self.err_weeks = int(err_weeks)
        self.level = None
        self.trend = 0.0
        self.last_t = None
        self.errors = []
        self._pre = []               # deseasonalised rates of uncensored weeks during the prior window
        self.n_updates = 0

    # ------------------------------------------------------------------------------------------------ season sums
    def season_sum(self, d1, d2):
        """sum of s(d) for d in [d1, d2] (inclusive, absolute days, d2 >= d1 - 1)."""
        if d2 < d1:
            return 0.0
        n = d2 - d1 + 1
        full, rest = divmod(n, 365)
        a = C.doy(d1)
        return float(full * 365.0 + (self._cs[a + rest] - self._cs[a]))

    def season_trend_sum(self, d1, d2, t):
        """sum of s(d) (d - t) / 7 over [d1, d2] (for the trend term)."""
        if d2 < d1:
            return 0.0
        d = np.arange(d1, d2 + 1)
        return float((self.s[d % 365] * (d - t) / 7.0).sum())

    def in_prior(self, t):
        return self.level is None or t < self.start_day + self.prior_days

    # ------------------------------------------------------------------------------------------------ API
    def update(self, t, units_week, instock_share):
        """feed one completed week (ending day t)."""
        t = int(t)
        S = max(self.season_sum(t - 6, t), 1e-9)
        y = float(units_week) / S
        censored = float(instock_share) < 1.0 - 1e-9
        if self.level is None:
            if not censored:
                self._pre.append(y)
            if t >= self.start_day + self.prior_days - 1:
                self.level = float(np.mean(self._pre)) if self._pre else self.prior_daily
                self.trend = 0.0
            self.last_t = t
            self.n_updates += 1
            return
        f = (self.level + self.trend) * S
        if not censored:
            self.errors.append(float(units_week) - max(f, 0.0))
            self.errors = self.errors[-self.err_weeks:]
            L = self.alpha * y + (1 - self.alpha) * (self.level + self.trend)
            self.trend = self.beta * (L - self.level) + (1 - self.beta) * self.trend
            self.level = L
        else:
            self.level = max(self.level + self.trend, 0.0)
        self.last_t = t
        self.n_updates += 1

    def rate(self):
        """current deseasonalised level (units / day)."""
        return self.prior_daily if self.level is None else max(self.level, 0.0)

    def forecast(self, t, a, b):
        """Fc(t+a, t+b): expected units over days a..b ahead (inclusive)."""
        t, a, b = int(t), int(a), int(b)
        if b < a:
            return 0.0
        d1, d2 = t + a, t + b
        if self.level is None:
            return self.prior_daily * float(d2 - d1 + 1)             # flat prior (s9.3, D19)
        tot = self.level * self.season_sum(d1, d2) + self.trend * self.season_trend_sum(d1, d2, t)
        if tot < 0:
            tot = 0.0
        if self.level + self.trend * (b / 7.0) < 0:              # trend floor: never a negative rate
            d = np.arange(d1, d2 + 1)
            r = np.maximum(self.level + self.trend * (d - t) / 7.0, 0.0)
            tot = float((r * self.s[d % 365]).sum())
        return float(tot)

    def sigma(self, t, a, b):
        F = self.forecast(t, a, b)
        h = max(int(b) - int(a) + 1, 1)
        if len(self.errors) >= 2:
            sd = math.sqrt(float(np.mean(np.square(self.errors)))) * math.sqrt(h / 7.0)
        else:
            sd = 0.0
        return float(max(sd, math.sqrt(max(F, 0.0))))

    def daily(self, t, ahead=1):
        """forecast units / day around day t + ahead (seasonal)."""
        return self.forecast(t, ahead, ahead)
