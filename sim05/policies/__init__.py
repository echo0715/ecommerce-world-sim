"""sim05.policies -- scripted policies (owner WP6): do-nothing, the s9.5 rule baseline (and its frozen-tail mode), the
simple strategies and exploit probes of s14 (DESIGN.md 4.4), the baseline forecast, and the prior-world tuning driver.

    from sim05.policies import make_policy
    pol = make_policy('baseline', world)          # or 'do_nothing', 'cheap5', 'burn', ...

Names: 'do_nothing'; 'baseline' (keywords: params, channel, overrides); 'baseline_tail' (keywords: tail_prices -- the
frozen baseline of s10 that the Sim switches to at T); every name of strategies.STRATEGY_TABLE (keywords: T, d,
shock_day, base, params).
"""


def make_policy(name, world, **kw):
    """factory over base.DoNothingPolicy, baseline.RuleBaseline and strategies.STRATEGIES (by name)."""
    if name in ('do_nothing', 'DN', 'donothing'):
        from .base import DoNothingPolicy
        return DoNothingPolicy(world)
    if name in ('baseline', 'B'):
        from .baseline import RuleBaseline
        return RuleBaseline(world, params=kw.get('params'), channel=kw.get('channel'), overrides=kw.get('overrides'))
    if name in ('baseline_tail', 'tail'):
        from .baseline import RuleBaseline
        pol = RuleBaseline(world, params=kw.get('params'), tail=True, tail_prices=kw.get('tail_prices'))
        pol.name = 'baseline_tail'
        return pol
    from . import strategies
    if name not in strategies.STRATEGIES:
        raise KeyError('unknown policy %r' % (name,))
    return strategies.make(name, world, **kw)
