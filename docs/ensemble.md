# Ensemble (netted mix of settings)

## What it is
Instead of choosing one parameter setting, trade **all settings in a sensible range at once, in equal shares**, as one account. At every moment the account holds the **average** of the settings' positions and trades only the **change** in that average. Settings that trade against each other cancel before any order is sent (netting).

## How it works
1. Each setting produces its own positions (units held from each time on).
2. Put all settings on one timeline; each keeps its position until its own next change.
3. Account position = average of the settings' positions.
4. Trade only the change in the account position; pay costs on that change.

Daily return = P&L of the account minus costs, divided by capital. Nothing is fitted to data.

## Why use it
- **No picking luck.** Each setting's lead in past data is mostly noise; picking the best one keeps its luck, which does not repeat. Averaging keeps the shared effect and cancels much of the luck.
- **Honest backtest.** Nothing is chosen from the data, so there is no penalty for trying many settings (no deflated-Sharpe haircut) and every year is out of sample, provided the ranges were set before looking.
- **Sturdier live.** If the best region drifts, part of the mix is already there.
- **Never costs more than one setting.** Netted turnover is at most the average turnover of the settings, often lower.
- **Graded position.** Small when settings disagree, full when they agree.

## When it helps most
- You know the **right area** of the parameters but not the exact value, and have no paper or reason for one setting.
- Settings **trade at different times or in opposite directions** (different check intervals, signal thresholds, long and short): netting then also cuts costs.
- Example: an intraday breakout rule with a look-back of 10–30 days, a band width of 0.75–1.75 and checks every 15–60 minutes.

## When it does not help
- **A good fixed setting already exists:** the mix dilutes it.
- **All settings trade the same way at the same moments** (e.g. all buy at the open and sell at the close, long only): nothing cancels, cost equals the average setting; the mix only averages.
- **Settings mostly sit in cash:** the mix inherits the low capital use.

## Rules for using it
- **Set the ranges by reasoning before seeing results**, from what each parameter does (too short / too long, too tight / too wide).
- Keep ranges sensible: extreme settings dilute the mix.
- Use walk-forward (`walkforward/plateau.py` or `walkforward/robust_fit.py`) as the **referee**: check the mix against a simple default on unseen years.
- Futures: each setting's share must be at least one contract per step, or use fewer settings.

## Usage
```python
from quant_research_toolkit.walkforward.ensemble import net_mix
out = net_mix([positions_of(s) for s in settings], prices, cost=0.005)   # by time
daily = out.groupby(out.index.normalize()).sum()                        # per day; divide by capital for returns
out = net_mix(positions, prices, cost=0.005, weights=[0.52, 0.42, 0.06])  # unequal shares, e.g. from robust_fit.py
```
`weights`: one share per setting (default equal). A negative share trades the opposite of that setting's positions (its mirror). `turnover` is what the account trades after netting; `turnover_avg` is what the settings would trade separately, each at its share.
Strategy-specific code supplies `positions_of(s)`: the positions of setting s over time.
