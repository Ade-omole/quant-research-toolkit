# Robust fitting

Code: `quant_research_toolkit/walkforward/robust_fit.py`: `cost_aware` and `pairs_cost_aware`, both built on `robust_walk_forward`.

## What it does
Instead of picking one parameter setting, it **weights all settings in a range**, refitting the weights each walk-forward year. It trusts differences between settings only as far as the evidence allows (shrinkage), takes the known trading costs at full value, and gives zero weight to anything that does not pay its costs. With **pairs** it also lets the data choose the direction: the rule as written, its mirror, or nothing.

## Why it is needed
- Picking the best setting in training mostly picks luck: a ranking of settings by training Sharpe usually predicts the next year's ranking poorly.
- Returns are noisy, costs are known almost exactly. Shrinking the net Sharpe would forgive part of a setting's known cost as if it were bad luck.
- A rule taken from a paper may not work here, may work in the opposite direction, or may not survive our costs. Choosing the direction by hand after seeing results is hindsight.

## Benefits
- No free parameter to tune: the shrinkage comes from the data (training length, correlation, spread).
- Little evidence means equal weights (cost-aware) or no trade (pairs), never a bet on noise.
- Weights are positive and sum to 1 (or 0): no hidden leverage, no long-short bets between near-identical settings.
- An automatic "don't trade" guard: when no setting earns its costs, the account stays flat instead of trading a losing rule.

## Which one to use
- **`pairs_cost_aware`**: a new strategy or signal (from a paper, or untested here), when the direction or the edge after costs is not proven. It trades the rule, its mirror, or nothing.
- **`cost_aware`**: the direction is already established (for example by a random-direction test) and you only need the weights across settings.

## How it works
Inputs: for each setting j (one choice of the strategy's parameters), daily **gross** returns G (before costs) and daily **cost** returns K. Each walk-forward year uses all years so far for training and trades the next year.

**The pool of candidates** (chosen once, before any equation):
- without pairs: the settings as written;
- with pairs: each setting +j and its mirror −j, which takes the opposite of every trade, so its gross return is −g and it pays the same cost.

The versions differ only in which Sharpe goes into Eq. 1: the **net** Sharpe (section B) or the **gross** Sharpe with costs handled apart (section C, the one to use).

### A. Common to all versions

**Shrink each candidate's training Sharpe toward the average of the pool:**

$$\widehat{SR}_j = \overline{SR} + (1-\lambda)\,\big(SR_j - \overline{SR}\big) \tag{1}$$

where SR_j is candidate j's training Sharpe (net in B, gross in C), SR-bar the average over the pool, λ the shrinkage from Eq. 2 and SR-hat_j the shrunk Sharpe.

**How much to shrink:**

$$\lambda = \min\!\left(1,\ \frac{(1-\bar\rho)/T}{\operatorname{Var}_j(SR_j)}\right) \tag{2}$$

where ρ-bar is the average daily correlation between candidates, T the training length in years and Var_j(SR_j) the variance of the candidates' training Sharpes. The top is the spread of Sharpes expected from luck alone, the bottom the spread actually seen: λ = 1 trusts no difference (all shrunk to the average), λ = 0 trusts them all (no shrinking). λ falls as T grows, when candidates are more correlated (shared luck cancels), and when the real spread is large.

**Weights from the scores:**

$$w_j = \frac{\max(0, s_j)}{\sum_i \max(0, s_i)} \tag{3}$$

where s_j is candidate j's score (defined in B or C) and w_j its weight in the next test year. Only candidates with a **positive** score get weight; a negative score gets 0. The weights sum to 1; if no score is positive, every weight is 0 and the account is flat.

**Pairs only: combine a setting and its mirror into one position.** After Eq. 3 a setting has two weights, one on the rule as written (+j) and one on its mirror (−j). The account trades the difference:

$$d_j = w_{+j} - w_{-j} \tag{4}$$

where w_{+j} and w_{−j} are the weights from Eq. 3 of setting j and of its mirror, and d_j is the share of the account given to setting j: positive means trade the rule as written, negative means trade its mirror (the opposite trades), 0 means do not trade it. At most one of the two weights is ever positive, so d_j is simply whichever side won, with its sign. Without pairs there is no mirror, so d_j = w_j.
Example: w_{+j} = 0.55 and w_{−j} = 0 give d_j = +0.55 (55% of the account on the rule as written); w_{+j} = 0 and w_{−j} = 0.30 give d_j = −0.30 (30% on the mirror).

**Daily return in the test year:**

$$r_t = \sum_j \big(d_j\, g_{j,t} - |d_j|\, c_{j,t}\big) \tag{5}$$

where r_t is the account's return on test day t, d_j the position from Eq. 4, g_{j,t} setting j's gross return on day t and c_{j,t} its cost on day t (as a return). Each setting adds its gross return times its position, minus its cost times the size of the position: the cost is paid whichever side is traded, hence |d_j|.
Example: d_j = +0.55, gross return +0.40%, cost 0.02% give 0.55 × 0.40% − 0.55 × 0.02% = +0.21%. With d_j = −0.30 the same day gives −0.30 × 0.40% − 0.30 × 0.02% = −0.126%.

### B. Net version (plain shrink, plain pairs: kept for comparison)
`robust_walk_forward(G, K, pairs, cost_aware=False)`. Eq. 1 with the **net** Sharpe:

$$\widehat{SR}^{\,net}_j = \overline{SR}^{\,net} + (1-\lambda)\,\big(SR^{net}_j - \overline{SR}^{\,net}\big), \qquad SR^{net}_j = SR \text{ of } (g_j - c_j) \tag{6}$$

where g_j and c_j are candidate j's daily gross returns and costs in training, SR^net_j its net training Sharpe, SR-bar-net the average net Sharpe of the pool (with pairs about minus the average cost, since the mirrors' gross parts cancel) and λ from Eq. 2 computed on the net Sharpes.

Then the score is s_j = SR-hat-net_j, the weights come from Eq. 3 (only positive shrunk net Sharpes get weight, negative ones get 0), and with pairs Eq. 4 and Eq. 5 give the position and the test return. No speed limit.
Drawback: the known cost is shrunk together with the noisy return, so part of a costly setting's cost is forgiven as if it were bad luck.

### C. Cost-aware version: `cost_aware` and `pairs_cost_aware` (the ones to use)
Eq. 1 with the **gross** Sharpe only:

$$\widehat{SR}^{\,gross}_j = \overline{SR}^{\,gross} + (1-\lambda)\,\big(SR^{gross}_j - \overline{SR}^{\,gross}\big) \tag{7}$$

where SR^gross_j is candidate j's training Sharpe before costs, SR-bar-gross the average gross Sharpe of the pool (exactly 0 with pairs, since the mirrors cancel) and λ from Eq. 2 computed on the gross Sharpes.

**Cost in Sharpe units (known, so not shrunk):**

$$SR^{cost}_j = \frac{\text{mean daily cost}_j}{\text{std of daily gross return}_j}\,\sqrt{252} \tag{8}$$

where the mean daily cost and the standard deviation of the daily gross return are candidate j's, over the training years; √252 turns daily into yearly.

**Speed limit: drop any candidate whose cost uses more than a third of its shrunk gross Sharpe:**

$$\text{keep } j \text{ only if } SR^{cost}_j \le \tfrac{1}{3}\,\widehat{SR}^{\,gross}_j \tag{9}$$

where SR^cost_j is from Eq. 8 and SR-hat-gross_j from Eq. 7.

**Score: shrunk gross minus the full cost:**

$$s_j = \widehat{SR}^{\,gross}_j - SR^{cost}_j \tag{10}$$

where SR-hat-gross_j is from Eq. 7 and SR^cost_j from Eq. 8; s_j = 0 for a candidate dropped by Eq. 9.

Then the weights come from Eq. 3 (only positive scores get weight, negative ones get 0) and, for `pairs_cost_aware`, Eq. 4 and Eq. 5 give the position and the test return.

**When a side trades (`pairs_cost_aware`).** With pairs SR-bar-gross = 0, so Eq. 7 gives (1 − λ) times the gross Sharpe, and the speed limit (Eq. 9) becomes one hurdle for the rule as written (+) and for its mirror (−):

$$\pm\, SR^{gross}_j \ \ge\ \frac{3\,SR^{cost}_j}{1-\lambda} \tag{11}$$

where SR^gross_j is setting j's gross training Sharpe, SR^cost_j its cost from Eq. 8 and λ from Eq. 2. The edge must be at least three times its cost, inflated by the doubt (λ close to 1 means almost nothing can trade).

## Example (one training year, T = 3, correlation 0.6)

| Setting | Gross | Cost | Net |
|---|---|---|---|
| A | 1.4 | 0.10 | 1.30 |
| B | 1.1 | 0.05 | 1.05 |
| C | 0.5 | 0.30 | 0.20 |

| Weights | A | B | C | Mirrors |
|---|---|---|---|---|
| `cost_aware` (λ = 0.63) | 51% | 49% | 0% (speed limit) | – |
| `pairs_cost_aware` (λ = 0.29) | 55% | 45% | 0% (speed limit) | 0% |

For comparison, the net version (section B) without pairs gives setting C 18%: its known cost is partly forgiven.

## Usage
```python
from quant_research_toolkit.walkforward.robust_fit import cost_aware, pairs_cost_aware

r, folds = pairs_cost_aware(G, K)   # G, K: DataFrames, dates x settings (gross returns, costs as returns)
r, folds = cost_aware(G, K)         # folds: per test year λ, weight on rules, weight on mirrors, settings used, test Sharpe
```
`robust_walk_forward(G, K, pairs, cost_aware=False)` is the net version B, kept for comparison.

## Trading the weights as one account
Eq. 5 adds up each setting's return as if it traded alone and paid its own costs: an upper bound on costs. A real account holds one combined position and sends only its change, so a buy by one setting and a sell by another cancel before any order. Pass the shares d_j from Eq. 4 as `weights` to `net_mix` (`walkforward/ensemble.py`), and refit the shares once a year:

$$W_t = \sum_j d_j\, p_{j,t} \tag{12}$$

where W_t is the account's position at time t, d_j the share of setting j from Eq. 4 and p_{j,t} setting j's own position at time t (a negative d_j trades its mirror). The account trades only the changes in W_t.

## Limits
- With about ten years of one market, the weights tend to stay close to equal: the method protects more than it improves.
- It weights variations of one rule; it cannot rescue a rule with no edge, only refuse to trade it.
- Costs must be realistic: the guard is only as good as the cost estimate.

## Origin
I got the idea from listening to Robert Carver on The Algorithmic Advantage podcast: shrink Sharpe ratios toward their average, set a cost "speed limit", and let the data choose a rule's direction. For more details, see his book *Systematic Trading* (2015) and his more recent books. This page adapts the idea into a complete walk-forward method and writes it out formally (Eq. 1–12).
