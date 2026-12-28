# Definitions: metrics, significance tests, factor models and market exposure

Definitions of common performance and risk metrics for a trading strategy, of the tests that check whether its Sharpe ratio could be luck, of factor models, and of beta and correlation with the market.

## Notation

| Symbol | Meaning |
|---|---|
| rᵢ | daily return on day i (0.01 = 1%) |
| n | number of days |
| r̄ | mean daily return |
| σ | standard deviation of daily returns |
| 252 | trading days per year |
| T | length of the test data, in years |
| N | number of trials (versions tried) |
| Φ, Φ⁻¹ | standard normal CDF and its inverse |

## 1. Performance and risk metrics

#### 1.1 Equity curve

$$E_t = \prod_{i=1}^{t} (1 + r_i)$$

Value of 1 unit of money invested at the start, after day t.

#### 1.2 Total return

$$R_{total} = E_n - 1$$

Gain over the whole period (in money: starting capital × total return).

#### 1.3 CAGR (compound annual growth rate)

$$CAGR = E_n^{\,252/n} - 1$$

Average yearly growth, compounded.

#### 1.4 Annual volatility

$$\sigma_{ann} = \sigma \sqrt{252}$$

Typical size of the yearly ups and downs.

#### 1.5 Sharpe ratio

$$SR = \frac{\bar r}{\sigma}\sqrt{252}$$

Return per unit of total risk (excess over cash; cash taken as 0).

#### 1.6 Sortino ratio

$$Sortino = \frac{\bar r}{\sigma_{down}}\sqrt{252}, \qquad \sigma_{down} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} \min(r_i, 0)^2}$$

Return per unit of downside risk only: gains do not count as risk.

#### 1.7 Drawdown and maximum drawdown (MDD)

$$DD_t = 1 - \frac{E_t}{\max_{s \le t} E_s}, \qquad MDD = \max_t DD_t$$

Fall from the previous peak; MDD is the worst one.

#### 1.8 Calmar ratio

$$Calmar = \frac{CAGR}{MDD}$$

Growth per unit of worst drawdown.

#### 1.9 Hit ratio

$$HR = \frac{\text{days with } r_i > 0}{\text{days with } r_i \neq 0}$$

Share of trading days that made money (days without a trade are left out).

#### 1.10 Skewness

$$\gamma_3 = \frac{\frac{1}{n}\sum_i (r_i - \bar r)^3}{\sigma^3}$$

Asymmetry: above 0 means rare large gains, below 0 rare large losses.

#### 1.11 Kurtosis

$$\gamma_4 = \frac{\frac{1}{n}\sum_i (r_i - \bar r)^4}{\sigma^4}$$

Fat tails: 3 for normal returns; larger means more extreme days.

#### 1.12 Value at Risk, 95%, 1 day

$$VaR_{95} = -\,q_{0.05}(r)$$

Daily loss exceeded on only 5% of days (q₀.₀₅ = the 5% quantile of daily returns).

#### 1.13 Expected shortfall, 95%, 1 day

$$ES_{95} = -\,\mathbb{E}\left[\, r \mid r \le -VaR_{95} \,\right]$$

Average loss on those worst 5% of days.

#### 1.14 Worst and best day

$$\min_i r_i, \qquad \max_i r_i$$

Single worst and best daily return.

## 2. Significance tests: is the Sharpe ratio luck?

Null hypothesis: the true Sharpe ratio is 0 (no edge).

### 2.1 t-statistic and p-values

#### 2.1.1 t-statistic

$$z = \widehat{SR}\,\sqrt{T}, \qquad SE\big(\widehat{SR}\big) \approx \frac{1}{\sqrt{T}}$$

How many standard errors the measured Sharpe is from 0 (the same test as "mean return = 0").

#### 2.1.2 p-value, one test

$$p_1 = 1 - \Phi(z)$$

Chance that luck alone gives a result at least this good (one-sided).

#### 2.1.3 p-value, best of N trials

$$p_N = 1 - \Phi(z)^N$$

The same chance when the best of N tries was kept (Šidák correction; Šidák, 1967).

#### 2.1.4 Bar for 5%

$$t_{5\%} = \Phi^{-1}\!\left(0.95^{1/N}\right), \qquad SR_{5\%} = \frac{t_{5\%}}{\sqrt{T}}$$

t-statistic, and Sharpe, needed so that the best-of-N p-value is 0.05.

#### 2.1.5 Strict bar for new strategies (Harvey, Liu and Zhu, 2016)

$$t > 3, \qquad SR_{HLZ} = \frac{3}{\sqrt{T}}$$

So many strategies are tried across the field that 5% is too lenient for a new one.

### 2.2 Probabilistic Sharpe Ratio (PSR)

Bailey and López de Prado (2012).

$$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\,\sqrt{T - 1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\,\widehat{SR}^2}}\right)$$

| Symbol | Meaning |
|---|---|
| PSR | probability that the true Sharpe is above the benchmark |
| SR (hat) | measured **daily** Sharpe ratio |
| SR\* | benchmark Sharpe (daily); 0 for PSR(0) |
| T | number of **daily** observations here |
| γ₃, γ₄ | skewness and kurtosis of daily returns |
| denominator | corrects for non-normal returns: positive skew helps, fat tails hurt |

#### 2.2.1 PSR(0): is the Sharpe different from 0?

$$PSR(0) = \Phi\!\left(\frac{\widehat{SR}\,\sqrt{T - 1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\,\widehat{SR}^2}}\right)$$

The PSR with benchmark 0: probability that the true Sharpe is above 0, for **one** test (no trials counted). Significant if PSR(0) ≥ 0.95.
It is the t-test of 2.1 corrected for skew and fat tails: with normal returns, PSR(0) ≈ 1 − p₁.
The DSR below asks the harder question: is the Sharpe above what the best of N trials would show by luck?

### 2.3 Deflated Sharpe Ratio (DSR)

Bailey and López de Prado (2014): the PSR measured against the Sharpe ratio the best of N trials would reach by luck.

$$SR^*_{luck} = \sqrt{V\left[\widehat{SR}_n\right]}\left[(1 - \gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right]$$

$$DSR = PSR\left(SR^*_{luck}\right)$$

| Symbol | Meaning |
|---|---|
| SR\*_luck | Sharpe the best of N no-edge trials would show by luck |
| V[SR_n] | variance of the trials' daily Sharpe ratios (if unknown: 1/T, the spread of pure luck) |
| γ ≈ 0.5772 | Euler–Mascheroni constant |
| DSR | probability the true Sharpe beats luck, after selection, sample length and non-normality |

### 2.4 Decision, N and T

- **Significant** if the best-of-N p-value ≤ 0.05 and DSR ≥ 0.95; **confirmed** if it also passes t > 3.
- A p-value of 0.16 means "results this good appear 16% of the time with no edge", not "16% chance it is luck".
- **N** = versions you could have picked as "the strategy" because they looked best on the test data: alternatives compared, changes made after seeing results, searched settings, failed ideas, trials done elsewhere. Not: robustness checks where nothing is picked, benchmarks, bug fixes, rules fixed in advance. If unsure, round up.
- **T** = the out-of-sample period only (where nothing was chosen), in years = trading days / 252. Never the in-sample period.

## 3. Factor models: is the return a known factor?

#### 3.1 Regression

$$R_t - RF_t = \alpha + \beta\,(MKT_t - RF_t) + s\,SMB_t + h\,HML_t + m\,MOM_t + \varepsilon_t$$

Explains the strategy's **excess return** (its return above the risk-free rate) by exposure to known factors. CAPM (Sharpe, 1964) uses the market only, the Fama–French three-factor model (Fama and French, 1993) adds SMB and HML, the Carhart four-factor model (Carhart, 1997) adds MOM. Factor data: Kenneth French's data library.

| Symbol | Meaning |
|---|---|
| Rₜ | strategy's return on day t |
| RFₜ | risk-free rate on day t (one-month Treasury bill) |
| Rₜ − RFₜ | strategy's **excess return**: return above the risk-free rate |
| α | excess return the factors cannot explain (alpha), usually shown annualised |
| β, s, h, m | loadings: exposure to each factor |
| MKTₜ − RFₜ | market's **excess return**: the return of all US stocks (value-weighted, Kenneth French's data) above the risk-free rate |
| SMB | small minus big stocks (size) |
| HML | high minus low book-to-market: cheap (value) minus expensive (growth) |
| MOM | past winners minus past losers (momentum) |
| ε | residual: what is left |

Alpha falls as factors are added when a factor explains part of the return; it rises when the exposures should have hurt.

#### 3.2 R² and adjusted R²

$$R^2 = 1 - \frac{\sum_t \hat\varepsilon_t^{\,2}}{\sum_t (y_t - \bar y)^2}, \qquad \bar R^2 = 1 - (1 - R^2)\,\frac{n - 1}{n - k - 1}$$

Share of the strategy's ups and downs the factors explain (y = excess return, k = number of factors). Adjusted R² penalises extra factors, so models with different numbers of factors can be compared. R² says how much is explained, not whether alpha is real.

#### 3.3 t-statistic and F-test

$$t = \frac{\hat\alpha}{SE(\hat\alpha)}, \qquad F = \frac{R^2 / k}{(1 - R^2)/(n - k - 1)}$$

t tests one coefficient against 0 (|t| > 1.96: significant at 5%, two-tailed); F tests whether the factors explain anything jointly.

#### 3.4 Newey–West (HAC) standard errors

Newey and West (1987).

$$\widehat{V}_{HAC} = (X'X)^{-1}\left[\sum_t \hat\varepsilon_t^{\,2} x_t x_t' + \sum_{l=1}^{L} \left(1 - \frac{l}{L+1}\right) \sum_t \hat\varepsilon_t \hat\varepsilon_{t-l}\left(x_t x_{t-l}' + x_{t-l} x_t'\right)\right](X'X)^{-1}$$

Standard errors that stay valid when the errors change size over time (heteroskedasticity) or are related across days (autocorrelation, up to L lags). Plain OLS errors are then usually too small, making alpha look more significant than it is.

#### 3.5 Variance inflation factor (VIF)

$$VIF_j = \frac{1}{1 - R_j^2}$$

R²ⱼ is the R² of factor j regressed on the other factors. Overlapping factors cannot be told apart, so their standard errors grow by √VIF. Above 5 is a warning, above 10 serious. Coefficients stay unbiased.

#### 3.6 Residual diagnostics

| Test | Detects | Reading |
|---|---|---|
| Breusch–Pagan | heteroskedasticity (error size depends on the factors) | p < 0.05: present |
| Ljung–Box | autocorrelation up to L lags | p < 0.05: present |
| Durbin–Watson | first-order autocorrelation | about 2: none; below 2 positive, above 2 negative |
| Jarque–Bera | non-normal residuals (skew, fat tails) | p < 0.05: not normal; large samples tolerate it |

If heteroskedasticity or autocorrelation is present, read the Newey–West t-statistics, not the plain OLS ones.

## 4. Market exposure: beta and correlation

#### 4.1 Beta (simple regression on the market)

$$r_{p,t} = \alpha + \beta\, r_{m,t} + \varepsilon_t, \qquad \beta = \frac{\operatorname{Cov}(r_p,\ r_m)}{\operatorname{Var}(r_m)}$$

| Symbol | Meaning |
|---|---|
| r_p,t | return of the strategy or portfolio on day t |
| r_m,t | return of the benchmark on day t (e.g. SPY for the S&P 500) |
| α | daily return not explained by the market |
| β | slope: how much the strategy moves per 1% market move |
| ε_t | residual |
| Cov, Var | covariance of the two return series; variance of the benchmark |

β = 1 moves one for one with the market, 0 not at all, below 0 against it. It doubles if the position doubles.

#### 4.2 Correlation and its link to beta

$$\rho = \frac{\operatorname{Cov}(r_p,\ r_m)}{\sigma_p\,\sigma_m}, \qquad \beta = \rho\,\frac{\sigma_p}{\sigma_m}$$

| Symbol | Meaning |
|---|---|
| ρ | correlation: how tightly the two move together, from −1 to 1; unchanged if the position is scaled |
| σ_p, σ_m | standard deviations of the daily returns of the strategy and the benchmark |

Correlation says **whether** the strategy moves with the market; beta says **how much**. A strategy can be highly correlated but have a small beta (small position), or the reverse.

#### 4.3 Beta here vs the market loading in a factor model

| | Simple beta (4.1) | Factor model (3.1) |
|---|---|---|
| Returns | raw returns | excess returns (minus RF on both sides) |
| Market | a chosen benchmark (e.g. SPY, the 500 largest US stocks) | all US stocks (MKT) |
| Other factors | none | size, value, momentum (in the three- and four-factor models) |
| α means | return beyond the market's moves | return beyond the market's moves and the risk-free rate |

The two betas are usually close: the S&P 500 is about 80% of the US market's value, and the daily risk-free rate (about 0.02% at 5% a year) is tiny next to daily market moves (about 1%), so it changes α but hardly β. They differ when the strategy also loads on size, value or momentum, because the factor model measures the market beta while holding those fixed.

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*, 52(1), 57–82.
- Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
- Harvey, C. R., Liu, Y. & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Sharpe, W. F. (1964). Capital asset prices: a theory of market equilibrium under conditions of risk. *Journal of Finance*, 19(3), 425–442.
- Šidák, Z. (1967). Rectangular confidence regions for the means of multivariate normal distributions. *Journal of the American Statistical Association*, 62(318), 626–633.

