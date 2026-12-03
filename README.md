# Bayesian Marketing Mix Modeling: A Beginner's Guide

*A mathematical introduction + code walkthrough for estimating the return on marketing spend in PyMC.*

[Open the Jupyter workshop](bayesian_mmm_workshop.ipynb) for the walkthrough, saved plots and results, and exercises. The example uses simulated weekly revenue and channel spend.

Suppose you have $6000 to spend on marketing every week. You have three options: Google, Facebook, and YouTube. How do you distribute this money? A seemingly simple question, but what data would you actually need to answer it?

Say we have weekly spend on each platform and total revenue. We could regress revenue on spend and interpret the coefficients as returns. But spending twice as much does not necessarily generate twice as much revenue. An ad I see today might lead to a purchase next week. And what if we spend more precisely when customers are already more likely to buy?

In this tutorial I formulate a simple marketing mix model (MMM) to account for these issues. We use fake data, since it gives us the luxury of knowing the parameters we are trying to estimate!

## 1. Formulating the model

Let $Y_t$ denote weekly revenue and $X_{tj}$ the spend on channel $j$ during week $t$. Our first attempt might be

$$Y_t \sim \mathcal N(\mu_t,\sigma^2),\qquad \mu_t=\alpha+\sum_j\beta_j X_{tj}.$$

The assumption is that every additional dollar produces the same return.

### Adstock

To account for lagged effects, replace spend with a weighted average of current and past spend:

$$A_{tj}=\sum_{l=0}^{7}w_{lj}X_{t-l,j},\qquad w_{lj}=\frac{\theta_j^l}{\sum_{k=0}^{7}\theta_j^k}.$$

When $\theta$ approaches zero, only the current week matters. A larger value means the effect persists longer. Normalization keeps the scale comparable. We assume zero spend before the observation window.

### Saturation

Now consider diminishing returns.

$$f(A)=\frac{A}{A+K}.$$

$K$ is the adstock level at which the response reaches half its maximum. Multiplying by $\beta$ gives us the maximum incremental weekly revenue attributable to a channel. This is a Hill function with exponent fixed at one.

Our complete model is

$$\mu_t=\alpha+\gamma t/T+\delta_1\sin(2\pi t/52)+\delta_2\cos(2\pi t/52)+\sum_j\beta_j f(A_{tj}).$$

The trend and seasonal terms allow revenue to change independently of marketing.

## 2. Generating data

We simulate three years of weekly data, with monetary units in thousands of dollars. Spend is randomized independently across channels, which makes attribution easier than it would be with actual observational data.

## 3. The Bayesian part

Rather than specifying a single value for each parameter, we specify distributions. A Beta prior for adstock, LogNormal for half-saturation, HalfNormal for positive channel effects, and Normal priors for baseline and trend. These priors are illustrative and specific to the units used here.

See [mmm.py](mmm.py) for the complete implementation. The likelihood only sees the first 130 weeks. We calculate predictions for the last 26 weeks conditional on known spend, but never use held-out revenue to fit parameters.

## 4. Did the model work?

Before interpreting coefficients, inspect R-hat, effective sample sizes and divergences. Compare held-out predictions against a trend-and-seasonality baseline. Good predictions do not necessarily imply correct individual channel contributions, particularly when channels are correlated.

## 5. How much should we spend?

Average ROAS is modeled incremental revenue divided by historical spend. Marginal ROAS asks what happens if I spend one additional dollar. For constant spend maintained until adstock settles, $A=X$, so

$$\frac{d}{dX}\frac{\beta X}{X+K}=\frac{\beta K}{(X+K)^2}.$$

The channel that historically generated the most revenue may not be where we should put the next dollar.

We maximize expected incremental revenue over posterior draws subject to a $6000 weekly budget and bounds based on training spends. This is a steady-state allocation, not an optimization for the very next week. The posterior distribution of gains relative to equal allocation expresses uncertainty about the decision.

## A note on causality

There is an important assumption I have swept under the rug. In generating fake data, we randomized spend. Real budgets are rarely randomized. A company might increase search advertising in anticipation of high demand and our model might attribute that increase to advertising itself. Bayesian inference does not magically solve this problem. Lift experiments and geo experiments can help calibrate response curves.

## Reproduce the analysis

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python mmm.py
```

The script writes five figures to `figures/`, a diagnostics CSV and a results report. Numerical outputs should be checked before interpreting the model. This is a synthetic-data tutorial, not an empirical assessment of advertising platforms.

Further reading: [PyMC](https://www.pymc.io/) and [Google Meridian](https://developers.google.com/meridian).
