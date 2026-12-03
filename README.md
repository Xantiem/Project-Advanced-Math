# Do real populations actually follow the predator-prey model?

Project for Advanced Math. An analysis of 57 years of Hudson's Bay Company fur records to test whether hares and lynx follow the Lotka-Volterra predator-prey model.

**Website:** https://xantiem.github.io/math

## Question

Do lynx and hares follow the Lotka-Volterra model? The model describes hares (x) and lynx (y) with two differential equations:

```
dx/dt = x (a - b y)
dy/dt = y (c x - d)
```

where a is hare growth, b is how hard lynx hunt, c is how much eaten hares add to the lynx population, and d is lynx die-off.

## Data

- `lynxhare.csv`: yearly numbers of hare and lynx pelts traded by the Hudson's Bay Company, 1847-1903 (57 observations, no missing values).
- Original source: https://gist.github.com/michaelosthege/27315631c1aedbe55f5affbccabef1ca
- The script divides the counts by 1000, so all results are in thousands of pelts. Pelt counts are only a proxy for real population size.

## Analyses

### Analysis 1: fitting the Lotka-Volterra model (parametric)

The ODEs are fitted to the data with non-linear least squares (`scipy.optimize.least_squares`. Output: parameters with standard errors, R², equilibrium, and model cycle length.

### Analysis 2: model-free test of predator-prey feedback (statistical)

This analysis uses no differential equations. It works on the log of both series.

- **2a. VAR and Granger causality** (`statsmodels`): a vector autoregression where each species is predicted from the past of both species. The lag order is chosen by BIC (2 lags). Granger tests ask whether the other species' past improves the prediction.
- **2b. Cross-spectral analysis** (`scipy.signal`): coherence and phase lag between the two series at each cycle length

The stationarity of the log series is also checked with an Augmented Dickey-Fuller test.

## Main findings

**Analysis 1**
- The fitted equilibrium is about 48.3 thousand hares and 24.9 thousand lynx, with a model cycle of 9.2 years.
- The lynx fit is decent (R² = 0.73), but the hare fit is very poor (R² = 0.04). The model repeats one identical cycle, while real hare numbers range from 2 to 153 thousand.
- In the phase portrait the observed path circles the equilibrium, but the loops differ in size, which a single fixed model orbit cannot reproduce.

**Analysis 2**
- Both series are stationary (ADF p < 0.001).
- Granger causality: lynx effect on hare is borderline (F = 3.09, p = 0.0497) and hare effect on lynx is not significant (F = 0.62, p = 0.54). The data therefore do not show two-way feedback loop. The lynx effect on hare population also depends on the lag choice (with 4 lags it is not significant).
- The impulse response shows that a lynx shock is followed by a delayed fall in hares, with a minimum about 5 years later.
- Coherence between the series peaks at 0.86 at an 8-year cycle, so hares and lynx share the same rhythm. The lynx lag behind hare at that cycle is about 0.5 years, much shorter than the 2.3 years (T/4) implied by the fitted model.

The data does share the model's rhythm (cycle of about 9-10 years) but not its fixed amplitude, and the delay between predator and prey is shorter than the model predicts.

## Repository structure

```
.
├── README.md              this file
├── main.py                all code: summary statistics, Analysis 1, Analysis 2, figures
├── lynxhare.csv           the dataset
├── index.html             the website source
└── figures/
    ├── fig1_timeseries_fit.pdf / .png         Analysis 1: data and fitted model
    ├── fig2_phase_portrait.pdf / .png         Analysis 1: phase portrait
    ├── fig3_coherence_phase.pdf / .png        Analysis 2: coherence and phase lag
    └── fig4_impulse_response.pdf / .png       Analysis 2: VAR impulse responses
```

## Packages:

```
numpy, pandas, matplotlib, scipy and statsmodels
```

## Dataset:
[Dataset source available here](https://gist.github.com/michaelosthege/27315631c1aedbe55f5affbccabef1ca)
