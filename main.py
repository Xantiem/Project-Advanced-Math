"""
Project Advanced Math: Do lynx and hares follow the Lotka-Volterra model?

Data: Hudson's Bay Company pelt records 1847-1903 analysed in thousands.

Analysis 1  FIT
    Fit the Lotka-Volterra ODEs to the data (non-linear least squares) and judge the fit.
        dx/dt = x (a - b y)      x = hare
        dy/dt = y (c x - d)      y = lynx
Analysis 2  STATISTICAL TEST (model-free, no ODE)
    Is there a detectable predator-prey feedback between hare and lynx?
        2a  VAR model + Granger causality on log-abundances
        2b  Cross-spectral analysis: coherence and phase lag
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.signal import find_peaks, csd, coherence
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

os.chdir(os.path.dirname(os.path.abspath(__file__)))
CSV = "lynxhare.csv"
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=170)
    plt.close(fig)


df = pd.read_csv(CSV)
yr = df.year.to_numpy()
H = df.hare.to_numpy() / 1000.0            # thousands of pelts
L = df.lynx.to_numpy() / 1000.0
t = (yr - yr[0]).astype(float)

# =========================================================
# SUMMARY STATISTICS: what does the raw data look like?
# =========================================================

print("=== SUMMARY STATISTICS (thousands of pelts) ===")
print(f"Period: {yr[0]}-{yr[-1]}  ({len(yr)} yearly observations, "
      f"missing values: {int(df[['hare', 'lynx']].isna().sum().sum())})")
summ = pd.DataFrame({"hare": H, "lynx": L}).describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
summ["CV"] = summ["std"] / summ["mean"]                      # relative variability
summ["year_min"] = [yr[H.argmin()], yr[L.argmin()]]
summ["year_max"] = [yr[H.argmax()], yr[L.argmax()]]
print(summ.round(2).to_string())
print(f"Max/min ratio: hare {H.max() / H.min():.0f}x, lynx {L.max() / L.min():.0f}x")
print(f"Pearson correlation hare-lynx (same year): {np.corrcoef(H, L)[0, 1]:.2f}")
print(f"Lag-1 autocorrelation: hare {np.corrcoef(H[:-1], H[1:])[0, 1]:.2f}, "
      f"lynx {np.corrcoef(L[:-1], L[1:])[0, 1]:.2f}")
pk_H, _ = find_peaks(H, prominence=20, distance=6)
pk_L, _ = find_peaks(L, prominence=15, distance=6)
print(f"Hare peaks: {yr[pk_H].tolist()}  (gaps {np.diff(yr[pk_H]).tolist()} yr)")
print(f"Lynx peaks: {yr[pk_L].tolist()}  (gaps {np.diff(yr[pk_L]).tolist()} yr)")
print(f"Mean peak-to-peak spacing: hare {np.diff(yr[pk_H]).mean():.1f} yr, "
      f"lynx {np.diff(yr[pk_L]).mean():.1f} yr")

# =====================================================================
# ANALYSIS 1: fit the Lotka-Volterra ODE model
# =====================================================================
def simulate(theta, t_eval):
    a, b, c, d, x0, y0 = theta
    sol = solve_ivp(lambda _, z: [z[0] * (a - b * z[1]), z[1] * (c * z[0] - d)],
                    (t_eval[0], t_eval[-1]), [x0, y0], t_eval=t_eval,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    if sol.y.shape[1] != len(t_eval):      # integrator failed -> large penalty
        return np.full((2, len(t_eval)), 1e6)
    return sol.y


def residuals(theta):
    """Standardised residuals so hare and lynx carry equal weight."""
    x, y = simulate(theta, t)
    return np.concatenate([(x - H) / H.std(), (y - L) / L.std()])


# multi-start least squares (the LV objective has many local optima)
rng = np.random.default_rng(0)
base = np.array([0.7, 0.03, 0.013, 0.65, 20.0, 45.0])
lo = np.array([0.05, 0.002, 0.001, 0.05, 1, 1])
hi = np.array([3.0, 0.5, 0.2, 3.0, 200, 200])
best = None
for i in range(60):
    start = base if i == 0 else np.clip(base * np.exp(rng.normal(0, 0.3, 6)),
                                        lo * 1.01, hi * 0.99)
    try:
        r = least_squares(residuals, start, bounds=(lo, hi), x_scale=base)
    except Exception:
        continue
    if best is None or r.cost < best.cost:
        best = r

theta = best.x
a, b, c, d, x0, y0 = theta
n, k = len(best.fun), len(theta)
cov = (2 * best.cost / (n - k)) * np.linalg.pinv(best.jac.T @ best.jac)
se = np.sqrt(np.diag(cov))

xm, ym = simulate(theta, t)
r2 = lambda o, m: 1 - np.sum((o - m) ** 2) / np.sum((o - o.mean()) ** 2)
xs, ys = d / c, a / b                          # equilibrium
xl, yl = simulate(theta, np.linspace(0, 120, 3000))   # long run for the phase portrait

print("=== ANALYSIS 1: Lotka-Volterra fit ===")
for nm, v, s in zip(["a", "b", "c", "d", "x0", "y0"], theta, se):
    print(f"  {nm:>2} = {v:8.4f} +/- {s:.4f}")
print(f"  R^2 hare = {r2(H, xm):.2f},  R^2 lynx = {r2(L, ym):.2f}")
print(f"  Equilibrium: hare d/c = {xs:.1f}, lynx a/b = {ys:.2f}")

# figure 1: time series with fit
tf = np.linspace(0, t[-1], 800)
xf, yf = simulate(theta, tf)
fig, axs = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
for ax, obs, fit, col, dark, lab in [(axs[0], H, xf, "tab:green", "darkgreen", "Hare"),
                                     (axs[1], L, yf, "tab:red", "darkred", "Lynx")]:
    ax.plot(yr, obs, "o", color=col, label=f"Observed {lab.lower()}")
    ax.plot(yr[0] + tf, fit, "-", color=dark, label="Lotka-Volterra fit")
    ax.set_ylabel(f"{lab} (thousands)")
    ax.legend(frameon=False, fontsize=8)
axs[1].set_xlabel("Year")
fig.suptitle("Analysis 1: Lotka-Volterra fit to the Hudson's Bay pelt data")
fig.tight_layout()
save(fig, "fig1_timeseries_fit")

# figure 2: phase portrait
fig, ax = plt.subplots(figsize=(6.5, 6))
X, Y = np.meshgrid(np.linspace(0.5, 170, 24), np.linspace(0.5, 90, 24))
dX, dY = X * (a - b * Y), Y * (c * X - d)
m = np.hypot(dX, dY)
ax.quiver(X, Y, dX / m, dY / m, color="lightgrey", width=0.003)
ax.plot(xl, yl, "-", color="tab:blue", lw=1, alpha=0.7, label="Model orbit")
ax.plot(H, L, "o-", color="k", ms=4, lw=0.8, label=f"Observed {yr[0]}-{yr[-1]}")
ax.plot(H[0], L[0], "go", ms=9, label=str(yr[0]))
ax.plot(H[-1], L[-1], "rs", ms=9, label=str(yr[-1]))
ax.plot(xs, ys, "k*", ms=14, label="Equilibrium")
ax.set(xlabel="Hare (thousands)", ylabel="Lynx (thousands)",
       title="Phase portrait: data vs model orbit")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "fig2_phase_portrait")

# ==========================================================
# ANALYSIS 2: model-free statistical test of predator-prey feedback
# ==========================================================
lh, ll = np.log(H), np.log(L)                  # logs tame the huge hare variance
data = pd.DataFrame({"hare": lh, "lynx": ll})

print("\n=== ANALYSIS 2: model-free time-series analysis ===")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    adf_p = {col: round(adfuller(data[col])[1], 3) for col in data}
print("ADF stationarity test p-values (log data):", adf_p)

# 2a: VAR + Granger causality
# BIC penalises extra lags harder than AIC: safer with only 57 observations
p_aic = VAR(data).fit(maxlags=4, ic="aic").k_ar
p = max(VAR(data).fit(maxlags=4, ic="bic").k_ar, 1)
var = VAR(data).fit(p)
g1 = var.test_causality("lynx", ["hare"], kind="f")   # hare -> lynx
g2 = var.test_causality("hare", ["lynx"], kind="f")   # lynx -> hare
print(f"2a VAR order: BIC picks {p} (AIC would pick {p_aic}, too many lags for 57 points)")
print(f"   hare -> lynx: F = {g1.test_statistic:.2f}, p = {g1.pvalue:.4f}")
print(f"   lynx -> hare: F = {g2.test_statistic:.2f}, p = {g2.pvalue:.4f}")
print("   VAR coefficient matrices (rows: hare, lynx; columns: lagged hare, lagged lynx):")
for i, A in enumerate(var.coefs, 1):
    print(f"   lag {i}:\n{np.round(A, 2)}")

# 2b: coherence and phase
nper = 32
f, Cxy = coherence(lh, ll, nperseg=nper, noverlap=nper // 2)
_, Pxy = csd(lh, ll, nperseg=nper, noverlap=nper // 2)
# only search the band where a predator-prey cycle can live (6-15 yr); with few averaged
# segments, coherence at short periods is noisy and inflated
band = np.where((1 / f[1:] >= 6) & (1 / f[1:] <= 15))[0] + 1
i = band[np.argmax(Cxy[band])]
lag = -np.angle(Pxy[i]) / (2 * np.pi * f[i])           # positive = lynx lags hare
print(f"2b peak coherence {Cxy[i]:.2f} at period {1 / f[i]:.1f} yr, lynx lag = {lag:.1f} yr")

# figure 3: coherence and phase lag vs period
period = 1 / f[1:]
phase_lag = -np.angle(Pxy[1:]) / (2 * np.pi * f[1:])
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(period, Cxy[1:], "o-", color="tab:purple")
axs[0].plot(1 / f[i], Cxy[i], "k*", ms=14, label=f"Peak: {Cxy[i]:.2f} at {1 / f[i]:.1f} yr")
axs[0].axvspan(6, 15, color="lightgrey", alpha=0.4, label="Search band (6-15 yr)")
axs[0].set(xlabel="Period (years)", ylabel="Coherence", ylim=(0, 1.05),
           title="2b  Coherence of log hare and log lynx", xlim=(1.8, 20))
axs[0].legend(frameon=False, fontsize=8)
axs[1].plot(period, phase_lag, "o-", color="tab:orange")
axs[1].axhline(0, color="grey", lw=0.5)
axs[1].axvline(1 / f[i], color="k", ls="--", label=f"Dominant period {1 / f[i]:.1f} yr")
axs[1].set(xlabel="Period (years)", ylabel="Lynx lag behind hare (years)",
           title="2b  Phase lag", xlim=(1.8, 20), ylim=(-3, 3))
axs[1].legend(frameon=False, fontsize=8)
fig.suptitle("Analysis 2: cross-spectral analysis")
fig.tight_layout()
save(fig, "fig3_coherence_phase")

# figure 4: impulse responses of the VAR
steps = 10
irf = var.irf(steps).irfs                     # [h, response, shock]
h = np.arange(steps + 1)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
axs[0].plot(h, irf[:, 1, 0], "o-", color="tab:red")
axs[0].set(title="Shock to hare, response of lynx")
axs[1].plot(h, irf[:, 0, 1], "o-", color="tab:green")
axs[1].set(title="Shock to lynx, response of hare")
for ax in axs:
    ax.axhline(0, color="grey", lw=0.5)
    ax.set(xlabel="Years after shock")
axs[0].set_ylabel("Response (log scale)")
fig.suptitle("Analysis 2: VAR impulse responses")
fig.tight_layout()
save(fig, "fig4_impulse_response")
