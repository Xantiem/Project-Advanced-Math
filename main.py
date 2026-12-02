"""
Project Advanced Math: Do lynx and hares follow the Lotka-Volterra model?

Data: The 1914 value is flagged `interpolated` and is left out of the model fit.


Analysis 1  FIT      
Fit the Lotka-Volterra ODEs to the data (non-linear least squares) and judge how well they describe it.
dx/dt = x (a - b y)      x = hare
dy/dt = y (c x - d)      y = lynx
Analysis 2  TEST     Time-series tests of the model's sharp predictions:
E1 period T = 2*pi/sqrt(a d)       (autocorrelation, FFT)
E2 lynx lag = T/4                  (cross-correlation)
E3 time means = d/c and a/b        (Volterra's law)
E4 conserved quantity V is constant
E5 every cycle peaks equally high

"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.signal import find_peaks

CSV = "lynxhare_clean.csv"
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(CSV)
yr, H, L = df.year.to_numpy(), df.hare.to_numpy(), df.lynx.to_numpy()
t = (yr - yr[0]).astype(float)
use = ~df.interpolated.to_numpy()          # observations used in the fit

# =====================================================================
# ANALYSIS 1  --  fit the Lotka-Volterra ODE model
# =====================================================================

def simulate(theta, t_eval):
    a, b, c, d, x0, y0 = theta
    sol = solve_ivp(lambda _, z: [z[0] * (a - b * z[1]), z[1] * (c * z[0] - d)],
                    (t_eval[0], t_eval[-1]), [x0, y0], t_eval=t_eval,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    if sol.y.shape[1] != len(t_eval): # integrator failed = big penalty
        return np.full((2, len(t_eval)), 1e6)
    return sol.y


def residuals(theta):
    """Standardised residuals so hare and lynx carry equal weight."""
    x, y = simulate(theta, t)
    return np.concatenate([((x - H) / H.std())[use], ((y - L) / L.std())[use]])


# multi-start least squares (the LV objective has many local optima)
rng = np.random.default_rng(0)
base = np.array([0.7, 0.35, 0.018, 0.65, 25.0, 3.0])
lo = np.array([0.05, 0.01, 0.001, 0.05, 1, 0.1])
hi = np.array([3.0, 3.0, 0.2, 3.0, 200, 20])
best = None
for i in range(40):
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
pd.DataFrame({"param": ["a", "b", "c", "d", "x0", "y0"],
              "value": theta, "std_err": se}).to_csv("fitted_parameters.csv", index=False)

xm, ym = simulate(theta, t)
r2 = lambda o, m: 1 - np.sum((o - m)[use] ** 2) / np.sum((o[use] - o[use].mean()) ** 2)
xs, ys = d / c, a / b                          # equilibrium
tl = np.linspace(0, 120, 2000)
xl, yl = simulate(theta, tl)                   # long run for the phase portrait

print("=== ANALYSIS 1: Lotka-Volterra fit ===")
for nm, v, s in zip(["a", "b", "c", "d", "x0", "y0"], theta, se):
    print(f"  {nm:>2} = {v:8.4f} +/- {s:.4f}")
print(f"  R^2 hare = {r2(H, xm):.2f},  R^2 lynx = {r2(L, ym):.2f}")
print(f"  Equilibrium: hare d/c = {xs:.1f}, lynx a/b = {ys:.2f}")

# figure 1: time series with fit
tf = np.linspace(0, t[-1], 600)
xf, yf = simulate(theta, tf)
fig, axs = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
for ax, obs, fit, col, dark, lab in [(axs[0], H, xf, "tab:green", "darkgreen", "Hare"),
                                     (axs[1], L, yf, "tab:red", "darkred", "Lynx")]:
    ax.plot(yr[use], obs[use], "o", color=col, label=f"Observed {lab.lower()}")
    ax.plot(yr[~use], obs[~use], "o", mfc="none", color=col, label="Interpolated (not fitted)")
    ax.plot(yr[0] + tf, fit, "-", color=dark, label="Lotka-Volterra fit")
    ax.set_ylabel(f"{lab} (thousands)")
    ax.legend(frameon=False, fontsize=8)
axs[1].set_xlabel("Year")
fig.suptitle("Analysis 1: Lotka-Volterra fit to the Hudson's Bay pelt data")
fig.tight_layout()
fig.savefig("figures/fig1_timeseries_fit.pdf")
plt.close(fig)

# figure 2: phase portrait
fig, ax = plt.subplots(figsize=(6.5, 6))
X, Y = np.meshgrid(np.linspace(0.5, 110, 22), np.linspace(0.1, 7.5, 22))
dX, dY = X * (a - b * Y), Y * (c * X - d)
m = np.hypot(dX, dY)
ax.quiver(X, Y, dX / m, dY / m, color="lightgrey", width=0.003)
ax.plot(xl, yl, "-", color="tab:blue", lw=1, alpha=0.7, label="Model orbit")
ax.plot(H, L, "o-", color="k", ms=4, lw=0.8, label="Observed 1897-1935")
ax.plot(H[0], L[0], "go", ms=9, label="1897")
ax.plot(H[-1], L[-1], "rs", ms=9, label="1935")
ax.plot(xs, ys, "k*", ms=14, label="Equilibrium")
ax.set(xlabel="Hare (thousands)", ylabel="Lynx (thousands)",
       title="Phase portrait: data vs model orbit")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig2_phase_portrait.pdf")
plt.close(fig)

# =====================================================================
# ANALYSIS 2  --  test the model's predictions against the data
# =====================================================================
def acf(x, maxlag):
    x = x - x.mean()
    full = np.correlate(x, x, "full")[len(x) - 1:]
    return full[:maxlag + 1] / full[0]


def xcorr(x, y, maxlag):
    """corr(x(t), y(t+k)) for k = -maxlag..maxlag; k > 0 means y lags x."""
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    ks = np.arange(-maxlag, maxlag + 1)
    out = [np.mean(x[:len(x) - k] * y[k:]) if k >= 0 else np.mean(x[-k:] * y[:len(y) + k])
           for k in ks]
    return ks, np.array(out)


V = lambda x, y: c * x - d * np.log(x) + b * y - a * np.log(y)

print("\n=== ANALYSIS 2: expectation vs reality ===")
# E1 period
T_pred = 2 * np.pi / np.sqrt(a * d)
ac_h, ac_l = acf(H, 20), acf(L, 20)
T_obs_h, T_obs_l = find_peaks(ac_h)[0][0], find_peaks(ac_l)[0][0]
f = np.fft.rfftfreq(len(H), 1.0)[1:]
T_fft = 1 / f[np.argmax(np.abs(np.fft.rfft(H - H.mean()))[1:] ** 2)]
print(f"E1 period: expected {T_pred:.1f} yr | ACF hare {T_obs_h}, lynx {T_obs_l} | FFT {T_fft:.1f}")

# E2 lag
ks, xc = xcorr(H, L, int(T_pred // 2))
lag_obs = int(ks[np.argmax(xc)])
print(f"E2 lag   : expected {T_pred / 4:.1f} yr | observed {lag_obs} yr (r = {xc.max():.2f})")

# E3 averages
print(f"E3 hare mean: expected {xs:.1f}, observed {H.mean():.1f}")
print(f"E3 lynx mean: expected {ys:.2f}, observed {L.mean():.2f}")

# E4 conserved quantity
Vd = V(H, L)
print(f"E4 V along data: mean {Vd.mean():.2f}, std {Vd.std():.2f} (model: 0)")

# E5 amplitudes
pk_h, _ = find_peaks(H, prominence=20)
cv = H[pk_h].std() / H[pk_h].mean()
print(f"E5 hare peaks {dict(zip(yr[pk_h].tolist(), H[pk_h].tolist()))}, CV = {cv:.2f} (model: 0)")

# figure 3: autocorrelation and cross-correlation
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
lags = np.arange(len(ac_h))
axs[0].plot(lags, ac_h, "o-", color="tab:green", label="Hare ACF")
axs[0].plot(lags, ac_l, "s-", color="tab:red", label="Lynx ACF")
axs[0].axvline(T_pred, color="k", ls="--", label=f"Expected T = {T_pred:.1f} yr")
axs[0].axhline(0, color="grey", lw=0.5)
axs[0].set(xlabel="Lag (years)", ylabel="Autocorrelation", title="E1  Oscillation period")
axs[0].legend(frameon=False, fontsize=8)
axs[1].plot(ks, xc, "o-", color="tab:purple")
axs[1].axvline(T_pred / 4, color="k", ls="--", label=f"Expected T/4 = {T_pred / 4:.1f} yr")
axs[1].axvline(lag_obs, color="tab:purple", ls=":", label=f"Observed = {lag_obs} yr")
axs[1].axhline(0, color="grey", lw=0.5)
axs[1].set(xlabel="Lag of lynx behind hare (years)", ylabel="Cross-correlation",
           title="E2  Lynx lags hare")
axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig3_acf_ccf.pdf")
plt.close(fig)

# figure 4: conserved quantity and peak heights
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(yr, Vd, "o-", color="tab:blue", label="V along observed data")
axs[0].axhline(Vd[0], color="k", ls="--", label="Model: V constant")
axs[0].set(xlabel="Year", ylabel="V(hare, lynx)", title="E4  Conserved quantity")
axs[0].legend(frameon=False, fontsize=8)
axs[1].bar(np.arange(len(pk_h)), H[pk_h], 0.5, color="tab:green", label="Observed hare peak")
axs[1].axhline(H[pk_h].mean(), color="k", ls="--", label="Model: all peaks equal")
axs[1].set_xticks(np.arange(len(pk_h)))
axs[1].set_xticklabels(yr[pk_h])
axs[1].set(xlabel="Peak year", ylabel="Hare (thousands)", title="E5  Peak heights")
axs[1].legend(frameon=False, fontsize=8)
fig.suptitle("Analysis 2: Lotka-Volterra, expectation vs reality")
fig.tight_layout()
fig.savefig("figures/fig4_expectation_vs_reality.pdf")
plt.close(fig)

summary = pd.DataFrame({
    "prediction": ["Period (yr)", "Lynx lag (yr)", "Mean hare", "Mean lynx",
                   "V std along data", "Hare peak-height CV"],
    "expected": [round(T_pred, 1), round(T_pred / 4, 1), round(xs, 1), round(ys, 2), 0, 0],
    "observed": [T_obs_h, lag_obs, round(H.mean(), 1), round(L.mean(), 2),
                 round(Vd.std(), 2), round(cv, 2)]})
summary.to_csv("expectation_vs_reality.csv", index=False)
print("\n", summary.to_string(index=False))

