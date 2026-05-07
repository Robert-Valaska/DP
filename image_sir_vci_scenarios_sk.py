import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from scipy.integrate import odeint
from math import ceil, floor
from scipy.stats import norm

sns.set_theme(style = "whitegrid")
rng = np.random.default_rng(6621)

FIGSIZE = (16, 9)
TITLE_FS_SMALL = 17
TITLE_FS_MEDIUM = 20
TITLE_FS_LARGE = 23
LABEL_FS = 18
TICK_FS = 15
CBAR_TICK_FS = 12
LEGEND_FS = 15
LINEWIDTH_THIN = 1
LINEWIDTH_THICK = 2

# Helper functions
def sir_model_vci(y, t, beta1, beta2, gamma1, gamma2, N):
    S, I1, I2, R1, R2, I12, I21, R12 = y
    I_var1 = I1 + I12
    I_var2 = I2 + I21
    lam1 = beta1 * I_var1 / N
    lam2 = beta2 * I_var2 / N
    dSdt   = -lam1 * S - lam2 * S
    dI1dt  = lam1 * S - gamma1 * I1
    dI2dt  = lam2 * S - gamma2 * I2
    dR1dt  = gamma1 * I1 - lam2 * R1
    dR2dt  = gamma2 * I2 - lam1 * R2
    dI21dt = lam2 * R1 - gamma2 * I21
    dI12dt = lam1 * R2 - gamma1 * I12
    dR12dt = gamma2 * I21 + gamma1 * I12
    return [dSdt, dI1dt, dI2dt, dR1dt, dR2dt, dI12dt, dI21dt, dR12dt]

def delay_bucket_probs(mu, sigma, min_delay, max_delay):
    edges = [min_delay - 0.5 + d for d in range(max_delay - min_delay + 2)]
    probs = []
    if sigma == 0:
        probs = [1]
        return probs
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        probs.append(norm.cdf(b, mu, sigma) - norm.cdf(a, mu, sigma))
    probs = np.array(probs, dtype = float)
    probs /= probs.sum()
    return probs

def compute_fitness_r2(nA, nB):
    days = np.arange(len(nA))
    s_curve = nB / (nA + nB + 1e-12)
    mask = (s_curve > 0.10) & (s_curve < 0.90)
    if mask.sum() < 5:
        return np.nan, np.nan
    days_clip = days[mask]
    s_clip = s_curve[mask]
    logit = np.log(s_clip / (1 - s_clip))
    model = LinearRegression().fit(days_clip.reshape(-1, 1), logit)
    return model.coef_[0], model.score(days_clip.reshape(-1, 1), logit)

def plot_sir_model_and_scurve(ax1, ax2, ax3, scenario, displayY, rng, N, beta1, beta2, gamma1, gamma2, chi12, chi21, omega1, omega2, I10, I20, t_B_start, t_max, muA, sigmaA, muB, sigmaB):
    y10 = [N - I10, I10, 0, 0, 0, 0, 0, 0] # S0, I10, I20, R10, R20, I120, I210, R120
    t1 = np.linspace(0, t_B_start, 300)
    sol1 = odeint(sir_model_vci, y10, t1, args = (beta1, beta2, gamma1, gamma2, N, chi12, chi21, omega1, omega2))
    S1, I11, I21, R11, R21, I121, I211, R121 = sol1.T

    y20 = [S1[-1] - I20, I11[-1], I21[-1] + I20, R11[-1], R21[-1], I121[-1], I211[-1], R121[-1]]
    t2 = np.linspace(t_B_start, t_max, 3000)
    sol2 = odeint(sir_model_vci, y20, t2, args = (beta1, beta2, gamma1, gamma2, N, chi12, chi21, omega1, omega2))
    S2, I12, I22, R12, R22, I122, I212, R122 = sol2.T

    t = np.concatenate((t1, t2))
    S = np.concatenate((S1, S2))
    I1 = np.concatenate((I11, I12))
    I2 = np.concatenate((I21, I22))
    R1  = np.concatenate((R11, R12))
    R2  = np.concatenate((R21, R22))
    I12 = np.concatenate((I121, I122))
    I21 = np.concatenate((I211, I212))
    R12  = np.concatenate((R121, R122))
    I1_total = I1 + I12
    I2_total = I2 + I21

    # Convert I1, I2 values into daily cases
    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = beta1 * S[idx] * I1_total[idx] / N
        c2 = beta2 * S[idx] * I2_total[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    # Delay setup
    T = len(cases1)
    days = np.arange(0, T)
    nA = np.array(cases1, dtype = int)
    nB = np.array(cases2, dtype = int)

    # Delay A
    min_delay = floor(muA - 2*sigmaA)
    max_delay = ceil(muA + 2*sigmaA)
    delay = delay_bucket_probs(muA, sigmaA, min_delay, max_delay)
    nA_delay = np.zeros(len(nA), dtype = int)
    for i, v in enumerate(nA):
        if v == 0:
            continue
        split = rng.multinomial(v, delay)
        for d, k in enumerate(split):
            if i + d + min_delay < len(nA_delay):
                nA_delay[i + d + min_delay] += k

    # Delay B
    min_delay = floor(muB - 2*sigmaB)
    max_delay = ceil(muB + 2*sigmaB)
    delay = delay_bucket_probs(muB, sigmaB, min_delay, max_delay)
    nB_delay = np.zeros(len(nB), dtype = int)
    for i, v in enumerate(nB):
        if v == 0:
            continue
        split = rng.multinomial(v, delay)
        for d, k in enumerate(split):
            if i + d + min_delay < len(nB_delay):
                nB_delay[i + d + min_delay] += k

    # Relative fitness + R2 calculation
    def fitness_and_r2(days, s_curve):
        mask = (s_curve > 0.10) & (s_curve < 0.90)
        days_clip = days[mask]
        s_clip = s_curve[mask]
        if len(days_clip) < 2:
            return np.nan, np.nan, days_clip, np.array([]), np.array([])
        logit = np.log(s_clip / (1 - s_clip))
        X = days_clip.reshape(-1, 1)
        model = LinearRegression().fit(X, logit)
        slope = model.coef_[0]
        r2 = model.score(X, logit)
        pred = model.predict(X)
        return slope, r2, days_clip, logit, pred

    # Original
    s_curve = nB / (nA + nB)
    relative_fitness, r2, days_clip, logit_clip, pred_clip = fitness_and_r2(days, s_curve)

    # Delayed
    s_curve_delay = nB_delay / (nA_delay + nB_delay)
    relative_fitness_delay, r2_delay, days_delay_clip, logit_delay_clip, pred_delay_clip = fitness_and_r2(days, s_curve_delay)

    # ax1.plot(t, S, label = "S", linewidth = 2, color = "blue")
    # ax1.plot(t, R, label = "R", linewidth = 2, color = "green")
    ax1.plot(range(0, t_max), cases1, label = "Denné prípady variantu A", color = "orange")
    ax1.plot(range(0, t_max), cases2, label = "Denné prípady variantu B", color = "red")
    ax1.plot(range(0, t_max), nB_delay, label = r"Denné prípady variantu B (oneskorené o $\mu_B - \mu_A$)", color = "red", linestyle = "--")
    ax1.set_xticklabels([])
    if displayY:
        ax1.set_ylabel("Populácia", fontsize = LABEL_FS)
    else:
        ax1.set_yticklabels([])
    ax1.tick_params(axis = "both", labelsize = TICK_FS)
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(0, 300000)
    ax1.set_title(f"Denná incidencia", fontsize = TITLE_FS_SMALL, fontweight = "bold")
    # ax1.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax1.grid(True, alpha = 0.3)

    ax2.plot(days, s_curve, "-", color = "purple", label = "Pôvodná logistická/logit krivka")
    ax2.plot(days, s_curve_delay, "-", color = "magenta", label = f"Oneskorená logistická/logit krivka")
    ax2.axvline(days_clip[0], color = "black", linestyle = "--", label = "Hranice pre logit transformáciu", linewidth = 1)
    ax2.axvline(days_clip[-1], color = "black", linestyle = "--", label = "Hranice pre logit transformáciu", linewidth = 1)
    ax2.axvline(days_delay_clip[0], color = "gray", linestyle = "--", label = "Hranice pre logit transformáciu po oneskoreniach", linewidth = 1)
    ax2.axvline(days_delay_clip[-1], color = "gray", linestyle = "--", label = "Hranice pre logit transformáciu po oneskoreniach", linewidth = 1)
    ax2.set_title("Logistické krivky", fontsize = TITLE_FS_SMALL, fontweight = "bold")
    ax2.set_xticklabels([])
    if displayY:
        ax2.set_ylabel("Proporcia", fontsize = LABEL_FS)
    else:
        ax2.set_yticklabels([])
    ax2.tick_params(axis = "both", labelsize = TICK_FS)
    ax2.set_ylim(0, 1)
    ax2.set_xlim(0, t_max)
    # ax2.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax2.grid(True, alpha = 0.3)

    ax3.plot(days_clip, logit_clip, "-", color = "purple")
    ax3.plot(days_delay_clip, logit_delay_clip, "-", color = "magenta")
    ax3.set_xlabel("Počet dní od začiatku", fontsize = LABEL_FS)
    if not displayY:
        ax3.set_yticklabels([])
    ax3.tick_params(axis = "both", labelsize = TICK_FS)
    ax3.set_xlim(0, t_max)
    ax3.set_title("Logit transformácia", fontsize = TITLE_FS_SMALL, fontweight = "bold")
    # ax3.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax3.grid(True, alpha = 0.3)

# Final figure
fig = plt.figure(figsize = FIGSIZE)
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
gs_main = fig.add_gridspec(nrows = 3, ncols = 1, height_ratios = [1, 0.02, 0.02], hspace = 0.20, wspace = 0.10)
ax_line = fig.add_subplot(gs_main[0, 0])
ax_legend1 = fig.add_subplot(gs_main[1, 0])
ax_legend2 = fig.add_subplot(gs_main[2, 0])
gs_main2 = gs_main[0, 0].subgridspec(nrows = 1, ncols = 2, width_ratios = [1, 1], hspace = 0.18, wspace = 0.05)
ax_A1_top = gs_main2[0, 0].subgridspec(2, 1, height_ratios = [0.07, 1], wspace = 0.00)
ax_A1 = ax_A1_top[1, 0].subgridspec(1, 3, width_ratios = [1, 1, 1], wspace = 0.08)
ax_A11 = ax_A1[0, 0].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A12 = ax_A1[0, 1].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A13 = ax_A1[0, 2].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A111 = fig.add_subplot(ax_A11[0, 0])
ax_A112 = fig.add_subplot(ax_A11[1, 0])
ax_A113 = fig.add_subplot(ax_A11[2, 0])
ax_A121 = fig.add_subplot(ax_A12[0, 0])
ax_A122 = fig.add_subplot(ax_A12[1, 0])
ax_A123 = fig.add_subplot(ax_A12[2, 0])
ax_A131 = fig.add_subplot(ax_A13[0, 0])
ax_A132 = fig.add_subplot(ax_A13[1, 0])
ax_A133 = fig.add_subplot(ax_A13[2, 0])
ax_A2_top = gs_main2[0, 1].subgridspec(2, 1, height_ratios = [0.07, 1], wspace = 0.00)
ax_A2 = ax_A2_top[1, 0].subgridspec(1, 3, width_ratios = [1, 1, 1], wspace = 0.08)
ax_A21 = ax_A2[0, 0].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A22 = ax_A2[0, 1].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A23 = ax_A2[0, 2].subgridspec(3, 1, height_ratios = [1, 1, 1], hspace = 0.13)
ax_A211 = fig.add_subplot(ax_A21[0, 0])
ax_A212 = fig.add_subplot(ax_A21[1, 0])
ax_A213 = fig.add_subplot(ax_A21[2, 0])
ax_A221 = fig.add_subplot(ax_A22[0, 0])
ax_A222 = fig.add_subplot(ax_A22[1, 0])
ax_A223 = fig.add_subplot(ax_A22[2, 0])
ax_A231 = fig.add_subplot(ax_A23[0, 0])
ax_A232 = fig.add_subplot(ax_A23[1, 0])
ax_A233 = fig.add_subplot(ax_A23[2, 0])

plt.subplots_adjust(left = 0.045, right = 0.99, top = 0.97, bottom = 0.0, hspace = 0.00, wspace = 0.00)

N = 10_000_000
beta1 = 0.3
beta2 = 0.6
gamma1 = 1/5
gamma2 = 1/5
I10 = 1000
I20 = 100
t_B_start = 80
t_max = 200
chi21 = 0.4
chi12 = 0.6
omega1 = 1/90
omega2 = 1/75
muA = 0
muB = 0
sigmaA = 0
sigmaB = 0

scenarios = {
    "ax1": [ax_A111, ax_A121, ax_A131],
    "ax2": [ax_A112, ax_A122, ax_A132],
    "ax3": [ax_A113, ax_A123, ax_A133],
    "t_B_start": [74, 85, 72],
    "muB": [-5, 2, 6]
}

for i in range(len(scenarios["ax1"])):
    if i == 0:
        plot_sir_model_and_scurve(scenarios["ax1"][i], scenarios["ax2"][i], scenarios["ax3"][i], i+1, True, rng = rng, N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, t_B_start = scenarios["t_B_start"][i], t_max = t_max, muA = 0, sigmaA = sigmaA, muB = scenarios["muB"][i], sigmaB = sigmaB)
    else:
        plot_sir_model_and_scurve(scenarios["ax1"][i], scenarios["ax2"][i], scenarios["ax3"][i], i+1, False, rng = rng, N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, t_B_start = scenarios["t_B_start"][i], t_max = t_max, muA = 0, sigmaA = sigmaA, muB = scenarios["muB"][i], sigmaB = sigmaB)

fig.text(0.275, 0.978, "(C1) SIR a logistická dynamika (Režim 1)", fontsize = TITLE_FS_LARGE, fontweight = "bold", ha = "center")
fig.text(0.12, 0.95, "Scenár S1", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")
fig.text(0.275, 0.95, "Scenár S2", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")
fig.text(0.4325, 0.95, "Scenár S3", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")

N = 10_000_000
beta1 = 0.3
beta2 = 0.43
gamma1 = 1/5
gamma2 = 1/5
I10 = 1000
I20 = 100
t_B_start = 30
t_max = 200
chi21 = 0.4
chi12 = 0.6
omega1 = 1/90
omega2 = 1/75
muA = 0
muB = 0
sigmaA = 0
sigmaB = 0

scenarios = {
    "ax1": [ax_A211, ax_A221, ax_A231],
    "ax2": [ax_A212, ax_A222, ax_A232],
    "ax3": [ax_A213, ax_A223, ax_A233],
    "t_B_start": [38, 26, 37],
    "muB": [-6, -2, 5]
}

for i in range(len(scenarios["ax1"])):
    if i == 0:
        plot_sir_model_and_scurve(scenarios["ax1"][i], scenarios["ax2"][i], scenarios["ax3"][i], i+1, False, rng = rng, N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, t_B_start = scenarios["t_B_start"][i], t_max = t_max, muA = 0, sigmaA = sigmaA, muB = scenarios["muB"][i], sigmaB = sigmaB)
    else:
        plot_sir_model_and_scurve(scenarios["ax1"][i], scenarios["ax2"][i], scenarios["ax3"][i], i+1, False, rng = rng, N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, t_B_start = scenarios["t_B_start"][i], t_max = t_max, muA = 0, sigmaA = sigmaA, muB = scenarios["muB"][i], sigmaB = sigmaB)

fig.text(0.76, 0.978, "(C2) SIR a logistická dynamika (Režim 2)", fontsize = TITLE_FS_LARGE, fontweight = "bold", ha = "center")
fig.text(0.6025, 0.95, "Scenár S1", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")
fig.text(0.76, 0.95, "Scenár S2", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")
fig.text(0.9175, 0.95, "Scenár S3", fontsize = TITLE_FS_MEDIUM, fontweight = "bold", ha = "center")

# Additional formatting
ax_line.set_yticks([])
ax_line.set_xticks([])
for spine in ax_line.spines.values():
    spine.set_visible(False)
ax_line.axvline(x = 0.5, ymin = 0.005, ymax = 0.9325, color = "black", linewidth = 5)

ax_legend1.set_yticks([])
ax_legend1.set_xticks([])
for spine in ax_legend1.spines.values():
    spine.set_visible(False)
ax_legend2.set_yticks([])
ax_legend2.set_xticks([])
for spine in ax_legend2.spines.values():
    spine.set_visible(False)

handles = []
labels = []
for ax in fig.axes:
    if ax in (ax_legend1, ax_legend2):
        continue
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)
unique = dict(zip(labels, handles))
handles = list(unique.values())
labels = list(unique.keys())

ax_legend1.legend(handles[:3], labels[:3], loc = "upper center", ncol = 3, fontsize = 18)
ax_legend2.legend(handles[3:], labels[3:], loc = "lower center", ncol = 4, fontsize = 18)

plt.show()