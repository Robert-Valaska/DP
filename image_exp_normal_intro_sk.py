import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from math import ceil, floor
from scipy.stats import norm

FIGSIZE = (16, 9)
TITLE_FS = 23
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 20

# Helper function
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

def apply_delays(rng, days, muA, sigmaA, muB, sigmaB, nA, nB, return_all = False):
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
    
    # Relative fitness (delay) calculation
    s_curve_delay = nB_delay / (nA_delay + nB_delay)
    days_delay_clip = np.array([days[i] for i, v in enumerate(s_curve_delay) if 0.05 < v < 0.95])
    s_curve_delay_clip = np.array([v for i, v in enumerate(s_curve_delay) if 0.05 < v < 0.95])
    s_curve_delay_clip_logit = np.log(s_curve_delay_clip / (1 - s_curve_delay_clip))
    relative_fitness_delay = LinearRegression().fit(days_delay_clip.reshape(-1, 1), s_curve_delay_clip_logit).coef_[0]
    if not return_all:
        return relative_fitness_delay

    epsilon = 1e-9
    s_curve_delay_safe = np.clip(s_curve_delay, epsilon, 1 - epsilon)
    s_curve_delay_logit = np.log(s_curve_delay_safe / (1 - s_curve_delay_safe))
    s_curve_delay_clean = np.where(s_curve_delay_safe < 0.00, np.nan, s_curve_delay_safe)
    s_curve_delay_logit_clean = np.where(s_curve_delay_safe < 0.00, np.nan, s_curve_delay_logit)
    return relative_fitness_delay, s_curve_delay_clean, s_curve_delay_logit_clean

def plot_exp_model(ax1, ax2):
    rng = np.random.default_rng(6621)
    nA = [9900]
    nB = [100]
    t = 0

    while nB[-1] / (nA[-1] + nB[-1]) < 0.99:
        nA.append(nA[-1] * rA)
        if t >= t_B_start:
            nB.append(nB[-1] * rB)
        else:
            nB.insert(0, 0)
        t += 1
    T = len(nA)
    days = np.arange(0, T)
    nA = np.array(nA, dtype = int)
    nB = np.array(nB, dtype = int)

    # Relative fitness calculation
    s_curve = nB / (nA + nB)
    s_curve_clean = np.where(s_curve < 0.01, np.nan, s_curve)
    s_curve_logit = np.log(s_curve_clean / (1 - s_curve_clean))
    days_clip = np.array([days[i] for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip = np.array([v for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip_logit = np.log(s_curve_clip / (1 - s_curve_clip))
    relative_fitness = LinearRegression().fit(days_clip.reshape(-1, 1), s_curve_clip_logit).coef_[0]
    # print("Relative fitness:", relative_fitness)
    ax1.plot(days, s_curve_clean, linewidth = 8, color = "black", label = "Original")
    ax2.plot(days, s_curve_logit, linewidth = 8, color = "black", label = "Original")

    muB_vals = [10, 20, 20, 0]
    sigmaB_vals = [5, 10, 0, 0]
    colors = ["blue", "orange", "green", "red", "purple"]
    for x in range(len(muB_vals)):
        relative_fitness_sim = []
        relative_fitness_delay, s_curve_delay, s_curve_delay_logit = apply_delays(rng, days, muA, sigmaA, muB_vals[x], sigmaB_vals[x], nA, nB, True)
        # print("Relative fitness (mean delay):", np.mean(relative_fitness_sim))
        ax1.plot(days, s_curve_delay, linewidth = 3, color = colors[x], label = "\n".join([rf"$\mu_B$ = {muB_vals[x]}", rf"$\sigma_B$ = {sigmaB_vals[x]}"]))
        ax2.plot(days, s_curve_delay_logit, linewidth = 3, color = colors[x], label = "\n".join([rf"$\mu_B$ = {muB_vals[x]}", rf"$\sigma_B$ = {sigmaB_vals[x]}"]))
    
        for i in range(n_sim):
            relative_fitness_delay = apply_delays(rng, days, muA, sigmaA, muB_vals[x], sigmaB_vals[x], nA, nB)
            relative_fitness_sim.append(relative_fitness_delay)
        # bias = (np.mean(relative_fitness_sim) - relative_fitness) / relative_fitness
    
    ax1.set_title("(A) Logistické krivky", fontsize = TITLE_FS, fontweight = "bold")
    ax1.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
    ax1.set_ylabel("Proporcia", fontsize = LABEL_FS)
    ax1.tick_params(axis = "both", labelsize = TICK_FS)
    ax1.set_xlim(0, T-1)
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize = LEGEND_FS, loc = "lower right")
    param_text = (
        r"$r_A = %.1f$, $r_B = %.1f$" "\n"
        r"$\mu_A = %.1f$" "\n"
        r"$\sigma_A = %.1f$"
    ) % (rA, rB, muA, sigmaA)
    ax1.text(0.02, 0.98, param_text, transform = ax1.transAxes, fontsize = LEGEND_FS, verticalalignment = "top", horizontalalignment = "left", bbox = dict(boxstyle = "round", facecolor = "white", edgecolor = "lightgray", linewidth = 1.2, alpha = 0.95))
    ax1.grid(True, alpha = 0.3)

    ax2.set_title("(B) Logit transformácia", fontsize = TITLE_FS, fontweight = "bold")
    ax2.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
    ax2.tick_params(axis = "both", labelsize = TICK_FS)
    ax2.set_xlim(0, T-1)
    ax2.legend(fontsize = LEGEND_FS, loc = "lower right")
    ax2.grid(True, alpha = 0.3)

# Initialization
sns.set_theme(style = "whitegrid")

# Parameters
rA = 1
rB = 1.1
muA = 10
sigmaA = 5
muB = 0
sigmaB = 0
t_B_start = 0
n_sim = 1000

# Final figure
fig = plt.figure(figsize = FIGSIZE)
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
gs_main = fig.add_gridspec(nrows = 1, ncols = 2, width_ratios = [1, 1], hspace = 0.20, wspace = 0.08)
ax_A = fig.add_subplot(gs_main[0, 0])
ax_B = fig.add_subplot(gs_main[0, 1])

plt.subplots_adjust(left = 0.03, right = 0.995, top = 0.97, bottom = 0.05)

plot_exp_model(ax_A, ax_B)

plt.show()