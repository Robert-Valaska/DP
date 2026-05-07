import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from multiprocessing import Pool, cpu_count
import matplotlib.ticker as mtick
from scipy.stats import lognorm
from math import ceil, floor

sns.set_theme(style = "whitegrid")
rng = np.random.default_rng(6621)

FIGSIZE = (16, 9)
TITLE_FS = 20
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 20

# Helper function
def sir_model(y, t, betaA, betaB, gammaA, gammaB, N):
    S, I1, I2, R = y
    dSdt = -(betaA * S * I1 / N) - (betaB * S * I2 / N)
    dI1dt = (betaA * S * I1 / N) - gammaA * I1
    dI2dt = (betaB * S * I2 / N) - gammaB * I2
    dRdt = gammaA * I1 + gammaB * I2
    return [dSdt, dI1dt, dI2dt, dRdt]

def delay_bucket_probs(mu, sigma, min_delay, max_delay):
    edges = [min_delay - 0.5 + d for d in range(max_delay - min_delay + 2)]
    probs = []
    if sigma == 0:
        probs = [1]
        return probs
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        probs.append(lognorm.cdf(b, s = sigma, scale = np.exp(mu)) - lognorm.cdf(a, s = sigma, scale = np.exp(mu)))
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

def simulate_pair(params, seed_seq, N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max, muA, sigmaA, n_sim):
    muB, sigmaB = params
    rng = np.random.default_rng(seed_seq)
    sims_fit = []

    # SIR calculation
    y10 = [N - I10, I10, 0, 0]
    t1 = np.linspace(0, t_B_start, 200)
    sol1 = odeint(sir_model, y10, t1, args = (betaA, betaB, gammaA, gammaB, N))
    S1, I11, I21, R1 = sol1.T

    y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    t2 = np.linspace(t_B_start, t_max, 2000)
    sol2 = odeint(sir_model, y20, t2, args = (betaA, betaB, gammaA, gammaB, N))
    S2, I12, I22, R2 = sol2.T

    t = np.concatenate((t1, t2))
    S = np.concatenate((S1, S2))
    I1 = np.concatenate((I11, I12))
    I2 = np.concatenate((I21, I22))
    R  = np.concatenate((R1, R2))

    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = betaA * S[idx] * I1[idx] / N
        c2 = betaB * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    nA = np.array(cases1).astype(int)
    nB = np.array(cases2).astype(int)
    base_fit, base_r2 = compute_fitness_r2(nA, nB)

    # Delay simulations
    for _ in range(n_sim):
        minA = floor(np.exp(muA - 2*sigmaA))
        maxA = ceil(np.exp(muA + 2*sigmaA))
        delayA = delay_bucket_probs(muA, sigmaA, minA, maxA)
        nA_delay = np.zeros(len(nA), dtype = int)
        for i, v in enumerate(nA):
            if v == 0:
                continue
            split = rng.multinomial(v, delayA)
            for d, k in enumerate(split):
                idx = i + d + minA
                if 0 <= idx < len(nA_delay):
                    nA_delay[idx] += k

        minB = floor(np.exp(muB - 2*sigmaB))
        maxB = ceil(np.exp(muB + 2*sigmaB))
        delayB = delay_bucket_probs(muB, sigmaB, minB, maxB)
        nB_delay = np.zeros(len(nB), dtype = int)
        for i, v in enumerate(nB):
            if v == 0:
                continue
            split = rng.multinomial(v, delayB)
            for d, k in enumerate(split):
                idx = i + d + minB
                if 0 <= idx < len(nB_delay):
                    nB_delay[idx] += k

        fit, r2 = compute_fitness_r2(nA_delay, nB_delay)
        if not np.isnan(fit):
            sims_fit.append(fit)

    # if len(sims_fit) == 0:
    #     return np.nan, np.nan, base_fit, base_r2

    delayed_fit = np.mean(sims_fit)
    bias = (delayed_fit - base_fit) / base_fit
    return bias, base_fit

# Plot (A1), (A2)
def multiprocessing_function(ax, title, N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max, muA, muB_vals, sigmaA, sigmaB_vals, n_sim, highlight_cells):
    param_grid = [(mu, sigma) for mu in muB_vals for sigma in sigmaB_vals]
    ss = np.random.SeedSequence(1000000)
    child_seeds = ss.spawn(len(param_grid))
    inputs = [
        (params, seed, N, betaA, betaB, gammaA, gammaB,
        I10, I20, t_B_start, t_max, muA, sigmaA, n_sim)
        for params, seed in zip(param_grid, child_seeds)
    ]

    with Pool(cpu_count()-1) as pool:
        results = pool.starmap(simulate_pair, inputs)
    
    bias_matrix = np.full((len(sigmaB_vals), len(muB_vals)), np.nan)
    base_fits = {}

    for (mu, tB), val in zip(param_grid, results):
        i = np.where(sigmaB_vals == tB)[0][0]
        j = np.where(muB_vals == mu)[0][0]
        b, bf = val
        bias_matrix[i, j] = b
        base_fits[tB] = bf

    plot_fitness_bias_and_coefficient_of_determination(ax, title = title, bias_matrix = bias_matrix, muB_vals = muB_vals, sigmaB_vals = sigmaB_vals, highlight_cells = highlight_cells)

def plot_fitness_bias_and_coefficient_of_determination(ax, title, bias_matrix, muB_vals, sigmaB_vals, highlight_cells):
    # v1 = np.abs(bias_matrix).max()
    v1 = 0.225
    im = ax.imshow(bias_matrix, cmap = "coolwarm", vmin = -v1, vmax = v1, aspect = "auto", interpolation = "nearest")
    ax.set_xticks(np.arange(len(muB_vals)))
    ax.set_xticklabels(np.round(muB_vals.astype(float), 1), fontsize = TICK_FS)
    ax.set_yticks(np.arange(len(sigmaB_vals)))
    ax.set_yticklabels(np.round(sigmaB_vals.astype(float), 1), fontsize = TICK_FS)
    cbar = ax.figure.colorbar(im, ax = ax, fraction = 0.08, pad = 0.02)
    cbar.ax.tick_params(labelsize = TICK_FS)
    cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax = 1, decimals = 0))
    ax.invert_yaxis()
    ax.set_title(title, fontsize = TITLE_FS, fontweight = "bold")
    ax.set_xlabel(r"$\mu_B$", fontsize = LABEL_FS)
    ax.set_ylabel(r"$\sigma_B$", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.grid(False)
    if highlight_cells is not None:
        for (i, j, color) in highlight_cells:
            ax.scatter(j, i, s = 500, facecolors = color, edgecolors = "black", linewidths = 2, zorder = 10)

# Plot (B1), (B2)
def plot_sir_model(ax, title, N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max, muA, sigmaA, muB_vals, sigmaB_vals):
    y10 = [N - I10, I10, 0, 0]
    t1 = np.linspace(0, t_B_start, 200)
    sol1 = odeint(sir_model, y10, t1, args = (betaA, betaB, gammaA, gammaB, N))
    S1, I11, I21, R1 = sol1.T

    y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    t2 = np.linspace(t_B_start, t_max, 2000)
    sol2 = odeint(sir_model, y20, t2, args = (betaA, betaB, gammaA, gammaB, N))
    S2, I12, I22, R2 = sol2.T

    t = np.concatenate((t1, t2))
    S = np.concatenate((S1, S2))
    I1 = np.concatenate((I11, I12))
    I2 = np.concatenate((I21, I22))
    R  = np.concatenate((R1, R2))

    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = betaA * S[idx] * I1[idx] / N
        c2 = betaB * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    nA = np.array(cases1).astype(int)
    nB = np.array(cases2).astype(int)

    days = np.arange(len(nA))
    s_curve = nB / (nA + nB)
    s_curve_clean = np.where(s_curve <= 0.00, np.nan, s_curve)
    mask = (s_curve_clean > 0.10) & (s_curve_clean < 0.90)
    if mask.sum() < 5:
        return np.nan, np.nan
    days_clip = days[mask]
    s_clip = s_curve_clean[mask]
    logit = np.log(s_clip / (1 - s_clip))
    model = LinearRegression().fit(days_clip.reshape(-1, 1), logit)
    base_fit = model.coef_[0]

    ax.plot(days, s_curve_clean, linewidth = 8, color = "black", label = "Original")

    colors = ["blue", "green", "red"]
    for x in range(len(muB_vals)):
        minA = floor(np.exp(muA - 2*sigmaA))
        maxA = ceil(np.exp(muA + 2*sigmaA))
        delayA = delay_bucket_probs(muA, sigmaA, minA, maxA)
        nA_delay = np.zeros(len(nA), dtype = int)
        for i, v in enumerate(nA):
            if v == 0:
                continue
            split = rng.multinomial(v, delayA)
            for d, k in enumerate(split):
                idx = i + d + minA
                if 0 <= idx < len(nA_delay):
                    nA_delay[idx] += k

        minB = floor(np.exp(muB_vals[x] - 2*sigmaB_vals[x]))
        maxB = ceil(np.exp(muB_vals[x] + 2*sigmaB_vals[x]))
        delayB = delay_bucket_probs(muB_vals[x], sigmaB_vals[x], minB, maxB)
        nB_delay = np.zeros(len(nB), dtype = int)
        for i, v in enumerate(nB):
            if v == 0:
                continue
            split = rng.multinomial(v, delayB)
            for d, k in enumerate(split):
                idx = i + d + minB
                if 0 <= idx < len(nB_delay):
                    nB_delay[idx] += k

        days = np.arange(len(nA_delay))
        s_curve_delay = nB_delay / (nA_delay + nB_delay)
        s_curve_clean = np.where(s_curve_delay <= 0.00, np.nan, s_curve_delay)
        mask = (s_curve_clean > 0.10) & (s_curve_clean < 0.90)
        if mask.sum() < 5:
            return np.nan, np.nan
        days_clip = days[mask]
        s_clip = s_curve_clean[mask]
        logit = np.log(s_clip / (1 - s_clip))
        model = LinearRegression().fit(days_clip.reshape(-1, 1), logit)
        delayed_fit = model.coef_[0]
        bias = (delayed_fit - base_fit) / base_fit

        ax.plot(days, s_curve_clean, linewidth = 3, color = colors[x], label = "\n".join([rf"$\mu_B$ = {muB_vals[x]}", rf"$\sigma_B$ = {sigmaB_vals[x]}"]))

    ax.set_title(title, fontsize = TITLE_FS, fontweight = "bold")
    ax.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
    ax.set_ylabel("Proporcia", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.set_xlim(0, len(nA)-1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax.grid(True, alpha = 0.3)

# Final figure
if __name__ == "__main__":
    fig = plt.figure(figsize = FIGSIZE)
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    gs_main = fig.add_gridspec(nrows = 2, ncols = 2, width_ratios = [1, 1], height_ratios = [1, 1], hspace = 0.18, wspace = 0.08)
    ax_A1 = fig.add_subplot(gs_main[0, 0])
    ax_A2 = fig.add_subplot(gs_main[0, 1])
    ax_B1 = fig.add_subplot(gs_main[1, 0])
    ax_B2 = fig.add_subplot(gs_main[1, 1])

    plt.subplots_adjust(left = 0.03, right = 0.995, top = 0.975, bottom = 0.05, hspace = 0.00, wspace = 0.00)

    muB_vals = np.linspace(0, 1.5, 16)
    sigmaB_vals = np.linspace(0, 1, 11)

    n_sim = 1000

    N = 10_000_000
    betaA = 0.3
    betaB = 0.35
    gammaA = 1/5
    gammaB = 1/6
    I10 = 1000
    I20 = 100
    t_B_start = 15
    t_max = 150
    muA = 1
    sigmaA = 0.5

    muB_examples = [0.2, 0.8, 1.4]
    sigmaB_examples = [0.1, 0.4, 0.7]
    highlight_cells = [
        (1, 2, "blue"),
        (4, 8, "green"),
        (7, 14, "red")
    ]

    multiprocessing_function(ax_A1, title = r"(A1) Teplotná mapa odchýlok relatívnej fitness ($\mu_A = 1$, $\sigma_A = 0.5$)", N = N, betaA = betaA, betaB = betaB, gammaA = gammaA, gammaB = gammaB, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, muA = muA, muB_vals = muB_vals, sigmaA = sigmaA, sigmaB_vals = sigmaB_vals, n_sim = n_sim, highlight_cells = highlight_cells)
    plot_sir_model(ax_B1, title = r"(B1) Príklady logistických kriviek ($\mu_A = 1$, $\sigma_A = 0.5$)", N = N, betaA = betaA, betaB = betaB, gammaA = gammaA, gammaB = gammaB, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, muA = muA, sigmaA = sigmaA, muB_vals = muB_examples, sigmaB_vals = sigmaB_examples)

    N = 10_000_000
    betaA = 0.3
    betaB = 0.35
    gammaA = 1/5
    gammaB = 1/6
    I10 = 1000
    I20 = 100
    t_B_start = 15
    t_max = 150
    muA = 1
    sigmaA = 0

    muB_examples = [0.2, 0.8, 1.4]
    sigmaB_examples = [0.0, 0.0, 0.0]
    highlight_cells = [
        (0, 2, "blue"),
        (0, 8, "green"),
        (0, 14, "red")
    ]

    multiprocessing_function(ax_A2, title = r"(A2) Teplotná mapa odchýlok relatívnej fitness ($\mu_A = 1$, $\sigma_A = 0$)", N = N, betaA = betaA, betaB = betaB, gammaA = gammaA, gammaB = gammaB, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, muA = muA, muB_vals = muB_vals, sigmaA = sigmaA, sigmaB_vals = sigmaB_vals, n_sim = n_sim, highlight_cells = highlight_cells)
    plot_sir_model(ax_B2, title = r"(B2) Príklady logistických kriviek ($\mu_A = 1$, $\sigma_A = 0$)", N = N, betaA = betaA, betaB = betaB, gammaA = gammaA, gammaB = gammaB, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, muA = muA, sigmaA = sigmaA, muB_vals = muB_examples, sigmaB_vals = sigmaB_examples)

    plt.show()

# Rezim 1: muA = 1, sigmaA = 0.5
# Rezim 2: muA = 1, sigmaA = 0