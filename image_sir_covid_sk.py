import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from scipy.integrate import odeint
import matplotlib.dates as mdates
from math import ceil, floor
from scipy.stats import norm
from multiprocessing import Pool, cpu_count
from matplotlib.colors import LogNorm
from functools import partial
import matplotlib.ticker as mtick

sns.set_theme(style = "whitegrid")
rng = np.random.default_rng(6621)

DPI = 300
FIGSIZE = (16, 9)
TITLE_FS_SMALL = 17
TITLE_FS_LARGE = 20
LABEL_FS = 18
TICK_FS = 15
CBAR_TICK_FS = 12
LEGEND_FS_SMALL = 12
LEGEND_FS_LARGE = 15
LINEWIDTH_THIN = 1
LINEWIDTH_THICK = 2

def sir_model(y, t, beta1, beta2, gamma1, gamma2, N):
    S, I1, I2, R = y
    dSdt = -(beta1 * S * I1 / N) - (beta2 * S * I2 / N)
    dI1dt = (beta1 * S * I1 / N) - gamma1 * I1
    dI2dt = (beta2 * S * I2 / N) - gamma2 * I2
    dRdt = gamma1 * I1 + gamma2 * I2
    return [dSdt, dI1dt, dI2dt, dRdt]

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
        return np.nan
    days_clip = days[mask]
    s_clip = s_curve[mask]
    logit = np.log(s_clip / (1 - s_clip))
    model = LinearRegression().fit(days_clip.reshape(-1, 1), logit)
    return model.coef_[0], model.score(days_clip.reshape(-1, 1), logit)

def simulate_pair(params, N, beta1, beta2, gamma1, gamma2, I10, I20, t_max, muA, sigmaA, sigmaB, n_sim):
    muB, t_B_start = params
    rng = np.random.default_rng()
    sims_fit = []
    sims_r2 = []

    # SIR calculation
    y10 = [N - I10, I10, 0, 0]
    t1 = np.linspace(0, t_B_start, 200)
    sol1 = odeint(sir_model, y10, t1, args = (beta1, beta2, gamma1, gamma2, N))
    S1, I11, I21, R1 = sol1.T

    y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    t2 = np.linspace(t_B_start, t_max, 2000)
    sol2 = odeint(sir_model, y20, t2, args = (beta1, beta2, gamma1, gamma2, N))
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
        c1 = beta1 * S[idx] * I1[idx] / N
        c2 = beta2 * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    nA = np.array(cases1).astype(int)
    nB = np.array(cases2).astype(int)
    base_fit, base_r2 = compute_fitness_r2(nA, nB)

    # Delay simulations
    for _ in range(n_sim):
        minA = floor(muA - 2*sigmaA)
        maxA = ceil(muA + 2*sigmaA)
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

        minB = floor(muB - 2*sigmaB)
        maxB = ceil(muB + 2*sigmaB)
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
        if not np.isnan(r2):
            sims_r2.append(r2)

    if len(sims_fit) == 0:
        return np.nan, np.nan, base_fit

    delayed_fit = np.mean(sims_fit)
    delayed_r2 = np.mean(sims_r2)
    bias = (delayed_fit - base_fit) / base_fit
    one_minus_r2 = 1 - delayed_r2
    return bias, one_minus_r2, base_fit, base_r2

def multiprocessing_function(ax1, ax2, title1, title2, N, beta1, beta2, gamma1, gamma2, I10, I20, tB_vals, t_max, muA, muB_vals, sigmaA, sigmaB, n_sim):
    param_grid = [(mu, tB) for mu in muB_vals for tB in tB_vals]
    func = partial(simulate_pair, N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, I10 = I10, I20 = I20, t_max = t_max, muA = muA, sigmaA = sigmaA, sigmaB = sigmaB, n_sim = n_sim)

    with Pool(cpu_count()-1) as pool:
        results = pool.map(func, param_grid)
    
    bias_matrix = np.full((len(tB_vals), len(muB_vals)), np.nan)
    r2_matrix = np.full((len(tB_vals), len(muB_vals)), np.nan)
    base_fits = {}
    base_r2s = {}

    for (mu, tB), val in zip(param_grid, results):
        i = np.where(tB_vals == tB)[0][0]
        j = np.where(muB_vals == mu)[0][0]
        b, r2, bf, br2 = val
        bias_matrix[i, j] = b
        r2_matrix[i, j] = r2
        base_fits[tB] = bf
        base_r2s[tB] = br2
    
    for tB in sorted(base_fits.keys()):
        print(f"{tB:6.1f} | fitness = {base_fits[tB]:.6f} | 1 - R2 = {1 - base_r2s[tB]:.6f}")
    
    plot_fitness_bias_and_coefficient_of_determination(ax1, ax2, title1 = title1, title2 = title2, bias_matrix = bias_matrix, r2_matrix = r2_matrix, muB_vals = muB_vals, tB_vals = tB_vals)

def plot_sir_fit(ax, title, N, beta1, beta2, gamma1, gamma2, I10, I20, t_B_start, t_max, xlim, variants, colors):
    y10 = [N - I10, I10, 0, 0] # S0, I10, I20, R0
    t1 = np.linspace(0, t_B_start, 300)
    sol1 = odeint(sir_model, y10, t1, args = (beta1, beta2, gamma1, gamma2, N))
    S1, I11, I21, R1 = sol1.T

    y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    t2 = np.linspace(t_B_start, t_max, 3000)
    sol2 = odeint(sir_model, y20, t2, args = (beta1, beta2, gamma1, gamma2, N))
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
        c1 = beta1 * S[idx] * I1[idx] / N
        c2 = beta2 * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)
    cases1 = np.array(cases1, dtype = int)
    cases2 = np.array(cases2, dtype = int)

    # UK data
    start_date = pd.to_datetime(xlim[0])
    end_date = pd.to_datetime(xlim[1])
    sir_days = np.arange(t_max)
    sir_dates = start_date + pd.to_timedelta(sir_days, unit="D")
    sir_df = pd.DataFrame({"date": sir_dates, f"{variants[0]}_SIR": cases1, f"{variants[1]}_SIR": cases2})

    df = pd.read_csv("UK Data Final/uk.csv")
    cols = ["Collection date"] + variants
    df = df[cols].copy()
    df["Collection date"] = pd.to_datetime(df["Collection date"])
    df = df.groupby("Collection date", as_index = False).sum(numeric_only = True)
    df = df[(df["Collection date"] >= xlim[0]) & (df["Collection date"] <= xlim[1])]
    merged = df.merge(sir_df, left_on="Collection date", right_on="date", how="inner")

    # Visualisation
    ax.plot(merged["Collection date"],merged[variants[0]],label = f"{variants[0]} (Data)",linewidth = 2, color = colors[0])
    ax.plot(merged["Collection date"],merged[variants[1]],label = f"{variants[1]} (Data)",linewidth = 2, color = colors[1])
    ax.plot(merged["Collection date"],merged[f"{variants[0]}_SIR"],"--",label = f"{variants[0]} (Model)",linewidth = 3, color = colors[2])
    ax.plot(merged["Collection date"],merged[f"{variants[1]}_SIR"],"--",label = f"{variants[1]} (Model)",linewidth = 3, color = colors[3])
    ax.set_title(title, fontsize = TITLE_FS_LARGE, fontweight = "bold")
    ax.legend(fontsize = LEGEND_FS_LARGE, loc = "upper left")
    ax.set_xlim(start_date, end_date)
    ax.set_ylim(0, 20000)
    ax.set_ylabel("Cases", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval = 3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.grid(True, alpha = 0.3)

def plot_fitness_bias_and_coefficient_of_determination(ax1, ax2, title1, title2, bias_matrix, r2_matrix, muB_vals, tB_vals):
    # v1 = np.abs(bias_matrix).max()
    v1 = 0.12
    im1 = ax1.imshow(bias_matrix, cmap = "coolwarm", vmin = -v1, vmax = v1, aspect = "auto", interpolation = "nearest")
    ax1.set_xticks(np.arange(len(muB_vals)))
    ax1.set_xticklabels(muB_vals.astype(int), fontsize = TICK_FS)
    ax1.set_yticks(np.arange(len(tB_vals)))
    ax1.set_yticklabels(tB_vals.astype(int), fontsize = TICK_FS)
    cbar1 = ax1.figure.colorbar(im1, ax = ax1, fraction = 0.08, pad = 0.02)
    cbar1.ax.tick_params(labelsize = TICK_FS)
    cbar1.ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax = 1, decimals = 0))
    ax1.invert_yaxis()
    ax1.set_title(title1, fontsize = TITLE_FS_LARGE, fontweight = "bold")
    ax1.set_xlabel(r"$\mu_B - \mu_A$", fontsize = LABEL_FS)
    ax1.set_ylabel(r"$t_B - t_A$", fontsize = LABEL_FS)
    ax1.tick_params(axis = "both", labelsize = TICK_FS)
    ax1.grid(False)

    r2_matrix[r2_matrix <= 1e-6] = 1e-6
    # v2min = r2_matrix.min()
    # v2max = r2_matrix.max()
    im2 = ax2.imshow(r2_matrix, cmap = "Greens", norm = LogNorm(vmin = 1e-6, vmax = 1e-0), aspect = "auto", interpolation = "nearest")
    ax2.set_xticks(np.arange(len(muB_vals)))
    ax2.set_xticklabels(muB_vals.astype(int), fontsize = TICK_FS)
    ax2.set_yticks(np.arange(len(tB_vals)))
    ax2.set_yticklabels(tB_vals.astype(int), fontsize = TICK_FS)
    cbar2 = ax2.figure.colorbar(im2, ax = ax2, fraction = 0.08, pad = 0.02)
    cbar2.ax.tick_params(labelsize = TICK_FS)
    ax2.invert_yaxis()
    ax2.set_title(title2, fontsize = TITLE_FS_LARGE, fontweight = "bold")
    ax2.set_xlabel(r"$\mu_B - \mu_A$", fontsize = LABEL_FS)
    ax2.set_ylabel(r"$t_B - t_A$", fontsize = LABEL_FS)
    ax2.tick_params(axis = "both", labelsize = TICK_FS)
    ax2.grid(False)

# Final figure
if __name__ == "__main__":
    fig = plt.figure(figsize = FIGSIZE)
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    gs_main = fig.add_gridspec(nrows = 2, ncols = 3, width_ratios = [1, 1, 1], height_ratios = [1, 1], hspace = 0.18, wspace = 0.18)
    ax_A1 = fig.add_subplot(gs_main[0, 0])
    ax_B1 = fig.add_subplot(gs_main[0, 1])
    ax_C1 = fig.add_subplot(gs_main[0, 2])
    ax_A2 = fig.add_subplot(gs_main[1, 0])
    ax_B2 = fig.add_subplot(gs_main[1, 1])
    ax_C2 = fig.add_subplot(gs_main[1, 2])

    plt.subplots_adjust(left = 0.04, right = 0.99, top = 0.97, bottom = 0.05, hspace = 0.00, wspace = 0.00)

    muB_vals1 = np.linspace(-7, 7, 15)
    tB_vals1 = np.linspace(180, 300, 31)
    muB_vals2 = np.linspace(-7, 7, 15)
    tB_vals2 = np.linspace(105, 165, 31)

    n_sim = 1000

    N = 5_000_000
    beta1 = 0.215
    beta2 = 0.27
    gamma1 = 1/5
    gamma2 = 1/5
    I10 = 1000
    I20 = 100
    t_B_start = 240
    t_max = 600
    muA = 0
    muB = 0
    sigmaA = 0
    sigmaB = 0

    plot_sir_fit(ax_A1, title = "(A1) Alpha → Delta: Fit SIR modelu", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, xlim = ["2020-08-01", "2022-04-01"], variants = ["Alpha", "Delta"], colors = ["#F3CF80", "#ABD9F4", "#e69f00", "#56b3e9"])
    multiprocessing_function(ax_B1, ax_C1, title1 = "(B1) Alpha → Delta: Teplotná mapa odchýlok fitness", title2 = r"(C1) Alpha → Delta: Teplotná mapa $1 - R^2$", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, I10 = I10, I20 = I20, tB_vals = tB_vals1, t_max = t_max, muA = muA, muB_vals = muB_vals1, sigmaA = sigmaA, sigmaB = sigmaB, n_sim = n_sim)

    N = 5_000_000
    beta1 = 0.23
    beta2 = 0.31
    gamma1 = 1/5
    gamma2 = 1/5
    I10 = 1000
    I20 = 100
    t_B_start = 135
    t_max = 400
    muA = 0
    muB = 0
    sigmaA = 0
    sigmaB = 0

    plot_sir_fit(ax_A2, title = "(A2) Delta → Omicron BA.1: Fit SIR modelu", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, I10 = I10, I20 = I20, t_B_start = t_B_start, t_max = t_max, xlim = ["2021-05-01", "2022-06-01"], variants = ["Delta", "Omicron BA.1"], colors = ["#ABD9F4", "#80CFBA", "#56b3e9", "#009e74"])
    multiprocessing_function(ax_B2, ax_C2, title1 = "(B2) Delta → Omicron BA.1: Teplotná mapa odchýlok fitness", title2 = r"(C2) Delta → Omicron BA.1: Teplotná mapa $1 - R^2$", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, I10 = I10, I20 = I20, tB_vals = tB_vals2, t_max = t_max, muA = muA, muB_vals = muB_vals2, sigmaA = sigmaA, sigmaB = sigmaB, n_sim = n_sim)

    plt.show()