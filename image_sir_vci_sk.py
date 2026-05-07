import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from scipy.integrate import odeint
from math import ceil, floor
from scipy.stats import norm
from multiprocessing import Pool, cpu_count
from matplotlib.colors import LogNorm
import matplotlib.ticker as mtick

sns.set_theme(style = "whitegrid")
rng = np.random.default_rng(6621)

FIGSIZE = (16, 9)
TITLE_FS_SMALL = 17
TITLE_FS_LARGE = 20
LABEL_FS = 18
TICK_FS = 15
CBAR_TICK_FS = 12

# Helper functions
def sir_model_vci(y, t, beta1, beta2, gamma1, gamma2, N, chi12, chi21, omega1, omega2):
    S, I1, I2, R1, R2, I12, I21, R12 = y
    I_var1 = I1 + I12
    I_var2 = I2 + I21
    lam1 = beta1 * I_var1 / N
    lam2 = beta2 * I_var2 / N
    dSdt = -lam1 * S - lam2 * S + omega1 * R1 + omega2 * R2
    dI1dt = lam1 * S - gamma1 * I1
    dI2dt = lam2 * S - gamma2 * I2
    dR1dt = gamma1 * I1 - chi21 * lam2 * R1 - omega1 * R1 + omega2 * R12
    dR2dt = gamma2 * I2 - chi12 * lam1 * R2 - omega2 * R2 + omega1 * R12
    dI21dt = chi21 * lam2 * R1 - gamma2 * I21
    dI12dt = chi12 * lam1 * R2 - gamma1 * I12
    dR12dt = gamma2 * I21 + gamma1 * I12 - omega1 * R12 - omega2 * R12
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

def simulate_pair(params, seed_seq, N, beta1, beta2, gamma1, gamma2, chi12, chi21, omega1, omega2, I10, I20, t_max, muA, sigmaA, sigmaB, n_sim):
    muB, t_B_start = params
    rng = np.random.default_rng(seed_seq)
    sims_fit = []
    sims_r2 = []

    # SIR calculation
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

    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = beta1 * S[idx] * I1_total[idx] / N
        c2 = beta2 * S[idx] * I2_total[idx] / N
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

    # if len(sims_fit) == 0:
    #     return np.nan, np.nan, base_fit, base_r2

    delayed_fit = np.mean(sims_fit)
    delayed_r2 = np.mean(sims_r2)
    bias = (delayed_fit - base_fit) / base_fit
    one_minus_r2 = 1 - delayed_r2
    return bias, one_minus_r2, base_fit, base_r2

def multiprocessing_function(ax1, ax2, title1, title2, N, beta1, beta2, gamma1, gamma2, chi12, chi21, omega1, omega2, I10, I20, tB_vals, t_max, muA, muB_vals, sigmaA, sigmaB, n_sim):
    param_grid = [(mu, tB) for mu in muB_vals for tB in tB_vals]
    ss = np.random.SeedSequence(1000000)
    child_seeds = ss.spawn(len(param_grid))
    inputs = [
        (params, seed, N, beta1, beta2, gamma1, gamma2, chi12, chi21, omega1, omega2,
        I10, I20, t_max, muA, sigmaA, sigmaB, n_sim)
        for params, seed in zip(param_grid, child_seeds)
    ]

    with Pool(cpu_count()-1) as pool:
        results = pool.starmap(simulate_pair, inputs)
    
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

def plot_fitness_bias_and_coefficient_of_determination(ax1, ax2, title1, title2, bias_matrix, r2_matrix, muB_vals, tB_vals):
    # v1 = np.abs(bias_matrix).max()
    v1 = 1.13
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
    if "A1" in title1:
        ax1.text(2, 4, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax1.text(9, 15, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax1.text(13, 2, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    else:
        ax1.text(1, 18, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax1.text(5, 6, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax1.text(12, 17, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")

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
    if "A1" in title1:
        ax2.text(2, 4, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax2.text(9, 15, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax2.text(13, 2, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    else:
        ax2.text(1, 18, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax2.text(5, 6, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
        ax2.text(12, 17, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")

# Final figure
if __name__ == "__main__":
    fig = plt.figure(figsize = FIGSIZE)
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    gs_main = fig.add_gridspec(nrows = 2, ncols = 2, width_ratios = [1, 1], height_ratios = [1, 1], hspace = 0.20, wspace = 0.08)
    ax_A1 = fig.add_subplot(gs_main[0, 0])
    ax_B1 = fig.add_subplot(gs_main[1, 0])
    ax_A2 = fig.add_subplot(gs_main[0, 1])
    ax_B2 = fig.add_subplot(gs_main[1, 1])

    plt.subplots_adjust(left = 0.03, right = 0.99, top = 0.975, bottom = 0.05, hspace = 0.00, wspace = 0.00)

    muB_vals1 = np.linspace(-7, 7, 15)
    tB_vals1 = np.linspace(70, 90, 21)
    muB_vals2 = np.linspace(-7, 7, 15)
    tB_vals2 = np.linspace(20, 40, 21)

    n_sim = 1000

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

    multiprocessing_function(ax_A1, ax_B1, title1 = "(A1) Teplotná mapa odchýlok relatívnej fitness (Režim 1)", title2 = r"(B1) Teplotná mapa $1 - R^2$ (Režim 1)", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, tB_vals = tB_vals1, t_max = t_max, muA = muA, muB_vals = muB_vals1, sigmaA = sigmaA, sigmaB = sigmaB, n_sim = n_sim)

    N = 10_000_000
    beta1 = 0.3
    beta2 = 0.43
    gamma1 = 1/5
    gamma2 = 1/5
    I10 = 1000
    I20 = 100
    t_B_start = 30
    t_max = 150
    chi21 = 0.4
    chi12 = 0.6
    omega1 = 1/90
    omega2 = 1/75
    muA = 0
    muB = 0
    sigmaA = 0
    sigmaB = 0

    multiprocessing_function(ax_A2, ax_B2, title1 = "(A2) Teplotná mapa odchýlok relatívnej fitness (Režim 2)", title2 = r"(B2) Teplotná mapa $1 - R^2$ (Režim 2)", N = N, beta1 = beta1, beta2 = beta2, gamma1 = gamma1, gamma2 = gamma2, chi12 = chi12, chi21 = chi21, omega1 = omega1, omega2 = omega2, I10 = I10, I20 = I20, tB_vals = tB_vals2, t_max = t_max, muA = muA, muB_vals = muB_vals2, sigmaA = sigmaA, sigmaB = sigmaB, n_sim = n_sim)

    plt.show()