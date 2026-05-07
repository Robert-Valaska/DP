import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from math import ceil, floor
from scipy.stats import norm
from multiprocessing import Pool, cpu_count
import matplotlib.ticker as mtick
from mpl_toolkits.axes_grid1 import make_axes_locatable

FIGSIZE = (16, 9)
TITLE_FS = 23
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 20
LEGEND_FS2 = 15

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
    s_curve_delay_clean = np.where(s_curve_delay_safe < 0.01, np.nan, s_curve_delay_safe)
    s_curve_delay_logit_clean = np.where(s_curve_delay_safe < 0.01, np.nan, s_curve_delay_logit)
    return relative_fitness_delay, s_curve_delay_clean, s_curve_delay_logit_clean

def plot_exp_model(ax1, ax2, ax3):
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
    ax3.axvline(relative_fitness, linewidth = 8, color = "black", label = "Original", linestyle = "--")

    muB_vals = [10, 20, 20, 0]
    sigmaB_vals = [5, 10, 0, 0]
    colors = ["blue", "orange", "green", "red"]

    ax3.cla()
    colors_rev = colors[::-1]
    x_positions0 = list(range(len(muB_vals)))
    x_positions = [x * 350 - 100 for x in x_positions0]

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

        bin_width = 0.00001
        start = np.floor(np.min(relative_fitness_sim) / bin_width) * bin_width
        end = np.ceil(np.max(relative_fitness_sim) / bin_width) * bin_width
        bins = np.arange(start, end + bin_width, bin_width)
        bin_centers = 0.5 * (bins[1:] + bins[:-1])
        # ax3.hist(relative_fitness_sim, bins = bins, color = colors[x], alpha = 0.5)
        # ax3.axvline(np.mean(relative_fitness_sim), color = colors[x], linewidth = 3, linestyle = "--", label = "\n".join([rf"$\mu_B$ = {muB_vals[x]}", rf"$\sigma_B$ = {sigmaB_vals[x]}"]))
        # ax3.axvline(np.mean(relative_fitness_sim) - np.std(relative_fitness_sim), color = "orange", linewidth = 3, linestyle = "--")
        # ax3.axvline(np.mean(relative_fitness_sim) + np.std(relative_fitness_sim), color = "orange", linewidth = 3, linestyle = "--")

        y = x_positions[-x - 1]
        ax3.plot([0, 1], [y, y], color = "black")
        counts, _ = np.histogram(relative_fitness_sim, bins = bins, density = True)
        for count, x_val in zip(counts, bin_centers):
            ax3.bar(x_val, count * 0.025, width = bin_width, bottom = y, color = colors[x], edgecolor = "black", alpha = 0.5, align = "center")
        line_height = 300
        if x == 0:
            ax3.plot([np.mean(relative_fitness_sim), np.mean(relative_fitness_sim)], [y, y + line_height], color = "black", linestyle = "--", linewidth = 2, label = "Priemer odhadov relatívnej fitness")
        else:
            ax3.plot([np.mean(relative_fitness_sim), np.mean(relative_fitness_sim)], [y, y + line_height], color = "black", linestyle = "--", linewidth = 2)

    ax1.set_title("(A) Logistické krivky", fontsize = TITLE_FS, fontweight = "bold")
    ax1.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
    ax1.set_ylabel("Proporcia", fontsize = LABEL_FS)
    ax1.tick_params(axis = "both", labelsize = TICK_FS)
    ax1.set_xlim(0, T-1)
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax1.grid(True, alpha = 0.3)

    ax2.set_title("(B) Logit transformácia", fontsize = TITLE_FS, fontweight = "bold")
    ax2.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
    ax2.tick_params(axis = "both", labelsize = TICK_FS)
    ax2.set_xlim(0, T-1)
    ax2.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax2.grid(True, alpha = 0.3)

    ax3.set_yticks(x_positions)
    ax3.set_xlim(0.0948, 0.0958)
    labels = ["\n".join((r"$\mu_B = 10$", r"$\sigma_B = 5$")), "\n".join((r"$\mu_B = 20$", r"$\sigma_B = 10$")), "\n".join((r"$\mu_B = 20$", r"$\sigma_B = 0$")), "\n".join((r"$\mu_B = 0$", r"$\sigma_B = 0$"))][::-1]
    ax3.set_yticklabels(labels, fontsize = TICK_FS)
    ax3.set_ylim(-200, x_positions[-1] + 325)
    ax3.axvline(relative_fitness, color = "gray", label = "Pôvodná relatívna fitness", linewidth = 3, linestyle = "dotted")

    ax3.set_title("(C) Rozdelenie relatívnej fitness", fontsize = TITLE_FS, fontweight = "bold")
    ax3.set_xlabel("Relatívna fitness", fontsize = LABEL_FS)
    ax3.tick_params(axis = "both", labelsize = TICK_FS)
    ax3.legend(fontsize = LEGEND_FS2, loc = "upper left")
    ax3.grid(True, alpha = 0.3)

def multiprocessing_function(ax, rA, rB, t_B_start, muA, sigmaA, muB_vals, sigmaB_vals, n_sim):
    param_grid = [(muB, sigmaB) for muB in muB_vals for sigmaB in sigmaB_vals]
    ss = np.random.SeedSequence(123456)
    child_seeds = ss.spawn(len(param_grid))
    inputs = [
        (params, seed, rA, rB, t_B_start, muA, sigmaA, n_sim)
        for params, seed in zip(param_grid, child_seeds)
    ]

    with Pool(cpu_count()-1) as pool:
        results = pool.starmap(exp_model, inputs)
    
    bias_matrix = np.full((len(sigmaB_vals), len(muB_vals)), np.nan)
    
    for (muB, sigmaB), val in zip(param_grid, results):
        i = np.where(sigmaB_vals == sigmaB)[0][0]
        j = np.where(muB_vals == muB)[0][0]
        mean, std, bias = val
        bias_matrix[i, j] = bias

    muB_grid, sigmaB_grid = np.meshgrid(muB_vals, sigmaB_vals)
    mask = muB_grid < 2 * sigmaB_grid
    bias_matrix = np.where(mask, np.nan, bias_matrix)
    
    v = np.nanmax(np.abs(bias_matrix))
    im = ax.imshow(bias_matrix, cmap = "coolwarm", vmin = -v, vmax = v, aspect = "auto", interpolation = "nearest")
    ax.set_xticks(np.arange(len(muB_vals)))
    ax.set_xticklabels(muB_vals.astype(int), fontsize = TICK_FS)
    ax.set_yticks(np.arange(len(sigmaB_vals)))
    ax.set_yticklabels(sigmaB_vals.astype(int), fontsize = TICK_FS)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size = "3%", pad = 0.1)
    cbar = plt.colorbar(im, cax = cax)
    cbar.ax.tick_params(labelsize = TICK_FS)
    cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax = 1, decimals = 2))
    ax.invert_yaxis()
    ax.set_title("(D) Teplotná mapa odchýlok relatívnej fitness", fontsize = TITLE_FS, fontweight = "bold")
    ax.set_xlabel(r"$\mu_B$", fontsize = LABEL_FS)
    ax.set_ylabel(r"$\sigma_B$", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.grid(False)
    # if "A1" in title:
    #     ax.text(2, 4, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    #     ax.text(12, 4, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    #     ax.text(10, 15, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    # else:
    #     ax.text(12, 13, "S1", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    #     ax.text(2, 6, "S2", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")
    #     ax.text(5, 15, "S3", fontsize = TICK_FS, fontweight = "bold", ha = "center", va = "center")

def exp_model(params, seed_seq, rA, rB, t_B_start, muA, sigmaA, n_sim):
    muB, sigmaB = params
    rng = np.random.default_rng(seed_seq)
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
    days_clip = np.array([days[i] for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip = np.array([v for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip_logit = np.log(s_curve_clip / (1 - s_curve_clip))
    relative_fitness = LinearRegression().fit(days_clip.reshape(-1, 1), s_curve_clip_logit).coef_[0]
    # print("Relative fitness:", relative_fitness)

    relative_fitness_sim = []
    for i in range(n_sim):
        relative_fitness_delay = apply_delays(rng, days, muA, sigmaA, muB, sigmaB, nA, nB)
        relative_fitness_sim.append(relative_fitness_delay)
    # print("Relative fitness (mean delay):", np.mean(relative_fitness_sim))

    bias = (np.mean(relative_fitness_sim) - relative_fitness) / relative_fitness
    return np.mean(relative_fitness_sim), np.std(relative_fitness_sim), bias

if __name__ == "__main__":
    # Initialization
    sns.set_theme(style = "whitegrid")

    # Parameters
    rA = 1
    rB = 1.1
    muA = 10
    sigmaA = 5
    # muB = 0
    # sigmaB = 0
    t_B_start = 25
    n_sim = 1000

    # Final figure
    fig = plt.figure(figsize = FIGSIZE)
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    gs_main = fig.add_gridspec(nrows = 2, ncols = 2, width_ratios = [1, 1], height_ratios = [1, 1], hspace = 0.20, wspace = 0.08)
    ax_A = fig.add_subplot(gs_main[0, 0])
    ax_B = fig.add_subplot(gs_main[0, 1])
    ax_C = fig.add_subplot(gs_main[1, 0])
    ax_D = fig.add_subplot(gs_main[1, 1])

    plt.subplots_adjust(left = 0.036, right = 0.965, top = 0.97, bottom = 0.05)

    muB_vals = np.linspace(0, 20, 21)
    sigmaB_vals = np.linspace(0, 10, 11)

    plot_exp_model(ax_A, ax_B, ax_C)
    multiprocessing_function(ax_D, rA, rB, t_B_start, muA, sigmaA, muB_vals, sigmaB_vals, n_sim)

    plt.show()