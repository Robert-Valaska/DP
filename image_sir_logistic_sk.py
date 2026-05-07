import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from multiprocessing import Pool, cpu_count
from matplotlib.colors import LogNorm
from functools import partial

# Initialization
sns.set_theme(style = "whitegrid")
rng = np.random.default_rng(6621)

FIGSIZE = (16, 9)
TITLE_FS = 20
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 15

# Helper function
def sir_model(y, t, beta1, beta2, gamma1, gamma2, N):
    S, I1, I2, R = y
    dSdt = -(beta1 * S * I1 / N) - (beta2 * S * I2 / N)
    dI1dt = (beta1 * S * I1 / N) - gamma1 * I1
    dI2dt = (beta2 * S * I2 / N) - gamma2 * I2
    dRdt = gamma1 * I1 + gamma2 * I2
    return [dSdt, dI1dt, dI2dt, dRdt]

# Plot (A1), (A2), (B)
def plot_top_images(ax1, ax2, ax3):
    # Parameters
    N = 10_000_000
    beta1 = 0.3
    beta2 = 0.35
    gamma1 = 1/5
    gamma2 = 1/6

    # Parameters
    I10 = 1000
    I20 = 100
    t_B_start = 15
    t_max = 150

    # ODE solution
    y10 = [N - I10, I10, 0, 0] # S0, I10, I20, R0
    t1 = np.linspace(0, t_B_start, 300)
    sol1 = odeint(sir_model, y10, t1, args = (beta1, beta2, gamma1, gamma2, N))
    S1, I11, I21, R1 = sol1.T

    try:
        y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    except IndexError:
        y20 = [N - I10 - I20, I10, I20, 0]
    t2 = np.linspace(t_B_start, t_max, 3000)
    sol2 = odeint(sir_model, y20, t2, args = (beta1, beta2, gamma1, gamma2, N))
    S2, I12, I22, R2 = sol2.T

    t = np.concatenate((t1, t2))
    S = np.concatenate((S1, S2))
    I1 = np.concatenate((I11, I12))
    I2 = np.concatenate((I21, I22))
    R  = np.concatenate((R1, R2))

    # Relative fitness calculation
    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = beta1 * S[idx] * I1[idx] / N
        c2 = beta2 * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    T = len(cases1)
    days = np.arange(0, T)
    nA = np.array(cases1, dtype = int)
    nB = np.array(cases2, dtype = int)

    s_curve = nB / (nA + nB)
    days_clip = np.array([days[i] for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip = np.array([v for i, v in enumerate(s_curve) if 0.10 < v < 0.90])
    s_curve_clip_logit = np.log(s_curve_clip / (1 - s_curve_clip))
    relative_fitness = LinearRegression().fit(days_clip.reshape(-1, 1), s_curve_clip_logit).coef_[0]
    print("Relative fitness:", relative_fitness)

    X = days_clip.reshape(-1, 1)
    model = LinearRegression().fit(X, s_curve_clip_logit)
    r2 = model.score(X, s_curve_clip_logit)
    print("R2:", r2)

    total = S + I1 + I2 + R
    S_prop  = S  / total
    I1_prop = I1 / total
    I2_prop = I2 / total
    R_prop  = R  / total

    # Visualisation
    ax1.plot(t, S, label = "Nachylný na infekciu (S)", linewidth = 3, color = "blue")
    ax1.plot(t, I1, label = r"Infikovaný variantom A ($I_A$)", linewidth = 3, color = "orange")
    ax1.plot(t, I2, label = r"Infikovaný variantom B ($I_B$)", linewidth = 3, color = "red")
    ax1.plot(t, R, label = "Uzdravený (R)", linewidth = 3, color = "green")
    ax1.axvline(t_B_start, color = "k", linewidth = 2, linestyle = "--", label = "Príchod variantu B")
    ax1.set_xlabel("Počet dní od začiatku", fontsize = LABEL_FS)
    ax1.set_ylabel("Populácia", fontsize = LABEL_FS)
    ax1.set_title("(A1) SIR model - skupiny", fontsize = TITLE_FS, fontweight = "bold")
    ax1.tick_params(axis = "both", labelsize = TICK_FS)
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(0, N)
    ax1.legend(fontsize = LEGEND_FS, loc = "center left")
    ax1.grid(True, alpha = 0.3)

    ax2.stackplot(
        t,
        I1_prop,
        I2_prop,
        R_prop,
        S_prop,
        labels = [r"Infikovaný variantom A ($I_A$)", r"Infikovaný variantom B ($I_B$)", "Uzdravený (R)", "Nachylný na infekciu (S)"],
        alpha = 0.8,
        linewidth = 1,
        colors = ["orange", "red", "green", "blue"]
    )
    ax2.axvline(t_B_start, color = "k", linewidth = 2, linestyle = "--", label = "Príchod variantu B")
    ax2.set_xlim(0, t_max)
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis = "both", labelsize = TICK_FS)
    ax2.set_xlabel("Počet dní od začiatku", fontsize = LABEL_FS)
    ax2.set_ylabel("Proporcia populácie", fontsize = LABEL_FS)
    ax2.set_title("(A2) SIR model - objem skupín", fontsize = TITLE_FS, fontweight = "bold")
    ax2.legend(fontsize = LEGEND_FS, loc = "upper left")
    ax2.grid(True, alpha = 0.3)

    ax3.plot(days, s_curve, color = "purple", linewidth = 3)
    ax3.axvline(t_B_start, color = "k", linewidth = 2, linestyle = "--", label = "Príchod variantu B")
    ax3.tick_params(axis = "both", labelsize = TICK_FS)
    ax3.set_xlabel("Počet dní od začiatku", fontsize = LABEL_FS)
    ax3.set_ylabel("Proporcia variantu B", fontsize = LABEL_FS)
    ax3.set_title("(B) Proporcia variantu B v čase", fontsize = TITLE_FS, fontweight = "bold")
    ax3.set_xlim(0, t_max)
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize = LEGEND_FS, loc = "lower right")
    ax3.grid(True, alpha = 0.3)

def sir_model_calculate(N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max):
    # ODE solution
    y10 = [N - I10, I10, 0, 0] # S0, I10, I20, R0
    if t_B_start == 0:
        t1 = np.linspace(0, t_B_start, 0)
    else:
        t1 = np.linspace(0, t_B_start, 300)
    sol1 = odeint(sir_model, y10, t1, args = (betaA, betaB, gammaA, gammaB, N))
    S1, I11, I21, R1 = sol1.T

    try:
        y20 = [S1[-1] - I20, I11[-1], I20, R1[-1]]
    except IndexError:
        y20 = [N - I10 - I20, I10, I20, 0]
    t2 = np.linspace(t_B_start, t_max, 3000)
    sol2 = odeint(sir_model, y20, t2, args = (betaA, betaB, gammaA, gammaB, N))
    S2, I12, I22, R2 = sol2.T

    t = np.concatenate((t1, t2))
    S = np.concatenate((S1, S2))
    I1 = np.concatenate((I11, I12))
    I2 = np.concatenate((I21, I22))
    R  = np.concatenate((R1, R2))

    # Relative fitness calculation
    cases1 = []
    cases2 = []
    for day in range(t_max):
        idx = np.argmin(np.abs(t - day))
        c1 = betaA * S[idx] * I1[idx] / N
        c2 = betaB * S[idx] * I2[idx] / N
        cases1.append(c1)
        cases2.append(c2)

    T = len(cases1)
    days = np.arange(0, T)
    nA = np.array(cases1, dtype = int)
    nB = np.array(cases2, dtype = int)

    s_curve = nB / (nA + nB)
    days_clip = np.array([days[i] for i, v in enumerate(s_curve) if 0.05 < v < 0.95])
    s_curve_clip = np.array([v for i, v in enumerate(s_curve) if 0.05 < v < 0.95])
    if len(s_curve_clip) == 0:
        return np.nan, np.nan
    s_curve_clip_logit = np.log(s_curve_clip / (1 - s_curve_clip))
    relative_fitness = LinearRegression().fit(days_clip.reshape(-1, 1), s_curve_clip_logit).coef_[0]

    X = days_clip.reshape(-1, 1)
    model = LinearRegression().fit(X, s_curve_clip_logit)
    r2 = model.score(X, s_curve_clip_logit)

    return relative_fitness, r2

def sir_model_prep_beta(params, N, betaA, gammaA, gammaB, I10, I20, t_max):
    t_B_start, betaB = params
    relative_fitness, r2 = sir_model_calculate(N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max)
    return relative_fitness, r2

def sir_model_prep_gamma(params, N, betaA, betaB, gammaA, I10, I20, t_max):
    t_B_start, gammaB = params
    relative_fitness, r2 = sir_model_calculate(N, betaA, betaB, gammaA, gammaB, I10, I20, t_B_start, t_max)
    return relative_fitness, r2

# Plot (C)
def multiprocessing_function_beta(ax, N, betaA, betaB_vals, gammaA, gammaB, I10, I20, t_B_start_vals, t_max):
    param_grid = [(t_B_start, betaB) for t_B_start in t_B_start_vals for betaB in betaB_vals]
    func = partial(sir_model_prep_beta, N = N, betaA = betaA, gammaA = gammaA, gammaB = gammaB, I10 = I10, I20 = I20, t_max = t_max)

    with Pool(cpu_count()-1) as pool:
        results = pool.map(func, param_grid)
    
    r2_matrix = np.full((len(betaB_vals), len(t_B_start_vals)), np.nan)
    
    for (t_B_start, betaB), val in zip(param_grid, results):
        i = np.where(betaB_vals == betaB)[0][0]
        j = np.where(t_B_start_vals == t_B_start)[0][0]
        relative_fitness, r2 = val
        # print("t_B_start", t_B_start, "betaB", betaB, "relative_fitness", relative_fitness, " | ", "r2", r2)
        r2_matrix[i, j] = 1 - r2
    
    r2_matrix[r2_matrix <= 1e-6] = 1e-6
    im = ax.imshow(r2_matrix, cmap = "Greens",norm = LogNorm(vmin = 1e-6, vmax = 1e-0), aspect = "auto", interpolation = "nearest")
    ax.set_xticks(np.arange(len(t_B_start_vals)))
    ax.set_xticklabels(t_B_start_vals.astype(int), fontsize = TICK_FS)
    ax.set_yticks(np.arange(len(betaB_vals)))
    ax.set_yticklabels(np.round(betaB_vals.astype(float), 2), fontsize = TICK_FS)
    cbar = ax.figure.colorbar(im, ax = ax, fraction = 0.08, pad = 0.02)
    cbar.ax.tick_params(labelsize = TICK_FS)
    ax.invert_yaxis()
    ax.set_title(r"(C) Teplotná mapa 1 - $R^2$ ($\beta_A$ = 0.3)", fontsize = TITLE_FS, fontweight = "bold")
    ax.set_xlabel(r"$t_B$", fontsize = LABEL_FS)
    ax.set_ylabel(r"$\beta_B$", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.grid(False)

# Plot (D)
def multiprocessing_function_gamma(ax, N, betaA, betaB, gammaA, gammaB_vals, I10, I20, t_B_start_vals, t_max):
    param_grid = [(t_B_start, gammaB) for t_B_start in t_B_start_vals for gammaB in gammaB_vals]
    func = partial(sir_model_prep_gamma, N = N, betaA = betaA, betaB = betaB, gammaA = gammaA, I10 = I10, I20 = I20, t_max = t_max)

    with Pool(cpu_count()-1) as pool:
        results = pool.map(func, param_grid)
    
    r2_matrix = np.full((len(gammaB_vals), len(t_B_start_vals)), np.nan)
    
    for (t_B_start, gammaB), val in zip(param_grid, results):
        i = np.where(gammaB_vals == gammaB)[0][0]
        j = np.where(t_B_start_vals == t_B_start)[0][0]
        relative_fitness, r2 = val
        # print("t_B_start", t_B_start, "gammaB", gammaB, "relative_fitness", relative_fitness, " | ", "r2", r2)
        r2_matrix[i, j] = 1 - r2
    
    r2_matrix[r2_matrix <= 1e-6] = 1e-6
    im = ax.imshow(r2_matrix, cmap = "Greens", norm = LogNorm(vmin = 1e-6, vmax = 1e-0), aspect = "auto", interpolation = "nearest")
    ax.set_xticks(np.arange(len(t_B_start_vals)))
    ax.set_xticklabels(t_B_start_vals.astype(int), fontsize = TICK_FS)
    ax.set_yticks(np.arange(len(gammaB_vals)))
    ax.set_yticklabels(np.round(gammaB_vals.astype(float), 2), fontsize = TICK_FS)
    cbar = ax.figure.colorbar(im, ax = ax, fraction = 0.08, pad = 0.02)
    cbar.ax.tick_params(labelsize = TICK_FS)
    ax.invert_yaxis()
    ax.set_title(r"(D) Teplotná mapa 1 - $R^2$ ($\gamma_A$ = 0.2)", fontsize = TITLE_FS, fontweight = "bold")
    ax.set_xlabel(r"$t_B$", fontsize = LABEL_FS)
    ax.set_ylabel(r"$\gamma_B$", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.grid(False)

# Final figure
if __name__ == "__main__":
    fig = plt.figure(figsize = FIGSIZE)
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    gs_main = fig.add_gridspec(nrows = 2, ncols = 1, height_ratios = [1, 1.5], hspace = 0.18, wspace = 0.13)
    ax_top = gs_main[0, 0].subgridspec(1, 3, width_ratios = [1, 1, 1], wspace = 0.12)
    ax_bottom = gs_main[1, 0].subgridspec(1, 2, width_ratios = [1, 1], wspace = 0.10)
    ax_A1 = fig.add_subplot(ax_top[0, 0])
    ax_A2 = fig.add_subplot(ax_top[0, 1])
    ax_B = fig.add_subplot(ax_top[0, 2])
    ax_C = fig.add_subplot(ax_bottom[0, 0])
    ax_D = fig.add_subplot(ax_bottom[0, 1])

    plt.subplots_adjust(left = 0.035, right = 0.995, top = 0.975, bottom = 0.05, hspace = 0.00, wspace = 0.00)

    N = 10_000_000
    betaA = 0.3
    betaB = 0.35
    gammaA = 1/5
    gammaB = 1/6
    I10 = 1000
    I20 = 100
    t_max = 500

    betaB_vals = np.linspace(0, 0.7, 36)
    gammaB_vals = np.linspace(0, 0.4, 41)
    t_B_start_vals = np.linspace(0, 60, 31)

    plot_top_images(ax_A1, ax_A2, ax_B)
    multiprocessing_function_beta(ax_C, N, betaA, betaB_vals, gammaA, gammaB, I10, I20, t_B_start_vals, t_max)
    multiprocessing_function_gamma(ax_D, N, betaA, betaB, gammaA, gammaB_vals, I10, I20, t_B_start_vals, t_max)

    plt.show()