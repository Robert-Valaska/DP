import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
import seaborn as sns
from datetime import datetime
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import json

# Libraries
sns.set_theme(style = "whitegrid")
np.random.seed(42)

# Global settings
scurves = [["Omicron BA.1", "Omicron BA.2 + BD"], ["Omicron BA.2 + BD", "Omicron BA.2.75 + BA.3 + BA.4"], ["Omicron BA.2.75 + BA.3 + BA.4", "Omicron BA.5"], ["Omicron BA.5", "Omicron BB - BM"], ["Omicron BB - BM", "Omicron BN - BZ"], ["Omicron BN - BZ", "Omicron CA - EZ"], ["Omicron CA - EZ", "Omicron XBB"]]
colors = [
    "#f0e442",  # yellow
    "#0071b2",  # blue
    "#d55c00",  # vermillion
    "#cc79a7",  # reddish purple
    "#B4B4B4",  # light gray
    "#F3CF80",  # light orange
    "#ABD9F4"  # light sky blue
]
markers = ["o", "s", "^", "X", "+", "D", "*"]
epsilon = 1e-6
BOOTSTRAP_N = 1000
scurve_range = [0.05, 0.95]

FIGSIZE = (16, 9)
TITLE_FS_SMALL = 19
TITLE_FS_LARGE = 23
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS_SMALL = 12
LEGEND_FS_LARGE = 15
LINEWIDTH_THIN = 2
LINEWIDTH_THICK = 3
DATA_FOLDER = "UK Data Final"

# Colors from previous plots
custom_colors = [
    "#696969",  # gray
    "#e69f00",  # orange
    "#56b3e9",  # sky blue
    "#009e74",  # bluish green
    "#f0e442",  # yellow
    "#0071b2",  # blue
    "#d55c00",  # vermillion
    "#cc79a7",  # reddish purple
    "#B4B4B4",  # light gray
    "#F3CF80",  # light orange
    "#ABD9F4",  # light sky blue
    "#80CFBA",  # light bluish green
    "#F8F2A1",  # light yellow
    "#80B8D8",  # light blue
    "#EAAC80",  # light vermillion
    "#E5BCCD",  # light reddish purple
]

# Load weekly data
CSV_WEEKLY = f"{DATA_FOLDER}/uk_7d.csv"
df_week = pd.read_csv(CSV_WEEKLY)
df_week["Collection date"] = pd.to_datetime(df_week["Collection date"], errors = "coerce")

PANGO_JSON = "pango_groups_final.json"
with open(PANGO_JSON, "r") as f:
    pango_groups = json.load(f)
all_variants = list(pango_groups.keys())
chosen_variants = all_variants.copy()
y_values = df_week.drop(columns = ["Collection date"] + [col for col in all_variants if col not in chosen_variants])
totals_per_day = y_values.sum(axis = 1).replace(0, np.nan)
y_values_percentage = (y_values.T / totals_per_day).T

# Helper logit function
def logit(p):
    return np.log(np.clip(p, epsilon, 1 - epsilon) / (1 - np.clip(p, epsilon, 1 - epsilon)))

# Helper logistic function
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Select range for plotting
def load_range_dfs():
    path = f"{DATA_FOLDER}/uk.csv"
    df = pd.read_csv(path)
    range_df = [
        df[(df["Collection date"] >= "2021-12-26") & (df["Collection date"] <= "2022-04-25")],
        df[(df["Collection date"] >= "2022-05-09") & (df["Collection date"] <= "2022-07-22")],
        df[(df["Collection date"] >= "2022-05-29") & (df["Collection date"] <= "2022-07-08")],
        df[(df["Collection date"] >= "2022-09-08") & (df["Collection date"] <= "2022-11-14")],
        df[(df["Collection date"] >= "2022-08-30") & (df["Collection date"] <= "2023-01-27")],
        df[(df["Collection date"] >= "2022-09-02") & (df["Collection date"] <= "2023-04-15")],
        df[(df["Collection date"] >= "2022-10-09") & (df["Collection date"] <= "2023-05-01")]
    ]
    return range_df

# Fit linear regression on a clipped s-curve
def compute_fitness(df_window, col_prev, col_next):
    # df = df_window[["Collection date", col_prev, col_next]].copy()
    df = df_window.copy()
    df["Collection date"] = pd.to_datetime(df["Collection date"])
    idx = df.columns.get_loc(col_next)
    df["Sum1"] = df.iloc[:, idx+1:].sum(axis = 1)
    df["Sum2"] = df.iloc[:, 1:idx+1].sum(axis = 1)
    # df["scurve"] = df[col_next] / (df[col_prev] + df[col_next])
    df["scurve"] = df["Sum2"] / (df["Sum1"] + df["Sum2"])
    df["scurve"] = np.clip(df["scurve"], epsilon, 1 - epsilon)

    below_05 = df[df["scurve"] <= scurve_range[0]]
    start_idx = below_05.index.max() + 1 if not below_05.empty else df.index.min()
    above_95 = df[df["scurve"] >= scurve_range[1]]
    end_idx = above_95.index.min() - 1 if not above_95.empty else df.index.max()
    df_range = df.loc[start_idx:end_idx].copy().reset_index(drop=True)
    if df_range.empty:
        return None

    df_range["days_since_start"] = (df_range["Collection date"] - df_range["Collection date"].min()).dt.days.astype(float)
    df_range["logit"] = logit(df_range["scurve"])
    X = df_range["days_since_start"].values.reshape(-1, 1)
    y = df_range["logit"].values
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)

    return {
        "dates": df_range["Collection date"].to_numpy(),
        "X": X,
        "y": y,
        "y_pred": y_pred,
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_)
    }

# Perform bootstrap and fitness comparison
def compute_bootstrap(df_window, col_prev, col_next):
    # df = df_window[["Collection date", col_prev, col_next]].copy().reset_index(drop=True)
    df = df_window.copy()
    if df.empty:
        return None
    df["Collection date"] = pd.to_datetime(df["Collection date"])
    idx = df.columns.get_loc(col_next)
    df["Sum1"] = df.iloc[:, idx+1:].sum(axis = 1)
    df["Sum2"] = df.iloc[:, 1:idx+1].sum(axis = 1)
    # df["scurve"] = df[col_next] / (df[col_prev] + df[col_next])
    df["scurve"] = df["Sum2"] / (df["Sum1"] + df["Sum2"])

    below_05 = df[df["scurve"] < scurve_range[0]]
    if not below_05.empty:
        start_idx = below_05.index.max()
    else:
        start_idx = df.index.min()
    above_95 = df[df["scurve"] > scurve_range[1]]
    if not above_95.empty:
        end_idx = above_95.index.min()
    else:
        end_idx = df.index.max()

    start_idx = start_idx + 1
    end_idx = end_idx - 1
    if start_idx > end_idx:
        df_fit = df.iloc[0:0].copy()
    else:
        df_fit = df.loc[start_idx:end_idx].copy().reset_index(drop=True)

    if df_fit.empty:
        return {"df_fit": df_fit, "bootstrap": np.array([]), "slope": np.nan, "mean": np.nan, "std": np.nan}

    df_fit["scurve"] = np.clip(df_fit["scurve"], epsilon, 1 - epsilon)
    df_fit["logit"] = logit(df_fit["scurve"])
    df_fit["days_since_start"] = (df_fit["Collection date"] - df_fit["Collection date"].min()).dt.days.astype(float)
    X = df_fit["days_since_start"].values.reshape(-1, 1)
    y = df_fit["logit"].values
    model = LinearRegression().fit(X, y)
    slope = float(model.coef_[0])

    bootstrap_slopes = []
    if len(X) > 0:
        for _ in range(BOOTSTRAP_N):
            sample_idx = np.random.choice(len(X), size = len(X), replace=True)
            Xs = X[sample_idx]
            ys = y[sample_idx]
            m = LinearRegression().fit(Xs, ys)
            bootstrap_slopes.append(m.coef_[0])
    bootstrap_slopes = np.array(bootstrap_slopes, dtype = float)
    return {"df_fit": df_fit, "bootstrap": bootstrap_slopes, "slope": slope,
            "mean": float(np.nanmean(bootstrap_slopes)) if bootstrap_slopes.size else np.nan,
            "std": float(np.nanstd(bootstrap_slopes)) if bootstrap_slopes.size else np.nan}

# Calculate relative fitness
range_df = load_range_dfs()
left_results = {0: {}, 1: {}, 2: {}, 3: {}, 4: {}, 5: {}, 6: {}}
hist_results = {0: {}, 1: {}, 2: {}, 3: {}, 4: {}, 5: {}, 6: {}}
for s_idx in range(len(scurves)):
    df_win = range_df[s_idx].copy()
    left_res = compute_fitness(df_win, scurves[s_idx][0], scurves[s_idx][1])
    left_results[s_idx] = left_res
    hist_res = compute_bootstrap(df_win, scurves[s_idx][0], scurves[s_idx][1])
    hist_results[s_idx] = hist_res

# Plot (A1)
def plot_variants_snippet(ax, title):
    ax.stackplot(df_week["Collection date"], y_values_percentage.values.T, labels = y_values_percentage.columns.tolist(), linewidth = 0.5, colors = custom_colors[::-1])
    if title:
        ax.set_title(title, fontweight = "bold", fontsize = TITLE_FS_SMALL)
    # ax.set_xlabel("Date", fontsize = LABEL_FS)
    ax.set_ylabel("Proportion", fontsize = LABEL_FS)
    ax.set_xlim(datetime(2021, 12, 1), datetime(2023, 5, 1))
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval = 3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    # ax.text(datetime(2022, 1, 16), 0.5, "BA.1", fontsize = 20, fontweight = "bold", color = "black", rotation = 85, ha = "center", va = "center")
    # ax.text(datetime(2022, 4, 15), 0.5, "BA.2 + BD", fontsize = 20, fontweight = "bold", color = "black", rotation = 85, ha = "center", va = "center")
    # ax.text(datetime(2022, 6, 12), 0.5, "BA.2.75 + BA.3 + BA.4", fontsize = 20, fontweight = "bold", color = "black", rotation = 84, ha = "center", va = "center")
    # ax.text(datetime(2022, 8, 16), 0.5, "BA.5", fontsize = 20, fontweight = "bold", color = "black", rotation = 83, ha = "center", va = "center")
    # ax.text(datetime(2022, 10, 23), 0.5, "BB - BM", fontsize = 20, fontweight = "bold", color = "black", rotation = 80, ha = "center", va = "center")
    # ax.text(datetime(2022, 12, 8), 0.5, "BN - BZ", fontsize = 20, fontweight = "bold", color = "black", rotation = 80, ha = "center", va = "center")
    # ax.text(datetime(2023, 1, 31), 0.5, "CA - EZ", fontsize = 20, fontweight = "bold", color = "black", rotation = 80, ha = "center", va = "center")
    # ax.text(datetime(2023, 3, 26), 0.5, "XBB", fontsize = 20, fontweight = "bold", color = "black", rotation = 80, ha = "center", va = "center")
    plt.setp(ax.get_xticklabels(), rotation = 0, fontsize = TICK_FS)
    ax.tick_params(axis = "x", labelrotation = 0, labelsize = TICK_FS)
    ax.tick_params(axis = "y", labelsize = TICK_FS)
    ax.grid(alpha = 0.3)

# Plot (A2)
def plot_weekly_incidence(ax, title):
    variants_to_plot = ["Omicron BA.1", "Omicron BA.2 + BD", "Omicron BA.2.75 + BA.3 + BA.4", "Omicron BA.5", "Omicron BB - BM", "Omicron BN - BZ", "Omicron CA - EZ", "Omicron XBB"]
    df = pd.read_csv(f"{DATA_FOLDER}/uk_7d.csv")
    cols = ["Collection date"] + [v for v in variants_to_plot if v in df.columns]
    df = df[cols].copy()
    df["Collection date"] = pd.to_datetime(df["Collection date"])
    df = df.groupby("Collection date", as_index = False).sum(numeric_only = True)
    df = df.sort_values("Collection date")
    df = df[
        (df["Collection date"] >= "2021-12-01") &
        (df["Collection date"] <= "2023-05-01")
    ]
    color_map = {
        "Omicron BA.1": "#009e74",
        "Omicron BA.2 + BD": "#f0e442",
        "Omicron BA.2.75 + BA.3 + BA.4": "#0071b2",
        "Omicron BA.5": "#d55c00",
        "Omicron BB - BM": "#cc79a7",
        "Omicron BN - BZ": "#B4B4B4",
        "Omicron CA - EZ": "#F3CF80",
        "Omicron XBB": "#ABD9F4"
    }
    for v in variants_to_plot:
        if v in df.columns:
            ax.plot(
                df["Collection date"],
                df[v],
                label = v,
                color = color_map.get(v, "black"),
                linewidth = LINEWIDTH_THICK
            )
    ax.set_title(title, fontsize = TITLE_FS_SMALL, fontweight = "bold")
    # ax.set_xlabel("Date", fontsize = LABEL_FS)
    ax.set_ylabel("Cases", fontsize = LABEL_FS)
    ax.set_xlim(datetime(2021, 12, 1), datetime(2023, 5, 1))
    ax.set_ylim(0, 80000)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval = 3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.tick_params(axis = "x", labelsize = TICK_FS)
    ax.tick_params(axis = "y", labelsize = TICK_FS)
    ax.grid(alpha = 0.3)
    ax.legend(fontsize = LEGEND_FS_SMALL, loc = "upper right")

# Plot (B)
def plot_logistic_curves(ax, title = None):
    all_dates = []
    for s_idx in range(len(scurves)):
        dfw = range_df[s_idx]
        if dfw is None or dfw.empty:
            continue
        all_dates.extend(pd.to_datetime(dfw["Collection date"]).tolist())
    if not all_dates:
        return
    min_date = min(all_dates)
    max_date = max(all_dates)
    dates_plot = pd.date_range(start = min_date, end = max_date, freq = "D")

    for s_idx in range(len(scurves)):
        dfw = range_df[s_idx].copy()
        if dfw is None or dfw.empty:
            continue
        dfw["Collection date"] = pd.to_datetime(dfw["Collection date"])
        idx = dfw.columns.get_loc(scurves[s_idx][1])
        dfw["Sum1"] = dfw.iloc[:, idx+1:].sum(axis = 1)
        dfw["Sum2"] = dfw.iloc[:, 1:idx+1].sum(axis = 1)
        # sc = dfw[scurves[s_idx][1]] / (dfw[scurves[s_idx][0]] + dfw[scurves[s_idx][1]])
        sc = dfw["Sum2"] / (dfw["Sum1"] + dfw["Sum2"])
        sc = np.clip(sc, epsilon, 1 - epsilon)
        ax.scatter(dfw["Collection date"], sc, color = colors[s_idx], marker = markers[s_idx], s = 25, alpha = 0.5, label = scurves[s_idx][1].replace("Omicron ", ""))

        fit = left_results[s_idx]
        if fit is not None:
            try:
                fit_dates = fit["dates"]
                if len(fit_dates) > 0:
                    start_fit_date = pd.to_datetime(fit_dates).min()
                    days = (dates_plot - start_fit_date).days.astype(float)
                    logit_vals = fit["slope"] * days + fit["intercept"]
                    svals = sigmoid(logit_vals)
                    ax.plot(dates_plot, svals, color = colors[s_idx], linewidth = LINEWIDTH_THIN)
            except Exception:
                pass

    ax.set_xlim(datetime(2021, 12, 26), datetime(2023, 5, 1))
    ax.set_ylim(0, 1)
    # ax.set_xlabel("Date", fontsize = LABEL_FS)
    ax.set_ylabel("Proportion", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval = 3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)
        lbl.set_ha("center")
    if title:
        ax.set_title(title, fontweight = "bold", fontsize = TITLE_FS_LARGE)
    # ax.legend(fontsize = LEGEND_FS_SMALL, loc = "upper left")
    ax.grid(alpha = 0.3)

# Plot (C)
def plot_logit_transformation(ax, title):
    ax.cla()
    all_y = []
    for s_idx in range(len(scurves)):
        res = left_results[s_idx]
        if res and res["y"].size:
            all_y.append(res["y"])
    if all_y:
        y_min = min(arr.min() for arr in all_y)
        y_max = max(arr.max() for arr in all_y)
        pad = 0.12 * (y_max - y_min) if (y_max > y_min) else 1.0
        ax.set_ylim(y_min - pad, y_max + pad)
    for s_idx in range(len(scurves)):
        res = left_results[s_idx]
        if res is None:
            continue
        ax.scatter(res["dates"], res["y"], color = colors[s_idx], marker = markers[s_idx], s = 25, label = scurves[s_idx][1].replace("Omicron ", ""), zorder = 3, alpha = 0.5)
        ax.plot(res["dates"], res["y_pred"], color = colors[s_idx], linewidth = LINEWIDTH_THIN, zorder = 4)
    ax.set_title(title, fontsize = TITLE_FS_LARGE, fontweight = "bold", pad = 6)
    # ax.set_xlabel("Date", fontsize = LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    # ax.legend(fontsize = LEGEND_FS_SMALL, loc = "upper left")
    ax.grid(alpha = 0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval = 3))
    ax.set_xlim(datetime(2021, 12, 26), datetime(2023, 5, 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)
        lbl.set_ha("center")

# Plot (D)
def plot_histograms(ax, title):
    ax.cla()
    bin_min = 0.00
    bin_max = 0.12
    bin_width = 0.001
    scaling = 0.48
    bins = np.arange(bin_min, bin_max + bin_width, bin_width)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    scurves_rev = [s[1] for s in scurves][::-1]
    colors_rev = colors[::-1]
    x_positions0 = list(range(len(scurves_rev)))
    x_positions = [x * 350 - 100 for x in x_positions0]

    for plot_idx, y in enumerate(x_positions):
        plot_idx_rev = len(x_positions) - plot_idx - 1
        hist_res = hist_results[plot_idx_rev]
        bootstrap = hist_res["bootstrap"]
        fitness = hist_res["slope"]
        mean = hist_res["mean"]
        std = hist_res["std"]

        ax.plot([bin_min, bin_max], [y, y], color = "black")
        counts, _ = np.histogram(bootstrap, bins = bins, density = True)
        for count, x_val in zip(counts, bin_centers):
            ax.bar(x_val, count * scaling, width = bin_width, bottom = y, color = colors_rev[plot_idx], edgecolor = "black", alpha = 0.5, align = "center")

        line_height = 300
        ax.plot([fitness, fitness], [y, y + line_height], color = "black", linestyle = "dotted", linewidth = 2, label = "Inferred relative fitness" if plot_idx == 0 else "")
        line_y = y - 30
        ax.plot([mean - std, mean + std], [line_y, line_y], color = "black", linewidth = 2)
        ax.scatter(mean, line_y, color = "black", s = 50, zorder = 5)
        tick_height = 10
        ax.plot([mean - std, mean - std], [line_y - tick_height/2, line_y + tick_height/2], color = "black", linewidth = 2)
        ax.plot([mean + std, mean + std], [line_y - tick_height/2, line_y + tick_height/2], color = "black", linewidth = 2)

        A0, B0 = scurves[plot_idx_rev][0], scurves[plot_idx_rev][1]
        df_half = range_df[plot_idx_rev][["Collection date"] + scurves[plot_idx_rev]].copy()
        df_half["Collection date"] = pd.to_datetime(df_half["Collection date"])

        if not df_half.empty:
            df_half["scurve"] = df_half[B0] / (df_half[A0] + df_half[B0])
            low0, high0 = 0.35, 0.65
            mask0 = (df_half["scurve"] >= low0) & (df_half["scurve"] <= high0)

            if mask0.any():
                n_base_4060 = (df_half.loc[mask0, A0] + df_half.loc[mask0, B0]).astype(float).mean()
                n_base_4060 = int(round(n_base_4060))
            else:
                # fallback: closest to 50%
                idx_closest = (df_half["scurve"] - 0.5).abs().idxmin()
                n_base_4060 = int(df_half.loc[idx_closest, A0] + df_half.loc[idx_closest, B0])

            x_text = 0.002
            ax.text(x_text, line_y + 75, f"(n = {n_base_4060})", fontsize = 15, ha = "left", va = "center", color = "black")

    ax.set_title(title, fontsize = TITLE_FS_LARGE, fontweight = "bold", pad = 6)
    ax.set_yticks(x_positions)
    labels_left = ["Omicron\nBA.2 + BD", "Omicron\nBA.2.75 +\nBA.3 +\nBA.4", "Omicron\nBA.5", "Omicron\nBB - BM", "Omicron\nBN - BZ", "Omicron\nCA - EZ", "Omicron\nXBB"][::-1]
    ax.set_yticklabels(labels_left, fontsize = TICK_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS)
    ax.set_xlabel("Relatívna fitness", fontsize = LABEL_FS)
    ax.set_xlim(bin_min, bin_max)
    ax.set_ylim(-200, x_positions[-1] + 325)

    mean_line = Line2D([0], [0], color = "black", linestyle = "solid", linewidth = 2)
    tick_line = Line2D([0], [0], color = "black", marker = "|", markersize = 5, markeredgewidth = 2, linestyle = "None")
    mean_dot = Line2D([0], [0], color = "black", marker = "o", markersize = 6, linestyle = "None")
    mean_std_handle = (tick_line, mean_line, mean_dot, mean_line, tick_line)
    inferred_handle = Line2D([0], [0], color = "black", linestyle = "dotted", linewidth = 2)
    ax.legend(
        handles = [inferred_handle, mean_std_handle],
        labels = ["Odhad relatívnej fitness", "Priemer relatívnej fitness ± št. odch."],
        handler_map = {tuple: HandlerTuple(ndivide = None)},
        fontsize = LEGEND_FS_LARGE,
        loc = "upper left",
        handlelength = 5
    )
    ax.grid(True, axis = "x", linestyle = "--", alpha = 0.7)

# Final figure initialization
fig = plt.figure(figsize = FIGSIZE)
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
gs_main = fig.add_gridspec(nrows = 1, ncols = 3, width_ratios = [2, 3, 3], hspace = 0.22, wspace = 0.19)
gs_col1 = gs_main[:, 0].subgridspec(2, 1, height_ratios = [1, 1], hspace = 0.15)
ax_A1 = fig.add_subplot(gs_col1[0, 0])
ax_A2 = fig.add_subplot(gs_col1[1, 0])
gs_col2 = gs_main[:, 1].subgridspec(2, 1, height_ratios = [1, 1], hspace = 0.15)
ax_B = fig.add_subplot(gs_col2[0, 0])
ax_C = fig.add_subplot(gs_col2[1, 0])
ax_D = fig.add_subplot(gs_main[0, 2])

plt.subplots_adjust(left = 0.04, right = 0.99, top = 0.97, bottom = 0.05, hspace = 0.00, wspace = 0.00)

# Plotting functions
plot_variants_snippet(ax_A1, title = "(A1) Dynamika kategórií variantov")
plot_weekly_incidence(ax_A2, title = "(A2) Dynamika kategórií variantov (pokr.)")
plot_logistic_curves(ax_B, title = "(B) Logistický fit")
plot_logit_transformation(ax_C, title = "(C) Logit transformácia")
plot_histograms(ax_D, title = "(D) Odhad relatívnej fitness")

plt.show()