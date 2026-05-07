import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.dates as mdates
import json
import seaborn as sns
from datetime import datetime
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Libraries
sns.set_theme(style = "whitegrid")
np.random.seed(42)

# Global settings
FIGSIZE = (16, 9)
TITLE_FS = 23
LABEL_FS = 18
LABEL_FS2 = 16
TICK_FS_LEFT = 12
TICK_FS_LEFT2 = 14
TICK_FS_LEFT_CBAR = 15
TICK_FS_RIGHT = 15
LEGEND_FS = 12

DATA_FOLDER = "UK Data Final"
CSV_MONTHLY = f"{DATA_FOLDER}/uk_1m.csv"
CSV_WEEKLY = f"{DATA_FOLDER}/uk_7d.csv"
PANGO_JSON = f"pango_groups_final.json"

# Load monthly data
df_month = pd.read_csv(CSV_MONTHLY)
df_month["Year-Month"] = pd.to_datetime(df_month["Year-Month"])
df_month.set_index("Year-Month", inplace = True)
data_df_monthly = df_month.resample("ME").sum()
total_counts = data_df_monthly.sum(axis = 1)
normalized_data = data_df_monthly.div(total_counts, axis = 0)
months_index = data_df_monthly.index

# Load weekly data
df_week = pd.read_csv(CSV_WEEKLY)
df_week["Collection date"] = pd.to_datetime(df_week["Collection date"], errors = "coerce")
with open(PANGO_JSON, "r") as f:
    pango_groups = json.load(f)
all_variants = list(pango_groups.keys())
chosen_variants = all_variants.copy()
y_values = df_week.drop(columns = ["Collection date"] + [col for col in all_variants if col not in chosen_variants])
totals_per_day = y_values.sum(axis = 1)
totals_per_day = totals_per_day.replace(0, np.nan)
y_values_plot = (y_values.T / totals_per_day).T

# Load region monthly data
region_csvs = {
    "England": f"{DATA_FOLDER}/england_1m.csv",
    "Wales": f"{DATA_FOLDER}/wales_1m.csv",
    "Scotland": f"{DATA_FOLDER}/scotland_1m.csv",
    "Northern Ireland": f"{DATA_FOLDER}/northern_ireland_1m.csv"
}

total_uk = totals_per_day.sum()
props = {}
region_data = {}
region_normalized = {}
region_months_index = {}

for region, csv_file in region_csvs.items():
    df_region = pd.read_csv(csv_file)
    df_region["Year-Month"] = pd.to_datetime(df_region["Year-Month"])
    df_region.set_index("Year-Month", inplace = True)
    data_df_monthly2 = df_region.resample("ME").sum()
    total_counts2 = data_df_monthly2.sum(axis = 1)
    normalized_data2 = data_df_monthly2.div(total_counts2, axis = 0)
    region_data[region] = data_df_monthly2
    region_normalized[region] = normalized_data2
    region_months_index[region] = data_df_monthly2.index
    props[region] = total_counts2.sum() / total_uk

# Colors initialization (colorblind friendly)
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
    "#E5BCCD"   # light reddish purple
]

# Plot (A)
def plot_stacked_percent(ax):
    ax.stackplot(df_week["Collection date"], y_values_plot.values.T, labels = y_values_plot.columns.tolist(), linewidth = 0.5, colors = custom_colors[::-1])
    ax.set_title("(A) Dynamika kategórií variantov v UK", fontsize = TITLE_FS, fontweight = "bold", pad = 8)
    # ax.set_xlabel("Collection Date", fontsize = LABEL_FS)
    ax.set_ylabel("Proportion", fontsize = LABEL_FS)
    ax.set_xlim(datetime(2020, 1, 29), datetime(2024, 12, 31))
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    plt.setp(ax.get_xticklabels(), rotation = 0, fontsize = TICK_FS_RIGHT)
    ax.tick_params(axis = "x", labelrotation = 0, labelsize = TICK_FS_RIGHT)
    ax.tick_params(axis = "y", labelsize = TICK_FS_RIGHT)
    handles, labels = ax.get_legend_handles_labels()
    # ax.legend(reversed(handles), reversed(labels), loc = "upper left", fontsize = LEGEND_FS, ncol = 1)
    ax.grid(alpha = 0.18)

# Plot (B)
def plot_stacked_counts(ax):
    ax.stackplot(df_week["Collection date"], y_values.values.T, labels = y_values.columns.tolist(), linewidth = 0.5, colors = custom_colors[::-1])
    ax.set_title("(B) Incidencia kategórií variantov v UK", fontsize = TITLE_FS, fontweight = "bold", pad = 8)
    # ax.set_xlabel("Collection Date", fontsize = LABEL_FS)
    ax.set_ylabel("Count", fontsize = LABEL_FS)
    ax.set_xlim(datetime(2020, 1, 29), datetime(2024, 12, 31))
    ax.set_ylim(0, 80000)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    plt.setp(ax.get_xticklabels(), rotation = 0, fontsize = TICK_FS_RIGHT)
    ax.tick_params(axis = "x", labelrotation = 0, labelsize = TICK_FS_RIGHT)
    ax.tick_params(axis = "y", labelsize = TICK_FS_RIGHT)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(reversed(handles), reversed(labels), loc = "upper left", fontsize = LEGEND_FS, ncol = 1)
    ax.grid(alpha = 0.18)

# Plot (C)
def plot_heatmap_relative(ax):
    cmap = mpl.colors.LinearSegmentedColormap.from_list("black_white", ["white", "black"])
    cax = ax.imshow(normalized_data.T, aspect = "auto", cmap = cmap, interpolation = "nearest")

    years = months_index.year.values
    year_start_positions = [i for i in range(1, len(years)) if years[i] != years[i-1]]
    year_middle_positions = []
    year_labels = []

    for y in np.unique(years):
        indices = np.where(years == y)[0]
        middle = int((indices[0] + indices[-1]) / 2)
        year_middle_positions.append(middle)
        year_labels.append(str(y))

    ax.set_xticks(year_middle_positions)
    ax.set_xticklabels(year_labels, fontsize = TICK_FS_RIGHT)
    for xpos in year_start_positions:
        ax.axvline(x = xpos - 0.5, color = "lightgray", linewidth = 0.3)
    ax.set_yticks([])

    n_variants = normalized_data.shape[1]
    for r in range(1, n_variants):
        ax.axhline(y = r - 0.5, color = "lightgray", linewidth = 0.3)

    cbar = ax.figure.colorbar(cax, ax = ax, pad = 0.02, location = "left")
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.tick_params(labelsize = TICK_FS_LEFT_CBAR)
    ax.set_title("UK (100%)", fontsize = LABEL_FS2, fontweight = "bold", pad = 6)
    ax.grid(False)

# Plot (C)
def plot_heatmap_absolute(ax):
    # cmap_norm = mpl.colors.LogNorm(vmin = 1, vmax = data_df_monthly.max().max())
    cmap_norm = mpl.colors.LogNorm(vmin = 1, vmax = 1e7)
    cax = ax.imshow(data_df_monthly.T, aspect = "auto", cmap = "Greens", interpolation = "nearest", norm = cmap_norm)

    years = months_index.year.values
    year_start_positions = [
        i for i in range(1, len(years)) if years[i] != years[i-1]
    ]
    year_middle_positions = []
    year_labels = []

    for y in np.unique(years):
        indices = np.where(years == y)[0]
        middle = int((indices[0] + indices[-1]) / 2)
        year_middle_positions.append(middle)
        year_labels.append(str(y))

    ax.set_xticks(year_middle_positions)
    ax.set_xticklabels(year_labels, fontsize = TICK_FS_RIGHT)
    for xpos in year_start_positions:
        ax.axvline(x = xpos - 0.5, color = "lightgray", linewidth = 0.3)

    ax.set_yticks([])
    ax.set_yticks(range(len(data_df_monthly.columns)))
    ax.set_yticklabels(data_df_monthly.columns, fontsize = TICK_FS_LEFT)

    n_variants = normalized_data.shape[1]
    for r in range(1, n_variants):
        ax.axhline(y = r - 0.5, color = "lightgray", linewidth = 0.3)

    cbar = ax.figure.colorbar(cax, ax = ax, pad = 0.02)
    cbar.ax.tick_params(labelsize = TICK_FS_LEFT_CBAR)
    ax.set_title("UK (100%)", fontsize = LABEL_FS2, fontweight = "bold", pad = 6)
    ax.grid(False)

# Final figure initialization
fig = plt.figure(figsize = FIGSIZE)
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
gs_main = fig.add_gridspec(2, 2, height_ratios = [1, 1], width_ratios = [1, 1], hspace = 0.22, wspace = 0.11)
ax_B = fig.add_subplot(gs_main[0, 0])
ax_D = fig.add_subplot(gs_main[0, 1])
gs_bottom_left = gs_main[1, 0].subgridspec(1, 2, width_ratios = [1, 1], wspace = 0.06)
ax_A = fig.add_subplot(gs_bottom_left[0, 0])
ax_C = fig.add_subplot(gs_bottom_left[0, 1])
gs_bottom_right = gs_main[1, 1].subgridspec(1, 4, wspace = 0.06)
regions = ["England", "Wales", "Scotland", "Northern Ireland"]
ax_region = {region: fig.add_subplot(gs_bottom_right[0, i]) for i, region in enumerate(regions)}

plot_stacked_percent(ax_B)
plot_stacked_counts(ax_D)
plot_heatmap_relative(ax_C)
plot_heatmap_absolute(ax_A)

# Plot (D)
variant_totals = y_values.sum(axis = 0)
grand_total = variant_totals.sum() or 1.0
variant_percent = 100.0 * variant_totals / grand_total
variants_ordered = list(y_values.columns)
variants_ordered = variants_ordered[::-1]
colors_for_bars = (custom_colors[::-1] * ((len(variants_ordered) // len(custom_colors)) + 1))[:len(variants_ordered)]
colors_for_bars = colors_for_bars[::-1]

# Inset for plot (B)
ax_E = inset_axes(ax_D, width = "50%", height = "70%", loc = "upper right", borderpad = 1.0)

x = np.arange(len(variants_ordered))
vals = variant_percent[variants_ordered].values
ax_E.bar(x, vals, color = colors_for_bars, edgecolor = "none")

for xi, v in zip(x, vals):
    ax_E.text(xi, v + (max(vals) * 0.015), f"{v:.1f}%", ha = "center", va = "bottom", fontsize = 10)

ax_E.set_xticks([])
ax_E.set_yticks([])
ax_E.patch.set_facecolor("white")
ax_E.patch.set_edgecolor("lightgray")
ax_E.patch.set_linewidth(1.1)
for spine in ["top", "right", "bottom", "left"]:
    ax_E.spines[spine].set_visible(False)
ax_E.text(0.5, 0.95, "Celková proporcia variantov", transform = ax_E.transAxes, ha = "center", va = "center", fontsize = 15, fontweight = "bold")
ax_E.set_xlim(-0.5, len(variants_ordered) - 0.5)
ax_E.set_ylim(0, 40)
ax_E.margins(x = 0.01)

# General plot settings
for region, ax in ax_region.items():
    cmap = mpl.colors.LinearSegmentedColormap.from_list("black_white", ["white", "black"])
    cax = ax.imshow(region_normalized[region].T, aspect = "auto", cmap = cmap, interpolation = "nearest")
    
    years = months_index.year.values
    year_start_positions = [i for i in range(1, len(years)) if years[i] != years[i-1]]
    year_middle_positions = []
    year_labels = []

    for y in np.unique(years):
        indices = np.where(years == y)[0]
        middle = int((indices[0] + indices[-1]) / 2)
        year_middle_positions.append(middle)
        year_labels.append(str(y))

    ax.set_xticks(year_middle_positions)
    ax.set_xticklabels(year_labels, fontsize = TICK_FS_LEFT2)
    for xpos in year_start_positions:
        ax.axvline(x = xpos - 0.5, color = "lightgray", linewidth = 0.3)

    ax.set_yticks([])
    
    n_variants = region_normalized[region].shape[1]
    for r in range(1, n_variants):
        ax.axhline(y = r - 0.5, color = "lightgray", linewidth = 0.3)

    ax.set_title(region + f" ({props[region]*100:.2f}%)", fontsize = LABEL_FS2, fontweight = "bold", pad = 6)
    ax.grid(False)

fig.text(0.31, 0.48, "(C) Teplotná mapa kategórií variantov (UK)", fontsize = TITLE_FS, fontweight = "bold", ha = "center")
fig.text(0.785, 0.48, "(D) Teplotná mapa kategórií variantov (Regióny)", fontsize = TITLE_FS, fontweight = "bold", ha = "center")

for ax in [ax_A, ax_C]:
    ax.title.set_fontsize(LABEL_FS2)
    ax.xaxis.label.set_size(LABEL_FS)
    ax.yaxis.label.set_size(LABEL_FS)
    ax.tick_params(axis = "x", labelsize = TICK_FS_RIGHT)
    ax.tick_params(axis = "y", labelsize = TICK_FS_LEFT)

for ax in [ax_B, ax_D]:
    ax.title.set_fontsize(TITLE_FS)
    ax.xaxis.label.set_size(LABEL_FS)
    ax.yaxis.label.set_size(LABEL_FS)
    ax.tick_params(axis = "both", labelsize = TICK_FS_RIGHT)

plt.subplots_adjust(left = 0.10, right = 0.9975, top = 0.97, bottom = 0.025, hspace = 0.18, wspace = 0.03)
plt.show()