import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from collections import defaultdict

# Global settings
sns.set_theme(style = "whitegrid")
epsilon = 1e-9

FIGSIZE = (16, 9)
TITLE_FS = 23
LABEL_FS = 18
TEXT_FS = 20
TICK_FS = 15
LEGEND_FS = 20

colors = ["black", "red", "darkred", "lightgreen", "green"]
linewidths = [8, 4, 4, 4, 4]

# Parameters
rA_vals = [1, 1, 1, 1, 1]
rB_vals = [1.1, 1.05, 1.2, 1.1, 1.1]
t_A_start_vals = [25, 25, 25, 25, 25]
t_B_start_vals = [25, 25, 25, 50, 0]

# Lists
days_list = []
s_curve_list = []
s_curve_logit_list = []
relative_fitness_list = []

# Main loop
for i in range(len(rA_vals)):
    nA = [9900]
    nB = [100]
    t = 0
    while nB[-1] / (nA[-1] + nB[-1]) < 0.99:
        if t >= t_A_start_vals[i]:
            nA.append(nA[-1] * rA_vals[i])
        else:
            nA.insert(0, 0)
        if t >= t_B_start_vals[i]:
            nB.append(nB[-1] * rB_vals[i])
        else:
            nB.insert(0, 0)
        t += 1
    T = len(nA)
    days = np.arange(0, T)
    nA = np.array(nA, dtype = int)
    nB = np.array(nB, dtype = int)

    # Relative fitness calculation
    s_curve = nB / (nA + nB)
    s_curve_safe = np.clip(s_curve, epsilon, 1 - epsilon)
    s_curve_logit = np.log(s_curve_safe / (1 - s_curve_safe))
    relative_fitness = LinearRegression().fit(days[max(t_A_start_vals[i], t_B_start_vals[i]):].reshape(-1, 1), s_curve_logit[max(t_A_start_vals[i], t_B_start_vals[i]):]).coef_[0]
    print("Relative fitness:", relative_fitness)

    days_list.append(days)
    s_curve_clean = np.where((s_curve_safe <= epsilon) | (s_curve_safe >= 1 - epsilon), np.nan, s_curve_safe)
    s_curve_logit_clean = np.where((s_curve_safe <= epsilon) | (s_curve_safe >= 1 - epsilon), np.nan, s_curve_logit)
    s_curve_list.append(s_curve_clean)
    s_curve_logit_list.append(s_curve_logit_clean)
    relative_fitness_list.append(relative_fitness)

# Final figure
fig = plt.figure(figsize = FIGSIZE)
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
gs_main = fig.add_gridspec(nrows = 2, ncols = 1, height_ratios = [5, 1], hspace = 0.20, wspace = 0.12)
ax_AB = gs_main[0, 0].subgridspec(1, 2, width_ratios = [1, 1], wspace = 0.10)
ax_A = fig.add_subplot(ax_AB[0, 0])
ax_B = fig.add_subplot(ax_AB[0, 1])
ax_C = fig.add_subplot(gs_main[1, 0])

plt.subplots_adjust(left = 0.03, right = 0.99, top = 0.97, bottom = 0.015)

# Visualisation
for i in range(len(days_list)):
    ax_A.plot(days_list[i] - 25, s_curve_list[i], linewidth = linewidths[i], linestyle = "-", color = colors[i], label = "".join([rf"$r_A$ = {rA_vals[i]:<10.2f}", rf"$r_B$ = {rB_vals[i]:<10.2f}", rf"$t_B - t_A$ = {(t_B_start_vals[i] - t_A_start_vals[i])}"]))
ax_A.annotate("", xytext = (42, 0.4), xy = (23.5, 0.4), arrowprops = dict(arrowstyle = "->", linewidth = 2, color = "darkred", mutation_scale = 20))
ax_A.annotate("", xytext = (45.5, 0.4), xy = (84.5, 0.4), arrowprops = dict(arrowstyle = "->", linewidth = 2, color = "red", mutation_scale = 20))
ax_A.annotate("", xytext = (60.5, 0.8), xy = (38.5, 0.8), arrowprops = dict(arrowstyle = "->", linewidth = 2, color = "green", mutation_scale = 20))
ax_A.annotate("", xytext = (64.5, 0.8), xy = (86.5, 0.8), arrowprops = dict(arrowstyle = "->", linewidth = 2, color = "lightgreen", mutation_scale = 20))
ax_A.text(33, 0.41, "+", fontsize = 40, color = "darkred", ha = "center", va = "bottom")
ax_A.text(33, 0.39, r"$r_B$", fontsize = 25, color = "darkred", ha = "center", va = "top")
ax_A.text(57, 0.41, "-", fontsize = 40, color = "red", ha = "center", va = "bottom")
ax_A.text(57, 0.39, r"$r_B$", fontsize = 25, color = "red", ha = "center", va = "top")
ax_A.text(50, 0.81, "-", fontsize = 40, color = "green", ha = "center", va = "bottom")
ax_A.text(50, 0.79, r"$t_B - t_A$", fontsize = 25, color = "green", ha = "center", va = "top")
ax_A.text(75, 0.81, "+", fontsize = 40, color = "lightgreen", ha = "center", va = "bottom")
ax_A.text(75, 0.79, r"$t_B - t_A$", fontsize = 25, color = "lightgreen", ha = "center", va = "top")
ax_A.set_title("(A) Logistické krivky", fontsize = TITLE_FS, fontweight = "bold")
ax_A.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
ax_A.set_ylabel("Proporcia", fontsize = LABEL_FS)
ax_A.tick_params(axis = "both", labelsize = TICK_FS)
ax_A.set_xlim(0, max([len(x) - 1 for x in days_list]) - 25)
ax_A.set_ylim(0, 1)
ax_A.legend(fontsize = LEGEND_FS, loc = "lower right")
ax_A.grid(True, alpha = 0.3)

for i in range(len(days_list)):
    ax_B.plot(days_list[i] - 25, s_curve_logit_list[i], linewidth = linewidths[i], linestyle = "-", color = colors[i], label = "".join([rf"$r_A$ = {rA_vals[i]:<10.2f}", rf"$r_B$ = {rB_vals[i]:<10.2f}", rf"$t_B - t_A$ = {(t_B_start_vals[i] - t_A_start_vals[i])}"]))
ax_B.set_title("(B) Logit transformácia", fontsize = TITLE_FS, fontweight = "bold")
ax_B.set_xlabel(r"Počet dní od začiatku ($t$)", fontsize = LABEL_FS)
ax_B.tick_params(axis = "both", labelsize = TICK_FS)
ax_B.set_xlim(0, max([len(x) - 1 for x in days_list]) - 25)
ax_B.legend(fontsize = LEGEND_FS, loc = "lower right")
ax_B.grid(True, alpha = 0.3)

ax_C.set_title("(C) Odhad relatívnej fitness", fontsize = TITLE_FS, fontweight = "bold")
ax_C.set_yticks([])
ax_C.set_xticks([])
for spine in ax_C.spines.values():
    spine.set_visible(False)
xmin, xmax = 0, 0.25
ax_C.set_xlim(xmin - 0.001, xmax + 0.001)
ax_C.set_ylim(-0.03, 0.1)
y_line = 0
xticks = np.linspace(0, 0.25, 6)

for xt in xticks:
    ax_C.plot([xt, xt], [y_line - 0.02, y_line + 0.02], color = "black", linewidth = 2)
    ax_C.text(xt, y_line - 0.03, f"{xt:.2f}", ha = "center", va = "top", fontsize = TICK_FS, color = "black")
ax_C.plot([xmin, xmax], [y_line, y_line], color = "black", linewidth = 5)

groups = defaultdict(list)
for i, rf in enumerate(relative_fitness_list):
    key = round(rf, 4)
    groups[key].append(i)
tick_height = 0.04
base_offset = tick_height / 2 + 0.01
stack_spacing = 0.02

for key, indices in groups.items():
    for j, i in enumerate(indices):
        rf = relative_fitness_list[i]
        color = colors[i]
        ax_C.plot([rf, rf], [y_line - tick_height / 2, y_line + tick_height / 2], color = color ,linewidth = 10, solid_capstyle="round", zorder = 3)
        y_text = y_line + base_offset + j * stack_spacing
        ax_C.text(rf, y_text, f"{rf:.6f}", ha = "center", va = "bottom", fontsize = TEXT_FS, fontweight = "bold", color = color)
ax_C.grid(True, axis = "x", alpha = 0.3)

plt.show()