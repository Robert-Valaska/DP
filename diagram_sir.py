import matplotlib.pyplot as plt
import networkx as nx

# --------------------------------------------------
# 1. SIR
# --------------------------------------------------

G = nx.DiGraph()
G.add_edge("S", r"$I_A$", label = r"$\frac{\beta_A}{N} I_A S$")
G.add_edge("S", r"$I_B$", label = r"$\frac{\beta_B}{N} I_B S$")
G.add_edge(r"$I_A$", "R", label = r"$\gamma_A I_A$")
G.add_edge(r"$I_B$", "R", label = r"$\gamma_B I_B$")

pos = {
    "S": (0, 0),
    r"$I_A$": (1, 1),
    r"$I_B$": (1, -1),
    "R": (2, 0)
}

plt.figure(figsize = (16, 9))

nx.draw_networkx_nodes(G, pos, node_color = "white", edgecolors = "black", linewidths = 5, node_size = 15000)
nx.draw_networkx_labels(G, pos, font_size = 60)
nx.draw_networkx_edges(G, pos, arrowstyle = "-|>", arrowsize = 50, width = 5, min_source_margin = 61, min_target_margin = 61, edge_color = "gray")
edge_labels = nx.get_edge_attributes(G, "label")
nx.draw_networkx_edge_labels(G, pos, edge_labels = edge_labels, font_size = 40, label_pos = 0.5, rotate = False, bbox = dict(boxstyle = "round, pad = 0.2", facecolor = "white", edgecolor = "black", linewidth = 1))

plt.axis("off")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 2. SIR (waning immunity)
# --------------------------------------------------

G = nx.DiGraph()
G.add_edge("S", r"$I_A$", label = r"$\frac{\beta_A}{N} I_A S$")
G.add_edge("S", r"$I_B$", label = r"$\frac{\beta_B}{N} I_B S$")
G.add_edge(r"$I_A$", "R", label = r"$\gamma_A I_A$")
G.add_edge(r"$I_B$", "R", label = r"$\gamma_B I_B$")
G.add_edge("R", "S", label = r"$\omega R$")

pos = {
    "S": (0, 0),
    r"$I_A$": (1, 1),
    r"$I_B$": (1, -1),
    "R": (2, 0)
}

plt.figure(figsize = (16, 9))

nx.draw_networkx_nodes(G, pos, node_color = "white", edgecolors = "black", linewidths = 5, node_size = 15000)
nx.draw_networkx_labels(G, pos, font_size = 60)
nx.draw_networkx_edges(G, pos, arrowstyle = "-|>", arrowsize = 50, width = 5, min_source_margin = 61, min_target_margin = 61, edge_color = "gray")
edge_labels = nx.get_edge_attributes(G, "label")
nx.draw_networkx_edge_labels(G, pos, edge_labels = edge_labels, font_size = 40, label_pos = 0.5, rotate = False, bbox = dict(boxstyle = "round, pad = 0.2", facecolor = "white", edgecolor = "black", linewidth = 1))

plt.axis("off")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 3. SIR (no cross-immunity)
# --------------------------------------------------

G = nx.DiGraph()
G.add_edge("S", r"$I_A$", label = r"$\frac{\beta_A}{N} (I_A + I_{AB}) S$")
G.add_edge("S", r"$I_B$", label = r"$\frac{\beta_B}{N} (I_B + I_{BA}) S$")
G.add_edge(r"$I_A$", r"$R_A$", label = r"$\gamma_A I_A$")
G.add_edge(r"$I_B$", r"$R_B$", label = r"$\gamma_B I_B$")
G.add_edge(r"$R_A$", r"$I_{BA}$", label = r"$\frac{\beta_B}{N} (I_B + I_{BA}) R_A$")
G.add_edge(r"$R_B$", r"$I_{AB}$", label = r"$\frac{\beta_A}{N} (I_A + I_{AB}) R_B$")
G.add_edge(r"$I_{BA}$", r"$R_{AB}$", label = r"$\gamma_A I_{AB}$")
G.add_edge(r"$I_{AB}$", r"$R_{AB}$", label = r"$\gamma_B I_{BA}$")

pos = {
    "S": (0, 0),
    r"$I_A$": (1, 1),
    r"$I_B$": (1, -1),
    r"$R_A$": (4, 1),
    r"$R_B$": (4, -1),
    r"$I_{BA}$": (7, 1),
    r"$I_{AB}$": (7, -1),
    r"$R_{AB}$": (8, 0)
}

plt.figure(figsize = (16, 9))

nx.draw_networkx_nodes(G, pos, node_color = "white", edgecolors = "black", linewidths = 5, node_size = 15000)
nx.draw_networkx_labels(G, pos, font_size = 60)
nx.draw_networkx_edges(G, pos, arrowstyle = "-|>", arrowsize = 50, width = 5, min_source_margin = 61, min_target_margin = 61, edge_color = "gray")
edge_labels = nx.get_edge_attributes(G, "label")
nx.draw_networkx_edge_labels(G, pos, edge_labels = edge_labels, font_size = 40, label_pos = 0.5, rotate = False, bbox = dict(boxstyle = "round, pad = 0.2", facecolor = "white", edgecolor = "black", linewidth = 1))

plt.axis("off")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 4. SIR (variable cross-immunity)
# --------------------------------------------------

G = nx.DiGraph()
G.add_edge("S", r"$I_A$", label = r"$\frac{\beta_A}{N} (I_A + I_{AB}) S$")
G.add_edge("S", r"$I_B$", label = r"$\frac{\beta_B}{N} (I_B + I_{BA}) S$")
G.add_edge(r"$I_A$", r"$R_A$", label = r"$\gamma_A I_A$")
G.add_edge(r"$I_B$", r"$R_B$", label = r"$\gamma_B I_B$")
G.add_edge(r"$R_A$", r"$I_{BA}$", label = r"$\chi_{BA} \frac{\beta_B}{N} (I_B + I_{BA}) R_A$")
G.add_edge(r"$R_B$", r"$I_{AB}$", label = r"$\chi_{AB} \frac{\beta_A}{N} (I_A + I_{AB}) R_B$")
G.add_edge(r"$I_{BA}$", r"$R_{AB}$", label = r"$\gamma_A I_{AB}$")
G.add_edge(r"$I_{AB}$", r"$R_{AB}$", label = r"$\gamma_B I_{BA}$")
G.add_edge(r"$R_{AB}$", r"$R_A$", label = r"$\omega_B R_{AB}$")
G.add_edge(r"$R_{AB}$", r"$R_B$", label = r"$\omega_A R_{AB}$")
G.add_edge(r"$R_A$", "S", label = r"$\omega_A R_A$")
G.add_edge(r"$R_B$", "S", label = r"$\omega_B R_B$")

pos = {
    "S": (0, 0),
    r"$I_A$": (1, 1),
    r"$I_B$": (1, -1),
    r"$R_A$": (4, 1),
    r"$R_B$": (4, -1),
    r"$I_{BA}$": (7, 1),
    r"$I_{AB}$": (7, -1),
    r"$R_{AB}$": (8, 0)
}

plt.figure(figsize = (16, 9))

nx.draw_networkx_nodes(G, pos, node_color = "white", edgecolors = "black", linewidths = 5, node_size = 15000)
nx.draw_networkx_labels(G, pos, font_size = 60)
nx.draw_networkx_edges(G, pos, arrowstyle = "-|>", arrowsize = 50, width = 5, min_source_margin = 61, min_target_margin = 61, edge_color = "gray")
edge_labels = nx.get_edge_attributes(G, "label")
nx.draw_networkx_edge_labels(G, pos, edge_labels = edge_labels, font_size = 40, label_pos = 0.5, rotate = False, bbox = dict(boxstyle = "round, pad = 0.2", facecolor = "white", edgecolor = "black", linewidth = 1))

plt.axis("off")
plt.tight_layout()
plt.show()