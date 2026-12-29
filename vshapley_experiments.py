#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Computational experiments for
"The v-Shapley edge centrality: properties, characterisations and estimation"
(Adell, Molina and Tejada).

Estimates, with Algorithm 1 of the paper (permutation sampling + union-find),
the v-Shapley edge centrality for the message and attachment games, together
with their intermediation (INT) and connection (CON = total - INT) parts.

Experiments
  1. Accuracy: error against M, compared with the Hoeffding bound.
     a) 15 small networks (ER, BA, WS; 16-20 nodes) with exact values obtained
        by enumerating the 2^|E| subsets of edges.
     b) Random trees with 100, 1000 and 10000 nodes with exact values given by
        the closed forms of Section 3.1 (and the one for intermediation).
  2. Computing time per permutation against |E| (ER, BA, WS, mean degree 6),
     with and without early stopping.
  3. Stability of the ranking: Kendall's tau between 4 estimates with M*
     permutations and a reference with many permutations (ER, BA, WS, mean
     degree 4 and 10, 200 nodes).
  4. Share of the total centrality due to intermediation, by topology.

Usage
  python vshapley_experiments.py --out results              # everything
  python vshapley_experiments.py --out results --exp 1 4    # experiments 1 and 4 only
  python vshapley_experiments.py --out test --quick         # quick test
  python vshapley_experiments.py --out results --M-star 1000

Requirements: numpy, networkx (>= 3.0), scipy, pandas, matplotlib.
Strongly recommended: numba (pip install numba). Without numba the code works,
but it is roughly 50-100 times slower and the large experiments are not
practical.
"""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import kendalltau, kruskal, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

try:
    from numba import njit
    NUMBA = True
except ImportError:  # without numba: the same functions in pure Python
    NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# Order of the measures in all arrays (rows):
MEASURES = ["msg", "msg_INT", "msg_CON", "att", "att_INT", "att_CON"]
MEASURE_LABEL = {
    "msg": "Message", "msg_INT": "Message, intermediation",
    "msg_CON": "Message, connection", "att": "Attachment",
    "att_INT": "Attachment, intermediation", "att_CON": "Attachment, connection",
}


# =============================================================================
# 0. Original code (pure Python reference)
# =============================================================================

class UnionFind:
    def __init__(self, n):  # initially, each node is its own component
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])  # path compression
        return self.parent[i]

    def union(self, i, j):
        root_i, root_j = self.find(i), self.find(j)
        if root_i != root_j:
            if self.size[root_i] < self.size[root_j]:  # union by size
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.size[root_i] += self.size[root_j]
            self.size[root_j] = 0
            return True
        return False


def edge_shapley_python(Gamma, num_sim, s=42):
    """Original version (pure Python). Returns
    ((msg, msg_INT), (att, att_INT)) as dictionaries keyed by edge."""
    edges = [(u, v) for u, v in Gamma.edges() if u != v]
    n = Gamma.number_of_nodes()
    node_map = {node: idx for idx, node in enumerate(Gamma.nodes())}
    sh_msg = {e: 0.0 for e in edges}
    sh_msg_int = {e: 0.0 for e in edges}
    sh_att = {e: 0.0 for e in edges}
    sh_att_int = {e: 0.0 for e in edges}
    indexed = [(node_map[u], node_map[v], (u, v)) for u, v in edges]
    for t in range(num_sim):
        random.seed(s + t)
        random.shuffle(indexed)
        uf = UnionFind(n)
        for u, v, e in indexed:
            ru, rv = uf.find(u), uf.find(v)
            if ru != rv:
                n1, n2 = uf.size[ru], uf.size[rv]
                sh_msg[e] += 2 * n1 * n2
                sh_att[e] += 2
                uf.union(u, v)
                if n1 > 1 and n2 > 1:
                    sh_msg_int[e] += 2 * (n1 - 1) * (n2 - 1)
                    sh_att_int[e] += 2
    for e in edges:
        sh_msg[e] /= num_sim
        sh_msg_int[e] /= num_sim
        sh_att[e] /= num_sim
        sh_att_int[e] /= num_sim
    return (sh_msg, sh_msg_int), (sh_att, sh_att_int)


# =============================================================================
# 1. Fast core (Algorithm 1 of the paper), compiled with numba if available
# =============================================================================

@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:          # path compression
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def _run_permutations(us, vs, n, M, seed, early_stop, target_unions, checkpoints):
    """Samples M permutations of the edges and returns, for each M in
    `checkpoints` (sorted), the running mean of the marginal contributions:
    array (len(checkpoints), 4, m) with rows
    0 = msg, 1 = msg_INT, 2 = att, 3 = att_INT."""
    m = us.shape[0]
    np.random.seed(seed)
    acc = np.zeros((4, m))
    out = np.zeros((checkpoints.shape[0], 4, m))
    parent = np.empty(n, np.int64)
    size = np.empty(n, np.int64)
    c = 0
    for t in range(1, M + 1):
        for k in range(n):
            parent[k] = k
            size[k] = 1
        perm = np.random.permutation(m)
        unions = 0
        for idx in range(m):
            e = perm[idx]
            ru = _find(parent, us[e])
            rv = _find(parent, vs[e])
            if ru != rv:
                a = size[ru]
                b = size[rv]
                acc[0, e] += 2.0 * a * b                   # Lemma 5(b)
                acc[2, e] += 2.0                           # Lemma 5(a)
                if a > 1 and b > 1:
                    acc[1, e] += 2.0 * (a - 1) * (b - 1)
                    acc[3, e] += 2.0
                if a < b:                                  # union by size
                    tmp = ru
                    ru = rv
                    rv = tmp
                parent[rv] = ru
                size[ru] += size[rv]
                unions += 1
                if early_stop and unions == target_unions:
                    break                                  # early stopping
        while c < checkpoints.shape[0] and checkpoints[c] == t:
            for r in range(4):
                for e in range(m):
                    out[c, r, e] = acc[r, e] / t
            c += 1
    return out


class EdgeGraph:
    """Graph with nodes and edges indexed 0..n-1 / 0..m-1."""

    def __init__(self, G):
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        self.G = G
        self.nodes = list(G.nodes())
        self.node_index = {v: i for i, v in enumerate(self.nodes)}
        self.edges = [(u, v) for u, v in G.edges()]
        self.us = np.array([self.node_index[u] for u, _ in self.edges], np.int64)
        self.vs = np.array([self.node_index[v] for _, v in self.edges], np.int64)
        self.n = G.number_of_nodes()
        self.m = len(self.edges)
        self.n_components = nx.number_connected_components(G)
        self.target_unions = self.n - self.n_components

    def edge_pos(self):
        return {frozenset(e): k for k, e in enumerate(self.edges)}


def _six_rows(arr4):
    """(…, 4, m) -> (…, 6, m), adding CON = total - INT."""
    msg, msg_int, att, att_int = (arr4[..., i, :] for i in range(4))
    return np.stack([msg, msg_int, msg - msg_int, att, att_int, att - att_int], axis=-2)


def estimate(eg, M, seed, early_stop=True, checkpoints=None):
    """Estimates (len(checkpoints), 6, m) for each M in checkpoints."""
    if checkpoints is None:
        checkpoints = [M]
    cps = np.array(sorted(checkpoints), np.int64)
    out = _run_permutations(eg.us, eg.vs, eg.n, int(cps[-1]), int(seed),
                            bool(early_stop), int(eg.target_unions), cps)
    return _six_rows(out)


# =============================================================================
# 2. Exact values
# =============================================================================

def exact_enumeration(eg, max_edges=21):
    """Exact values by enumeration of the 2^m subsets of edges
    (vectorised with numpy). Returns an array (6, m)."""
    m, n = eg.m, eg.n
    if m > max_edges:
        raise ValueError(f"{m} edges: too many to enumerate (max. {max_edges})")
    S = 1 << m
    masks = np.arange(S, dtype=np.int64)
    bits = [((masks >> k) & 1).astype(bool) for k in range(m)]
    labels = np.tile(np.arange(n, dtype=np.int8 if n < 127 else np.int16), (S, 1))
    changed = True
    while changed:                       # propagation of the minimum label
        changed = False
        for k in range(m):
            u, v = eg.us[k], eg.vs[k]
            sel = bits[k]
            lu, lv = labels[sel, u], labels[sel, v]
            if np.any(lu != lv):
                changed = True
                mn = np.minimum(lu, lv)
                labels[sel, u] = mn
                labels[sel, v] = mn
    sizes = np.empty((S, n), np.int16)
    for i in range(n):
        sizes[:, i] = (labels == labels[:, i:i + 1]).sum(axis=1)
    card = np.zeros(S, np.int64)
    for k in range(m):
        card += bits[k]
    W = np.array([math.exp(math.lgamma(k + 1) + math.lgamma(m - k) - math.lgamma(m + 1))
                  for k in range(m)])
    res = np.zeros((4, m))
    for k in range(m):
        u, v = eg.us[k], eg.vs[k]
        absent = ~bits[k]
        join = labels[absent, u] != labels[absent, v]
        a = sizes[absent, u].astype(np.float64)
        b = sizes[absent, v].astype(np.float64)
        w = W[card[absent]] * join
        res[0, k] = np.sum(w * 2 * a * b)
        res[1, k] = np.sum(w * 2 * (a - 1) * (b - 1))
        res[2, k] = np.sum(w * 2)
        res[3, k] = np.sum(w * 2 * ((a > 1) & (b > 1)))
    return _six_rows(res)


def exact_tree(eg):
    """Exact values on a tree (Section 3.1 and the intermediation lemma):
      msg_e     = sum_{i,j: e on the path} 2/d(i,j)
      msg_INT_e = the same sum without the pairs containing an endpoint of e
      att_e     = 2
      att_INT_e = 2 [1 - 1/(a+1) - 1/(b+1) + 1/(a+b+1)],
    where a, b = number of edges other than e incident to each endpoint.
    Uses histograms of distances on both sides of each edge (O(n·diameter))."""
    G = eg.G
    if not nx.is_tree(G):
        raise ValueError("The graph is not a tree")
    n = eg.n
    idx = eg.node_index
    adj = [[] for _ in range(n)]
    for u, v in eg.edges:
        adj[idx[u]].append(idx[v])
        adj[idx[v]].append(idx[u])
    root = 0
    parent = np.full(n, -1)
    order = [root]
    parent[root] = root
    for x in order:                                  # BFS
        for y in adj[x]:
            if parent[y] == -1:
                parent[y] = x
                order.append(y)
    children = [[] for _ in range(n)]
    for x in order[1:]:
        children[parent[x]].append(x)

    down = [None] * n          # distances from x to its subtree
    for x in reversed(order):
        h = np.zeros(1)
        h[0] = 1.0
        for c in children[x]:
            hc = down[c]
            if len(hc) + 1 > len(h):
                h = np.pad(h, (0, len(hc) + 1 - len(h)))
            h[1:len(hc) + 1] += hc
        down[x] = h
    full = [None] * n          # distances from x to all nodes
    up = [None] * n            # distances from parent(x) to the nodes outside subtree(x)
    full[root] = down[root]
    for x in order[1:]:
        p = parent[x]
        u = full[p].copy()
        u[1:len(down[x]) + 1] -= down[x]
        nz = np.nonzero(u)[0]
        u = u[:nz[-1] + 1]
        up[x] = u
        f = np.zeros(max(len(down[x]), len(u) + 1))
        f[:len(down[x])] += down[x]
        f[1:len(u) + 1] += u
        full[x] = f

    res = np.zeros((4, eg.m))
    deg = np.array([len(adj[i]) for i in range(n)])
    for k, (a_, b_) in enumerate(eg.edges):
        i, j = idx[a_], idx[b_]
        x = j if parent[j] == i else i              # x = child, p = parent
        p = parent[x]
        hA, hB = down[x], up[x]
        conv = np.convolve(hA, hB)
        t = np.arange(len(conv))
        res[0, k] = np.sum(conv * 2.0 / (t + 1))
        if len(hA) > 1 and len(hB) > 1:
            conv2 = np.convolve(hA[1:], hB[1:])
            t2 = np.arange(len(conv2))
            res[1, k] = np.sum(conv2 * 2.0 / (t2 + 3))
        res[2, k] = 2.0
        a, b = deg[x] - 1, deg[p] - 1
        res[3, k] = 2.0 * (1 - 1 / (a + 1) - 1 / (b + 1) + 1 / (a + b + 1))
    return _six_rows(res)


# =============================================================================
# 3. Network generators
# =============================================================================

def er_graph(n, mean_deg, rng):
    G = nx.fast_gnp_random_graph(n, mean_deg / (n - 1), seed=int(rng.integers(2**31)))
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def ba_graph(n, mean_deg, rng):
    return nx.barabasi_albert_graph(n, int(round(mean_deg / 2)), seed=int(rng.integers(2**31)))


def ws_graph(n, mean_deg, rng, p=0.1):
    return nx.connected_watts_strogatz_graph(n, int(round(mean_deg)), p,
                                             tries=1000, seed=int(rng.integers(2**31)))


MODELS = {"ER": er_graph, "BA": ba_graph, "WS": ws_graph}


def small_networks(rng, max_edges=21):
    """15 connected networks with 16 to 20 nodes and at most `max_edges` edges:
      ER: G(n, m) with m = min(n + 3, max_edges), conditioned on connectivity;
      BA: Barabási-Albert tree (m = 1) plus edges added by preferential
          attachment (endpoints chosen with probability proportional to
          degree) up to m = min(n + 2, max_edges);
      WS: connected Watts-Strogatz with k = 2 (ring) and p = 0.3."""
    nets = []
    for n in range(16, 21):
        m = min(n + 3, max_edges)
        while True:
            G = nx.gnm_random_graph(n, m, seed=int(rng.integers(2**31)))
            if nx.is_connected(G):
                break
        nets.append((f"ER n={n}", "ER", G))
    for n in range(16, 21):
        G = nx.barabasi_albert_graph(n, 1, seed=int(rng.integers(2**31)))
        target = min(n + 2, max_edges)
        while G.number_of_edges() < target:          # extra edges by preferential attachment
            nodes = np.array(G.nodes())
            deg = np.array([G.degree(v) for v in nodes], float)
            u, v = rng.choice(nodes, size=2, replace=False, p=deg / deg.sum())
            if not G.has_edge(u, v):
                G.add_edge(u, v)
        nets.append((f"BA n={n}", "BA", G))
    for n in range(16, 21):
        G = nx.connected_watts_strogatz_graph(n, 2, 0.3, tries=1000,
                                              seed=int(rng.integers(2**31)))
        nets.append((f"WS n={n}", "WS", G))
    return nets


def random_tree(n, rng):
    """Uniformly random labelled tree (Prüfer sequence)."""
    return nx.from_prufer_sequence(list(rng.integers(0, n, size=n - 2)))


# =============================================================================
# 4. Utilities
# =============================================================================

def hoeffding_eps(D, M, m, alpha=0.05):
    """Simultaneous bound (union bound over the m edges) at level 1 - alpha."""
    return D * np.sqrt(np.log(2 * m / alpha) / (2 * np.asarray(M, float)))


def ranges_D(n):
    """Upper bounds on the marginal contributions (connected network with n nodes)."""
    return {"msg": n * n / 2, "msg_INT": (n - 2) ** 2 / 2, "msg_CON": 2 * (n - 1),
            "att": 2.0, "att_INT": 2.0, "att_CON": 2.0}


def fmt_count(x, pos=None):
    if x >= 1e6:
        return f"{x/1e6:g}M"
    if x >= 1e3:
        return f"{x/1e3:g}k"
    return f"{x:g}"


def set_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        print(s)
        self.f.write(s + "\n")
        self.f.flush()


# =============================================================================
# 5. Validation
# =============================================================================

def validate(log):
    log("## Validation")
    # Example 1 of the paper
    G1 = nx.Graph([(1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)])
    eg = EdgeGraph(G1)
    ex = exact_enumeration(eg)
    pos = eg.edge_pos()
    log("Example 1 (exact): msg{1,2} =", round(ex[0, pos[frozenset((1, 2))]], 4),
        "| msg{3,4} =", round(ex[0, pos[frozenset((3, 4))]], 4),
        "| att{1,2} =", round(ex[3, pos[frozenset((1, 2))]], 4))
    # Example 2 of the paper
    G2 = nx.cycle_graph(range(2, 13))
    G2.add_edge(1, 2)
    eg2 = EdgeGraph(G2)
    ex2 = exact_enumeration(eg2)
    pos2 = eg2.edge_pos()
    log("Example 2 (exact): msg{1,2} =", round(ex2[0, pos2[frozenset((1, 2))]], 4),
        "| msg{2,3} =", round(ex2[0, pos2[frozenset((2, 3))]], 4))
    # Example 3: chain with 10 nodes
    eg3 = EdgeGraph(nx.path_graph(10))
    log("Example 3 (tree formula): msg of a terminal edge =",
        round(exact_tree(eg3)[0, 0], 4))
    # Tree formula against enumeration on a random tree
    rng = np.random.default_rng(1)
    egT = EdgeGraph(random_tree(18, rng))
    dif = np.abs(exact_tree(egT) - exact_enumeration(egT)).max()
    log("Tree with 18 nodes: max |formula - enumeration| =", f"{dif:.2e}")
    # Fast estimator against the exact values and against the original code
    est = estimate(eg, 20000, seed=7)[-1]
    log("Example 1, M = 20000: max |estimate - exact| (msg) =",
        round(np.abs(est[0] - ex[0]).max(), 4))
    (pm, _), _ = edge_shapley_python(G1, 20000, s=7)
    py = np.array([pm[e] for e in eg.edges])
    log("Original code, M = 20000: max |estimate - exact| (msg) =",
        round(np.abs(py - ex[0]).max(), 4))
    log("")


# =============================================================================
# 6. Experiment 1: accuracy
# =============================================================================

def experiment1(out, log, rng, M_grid, R, tree_sizes):
    log("## Experiment 1: accuracy")
    nets = []
    for name, model, G in small_networks(rng):
        nets.append((name, "Small networks", G, "enum"))
    for n in tree_sizes:
        nets.append((f"Tree n={n}", f"Tree, n = {n}",
                     random_tree(n, rng), "tree"))
    rows = []
    for name, group, G, how in nets:
        eg = EdgeGraph(G)
        t0 = time.perf_counter()
        exact = exact_enumeration(eg) if how == "enum" else exact_tree(eg)
        t_ex = time.perf_counter() - t0
        D = ranges_D(eg.n)
        t0 = time.perf_counter()
        for r in range(R):
            est = estimate(eg, max(M_grid), seed=int(rng.integers(2**31)),
                           checkpoints=M_grid)
            for c, M in enumerate(M_grid):
                for q, meas in enumerate(MEASURES):
                    err = np.abs(est[c, q] - exact[q])
                    pos = exact[q] > 1e-12
                    rows.append(dict(
                        network=name, group=group, n=eg.n, m=eg.m, M=M, rep=r,
                        measure=meas, max_abs=err.max(),
                        mean_rel=(err[pos] / exact[q][pos]).mean() if pos.any() else np.nan,
                        mean_exact=exact[q].mean(), max_exact=exact[q].max(),
                        eps_hoeff=hoeffding_eps(D[meas], M, eg.m)))
        log(f"{name}: n = {eg.n}, |E| = {eg.m}, exact values in {t_ex:.1f} s, "
            f"{R} replicates in {time.perf_counter() - t0:.1f} s")
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp1_precision.csv", index=False)

    # Summary: mean over replicates and, for the small networks, over networks
    per_net = df.groupby(["group", "network", "M", "measure"], as_index=False).agg(
        max_abs=("max_abs", "mean"), mean_rel=("mean_rel", "mean"),
        mean_exact=("mean_exact", "first"), max_exact=("max_exact", "first"),
        eps_hoeff=("eps_hoeff", "first"))
    per_net["max_rel"] = per_net["max_abs"] / per_net["max_exact"]
    per_net["hoeff_rel"] = per_net["eps_hoeff"] / per_net["max_exact"]
    summ = per_net.groupby(["group", "M", "measure"], as_index=False).agg(
        max_abs=("max_abs", "mean"), mean_rel=("mean_rel", "mean"),
        max_rel=("max_rel", "mean"), hoeff_rel=("hoeff_rel", "mean"),
        eps_hoeff=("eps_hoeff", "mean"))
    summ.to_csv(out / "exp1_resumen.csv", index=False)

    # Log-log slope of the maximum error against M
    log("\nSlope of log(maximum error) against log(M):")
    slopes = []
    for (g, meas), d in summ.groupby(["group", "measure"]):
        d = d[d["max_abs"] > 0]
        if len(d) >= 3:
            s = np.polyfit(np.log(d["M"]), np.log(d["max_abs"]), 1)[0]
            slopes.append(dict(group=g, measure=meas, slope=s))
    sl = pd.DataFrame(slopes).pivot(index="group", columns="measure", values="slope")[MEASURES]
    log(sl.round(2).to_string())
    log("\nMean relative error over the edges (%):")
    tab = summ.pivot_table(index=["group", "M"], columns="measure", values="mean_rel")[MEASURES]
    log((100 * tab).round(2).to_string())
    log("\nObserved maximum error / Hoeffding bound (95 %, simultaneous):")
    summ["ratio"] = summ["max_abs"] / summ["eps_hoeff"]
    tab2 = summ.pivot_table(index=["group", "M"], columns="measure", values="ratio")[MEASURES]
    log(tab2.applymap(lambda x: f"{x:.1e}").to_string() if hasattr(tab2, "applymap")
        else tab2.map(lambda x: f"{x:.1e}").to_string())
    plot_exp1(summ, out)
    return summ


def plot_exp1(summ, out):
    set_style()
    groups = sorted(summ["group"].unique(),
                    key=lambda g: 0 if not g.startswith("Tree") else int(g.split("=")[1]))
    colors = ["#000000", "#0072B2", "#E69F00", "#CC79A7", "#009E73"]
    markers = ["o", "s", "^", "D", "v"]
    # Shows: Error vs number of permutations M (log-log): six panels (message
    #   and attachment; total, intermediation, connection); x = M, y = maximum
    #   absolute error over edges divided by the largest exact value; groups:
    #   small networks, random trees of each size; dashed = Hoeffding bound.
    #   Attachment on trees is exactly 2 for every edge and every sample, so
    #   its error is zero and is not drawn.
    # Methods:
    # 1. Exact values by enumeration of all edge subsets (15 small ER/BA/WS
    #    networks, 16-20 nodes) or by the closed forms for trees (Section 3.1).
    # 2. Each network estimated R times with independent seeds (Algorithm 1);
    #    errors read at each M from the running mean of one sequence of samples.
    # 3. Maximum absolute error over the edges divided by the largest exact
    #    value, averaged over replicates (and over the 15 small networks).
    # 4. Dashed: simultaneous 95 % Hoeffding bound (union bound over the edges)
    #    with the range of each marginal contribution, scaled the same way.
    # 5. Dotted grey: reference slope -1/2.
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, layout="constrained")
    for ax, meas in zip(axes.flat, MEASURES):
        for k, g in enumerate(groups):
            d = summ[(summ["group"] == g) & (summ["measure"] == meas)].sort_values("M")
            ax.plot(d["M"], d["max_rel"], marker=markers[k], ms=3.5, lw=1.2,
                    color=colors[k], label=g)
            ax.plot(d["M"], d["hoeff_rel"], ls="--", lw=0.9, color=colors[k])
        d0 = summ[(summ["group"] == groups[0]) & (summ["measure"] == meas)].sort_values("M")
        M0, y0 = d0["M"].iloc[0], d0["max_rel"].iloc[0]
        Ms = np.array(sorted(summ["M"].unique()), float)
        ax.plot(Ms, y0 * (Ms / M0) ** -0.5, ls=":", color="#888888", lw=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(MEASURE_LABEL[meas])
        ax.margins(x=0.04)
    for ax in axes[1]:
        ax.set_xlabel("Permutations sampled, M")
    for ax in axes[:, 0]:
        ax.set_ylabel("Max. error / max. value")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color="#444444", lw=1.2, label="Observed"),
                Line2D([], [], color="#444444", ls="--", lw=0.9, label="Hoeffding, 95 %"),
                Line2D([], [], color="#888888", ls=":", lw=1.0, label="Slope −1/2")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.savefig(out / "fig1_error_vs_M.png")
    plt.close(fig)


def choose_M_star(summ, M_grid, tol, log):
    """Smallest M in the grid with mean relative error <= tol for message and
    attachment centrality in the small networks and in the trees with up to
    1000 nodes."""
    groups = [g for g in summ["group"].unique()
              if g == "Small networks" or (g.startswith("Tree") and int(g.split("=")[1]) <= 1000)]
    for M in M_grid:
        d = summ[(summ["M"] == M) & summ["group"].isin(groups) & summ["measure"].isin(["msg", "att"])]
        if (d["mean_rel"] <= tol).all():
            log(f"\nM* = {M}: smallest M with mean relative error <= {100*tol:g} % for "
                f"message and attachment ({'; '.join(groups)}).")
            return M
    log(f"\nNo M in the grid reaches {100*tol:g} %; M* = {M_grid[-1]} is used.")
    return M_grid[-1]


# =============================================================================
# 7. Experiment 2: computing time
# =============================================================================

def experiment2(out, log, rng, M, n_list, reps=3, budget=3e7):
    """Measures the time per permutation with M_t = min(M, budget/|E|)
    permutations (the time per permutation does not depend on M) and gives the
    expected total for M."""
    log(f"\n## Experiment 2: time per permutation (M* = {M})")
    small = EdgeGraph(nx.path_graph(5))                     # compile before timing
    estimate(small, 2, 0, True)
    estimate(small, 2, 0, False)
    rows = []
    for model, gen in MODELS.items():
        for n in n_list:
            eg = EdgeGraph(gen(n, 6, rng))
            Mt = int(max(20, min(M, budget / eg.m)))
            for early in (True, False):
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    estimate(eg, Mt, seed=int(rng.integers(2**31)), early_stop=early)
                    ts.append(time.perf_counter() - t0)
                t = float(np.median(ts))
                rows.append(dict(model=model, n=eg.n, m=eg.m, early_stop=early, M_timed=Mt,
                                 ms_per_perm=1000 * t / Mt, total_s_for_Mstar=t / Mt * M))
            r1, r0 = rows[-2], rows[-1]
            log(f"{model} n = {eg.n}, |E| = {eg.m}: {r1['ms_per_perm']:.4f} ms/perm with early stopping, "
                f"{r0['ms_per_perm']:.4f} without (saving {100*(1-r1['ms_per_perm']/r0['ms_per_perm']):.0f} %); "
                f"total for M* = {r1['total_s_for_Mstar']:.1f} s")
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp2_tiempos.csv", index=False)
    log("\nSlope of log(time per permutation) against log|E|:")
    for (model, early), d in df.groupby(["model", "early_stop"]):
        s = np.polyfit(np.log(d["m"]), np.log(d["ms_per_perm"]), 1)[0]
        log(f"  {model}, {'with' if early else 'without'} early stopping: {s:.2f}")
    plot_exp2(df, out)
    return df


def plot_exp2(df, out):
    set_style()
    colors = {"ER": "#0072B2", "BA": "#E69F00", "WS": "#009E73"}
    markers = {"ER": "o", "BA": "s", "WS": "^"}
    # Shows: Computing time per sampled permutation vs number of edges
    #   (log-log); ER, BA and WS networks of mean degree 6; solid = with early
    #   stopping, dashed with open markers = without.
    # Methods:
    # 1. ER (largest component), BA (m = 3) and WS (k = 6, p = 0.1) networks of
    #    increasing size, mean degree 6.
    # 2. Algorithm 1 compiled with numba; time of min(M*, 3e7/|E|) permutations
    #    (median of 3 runs), divided by the number of permutations.
    # 3. Early stopping ends each permutation once the sampled edges connect
    #    the network.
    # 4. Dotted grey: reference slope 1 (linear growth).
    fig, ax = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    for model in colors:
        for early in (True, False):
            d = df[(df["model"] == model) & (df["early_stop"] == early)].sort_values("m")
            ax.plot(d["m"], d["ms_per_perm"], marker=markers[model], ms=3.5,
                    color=colors[model], ls="-" if early else "--",
                    mfc=colors[model] if early else "white", lw=1.1,
                    label=f"{model}, {'early stop' if early else 'no early stop'}")
    m = np.array(sorted(df["m"].unique()), float)
    y0 = df[df["m"] == m[0]]["ms_per_perm"].min()
    ax.plot(m, y0 * m / m[0], ls=":", color="#888888", lw=1.0, label="Slope 1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
    ax.set_xlabel("Number of edges, |E|")
    ax.set_ylabel("Time per permutation (ms)")
    ax.margins(0.04)
    fig.legend(loc="outside lower center", ncols=2)
    fig.savefig(out / "fig2_tiempo_vs_E.png")
    plt.close(fig)


# =============================================================================
# 8. Experiment 3: stability of the ranking
# =============================================================================

def experiment3(out, log, rng, M, M_ref, n=200, instances=5, n_est=4):
    log(f"\n## Experiment 3: stability of the ranking (n = {n}, M* = {M}, "
        f"reference with {M_ref} permutations, {n_est} estimates per network)")
    configs = [("ER", 4), ("ER", 10), ("BA", 4), ("BA", 10), ("WS", 4), ("WS", 10)]
    rows = []
    for model, deg in configs:
        for inst in range(instances):
            eg = EdgeGraph(MODELS[model](n, deg, rng))
            ref = estimate(eg, M_ref, seed=int(rng.integers(2**31)))[-1]
            for r in range(n_est):
                est = estimate(eg, M, seed=int(rng.integers(2**31)))[-1]
                for q, meas in enumerate(MEASURES):
                    tau = kendalltau(est[q], ref[q]).statistic
                    top_ref = set(np.argsort(-ref[q])[:10])
                    top_est = set(np.argsort(-est[q])[:10])
                    rows.append(dict(network=f"{model}, degree {deg}", n=eg.n, m=eg.m,
                                     instance=inst, rep=r, measure=meas, tau=tau,
                                     top10=len(top_ref & top_est)))
        log(f"{model}, mean degree {deg}: done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp3_ranking.csv", index=False)
    order = [f"{m}, degree {d}" for m, d in configs]
    tau = df.groupby(["network", "measure"])["tau"].mean().unstack()[MEASURES].loc[order]
    top = df.groupby(["network", "measure"])["top10"].mean().unstack()[["msg", "att"]].loc[order]
    size = df.groupby("network")[["n", "m"]].mean().loc[order]
    table = pd.concat([size.round(0), tau.round(3),
                       top.rename(columns={"msg": "top10_msg", "att": "top10_att"}).round(1)], axis=1)
    table.to_csv(out / "exp3_tabla.csv")
    log("\nMean Kendall tau against the reference (and edges shared by the top-ten lists):")
    log(table.to_string())
    return table


# =============================================================================
# 9. Experiment 4: weight of intermediation by topology
# =============================================================================

def experiment4(out, log, rng, M, sizes=((200, 20), (1000, 10)), degrees=(4, 6, 10)):
    log(f"\n## Experiment 4: share of intermediation (M = {M})")
    rows, edge_rows = [], []
    for n, reps in sizes:
        for deg in degrees:
            for model, gen in MODELS.items():
                for r in range(reps):
                    eg = EdgeGraph(gen(n, deg, rng))
                    est = estimate(eg, M, seed=int(rng.integers(2**31)))[-1]
                    rows.append(dict(model=model, n=n, degree=deg, rep=r, m=eg.m,
                                     share_msg=100 * est[1].sum() / est[0].sum(),
                                     share_att=100 * est[4].sum() / est[3].sum()))
                    if r == 0:
                        dmin = [min(eg.G.degree(u), eg.G.degree(v)) for u, v in eg.edges]
                        for k in range(eg.m):
                            edge_rows.append(dict(model=model, n=n, degree=deg, min_deg=dmin[k],
                                                  int_share_msg=est[1, k] / est[0, k]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp4_intermediacion.csv", index=False)
    summ = df.groupby(["n", "degree", "model"]).agg(
        msg_mean=("share_msg", "mean"), msg_sd=("share_msg", "std"),
        att_mean=("share_att", "mean"), att_sd=("share_att", "std")).round(1)
    log("Share of the total centrality due to intermediation (%, mean and SD):")
    log(summ.to_string())
    log("\nKruskal-Wallis test across topologies (ER, BA, WS):")
    for (n, deg), d in df.groupby(["n", "degree"]):
        for col in ("share_msg", "share_att"):
            groups = [g[col].values for _, g in d.groupby("model")]
            p = kruskal(*groups).pvalue
            log(f"  n = {n}, mean degree {deg}, {col}: p = {p:.1e}")
    ed = pd.DataFrame(edge_rows)
    rho = spearmanr(ed["min_deg"], ed["int_share_msg"]).statistic
    log(f"\nSpearman correlation between the minimum degree of the endpoints of an edge "
        f"and its share of intermediation (message, all networks): rho = {rho:.2f}")
    plot_exp4(df, out, degrees)
    return summ


def plot_exp4(df, out, degrees):
    set_style()
    colors = {"ER": "#0072B2", "BA": "#E69F00", "WS": "#009E73"}
    markers = {"ER": "o", "BA": "s", "WS": "^"}
    ns = sorted(df["n"].unique())
    # Shows: Share of total centrality due to intermediation (%) by topology:
    #   rows = message and attachment, columns = network size; x = mean degree,
    #   ER, BA and WS side by side; small points = networks, large = mean.
    # Methods:
    # 1. ER (largest component), BA and WS (p = 0.1) networks for each size and
    #    mean degree.
    # 2. Centralities and intermediation parts estimated with Algorithm 1 (M*
    #    permutations).
    # 3. Share = sum over edges of the intermediation part / sum of the total.
    # 4. Points: one per network, spread evenly; large marker: mean over networks.
    fig, axes = plt.subplots(2, len(ns), figsize=(7.2, 4.6), sharex=True, layout="constrained",
                             squeeze=False)
    offs = {"ER": -0.25, "BA": 0.0, "WS": 0.25}
    for i, (col, lab) in enumerate([("share_msg", "Message"), ("share_att", "Attachment")]):
        for j, n in enumerate(ns):
            ax = axes[i, j]
            for x, deg in enumerate(degrees):
                for model in colors:
                    y = df[(df["n"] == n) & (df["degree"] == deg) & (df["model"] == model)][col].values
                    xs = x + offs[model] + np.linspace(-0.07, 0.07, len(y))
                    ax.scatter(xs, y, s=6, color=colors[model], alpha=0.45, lw=0)
                    ax.scatter([x + offs[model]], [y.mean()], s=28, marker=markers[model],
                               color=colors[model], edgecolor="black", lw=0.6, zorder=3,
                               label=model if (i == j == 0 and x == 0) else None)
            ax.set_xticks(range(len(degrees)), [str(d) for d in degrees])
            ax.set_title(f"{lab}, n = {n}")
            ax.margins(0.06)
            if i == 1:
                ax.set_xlabel("Mean degree")
            if j == 0:
                ax.set_ylabel("Intermediation share (%)")
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(out / "fig4_intermediacion.png")
    plt.close(fig)


# =============================================================================
# 10. Main program
# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="resultados_vshapley")
    ap.add_argument("--exp", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="reduced version for testing")
    ap.add_argument("--M-star", type=int, default=None, help="fix M* instead of choosing it in experiment 1")
    ap.add_argument("--tol", type=float, default=0.05, help="target relative error for choosing M*")
    ap.add_argument("--M-ref", type=int, default=400_000, help="permutations for the reference (experiment 3)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "resumen.txt")
    log(f"numba: {'yes' if NUMBA else 'no (slow)'} | seed: {args.seed} | mode: "
        f"{'quick' if args.quick else 'full'}\n")
    rng = np.random.default_rng(args.seed)

    if args.quick:
        M_grid, R, tree_sizes = [10, 100, 1000], 4, [100, 1000]
        n_list, M_ref, inst = [100, 1000, 10000], 20_000, 1
        sizes4 = ((200, 3),)
    else:
        M_grid, R, tree_sizes = [10, 30, 100, 300, 1000, 3000, 10000], 20, [100, 1000, 10000]
        n_list, M_ref, inst = [100, 300, 1000, 3000, 10000, 30000, 100000], args.M_ref, 5
        sizes4 = ((200, 20), (1000, 10))

    validate(log)
    M_star = args.M_star
    if 1 in args.exp:
        summ = experiment1(out, log, rng, M_grid, R, tree_sizes)
        if M_star is None:
            M_star = choose_M_star(summ, M_grid, args.tol, log)
    if M_star is None:
        M_star = 1000
        log(f"\nM* not chosen in experiment 1; M* = {M_star} is used.")
    if 2 in args.exp:
        experiment2(out, log, rng, M_star, n_list)
    if 3 in args.exp:
        experiment3(out, log, rng, M_star, M_ref, instances=inst)
    if 4 in args.exp:
        experiment4(out, log, rng, M_star, sizes=sizes4)
    log(f"\nResults in {out.resolve()}")


if __name__ == "__main__":
    main()
