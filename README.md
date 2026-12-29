# The v-Shapley edge centrality: computational experiments

This repository contains the code and results of the computational experiments in

> Adell, L., Molina, E., Tejada, J. *The v-Shapley edge centrality: properties, characterisations and estimation.* [Journal / preprint details to be added]

The script implements the sampling algorithm of the paper (Algorithm 1), which estimates the v-Shapley edge centrality for the **message** and **attachment** games, together with their **connection** and **intermediation** parts, in a single pass over a sample of random permutations of the edges. Connected components are maintained with a union–find structure (union by size and path compression), so that each permutation is processed in almost linear time.

## Contents

| File | Description |
|---|---|
| `vshapley_experiments.py` | Estimation algorithm, exact values for validation, and the four experiments of the paper. |
| `requirements.txt` | Exact versions of the Python packages used. |
| `results/` | Output of the run reported in the paper (tables, figures and log). |

## Requirements

- Python 3.13 (other recent versions should also work).
- The packages listed in `requirements.txt`: numpy, networkx, numba, scipy, pandas and matplotlib.

Numba compiles the core of the algorithm to machine code. The script also runs without it, but roughly 50–100 times more slowly, which makes the larger experiments impractical.

## Installation

Create a virtual environment and install the exact package versions:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

Run all four experiments:

```bash
python vshapley_experiments.py --out results
```

Other options:

```bash
python vshapley_experiments.py --out test --quick        # reduced version, about 2 minutes
python vshapley_experiments.py --out results --exp 1 4   # experiments 1 and 4 only
python vshapley_experiments.py --out results --M-star 1000   # fix M* instead of choosing it
python vshapley_experiments.py --help                    # all options
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | `resultados_vshapley` | Output folder. |
| `--exp` | `1 2 3 4` | Experiments to run. |
| `--seed` | `2026` | Random seed. |
| `--quick` | off | Reduced sizes, for testing. |
| `--M-star` | chosen in experiment 1 | Number of permutations used in experiments 2–4. |
| `--tol` | `0.05` | Target mean relative error used to choose M\*. |
| `--M-ref` | `400000` | Permutations for the reference ranking in experiment 3. |

The full run takes about 10–15 minutes on the hardware described below.

## Experiments

Before the experiments, the script validates the implementation against the exact values of Examples 1–3 of the paper and checks the closed forms for trees against exhaustive enumeration.

1. **Accuracy.** Error of the estimates against the number of permutations M, compared with the simultaneous 95 % Hoeffding bound.
   - 15 small connected Erdős–Rényi (ER), Barabási–Albert (BA) and Watts–Strogatz (WS) networks with 16–20 nodes and at most 21 edges, whose exact values are obtained by enumerating all subsets of edges.
   - Uniformly random trees with 100, 1 000 and 10 000 nodes, whose exact values follow from the closed forms of the paper.

   Each network is estimated 20 times with independent seeds. The smallest M for which the mean relative error of both centralities is at most 5 % in the small networks and in the trees with up to 1 000 nodes is taken as M\*.
2. **Computing time.** Time per permutation against the number of edges in ER, BA and WS networks with mean degree 6 and 100 to 100 000 nodes, with and without early stopping (ending each permutation once the sampled edges connect the network).
3. **Stability of the ranking.** Kendall's τ and top-ten overlap between rankings estimated with M\* permutations and a reference ranking estimated with 4 × 10⁵ permutations, in ER, BA and WS networks with 200 nodes and mean degree 4 or 10 (five networks per model and degree, four estimates per network).
4. **Connection and intermediation by topology.** Share of the total centrality due to intermediation in ER, BA and WS networks with 200 and 1 000 nodes and mean degree 4, 6 or 10.

## Output

| File | Content |
|---|---|
| `resumen.txt` | Log of the run with all summary tables. |
| `exp1_precision.csv` | Errors for every network, replicate, M and measure. |
| `exp1_resumen.csv` | Errors averaged over replicates and networks. |
| `fig1_error_vs_M.png` | Error against M with the Hoeffding bound (Figure 1 of the paper). |
| `exp2_tiempos.csv` | Time per permutation for every network. |
| `fig2_tiempo_vs_E.png` | Time per permutation against \|E\| (Figure 2). |
| `exp3_ranking.csv` | Kendall's τ and top-ten overlap for every estimate. |
| `exp3_tabla.csv` | Averages by model and degree (Table of the paper). |
| `exp4_intermediacion.csv` | Share of intermediation for every network. |
| `fig4_intermediacion.png` | Share of intermediation by topology (Figure 3). |

The measures are labelled `msg`, `msg_INT`, `msg_CON` (message centrality and its intermediation and connection parts) and `att`, `att_INT`, `att_CON` (attachment centrality).

## Reproducibility

With the seed `2026` and the package versions in `requirements.txt`, the script reproduces exactly the networks, exact values, estimates, errors, Kendall's τ and intermediation shares reported in the paper. Two outputs may differ:

- **Computing times** depend on the hardware.
- **Top-ten overlap for attachment centrality** may differ slightly between operating systems, because some edges have exactly the same value and ties are broken differently when selecting the ten largest values. Kendall's τ, which handles ties, is not affected.

Other package versions may produce different random numbers, and therefore different networks and samples, with equivalent conclusions.

The results in `results/` were obtained on a single thread of a laptop with an Intel Core i7-1165G7 processor at 2.80 GHz and 16 GB of RAM, under Windows 11 (64-bit), with Python 3.13 and Numba 0.68.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{adell2026vshapley,
  author  = {Adell, Laia and Molina, Elisenda and Tejada, Juan},
  title   = {The v-Shapley edge centrality: properties, characterisations and estimation},
  journal = {[to be added]},
  year    = {2026}
}
```

## Licence

This code is released under the MIT Licence. See the [LICENSE](LICENSE) file for details.

## Contact

Laia Adell, Universidad Complutense de Madrid (ladell@ucm.es).
