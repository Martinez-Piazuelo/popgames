"""
Distributed GNE seeking under partial-decision information: demand-side energy management in four neighborhoods.

Companion code of the tutorial "Generalized Nash Equilibrium Seeking in Population Games: A Tutorial"
(Martinez-Piazuelo, Ocampo-Martinez, and Quijano), Section 6.

Four neighborhoods (populations) choose among three consumption profiles. The payoff of each neighborhood depends on
the average demand of the whole community, sigma(x) = (1/P) sum_k a^T x^k (a congestion price), and the total demand
must match the available supply, sum_k (a^T x^k - b^k) = 0, where the share b^k is known only to neighborhood k.

Each neighborhood has its own payoff provider, which exchanges information only with its two neighbors on a ring.
Provider k runs two parallel dynamics:

* Sigma_a: a proportional-integral consensus estimator (q1^k, q2^k) of the aggregate sigma(x);
* Sigma_b: a distributed multipliers model (qb1^k, qb2^k), whose states qb1^k reach consensus on the common price
  (Lagrange multiplier) of the supply-demand balance.
"""

import matplotlib.pyplot as plt
import numpy as np
from popgames import (
    PopulationGame,
    PayoffMechanism,
    PoissonRevisionProcess,
    Simulator,
)
from popgames.revision_protocol import Smith

P = 4  # neighborhoods
a = np.array([0.3, 0.6, 1.0])  # energy intensity of the profiles
u = np.array(
    [[1.0, 1.2, 1.4], [1.1, 1.2, 1.3], [0.9, 1.3, 1.5], [1.2, 1.25, 1.3]]
).reshape(-1, 1)
c = 1.0  # congestion price coefficient
b = np.array([[0.6], [0.5], [0.6], [0.5]])  # local supply shares (total supply 2.2)
tau, tau_b = 1.0 / c, 1.0

A_bar = np.kron(np.eye(P), a[None, :])  # row k computes the local demand a^T x^k
W = 0.1 * np.array(
    [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
)  # ring 1-2-3-4-1
L = np.diag(W.sum(axis=1)) - W  # graph Laplacian
I_P = np.eye(P)


def fitness_function(x):
    sigma = (A_bar @ x).sum() / P
    return u - x - c * (A_bar.T @ np.ones((P, 1))) * sigma


# PDM state q = (q1, q2, qb1, qb2), one entry of each per neighborhood. Every row uses only local data (x^k, b^k)
# and the states of the neighbors (through L).
def w_map(q, x):
    q1, q2, qb1, qb2 = q[0:4], q[4:8], q[8:12], q[12:16]
    out = np.empty((16, 1))
    out[0:4] = (-(I_P + L) @ q1 - L.T @ q2 + A_bar @ x) / tau
    out[4:8] = (L @ q1) / tau
    out[8:12] = tau_b * (-L @ qb1 - L.T @ qb2 + A_bar @ x - b)
    out[12:16] = tau_b * (L @ qb1)
    return out


def h_map(q, x):  # payoff of neighborhood k: estimated fitness minus its local price
    return u - x - c * (A_bar.T @ q[0:4]) - A_bar.T @ q[8:12]


population_game = PopulationGame(
    num_populations=P,
    num_strategies=[3] * P,
    fitness_function=fitness_function,
    A_eq=np.tile(a, P)[None, :],
    b_eq=b.sum(),
    fitness_lipschitz_constant=2.5,
)

payoff_mechanism = PayoffMechanism(h_map=h_map, w_map=w_map, n=3 * P, d=16)

revision_processes = [
    PoissonRevisionProcess(Poisson_clock_rate=1, revision_protocol=Smith(scale=0.1))
    for _ in range(P)
]

# Different initial profiles per neighborhood, and different initial price guesses of the providers
x0 = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0.34, 0.33, 0.33]).reshape(-1, 1)
q0 = np.zeros((16, 1))
q0[8:12, 0] = [0.6, 0.0, -0.3, 0.2]

if __name__ == "__main__":
    print("Variational GNE:\n", population_game.compute_gne().reshape(P, 3).round(3))

    sim = Simulator(
        population_game=population_game,
        payoff_mechanism=payoff_mechanism,
        revision_processes=revision_processes,
        num_agents=[100] * P,
        backend="numba",  # requires `pip install "popgames[numba]"`; falls back to numpy otherwise
    )
    ens = sim.run_ensemble(T_sim=150, num_runs=30, x0=x0, q0=q0, seed=0)

    ens.plot(
        plot_type="kpi",
        yscale="log",
        plot_deterministic_approximation=True,
        filename="gne_energy_distributed_kpi.png",
        show=False,
    )
    # Local estimates of the average demand, local prices (consensus), and supply-demand residual.
    # The panels are drawn on our own axes so that we can choose the labels and the legend placement.
    x_star = population_game.compute_gne().reshape(P, 3)
    sigma_star = (x_star @ a).mean()  # true aggregate at the GNE
    f_star = fitness_function(x_star.reshape(-1, 1)).reshape(P, 3)
    # KKT: on the support of x^k, the payoffs f_i^k - a_i * mu are equal, which gives the common price mu
    k, (i, j) = next(
        (k, np.flatnonzero(x_star[k] > 1e-6)[:2])
        for k in range(P)
        if (x_star[k] > 1e-6).sum() >= 2
    )
    mu_star = (f_star[k, i] - f_star[k, j]) / (a[i] - a[j])

    panels = [
        (
            "sigma_hat",
            r"$\hat{\sigma}^k(t)$",
            r"$\hat{\sigma}^{%d}$",
            sigma_star,
            r"$\sigma(\mathbf{x}^*)$",
            "lower right",
        ),
        (
            "price",
            r"$q_{b1}^k(t)$",
            r"$q_{b1}^{%d}$",
            mu_star,
            r"$\mu^*$",
            "upper right",
        ),
        (
            "residual",
            "residual",
            r"$\sum_k (\mathbf{a}^\top\mathbf{x}^k - b^k)$",
            0.0,
            "balance",
            "upper right",
        ),
    ]
    figs, axes = zip(*(plt.subplots(figsize=(4, 2)) for _ in panels))
    ens.plot(
        plot_type="bands",
        variables=[],
        derived={
            "sigma_hat": lambda run: run.q[0:4],
            "price": lambda run: run.q[8:12],
            "residual": lambda run: (A_bar @ run.x).sum(axis=0, keepdims=True)
            - b.sum(),
        },
        plot_deterministic_approximation=True,
        ax=list(axes),
        legend=False,
        show=False,
    )
    for fig, ax, (name, ylabel, label, ref, ref_label, loc) in zip(figs, axes, panels):
        lines = [
            line for line in ax.get_lines() if not line.get_label().startswith("_")
        ]
        per_provider = "%d" in label  # one curve per provider, or a single quantity
        handles = lines[: (P if per_provider else 1)]
        labels = [label % (k + 1) for k in range(P)] if per_provider else [label]
        handles.append(ax.plot([], [], color="gray", linestyle=":", linewidth=1.5)[0])
        labels.append("mean field")
        handles.append(ax.axhline(ref, color="black", linestyle="--", linewidth=0.8))
        labels.append(ref_label)
        ax.set_ylabel(ylabel)
        ax.legend(
            handles,
            labels,
            loc=loc,
            ncol=3 if per_provider else 1,
            fontsize=7,
            handlelength=1.5,
            columnspacing=1.0,
            framealpha=0.9,
        )
        fig.tight_layout()
        fig.savefig(f"gne_energy_distributed_consensus_{name}.png", dpi=200)
        plt.close(fig)
