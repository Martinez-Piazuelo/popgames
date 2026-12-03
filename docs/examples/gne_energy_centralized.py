"""
GNE seeking with a centralized payoff mechanism: demand-side energy management.

Companion code of the tutorial "Generalized Nash Equilibrium Seeking in Population Games: A Tutorial"
(Martinez-Piazuelo, Ocampo-Martinez, and Quijano), Section 6.

A community of households (one population) chooses among three energy consumption profiles. The grid caps the
average power draw, a^T x <= C, and the grid operator enforces the cap through a payoff dynamics model (PDM) with two
parallel parts: a smoothing PDM (Sigma_a) and a projected integrator of the constraint violation (Sigma_b), whose state
q_b is the Lagrange multiplier (a price) of the grid cap.
"""

import numpy as np
from popgames import (
    SinglePopulationGame,
    PayoffMechanism,
    PoissonRevisionProcess,
    Simulator,
)
from popgames.revision_protocol import Smith

# Fitness f(x) = u - x and grid constraint a^T x <= C
u = np.array([[1.0], [1.2], [1.4]])
a = np.array([[0.3, 0.6, 1.0]])
C = 0.65
tau_a, tau_b, alpha_0, alpha_1 = 1.0, 1.0, 0.9, 0.1


def fitness_function(x):
    return u - x


# The maps below avoid calls to other Python functions so that the optional numba backend can compile them.
def w_map(q, x):  # PDM dynamics: Sigma_a (q[0:3]) and Sigma_b (q[3])
    g = (a @ x)[0, 0] - C
    out = np.empty((4, 1))
    out[:3] = tau_a * (u - x - q[:3])
    out[3, 0] = tau_b * (max(g, 0.0) - q[3, 0] * max(-g, 0.0))
    return out


def h_map(q, x):  # PDM output: smoothed fitness minus the price of the grid cap
    return alpha_0 * (u - x) + alpha_1 * q[:3] - a.T * q[3, 0]


population_game = SinglePopulationGame(
    num_strategies=3,
    fitness_function=fitness_function,
    A_ineq=a,  # the constraint makes compute_gne() (and the default KPI) refer to the GNE
    b_ineq=C,
    fitness_lipschitz_constant=1,
)

payoff_mechanism = PayoffMechanism(h_map=h_map, w_map=w_map, n=3, d=4)

revision_process = PoissonRevisionProcess(
    Poisson_clock_rate=1,
    revision_protocol=Smith(scale=0.1),
)

x0 = np.array([[1.0], [0.0], [0.0]])  # everyone starts on the low-intensity profile
q0 = np.zeros((4, 1))

if __name__ == "__main__":
    print(
        "GNE:", population_game.compute_gne().ravel().round(3)
    )  # approx. [0.30, 0.35, 0.35]

    sim = Simulator(
        population_game=population_game,
        payoff_mechanism=payoff_mechanism,
        revision_processes=revision_process,
        num_agents=1000,
        backend="numba",  # requires `pip install "popgames[numba]"`; falls back to numpy otherwise
    )

    # 50 finite-agent runs from the same initial state, compared with the deterministic approximation (EDM-PDM)
    ens = sim.run_ensemble(T_sim=150, num_runs=50, x0=x0, q0=q0, seed=0)

    ens.plot(
        plot_type="kpi",
        yscale="log",
        plot_deterministic_approximation=True,
        filename="gne_energy_centralized_kpi.png",
        show=False,
    )
    # Grid constraint a^T x(t) - C (positive values are violations) and the grid price q_b(t)
    ens.plot(
        plot_type="bands",
        variables=[],
        derived={
            "g": lambda run: a @ run.x - C,
            "q_b": lambda run: run.q[3:4],
        },
        reference={"g": 0.0, "q_b": 0.5},
        plot_deterministic_approximation=True,
        filename="gne_energy_centralized_constraint.png",
        show=False,
    )
