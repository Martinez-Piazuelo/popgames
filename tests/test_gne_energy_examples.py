"""Regression tests for the GNE-seeking energy examples of the ARC tutorial

    J. Martinez-Piazuelo, C. Ocampo-Martinez, and N. Quijano,
    "Generalized Nash Equilibrium Seeking in Population Games: A Tutorial,"
    Annual Reviews in Control, 2026.

The companion scripts ``docs/examples/gne_energy_centralized.py`` and
``docs/examples/gne_energy_distributed.py`` define the game, payoff mechanism and
initial states at module level and keep the simulations and figures behind
``if __name__ == "__main__"``. These tests import the scripts themselves, so
they check the published code, not a copy of it.

Centralized (one population, grid cap a^T x <= C):
  * GNE x* = [0.30, 0.35, 0.35], constraint active, grid price q_b* = 0.5.
  * The closed loop converges to them.
  * The PDM maps compile with the numba backend, as the script's comment says.
  (``tests/test_arc_example.py`` pins the same numbers with its own copy of the maps.)

Distributed (four neighborhoods on a ring, supply-demand balance):
  * The variational GNE balances supply and demand.
  * The deterministic EDM-PDM converges to the GNE.
  * The local estimates sigma_hat^k reach consensus on sigma(x*) and the local
    prices q_b1^k reach consensus on the KKT price mu*.
  * The PDM maps compile with the numba backend.

The plot calls that produce the published figures are smoke-tested on a small
ensemble.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import popgames as pg  # noqa: E402

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "docs" / "examples"


def _load_example(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


centralized = _load_example("gne_energy_centralized")
distributed = _load_example("gne_energy_distributed")

# Centralized ground truth (paper, Section 6).
C_X_STAR = np.array([0.30, 0.35, 0.35])
C_QB_STAR = 0.5

# Distributed ground truth.
D_SIGMA_STAR = 0.55  # (total supply 2.2) / (4 neighborhoods)


def _centralized_sim(**kwargs):
    return pg.Simulator(
        population_game=centralized.population_game,
        payoff_mechanism=centralized.payoff_mechanism,
        revision_processes=centralized.revision_process,
        num_agents=1000,
        **kwargs,
    )


def _distributed_sim(**kwargs):
    return pg.Simulator(
        population_game=distributed.population_game,
        payoff_mechanism=distributed.payoff_mechanism,
        revision_processes=distributed.revision_processes,
        num_agents=[100] * distributed.P,
        **kwargs,
    )


def _distributed_kkt_price(x_star):
    """Common price mu* from the KKT conditions, as computed in the script."""
    P, a = distributed.P, distributed.a
    f_star = distributed.fitness_function(x_star.reshape(-1, 1)).reshape(P, 3)
    k, (i, j) = next(
        (k, np.flatnonzero(x_star[k] > 1e-6)[:2])
        for k in range(P)
        if (x_star[k] > 1e-6).sum() >= 2
    )
    return (f_star[k, i] - f_star[k, j]) / (a[i] - a[j])


class TestGneEnergyCentralizedExample(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_compute_gne_matches_paper(self):
        gne = centralized.population_game.compute_gne()
        np.testing.assert_allclose(gne.ravel(), C_X_STAR, atol=2e-3)
        self.assertAlmostEqual((centralized.a @ gne).item(), centralized.C, places=2)

    def test_closed_loop_converges_to_gne_and_grid_price(self):
        out = _centralized_sim().integrate_edm_pdm(
            t_span=(0, 150),
            x0=centralized.x0,
            q0=centralized.q0,
            output_trajectory=False,
        )
        np.testing.assert_allclose(out.x.ravel(), C_X_STAR, atol=1e-2)
        self.assertAlmostEqual(out.q[3].item(), C_QB_STAR, places=2)

    def test_ensemble_and_figure_plots(self):
        sim = _centralized_sim()
        ens = sim.run_ensemble(
            T_sim=10, num_runs=3, x0=centralized.x0, q0=centralized.q0, seed=0
        )
        self.assertEqual(ens.x.shape[:2], (3, 3))
        self.assertEqual(ens.q.shape[:2], (3, 4))
        ens.plot(
            plot_type="kpi",
            yscale="log",
            plot_deterministic_approximation=True,
            show=False,
        )
        ens.plot(
            plot_type="bands",
            variables=[],
            derived={
                "g": lambda run: centralized.a @ run.x - centralized.C,
                "q_b": lambda run: run.q[3:4],
            },
            reference={"g": 0.0, "q_b": C_QB_STAR},
            plot_deterministic_approximation=True,
            show=False,
        )

    @unittest.skipUnless(NUMBA_AVAILABLE, "numba is not installed")
    def test_maps_compile_with_numba_backend(self):
        sim = _centralized_sim(backend="numba", seed=0)
        self.assertEqual(sim.backend, "numba")
        sim.reset(x0=centralized.x0, q0=centralized.q0)
        out = sim.run(T_sim=5)
        np.testing.assert_allclose(out.x.sum(axis=0), 1.0)


class TestGneEnergyDistributedExample(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_variational_gne_balances_supply_and_demand(self):
        P = distributed.P
        x_star = distributed.population_game.compute_gne().reshape(P, 3)
        np.testing.assert_allclose(x_star.sum(axis=1), 1.0, atol=1e-6)
        demand = x_star @ distributed.a
        self.assertAlmostEqual(demand.sum(), distributed.b.sum(), places=6)
        self.assertAlmostEqual(demand.mean(), D_SIGMA_STAR, places=6)
        self.assertAlmostEqual(_distributed_kkt_price(x_star), 0.2456, places=3)

    def test_closed_loop_reaches_gne_and_consensus(self):
        P = distributed.P
        x_star = distributed.population_game.compute_gne()
        mu_star = _distributed_kkt_price(x_star.reshape(P, 3))

        out = _distributed_sim().integrate_edm_pdm(
            t_span=(0, 150),
            x0=distributed.x0,
            q0=distributed.q0,
            output_trajectory=False,
        )
        np.testing.assert_allclose(out.x, x_star, atol=5e-3)
        # Supply-demand residual vanishes.
        residual = (distributed.A_bar @ out.x).sum() - distributed.b.sum()
        self.assertAlmostEqual(residual, 0.0, places=2)
        # Consensus of the local aggregate estimates and of the local prices.
        np.testing.assert_allclose(out.q[0:4].ravel(), D_SIGMA_STAR, atol=5e-3)
        np.testing.assert_allclose(out.q[8:12].ravel(), mu_star, atol=5e-3)

    def test_ensemble_and_figure_plots(self):
        P, A_bar, b = distributed.P, distributed.A_bar, distributed.b
        sim = _distributed_sim()
        ens = sim.run_ensemble(
            T_sim=10, num_runs=3, x0=distributed.x0, q0=distributed.q0, seed=0
        )
        self.assertEqual(ens.x.shape[:2], (3, 3 * P))
        self.assertEqual(ens.q.shape[:2], (3, 16))
        ens.plot(
            plot_type="kpi",
            yscale="log",
            plot_deterministic_approximation=True,
            show=False,
        )
        axes = [plt.subplots()[1] for _ in range(3)]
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
            ax=axes,
            legend=False,
            show=False,
        )
        # The script relabels the first P labelled lines of each panel (one per provider).
        for ax in axes[:2]:
            labelled = [
                line for line in ax.get_lines() if not line.get_label().startswith("_")
            ]
            self.assertGreaterEqual(len(labelled), P)

    @unittest.skipUnless(NUMBA_AVAILABLE, "numba is not installed")
    def test_maps_compile_with_numba_backend(self):
        sim = _distributed_sim(backend="numba", seed=0)
        self.assertEqual(sim.backend, "numba")
        sim.reset(x0=distributed.x0, q0=distributed.q0)
        out = sim.run(T_sim=5)
        np.testing.assert_allclose(out.x.reshape(distributed.P, 3, -1).sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
