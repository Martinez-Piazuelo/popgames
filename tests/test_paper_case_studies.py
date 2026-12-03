"""Regression tests for the case studies of the PopGames paper.

The usage examples ``docs/examples/economic_dispatch.py``,
``docs/examples/data_center_thermal.py`` and ``docs/examples/custom_protocol.py``
reproduce results of the paper. These tests mirror each script (same data, same
API calls) and pin the results it reports, so the published examples stay
reproducible as ``popgames`` evolves:

  * Case Study I (economic dispatch): the closed-form equilibrium x* satisfies the
    power balance and equalizes the fitness, ``compute_gne`` recovers it, and the
    Smith, BNN and Replicator dynamics approach it from the DG3 vertex.
  * Case Study II (data center): x* keeps every zone at T_set, and the
    deterministic ensemble brings all zone temperatures close to T_set in 60 min.
  * Custom protocol: a user subclass of ``RevisionProtocolABC`` re-implementing the
    replicator gives the same trajectory as the built-in one, and falls back to
    the numpy backend when the numba backend is requested.

The figure-producing plot calls are also smoke-tested, since a change in the
plotting API would break the scripts as well.

If you change one of the scripts, update the matching test here.
"""

from __future__ import annotations

import importlib.util
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import popgames as pg  # noqa: E402
from popgames.plotting import add_shared_legend  # noqa: E402
from popgames.revision_protocol import (  # noqa: E402
    Replicator,
    RevisionProtocolABC,
)

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None

# --- Case Study I: economic dispatch (mirrors docs/examples/economic_dispatch.py) ---
ED_P_MAX = np.array([[2.0], [3.0], [5.5]])
ED_C = np.array([[1.2], [0.5], [0.15]])
ED_P_D = 5.5
ED_X0 = np.array([[0.1], [0.1], [0.8]]) * ED_P_D


def _ed_x_star():
    mu = (ED_P_MAX.sum() - ED_P_D) / (ED_P_MAX / ED_C).sum()
    return ED_P_MAX * (1 - mu / ED_C), mu


def _ed_fitness(x):
    return ED_C * (1 - x / ED_P_MAX)


def _ed_potential(x):
    return np.array([[np.sum(ED_C * (x - x**2 / (2 * ED_P_MAX)))]])


def _ed_game():
    return pg.SinglePopulationGame(
        num_strategies=3,
        fitness_function=_ed_fitness,
        mass=ED_P_D,
        fitness_lipschitz_constant=float(np.max(ED_C / ED_P_MAX)),
    )


def _ed_sim(protocol):
    return pg.Simulator(
        population_game=_ed_game(),
        payoff_mechanism=pg.PayoffMechanism(h_map=_ed_fitness, n=3),
        revision_processes=pg.PoissonRevisionProcess(1, protocol),
        num_agents=500,
        seed=0,
    )


# --- Case Study II: data center (mirrors docs/examples/data_center_thermal.py) ---
DC_N = 6
DC_T_AMB, DC_T_SET, DC_SIGMA = 25.0, 30.0, 2.0
DC_K = np.array([[2.0], [1.7], [2.5], [1.8], [2.2], [1.6]])
DC_Q = DC_K * (42.0 - DC_T_AMB)
DC_X_STAR = DC_Q - DC_K * (DC_T_SET - DC_T_AMB)
DC_C_TOTAL = float(DC_X_STAR.sum())
DC_ALPHA, DC_BETA = 0.5, 0.1
DC_M = 20


def _dc_temperature(x):
    return DC_T_AMB + (DC_Q - x) / DC_K


def _dc_fitness(x):
    return np.exp(-((_dc_temperature(x) - DC_T_SET) ** 2) / (2 * DC_SIGMA**2))


def _dc_w_map(q, x):
    return DC_ALPHA * (x - DC_X_STAR) - DC_BETA * q


def _dc_h_map(q, x):
    return _dc_fitness(x) - q


def _dc_ensemble():
    sim = pg.Simulator(
        population_game=pg.SinglePopulationGame(
            num_strategies=DC_N, fitness_function=_dc_fitness, mass=DC_C_TOTAL
        ),
        payoff_mechanism=pg.PayoffMechanism(
            h_map=_dc_h_map, w_map=_dc_w_map, n=DC_N, d=DC_N
        ),
        revision_processes=pg.PoissonRevisionProcess(1, pg.protocol.Smith(scale=0.01)),
        num_agents=500,
    )
    rng = np.random.default_rng(0)
    x0s = rng.dirichlet(np.ones(DC_N), size=DC_M).reshape(DC_M, DC_N, 1) * DC_C_TOTAL
    return sim.integrate_ensemble(
        T_sim=60,
        x0=x0s,
        q0=np.zeros((DC_M, DC_N, 1)),
        t_eval=np.linspace(0, 60, 500),
    )


# --- Custom protocol (mirrors docs/examples/custom_protocol.py) ---
RPS_A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
RPS_X0 = np.array([0.5, 0.3, 0.2]).reshape(3, 1)


class MyReplicator(RevisionProtocolABC):
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, p, x):
        return self.scale * (x / x.sum()) * np.maximum(p - p.T, 0)


def _rps_fitness(x):
    return np.dot(RPS_A, x)


def _rps_sim(protocol, **kwargs):
    return pg.Simulator(
        population_game=pg.SinglePopulationGame(
            num_strategies=3, fitness_function=_rps_fitness
        ),
        payoff_mechanism=pg.PayoffMechanism(h_map=_rps_fitness, n=3),
        revision_processes=pg.PoissonRevisionProcess(
            Poisson_clock_rate=1, revision_protocol=protocol
        ),
        num_agents=1000,
        **kwargs,
    )


class TestEconomicDispatchCaseStudy(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_closed_form_equilibrium(self):
        x_star, mu = _ed_x_star()
        # Power balance and inactive capacity bounds.
        self.assertAlmostEqual(x_star.sum(), ED_P_D)
        self.assertTrue(np.all(x_star > 0))
        self.assertTrue(np.all(x_star < ED_P_MAX))
        # Interior NE: every generator has the same fitness, equal to mu.
        np.testing.assert_allclose(_ed_fitness(x_star), mu)
        np.testing.assert_allclose(
            x_star.ravel(), [1.812030, 2.323308, 1.364662], atol=1e-6
        )

    def test_compute_gne_matches_closed_form(self):
        x_star, _ = _ed_x_star()
        np.testing.assert_allclose(_ed_game().compute_gne(), x_star, atol=1e-4)

    def test_deterministic_dynamics_approach_equilibrium(self):
        x_star, _ = _ed_x_star()
        # Smith converges tightly within the plotted horizon; BNN and Replicator
        # are still approaching x* at t=300.
        for protocol, atol in [
            (pg.protocol.Smith(scale=0.1), 1e-3),
            (pg.protocol.BNN(scale=0.1), 5e-2),
            (pg.protocol.Replicator(scale=0.1), 5e-2),
        ]:
            with self.subTest(protocol=type(protocol).__name__):
                out = _ed_sim(protocol).integrate_edm_pdm(
                    t_span=(0, 300), x0=ED_X0, output_trajectory=False
                )
                np.testing.assert_allclose(out.x.sum(), ED_P_D, rtol=1e-6)
                np.testing.assert_allclose(out.x, x_star, atol=atol)

    def test_finite_agent_run_and_ternary_plot(self):
        x_star, _ = _ed_x_star()
        sim = _ed_sim(pg.protocol.Smith(scale=0.1))
        sim.reset(x0=ED_X0)
        out = sim.run(T_sim=300)
        np.testing.assert_allclose(out.x.sum(axis=0), ED_P_D)
        np.testing.assert_allclose(out.x[:, [-1]], x_star, atol=5e-2)

        fig, ax = plt.subplots()
        sim.plot(
            plot_type="ternary",
            ax=ax,
            plot_deterministic_approximation=True,
            potential_function=_ed_potential,
            scale=30,
            legend=False,
        )
        add_shared_legend(fig, loc="lower center", bbox_to_anchor=(0.5, 1.03))


class TestDataCenterCaseStudy(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_reference_allocation_keeps_zones_at_setpoint(self):
        np.testing.assert_allclose(_dc_temperature(DC_X_STAR), DC_T_SET)
        np.testing.assert_allclose(_dc_fitness(DC_X_STAR), 1.0)
        self.assertAlmostEqual(DC_C_TOTAL, 141.6)

    def test_ensemble_temperatures_reach_setpoint_and_plot(self):
        ens = _dc_ensemble()
        self.assertEqual(ens.x.shape, (DC_M, DC_N, 500))
        self.assertEqual(ens.q.shape, (DC_M, DC_N, 500))
        # Cooling capacity is conserved along every run.
        np.testing.assert_allclose(ens.x.sum(axis=1), DC_C_TOTAL, rtol=1e-6)
        # All zone temperatures end within 0.5 degC of the setpoint (about 0.2 now).
        temps = DC_T_AMB + (DC_Q.ravel() - ens.final().x) / DC_K.ravel()
        self.assertLess(np.abs(temps - DC_T_SET).max(), 0.5)

        fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
        ens.plot(
            plot_type="bands",
            statistic="mean_std",
            num_std=(1,),
            layout="per_strategy",
            variables=[],
            derived={"T": lambda run: _dc_temperature(run.x)},
            reference={"T": DC_T_SET},
            ax=axes,
        )


class TestCustomProtocolExample(unittest.TestCase):
    def test_custom_replicator_matches_builtin(self):
        t_eval = np.linspace(0, 30, 301)
        results = {
            name: _rps_sim(protocol).integrate_edm_pdm(
                t_span=(0, 30), x0=RPS_X0, t_eval=t_eval
            )
            for name, protocol in [
                ("custom", MyReplicator(scale=0.5)),
                ("builtin", Replicator(scale=0.5)),
            ]
        }
        np.testing.assert_allclose(
            results["custom"].x, results["builtin"].x, atol=1e-10
        )

    @unittest.skipUnless(NUMBA_AVAILABLE, "numba is not installed")
    def test_custom_protocol_falls_back_to_numpy_backend(self):
        with self.assertLogs("popgames.simulator", level="WARNING"):
            sim = _rps_sim(MyReplicator(scale=0.5), backend="numba", seed=0)
        self.assertEqual(sim.backend, "numpy")
        sim.reset(x0=RPS_X0)
        out = sim.run(T_sim=2)
        np.testing.assert_allclose(out.x.sum(axis=0), 1.0)


if __name__ == "__main__":
    unittest.main()
