# GNE seeking in demand-side energy management

These examples accompany the tutorial *Generalized Nash Equilibrium Seeking in Population Games: A Tutorial*
(Martinez-Piazuelo, Ocampo-Martinez, and Quijano). They show how to steer a population game to a (variational)
generalized Nash equilibrium (GNE) with a payoff dynamics model (PDM) that enforces coupling constraints, first with
a centralized payoff provider and then with distributed providers that communicate over a network.

## Centralized enforcement of a grid cap

A community of households (one population) chooses among three consumption profiles with energy intensities
$\mathbf{a} = (0.3, 0.6, 1.0)$ and fitness $\mathbf{f}(\mathbf{x}) = \mathbf{u} - \mathbf{x}$, with
$\mathbf{u} = (1.0, 1.2, 1.4)$. The grid caps the average power draw, $\mathbf{a}^\top\mathbf{x} \leq 0.65$. The
grid operator broadcasts the payoff

$$
\mathbf{p} = \alpha_0 \mathbf{f}(\mathbf{x}) + \alpha_1 \mathbf{q}_a - \mathbf{a}\, q_b,
$$

where $\mathbf{q}_a$ is a smoothed fitness and $q_b \geq 0$ is a price that grows while the cap is violated. The
unique GNE is $\mathbf{x}^* = (0.30, 0.35, 0.35)$, with price $q_b^* = 0.5$.

```{literalinclude} ../../examples/gne_energy_centralized.py
:language: python
:linenos:
```

The finite-agent runs (bands) follow the deterministic approximation (dotted) and approach the GNE:

```{image} ../_static/gne_energy_centralized_kpi.png
:width: 70%
:align: center
:alt: Distance to the GNE over time
```

The cap is only enforced *asymptotically*: the price starts at zero, so the cap is exceeded for a while before
$q_b$ grows enough to bring the demand back.

::::{grid} 2
:::{grid-item}
```{image} ../_static/gne_energy_centralized_constraint_g.png
:alt: Grid constraint over time
```
:::
:::{grid-item}
```{image} ../_static/gne_energy_centralized_constraint_q_b.png
:alt: Grid price over time
```
:::
::::

## Distributed providers on a ring

Four neighborhoods (populations) have aggregative fitness
$\mathbf{f}^k(\mathbf{x}) = \mathbf{u}^k - \mathbf{x}^k - c\,\mathbf{a}\,\sigma(\mathbf{x})$, where
$\sigma(\mathbf{x}) = \frac{1}{4}\sum_\ell \mathbf{a}^\top\mathbf{x}^\ell$ is the average demand of the community, and
must match the supply: $\sum_k (\mathbf{a}^\top\mathbf{x}^k - b^k) = 0$. Each neighborhood has its own payoff
provider, which knows only its local state $\mathbf{x}^k$ and share $b^k$, and talks only to its two neighbors on a
ring. Each provider estimates $\sigma(\mathbf{x})$ with a proportional-integral consensus estimator and keeps a local
price; the prices reach consensus on the common Lagrange multiplier, so the community reaches the variational GNE.

```{literalinclude} ../../examples/gne_energy_distributed.py
:language: python
:linenos:
```

```{image} ../_static/gne_energy_distributed_kpi.png
:width: 70%
:align: center
:alt: Distance to the variational GNE over time
```

::::{grid} 3
:::{grid-item}
```{image} ../_static/gne_energy_distributed_consensus_sigma_hat.png
:alt: Local estimates of the average demand
```
:::
:::{grid-item}
```{image} ../_static/gne_energy_distributed_consensus_price.png
:alt: Local prices reaching consensus
```
:::
:::{grid-item}
```{image} ../_static/gne_energy_distributed_consensus_residual.png
:alt: Supply-demand residual
```
:::
::::
