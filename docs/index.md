# Fermi-Hubbard Dynamics Solver

This project is about implementing the Fermi-Hubbard model equations of motion following : the exact result if possible, the Stochastic Mean-Field method (SMF) and finally the Hybrid Phase-Space method (HPS).

## Getting started

### Requirements

- Python = 3.14
- [uv](https://docs.astral.sh/uv/) for dependency management
- Git (to clone the repository)

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/tc-pn/HPS_Hubbard_Model.git
cd HPS_Hubbard_Model
uv sync
```

## Overview

The goal of this repo is to have some fun with numerical methods and approximations around the (for now) 1D Fermi-Hubbard model.

### Physical model

The Fermi-Hubbard model consists in $M$ states of energy $E$, with $N$ fermions hopping from one state to one of its neighbours with probability $J$.
The fermions apply a coulombian force $U$ to each other. As of now, I suppose the range of this coulombian force to be $0$, i.e., only fermions on the same state are affected by each other through this force. he Pauli exclusion principle imposes that only particles of opposite spins can be on the same site $i$.

Denoting the creation and annihilation operators for a fermion of spin $\sigma$ at state $i$ as $c_{i,\sigma}^\dagger$ and $c_{i,\sigma}$ respectively, the corresponding Hamiltonian of the system is then is:

$$\hat H = J \sum_{\langle i,j \rangle, \, \sigma \in \{\uparrow, \downarrow\}} \left( \hat c_{i,\sigma}^\dagger \hat c_{j,\sigma} + \hat c_{j,\sigma}^\dagger \hat c_{i,\sigma} \right) + U \sum_{i=1}^{M} \hat c_{i,\uparrow}^\dagger \hat c_{i,\uparrow} \hat c_{i,\downarrow}^\dagger \hat c_{i,\downarrow}$$

This model has been used as an approximation to decribe the physics of Hubbard insulators.

### Approaches

#### Exact solution

The exact solution is supposedly straightforward: if it is numerically tractable then one can brute force the EOMs derived from the Schrodinger equation. This is the so-called coupled cluster method.

#### Mean Field

A common approximation scheme in many-body problems consists in replacing the exact Hamiltonian dynamics by the motion of particles interacting with the average of the particle-particle interactions : this is the mean-field (MF) approximation.

It leads to an effective Hamiltonian $h \left[ \rho(t) \right]$, where $\rho(t)$ is the one-body matrix at time $t$. The EOMs then read:

$$
i \hbar \frac{\partial}{\partial t} \rho(t) = \left[h \left[ \rho(t) \right], \rho(t) \right]
$$

The MF Hamiltonian is non-linear and it leads to self-consistent equations. It holds many interesting properties such as, e.g., restricting the dynamics of the system to Slater determinants spaces. The MF approximation is expected to work better for big systems.

This method is usually okay for relatively small times and little coupling between fermions (i.e., $U \ll J$), but quickly breaks apart when dynamical correlations (dissipative effetcs, superfluidity and so on) build up. This means that the mean-field approximation can work well on some qualitative properties or to find peaks of energy distributions in, e.g., RPA spectrum. However, it usually cannot yield accurate distribution widths of such spectra, meaning that one cannot derive precisely a characteristic decay time for a given state or collection of states.

I should put some references somewhere.

In the case of the 1D Fermi-Hubbard model, the EOMs read:


#### SMF method

I think about Sakir Ayik for this one.

Many methods were devised to catch some of the dynamical correlations in Fermi systems. In one paper SEE REF, the author had the idea to replace the problem with several, less numerically intensive, simpler problems, and use ensemble statistics to get parts of the physics.

Denoting $\rho_0 = \rho\left(t_0 \right)$ the one-body density matrix at initial time, it consists in initializing $N$ trajectries with random initial conditions $\rho^{(n)}(t_0) = \rho_0 + \delta^{(n)} \rho_0$ following a random distribution with moments equals (if possible) to the quantum moments of the initial state, and transport them using the MF appproximation. The trajectories are then averaged to get the true trajectory.

The EOMs for a given trajectory is then:

$$
i \hbar \frac{\partial}{\partial t} \rho^{(n)}(t) = \left[h \left[ \rho^{(n)}(t) \right], \rho^{(n)}(t) \right]
$$

Taking the average, this leads to a hierarchy of EOMs involving the average one-body density matrix and the moments of the initial conditions distribution, acting as a corrceting hierarchy of equations. Denoting $M_{1 \dots k}$ the $k^{\rm th}$ moment, the hierarchy reads:

flemme d'écrire un peu pour le moment

#### HPS method

### Numerical approaches

#### Parallelization

#### Randomness

#### Matrix arithmetics
