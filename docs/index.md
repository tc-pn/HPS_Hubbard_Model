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

The goal of this repo is to have some fun with numerical methods and approximations around the (for now) 1D Fermi-Hubbard model with hard limit conditions on the lattice.

### Physical model

The Fermi-Hubbard model consists in $M$ states of energy $E$, with $N$ fermions hopping from one state to one of its neighbours with probability $J$.
The fermions apply a coulombian force $U$ to each other. As of now, I suppose the range of this coulombian force to be $0$, i.e., only fermions on the same state are affected by each other through this force. The Pauli exclusion principle imposes that only particles of opposite spins can be on the same site $i$.

Denoting the creation and annihilation operators for a fermion of spin $\sigma$ at state $i$ as $\hat c_{i,\sigma}^\dagger$ and $\hat c_{i,\sigma}$ respectively, the corresponding Hamiltonian of the system is then is:

$$\hat H = - J \sum_{\langle i,j \rangle, \, \sigma \in \{\uparrow, \downarrow\}} \left( \hat c_{i,\sigma}^\dagger \hat c_{j,\sigma} + \hat c_{j,\sigma}^\dagger \hat c_{i,\sigma} \right) + U \sum_{i=1}^{M} \hat c_{i,\uparrow}^\dagger \hat c_{i,\downarrow}^\dagger \hat c_{i,\uparrow}  \hat c_{i,\downarrow},$$

where $\left\langle i,j \right\rangle$ designate neighboring sites : $j = i \pm 1$.

This model has been used as an approximation to decribe the physics of Hubbard insulators.

### Approaches

#### Exact solution

The exact solution is supposedly straightforward: if it is numerically tractable then one can brute force the EOMs derived from the Schrodinger equation. This is the so-called coupled cluster method.

This 'brute force' approach is very computationaly expensive, as the dimension of problem associated Hilbert space $\cal H$:

$$
{\rm dim} \left( \cal H \right) = \binom{M}{N_\uparrow} \binom{M}{N_\downarrow},
$$
with $N_\uparrow$, $N_\downarrow$ the number of spin up particle and spin down particle respectively, whose addition is equal to total particle number $N$ : $N = N_\uparrow + N_\downarrow$.

Denoting by $\left| \Psi (t) \right\rangle = \sum_i a_i(t) \left| \Phi_i \right\rangle$ the full quantum many-body state at time $t$ decomposed on the Slater determinants $\left| \Phi \right\rangle$, the EOMs on the coupled clusters channels can be expressed as:

$$
i \hbar \frac{\partial}{\partial t} \left| \Psi (t) \right\rangle = \hat H \left| \Psi (t) \right\rangle
$$

In this context, the states $\left| \Phi_i \right\rangle$ represent many-body Slater determinants states of the form:

$$
\left| \Phi_i \right\rangle = \left| \alpha_1 \alpha_2 \alpha_3 \dots \alpha_M \right\rangle_\uparrow \otimes \left| \beta_1 \beta_2 \beta_3 \dots \beta_M \right\rangle_\downarrow,
$$
with $\left\{ \alpha_{k}, \beta_k \right\} \in \{0, 1\}^2$ and condition $\sum_k \left( \alpha_k + \beta_k \right) = N_\uparrow + N_\downarrow = N$.

#### Mean Field

A common approximation scheme in many-body problems consists in replacing the exact Hamiltonian dynamics by the motion of particles interacting with the average of the particle-particle interactions : this is the mean-field (MF) approximation.

It leads to an effective Hamiltonian $h \left[ \rho(t) \right]$, where $\rho(t)$ is the one-body matrix at time $t$. The EOMs then read:

$$
i \hbar \frac{\partial}{\partial t} \rho(t) = \left[h \left[ \rho(t) \right], \rho(t) \right]
$$

The MF Hamiltonian is non-linear and it leads to self-consistent equations. It holds many interesting properties such as, e.g., restricting the dynamics of the system to Slater determinants spaces. The MF approximation is expected to work better for big systems.

This method is usually okay for relatively small times and little coupling between fermions (i.e., $U \ll J$), but quickly breaks apart when dynamical correlations (dissipative effetcs, superfluidity and so on) build up. This means that the mean-field approximation can work well on some qualitative properties or to find peaks of energy distributions in, e.g., RPA spectrum. However, it usually cannot yield accurate distribution widths of such spectra, meaning that one cannot derive precisely a characteristic decay time for a given state or collection of states.

Aassuming spin symmetry at initial time, the MF EOMs read at all times:

$$
i \hbar \frac{\partial}{\partial t}\rho_{ij} = -J \left(\rho_{i+1j} (1-\delta_{iN_s}) + \rho_{i-1j} (1-\delta_{i1}) - \rho_{ij+1} (1-\delta_{jN_s}) - \rho_{ij-1} (1-\delta_{j1}) \right) + U \rho_{ij} \left(\rho_{ii} - \rho_{jj}\right).
$$

#### SMF method

I think about Sakir Ayik for this one.

Many methods were devised to catch some of the dynamical correlations in Fermi systems. In one paper SEE REF, the author had the idea to replace the problem with several, less numerically intensive, simpler problems, and use ensemble statistics to get parts of the physics.

Denoting $\rho_0 = \rho\left(t_0 \right)$ the one-body density matrix at initial time, it consists in initializing $N$ trajectries with random initial conditions $\rho^{(n)}(t_0) = \rho_0 + \delta^{(n)} \rho_0$ following a random distribution with moments equals (if possible) to the quantum moments of the initial state, and transport them using the MF appproximation. The trajectories are then averaged to get the true trajectory.

Assuming that the initial state is a Slater determinant at zero or finite temperature, the one-body density is diagonal with eigenvalues $n_i\left(t_0\right)$. They represent the average number of particles occupying state $i$ and are called occupation numbers. The first two moments of the ensemble distribution of one-body density matrices at initial time are then written:

$$
\overline{\rho^{(n)}_{\alpha \beta}} = \delta_{\alpha \beta} n_\alpha,
$$

$$
\overline{ \delta  \rho^{(n)}_{\alpha \beta} \rho^{(n)}_{\gamma \delta} } =
\frac{1}{2}
\delta_{\alpha \delta}\delta_{\beta \gamma}\left[ n_\alpha (1-n_\beta) + n_\beta (1 - n_\alpha)\right],
$$

with $\delta_{\alpha \beta}$ the Kronecker delta symbol.

The EOMs for a given trajectory is given by:

$$
i \hbar \frac{\partial}{\partial t} \rho^{(n)}(t) = \left[h \left[ \rho^{(n)}(t) \right], \rho^{(n)}(t) \right].
$$

In the spin symmetric case, the EOMs read:

$$
i \hbar \dot{\rho}^{(n)}_{ij} = -J \left(\rho_{i+1j}^{(n)} (1-\delta_{iN_s}) + \rho_{i-1j}^{(n)} (1-\delta_{i1}) - \rho_{ij+1}^{(n)} (1-\delta_{jN_s}) - \rho_{ij-1}^{(n)} (1-\delta_{j1}) \right) + U \rho_{ij}^{(n)} \left(\rho_{ii}^{(n)} - \rho_{jj}^{(n)}\right),
$$

Taking the average, this leads to a hierarchy of EOMs involving the average one-body density matrix and the moments of the initial conditions distribution, acting as a correcting hierarchy of equations. Denoting $M_{1 \dots k}$ the $k^{\rm th}$ moment, and $t_i$, $\tilde v_{ij}$ the kinetic energy acting on the $i^{th}$ particle and the two-body potential acting on particles $i$ and $j$, the hierarchy reads:

$$
i \hbar \dot \rho_1  =  \left[ t_1 , \rho_1 \right] +  { \rm Tr}_2  \left[  \tilde v_{12}, M_{12} \right],
$$

$$
i\hbar \frac{\rm d}{{\rm d}t} M_{12}(t) = \left[ t_{1} + t_{2} , M_{12} \right] + {\rm Tr}_3 \left[ (\tilde v_{13} + \tilde v_{23}) ,  M_{123}  \right].
$$

and so on.

#### HPS method

I'll write on that later.

### Numerical approaches

#### Solver(s)

I think i will begin by using the usual scipy integrators and i'll see from there.
For numerical implementations i will fix $\hbar = 1$.

##### Exact approach and Crank-Nicholson scheme

Solving the exact many-body Schrodinger equation on $\left| \Psi(t) \right\rangle$ is equivalent to solve a of equations on the array of $\left\{a_i(t)\right\}_i$. It then reads:

$$
i \frac{\partial}{\partial t} \left( \right) = \hat H \left( \right)
$$

A numerical scheme solving this equation must conserve both time-reversal symmetry and conservation of probabilities. A possible explicit scheme respecting these properties is the Crank-Nicholson schema:

$$
i \frac{\partial}{\partial t}
\begin{pmatrix}
a_1(t) \\
\vdots \\
a_{N_{\cal H}}(t)
\end{pmatrix}
=
\frac{1 - i {\rm d}t \hat H}{1 + i {\rm d}t \hat H}
\begin{pmatrix}
a_1(t) \\
\vdots \\
a_{N_{\cal H}}(t)
\end{pmatrix}
$$
with $N_{\cal H}$ the dimension of the Hilbert space $\cal H$ describing the system.

##### Split Operator method

#### Parallelization

#### Randomness

#### Matrix arithmetics
