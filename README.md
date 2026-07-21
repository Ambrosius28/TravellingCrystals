# Active Phase-Field-Crystal (PFC) Model — Menzel & Löwen

**Reference:** A. M. Menzel and H. Löwen, *"Traveling and resting crystals in active systems"*, Phys. Rev. Lett. 110, 055702 (2013).

This code uses the same **semi-implicit pseudo-spectral (IMEX)** philosophy from Section 2.7 of the lecture notes *"Computer Simulations in Statistical Mechanics"*), just applied to the coupled PDE system of the active PFC model instead of the scalar Cahn-Hilliard equation.

## Table of contents

1. [The model](#the-model)
2. [Discretization — semi-implicit pseudo-spectral (IMEX)](#discretization--semi-implicit-pseudo-spectral-imex)
3. [Code structure](#code-structure)
4. [How the algorithm works, step by step](#how-the-algorithm-works-step-by-step)
5. [Running a simulation](#running-a-simulation)

---

## The model

Two coupled fields on a 2D periodic domain:

- $\psi_1(\mathbf{r},t)$ — **conserved** scalar density-fluctuation field, with total density $\psi = \bar\psi + \psi_1$
- $\mathbf{P}(\mathbf{r},t) = (P_x, P_y)$ — **non-conserved** polarization vector field

Dynamic equations (Menzel & Löwen, Eqs. (1)–(2)):

$$
\begin{cases}
\partial_t \psi_1 = \nabla^2\dfrac{\delta\mathcal F}{\delta \psi_1} - v_0\,\nabla\cdot\mathbf P, \qquad v_0\in \mathbb{R}\\[1em]
\partial_t \mathbf P = \nabla^2\dfrac{\delta\mathcal F}{\delta \mathbf P} - D_r\dfrac{\delta\mathcal F}{\delta \mathbf P} - v_0\,\nabla \psi_1
\end{cases}
$$

Free energy (Menzel & Löwen, Eqs. (3)–(4)):

$$
\mathcal F = \mathcal F_{pfc} + \mathcal F_{\mathbf P} =\int d^2r\left\{\tfrac12\psi\big[\varepsilon+(1+\nabla^2)^2\big]\psi + \tfrac14\psi^4\right\} + \int d^2r\left\{\tfrac12 C_1 \mathbf P^2 + \tfrac14 C_4(\mathbf P^2)^2\right\}, \qquad \psi=\bar\psi+\psi_1,\quad C_1,C_4\in \mathbb{R}
$$

Functional derivatives:

$$
\begin{cases}
\dfrac{\delta \mathcal F}{\delta \psi_1} = \big[\varepsilon+(1+\nabla^2)^2\big]\psi + \psi^3, \\[1em]
\dfrac{\delta \mathcal F}{\delta \mathbf P} = C_1\mathbf P + C_4|\mathbf P|^2\mathbf P
\end{cases}
$$

Inserting these gives the explicit PDEs actually solved by the code:

$$
\begin{cases}
\partial_t \psi_1 = \nabla^2\Big\{\big[\varepsilon+(1+\nabla^2)^2\big]\psi + \psi^3\Big\} - v_0\,\nabla\cdot\mathbf P\\[1em]
\partial_t \mathbf P = \nabla^2\Big\{C_1\mathbf P + C_4|\mathbf P|^2\mathbf P\Big\} - D_r\Big\{C_1\mathbf P + C_4|\mathbf P|^2\mathbf P\Big\} - v_0\,\nabla \psi_1
\end{cases}
$$

For $v_0=0$ the $\psi_1$-equation decouples and reduces **exactly** to the ordinary equilibrium PFC model — the operator $(1+\nabla^2)^2$ is simply a different (6th-order) linear operator than the $-\kappa\nabla^2$ used in the Cahn-Hilliard equation.

---

## Discretization — semi-implicit pseudo-spectral (IMEX)

Same idea as Eq. (52) of the lecture notes / the Cahn-Hilliard scheme: split each equation into a **linear, stiff** part (treated implicitly) and a **nonlinear / off-diagonal coupling** part (treated explicitly).

In Fourier space, with $K^2 = |\mathbf k|^2 = k_x^2+k_y^2$:

$$
\varepsilon+(1+\nabla^2)^2 \;\longrightarrow\; \varepsilon + (1-K^2)^2 =: L_{pfc}(\mathbf k)
$$

### $\psi_1$-equation

$$
\partial_t \hat\psi_1 = -K^2 L_{pfc}(\mathbf k)\,\hat\psi \;-\; K^2\,\widehat{\psi^3} \;-\; v_0\, i(k_x\hat P_x+k_y\hat P_y)
$$

The term $-K^2 L_{pfc}(\mathbf k)\hat\psi$ is **linear and stiff** ($\propto k^6$ at large $k$) $\Rightarrow$ implicit (backward Euler), exactly as $-\kappa\nabla^4\phi$ was for Cahn-Hilliard. The cubic term $\psi^3$ and the coupling term $v_0\nabla\cdot\mathbf P$ are nonlinear/off-diagonal $\Rightarrow$ explicit.

$$
\hat\psi_1^{\,n+1} = \frac{\hat\psi_1^{\,n} - \Delta t\,K^2\,\widehat{\psi^3}^{\,n} - \Delta t\,v_0\,i(k_x\hat P_x^{\,n}+k_y\hat P_y^{\,n})}{1+\Delta t\,K^2\big(\varepsilon+(1-K^2)^2\big)}
$$

### $\mathbf P$-equation (component-wise, identical form for $P_x$ and $P_y$)

$$
\partial_t \hat{\mathbf P} = -(K^2+D_r)\,C_1\,\hat{\mathbf P} \;-\; (K^2+D_r)\,C_4\,\widehat{|\mathbf P|^2\mathbf P} \;-\; v_0\, i\mathbf k\,\hat\psi_1
$$

The $C_1$-term is linear/stiff $\Rightarrow$ implicit; the quartic term and the coupling to $\psi_1$ are nonlinear/off-diagonal $\Rightarrow$ explicit.

$$
\hat{\mathbf P}^{\,n+1} = \frac{\hat{\mathbf P}^{\,n} - \Delta t\,(K^2+D_r)\,C_4\,\widehat{|\mathbf P|^2\mathbf P}^{\,n} - \Delta t\,v_0\,i\mathbf k\,\hat\psi_1^{\,n}}{1+\Delta t\,C_1(K^2+D_r)}
$$

**Algorithm per timestep:**
1. IFFT $\hat\psi_1,\hat P_x,\hat P_y$ → real space
2. Evaluate the nonlinear terms $\psi^3$ and $|\mathbf P|^2\mathbf P$ in real space
3. FFT them back
4. Update $\hat\psi_1,\hat P_x,\hat P_y$ with the IMEX formulas above

Two practical points the code adds on top of this derivation:

- **Dealiasing.** $\psi^3$ and $|\mathbf P|^2\mathbf P$ are cubic products computed pseudo-spectrally; on a finite grid this generates Fourier content beyond the resolved band that folds back (aliases) onto low wavenumbers. A **2/3-rule** mask (zeroing modes with $|k_x|$ or $|k_y|$ above 2/3 of the Nyquist wavenumber) is applied to every nonlinear term to remove this.
- **Re-realification every step.** The FFT round-trip accumulates tiny floating-point imaginary-part noise in $\hat\psi_1,\hat P_x,\hat P_y$. Left unchecked, this noise is fed into a linearly *unstable* mode (the whole point of the PFC instability) and grows until it overflows. The code avoids this by keeping $\psi_1, P_x, P_y$ in **real space** as the source of truth between steps, re-transforming to Fourier space fresh at the start of every iteration (`fft`) and discarding the imaginary part when transforming back (`real.(ifft(...))`).

---

## Code structure

| File | Role |
|---|---|
| `ActivePFC_MenzelLowen.jl` | Main script: defines the grid/initial-condition/nonlinear-term/timestep functions, the time-stepping loop (`solve_active_pfc_2d`), sets the simulation parameters, and runs the simulation. **Run this first.** |
| `other_functions.jl` | Diagnostics: `free_energy`, `total_mass`, `polarization_rms`. Included automatically by `ActivePFC_MenzelLowen.jl` via `include("other_functions.jl")`. |
| `plots.jl` | Visualization: snapshot heatmaps of $\psi_1$, an animated GIF, and the $F(t)$/$M(t)$/$P_{rms}(t)$ diagnostic plots. **Run this after** `ActivePFC_MenzelLowen.jl`, in the same session, since it uses the `sol` and `parameters` variables produced there. |

## Running a simulation

1. **Open `ActivePFC_MenzelLowen.jl`** and edit the `parameters` NamedTuple to set up your simulation, e.g.:

   ```julia
   parameters = (
       Nx     = 150,          # number of spatial nodes in x direction
       Ny     = 150,          # number of spatial nodes in y direction
       Lx     = 2π * 10,      # domain side length (≈10 PFC lattice wavelengths, q0=1)
       Ly     = 2π * 10,
       psi_bar   = -0.4,      # average density  ψ̄
       epsilon   = -0.98,     # temperature-like parameter ε
       C1        = 0.2,       # polarization stiffness C1
       C4        = 0.0,       # quartic polarization coupling C4
       Dr        = 0.5,       # rotational diffusion coefficient
       v0        = 1.9,       # self-propulsion speed
       dt        = 0.01,      # timestep
       T         = 188.0,     # total simulation time
       nsnapshots = 100,      # number of snapshots to save
       seed       = 1234,     # RNG seed for the initial random perturbation
       amplitude_psi = 0.05,  # amplitude of initial random ψ1 perturbation
       amplitude_P   = 0.02,  # amplitude of initial random P perturbation
   )
   ```

   The default values reproduce the **traveling lamellar** example from Menzel & Löwen's Fig. 2(d): $(\bar\psi,\varepsilon,C_1,C_4)=(-0.4,-0.98,0.2,0)$, $D_r=0.5$. Some other regimes from the same figure, at fixed $(\bar\psi,\varepsilon,C_1,C_4)$:

   | `v0` | Phase (paper Fig. 2) |
   |---|---|
   | 0.1 | (a) resting hexagonal |
   | 0.5 | (b) traveling hexagonal |
   | 1.0 | (c) traveling quadratic |
   | 1.9 | (d) traveling lamellar |

2. **Run the file:**

   ```julia
   julia> include("ActivePFC_MenzelLowen.jl")
   ```

   This runs the simulation and leaves the result in a variable called `sol` (with fields `sol.snapshots_psi`, `sol.snapshots_Px`, `sol.snapshots_Py`, `sol.times`, `sol.F`, `sol.M`, `sol.Prms`), plus the `parameters` NamedTuple, both available in your Julia session.

3. **Run `plots.jl`, in the same session:**

   ```julia
   julia> include("plots.jl")
   ```

   This produces:
   - a grid of snapshot heatmaps of $\psi_1(x,y)$ at the saved times;
   - (optionally, if uncommented) an animated GIF of the time evolution and a polarization-field quiver overlay;
   - the $F(t)$ and $M(t)$ diagnostic plots, saved to `Plots/active_pfc_diagnostics.png`.

   `plots.jl` reads directly from `sol` and `parameters`, so it must be run *after* `ActivePFC_MenzelLowen.jl` in the same Julia session (it is not a standalone script).

### Sanity checks while experimenting

- $M(t)$ should stay $\approx 0$ for **any** $v_0$ (mass conservation is structural — see the theory section).
- $F(t)$ should decrease monotonically only for $v_0=0$; for $v_0>0$ it is allowed to plateau or fluctuate, since the active terms drive the system out of equilibrium.
- If you see `NaN`, the run will stop immediately and print the step/time it happened at — try a smaller `dt`, a smaller `v0`, or check that `Nx, Ny` resolve the lattice wavelength ($2\pi/q_0=2\pi$) finely enough.
