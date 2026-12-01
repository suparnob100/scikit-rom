# Energy closure experiments

Numerical experiments on `skrom.workflow.energy_closure`, the mode selection criterion of
Bhattacharyya and Cusumano (J. Vib. Acoust. 2021; Int. J. Non-Linear Mech. 2025), outside the
steady-state beam vibration it was developed for. Each script compares the dimension chosen by
energy closure and by the variance criterion with the error of a Galerkin ROM of that dimension.

| Script | Problem | Needs |
|---|---|---|
| `burgers_kick.py` | Burgers from rest, narrow source at x = 0.3 pulsed every 0.1, nu in [0.002, 0.005] | nothing (self-contained) |
| `burgers_energy.py` | smooth viscous Burgers, sine initial condition, no source | the studio study `problem_burgers_gnat` with its snapshots |
| `beam_energy.py` | transient 3D linear-elastic cantilever (10 x 1 x 1 bar, 40 x 4 x 4 hexahedra, 3,075 dofs; clamped at x = 0, stiffer half x <= 5), Rayleigh damping C = 0.001 M + 0.1 K, end traction -1e5 sin(3 pi t) in y, from rest; E, nu varied | the studio study `problem_beam_vibration` with its snapshots |
| `heat_energy.py` | linear transient heat conduction with a source (first order in time) | the studio study `problem_transient_heat` with its snapshots |
| `residual_check.py` | projected full-order residual (Euclidean and dual norms) against energy closure, on the beam or heat study | either of those studies with its snapshots |

Run:

```
python burgers_kick.py results/burgers_kick.json
# the study folders are in this directory; make their snapshots first, in each folder:
#   python -m skrom.studio.worker mesh studio/_opts_mesh.json
#   python -m skrom.studio.worker fom  studio/_opts_fom.json
cd problem_burgers_gnat   && python ../burgers_energy.py out.json
cd problem_beam_vibration && python ../beam_energy.py out.json
cd problem_transient_heat && python ../heat_energy.py out.json
cd problem_beam_vibration && python ../residual_check.py out.json
```

## Results (in `results/`)

Tolerance 1e-4 for both criteria; ROM error is the mean relative error over the test runs.

| Problem | Variance: modes, ROM error | Energy closure: modes, ROM error |
|---|---|---|
| Transient beam | 4, 8.8 % | 10, 0.023 % |
| Kicked Burgers | 18, about 0.7 % | 33, about 0.07 % |
| Smooth Burgers | 9, 0.002 % | 5, 0.22 % |
| Transient heat | 2, 0.20 % | 3, 0.012 % |

- With localized or impulsive forcing, the energy errors (dissipation above all) are one to two
  orders of magnitude larger than the variance error, and energy closure keeps the modes the ROM needs.
- Without it (smooth Burgers) both criteria track ROM accuracy; the tolerances are not comparable,
  because energy is quadratic in the field.
- A strict balance residual (work input minus dissipation minus stored-energy change, evaluated on
  the subspace) was also tested. It flattens at the full-order model's own numerical imbalance
  (7.5e-5 for the beam, 2 % and 14.5 % for the two Burgers cases) and can dip below a tolerance by
  cancellation, so it is not used. A convergence error for the stored energy never changed the
  selected dimension. `energy_closure` therefore implements the 2025 convergence rule only.

## How the energies are evaluated

The energies are the study's own finite-element forms evaluated on the projected field:
`W_d = int v^T C v dt` is the damping bilinear form at the velocity, and `W_f = int f^T v dt` is the
load linear form at the velocity, with `C` and `f` assembled by scikit-fem. On the first `P` modes
they become `a^T (V^T C V) a` and `(V^T f) . a`, the reduced operators of the Galerkin ROM.
For a first-order system (`M u' + K u = f`) the field is the state and the dissipative operator is
the stiffness (diffusion) matrix. `beam_energy.py` and `heat_energy.py` use the matrices and load
vectors assembled from the study's forms. The two
Burgers scripts assemble the P1 mass, stiffness and convection terms directly in NumPy;
`burgers_energy.py` checks that this reproduces the stored full-order run to round-off.

These are small studies (one or two parameters) with Galerkin ROMs. They show that the criterion carries over;
they do not establish it in general.
