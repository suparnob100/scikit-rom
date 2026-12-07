# Energy closure experiments

Numerical experiments on `skrom.workflow.energy_closure`, the subspace-dimension estimate of
Bhattacharyya and Cusumano (J. Vib. Acoust. 2021; Int. J. Non-Linear Mech. 2025), outside the
steady-state beam vibration it was developed for.

Every script does the same four things on the training runs of one problem:

1. POD of the training snapshots (centred on the initial state where the study centres).
2. The energy-closure estimate `energy_closure(...).select(tol)` and the variance estimate, the
   smallest `P` with `sum(s[P:]**2) / sum(s**2) < tol`, at tolerances 1e-2 to 1e-6.
3. The Galerkin ROM on the test runs at a grid of sizes and at **every** size either rule selects.
   ROM error: `100 * ||u_rom - u||_F / ||u||_F` over the whole trajectory, averaged over the test runs.
4. A log line per tolerance with both estimates and the ROM error at each; a JSON file with the curves.

| Script | Problem | Needs |
|---|---|---|
| `burgers_kick.py` | Burgers from rest, narrow source at x = 0.3 pulsed every 0.1, nu in [0.002, 0.005] | nothing (self-contained) |
| `burgers_energy.py` | smooth viscous Burgers, sine initial condition, no source | the studio study `problem_burgers_gnat` with its snapshots |
| `beam_energy.py` | transient 3D linear-elastic cantilever (10 x 1 x 1 bar, 40 x 4 x 4 hexahedra, 3,075 dofs; clamped at x = 0, stiffer half x <= 5), Rayleigh damping C = 0.001 M + 0.1 K, end traction -1e5 sin(3 pi t) in y, from rest; E, nu varied | the studio study `problem_beam_vibration` with its snapshots |
| `heat_energy.py` | linear transient heat conduction with a source (first order in time) | the studio study `problem_transient_heat` with its snapshots |
| `residual_check.py` | projected full-order residual (Euclidean and dual norms) against energy closure, on the beam or heat study | either of those studies with its snapshots |

Run (the `results/` folder is git-ignored):

```
python burgers_kick.py results/burgers_kick.json
# the study folders are in this directory; make their snapshots first, in each folder:
#   python -m skrom.studio.worker mesh studio/_opts_mesh.json
#   python -m skrom.studio.worker fom  studio/_opts_fom.json
cd problem_burgers_gnat   && python ../burgers_energy.py ../results/burgers_smooth.json
cd problem_beam_vibration && python ../beam_energy.py ../results/beam.json
cd problem_transient_heat && python ../heat_energy.py ../results/heat.json
cd problem_beam_vibration && python ../residual_check.py ../results/residual_beam.json
```

## Results

Tolerance 1e-4 for both estimates. Every ROM error is measured at the selected size.

| Problem | Energy closure: P, ROM error | Variance: P, ROM error |
|---|---|---|
| Kicked Burgers | 33, 0.073 % | 18, 0.79 % |
| Transient beam | 10, 0.023 % | 4, 8.8 % |
| Transient heat | 3, 0.012 % | 2, 0.20 % |
| Smooth Burgers | 5, 0.22 % | 5, 0.22 % |

- In every run `W_d(P_max)` and `W_f(P_max)` equal the full-order values to 4 digits or more.
- Energy closure never selected fewer modes than variance at any tolerance tested. Each energy
  closure size at 1e-4 is also the variance size at a smaller tolerance (1e-6 kicked Burgers, 1e-8
  beam, 1e-5 heat). Only the beam shows modes the variance curve gives no sign of (ROM error
  near 8.6 % for P = 4 to 6 while the variance fraction is below 4e-5); on kicked Burgers the ROM
  error falls smoothly and energy closure acts as a tighter variance tolerance.
- The beam's `e_d` is not monotone: at tol 1e-2 `select` returns 4, but the errors stay below
  1e-2 only from P = 6. At smaller tolerances no early crossing occurs in any study.
- The website tutorial (`website/tutorials/energy-closure.qmd`) uses the beam study only.

## Notes

- A strict balance residual (work input minus dissipation minus stored-energy change, evaluated on
  the subspace) was also tested in `beam_energy.py`. It flattens at the full-order model's own
  numerical imbalance (7.5e-5 for the beam, 2 % for smooth and 14.5 % for kicked Burgers) and can dip below a
  tolerance by cancellation, so it is not used. A convergence error for the stored energy never
  changed the selected dimension on the beam. `energy_closure` implements the 2025 convergence rule only.
- The energies are the study's own operators evaluated on the projected field: `W_d = int w^T D w dt`
  with `D` the damping (beam) or diffusion (heat, Burgers: `nu K`) matrix, and `W_f = int f^T w dt`
  with the assembled load. `beam_energy.py` and `heat_energy.py` use the matrices and loads assembled
  from the study's forms. The two Burgers scripts assemble the P1 mass, stiffness and convection terms
  in NumPy; `burgers_energy.py` checks that this reproduces the stored full-order run to round-off.
- These are small studies (one or two parameters) with Galerkin ROMs. They do not establish the
  criterion in general.
