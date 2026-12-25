<p align="center">
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/src/skrom/studio/static/logo.png" alt="scikit-rom" width="480">
</p>

<p align="center">
  <b>Reduced-order models for finite-element simulations, built on scikit-fem.</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/scikit-rom/"><img src="https://img.shields.io/pypi/v/scikit-rom" alt="PyPI version"></a>
  <a href="https://pypi.org/project/scikit-rom/"><img src="https://img.shields.io/badge/python-3.11%20to%203.14-blue" alt="Python 3.11 to 3.14"></a>
  <a href="https://github.com/suparnob100/scikit-rom/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <a href="https://doi.org/10.1002/cae.70298"><img src="https://img.shields.io/badge/paper-CAEE%202026-8A2BE2" alt="Paper in Computer Applications in Engineering Education"></a>
  <a href="https://arxiv.org/abs/2608.04960"><img src="https://img.shields.io/badge/arXiv-2608.04960-b31b1b" alt="arXiv 2608.04960"></a>
  <a href="https://colab.research.google.com/github/suparnob100/scikit-rom/blob/main/website/get-started/first_rom.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the first example in Colab"></a>
</p>

<p align="center">
  <a href="https://suparnob100.github.io/scikit-rom/">Documentation</a> ·
  <a href="https://suparnob100.github.io/scikit-rom/tutorials/">Tutorials</a> ·
  <a href="https://suparnobhattacharyya.github.io/scikit-rom/">Paper page</a> ·
  <a href="#citing-scikit-rom">Cite</a>
</p>

---

scikit-rom (imported as `skrom`) helps you replace an expensive finite-element
model with a small, fast surrogate that gives nearly the same answer. You solve
the full model a handful of times, scikit-rom compresses those solutions into a
reduced basis, and from then on each new parameter value costs a tiny linear
or nonlinear solve instead of a full simulation.

> [!NOTE]
> **Reproducing the CAEE paper?** It describes v1.0.0-beta, not this version. Use the
> [v1.0.0-beta release](https://github.com/suparnob100/scikit-rom/releases/tag/v1.0.0-beta)
> (`pip install "git+https://github.com/suparnob100/scikit-rom@v1.0.0-beta"`) and
> [its documentation](https://scikitrom.github.io/v1/). The
> [`v1` branch](https://github.com/suparnob100/scikit-rom/tree/v1) adds one later reviewer fix.

The library covers the whole workflow:

- **Snapshots and bases.** Collect full-model solutions and build a POD basis
  with tolerance-based mode selection.
- **Reduced operators.** Project linear and nonlinear `scikit-fem` forms onto
  the basis, including affine decompositions for fast online assembly.
- **Hyper-reduction.** DEIM/S-OPT, GNAT, ECSW and ECM, all trained and used
  through one shared API.
- **Validation.** Train/validation/test splits, residual-based greedy
  sampling, error indicators and accuracy reports.
- **scikit-rom Studio.** A local browser app that sets up a problem, runs every
  stage and shows the results, while writing ordinary scikit-rom code you can
  keep.

<p align="center">
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/docs/images/studio_ecsw.png" alt="scikit-rom Studio showing the elements ECSW selects on a twisted hyperelastic bar" width="900">
  <br>
  <em>scikit-rom Studio on a 3D hyperelastic bar under a 180° twist. Greedy
  sampling needs 3 full-model solves and ECSW keeps 18 of the 1250 elements; the
  relative error is below 1e-6 on 3 held-out test runs.</em>
</p>

## Introductory examples for teaching

The [teaching examples](https://github.com/suparnob100/scikit-rom/tree/main/examples/teaching) introduce
projection-based model reduction through one-dimensional heat conduction, and assume no previous knowledge
of the subject. The full-order model has 199 unknowns. A reduced-order model with a few POD modes
reproduces its solution at a parameter value not used for training (`mu = 4`):

| Number of modes | Relative error |
| --- | --- |
| 1 | 3.4 × 10⁻² |
| 2 | 3.2 × 10⁻³ |
| 4 | 1.9 × 10⁻⁵ |
| 6 | 5.4 × 10⁻⁸ |

The notebook [`heated_bars.ipynb`](https://github.com/suparnob100/scikit-rom/blob/main/examples/teaching/heated_bars.ipynb)
develops the method in stages, with questions and five exercises. It covers three problems:

| Problem | Conductivity | Topics |
| --- | --- | --- |
| [Steady linear](https://github.com/suparnob100/scikit-rom/tree/main/examples/teaching/problem_heated_bar) | `1 + mu*x` | Snapshots, POD, Galerkin projection, validation |
| [Transient linear](https://github.com/suparnob100/scikit-rom/tree/main/examples/teaching/problem_heated_bar_transient) | `1 + mu*x` | Reduced-order models of time-dependent problems |
| [Steady nonlinear](https://github.com/suparnob100/scikit-rom/tree/main/examples/teaching/problem_heated_bar_nonlinear) | `1 + mu*u` | Newton's method and hyper-reduction (ECSW) |

The examples are part of this repository and are not included in the PyPI package. After
[installation](#installation), run:

```powershell
git clone https://github.com/suparnob100/scikit-rom.git
pip install notebook
jupyter notebook scikit-rom/examples/teaching/heated_bars.ipynb
```

For course use, we suggest starting with [the first example](#a-first-example), in which every step is
written out explicitly, followed by the notebook and its exercises.

## Citing scikit-rom

If you use scikit-rom in your work, please cite the paper below. It describes v1.0.0-beta;
cite it for version 2 too.

S. Bhattacharyya, A. Syed, J. Tao, J. C. Ragusa. *scikit-rom: An Open-Source Python Platform for
Teaching and Prototyping Projection-Based Reduced-Order Model.* Computer Applications in
Engineering Education 34(6):e70298, 2026. [doi:10.1002/cae.70298](https://doi.org/10.1002/cae.70298).
Free preprint: [arXiv:2608.04960](https://arxiv.org/abs/2608.04960).

```bibtex
@article{bhattacharyya2026scikitrom,
  author  = {Bhattacharyya, Suparno and Syed, Ali and Tao, Jian and Ragusa, Jean C.},
  title   = {scikit-rom: An Open-Source Python Platform for Teaching and Prototyping
             Projection-Based Reduced-Order Model},
  journal = {Computer Applications in Engineering Education},
  volume  = {34},
  number  = {6},
  pages   = {e70298},
  year    = {2026},
  doi     = {10.1002/cae.70298}
}
```

## Installation

You need **Python 3.11 to 3.14**. The optional PETSc support works on all of them;
how you install it depends on the version, see [PETSc](#petsc-optional).

```powershell
conda create -n skrom python=3.11 pip -y
conda activate skrom
pip install scikit-rom
```

To use [scikit-rom Studio](#scikit-rom-studio) as well, install `"scikit-rom[studio]"` instead.
`pip install skrom` installs the same package.

To run the bundled examples or change the code, install from a clone of the repository:

```powershell
git clone https://github.com/suparnob100/scikit-rom.git
cd scikit-rom
pip install -e .
```

Optional extras, from the clone:

```powershell
pip install -e ".[examples]"            # notebooks and bundled examples
pip install -e ".[studio]"              # scikit-rom Studio
pip install -e ".[examples,test,dev]"   # development and tests
```

### Updating

In Studio, click **Updates** (next to **Search & Help**), then **Update** and **Restart studio**.
Studio also shows a banner on its own when a newer version is on GitHub.
From a terminal, run `run_studio.bat update` (Windows) or `python -m skrom.studio.update`. A git
clone is fast-forwarded; a folder downloaded as a ZIP gets the latest ZIP. Studies are kept.
If you installed with pip, run `pip install -U scikit-rom` instead.

### PETSc (optional)

Some workflows can use PETSc. In a conda environment with any supported Python,
install it from conda-forge, best before scikit-rom:

```powershell
conda install -c conda-forge petsc4py
```

Without conda, use Python 3.11. The source checkout ships `petsc4py` wheels for
that version, taken from the [simnibs/petsc4py](https://github.com/simnibs/petsc4py)
project. To install the right one for your platform and check that it loads:

```powershell
python petsc_installer/install_petsc.py
```

Add `--dry-run` to see what it would install. The wheels are not part of the
built package, so PETSc is not a pip extra.

On Windows, the bundled wheel also needs Intel MKL, in a version older than 2026. The script
installs it if it is missing. If PETSc stops loading later with "The specified
module could not be found", a newer MKL has probably replaced it; run the script
again.

## A first example

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suparnob100/scikit-rom/blob/main/website/get-started/first_rom.ipynb)

Here is a complete reduced-order model for a simple problem: a bar on [0, 1],
fixed at both ends and heated uniformly, whose conductivity changes along its
length as κ(x) = 1 + μx. We want the temperature for any μ between 0 and 10.

```python
import numpy as np
from skfem import Basis, BilinearForm, ElementLineP1, LinearForm, MeshLine
from skfem import asm, condense, solve
from skfem.helpers import dot, grad

from skrom.rom.rom_utils import reconstruct_solution
from skrom.utils.reduced_basis import svd_mode_selector

mesh = MeshLine(np.linspace(0.0, 1.0, 201))
basis = Basis(mesh, ElementLineP1())
boundary_dofs = basis.get_dofs()
free_dofs = basis.complement_dofs(boundary_dofs)


@BilinearForm
def diffusion(u, v, w):
    conductivity = 1.0 + w["mu"] * w.x[0]
    return conductivity * dot(grad(u), grad(v))


@LinearForm
def source(v, _):
    return v


def assemble_system(mu):
    return asm(diffusion, basis, mu=mu), asm(source, basis)


def solve_fom(mu):
    matrix, vector = assemble_system(mu)
    return solve(*condense(matrix, vector, D=boundary_dofs))


# Offline: solve the full model for a few values of mu and compress the results.
training_parameters = np.linspace(0.0, 10.0, 10)
snapshots = np.asarray([solve_fom(mu) for mu in training_parameters])
reference = snapshots[:, free_dofs].mean(axis=0)
n_modes, modes = svd_mode_selector(
    snapshots[:, free_dofs] - reference,
    tolerance=1.0e-6,
)
V = modes[:, :n_modes]

# Online: for a new mu, solve a small n_modes x n_modes system instead.
def solve_rom(mu):
    matrix, vector = assemble_system(mu)
    A = matrix[free_dofs][:, free_dofs]
    b = vector[free_dofs]
    coordinates = np.linalg.solve(V.T @ A @ V, V.T @ (b - A @ reference))
    u = basis.zeros()
    u[free_dofs] = reconstruct_solution(coordinates, V, reference)
    return u


u_fom, u_rom = solve_fom(4.0), solve_rom(4.0)
error = np.linalg.norm(u_fom - u_rom) / np.linalg.norm(u_fom)
print(f"Selected modes: {n_modes}")
print(f"Relative error at mu = 4.0: {error:.1e}")
```

Output:

```text
Selected modes: 7
Relative error at mu = 4.0: 5.0e-09
```

The 199 unknowns of the full model become 7 reduced coordinates. The figure
below shows what happened. The ROM lands on the full-model curves for values
of μ it never saw (a). The singular values of the snapshots fall quickly, so a
few modes carry almost all the information (b). Over the whole range of μ the
error never exceeds about 3e-6, and it is smallest near the training runs (c).

<p align="center">
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/docs/images/mwe_diffusion.png" alt="Full model vs ROM, snapshot singular values, and ROM error across the parameter range" width="100%">
</p>

The script that draws this figure is
[`docs/images/make_mwe_figure.py`](https://github.com/suparnob100/scikit-rom/blob/main/docs/images/make_mwe_figure.py).

### The ROM accuracy report

One test value is not enough to trust a ROM. scikit-rom can score it on a whole
set of held-out parameters and print a standard accuracy report. Add this to
the end of the example:

```python
from skrom.rom.rom_error_est import (
    compute_rom_error_metrics_flat,
    generate_rom_error_report,
)

# Score the ROM on 20 values of mu it was not trained on.
test_parameters = np.random.default_rng(0).uniform(0.0, 10.0, 20)
fom_solutions = np.asarray([solve_fom(mu) for mu in test_parameters])
rom_solutions = np.asarray([solve_rom(mu) for mu in test_parameters])

metrics = compute_rom_error_metrics_flat(fom_solutions, rom_solutions)
generate_rom_error_report(metrics, name="ROM accuracy report: 1D diffusion")
```

Output:

```text
=================================
ROM accuracy report: 1D diffusion
=================================

Global Errors:
L2 Error:                           1.2533e-06
Relative L2 Error:                  1.9315e-06
Linf Error:                         4.5419e-07
Relative Linf Error:                3.6832e-06
RMSE:                               8.8398e-08
MAE:                                3.2813e-08

Statistical Fit:
R2 Score:                           1.0000
Explained Variance:                 1.0000

Error Distribution:
Median Absolute Error:              1.0615e-10
95th Percentile Absolute Error:     2.4616e-07
Median Signed Error (bias):         3.1985e-12

Time/Parameter-Dependent Errors:
Average Relative L2:                4.6771e-07
Maximum Relative L2:                3.1377e-06
Minimum Relative L2:                1.2065e-09
```

The last block measures the relative error of each test run on its own, so the
average and maximum describe individual runs: here the worst of the 20 is off
by about 3e-6, and the average is about 5e-7. Pass an energy matrix as `K=` to also get
the error in the energy norm. `metrics` is a plain dictionary, so you can save
it or compare it across different ROMs.

### The same steps with the `ROM` class (optional)

For a problem folder, `skrom.easy.ROM` runs these steps one call at a time:

```python
from skrom.easy import ROM

model = ROM.from_directory("examples/teaching/problem_heated_bar", problem_type="steady")
model.generate_snapshots(n_samples=10)     # solve the full model for 10 values of mu
model.build_basis(tolerance=1e-6)          # subtract the mean and run POD
u = model.solve_rom(4.0)                   # solve the small system, rebuild the full field
model.validate().summary()                 # compare with the full model on test values
```

It works the same way for linear and nonlinear problems. You choose the type: `"steady"`,
`"time_dependent"` or `"eigenvalue"`. The class only calls the existing tools, and nothing else in
scikit-rom needs it. The notebook `examples/teaching/heated_bars.ipynb` shows it on three small
problems, and [the documentation](https://suparnob100.github.io/scikit-rom/get-started/rom-class.html)
lists its methods.

## scikit-rom Studio

Studio is a browser front end for building and reducing problems without
writing the glue code yourself. Each study is saved as a normal scikit-rom
problem folder (`problem_def.py`, `params.py`, and so on), and every button
runs that folder through scikit-rom and scikit-fem. Nothing is hidden: you can
open the generated Python, edit it, or export a notebook that rebuilds the same
basis on the same data split.

The pipeline goes from geometry and physics, to snapshots, to the reduced
basis, to optional hyper-reduction, to online queries and a results report.

<p align="center">
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/docs/images/studio_results.png" alt="Studio results page comparing the full model with the ECSW reduced model" width="900">
  <br>
  <em>The Results stage compares a reduced model against the full model on
  held-out test runs.</em>
</p>

**Starting Studio.** On Windows, double-click `run_studio.bat`. It finds (or
sets up) a Python 3.11 to 3.14 environment with the Studio packages and opens
`http://127.0.0.1:8765/`. On other systems, or without a copy of the repository:

```powershell
pip install "scikit-rom[studio]"
skrom studio
```

Studies are stored in `%LOCALAPPDATA%\skrom\studio-workspace` on Windows and
`~/.local/share/skrom/studio-workspace` elsewhere. Pass `--workspace` to use a
different folder. If a Studio server is left running, `stop_studio_sessions.ps1`
stops it.

A 70-second showcase video,
[`docs/studio_videos/scikit-rom_studio_showcase.mp4`](https://github.com/suparnob100/scikit-rom/blob/main/docs/studio_videos/scikit-rom_studio_showcase.mp4),
tours the interface and runs four studies: a moving heat source, a twisted
hyperelastic bar, viscous Burgers with GNAT, and a reactor-core lattice.

## Hyper-reduction

A reduced basis makes the solve small, but for nonlinear problems the residual
and Jacobian still have to be assembled over the full mesh. Hyper-reduction
removes that cost by evaluating them on a small, carefully chosen subset of
elements, points or degrees of freedom.

scikit-rom offers four methods behind one interface:

| Method | What it samples | Typical use |
| --- | --- | --- |
| DEIM / S-OPT | degrees of freedom | interpolating a nonlinear term |
| GNAT | degrees of freedom, least squares | nonlinear and time-dependent problems solved with Gauss–Newton |
| ECSW | elements, with positive weights | energy-conserving Galerkin ROMs |
| ECM | quadrature points, with positive weights | like ECSW, but picks single points instead of whole elements |

Training and form construction look the same for every method:

```python
from skrom.rom import (
    HyperReductionData,
    collect_hyperreduction_snapshots,
    create_hyperreduced_bilinear_form,
    create_hyperreduced_linear_form,
    create_hyperreduced_nonlinear_form,
    train_hyperreduction,
)

hyper_data = train_hyperreduction("ecsw", training_matrix, plot=False)

residual = create_hyperreduced_linear_form(residual_form, hyper_data, basis, reduced_basis)
jacobian = create_hyperreduced_bilinear_form(jacobian_form, hyper_data, basis, reduced_basis)
```

The ECSW and ECM tolerances are relative. ECSW stops adding elements once the
weighted sum matches the full integral to `const_tol` times its largest entry,
and ECM keeps every singular value above round-off relative to the largest
(or above `tol` times the largest, if you pass one). This means the same
settings work whether your residual is of order 1 or 1e6.

**DEIM** needs the `scikit-fem` basis when sampled degrees of freedom have to
be mapped back to elements:

```python
deim_data = train_hyperreduction(
    "deim",
    residual_snapshots,
    basis=basis,
    reduced_basis=reduced_basis,
    free_dofs=free_dofs,
    selection="sopt",
    oversampling=2,
    tol_f=1e-7,
)
```

**GNAT** builds an overdetermined gappy-POD operator for the residual. Its
training snapshots must come from the nonlinear iterations, not only from the
converged states. The same residual basis is also used to map the sampled
Jacobian action. Snapshots from full-model iterations give the inexpensive
"Procedure 0" variant; residuals collected during a training LSPG solve give
the fully consistent "Procedure 1" variant. Online, each Gauss–Newton step is
computed from the sampled rows only:

```python
gnat_data = train_hyperreduction(
    "gnat",
    collect_hyperreduction_snapshots("gnat", residual_snapshots),
    basis=basis,
    free_dofs=free_dofs,
    n_modes=12,
    n_samples=24,
)

step = gnat_data.gnat_step(sampled_residual, sampled_jacobian_action)
```

For complete, runnable GNAT examples, see the 1D viscous Burgers problem in
`examples/transport/non_linear/problem_1d_burgers_gnat/` and the 2D nonlinear
advection–reaction–diffusion problem in
`examples/reaction_diffusion/problem_2d_advection_reaction_diffusion_gnat/`.

## Writing your own problem class

Studio is optional. For problems that do not fit its forms, you can write a
`Problem` subclass by hand and still reuse the same ROM and hyper-ROM wiring
that Studio's generated code uses. The mixins live in
`skrom.rom.problem_mixins`:

- `LiftedGalerkinROM` for stationary nonlinear Galerkin ROMs with lifted
  Dirichlet data,
- `EnergyECMHyperROM` and `SampledResidualHyperROM` for stationary
  hyper-reduction,
- `StepResidualHyperROM` for first-order time-dependent problems,
- `SecondOrderHyperROM` for structural dynamics.

Put the mixins before `Problem` in the class bases and fill in the hooks
described in the module docstring.

## Examples

The `examples/` folder holds 14 notebooks and two Studio studies across mechanics, heat transfer,
reaction–diffusion and transport, plus the [teaching examples](#introductory-examples-for-teaching):

| Problem | Notebook |
| --- | --- |
| 3D transient elasticity | `examples/computational_mechanics/dynamic/linear/problem_3d_transient_elasticity/problem_beam_vibration_3d.ipynb` |
| 3D linear elasticity | `examples/computational_mechanics/linear/problem_3d_linear_elasticity/problem_1.ipynb` |
| Plate with a hole | `examples/computational_mechanics/linear/problem_plate_hole_elasticity/problem_2.ipynb` |
| Clamped 3D beam with three face loads (Studio study) | `examples/computational_mechanics/linear/problem_3d_beam_lame/study.json` |
| 2D beam buckling | `examples/computational_mechanics/non_linear/problem_2d_beam_buckling/problem_beam_buckling.ipynb` |
| 3D hyperelasticity | `examples/computational_mechanics/non_linear/problem_3d_hyperelasticity/problem_1_h.ipynb` |
| 3D hyperelasticity (serial) | `examples/computational_mechanics/non_linear/problem_3d_hyperelasticity/problem_1_h_serial.ipynb` |
| Nonlinear axial bar | `examples/computational_mechanics/non_linear/problem_nonlinear_axial_bar/problem_2_h.ipynb` |
| 2D transient heat | `examples/heat_transfer/dynamic/problem_2d_transient_heat/problem_transient_heat_2d.ipynb` |
| 1D piecewise heat | `examples/heat_transfer/linear/problem_1d_piecewise_heat/problem_2.ipynb` |
| Thermal device with a stretched cooling channel (Studio study) | `examples/heat_transfer/linear/problem_affine_device/study.json` |
| Star-shaped heat domain | `examples/heat_transfer/linear/problem_star_heat/problem_4.ipynb` |
| 1D nonlinear heat | `examples/heat_transfer/non_linear/problem_1d_nonlinear_heat/problem_1_h.ipynb` |
| Three-material reaction–diffusion | `examples/reaction_diffusion/problem_3_material_reaction_diffusion/Problem_1.ipynb` |
| 2D advection–reaction–diffusion (GNAT) | `examples/reaction_diffusion/problem_2d_advection_reaction_diffusion_gnat/problem_2d_advection_reaction_diffusion_gnat.ipynb` |
| 1D viscous Burgers (GNAT) | `examples/transport/non_linear/problem_1d_burgers_gnat/problem_1d_burgers_gnat.ipynb` |

`examples/computational_mechanics/dynamic/linear/problem_timoshenko_eigenmode/`
contains supporting scripts rather than a notebook.

### Running the notebooks

Every notebook except the teaching one starts the same way:

```python
from skrom.notebook_bootstrap import notebook

from skrom.notebook import *

generate_data = False
```

With `generate_data = False`, the notebook reuses data it generated earlier.
Generated data is not committed to Git, so on a fresh clone set it to `True`
for the first run, then switch back to `False` to make later runs fast.

`from skrom.notebook import *` also applies the bundled publication plot style
(`src/skrom/utils/visualization/publication.mplstyle`); no separate style
package is needed.

```powershell
jupyter notebook examples
```

To run one notebook without opening it:

```powershell
jupyter nbconvert --to notebook --execute --inplace "examples\heat_transfer\linear\problem_1d_piecewise_heat\problem_2.ipynb"
```

## Starting a new problem

The `skrom` command creates a problem folder from the bundled template:

```powershell
skrom create-problem demo
```

This makes `problem_demo/` with the template files, a renamed notebook stub,
and a starter `problem_def.py` for you to fill in.

## Project layout

```text
scikit-rom/
  src/skrom/
    cli.py               the skrom command
    easy.py              the optional ROM class
    fom/                 full-order model helpers
    problem_classes/     the Problem base class
    rom/                 projection, problem mixins, and hyper-reduction (deim, ecm, ecsw, gnat)
    studio/              browser app: server, code generation, worker, static UI
    templates/           starter problem template
    utils/               data I/O, dynamics, reduced bases, visualization
    workflow/            splits, mode selection, greedy sampling, online queries, notebook export
  examples/              example notebooks
  docs/                  figures and Studio videos
  petsc_installer/       optional PETSc wheels and installer
  run_studio.bat         Windows launcher for Studio
```

## Development

Before publishing, it is worth running:

```powershell
pip check
pytest -q
python -m build --no-isolation
```

The package uses `setuptools` with sources under `src/`.

Notebooks write large outputs (`ROM_data/`, `ckpt/`, `results/`, VTK files,
`.npy`/`.npz`/`.h5` arrays, videos and so on). These paths are listed in
`.gitignore` so the repository stays small. Before pushing, check what is about
to be committed:

```powershell
git status --short
git status --ignored --short examples
```

Commit source code, notebooks, tests, package metadata, small static assets
and documentation only.

## Related projects

- [scikit-fem](https://github.com/kinnala/scikit-fem), the finite-element library scikit-rom builds on
- [pyMOR](https://pymor.org/)
- [libROM](https://www.librom.net/)

## Authors

Suparno Bhattacharyya

<p>
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/image.png" alt="TAMIDS" height="60">
  &nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/suparnob100/scikit-rom/main/iitism-logo.jpg" alt="IIT (ISM) Dhanbad" height="60">
</p>

## License

MIT, as declared in `pyproject.toml`.
