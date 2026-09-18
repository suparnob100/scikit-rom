<table style="width:100%;">
  <tr>
    <td style="text-align:left; width:50%;">
      <img src="docs/resources/images/image_tamids.png" alt="TAMIDS" width="85">
    </td>
    <td style="text-align:right; width:50%;">
      <img src="docs/resources/images/iitism-logo.jpg" alt="IIT(ISM) Dhanbad" width="85">
    </td>
  </tr>
</table>


# scikit-rom (skrom)

A comprehensive Python library built on [scikit-fem](https://github.com/kinnala/scikit-fem) for projection-based model order reduction of finite element models, enabling fast and accurate computational simulations through dimensionality reduction techniques.


## ✨ Features

- **Affine parameter decomposition** for efficient online evaluation
- **Hyper-reduction techniques** (ECSW, DEIM, SOPT, ECM) for further computational speedup
- **Comprehensive error estimation** and validation tools
- **Visualization tools** for ROM analysis and diagnostics


## 🚀 Quick Start

### Installation

Clone the repository:

```bash
git clone https://github.com/suparnob100/scikit-rom.git
cd scikit-rom
```


### Reproducible Environment

A tested Conda environment is provided in `environment.yml`.

The reference environment uses **Python 3.11.14** together with the package
versions used to test the current release.

On Windows:

```bash
conda env create -f environment.yml
conda activate skrom1

pip install -e .
```

For optional PETSc support:

```bash
pip install -e .[petsc311]
```

The supplied `environment.yml` provides the reference software environment
used for reproducibility. The package itself remains installed from the
repository using `pip install -e .`.


### Manual Installation

A new environment can also be created manually.

```bash
conda create -n scikitrom python=3.11
conda activate scikitrom

pip install -e .
```

Python 3.11 is recommended, particularly when using the supplied PETSc wheels.


### Optional PETSc Support

#### Windows (x86-64)

```bash
conda install -c conda-forge mkl intel-openmp msmpi mpi4py

pip install -e .[petsc311]
```


#### Linux (x86-64)

```bash
conda install -c conda-forge libblas liblapack openblas llvm-openmp
conda install -c conda-forge mpich mpi4py

pip install -e .[petsc311]
```

OpenMPI may be used instead of MPICH if preferred:

```bash
conda install -c conda-forge openmpi mpi4py
```


#### macOS — Apple Silicon

```bash
conda install -c conda-forge libblas liblapack openblas llvm-openmp
conda install -c conda-forge mpich mpi4py

pip install -e .[petsc311]
```

The supplied macOS `petsc4py` wheel targets Apple Silicon and macOS 14 or later.


> **Note:** The `petsc4py` wheels supplied with the `petsc311` extra are
> sourced from the [simnibs/petsc4py](https://github.com/simnibs/petsc4py)
> project and are built for Python 3.11.


## 📖 Documentation

- **[Online Documentation](https://scikitrom.github.io/)** — Complete API reference and tutorials
- **[Getting Started Guide](https://scikitrom.github.io/)** — Step-by-step introduction with examples


## 🏗️ Architecture

```text
scikit-rom/
├── docs/
├── examples/
│   ├── computational_mechanics/
│   │   ├── dynamic/
│   │   └── static/
│   │       ├── linear/
│   │       └── non_linear/
│   └── heat_transfer/
│       ├── dynamic/
│       └── static/
│           ├── linear/
│           └── non_linear/
├── src/
│   └── skrom/
│       ├── fom/
│       │   └── fem_utils.py
│       ├── problem_classes/
│       │   ├── masterclass.py
│       │   └── masterclass_parallel.py
│       ├── rom/
│       │   ├── bilinear_form_rom.py
│       │   ├── linear_form_rom.py
│       │   ├── rom_utils.py
│       │   ├── rom_error_est.py
│       │   ├── rom_error_est_t.py
│       │   ├── deim/
│       │   │   ├── deim.py
│       │   │   ├── bilinear_form_hyperrom_deim.py
│       │   │   └── linear_form_hyperrom_deim.py
│       │   └── ecsw/
│       │       ├── hyperreduce.py
│       │       ├── custom_nnls.py
│       │       ├── bilinear_form_hyperrom_ecsw.py
│       │       └── linear_form_hyperrom_ecsw.py
│       ├── templates/
│       │   └── problem_template/
│       │       ├── domain.py
│       │       ├── bilinear_forms.py
│       │       ├── linear_forms.py
│       │       ├── properties.py
│       │       ├── params.py
│       │       ├── problem_def.py
│       │       └── problem.ipynb
│       └── utils/
│           ├── imports.py
│           ├── hdf5_store.py
│           ├── save_h5.py
│           ├── data_io/
│           │   └── save_h5.py
│           ├── dynamics/
│           │   └── integrators.py
│           ├── reduced_basis/
│           │   └── svd.py
│           └── visualization/
│               ├── color_palette.py
│               ├── generate_vtk.py
│               ├── generate_vtu.py
│               ├── plot_utils.py
│               └── vtuwriter.py
└── tests/
```


## Minimal Working Example

The following example demonstrates the construction of a reduced-order model
for one-dimensional heat conduction.

<figure align="center" style="padding: 20px;">
  <img src="docs/reference/fos_train.png" alt="FOM" width="250" style="margin-right: 20px;" />
  <img src="docs/reference/fos_train.png" alt="ROM" width="250" />
  <figcaption><strong>FOM and ROM</strong></figcaption>
</figure>

Virtually identical solutions from the full-order model (FOM) and reduced-order
model (ROM) are obtained.

<figure align="center" style="padding: 20px;">
  <img src="docs/reference/speedup.png" alt="ROM speedup" width="400" style="display: block; margin: 0 auto 20px auto;" />
  <img src="docs/reference/error.png" alt="ROM error" width="400" style="display: block; margin: 0 auto;" />
  <figcaption><strong>Error and Speedup</strong></figcaption>
</figure>

The error and computational speedup associated with the reduced-order model
can then be evaluated.


```python
# ─────────────────────────────────────────────────────────────────────────────
# Imports & Setup
# ─────────────────────────────────────────────────────────────────────────────
from pathlib import Path
notebook_path = Path().resolve()

from skrom.utils.imports import *
from skrom.rom.rom_utils import *
from skrom.rom.rom_error_est import *
from skrom.utils.visualization.color_palette import set_color_palette
from skrom.utils.reduced_basis.svd import svd_mode_selector
from skrom.rom.bilinear_form_rom import BilinearFormROM
from skrom.rom.linear_form_rom import LinearFormROM
from skfem.helpers import grad, dot
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
import time

set_color_palette()

# ─────────────────────────────────────────────────────────────────────────────
# Mesh & BC
# ─────────────────────────────────────────────────────────────────────────────
nx, x_end = 2**17, 0.5
mesh = MeshLine(np.linspace(0, x_end, nx + 1))
basis = Basis(mesh, ElementLineP1())

bc_val = 573.15
D = np.where(np.isclose(basis.doflocs[0], x_end))[0]

# ─────────────────────────────────────────────────────────────────────────────
# Material & Source
# ─────────────────────────────────────────────────────────────────────────────
def conductivity(mu: float = 0) -> float:
    """k(mu) = 16 + mu."""
    return 16 + mu


def heat_source(beta: float = 0) -> float:
    """Q(beta) = 35000 + beta."""
    return 35000 + beta

# ─────────────────────────────────────────────────────────────────────────────
# Forms & Assembly
# ─────────────────────────────────────────────────────────────────────────────
@LinearForm
def l(v, p):
    return heat_source(p["beta"]) * v


@BilinearForm
def a(u, v, p):
    return conductivity(p["mu"]) * dot(grad(u), grad(v))


def assemble_system(p):
    """Return stiffness matrix and load vector for parameters p."""
    return asm(a, basis, mu=p[0]), asm(l, basis, beta=p[1])

# ─────────────────────────────────────────────────────────────────────────────
# Sobol Sampling
# ─────────────────────────────────────────────────────────────────────────────
def generate_sobol(d, n, bounds):
    """Generate n = 2^m Sobol samples within the specified bounds."""
    sampler = qmc.Sobol(d)
    S = sampler.random_base2(m=int(np.log2(n)))

    X = np.empty_like(S)

    for i, (lower, upper) in enumerate(bounds):
        X[:, i] = lower + S[:, i] * (upper - lower)

    return X

# ─────────────────────────────────────────────────────────────────────────────
# Data Generation & Split
# ─────────────────────────────────────────────────────────────────────────────
param_ranges = [(-4, 4), (-1000, 1000)]

N_snap = 32

P_train = generate_sobol(2, N_snap, param_ranges)
P_test = generate_sobol(2, N_snap, param_ranges)

P = np.vstack((P_train, P_test))

mask = np.zeros(2 * N_snap, bool)
mask[:N_snap] = True

train_mask = mask
test_mask = ~mask

# ─────────────────────────────────────────────────────────────────────────────
# Full-Order Solve (Affine)
# ─────────────────────────────────────────────────────────────────────────────
M0, b0 = assemble_system([-15, -34999])  # k = 1, Q = 1

fos_sols = []
fos_times = []

for mu, beta in P:

    t0 = time.perf_counter()

    A = conductivity(mu) * M0
    f = heat_source(beta) * b0

    u = basis.zeros()
    u[D] = bc_val

    sol = solve(*condense(A, f, x=u, D=D))

    fos_times.append(time.perf_counter() - t0)
    fos_sols.append(sol.copy())

LS = np.array(fos_sols)

# ─────────────────────────────────────────────────────────────────────────────
# Training/Test Solutions & Centering
# ─────────────────────────────────────────────────────────────────────────────
LS_train = LS[train_mask]
LS_test = LS[test_mask]

mean_train = LS_train.mean(0)
MS = LS_train - mean_train

# ─────────────────────────────────────────────────────────────────────────────
# POD Mode Selection
# ─────────────────────────────────────────────────────────────────────────────
n_sel, U = svd_mode_selector(
    MS,
    tolerance=1e-10,
    modes=True
)

V = U[:, :n_sel]

# ─────────────────────────────────────────────────────────────────────────────
# ROM Form Construction
# ─────────────────────────────────────────────────────────────────────────────
free = np.setdiff1d(
    np.arange(basis.N),
    D
)

Br = BilinearFormROM(
    a,
    basis,
    V,
    V,
    free_dofs=free,
    mean=mean_train
)

Lr = LinearFormROM(
    l,
    basis,
    V,
    free_dofs=free,
    mean=mean_train
)

# ─────────────────────────────────────────────────────────────────────────────
# Offline ROM Affine Assembly
# ─────────────────────────────────────────────────────────────────────────────
Mr0 = Br.assemble(
    basis,
    mu=-15
)

br0 = Lr.assemble(
    beta=-34999
)

mean_red = V.T @ (M0 @ mean_train)

# ─────────────────────────────────────────────────────────────────────────────
# Online ROM Solve & Metrics
# ─────────────────────────────────────────────────────────────────────────────
speed = []
error = []
LS_rom = []

fos_test_time = np.array(fos_times)[test_mask]

i = 0

for (mu, beta), fos_time in zip(P_test, fos_test_time):

    t0 = time.perf_counter()

    Mr = conductivity(mu) * Mr0

    br = (
        heat_source(beta) * br0
        - conductivity(mu) * mean_red
    )

    ur = np.linalg.solve(Mr, br)

    uR = reconstruct_solution(
        ur,
        V,
        mean_train
    )

    dt = time.perf_counter() - t0

    speed.append(
        fos_time / dt
    )

    error.append(
        100
        * np.linalg.norm(LS_test[i] - uR)
        / np.linalg.norm(LS_test[i])
        + 1e-15
    )

    LS_rom.append(uR.copy())

    i += 1

LS_rom = np.array(LS_rom)

# ─────────────────────────────────────────────────────────────────────────────
# Error Analysis & Reporting
# ─────────────────────────────────────────────────────────────────────────────
matrix = compute_rom_error_metrics_flat(
    LS_test,
    LS_rom
)

generate_rom_error_report(matrix)

LS_rom = np.asarray(LS_rom)

ROM_speed_up = speed

# Optional: remove the first entry if startup overhead skews timing
ROM_speed_up = ROM_speed_up[1:]

ROM_relative_error = error

plot_rom_error_diagnostics_flat(
    LS_test,
    LS_rom,
    ROM_relative_error,
    ROM_speed_up,
    sim_axis=["True", "ROM"],
    metrics=matrix
)
```

A representative accuracy report is:

```text
===================
ROM Accuracy Report
===================

Global Errors:
L2 Error:                 8.2505e-06
Relative L2 Error:        5.2750e-12
L∞ Error:                 2.0845e-08
Relative L∞ Error:        2.2554e-11
RMSE:                     4.0286e-09
MAE:                      1.6009e-09

Statistical Fit:
R² Score:                 1.0000
Explained Variance:       1.0000

Error Distribution:
Median Error:             -9.4133e-11
95th Percentile Error:    1.1765e-08

Time/Parameter-Dependent Errors:
Average Rel L2 Error over time/parameter: 2.3908e-12
Max Rel L2 Error over time/parameter:     1.5451e-11
Min Rel L2 Error over time/parameter:     6.5942e-14
```


## 🛠️ Requirements

### Python

scikit-rom requires **Python 3.11 or later**.

The current reference environment has been tested using:

```text
Python 3.11.14
```


### Reproducibility

The exact reference environment used for testing is provided in:

```text
environment.yml
```

This file records the tested Python and dependency versions so that the
software environment can be reproduced.

Principal package versions in the reference environment include:

| Package | Version |
|---|---:|
| Python | 3.11.14 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| SymPy | 1.14.0 |
| Matplotlib | 3.8.4 |
| scikit-fem | 12.0.2 |
| PyAMG | 5.3.0 |
| pyDOE | 1.3.0 |
| ptitprince | 0.2.7 |
| scikit-learn | 1.9.0 |
| h5py | 3.16.0 |
| Gmsh | 4.15.2 |
| Plotly | 6.8.0 |
| ipywidgets | 8.1.8 |
| nbformat | 5.10.4 |
| anywidget | 0.11.0 |
| jupyterlab_widgets | 3.0.16 |
| ipykernel | 7.3.0 |
| mpi4py | 4.1.2 |
| petsc4py | 3.23.2 |

For normal installation, package dependencies are specified in
`pyproject.toml`. The `environment.yml` file provides the reproducible
reference environment used for testing the current release.


## 📚 Applications

scikit-rom can be useful for scenarios requiring many-query simulations:

- **Parameter Studies:** Exploring system response across parameter ranges
- **Optimization:** Design optimization without repeated full-scale simulations
- **Real-time Applications:** Control systems and interactive simulations
- **Uncertainty Quantification:** Monte Carlo studies with many parameter samples
- **Digital Twins:** Efficient real-time model updates


<!--
## 🎯 Citing scikit-rom

If you use scikit-rom in your research, please cite:

```bibtex
@misc{scikit-rom,
  title  = {scikit-rom: A Python Library for Reduced-Order Modeling},
  author = {Suparno Bhattacharyya},
  year   = {2025},
  url    = {https://github.com/suparnob100/scikit-rom}
}
```
-->


<!--
## 📄 License

This project is licensed under the MIT License.
See the LICENSE file for details.
-->


## 🔗 Related Projects

- [scikit-fem](https://github.com/kinnala/scikit-fem) — Finite element library on which scikit-rom is built
- [pyMOR](https://pymor.org/) — Model order reduction library
- [libROM](https://www.librom.net/) — C++ library for reduced-order modeling
- [SROMPy](https://github.com/nasa/SROMPy) — Stochastic reduced-order models


## 💬 Support

- **Documentation:** [https://scikitrom.github.io/](https://scikitrom.github.io/)
- **GitHub:** [https://github.com/suparnob100/scikit-rom](https://github.com/suparnob100/scikit-rom)