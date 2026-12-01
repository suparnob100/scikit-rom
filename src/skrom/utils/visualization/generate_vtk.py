"""VTK and VTU export helpers for scikit-fem fields.

TL;DR
-----
VTK and VTU export helpers for scikit-fem fields.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "generate_vtk",
    "plot_scalar_field",
    "plot_scalar_field_comparison",
    "save_deim_vtk",
    "save_gnat_vtk",
    "save_ecsw_vtk",
    "save_refined_vector_scalar_solution",
    "save_vtk_solution",
    "save_ecm_vtk",
    "save_hyperreduction_vtk",
    "save_vtk_time_series",
    "save_vtk_time_series_point",
    "save_vtu_point_vertexsample",
    "save_vtu_time_series_point",
    "save_vtu_time_series_point_vertexsample",
]


def _base_meshio(basis):
    """Return a three-coordinate meshio representation of a scikit-fem basis."""
    from skfem.io.meshio import to_meshio

    base_mesh = to_meshio(
        basis.mesh,
        encode_cell_data=False,
        encode_point_data=False,
    )
    points = np.asarray(base_mesh.points, dtype=float)
    if points.shape[1] < 3:
        points = np.pad(points, ((0, 0), (0, 3 - points.shape[1])))
    return base_mesh, points


def _write_meshio(output, mesh):
    """Write legacy VTK 4.2 files for compatibility with older ParaView."""
    import meshio

    options = {"file_format": "vtk42"} if output.suffix.lower() == ".vtk" else {}
    meshio.write(output, mesh, **options)


def _vector_point_data(values, npoints: int) -> np.ndarray:
    """Normalize a 2D vector field to meshio point-data shape ``(N, 2)``."""

    values = np.asarray(values)
    if values.ndim == 1:
        if values.size != 2 * npoints:
            raise ValueError(f"Unexpected vector field size {values.size}, expected {2 * npoints}.")
        return values.reshape(2, npoints).T
    if values.ndim == 2:
        if values.shape == (2, npoints):
            return values.T
        if values.shape == (npoints, 2):
            return values
        raise ValueError(f"Unexpected vector field shape {values.shape}.")
    raise ValueError(f"Unexpected vector field ndim={values.ndim}.")


def save_refined_vector_scalar_solution(
    step: int,
    vector_basis,
    scalar_basis,
    vector_coeff,
    scalar_coeff,
    out_dir,
    nrefs: int = 1,
    *,
    prefix: str = "ldc",
    extension: str = "vtk",
    vector_name: str = "u",
    scalar_name: str = "p",
):
    """Save one refined vector/scalar finite-element snapshot as VTK or VTU."""

    extension = extension.lower().lstrip(".")
    if extension not in {"vtk", "vtu"}:
        raise ValueError('extension must be "vtk" or "vtu".')

    refined_vector_mesh, refined_vector = vector_basis.refinterp(vector_coeff, nrefs=nrefs)
    refined_scalar_mesh, refined_scalar = scalar_basis.refinterp(scalar_coeff, nrefs=nrefs)

    vector_points = np.asarray(refined_vector_mesh.p)
    scalar_points = np.asarray(refined_scalar_mesh.p)
    if vector_points.shape != scalar_points.shape or np.max(np.abs(vector_points - scalar_points)) > 1e-12:
        raise RuntimeError("refinterp produced different refined meshes; use matching bases and nrefs.")

    npoints = vector_points.shape[1]
    vector_point_data = _vector_point_data(refined_vector, npoints)
    scalar_point_data = np.asarray(refined_scalar).reshape(-1)
    if scalar_point_data.size != npoints:
        raise ValueError(f"Unexpected scalar field size {scalar_point_data.size}, expected {npoints}.")

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{prefix}_{int(step):05d}.{extension}"
    refined_vector_mesh.save(
        path,
        point_data={
            vector_name: vector_point_data,
            scalar_name: scalar_point_data,
        },
    )
    return path


def _write_ecsw_vtk(basis, weights, output, weight_threshold):
    """Write ECSW element weights as cell data on the complete mesh."""
    import meshio

    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("ECSW weights must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("ECSW weights must contain only finite values.")

    base_mesh, points = _base_meshio(basis)
    cell_count = sum(len(block.data) for block in base_mesh.cells)
    if values.size != cell_count:
        raise ValueError(
            f"Expected one ECSW weight per mesh element ({cell_count}), "
            f"got {values.size}."
        )

    active = np.abs(values) > weight_threshold
    cell_data = {
        "ecsw_weight": [values.copy()],
        "element_id": [np.arange(cell_count, dtype=float)],
        "is_ecsw_element": [active.astype(float)],
    }
    _write_meshio(
        output,
        meshio.Mesh(
            points,
            list(base_mesh.cells),
            cell_data=cell_data,
        ),
    )


def _write_deim_vtk(
    basis,
    data,
    output,
    weight_threshold,
    *,
    method="deim",
):
    """Write sampled-DOF masks and locations with method-specific labels."""
    import meshio

    label = str(method).strip().lower()
    display_name = label.upper()
    values = np.asarray(data.weights, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            f"{display_name} weights must be a non-empty one-dimensional array."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{display_name} weights must contain only finite values.")

    base_mesh, mesh_points = _base_meshio(basis)
    cell_count = sum(len(block.data) for block in base_mesh.cells)
    if values.size != cell_count:
        raise ValueError(
            f"Expected one {display_name} weight per mesh element ({cell_count}), "
            f"got {values.size}."
        )

    sample_indices = np.asarray(data.sample_indices, dtype=np.intp).ravel()
    dof_locations = np.asarray(basis.doflocs, dtype=float)
    if sample_indices.size == 0:
        raise ValueError(
            f"{display_name} data must contain at least one sampled DOF."
        )
    if np.any(sample_indices < 0) or np.any(sample_indices >= dof_locations.shape[1]):
        raise ValueError(
            f"{display_name} sample_indices must refer to basis DOFs."
        )
    if dof_locations.shape[0] < 3:
        dof_locations = np.pad(
            dof_locations,
            ((0, 3 - dof_locations.shape[0]), (0, 0)),
        )

    sample_points = dof_locations[:, sample_indices].T
    points = np.vstack((mesh_points, sample_points))
    sample_point_ids = np.arange(
        mesh_points.shape[0],
        points.shape[0],
        dtype=np.int64,
    )
    cells = list(base_mesh.cells)
    cells.append(meshio.CellBlock("vertex", sample_point_ids[:, np.newaxis]))

    active_elements = np.abs(values) > weight_threshold
    sample_count = sample_indices.size
    mesh_point_count = mesh_points.shape[0]
    point_data = {
        f"{label}_sample_index": np.r_[
            np.full(mesh_point_count, -1.0),
            sample_indices.astype(float),
        ],
        f"is_{label}_sample": np.r_[
            np.zeros(mesh_point_count),
            np.ones(sample_count),
        ],
    }
    cell_data = {
        f"{label}_element_weight": [
            values.copy(),
            np.full(sample_count, np.nan),
        ],
        "element_id": [
            np.arange(cell_count, dtype=float),
            np.full(sample_count, -1.0),
        ],
        f"is_{label}_element": [
            active_elements.astype(float),
            np.zeros(sample_count),
        ],
        f"is_{label}_sample": [
            np.zeros(cell_count),
            np.ones(sample_count),
        ],
    }
    _write_meshio(
        output,
        meshio.Mesh(
            points,
            cells,
            point_data=point_data,
            cell_data=cell_data,
        ),
    )


def _write_ecm_vtk(basis, weights, output, weight_threshold):
    """Write ECM quadrature vertices together with the complete mesh."""
    import meshio

    values = np.asarray(weights, dtype=float)
    if values.ndim != 2 or values.size == 0:
        raise ValueError(
            "ECM weights must have shape (n_elements, n_gauss_points)."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("ECM weights must contain only finite values.")

    coordinates = np.asarray(basis.global_coordinates(), dtype=float)
    if coordinates.ndim != 3 or coordinates.shape[1:] != values.shape:
        raise ValueError(
            "basis quadrature coordinates and ECM weights must have matching "
            "(n_elements, n_gauss_points) dimensions."
        )
    if coordinates.shape[0] < 3:
        coordinates = np.pad(
            coordinates,
            ((0, 3 - coordinates.shape[0]), (0, 0), (0, 0)),
        )

    active = np.abs(values) > weight_threshold
    if not np.any(active):
        raise ValueError("No ECM weights exceed weight_threshold.")

    element_ids, gauss_point_ids = np.nonzero(active)
    ecm_points = coordinates[:, active].T
    base_mesh, mesh_points = _base_meshio(basis)
    points = np.vstack((mesh_points, ecm_points))
    point_ids = np.arange(
        mesh_points.shape[0],
        points.shape[0],
        dtype=np.int64,
    )
    cells = list(base_mesh.cells)
    cells.append(meshio.CellBlock("vertex", point_ids[:, np.newaxis]))

    mesh_point_count = mesh_points.shape[0]
    ecm_point_count = ecm_points.shape[0]
    point_data = {
        "ecm_weight": np.r_[
            np.full(mesh_point_count, np.nan),
            values[active],
        ],
        "element_id": np.r_[
            np.full(mesh_point_count, -1.0),
            element_ids.astype(float),
        ],
        "gauss_point_id": np.r_[
            np.full(mesh_point_count, -1.0),
            gauss_point_ids.astype(float),
        ],
        "is_ecm_point": np.r_[
            np.zeros(mesh_point_count),
            np.ones(ecm_point_count),
        ],
    }
    cell_data = {
        "is_ecm_point": [
            np.zeros(len(block.data))
            for block in base_mesh.cells
        ]
        + [np.ones(ecm_point_count)],
    }
    _write_meshio(
        output,
        meshio.Mesh(
            points,
            cells,
            point_data=point_data,
            cell_data=cell_data,
        ),
    )


def save_hyperreduction_vtk(
    basis,
    data,
    path=None,
    *,
    method=None,
    weight_threshold=0.0,
):
    """Write DEIM, GNAT, ECSW, or ECM sampling data for ParaView.

    TL;DR
    -----
    Export a common hyper-reduction artifact without problem-specific VTK code.
    """
    from skrom.rom.hyperreduction import normalize_hyperreduction_method

    weights = np.asarray(getattr(data, "weights", data), dtype=float)
    selected_method = method
    if selected_method is None:
        selected_method = getattr(data, "method", None)
    if selected_method is None:
        selected_method = "ecm" if weights.ndim == 2 else "ecsw"
    selected_method = normalize_hyperreduction_method(selected_method)

    if path is None:
        filename = {
            "deim": "deim_sampled_dofs.vtk",
            "gnat": "gnat_sampled_dofs.vtk",
            "ecsw": "ecsw_sampled_elements.vtk",
            "ecm": "ecm_cubature_points.vtk",
        }[selected_method.value]
        output = Path(filename)
    else:
        output = Path(path)
    if output.suffix == "":
        output = output.with_suffix(".vtk")
    output.parent.mkdir(parents=True, exist_ok=True)
    if selected_method.value in {"deim", "gnat"}:
        if not hasattr(data, "sample_indices"):
            raise TypeError(
                "DEIM/GNAT VTK export requires HyperReductionData."
            )
        _write_deim_vtk(
            basis,
            data,
            output,
            weight_threshold,
            method=selected_method.value,
        )
    elif selected_method.value == "ecsw":
        _write_ecsw_vtk(basis, weights, output, weight_threshold)
    else:
        _write_ecm_vtk(basis, weights, output, weight_threshold)
    return output


def save_deim_vtk(
    basis,
    data,
    path="deim_sampled_dofs.vtk",
    *,
    weight_threshold=0.0,
):
    """Write DEIM sampled DOFs, element mask, and full mesh for ParaView."""
    return save_hyperreduction_vtk(
        basis,
        data,
        path,
        method="deim",
        weight_threshold=weight_threshold,
    )


def save_gnat_vtk(
    basis,
    data,
    path="gnat_sampled_dofs.vtk",
    *,
    weight_threshold=0.0,
):
    """Write GNAT sampled DOFs, sample mesh, and full mesh for ParaView."""
    return save_hyperreduction_vtk(
        basis,
        data,
        path,
        method="gnat",
        weight_threshold=weight_threshold,
    )


def save_ecsw_vtk(
    basis,
    data,
    path="ecsw_sampled_elements.vtk",
    *,
    weight_threshold=0.0,
):
    """Write ECSW element weights on the full mesh for ParaView."""
    return save_hyperreduction_vtk(
        basis,
        data,
        path,
        method="ecsw",
        weight_threshold=weight_threshold,
    )


def save_ecm_vtk(
    basis,
    data,
    path="ecm_cubature_points.vtk",
    *,
    weight_threshold=0.0,
):
    """Write ECM quadrature points and the full mesh for ParaView."""
    return save_hyperreduction_vtk(
        basis,
        data,
        path,
        method="ecm",
        weight_threshold=weight_threshold,
    )


def _positive_interval(interval: int) -> int:
    if not isinstance(interval, (int, np.integer)) or interval <= 0:
        raise ValueError("interval must be a positive integer.")
    return int(interval)


def _write_pvd(path: Path, entries) -> Path:
    root = ET.Element(
        "VTKFile",
        type="Collection",
        version="0.1",
        byte_order="LittleEndian",
    )
    collection = ET.SubElement(root, "Collection")
    for time, filename in entries:
        ET.SubElement(
            collection,
            "DataSet",
            timestep=str(time),
            group="",
            part="0",
            file=filename,
        )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _point_history(U, mesh, time_axis=None):
    values = np.asarray(U)
    if values.ndim != 2:
        raise ValueError("Point-data history must be a two-dimensional array.")
    if not hasattr(mesh, "p"):
        raise TypeError("mesh must provide point coordinates through mesh.p.")

    n_points = np.asarray(mesh.p).shape[1]
    if time_axis is None:
        if values.shape[0] == n_points:
            time_axis = 1
        elif values.shape[1] == n_points:
            time_axis = 0
        else:
            raise ValueError(
                f"Neither axis of U={values.shape} matches mesh points ({n_points})."
            )
    if time_axis not in {0, 1}:
        raise ValueError("time_axis must be 0 or 1.")

    history = values if time_axis == 0 else values.T
    if history.shape[1] != n_points:
        raise ValueError(
            f"Point-data axis has length {history.shape[1]}, expected {n_points}."
        )
    return history


def _save_point_time_series(
    U,
    mesh,
    run_dir,
    prefix,
    *,
    extension,
    interval=10,
    point_data_name="Temperature",
    time_axis=None,
):
    interval = _positive_interval(interval)
    history = _point_history(U, mesh, time_axis=time_axis)
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)

    paths = []
    for output_index, step in enumerate(range(0, history.shape[0], interval)):
        path = output / f"{prefix}_{output_index:04d}.{extension}"
        mesh.save(path, point_data={point_data_name: history[step]})
        paths.append(path)
    return paths


def plot_scalar_field(
    values,
    basis,
    *,
    shading="gouraud",
    colorbar=True,
    show=False,
    **kwargs,
):
    """Plot a scalar field using scikit-fem's Matplotlib backend.
    
    TL;DR
    -----
    Plot a scalar field using scikit-fem's Matplotlib backend.
    """
    from skfem.visuals.matplotlib import plot

    axes = plot(
        basis,
        values,
        shading=shading,
        colorbar=colorbar,
        **kwargs,
    )
    if show:
        plt.show()
    return axes


def plot_scalar_field_comparison(
    fields,
    basis,
    *,
    titles=None,
    figsize=None,
    shading="gouraud",
    colorbar=True,
    shared_scale=True,
    aspect="equal",
    show=False,
    **kwargs,
):
    """Plot scalar fields side by side using a common color scale.
    
    TL;DR
    -----
    Plot scalar fields side by side using a common color scale.
    """
    values = np.asarray(fields, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("fields must be a non-empty one- or two-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("fields must contain only finite values.")

    count = values.shape[0]
    if titles is not None and len(titles) != count:
        raise ValueError("titles must contain one entry per field.")
    if figsize is None:
        figsize = (5 * count, 4)

    plot_kwargs = dict(kwargs)
    if shared_scale:
        vmin = float(values.min())
        vmax = float(values.max())
        if vmin == vmax:
            vmax = vmin + max(abs(vmin), 1.0) * np.finfo(float).eps
        plot_kwargs.setdefault("vmin", vmin)
        plot_kwargs.setdefault("vmax", vmax)

    fig, axes = plt.subplots(1, count, figsize=figsize, squeeze=False)
    axes = axes.ravel()
    for index, (field, ax) in enumerate(zip(values, axes)):
        plot_scalar_field(
            field,
            basis,
            ax=ax,
            shading=shading,
            colorbar=colorbar,
            show=False,
            **plot_kwargs,
        )
        if titles is not None:
            ax.set_title(titles[index])
        if aspect is not None:
            ax.set_aspect(aspect)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes


def save_vtk_solution(
    u,
    mesh,
    basis,
    scale,
    run_dir,
    prefix,
    split_dim=False,
    *,
    field_name=None,
):
    """Write one solution frame and return its path.
    
    TL;DR
    -----
    With ``field_name``, write a scalar field to ``{prefix}.vtu`` on the original
    mesh. Otherwise write displaced geometry to ``{prefix}.vtk``.
    """
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    values = np.asarray(u)
    nodal_values = float(scale) * values[np.asarray(basis.nodal_dofs)]
    if field_name is not None:
        if nodal_values.shape != (1, mesh.nvertices):
            raise ValueError("A scalar field needs one nodal value per mesh vertex.")
        path = output / f"{prefix}.vtu"
        mesh.save(path, point_data={field_name: nodal_values[0]})
        return path
    displaced_mesh = mesh.translated(nodal_values)
    path = output / f"{prefix}.vtk"

    point_data = None
    if split_dim:
        if nodal_values.ndim == 1:
            point_data = {"u": nodal_values}
        else:
            labels = ("x", "y", "z")
            if nodal_values.shape[0] > len(labels):
                raise ValueError("split_dim supports at most three displacement components.")
            point_data = {
                f"u_{labels[index]}": component
                for index, component in enumerate(nodal_values)
            }

    if point_data is None:
        displaced_mesh.save(path)
    else:
        displaced_mesh.save(path, point_data=point_data)
    return path


def generate_vtk(
    LS_test,
    LS_rom,
    mesh,
    basis,
    scale=1.0,
    num_test=5,
    out_dir="sol_vtk_files",
    split_dim=False,
    clean_out_dir=False,
    seed=0,
    *,
    field_name=None,
    indices=None,
):
    """Export deterministic, non-repeating FOM/ROM solution pairs.

    TL;DR
    -----
    Export deterministic, non-repeating FOM/ROM solution pairs. ``Test_k`` holds
    ``LS_test[indices[k - 1]]``; without ``indices`` the runs are a seeded random draw.
    With ``field_name``, scalar solutions are written as point data on the original
    mesh (see ``save_vtk_solution``).
    """
    if len(LS_test) != len(LS_rom):
        raise ValueError("LS_test and LS_rom must have the same length.")
    if not isinstance(num_test, (int, np.integer)) or num_test <= 0:
        raise ValueError("num_test must be a positive integer.")
    if num_test > len(LS_test):
        raise ValueError("num_test cannot exceed the number of available solutions.")

    output = Path(out_dir)
    if clean_out_dir and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    if indices is None:
        indices = np.random.default_rng(seed).choice(
            len(LS_test),
            size=num_test,
            replace=False,
        )
    else:
        indices = np.asarray(indices, dtype=int)[:num_test]
    for number, index in enumerate(indices, start=1):
        run_dir = output / f"Test_{number}"
        save_vtk_solution(
            LS_test[index],
            mesh,
            basis,
            scale,
            run_dir,
            f"test_sol_fos_{number}",
            split_dim,
            field_name=field_name,
        )
        save_vtk_solution(
            LS_rom[index],
            mesh,
            basis,
            scale,
            run_dir,
            f"test_sol_rom_{number}",
            split_dim,
            field_name=field_name,
        )
    return indices


def save_vtk_time_series(
    U,
    times,
    mesh,
    basis,
    scale,
    run_dir,
    prefix,
    interval=10,
    *,
    field_name=None,
):
    """Write VTK frames plus a PVD collection.
    
    TL;DR
    -----
    With ``field_name``, write scalar point data on the original geometry.
    Otherwise write displacement frames.
    """
    interval = _positive_interval(interval)
    history = np.asarray(U)
    times = np.asarray(times)
    if history.ndim != 2 or history.shape[1] != times.size:
        raise ValueError("U must have shape (ndofs, n_steps) with n_steps == len(times).")

    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    paths = []
    for output_index, step in enumerate(range(0, times.size, interval)):
        frame = f"{prefix}_{output_index:04d}"
        path = save_vtk_solution(
            history[:, step],
            mesh,
            basis,
            scale,
            output,
            frame,
            field_name=field_name,
        )
        paths.append(path)
        entries.append((times[step], path.name))

    pvd_path = _write_pvd(output / f"{prefix}.pvd", entries)
    return paths, pvd_path


def save_vtk_time_series_point(
    U,
    mesh,
    run_dir,
    prefix,
    interval=10,
    point_data_name="Temperature",
    time_axis=None,
):
    """Write scalar point-data history as VTK frames.
    
    TL;DR
    -----
    Write scalar point-data history as VTK frames.
    """
    return _save_point_time_series(
        U,
        mesh,
        run_dir,
        prefix,
        extension="vtk",
        interval=interval,
        point_data_name=point_data_name,
        time_axis=time_axis,
    )


def save_vtu_time_series_point(
    U,
    mesh,
    run_dir,
    prefix,
    interval=10,
    point_data_name="Temperature",
    time_axis=None,
):
    """Write scalar point-data history as VTU frames.
    
    TL;DR
    -----
    Write scalar point-data history as VTU frames.
    """
    return _save_point_time_series(
        U,
        mesh,
        run_dir,
        prefix,
        extension="vtu",
        interval=interval,
        point_data_name=point_data_name,
        time_axis=time_axis,
    )


def _sample_vertices(U, mesh, basis):
    values = np.asarray(U)
    probes = basis.probes(mesh.p)
    if values.ndim == 1:
        return probes @ values
    if values.ndim != 2:
        raise ValueError("U must have shape (ndofs,) or (n_steps, ndofs).")
    return np.asarray([probes @ snapshot for snapshot in values])


def save_vtu_time_series_point_vertexsample(
    U,
    mesh,
    basis,
    run_dir,
    prefix,
    interval=8,
    point_data_name="Temperature",
):
    """Sample a higher-order field at mesh vertices and write a VTU series.
    
    TL;DR
    -----
    Sample a higher-order field at mesh vertices and write a VTU series.
    """
    sampled = _sample_vertices(U, mesh, basis)
    if sampled.ndim != 2:
        raise ValueError("A time series requires U with shape (n_steps, ndofs).")
    return save_vtu_time_series_point(
        sampled,
        mesh,
        run_dir,
        prefix,
        interval=interval,
        point_data_name=point_data_name,
        time_axis=0,
    )


def save_vtu_point_vertexsample(
    U,
    mesh,
    basis,
    run_dir,
    fname,
    point_data_name="Temperature",
):
    """Sample one higher-order field at mesh vertices and write one VTU file.
    
    TL;DR
    -----
    Sample one higher-order field at mesh vertices and write one VTU file.
    """
    sampled = _sample_vertices(U, mesh, basis)
    if sampled.ndim != 1:
        raise ValueError("A single field requires U with shape (ndofs,).")
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{fname}.vtu"
    mesh.save(path, point_data={point_data_name: sampled})
    return path
