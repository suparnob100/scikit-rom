"""Facet ECSW and quadrature-point ECM for semilinear transient Galerkin models."""

import numpy as np
from scipy.sparse import coo_matrix

from skrom.rom import train_hyperreduction


def facet_probes(basis):
    """Sparse evaluation at the quadrature points of a scalar facet basis, in dx order."""
    npoints = basis.dx.size
    nquad = basis.dx.shape[1]
    rows = np.tile(np.arange(npoints), basis.Nbfun)
    nodes = np.repeat(basis.element_dofs, nquad, axis=1).ravel()
    values = np.concatenate([entry[0].ravel() for entry in basis.basis])
    probes = coo_matrix((values, (rows, nodes)), shape=(npoints, basis.N)).tocsr()
    probes.eliminate_zeros()
    return probes


class BoundaryCubature:
    """Sample a scalar nonlinear boundary law and project all other terms exactly.

    The step residual on the free DOFs is
    `left @ (u - reference) + right @ (uprev - reference)`
    plus the integral of `law(theta * u + (1 - theta) * uprev)` against the
    test function, minus the prescribed load. The two operators and equilibrium
    reference are fixed. `project_loads(V)(param)` returns all time-step loads
    projected onto V, with one row per step. An optional `full_loads(param)`
    returns those same loads on all spatial DOFs for full-order residual scoring.
    """

    def __init__(self, facets, left, right, theta, reference, law, derivative, project_loads, *, full_loads=None):
        self.facets = facets
        self.left = left
        self.right = right
        self.theta = theta
        self.reference = np.asarray(reference)
        self.law = law
        self.derivative = derivative
        self.project_loads = project_loads
        self.full_loads = full_loads
        self.probes = facet_probes(facets)

    def full_residual(self, history, param):
        """Evaluate every full-order residual at all quadrature points in one batch."""
        old, new = history[:-1] - self.reference, history[1:] - self.reference
        theta_state = (1 - self.theta) * history[:-1] + self.theta * history[1:]
        values = self.law(self.probes @ theta_state.T)
        boundary = self.probes.T @ (self.facets.dx.ravel()[:, None] * values)
        return (self.left @ new.T + self.right @ old.T + boundary).T - self.full_loads(param)

    def training_matrix(self, method, basis, histories, *, stride):
        """ECSW (per facet) or ECM (per surface point) training matrix of the theta states of the trajectories."""
        if stride < 1:
            raise ValueError("Boundary cubature snapshot_stride must be at least 1.")
        nfacets, nquad = self.facets.dx.shape
        project = (self.probes @ basis).T * self.facets.dx.ravel()
        states = self.theta * histories[:, 1::stride] + (1 - self.theta) * histories[:, :-1:stride]
        law = self.law((self.probes @ states.reshape(-1, self.facets.N).T).T)
        if method == "ecsw":
            matrix = np.einsum("sfq,rfq->srf", law.reshape(-1, nfacets, nquad),
                               project.reshape(-1, nfacets, nquad)).reshape(-1, nfacets)
        elif method == "ecm":
            matrix = np.einsum("sp,rp->srp", law, project).reshape(-1, nfacets * nquad)
        else:
            raise ValueError(f"Boundary cubature does not support {method!r}.")
        print(f"[studio] {method.upper()} boundary training matrix {matrix.shape}", flush=True)
        return matrix

    def train(self, method, basis, histories, *, stride, matrix=None, **options):
        """Train on the theta states of the supplied full-order trajectories.

        ``matrix`` replaces the training matrix, e.g. its compressed rows from an earlier SVD."""
        nfacets, nquad = self.facets.dx.shape
        if matrix is None:
            matrix = self.training_matrix(method, basis, histories, stride=stride)
        if method == "ecm":
            options.update(n_elements=nfacets, n_gauss_points=nquad)
        data = train_hyperreduction(method, matrix, **options)
        data.metadata.update(
            sampling_domain="boundary",
            sampled_facets=int(data.active_elements.size),
            total_facets=nfacets,
            sampled_quadrature_points=int(np.count_nonzero(data.weights)) * (nquad if method == "ecsw" else 1),
            total_quadrature_points=nfacets * nquad,
            snapshot_stride=stride,
        )
        if data.status is not None:
            data.metadata["training_status"] = data.status
        return data

    def display_cells(self, data):
        """Volume cells touching the sampled facets, for Studio's active-cell overlay."""
        facets = self.facets.find[data.active_elements]
        cells = self.facets.mesh.f2t[:, facets]
        return np.unique(cells[cells >= 0])

    def reduced_solver(self, basis, reference, data, *, tol, maxit):
        """Preproject the affine terms and restrict the nonlinear term to sampled points."""
        if not np.allclose(reference, self.reference, rtol=0, atol=1e-10):
            raise ValueError("Boundary cubature requires a ROM centered at its equilibrium reference.")
        weights = np.ones(self.facets.dx.size) if data is None else data.weights
        if data is not None and data.method.value == "ecsw":
            weights = np.repeat(weights, self.facets.dx.shape[1])
        weights = weights.ravel()
        selected = np.flatnonzero(weights)
        if selected.size == 0:
            raise ValueError("Boundary cubature training selected no quadrature points.")
        probes = self.probes[selected]
        trace = probes @ basis
        offset = probes @ self.reference
        project = trace.T * (self.facets.dx.ravel()[selected] * weights[selected])
        left = basis.T @ (self.left @ basis)
        right = basis.T @ (self.right @ basis)
        loads = self.project_loads(basis)
        theta = self.theta

        def solve(param, initial):
            load = loads(param)
            a = basis.T @ (initial - reference)
            history = np.empty((len(a), len(load) + 1))
            history[:, 0] = a
            for step, force in enumerate(load, 1):
                fixed = right @ a - force
                previous_trace = offset + (1 - theta) * (trace @ a)
                for iteration in range(maxit + 1):
                    temperature = previous_trace + theta * (trace @ a)
                    residual = left @ a + fixed + project @ self.law(temperature)
                    if np.linalg.norm(residual) < tol:
                        break
                    if iteration == maxit:
                        raise RuntimeError(f"Boundary cubature Newton did not converge at step {step}.")
                    tangent = left + (project * (theta * self.derivative(temperature))) @ trace
                    a = a + np.linalg.solve(tangent, -residual)
                history[:, step] = a
            return history

        return solve
