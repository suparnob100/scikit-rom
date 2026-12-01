"""Template domain definition.

TL;DR
-----
This module shows where a user should create the mesh, basis, and boundary degree-of-freedom sets.

Notes
-----
The returned dictionary is expected by the problem workflow classes.
Use the keys ``dirichlet_boundary_dofs`` and ``dirichlet_boundary_value``, as the
mixins in ``skrom.rom.problem_mixins`` and Studio do. The older keys
``dirichlet_dofs`` and ``dirichlet_value`` are still accepted:
``normalise_boundary_keys`` copies them to the new names.
"""

# Older templates returned these keys; map them to the current names.
LEGACY_BOUNDARY_KEYS = {
    'dirichlet_dofs': 'dirichlet_boundary_dofs',
    'dirichlet_value': 'dirichlet_boundary_value',
}


def normalise_boundary_keys(domain_dict):
    """Return ``domain_dict`` with the ``dirichlet_boundary_*`` keys filled in.

    TL;DR
    -----
    Accept the old ``dirichlet_dofs``/``dirichlet_value`` keys as a fallback.

    Notes
    -----
    A new key that is already present wins. The old keys are kept, so code that
    still reads them keeps working.
    """
    out = dict(domain_dict)
    for old, new in LEGACY_BOUNDARY_KEYS.items():
        if new not in out and old in out:
            out[new] = out[old]
    return out


def domain_(**kwargs):
    """Template for setting up the computational domain and boundary conditions.
    
    TL;DR
    -----
    Template for setting up the computational domain and boundary conditions.
    
    Parameters
    ----------
    kwargs : dict
        Any problem-specific parameters needed for mesh generation,
        basis construction, and boundary identification.
    
    Returns
    -------
    dict
        {
            'mesh': <mesh object>,
            'basis': <finite-element basis object>,
            'free_dofs': <array of free DOFs>,
            'dirichlet_boundary_dofs': <array of Dirichlet DOFs>,
            'dirichlet_boundary_value': <value imposed on Dirichlet BC>,
            # add other entries as needed
        }
    """
    # TODO: generate mesh
    # TODO: build finite-element basis
    # TODO: identify boundary DOFs
    # TODO: compute free DOFs

    return normalise_boundary_keys({
        'mesh': mesh,
        'basis': basis,
        'free_dofs': free_dofs,
        'dirichlet_boundary_dofs': dirichlet_boundary_dofs,
        'dirichlet_boundary_value': dirichlet_boundary_value,
    })