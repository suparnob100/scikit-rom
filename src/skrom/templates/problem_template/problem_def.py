"""Template problem class definition.

TL;DR
-----
This module provides the editable skeleton for a scikit-rom problem class.

Notes
-----
It wires together domain setup, forms, properties, FOM operators, ROM operators, and hyper-ROM hooks.
"""

import numpy as np
import os
from skrom.problem_classes.masterclass import Problem, register_problem

# Derive the problem name from this file’s parent folder
PROBLEM_NAME = os.path.basename(os.path.dirname(__file__))


@register_problem(PROBLEM_NAME)
class ProblemTemplate(Problem):
    """Template for an affine or non-linear reduced-order-model (ROM) problem.
    
    TL;DR
    -----
    Template for an affine or non-linear reduced-order-model (ROM) problem.
    """

    # ------------------------------------------------------------------
    # Geometry & discretisation
    # ------------------------------------------------------------------
    def domain(self):
        """Import domain information from **domain.py** in the local directory.
        No geometry is built here – we simply delegate to *domain_*.
        
        TL;DR
        -----
        Import domain information from **domain.py** in the local directory.
        
        Example
        -------
        >>> from domain import domain_, normalise_boundary_keys
        >>> return normalise_boundary_keys(domain_())
        
        Required keys (but not limited to) in the returned dict:
        * 'mesh', 'basis'
        * 'free_dofs', 'dirichlet_boundary_dofs', 'dirichlet_boundary_value'

        The older keys 'dirichlet_dofs' and 'dirichlet_value' are accepted as a
        fallback: ``normalise_boundary_keys`` copies them to the new names.
        """
        # TODO: from domain import domain_, normalise_boundary_keys
        # return normalise_boundary_keys(domain_())
        raise NotImplementedError("Define domain(...)")

    # ------------------------------------------------------------------
    # Weak forms
    # ------------------------------------------------------------------
    def bilinear_forms(self):
        """Import element-level bilinear (or Jacobian) forms from
        **bilinear_forms.py**.  Nothing is assembled here – we merely hand back
        the callables.
        
        TL;DR
        -----
        Import element-level bilinear (or Jacobian) forms from.
        
        Example
        -------
        >>> from bilinear_forms import a1, a2
        >>> return [a1, a2]
        """
        # TODO: from bilinear_forms import a1, a2
        # return [a1, a2]
        raise NotImplementedError("Define bilinear_forms(...)")

    def linear_forms(self):
        """Import element-level linear / residual forms from **linear_forms.py**.
        No assembly happens here – we just return the callables.
        
        TL;DR
        -----
        Import element-level linear / residual forms from **linear_forms.py**.
        
        Example
        -------
        >>> from linear_forms import f1, f2
        >>> return [f1, f2]
        """
        # TODO: from linear_forms import f1, f2
        # return [f1, f2]
        raise NotImplementedError("Define linear_forms(...)")

    # ------------------------------------------------------------------
    # Material / source coefficients
    # ------------------------------------------------------------------
    def properties(self):
        """Import coefficient-generating functions (e.g. *k(μ)*, *q(β)*, …) from
        **properties.py** located in the same folder.
        
        TL;DR
        -----
        Import coefficient-generating functions (e.g.
        
        Example
        -------
        >>> from properties import k_func, q_func
        >>> return [k_func, q_func]
        """
        # TODO: from properties import k_func, q_func
        # return [k_func, q_func]
        raise NotImplementedError("Define properties(...)")

    # ------------------------------------------------------------------
    # Parameter sampling
    # ------------------------------------------------------------------
    def parameters(self, n_samples):
        """Import a sampling-design generator from **params.py**.  The helper
        function constructs training / test parameter sets.
        
        TL;DR
        -----
        Import a sampling-design generator from **params.py**.
        
        Example
        -------
        >>> from params import parameters
        >>> return parameters(n_samples)
        """
        # TODO: from params import parameters
        # return parameters(n_samples)
        raise NotImplementedError("Define parameters(...)")

    # ------------------------------------------------------------------
    # Full-order model (FOM)
    # ------------------------------------------------------------------
    def fom_operators(self, cls):
        """Assemble (and cache) full-order operators (e.g. stiffness, mass)
        used by **fom_solver**.
        
        TL;DR
        -----
        Assemble (and cache) full-order operators (e.g.
        
        Parameters
        ----------
        cls : master workflow object
            Runtime-state container injected by the master class.  Provides
            simulation metadata such as **cls.cur_itr** (current sample),
            solver tolerances, logging utilities, etc.
        """
        raise NotImplementedError("Define fom_operators(...)")

    def fom_rhs(self, cls):
        """Assemble (and cache) the full-order RHS vector consumed by
        **fom_solver** and hyper-reduction routines.
        
        TL;DR
        -----
        Assemble (and cache) the full-order RHS vector consumed by.
        
        Parameters
        ----------
        cls : master workflow object
            Simulation context (see *fom_operators* docstring).
        """
        raise NotImplementedError("Define fom_rhs(...)")

    def fom_solver(self, cls, param):
        """Solve the high-fidelity model for one parameter point.
        
        TL;DR
        -----
        Solve the high-fidelity model for one parameter point.
        
        Notes
        -----
        Called automatically by the master class when a simulation is run.
        
        Parameters
        ----------
        cls : master workflow object
            Contains run-time info such as **cls.cur_itr**.
        param : ndarray or scalar
            Parameter vector/value μ at which to solve.
        
        Returns
        -------
        full_solution : ndarray
        """
        raise NotImplementedError("Define fom_solver(...)")

    # ------------------------------------------------------------------
    # Reduced-order model (ROM)
    # ------------------------------------------------------------------
    def reduced_operators(self, cls, param):
        """Project FOM operators onto the reduced basis so **rom_solver** can work
        in a low-dimensional space.
        
        TL;DR
        -----
        Project FOM operators onto the reduced basis so **rom_solver** can work.
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define reduced_operators(...)")

    def rom_solver(self, cls, param):
        """Solve the reduced-order model and reconstruct the high-dimensional
        field.
        
        TL;DR
        -----
        Solve the reduced-order model and reconstruct the high-dimensional.
        
        Notes
        -----
        Called automatically by the master class during a simulation.
        
        Parameters
        ----------
        cls : master workflow object
            Gives access to run-time metadata (e.g. **cls.cur_itr**).
        param : ndarray or scalar
            Parameter vector/value μ.
        
        Returns
        -------
        u_red
            *u_red* – parameter-scaled modal coefficients  
        """
        raise NotImplementedError("Define rom_solver(...)")

    # ------------------------------------------------------------------
    # Hyper-reduction (ECSW / DEIM / GNAT / ECM)
    # ------------------------------------------------------------------
    def hyper_rom_operators_ecsw(self, cls, param):
        """Compute operators (sampling matrices, weights, …) for the ECSW method.
        
        TL;DR
        -----
        Compute operators (sampling matrices, weights, …) for the ECSW method.
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define hyper_rom_operators_ecsw(...)")

    def hyper_rom_operators_deim(self, cls, param):
        """Compute operators (interpolation indices, projection matrices, …)
        for the DEIM method.
        
        TL;DR
        -----
        Compute operators (interpolation indices, projection matrices, …).
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define hyper_rom_operators_deim(...)")

    def hyper_rom_operators_gnat(self, cls, param):
        """Compute the sampled fully discrete residual and Jacobian action.

        A GNAT problem should return the quantities required by its
        Gauss--Newton least-squares update, normally assembled through
        ``create_hyperreduced_linear_form`` and
        ``create_hyperreduced_bilinear_form``.
        """
        raise NotImplementedError("Define hyper_rom_operators_gnat(...)")

    def hyper_rom_solver_deim(self, cls, param):
        """Solve the DEIM hyper-reduced model.
        
        TL;DR
        -----
        Solve the DEIM hyper-reduced model.
        
        Notes
        -----
        Called automatically by the master class when a DEIM-based simulation
        is executed.
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define hyper_rom_solver_deim(...)")

    def hyper_rom_solver_ecsw(self, cls, param):
        """Solve the ECSW hyper-reduced model.
        
        TL;DR
        -----
        Solve the ECSW hyper-reduced model.
        
        Notes
        -----
        Called automatically by the master class when an ECSW-based simulation
        is executed.
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define hyper_rom_solver_ecsw(...)")

    def hyper_rom_solver_gnat(self, cls, param):
        """Solve the GNAT fully discrete minimum-residual model.

        Residual snapshots should be collected at nonlinear iterations across
        training parameters and time steps before calling
        ``train_hyperreduction('gnat', ...)``.
        """
        raise NotImplementedError("Define hyper_rom_solver_gnat(...)")
    
    def hyper_rom_solver_ecm(self, cls, param):
        """Solve the ECM hyper-reduced model.
        
        TL;DR
        -----
        Solve the ECM hyper-reduced model.
        
        Notes
        -----
        Called automatically by the master class when an ECM-based simulation
        is executed.
        
        Parameters
        ----------
        cls : master workflow object
        param : ndarray or scalar   – parameter vector/value μ
        """
        raise NotImplementedError("Define hyper_rom_solver_ecm(...)")
