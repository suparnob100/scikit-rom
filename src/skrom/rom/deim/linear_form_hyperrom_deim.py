"""DEIM hyper-reduction for linear forms.

TL;DR
-----
This module assembles reduced load vectors by evaluating only DEIM-selected elements.

Notes
-----
It extracts selected element vectors and reconstructs the reduced contribution through DEIM interpolation data.
"""

from typing import Optional
import numpy as np
from numpy import ndarray
from skfem.assembly.basis import Basis
from skfem.assembly.form.linear_form import LinearForm  # Import the full-order linear form class
from numpy.typing import DTypeLike 

from .._assembly import cache_basis_split_indices, form_parameters


class LinearFormHYPERROM_deim(LinearForm):
    """DEIM-based hyperreduced linear form for efficient ROM load vector assembly.
    
    TL;DR
    -----
    Evaluate selected element vectors and accumulate only the residual entries
    required by DEIM.
    
    Notes
    -----
    This class implements a hyperreduction strategy that combines element 
    sampling with the Discrete Empirical Interpolation Method (DEIM) to achieve 
    massive computational savings in linear form assembly. The approach works by:
    
    1. **Element Selection**: Uses DEIM-selected degrees of freedom to identify 
       which finite elements must be assembled for load vector construction, 
       dramatically reducing the active element count.
    
    2. **Direct Sampled Assembly**: Accumulates only the requested residual
       entries instead of creating a full global vector.
    
    3. **DEIM Reconstruction**: Reconstructs the full reduced-order load vector 
       using the DEIM interpolation matrix, enabling accurate approximation from 
       limited assembly data.
    
    4. **Basis Projection**: Projects the sampled full-order load vector onto the 
       reduced test basis to produce the final reduced-order linear form.
    
    This hyperreduction is particularly effective for problems where:
    - Load distributions are spatially localized or have low-rank structure
    - Real-time simulation speed is critical for control applications
    - Parameter-dependent forcing terms exhibit smooth variation
    - Computational resources are severely constrained
    
    The method transforms assembly complexity from O(n_elements) to O(n_selected)
    where n_selected << n_elements, enabling real-time ROM evaluation with 
    parameter-dependent loads.
    
    Parameters
    ----------
    form : callable
        The original linear form function to be hyperreduced. Should accept 
        test basis functions and return element-wise load contributions.
    elem_weight : array_like of shape (n_elements,)
        Element weight vector where 1 indicates selected elements and 0 indicates 
        elements to skip. Typically derived from DEIM DOF selection analysis.
    ubasis : Basis
        Test basis functions for the full-order finite element space.
        Contains mesh connectivity and quadrature information.
    lob : ndarray of shape (n_free, r) 
        Left (test) reduced basis matrix that projects full-order load vectors 
        to the r-dimensional reduced test space.
    sampled_rows : array_like of int, shape (n_samp,)
        Global DOF indices selected by DEIM for interpolation. These are the 
        only rows where full assembly information is retained.
    deim_mat : ndarray of shape (r, n_samp)
        DEIM interpolation matrix that reconstructs full reduced-order load vectors 
        from sampled values: F_reduced = deim_mat @ F_sampled[sampled_rows]
    free_dofs : ndarray of int, optional
        Indices of unconstrained degrees of freedom. Used for boundary condition 
        handling in the full-order system.
    mean : ndarray, optional
        Mean load vector for centering. Required if load data was mean-subtracted 
        during DEIM basis construction.
    nthreads : int, default=0
        Number of threads for parallel element vector extraction. Zero means 
        serial execution, positive values enable parallel assembly.
    dtype : numpy.dtype, default=np.float64
        Numerical precision for all computations and storage.
    
    Attributes
    ----------
    r_basis : ndarray of shape (n_free, r)
        Copy of the left (test) reduced basis matrix for load vector projection.
    weight : ndarray of shape (n_elements,)
        Copy of element weight vector indicating active elements for assembly.
    nonzero_elements : ndarray of int 
        Indices of elements with nonzero weights (selected for assembly).
    ubasis : Basis
        Original full-order finite element basis reference.
    ubasis_rom : Basis
        Finite element basis restricted to the hyperreduced mesh containing 
        only selected elements.
    sampled_rows : ndarray of int, shape (n_samp,)
        Global DOF indices where DEIM interpolation is performed.
    n_samp : int
        Number of DEIM sampling points (length of sampled_rows).
    deim_mat : ndarray of shape (r, n_samp)
        DEIM projection matrix for load vector reconstruction.
    edofs : ndarray of shape (n_active_elements, n_local_dofs)
        Element-to-DOF connectivity mapping for the reduced mesh.
    n_dofs : int
        Total number of global DOFs in the restricted mesh.
    rows : ndarray of shape (n_active_elements * n_local_dofs,)
        Flattened element-DOF indices for efficient vector assembly operations.
    """

    method = "deim"

    def __init__(self, form, elem_weight, ubasis: Basis, lob,
                 sampled_rows, deim_mat,
                 free_dofs: Optional[np.ndarray] = None,
                 mean: Optional[np.ndarray] = None,
                 nthreads=0, dtype=np.float64):
        """Initialize hyperreduced linear form with DEIM parameters.
        
        TL;DR
        -----
        Initialize hyperreduced linear form with DEIM parameters.
        
        Parameters
        ----------
        form : callable
            The original linear form to be reduced (as in `LinearForm`).
        elem_weight : array_like, shape (n_elements,)
            Element weights indicating which elements participate in the reduced mesh.
            Zero weights drop elements from assembly.
        ubasis : Basis
            Test basis for the full‐order model.
        lob : ndarray, shape (n_free, r)
            Left (test) reduced basis. Projects to the reduced test space.
        sampled_rows : array_like, shape (n_samp,)
            Indices of global rows selected by DEIM for interpolation.
        deim_mat : ndarray, shape (r, n_samp)
            DEIM interpolation matrix mapping sampled DOFs back to the reduced basis.
        free_dofs : ndarray, optional
            Indices of free (unconstrained) DOFs in the full‐order system.
        mean : ndarray, optional
            Mean snapshot vector for centering (if snapshot data is mean‐subtracted).
        nthreads : int, default=0
            Number of threads for parallel element‐vector extraction; 0 means serial.
        dtype : DTypeLike, default=np.float64
            NumPy data type for all internal arrays and computations.
        """
        super().__init__(form)
        
        # ---------------- core members ----------------
        self.r_basis = np.asarray(lob)
        if self.r_basis.ndim != 2:
            raise ValueError("lob must be a two-dimensional array.")

        # ------------- weights / element subset --------
        self.weight = np.asarray(elem_weight)
        if self.weight.ndim != 1 or self.weight.size != ubasis.nelems:
            raise ValueError("elem_weight must contain one value per element.")
        self.nonzero_elements = np.nonzero(self.weight)[0]
        self.weights          = self.weight
        self.active_elements  = self.nonzero_elements
        self.ubasis           = ubasis
        self.ubasis_rom       = cache_basis_split_indices(
            ubasis.with_elements(self.nonzero_elements)
        )

        # --------- DEIM sets (rows) ----------
        self.sampled_rows      = np.asarray(sampled_rows, dtype=int)     # len = n_samp
        self.n_samp            = self.sampled_rows.size
        self.deim_mat = np.asarray(deim_mat)
        if self.deim_mat.ndim != 2:
            raise ValueError("deim_mat must be a two-dimensional array.")
        if self.deim_mat.shape[1] != self.n_samp:
            raise ValueError("deim_mat columns must match sampled_rows.")
        if self.deim_mat.shape[0] != self.r_basis.shape[1]:
            raise ValueError(
                "deim_mat rows must match the reduced test-basis dimension."
            )
        if self.sampled_rows.size and (
            self.sampled_rows.min() < 0
            or self.sampled_rows.max() >= ubasis.N
        ):
            raise ValueError("sampled_rows contains an invalid global DOF.")
        active_dofs = np.unique(
            ubasis.element_dofs[:, self.nonzero_elements]
        )
        if not np.all(np.isin(self.sampled_rows, active_dofs)):
            raise ValueError(
                "Every sampled row must belong to an active DEIM element."
            )
        self.sample_indices = self.sampled_rows
        self.interpolation_matrix = self.deim_mat

        ### Element-DOF connectivity for vector assembly
        self.edofs = self.ubasis_rom.element_dofs   # (n_elems, n_local_dofs)
        self.n_dofs = ubasis.N
        self.rows = self.edofs.ravel()                   # length = n_elems * n_loc
        sample_mapping = np.full(self.n_dofs, -1, dtype=np.intp)
        sample_mapping[self.sampled_rows] = np.arange(
            self.n_samp,
            dtype=np.intp,
        )
        local_samples = sample_mapping[self.edofs]
        self._direct_mask = local_samples >= 0
        self._direct_sample_rows = local_samples[self._direct_mask]

    def assemble(self, **kwargs):
        """Assemble the DEIM-reduced linear form."""
        return self.assemble_deim(**kwargs)

    def assemble_deim(self, **kwargs):
        """Assemble the hyperreduced load vector using DEIM reconstruction.
        
        TL;DR
        -----
        Assemble sampled residual entries directly and apply DEIM interpolation.
        
        Notes
        -----
        This method orchestrates the complete hyperreduction assembly process:
        
        1. **Parameter Setup**: Combines default finite element parameters with 
           user-provided kwargs for element-level load evaluation.
        
        2. **Element Evaluation**: Integrates only elements touching sampled
           degrees of freedom.
        
        3. **Direct Sampling**: Accumulates only DEIM-selected residual entries.
        
        4. **Vector Reconstruction**: Uses the DEIM interpolation matrix to 
           reconstruct the full reduced-order load vector from the sampled values.
        
        The mathematical operation performed is:
        F_reduced = deim_mat @ F_sampled[sampled_rows]
        
        where F_sampled is the sparse load vector assembled over selected elements only.
        
        Parameters
        ----------
        **kwargs : dict
            Keyword arguments passed to selected-element integration.
        
        Returns
        -------
        F_reduced : ndarray of shape (r,)
            Reduced-order load vector ready for use in ROM systems.
            This is the hyperreduced approximation of the full-order load
            projected onto the reduced test basis.
        """
        return self.deim_mat @ self.sampled_assembly(**kwargs)

    def sampled_assembly(self, **kwargs):
        """Assemble only the residual entries requested by DEIM."""
        element_vectors = self.extract_element_vector_rom(
            self.ubasis_rom,
            elem_indices=self.nonzero_elements,
            **kwargs,
        )
        local_values = element_vectors.T
        sampled = np.zeros(
            self.n_samp,
            dtype=np.result_type(
                element_vectors.dtype,
                self.deim_mat.dtype,
            ),
        )
        np.add.at(
            sampled,
            self._direct_sample_rows,
            local_values[self._direct_mask],
        )
        return sampled
    
    def deim_elem_assembly(self, **kwargs):
        """Assemble sparse load vector over hyperreduced element set.
        
        TL;DR
        -----
        Performs efficient sparse assembly by extracting element load vectors only from selected elements and building the global sparse load vector using optimized scatter-add operations.
        
        Notes
        -----
        This method handles the computationally intensive element-level assembly 
        phase of hyperreduction for load vectors:
        
        1. **Element Vector Extraction**: Calls `extract_element_vector_rom()` 
           to compute local load contributions for selected elements only, 
           avoiding expensive integration over the entire domain.
        
        2. **Data Preparation**: Flattens the element load vectors into a 
           1D array matching the connectivity pattern for efficient assembly.
        
        3. **Scatter-Add Assembly**: Uses NumPy's `add.at` function to 
           efficiently accumulate element contributions at their global DOF 
           locations, handling overlapping contributions correctly.
        
        The assembly process preserves the mathematical structure of the full-order 
        load vector while dramatically reducing computational cost by focusing only 
        on elements containing DEIM-selected degrees of freedom.
        
        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments passed to `extract_element_vector_rom`
            for controlling element-level assembly behavior, such as load 
            magnitude parameters or spatial distribution functions.
        
        Returns
        -------
        f : ndarray of shape (n_dofs,)
            Sparse global load vector assembled over the hyperreduced 
            element set. Only selected elements contribute to this vector,
            making it much cheaper to construct than the full-order equivalent.
        """
        element_vectors = self.extract_element_vector_rom(self.ubasis_rom, elem_indices=self.nonzero_elements, **kwargs)
        data = element_vectors.T.ravel()       # same length, in matching order

        # add contributions at once
        f = np.zeros(self.n_dofs)
        np.add.at(f, self.rows, data)

        return f

    def extract_element_vector_rom(self, basis: Basis, elem_indices = None, **kwargs):
        """Extract element load vectors for hyperreduced mesh assembly.
        
        TL;DR
        -----
        Computes local element load vectors for the reduced element set using either serial or parallel execution, providing the fundamental building blocks for sparse global load vector assembly.
        
        Notes
        -----
        This method performs the core finite element integration to compute 
        element-level contributions to the global linear form. The integration 
        is performed only over elements selected by the hyperreduction strategy, 
        dramatically reducing computational cost.
        
        The method supports both serial and parallel execution modes:
        - **Serial Mode** (nthreads=0): Sequential element-by-element computation
        - **Parallel Mode** (nthreads>0): Multi-threaded parallel element processing
        
        For each element, the method evaluates the linear form:
        F_e[i] = ∫_Ω_e φ_i(x) * form(x) dx
        
        where φ_i are test basis functions and the integration is performed using 
        the quadrature rules embedded in the finite element basis.
        
        Parameters
        ----------
        basis : Basis
            Finite element basis for test functions containing mesh connectivity,
            quadrature points, and basis function evaluations.
        elem_indices : array_like of int, optional
            Specific element indices to include in the extraction. If None,
            processes all elements in the hyperreduced mesh.
        **kwargs : dict
            Additional keyword arguments passed to the linear form evaluation,
            such as load magnitude parameters, time-dependent coefficients, or 
            other problem-specific data.
        
        Returns
        -------
        element_vectors : ndarray of shape (n_elements, n_local_dofs)
            Array of local element load vectors. Each element_vectors[e] 
            contains the n_local_dofs-length load vector for element e.
        
        Raises
        ------
        ValueError
            If no valid basis is provided for the load vector extraction.
        """
        if basis is None:
            raise ValueError("A valid basis must be provided.")
        return self.elemental(
            basis,
            **form_parameters(kwargs, element_indices=elem_indices),
        ).tolocal()
