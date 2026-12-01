"""DEIM hyper-reduction for bilinear forms.

TL;DR
-----
This module assembles reduced stiffness operators by evaluating only DEIM-selected elements.

Notes
-----
It uses selected element matrices and interpolation data to approximate the full reduced bilinear contribution.
"""

from typing import Optional
import numpy as np
from numpy import ndarray
from skfem.assembly.basis import Basis
from skfem.assembly.form.bilinear_form import BilinearForm  
from numpy.typing import DTypeLike 
from scipy.sparse import coo_matrix

from .._assembly import (
    cache_basis_split_indices,
    form_parameters,
    reduced_dof_mapping,
)


class BilinearFormHYPERROM_deim(BilinearForm):
    """DEIM-based hyperreduced bilinear form for efficient ROM assembly.
    
    TL;DR
    -----
    Evaluate selected element matrices and accumulate only the sampled,
    reduced Jacobian rows required by DEIM.
    
    Notes
    -----
    This class implements a hyperreduction strategy that combines element 
    sampling with the Discrete Empirical Interpolation Method (DEIM) to achieve 
    massive computational savings in bilinear form assembly. The approach works by:
    
    1. **Element Selection**: Uses DEIM-selected degrees of freedom to identify 
       which finite elements must be assembled, dramatically reducing the active 
       element count from thousands to tens.
    
    2. **Direct Sampled Assembly**: Accumulates only selected test rows and
       projects their columns onto the reduced trial basis.
    
    3. **DEIM Reconstruction**: Reconstructs the full reduced-order operator using 
       the DEIM interpolation matrix, enabling accurate approximation from 
       limited assembly data.
    
    4. **Basis Projection**: Projects the sampled full-order matrix onto the 
       reduced basis to produce the final reduced-order bilinear form.
    
    This hyperreduction is particularly effective for problems where:
    - Nonlinear effects are spatially localized
    - Real-time simulation speed is critical
    - The parameter-dependent operators have low-rank structure
    - Computational resources are severely constrained
    
    The method transforms assembly complexity from O(n_elements) to O(n_selected)
    where n_selected << n_elements, enabling real-time nonlinear ROM evaluation.
    
    Parameters
    ----------
    form : callable
        The original bilinear form function to be hyperreduced. Should accept 
        basis functions and return element-wise contributions.
    elem_weight : array_like of shape (n_elements,)
        Element weight vector where 1 indicates selected elements and 0 indicates 
        elements to skip. Typically derived from DEIM DOF selection.
    ubasis : Basis
        Trial/test basis functions for the full-order finite element space.
        Contains mesh connectivity and quadrature information.
    lob : ndarray of shape (n_free, r) 
        Left (test) reduced basis matrix. Currently unused in this implementation
        but maintained for interface compatibility.
    rob : ndarray of shape (n_free, r)
        Right (trial) reduced basis matrix that projects full-order solutions 
        to the r-dimensional reduced space.
    sampled_rows : array_like of int, shape (n_samp,)
        Global DOF indices selected by DEIM for interpolation. These are the 
        only rows where full assembly information is retained.
    deim_mat : ndarray of shape (r, n_samp)
        DEIM interpolation matrix that reconstructs full reduced-order operators 
        from sampled values: A_reduced = deim_mat @ A_sampled[sampled_rows] @ rob
    vbasis : Basis, optional
        Test function basis. If None, defaults to ubasis for Galerkin methods.
    free_dofs : ndarray of int, optional
        Indices of unconstrained degrees of freedom. Used for boundary condition 
        handling in the full-order system.
    mean : ndarray, optional
        Mean solution snapshot for centering. Required if snapshot data was 
        mean-subtracted during basis construction.
    nthreads : int, default=0
        Number of threads for parallel element matrix extraction. Zero means 
        serial execution, positive values enable parallel assembly.
    dtype : numpy.dtype, default=np.float64
        Numerical precision for all computations and storage.
    
    Attributes
    ----------
    weight : ndarray of shape (n_elements,)
        Copy of element weight vector indicating active elements.
    nonzero_elements : ndarray of int 
        Indices of elements with nonzero weights (selected for assembly).
    ubasis_rom : Basis
        Finite element basis restricted to the hyperreduced mesh containing 
        only selected elements.
    sampled_rows : ndarray of int, shape (n_samp,)
        Global DOF indices where DEIM interpolation is performed.
    n_samp : int
        Number of DEIM sampling points (length of sampled_rows).
    deim_mat : ndarray of shape (r, n_samp)
        DEIM projection matrix for operator reconstruction.
    edofs : ndarray of shape (n_active_elements, n_local_dofs)
        Element-to-DOF connectivity mapping for the reduced mesh.
    n_elems : int
        Number of active elements in the hyperreduced mesh.
    n_loc : int
        Number of local degrees of freedom per element.
    n_dofs : int
        Total number of global DOFs in the restricted mesh.
    rows, cols : ndarray
        Broadcasted row and column indices for sparse matrix assembly.
    row_flat, col_flat : ndarray
        Flattened index arrays for efficient COO matrix construction.
    """

    method = "deim"

    def __init__(self, form, elem_weight,
                 ubasis: Basis, lob, rob,
                 sampled_rows, deim_mat,
                 vbasis: Optional[Basis] = None,
                 free_dofs: Optional[ndarray] = None,
                 mean: Optional[ndarray] = None,
                 nthreads: int = 0,
                 dtype: DTypeLike = np.float64):
        """Initialize hyperreduced bilinear form with DEIM parameters.
        
        TL;DR
        -----
        Initialize hyperreduced bilinear form with DEIM parameters.
        
        Parameters
        ----------
        form : callable
            The original bilinear form to be reduced (as in `BilinearForm`).
        elem_weight : array_like, shape (n_elements,)
            Element weights (1 for selected elements) indicating which elements 
            participate in the reduced mesh. Zero weights drop elements from assembly.
        ubasis : Basis
            Trial/test basis for the full‐order model.
        lob, rob : ndarray, shape (n_free, r)
            Left (test) and right (trial) reduced bases. `rob` projects to the
            reduced trial space; `lob` is unused here (can pass `None`).
        sampled_rows : array_like, shape (n_samp,)
            Indices of global rows selected by DEIM for interpolation.
        deim_mat : ndarray, shape (r, n_samp)
            DEIM interpolation matrix mapping sampled DOFs back to the reduced basis.
        vbasis : Basis, optional
            Test basis for reduced assembly. Defaults to `ubasis` if not provided.
        free_dofs : ndarray, optional
            Indices of free (unconstrained) DOFs in the full‐order system.
        mean : ndarray, optional
            Mean snapshot vector for centering (if snapshot data is mean‐subtracted).
        nthreads : int, default=0
            Number of threads for parallel element‐matrix extraction; 0 means serial.
        dtype : DTypeLike, default=np.float64
            NumPy data type for all internal arrays and computations.
        """
        super().__init__(form)

        # ---------------- core variables ----------------
        self.rob = np.asarray(rob)
        if self.rob.ndim != 2:
            raise ValueError("rob must be a two-dimensional array.")
        self.free_dofs = (
            None
            if free_dofs is None
            else np.asarray(free_dofs, dtype=np.intp).ravel()
        )
        trial_mapping = reduced_dof_mapping(
            ubasis.N,
            self.free_dofs,
            (self.rob.shape[0],),
        )
        self.trial_mapping = trial_mapping
        self.trial_dofs = np.flatnonzero(trial_mapping >= 0)
        if self.rob.shape[0] == ubasis.N:
            self.trial_dofs = np.arange(ubasis.N, dtype=np.intp)

        # ------------- sampled mesh --------
        self.weight = np.asarray(elem_weight)
        if self.weight.ndim != 1 or self.weight.size != ubasis.nelems:
            raise ValueError("elem_weight must contain one value per element.")
        self.nonzero_elements = np.nonzero(self.weight)[0]
        self.weights          = self.weight
        self.active_elements  = self.nonzero_elements
        self.ubasis_rom       = cache_basis_split_indices(
            ubasis.with_elements(self.nonzero_elements)
        )

        # --------- DEIM info ----------
        self.sampled_rows      = np.asarray(sampled_rows, dtype=int)      # len = n_samp
        self.n_samp            = self.sampled_rows.size
        self.deim_mat = np.asarray(deim_mat)
        if self.deim_mat.ndim != 2:
            raise ValueError("deim_mat must be a two-dimensional array.")
        if self.deim_mat.shape[1] != self.n_samp:
            raise ValueError("deim_mat columns must match sampled_rows.")
        if lob is not None:
            test_basis = np.asarray(lob)
            if test_basis.ndim != 2:
                raise ValueError("lob must be a two-dimensional array.")
            if self.deim_mat.shape[0] != test_basis.shape[1]:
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

        ### element‐DOF mapping: shape (n_elems, n_loc)
        self.edofs = self.ubasis_rom.element_dofs.T
        self.n_elems, self.n_loc = self.edofs.shape
        self.n_dofs = ubasis.N

        # Broadcast DOFs to the same shape as em for row/col indices
        # rows[i,a,b] = edofs[i,a], cols[i,a,b] = edofs[i,b]
        em_shape = tuple((self.edofs.shape[0],self.edofs.shape[1],self.edofs.shape[1]))
        self.rows = np.broadcast_to(self.edofs[:, :, None], em_shape)
        self.cols = np.broadcast_to(self.edofs[:, None, :], em_shape)

        self.row_flat  = self.rows.ravel()
        self.col_flat  = self.cols.ravel()

        sample_mapping = np.full(self.n_dofs, -1, dtype=np.intp)
        sample_mapping[self.sampled_rows] = np.arange(
            self.n_samp,
            dtype=np.intp,
        )
        local_samples = sample_mapping[self.edofs]
        local_trials = self.trial_mapping[self.edofs]
        sample_grid = np.broadcast_to(local_samples[:, :, None], em_shape)
        trial_grid = np.broadcast_to(local_trials[:, None, :], em_shape)
        direct_mask = (sample_grid >= 0) & (trial_grid >= 0)
        self._direct_mask = direct_mask.ravel()
        self._direct_sample_rows = sample_grid[direct_mask]
        self._direct_trial_rows = trial_grid[direct_mask]

    def assemble(self, **kwargs):
        """Assemble the DEIM-reduced bilinear form."""
        return self.assemble_deim(**kwargs)

    def assemble_deim(self, **kwargs):
        """Assemble the hyperreduced bilinear form using DEIM reconstruction.
        
        TL;DR
        -----
        Assemble sampled Jacobian rows directly and apply DEIM interpolation.
        
        Notes
        -----
        This method orchestrates the complete hyperreduction assembly process:
        
        1. **Element Evaluation**: Integrates only elements touching sampled
           degrees of freedom.
        
        2. **Direct Sampling**: Accumulates selected rows and projects their
           columns onto the reduced trial basis.
        
        3. **Operator Reconstruction**: Uses the DEIM interpolation matrix to 
           reconstruct the full reduced-order operator from the sampled values.
        
        4. **Basis Projection**: Projects the reconstructed operator onto the 
           reduced trial basis to produce the final r×r reduced-order matrix.
        
        The mathematical operation performed is:
        A_reduced = deim_mat @ A_sampled[sampled_rows, :] @ rob
        
        where A_sampled is the sparse matrix assembled over selected elements only.
        
        Parameters
        ----------
        **kwargs : dict
            Keyword arguments passed to selected-element integration.
        
        Returns
        -------
        A_reduced : ndarray of shape (r, r)
            Reduced-order bilinear form matrix ready for use in ROM systems.
            This is the hyperreduced approximation of the full-order operator
            projected onto the reduced basis.
        """
        sampled_projected = self.sampled_projected_assembly(**kwargs)
        return self.deim_mat @ sampled_projected

    def sampled_projected_assembly(self, **kwargs):
        """Assemble only sampled Jacobian rows already projected onto the ROM."""
        element_matrices = self.extract_element_matrices_rom(
            self.ubasis_rom,
            self.ubasis_rom,
            elem_indices=self.nonzero_elements,
            **kwargs,
        )
        coefficients = element_matrices.ravel()[self._direct_mask]
        contributions = (
            coefficients[:, None] * self.rob[self._direct_trial_rows]
        )
        sampled_projected = np.zeros(
            (self.n_samp, self.rob.shape[1]),
            dtype=np.result_type(
                element_matrices.dtype,
                self.rob.dtype,
                self.deim_mat.dtype,
            ),
        )
        np.add.at(
            sampled_projected,
            self._direct_sample_rows,
            contributions,
        )
        return sampled_projected
    
    def deim_elem_assembly(self, **kwargs):
        """Assemble sparse matrix over hyperreduced element set.
        
        TL;DR
        -----
        Performs efficient sparse assembly by extracting element matrices only from selected elements and building the global sparse matrix using optimized COO format construction.
        
        Notes
        -----
        This method handles the computationally intensive element-level assembly 
        phase of hyperreduction:
        
        1. **Element Matrix Extraction**: Calls `extract_element_matrices_rom()` 
           to compute local stiffness matrices for selected elements only, 
           avoiding expensive integration over the entire domain.
        
        2. **Sparse Data Preparation**: Flattens the element matrices and 
           corresponding row/column indices into triplet format (I, J, V) 
           suitable for sparse matrix construction.
        
        3. **Zero Filtering**: Optionally removes zero entries to minimize 
           memory usage and improve sparse matrix performance.
        
        4. **COO Construction**: Builds the sparse matrix using coordinate (COO) 
           format and converts to compressed sparse row (CSR) for efficient 
           subsequent operations.
        
        The assembly process preserves the mathematical structure of the full-order 
        operator while dramatically reducing computational cost by focusing only 
        on elements containing DEIM-selected degrees of freedom.
        
        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments passed to `extract_element_matrices_rom`
            for controlling element-level assembly behavior.
        
        Returns
        -------
        K : scipy.sparse.csr_matrix of shape (n_dofs, n_dofs)
            Sparse global stiffness matrix assembled over the hyperreduced 
            element set. Only selected elements contribute to this matrix,
            making it much cheaper to construct than the full-order equivalent.
        """
        # extract element‐wise stiffness tensors: shape (n_elems, n_loc, n_loc)
        em = self.extract_element_matrices_rom(
            self.ubasis_rom, self.ubasis_rom,
            elem_indices=self.nonzero_elements,
            **kwargs
        )

        # Flatten everything
        data_flat = em.ravel()

        # (Optional) drop zero entries to save memory
        nz = data_flat != 0
        data_flat = data_flat[nz]
        row_flat  = self.row_flat[nz]
        col_flat  = self.col_flat[nz]

        # Build sparse matrix in one shot and convert to CSR
        K = coo_matrix(
            (data_flat, (row_flat, col_flat)),
            shape=(self.n_dofs, self.n_dofs)
        ).tocsr()

        return K

    def extract_element_matrices_rom(self, ubasis: Basis,
                                     vbasis: Optional[Basis] = None,
                                     elem_indices: Optional[ndarray] = None,
                                     **kwargs) -> ndarray:
        """Extract element matrices for hyperreduced mesh assembly.
        
        TL;DR
        -----
        Computes local element stiffness matrices for the reduced element set using either serial or parallel execution, providing the fundamental building blocks for sparse global assembly.
        
        Notes
        -----
        This method performs the core finite element integration to compute 
        element-level contributions to the global bilinear form. The integration 
        is performed only over elements selected by the hyperreduction strategy, 
        dramatically reducing computational cost.
        
        The method supports both serial and parallel execution modes:
        - **Serial Mode** (nthreads=0): Sequential element-by-element computation
        - **Parallel Mode** (nthreads>0): Multi-threaded parallel element processing
        
        For each element, the method evaluates the bilinear form:
        K_e[i,j] = ∫_Ω_e φ_i(x) * form * φ_j(x) dx
        
        where φ_i, φ_j are basis functions and the integration is performed using 
        the quadrature rules embedded in the finite element basis.
        
        Parameters
        ----------
        ubasis : Basis
            Finite element basis for trial functions containing mesh connectivity,
            quadrature points, and basis function evaluations.
        vbasis : Basis, optional
            Finite element basis for test functions. If None, defaults to ubasis 
            for standard Galerkin formulations.
        elem_indices : array_like of int, optional
            Specific element indices to include in the extraction. If None,
            processes all elements in the hyperreduced mesh.
        **kwargs : dict
            Additional keyword arguments passed to the bilinear form evaluation,
            such as material parameters or other problem-specific data.
        
        Returns
        -------
        element_matrices : ndarray of shape (n_elements, n_local_dofs, n_local_dofs)
            Array of local element stiffness matrices. Each element_matrices[e] 
            contains the n_local_dofs × n_local_dofs stiffness matrix for element e.
        
        Raises
        ------
        ValueError
            If trial and test bases have incompatible quadrature point counts,
            indicating a mismatch in integration rules.
        """
        test_basis = ubasis if vbasis is None else vbasis
        return self.elemental(
            ubasis,
            test_basis,
            **form_parameters(kwargs, element_indices=elem_indices),
        ).tolocal().swapaxes(1, 2)
