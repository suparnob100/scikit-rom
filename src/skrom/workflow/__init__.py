"""Model-selection workflow on top of the scikit-rom core.

TL;DR
-----
Train / validation / test splits, basis size chosen on validation data,
weak-greedy sampling, online error indicators and validity checks, stage
hooks, an experiment log with configuration search, method comparison and
report / notebook export.

Notes
-----
Everything here calls the existing core (``fom_simulation``,
``rom_simulation``, ``svd_mode_selector``, ``update_basis``,
``cache_rom_result``) and changes none of its behaviour.
"""

from . import hooks
from .experiments import (
    ExperimentLog,
    RomSearch,
    compare_results,
    evaluate_metrics,
    export_report,
    flatten_metrics,
    format_table,
    register_metric,
    unregister_metric,
)
from .energy_closure import EnergyClosure, energy_closure, velocity_from_displacement
from .greedy import GreedyResult, greedy_sampling
from .residual_greedy import ResidualGreedyResult, residual_greedy
from .notebook_export import rom_workflow_cells, write_notebook
from .online import (
    ParameterDomain,
    ResidualIndicator,
    RomQuery,
    hierarchical_indicator,
    stability_constant,
)
from .selection import (
    ModeCurve,
    learning_curve,
    mode_convergence,
    projection_errors,
    rom_validation_curve,
    select_modes,
)
from .splits import SPLIT_METHODS, Split, kfold_masks, split_from_masks, train_val_test_split

__all__ = [
    "EnergyClosure",
    "ExperimentLog",
    "GreedyResult",
    "ModeCurve",
    "ParameterDomain",
    "ResidualIndicator",
    "RomQuery",
    "RomSearch",
    "SPLIT_METHODS",
    "Split",
    "compare_results",
    "energy_closure",
    "evaluate_metrics",
    "export_report",
    "flatten_metrics",
    "format_table",
    "greedy_sampling",
    "residual_greedy",
    "ResidualGreedyResult",
    "hierarchical_indicator",
    "hooks",
    "kfold_masks",
    "learning_curve",
    "mode_convergence",
    "projection_errors",
    "register_metric",
    "rom_validation_curve",
    "rom_workflow_cells",
    "select_modes",
    "split_from_masks",
    "stability_constant",
    "train_val_test_split",
    "unregister_metric",
    "write_notebook",
    "velocity_from_displacement",
]
