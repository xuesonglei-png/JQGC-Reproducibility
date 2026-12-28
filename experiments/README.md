# Experiment entry points

The main experiment drivers are grouped by task.

- `run_rate_distortion.py` evaluates joint compression across target budgets.
- `prepare_representation_budgets.py` constructs graph and attribute budgets.
- `run_representation_study.py` evaluates downstream representation tasks.
- `run_frozen_revision.py` evaluates the frozen revised representation protocol.
- `run_paper_single_factor_sensitivity.py` and `run_paper_pooling_compatibility.py` run sensitivity and pooling controls.
- `run_matched_galerkin.py` and `run_matched_pooling.py` run matched operator and pooling comparisons.
- `assemble_confirmed_evidence.py` and `plot_representation_study.py` aggregate and visualize generated outputs.

Most drivers accept `--help` for dataset paths, seeds, devices, and output options. Generated output should be directed to a new local directory and is excluded from this repository.
