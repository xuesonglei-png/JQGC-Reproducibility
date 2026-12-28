"""Predeclared comparisons. Identical training settings share one fitted encoder."""

from dataclasses import dataclass, replace

from graphcompress.pooling_representation import PoolConfig


DATASETS = ("photo", "wikics", "computers", "coauthor-cs", "coauthor-physics")
STUDIES = ("classification", "clustering", "retrieval", "ablation", "pooling", "sensitivity", "efficiency")
METHODS = ("features", "svd", "spectral", "gcn", "dgi", "grace-block", "hpool-local", "project")


@dataclass(frozen=True)
class Setting:
    method: str
    config: PoolConfig
    budget: str = "identity"


def build_plan(studies, methods, *, epochs, dim, negatives, lr):
    base = PoolConfig(epochs=epochs, dim=dim, negatives=negatives, lr=lr)
    main = Setting("project", base, "adaptive")
    plan = {}

    def add(setting, study, variant):
        if study in studies:
            plan.setdefault(setting, []).append((study, variant))

    for method in methods:
        config = replace(base, propagation="gcn") if method == "hpool-local" else base
        setting = main if method == "project" else Setting(method, config)
        selected_studies = ("classification", "efficiency", "clustering", "retrieval")
        for study in selected_studies:
            if method != "gcn" or study in {"classification", "efficiency"}:
                add(setting, study, "default")

    # The learning-based ablations below belong to the local hierarchical
    # encoder. The revised frozen project method has its own aligned runners.
    if "hpool-local" in methods:
        legacy = Setting("hpool-local", replace(base, propagation="gcn"))
        for ablation in ("full", "no_mgc", "no_rn", "no_se", "no_hicr"):
            add(replace(legacy, config=replace(legacy.config, ablation=ablation)), "ablation", ablation)
        for budget in ("fixed", "all_columns", "no_edge_reweight", "identity"):
            add(replace(legacy, budget=budget), "ablation", budget)
        for pool in ("random", "topk", "gpool", "mvpool", "sag"):
            for ablation, suffix in (("full", "+hicr"), ("no_hicr", "-hicr")):
                config = replace(legacy.config, pool=pool, ablation=ablation)
                add(replace(legacy, config=config), "pooling", pool + suffix)
        for parameter, values in {
            "levels": [1, 2, 3], "keep_ratio": [.3, .5, .7, .9],
            "hicr_weight": [0., .1, 1., 10.], "dim": [64, 128, 256],
            "fine_weight": [.25, .5, 1., 2.], "coarse_weight": [.25, .5, 1., 2.],
        }.items():
            for value in sorted(set([*values, getattr(legacy.config, parameter)])):
                config = replace(legacy.config, **{parameter: value})
                add(replace(legacy, config=config), "sensitivity", f"{parameter}={value:g}")
        add(legacy, "sensitivity", "default")
        add(legacy, "sensitivity", "mechanism")
    return plan
