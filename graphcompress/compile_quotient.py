"""Compile an unlabeled graph into a standalone degree-Galerkin diffusion package."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .attribute_decoder import fit_attribute_decoders
from .degree_quotient import DegreeQuotient
from .diffusion_readout import _project_features
from .representation_budget import select_budget


def _write_metadata(path, metadata):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def save_galerkin_package(folder, quotient, basis, *, readout_dim, seed):
    """Save the exact integer quotient and its degree-mass feature coordinates."""
    folder.mkdir(parents=True, exist_ok=True)
    package_path = folder / "degree_quotient.npz"
    package_bytes = quotient.save(package_path)
    component_bytes = {"feature": 0, "operator": 0}
    with ZipFile(package_path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).stem
            if name.startswith("feature_"):
                component_bytes["feature"] += member.compress_size
            elif name.startswith("flow_") or name == "flow_counts":
                component_bytes["operator"] += member.compress_size
    files = {package_path.name: package_bytes}
    basis_bytes = 0
    if basis is not None:
        basis_path = folder / "readout_basis.npy"
        np.save(basis_path, basis.astype(np.float32, copy=False), allow_pickle=False)
        basis_bytes = basis_path.stat().st_size
        files[basis_path.name] = basis_bytes
    metadata = {
        "format_version": 1, "method": "degree_galerkin", "operator_mode": "integer_degree_mass_flow",
        "readout": "raw_sign", "readout_dim": readout_dim, "readout_seed": seed,
        "feature_transform": "C.T @ X with C = D^(1/2) H (H.T D H)^(-1/2)",
        "decoder": "C @ compact_readout, with C = D^(1/2) H (H.T D H)^(-1/2)",
        "feature_shape": list(quotient.features.shape),
        "source_feature_count": int(quotient.source_feature_count),
        "source_node_count": int(len(quotient.owner)),
        "representative_count": int(len(quotient.centers)),
        "component_files": list(files),
    }
    metadata_path = folder / "model.json"
    _write_metadata(metadata_path, metadata)
    files[metadata_path.name] = metadata_path.stat().st_size
    return {
        "files": files,
        "graph_input_file_bytes": int(package_bytes),
        "feature_file_bytes": int(component_bytes["feature"]),
        "operator_file_bytes": int(component_bytes["operator"]),
        "fitted_basis_bytes": int(basis_bytes),
        "metadata_bytes": int(files[metadata_path.name]),
        "file_bytes": int(sum(files.values())),
    }


def _finalize_standalone_manifest(folder):
    """Publish the decoder contract and measure all components of one independent release."""
    path = folder / 'model.json'
    metadata = json.loads(path.read_text(encoding='utf-8'))
    required = metadata['feature_shape'][1] < metadata['source_feature_count']
    mode = 'shared_plus_four' if required else 'zero'
    filename = mode + '.npz' if required else None
    metadata['format_version'] = 2
    metadata['attribute_decoder'] = {'mode': mode, 'file': filename, 'required': required}
    components = metadata['component_files']
    if required and filename not in components:
        components.append(filename)
    sizes = {name: (folder / name).stat().st_size for name in components}
    _write_metadata(path, metadata)
    total = sum(sizes.values()) + path.stat().st_size
    decoder_bytes = sizes[filename] if required else 0
    return {'decoder_bytes': decoder_bytes, 'graph_input_and_basis_and_metadata_bytes': total - decoder_bytes,
            'package_bytes': total}


def compile_graph(adjacency, features, output, *, seed=3, dim=128, tolerance=.35):
    """Build the frozen research model from A and X only; return offline selection and actual bytes."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'choose a new archive directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    budget = select_budget(adjacency, features, seed=seed, tolerance=tolerance, policy='adaptive',
                           merge_objective='multiview', column_objective='multiview_readout',
                           feedback_rounds=1, multiview_width=16, readout_dim=dim, anchor_fit_objective='raw_sse')
    if budget.chosen:
        compact = budget.graph.features
        centers, owner = budget.graph.partition.centers, budget.graph.partition.owner
        cols = budget.graph.columns
    else:
        compact, cols = features, np.arange(features.shape[1])
        owner = centers = np.arange(features.shape[0])
    model = DegreeQuotient.from_graph(adjacency, compact, owner, centers, cols,
                                      features.shape[1], source_features=features)
    basis = (_project_features(model.features, dim, seed)[1]
             if model.features.shape[1] > 1024 and len(centers) > 1 else None)
    # Publish only after every component has been saved in the same parent filesystem.
    with TemporaryDirectory(dir=output.parent, prefix='.compile-') as temporary:
        stage = Path(temporary) / 'package'
        save_galerkin_package(stage, model, basis, readout_dim=dim, seed=seed)
        if len(cols) < features.shape[1]:
            _, decoder = fit_attribute_decoders(features, cols)
            decoder.save(stage / 'shared_plus_four.npz')
        sizes = _finalize_standalone_manifest(stage)
        stage.rename(output)
    return dict(source_nodes=len(owner), representatives=len(centers), source_columns=features.shape[1],
                retained_columns=len(cols), selected_index=budget.chosen, **sizes)


def main():
    from .benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--dataset', choices=('photo','wikics','computers','coauthor-cs','coauthor-physics'))
    inputs.add_argument('--adjacency', type=Path, help='symmetric loop-free unit-edge CSR NPZ')
    p.add_argument('--features', type=Path, help='original CSR NPZ or dense NPY paired with --adjacency')
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--tolerance', type=float, default=.35)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if ((args.adjacency is None) != (args.features is None) or args.dim < 1 or args.cpu_threads < 1
            or not 0 <= args.seed < 2**32 or not np.isfinite(args.tolerance) or args.tolerance < 0):
        p.error('supply aligned graph/feature files or a local benchmark, and valid dimensions, seed and tolerance')
    if args.dataset:
        graph = load_benchmark_graph(args.dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file, seeds=(0,))
        adjacency, features = graph.adjacency, graph.features
    else:
        adjacency = sparse.load_npz(args.adjacency).tocsr()
        features = (sparse.load_npz(args.features).tocsr() if args.features.suffix.lower() == '.npz'
                    else np.load(args.features, allow_pickle=False))
    with threadpool_limits(args.cpu_threads):
        size = compile_graph(adjacency, features, args.output, seed=args.seed, dim=args.dim, tolerance=args.tolerance)
    print(json.dumps(size), flush=True)


if __name__ == '__main__':
    main()
