"""Read diffusion outputs from a fitted archive, optionally recovering the source vocabulary."""

import argparse
import json
from pathlib import Path

import numpy as np

from .anchor_interpolation import AnchorLift
from .attribute_decoder import AttributeDecoder
from .comparison_quotient import ComparisonQuotient
from .degree_quotient import DegreeQuotient
from .diffusion_readout import READOUTS, normalized_symmetric_operator, readouts_from_operator


DECODERS = ('zero', 'shared_direction', 'shared_plus_four')


def load_package(folder):
    """Load either the experiment Galerkin package or a matched-codec deployment archive."""
    folder = Path(folder)
    metadata = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    if 'graph_input' in metadata:
        codec = metadata['codec']
        graph_file, basis_file = metadata['graph_input'], metadata['readout_basis']
    elif metadata.get('method') == 'degree_galerkin':
        if metadata.get('format_version', 1) not in (1, 2):
            raise ValueError('unsupported native Galerkin package format')
        codec = 'degree_quotient_v2'
        graph_file = 'degree_quotient.npz'
        basis_file = 'readout_basis.npy' if 'readout_basis.npy' in metadata['component_files'] else None
    else:
        raise ValueError('expected a frozen degree or matched-codec diffusion package')
    if codec not in ('degree_quotient_v2', 'comparison_quotient_v1'):
        raise ValueError(f'unsupported graph codec {codec}')
    archive = (DegreeQuotient if codec == 'degree_quotient_v2' else ComparisonQuotient).load(folder / graph_file)
    if 'graph_input' not in metadata and metadata.get('format_version') == 2:
        required = len(archive.columns) < archive.source_feature_count
        spec = metadata.get('attribute_decoder')
        if not isinstance(spec, dict) or spec.get('required') is not required:
            raise ValueError('model.json must declare the attribute decoder for the stored columns')
        mode, filename = spec.get('mode'), spec.get('file')
        if required:
            if (mode not in ('shared_direction', 'shared_plus_four') or filename != mode + '.npz'
                    or filename not in metadata['component_files']):
                raise ValueError('model.json must list the required attribute decoder in component_files')
        elif mode != 'zero' or filename is not None:
            raise ValueError('a full-vocabulary package must declare zero extension with no attribute decoder file')
    basis = np.load(folder / basis_file, allow_pickle=False) if basis_file else None
    if basis is None and archive.features.shape[1] > 1024 and archive.features.shape[0] > 1:
        raise ValueError('the fitted high-dimensional readout needs its stored projection basis')
    lift = AnchorLift.load(folder / metadata['lift'], archive.owner) if metadata.get('lift') else None
    return archive, basis, lift, metadata


def package_readouts(archive, basis, lift, metadata):
    if isinstance(archive, DegreeQuotient):
        return archive.readouts(dim=metadata['readout_dim'], seed=metadata['readout_seed'], basis=basis)[0]
    from scipy import sparse
    x = archive.features
    if basis is not None:
        x = x @ basis.T
    elif sparse.issparse(x):
        x = x.toarray()
    operator = archive.operator if archive.directed_operator else normalized_symmetric_operator(archive.operator)
    views = readouts_from_operator(operator, x)
    return {key: lift.apply(value) if lift is not None else value[archive.owner] for key, value in views.items()}


def vocabulary_blocks(embedding, basis, quotient, decoder=None, *, block_rows=256):
    """Yield row blocks with the original column order, avoiding an N-by-vocabulary allocation."""
    columns = quotient.columns
    if block_rows < 1 or len(embedding) != len(quotient.owner):
        raise ValueError('invalid output shape or block size')
    if decoder is not None and (decoder.source_width != quotient.source_feature_count or
                                not np.array_equal(decoder.columns, columns)):
        raise ValueError('attribute decoder and graph archive use different source columns')
    identity = len(columns) == quotient.source_feature_count and np.array_equal(columns, np.arange(len(columns)))
    # Compose the two linear transformations once. On wide inputs this avoids materializing
    # retained-vocabulary rows as an intermediate for every node.
    if basis is not None and decoder is not None:
        composed = decoder.decode(basis)
    else:
        composed = None
    for first in range(0, len(embedding), block_rows):
        block = embedding[first:first + block_rows]
        if composed is not None:
            yield first, block @ composed
            continue
        kept = block if basis is None else block @ basis
        if decoder is not None:
            yield first, decoder.decode(kept)
        elif identity:
            yield first, kept
        else:
            restored = np.zeros((len(block), quotient.source_feature_count), dtype=kept.dtype)
            restored[:, columns] = kept
            yield first, restored


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('--output', type=Path, required=True, help='new .npy file for all source node rows')
    p.add_argument('--view', choices=READOUTS, default='raw_sign')
    p.add_argument('--decoder', choices=('auto', *DECODERS), default='auto',
                   help='auto follows the package manifest, or detects the shared_plus_four table in legacy packages')
    p.add_argument('--decoder-directory', type=Path, help='optional directory holding the matched feature decoder')
    p.add_argument('--block-rows', type=int, default=256)
    args = p.parse_args()
    if args.output.exists() or args.block_rows < 1:
        p.error('choose a new output file and positive row block size')
    archive, basis, lift, metadata = load_package(args.package)
    decoder = None
    directory = args.decoder_directory or args.package
    mode = args.decoder
    if mode == 'auto':
        if 'graph_input' not in metadata and metadata.get('format_version') == 2:
            declared = metadata['attribute_decoder']
            mode = declared['mode']
            if declared['required'] and not (directory / declared['file']).is_file():
                p.error(f"model.json requires the missing attribute decoder file {directory / declared['file']}")
        else:
            mode = 'shared_plus_four' if (directory / 'shared_plus_four.npz').is_file() else 'zero'
    if mode != 'zero' and len(archive.columns) < archive.source_feature_count:
        decoder = AttributeDecoder.load(directory / (mode + '.npz'))
    views = package_readouts(archive, basis, lift, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=args.output.parent, suffix='.npy', delete=False) as stream:
        tmp = Path(stream.name)
    try:
        out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32,
                                        shape=(len(archive.owner), archive.source_feature_count))
        try:
            for first, block in vocabulary_blocks(views[args.view], basis, archive, decoder, block_rows=args.block_rows):
                out[first:first + len(block)] = block
            out.flush()
        finally:
            del out
        tmp.rename(args.output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
