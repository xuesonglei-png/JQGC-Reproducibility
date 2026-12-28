"""Actual parameter interventions with degree-Galerkin propagation and column decoding.

Every condition scores the same full-graph mixed-readout target. View count changes
the deployed mixture itself; contrast strength reruns the label-free budget search.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch

from graphcompress.attribute_decoder import fit_attribute_decoders
from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import diffusion_readouts_with_basis, depth_blocks_from_operator
from graphcompress.representation_budget import select_budget
from graphcompress.representation_graph import RepresentativeHierarchy
from experiments.representation_plan import DATASETS
from experiments.run_attribute_recovery import _decoded_errors
from experiments.run_matched_pooling import _score
from experiments.run_representation_study import _save_splits
from experiments.run_paper_single_factor_sensitivity import _json

SWEEPS = {'node_retention': [.65,.8,.95], 'feature_retention': [.6,.75,.95],
          'projection_width': [8,16,32,64], 'readout_views': [1,2,3],
          'contrast_strength': [0.,.25]}


def mixed_views(operator, features, count):
    blocks = depth_blocks_from_operator(operator, features)
    keys, weights = ('raw_input','raw_sgc2','raw_sgc4'), (.1,.4,.5)
    denominator = sum(weights[:count])
    output = sum(weights[i] * blocks[keys[i]] for i in range(count)) / denominator
    # The diagnostic compares every condition to the SAME full raw_SIGN target.
    return {'raw_sign': output}


def evaluate(graph, compact, seed, folder, count, full, full_basis, device):
    folder.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    model = DegreeQuotient.from_graph(graph.adjacency, compact.features,
        compact.partition.owner, compact.partition.centers, compact.columns,
        graph.features.shape[1], source_features=graph.features)
    model.save(folder/'degree_quotient.npz')
    _, decoder = fit_attribute_decoders(graph.features, compact.columns)
    decoder.save(folder/'shared_plus_four.npz')
    views, basis = model.readouts(dim=128, seed=seed,
        readout_function=lambda operator, x: mixed_views(operator, x, count))
    if basis is not None:
        np.save(folder/'readout_basis.npy', basis, allow_pickle=False)
    errors = _decoded_errors({'raw_sign':full['raw_sign']}, full_basis,
        views, basis, compact.columns, decoder)
    seconds = perf_counter()-t
    # Native coordinates match the existing main classification protocol.
    points = _score(graph, views['raw_sign'], seed, device)
    return {'rrmse_fixed_full_raw_sign': errors['raw_sign'],
        'classification': points, 'test_accuracy': float(np.mean([p['test_accuracy'] for p in points])),
        'test_macro_f1': float(np.mean([p['test_macro_f1'] for p in points])),
        'representatives': len(compact.partition.centers), 'columns': len(compact.columns),
        'encoder_compile_decode_seconds': seconds,
        'checkpoint_files': {p.name:p.stat().st_size for p in folder.iterdir() if p.is_file()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--seeds',nargs='+',type=int,default=[3,4,5])
    p.add_argument('--factors',nargs='+',choices=tuple(SWEEPS),default=list(SWEEPS))
    p.add_argument('--cpu-threads',type=int,default=3)
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'}
    settings=json.loads(json.dumps(settings))
    args.output.mkdir(parents=True,exist_ok=args.resume)
    protocol={'id':'degree-galerkin-single-factor-v1',
      'fixed_node_rate':.8,'fixed_feature_rate':.75,'multiview_width':16,
      'feedback_rounds':1,'readout_dim_parameter':128,
      'attribute_decoder':'shared_plus_four, ridge .001',
      'split_protocol':'encoder seeds 3..5; non-Wiki 20 train and 30 val nodes/class, split seeds 30..39; WikiCS official 0..19',
      'classification':'native retained-column/SVD coordinates; frozen raw_SIGN linear probe, 300 epochs; same as original main classifier',
      'fidelity':'shared-plus-four decoded error to the SAME full-graph raw_SIGN for ALL conditions',
      'readout_views':'actual prefix mixtures: X; (.1X+.4S2X)/.5; .1X+.4S2X+.5S4X',
      'contrast_strength':'rerun full adaptive two-anchor budget selector with a single allowed strength, then compile selected partition/columns using degree-Galerkin. This measures a selector intervention, not reweighting the final Galerkin operator.'}
    manifest_path=args.output/'manifest.json'
    if args.resume:
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['arguments']!=settings or old['protocol']!=protocol:
            raise ValueError('resume protocol mismatch')
    manifest={'status':'running','arguments':settings,'protocol':protocol,
       'created_utc':datetime.now(timezone.utc).isoformat(),'python':sys.executable,
       'torch':str(torch.__version__),'platform':platform.platform(),'completed':[]}
    _json(manifest_path,manifest)
    torch.set_num_threads(args.cpu_threads)
    try:
      with threadpool_limits(args.cpu_threads):
        for dataset in args.datasets:
          graph=load_benchmark_graph(dataset,seeds=tuple(range(30,40)),wiki_split_protocol='official')
          graph_folder=args.output/dataset
          graph_folder.mkdir(exist_ok=True)
          _save_splits(graph_folder,graph,graph.splits)
          for seed in args.seeds:
            full,fb=diffusion_readouts_with_basis(graph.adjacency,graph.features,dim=128,seed=seed)
            for factor in args.factors:
              for value in SWEEPS[factor]:
                dest=graph_folder/f'seed-{seed}'/f'{factor}-{value:g}'
                path=dest/'result.json'
                if args.resume and path.is_file():
                    result=json.loads(path.read_text(encoding='utf-8'))
                else:
                    t=perf_counter()
                    if factor=='contrast_strength':
                        choice=select_budget(graph.adjacency,graph.features,seed=seed,
                            merge_objective='multiview',column_objective='multiview_readout',
                            multiview_width=16,readout_dim=128,feedback_rounds=1,
                            contrast_strengths=(value,))
                        compact=choice.graph
                        _json(dest/'selector.json',{'selected_index':choice.chosen,
                          'candidates':choice.candidates,'feedback_selection':choice.feedback_selection})
                    else:
                        nr=value if factor=='node_retention' else .8
                        fr=value if factor=='feature_retention' else .75
                        width=int(value) if factor=='projection_width' else 16
                        tree=RepresentativeHierarchy(graph.adjacency,graph.features,(nr,),seed,
                            merge_objective='multiview',column_objective='multiview_readout',
                            multiview_width=width,multiview_readout_dim=128,feedback_rounds=1)
                        compact=tree.variants(nr,fr,(0.,))[0.]
                        del tree
                    count=int(value) if factor=='readout_views' else 3
                    result={'dataset':dataset,'seed':seed,'factor':factor,'value':value,
                      **evaluate(graph,compact,seed,dest,count,full,fb,args.device)}
                    result['total_seconds']=perf_counter()-t
                    _json(path,result)
                    del compact
                manifest['completed'].append([dataset,seed,factor,value])
                _json(manifest_path,manifest)
                print(f'{dataset} seed {seed} {factor}={value}: acc {result["test_accuracy"]:.5f}; RRMSE {result["rrmse_fixed_full_raw_sign"]:.6f}',flush=True)
            del full,fb
      manifest['status']='complete'
    except BaseException as exc:
      manifest.update(status='interrupted',error=repr(exc))
      raise
    finally:
      manifest['completed_utc']=datetime.now(timezone.utc).isoformat()
      _json(manifest_path,manifest)

if __name__=='__main__':
    main()
