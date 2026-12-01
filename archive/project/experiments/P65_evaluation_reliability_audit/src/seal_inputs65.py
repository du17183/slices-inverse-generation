"""Preserve source paths, archived request grouping and locked SHA identities."""
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import os
import platform
import sys
from p65 import *

def main():
    cpu()
    model=read('p0_validation/model_identity.json')
    labels={}
    def add(paths,role):
        for p in paths: labels[Path(p)]=role
    add([P64/'SHA256SUMS',P63/'SHA256SUMS',P64/'reports/P64_preregistered_analysis.md',
         P64/'manifests/input_lock.json',P63/'manifests/input_lock.json',
         E/'baseline_eform_seed42/provenance.json',E/'P17_cross_attention/runs/eform/42/M1/config.json',
         E/'P17_cross_attention/runs/eform/42/M1/model.pt',
         E/'P46_mtp_k2_replication/data/design_manifest.json',
         P42/'data/property_provenance_manifest.csv',P28/'data/predictor_group_lock.csv',
         P28/'data/proxy_P0_receipt.json',model['archived_predictions'],
         *(P27/f'data_manifest/A_{k}.csv' for k in ('train','val','test')),
         *(EXTERNAL/f'{k}.csv' for k in ('val','test'))],'historical manifests and holdout evidence')
    add([ROOT/'scripts/evaluate.py',ROOT/'repositories/SLICES-v4.0.2/src/slices/relax_backends.py',
         ROOT/'p15_20261122/src/infer.py',E/'P30_constrained_curriculum/src/mask30.py',
         E/'P30_constrained_curriculum/src/sample30.py',
         E/'P43_structured_sequence_research/scripts/event43.py',E/'P38_token_level_diversity_attribution/src/geometry38.py',
         read('reference_library/graph_audit_summary.json')['tested_P10_source']],'audited source code')
    add([ROOT/path for path in model['assets']],'frozen P0 runtime asset')
    add(read('reference_library/exposure_summary.json')['compact_sources'],'audited training exposure')
    add(read('temperature_analysis/logit_sources.json')['tapes'],'archived exact-prefix predictions')
    for stage in ('formal','develop'):
        mf=P64/f'manifests/{stage}_jobs.json'
        add([mf],'arm and checkpoint specifications')
        for j in read(mf).values():
            panel,arm=j['panel'],j['label']
            add([j['requests']],'paired request roster')
            for d in j['decoders']:
                run=P64/'runs'/panel
                add([run/f'metrics/matches_{arm}_{d}.json'],'historical structural and proxy evidence')
                if stage=='formal':
                    add((run/'generation'/arm/d).glob('block_*.json'),'immutable raw token and timing block')
                    add([run/'metrics/statistics.json'],'historical primary counts and bootstrap tape')
    def item(p):
        return dict(path=str(p),bytes=p.stat().st_size,SHA256=sha(p),role=labels[p])
    with ThreadPoolExecutor(max_workers=8) as pool:
        output=list(pool.map(item,sorted(labels),chunksize=15))
    ids={r['path']:r['SHA256'] for r in output}
    for scope in ('formal','develop'):
        assert all(ids[j['requests']]==j['request_sha'] for j in read(P64/f'manifests/{scope}_jobs.json').values())
    assert ids[str(E/'P17_cross_attention/runs/eform/42/M1/model.pt')]==read(P64/'manifests/input_lock.json')['start_sha']
    assert ids[model['checkpoint']]==model['checkpoint_sha']
    table('source_audit/input_files.csv',output)
    write('source_audit/cpu_execution.json',dict(host=platform.node(),python=sys.version,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
          software={k:version(k) for k in ['numpy','scipy','pymatgen','ase','torch','nequip','scikit-learn','networkx']},
          GPU_hours=0,New_MatterGPT_forwards=0,new_generated_crystals=0,DFT_jobs=0))
    print('Explicit SHA locks',len(output),flush=True)

if __name__=='__main__':main()
