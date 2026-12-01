"""Seal proxy identity, disjoint crystal groups and CPU prediction tapes."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import os
from pathlib import Path
import sys
import warnings

from pymatgen.core import Composition,Structure
from p65 import H,ROOT,P26,P27,P28,P42,CA,EXTERNAL,cpu,digest,read,rows,sha,table,write
from reference65 import raw_references,matcher,pair

CALC=None
EXPECTED_OAM='d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e'


def support(x):
    return Composition(x).reduced_formula


def project(a,r,split):
    g=r['Group_ID']
    q=a[g]
    assert q['CIF_SHA256']==r['CIF_SHA256']==digest(q['CIF'])
    assert float(q['Formation_Energy_eV_per_atom'])==float(r['Energy'])
    return dict(group=g,source='project_'+split,cif=q['CIF'],cif_sha=r['CIF_SHA256'],
        material=r['Material_ID'],formula=support(q['Composition']),target=float(r['Energy']),system=q['Crystal_System'],
        attribute_source=q['Property_Source'],method=q['Calculation_Method'],cif_source=str(CA),source_row=q['Frozen_Row'],
        slices_sha=digest(' '.join(q['SLICES'].split())),dataset_version=q['Dataset_Version'])


def external_batches():
    groups=defaultdict(list)
    for split in ('val','test'):
        fname=EXTERNAL/f'{split}.csv'
        for i,r in enumerate(rows(fname)):
            try:
                t=float(r['formation_energy_per_atom'])
                formula=support(r['pretty_formula'])
                if not math.isfinite(t):
                    raise ValueError('non-finite label')
            except (ValueError,TypeError) as exc:
                raise RuntimeError((split,i,repr(exc))) from exc
            groups[formula].append(dict(group=f'mp20-{split}-{i:05d}',source='official_MP20_repeated_formula',
                cif=r['cif'],cif_sha=digest(r['cif']),material=r['material_id'],formula=formula,target=t,
                system=None,attribute_source='archived SLICES MP-20 release table',method='TASK_METHOD_UNVERIFIED',
                cif_source=str(fname),source_row=i,slices_sha=None,dataset_version='local official MP-20 archive'))
    return groups


def filter_group(task):
    formula,panel,refs,from_external=task
    m=matcher()
    warnings.filterwarnings('ignore',module='pymatgen')
    train=[]
    errors=[]
    for r in refs:
        try:
            train.append((r,Structure.from_str(r['cif'],fmt='cif')))
        except Exception as exc:
            errors.append((r['group'],repr(exc)))
    good=[]; notes=[]
    for r in panel:
        status='ELIGIBLE'; matches=[]
        try:
            q=Structure.from_str(r['cif'],fmt='cif')
            assert q.is_ordered and q.composition.reduced_formula==formula
            r=dict(r,natoms=len(q),elements=sorted(q.composition.get_el_amt_dict()))
            previous=[(v,s) for v,s in good] if from_external else []
            if errors:
                raise ValueError(f'Reference parse errors {errors}')
            for v,s in train+previous:
                exact=r['cif_sha']==v['cif_sha'] or r['material']==v['material'] or (
                    r['slices_sha'] is not None and r['slices_sha']==v.get('slices_sha'))
                matched,asym=(True,False) if exact else pair(m,q,s)
                if matched or asym:
                    status='OVERLAP_OR_DUPLICATE' if matched else 'AMBIGUOUS_DIRECTION'
                    matches=[v['group']]
                    break
            if status=='ELIGIBLE':
                good.append((r,q))
        except Exception as exc:
            status='UNRESOLVED'
            matches=[repr(exc)]
        notes.append({k:v for k,v in r.items() if k!='cif'}|dict(status=status,match=matches))
    work=[r for r,_ in good] if not from_external or len(good)>=2 else []
    if from_external and not work:
        for row in notes:
            if row['status']=='ELIGIBLE': row['status']='NO_COMPARABLE_PARTNER'
    return work,notes


def run_proxy_init():
    global CALC
    cpu()
    import torch
    torch.set_num_threads(1)
    from property_proxy import get_eform
    CALC=get_eform()
    assert not torch.cuda.is_initialized()


def predict(r):
    try:
        s=Structure.from_str(r['cif'],fmt='cif')
        p=float(CALC(s))
        if not math.isfinite(p): raise ValueError('non-finite energy')
        error=None
    except Exception as exc:
        p=None;error=repr(exc)
    return {k:v for k,v in r.items() if k!='cif'}|dict(value=p,error=error)


def main():
    cpu()
    history=read(P28/'data/proxy_P0_receipt.json')
    checkpoint=next((ROOT/'runtime/cache/slices_nequip').glob('NequIP-OAM-L-*.pth'))
    assert sha(checkpoint)==EXPECTED_OAM
    assert all(sha(ROOT/x)==v for x,v in history['sources'].items())
    current=P28/'data/proxy_P0_CPU_predictions.csv'
    assert sha(current)==history['output_SHA256']
    write('p0_validation/model_identity.json',dict(assets=history['sources'],checkpoint=str(checkpoint),checkpoint_sha=sha(checkpoint),
       archived_predictions=str(current),archived_predictions_sha=sha(current),upstream_corpora=['OMat24','sAlex','MPtrj'],
       upstream_training_manifest='UNKNOWN', upstream_test_disjoint='UNKNOWN',
       source='https://www.nequip.net/models/mir-group/NequIP-OAM-L%3A0.1'))
    a={r['Group_ID']:r for r in rows(CA)}
    train={r['Group_ID']:project(a,r,'train') for r in rows(P27/'data_manifest/A_train.csv')}
    folds={r['group']:r for r in rows(P28/'data/predictor_group_lock.csv')}
    train_records=[]
    for i,r in train.items():
        assert folds[i]['cif_sha256']==r['cif_sha']
        train_records.append(dict(**{k:v for k,v in r.items() if k!='cif'},split=folds[i]['cohort']))
    table('p0_validation/local_training_and_calibration_manifest.csv',train_records)
    panels=[]; notes=[]
    val=[project(a,r,'validation') for r in rows(P27/'data_manifest/A_val.csv')]
    test=[project(a,r,'test') for r in rows(P27/'data_manifest/A_test.csv')]
    assert set(train).isdisjoint({r['group'] for r in val+test})
    refs=defaultdict(list)
    for r in raw_references().values():
        w=dict(r,slices_sha=digest(' '.join(r['tokens'].split())))
        refs[w['formula']].append(w)
    by=defaultdict(list)
    for r in val+test: by[r['formula']].append(r)
    ext=external_batches()
    jobs=[(f,v,refs[f],False) for f,v in by.items()]
    jobs+=[(f,v,refs[f],True) for f,v in ext.items() if len(v)>1]
    print('group tests planned',len(jobs),'external repeated templates',len(jobs)-len(by),flush=True)
    with ProcessPoolExecutor(max_workers=20) as p:
        for work,note in p.map(filter_group,jobs,chunksize=8):
            panels+=work
            notes+=note
    negatives=[r for r in notes if r['status']!='ELIGIBLE']
    table('p0_validation/holdout_admission.csv',notes)
    selected=[r for r in panels if r['source']!='project_validation']
    archived={r['group']:r for r in rows(current) if r['cohort']=='validation'}
    x=[]
    for q in panels:
        if q['source']!='project_validation': continue
        f=archived[q['group']]
        assert float(f['target'])==q['target'] and f['value']!=''
        r={k:v for k,v in q.items() if k!='cif'}
        x.append(dict(**r,value=float(f['value']),error=None))
    # Recheck P42 same-formula training snapshots as a separate diagnostic cohort.
    audit_ids=set()
    for r in rows(P42/'data/within_composition_pairs.csv'):
        if r['scope']=='train':
            for v in (r['left'],r['right']):
                if v in train: audit_ids.add(v)
    assert len(audit_ids)==55,len(audit_ids)
    diag=[]
    for g in sorted(audit_ids):
        q=dict(train[g])
        s=Structure.from_str(q['cif'],fmt='cif')
        q.update(source='project_train_same_formula_diagnostic',natoms=len(s),elements=sorted(s.composition.get_el_amt_dict()))
        diag.append(q)
    print('P0 compute selected',len(selected),'+',len(diag),'archived validation',len(x),'skipped',len(negatives),flush=True)
    batch=selected+diag
    with ProcessPoolExecutor(max_workers=16,initializer=run_proxy_init) as p:
        for i,out in enumerate(p.map(predict,batch,chunksize=6),1):
            x.append(out)
            if i%100==0: print('CPU P0',i,'/',len(batch),flush=True)
    write('p0_validation/predictions.json',x)
    write('p0_validation/admission_summary.json',dict(external_total=sum(map(len,ext.values())),external_formulas=len(ext),
        admissible={name:sum(r['source']==name for r in x) for name in sorted({r['source'] for r in x})},
        unavailable={k:sum(r['status']==k for r in notes) for k in sorted({r['status'] for r in notes})},
        project_val_total=len(val),project_test_total=len(test), local_label_lineage='P26 or archived MP-20 snapshot',
        exact_p0_upstream_split='UNKNOWN'))


if __name__=='__main__':
    main()
