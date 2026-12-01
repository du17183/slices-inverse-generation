"""Recover and crosswalk the archived supervised and external CIF references."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import warnings

from pymatgen.core import Composition, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from p65 import H,ROOT,E,P26,P27,P28,P42,P60,P62,P63,P64,CA,CB,EXTERNAL,THRESHOLD,cpu,digest,read,rows,sha,table,write


def formula(x):
    return Composition(x).reduced_formula


def matcher():
    return StructureMatcher(**THRESHOLD)


def pair(m,a,b):
    first=m.fit(a,b)
    last=m.fit(b,a)
    return first and last,first!=last


def raw_references():
    a=[r for r in rows(CA) if r['Split']=='train']
    b={r['Group_ID']:r for r in rows(CB)}
    tr=rows(P27/'data_manifest/B_external_train.csv')
    a_train=rows(P27/'data_manifest/A_train.csv')
    assert len(a)==1903 and len(tr)==21680 and len(a_train)==1847
    b_src=rows(EXTERNAL/'train.csv')
    picked={r['Group_ID'] for r in a_train}
    known={}
    for r in a:
        txt=r['CIF']
        assert digest(txt)==r['CIF_SHA256']
        g=r['Group_ID']
        known[g]=dict(group=g,collection='supervised',eligible=g in picked,cif_sha=r['CIF_SHA256'],
             material=r['Source_Material_IDs'],formula=formula(r['Composition']),source=str(CA),
             source_row=r['Frozen_Row'],tokens=r['SLICES'],cif=txt)
    for r in tr:
        j=b[r['Group_ID']]
        i=int(j['Source_Row_0Based'])
        origin=b_src[i]
        txt=origin['cif']
        assert j['Source_CIF_Path']=='repositories/SLICES/data/mp20/train.csv'
        assert j['Source_CIF_SHA256']==r['CIF_SHA256']==digest(txt)
        assert j['Source_Material_ID']==r['Material_ID']==origin['material_id']
        g=r['Group_ID']
        assert g not in known
        known[g]=dict(group=g,collection='external',eligible=False,cif_sha=r['CIF_SHA256'],material=r['Material_ID'],
             formula=formula(j['Composition']),source=str(EXTERNAL/'train.csv'),source_row=i,tokens=r['SLICES'],cif=txt)
    return known


def dedup(job):
    name,arr=job
    m=matcher()
    warnings.filterwarnings('ignore',module='pymatgen')
    valid=[]
    artifact={}
    for r in arr:
        try:
            s=Structure.from_str(r['cif'],fmt='cif')
            assert s.composition.reduced_formula==name
        except Exception as e:
            artifact[r['group']]=dict(representative=None,parse_error=repr(e),one_way=[])
        else:
            valid.append((r['group'],s))
    reps=[]
    for gid,s in valid:
        one=[]
        rep=None
        failures=[]
        for i,current in reps:
            try:
                p,asym=pair(m,s,current)
            except Exception as e:
                failures.append([i,repr(e)])
                continue
            if asym: one.append(i)
            if p:
                rep=i
                break
        if rep is None:
            rep=gid
            reps.append((gid,s))
        artifact[gid]=dict(representative=rep,parse_error=None,one_way=one,match_errors=failures)
    return artifact


def gzip_ids(path):
    with gzip.open(path,'rt') as f:
        return {json.loads(s)['group'] for s in f}


def main():
    cpu()
    bank=raw_references()
    by=defaultdict(list)
    for r in bank.values(): by[r['formula']].append(r)
    print('archive identities confirmed',len(bank),'formula count',len(by),flush=True)
    with ProcessPoolExecutor(max_workers=28) as pool:
        out=pool.map(dedup,by.items(),chunksize=18)
        rec={k:v for z in out for k,v in z.items()}
    supp={r['group'] for r in bank.values() if r['collection']=='supervised'}
    ext=set(bank)-supp
    eligible={r['group'] for r in bank.values() if r['eligible']}
    old_p29=E/'P29_serialization_cfg/data/train_views.json'
    p29=read(old_p29)
    if isinstance(p29,list):
        p29_ids={r.get('group',r.get('Group_ID',r.get('group_id'))) for r in p29}
    else:
        p29_ids=set(p29)
    assert None not in p29_ids, list(p29)[:1]
    md_ext=gzip_ids(P60/'manifests/B_external_train.jsonl.gz')
    md_a=gzip_ids(P60/'manifests/A_train.jsonl.gz')
    p62={r['group'] for r in read(P62/'equivalent_views/train.json')}
    assert p62==eligible==md_a and md_ext==ext
    assert p29_ids<=supp,p29_ids-supp
    manifest=[]
    for k,v in bank.items():
        r=rec[k]
        manifest.append({key:x for key,x in v.items() if key not in ('tokens','cif')}|
            dict(slices_sha=digest(' '.join(v['tokens'].split())),representative=r['representative'],
                parse_error=r['parse_error'],one_way=json.dumps(r['one_way']),
                match_errors=json.dumps(r.get('match_errors',[]))))
    table('reference_library/reference_manifest.csv',manifest)
    def summarize(ids):
        reps={rec[k]['representative'] for k in ids if rec[k]['representative'] is not None}
        covered={rec[k]['representative'] for k in supp if rec[k]['representative'] is not None}
        return dict(source_rows=len(ids),unique_structure_classes=len(reps),
             covered_structure_classes=len(reps&covered),
             coverage=len(reps&covered)/len(reps) if reps else None,
             unknown=sum(rec[k]['parse_error'] is not None or bool(rec[k].get('match_errors')) for k in ids))
    summary={n:summarize(g) for n,g in dict(supervised=supp,eligible_A=eligible,P29=p29_ids,P27_external=ext,
        P60_external=md_ext,P60_conditioned=md_a,P63=p62,union=supp|ext).items()}
    sig={}
    pools=dict(supervised=supp,P27_external=ext,eligible_A=eligible,P29=p29_ids,P60_external=md_ext,P63=p62)
    for a,b in itertools.combinations(pools,2):
        ga,gb=pools[a],pools[b]
        ra={rec[x]['representative'] for x in ga if rec[x]['representative'] is not None}
        rb={rec[x]['representative'] for x in gb if rec[x]['representative'] is not None}
        sig[f'{a}:{b}']=dict(row_intersection=len(ga&gb),class_intersection=len(ra&rb))
    write('reference_library/exposure_summary.json',dict(counts=summary,intersections=sig,
        total_equivalent_rows=sum(k!=v['representative'] for k,v in rec.items() if v['representative'] is not None),
        one_way_edges=sum(len(v['one_way']) for v in rec.values()),
        legacy_origin=dict(p14=read(E/'baseline_eform_seed42/provenance.json'),
          p17=read(E/'P17_cross_attention/runs/eform/42/M1/config.json'),p63=read(P63/'manifests/input_lock.json')['initial']),
        model_known={'Local Frozen/P17/P64':summarize(supp),'P46/P63 K2 and EML/P64 fusion':summarize(supp|eligible),
            'P27 external pretrain and local fine-tuning':summarize(supp|ext),
            'P60 external MDLM and conditional fine-tuning':summarize(supp|ext)},
        public_MatterGPT_full_corpus='UNKNOWN',
        compact_sources={str(x):sha(x) for x in (CA,CB,EXTERNAL/'train.csv',P27/'data_manifest/B_external_train.csv',
            P27/'data_manifest/A_train.csv',old_p29,P60/'manifests/B_external_train.jsonl.gz',
            P60/'manifests/A_train.jsonl.gz',P62/'equivalent_views/train.json',ROOT/'data/splits/train.csv')}))
    print('scope classes',summary,flush=True)


if __name__=='__main__':
    main()
