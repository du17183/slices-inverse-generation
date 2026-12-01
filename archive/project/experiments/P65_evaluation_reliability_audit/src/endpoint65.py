"""CPU-only exact audit of archived endpoints and frozen match rules."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings
from pymatgen.core import Structure
from p65 import *
from reference65 import pair, matcher, raw_references
from constraints import normalized
from event43 import read_events, BOS

REF={}
EL=json.loads((ROOT/'repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json').read_text())

def graph_code(record):
    if not record['parse_ok'] or record['first_eos'] is None:
        return None
    try:
        ev=read_events([BOS,*record['token_ids'][:record['first_eos']+1]])
    except ValueError:
        return None
    nodes=[e[5][1] for e in ev if e[1]=='NODE']
    edges=sorted(normalized(*e[5][:3]) for e in ev if e[1]=='EDGE')
    return digest(json.dumps([nodes,edges]))

def audit(job):
    warnings.filterwarnings('ignore',module='pymatgen')
    j,dec=job
    panel,arm=j['panel'],j['label']
    assert sha(j['requests'])==j['request_sha']
    root=P64/'runs'/panel
    r=read(j['requests'])
    genpaths=sorted((root/'generation'/arm/dec).glob('block_*.json'))
    generated=[v for p in genpaths for v in read(p)['records']]
    old=read(root/f'metrics/matches_{arm}_{dec}.json')
    assert len(r)==len(old)==len(generated)==500
    by=defaultdict(list)
    bank={}
    final=[]
    err=Counter()
    cif_example=None
    for q,g,o in zip(r,generated,old,strict=True):
        i=q['candidate_id']
        obj=root/f'reconstruction/results/{arm}/{dec}/{i:04d}.json'
        z=read(obj)
        for key in ['request_id','sampling_seed','candidate_id','crystal_group','target_system','condition']:
            assert z[key]==q[key]==g[key],(key,panel,arm,dec,i)
        for key in ['token_ids','slices','checkpoint_sha','decoder','sample_id','first_eos','rng_seed']:
            assert z[key]==g[key],(key,panel,arm,dec,i)
        assert z['checkpoint_sha']==j['identity'] and z['condition']['formation_energy_per_atom']==j['target']
        assert z['sample_id']==o['id'] and z['status']==o['status'] and z['reasonable']==o['reasonable']
        rec=dict(o,id=o['id'],request=q['request_id'],seed=q['sampling_seed'],archive=str(obj.relative_to(P64)),
                 archive_sha=sha(obj),text_sha=digest(' '.join(z['slices'].split())) if z.get('slices') else None,
                 graph_sha=graph_code(z),end_sha=None,cif_sha=None,assoc=[],ref={},elements=z.get('elements'),
                 minimum=z.get('minimum_periodic_distance_A'),volume=z.get('volume_per_atom_A3'),
                 condition=z.get('lattice_condition'))
        final.append(rec)
        if z.get('structure_json'):
            p=Path(z['evidence_dir'])/z['structure_json']
            s=Structure.from_dict(read(p))
            c=p.with_suffix('.cif')
            rec.update(target_system=z['target_system'],end_sha=sha(p),end_path=str(p.relative_to(P64)),cif_sha=sha(c) if c.is_file() else None,
                       cif_path=str(c.relative_to(P64)) if c.is_file() else None,nsites=len(s))
            if cif_example is None and c.is_file():
                try:
                    ok,_=pair(matcher(),s,Structure.from_file(c))
                    cif_example=(str(c.relative_to(P64)),bool(ok))
                except Exception as ex:
                    cif_example=(str(c.relative_to(P64)),repr(ex))
            if z['reasonable']:
                assert z['composition']==s.composition.reduced_formula==o['formula']
                if o['prop'] is not None:
                    nu=sum(EL[e]*n for e,n in s.composition.get_el_amt_dict().items())/len(s)
                    assert abs(z['energy_per_atom_eV']-nu-o['prop'])<1e-9
                    assert o['hit']==(abs(o['prop']-j['target'])<=WINDOW)
                if z['composition'] not in bank:
                    bank[z['composition']]=[]
                    for t in REF.get(z['composition'],[]):
                        try:
                            bank[z['composition']].append((t,Structure.from_str(t['cif'],fmt='cif')))
                        except Exception:
                            err['ref_parse']+=1
                            bank[z['composition']].append((t,None))
                m=matcher()
                scope={'supervised':None,'eligible':None,'external':None,'union':None}
                unknown=set()
                for t,v in bank[z['composition']]:
                    scopes=['union',t['collection']]
                    if t['eligible']: scopes.append('eligible')
                    if all(scope[k] is not None for k in scopes): continue
                    try:
                        if v is None: raise ValueError('CIF could not be parsed')
                        ok,one=pair(m,s,v)
                        err['reference_one_way']+=int(one)
                    except Exception as ex:
                        err['reference_error']+=1
                        unknown.update(scopes)
                        rec.setdefault('exceptions',[]).append((t['group'],repr(ex)))
                        continue
                    if ok:
                        for k in scopes:
                            if scope[k] is None: scope[k]=t['group']
                neighbors=[]
                for idx,v in by[z['composition']]:
                    try:
                        ok,one=pair(m,s,v)
                        err['generated_one_way']+=int(one)
                    except Exception as ex:
                        err['generated_error']+=1
                        rec.setdefault('exceptions',[]).append((final[idx]['id'],repr(ex)))
                        continue
                    if ok: neighbors.append(idx)
                by[z['composition']].append((i,s))
                rec.update(ref=scope,assoc=neighbors,ref_unknown=sorted(k for k in unknown if scope[k] is None))
            else:
                assert o['prop'] is None
        else:
            assert not z['reasonable'] and o['prop'] is None
    reps=set()
    cnt=Counter()
    for i,x in enumerate(final):
        if not x['reasonable']: continue
        first=next((a for a in x['assoc'] if a in reps),i)
        if first==i: reps.add(i)
        if final[first]['id']!=x['representative']: cnt['representative']+=1
        if x['ref']['supervised']!=x['match']: cnt['match']+=1
        is_new=x['ref']['supervised'] is None and 'supervised' not in x['ref_unknown']
        if is_new!=x['novel']: cnt['novel']+=1
    fname=f'{panel}_{arm}_{dec}'
    write(f'statistics/cells/{fname}.json',dict(panel=panel,arm=arm,dec=dec,errors=err,legacy_mismatches=cnt,
              sample_cif_structure_agreement=cif_example,rows=final))
    return fname,sum(x['reasonable'] for x in final),dict(cnt),dict(err)

def main():
    cpu()
    for x in raw_references().values(): REF.setdefault(x['formula'],[]).append(x)
    jobs=[(j,dec) for j in read(P64/'manifests/formal_jobs.json').values() for dec in j['decoders']]
    assert len(jobs)==36
    with ProcessPoolExecutor(max_workers=18) as p:
        for out in p.map(audit,jobs,chunksize=1):
            print(out,flush=True)


if __name__=='__main__':
    main()
