"""Build disjoint paired request groups from frozen data and source identities."""
from collections import Counter,defaultdict
import math
import re

from common71 import *
from constraints import Grammar, State
from mask30 import Masks, Prefix
from pymatgen.core import Composition

PLAN=ROOT/'experiments/P16_constraint_validation/configs/design.json'
P26DATA=P26/'reports/P26_dataset_A_manifest.csv'
TASKS=('eform','bandgap','joint')
SEEDBASE=dict(smoke=3171000000,development=3171100000,natural=3171200000,anchored=3171300000)

def native_parts(text,g):
    words=text.strip().split()
    start=next(i for i,v in enumerate(words) if v in g.elements)
    stop=next(i for i,v in enumerate(words) if v in g.indices)
    head=tuple(words[:start])
    elements=tuple(words[start:stop])
    if not (''.join(head) in g.headers and elements and all(v in g.elements for v in elements)):
        raise ValueError('grammar prefix invalid')
    return head,elements

def chemistry(elements):
    return Composition(Counter(elements)).reduced_formula

def anchors(g):
    train=rows(ROOT/'data/splits/train.csv')
    train_formula=Counter()
    header_by_system=defaultdict(Counter)
    label_range=defaultdict(list)
    for r in train:
        try:h,el=native_parts(r['SLICES'],g)
        except (ValueError,StopIteration):continue
        train_formula[chemistry(el)]+=1
        header_by_system[r['crystal_system']][h]+=1
        label_range[r['crystal_system']].append(float(r['formation_energy_per_atom']))
    header={k:min(v,key=lambda h:(-v[h],h)) for k,v in header_by_system.items()}
    fit={}
    audit=[]
    for r in rows(P26DATA):
        if r['Split']!='val' or r['Native_Sequence_Check']!='PASS':continue
        try:_,atoms=native_parts(r['SLICES'],g)
        except (ValueError,StopIteration):continue
        n=len(atoms)
        system=r['Crystal_System']
        v=float(r['Formation_Energy_eV_per_atom'])
        if n<2 or n>len(g.indices) or not math.isfinite(v) or not min(label_range[system])<=v<=max(label_range[system]):
            continue
        main=chemistry(atoms)
        prefix=[*header[system],*atoms]
        state=Prefix(g)
        cache=Masks(g)
        for i,w in enumerate(prefix):
            assert g.stoi[w] in cache.allowed_ids(state,WINDOW-i)
            state.append(w)
        allowed=cache.allowed_ids(state,WINDOW-len(prefix))
        assert state.phase=='atoms' and state.n==n and g.stoi['0'] in allowed
        assert all(not t.isdecimal() for t in prefix)
        # CPU-only syntax witness with independently synthesized edges, never supplied to a model.
        witness=prefix.copy()
        for j in range(n-1):witness.extend((str(j),str(j+1),'ooo'))
        for x in ('+oo','o+o','oo+'):witness.extend(('0','0',x))
        g.parser.from_SLICES(' '.join(witness),strategy=4,fix_duplicate_edge=False)
        assert list(g.parser.atom_symbols)==list(atoms) and len(g.parser.edge_indices)==n+2
        band='small' if n<=6 else 'medium' if n<=12 else 'large'
        a=dict(source_id=r['Structure_ID'],formula=main,train_formula_count=train_formula[main],
               n_nodes=n,size_band=band,elements=atoms,header=header[system],prefix=prefix,
               prefix_token_ids=[g.stoi[w] for w in prefix],target_system=system,source_eform=v,
               condition={'formation_energy_per_atom':round(v,3)},
               legal_before_first_edge=len(allowed),allows_extra_atoms=any(g.itos[x] in g.elements for x in allowed))
        audit.append(a)
        rank=(abs(v+1),n,r['Structure_ID'])
        if main not in fit or rank<fit[main][0]:fit[main]=(rank,a)
    strata=defaultdict(list)
    for _,a in fit.values():
        strata[bool(a['train_formula_count']),a['size_band']].append(a)
    for q in strata.values():
        q.sort(key=lambda v:sha_text(v['source_id']))
    chosen=[]
    while len(chosen)<30:
        before=len(chosen)
        for k in sorted(strata):
            if strata[k] and len(chosen)<30:chosen.append(strata[k].pop(0))
        if len(chosen)==before:break
    assert len(chosen)>=2
    chosen=[dict(anchor=f'A{i+1:02d}',run=f'baseline_eform_seed{42+i%3}',train_seed=42+i%3,**x)
            for i,x in enumerate(chosen)]
    if not len(chosen)==len(set(x['formula'] for x in chosen)):raise ValueError('Repeated anchor formula')
    write('composition_prefix/availability.json',dict(eligible=len(audit),unique=len(fit),chosen=len(chosen),
          seen=sum(x['train_formula_count']>0 for x in chosen),
          membership_by_size=dict(Counter(x['size_band'] for x in chosen)),
          terminal_node_delimiter=False, prefix_only_not_full_SLICES=True, test_fixture='synthetic ring-free path + 3 directions'))
    write('composition_prefix/anchors.json',chosen)
    table('composition_prefix/node_mapping.csv',[
        dict(anchor=x['anchor'],formula=x['formula'],node=j,element=z,source_id=x['source_id'])
        for x in chosen for j,z in enumerate(x['elements'])])
    return chosen

def sha_text(s):
    return hashlib.sha256(('P71 composition selection v1:'+s).encode()).hexdigest()

def natural_jobs(name,matrix,rounds,start,arms):
    out=[]
    for replicate in range(rounds):
        for b in matrix:
            j=len(out)
            item=dict(id=f'{name}_{j:03d}',track=name,rng=start+j*64,run=b['run'],task=b['task'],
                      train_seed=b['train_seed'],prefix=[],arms=arms)
            item['requests']=[dict(candidate_id=k,request_group=item['id'],request_id=f'{item["id"]}_{k:02d}',
                            condition=r['condition'],target_system=r['target_system'])
                            for k,r in enumerate(b['requests'])]
            out.append(item)
    return out

def anchored_jobs(chosen,start,smoke=False):
    out=[]
    for a in chosen:
        repeats=range(1 if smoke else 2)
        for rep in repeats:
            j=len(out)
            name='smoke' if smoke else 'anchored'
            group=f'{name}_{a["anchor"]}_{rep}'
            nested=dict(id=group,track=name,rng=start+j*64,run=a['run'],task='eform',
                train_seed=a['train_seed'],prefix=a['prefix_token_ids'],arms=list(ARMS),anchor=a['anchor'],
                formula=a['formula'],elements=a['elements'],n_nodes=a['n_nodes'])
            n=4 if smoke else 10
            nested['requests']=[dict(candidate_id=k,condition=a['condition'],target_system=a['target_system'],
                  request_group=group,request_id=f'{group}_{k:02d}',anchor=a['anchor']) for k in range(n)]
            out.append(nested)
    return out

def main():
    host()
    historical=read(PLAN)
    assert historical['horizon']==WINDOW and tuple(historical[k] for k in ('t','k','p'))==(.9,50,.9)
    names=sorted(set(x['run'] for x in historical['blocks']))
    files={}
    for run in names:
        source=ROOT/'experiments'/run
        checkpoint=identity(source/'baseline.pt')
        assert checkpoint['sha256']==read(source/'provenance.json')['weight_sha256']
        files[run]=dict(checkpoint=checkpoint,vocab=identity(source/'vocab.json'),config=identity(source/'config.yaml'))
    assert len(names)==9 and len({r['vocab']['sha256'] for r in files.values()})==1
    vocabulary=read(Path(files[names[0]]['vocab']['path']))['stoi']
    g=Grammar(vocabulary)
    assert len(vocabulary)==183 and len(g.indices)==20
    chosen=anchors(g)
    smoke=natural_jobs('smoke_natural',historical['blocks'][:1],1,SEEDBASE['smoke'],['C0','C2','T108'])
    smoke[0]['requests']=smoke[0]['requests'][:6]
    smoke+=anchored_jobs(chosen[:1],SEEDBASE['smoke']+512,smoke=True)
    development=natural_jobs('development',historical['blocks'],1,SEEDBASE['development'],['C0','C2','T108'])
    natural=natural_jobs('natural',historical['blocks'],5,SEEDBASE['natural'],list(ARMS))
    anchored=anchored_jobs(chosen,SEEDBASE['anchored'])
    jobs=[*smoke,*development,*natural,*anchored]
    seeds=[j['rng']+r['candidate_id'] for j in jobs for r in j['requests']]
    assert len(set(seeds))==len(seeds) and max(seeds)<2**32
    for name,pack in [('smoke',smoke),('development',development),('natural_ceiling',natural),('anchored',anchored)]:
        write(f'manifests/{name}.json',pack)
    source_list=[PLAN,P26DATA,ROOT/'data/splits/train.csv',ROOT/'data/splits/val.csv',
         ROOT/'p15_20261122/src/constraints.py',P30/'src/sample30.py',P30/'src/mask30.py',
         E/'P17_cross_attention/src/kv.py',E/'P17_cross_attention/src/structure_eval.py',
         ROOT/'scripts/evaluate.py',ROOT/'configs/development.json',
         ROOT/'repositories/SLICES-v4.0.2/src/slices/core.py',
         ROOT/'repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py']
    lock=dict(weights=files, sources=[identity(x) for x in source_list],
              params=dict(vocab=183,window=415,temperature=.9,t108=1.08,k=50,p=.9),
              host='compute-1',cards=CARDS,cap_gpu_seconds=CAP,
              policy='shared default-mode devices, no process changes')
    write('manifests/input_lock.json',lock)
    print('P71 CPU prefix and inputs',len(chosen),'groups; exact proposed request seeds',len(seeds),flush=True)


if __name__=='__main__':main()
