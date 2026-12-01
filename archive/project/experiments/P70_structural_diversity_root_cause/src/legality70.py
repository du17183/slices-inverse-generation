"""Historical first-failure, legal-set and execution-identity audit."""
from collections import defaultdict,Counter
import gzip
import numpy as np
from scipy.stats import spearmanr
from p70 import *
from ingest70 import scan_masks
from stats70 import ps


def execution():
    a=read(P16/'configs/design.json')
    d=read(P30/'config/design.json')
    paired=read('source_audit/protocol_identity.json')
    k={x['block']:x for x in rows('manifests/P30_request_pairing.csv')}
    cmp=[]
    rawcnt=0
    files={}
    for i,x in enumerate(a['blocks']):
        block=x['id'];e=k[block]
        seed=d['sampling_seed_A']+i
        assert str(seed)==e['rng']
        w=E/x['run']/'baseline.pt'
        if w not in files:
            files[w]=sha(w)
        assert files[w]==e['model_sha']
        assert read(w.parent/'provenance.json')['weight_sha256']==files[w]
        for arm in ('C0','C2'):
            raw_path=A/f'runs/{arm}/{block}/raw.json'
            saved={r['candidate_id']:r for r in read(raw_path)}
            roster={r['candidate_id']:r for r in x['requests']}
            assert set(saved)==set(roster)
            for j,r in saved.items():
                assert all(r[m]==roster[j][m] for m in ('condition','target_system'))
                assert r['rng_seed']==seed and len(r['token_ids'])==415 and r['weight_sha']==files[w]
            rawcnt+=len(saved)
        cmp.append(dict(run=x['run'],block=block,rng=seed,t=a['t'],k=a['k'],p=a['p'],
                       n=x['count'],sha256=files[w],checkpoint=str(w)))
    table('source_audit/runtime_checkpoint_identity.csv',cmp)
    write('source_audit/runtime_chain.json',dict(vocab=183,n_checkpoints=len(files),raw_tapes=rawcnt,
                 modes=['C0','C2'],plan_ref=str(P16/'configs/design.json'),data_plan=str(P30/'config/design.json'),
                 real_model_forward=0,all_pair_fields=paired['paired'],
                 evaluator=str(P30/'src/pipeline30.py'),matcher=str(P30/'src/analysis30.py')))
    return dict(blocks=len(cmp),checkpoints=len(files),raw_tapes=rawcnt)


def rho(a,b):
    z=np.asarray(a);q=np.asarray(b)
    if len(z)<3 or np.ptp(z)==0 or np.ptp(q)==0:return None
    return float(spearmanr(z,q).statistic)


def audit():
    cpu()
    p=H/'source_audit/P30_prefix_mask_replay.jsonl.gz'
    with gzip.open(p,'rt') as f: data=[json.loads(x) for x in f]
    summary={}
    rq=defaultdict(list)
    events=defaultdict(list)
    timings=defaultdict(list)
    for q in data:
        a=q['arm'];trace=q['trace']
        for x in trace:
            if x['legal_count'] is None:continue
            role=x['phase']
            events[a,q['task'],role].append(x['legal_count'])
            timings[a,q['task'],role].append((x['budget_index'],x['missing_nodes']))
        bad=q['first_violation']
        rq[a].append(dict(id=q['sample_id'],arm=a,task=q['task'],group=q['group'],
              draw_positions=len(trace),first_bad_position=None if bad is None else bad['step'],
              first_bad_type=None if bad is None else bad['reason'],c2_pass=q['replay'],no_eos=q['no_eos']))
    table('source_audit/first_violation_per_request.csv',rq['C0']+rq['C2'])
    for a in ('C0','C2'):
        for task in sorted({z['task'] for z in rq[a]}):
            group=[x for x in rq[a] if x['task']==task]
            summary[a+':'+task]=dict(n=len(group),violations=Counter(z['first_bad_type'] or 'NONE' for z in group),
                  first_violation=ps([z['first_bad_position'] for z in group if z['first_bad_position'] is not None]),
                  c2_pass=sum(z['c2_pass'] for z in group),no_eos=sum(z['no_eos'] for z in group))
    stat=[]
    for k,v in sorted(events.items()):
        t=timings[k]
        stat.append(dict(arm=k[0],task=k[1],phase=k[2],histogram=Counter(v),
                         count=ps(v),remaining_minus_cover_proxy=ps([i[0] for i in t]),
                         missing_nodes=ps([i[1] for i in t]),mean_vocab_fraction=float(np.mean(v)/183)))
    table('source_audit/stage_candidate_summary.csv',[x|dict(histogram=str(x['histogram'])) for x in stat])
    fork=read(P30/'data/A_statistics.json')
    rules={}
    for a,w in fork['metrics'].items():
        rules[a]={k:w[k] for k in ('requests','reasonable','unique','early','eos_present','dead','structural_distance',
                                   'n_masked','n_blocked','eos_rejected','pattern')}
    detect=read('geometry/catalogue_index.json')
    d=np.load(H/'geometry/frozen_distances.npz',allow_pickle=False)['distance']
    result=[]
    for task in ['ALL','eform','bandgap','joint']:
        for atoms in ['ALL','1–10','11–20','21+']:
            keep=[i for i,r in enumerate(detect) if r['arm']=='C2' and r['c2_replay'] and
                    (task=='ALL' or r['task']==task) and (atoms=='ALL' or
                    (atoms=='1–10' and r['n_atoms']<=10) or (atoms=='11–20' and 10<r['n_atoms']<=20) or
                    (atoms=='21+' and r['n_atoms']>20))]
            if len(keep)<3:continue
            dd=d[np.ix_(keep,keep)]
            m=dd.sum(1)/(len(dd)-1)
            a=[detect[i]['mean_valid_count'] for i in keep]
            rr=dd.copy()
            np.fill_diagonal(rr,np.inf)
            comm=Counter(detect[i]['graph_family'] for i in keep if detect[i]['graph_family'] is not None)
            b=[comm[detect[i]['graph_family']] for i in keep]
            result.append(dict(task=task,atoms=atoms,n=len(keep),rho_global_distance=rho(a,m),
                  rho_nearest_distance=rho(a,rr.min(1)),rho_E2_family_frequency=rho(a,b)))
    table('statistics/legal_size_association.csv',result)
    original=P69/'generation/POOL/C2'
    verified=0
    for p in sorted(original.glob('block_[0-9][0-9][0-9].json'))[:25]:
        for x in read(p)['records']:
            if not x.get('c2_replay_pass'):continue
            z=scan_masks(x|dict(task='eform',train_seed=42))
            keep=[step['legal_count'] for step in z['trace']]
            mask_lengths=[int(m,16).bit_count() if m is not None else 183 for m in x['valid_masks_hex']]
            assert keep==mask_lengths,(x['sample_id'],keep,mask_lengths)
            verified+=1
    write('source_audit/constraint_analysis.json',dict(fail_summary=summary,stages=stat,ablation=rules,
                associations=result,verified_P69_tapes=verified,archived_entropy='NOT AVAILABLE: no full logits/logprob vectors',
                P30_C2_first_eos_scope='archived authentic tape, subset C0 fallback describes first violated path only'))
    print('P70 mask audit',len(data),'P69 replay parity',verified,flush=True)

if __name__=='__main__':
    cpu()
    print('P30 model identity',execution(),flush=True)
    audit()
