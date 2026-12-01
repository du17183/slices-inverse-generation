"""Attribute C2-only natural catalogue members against the observed C0 catalogue."""
from collections import Counter,defaultdict
from common71 import *
from stats71 import Audit,key_condition,groupkey

def matching(a,i,candidate):
    r=a.z[i]
    same_formula=[j for j in candidate if a.formula[i]==a.formula[j]]
    existing=[j for j in same_formula if a.e3[i,j]==1]
    uncertain=[j for j in same_formula if a.e3[i,j]<0 or a.one_way[i,j]]
    same_graph=[j for j in same_formula if a.graph[i] is not None and a.graph[i]==a.graph[j]]
    if existing:
        label='C0_E3_MATCH'
    elif uncertain:
        label='E3_UNRESOLVED'
    elif not same_formula:
        label='COMPOSITION_UNSEEN_IN_C0'
    elif a.graph[i] is None or any(a.graph[j] is None for j in same_formula):
        label='E2_UNRESOLVED'
    elif not same_graph:
        label='NEW_E2_GIVEN_COMPOSITION'
    else:
        label='SAME_E2_DIFFERENT_E3'
    return dict(classification=label,formula_matches=len(same_formula),E2_matches=len(same_graph),
                E3_matches=len(existing),unresolved=len(uncertain),witness=[a.z[j]['sample_id'] for j in same_graph])

def main():
    host()
    a=Audit()
    c0=a.ids['natural','C0']
    c2_ids=set(read('statistics/natural_admission.json')['mixture']['C2']['exclusive_sample_ids'])
    added=[i for i in a.ids['natural','C2'] if a.z[i]['sample_id'] in c2_ids]
    assert len(added)==len(c2_ids)
    outputs={}
    detail=[]
    for s in ('all_observed_C0','same_task_condition_system_nodes'):
        tally=Counter()
        for i in added:
            compare=c0 if s=='all_observed_C0' else [j for j in c0 if groupkey(a.z[j],1)[:3]==groupkey(a.z[i],1)[:3]
                           and groupkey(a.z[j],1)[4:]==groupkey(a.z[i],1)[4:]]
            res=matching(a,i,compare)
            tally[res['classification']]+=1
            r=a.z[i]
            detail.append(dict(scope=s,sample_id=r['sample_id'],formula=r['formula'],E2=r['E2_group'],**res))
        assert sum(tally.values())==len(added)
        outputs[s]=dict(tally)
    joins=defaultdict(lambda:defaultdict(set))
    for m in ARMS:
        for i in a.ids['anchored',m]:
            r=a.z[i]
            if r['E2_group'] is not None:joins[r['anchor']][m].add(r['E2_group'])
    anchors={k:dict(C0=len(z['C0']),C2=len(z['C2']),shared=len(z['C0']&z['C2']),
                    C0_only=len(z['C0']-z['C2']),C2_only=len(z['C2']-z['C0']))
             for k,z in joins.items()}
    write('statistics/C2_additions_against_C0.json',dict(n=len(added),classification=outputs,anchored_E2_overlap=anchors))
    table('periodic_graph/C2_addition_classification.csv',detail)
    print(outputs,flush=True)

if __name__=='__main__':main()
