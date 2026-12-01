"""Historical timing audit and equal synchronized batch-time prefix comparison."""
import gzip
import json
from collections import Counter
from common72 import *
from budget72 import Data


def main():
    cpu()
    d=Data()
    rec=read(P71/'reconstruction/receipt.json')
    lease=read(P71/'logs/leases.json')
    gpu=read(P71/'logs/gpu_end.json')
    old=read(P71/'geometry/preparation_receipt.json')
    with gzip.open(H/'historical_audit/P71_natural_outcomes.jsonl.gz','rt') as f:
        all_out=[json.loads(line) for line in f]
    tapes=read('compute_budget/natural_batches.json')
    cost={}
    ledgers=[]
    for a in ARMS:
        zz=[x for x in all_out if x['arm']==a]
        qq=[x for x in tapes if x['arm']==a]
        stages=Counter()
        ns=Counter()
        for x in zz:
            for k,v in x.get('stage_wall',{}).items():
                stages[k]+=v
                ns[k]+=1
        gpu_t=sum(x['wall_complete_s'] for x in qq)
        gpu_core=sum(x['wall_s'] for x in qq)
        u=d.metrics(d.inventory[a]['unique'],False)
        cpu_total=sum(x.get('worker_cpu_s') or 0 for x in zz)
        note=dict(requests=len(zz),blocks=len(qq),native_tokens=sum(x['content_tokens'] for x in zz),
                  rows=sum(x['calculated_row_tokens'] for x in qq),physical_forwards=sum(x['physical_steps'] for x in qq),
                  gpu_sync_service_s=gpu_t,gpu_decode_wall_s=gpu_core,
                  gpu_synchronized_h=gpu_t/3600,unique_per_synced_gpu_h=u['E3']*3600/gpu_t,
                  E2_per_synced_gpu_h=u['E2']*3600/gpu_t,E3_per_synced_gpu_h=u['E3']*3600/gpu_t,
                  CPU_worker_process_s=cpu_total, CPU_worker_wall_sum_s=sum(x.get('wall_external_s') or 0 for x in zz),
                  CPU_worker_missing=sum(x.get('worker_cpu_s') is None for x in zz),
                  CPU_graph_wall_sum_s=stages['graph_s'],CPU_parse_wall_sum_s=stages['parse_s'],
                  CPU_syntax_wall_sum_s=stages['syntax_s'],CPU_reconstruct_wall_sum_s=stages['reconstruct_s'],
                  CPU_stage_records=dict(ns),reasonable=sum(x['reasonable'] for x in zz),
                  unique=u['E3'],E2=u['E2'],strict_E2=u['strict_E2'],strict_E3=u['strict_E3'],
                  missing_end_to_end='mixed asynchronous historical campaign lacks standalone arm critical path',
                  missing_kernel_active='no hardware kernel-event trace',
                  missing_observed_stage_split='to_structures jointly includes embedding, optimization and learned-force relaxation')
        cost[a]=note
    hist=[r for r in rows(P71/'logs/gpu_inference_accounting.csv') if r['track']=='natural']
    for r in hist:
        a=r['arm']
        assert abs(float(r['synchronized_gpu_wall_s'])-cost[a]['gpu_sync_service_s'])<1e-10
        assert int(r['physical_score_forwards'])==cost[a]['physical_forwards']
    total=min(x['gpu_sync_service_s'] for x in cost.values())
    same=[]
    arms={}
    for a in ARMS:
        seq=sorted((x for x in tapes if x['arm']==a),key=lambda x:(x['commit_ns'],x['group']))
        used=0.
        req=0
        kept=[]
        for x in seq:
            if used+x['wall_complete_s']>total+1e-9:break
            used+=x['wall_complete_s']
            req+=x['requests']
            kept.append(x['group'])
        ix=[i for i in d.inventory[a]['reasonable'] if d.rows[i]['group'] in kept]
        yy=d.metrics(d.unique(ix),False)
        arms[a]=dict(requests=req,reasonable=len(ix),sync_s=used,unused_s=total-used,blocks=len(kept),
                     groups=kept,E2=yy['E2'],E3=yy['E3'],composition=yy['composition'],
                     strict_E2=yy['strict_E2'],strict_E3=yy['strict_E3'])
    wall=dict(p71_total_lease_s=gpu['reserved_gpu_s'],p71_total_lease_h=gpu['gpu_h'],
              gpu_scheduler_wall_s=gpu['wall_s'],CPU_campaign_wall_s=rec['wall_s'],CPU_workers=rec['workers'],
              CPU_timeout_s=rec['timeout_s'],total_archive_E2_E3_evaluation_wall_s=old['seconds'],
              historical_campaign_stage_cpu_meta='includes development, natural, anchored and smoke',
              lease_counts=Counter(x['name'] for x in lease),physical_cards=gpu['cards'])
    table('compute_budget/historical_compute_by_arm.csv',[dict(arm=a,**x) for a,x in cost.items()])
    write('compute_budget/summary.json',dict(arms=cost,equal_synchronized_s=dict(budget=total,results=arms),mixed_campaign=wall))
    print({a:(v['gpu_sync_service_s'],v['E2_per_synced_gpu_h'],v['CPU_worker_process_s']) for a,v in cost.items()},flush=True)
    print('Equal archived synchronized budget',total,{a:(v['requests'],v['E2']) for a,v in arms.items()},flush=True)

if __name__=='__main__':main()
