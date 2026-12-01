"""Verify completeness, immutable inputs and exact per-request identity."""
from p68 import *


EXPECTED=('literature_audit','official_repository_audit','novelty_boundary','historical_result_audit',
          'cvae_mathematical_formulation','condition_variable_audit','elbo_implementation',
          'architecture_implementation','latent_injection','checkpoint_initialization','causal_contract',
          'posterior_collapse_analysis','latent_utilization','prior_posterior_alignment','experiment_matrix',
          'training_configuration','training_results','prior_sampling_results','latent_diversity_analysis',
          'latent_interpolation','condition_latent_disentanglement','generation_protocol','generation_results',
          'novelty_analysis','diversity_analysis','property_control','compute_efficiency',
          'preregistered_analysis','final_decision')


def main():
    manifest=read('manifests/formal_execution.json')
    cfg=read('manifests/input_lock.json')
    r=read('metrics/reconstruction_receipt.json')
    assert r['complete']
    assert (r['finished'],r['total'])==(manifest['total']+32,manifest['total']+32)
    assert all((H/f'reports/P68_{a}.md').stat().st_size for a in EXPECTED)
    assert (H/'reports/P68_experiment_summary.csv').is_file()
    for p,d in cfg['source'].items():
        assert sha(p)==d
    unique=set()
    cells=[]
    for c in [*manifest['cells'],dict(arm='SMOKE',decoder='C2',n=32,roster='smoke',mode='prior_draw',weights='SMOKE')]:
        path=H/f"manifests/requests_{c['roster']}.json"
        assert sha(path)==cfg['rosters'][path.stem]
        uu=read(path)[:c['n']]
        weight=manifest['weights'][c['weights']]['sha'] if c['arm']!='SMOKE' else 'discarded smoke'
        key=f"{c['arm']}/{c['decoder']}"
        files=(H/f'generation/{key}').glob('block_[0-9][0-9][0-9].json')
        count=Counter()
        for path in sorted(files):
            for row in read(path)['records']:
                idx=row['candidate_id']
                ident=row['sample_id']
                assert ident not in unique
                unique.add(ident)
                for k in ('request_id','sampling_seed','request_group','condition','target_system'):
                    assert row[k]==uu[idx][k],(path,k)
                assert len(row['token_ids'])==415 and row['checkpoint_sha']==weight
                if c['arm']=='A3':
                    assert row['z_source']=='prior_draw' and len(row['z'])==32
                rp=read(f'reconstruction/results/{key}/{idx:04d}.json')
                assert rp['sample_id']==ident and rp['token_ids']==row['token_ids']
                count[rp['status']]+=1
        assert sum(count.values())==c['n'],(key,count)
        cells.append(dict(arm=c['arm'],decoder=c['decoder'],counts=count,n=c['n']))
    assert len(unique)==r['total']
    for a in TRAIN:
        d=read(f'metrics/train_{a}.json')
        assert all(sha(s['path'])==s['sha'] for s in d['milestones'].values())
        assert d['steps']==2000 and set(d['milestones'])=={str(x) for x in STEPS}
        assert d['total']['tokens']==cfg['expected_tokens']
    write('manifests/output_verification.json',dict(sealed_reports=len(EXPECTED)+1,requests=len(unique),
          all_denominators=True,prior_only_formal_A3=True,checked_training_stages=True,
          status_by_cell=cells))
    print('Verified P68',len(unique),'requests, 30 required reports, exact IDs and locks',flush=True)

if __name__=='__main__':main()
