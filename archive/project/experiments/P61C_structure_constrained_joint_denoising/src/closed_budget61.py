"""Read-only recovery of completed online budgets if fixed-N evaluation stalls."""
from common61 import dump, load
from stats61 import ARMS,LAST,boots,get_accepted,get_attempts,measure,paired,read_all


def main():
    p=load('metrics/main_progress.json')
    allowed=p['budget']
    assert all(not rule['open'] for arm in ARMS for rule in allowed[arm].values())
    cohort=read_all()
    assert len(cohort['base'])==load('configs/formal_lock.json')['n']
    for arm in ARMS:
        cohort[arm]=[r for r in cohort[arm] if r['block']<p['blocks']]
        assert len(cohort[arm])==p['counts'][arm]
    caps={}
    for frac in allowed['A0']:
        caps[frac]={}
        for arm in ARMS:
            bank=allowed[arm][frac]
            accepted=get_accepted(cohort,arm,bank)
            attempted=get_attempts(cohort,arm,bank)
            assert {q['block'] for q in attempted}==set(bank['accepted']+[bank['overshoot']['block']])
            caps[frac][arm]=dict(accepted=measure(accepted,cohort['base']),attempted=measure(attempted),
                                 cost=bank['spent'],overshoot=bank['overshoot'])
    frozen=load('configs/formal_lock.json')
    strongest=frozen['baseline']
    effects=boots(cohort,p['costs'],allowed,{'budget_A5_A0':('A5','A0'),f'budget_A5_{strongest}':('A5',strongest)})
    fields={key:paired(get_attempts(cohort,'A5',allowed['A5'][LAST]),
                       get_attempts(cohort,'A0',allowed['A0'][LAST]),key) for key in ('reasonable','property','c2')}
    dump('metrics/closed_budget_diagnostic.json',dict(prefix_blocks=p['blocks'],base=measure(cohort['base']),
         budget=caps,effects=effects,budget_pairs=fields))


if __name__=='__main__':
    main()
