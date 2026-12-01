"""Reconcile frozen ledgers, row identities, and every immutable output slot."""
from collections import Counter
import math

from common61 import H, digest, dump, load


def token_key(raw, seeded, pad):
    if seeded:
        return raw[:pad]
    return raw[:pad - 1]


def main():
    from run61 import ARMS, EOS, P, charge, preparation, treasury
    from generate60 import read_seq

    frozen = load('configs/formal_lock.json')
    roster = load('manifests/main_requests.json')[:frozen['n']]
    full = (H/'metrics/main_receipt.json').exists()
    receipt = load('metrics/main_receipt.json' if full else 'metrics/technical_stop.json')
    progress = load('metrics/main_progress.json')
    assert digest(H/'reports/P61C_preregistered_analysis.md') == frozen['prereg_sha256']
    assert digest(H/'metrics/dev_receipt.json') == frozen['dev_receipt_sha256']
    if full:
        assert receipt['status']=='PASS' and receipt['budget']==progress['budget']
    else:
        assert receipt['status']=='INCOMPLETE_FIXED_N'
        assert all(not v['open'] for ledger in progress['budget'].values() for v in ledger.values())
    totals = {arm: Counter() for arm in ARMS}
    pairwise = {arm: Counter() for arm in ARMS if arm != 'A1'}
    book = treasury(frozen['caps'])
    counts = Counter()
    identities = set()
    for block in range(progress['blocks']):
        ids = roster[block*P['batch']:(block+1)*P['batch']]
        raw = load(f'generation/main/block_{block:03}.json')
        cold, basecost = load(f'generation/main/base_{block:03}.json')
        assigned = load(f'reconstruction/main/score_base_{block:03}.json')
        prepared, failed = preparation(ids, cold)
        dispatch = load(f'generation/main/dispatch_{block:03}.json')
        for arm in ARMS:
            generation, times = raw[arm]
            evaluation = load(f'reconstruction/main/score_{arm}_{block:03}.json')
            assert len(generation) == len(evaluation) == len(assigned) == len(ids)
            cost = progress['costs'][arm][block]
            for key, val in times.items():
                assert cost[key] == val
            assert all(math.isfinite(cost[key]) and cost[key] >= 0 for key in ('device_span_s', 'generation_cpu_s', 'parse_reconstruct_cpu_s', 'match_cpu_s'))
            debit = [cost['device_span_s'], cost['generation_cpu_s'] + cost['parse_reconstruct_cpu_s'], cost['match_cpu_s']]
            assert charge(book[arm], block, debit) == dispatch[arm]
            counts['dispatch_rows'] += 1
            stats = totals[arm]
            for row, out, common, req, ar1 in zip(generation, evaluation, assigned, ids, raw['A1'][0], strict=True):
                assert req['request_id'] == row['request_id'] == out['request_id'] == common['request_id'] == ar1['request_id']
                sample = row['sample_id']
                assert sample not in identities and sample == out['sample_id']
                identities.add(sample)
                assert row['readout_status'] == out['readout_status']
                stats['submitted'] += 1
                stats['reasonable'] += out['reasonable']
                for key, elapsed in (out.get('stage_wall') or {}).items():
                    assert math.isfinite(elapsed) and elapsed >= 0
                    stats[f'backend_wall_sum_{key}'] += elapsed
                if out['full_reconstruction']:
                    structure = H / out['evidence_dir'] / out['structure_json']
                    assert structure.is_file() and structure.with_suffix('.cif').is_file()
                if arm != 'A1':
                    x = ar1['readout_status'] == 'OK'
                    y = row['readout_status'] == 'OK'
                    pairwise[arm][f"A1_{int(x)}_arm_{int(y)}"] += 1
                if arm == 'A0':
                    continue
                assert row['initial_sample_id'] == common['sample_id']
                if req['candidate_id'] in failed:
                    assert row['readout_status'] == 'INITIAL_NOT_EDITABLE'
                    assert row['editor_forward_count'] == 0
                    stats['initial_not_editable'] += 1
                    continue
                original, slots, layout = prepared[req['candidate_id']]
                assert original == read_seq(cold[req['candidate_id'] % P['batch']])
                assert list(slots) == row['policy_mask_slots'] and row['fixed_token_ok'] is True
                assert row['editor_forward_count'] == P['step_count']
                unsupported = row['readout_status'] == 'NO_LOCAL_JOINT_SUPPORT'
                tokens = token_key(row['token_ids'], unsupported, len(original))
                if not unsupported:
                    tokens = [original[0], *tokens]
                changes = [i for i, (x, y) in enumerate(zip(original, tokens, strict=True)) if x != y]
                assert set(changes) <= set(slots) and tokens[-1] == original[-1] == EOS
                stats['eligible'] += 1
                stats['fixed_slots_checked'] += len(original) - len(slots)
                stats['declaration_tokens_checked'] += layout.n
                stats['eos_preserved'] += 1
                stats['changed'] += bool(changes) and not unsupported
                if arm == 'A4':
                    # Corrections are stored independently of eventual legality or reconstruction.
                    repairs = row['joint_trace']
                    stats['repair_rows'] += bool(repairs)
                    stats['repair_events'] += len(repairs)
                    for item in repairs:
                        ix, old, new, cause, probability = item
                        assert ix in slots and old != new and 0 < probability <= 1.000001
                        stats[f'repair_{cause}'] += 1
                if arm == 'A5':
                    stats['unsupported'] += unsupported
                    stats['active'] += bool(row['joint_trace'])
    assert book == progress['budget']
    assert all(totals[a]['submitted']==progress['counts'][a] for a in ARMS)
    assert len(identities)==sum(progress['counts'].values())
    if full:
        assert len(identities)==len(roster)*len(ARMS)
    dump('metrics/formal_evidence_checks.json', dict(status='PASS', counts=counts, arms=totals, paired_legality=pairwise))


if __name__ == '__main__':
    main()
