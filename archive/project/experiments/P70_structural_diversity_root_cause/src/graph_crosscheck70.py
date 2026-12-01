"""Cross-check original endpoint graphs with the frozen P53/P54 parser."""
import sys
import warnings

from p70 import E, H, cpu, read, sha, table, write


def main():
    cpu()
    warnings.filterwarnings('ignore',module='pymatgen')
    src=E/'P53_periodic_graph_relation_prediction/src'
    sys.path.insert(0,str(src))
    from graph53 import parse
    from slices.core import SLICES
    native=object.__new__(SLICES)
    originals={r['sample_id']:r['slices'] for arm in ('C0','C2')
               for r in read(f'manifests/P30_{arm}_original_requests.json') if r['reasonable']}
    outcomes=[]
    for r in read('geometry/catalogue_index.json'):
        k=r['sample_id']
        graph=r['voltage']
        other=parse(native,originals[k])
        encoded=[(u,v,*t) for u,v,t in graph['raw_edges']]
        node_match=tuple(graph['symbols'])==other.elements
        raw_match=tuple(encoded)==other.edges
        outcomes.append(dict(sample_id=k,arm=r['arm'],nodes=len(other.elements),
                             raw_directed_edges=len(other.edges),same_labels=node_match,same_edges=raw_match))
    table('periodic_graph/P53_P54_native_crosscheck.csv',outcomes)
    sources=[src/'graph53.py',E/'P54_incremental_periodic_relation/src/prefix54.py',
             E/'P66_tls_multiseed_replication/src/runtime_receipt66.py',
             E/'P67_node_reference_aware_serialization/src/certify67.py',
             E/'P69_constraint_aware_diverse_decoding/reports/P69_candidate_pool_protocol.md']
    good=sum(r['same_labels'] and r['same_edges'] for r in outcomes)
    write('source_audit/graph_crosscheck_identity.json',dict(
        endpoints=len(outcomes),identical=good,
        sources=[dict(path=str(p),sha256=sha(p)) for p in sources]))
    if len(outcomes)!=330 or good!=len(outcomes):
        raise ValueError('P53/P54 raw graph cross-check discrepancy')
    print(f'PASS {good}/{len(outcomes)} native full-multiplicity graphs')


if __name__=='__main__':
    main()
