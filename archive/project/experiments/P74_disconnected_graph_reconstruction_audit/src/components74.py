"""Component-wise affine family in the original integer chart, without choosing offsets."""
from contextlib import redirect_stderr, redirect_stdout
import io
import time

import numpy as np
from slices.tobascco_net import Net
from common74 import *
from matrix74 import graph_matrices


def native_metric(edges,cycle_rank,seed):
    if cycle_rank<3:
        return dict(status="INSUFFICIENT_CYCLE_VOLTAGE_RANK")
    net=Net([(str(u+1),str(v+1),{"label":f"e{i+1}"}) for i,(u,v,*_) in enumerate(edges.tolist())],dim=3)
    net.voltage=edges[:,2:]
    log=io.StringIO()
    with redirect_stdout(log),redirect_stderr(log):
        np.random.seed(seed)
        net.simple_cycle_basis()
        if net.get_lattice_basis()!=1:
            return dict(status="NO_NATIVE_INTEGER_UNIT_BASIS",msg=log.getvalue())
        net.get_cocycle_basis()
        try:
            net.get_metric_tensor()
            native=np.linalg.cholesky(net.metric_tensor)
        except (ValueError,np.linalg.LinAlgError) as exc:
            return dict(status="NATIVE_METRIC_EXCEPTION",msg=repr(exc))
    return dict(status="NATIVE_BARYCENTRIC_METRIC",metric=net.metric_tensor.tolist(),cell=native.tolist())


def main():
    host()
    start=time.monotonic()
    history=read(H/"periodic_graph/disconnected_145.json")
    cohort=[]
    for r in history:
        with np.load(H/r["matrices"],allow_pickle=False) as f:
            es=f["edges"]
            global_gauge=f["within_component_fractional_gauge"]
        entries=[]
        for i,part in enumerate(r["voltage_groups"]):
            comp=part["nodes"]
            local_nodes={u:j for j,u in enumerate(comp)}
            ed=np.asarray([(local_nodes[u],local_nodes[v],*shift) for u,v,*shift in es.tolist() if u in local_nodes],
                          dtype=np.int64)
            gp=graph_matrices(len(comp),ed)
            A,C,F,B=gp[3:]
            vv=ed[:,2:]
            arcs=np.linalg.solve(B,np.vstack((C@vv,np.zeros((len(comp)-1,3)))))
            q=np.zeros((len(comp),3))
            if len(comp)>1:
                q[1:]=np.linalg.lstsq(A[:,1:],arcs-vv,rcond=None)[0]
            residual=float(np.max(np.abs((A@q+vv)-arcs)))
            gauge_agreement=float(np.max(np.abs(q-global_gauge[comp])))
            assert residual<1e-9 and gauge_agreement<1e-9
            d=native_metric(ed,part["rank"],74)
            entries.append(dict(components=i,node_ids=comp,edge_voltage_rank=part["rank"],
                                relative_fractional_coordinates=q.tolist(),harmonic_arc_vectors=arcs.tolist(),
                                embedding_model="Barycentric component gauge on observed integer chart",
                                metric_candidate=d,residual=residual,gauge_agreement=gauge_agreement,
                                translation_symbol=None if i==0 else f"t_{i}"))
        native=[np.asarray(x["metric_candidate"]["metric"]) for x in entries
                   if x["metric_candidate"]["status"]=="NATIVE_BARYCENTRIC_METRIC"]
        comparable=len(native)==len(entries)
        same=all(np.allclose(m,native[0],rtol=1e-8,atol=1e-10) for m in native[1:]) if comparable else None
        cohort.append(dict(id=r["sample_id"],notes="For each component i use (X_i+t_i)@L; t_0 fixes global translation. L unspecified.",
                           independent_components=entries,common_physical_metric_observed=False,
                           all_local_metrics_available=comparable,all_chosen_local_metrics_agree=same,
                           relative_translation_free_dim=3*(len(entries)-1),complete_CIF=NA))
    write("reconstruction/component_coordinate_families.json",cohort)
    from collections import Counter
    result=dict(graphs=len(cohort),total_components=sum(len(x["independent_components"]) for x in cohort),
        metric_statuses=Counter(c["metric_candidate"]["status"] for x in cohort for c in x["independent_components"]),
        all_metrics_available=sum(x["all_local_metrics_available"] for x in cohort),
        all_metrics_agree=sum(x["all_chosen_local_metrics_agree"] is True for x in cohort),
        radius_residual_max=max(c["residual"] for x in cohort for c in x["independent_components"]),
        gauge_difference_max=max(c["gauge_agreement"] for x in cohort for c in x["independent_components"]),
        elapsed=time.monotonic()-start)
    write("statistics/components_summary.json",result)
    print(result,flush=True)


if __name__=="__main__":main()
