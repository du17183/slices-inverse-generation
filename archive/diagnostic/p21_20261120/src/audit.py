"""Audit the integer image gauge and actual GFN parameter bundle."""
from collections import Counter, defaultdict

import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form
from slices.core import SLICES

from p21_common import (OUT,P20,aligned_graph,direct_graph,gkeys,graph_from_edges,jdump,manifest,native_fit,
                        parse_text,primitive_status,read,read_jsonl,save,slot_keys,store,structure,vectors)
from periodic_graph_validator import edge_key
from periodic_relation import check_witness,relation


def winding_basis(g):
    adj = defaultdict(list)
    for i, j, n in slot_keys(g):
        adj[i].append((j,np.array(n)))
        adj[j].append((i,-np.array(n)))
    shifts = {}
    wind = []
    for i in range(len(g.symbols)):
        if i in shifts:
            continue
        shifts[i] = np.zeros(3,dtype=int)
        agenda = [i]
        for u in agenda:
            for j, n in adj[u]:
                if j not in shifts:
                    shifts[j] = shifts[u] + n
                    agenda.append(j)
                else:
                    wind.append((shifts[u]+n-shifts[j]).tolist())
    return [list(map(int,row)) for row in hermite_normal_form(Matrix(wind).T).tolist()] if wind else [[],[],[]]


def clip_rows():
    data=[]
    for record in read_jsonl(P20/"graph_records.jsonl"):
        if "graphs" in record:
            graphs = record["graphs"]
            a, b = (graph_from_edges(graphs[q]["symbols"],graphs[q]["edges"])
                    for q in ("native_pre_storage","native_serialized"))
            state, w = relation(a,b)
            ar, ai, ac = primitive_status(a)
            br, bi, bc = primitive_status(b)
            counts = [sum(abs(n[k])>1 for _,_,n in slot_keys(a)) for k in range(3)]
            maxima = np.max(np.abs([n for _,_,n in slot_keys(a)]),axis=0,initial=0) if len(a.edges) else [0,0,0]
            data.append(dict(kind="REENCODED_ARCHIVED_GEOMETRY", unit=record["unit"], subset=record["subset"],
                             stage=record["stage"], n_before=len(slot_keys(a)),n_after=len(slot_keys(b)),
                             n_affected=sum(max(map(abs,n))>1 for _,_,n in slot_keys(a)),
                             n_abs_gt1_nx=counts[0],n_abs_gt1_ny=counts[1],n_abs_gt1_nz=counts[2],
                             max_abs_nx=maxima[0],max_abs_ny=maxima[1],max_abs_nz=maxima[2],
                             rank_before=ar,rank_after=br,index_before=ai,index_after=bi,
                             components_before=ac,components_after=bc,basis_before=jdump(winding_basis(a)),
                             basis_after=jdump(winding_basis(b)),relation=state,witness=jdump(w) if w else "",
                             full_integer_edges=jdump(slot_keys(a)), token_edges=jdump(slot_keys(b))))
        else:
            data.append(dict(kind="REENCODED_ARCHIVED_GEOMETRY",unit=record["unit"],subset=record["subset"],
                             stage=record["stage"],relation="UNAVAILABLE_GEOMETRY",error=record.get("error")))
    for row in manifest().values():
        if row["stage"] not in ("S0","original"):
            continue
        target=parse_text(row["text"])
        r,i,c=primitive_status(target)
        bound=np.max(np.abs([n for _,_,n in slot_keys(target)]),axis=0)
        data.append(dict(kind="ACTUAL_GENERATED_TOKEN" if row["subset"]=="generated" else "ACTUAL_CIF_CONTROL_TOKEN",
                         unit=row["unit"],subset=row["subset"],stage=row["stage"],
                         n_after=len(slot_keys(target)),rank_after=r,index_after=i,components_after=c,
                         max_abs_nx=bound[0],max_abs_ny=bound[1],max_abs_nz=bound[2],
                         basis_after=jdump(winding_basis(target)),token_edges=jdump(slot_keys(target)),
                         relation="NO_PRETOKEN_INTEGER_GRAPH" if row["subset"]=="generated" else
                                  "SEE_ORIGINAL_CIF_REENCODE_CONTROL"))
    store(OUT/"strategy4_truncation.csv",data)
    return data


def audit_one(row, decoder):
    s=structure(row)
    raw=parse_text(row["text"])
    b=aligned_graph(row)
    x=s.frac_coords
    lattice=s.lattice.matrix
    cid=row["candidate_id"]
    info=dict(unit=row["unit"],stage=row["stage"],subset=row["subset"],candidate_id=cid,
              cluster=row["cluster"],archive_sha=row["structure_sha"],n_nodes=len(s),n_edges=len(slot_keys(raw)))
    if row["stage"]=="S2":
        return dict(**info,status="UNSUPPORTED_TRAJECTORY_GAUGE"),[],[]
    decoder.from_SLICES(row["text"],strategy=4,fix_duplicate_edge=True)
    edge_order=list(zip(*decoder.edge_indices.T,decoder.to_jimages,strict=True))
    source_keys=[edge_key(int(i),int(j),tuple(map(int,n))) for i,j,n in edge_order]
    if set(source_keys)!=gkeys(raw):
        return dict(**info,status="TOKEN_PARSER_MISMATCH"),[],[]
    found=native_fit(cid) if row["stage"]!="original" else None
    offsets=np.asarray(row["source_graph_gauge"]["offsets"]) if found else np.zeros(x.shape,dtype=int)
    q=decoder.to_jimages+offsets[decoder.edge_indices[:,0]]-offsets[decoder.edge_indices[:,1]]
    i,j=decoder.edge_indices.T
    dr=x[j]-x[i]+q
    site_err=cycle_err=arc_err=None
    transform_error=float(np.max(np.abs(s.lattice.get_cartesian_coords(dr)-dr@lattice)))
    cycle_basis=cycle_rep=None
    if found:
        a=found["kwargs"]["args"]
        inverse=np.asarray(a[6],float)
        cycle_rep=np.asarray(a[5])
        cycle_basis=np.linalg.inv(inverse)[:len(cycle_rep)]
        cycle_err=float(np.max(abs(cycle_basis@dr-cycle_rep)))
        if row["stage"]=="S0":
            _,c=SLICES.convert_params(np.asarray(found["x"]),a[0],a[1]-1,a[-2],np.asarray(a[-1]))
            arc=EMAIL_REDACTED((cycle_rep,c))
            site_err=float(np.max(abs(x-SLICES.get_coordinates(arc,*a[7:10]))))
            arc_err=float(np.max(abs(arc-dr)))
        else:
            # Recover cocycle parameters from independently archived endpoint and
            # compare cycle closure and reconstructed ordered sites.
            c=np.linalg.solve(inverse,dr)[len(cycle_rep):]
            arc=EMAIL_REDACTED((cycle_rep,c))
            site_err=float(np.max(abs(x-SLICES.get_coordinates(arc,*a[7:10]))))
            arc_err=float(np.max(abs(arc-dr)))
    # Exact orientation-reversing shear plus deterministic individual site reimages.
    U=np.array([[1,2,0],[0,1,1],[0,0,-1]])
    inv=np.rint(np.linalg.inv(U)).astype(int)
    assert np.array_equal(U@inv,np.eye(3,dtype=int))
    gauge=np.arange(len(x))[:,None]*np.array([1,-1,2])[None,:]%3-1
    alt=(x@inv)+gauge
    newn=q@inv+gauge[i]-gauge[j]
    basis_err=float(np.max(abs((alt[j]-alt[i]+newn)@(U@lattice)-dr@lattice)))
    gauge_keys={edge_key(int(a),int(c),tuple(map(int,n))) for a,c,n in zip(i,j,q,strict=True)}
    graph_match=gauge_keys==gkeys(b)
    raw_dx=(x[j]-x[i]+decoder.to_jimages)@lattice
    dist_error=np.linalg.norm(raw_dx-dr@lattice,axis=1)
    metric=dict(**info,status="PASS" if graph_match and all(v is None or v<=2e-6 for v in
                       (site_err,cycle_err,arc_err,basis_err,transform_error)) else "MAPPING_FAILURE",
                determinant=-1,U=jdump(U),inverse_U=jdump(inv), lattice=jdump(lattice),
                frac_arc_residual=arc_err, frac_site_residual=site_err, cycle_residual=cycle_err,
                cart_api_residual_A=transform_error,basis_cart_residual_A=basis_err,
                n_naive_cart_mismatch=int((dist_error>2e-6).sum()), graph_gauge_verified=graph_match,
                archived_cycle_basis=jdump(cycle_basis) if cycle_basis is not None else "",
                archived_cycle_voltages=jdump(cycle_rep) if cycle_rep is not None else "",
                lattice_voltage_HNF=jdump(winding_basis(b)))
    edge=[]
    for k,(u,v,n) in enumerate(edge_order):
        vec=dr[k]@lattice
        edge.append(dict(**info,native_edge_index=k,i=u,j=v,element_i=raw.symbols[u],element_j=raw.symbols[v],
                         n_token=jdump(n),n_archive_gauge=jdump(q[k]), frac_i=jdump(x[u]),frac_j=jdump(x[v]),
                         node_i_gauge=jdump(offsets[u]),node_j_gauge=jdump(offsets[v]),L=jdump(lattice),
                         frac_delta=jdump(dr[k]),cart_delta_A=jdump(vec),distance_A=float(np.linalg.norm(vec)),
                         naive_cart_A=jdump(raw_dx[k]),naive_vector_error_A=float(dist_error[k])))
    targets=[]
    if found:
        a=found["kwargs"]["args"]
        matrix=np.asarray(a[2])
        assert len(matrix)==len(edge)
        active=Counter(zip(*a[3],strict=True))
        for k,e in enumerate(edge):
            target=float(matrix[k,k])
            dist=e["distance_A"]
            targets.append(dict(**info,native_edge_index=k,i=e["i"],j=e["j"],n_token=e["n_token"],
                          n_archive_gauge=e["n_archive_gauge"],element_pair="-".join(sorted((e["element_i"],e["element_j"]))),
                          active_length_terms=active[k,k],angle_incidence=sum(m for (a,b),m in active.items() if a!=b and k in (a,b)),
                          target_state="PRESENT" if target>0 else "MISSING_OR_ZERO",target_squared_A2=target,
                          native_target_A=np.sqrt(target).item() if target>0 else None,
                          observed_A=dist,native_abs_residual_A=abs(dist-np.sqrt(target)).item() if target>0 else None))
    return metric,edge,targets


def main():
    decoder=SLICES(relax_model="none")
    m,e,t=[],[],[]
    for row in manifest().values():
        rr,ee,tt=audit_one(row,decoder)
        m.append(rr)
        e.extend(ee)
        t.extend(tt)
    lifts=read(P20/"A_summary.json")["lift_controls"]
    for item in lifts:
        assert item["lift_prediction"]["graph_relation"]=="EQUIVALENT"
        m.append(dict(unit=item["test"],stage="primitive_conventional_control",subset="control",status="PASS",
                      determinant=item["det"],U=jdump(item["integer_basis"]),n_nodes=item["lift_nodes"],
                      n_edges=item["n_edges"],explicit_lift_witness=jdump(item)))
    store(OUT/"edge_vector_mapping.csv",e)
    store(OUT/"lattice_basis_transform.csv",m)
    store(OUT/"gfnff_edge_target_audit.csv",t)
    clips=clip_rows()
    result=dict(mapping=Counter(r["status"] for r in m),
                per_stage={name:dict(n=sum(r["stage"]==name for r in m),
                      naive_mapped_diff=sum(r.get("n_naive_cart_mismatch",0)>0 for r in m if r["stage"]==name),
                      max_arc=max((r.get("frac_arc_residual") or 0. for r in m if r["stage"]==name),default=0.),
                      max_cycle=max((r.get("cycle_residual") or 0. for r in m if r["stage"]==name),default=0.),
                      max_cart=max((r.get("basis_cart_residual_A") or 0. for r in m if r["stage"]==name),default=0.))
                     for name in ("S0","S1","S2","original")},
                edge_rows=len(e),target_rows=len(t),
                n_missing_by_stage={s:sum(x["stage"]==s and x["target_state"]!="PRESENT" for x in t) for s in ("S0","S1")},
                truncation={s:Counter(x["relation"] for x in clips if x["stage"]==s and
                                      x["kind"]=="REENCODED_ARCHIVED_GEOMETRY") for s in ("original","S0","S1","S2")})
    save(OUT/"A_summary.json",result)
    print(jdump(result))


if __name__=="__main__":
    main()
