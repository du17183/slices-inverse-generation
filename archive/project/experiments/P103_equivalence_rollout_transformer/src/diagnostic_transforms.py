"""Eight source graphs, with explicit reindexing and coordinate-only E3 controls."""
from collections import defaultdict
import time
import random
import numpy as np

from common103 import *
from equivalent_view_audit import chosen,load_groups
from equivalence_validator import Recorded,direct,general,parse,raw_fingerprint,reverse,render
from periodic_graph_canonicalizer import VoltageCatalogue,same_chart_code


def new_graph(g,node_order,edge_order,sign,shifts,basis):
    by={old:new for new,old in enumerate(node_order)}
    out=[]
    for j,s in zip(edge_order,sign,strict=True):
        u,v,*t=g.edges[j]
        vnew=EMAIL_REDACTED(t)+shifts[v]-shifts[u]
        e=(by[u],by[v],*map(int,vnew))
        out.append(e if s>0 else reverse(e))
    return Recorded(tuple(g.elements[j] for j in node_order),tuple(out),g.space_group)


def tests_for(g,text,keys,source_id):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    seed=int(digest("P103-diagnostic:"+source_id)[:12],16)
    rng=np.random.default_rng(seed)
    n,m=len(g.elements),len(g.edges)
    v=np.arange(n)
    e=np.arange(m)
    p=rng.permutation(n)
    q=rng.permutation(m)
    unit=np.eye(3,dtype=int)
    shear=np.array([[1,1,0],[0,1,0],[0,0,1]])
    z=np.zeros((n,3),dtype=int)
    moved=z.copy()
    moved[0,0]=1
    header=text.split()[:len(text.split())-n-3*m]
    signs=np.ones(m,dtype=int)
    proposals=[
        ("declaration_and_node_reindex",p,e,signs,z,unit),
        ("whole_edge_order",v,q,signs,z,unit),
        ("combined",p,q,signs,z,unit),
        ("edge_reversal_sign",v,e,-signs,z,unit),
        ("periodic_node_image",v,e,signs,moved,unit),
        ("unimodular_shear",v,e,signs,z,shear)]
    catalogue=VoltageCatalogue()
    can=catalogue.declare("00-source",g)
    raw=same_chart_code(g,400)
    out=[]
    for j,(kind,nodes,edges,s,shift,u) in enumerate(proposals,1):
        a=new_graph(g,nodes,edges,s,shift,u)
        y=general(g,a)
        assert y["verdict"]=="EQUAL",(source_id,kind,y)
        c=catalogue.declare(f"{j:02}-{kind}",a)
        assert can["canonical_sha256"]==c["canonical_sha256"]
        rendered=all(-1<=x<=1 for ed in a.edges for x in ed[2:])
        fake=render(header,a) if rendered else None
        verified=parse(fake) if rendered and set(fake.split())<=keys else None
        if verified:
            assert verified==a
        d=direct(g,a)
        if j<=4:
            assert d and verified
            chk=same_chart_code(a,400)
            if raw["status"]=="CERTIFIED":
                assert chk["sha256"]==raw["sha256"]
        out.append(dict(source_id=source_id,transform=kind,before_slices=text,after_slices=fake,parser=verified is not None,
               before_sha256=digest(text),after_sha256=digest(fake) if fake else None,
               before_graph_sha256=raw_fingerprint(g),after_graph_sha256=raw_fingerprint(a),graph_status="CERTIFIED",
               same_chart=d is not None,source_to_view_nodes=np.argsort(nodes).tolist(),view_to_source_edge_slots=edges.tolist(),
               edge_sign_in_view=s.tolist(),integer_basis=u.tolist(),integer_switching=shift.tolist(),conditioned_SG=g.space_group,
               periodic_integer_edges=a.edges,scope_canonical=c["canonical_sha256"],search=y["method"],training=False,
               E3_roundtrip="NOT_RUN",window415=len(fake.split())+1<=415 if fake else False))
    random_words=text.split()
    random.Random(seed).shuffle(random_words)
    scrambled=" ".join(random_words)
    rejected=parse(scrambled)
    out.append(dict(source_id=source_id,transform="arbitrary_token_shuffle",before_slices=text,after_slices=scrambled,
                    before_sha256=digest(text),after_sha256=digest(scrambled),parser=rejected is not None,
                    graph_status="PARSER_REJECT" if rejected is None else general(g,rejected)["verdict"],
                    training=False,E3_roundtrip="NOT_RUN"))
    return out


def negative_fixtures():
    # Fixed-cell, equally labeled vertices, equal edge counts. Parallel bonds and loop volumes are preserved.
    e=[(0,1,0,0,0),(0,1,1,0,0),(0,1,0,1,0),(0,0,0,0,1)]
    a=Recorded(("Na","Cl"),tuple(e),1)
    b=Recorded(a.elements,tuple(e[:-1]+[(0,1,0,0,1)]),1)
    c=Recorded(a.elements,tuple(e[:-1]+[(0,0,0,0,2)]),1)
    d=Recorded(a.elements,tuple(e+[e[0]]),1)
    result={k:general(a,x) for k,x in (("same_composition_changed_topology",b),("same_skeleton_changed_periodic_index",c),("missing_duplicate_copy",d))}
    assert all(q["verdict"]=="DIFFERENT" for q in result.values()),result
    return result


def geometry(archive,source_id):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    s=Structure.from_str(archive,fmt="cif")
    p=list(reversed(range(len(s))))
    fractional=s.frac_coords
    shift=np.zeros_like(fractional)
    shift[0,0]=1
    u=np.array([[1,1,0],[0,1,0],[0,0,1]])
    fits={
        "atom_reorder":Structure(s.lattice,[s.species[i] for i in p],fractional[p]),
        "periodic_image":Structure(s.lattice,s.species,fractional+shift),
        "GL3_chart":Structure(EMAIL_REDACTED,s.species,EMAIL_REDACTED(u))}
    sm=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
    result=[dict(source_id=source_id,transform=k,forward=bool(sm.fit(s,a)),reverse=bool(sm.fit(a,s)),scope="analytic re-expression of existing coordinates")
            for k,a in fits.items()]
    assert all(q["forward"] and q["reverse"] for q in result)
    return result


def main():
    import warnings
    warnings.filterwarnings("ignore",module="pymatgen")
    tr,va=load_groups()
    fixture=chosen([g for g,v in (tr|va).items() if v["alternate"]])
    source={r["Group_ID"]:r for r in rows(auth(26,"reports/P26_dataset_A_manifest.csv")) if r["Group_ID"] in fixture}
    vocab=set(read(auth(100,"manifests/vocabulary.json")))
    out=[]
    controls=[]
    for g in fixture:
        value=source[g]["SLICES"]
        out.extend(tests_for(parse(value),value,vocab,g))
        controls.extend(geometry(source[g]["CIF"],g))
    csvout(D/"P103_diagnostic_transforms.csv",out)
    csvout(D/"P103_diagnostic_geometry_controls.csv",controls)
    write(D/"P103_equivalence_negative_fixtures.json",negative_fixtures())
    s=[]
    for v in dict.fromkeys(r["transform"] for r in out):
        a=[q for q in out if q["transform"]==v]
        s.append(dict(transform=v,diagnostic_cases=len(a),parser_pass=sum(r["parser"] for r in a),
              exact_graph_equivalent=sum(r["graph_status"]=="CERTIFIED" or r["graph_status"]=="EQUAL" for r in a),
              same_chart_pass=sum(r.get("same_chart",False) for r in a),
              three_D_roundtrip="NOT_RUN",eligible_training="NO_DIAGNOSTIC_ONLY"))
    csvout(R/"P103_equivalence_transformation_catalog.csv",s)
    print("P103 diagnostic transformations PASS",len(out),len(controls),flush=True)

if __name__=="__main__":
    main()
