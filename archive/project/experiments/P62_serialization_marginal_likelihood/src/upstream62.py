"""Exercise pinned upstream kernels on small fixtures, independent of model training."""
import ast
from collections import deque
import math
from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np
import torch

from common62 import H,write


def function(repo, filename, key, environment):
    file=H/'official_repositories'/repo/filename
    p=ast.parse(file.read_text())
    body=[node for node in p.body if isinstance(node,ast.FunctionDef) and node.name==key]
    assert len(body)==1
    exec(compile(ast.Module(body=body,type_ignores=[]),str(file),'exec'),environment)
    return environment[key],body[0].lineno


def main():
    repos=H/'official_repositories'
    status={}
    for p in sorted(repos.iterdir()):
        cmd=['git','-C',str(p),'rev-parse','HEAD']
        remote=subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip()
        commit=subprocess.check_output(cmd,text=True).strip()
        status[p.name]=dict(url=remote,commit=commit,license=(p/'LICENSE').read_text().strip().splitlines()[0] if (p/'LICENSE').exists() else None)
    bfs,l=function('G2PT','datasets_utils.py','bfs_with_all_edges',{'deque':deque})
    graph=nx.cycle_graph(6)
    graph.add_edge(0,3)
    out=bfs(graph,0)
    assert {frozenset(x) for x in out}=={frozenset(x) for x in graph.edges} and len(out)==len(graph.edges)
    status['G2PT'].update(probe='PASS',line=l,edges=out)
    fn,l=function('Graph-Generation-MLE','metrics/likelihood.py','_statistic',{'torch':torch})
    pq=torch.tensor([[.5,.5],[.5,.5]],dtype=torch.double).log()
    joint=torch.tensor([[.1,.3],[.2,.3]],dtype=torch.double).log()
    assert math.isclose(fn(joint,pq),math.log(.4*.5)/2,abs_tol=1e-6)
    status['Graph-Generation-MLE'].update(probe='PASS imported isolated official importance statistic',line=l)
    p=repos/'graph-generation-vi/train.py'
    blocks=ast.parse(p.read_text())
    fn=next(n for n in blocks.body if isinstance(n,ast.FunctionDef) and any(isinstance(q,ast.Assign) and isinstance(q.targets[0],ast.Name) and q.targets[0].id=='ll_p_hat' for q in n.body))
    ix=next(i for i,q in enumerate(fn.body) if isinstance(q,ast.Assign) and isinstance(q.targets[0],ast.Name) and q.targets[0].id=='ll_p_hat')
    end=next(i for i,q in enumerate(fn.body) if isinstance(q,ast.Return) and i>ix)
    env=dict(torch=torch,nll_p=-joint,log_repetitions=torch.zeros_like(joint),ll_q=pq,args=type('Args',(),{'enable_gcn':False})())
    exec(compile(ast.Module(body=fn.body[ix:end],type_ignores=[]),str(p),'exec'),env)
    assert abs(float(env['elbo'])-float((joint-pq).mean()))<1e-8
    status['graph-generation-vi'].update(probe='PASS official ELBO fragment',line=fn.body[ix].lineno)
    try:
        import pyximport
        from scipy.sparse import csr_matrix
        pyximport.install(build_dir=str(H/'.runtime/autograph_build'),setup_args={'include_dirs':np.get_include()},inplace=False)
        sys.path.insert(0,str(repos/'AutoGraph/autograph/datamodules/data'))
        from sent_utils import sample_sent,reconstruct_graph_from_sent
        g=nx.cycle_graph(7)
        g.add_edge(1,4)
        mat=csr_matrix(nx.to_numpy_array(g,dtype=np.int32))
        sent,index_map=sample_sent(mat,rng=np.random.RandomState(62))
        raw=reconstruct_graph_from_sent(np.asarray(sent,dtype=np.int64),-1,-2,-3)
        h=nx.Graph()
        h.add_edges_from(raw.T.tolist())
        assert nx.is_isomorphic(g,h),(repr(sent),repr(raw))
        status['AutoGraph'].update(probe='PASS original Cython SENT roundtrip',stream=np.array(sent).tolist())
    except (ImportError,OSError) as error:
        status['AutoGraph'].update(probe='BLOCKED',error=repr(error))
    write('literature/upstream_identities.json',status)
    print(status,flush=True)


if __name__=='__main__':
    main()
