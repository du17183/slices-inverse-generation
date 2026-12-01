"""Adapt structured cache accounting to the P86 telemetry interface."""
from pathlib import Path
import os
import subprocess
import sys

from run_panel import TOP, child
import dispatch
import torch


def tensor_leaves(nested):
    if torch.is_tensor(nested):
        yield nested
    elif isinstance(nested,dict):
        for part in nested.values():
            yield from tensor_leaves(part)
    elif isinstance(nested,(tuple,list)):
        for part in nested:
            yield from tensor_leaves(part)
    elif nested is not None:
        raise TypeError(f"Unexpected structured KV metadata {type(nested)}")


class TelemetryView:
    """Forward existing decoder behavior; expose detached accounting references."""
    def __init__(self, cache):
        self.cache=cache

    def __call__(self, tokens, prop, sym):
        return self.cache(tokens,prop,sym)

    def __getattr__(self, name):
        return getattr(self.cache,name)

    @property
    def secondary(self):
        actual=self.cache.secondary
        parser=vars(self.cache.state) if self.cache.state is not None else None
        all_arrays={id(t):t for t in tensor_leaves((actual,parser))}
        return all_arrays


def wrap_generation(seed):
    import generate86
    from models92 import StructuredCache
    from models92 import install_generation as native
    native(seed)
    factory=generate86.cache_for
    def with_telemetry(network):
        result=factory(network)
        return TelemetryView(result) if isinstance(result,StructuredCache) else result
    generate86.cache_for=with_telemetry


def recovered_spawn(seed, action, target, env=None, card=None):
    if action!="generate":
        return original_spawn(seed,action,target,env,card)
    f=TOP/"logs"/f"{seed}_{action}_{target}_gpu{card}_telemetry_resume.log"
    with f.open("a") as log:
        return subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"gpu",str(seed),target],
                env=env,cwd=TOP,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def smoke():
    from types import SimpleNamespace
    a=torch.zeros(3,4)
    b=torch.zeros(12,dtype=torch.float64)
    c=SimpleNamespace(secondary={"nested":{"last":(a,b,a)}},state=SimpleNamespace(n=torch.zeros(3)))
    w=TelemetryView(c)
    expect=a.numel()*a.element_size()+b.numel()*b.element_size()+c.state.n.numel()*c.state.n.element_size()
    assert sum(t.numel()*t.element_size() for t in w.secondary.values())==expect
    assert w.cache is c and w.cache.secondary["nested"]["last"][0] is a
    try:
        list(tensor_leaves({"bad":"19"}))
    except TypeError:
        print("telemetry view PASS: same tensor objects, recursive byte count and type contract",flush=True)
    else:
        raise AssertionError("Unknown cache leaf did not raise")


original_spawn=dispatch.spawn


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="gpu":
        _,_,raw_seed,panel=sys.argv
        import models92
        keep=models92.install_generation
        # Call the sealed implementation first, then layer the accounting view only.
        def install(seed):
            models92.install_generation=keep
            wrap_generation(seed)
        models92.install_generation=install
        child(int(raw_seed),"generate",panel)
    elif mode=="smoke":
        smoke()
    else:
        dispatch.spawn=recovered_spawn
        dispatch.main()
