"""Confirm the only accepted legacy missing key is a deterministic basis buffer."""
import importlib.util
import hashlib
import sys
from pathlib import Path

import torch
from mattersim.forcefield.m3gnet.m3gnet import M3Gnet
from mattersim.forcefield.m3gnet.modules import angle_encoding

from structure_metrics import ROOT, load, sha, write_json

torch.set_num_threads(1)
old_source=ROOT.parents[1]/"mattergen_v1/.venv/lib/python3.10/site-packages/mattersim/forcefield/m3gnet/modules/angle_encoding.py"
old_spec=importlib.util.spec_from_file_location("p13_legacy_angle",old_source)
old=importlib.util.module_from_spec(old_spec)
sys.modules[old_spec.name]=old
old_spec.loader.exec_module(old)
report={}
for name in ("1m","5m"):
    arm=load(ROOT/"audit/model_lock.json")[name]
    assert sha(arm["path"])==arm["sha256"]
    ck=torch.load(arm["path"],map_location="cpu",weights_only=True)
    cfg=ck["model_args"]
    model=M3Gnet(device="cpu",**cfg)
    # This key is a non-trainable literal table, not a model parameter.
    new_table=model.sbf.coef
    prior=old.SphericalBasisLayer(model.sbf.max_n,model.sbf.max_l,model.sbf.cutoff)
    assert torch.equal(new_table,prior.coef) and "sbf.coef" in dict(model.named_buffers())
    ref=hashlib.sha256(new_table.numpy().tobytes()).hexdigest()
    params=set(dict(model.named_parameters()))
    keys=model.load_state_dict(ck["model"],strict=False)
    assert not keys.unexpected_keys
    print(name, keys, flush=True)
    assert set(keys.missing_keys) <= {"sbf.coef"}
    assert not set(keys.missing_keys)&params
    if keys.missing_keys:
        assert ref==hashlib.sha256(model.sbf.coef.numpy().tobytes()).hexdigest()
    report[name]=dict(weight_sha256=arm["sha256"],missing_keys=keys.missing_keys,
                      unexpected_keys=keys.unexpected_keys,coeff_buffer_shape=list(new_table.shape),
                      coeff_buffer_table_sha256=ref,legacy_exact=True,trainable_keys_missing=[])
report["code"]={"legacy":str(old_source),"legacy_sha256":sha(old_source),
                "installed":angle_encoding.__file__,"installed_sha256":sha(angle_encoding.__file__)}
write_json(ROOT/"audit/loader_compatibility.json",report)
