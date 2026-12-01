"""Record the exact runtime, file identities and graph readout dependencies."""
from importlib.metadata import version
from p66 import *
import os,sys,platform,subprocess

def main():
    host()
    packages={k:version(k) for k in ('torch','numpy','pymatgen','scipy','ase','networkx','nequip')}
    p62=P62/'src'
    files=[H/'src'/p for p in ('p66.py','freeze66.py','gpu66.py','run66.py','eval66.py','match66.py','stats66.py')]
    files.extend([H/'configs/env.sh',H/'manifests/user_protocol.md',H/'reports/P66_preregistered_analysis.md',
                  p62/'watch62.py',p62/'generate62.py',p62/'serialize62.py',p62/'reconstruct62.py',
                  ROOT/'scripts/evaluate.py',E/'P17_cross_attention/src/structure_eval.py',
                  ROOT/'repositories/SLICES-v4.0.2/src/slices/core.py',
                  ROOT/'repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json',
                  *(ROOT/'runtime/cache/slices_nequip').glob('*.pth'),
                  ROOT.parent/'experiments/20261121_compute-1_mattergpt_p10/src/voltage_graph.py'])
    record={str(p):dict(sha=sha(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in files}
    write('source_audit/runtime_receipt.json',dict(host=platform.node(),python=sys.version,
        interpreter=sys.executable,packages=packages,allowed_cards=CARDS,share_allowed=True,init_sha=read('manifests/input_lock.json')['init_sha'],
        max_gpu_s=MAX_GPU_S,files=record))
    print('P66 environment',platform.node(),packages,flush=True)

if __name__=='__main__':main()
