"""Replay stratified P28 samples through the certified shared first-EOS readout."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,os,subprocess,time

from io29 import *
from readout28 import decode_completion
from reaudit28 import unit as readout_unit,unavailable
from structure_eval import init,calculate,mkdir_output
from structures26 import comparator,pair
from pymatgen.core import Structure

def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    t=time.monotonic()
    readout_unit()
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=P28,check=True)
    raw=read(P28/"data/fudge_gpu/raw_samples.json")
    old={r["sample_id"]:r for r in read(P28/"data/fudge_gpu/outcomes.json")}
    assert len(raw)==len(old)==192
    for x in raw:
        b=old[x["sample_id"]]
        decoded,end,expected=decode_completion(x["token_ids"])
        assert b["token_ids"]==x["token_ids"] and b["slices"]==(decoded or "")
        assert end==b["first_eos"] and expected==x["readout_status"]
    groups=defaultdict(list)
    for r in raw:
        groups[r["arm"],old[r["sample_id"]]["reasonable"]].append(r)
    chosen=[]
    for k,r in sorted(groups.items()):
        chosen.extend(sorted(r,key=lambda x:hashlib.sha256(("P29EOS|"+x["sample_id"]).encode()).hexdigest())[:4])
    root=DATA/"p28_eos_replay"
    root.mkdir()
    tasks=[]
    ref=[]
    for j,r in enumerate(chosen):
        out=root/f"sample_{j:02d}"
        mkdir_output(out)
        entry={**r,"evidence_dir":str(out)}
        if r["readout_status"]=="OK":
            tasks.append((str(out),entry))
        else:
            ref.append(unavailable(entry,r["readout_status"]))
    scratch=HERE/"runtime/eos"
    scratch.mkdir()
    with ProcessPoolExecutor(max_workers=12,initializer=init,initargs=(scratch,)) as pool:
        ref.extend(pool.map(calculate,tasks))
    matcher=comparator()
    compare=[]
    for r in ref:
        prev=old[r["sample_id"]]
        fields=["syntax_valid","parse_ok","native_graph_ok","full_reconstruction","reasonable"]
        state=all(r[k]==prev[k] for k in fields)
        identity=True
        gap=None
        if prev["reasonable"] and r["reasonable"]:
            a=Structure.from_dict(read(Path(prev["evidence_dir"])/prev["structure_json"]))
            b=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
            identity=pair(matcher,a,b)=="MATCH"
            gap=abs(r["energy_per_atom_eV"]-prev["energy_per_atom_eV"])
        compare.append(dict(id=r["sample_id"],mode=r["arm"],old_status=prev["status"],new_status=r["status"],
             reasonable=r["reasonable"],classification_identical=state,geometry_identical=identity,
             energy_diff_ev_per_atom=gap,pass_record=state and identity and (gap is None or gap<=1e-4)))
    assert len(compare)==16
    csv_out(root/"comparisons.csv",compare)
    dump(DATA/"eos_gate.json",dict(all_token_ids_checked=192,replays=16,passed=all(r["pass_record"] for r in compare),
         frozen_source_sha=digest(P28/"src/readout28.py"),max_energy_diff_ev_per_atom=max(x["energy_diff_ev_per_atom"] or 0. for x in compare),
         worker_wall_s=time.monotonic()-t,zeros_and_invalid_checked=True))
    print("EOS replay",read(DATA/"eos_gate.json"),flush=True)

if __name__=="__main__":
    main()
