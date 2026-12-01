"""CPU-only selection/evaluation models on a common reconstructed endpoint."""
from concurrent.futures import ProcessPoolExecutor
import math,os,time,sys
from io111 import *
import properties110

def init(kind):
    if kind=="alignn":properties110.setup()
    else:
        import proxy97
        proxy97.init("P0")
        from proxy97 import identity
        assert identity=="d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e"

def p0(r):
    import torch
    from pymatgen.core import Structure
    from proxy97 import predict,identity
    st=Path(r["structure_json"])
    assert sha(st)==r["structure_sha256"]
    assert sha(r["cif"])==r["cif_sha256"]
    failed=None
    value=None
    try:
        x=float(predict(Structure.from_dict(read(st))))
        if not math.isfinite(x):raise ValueError("Nonfinite P0")
        value=x
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,ArithmeticError) as e:
        failed=repr(e)
    assert not torch.cuda.is_initialized()
    return dict(P0=value,P0_error=failed,weight_sha=identity,structure_sha256=r["structure_sha256"],cif_sha256=r["cif_sha256"])

def main(stage,kind):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    p=D/stage/"evaluation/work"
    a=read(p/"endpoint_records.json")
    jobs={r["geometry"]["structure_sha256"]:r["geometry"] for r in a if r["geometry"]["valid"]}
    assert jobs
    h=p/kind
    h.mkdir()
    output=h/"predictions.jsonl"
    start=time.monotonic();n=0;failed=0
    with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(kind,)) as ex, output.open("x",buffering=1) as g:
        for v in ex.map(properties110.job if kind=="alignn" else p0,jobs.values(),chunksize=1):
            g.write(json.dumps(v,allow_nan=False)+"\n")
            n+=1
            err=v.get("P0_error") if kind=="p0" else (v.get("eform_error") or v.get("gap_error"))
            failed+=err is not None
            if n%50==0:print(stage,kind,n,len(jobs),round(time.monotonic()-start,2),flush=True)
    assert n==len(jobs)
    save(h/"receipt.json",dict(n=n,failed=failed,wall_s=time.monotonic()-start,predictions_sha=sha(output)))
if __name__=="__main__":main(*sys.argv[1:3])
