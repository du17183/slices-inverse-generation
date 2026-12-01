"""Repair NumPy scalar metadata only; archive exact original headers and payload digests."""
import ast
import hashlib
import re
import struct

import numpy as np

from common55 import DATA,dump,sha

def digest_payload(path,offset):
    h=hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        for b in iter(lambda:f.read(2**22),b""): h.update(b)
    return h.hexdigest()

def main():
    records=[]
    for p in sorted(DATA.glob("*logits.npy")):
        with p.open("r+b") as file:
            magic=file.read(8)
            assert magic==b'\x93NUMPY\x01\x00'
            hraw=file.read(2);size,=struct.unpack("<H",hraw)
            original=file.read(size)
            corrected,count=re.subn(rb"np\.int64\(([0-9]+)\)",rb"\1",original)
            assert count==1 and original.endswith(b"\n"),p
            replacement=corrected[:-1]+b" "*(len(original)-len(corrected))+b"\n"
            meta=ast.literal_eval(replacement.decode("ascii").strip())
            assert set(meta)=={"descr","fortran_order","shape"} and meta["descr"]=="<f4"
            assert meta["fortran_order"] is False and len(meta["shape"])==2 and meta["shape"][1]==183
            start=10+size
            assert p.stat().st_size==start+4*np.prod(meta["shape"])
            source=sha(p);payload=digest_payload(p,start)
            file.seek(10)
            file.write(replacement)
            file.flush()
        recovered=np.load(p,mmap_mode="r",allow_pickle=False)
        assert recovered.shape==meta["shape"] and recovered.dtype==np.float32
        assert digest_payload(p,start)==payload
        records.append(dict(path=p.name,shape=meta["shape"],original_header_hex=(magic+hraw+original).hex(),
            source_sha256=source,repaired_sha256=sha(p),payload_sha256=payload))
        print(p.name,"header repaired; payload SHA unchanged",flush=True)
    assert len(records)==29
    dump(DATA/"npy_header_repair.json",records)

if __name__=="__main__":
    main()
