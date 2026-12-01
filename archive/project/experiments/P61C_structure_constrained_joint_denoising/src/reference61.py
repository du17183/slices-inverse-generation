"""Audited training reference and chronological representative matching."""
from collections import defaultdict
import csv
import hashlib
import json
import time

from pymatgen.core import Composition, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from common61 import E, ROOT, dump, load

def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Reference:
    def __init__(self):
        a=E/"P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
        b=E/"P26_dataset_reconstruction/reports/P26_dataset_B_manifest.csv"
        ids={r["Group_ID"] for r in table(E/"P27_pretrain_transfer/data_manifest/B_external_train.csv")}
        e=table(ROOT/"repositories/SLICES/data/mp20/train.csv")
        indexed=defaultdict(list)
        old=0
        new=0
        for r in table(a):
            if r["Split"]=="train":
                raw=r["CIF"]
                assert hashlib.sha256(raw.encode()).hexdigest()==r["CIF_SHA256"]
                indexed[Composition(r["Composition"]).reduced_formula].append((r["Group_ID"],raw))
                old+=1
        for r in table(b):
            if r["Group_ID"] in ids:
                raw=e[int(r["Source_Row_0Based"])]["cif"]
                assert hashlib.sha256(raw.encode()).hexdigest()==r["Source_CIF_SHA256"]
                indexed[Composition(r["Composition"]).reduced_formula].append((r["Group_ID"],raw))
                new+=1
        assert (old,new)==(1903,21680)
        self.indexed=indexed
        self.ready={}
        self.error={}
        self.old=old
        self.new=new

    def fetch(self,f):
        if f not in self.ready:
            self.ready[f]=[]
            for gid,txt in self.indexed.get(f,[]):
                try:
                    s=Structure.from_str(txt,fmt="cif")
                    if s.composition.reduced_formula!=f:
                        raise ValueError("Composition identity differs")
                    self.ready[f].append((gid,s))
                except Exception as e:
                    self.error.setdefault(f,[]).append((gid,repr(e)))
        return self.ready[f]

    def prepare(self,formulas):
        # Common lookup construction outside the method's comparison budget.
        for f in sorted(formulas):
            self.fetch(f)


class Compare:
    def __init__(self,ref):
        self.ref=ref
        self.match=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)

    def close(self,a,b):
        return self.match.fit(a,b) and self.match.fit(b,a)

    def assign(self,rows,bank):
        """Return stable first-representative IDs. Never update past class identities."""
        begin=time.process_time()
        for r in rows:
            r.update(structure_class=None,training_match=None,novel=None)
            if not r["reasonable"]:
                continue
            try:
                f=r["composition"]
                s=Structure.from_dict(load(__import__("pathlib").Path(r["evidence_dir"])/r["structure_json"]))
                old=next((gid for gid,v in self.ref.fetch(f) if self.close(s,v)),None)
                rep=next((t for t,v in bank.get(f,[]) if self.close(s,v)),None)
                if rep is None:
                    rep=r["sample_id"]
                    bank.setdefault(f,[]).append((rep,s))
                r.update(structure_class=rep,training_match=old,
                         novel=False if old is not None else None if f in self.ref.error else True)
            except Exception as error:
                r.update(matching_error=repr(error))
        return time.process_time()-begin
