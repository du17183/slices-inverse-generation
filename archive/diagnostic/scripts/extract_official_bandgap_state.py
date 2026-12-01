"""Extract the reviewed tensor dictionary from the pinned HTS archive without unpickling it."""
import argparse
import hashlib
import io
import pickletools
import zipfile
from pathlib import Path

from bandgap_proxy import WEIGHT_SHA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == WEIGHT_SHA
    with zipfile.ZipFile(args.archive) as release:
        member, = [name for name in release.namelist() if name.endswith("/checkpoint_300.pt")]
        raw = release.read(member)
    with zipfile.ZipFile(io.BytesIO(raw)) as source:
        pickle_name, = [name for name in source.namelist() if name.endswith("/data.pkl")]
        original = source.read(pickle_name)
        ops = list(pickletools.genops(original))
        assert [op.name for op, _, _ in ops[:5]] == ["PROTO","EMPTY_DICT","BINPUT","MARK","BINUNICODE"]
        assert ops[0][1] == 2 and ops[4][1] == "model"
        assert (ops[9632][0].name, ops[9633][0].name, ops[9633][1], ops[9633][2]) == ("BUILD","BINUNICODE","optimizer",44432)
        filtered = original[:44432] + b"u."
        allowed = {"collections OrderedDict","torch._utils _rebuild_tensor_v2","torch FloatStorage","torch LongStorage"}
        assert {arg for op,arg,_ in pickletools.genops(filtered) if op.name == "GLOBAL"} == allowed
        pickletools.dis(filtered, out=io.StringIO())
        with zipfile.ZipFile(args.out, "x", compression=zipfile.ZIP_STORED) as output:
            for name in source.namelist():
                output.writestr(name, filtered if name == pickle_name else source.read(name))
    print(hashlib.sha256(args.out.read_bytes()).hexdigest(), args.out)


if __name__ == "__main__":
    main()
