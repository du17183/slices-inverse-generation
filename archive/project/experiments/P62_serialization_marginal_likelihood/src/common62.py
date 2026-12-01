from pathlib import Path
import hashlib
import json

H = Path(__file__).resolve().parents[1]
E = H.parent
ROOT = E.parent
ARMS = ('A0', 'A1', 'A2', 'A3', 'B2', 'B3')
SEED = 62
TARGET = -1.0


def sid(*args):
    raw = ':'.join(map(str, ('P62-v1', *args))).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big') % (2**63)


def sha(path):
    with Path(path).open('rb') as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**20), b''):
            h.update(chunk)
        return h.hexdigest()


def read(path):
    return json.loads((H / path).read_text())


def write(path, data):
    dest = H / path
    path = dest.with_suffix(dest.suffix+'.tmp')
    with path.open('w') as fp:
        json.dump(data, fp, ensure_ascii=False, allow_nan=False)
        fp.write('\n')
    path.replace(dest)
