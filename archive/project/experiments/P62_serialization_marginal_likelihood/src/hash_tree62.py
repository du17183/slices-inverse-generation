"""Write and verify a deterministic experiment SHA256 manifest."""
from concurrent.futures import ThreadPoolExecutor
import os

from common62 import H,sha

SKIP={'.git','.runtime','__pycache__','.pytest_cache','scratch'}
MANIFEST={'SHA256SUMS','SHA256SUMS.pending'}


def enumerate_files():
    files=[]
    for directory,subdirs,names in os.walk(H):
        subdirs[:]=[name for name in subdirs if name not in SKIP]
        for name in names:
            if name in MANIFEST:
                continue
            rel=os.path.relpath(os.path.join(directory,name),H)
            path=H/rel
            if path.is_file() and not path.is_symlink():
                files.append(rel)
    return sorted(files)


def checksum(name):
    return name,sha(H/name)


def scan(files,label,expected=None):
    result={}
    # Limit large snapshots to a finite IO fanout.
    with ThreadPoolExecutor(max_workers=10) as pool:
        for n,(p,d) in enumerate(pool.map(checksum,files),1):
            if expected is not None:
                assert expected[p]==d,p
            result[p]=d
            if n%5000==0:
                print(label,n,flush=True)
    return result


def main():
    files=enumerate_files()
    sums=scan(files,'write')
    pending=H/'SHA256SUMS.pending'
    with pending.open('w') as fp:
        for f,d in sums.items():
            assert '\n' not in f and '\\' not in f,f
            print(d,' ./'+f,file=fp)
    assert enumerate_files()==files
    scan(files,'verify',sums)
    pending.replace(H/'SHA256SUMS')
    print('verified',len(files),flush=True)


if __name__=='__main__':
    main()
