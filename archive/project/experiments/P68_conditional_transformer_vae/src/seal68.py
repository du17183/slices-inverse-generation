"""Hash the actual execution dependencies and sealed outputs."""
import inspect
from importlib import import_module, metadata
import subprocess

from p68 import *


def runtime_inputs():
    sources={}
    for name in ('model27','model','dataset','arch46','mtp45','event43','train62','io27','kv',
             'sample30','infer','generate','mask30','policies','constraints','readout28',
             'generate62','serialize62','reconstruct62','watch62','cpu_backend63','structure_eval',
             'graph65','reference65','geometry38','mbr28','analyze62'):
        try:
            m=import_module(name)
        except ModuleNotFoundError as e:
            if e.name!=name:raise
            sources[name]=dict(status='ABSENT',error=repr(e))
            continue
        f=Path(inspect.getfile(m)).resolve()
        sources[name]=dict(path=str(f),sha=sha(f))
    lock=read('manifests/input_lock.json')
    for p,d in lock['source'].items():assert sha(p)==d
    for p in (*lock['data'].values(),*lock['weights'].values()): assert sha(p['path'])==p['sha']
    core=ROOT/'repositories/SLICES-v4.0.2'
    git=subprocess.run(['git','-C',str(core),'rev-parse','HEAD'],text=True,capture_output=True)
    known=metadata.packages_distributions()
    packages={}
    for name in ('torch','slices','numpy','scipy','pymatgen','nequip','ase'):
        try: packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError: packages[name]=dict(module_distributions=known.get(name,[]))
    write('manifests/runtime_dependencies.json',dict(sources=sources,git_head=git.stdout.strip() if git.returncode==0 else None,
         git_provenance_error=git.stderr.strip() if git.returncode else None,packages=packages,
         verified_initialization=lock['init_sha'],context='post-run read-only dependency inventory'))
    return lock


def hash_outputs():
    paths=[p for p in H.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts
           and '.runtime' not in p.relative_to(H).parts and not p.name.endswith('.pending')]
    destination=H/'SHA256SUMS'
    temp=destination.with_suffix('.pending')
    with temp.open('x') as fp:
        for p in sorted(paths):
            fp.write(f"{sha(p)}  {p.relative_to(H)}\n")
    temp.replace(destination)

if __name__=='__main__':
    runtime_inputs()
    hash_outputs()
