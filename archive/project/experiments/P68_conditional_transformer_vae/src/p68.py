"""P68 locked scope, atomic writes and stable seeds."""
from pathlib import Path
from collections import Counter
import csv,os,json,time,socket,hashlib
H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P62=E/'P62_serialization_marginal_likelihood'
P65=E/'P65_evaluation_reliability_audit'
P66=E/'P66_tls_multiseed_replication'
P67=E/'P67_node_reference_aware_serialization'
ARMS=('A0','A1','A2','A3','A4','A5')
TRAIN=('A1','A2','A3')
NAMES=dict(A0='Frozen',A1='MLE',A2='Deterministic',A3='CVAE',A4='K2',A5='Frozen T1.08',W3='W3',EQ1='MLE equal time',EQ2='Det. equal time',EQ3='CVAE equal time')
SYSTEMS=('triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic')
CARDS={'0':'GPU-REDACTED','1':'GPU-REDACTED',
       '2':'GPU-REDACTED','3':'GPU-REDACTED'}
SEED=501
STEPS=(0,250,500,1000,1500,2000)
BATCH=16
GBATCH=20
LIMIT_GPU=14400
MAXLEN=415
MATCH=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
WIDTH=.35

def sid(*a):
    return int(hashlib.sha256(':'.join(map(str,('P68-SCLT-v1',*a))).encode()).hexdigest()[:16],16)%(2**63)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads((H/p).read_text())
def write(p,v):
    q=H/p
    q.parent.mkdir(parents=True,exist_ok=True)
    t=q.with_suffix('.pending'+q.suffix)
    with t.open('w') as f:
        json.dump(v,f,allow_nan=False,ensure_ascii=False);f.write('\n')
    t.replace(q)
def rows(p):
    with (H/p).open() as f:return list(csv.DictReader(f))
def table(p,data):
    q=H/p;q.parent.mkdir(parents=True,exist_ok=True)
    if not data:raise ValueError(f'Empty table {q}')
    with q.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in data for k in a)));w.writeheader();w.writerows(data)
def host():
    assert socket.gethostname().split('.')[0]=='compute-1'
    if (H/'STOP_ALL').exists():raise RuntimeError('P68 manual stop requested')
def gate():
    host()
    card=os.environ['P68_CARD']
    assert os.environ['CUDA_VISIBLE_DEVICES']==CARDS[card]
    if time.time()>=float(os.environ['P68_GPU_DEADLINE']):raise TimeoutError('GPU lease end')
    return card
