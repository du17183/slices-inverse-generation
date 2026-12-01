"""Read the frozen external state and record the post-run SHA256 inventory."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here/'src'))
from common61 import A_CKPT, A_SHA, D_CKPT, D_SHA, E, H, P60, ROOT, digest

paths = [A_CKPT,D_CKPT]
paths.extend(P60/'src'/n for n in ('data60.py','edit60.py','generate60.py','train60.py'))
paths.extend(E/'P30_constrained_curriculum/src'/n for n in ('pipeline30.py','mask30.py'))
paths.extend(E/'P26_dataset_reconstruction/reports'/n for n in ('P26_dataset_A_manifest.csv','P26_dataset_B_manifest.csv'))
paths.extend(E/'P27_pretrain_transfer/data_manifest'/n for n in ('A_val.csv','B_external_train.csv','data_lock.json'))
paths.extend(ROOT/x for x in ('scripts/evaluate.py','scripts/property_proxy.py','repositories/SLICES/data/mp20/train.csv'))
paths += [E/'baseline_eform_seed42/vocab.json',E/'P28_fudge_mbr/data/proxy_P0_receipt.json']
paths += sorted((here/'.runtime/models').glob('*.pth'))
assets = [(digest(it),it) for it in paths]
assert assets[0][0]==A_SHA and assets[1][0]==D_SHA
with (here/'manifests/external_assets_post_run.sha256').open('w') as out:
    for sha,asset in assets:
        print(sha,asset,sep='  ',file=out)
