"""Use the verified compiled NequIP assets directly, bypassing cache locks."""
from pathlib import Path
import os

from reconstruct62 import cache


def configure():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cache()
    for kind in ('S','L'):
        artifact=Path(os.environ['SLICES_MODEL_CACHE'])/f'NequIP-OAM-{kind}-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth'
        assert artifact.is_file()
        os.environ[f'SLICES_NEQUIP_MODEL_{kind}']=str(artifact)
