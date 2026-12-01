"""Run only sealed tasks and use one shared claim for each P63 job."""
import fcntl
import os
import subprocess
import sys

from p63 import H,ARMS,TRAIN_SEEDS,read
from train63 import check_budget


def main(phase,card):
    assert os.environ['P63_CARD']==card
    if phase=='train':
        tasks={f'{s}_{a}':(f'metrics/train_{s}_{a}.json',['src/train63.py','train','--seed',str(s),'--arm',a])
            for a in ARMS[1:] for s in TRAIN_SEEDS}
    elif phase=='generate':
        subprocess.run(['sha256sum','-c','--quiet','configs/generation.sha256'],check=True)
        tasks={k:(f"runs/{v['panel']}/generation_{v['arm']}.json",['src/generate63.py',k])
               for k,v in read('manifests/generation_jobs.json').items()}
    else:
        raise ValueError(phase)
    for key,(receipt,argv) in tasks.items():
        check_budget()
        with (H/f'.runtime/{phase}_{key}.claim').open('a+') as claim:
            try:
                fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (H/receipt).exists():
                continue
            name=H/f'logs/{phase}_{key}_job.log'
            if name.exists():
                raise RuntimeError(f'Previous attempt missing a completion receipt: {name}')
            with name.open('x') as log:
                print('physical card',card,flush=True,file=log)
                try:
                    subprocess.run([sys.executable,'-B','-u',*argv],stdout=log,stderr=subprocess.STDOUT,check=True)
                except subprocess.CalledProcessError:
                    (H/'STOP').write_text(f'{phase} {key} failed on GPU {card}. Evidence: {name}\n')
                    raise
            assert (H/receipt).exists()


if __name__=='__main__':
    main(*sys.argv[1:])
