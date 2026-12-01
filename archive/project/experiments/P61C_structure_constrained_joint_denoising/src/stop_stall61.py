"""Release only the P61-C process group after its isolated 90-s backend overrun."""
import os
from pathlib import Path
import signal
import socket
import time

from common61 import H,dump,load


def main():
    assert socket.gethostname().split('.')[0]=='compute-2'
    assert not (H/'metrics/main_receipt.json').exists()
    assert not (H/'metrics/main_lease.tsv').exists()
    assert not (H/'metrics/technical_stop.json').exists()
    progress=load('metrics/main_progress.json')
    assert progress['blocks']==23 and set(progress['counts'].values())=={460}
    assert all(not item['open'] for arm in progress['budget'].values() for item in arm.values())
    model=2044700
    worker=2046664
    folder=Path('/proc')
    parent=int((folder/str(model)/'stat').read_text().rsplit(')',1)[1].split()[1])
    assert b'src/run61.py\0main\0' in (folder/str(model)/'cmdline').read_bytes()
    assert b'2440s\0python\0-B\0-u\0src/run61.py\0main\0' in (folder/str(parent)/'cmdline').read_bytes()
    group=os.getpgid(model)
    assert group==parent and os.getpgid(worker)==group
    busy=H/'reconstruction/main/A0_023/worker_logs/0465.log'
    links=[]
    for entry in (folder/str(worker)/'fd').iterdir():
        try:
            links.append(entry.readlink())
        except FileNotFoundError:
            pass
    assert busy in links
    elapsed=time.time()-busy.stat().st_mtime
    assert elapsed>300
    members={}
    for entry in folder.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            st=(entry/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError,ProcessLookupError):
            continue
        if int(st[2])==group:
            members[int(entry.name)]=int(st[1])
    assert all(i in (parent,model) or pp==model for i,pp in members.items())
    assert model in members and worker in members and parent in members
    dump('metrics/technical_stop.json',dict(status='INCOMPLETE_FIXED_N',planned=500,completed=460,
         generated=480,uncommitted_block=23,undispatched_block=24,stalled_sample='main:A0:0465',
         backend_sample_alarm_s=90,wall_since_open_s=elapsed,worker_pid=worker,model_pid=model,
         stop_group=group,group_members=members,online_budgets_complete=True,signal='SIGTERM'))
    os.killpg(group,signal.SIGTERM)


if __name__=='__main__':
    main()
