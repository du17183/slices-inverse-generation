"""Run spare CPU workers without colliding with the original reconstruction affinity."""
import os
from pathlib import Path

import pipeline30

def run():
    pools={"matched":slice(0,18),"response":slice(60,78)}
    import sys
    selection=pools[sys.argv[2]]
    physical={}
    for cpu in sorted(os.sched_getaffinity(0)):
        p=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        source=tuple((p/s).read_text().strip() for s in ("physical_package_id","core_id"))
        physical.setdefault(source,cpu)
    cpus=list(physical.values())[selection]
    assert len(cpus)==18
    os.sched_setaffinity(0,cpus)
    pipeline30.choose_cpus=lambda offset,count:cpus
    from cpu81 import main
    main()


if __name__ == '__main__':
    run()
