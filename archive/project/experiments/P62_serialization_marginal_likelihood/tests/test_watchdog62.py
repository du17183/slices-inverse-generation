import time
from watch62 import Workers


def start():
    return None


def process(x):
    if x=='hang':
        time.sleep(20)
    return x


def test_isolated_timeout_keeps_next_job():
    pool=Workers([None],start,(),process,.4,boot_limit=12)
    result=[]
    try:
        pool.send('hang')
        pool.send('done')
        deadline=time.monotonic()+12
        while len(result)<2 and time.monotonic()<deadline:
            result.extend(pool.tick())
    finally:
        pool.close()
    assert [x[0] for x in result]==['hang','done']
    assert [x[1] for x in result]==['WATCHDOG_TIMEOUT','RESULT']
    assert result[0][-1]!=result[1][-1]
