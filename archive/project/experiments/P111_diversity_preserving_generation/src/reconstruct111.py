"""Call the verified P110 P96 runner on P111-native B2 receipts."""
import sys
import geometry110
from io111 import *
def main(stage):
    q=D/stage
    rows_=read(q/"generated.json")
    x=q/"evaluation"
    assert not x.exists()
    save(x/"work/generated.json",[r|dict(row_id=r["record_id"],terminal="NATURAL_EOS" if r["terminal"]=="EOS_FINISHED" else r["terminal"]) for r in rows_])
    save(x/"work/generation_receipt.json",dict(records=len(rows_)))
    geometry110.D=x
    geometry110.main("work")
if __name__=="__main__":main(sys.argv[1])
