"""Read-only first-EOS diagnosis, without replay or endpoint recomputation."""
from collections import Counter
import json
import sys

from io27 import HERE,ROOT,PLAN,tab

sys.path.insert(0,str(ROOT/"scripts"))
from evaluate import syntax


def main():
    base=HERE/"runs"/str(PLAN["pilot_seed"])
    output=[]
    for arm in PLAN["arms"]:
        for dec in PLAN["decoders"]:
            c=Counter()
            for path in sorted((base/arm/"generation").glob(f"{dec}_*.jsonl")):
                for line in path.read_text().splitlines():
                    r=json.loads(line)
                    c["requests"]+=1
                    c["eos_seen"]+=r["first_eos"] is not None
                    c["native_envelope"]+=r["valid_envelope"]
                    pub=syntax(r["slices"])
                    first=r["first_eos"] is not None and syntax(r["slices_first_eos"])
                    c["frozen_raw_body_syntax"]+=pub
                    c["first_eos_prefix_syntax"]+=first
                    c["first_eos_syntax_only"]+=first and not pub
                    c["after_first_eos_nonpad"]+=r["first_eos"] is not None and not r["valid_envelope"]
            assert c["requests"]==len(PLAN["sampling_plan"])*PLAN["sampling_batch"]
            output.append(dict(arm=arm,decoder=dec,**dict(c)))
    tab(base/"first_eos_offline_diagnosis.csv",output)


if __name__=="__main__":
    main()
