"""Read-only policy KL to the unmasked initial policy on saved K4 prefixes."""
import csv

import numpy as np
from scipy.special import log_softmax

from common37 import DATA, HERE, RUN, csv_out


def main():
    rows = []
    with (RUN / "K4/probability_manifest.csv").open(newline="") as source:
        for record in csv.DictReader(source):
            with np.load(HERE / record["file"], allow_pickle=False) as tape:
                student = log_softmax(tape["student_logits"].astype(np.float64), axis=-1)
                initial = log_softmax(tape["teacher_logits"].astype(np.float64), axis=-1)
                raw_kl = np.sum(np.exp(student) * (student - initial), axis=-1)
                assert len(raw_kl) == int(record["positions"])
                assert np.isfinite(raw_kl).all() and (raw_kl >= -1e-12).all()
                rows.append(dict(step=int(record["step"]), positions=len(raw_kl),
                                 unmasked_student_to_initial_kl=float(raw_kl.mean()),
                                 c2_teacher_forward_kl=float(tape["forward_kl"].mean())))
    csv_out(DATA / "raw_policy_kl_diagnostic.csv", rows)


if __name__ == "__main__":
    main()
