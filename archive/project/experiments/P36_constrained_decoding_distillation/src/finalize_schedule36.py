"""Verify that the schedule prepared by the worker matches the frozen conditioning rule."""
from common36 import DATA,read
from labels36 import schedule


def main():
    path=DATA/"training_schedule_lock.json"
    if path.exists():
        prior=read(path)
        if prior["scheme"]=="system × integer-eV Eform bin" or (
                prior["scheme"]=="system only" and any(
                    r["scheme"]=="system × integer-eV Eform bin" for r in prior["attempts"])):
            print("Existing schedule obeys the fixed conditioning rule.")
            return
        path.rename(DATA/"draft_schedule_quartile_rule_not_used.json")
        (DATA/"schedules.json").rename(DATA/"draft_schedules_quartile_rule_not_used.json")
    prior_error=DATA/"schedule_failure.json"
    if prior_error.exists():
        prior_error.rename(DATA/"draft_schedule_failure_not_used.json")
    schedule(read(DATA/"teacher_candidate_manifest.json"), read(DATA/"teacher_data_receipt.json"))


if __name__=="__main__":
    main()
