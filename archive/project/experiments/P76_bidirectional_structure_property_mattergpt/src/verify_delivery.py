from pathlib import Path
import csv
import json
import re

out=Path(__file__).resolve().parents[1]
required=['historical_mechanism_audit','related_work_and_adaptation','data_and_label_audit','independent_evaluator',
          'same_composition_property_test','A_admission_decision','model_and_training_protocol','leakage_and_regression_tests',
          'training_results','inverse_generation_results','condition_response_and_representation','final_decision']
assert all((out/'reports'/f'P76_{p}.md').stat().st_size>0 for p in required)
assert (out/'reports'/'P76_experiment_summary.csv').stat().st_size>0
logs=(out/'logs'/'CPU_contract_tests.log').read_text()
assert "Ran 16 tests" in logs and logs.rstrip().endswith("OK")
with (out/'evaluators'/'alignn_rows.jsonl').open() as f:
    rows=[json.loads(l) for l in f]
assert len(rows)==len({r['cif_sha'] for r in rows})==2978
assert all(isinstance(r[k],float) and r[k+'_error'] is None for k in ("ALIGNN_eform","ALIGNN_gap") for r in rows)
assert not json.loads((out/'evaluators'/'alignn_timing.json').read_text())['cuda_initialized']
with (out/'training'/'run_status.csv').open() as f:
    assert sum(int(r['updates_done']) for r in csv.DictReader(f))==0
with (out/'generation'/'run_status.csv').open() as f:
    assert sum(int(r['new_requests']) for r in csv.DictReader(f))==0
for path in [out/'README.md',*sorted((out/'reports').glob('*.md'))]:
    for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if '://' in link:
            continue
        artifact=path.parent/re.sub(r':\d+$','',link)
        if not artifact.exists() and artifact.name!='SHA256SUMS':
            raise ValueError((path.name,link))
print("13 required reports, 16 tests, 2978 same-CIF pairs and zero GPU/training/generation PASS")
