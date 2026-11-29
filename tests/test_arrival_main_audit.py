"""Recompute the small main audit; do not trust a pre-existing output JSON."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("audit_arrival_main", ROOT / "scripts/audit_arrival_main.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.skipif(
    not (ROOT / "runs/arrival_policies_checks/regression.json").exists()
    or not (ROOT / "runs/arrival_policies_checks/workloads.json").exists()
    or not (ROOT / "runs/measured_models_corrected_west1/pythia_410m/strategy_profile.csv").exists(),
    reason="Historical run artifacts are not included in a clean clone",
)
def test_main_and_separate_arrival_replay(tmp_path, monkeypatch):
    out = tmp_path / "main.json"
    monkeypatch.setattr(audit, "OUT", out)
    audit.main()
    report = json.loads(out.read_text())
    main, example = report["cases"]
    assert (main["arrival_h"], main["deadline_absolute_h"]) == (0, 37)
    assert (example["arrival_h"], example["deadline_absolute_h"]) == (12, 49)
    for policy in main["policies"].values():
        assert policy["carbon_g"] == pytest.approx(5316.375487243351, abs=1e-7)
        assert policy["delay_h"] == policy["switches"] == 0
        assert policy["certified_optimal_within_tolerance"]
    assert example["effects"]["switching"]["percent_of_A"] == pytest.approx(6.195791183776696)
    a, b, c, d = (example["policies"][key]["carbon_g"] for key in "ABCD")
    assert example["effects"]["switching_after_shifting"]["percent_of_B"] == pytest.approx(100 * (b-d) / b)
    assert example["policies"]["D"]["saved_vs_A_pct"] == pytest.approx(100 * (a-d) / a)
    assert example["policies"]["C"]["gap_g"] > 18
    assert example["policies"]["D"]["certified_optimal_within_tolerance"]
    for case in report["cases"]:
        assert len(case["delay_bounds"]) == 9
        for policy in case["policies"].values():
            assert policy["finish_absolute_h"] <= case["deadline_absolute_h"]
            assert policy["tokens_completed"] == pytest.approx(report["workload"]["tokens"])
