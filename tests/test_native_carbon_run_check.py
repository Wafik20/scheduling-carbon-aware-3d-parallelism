import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("native_run_check", Path(__file__).parents[1] / "scripts/validate_native_carbon_run.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture(tmp_path):
    layout = dict(tp=1, pp=1, dp=8, order="tp-cp-ep-dp-pp", micro_batch_size=1)
    schedule = [dict(start_s=0, end_s=100, **layout)]
    record = dict(token_target=16384, consumed_tokens=16384, consumed_train_samples=16,
                  counters=dict(attempted_steps=1, successful_steps=1, skipped_steps=0), transitions=[],
                  events=[dict(kind="initial_layout", layout=layout, index=0),
                          dict(kind="committed_step", iteration=1, consumed_samples=16, next_sample_start=16, skipped=False)])
    (tmp_path / "attempt_test_summary.json").write_text("[]")
    for rank in range(8):
        (tmp_path / f"attempt_test_rank_{rank}.json").write_text(json.dumps(record))
    return schedule, record


def test_complete(tmp_path):
    schedule, _ = fixture(tmp_path)
    assert MODULE.check(tmp_path, schedule, 16384)["status"] == "PASS"


def test_progress_gap(tmp_path):
    schedule, record = fixture(tmp_path)
    record["events"][-1]["next_sample_start"] = 32
    (tmp_path / "attempt_test_rank_7.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="sample counters"):
        MODULE.check(tmp_path, schedule, 16384)


def test_missing_phase(tmp_path):
    schedule, _ = fixture(tmp_path)
    schedule.append(dict(schedule[0], start_s=100, end_s=200, micro_batch_size=2))
    with pytest.raises(ValueError, match="every interval"):
        MODULE.check(tmp_path, schedule, 16384)
