"""Runner safety/selection tests; these never launch the measured sweep."""
import copy
import csv
import json
from pathlib import Path
import sys
import types

import pytest
from scripts import sweep_arrival_policies as runner


def result():
    return {"row": {"model": "tiny", "arrival_h": 0},
            "policies": {p: {"carbon_g": 1, "start_absolute_h": 0,
                              "deadline_absolute_h": 2, "finish_absolute_h": 1,
                              "switches": 0, "saved_vs_A_pct": 0} for p in "ABCD"},
            "delay_bounds": []}


def test_arrival_ranges():
    assert runner.arrivals_arg("0,2:5,3") == [0, 2, 3, 4]
    for bad in ("-1", "744", "2:2", "x"):
        with pytest.raises(Exception):
            runner.arrivals_arg(bad)


def test_hash_matches_historical_contract():
    assert runner.object_hash(["gpt2", "trace_a4f7fb2c448b7537", 606]) == "00009d73035e3e7946d57245bc8c7c38f686fa92e5c3cb91f6693e9f3f03bc7c"


def test_checkpoint_rejects_stale_corrupt_and_ac_only(tmp_path):
    key = ["tiny", "trace", 0]
    value = result()
    path = tmp_path / "result.json"
    record = {"key": key, "input_sha256": "input", "result": value,
              "result_sha256": runner.object_hash(value)}
    runner.atomic_json(path, record)
    assert runner.checked_record(path, key, "input") == record
    with pytest.raises(ValueError, match="Stale"):
        runner.checked_record(path, key, "other")
    record["result"]["row"]["arrival_h"] = 4
    runner.atomic_json(path, record)
    with pytest.raises(ValueError, match="Corrupt"):
        runner.checked_record(path, key, "input")
    del record["result"]["policies"]["B"]
    record["result_sha256"] = runner.object_hash(record["result"])
    runner.atomic_json(path, record)
    with pytest.raises(ValueError, match="Incomplete"):
        runner.checked_record(path, key, "input")
    assert not list(tmp_path.glob(".pending-*"))


@pytest.fixture
def tiny_inputs(tmp_path, monkeypatch):
    w = dict(model="tiny", tokens=3600, deadline_h=2, token_quantum=10, n_gpus=1,
             global_batch_size=1, seq_length=1, action_count=1, profile_sha256="profile")
    traces = {r: dict(trace_id=r, sha256=r, hours=744, start="2024-05-01 00:00:00", path=r)
              for r in runner.REGIONS}
    monkeypatch.setattr(runner, "load_inputs", lambda p: ([w], traces))
    monkeypatch.setattr(runner, "fingerprint", lambda ws, ts: {"semantics": runner.SEMANTICS, "workloads": ws, "traces": ts})
    return w, traces, tmp_path / "out"


def test_plan_never_imports_or_computes_core(tiny_inputs, monkeypatch):
    _, _, out = tiny_inputs
    monkeypatch.setattr(runner, "bounded_run", lambda *a: pytest.fail("plan executed optimizer"))
    monkeypatch.setattr(runner, "legacy_index", lambda *a: ({}, None))
    plan = runner.main(["--out", str(out), "--arrivals", "0:3", "--models", "tiny"])
    assert plan["target_rows"] == 9
    assert not (out / "results").exists()
    runner.main(["--out", str(out), "--arrivals", "0"])
    with pytest.raises(ValueError, match="Unknown models"):
        runner.main(["--out", str(out), "--models", "wrong"])
    snapshot = json.loads((out / "manifest.json").read_text())
    snapshot["semantics"]["version"] = "old"
    runner.atomic_json(out / "manifest.json", snapshot)
    with pytest.raises(ValueError, match="Stale output"):
        runner.main(["--out", str(out)])


def test_execute_resume_and_subset_expansion(tiny_inputs, monkeypatch):
    _, _, out = tiny_inputs
    calls = []
    def evaluate(w, trace, arrival):
        calls.append((trace, arrival))
        value = result()
        value["row"]["arrival_h"] = arrival
        return value
    core = types.SimpleNamespace(evaluate=evaluate, validate_saved_result=lambda w, t, a, r: r)
    monkeypatch.setitem(sys.modules, "scripts.arrival_policies", core)
    monkeypatch.setattr(runner, "legacy_index", lambda *a: ({}, None))
    args = ["--out", str(out), "--regions", "us-west-1", "--execute"]
    runner.main(args + ["--arrivals", "0"])
    runner.main(args + ["--arrivals", "0:2"])
    assert calls == [("us-west-1", 0), ("us-west-1", 1)]
    with (out / "rows.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with (out / "policy_rows.csv").open() as stream:
        policy_rows = list(csv.DictReader(stream))
    assert len(policy_rows) == 8
    assert {row["policy"] for row in policy_rows} == set("ABCD")
    assert all(row["region"] == "us-west-1" for row in policy_rows)
    assert all(float(row["carbon_kg"]) == 0.001 for row in policy_rows)
    assert all(float(row["saved_vs_A_pct"]) == 0 for row in policy_rows)
    status = runner.read_json(out / "status.json")
    assert status["selected_policy_rows"] == 8
    assert "invocation selection only" in status["note"]


def test_legacy_replay_required_and_original_unchanged(tmp_path, monkeypatch):
    key = ["tiny", "trace", 0]
    value = result()
    old = tmp_path / "old.json"
    runner.atomic_json(old, {"key": key, "input_sha256": "old", "result": value,
                             "result_sha256": runner.object_hash(value)})
    original = old.read_bytes()
    calls = []
    def validate(w, t, a, saved):
        calls.append("validate")
        corrected = copy.deepcopy(saved)
        corrected["row"]["corrected"] = True
        return corrected
    core = types.SimpleNamespace(evaluate=lambda *a: pytest.fail("recomputed valid legacy"), validate_saved_result=validate)
    monkeypatch.setitem(sys.modules, "scripts.arrival_policies", core)
    task = ({"model": "tiny"}, {"trace_id": "trace", "path": "trace"}, 0,
            str(tmp_path / "new"), "new", str(old), "old")
    assert runner.run_one(task) == "legacy-replayed"
    assert calls == ["validate"]
    assert old.read_bytes() == original
    saved = runner.read_json(runner.checkpoint_path(task[3], key))
    assert saved["result"]["row"]["corrected"]
    def reject(*a):
        raise ValueError("bad replay")
    core.validate_saved_result = reject
    core.evaluate = lambda *a: value
    task = (*task[:3], str(tmp_path / "rejected"), *task[4:])
    assert runner.run_one(task) == "computed"
    saved = runner.read_json(runner.checkpoint_path(task[3], key))
    assert saved["provenance"]["legacy_rejected"] == "bad replay"


def test_legacy_index_checks_metadata_without_reading_result(tmp_path):
    w = {k: 1 for k in runner.FIELDS}
    w.update(model="tiny", profile_sha256="hash")
    t = dict(trace_id="trace", sha256="tracehash", hours=744, start="2024-05-01")
    manifest = dict(experiment="arrival-policies-v1", mode="sweep", workloads=[w], traces=[t])
    runner.atomic_json(tmp_path / "manifest.json", manifest)
    key = ("tiny", "trace", 0)
    path = runner.checkpoint_path(tmp_path, key)
    path.parent.mkdir()
    path.write_text("not json: must not be read in plan")
    with (tmp_path / "rows.csv").open("w", newline="") as stream:
        fields = ["model", "trace_id", "arrival_h"] + [f"{p}_carbon_g" for p in "ABCD"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(dict(zip(fields, ["tiny", "trace", 0, 1, 1, 1, 1])))
    index, digest = runner.legacy_index(tmp_path, [w], {"west": t})
    assert index[key] == str(path)
    assert digest == runner.object_hash(manifest)
    changed = dict(w, token_quantum=2)
    assert runner.legacy_index(tmp_path, [changed], {"west": t})[0] == {}


def test_memory_limit_rejects_before_execution(tiny_inputs):
    _, _, out = tiny_inputs
    with pytest.raises(ValueError, match="memory budget"):
        runner.main(["--out", str(out), "--memory-budget-gib", "1", "--execute"])


def test_actual_input_bytes_and_fingerprints_invalidate(tmp_path):
    profile = tmp_path / "profile.csv"
    profile.write_text("throughput_tok_s,power_w\n100,20\n")
    w = {k: 1 for k in runner.FIELDS}
    w.update(model="tiny", profile=str(profile), profile_sha256=runner.file_hash(profile))
    trace_dir = tmp_path / "recovered_workshop_may2024"
    trace_dir.mkdir()
    traces = []
    for region in runner.REGIONS:
        path = trace_dir / f"carbon_2024_05_hourly_aws_{region}.csv"
        path.write_text("timestamp,carbon\n2024-05-01 00:00:00,10\n")
        digest = runner.file_hash(path)
        traces.append(dict(path=str(path), sha256=digest, hours=744,
                           trace_id="trace_"+digest[:16], start="2024-05-01 00:00:00"))
    manifest = tmp_path / "manifest.json"
    runner.atomic_json(manifest, dict(workloads=[w], traces=traces))
    ws, ts = runner.load_inputs(manifest)
    before = runner.object_hash(runner.fingerprint(ws, ts))
    profile.write_text("throughput_tok_s,power_w\n100,21\n")
    with pytest.raises(ValueError, match="Changed measured profile"):
        runner.load_inputs(manifest)
    w["profile_sha256"] = runner.file_hash(profile)
    runner.atomic_json(manifest, dict(workloads=[w], traces=traces))
    ws, ts = runner.load_inputs(manifest)
    assert runner.object_hash(runner.fingerprint(ws, ts)) != before
    Path(traces[0]["path"]).write_text("changed carbon trace")
    with pytest.raises(ValueError, match="Changed/non-May trace"):
        runner.load_inputs(manifest)


def test_resume_rebuilds_export_metadata(tmp_path, monkeypatch):
    key = ("tiny", "trace", 0)
    value = result()
    value["row"]["model"] = "wrong-old-row"
    path = runner.checkpoint_path(tmp_path, key)
    runner.atomic_json(path, dict(key=list(key), input_sha256="input", result=value,
                                 result_sha256=runner.object_hash(value)))
    core = types.SimpleNamespace(evaluate=lambda *a: pytest.fail("resume recomputed"),
                                 validate_saved_result=lambda *a: result())
    monkeypatch.setitem(sys.modules, "scripts.arrival_policies", core)
    task = ({"model": "tiny"}, {"trace_id": "trace", "path": "trace"}, 0,
            str(tmp_path), "input", None, None)
    assert runner.run_one(task) == "resumed"
    assert runner.checked_record(path, key, "input")["result"]["row"]["model"] == "tiny"
