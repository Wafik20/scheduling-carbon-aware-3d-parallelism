"""CPU-only checks of the environment passed from the container to torchrun."""
import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "short_carbon_experiment", Path(__file__).resolve().parents[1] / "scripts/short_carbon_experiment.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_worker_restores_profile_transport_and_records_effective_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_NODEID", "1")
    monkeypatch.setenv("NCCL_IB_HCA", "stale_adapter")
    monkeypatch.setenv("APPTAINERENV_NCCL_IB_HCA", "stale_adapter")
    monkeypatch.setenv("NCCL_NET", "Socket")
    monkeypatch.setenv("NCCL_NET_PLUGIN", "spcx")
    for key in launcher.TRANSPORT:
        monkeypatch.setenv(key, launcher.os.environ.get(key, ""))
    launcher.configure_worker_transport(tmp_path / "manifest.json")
    effective = json.loads((tmp_path / "transport-node1.json").read_text())
    assert "NCCL_IB_HCA" not in effective["environment"]
    assert "APPTAINERENV_NCCL_IB_HCA" not in launcher.os.environ
    for key, value in launcher.TRANSPORT.items():
        assert effective["environment"][key] == value
        assert launcher.os.environ[key] == value
    assert effective["node_rank"] == "1"
