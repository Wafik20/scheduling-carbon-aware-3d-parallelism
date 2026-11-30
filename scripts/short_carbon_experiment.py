#!/usr/bin/env python3
"""Explicit native run launcher; --check only validates inputs and never launches."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("fixed", "dynamic", "validation")
TRANSPORT = dict(NCCL_NET="IB", NCCL_NET_PLUGIN="none", NCCL_IB_DISABLE="0",
                 NCCL_COLLNET_ENABLE="0", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET")


def configure_worker_transport(manifest_path):
    # Match the profiler: clear HCA filters after container initialization, too.
    os.environ.pop("NCCL_IB_HCA", None)
    os.environ.pop("APPTAINERENV_NCCL_IB_HCA", None)
    os.environ.update(TRANSPORT)
    report = dict(hostname=os.uname().nodename, node_rank=os.environ["SLURM_NODEID"],
                  environment={key: value for key, value in sorted(os.environ.items())
                               if key.startswith("NCCL_")},
                  ib_devices=sorted(p.name for p in Path("/sys/class/infiniband").glob("*")),
                  verbs_devices=sorted(p.name for p in Path("/dev/infiniband").glob("*")))
    path = Path(manifest_path).parent / f"transport-node{report['node_rank']}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("Effective worker transport:", json.dumps(report, sort_keys=True), flush=True)

def selection():
    selected = json.loads((ROOT / "configs/short_carbon_experiment.json").read_text())
    if selected.get("status") != "selected":
        raise ValueError("Candidate not selected; launch and --check blocked")
    assert selected["n_gpus"] in (2, 4, 8, 16)
    assert selected["nodes"] * selected["gpus_per_node"] == selected["n_gpus"]
    return selected

def inputs(mode, selected):
    schedule = json.loads((ROOT / f"configs/short_carbon_{mode}.json").read_text())
    args = shlex.split((ROOT / "configs/short_carbon_common.args").read_text())
    def arg(name):
        return args[args.index("--" + name) + 1]
    batch, seq = selected["global_batch_size"], selected["seq_length"]
    assert int(arg("global-batch-size")) == batch
    assert int(arg("seq-length")) == seq
    assert arg("transformer-impl") == "local"
    assert arg("dataloader-type") == "single" and arg("num-workers") == "0"
    assert "data/native_indexed/" in arg("data-path")
    previous = 0
    assert schedule
    for entry in schedule:
        assert entry["start_s"] == previous < entry["end_s"]
        previous = entry["end_s"]
        assert sorted(entry["order"].split("-")) == ["cp", "dp", "ep", "pp", "tp"]
        assert entry["tp"] * entry["pp"] * entry["dp"] == selected["n_gpus"]
        assert batch % (entry["dp"] * entry["micro_batch_size"]) == 0
        assert int(arg("num-layers")) % entry["pp"] == 0
        assert int(arg("num-attention-heads")) % entry["tp"] == 0
        assert int(arg("hidden-size")) % entry["tp"] == 0
        assert int(arg("padded-vocab-size")) % entry["tp"] == 0
    tokens = selected["validation_tokens"] if mode == "validation" else selected["token_target"]
    assert tokens > 0 and tokens % (batch * seq) == 0
    deadline = selected["validation_deadline_s"] if mode == "validation" else selected["scientific_deadline_s"]
    assert previous == deadline
    return schedule, args

def clock():
    return {"utc": datetime.now(timezone.utc).isoformat(), "monotonic_s": time.monotonic()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*MODES, "pair", "worker"])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--manifest")
    opts = parser.parse_args()
    if opts.mode == "worker":
        if opts.check:
            parser.error("worker --check is forbidden; use fixed/dynamic/validation --check")
        configure_worker_transport(opts.manifest)
        manifest = json.loads(Path(opts.manifest).read_text())
        command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={manifest['node_count']}",
                   f"--nproc-per-node={manifest['gpus_per_node']}", "--max-restarts=0",
                   "--node-rank=" + os.environ["SLURM_NODEID"],
                   "--master-addr=" + manifest["master_addr"],
                   "--master-port=" + str(manifest["master_port"]),
                   "scheduled_pretrain_gpt.py", *manifest["native_args"]]
        print("Native command:", shlex.join(command), flush=True)
        os.execv(sys.executable, command)
    modes = ["fixed", "dynamic"] if opts.mode == "pair" else [opts.mode]
    try:
        selected = selection()
        frozen_inputs = {mode: inputs(mode, selected) for mode in modes}
    except (ValueError, AssertionError, KeyError, OSError) as exc:
        parser.error(f"Invalid selected inputs: {exc}")
    if opts.check:
        print("Static inputs valid:", ", ".join(modes), "; no native imports or launch")
        return 0
    if any(mode != "validation" for mode in modes):
        if os.environ.get("ACK_UNMATCHED_INITIAL_WEIGHTS") != "1":
            parser.error("Strict equal initial tensors NOT established. Full runs require ACK_UNMATCHED_INITIAL_WEIGHTS=1; this is not scientific equivalence.")
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True).split()
    if len(nodes) != selected["nodes"]:
        parser.error("Allocated node count differs from selected candidate")
    job = os.environ["SLURM_JOB_ID"]
    relative = Path("runs/short_carbon_experiment") / ("job_" + job)
    base = ROOT / relative
    base.mkdir(parents=True, exist_ok=False)
    megatron = Path(os.environ.get("MEGATRON_DIR", "/vast/cs2731_2026f/wat29/Megatron-LM"))
    container = Path(os.environ.get("CONTAINER", "/vast/cs2731_2026f/wat29/containers/nemo_26.08.sif"))
    tokenizer = Path(os.environ.get("TOKENIZER_DIR", "/vast/cs2731_2026f/wat29/test-cache/megatron-unit-data"))
    sources = ["scheduled_pretrain_gpt.py", "elastic_pretrain.py", "megatron/training/scheduled_training.py", "megatron/training/time_schedule.py", "megatron/training/training.py", "megatron/core/parallel_state.py"]
    hashes = {name: hashlib.sha256((megatron / name).read_bytes()).hexdigest() for name in sources}
    trace = ROOT / selected["trace_path"]
    if hashlib.sha256(trace.read_bytes()).hexdigest() != selected["trace_sha256"]:
        parser.error("Historical trace bytes changed")
    input_paths = [trace, ROOT / "configs/short_carbon_common.args",
                   ROOT / "configs/short_carbon_experiment.json",
                   *[ROOT / f"configs/short_carbon_{mode}.json" for mode in modes],
                   ROOT / "data/native_indexed/dclm_text_document.bin",
                   ROOT / "data/native_indexed/dclm_text_document.idx",
                   tokenizer / "tokenizers/megatron/gpt2-vocab.json",
                   tokenizer / "tokenizers/megatron/gpt2-merges.txt"]
    input_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    for mode in modes:
        schedule, common = frozen_inputs[mode]
        tokens = selected["validation_tokens"] if mode == "validation" else selected["token_target"]
        deadline = selected["validation_deadline_s"] if mode == "validation" else selected["scientific_deadline_s"]
        if any(hashlib.sha256(path.read_bytes()).hexdigest() != input_hashes[str(path)] for path in input_paths):
            parser.error("Shared input bytes changed after preparation")
        output = base / mode
        output.mkdir()
        coutput = Path("/workspace/project") / relative / mode
        (output / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
        native = ["--time-schedule", str(coutput / "schedule.json"), "--consumed-token-target", str(tokens),
                  "--switch-checkpoint-dir", str(coutput / "checkpoints"), "--scheduled-work-dir", str(coutput / "results"),
                  "--data-cache-path", str(coutput / "data_cache"), *common]
        # The recovered trace has no established physical timezone.
        trace_start = None
        manifest = dict(mode=mode, token_target=tokens, global_batch_size=selected["global_batch_size"], seq_length=selected["seq_length"],
                        scientific_deadline_s=deadline, n_gpus=selected["n_gpus"],
                        node_count=selected["nodes"], gpus_per_node=selected["gpus_per_node"],
                        selection=selected,
                        schedule=schedule, native_args=native, results_dir=str(output / "results"),
                        master_addr=nodes[0], master_port=int(os.environ.get("MASTER_PORT", "29500")),
                        nodes=nodes, source_sha256=hashes, input_sha256=input_hashes, container=str(container),
                        historical_arrival=selected["historical_arrival"], trace_start_timestamp=trace_start,
                        trace_origin_index=selected["trace_origin_index"],
                        trace_clock_convention="selected recovered trace index + real attempt elapsed seconds; physical timezone unverified",
                        trace_path=selected["trace_path"],
                        trace_sha256=selected["trace_sha256"],
                        initial_weight_equality="NOT ESTABLISHED; same seed is insufficient")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        env = os.environ.copy()
        env.pop("NCCL_IB_HCA", None)
        env.pop("APPTAINERENV_NCCL_IB_HCA", None)
        transport = TRANSPORT.copy()
        env.update(transport)
        env.update({"APPTAINERENV_" + key: value for key, value in transport.items()})
        (output / "transport.json").write_text(json.dumps(transport, indent=2) + "\n")
        env.update(POWER_GPUS_PER_NODE=str(selected["gpus_per_node"]), POWER_INTERVAL="0.5", POWER_OUTPUT_DIR=str(output / "power"),
                   APPTAINERENV_PYTHONPATH="/opt/Megatron-Bridge/3rdparty/Megatron-LM:/workspace/project:/workspace/project/src",
                   APPTAINERENV_PYTHONDONTWRITEBYTECODE="1")
        command = ["bash", str(ROOT / "scripts/run_with_power.sh"), "srun", "--overlap", "--exact",
                   "--export=ALL", f"--nodes={selected['nodes']}", f"--ntasks={selected['nodes']}", "--ntasks-per-node=1", f"--gpus-per-node={selected['gpus_per_node']}",
                   "--cpus-per-task=12", "--cpu-bind=none", "--gpu-bind=none", "--kill-on-bad-exit=1",
                   "bash", "-c", 'ulimit -Sl unlimited || { echo "Cannot raise soft memlock on $(hostname)" >&2; exit 1; }; exec "$@"',
                   "short-carbon-task", "apptainer", "exec", "--nv", "--bind", f"{megatron}:/opt/Megatron-Bridge/3rdparty/Megatron-LM",
                   "--bind", f"{ROOT}:/workspace/project", "--bind", f"{tokenizer}:/opt/data",
                   "--pwd", "/opt/Megatron-Bridge/3rdparty/Megatron-LM", str(container),
                   "env", "TMPDIR=/tmp", "CUDA_DEVICE_MAX_CONNECTIONS=1", "UV_PROJECT_ENVIRONMENT=/opt/venv",
                   "UV_CACHE_DIR=/workspace/project/.uv-cache", "uv", "run", "--no-sync", "python",
                   "/workspace/project/scripts/short_carbon_experiment.py", "worker", "--manifest", str(coutput / "manifest.json")]
        (output / "command.txt").write_text(shlex.join(command) + "\n")
        timing = {"launcher_start": clock()}
        (output / "launcher_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        with (output / "launcher.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        timing.update(launcher_exit=clock(), exit_code=result.returncode)
        duration = timing["launcher_exit"]["monotonic_s"] - timing["launcher_start"]["monotonic_s"]
        timing["launcher_duration_s"] = duration
        timing["launcher_within_deadline"] = duration <= deadline
        timing["deadline_scope"] = "Conservative launcher window; native deadline is not enforced. Missing exit record is not completion."
        (output / "launcher_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"{mode}: exit={result.returncode}, results={output / 'results'}", flush=True)
        if result.returncode:
            return result.returncode
        # A counter/transition check is necessary, not deadline or carbon acceptance.
        checked = subprocess.run([sys.executable, str(ROOT / "scripts/validate_native_carbon_run.py"),
                                  str(output / "results"), "--schedule", str(output / "schedule.json"),
                                  "--tokens", str(tokens), "--world-size", str(selected["n_gpus"]),
                                  "--global-batch-size", str(selected["global_batch_size"]), "--seq-length", str(selected["seq_length"])])
        if checked.returncode:
            return checked.returncode
        if duration > deadline:
            print("Full launcher window exceeded selected deadline; no carbon success claim or next paired arm", flush=True)
            return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
