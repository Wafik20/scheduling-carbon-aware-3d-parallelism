# Short native carbon experiment: launch and acceptance

## Frozen candidate and limits

Selected profile: `pythia_1_4b_4gpu_2nodes_A100-PCIE-40GB`, two nodes × two
A100-PCIE-40GB GPUs. Both full arms consume **222,707,712 tokens = 13,593
updates**, global batch 16, sequence 1024, with a 10,800-second scientific deadline.

| Arm | Schedule (TP/PP/DP/MBS) |
|---|---|
| Fixed | 1/2/2/2 throughout |
| Dynamic | 4/1/1/2, then 1/4/1/2 at the first committed-step boundary at/after 3,600 s |
| Validation | Same dynamic layouts; 2,048 updates, switch at 600 s, deadline 3,600 s |

Schedule time is native-entry elapsed time, including initialization. Native order
is `tp-cp-ep-dp-pp` (profile `tp-dp-pp`, CP=EP=1). No delayed start, pauses,
hour compression or GPU-count changes are allowed.

`configs/short_carbon_common.args` fixes 24 layers, hidden 2048, FFN 8192,
16 heads, RoPE fraction 0.25/base 10000, untied embeddings, padded vocabulary
50304, BF16, local transformer, Adam and seed 1234. Shared cosine LR decay is
13,593 updates with 136 warmup updates. Preserve its fusion controls, explicit
no-persist-layer-norm, FP32 attention softmax and disabled gradient accumulation
fusion. The native CLI option is `--norm-epsilon 0.00001`, not
`--layernorm-epsilon`. Both arms use fresh native indexed GPT2-tokenized data at
`/workspace/project/data/native_indexed/dclm_text_document` (host
`data/native_indexed/`), not mock data. Indexed-data checking source is
`scripts/validate_native_indexed_data.py`. The fixture contains 1,005 real web-text
documents and 1,221,977 tokens including EOD, copied from the existing local DCLM
unit-test corpus. Repository downloader provenance points to NVIDIA Megatron-LM's
v2.5 `datasets.zip` release; this is not a fresh remote-archive verification.
`data/native_indexed/provenance.json` and `validation.json` retain source/byte hashes
and all-document native token-ID, EOD and decoded-text equality checks. Original
source/WARC metadata is retained. No dataset-specific or source-page license was
verified: do not claim public-domain status or redistribution clearance. The old
numeric-text test fixture was not used. Historical command evidence retains old
paths; use the current prefix and validator location above when reproducing it.

This is profile geometry, **not pretrained Pythia reproduction**. The small demo
corpus is repeatedly sampled; no large-data or convergence claim follows. Same
seeds do not establish identical initial tensors across layouts. Full runs require
`ACK_UNMATCHED_INITIAL_WEIGHTS=1`; acknowledgement is not proof of equality.
Only local-transformer, indexed-data, fresh-start training is supported here.

## Operator commands

Run from the repository root. These are manual commands, not evidence of success.

```sh
# JSON/argument checks only: no training imports, containers or Slurm calls.
.venv/bin/python scripts/short_carbon_experiment.py pair --check
.venv/bin/python scripts/short_carbon_experiment.py validation --check

# First require successful native steps before and after the handoff.
sbatch --time=01:15:00 --nodelist=gpu-n[40-41] scripts/short_carbon_experiment.sbatch validation

# Only after inspecting validation, power coverage, weights limitation and timing:
ACK_UNMATCHED_INITIAL_WEIGHTS=1 sbatch scripts/short_carbon_experiment.sbatch pair

# Optional standalone diagnostics; these are NOT an allocation-paired comparison.
ACK_UNMATCHED_INITIAL_WEIGHTS=1 sbatch --time=03:15:00 scripts/short_carbon_experiment.sbatch fixed
ACK_UNMATCHED_INITIAL_WEIGHTS=1 sbatch --time=03:15:00 scripts/short_carbon_experiment.sbatch dynamic
```

`pair` runs consecutively in one allocation to retain nodes/GPUs. Its default cap
is 6h30 (maximum 26 requested GPU-hours, excluding validation), not a completion
prediction or exact billing estimate. No exclusive node request is made; shared
nodes can add noise. Verify matching GPU UUID sets and A100-PCIE-40GB models.
Validation's shorter budget/switch are diagnostic assumptions: require committed
steps on both sides, finite loss and complete power logs. It does **not** measure
the fixed layout's throughput. Reject large native/profile timing differences
before accepting the planning estimate.

The launcher defaults to the external Megatron fork, NeMo 26.08 SIF and tokenizer
files configured via `MEGATRON_DIR`, `CONTAINER`, `TOKENIZER_DIR`. Verify those
paths and dataset availability on the target system. `worker --check` is rejected.

## Parser and transport evidence

Job 4842619 rejected the old epsilon spelling. After correction,
`scripts/check_short_carbon_native_parser.py` passed actual strict native parsing
and semantic validation for fixed/dynamic/validation (13,593/13,593/2,048 updates).
`runs/short_carbon_parser_check/command_pass.txt` preserves the exact CPU-container
command; `parser_pass.log`, `results.json` and `source_sha256.json` preserve results
and provenance. This used the actual SIF and parser without GPU training; only
the hardware-query boundary assumed A100 architecture major 8. It establishes no
distributed-runtime, memory, transport, numerical or performance acceptance.

Job 4842629 failed before training on gpu-n33/n34: `NET/IB : No device found`,
then `Failed to initialize NET plugin IB`. An earlier standalone probe on those
nodes failed similarly; stale filters are not an established cause. Logs cannot
distinguish absent/inactive devices from access/driver problems, nor establish
that these nodes are permanently IB-less. Optional libnccl-env.so/IPv6 warnings
were not the fatal cause. The successful selected profile job 4584856 used
gpu-n40/n41, mlx5_0 and `Using network IB`, with actual NCCL 2.30.7+cuda13.3.

The batch script therefore pins gpu-n[40-41]. **Assumption:** that previously
successful pair still has working IB; static checks cannot prove it. Each Slurm
task must raise soft memlock to unlimited before Apptainer or abort. The launcher
preserves built-in IB: `NCCL_NET=IB`, `NCCL_NET_PLUGIN=none`, `NCCL_IB_DISABLE=0`,
`NCCL_COLLNET_ENABLE=0`, `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=INIT,NET`.
`none` disables external plugins, not built-in IB. Host and container workers clear
stale `NCCL_IB_HCA`/Apptainer overrides. There is no TCP fallback. Per-arm
`transport.json` and per-node `transport-nodeN.json` record effective settings
and visible IB/verbs devices. Require selected adapters and `Using network IB`
in the next validation, then successful steps and handoff. Pinning can increase
queue time. Native one-task-per-node/two-worker placement differs from profiling's
one-task-per-GPU layout; transport parity is not performance calibration.

## Why this candidate; planning uncertainty

The saved search contains 24 source-separated menus/455 measured actions; primary
evidence is 15 60-second menus/442 actions across four/eight GPUs and nine model
labels. No successful measured one-GPU or 16-GPU menu was available. The bounded
search enumerated ordered one-switch pairs at integer-hour triggers and all
eligible fixed actions, not a global multi-switch optimum. All 16 selected-menu
fixed actions were compared; the baseline is profile-selected minimum carbon,
not an experimentally established optimum. Measure close contenders if noise
could change the ranking.

Nominal predictions: fixed 298.091 g vs dynamic 269.965 g (9.44% saving),
2.004 h vs 2.695 h, 18.80 paired GPU-hours. These are **not measured savings**.
Planning charges 120 s startup per arm and 120 s per switch at maximum measured
aggregate menu GPU power. Stress uses 300 s startup, 90% throughput and
`max(300, 30 + 28*P/0.2e9)` seconds per switch (P approximated from model label;
selected model floors to 300 s). This assumes 14 bytes/parameter, write plus read,
0.2 GB/s aggregate I/O and a 30 s non-I/O allowance; none is a measured bound.
Combined stress plus 30 s terminal energy predicts 7.23% saving and 2.966 h dynamic
completion. Maximum measured training draw is not a hardware power bound.

Tiny native fixtures measured roughly 4–7 s transitions, not full-model latency;
old checkpoint I/O is not a filesystem benchmark. Retained evidence is under
`runs/native_validation_history/`. Profile zero checkpoint timings mean unmeasured,
not free. The selected initial TP4 warmup did not converge in 60 s. Profiles used
mock data/NullTokenizer and automatic TP-dependent vocabulary padding; indexed
data, fixed padding 50304, logging and current software can change throughput.
A 10% slowdown scenario is not a confidence interval.

CPU reproduction (does not submit jobs):

```sh
.venv/bin/python scripts/search_short_carbon.py --out runs/short_carbon_search_reproduction
.venv/bin/python scripts/audit_short_carbon.py
.venv/bin/python -m pytest tests/test_short_carbon_search.py tests/test_native_carbon_run_check.py -q
```

Saved candidates, complete fixed rankings, inventory, sensitivity and input hashes
are under `runs/short_carbon_search/`; `independent_audit.json` records scalar
hour-boundary replay. Preserve these and use a fresh directory for new searches.

## Trace clock and complete energy accounting

Use recovered us-west-1 row 61 (CSV label 2024-05-03 13:00); its next three hourly
intensities are 245, 140, 90 gCO2/kWh. Both attempts map native elapsed zero to
this same historical row regardless of physical launch time. Use real seconds,
no month wrapping. This deliberately favorable historical arrival is not typical
savings evidence. Recovered regional grid-zone provenance and physical timezone
are unverified. The historical generator constructed UTC request boundaries but
wrote returned wall-clock fields without converting offsets to UTC, discarding
the offset. Do not infer UTC or local time from region names. Use trace-index time:
row i covers `[i, i+1)` hours, with trace day/hour `i//24`, `i%24`; apply no timezone
shift. Use the distinct recovered May arrays in `data/recovered_workshop_may2024/`,
not the suspect byte-identical annual regional files.

The existing `scripts/run_with_power.sh` sidecar starts and confirms readiness on
every allocated node before native/container startup, with default
`POWER_INTERVAL=0.5` s and allocated GPU count. Preserve per-node CSVs, UUID maps,
readiness/shutdown logs; do not add a duplicate in-process sampler. Account for
startup, all allocated GPUs, checkpoint save/load, reconstruction, first resumed
updates and shutdown. Sampler startup/cleanup margins may lack coverage.

Record UTC and monotonic launcher start/exit, native attempt origin, last commit,
terminal work and inter-node clock offsets. Primary energy spans launcher start
through exit. Join launcher/native clocks explicitly: native origin maps to row
61; earlier launcher startup uses the preceding trace interval. Never replace
actual transition times with planned ones. Report attempt-to-last-commit and
full-job duration separately. A killed process with no exit is not completed.
Schedule end does not enforce a deadline; the launcher rejects late completion.

Integrate each node's allocated-GPU `total_power_W` with piecewise-linear power
interpolation, splitting at hourly, piecewise-constant trace boundaries. Sum
nodes, not duplicated rank reports:

- GPU kWh = sum integral `P_W(t) dt / 3,600,000`.
- Estimated gCO2 = sum integral `P_W(t) * CI(t) dt / 3,600,000`.
- Saving % = `100 * (fixed_gCO2 - dynamic_gCO2) / fixed_gCO2`.

Reject primary accounting for wrong GPU ownership/count, unbracketed endpoints,
non-monotone timestamps, failed samplers or NaNs/gaps preventing complete coverage.
Flag gaps over twice the sampling interval (1 s at default); report missing
duration/uncertainty, never zero-fill. Validate integration with constant-power
and trace-boundary fixtures. The wrapper collects samples but does not itself
supply an authoritative clock join or complete carbon integration. Those remain
required before a measured claim. NVML measures GPU board power; carbon is a
historical counterfactual estimate, excluding CPU, storage, network, cooling/PUE.

## Reproducibility and acceptance checklist

Artifacts go under `runs/short_carbon_experiment/job_JOBID/`. Freeze source/container
hashes (including dirty changes), dataset/tokenizer bytes and split, cache policy,
model/optimizer/LR/dtype/fusion settings, seeds/sample order, logging/evaluation/save
policy, resources/topology/network, trace hash/origin and deadline. The launcher
manifest records input/source hashes, schedules, args, resource counts, targets
and the initial-weight limitation; verify any additional provenance separately.
Use fresh separate output/cache/checkpoint directories with matched cache preparation,
never one arm's trained weights for the other. Prefer exclusive allocations and
randomized order across repeated pairs; the current nonexclusive pair alone does
not establish noise bounds.

Require exact matching consumed tokens/samples, no missing/duplicate committed
progress, finite loss, matching settings, successful exit and **both token and
full-job completion by the deadline**. Report skipped updates and loss curves;
finite losses do not prove convergence equivalence. No terminal user checkpoint
is requested, but actual shutdown and switch I/O still count. Report each realized
tuple, actual boundary, max-rank switch/ready latency and first resumed-step time.
Publish per-arm updates/tokens, durations/deadlines, GPU kWh, estimated gCO2,
coverage, overhead, baseline ranking and raw provenance. Report failures' energy,
negative savings and deadline misses; a miss is not a saving.

The result validator checks rank count, batch/sequence counters and scheduled
handoffs; it is not scientific acceptance. Static checks, parser acceptance and
validation alone prove neither equal initial weights nor measured carbon improvement.
This consolidation changes documentation only, not experiment constants.
