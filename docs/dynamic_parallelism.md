# Dynamic parallelism: architecture and evidence

## Current execution path

This repository owns profiling, carbon-aware schedule selection, configuration,
launchers and power collection. The current experiment uses
`scripts/short_carbon_experiment.sbatch` and `configs/short_carbon_*`.
See [the launch guide](short_carbon_launch.md) for commands and acceptance checks.
Simulator predictions and profiles are not native training results.

Training and switching belong to the **external modified Megatron-LM fork**,
normally `../Megatron-LM` (site path `/vast/cs2731_2026f/wat29/Megatron-LM`).
Its `scheduled_pretrain_gpt.py`, `megatron/training/scheduled_training.py`,
time-schedule support and checkpoint helpers are required. Stock Megatron is not
interchangeable. Native `pretrain`/`train` own training and committed progress;
the controller requests bounded returns and re-enters native training after
switching. Tested working-tree hashes, not HEAD alone, identify provenance.

The current mechanism is **synchronous native disk checkpoint switching**:
save, release the old configuration, rebuild groups/model/optimizer, load full
state, validate and resume. Workers, allocation and WORLD remain fixed. Native
rank `order` changes logical membership, not physical GPU placement. Ownership
changes use `torch_dist` with fully reshardable distributed-optimizer state;
the default DP-only format cannot serve TP/PP changes. CPU staging and shared
storage are part of this path. MBS-only changes update microbatch calculation
and iterators without checkpoint I/O; identical configurations need no rebuild.

## Schedule and progress

Entries contain `start_s`, `end_s`, `tp`, `dp`, `pp`, `order` and
`micro_batch_size`. Intervals are contiguous from zero and end-exclusive.
Require `TP * DP * PP == world_size`, model divisibility and integral
`global_batch_size / (DP * micro_batch_size)`.

Rank zero selects the current interval at committed step boundaries. The clock
includes initialization and switching. Expired entries are skipped; selection is
rechecked after rebuilding. Time is never reset or deadlines shifted. After
schedule end the final layout remains until the exact token objective, which
must divide by fixed global batch × sequence length. Attempted, successful and
skipped updates are distinct from consumed samples. Schedule end is not a hard
deadline; experiment validation must reject late completion.

## Runtime limits

- The bounded path is fresh-start local-transformer BF16 GPT with ordinary
  distributed AdamW and real indexed single-sampler data. The validated demo used
  workers 0, evaluation iterations 0, log interval 1 and empty callbacks. Broader
  features such as MoE, CP/VPP, quantization, graphs, offload, overlap and reruns
  are not established by ordinary native support.
- Ownership-changing switches require initialized Adam state. Lazy-state support
  is not established; a dummy update is not an acceptable workaround.
- Full optimizer export/load can gather or replicate canonical state on hosts.
  Low-memory or arbitrary near-capacity switching is not guaranteed. Snapshots
  require shared storage and are not a validated durable recovery interface.
- Failure must not resume partial state. Automatic rollback/fallback and bounded
  whole-allocation failure containment are not accepted capabilities.
- Changed ownership does not guarantee identical RNG streams. Equal seeds across
  initial layouts do not prove equal tensors. The short-carbon acknowledgement
  of unmatched initial weights does not resolve that experimental limitation.

Indexed inputs live under `data/native_indexed/`; the validator is
`scripts/validate_native_indexed_data.py`. Historical logs, source hashes and
reports are preserved locally in `runs/native_validation_history/`. Data and
history are ignored artifacts. Old recorded commands retain original paths;
use the current launch guide rather than executing provenance records unchanged.

## Validated versus unproven

The retained **two-GPU** indexed timed run completed 4,096 successful updates,
zero skips, 32,768 samples and 2,097,152 tokens (global batch 8, sequence 64).
It exercised TP1/DP2 → TP2/DP1, an MBS-only change, and reverse ownership, with
PP=1 throughout. Progress logs were contiguous and losses finite. Disk switches
took about 6.22 and 6.83 seconds to ready, excluding first resumed steps.
Separate boundary fixtures establish exact state/next-update checks for their
cases. The passing run still emitted terminal NCCL cleanup warnings.

This does not prove independently traced sample identities, full-run convergence,
larger-model/multi-node acceptance, durable recovery, complete power coverage or
carbon savings. Parser checks are not GPU acceptance. The current two-node
Pythia-1.4B experiment needs its own native validation and measurement checks.

Allocation-wide power sampling includes startup, switching and idle time. Carbon
is a historical estimate only where power and intensity observations overlap;
missing coverage must remain explicit, without trace extrapolation or repetition.
The recovered short-carbon trace has no verified physical timezone. Reconcile
native/launcher clock origins and disclose weight/performance differences before
interpreting savings.

Earlier direct incremental NCCL work in the fork has deferred-allocation,
optimizer-geometry and storage-retirement prototypes with bounded tests. It is
**not the current scheduled path**. Small tests and one forward capacity case do
not imply universal feasibility; the chosen reverse capacity ordering failed
admission. The former ban on disk/CPU staging no longer applies. Memory-backed
checkpointing, broader direct-transfer integration, full failure supervision and
convergence/carbon acceptance remain separate work, not implemented guarantees.
