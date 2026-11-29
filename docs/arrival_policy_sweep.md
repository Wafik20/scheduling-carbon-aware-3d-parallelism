# Four-policy sweep across the three recovered May traces

This runner compares the same workload under these policies:

| Policy | Start | Configuration |
|---|---|---|
| A | At arrival | Best feasible fixed configuration |
| B | Any feasible integer hour at or after arrival | One fixed configuration |
| C | At arrival | Hourly configuration switching allowed |
| D | Any feasible integer hour at or after arrival | Hourly configuration switching allowed |

Every policy in one comparison shares the same arrival, token target, hardware,
configuration menu and **absolute deadline**. The deadline is arrival plus the
workload's original time budget. A start delay consumes that budget; it never
moves the deadline. After starting, training is continuous: no pause action.
Allowing a delay or switch does not require one.

## Scope

The default plan covers all nine measured model/size menus and every hourly
arrival in the three **recovered May 2024** traces:

- `us-west-1`
- `us-west-2`
- `us-east-2` (not `us-east-1`)

Each trace has 744 hours, so the target is **9 × 3 × 744 = 20,088 comparisons**.
Traces repeat cyclically, including when a job extends across several cycles.
Do not substitute the suspect top-level regional CSVs: those are byte-identical
artifacts, not three distinct regional measurements. Historical recovery is
verified; external grid-zone provenance remains unverified.

The nine menus are GPT-2, GPT-2 Medium, GPT-2 Large; Pythia-410M, Pythia-1.4B,
Pythia-2.8B; and Llama-1B, Llama-2B, Llama-3B. Tokens, deadlines, measured profiles,
all configuration actions, eight-GPU hardware, global batch, sequence length,
and token quantum are taken from the existing workload manifest. They are not
retuned for a different region or arrival.

## Accounting and interpretation

This is a stationary, perfect-forecast, zero-overhead counterfactual, not a new
GPU training run. It uses measured GPU power and throughput. No GPUs are
allocated while waiting; job-attributed GPU waiting energy is zero. Host,
network and cooling energy are excluded. Switching/startup/warmup/save costs
are zero, matching the audited experiment. No PUE multiplier is introduced.

A and B enumerate the exact fixed-policy choices. C and D use a discretized
hourly search and exact replay, with feasible fixed policies retained as
candidates. Exact replay verifies completion and deadline feasibility, not
necessarily global optimality. A zero gain is certified only with a valid lower
bound; unresolved zero gains must not be described as proof of no opportunity.

Report per-policy arrival, absolute start, absolute deadline, absolute finish,
switch count, emissions, and `100*(A-policy)/A` savings. Additional switching
benefit is **`100*(B-D)/B`**. Interaction is
**`100*((B-D)-(A-C))/A`**, with the common A denominator. Waiting counts toward
completion time, not toward training time.

## Prepare and launch

Run from the repository root. The runner is CPU-only; it does not allocate GPUs
or submit a cluster job. Run the execution command inside a suitable CPU
allocation with at least four CPUs and 24 GiB RAM. The memory budget is an
admission estimate, not a measured peak-memory guarantee.

First inspect the plan (no optimizer or schedule replay):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python scripts/sweep_arrival_policies.py \
  --regions us-west-1 us-west-2 us-east-2 \
  --arrivals 0:744 \
  --workers 4 --memory-budget-gib 24 \
  --reuse-from runs/arrival_policies \
  --out runs/arrival_policies_three_regions
```

Then, **only when ready to start**, add `--execute`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python -u scripts/sweep_arrival_policies.py \
  --regions us-west-1 us-west-2 us-east-2 \
  --arrivals 0:744 \
  --workers 4 --memory-budget-gib 24 \
  --reuse-from runs/arrival_policies \
  --out runs/arrival_policies_three_regions \
  --execute
```

Omitting `--models` selects all nine. `--arrivals` accepts comma-separated hours
and half-open ranges, for example `0,12` or `0:744`. The default is every hourly
arrival; no arbitrary 12-hour shift window limits B or D. Each start must still
leave enough time to complete the workload before its original deadline.

For a deliberately small check, use a **separate output directory**, such as:

```bash
.venv/bin/python scripts/sweep_arrival_policies.py \
  --models pythia_410m --regions us-west-1 --arrivals 0,12 \
  --out runs/arrival_policies_pythia_check --execute
```

## Reuse, interruptions and outputs

Repeat the same execution command to resume. Completed per-comparison JSON
checkpoints are atomic. Native resume requires matching input bytes, code and
policy/accounting settings, plus content hashes and exact replay validation.
Changing an input or implementation requires a new output directory rather than
silently mixing results. Original historical files are read-only.

The earlier broad sweep has **8,863 candidate rows** matching this narrower
three-trace scope: 6,696 GPT-2-family rows and 2,167 Llama-1B rows. A plan lists
candidates, not validated reused rows. During execution, reuse checks the old
manifest and result hashes, exact schedules, workload identity, and fixed-policy
optima. It rebuilds percentages and lower bounds rather than trusting old
A-relative switching percentages or certificate labels. A rejected historical
candidate is recomputed and the rejection reason is recorded. A/C-only caches
are not silently promoted into complete four-policy comparisons.

The other **11,225 rows** have no candidate in this historical sweep. This is
not a runtime estimate: large-model D searches can require many fixed-start
DP searches. Safe lower bounds prune only starts that cannot improve the best
feasible schedule. No deadline, workload, start range or token quantum is
silently reduced to accelerate the run.

Output files include the input/code manifest, plan, atomic `results/*.json`,
wide `rows.csv`, long `policy_rows.csv`, and completion status. CSV exports
cover the selection of the completed invocation; individual checkpoints retain
previous selections. A stopped run may have checkpoints without a final CSV;
resume the command to finish and regenerate exports. Do not mistake a partial
CSV or a plan's candidate count for complete validated coverage.

The long policy table contains one row per A/B/C/D policy, with absolute times,
switch count, grams/kilograms CO2 and percent saved against the same arrival's A.
The wide comparison table additionally contains B-relative switching benefit,
A-relative interaction, bounds and certification status.

## Setup validation

The prepared four-worker plan contains 20,088 target rows and 8,863 historical
candidates, with an estimated 10.46 GiB memory requirement. The requested 24 GiB
budget leaves headroom. Preparation created no policy-result checkpoints in
`runs/arrival_policies_three_regions`; the full sweep was not started.

Validation included small exhaustive synthetic cases, cyclic wrapping, deadline
slack, cache invalidation, corrected denominators, and exact replay. The main
Pythia-410M arrival-0/deadline-37 regression retains all four costs at
5316.375487 g and certified zero switching gain. A one-row GPT-2 integration
check successfully reused a historical result and then resumed its native
checkpoint. Those checks use separate setup/test outputs, not the full run.

The fast shared lower-bound calculation can be weaker than the independent
terminal-by-terminal audit. It regenerates conservative certification statuses
rather than blindly preserving old labels; a weaker status does not imply
changed replay emissions. The audit's stronger arrival-12 certificate remains
valid for that separately checked example.

Full local test suite: **405 passed in 75.09s (0:01:15)**.
