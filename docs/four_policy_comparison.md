# Four-policy comparison: Pythia-410M

## Main table: matched to Experiment II

All times below are **absolute trace hours**, not elapsed durations. Every policy
has job arrival 0 and absolute deadline 37 on the recovered May us-west-1 trace.
A delay consumes slack: starting at hour 12 would leave 25 hours, not 37.

| Policy | Arrival h | Chosen start h | Absolute deadline h | Finish h | Switches | CO2 kg | Saved vs A % |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: best feasible fixed, immediate | 0 | 0 | 37 | 28.800583 | 0 | 5.316375 | 0.000000 |
| B: shift-only, fixed | 0 | 0 | 37 | 28.800583 | 0 | 5.316375 | 0.000000 |
| C: immediate, hourly switching | 0 | 0 | 37 | 28.800583 | 0 | 5.316375 | 0.000000 |
| D: joint start and hourly switching | 0 | 0 | 37 | 28.800583 | 0 | 5.316375 | 0.000000 |

Additional switching benefit over shift-only, `100*(B-D)/B`: **0.000000%**.
Interaction, `100*((B-D)-(A-C))/A`: **0.000000%**.
A and C reproduce Experiment II at 5316.375487243 g with certified zero switching
gain. Allowing switching does not require a switch. All four select fixed action
23. B and D also choose no delay.

### Common workload and accounting

- 8,106,680,320 tokens (20 times 405,334,016 logged parameters).
- Same measured eight-GPU hardware/profile (two nodes, four NVIDIA A100-PCIE-40GB
  GPUs per node) and all 40 configuration actions; global batch 16, sequence
  length 1024. No measurements were changed.
- Profile: `runs/measured_models_corrected_west1/pythia_410m/strategy_profile.csv`.
- Trace: `data/recovered_workshop_may2024/carbon_2024_05_hourly_aws_us-west-1.csv`,
  SHA-256 `8fb0da0d267112b666d726298746f4391804ca619b3924a9a1dec279666db96e`.
  This is verified historical recovery, not independent grid-zone verification.
- Integer-hour start choices and hourly configuration decisions, continuous
  training after start, exact fractional final-hour accounting. This does not
  claim optimization over arbitrary fractional starts.
- Same idealized zero startup/warmup/switch/save costs as Experiment II;
  GPU energy only, no PUE or facility energy. Waiting has zero attributed GPU
  energy because GPUs are not allocated until start. Perfect trace knowledge.
- Saved search quantum remains 25,000,000 tokens; exact replay is not quantized.

## Separate arrival-12 example (not Experiment II)

The old **6.195791%** is `100*(A-C)/A` for arrival 12, not arrival 0.
The input row is `model=pythia_410m`, `trace_id=trace_8fb0da0d267112b6`,
`arrival_h=12`, `deadline_h=37` in `runs/arrival_policies_checks/rows.csv`
(and the identical `runs/arrival_policies_validation/rows.csv`), also preserved
in `runs/arrival_policies/regression.json` (`results[1].row`). Here the legacy
`deadline_h` field is a duration from arrival: the absolute deadline is **49**.
Legacy `completion_h` is also relative to arrival; add 12 to obtain finish time.

| Policy | Arrival h | Chosen start h | Absolute deadline h | Finish h | Switches | CO2 kg | Saved vs A % |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 12 | 12 | 49 | 45.922347 | 0 | 5.351661 | 0.000000 |
| B | 12 | 18 | 49 | 46.800583 | 0 | 4.906587 | 8.316558 |
| C | 12 | 12 | 49 | 46.411904 | 5 | 5.020083 | 6.195791 |
| D | 12 | 15 | 49 | 48.317105 | 2 | 4.672628 | 12.688272 |

Additional switching benefit over shift-only: **4.768270%** (`233.959327 g / B`).
Interaction on the common A denominator: **−1.824077%**.
The old 4.371714% was `(B-D)/A`, not `(B-D)/B`; it is a different metric,
not a changed emissions result. The 6.195791% fixed-start switching saving is
unchanged. C is a feasible incumbent with a residual lower-bound gap, not a
certified global optimum; do not present that gain as the exact optimum.
D matches its independently recomputed relaxation bound within 1e-5 g.

## Validation and reproducibility

`runs/arrival_policy_audit/main.json` contains exact simulator histories for all
eight schedules, input hashes, all feasible fixed-action/integer-delay candidates,
and independently recomputed terminal-hour relaxation bounds. The minimum bound
at arrival 0 is 5316.375487243350 g versus replay 5316.375487243351 g (difference
below the 1e-5 g certification tolerance). Starts 0 through 8 are feasible; later
integer starts cannot finish even with the fastest configuration. Thus a start
at 12 with deadline 37 is infeasible for this unchanged workload. The bounds also
rule out improvement from delayed switching in the main table.

Reproduce the small audit from the repository root:

```bash
.venv/bin/python scripts/audit_arrival_main.py
.venv/bin/python -m pytest tests/test_arrival_main_audit.py -q
```

The historical `runs/arrival_policies_checks/report.md` and
`runs/arrival_policies_validation/report.md` aggregate two arrivals, 0 and 12;
their aggregate statistics are not one four-policy comparison. Their two source
rows agree. Neither mixes policies from different arrivals. The main table above
selects only arrival 0, while the separate example selects only arrival 12.
Historical reports and emissions are preserved rather than overwritten.

## Sweep-wide within-arrival audit

The available sweep is **partial**, not a completed full sweep: 66,727 of
178,200 planned model/trace/arrival combinations (37.445%). The remaining
111,473 combinations are absent, not zero-saving observations. All 66,727
saved result JSON keys match the CSV exactly, with no duplicates or extra keys.
These rows cover GPT-2, GPT-2 Large and GPT-2 Medium (19,800 each), plus
7,327 Llama-1B rows. Pythia is not yet in this partial sweep CSV; the two
Pythia examples above come from the separate regression/check artifacts.

Independent analytic replay checked **266,908 policies and 22,827,031 hourly
ledger intervals** against the raw trace and measured profile. There were
**zero invariant failures**. Checks cover profile/trace hashes, identical
workload and hardware within each arrival, original absolute deadline,
start/delay accounting, token completion, partial final hours, switches,
fixed-action A/B, immediate A/C, emissions and all within-arrival baselines.
Maximum emission discrepancy was 2.95e-10 g; maximum token discrepancy was
3.81e-6 tokens. This validates saved schedules, not global optimality of every
sweep incumbent. No missing combinations were recomputed.

No row required an emissions, arrival, deadline, schedule, or baseline repair.
The reporting correction is in `runs/arrival_policies/rows_corrected.csv`:

- `switch_after_shift_pct` now means `100*(B-D)/B`; **793 rows change**.
- `D_switch_after_shift_ceiling_pct` is likewise B-relative; **1,966 rows change**.
- Explicit `*_A_relative` fields preserve both old A-relative measures.
- Interaction remains `100*((B-D)-(A-C))/A`; no interaction values change.
- Added absolute start, completion and deadline fields remove the legacy
  relative-time ambiguity. Original `rows.csv` and result JSON remain unchanged.

The corrected CSV is the authoritative percentage export for this audit;
older reports use their explicitly stated common-A convention and must not be
read as B-relative switching benefits. No numerical workload, hardware,
trace, search-quantum or cost constants were changed. The audit uses a 1e-5 g
certificate tolerance; it does not introduce a scheduling parameter.

Audit artifacts:

- `runs/arrival_policies/saved_results_audit.json`: every saved schedule replay,
  invariant counts, maximum discrepancies, coverage and limitations.
- `runs/arrival_policies/rows_correction_audit.json`: preserved source hash,
  changed-cell counts and coverage inventory.

Reproduce (the all-result replay reads approximately 5.45 GB):

```bash
.venv/bin/python scripts/correct_arrival_policy_rows.py
.venv/bin/python scripts/audit_arrival_saved_results.py
.venv/bin/python -m pytest tests/test_arrival_main_audit.py tests/test_arrival_sweep_audit.py -q
```

Tests requiring historical/generated artifacts skip if those files are absent
in a clean checkout. Existing local artifacts are required to reproduce this
research audit; no synthetic replacements are substituted.
