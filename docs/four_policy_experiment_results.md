# Four-policy carbon-aware training experiment: methods and complete results

## Contents

- [1. Scope and completion](#1-scope-and-completion)
- [2. Policy definitions and common constraints](#2-policy-definitions-and-common-constraints)
- [3. Hardware, profiles, and workload construction](#3-hardware-profiles-and-workload-construction)
- [4. Carbon traces, arrivals, and cyclic repetition](#4-carbon-traces-arrivals-and-cyclic-repetition)
- [5. Power, energy, and overhead assumptions](#5-power-energy-and-overhead-assumptions)
- [6. Optimization, replay, and certification](#6-optimization-replay-and-certification)
- [7. Metrics, aggregation, and validation of the final exports](#7-metrics-aggregation-and-validation-of-the-final-exports)
- [8. Complete savings results](#8-complete-savings-results)
- [9. Complete mean-emissions results](#9-complete-mean-emissions-results)
- [10. Arrival-wise distribution of joint savings](#10-arrival-wise-distribution-of-joint-savings)
- [11. Mean timing and configuration changes](#11-mean-timing-and-configuration-changes)
- [12. Positive gains, certificates, and unresolved opportunity](#12-positive-gains-certificates-and-unresolved-opportunity)
- [13. Experiment II alignment and the separate arrival-12 example](#13-experiment-ii-alignment-and-the-separate-arrival-12-example)
- [14. Highest-gain cases](#14-highest-gain-cases)
- [15. Observed patterns and limits of interpretation](#15-observed-patterns-and-limits-of-interpretation)
- [16. Reproducibility and execution record](#16-reproducibility-and-execution-record)
- [17. Complete machine-readable results and field meanings](#17-complete-machine-readable-results-and-field-meanings)
- [18. Input and result integrity](#18-input-and-result-integrity)

## 1. Scope and completion

This report describes the completed `abcd-may-v2` experiment. It compares immediate fixed training, delayed fixed training, immediate hourly configuration switching, and joint delayed-start/hourly-switching scheduling. All results are simulated schedules evaluated with measured configuration throughput and GPU power; they are not new end-to-end training measurements for every schedule.

The completed sweep contains **20,088 comparisons**: nine model/size workloads × three recovered May 2024 traces × 744 hourly arrivals. Each comparison contains four policies, yielding **80,352 policy results**. Every model–trace group has all arrivals **0–743**, inclusive. There are no missing groups or missing arrivals in the final exports.

The objective is minimum job-attributed GPU CO₂ subject to completing a fixed token target before a shared absolute deadline. Energy use, elapsed time, monetary cost, and model accuracy are not optimization objectives. A lower-carbon schedule may consume more energy or train longer.

## 2. Policy definitions and common constraints

| Policy | Start | Configuration |
|---|---|---|
| A | Immediately at arrival | Best feasible fixed measured configuration |
| B | Any feasible integer-hour start at or after arrival | One fixed measured configuration |
| C | Immediately at arrival | Hourly configuration changes allowed |
| D | Any feasible integer-hour start at or after arrival | Hourly configuration changes allowed |

Within a comparison, all four policies share the model, token target, hardware, configuration menu, batch/sequence settings, trace, arrival, and absolute deadline. A delay or switch is permitted, not required. After starting, training is continuous: there is no pause/resume action. The scheduler does not migrate the job between regions, change the GPU count, or allocate resources across multiple regions.

Let arrival be `a`, workload time budget be `H`, and chosen delay be `w`. The absolute deadline is `a + H`; the chosen start is `a + w`; only `H − w` hours remain for training. A delay never moves the deadline. All feasible integer delays are eligible; there is no fixed 12-hour delay cap. Configuration decisions occur hourly after the integer-hour start. The final interval can be shorter than one hour.

Each arrival is an independent counterfactual evaluation of a single job, not one member of a concurrently scheduled workload. There is no queue, competition for GPUs, allocation failure, reservation charge, or interference from other jobs. GPUs are assumed available at the chosen start.

## 3. Hardware, profiles, and workload construction

All profiles use **eight NVIDIA A100-PCIE-40GB GPUs across two nodes, four GPUs per node**. A valid parallel configuration satisfies `TP × PP × DP = 8`. The 348 measured configuration rows across the nine workloads are retained in source order. Distinct TP/PP/DP, microbatch, placement and rank-order combinations remain distinct actions; changing placement does not change GPU count. A configuration infeasible as an entire fixed run may still be used for part of a switching schedule.

Global batch size is **16** for every workload. Sequence length is **1,024 for GPT-2 and Pythia**, and **256 for Llama**. Each workload has a fixed token target equal to **20 times its canonical logged parameter count**, not 20 times the rounded model label. This sizing rule is not a demonstrated guarantee of compute-optimal training or equal model quality. Completing the same token count is treated as equivalent work; effects of configuration changes on convergence, final accuracy and numerical behavior are not modeled.

The deadline budget is `ceil(1.25 × fastest zero-overhead fixed training hours)`. Thus parameter count, token count, throughput, training duration and absolute slack all vary across models. The family/size comparison is not a controlled parameter-count-only experiment.

| Model | Logged parameters | Tokens | Sequence length | Fastest h | Budget H (h) | Slack h | Actions | Quantum (tokens) |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 124,475,904 | 2,489,518,080 | 1024 | 6.653 | 9 | 2.347 | 38 | 5,000,000 |
| GPT-2 Medium | 354,871,296 | 7,097,425,920 | 1024 | 31.465 | 40 | 8.535 | 40 | 25,000,000 |
| GPT-2 Large | 774,090,240 | 15,481,804,800 | 1024 | 98.425 | 124 | 25.575 | 38 | 33,000,000 |
| Pythia-410M | 405,334,016 | 8,106,680,320 | 1024 | 28.801 | 37 | 8.199 | 40 | 25,000,000 |
| Pythia-1.4B | 1,414,647,808 | 28,292,956,160 | 1024 | 174.345 | 218 | 43.655 | 39 | 20,000,000 |
| Pythia-2.8B | 2,775,208,960 | 55,504,179,200 | 1024 | 586.817 | 734 | 147.183 | 38 | 12,000,000 |
| Llama-1B | 1,498,482,688 | 29,969,653,760 | 256 | 397.695 | 498 | 100.305 | 41 | 7,000,000 |
| Llama-2B | 2,583,575,040 | 51,671,500,800 | 256 | 1122.383 | 1403 | 280.617 | 36 | 3,000,000 |
| Llama-3B | 3,606,752,256 | 72,135,045,120 | 256 | 1657.047 | 2072 | 414.953 | 38 | 2,000,000 |

## 4. Carbon traces, arrivals, and cyclic repetition

The inputs are the recovered files under `data/recovered_workshop_may2024/`, labeled **us-west-1**, **us-west-2**, and **us-east-2**. No us-east-1 trace is used. Each contains 744 hourly samples beginning at `2024-05-01 00:00:00`. Calendar timestamps do not establish a timezone; all schedule times in this report are absolute hours from the trace origin unless explicitly called durations or delays.

Carbon intensity is piecewise constant within each hour. The trace repeats indefinitely: `CI(t) = CI(t mod 744)`. Jobs arriving near the end can continue into the next repetition, and long jobs can span several copies of the month. Repetitions are not independent observations of subsequent months. Absolute arrival, start, deadline and finish hours are not reduced modulo 744; only carbon lookup wraps.

The scheduler has perfect knowledge of the full future trace, including repetitions. There is no forecast error or restricted forecast horizon. The recovered files are verified historical repository data, but their external grid-zone mapping is not independently verified. Regional names identify the supplied trace files; they do not establish a geographic causal explanation for the observed differences. The suspect top-level regional files are not substituted.

| Trace label | Hours | Mean g/kWh | Population SD g/kWh | SD/mean (%) | Minimum | Maximum |
|---|---|---|---|---|---|---|
| us-west-1 | 744 | 142.728 | 64.509 | 45.197 | 55 | 315 |
| us-west-2 | 744 | 74.293 | 42.050 | 56.600 | 27 | 211 |
| us-east-2 | 744 | 387.405 | 26.071 | 6.730 | 308 | 470 |

## 5. Power, energy, and overhead assumptions

Each configuration has stationary measured throughput (tokens/second) and total GPU power (watts). Those values do not vary with training age, carbon intensity, temperature or other jobs. Measurement uncertainty, repeated-run variability, performance drift, throttling, changing network congestion, failures and retries are not modeled. Communication effects already reflected in measured throughput and GPU power are retained; network-device energy is not separately added.

**All modeled startup, build, warmup, checkpoint-save, resharding, configuration-switch and first-switch-cache overheads are zero.** The runner rejects nonzero profile overhead fields. This is an idealized zero-overhead experiment; a schedule with many changes pays no modeled transition time or energy cost. Real switching costs could alter both savings and feasibility.

Before the chosen start, no GPUs are allocated to the job, so waiting has zero job-attributed GPU energy and carbon. After starting, training is continuous. Work advances continuously at the measured token rate; final completion is not rounded up to a whole training iteration or global batch. The simulator charges only the actual duration of the final partial hour.

For each interval, `CO₂_g = power_kW × duration_h × CI_g_per_kWh`; emissions are summed over intervals. An average trace intensity is not substituted for hourly integration. Accounting includes operational GPU energy only: no host/CPU, network-device, storage-infrastructure, cooling/facility, embodied-carbon or resource-opportunity costs, and no PUE multiplier. It does not model how the job changes grid dispatch or marginal emissions.

## 6. Optimization, replay, and certification

A enumerates feasible fixed configurations at arrival. B enumerates feasible fixed configurations and all feasible integer-hour delays. These are exact within the specified fixed-policy domains.

C and D use the existing zero-overhead hourly dynamic program with discretized token progress. At nonterminal decisions, progress is rounded down to token bins using each workload's quantum in Section 3. Terminal work is charged for its exact duration. Static schedules remain candidates, so allowing switching does not force a worse result. D considers starts with their remaining time budgets; conservative lower bounds skip starts that cannot improve the current feasible schedule.

Selected schedules are replayed with measured rates and power, without token-bin rounding. Replay checks completion of the token target, the original absolute deadline, emissions, switches and the fractional final interval. **Exact replay certifies schedule feasibility and accounting, not global optimality of the search.**

The lower-bound routine relaxes configurations to mixtures and allows fractional terminal-hour activity. It evaluates shared terminal-prefix dual bounds using 129 quantile multipliers plus exact minimum-energy-per-token/intensity knots. It subtracts a relative numerical guard of `1e-10 × max(1, |bound|)`. The certification/pruning tolerance is **1e-5 g CO₂**. These are numerical certificates within the stated model and tolerance, not formal interval-arithmetic proofs or guarantees for a real deployment.

`certified_zero` means the lower bound rules out improvement over the corresponding baseline within tolerance: C relative to A, or D relative to B. `uncertified` means a better allowed schedule may exist. A displayed zero saving without a certificate is only “no improvement found.” The code also supports a `certified_optimal` label; none of the final C/D rows has that label.

Compatible historical schedules were reused after input/manifest/content-hash checks, exact replay, fixed-baseline optimality checks and policy-containment checks. Percentages and conservative bounds were rebuilt. Native checkpoints require matching input/code semantics and are replay-validated on resume. Reuse does not establish equal search effort or approximation quality across all cases. No finer-quantum sensitivity sweep is included in these final results.

## 7. Metrics, aggregation, and validation of the final exports

For one comparison, A–D below denote emissions in grams:

- Policy saving relative to A: `100 × (A − policy) / A`.
- Shift-only benefit: `100 × (A − B) / A`.
- Immediate-switching benefit: `100 × (A − C) / A`.
- Additional switching benefit beyond shift-only: **`100 × (B − D) / B`**.
- Interaction: **`100 × [(B − D) − (A − C)] / A`**.

Interaction has the common A denominator. It is not `extra-over-B percentage − C percentage`, since those two use different denominators. Negative interaction indicates overlapping observed gains, not that D is worse than B or C. Because C/D may be approximate, interaction is a descriptive difference of achieved gains, not a certified causal interaction or bound.

Every mean percentage below is the arithmetic mean of the 744 within-arrival percentages. It is not a ratio of pooled emissions. Mean emissions are separately averaged per policy. Arrivals receive equal weight; no empirical arrival distribution is assumed. Overlapping windows are dependent, not 744 independent trials. Confidence intervals or significance claims are not made. Peaks are maxima selected from the sweep, not typical outcomes.

For this report, the final exports were checked for unique complete model/trace/arrival/policy coverage, shared absolute deadlines, start/duration/finish consistency, fixed A/B, immediate A/C, policy containment, all percentage formulas, and agreement between the wide and long exports. Current source, trace and profile hashes match the completed-run manifest. These report-generation checks are additional to execution-time exact replay; they do not rerun the full optimizer.

## 8. Complete savings results

Each row below represents all **744 arrivals** for that model and trace. A is the 0% reference. Columns B, C and D use A; the additional-switching column uses B. Interaction uses A. Values are percentages, rounded to six decimals; a rounded zero can conceal a tiny nonzero gain.

| Model | Trace | B vs A (%) | C vs A (%) | D vs A (%) | D beyond B (%) | Interaction (%) |
|---|---|---|---|---|---|---|
| GPT-2 | us-west-1 | 7.050507 | 0.000029 | 7.050528 | 0.000029 | -0.000009 |
| GPT-2 | us-west-2 | 3.239008 | 0.000000 | 3.239008 | 0.000000 | 0.000000 |
| GPT-2 | us-east-2 | 0.760070 | 0.000000 | 0.760070 | 0.000000 | 0.000000 |
| GPT-2 Medium | us-west-1 | 6.115647 | 0.076002 | 6.128247 | 0.014737 | -0.063402 |
| GPT-2 Medium | us-west-2 | 4.182153 | 0.029071 | 4.186564 | 0.005831 | -0.024660 |
| GPT-2 Medium | us-east-2 | 0.755057 | 0.000000 | 0.755057 | 0.000000 | 0.000000 |
| GPT-2 Large | us-west-1 | 2.854540 | 0.094961 | 2.895069 | 0.040810 | -0.054433 |
| GPT-2 Large | us-west-2 | 5.889970 | 0.236311 | 5.904802 | 0.015952 | -0.221479 |
| GPT-2 Large | us-east-2 | 0.901277 | 0.000000 | 0.901277 | 0.000000 | 0.000000 |
| Pythia-410M | us-west-1 | 4.718536 | 1.259287 | 5.473366 | 0.791835 | -0.504457 |
| Pythia-410M | us-west-2 | 4.315822 | 0.275141 | 4.335265 | 0.020025 | -0.255698 |
| Pythia-410M | us-east-2 | 0.758094 | 0.000000 | 0.758094 | 0.000000 | 0.000000 |
| Pythia-1.4B | us-west-1 | 3.342539 | 1.283149 | 3.787232 | 0.459645 | -0.838456 |
| Pythia-1.4B | us-west-2 | 6.933988 | 3.253904 | 7.791367 | 0.878220 | -2.396524 |
| Pythia-1.4B | us-east-2 | 0.794700 | 0.000000 | 0.794700 | 0.000000 | 0.000000 |
| Pythia-2.8B | us-west-1 | 1.936668 | 0.997561 | 2.314083 | 0.379954 | -0.620146 |
| Pythia-2.8B | us-west-2 | 4.534671 | 3.361025 | 5.956744 | 1.443591 | -1.938952 |
| Pythia-2.8B | us-east-2 | 0.571443 | 0.000000 | 0.571443 | 0.000000 | 0.000000 |
| Llama-1B | us-west-1 | 3.319070 | 0.238403 | 3.358407 | 0.040930 | -0.199066 |
| Llama-1B | us-west-2 | 8.257530 | 1.917833 | 8.517704 | 0.280873 | -1.657659 |
| Llama-1B | us-east-2 | 0.541798 | 0.000000 | 0.541834 | 0.000037 | 0.000036 |
| Llama-2B | us-west-1 | 3.179262 | 0.313905 | 3.196062 | 0.016891 | -0.297105 |
| Llama-2B | us-west-2 | 7.313922 | 2.715117 | 7.545473 | 0.251390 | -2.483566 |
| Llama-2B | us-east-2 | 0.360380 | 0.000000 | 0.360380 | 0.000000 | 0.000000 |
| Llama-3B | us-west-1 | 1.627026 | 0.576644 | 2.248454 | 0.634212 | 0.044784 |
| Llama-3B | us-west-2 | 4.470343 | 3.735532 | 6.824411 | 2.473825 | -1.381464 |
| Llama-3B | us-east-2 | 0.373075 | 0.000000 | 0.373075 | 0.000000 | 0.000000 |

## 9. Complete mean-emissions results

Arithmetic mean kilograms CO₂ per counterfactual job over all 744 arrivals. These are not the emissions of 744 concurrently running jobs or a real deployment's aggregate footprint.

| Model | Trace | A kg | B kg | C kg | D kg |
|---|---|---|---|---|---|
| GPT-2 | us-west-1 | 0.725298 | 0.672136 | 0.725298 | 0.672135 |
| GPT-2 | us-west-2 | 0.377532 | 0.363237 | 0.377532 | 0.363237 |
| GPT-2 | us-east-2 | 1.968659 | 1.953474 | 1.968659 | 1.953474 |
| GPT-2 Medium | us-west-1 | 3.876112 | 3.620957 | 3.872618 | 3.620329 |
| GPT-2 Medium | us-west-2 | 2.017593 | 1.920513 | 2.016804 | 1.920364 |
| GPT-2 Medium | us-east-2 | 10.520838 | 10.440566 | 10.520838 | 10.440566 |
| GPT-2 Large | us-west-1 | 14.053630 | 13.635006 | 14.038587 | 13.628656 |
| GPT-2 Large | us-west-2 | 7.315193 | 6.841702 | 7.291575 | 6.840165 |
| GPT-2 Large | us-east-2 | 38.145434 | 37.798728 | 38.145434 | 37.798728 |
| Pythia-410M | us-west-1 | 4.575711 | 4.345004 | 4.515228 | 4.309615 |
| Pythia-410M | us-west-2 | 2.382108 | 2.265101 | 2.372084 | 2.264323 |
| Pythia-410M | us-east-2 | 12.421620 | 12.326538 | 12.421620 | 12.326538 |
| Pythia-1.4B | us-west-1 | 32.386565 | 31.259488 | 31.939232 | 31.105056 |
| Pythia-1.4B | us-west-2 | 16.857849 | 15.629772 | 16.218691 | 15.452962 |
| Pythia-1.4B | us-east-2 | 87.906086 | 87.200124 | 87.906086 | 87.200124 |
| Pythia-2.8B | us-west-1 | 117.012763 | 114.725240 | 115.816337 | 114.271673 |
| Pythia-2.8B | us-west-2 | 60.907462 | 58.066211 | 58.725326 | 57.135582 |
| Pythia-2.8B | us-east-2 | 317.604968 | 315.781600 | 317.604968 | 315.781600 |
| Llama-1B | us-west-1 | 56.818075 | 54.873522 | 56.678114 | 54.850248 |
| Llama-1B | us-west-2 | 29.567783 | 27.041303 | 28.971199 | 26.964771 |
| Llama-1B | us-east-2 | 154.219953 | 153.379242 | 154.219953 | 153.379185 |
| Llama-2B | us-west-1 | 169.022881 | 163.529578 | 168.487042 | 163.501423 |
| Llama-2B | us-west-2 | 87.979760 | 81.246526 | 85.492570 | 81.035851 |
| Llama-2B | us-east-2 | 458.774801 | 457.118047 | 458.774801 | 457.118047 |
| Llama-3B | us-west-1 | 286.765781 | 282.044750 | 285.111939 | 280.258785 |
| Llama-3B | us-west-2 | 149.267273 | 142.416457 | 143.673632 | 138.921392 |
| Llama-3B | us-east-2 | 778.361561 | 775.452763 | 778.361561 | 775.452763 |

## 10. Arrival-wise distribution of joint savings

D versus A, in percent. SD is the population standard deviation in percentage points. P10/P50/P90 use linear interpolation at index `(n − 1) × q` on sorted values. Minima and maxima are over all 744 arrivals.

| Model | Trace | Min | P10 | Median | P90 | Max | SD (pp) |
|---|---|---|---|---|---|---|---|
| GPT-2 | us-west-1 | 0.000 | 0.000 | 0.638 | 23.447 | 37.432 | 9.834 |
| GPT-2 | us-west-2 | 0.000 | 0.000 | 0.588 | 10.152 | 25.456 | 4.804 |
| GPT-2 | us-east-2 | 0.000 | 0.000 | 0.026 | 2.634 | 4.842 | 1.151 |
| GPT-2 Medium | us-west-1 | 0.000 | 0.000 | 3.576 | 16.611 | 27.815 | 6.767 |
| GPT-2 Medium | us-west-2 | 0.000 | 0.000 | 0.961 | 11.863 | 36.361 | 6.094 |
| GPT-2 Medium | us-east-2 | 0.000 | 0.000 | 0.290 | 2.307 | 4.846 | 1.058 |
| GPT-2 Large | us-west-1 | 0.000 | 0.000 | 2.183 | 6.860 | 12.603 | 2.938 |
| GPT-2 Large | us-west-2 | 0.000 | 0.000 | 1.137 | 17.065 | 26.299 | 7.268 |
| GPT-2 Large | us-east-2 | 0.000 | 0.000 | 0.310 | 3.091 | 4.162 | 1.184 |
| Pythia-410M | us-west-1 | 0.000 | 0.000 | 3.535 | 14.292 | 23.640 | 5.627 |
| Pythia-410M | us-west-2 | 0.000 | 0.000 | 1.279 | 12.808 | 36.415 | 6.197 |
| Pythia-410M | us-east-2 | 0.000 | 0.000 | 0.300 | 2.109 | 5.111 | 1.038 |
| Pythia-1.4B | us-west-1 | 0.000 | 0.000 | 2.624 | 9.351 | 16.164 | 3.670 |
| Pythia-1.4B | us-west-2 | 0.000 | 0.000 | 4.078 | 19.611 | 35.639 | 9.221 |
| Pythia-1.4B | us-east-2 | 0.000 | 0.000 | 0.150 | 2.571 | 3.765 | 1.050 |
| Pythia-2.8B | us-west-1 | 0.000 | 0.079 | 1.991 | 5.103 | 6.834 | 1.853 |
| Pythia-2.8B | us-west-2 | 0.000 | 0.000 | 5.507 | 14.442 | 16.278 | 4.783 |
| Pythia-2.8B | us-east-2 | 0.000 | 0.000 | 0.459 | 1.293 | 1.966 | 0.554 |
| Llama-1B | us-west-1 | 0.000 | 0.000 | 1.483 | 9.157 | 12.867 | 3.803 |
| Llama-1B | us-west-2 | 0.000 | 0.009 | 7.458 | 20.923 | 22.637 | 8.443 |
| Llama-1B | us-east-2 | 0.000 | 0.000 | 0.269 | 1.742 | 2.208 | 0.664 |
| Llama-2B | us-west-1 | 0.000 | 0.000 | 2.094 | 7.644 | 8.342 | 3.042 |
| Llama-2B | us-west-2 | 0.000 | 0.000 | 7.680 | 17.279 | 18.544 | 6.537 |
| Llama-2B | us-east-2 | 0.000 | 0.000 | 0.307 | 0.783 | 0.927 | 0.302 |
| Llama-3B | us-west-1 | 0.000 | 0.033 | 2.269 | 4.697 | 5.306 | 1.639 |
| Llama-3B | us-west-2 | 0.000 | 0.100 | 8.070 | 12.011 | 12.344 | 4.264 |
| Llama-3B | us-east-2 | 0.000 | 0.029 | 0.358 | 0.758 | 0.879 | 0.253 |

## 11. Mean timing and configuration changes

Delays and training times are durations in hours, not absolute trace hours. A and C always have zero delay; A and B always have zero switches. Training duration excludes waiting. Completion duration from arrival equals delay plus training duration; absolute finish adds arrival. The means below do not describe a single executable “average schedule.”

| Model | Trace | B wait h | D wait h | A train h | B train h | C train h | D train h | C switches | D switches |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | us-west-1 | 1.038 | 1.038 | 6.653 | 6.653 | 6.653 | 6.653 | 0.001 | 0.001 |
| GPT-2 | us-west-2 | 1.020 | 1.020 | 6.653 | 6.653 | 6.653 | 6.653 | 0.000 | 0.000 |
| GPT-2 | us-east-2 | 0.956 | 0.956 | 6.653 | 6.653 | 6.653 | 6.653 | 0.000 | 0.000 |
| GPT-2 Medium | us-west-1 | 3.995 | 3.984 | 31.465 | 31.465 | 31.709 | 31.509 | 0.370 | 0.235 |
| GPT-2 Medium | us-west-2 | 3.993 | 3.993 | 31.465 | 31.465 | 31.562 | 31.476 | 0.059 | 0.044 |
| GPT-2 Medium | us-east-2 | 3.978 | 3.978 | 31.465 | 31.465 | 31.465 | 31.465 | 0.000 | 0.000 |
| GPT-2 Large | us-west-1 | 13.401 | 13.148 | 98.425 | 98.425 | 99.355 | 98.777 | 0.716 | 0.427 |
| GPT-2 Large | us-west-2 | 12.968 | 12.901 | 98.425 | 98.425 | 100.145 | 98.581 | 1.183 | 0.172 |
| GPT-2 Large | us-east-2 | 12.966 | 12.966 | 98.425 | 98.425 | 98.425 | 98.425 | 0.000 | 0.000 |
| Pythia-410M | us-west-1 | 4.105 | 3.234 | 28.938 | 28.801 | 30.862 | 30.120 | 1.578 | 1.394 |
| Pythia-410M | us-west-2 | 3.931 | 3.852 | 28.801 | 28.801 | 29.418 | 28.862 | 0.637 | 0.048 |
| Pythia-410M | us-east-2 | 4.046 | 4.046 | 28.801 | 28.801 | 28.801 | 28.801 | 0.000 | 0.000 |
| Pythia-1.4B | us-west-1 | 20.676 | 18.360 | 174.345 | 174.345 | 185.980 | 178.929 | 5.626 | 2.902 |
| Pythia-1.4B | us-west-2 | 19.973 | 17.082 | 174.345 | 174.345 | 190.878 | 178.941 | 5.949 | 1.708 |
| Pythia-1.4B | us-east-2 | 19.001 | 19.001 | 174.345 | 174.345 | 174.345 | 174.345 | 0.000 | 0.000 |
| Pythia-2.8B | us-west-1 | 54.187 | 40.969 | 618.831 | 618.831 | 649.903 | 636.132 | 18.099 | 9.911 |
| Pythia-2.8B | us-west-2 | 56.633 | 38.634 | 618.831 | 618.831 | 658.568 | 641.972 | 18.742 | 11.819 |
| Pythia-2.8B | us-east-2 | 57.548 | 57.548 | 618.831 | 618.831 | 618.831 | 618.831 | 0.000 | 0.000 |
| Llama-1B | us-west-1 | 47.177 | 47.058 | 404.188 | 404.188 | 411.481 | 404.806 | 4.027 | 0.747 |
| Llama-1B | us-west-2 | 46.780 | 44.464 | 403.848 | 403.516 | 431.185 | 406.421 | 8.780 | 1.976 |
| Llama-1B | us-east-2 | 37.319 | 37.325 | 404.188 | 404.188 | 404.188 | 404.187 | 0.000 | 0.007 |
| Llama-2B | us-west-1 | 133.977 | 131.642 | 1122.383 | 1122.383 | 1149.848 | 1124.753 | 10.425 | 1.660 |
| Llama-2B | us-west-2 | 148.733 | 132.480 | 1122.383 | 1122.383 | 1218.683 | 1135.408 | 28.700 | 6.427 |
| Llama-2B | us-east-2 | 128.664 | 128.664 | 1122.383 | 1122.383 | 1122.383 | 1122.383 | 0.000 | 0.000 |
| Llama-3B | us-west-1 | 257.824 | 176.128 | 1657.047 | 1657.047 | 1738.810 | 1708.155 | 55.860 | 40.005 |
| Llama-3B | us-west-2 | 201.690 | 150.142 | 1657.047 | 1657.047 | 1825.885 | 1738.205 | 94.817 | 52.985 |
| Llama-3B | us-east-2 | 215.722 | 215.722 | 1657.047 | 1657.047 | 1657.047 | 1657.047 | 0.000 | 0.000 |

## 12. Positive gains, certificates, and unresolved opportunity

A positive gain is an emissions difference greater than `1e-5 g`. Each count has denominator 744. “C ceiling” is the mean bound on `100 × (A − C_opt)/A`; “extra ceiling” is the mean bound on `100 × (B − D_opt)/B`. These conservative ceilings need not be attainable. They are not confidence intervals. For each policy/group, cases not counted as certified zero are uncertified in this run.

| Model | Trace | C positive /744 | D beyond B positive /744 | C certified zero /744 | D certified zero /744 | Mean C ceiling (%) | Mean extra ceiling (%) |
|---|---|---|---|---|---|---|---|
| GPT-2 | us-west-1 | 1 | 1 | 206 | 262 | 4.005789 | 0.729150 |
| GPT-2 | us-west-2 | 0 | 0 | 156 | 233 | 2.354275 | 0.764201 |
| GPT-2 | us-east-2 | 0 | 0 | 183 | 257 | 0.620178 | 0.193842 |
| GPT-2 Medium | us-west-1 | 102 | 108 | 73 | 73 | 5.173295 | 1.919424 |
| GPT-2 Medium | us-west-2 | 29 | 25 | 58 | 123 | 3.277667 | 1.258922 |
| GPT-2 Medium | us-east-2 | 0 | 0 | 55 | 97 | 0.639641 | 0.211368 |
| GPT-2 Large | us-west-1 | 93 | 78 | 4 | 4 | 3.302446 | 2.742960 |
| GPT-2 Large | us-west-2 | 182 | 72 | 22 | 57 | 4.192290 | 1.649976 |
| GPT-2 Large | us-east-2 | 0 | 0 | 19 | 43 | 0.693826 | 0.260169 |
| Pythia-410M | us-west-1 | 360 | 368 | 73 | 71 | 5.613374 | 3.221172 |
| Pythia-410M | us-west-2 | 122 | 15 | 59 | 112 | 3.354589 | 1.248652 |
| Pythia-410M | us-east-2 | 0 | 0 | 55 | 86 | 0.660123 | 0.231940 |
| Pythia-1.4B | us-west-1 | 545 | 564 | 3 | 3 | 2.946835 | 1.481520 |
| Pythia-1.4B | us-west-2 | 455 | 208 | 14 | 63 | 5.820808 | 2.356441 |
| Pythia-1.4B | us-east-2 | 0 | 0 | 11 | 36 | 0.726106 | 0.308543 |
| Pythia-2.8B | us-west-1 | 524 | 302 | 0 | 0 | 2.624162 | 1.628921 |
| Pythia-2.8B | us-west-2 | 537 | 416 | 0 | 0 | 6.420362 | 3.875295 |
| Pythia-2.8B | us-east-2 | 0 | 0 | 0 | 0 | 0.444656 | 0.116827 |
| Llama-1B | us-west-1 | 508 | 235 | 0 | 2 | 2.810160 | 1.290093 |
| Llama-1B | us-west-2 | 663 | 574 | 0 | 0 | 6.393198 | 2.704581 |
| Llama-1B | us-east-2 | 0 | 5 | 0 | 0 | 0.600282 | 0.299285 |
| Llama-2B | us-west-1 | 561 | 141 | 0 | 0 | 2.098093 | 0.404976 |
| Llama-2B | us-west-2 | 548 | 392 | 0 | 2 | 5.578642 | 1.575561 |
| Llama-2B | us-east-2 | 0 | 0 | 0 | 0 | 0.358893 | 0.218909 |
| Llama-3B | us-west-1 | 487 | 543 | 0 | 0 | 2.011197 | 1.459081 |
| Llama-3B | us-west-2 | 607 | 560 | 0 | 0 | 5.754923 | 3.505289 |
| Llama-3B | us-east-2 | 0 | 0 | 0 | 0 | 0.259997 | 0.091295 |

Across all 20,088 comparisons, C has **991 certified-zero** and **19,097 uncertified** results; D has **1,524 certified-zero** and **18,564 uncertified** results. In particular, near-zero switching means for a group are not automatically proofs of zero optimal switching opportunity.

## 13. Experiment II alignment and the separate arrival-12 example

### 13.1 Pythia-410M, west-1, arrival 0

All times below are absolute trace hours except wait. This is the comparison aligned to Experiment II: arrival 0 and absolute deadline 37, unchanged workload and hardware. All policies choose fixed action 23, start immediately, and reproduce approximately 5.316 kg CO₂. The final runner labels both C and D `certified_zero` within its numerical tolerance.

| Policy | Arrival h | Wait h | Start h | Deadline h | Finish h | Switches | CO₂ kg | Saved vs A (%) |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0.000 | 0.000 | 37.000 | 28.801 | 0 | 5.316375 | 0.000000 |
| B | 0 | 0.000 | 0.000 | 37.000 | 28.801 | 0 | 5.316375 | 0.000000 |
| C | 0 | 0.000 | 0.000 | 37.000 | 28.801 | 0 | 5.316375 | 0.000000 |
| D | 0 | 0.000 | 0.000 | 37.000 | 28.801 | 0 | 5.316375 | 0.000000 |

Additional switching benefit over B: **0.000000%**. Interaction: **0.000000%**.

### 13.2 Pythia-410M, west-1, arrival 12

The historical 6.195791% figure belongs to this separate arrival-12 comparison, not Experiment II's arrival 0. Its legacy `deadline_h=37` is a duration from arrival, so the absolute deadline is **49** for all four policies. The old input row appears in `runs/arrival_policies_checks/rows.csv` and the identical `runs/arrival_policies_validation/rows.csv`, and in `runs/arrival_policies/regression.json` at `results[1].row`. It was not a Pythia row in the then-incomplete historical full-sweep CSV.

| Policy | Arrival h | Wait h | Start h | Deadline h | Finish h | Switches | CO₂ kg | Saved vs A (%) |
|---|---|---|---|---|---|---|---|---|
| A | 12 | 0.000 | 12.000 | 49.000 | 45.922 | 0 | 5.351661 | 0.000000 |
| B | 12 | 6.000 | 18.000 | 49.000 | 46.801 | 0 | 4.906587 | 8.316558 |
| C | 12 | 0.000 | 12.000 | 49.000 | 46.412 | 5 | 5.020083 | 6.195791 |
| D | 12 | 3.000 | 15.000 | 49.000 | 48.317 | 2 | 4.672628 | 12.688272 |

The final sweep gives immediate switching gain **6.195791%**, additional switching benefit over B **4.768270%**, and interaction **-1.824077%**. The historical 4.371714% used `(B−D)/A`; it was not the requested B-relative metric. The underlying arrival-12 emissions and schedules were not repaired for mixed deadlines or arrivals. The old checks/validation reports aggregated arrivals 0 and 12 and must not be read as one comparison.

## 14. Highest-gain cases

Peak definitions are distinct: highest D-vs-A saving, highest C-vs-A saving, and highest additional D-vs-B saving need not select the same arrival. These maxima are selected after evaluating all 20,088 comparisons.

### 14.1 Highest joint saving: GPT-2, west-1, arrival 36

| Policy | Arrival h | Wait h | Start h | Deadline h | Finish h | Switches | CO₂ kg | Saved vs A (%) |
|---|---|---|---|---|---|---|---|---|
| A | 36 | 0.000 | 36.000 | 45.000 | 42.653 | 0 | 0.745956 | 0.000000 |
| B | 36 | 2.000 | 38.000 | 45.000 | 44.653 | 0 | 0.466732 | 37.431668 |
| C | 36 | 0.000 | 36.000 | 45.000 | 42.653 | 0 | 0.745956 | 0.000000 |
| D | 36 | 2.000 | 38.000 | 45.000 | 44.653 | 0 | 0.466732 | 37.431668 |

D saves **37.431668%** versus A, but B achieves the same result. Both wait two hours and use a fixed configuration. This peak is a shifting result, not a switching result. Carbon intensity at hours 36 and 37 is 262 and 246 g/kWh; later hours fall toward roughly 70 g/kWh.

### 14.2 Highest standalone switching gain: Pythia-1.4B, west-2, arrival 195

All policies have absolute deadline 413. C starts immediately, while B and D wait 43 hours. The peak C-vs-A saving does not imply switching adds value after shifting is optimized.

| Policy | Arrival h | Wait h | Start h | Deadline h | Finish h | Switches | CO₂ kg | Saved vs A (%) |
|---|---|---|---|---|---|---|---|---|
| A | 195 | 0.000 | 195.000 | 413.000 | 369.345 | 0 | 19.994603 | 0.000000 |
| B | 195 | 43.000 | 238.000 | 413.000 | 412.345 | 0 | 14.347038 | 28.245448 |
| C | 195 | 0.000 | 195.000 | 413.000 | 409.243 | 11 | 17.084759 | 14.553144 |
| D | 195 | 43.000 | 238.000 | 413.000 | 412.345 | 0 | 14.347038 | 28.245448 |

C saves **14.553144%** versus A. B and D both save **28.245448%** and use the same fixed schedule. Additional switching benefit is **0.000000%**; C and D are uncertified, so this is an achieved-schedule statement, not proof that no better switching schedule exists.

### 14.3 Highest additional switching benefit: Pythia-1.4B, west-2, arrival 97

The maximum D-vs-B percentage is tied across arrivals **97–105**. The table uses the earliest tied arrival. The workload is 28,292,956,160 tokens with 39 measured actions, an arrival-relative budget of 218 hours, and an absolute deadline of 315. Arrival 97 corresponds to May 5 at 01:00 on the trace calendar; the deadline corresponds to May 14 at 03:00, with no timezone inference.

| Policy | Arrival h | Wait h | Start h | Deadline h | Finish h | Switches | CO₂ kg | Saved vs A (%) |
|---|---|---|---|---|---|---|---|---|
| A | 97 | 0.000 | 97.000 | 315.000 | 271.345 | 0 | 20.755235 | 0.000000 |
| B | 97 | 43.000 | 140.000 | 315.000 | 314.345 | 0 | 20.166772 | 2.835254 |
| C | 97 | 0.000 | 97.000 | 315.000 | 310.775 | 9 | 18.735893 | 9.729317 |
| D | 97 | 8.000 | 105.000 | 315.000 | 311.473 | 8 | 18.499978 | 10.865967 |

D waits **8 hours**, versus B's **43 hours**. It saves **1.666794 kg CO₂**, or **8.265049%**, relative to B. Joint saving versus A is **10.865967%**; interaction is **-1.698603%**. D trains 32.128 hours longer than B, starts 35 hours earlier, and finishes 2.872 hours earlier. Its finish is 3.527 hours before the common deadline.

| Role / action | TP | PP | DP | Microbatch | Rank order | Tokens/s | Power W |
|---|---|---|---|---|---|---|---|
| Fast / 22 | 1 | 4 | 2 | 2 | tp-dp-pp | 45078.12 | 1301.5 |
| Slow / 21 | 1 | 2 | 4 | 2 | tp-pp-dp | 12163.04 | 743.3 |

| D interval: absolute trace hours | Action | Duration h | Mean CI g/kWh |
|---|---|---|---|
| 97–105 | Waiting; no GPU allocation | 8.000 | — |
| 105.000–191.000 | Fast / 22 | 86.000 | 59.640 |
| 191.000–192.000 | Slow / 21 | 1.000 | 111.000 |
| 192.000–194.000 | Fast / 22 | 2.000 | 94.000 |
| 194.000–207.000 | Slow / 21 | 13.000 | 158.462 |
| 207.000–218.000 | Fast / 22 | 11.000 | 79.636 |
| 218.000–231.000 | Slow / 21 | 13.000 | 173.846 |
| 231.000–237.000 | Fast / 22 | 6.000 | 95.667 |
| 237.000–254.000 | Slow / 21 | 17.000 | 168.294 |
| 254.000–311.473 | Fast / 22 | 57.473 | 57.119 |

D uses the slow configuration for 44 hours at mean intensity 165.727 g/kWh and the fast configuration for 162.473 hours at mean intensity 61.855 g/kWh. Approximately 93.190% of tokens are processed in the fast configuration. The slow configuration is less energy-efficient per token, but defers work through dirty hours while training remains continuous.

| Policy | Energy kWh | Energy-weighted CI g/kWh | CO₂ kg |
|---|---|---|---|
| A | 226.910296 | 91.468900 | 20.755235 |
| B | 226.910296 | 88.875525 | 20.166772 |
| C | 248.085181 | 75.522015 | 18.735893 |
| D | 244.163906 | 75.768685 | 18.499978 |

D uses **7.603714% more GPU energy** than B while emitting **8.265049% less CO₂**. For the nine tied arrivals, B starts at absolute hour 140 and D at 105; only waiting duration and absolute deadline change with arrival. C/D schedules for arrivals 97 and 195 were additionally replayed and independently integrated from raw rates, power and trace values; all eight schedules completed their tokens before the original deadlines. D at arrival 97 remains uncertified: its extra-over-B ceiling is **11.990537%**, versus **8.265049%** achieved. The certificate gap is not a prediction that the ceiling is attainable.

## 15. Observed patterns and limits of interpretation

- **Shifting supplies most achieved savings in many groups.** GPT-2's west-1 mean D saving is approximately 7.05%, almost entirely reproduced by B. Large individual joint savings are not automatically evidence for switching.
- **Switching contribution depends on workload and trace.** Llama-3B west-2 achieves 6.824411% mean joint saving and 2.473825% mean additional benefit over B. Pythia-2.8B west-2 achieves 5.956744% mean joint saving and approximately 1.44% beyond B. Section 8 gives the group summaries rounded to six decimals.
- **The east-2 trace yields much smaller achieved percentages.** Mean joint savings are below 1% for every workload, and observed mean switching gains are below 0.0001%, including the small nonzero Llama-1B D-over-B mean shown in Section 8. Most are not certified zero-opportunity results.
- **Arrival sensitivity can be strongly skewed.** GPT-2 west-1 has mean joint saving 7.050528% but median approximately 0.638232%; a minority of favorable starts raises the mean. Complete distributions appear in Section 10.
- **Model size is not an isolated explanatory variable.** Duration, absolute slack, profile tradeoffs, token quantum and, across families, sequence length change together. A larger model need not have larger joint savings.
- **Percent savings depend on temporal shape, not carbon scale alone.** Multiplying an entire trace by a positive constant scales all schedule emissions and leaves the theoretical percentage savings unchanged. The three traces differ in shape and relative variation, not merely mean intensity.
- **Cyclic phase matters.** For one fixed configuration with duration `T = k × 744 + r`, the full-cycle component of integrated carbon is independent of the start; only the `r`-hour remainder varies with phase. Longer jobs can average over repeated cycles while also receiving more absolute waiting/switching slack. This fixed-configuration decomposition does not eliminate within-cycle switching opportunities.
- **Slower can mean lower-carbon without lower-energy.** The arrival-97 example demonstrates this directly. No pause action is available, so slow training can defer work at a real energy cost.
- **Resolution and certification limit conclusions.** Token bins represent different fractions of hourly progress across workloads. Exact replay does not remove search approximation. Most final C/D rows are uncertified; low observed switching gains must not be interpreted as universal proof that switching cannot help.

These statements describe this measured-menu, recovered-month, idealized experiment. They do not establish population-level regional effects, real deployment savings, final model-quality equivalence, or optimality beyond the stated policy classes and numerical certificates.

## 16. Reproducibility and execution record

Runner: `scripts/sweep_arrival_policies.py`. Policy implementation: `scripts/arrival_policies.py`. The completed run uses semantics version `abcd-may-v2`. The existing workload source is `runs/arrival_policies/manifest.json`; the completed run's own manifest records the effective policy/accounting settings and input/code hashes. Historical workload assumption strings that describe fixed-start-only evaluation or use A for every percentage are superseded by the completed run's semantics.

The final invocation recorded **13,342 resumed** comparisons and **6,746 computed** comparisons. These counts describe that invocation, not the number of historical results used throughout all invocations. Before execution, 8,863 matching historical candidates were identified in the old broad sweep; candidate counts were not treated as validated completion counts. The final complete status and exports, rather than interim snapshots, are the sources for Sections 8–12.

Run from the repository root inside an allocation with 16 CPUs and 32 GiB RAM:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python -u scripts/sweep_arrival_policies.py \
  --regions us-west-1 us-west-2 us-east-2 \
  --arrivals 0:744 \
  --workers 14 --memory-budget-gib 32 \
  --reuse-from runs/arrival_policies \
  --out runs/arrival_policies_three_regions \
  --execute
```

Without `--execute`, the command writes a plan only and does not optimize or replay schedules. Repeating the execution command resumes compatible checkpoints. A changed input, implementation or accounting fingerprint requires a new output directory. CPU worker count and memory budget affect execution resources, not the workload or scheduling objective. The runner uses an advisory coordinator lock, bounded workers and atomic checkpoints. A tmux session does not extend a Slurm allocation's lifetime.

Setup validation recorded **405 passing tests**, including small exhaustive scheduling cases, cyclic wrapping, delay/deadline handling, denominator checks, input invalidation, legacy replay and resume. The special Pythia-410M arrival-0 regression reproduced 5316.375487 g with certified zero switching gain. The full completed-run report checks described in Section 7 were performed after the final exports became available.

## 17. Complete machine-readable results and field meanings

All aggregate group results are included above. The complete per-arrival results are retained without rounding in the following files:

| Artifact | Contents |
|---|---|
| `runs/arrival_policies_three_regions/rows.csv` | 20,088 comparison rows: one per model, trace and arrival; A/B/C/D outcomes, effects, bounds and statuses |
| `runs/arrival_policies_three_regions/policy_rows.csv` | 80,352 rows: one per policy per comparison, including absolute arrival/start/deadline/finish, switches, emissions and savings versus A |
| `runs/arrival_policies_three_regions/results/*.json` | Complete policy actions, exact-replay hourly ledgers, delays, energy, emissions, bounds, input/content hashes and result provenance |
| `runs/arrival_policies_three_regions/manifest.json` | Effective semantics, all workload/profile identities, trace identities and implementation hashes |
| `runs/arrival_policies_three_regions/status.json` | Completed status, selected row counts and final invocation resume/compute counts |
| `runs/arrival_policies_three_regions/plan.json` | Invocation selection and resource plan; candidate fields are pre-execution counts, not final reuse counts |
| `runs/arrival_policy_audit/peak_dynamic.json` | Additional replay and independent accounting for the arrival-97 and arrival-195 peak switching examples |
| `runs/arrival_policy_audit/peak_dynamic_phases.csv` | Phase-by-phase arrival-97 D schedule |

In `rows.csv`, `arrival_h` is absolute trace time; `deadline_h` is the arrival-relative time budget; `deadline_absolute_h = arrival_h + deadline_h`. For policy `P`, `P_delay_h` is waiting duration, `P_training_h` excludes waiting, `P_completion_h` is total elapsed time from arrival, and `P_finish_absolute_h` is the absolute finish. `P_start_absolute_h = arrival_h + P_delay_h`. `P_carbon_g` is grams and `P_saved_vs_A_pct` uses the same row's A. A switch counts an actual change between consecutive training configurations; the initial configuration selection is not a switch. Ledger `hour` is training-relative, `arrival_hour` includes waiting, and `absolute_hour` includes arrival.

In `policy_rows.csv`, `carbon_kg = carbon_g / 1000`. Absolute schedule hours can exceed 744; they are never wrapped in the exported timeline. `C_savings_ceiling_pct` is A-relative; `D_switch_after_shift_ceiling_pct` is B-relative. `searched_delays` describes search metadata in that saved result and is not a reliable total historical compute-effort count after replay/resume rebuilding.

CSV exports cover the completed invocation's selection. This invocation selected all nine models, all three traces and all 744 arrivals, so both exports cover the entire experiment. Checkpoints may retain other selections in other uses of the runner; completion must be assessed against the manifest/selection rather than file count alone.

## 18. Input and result integrity

### 18.1 Trace SHA-256

| Trace | SHA-256 |
|---|---|
| us-west-1 | `8fb0da0d267112b666d726298746f4391804ca619b3924a9a1dec279666db96e` |
| us-west-2 | `626fd4b194dc07ff3c3c2f2e15c8f52f34e37f215b14430532978722ab0acc64` |
| us-east-2 | `5857c58e4f8f022908e0b0b524c2e7e48415175c3eea5e00269190fc2ba9df15` |

### 18.2 Measured profile SHA-256

Profiles are `runs/measured_models_corrected_west1/<model>/strategy_profile.csv`.

| Model | SHA-256 |
|---|---|
| GPT-2 | `3f21f98c508bf914c4b2bec8dcd69e8c0b08e424085fd05878b344f6bed60f38` |
| GPT-2 Medium | `65ef4949e51515c38b6d901ae39d9e27dc6b37b66b41a48b7084e7f8ea49005c` |
| GPT-2 Large | `457e195b0cb8b1053bd6675f0f8dfe563e98e2754e32ba13635eefad5be161d5` |
| Pythia-410M | `7a728859e4be5c7b30983ba1d81311e8c9dffc998c5d09fb286560a00e499f9b` |
| Pythia-1.4B | `984ef148f0b6f8edb7e647f9435d664f8902de05aa8e6be4f10cec8e0246dbf9` |
| Pythia-2.8B | `da169dfd85cc547bd05038b1688ecc35d322204fb0e3980642c70034cc4d2aec` |
| Llama-1B | `a53b721934939999d359667148c9d66a65b1f9e340e3f5dfbfecbd71cacaf9cc` |
| Llama-2B | `b0170c05047a57f9bf68550c6bafb30a6aa6f1130629f8d5dd75e38f7462f67d` |
| Llama-3B | `cd40656fc6208065a2a3d1c18572e744ec93b3288a0e814ab1a945c3a3605fe6` |

### 18.3 Completed export SHA-256

| Artifact | SHA-256 |
|---|---|
| runs/arrival_policies_three_regions/rows.csv | `786402a2d06a33f7b3cb52ca16b42af6775bf18d6aeecbc0374cd1bc0f88e064` |
| runs/arrival_policies_three_regions/policy_rows.csv | `b6d2d3b49f60d10583e145cd635b3a7f6fdcbb5f5598dce6545e685eb6db7b89` |
| runs/arrival_policies_three_regions/manifest.json | `f3fb72061a4f73cf57d49888b3ff9ca0e12f630f20cd6e9157d1ae2efa6dd6a6` |
| runs/arrival_policies_three_regions/status.json | `a3caf032a1b368af6496ff5ac687458741f5554c480a8d1b06cca9d6fb72af21` |

### 18.4 Implementation SHA-256 recorded by the completed run

| File | SHA-256 |
|---|---|
| evaluate_carbon_policy.py | `12d51286ea708ffa25775bba4d5e1bf0e8a1db4233bd0ceab2aa7278e030d276` |
| scripts/arrival_policies.py | `4060b51e6edaf01907d5917fb350d5c71696c549150136c3a65a204d62303daf` |
| scripts/sweep_arrival_policies.py | `69d8b44964ee9dd40b349ac70e4c88050076fd8834669ba266e79a0cd13583b0` |
| src/carbon_aware_3d/carbon_aware_env.py | `d1a4e69657cb0346cb16612e3bc1b1489d9024b05807d75207a335066c960ff9` |
