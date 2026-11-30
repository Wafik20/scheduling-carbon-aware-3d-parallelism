#!/usr/bin/env python3
"""Offline native progress/switch checks; does not launch or prove energy/loss validity."""
import argparse
import json
from pathlib import Path


def check(directory, schedule, tokens, world_size=8, global_batch=16, seq_length=1024):
    steps, remainder = divmod(tokens, global_batch * seq_length)
    if remainder or steps <= 0:
        raise ValueError("token target must be positive and full-step aligned")
    summaries = list(directory.glob("attempt_*_summary.json"))
    if len(summaries) != 1:
        raise ValueError("expected exactly one completed attempt summary")
    stem = summaries[0].name.removesuffix("_summary.json")
    files = list(directory.glob(f"{stem}_rank_*.json"))
    expected_files = {directory / f"{stem}_rank_{rank}.json" for rank in range(world_size)}
    if set(files) != expected_files:
        raise ValueError("missing or extra rank records")
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    def topology(layout):
        return tuple(layout[key] for key in ("tp", "pp", "dp", "order"))
    reference_control = None
    for rank in range(world_size):
        record = json.loads((directory / f"{stem}_rank_{rank}.json").read_text())
        require(record["token_target"] == tokens == record["consumed_tokens"], f"rank {rank}: token mismatch")
        require(record["consumed_train_samples"] == steps * global_batch, f"rank {rank}: samples")
        require(record["counters"] == dict(attempted_steps=steps, successful_steps=steps, skipped_steps=0),
                f"rank {rank}: incomplete or skipped updates")
        phase = -1
        seen = set()
        committed = 0
        control = []
        for event in record["events"]:
            kind = event["kind"]
            require(kind != "expired_entries", f"rank {rank}: expired schedule interval")
            if kind == "initial_layout":
                require(phase == -1 and event["index"] == 0, "initial interval missing")
                require(topology(event["layout"]) == topology(schedule[0]), "initial topology mismatch")
                phase = 0
                control.append(event)
            elif kind == "handoff_requested":
                phase += 1
                require(phase < len(schedule) and event["index"] == phase, "unexpected handoff index")
                target = {k: v for k, v in schedule[phase].items() if k not in ("start_s", "end_s")}
                require(event["target"] == target, "handoff target mismatch")
                require(event["iteration"] == committed, "handoff before committed progress")
                require(schedule[phase]["start_s"] <= event["elapsed"] < schedule[phase]["end_s"],
                        "handoff outside target interval")
                control.append(event)
            elif kind == "committed_step":
                committed += 1
                require(phase >= 0, "step before initial layout")
                require(event["iteration"] == committed and not event["skipped"], "noncontiguous/skipped iteration")
                require(event["consumed_samples"] == event["next_sample_start"] == committed * global_batch,
                        "noncontiguous sample counters")
                seen.add(phase)
        require(committed == steps and seen == set(range(len(schedule))), "not every interval trained")
        require(len(record["transitions"]) == len(schedule) - 1, "transition count mismatch")
        for index, transition in enumerate(record["transitions"], 1):
            require(topology(transition["source"]) == topology(schedule[index - 1]), "source mismatch")
            require(topology(transition["target"]) == topology(schedule[index]), "target mismatch")
            if transition.get("kind") != "mbs-only":
                require(transition["stage"] == "ready", "disk transition not ready")
                require(transition["timings"]["ready_seconds"] > 0, "missing ready timing")
                require(transition.get("first_resumed_step_seconds", 0) > 0, "missing resumed step timing")
        if reference_control is None:
            reference_control = control
        require(control == reference_control, "rank control decisions differ")
    return dict(status="PASS", ranks=world_size, steps=steps, tokens=tokens,
                switches=len(schedule)-1,
                scope="Progress and scheduled handoffs only; separately verify exit status, finite losses, deadline, initialization and complete power coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--seq-length", type=int, default=1024)
    args = parser.parse_args()
    try:
        result = check(args.results, json.loads(args.schedule.read_text()), args.tokens,
                       world_size=args.world_size, global_batch=args.global_batch_size,
                       seq_length=args.seq_length)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
