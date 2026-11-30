#!/usr/bin/env python3
"""Run the real scheduled entrypoint/parser, stopping before runtime initialization.

Run in the training container without --nv. This does not train or create groups.
"""
import argparse
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("fixed", "dynamic", "validation", "all"), default="all")
parser.add_argument("--out", type=Path, required=True)
options = parser.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES="", WORLD_SIZE="4", RANK="0", LOCAL_RANK="0")

import torch
import torch.distributed as dist


def forbidden(*args, **kwargs):
    raise RuntimeError("Parser check attempted GPU/distributed/runtime initialization")


torch.cuda.init = forbidden
torch.cuda._lazy_init = forbidden
dist.init_process_group = forbidden

from short_carbon_experiment import inputs, selection
import megatron.training as training
from megatron.training import arguments, global_vars
from megatron.training.scheduled_training import ScheduledTrainingController
from megatron.training.time_schedule import AttemptClock, normalize_schedule
import scheduled_pretrain_gpt

training.pretrain = forbidden
global_vars.initialize_runtime_services = forbidden
# CPU-only semantic check for the selected A100 (compute capability major 8).
# This replaces only the hardware query, not parsing or validation logic.
arguments.get_device_arch_version = lambda: 8
real_parse = arguments.parse_and_validate_args


class ParsedOnly(Exception):
    pass


records = []
selected = selection()
assert selected["n_gpus"] == int(os.environ["WORLD_SIZE"])
root = Path(__file__).resolve().parents[1]
modes = ("fixed", "dynamic", "validation") if options.mode == "all" else (options.mode,)
for mode in modes:
    raw, common = inputs(mode, selected)
    tokens = selected["validation_tokens"] if mode == "validation" else selected["token_target"]
    native_argv = ["scheduled_pretrain_gpt.py",
                   "--time-schedule", str(root / f"configs/short_carbon_{mode}.json"),
                   "--consumed-token-target", str(tokens),
                   "--switch-checkpoint-dir", "/tmp/parser-only-not-created/checkpoints",
                   "--scheduled-work-dir", "/tmp/parser-only-not-created/results",
                   "--data-cache-path", "/tmp/parser-only-not-created/data_cache", *common]
    global_vars._GLOBAL_ARGS = None

    def checked_parse(*args, **kwargs):
        parsed = real_parse(*args, **kwargs)
        normalized = normalize_schedule(raw, world_size=parsed.world_size,
                                        global_batch_size=parsed.global_batch_size,
                                        num_layers=parsed.num_layers,
                                        num_attention_heads=parsed.num_attention_heads)
        controller = ScheduledTrainingController(normalized, tokens, AttemptClock.start(),
                                                 "/tmp/parser-only-not-created/checkpoints",
                                                 "/tmp/parser-only-not-created/results")
        controller.bind(parsed)
        assert parsed.layernorm_epsilon == 0.00001
        assert not dist.is_initialized() and not torch.cuda.is_initialized()
        records.append(dict(mode=mode, status="PASS", argv=native_argv,
                            train_iters=parsed.train_iters, world_size=parsed.world_size,
                            tp=parsed.tensor_model_parallel_size,
                            pp=parsed.pipeline_model_parallel_size,
                            micro_batch_size=parsed.micro_batch_size,
                            layernorm_epsilon=parsed.layernorm_epsilon,
                            checked="actual scheduled_pretrain_gpt.main preprocessing + native parse_and_validate_args + controller.bind",
                            hardware_assumption="A100 compute capability major 8 supplied to get_device_arch_version; no hardware probe",
                            limit="No runtime services, GPU initialization, distributed groups, or training"))
        raise ParsedOnly()

    arguments.parse_and_validate_args = checked_parse
    sys.argv = native_argv
    try:
        scheduled_pretrain_gpt.main()
    except ParsedOnly:
        print(f"NATIVE_PARSER_PASS {mode}", flush=True)
    else:
        raise RuntimeError("Entrypoint did not reach the expected native parser boundary")

options.out.parent.mkdir(parents=True, exist_ok=True)
options.out.write_text(json.dumps(records, indent=2) + "\n")
print("PASS: all requested native parser and scope checks; no training launched")
