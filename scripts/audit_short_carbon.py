"""Independent scalar audit of saved short-search finalists; no optimizer or GPU use."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def integrate(ci, origin, begin, end, watts):
    value = 0.0
    cursor = origin + begin
    stop = origin + end
    while cursor < stop - 1e-9:
        hour = int(cursor // 3600)
        if hour < 0 or hour >= len(ci):
            raise ValueError("outside historical trace")
        right = min(stop, (hour + 1) * 3600)
        value += (right - cursor) * watts * ci[hour] / 3600000
        cursor = right
    return value


def audit(row, menu, ci, startup, switch, speed=1.0, tail=0.0):
    origin = row["arrival_hour"] * 3600
    actions = menu["actions"]
    power = max(a["power_w"] for a in actions)
    tokens = row["tokens"]
    batch = row["batch_tokens"]
    fixed = []
    for index, action in enumerate(actions):
        finish = startup + tokens / (action["throughput_tokens_per_s"] * speed)
        if finish + tail <= row["deadline_h"] * 3600:
            carbon = integrate(ci, origin, 0, startup, power)
            carbon += integrate(ci, origin, startup, finish, action["power_w"])
            carbon += integrate(ci, origin, finish, finish + tail, power)
            fixed.append((carbon, index, finish + tail))
    first = actions[row["first"]]
    second = actions[row["second"]]
    first_rate = first["throughput_tokens_per_s"] * speed
    first_steps = math.ceil((row["switch_trigger_s"] - startup) * first_rate / batch)
    first_tokens = first_steps * batch
    assert 0 < first_tokens < tokens
    boundary = startup + first_tokens / first_rate
    ready = boundary + switch
    finish = ready + (tokens - first_tokens) / (second["throughput_tokens_per_s"] * speed)
    carbon = integrate(ci, origin, 0, startup, power)
    carbon += integrate(ci, origin, startup, boundary, first["power_w"])
    carbon += integrate(ci, origin, boundary, ready, power)
    carbon += integrate(ci, origin, ready, finish, second["power_w"])
    carbon += integrate(ci, origin, finish, finish + tail, power)
    best = min(fixed)
    return dict(fixed_action=best[1], fixed_carbon_g=best[0], fixed_duration_s=best[2],
                dynamic_carbon_g=carbon, dynamic_duration_s=finish + tail,
                saving_pct=100*(best[0]-carbon)/best[0],
                feasible=finish+tail<=row["deadline_h"]*3600)


def main():
    directory = ROOT / "runs/short_carbon_search"
    inventory = json.loads((directory / "profile_inventory.json").read_text())
    results = json.loads((directory / "results.json").read_text())
    menus = {m["menu_id"]: m for m in inventory["menus"]}
    audits = []
    for row in results["robust_top5"]:
        trace = ROOT / f"data/recovered_workshop_may2024/carbon_2024_05_hourly_aws_{row['region']}.csv"
        with trace.open() as stream:
            ci = [float(r["carbon"]) for r in csv.DictReader(stream)]
        actual = audit(row, menus[row["menu_id"]], ci, 120, 120)
        for key in ("dynamic_carbon_g", "fixed_carbon_g", "dynamic_duration_s", "fixed_duration_s", "saving_pct"):
            assert abs(actual[key] - row[key]) < 1e-5, (row["menu_id"], key, actual[key], row[key])
        assert actual["fixed_action"] == row["fixed_action"]
        stress = next(s for s in row["sensitivity"] if s["scenario"] == "size_aware_and_rate_minus_10pct")
        stressed = audit(row, menus[row["menu_id"]], ci, stress["startup_s"], stress["switch_s"], .9)
        assert stressed["feasible"] == stress["feasible"]
        assert abs(stressed["saving_pct"]-stress["saving_pct"]) < 1e-5
        tail_stress = audit(row, menus[row["menu_id"]], ci, stress["startup_s"], stress["switch_s"], .9, 30)
        audits.append(dict(menu_id=row["menu_id"], planning=actual, combined_stress=stressed,
                           combined_stress_plus_30s_terminal=tail_stress))
    (directory / "independent_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    print(f"PASS: {len(audits)} finalists, all fixed actions, independent scalar trace integration")


if __name__ == "__main__":
    main()
