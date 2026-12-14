"""Cross-check published observations, separate from GPU reruns."""

from pathlib import Path

from kernelverdict.diagnostics import TOOLS, complete
from kernelverdict.evidence import load

ROOT = Path("results/audit")


def test_sanitizer_controls_and_strict_run():
    controls = load(ROOT / "sanitizer-controls.json")
    assert controls["pass"] and set(controls["tools"]) == set(TOOLS)
    for sample in controls["tools"].values():
        assert sample["clean"] == "pass"
        assert sample["detected"] and sample["fault_returncode"] == 42
    d = load(ROOT / "strict-add.json")
    assert d["policy"]["strict"]
    (trial,) = d["trials"].values()
    assert trial["status"] == "verified"
    checks = trial["diagnostics"]
    assert complete(checks)
    assert checks["scope"]["seed"] == d["policy"]["seed"] == 103
    assert checks["scope"]["workload"] == d["workload"]
    assert checks["scope"]["code"] == d["code"]


def test_observed_activities_and_counters():
    op = load(ROOT / "activity-operator.json")
    graph = load(ROOT / "activity-graph.json")
    for run in [op, graph]:
        for row in run["timings"].values():
            activity = row["activity"]
            assert activity["backend"] == "cupti" and not activity["dropped"]
            assert activity["events"] and all(
                e["duration_ns"] > 0 and e["device"] == 0 for e in activity["events"]
            )
    native = load(ROOT / "counters.json")
    name = op["winner"]
    assert name == native["candidate"] == graph["route"]
    assert (native["key"], native["source"]) == (op["key"], op["code"])
    assert native["physical_gpu_match"] and native["matched_launches"] == 2
    assert native["device"] == op["hardware"]["name"]
    (event,) = op["timings"][name]["activity"]["events"]
    assert event["name"] == native["kernel"]
    assert str(tuple(event["grid"])) == native["grid"]
    assert str(tuple(event["block"])) == native["block"]
    res = op["trials"][name]["resources"]
    assert event["registers_per_thread"] == res["registers"]
    assert event["dynamic_shared_bytes"] == res["shared"]
    counts = native["metrics"]
    occ = counts["sm__warps_active.avg.pct_of_peak_sustained_active"]
    assert occ["unit"] == "%" and 0 < occ["value"] <= 100 * res["occupancy_upper"]
    assert counts["gpu__time_duration.sum"]["value"] > 0
    for direction in ("read", "write"):
        item = counts[f"dram__bytes_op_{direction}.sum"]
        assert item["value"] > 0 and item["unit"] == "byte"
    assert native["logical_bytes"] == 12 * op["workload"]["m"] * op["workload"]["n"]


def test_matched_search_records():
    import runpy

    audit = runpy.run_path("experiments/paired.py")["audit"]
    root = ROOT / "paired"
    assert audit(root) == load(root / "summary.json")


def test_strict_binary_and_phase_binding():
    from copy import deepcopy

    from kernelverdict.dispatch import strict_trial

    data = load(ROOT / "paired" / "grid" / "operator" / "record.json")
    t = data["trials"][data["winner"]]
    assert strict_trial(data, t)
    previous = load(ROOT / "counters.json")
    assert t["resources"]["cubin_sha256"] == [previous["binary_sha256"]]
    corrupt = deepcopy(t)
    corrupt["resources"]["cubin_sha256"] = ["0" * 64]
    assert not strict_trial(data, corrupt)
    phases = t["diagnostics"]["checks"]["initcheck"]["phases"]
    del phases["normal"]
    assert not strict_trial(data, t)
    phases["normal"] = phases["guarded"]
    assert not strict_trial(data, t)


def test_observed_memory_rejection():
    d = load(ROOT / "initcheck-budget-rejection.json")
    assert d["winner"] == "eager" and d["policy"]["strict"]
    for trial in d["trials"].values():
        assert trial["status"] == "rejected" and trial["gate"] == "sanitizer"
        check = trial["diagnostics"]["checks"]["initcheck"]
        assert check["returncode"] and "MemoryError" in check["target"]
