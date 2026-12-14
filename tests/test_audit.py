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
    root = ROOT / "long"
    assert audit(root, 300) == load(root / "summary.json")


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


def test_systems_and_instruction_evidence():
    system = load(ROOT / "systems.json")
    graph = load(ROOT / "paired" / "grid" / "graph" / "graph.json")
    arch = load(ROOT / "architecture.json")
    assert system["key"] == graph["key"] == arch["observed"]["key"]
    assert system["route"] == graph["route"] != "eager"
    for name in ("eager", "routed"):
        kernels = system["ranges"]["kv." + name]["kernels"]
        assert len(kernels) == len(graph["timings"][name]["activity"]["events"])
        assert all(k["duration_ns"] > 0 for k in kernels)
        assert system["relative_l2"][name] < 1e-4
    event = system["ranges"]["kv.routed"]["kernels"][0]
    assert event["name"] == "reduce_row"
    assert event["dynamic_shared_bytes"] == 16 and event["registers_per_thread"] == 39
    assert (
        arch["observed"]["images"][system["route"]]["sha256"]
        == load(ROOT / "counters.json")["binary_sha256"]
    )
    for dtype in ("fp16", "bf16"):
        assert any(
            op.startswith("HMMA.") for op in arch["observed"][dtype]["static_opcodes"]
        )
    controls = arch["compile_only"]
    assert controls["tensor_map_2d"]["sm_120"]["accepted"]
    for name, control in [("wgmma_fp16", "sm_90a"), ("tcgen05_tmem_alloc", "sm_100a")]:
        assert (
            controls[name][control]["accepted"]
            and not controls[name]["sm_120"]["accepted"]
        )


def test_release_matrices():
    import runpy

    check = runpy.run_path("experiments/check_matrix.py")["check"]
    for name in ("evaluation", "qualification"):
        root = ROOT / name
        result = check(root, Path("benchmarks") / (name + ".json"))
        assert result == load(root / "checked.json")
    assert result["tools"] == 4 * result["jobs"] == 56
    assert result["activities"] > 0


def test_mixed_routes_and_held_out_fallback():
    import runpy

    from kernelverdict.timing import robust_win, summary

    study = runpy.run_path("experiments/route_study.py")
    result = load(ROOT / "route-study.json")
    root = ROOT / "evaluation"
    assert result["fit_rows"] == list(study["TRAIN"])
    assert result["holdout_rows"] == study["HOLDOUT"] == 777
    records = [load(root / f"shape-{m}" / "record.json") for m in result["fit_rows"]]
    assert study["fit"](records) == (result["fixed"], result["fit_mean_wall_us"])
    assert [x["route"] for x in result["shapes"]] == [r["winner"] for r in records] + [
        "eager"
    ]
    records.append(load(root / "holdout" / "record.json"))
    for record, shape in zip(records, result["shapes"], strict=True):
        assert record["code"] == result["code"]
        assert record["key"] == shape["key"] and record["workload"]["m"] == shape["m"]
        assert record["trials"][result["fixed"]]["status"] == "verified"
        assert set(shape["errors"]) == {"eager", "fixed", "routed"}
    timings = result["timings"]
    for t in timings.values():
        for clock in ("event_us", "wall_us"):
            assert len(t[clock]["samples"]) == 31
            assert summary(t[clock]["samples"]) == t[clock]
    assert result["routed_win"] == {
        k: robust_win(timings[k], timings["routed"]) for k in ("fixed", "eager")
    }


def test_readme_plot_matches_records():
    import runpy

    render = runpy.run_path("experiments/plot_graphs.py")["render"]
    assert render() == (ROOT / "graph-comparison.svg").read_text()


def test_installed_wheel_search_dispatch_and_native_replay():
    from kernelverdict.contracts import Workload
    from kernelverdict.dispatch import strict_trial
    from kernelverdict.proposals import validate_live
    from kernelverdict.timing import robust_win, summary
    from kernelverdict.tuning import Policy, select

    root = ROOT / "installed"
    op = load(root / "operator/record.json")
    graph = load(root / "graph/graph.json")
    native = load(root / "replay.json")
    for field in ("code", "workload", "hardware", "key", "host_clock"):
        assert op[field] == graph[field]
    assert op["code"] == load(ROOT / "qualification/checked.json")["code"]
    policy = Policy(**op["policy"])
    assert policy.strict and policy.profile and policy.inductor
    assert policy.method == "llm" and policy.budget == 1
    (name,) = op["trials"]
    validate_live(
        Workload(**op["workload"]), op["hardware"], policy, op["proposal"], (name,)
    )
    trial = op["trials"][name]
    assert trial["status"] == "verified" and strict_trial(op, trial)
    assert native["physical_gpu_match"] and native["matched_launches"] == 2
    assert native["candidate"] == name and native["platform"] == "win32"
    assert trial["resources"]["cubin_sha256"] == [native["binary_sha256"]]
    assert native["output_sha256"] == load(ROOT / "counters.json")["output_sha256"]
    assert select(op["timings"], [name]) == op["winner"] == graph["route"]
    assert graph["strict"] and graph["seed"] != policy.seed
    assert graph["errors"]["routed"]["relative_l2"] < 1e-4
    for run, candidate in ((op, name), (graph, "routed")):
        assert not run["missing_evidence"] and run["batch"] == 300
        assert set(run["timings"]) == {"inductor", "eager", candidate}
        for row in run["timings"].values():
            activity = row["activity"]
            assert (
                activity["backend"] == "cupti"
                and activity["events"]
                and not activity["dropped"]
            )
            for key in ("event_us", "wall_us"):
                assert len(row[key]["samples"]) == 31
                assert summary(row[key]["samples"]) == row[key]
    t = graph["timings"]
    assert graph["comparisons"] == {
        k: robust_win(t[k], t["routed"]) for k in ("eager", "inductor")
    }
    assert graph["improved"] == (
        graph["route"] != "eager" and graph["comparisons"]["eager"]
    )
