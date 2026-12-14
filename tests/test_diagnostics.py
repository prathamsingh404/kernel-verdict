from kernelverdict.diagnostics import CLEAN, RACE_CLEAN, clean_summary, complete


def test_tool_specific_clean_summaries():
    assert clean_summary("memcheck", CLEAN)
    assert clean_summary("initcheck", CLEAN)
    assert clean_summary("synccheck", CLEAN)
    assert clean_summary("racecheck", RACE_CLEAN)
    assert not clean_summary("racecheck", CLEAN)
    assert not clean_summary("memcheck", "")
    assert not clean_summary("initcheck", CLEAN + "\n" + CLEAN)
    assert not clean_summary("synccheck", "========= Warning: no launches\n" + CLEAN)
    assert not clean_summary("memcheck", "========= ERROR SUMMARY: 20 errors")
    assert not complete({"status": "pass", "checks": {}})


def test_cross_scope_rejection():
    from pathlib import Path

    from kernelverdict.dispatch import strict_trial
    from kernelverdict.evidence import load

    data = load(Path("results/audit/strict-add.json"))
    trial = next(iter(data["trials"].values()))
    diag = trial["diagnostics"]
    # A genuine clean log from another seed or binary must not unlock dispatch.
    assert complete(diag, diag["scope"])
    for change in (
        {"seed": 99},
        {"source_sha256": "different"},
        {"cubin_sha256": ["other"]},
    ):
        assert not complete(diag, {**diag["scope"], **change})
    assert not strict_trial(data, trial)
    trial["resources"]["cubin_sha256"] = ["1" * 64]
    assert not strict_trial(data, trial)
    del diag["checks"]["initcheck"]
    assert not complete(diag)


def test_large_initcheck_requires_two_distinct_phases():
    from kernelverdict.contracts import Workload
    from kernelverdict.diagnostics import marker, phases

    large = Workload("residual_rms", 2048, 2048)
    small = Workload("residual_rms", 17, 257)
    assert phases(large, "initcheck") == ("guarded", "normal")
    assert phases(large, "memcheck") == phases(small, "initcheck") == ("both",)
    assert marker({}, "initcheck", "guarded") != marker({}, "initcheck", "normal")
    assert marker({}, "memcheck", "both") != marker({}, "synccheck", "both")
