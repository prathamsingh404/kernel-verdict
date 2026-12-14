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
