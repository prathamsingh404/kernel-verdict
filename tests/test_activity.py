from kernelverdict.activity import chrome_trace


def test_trace_units():
    raw = [
        {
            "name": "point",
            "device": 0,
            "stream": 1,
            "duration_ns": 3140,
            "start_ns": 1010,
            "block": [32, 1, 1],
        }
    ]
    row = chrome_trace(raw)["traceEvents"][0]
    assert (
        row["dur"] == 3.14 and row["ts"] == 1.01 and row["args"]["block"] == [32, 1, 1]
    )
