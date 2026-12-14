"""Parse an allowlisted subset of the actual NCU export. Never load GPU code here."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

ROOT = Path("results/audit")
parse = runpy.run_path("scripts/counters.py")["parse"]
replay = runpy.run_path("scripts/replay.py")["replay"]
raw = (ROOT / "counter-fields.csv").read_text()
expected = json.loads((ROOT / "counters.json").read_text())
scope = {"threads": 128, "m": 2048, "device": expected["device"], "cc": expected["cc"]}


def test_recorded_csv():
    record = parse(raw, scope)
    assert record == {k: expected[k] for k in record}


@pytest.mark.parametrize(
    "bad",
    [
        raw.replace('"ns"', '"us"'),
        raw.replace("95.56", "nan"),
        raw.replace("1,04,032", "1,2"),
        raw.replace("reduce_row", "other"),
        raw + "\n" + raw.splitlines()[-1],
        "==ERROR==\n" + raw,
    ],
)
def test_missing_ambiguous_or_incorrect_counters(bad):
    with pytest.raises(ValueError):
        parse(bad, scope)


@pytest.mark.parametrize(
    "change", [{"device": "other"}, {"cc": "9.0"}, {"threads": 64}, {"m": 64}]
)
def test_reject_wrong_launch(change):
    with pytest.raises(ValueError):
        parse(raw, {**scope, **change})


def test_wrong_pin_or_bad_input_stops_before_driver(tmp_path):
    manifest = tmp_path / "launch.json"
    manifest.write_text(
        json.dumps(
            {
                "m": 1,
                "n": 2,
                "shared": 0,
                "threads": 32,
                "files": {"code.cubin": "0" * 64},
            }
        )
    )
    (tmp_path / "code.cubin").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="manifest"):
        replay(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="corrupt"):
        replay(tmp_path, hashlib.sha256(manifest.read_bytes()).hexdigest())
