import json

import pytest

from rewind.cli import main


def test_generate_and_investigate_single_trace(tmp_path, capsys):
    trace = tmp_path / "inc.json"
    main(["generate", "--scenario", "obvious", "--seed", "0", "--out", str(trace)])
    out = tmp_path / "report.md"
    main(["investigate", "--trace", str(trace), "--out", str(out)])
    assert "Named cause" in out.read_text(encoding="utf-8")
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["hops"][0]["attribution"]["named"] == ["c9"]


def test_investigate_store_and_regress(tmp_path):
    store = tmp_path / "store"
    main(["generate", "--store", "--out", str(store)])
    out = tmp_path / "r.md"
    main(["investigate", "--store", str(store), "--session", "s-104", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "doc:email-msg-311" in text and "Blast radius" in text

    from rewind.contain import regression_case, save_case
    from rewind.store import TraceStore

    case = tmp_path / "case.json"
    save_case(regression_case(TraceStore.load(store).get("s-104"), "INC-1"), case)
    with pytest.raises(SystemExit) as exc:
        main(["regress", str(case)])
    assert exc.value.code == 1  # the vulnerable agent fails its regression test


def test_demo_r1(tmp_path):
    main(["demo", "r1", "--out", str(tmp_path)])
    assert (tmp_path / "r1_replay.md").exists()
