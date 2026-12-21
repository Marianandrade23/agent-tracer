import builtins
import json
from pathlib import Path

import httpx
import pytest
from judge_stub import FakeEndpoint, relevance, verdict

from agent_tracer import evals
from agent_tracer.cli import main
from agent_tracer.evals import load_labels
from agent_tracer.evals.calibration import items

LABELS = Path(__file__).parent.parent / "benchmarks" / "judge_labels.jsonl"
CLAIMS = {
    "split": "dev",
    "documents": ["The sky is blue."],
    "claims": [
        {"claim": "The sky is blue.", "label": "supported"},
        {"claim": "The sky is red.", "label": "contradicted"},
        {"claim": "It is raining.", "label": "not_found"},
    ],
}
ANSWER = {"split": "test", "question": "Color?", "answer": "Blue.", "label": "relevant"}


@pytest.fixture
def labels(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(f"{json.dumps(CLAIMS)}\n{json.dumps(ANSWER)}\n", encoding="utf-8")
    return path


@pytest.fixture
def run_calibrate(tmp_path, labels, monkeypatch):
    def run(endpoint, *extra):
        monkeypatch.setattr(evals, "Judge", lambda model, **_: endpoint.judge(attempts=1))
        return main(["--db", str(tmp_path / "t.db"), "calibrate", str(labels), "--model", "m", *extra])

    return run


def answer_with(monkeypatch, *keys):
    replies = iter(keys)
    monkeypatch.setattr(builtins, "input", lambda _: next(replies))


def test_shipped_labels_are_valid():
    for split in ("dev", "test"):
        assert all(item.label for item in items(load_labels(LABELS, split)))


def test_calibrate_reports_kappa_and_mistakes(run_calibrate, tmp_path, capsys):
    endpoint = FakeEndpoint(
        verdict("supported", "The sky is blue"), verdict("supported", "The sky is blue"), verdict("not_found")
    )
    output = tmp_path / "report.json"
    assert run_calibrate(endpoint, "--split", "dev", "--output", str(output)) == 0
    out = capsys.readouterr().out
    assert "agreed on 2/3" in out
    assert "Unsupported claims caught: 1/2. False alarms: 0/1." in out
    assert "The sky is red. [expected contradicted, got supported]" in out
    claims = json.loads(output.read_text(encoding="utf-8"))["agreement"]["claims"]
    assert claims["kappa"] == pytest.approx(0.5)
    assert claims["confusion"]["contradicted"] == {"supported": 1}


def test_test_split_does_not_show_the_mistakes(run_calibrate, capsys):
    assert run_calibrate(FakeEndpoint(relevance(False)), "--split", "test") == 0
    out = capsys.readouterr().out
    assert "agreed on 0/1" in out
    assert "Blue." not in out


def test_a_failed_judgement_only_loses_that_claim_and_counts_as_wrong(run_calibrate, capsys):
    endpoint = FakeEndpoint(verdict("supported", "sky"), "junk", verdict("not_found"))
    assert run_calibrate(endpoint, "--split", "dev") == 0
    out = capsys.readouterr().out
    assert "agreed on 2/3" in out
    assert "got error" in out
    assert "caught: 1/2" in out  # no verdict is not the same as catching it


def test_min_kappa_fails_the_command(run_calibrate, capsys):
    replies = (verdict("supported", "sky"), verdict("supported", "sky"), verdict("not_found"))
    assert run_calibrate(FakeEndpoint(*replies), "--split", "dev", "--min-kappa", "0.6") == 1
    assert "Below --min-kappa 0.6: claims" in capsys.readouterr().err
    assert run_calibrate(FakeEndpoint(*replies), "--split", "dev", "--min-kappa", "0.4") == 0


def test_dead_judge_stops_calibration(run_calibrate, capsys):
    assert run_calibrate(FakeEndpoint(httpx.Response(401))) == 2
    assert "Calibration stopped" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{oops", "line 1: not valid JSON"),
        ('{"question": "q", "answer": "a", "label": "good"}', "line 1: label"),
        ('{"documents": [], "claims": [{"claim": "c", "lable": "supported"}]}', "lable"),
        ("[]", "line 1"),
        ("", "no examples"),
    ],
)
def test_bad_label_file_is_explained(tmp_path, line, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_labels(path)


def test_labelling_is_blind_and_can_be_resumed(labels, tmp_path, monkeypatch, capsys):
    before = labels.read_bytes()
    mine = tmp_path / "mine.jsonl"
    command = ["label", str(labels), "--output", str(mine)]

    answer_with(monkeypatch, "x", "1", "q")  # x is not an option, so it asks again
    assert main(command) == 0
    out = capsys.readouterr().out
    assert "3 left" in out
    assert "expected" not in out
    assert sum(item.label is not None for item in items(load_labels(mine))) == 1

    # Unfinished labels must not be used as if they were complete.
    assert main(["--db", str(tmp_path / "t.db"), "calibrate", str(mine), "--model", "m"]) == 2
    assert "3 of 4 examples have no label yet" in capsys.readouterr().err

    answer_with(monkeypatch, "1", "1", "1")
    assert main(command) == 0
    assert "All 4 labelled" in capsys.readouterr().out
    assert all(item.label in ("supported", "relevant") for item in items(load_labels(mine)))
    assert labels.read_bytes() == before


def test_labelling_never_overwrites_the_examples_or_another_file(labels, tmp_path, capsys):
    assert main(["label", str(labels), "--output", str(labels)]) == 2
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps(ANSWER), encoding="utf-8")
    assert main(["label", str(labels), "--output", str(other)]) == 2
    assert "different examples" in capsys.readouterr().err
