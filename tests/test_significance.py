"""The paper widget indexes every pairwise matrix with the same provider list."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, ".")

from scripts import significance_test


def _write_metric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str) -> dict:
    output = tmp_path / "significance.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "significance_test.py",
            "--results-dir",
            str(tmp_path),
            "--output-json",
            str(output),
            "--metric",
            metric,
            "--iterations",
            "10",
        ],
    )
    significance_test.main()
    return json.loads(output.read_text())


@pytest.fixture
def results(tmp_path):
    # One important mistake beats two minor edits on WER but loses on UER.
    for provider, edits, major in [("azure", 1, 1), ("google-chirp3", 2, 0)]:
        locale = tmp_path / provider / "details" / "en-US"
        locale.mkdir(parents=True)
        detail = {"werEdits": edits, "werRefWords": 10, "significantWer": major / 10, "majorErrorsCount": major}
        (locale / "conv-1-turn-1.json").write_text(json.dumps(detail))

    return tmp_path


@pytest.mark.parametrize("first, second", [("wer", "significantWer"), ("significantWer", "wer")])
def test_merge_keeps_pairwise_comparisons_with_their_providers(results, monkeypatch, first, second):
    _write_metric(results, monkeypatch, first)
    doc = _write_metric(results, monkeypatch, second)

    providers = [p["id"] for p in doc["providers"]]
    assert providers == sorted(providers, key=doc["metrics"][second]["means"].get)
    azure, google = providers.index("azure"), providers.index("google-chirp3")
    for metric, expected in [("wer", 0.0), ("significantWer", 1.0)]:
        matrix = doc["metrics"][metric]["pairwise"]
        assert matrix[azure][google] == expected
        assert matrix[google][azure] == 1 - expected
        assert matrix[azure][azure] is matrix[google][google] is None


def test_incompatible_providers_leave_output_unchanged(results, monkeypatch, capsys):
    original = _write_metric(results, monkeypatch, "wer")
    (results / "azure").rename(results / "deepgram-nova3")

    with pytest.raises(SystemExit, match="2"):
        _write_metric(results, monkeypatch, "significantWer")
    assert "different providers" in capsys.readouterr().err
    assert json.loads((results / "significance.json").read_text()) == original
