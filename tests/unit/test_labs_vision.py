"""Vision Extraction Lab: field-level exact/fuzzy accuracy against ground truth with a fake vision model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from noelle.evaluation.labs import vision_lab
from noelle.evaluation.labs.common import LabConsentError, ModelTarget, write_report
from noelle.providers.base import NodeResponse, TelemetryRecord

TRUTH = {"invoice_number": "INV-001", "total": 1250000, "vendor": {"name": "PT Maju Jaya"}, "date": "2026-03-14",
         "items": [{"desc": "Kopi", "amount": 50000}]}

ANSWERS = {
    "perfect": "```json\n" + json.dumps(TRUTH) + "\n```",
    "sloppy": "Here you go: " + json.dumps({"invoice_number": "inv-001", "total": "Rp 1.250.000",
                                            "vendor": {"name": "PT Maju Jaya Tbk"},
                                            "items": [{"desc": "kopi", "amount": "50.000"}], "notes": "paid"}),
    "chatty": "I am sorry, I cannot read this document.",
}


class FakeVision:
    def __init__(self, provider_id: str, *, local: bool = True) -> None:
        self.id = provider_id
        self.name = provider_id
        self.is_local = local
        self.prompts: list[str] = []

    def execute(self, request: Any) -> NodeResponse:
        assert Path(request.image_path).is_file()
        self.prompts.append(request.prompt)
        return NodeResponse(output=ANSWERS[request.model], telemetry=TelemetryRecord(latency_ms=40.0, cost_usd=0.002),
                            provider_id=self.id, model_id=request.model)


def _cases(tmp_path: Path) -> Path:
    folder = tmp_path / "invoices"
    folder.mkdir()
    for name in ("a", "b"):
        (folder / f"{name}.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        (folder / f"{name}.json").write_text(json.dumps(TRUTH), encoding="utf-8")
    (folder / "orphan.png").write_bytes(b"\x89PNG")  # no ground truth: ignored
    return folder


def test_field_accuracy_exact_fuzzy_missing_extra(tmp_path: Path) -> None:
    provider = FakeVision("fake-vision")
    lab = vision_lab.VisionExtractionLab(provider_lookup={"fake-vision": provider}.get, power_monitor=None)
    assert lab.load_cases(_cases(tmp_path)) == 2
    targets = [ModelTarget("fake-vision", m, m.title()) for m in ("perfect", "sloppy", "chatty")]
    report = lab.run(targets)
    rows = {r["model"]: r for r in report.rows()}
    assert rows["Perfect"]["field_accuracy"] == 1.0 and rows["Perfect"]["json_rate"] == 1.0
    sloppy = rows["Sloppy"]
    # 6 flattened fields per image: invoice_number, total, vendor.name, date, items[0].desc, items[0].amount
    assert sloppy["field_accuracy"] == pytest.approx(4 / 6)
    assert sloppy["fuzzy_accuracy"] == pytest.approx(5 / 6)  # "PT Maju Jaya Tbk" is close enough
    assert sloppy["numeric_fidelity"] == 1.0
    assert sloppy["missing"] == 2 and sloppy["extra"] == 2  # date missing, "notes" extra (per image)
    assert rows["Chatty"]["field_accuracy"] == 0.0 and rows["Chatty"]["json_rate"] == 0.0
    assert rows["Chatty"]["missing"] == 12
    assert rows["Perfect"]["cost_usd"] == pytest.approx(0.004)
    assert "invoice_number" in provider.prompts[0] and "items" in provider.prompts[0]

    markdown = write_report(tmp_path / "vision.md", report).read_text(encoding="utf-8")
    assert "Field accuracy" in markdown and "Sloppy" in markdown
    data = json.loads(write_report(tmp_path / "vision.json", report).read_text(encoding="utf-8"))
    fields = {f["field"]: f for f in data["cases"][2]["comparison"]["fields"]}
    assert fields["date"]["missing"] is True and fields["notes"]["extra"] is True
    assert fields["vendor.name"]["fuzzy"] is True and fields["vendor.name"]["exact"] is False


def test_compare_fields_and_schema_helpers() -> None:
    result = vision_lab.compare_fields({"total": "1,250,000.00", "name": "acme"}, {"total": 1250000, "name": "ACME"})
    assert result.exact == 2 and result.missing == 0
    # A currency-formatted ground truth is numeric, not text.
    formatted = vision_lab.compare_fields({"total": 1250000}, {"total": "Rp 1.250.000"})
    assert formatted.exact == 1 and formatted.numeric_exact == 1
    assert vision_lab.compare_fields(None, {"a": 1}).parsed is False
    assert vision_lab.flatten({"a": {"b": 1}, "items": [{"x": 2}], "tags": ["t1", "t2"]}) == {
        "a.b": 1, "items[0].x": 2, "tags": ["t1", "t2"]}
    specs = vision_lab.parse_schema({"properties": {"total": {"type": "number", "description": "grand total"},
                                                    "vendor": {"type": "string"}}})
    assert [(s.name, s.kind) for s in specs] == [("total", "number"), ("vendor", "text")]
    assert [s.name for s in vision_lab.parse_schema("invoice_number, total\ndate")] == ["invoice_number", "total", "date"]
    prompt = vision_lab.build_prompt(specs)
    assert "total (number) — grand total" in prompt and "JSON" in prompt


def test_jsonl_cases_consent_and_errors(tmp_path: Path) -> None:
    image = tmp_path / "receipt.jpg"
    image.write_bytes(b"\xff\xd8\xff")
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(json.dumps({"id": "r1", "image": "receipt.jpg", "ground_truth": {"total": 12.5}}) + "\n",
                        encoding="utf-8")
    cloud = FakeVision("fake-cloud", local=False)
    lab = vision_lab.VisionExtractionLab(["total"], provider_lookup={"fake-cloud": cloud}.get, power_monitor=None)
    lab.load_cases(manifest)
    with pytest.raises(LabConsentError):
        lab.run([ModelTarget("fake-cloud", "perfect")])
    assert cloud.prompts == []

    class Failing:
        id = name = "failing"
        is_local = True

        def execute(self, request: Any) -> NodeResponse:
            return NodeResponse(output="", telemetry=TelemetryRecord(latency_ms=1.0), provider_id="failing",
                                model_id=request.model, is_error=True, error_message="vision model missing")

    failing = vision_lab.VisionExtractionLab(provider_lookup={"failing": Failing()}.get, power_monitor=None)
    failing.load_cases(manifest)
    report = failing.run([ModelTarget("failing", "m")])
    assert report.cases[0].error == "vision model missing"
    assert report.rows()[0]["field_accuracy"] == 0.0 and report.rows()[0]["errors"] == 1

    from noelle.evaluation.labs.common import LabInputError

    with pytest.raises(LabInputError):
        vision_lab.VisionExtractionLab().load_cases(tmp_path / "empty-folder-does-not-exist.jsonl")
