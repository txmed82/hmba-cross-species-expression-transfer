import argparse
import json
from pathlib import Path

from scripts.audit_hmba_full_expression_claim import build_audit, markdown_report, write_outputs


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


def test_build_audit_accepts_package_and_manuscript_draft(tmp_path: Path) -> None:
    package = tmp_path / "package.json"
    draft = tmp_path / "draft.json"
    write_json(
        package,
        {
            "summary": {
                "decision": "hmba_full_expression_publication_candidate_package",
                "n_passed_pairs": 3,
                "n_robust_pairs": 3,
                "n_seeds": 10,
            },
            "pair_table": [
                {"pair": "a", "target_shuffle_candidate_count": 0},
                {"pair": "b", "target_shuffle_candidate_count": 0},
                {"pair": "c", "target_shuffle_candidate_count": 0},
            ],
            "methods_snapshot": {
                "excluded_marker_genes": ["DRD1", "DRD2"],
                "negative_controls": ["source donor held out", "target ROI labels shuffled within donor"],
            },
        },
    )
    write_json(
        draft,
        {
            "summary": {"decision": "hmba_full_expression_manuscript_result_draft", "n_result_pairs": 3},
            "limitations": ["This is not a trained neural foundation model result."],
        },
    )

    audit = build_audit(argparse.Namespace(package=package, manuscript_draft=draft))

    assert audit["summary"]["decision"] == "hmba_claim_audit_passed"
    assert audit["summary"]["claim_ready"] is True
    assert not audit["summary"]["blockers"]
    assert "human-macaque" in audit["approved_claim"]


def test_build_audit_blocks_missing_limitations(tmp_path: Path) -> None:
    package = tmp_path / "package.json"
    draft = tmp_path / "draft.json"
    write_json(
        package,
        {
            "summary": {
                "decision": "hmba_full_expression_publication_candidate_package",
                "n_passed_pairs": 3,
                "n_robust_pairs": 3,
                "n_seeds": 10,
            },
            "pair_table": [{"pair": "a", "target_shuffle_candidate_count": 0}],
            "methods_snapshot": {"excluded_marker_genes": ["DRD1"], "negative_controls": []},
        },
    )
    write_json(draft, {"summary": {"decision": "hmba_full_expression_manuscript_result_draft"}, "limitations": []})

    audit = build_audit(argparse.Namespace(package=package, manuscript_draft=draft))

    assert audit["summary"]["decision"] == "hmba_claim_audit_failed"
    assert "manuscript draft must state that this is not a trained neural foundation model result" in audit["summary"]["blockers"]


def test_write_outputs_creates_claim_audit_files(tmp_path: Path) -> None:
    audit = {
        "summary": {"decision": "hmba_claim_audit_passed", "claim_ready": True, "blockers": []},
        "approved_claim": "claim",
        "evidence_checks": [{"check": "package", "status": "passed", "evidence": "ok"}],
        "limitations": ["limitation"],
        "next_action": "Assemble skeleton.",
    }
    output_json = tmp_path / "audit.json"
    output_md = tmp_path / "audit.md"

    write_outputs(audit, output_json, output_md)

    assert output_json.exists()
    assert output_md.exists()
    assert "hmba_claim_audit_passed" in markdown_report(audit)
