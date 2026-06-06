import argparse
import json
from pathlib import Path

from scripts.build_hmba_full_expression_manuscript_skeleton import build_skeleton, markdown_report, write_outputs


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n")


def test_build_skeleton_uses_audited_claim_and_draft_sections(tmp_path: Path) -> None:
    claim = tmp_path / "claim.json"
    draft = tmp_path / "draft.json"
    package = tmp_path / "package.json"
    write_json(
        claim,
        {
            "approved_claim": "Audited human-macaque claim.",
            "summary": {"decision": "hmba_claim_audit_passed", "claim_ready": True},
            "limitations": ["Not a trained neural foundation model result."],
        },
    )
    write_json(
        draft,
        {
            "title": "HMBA transfer title",
            "lead_result": "Lead result.",
            "result_paragraphs": ["Result paragraph."],
            "methods_notes": ["Method note."],
            "figure_captions": ["Figure caption."],
            "limitations": ["Draft limitation."],
        },
    )
    write_json(
        package,
        {
            "summary": {"n_passed_pairs": 3, "n_seeds": 10},
            "pair_table": [{"pair": "Human_CaH_vs_STH_full->Macaque_CaH_vs_STH_full", "roi_pair": "CaH_vs_STH"}],
        },
    )

    skeleton = build_skeleton(argparse.Namespace(claim_audit=claim, manuscript_draft=draft, package=package))

    assert skeleton["summary"]["decision"] == "hmba_arxiv_manuscript_skeleton_ready"
    assert skeleton["approved_claim"] == "Audited human-macaque claim."
    assert "Abstract" in skeleton["sections"]
    assert "Results" in skeleton["sections"]
    assert "Not a trained neural foundation model" in skeleton["sections"]["Limitations"]


def test_write_outputs_creates_manuscript_skeleton_files(tmp_path: Path) -> None:
    skeleton = {
        "title": "Title",
        "summary": {"decision": "hmba_arxiv_manuscript_skeleton_ready"},
        "approved_claim": "Claim",
        "sections": {"Abstract": "Abstract text.", "Results": "Result text."},
        "figure_plan": ["Figure 1."],
        "table_plan": ["Table 1."],
    }
    output_json = tmp_path / "skeleton.json"
    output_md = tmp_path / "skeleton.md"

    write_outputs(skeleton, output_json, output_md)

    assert output_json.exists()
    assert output_md.exists()
    assert "## Abstract" in markdown_report(skeleton)
