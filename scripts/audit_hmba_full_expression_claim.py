"""Audit whether the HMBA full-expression result is safely claimable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACKAGE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_MANUSCRIPT_DRAFT_JSON = REPO_ROOT / "docs/hmba_full_expression_manuscript_results.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_full_expression_claim_audit.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_full_expression_claim_audit.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def check(condition: bool, name: str, passed: str, failed: str, blockers: list[str]) -> dict:
    if condition:
        return {"check": name, "status": "passed", "evidence": passed}
    blockers.append(failed)
    return {"check": name, "status": "failed", "evidence": failed}


def has_foundation_model_limitation(draft: dict) -> bool:
    text = " ".join(str(item).lower() for item in draft.get("limitations", []))
    return "not a trained neural foundation model" in text


def build_audit(args: argparse.Namespace) -> dict:
    package = read_json(args.package)
    draft = read_json(args.manuscript_draft)
    blockers: list[str] = []
    package_summary = package.get("summary", {})
    draft_summary = draft.get("summary", {})
    pair_table = package.get("pair_table", [])
    methods = package.get("methods_snapshot", {})
    evidence_checks = [
        check(
            package_summary.get("decision") == "hmba_full_expression_publication_candidate_package",
            "publication_candidate_package",
            "package decision is hmba_full_expression_publication_candidate_package",
            "HMBA package has not been promoted to publication-candidate status",
            blockers,
        ),
        check(
            draft_summary.get("decision") == "hmba_full_expression_manuscript_result_draft",
            "manuscript_result_draft",
            "manuscript result draft exists",
            "HMBA manuscript result draft is missing or incomplete",
            blockers,
        ),
        check(
            int(package_summary.get("n_passed_pairs", 0) or 0) >= 3,
            "passed_pairs",
            f"{package_summary.get('n_passed_pairs', 0)} promoted pairs passed controls",
            "fewer than three promoted HMBA pairs passed controls",
            blockers,
        ),
        check(
            int(package_summary.get("n_seeds", 0) or 0) >= 10,
            "seed_robustness",
            f"{package_summary.get('n_seeds', 0)} seeds tested",
            "HMBA full-expression result has not passed a 10-seed robustness audit",
            blockers,
        ),
        check(
            pair_table and all(int(row.get("target_shuffle_candidate_count", 1) or 0) == 0 for row in pair_table),
            "target_roi_shuffle_negative_control",
            "all promoted pairs have zero target ROI-label shuffle candidates",
            "one or more promoted pairs produced target ROI-label shuffle candidates",
            blockers,
        ),
        check(
            bool(methods.get("excluded_marker_genes")),
            "marker_gene_exclusion",
            "marker-seed genes were excluded from full-expression validation",
            "marker-gene exclusion is not documented in the package",
            blockers,
        ),
        check(
            has_foundation_model_limitation(draft),
            "claim_scope_limitation",
            "draft explicitly states this is not a trained neural foundation model result",
            "manuscript draft must state that this is not a trained neural foundation model result",
            blockers,
        ),
    ]
    claim_ready = not blockers
    return {
        "approved_claim": (
            "ABC HMBA full-expression readouts support seed-robust human-macaque basal-ganglia ROI transfer, "
            "especially caudate-vs-subthalamic contrasts, after marker-gene exclusion and donor/ROI negative controls."
        ),
        "summary": {
            "decision": "hmba_claim_audit_passed" if claim_ready else "hmba_claim_audit_failed",
            "claim_ready": claim_ready,
            "blockers": blockers,
        },
        "evidence_checks": evidence_checks,
        "limitations": draft.get("limitations", []),
        "next_action": (
            "Assemble the complete HMBA-focused arXiv manuscript skeleton."
            if claim_ready
            else "Fix claim blockers before assembling the HMBA manuscript skeleton."
        ),
    }


def markdown_report(audit: dict) -> str:
    lines = [
        "# HMBA Full-Expression Claim Audit",
        "",
        f"- decision: `{audit['summary']['decision']}`",
        f"- claim ready: `{audit['summary']['claim_ready']}`",
        f"- approved claim: {audit['approved_claim']}",
        f"- next action: {audit['next_action']}",
        "",
        "## Evidence Checks",
        "",
        "| check | status | evidence |",
        "|---|---|---|",
    ]
    for row in audit["evidence_checks"]:
        lines.append(f"| {row['check']} | {row['status']} | {row['evidence']} |")
    lines.extend(["", "## Blockers", ""])
    if audit["summary"]["blockers"]:
        lines.extend(f"- {blocker}" for blocker in audit["summary"]["blockers"])
    else:
        lines.append("- none")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in audit["limitations"])
    return "\n".join(lines) + "\n"


def write_outputs(audit: dict, output_json: Path, output_md: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    output_md.write_text(markdown_report(audit))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--manuscript-draft", type=Path, default=DEFAULT_MANUSCRIPT_DRAFT_JSON)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = build_audit(args)
    write_outputs(audit, args.output_json, args.output_md)
    print(json.dumps(audit["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
