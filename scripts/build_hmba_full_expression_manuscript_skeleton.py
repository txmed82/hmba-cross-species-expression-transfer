"""Build a complete HMBA-focused arXiv manuscript skeleton from audited evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLAIM_AUDIT_JSON = REPO_ROOT / "docs/hmba_full_expression_claim_audit.json"
DEFAULT_MANUSCRIPT_DRAFT_JSON = REPO_ROOT / "docs/hmba_full_expression_manuscript_results.json"
DEFAULT_PACKAGE_JSON = REPO_ROOT / "docs/hmba_full_expression_publication_candidate.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs/hmba_full_expression_arxiv_manuscript_skeleton.json"
DEFAULT_OUTPUT_MD = REPO_ROOT / "docs/hmba_full_expression_arxiv_manuscript_skeleton.md"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def build_abstract(claim: dict, draft: dict, package: dict) -> str:
    summary = package["summary"]
    return (
        "Cross-species cell-atlas analyses need evidence that homologous anatomical distinctions can be recovered "
        "without relying on a hand-picked marker panel. Here we use aligned ABC HMBA full-expression data to test "
        "whether basal-ganglia ROI identity transfers between human and macaque. "
        f"{draft['lead_result']} The promoted claim is: {claim['approved_claim']} "
        "The result should be framed as a molecular/anatomical transfer finding, not as a trained neural foundation "
        f"model; it currently covers {summary['n_passed_pairs']} promoted transfer directions across "
        f"{summary['n_seeds']} seeds."
    )


def build_intro() -> str:
    return (
        "The motivating question is whether cross-species neural or anatomical structure can be identified in a way "
        "that is strong enough to support a standalone paper. Earlier neural-population scans produced useful negative "
        "controls and near misses, but the strongest evidence in the current worktree comes from ABC HMBA aligned "
        "human and macaque basal-ganglia expression. The manuscript should therefore be framed around cross-species "
        "molecular/anatomical transfer in a cell-atlas setting."
    )


def build_methods(draft: dict) -> str:
    return "\n".join(f"- {note}" for note in draft["methods_notes"])


def build_results(draft: dict) -> str:
    return "\n\n".join(draft["result_paragraphs"])


def build_discussion(claim: dict) -> str:
    return (
        "The audited result supports a narrow but concrete cross-species claim: "
        f"{claim['approved_claim']} The caudate-vs-subthalamic signal is biologically plausible as a basal-ganglia "
        "anatomical contrast and survives several controls that reject simpler explanations based on marker reuse, "
        "total selected-gene expression, donor identity, or target-label leakage. The discussion should emphasize "
        "that this is a publication candidate because it is robust, falsifiable, and tightly scoped."
    )


def build_limitations(claim: dict, draft: dict) -> str:
    limitations = list(dict.fromkeys([*claim.get("limitations", []), *draft.get("limitations", [])]))
    return "\n".join(f"- {item}" for item in limitations)


def build_skeleton(args: argparse.Namespace) -> dict:
    claim = read_json(args.claim_audit)
    draft = read_json(args.manuscript_draft)
    package = read_json(args.package)
    claim_ready = bool(claim.get("summary", {}).get("claim_ready"))
    sections = {
        "Abstract": build_abstract(claim, draft, package),
        "Introduction": build_intro(),
        "Methods": build_methods(draft),
        "Results": build_results(draft),
        "Discussion": build_discussion(claim),
        "Limitations": build_limitations(claim, draft),
    }
    figure_captions = draft.get("figure_captions", [])
    return {
        "title": draft["title"],
        "approved_claim": claim["approved_claim"],
        "summary": {
            "decision": "hmba_arxiv_manuscript_skeleton_ready" if claim_ready else "hmba_arxiv_manuscript_skeleton_blocked",
            "claim_ready": claim_ready,
            "n_sections": len(sections),
            "n_figures": len(figure_captions),
        },
        "sections": sections,
        "figure_plan": figure_captions,
        "table_plan": [
            "Table 1. Promoted HMBA full-expression transfer pairs with validation AUC, donor-heldout AUC, controls, and top selected genes.",
            "Supplementary Table 1. Per-seed candidate counts and robust-pair recurrence.",
        ],
        "source_artifacts": {
            "claim_audit": str(args.claim_audit),
            "manuscript_draft": str(args.manuscript_draft),
            "publication_candidate_package": str(args.package),
        },
    }


def markdown_report(skeleton: dict) -> str:
    lines = [
        f"# {skeleton['title']}",
        "",
        f"- decision: `{skeleton['summary']['decision']}`",
        f"- approved claim: {skeleton['approved_claim']}",
        "",
    ]
    for title, text in skeleton["sections"].items():
        lines.extend([f"## {title}", "", text, ""])
    lines.extend(["## Figure Plan", ""])
    lines.extend(f"- {caption}" for caption in skeleton["figure_plan"])
    lines.extend(["", "## Table Plan", ""])
    lines.extend(f"- {table}" for table in skeleton["table_plan"])
    return "\n".join(lines) + "\n"


def write_outputs(skeleton: dict, output_json: Path, output_md: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(skeleton, indent=2, sort_keys=True) + "\n")
    output_md.write_text(markdown_report(skeleton))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-audit", type=Path, default=DEFAULT_CLAIM_AUDIT_JSON)
    parser.add_argument("--manuscript-draft", type=Path, default=DEFAULT_MANUSCRIPT_DRAFT_JSON)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_JSON)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    skeleton = build_skeleton(args)
    write_outputs(skeleton, args.output_json, args.output_md)
    print(json.dumps(skeleton["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
