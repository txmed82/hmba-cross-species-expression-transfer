import pandas as pd

from scripts.audit_abc_hmba_aligned_marker_transfer import (
    MARKER_GENES,
    build_report_from_frame,
    marker_payload,
    merge_hmba_tables,
)


def test_merge_hmba_tables_attaches_species_and_roi_labels() -> None:
    expression = pd.DataFrame(
        {
            "cell_label": ["c1"],
            **{gene: [float(idx)] for idx, gene in enumerate(MARKER_GENES, start=1)},
        }
    )
    metadata = pd.DataFrame({"cell_label": ["c1"], "donor_label": ["H1"], "library_label": ["L1"]})
    library = pd.DataFrame(
        {"library_label": ["L1"], "donor_label": ["H1"], "region_of_interest_label": ["GPe"]}
    )
    donor = pd.DataFrame(
        {
            "donor_label": ["H1"],
            "species_genus": ["Human"],
            "species_scientific_name": ["Homo sapiens"],
        }
    )

    merged = merge_hmba_tables(expression, metadata, library, donor)

    assert merged.loc[0, "species_genus"] == "Human"
    assert merged.loc[0, "region_of_interest_label"] == "GPe"
    assert merged.loc[0, "marker_total"] == sum(range(1, len(MARKER_GENES) + 1))


def test_marker_payload_balances_roi_labels() -> None:
    frame = pd.DataFrame(
        {
            "species_genus": ["Human"] * 6,
            "species_scientific_name": ["Homo sapiens"] * 6,
            "region_of_interest_label": ["GPe", "GPe", "GPe", "CaB", "CaB", "CaB"],
            "donor_label": ["H1", "H1", "H2", "H1", "H2", "H2"],
            "marker_total": [1, 2, 3, 4, 5, 6],
            **{gene: [1, 2, 3, 4, 5, 6] for gene in MARKER_GENES},
        }
    )

    payload = marker_payload(frame, species="Human", roi0="GPe", roi1="CaB", max_rows=4, seed=0)

    assert payload.name == "Human_GPe_vs_CaB"
    assert payload.x.shape == (4, len(MARKER_GENES) + 1)
    assert payload.y.tolist().count(0) == 2
    assert payload.y.tolist().count(1) == 2


def test_build_report_from_frame_surfaces_bidirectional_candidate() -> None:
    rows = []
    for species, offset in [("Human", 0.0), ("Macaque", 0.2)]:
        sci = "Homo sapiens" if species == "Human" else "Macaca mulatta"
        for donor in ["a", "b"]:
            for roi, label in [("GPe", 0), ("CaB", 1)]:
                for idx in range(24):
                    marker_value = float(label) * 5.0 + offset + ((idx % 7) - 3) * 0.2
                    rows.append(
                        {
                            "species_genus": species,
                            "species_scientific_name": sci,
                            "region_of_interest_label": roi,
                            "donor_label": f"{species}_{donor}",
                            "marker_total": 1.0,
                            **{
                                gene: marker_value if gene == "AQP4" else ((idx % 11) - 5) * 0.1
                                for gene in MARKER_GENES
                            },
                        }
                    )
    frame = pd.DataFrame(rows)

    report = build_report_from_frame(
        frame,
        roi_pairs=[("GPe", "CaB")],
        species_pairs=[("Human", "Macaque")],
        max_rows_per_species=96,
        min_cells_per_class=20,
        min_delta=0.01,
        min_target_improvement=0.55,
        l2=1.0,
        seed=0,
        top_n=5,
    )

    assert report["summary"]["decision"] == "candidate"
    assert report["summary"]["n_candidates"] == 2
    assert report["summary"]["candidate_roi_pairs"] == ["GPe_vs_CaB"]
