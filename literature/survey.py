"""The survey behind the table of unlearning methods. Frame: the 16 methods of OpenGU (arXiv:2501.02728, Section 2.4).

attack    what the paper uses as evidence that data were forgotten; None: no attack; "?": we could not read the paper
original  the result of the attack is also reported for the model before unlearning
retrain   the result of the attack is also reported for a model trained without the deleted data
python literature/survey.py  prints the rows of the table and the counts used in the text, and writes survey.json
"""

import json
from pathlib import Path

SURVEY = [
    (
        "GraphEraser",
        "CCS 2022",
        "membership",
        False,
        True,
        "Table 9: attack AUC against GraphEraser and against models retrained from scratch; the attacker reads the original and the unlearned model",
    ),
    (
        "GUIDE",
        "USENIX Sec. 2023",
        "membership",
        False,
        False,
        "Section 5.7, Table 5: AUC 48-56%, 'close to 50% (random guess)'; the attacker reads the original and the unlearned model",
    ),
    (
        "GraphRevoker",
        "WWW 2024",
        "injected data",
        True,
        True,
        "Appendix, Figure 3: F1 of the model without the injected nodes, with them and after unlearning them",
    ),
    (
        "GIF",
        "WWW 2023",
        "injected data",
        True,
        False,
        "Section 4.3, Figure 2: F1 on graphs with adversarial edges ('Corrupted') and after unlearning them",
    ),
    (
        "CGU",
        "ICLR 2023",
        "membership",
        True,
        True,
        "openreview.net/forum?id=fhcu4FBLciL, Figure 3(h), Figure 7 and Appendix A.2: attack of Olatunji et al. after deleting nodes of Cora, for the original model, CGU and a retrain; states that the attack still finds removed nodes after full retraining and that its use as a measure of unlearning is not clear; the preprint arXiv:2206.09140 runs no attack",
    ),
    (
        "CEU",
        "KDD 2023",
        "links",
        True,
        True,
        "full version at par.nsf.gov/servlets/purl/10506539, Tables 2, 3 and 8: AUC of StealLink on the removed edges with columns for the original model and for retraining; 'AUC close to 0.5 indicates that the model has removed the requested edges'; in the public code (kunwu522/certified_edge_unlearning, commit 1afbbff) the original model reads the graph with the removed edges and the retrain the graph without them",
    ),
    ("GST", "WWW 2023", None, False, False, "arXiv:2211.03216 reports no attack"),
    (
        "IDEA",
        "KDD 2024",
        "membership, links",
        False,
        False,
        "Table 2: AUC of MIA-Graph and StealLink after unlearning; 'a lower AUC score represents better unlearning performance'",
    ),
    (
        "ScaleGUN",
        "ICLR 2025",
        "membership, injected data",
        True,
        True,
        "Table 4: replay test with rows Origin and Retrain; Table 12: ratio of presence probabilities before and after, with a row for retraining; states that membership inference is not suitable",
    ),
    (
        "GNNDelete",
        "ICLR 2023",
        "membership",
        True,
        True,
        "Table 2 and Appendix C.1: ratio of presence probabilities before and after deletion, with a row for retraining (1.255 for DBLP and GCN, against 1.266 for GNNDelete)",
    ),
    (
        "MEGU",
        "AAAI 2024",
        "injected data",
        True,
        False,
        "Figure 2: accuracy with noisy edges; 'vanilla train' is trained on the noisy graph",
    ),
    (
        "SGU",
        "arXiv 2025",
        "membership, links, injected data",
        False,
        False,
        "Tables 1, 5 and 9, Figure 3 (arXiv:2501.11823): 'an AUC close to 0.5 implies complete forgetting'; the node attacker reads the original and the unlearned model",
    ),
    (
        "D2DGN",
        "arXiv 2023",
        "membership",
        True,
        True,
        "Table IV (arXiv:2309.16173): ratio of presence probabilities before and after, with a row for the retrained model (Gold)",
    ),
    ("GUKD", "ICICS 2023", "?", None, None, "not read: no free full text"),
    (
        "Projector",
        "AISTATS 2023",
        "membership",
        True,
        True,
        "Appendix A.2, Table 5 (arXiv:2302.08990): share of deleted nodes called untrained before unlearning, after retraining and after Projector",
    ),
    (
        "UtU",
        "WWW 2024",
        "membership",
        False,
        True,
        "Table 3: attack AUC after unlearning, with a column for retraining",
    ),
]


def main() -> None:
    mark = {True: "yes", False: "no", None: "?"}
    read = [r for r in SURVEY if r[2] != "?"]
    attack = [r for r in read if r[2]]
    counts = {
        "methods": len(SURVEY),
        "read": len(read),
        "attack": len(attack),
        "membership": sum("membership" in r[2] for r in attack),
        "links": sum("links" in r[2] for r in attack),
        "original": sum(r[3] for r in attack),
        "retrain": sum(r[4] for r in attack),
        "both": sum(r[3] and r[4] for r in attack),
        "neither": sum(not r[3] and not r[4] for r in attack),
    }
    for name, venue, kind, original, retrain, _ in SURVEY:
        print(
            f"{name} & {venue} & {kind or 'none'} & {mark[original] if kind else '--'} & {mark[retrain] if kind else '--'} \\\\"
        )
    print(counts)
    evidence = [r for r in attack if "membership" in r[2] or "links" in r[2]]
    both = sum(r[3] and r[4] for r in evidence)
    print(
        f"{len(evidence)} of {len(read)} papers use membership inference or link stealing as evidence; "
        f"{both} of them report the original model and a retrain, {len(evidence) - both} do not report both"
    )
    keys = ("method", "venue", "attack", "on_original", "on_retrain", "evidence")
    Path(__file__).with_name("survey.json").write_text(
        json.dumps({"counts": counts, "methods": [dict(zip(keys, r)) for r in SURVEY]}, indent=1)
    )


main()
