"""Build S3 Appendix, Table 3: within-phage dispersion of protein-level scores.

THE QUESTION
------------
PHL-RBP+S scores individual RBPs. If the model distinguishes among the RBPs a
single phage encodes, it could be used to nominate a candidate adsorption
protein; if it does not, interaction-level accuracy tells us nothing about
protein-level attribution. The table measures that directly: for each
(host, phage) pair, the standard deviation of the scores the model gives that
phage's own RBPs against that one host, averaged over pairs, broken down by how
many RBPs the phage encodes.

Low dispersion is the finding. The model assigns a phage's RBPs nearly the same
score, so its ranking among them carries almost no information.

THE RULE
--------
Extracted from the removed exploratory notebook (Motifs_Pipeline.ipynb, cell 43
as of commit c48333d, the last commit that contained it). Reproduced here
verbatim rather than reimplemented:

  1. keep only confirmed positive interactions (label == 1)
  2. per (accession, phage_ID), count distinct protein_ID -- the phage's RBP
     count in that pair
  3. for each count 2..8, take the per-(accession, phage_ID) standard deviation
     of `score`, then average those standard deviations

Two details matter for exact reproduction. The notebook computed this BEFORE its
later drop_duplicates() call, so no deduplication is applied. And pandas' .std()
is the sample standard deviation (ddof=1), which is what the published values
are.

INPUT
-----
motifs/occurrences/Analysis/April_validation_predictions_all_groups.csv

This is the 100% grouping threshold, which is what S3 Appendix reports. The
notebook had four candidate input paths with three commented out; this is the
active one, and it is the only one of them that reproduces the published values
-- validation_predictions_all_groups_75.csv (the 0.75 threshold) gives
0.024/0.030/0.085/0.008/0.062/0.001/0.058 instead.

OUTPUT
------
The seven values, printed, checked against the published table. Exits non-zero
if any one of them has drifted.

    python manuscript/s3_appendix_build.py
"""

import os
import sys

import pandas as pd

SCORES = "motifs/occurrences/Analysis/April_validation_predictions_all_groups.csv"

# S3 Appendix, Table 3, as published. Keyed by the phage's RBP count.
PUBLISHED = {2: 0.023, 3: 0.025, 4: 0.078, 5: 0.025, 6: 0.034, 7: 0.009, 8: 0.028}

RBP_COUNTS = range(2, 9)


def within_phage_dispersion(scores_csv=SCORES):
    """Mean within-(host, phage) score SD, by the phage's RBP count.

    Returns {rbp_count: (mean_sd, n_pairs)}.
    """
    if not os.path.exists(scores_csv):
        raise SystemExit(f"needs {scores_csv} (per-RBP predicted scores).")

    df = pd.read_csv(scores_csv)
    positives = df[df["label"] == 1].copy()

    # The phage's RBP count within each scored pair.
    counts = positives.groupby(["accession", "phage_ID"])["protein_ID"].nunique()
    positives["protein_count"] = positives.apply(
        lambda r: counts.get((r["accession"], r["phage_ID"]), 0), axis=1)

    out = {}
    for n in RBP_COUNTS:
        subset = positives[positives["protein_count"] == n]
        sds = subset.groupby(["accession", "phage_ID"])["score"].std()
        out[n] = (sds.mean(), len(sds))
    return out


def main():
    result = within_phage_dispersion()

    print(f"{'RBPs':>6}{'mean SD':>12}{'published':>12}{'pairs':>8}")
    drifted = []
    for n in RBP_COUNTS:
        mean_sd, n_pairs = result[n]
        published = PUBLISHED[n]
        if round(mean_sd, 3) != published:
            drifted.append(n)
        print(f"{n:>6}{mean_sd:>12.3f}{published:>12.3f}{n_pairs:>8}")

    print()
    if drifted:
        print(f"DRIFT: counts {drifted} no longer match S3 Appendix, Table 3. "
              "The table in the manuscript is the published record; investigate "
              "before changing it.")
        return 1

    print("All seven values match S3 Appendix, Table 3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
