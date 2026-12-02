# `data/` — inputs

Small inputs are committed here. The large and third-party files are not, for
size or licensing reasons; regenerate or fetch them from source before running
anything that needs them.

`RequiredFiles.txt` is the original author-facing list of Zenodo downloads and
is kept as a historical record. This file supersedes it. Note that it refers
to `Motifs_Pipeline.ipynb`, the exploratory notebook of the withdrawn motif
analysis, which was removed from the repo along with that analysis; the two
files it generated are committed here and do not need regenerating.

## Committed here

| File | What it is |
|---|---|
| `Locibase.json` | Host K-locus protein sequences, per bacterial accession (PhageHostLearn input). |
| `RBPbase.csv` | Phage receptor-binding protein sequences, per phage (PhageHostLearn input). |
| `phage_host_interactions.csv` | The experimentally validated interaction matrix used for training and internal evaluation. |
| `kaptive_results.tsv` | Kaptive capsule typing per host accession; supplies both the "Best match type" one-hot vocabulary and the "Best match locus" (`KLxx`) crosswalk the external benchmark needs. Produced by the removed exploratory notebook, from `klebsiella_genomes.zip`. |
| `full_onehost_found.csv` | Single-host phage/RBP table, also from the removed exploratory notebook; still read by the motif scripts. |
| `klebphacol/strain_aliases.csv` | Hand-curated strain-name aliases resolving KlebPhaCol's naming against the interaction matrices. |
| `tropiseq/*.fasta`, `tropiseq/blast_out*.tsv` | Query sequences and BLAST output for the TropiSEQ comparator. |

## Not committed

- `esm2_embeddings_rbp.csv`, `esm2_embeddings_loci.csv`,
  `esm2_embeddings_loci_per_protein.csv`, `cache/` — ESM-2 embeddings and the
  compact pair cache. Regenerable via `src/single_protein_loci.py` and
  `src/keymotif_data.py` from the Zenodo inputs below.
- `genomes/`, `klebsiella_genomes.zip`, `phages_genomes.zip` — Boeckaerts et
  al.'s PhageHostLearn inputs, Zenodo record 11061100.
- `tropiseq/TropiSEQ_model/` (and its `.zip`) — TropiSEQ's released
  depolymerase-cluster database. Redistribution is a licensing question this
  repo does not answer; obtain it from the TropiSEQ release.
- `klebphacol/*.docx`, `klebphacol/*.xlsb` — KlebPhaCol's supplementary data
  and tables, from the KlebPhaCol NAR paper's supplementary materials.
- `all_loci_score_matrix.txt` — the pairwise K-locus similarity matrix that
  `src/finding_groups.py` thresholds to build the LOGO groupings. It is the
  matrix distributed with PhageHostLearn (Boeckaerts et al. 2024,
  https://github.com/dimiboeckaerts/PhageHostLearn, inputs at Zenodo
  11061100), and it is computed by that pipeline rather than by anything in
  this repo. Per the manuscript's Methods: the K-locus records Kaptive
  returns for a strain are concatenated into one nucleotide sequence, every
  pair of such sequences is compared by Smith–Waterman local alignment
  (EDNAFULL substitution matrix, affine gap penalties −5 opening, −1
  extension), and similarity is the number of identical columns divided by
  the number of aligned columns — a local identity with no coverage term, so
  75% means the best-aligning region was 75% identical, not that the loci
  share 75% of their gene content. The published procedure is retained
  unchanged for comparability with the baseline.

  The eight `grouping/grouping_*.pkl` files derived from this matrix **are**
  committed, and they are what every analysis script actually reads. No
  reviewer needs the matrix to reproduce any result in the paper — only to
  regenerate the groupings from scratch.

The repo root `README.md` describes what each analysis stage does with these.
