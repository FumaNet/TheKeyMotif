# TheKeyMotif

Code for "Protein-level prediction of *Klebsiella* phage adsorption: what
these models learn, and what they do not" (revision of bioRxiv
2026.05.21.726843, after three reviewer reports).

The paper has been reframed. The original novelty claim (sub-protein-resolution
prediction) was largely anticipated by Concha-Eloko et al. 2025 (Nat Commun),
and the motif-conservation analysis this repo was originally built around has
a confirmed circularity problem (see "The withdrawn motif analysis" below).
The surviving contributions are:

1. A decomposition of what the published AUCs on this benchmark actually
   measure — how much of PHL-RBP+S's accuracy is carried by serotype alone
   versus RBP identity, and whether it survives phage-level (not just
   bacterial-level) holdout.
2. Evidence that interaction-level supervision gives accurate prediction
   without correct protein-level attribution — the model can predict phage-host
   adsorption well while still not identifying *which* receptor-binding
   protein is doing the work, which is what the motif analysis needed and
   didn't have.
3. An external benchmark on an independent collection assembled by another
   laboratory (KlebPhaCol), where performance falls from 12.1-fold to
   1.75-fold above the dataset base rate, and on RBPs closely resembling
   training sequences the model ranks below chance — those RBPs are
   encountered paired with capsule types they were never positively
   associated with during training.

This extends the PhageHostLearn tool by Boeckaerts et al. (2024, original code
at https://github.com/dimiboeckaerts/PhageHostLearn) to individual protein
embeddings, and separately shows a one-hot serotype encoding is viable when
the host capsule type is known.

## Figures and where they come from

Figure numbers are those of the current revision, in which PR-AUC leads.
Where a row says the plotting code is not committed, the *results* behind that
figure are still produced by the scripts named — it is the drawing step that
lives outside the repo.

| Output | Produced by |
|---|---|
| Fig 1 — PR-AUC across bacterial group-similarity thresholds, four model variants | Results produced by `analysis/01_model_variants/` (scripts `0`–`3`: PHL-AVG/PHL-RBP/PHL-S/PHL-RBP+S) → `results_published/{0,1,2,3}_AUCs_*.pkl`. The plot itself was drawn separately and the plotting code is not committed. |
| Fig 2 — ROC-AUC, same four variants | Same results, same pickles; plot drawn separately. |
| Fig 3 — ROC curves, PHL-AVG vs PHL-RBP+S across thresholds | Same results, same pickles; plot drawn separately. |
| Fig 4 — two-panel: ablation, and the phage-held-out sweep decomposed | `analysis/02_ablation/2b_serotype_only.py`, `2c_rbp_only.py`, `2d_phage_holdout.py`, `make_blast_groupings.py` → decomposed by `analysis/05_metric_audit/fold_breakdown.py` into `results/a1_family_split.csv` → plotted by `manuscript/make_fig4_v3_2panel.py` (which still writes `FigNew1_ablation_2panel.{png,pdf}`) |
| Fig 5 — motif conservation by serotype | `manuscript/fig5_rebuild.py` → `Fig5_motif_conservation.{png,pdf}`, `Fig5_motif_identity.csv` |
| Fig 6 — lift over base rate, internal vs external | Results produced by `analysis/04_external/` → the four values are in `results/klebphacol/stage6_head_to_head.md`. The plot itself was drawn separately and the plotting code is not committed. |
| S1 Appendix, Table 1 — bacterial group counts per threshold | `src/finding_groups.py` → `grouping/grouping_*.pkl` (edit the `threshold` constant at the top; one run per threshold). **Not currently runnable:** it loads `data/all_loci_score_matrix.txt`, the pairwise K-locus similarity matrix, which is not in this repo. The eight committed pickles are the outputs. |
| S1 Appendix, Table 2 — XGBoost hyperparameters | Constants in the model scripts; retained from Boeckaerts et al. No generating script. |
| S2 Appendix, Fig 7 and Fig 8 — per-variant ROC and PR curves across LOGO folds | `figures/auc_graphs.ipynb` (the four panels of each are the four PNGs in `figures/`, saved under the preprint's numbering — see "Stale figure filenames" below) |
| S3 Appendix, Table 3 — within-phage score dispersion | `manuscript/s3_appendix_build.py` → prints the seven values and checks them against the published table (exits non-zero on drift). Reads `motifs/occurrences/Analysis/April_validation_predictions_all_groups.csv`. |
| S4 Appendix, Table 4 — external metrics per stratum/medium/mapping/scope | `manuscript/s4_appendix_build.py` → `S4_appendix_table.{csv,tex}`; appendix text in `manuscript/S4_Appendix.tex` |
| S5 Appendix, Table 5 — pairwise identity between MEME occurrences | `manuscript/fig5_rebuild.py` → `Fig5_motif_identity.csv`; `manuscript/S_motif_identity_table.tex` is built from that CSV but has no generating script |
| S6 Appendix, Tables 6–10 — identity-criterion choice and calibration | `analysis/05_metric_audit/metric_calibration.py` → `results/metric_calibration_pairs.csv` → `manuscript/make_s6_tables.py` → `S6_calibration_{forward,reverse}.tex` |

`analysis/03_motif_caution/` holds the motif-caution scripts (`4`, `5`, `5b`,
`5c`, `6a`, `6b`, `fold_internal_motifs.py`) — these back the cautionary
result described below, not a manuscript figure.

### Stale figure filenames

`figures/` holds four PNGs named `Fig2_original_replica.png`,
`Fig3_Protein_Protein_Pairs.png`, `Fig4_one_hot_phage.png` and
`Fig5_Protein-Serotype_Pairs.png`. These are the four panels (a)–(d) of what
is now **Fig 7**, saved when they were main-text figures 2–5 in the preprint.
They are produced by `figures/auc_graphs.ipynb`, which also produces the Fig 8
precision-recall equivalents. Switch the pickle path at the top of each cell
to the variant you want to plot; the four `.pkl` names are listed in a comment
there.

## Layout

```
src/                    shared data-loading module and small utilities
analysis/
  01_model_variants/     PHL-AVG / PHL-RBP / PHL-S / PHL-RBP+S (+ memory-safe _compact variants)
  02_ablation/            serotype-only / RBP-only / phage-holdout baselines
  03_motif_caution/       the motif-conservation analysis and its retained cautionary result
  04_external/            KlebPhaCol external benchmark and TropiSEQ comparator
  05_metric_audit/        the audit of the phage-identity criterion used for grouping
manuscript/              scripts and tables that produce a specific manuscript figure/table
results/                 local run outputs (AUC pickles, klebphacol/ CSVs, groupings/, run logs)
results_published/       canonical published results — never overwritten
data/                    inputs (see data/README.md, and "Data not included" below)
motifs/
  occurrences/            MEME motif occurrences per serotype (was Motifs_KO/)
  foldwise/               fold-internal motif discovery inputs (was Motifs_foldwise/)
figures/                 figure-generation notebook (was Graphs/)
grouping/                host genomic-derived LOGO groupings at each identity threshold
logs/                    run logs referenced by REPRODUCIBILITY.md
```

Root-level `run_overnight.py`, `run_phase1.py`, `test_equivalence.py`, and
`verify_reproduction.py` are orchestration and verification tools that operate
across the whole pipeline rather than belonging to one analysis stage.
`sweep_collate.py` collates completed phage-held-out sweep thresholds into
`results/sweep_summary.md` without retraining. The three `.ps1` files are thin
loops that run the sweep thresholds in sequence; they record the exact flag
combinations the reported runs used, and nothing is reproducible only through
them.

### `analysis/05_metric_audit/`

The audit of the phage-identity criterion used for grouping — establishing
which metric generated the published group counts, calibrating BLASTp percent
identity against normalised Levenshtein identity, and characterising the
near-duplicate cluster that drives the sweep at high thresholds. This is the
directory behind S6 Appendix and Fig 4B.

| Script | What it answers |
|---|---|
| `preflight_grouping.py` | At each candidate threshold, how many phage folds survive and how large is the largest — i.e. which thresholds the sweep can run at. |
| `grouping_method_compare.py` | Which clustering procedure generated the published group counts, union-find or neighbourhood-assignment. |
| `grouping_method_compare_difflib.py` | Whether `cluster_phages_by_identity()`'s `difflib` fallback path reproduces them. It does, exactly. |
| `confirm_100_partitions.py` | Whether the two metrics put the same phages in the same groups at 100%, not merely the same number of groups. |
| `megafold_check.py` | Which pooled rows belong to which fold at the 70% threshold, where one fold holds 39 of 105 phages. |
| `metric_calibration.py` | All-versus-all BLASTp against normalised Levenshtein over the 274 training RBPs — the calibration in S6 Appendix. |
| `fold_breakdown.py` | Splits the BLASTp-grouped predictions by fold, separating the 39-phage cluster from the other 66 (Fig 4B). |

## The withdrawn motif analysis

The original thesis searched for conserved sequence elements among RBPs
infecting phages of the same capsular serotype (`analysis/03_motif_caution/`,
`motifs/occurrences/`, `motifs/foldwise/`). This was withdrawn: the pooled
MEME motif search let RBPs see other phages' sequences during motif discovery
that were also used at prediction time, and a fold-internal rebuild
(`fold_internal_motifs.py`) found essentially every phage contributing a
motif-bearing RBP had also contributed to that motif's own discovery set.
The retained cautionary result is the consistency-control comparison
(`5b_consistency_control.py`, `run_phase1.py --collate`): an arbitrary
selection rule ("first RBP") performs comparably to or better than the motif
rule at some thresholds, meaning PHL-M's headline flatness across thresholds
is not on its own evidence that the motif is doing anything. `motifs/` is
kept because Fig 5 and the fold-internal-motif retained result depend on the
occurrence and input files in it, not because the motif-conservation claim
itself survived review. The original exploratory pipeline notebook
(`Motifs_Pipeline.ipynb`) was removed along with the analysis; what the
retained cautionary result needs is carried by `fold_internal_motifs.py` and
`5b_consistency_control.py`.

## Data not included

Not committed, for size or licensing reasons. Regenerate or fetch from source
before running anything that needs them. `data/README.md` repeats this list
alongside a description of what *is* committed there.

- `data/esm2_embeddings_rbp.csv`, `data/esm2_embeddings_loci.csv`,
  `data/esm2_embeddings_loci_per_protein.csv`, `data/cache/` — regenerable via
  `single_protein_loci.py` / `src/keymotif_data.py` from the Zenodo inputs
  below.
- `data/genomes/` and the two `data/*.zip` archives — Boeckaerts et al.'s
  PhageHostLearn inputs, Zenodo 11061100.
- `data/tropiseq/TropiSEQ_model/` — TropiSEQ's released depolymerase-cluster
  database; redistribution is a licensing question this repo doesn't answer.
  Obtain from the TropiSEQ release.
- `data/klebphacol/*.docx`, `*.xlsb` — KlebPhaCol's supplementary data and
  tables, from the KlebPhaCol NAR paper's supplementary materials.
- `motifs/occurrences/**/*.cif` — 101 AlphaFold structure models backing
  figures no longer in the paper.
- `motifs/foldwise/**/meme.{xml,html,txt}` — MEME scratch output (~195MB);
  archived to Zenodo rather than committed. `input.fasta`, `kept_motif.txt`,
  and `foldwise_motifs.csv` (what the retained result actually needs) are
  tracked.
- `results/*_checkpoint*.pkl` — resumable per-threshold state for long runs,
  not results; regenerated automatically by the `_compact` scripts.
- `data/all_loci_score_matrix.txt` — the pairwise K-locus similarity matrix
  `src/finding_groups.py` thresholds to build the LOGO groupings. It is the
  matrix distributed with PhageHostLearn, computed by that pipeline and not
  by anything here; `data/README.md` gives the method and the sources. The
  eight `grouping/grouping_*.pkl` files derived from it are committed and are
  what every analysis script reads, so the matrix is needed only to
  regenerate the groupings from scratch, not to reproduce any result.

## Environment

See `packagelist.txt` for pinned package versions. Two things are worth
knowing before comparing any rerun against our numbers.

**`rapidfuzz` must be installed, and the code now enforces it.** This is
worth reading in full, because it is the one place where a published number
in the preprint came from a metric other than the one the methods described.

At the time the phage-identity sweep was run, the clustering helper fell back
to `difflib.SequenceMatcher` when the `rapidfuzz` import failed — it printed a
warning and continued — and the `keymotif` environment did not have
`rapidfuzz` installed. `difflib`'s `ratio()` with `autojunk=True` is **not**
normalised Levenshtein identity on sequences of this length: it discounts any
element occurring in more than 1% of either sequence as junk before
block-matching, which every RBP sequence here is long and amino-acid-limited
enough to trigger. It produces different group counts at every threshold below
100%. So the published counts (99/89/80/69 at 100/95/90/80%) came from the
fallback, not from the stated metric.

`REPRODUCIBILITY.md` documents the investigation, and
`analysis/05_metric_audit/grouping_method_compare_difflib.py` reconstructs
that exact fallback call and reproduces all four published counts; its sibling
`grouping_method_compare.py` shows what `rapidfuzz` gives instead. S6 Appendix
explains why the criterion was replaced with BLASTp identity and a coverage
floor rather than repaired.

**The fallback no longer exists.** Both call sites now raise instead of
degrading quietly — `analysis/02_ablation/2d_phage_holdout.py:198-208` and
`analysis/03_motif_caution/5b_consistency_control.py:119-129`, each raising
`SystemExit` with a message that states "There is deliberately no fallback"
and points at `REPRODUCIBILITY.md`. A missing `rapidfuzz` is therefore a
hard error today, and the metric substitution cannot recur silently.
`analysis/05_metric_audit/` is the only place that still reaches for `difflib`
deliberately, because reconstructing the old behaviour is what that directory
is for.

**XGBoost must come from PyPI, not conda-forge**, which silently produces a
CPU-only build.

## Reproducibility

`REPRODUCIBILITY.md` documents two investigated gaps, plus two shorter notes.

- **The script-0 (PHL-AVG) gap — open.** The published PHL-AVG ROC-AUC
  (0.807) and what re-running script 0 produces on a different GPU (0.8167)
  differ by more than the verification tolerance allows. Nondeterminism and a
  data-handling bug in the memory-safe refactor are both ruled out; the
  environment/build difference against `packagelist.txt`'s pins is the live
  remaining candidate.
- **The phage-identity sweep (Fig 4B) — closed.** Reruns disagreed with the
  published group counts at every threshold below 100%. Two causes, both
  confirmed: the `difflib` fallback described under "Environment", and a
  missing `--dedup` flag. With both corrected the sweep reproduces
  bit-for-bit at 100%. The note also records a conclusion that was asserted
  and then retracted, which is worth reading before trusting any single
  rerun.

Read both before treating a single-machine rerun as a red flag.
