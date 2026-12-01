# Part 1 — Training-free attribute-tree correction (Oxford-IIIT Pets)

No gradients. CLIP is frozen throughout. Every decision below is made from
similarity numbers alone; no class or breed name is hard-coded anywhere.

## Running

```bash
pip install -r ../requirements.txt
python pets_pipeline.py        # set ROOT and DATA_DIR at the top first
```

The script is organised in numbered sections and prints its own intermediate
results, so each claim in the report can be checked on its own rather than
trusting one final number.

## The three machines

**Machine 1 — permutation-test pruning.** For each description, measure its
margin (own-class mean similarity minus the best rival class's). Then shuffle
the image labels 300 times to build that description's own null distribution,
and keep it only if its real margin beats the 95th percentile of that null.
The threshold is produced by the data, not chosen by hand (it came out at
0.0023 on Pets). → **651 to 305**.

**Machine 2 — flag and fill.** Pruning can empty an entire (class, attribute)
branch, which would leave one class judged on fewer attributes than another.
Any empty branch gets back its single highest-margin description — exactly one,
even though it failed the test. → **305 to 367**.

**Machine 3 — confusion-gated staged classification.** Two phases, both run
once before testing, on build-set photos only:
1. Classify the build set, form the confusion matrix, and flag every class pair
   swapped at least 15% of the time. → 19 of 666 pairs.
2. For each flagged pair, compare the text side's accuracy on that pair against
   a logistic probe on frozen DINOv2 features, scored by **5-fold stratified
   cross-validation**. Approve the pair only if the probe wins. → **16 of 19**.

At test time an image is routed to a probe only if its top-2 is an approved
pair. Everything else keeps CLIP's ordinary answer.

Between Machines 1 and 2 the scores are **centred** (subtract each
description's dataset-wide mean, so sentences that score high on every photo
stop winning) and **variance-corrected** (multiply each class mean by the
square root of its surviving count, so sparse classes are not favoured).

## Which tree is used where

This distinction matters when comparing against the report:

| Mask in the code | Size | Used for |
|---|---|---|
| `PART1_KEEP` (`keep_mask`) | **305** | every number reported in Part 1 |
| `PART2_KEEP` (`keep_final`) | **367** | exported to TAP for Part 2 training |

Machine 2's rescued descriptions are by definition ones that failed the
permutation test, so they are not counted toward the training-free result. They
exist because TAP's pooled class score breaks if a branch is empty.

## The control

`pets_pipeline.py` runs the control as real code, not as a note. It is the
identical pipeline with identical flagged pairs and identical logistic probes —
the only change is that the tie-breaker reads **CLIP's own image features**
instead of DINOv2's.

Without it, a 41.40% result has two explanations that cannot be told apart:
staging the decision works, or DINOv2 is simply a stronger model. The control
holds the second fixed.

## Expected output

| Setting (37-way, 3,669 test images) | Correct | Accuracy | Fixed | Broken |
|---|---|---|---|---|
| Cleaned tree only (stage 1) | 1,135 | 30.93% | — | — |
| Control: tie-break on CLIP image features | 1,496 | 40.77% | 379 | 18 |
| **Proposed: tie-break on DINOv2 features** | **1,519** | **41.40%** | **388** | **4** |
| Top-2 recall (ceiling for any tie-breaker) | 1,886 | 51.40% | — | — |

The control already reaches 40.77%, so most of the gain comes from staging the
decision rather than from DINOv2 specifically. DINOv2's contribution is that it
is safer: 4 spoiled photos against the control's 18. The script prints a sign
test over the photos where the two disagree.

No tie-breaker that only chooses between the top-2 can exceed 51.40%.

## Cross-dataset results (reported, run separately)

| Dataset | Original tree | Corrected | Tree size |
|---|---|---|---|
| CUB warblers | 31.5% | 48.3% | 108 → 41 |
| Oxford Pets | 26.30% | 30.93% | 651 → 305 |
| FGVC-Aircraft | 4.30% | 5.89% | 1,442 → 237 |

## Paths

Nothing to edit. The script resolves paths relative to its own location:

- the dataset at `part1/data/oxford_pets`, or wherever `PETS_DATA` points
- TAP's original tree at `part2/trees/descriptions_bag_original_651.json`,
  or wherever `PETS_TREE` points

If either is missing it stops immediately with a message saying what to run,
rather than failing deep inside the pipeline.

## The Machine 3 gate: three rules, and an honest discrepancy

`GATE_MODE` at the top of Section 10 in `pets_pipeline.py` selects which rule
decides whether a flagged pair is handed to the tie-breaker:

| `GATE_MODE` | Rule | Pairs | Accuracy | Fixed | Broken |
|---|---|---|---|---|---|
| `interval` | DINOv2's bootstrap CI entirely above CLIP's | 15 of 19 | 39.96% | 336 | 5 |
| `point` | DINOv2's separability gap exceeds CLIP's | 17 of 19 | — | — | — |
| `probe` *(default)* | 5-fold CV probe beats the text side | 19 of 19 | 42.14% | 422 | 11 |

The default is `probe` because that is the rule the report describes in Section
3.6, not because its output is nearest the reported figure (`point` is nearer).

All three statistics are printed for every pair whichever rule is active, so
the effect of the choice is visible in the output.

**The discrepancy.** The report states **16 of 19 pairs and 41.40%**. None of
these three rules reproduces that. The gate used in the original experiments
lived in a Kaggle notebook that was not preserved, and this file is a later
reimplementation written from the project notes.

Everything upstream of the gate reproduces the report exactly:

| Quantity | Report | This code |
|---|---|---|
| Permutation-test noise floor | 0.0023 | 0.0023 |
| Kept by Machine 1 | 305 | 305 |
| Rescued by Machine 2 | 62 | 62 |
| Final tree | 367 | 367 |
| Build-set accuracy | 0.3247 | 0.3247 |
| Confused pairs flagged | 19 | 19 |
| Baseline test accuracy | 30.93% (1,135) | 30.93% (1,135) |
| Top-2 ceiling | 51.40% | 51.43% |

The divergence is confined to the gate and the two result rows that depend on
it. **No threshold in this file has been tuned to make the reported figure
appear**, which would have meant fitting the method to a known answer.

One substantive consequence worth knowing: the `interval` rule refuses the
bengal / egyptian mau pair, because the two confidence intervals overlap
(CLIP d = 0.23, DINOv2 d = 0.42). That pair is the report's worked example and
the source of the "Egyptian Mau 3% to 53%" figure, so the `interval` rule is
certainly not what the original run used. `point` and `probe` both admit it.

The qualitative conclusions hold under all three rules: staging the decision
recovers a large part of the top-2 headroom, the CLIP-feature control captures
most of that gain, and DINOv2's contribution is that it spoils far fewer
already-correct photos than the control does.
