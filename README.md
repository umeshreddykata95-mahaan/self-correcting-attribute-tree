# Self-Correcting Attribute Trees for Vision-Language Prompt Learning

Source code for the CS400 Project II report.

**Kata Umesh Reddy (2301109)** · Guide: Dr. Nilkanta Sahu · IIIT Guwahati

---

## What this project does

CLIP recognises a photo by matching it against **sentences**, so the sentences
decide the accuracy. TAP (ICLR 2025) has a large language model write those
sentences as a tree of *class → attribute → description*, and trains on that
tree — but never checks whether the sentences match real photos. The language
model has never seen an image.

This project adds a **correction layer** that tests every sentence against
photos before it is used, built from three machines:

| | Machine | What it does | Oxford Pets |
|---|---|---|---|
| 1 | Permutation-test pruning | deletes sentences that cannot beat random chance | 651 → 305 |
| 2 | Flag and fill | refills attribute branches that pruning emptied | 305 → 367 |
| 3 | Confusion-gated staged classification | tie-breaks the class pairs CLIP keeps swapping | 19 flagged → 16 used |

No class, breed or attribute name is hard-coded anywhere in the method.

## Run everything with one command for part 1

```bash
bash run_all.sh
```

That one command verifies the package, installs any missing Python packages,
downloads the Oxford-IIIT Pet dataset (~800 MB, public, no login) and runs the
whole Part 1 pipeline, printing the final results table at the end. The full
output is also saved to `part1_output.log`.

**In Google Colab** — one cell, nothing to upload:

```python
!git clone -q https://github.com/umeshreddykata95-mahaan/self-correcting-attribute-tree
!bash self-correcting-attribute-tree/run_all.sh
```

Part 2 is the same, with `run_part2.sh` in place of `run_all.sh`.

For speed, pick **Runtime → Change runtime type → T4 GPU** first. It also runs
on CPU, only slower. Nothing is read from a private drive or machine.

Already have the dataset? `PETS_DATA=/path/to/oxford_pets bash run_all.sh`

### Part 2 (the trained half)

```bash
bash run_part2.sh                  # cleaned tree (367), the proposed method
TREE=original bash run_part2.sh    # TAP's tree (651), the baseline
```

This clones TAP at upstream `ef70c4c`, clones and patches Dassl, installs the
modified `trainers/TAP.py`, puts the chosen tree and CoOp's split in place, and
trains 60 epochs at `MAX_LEN_QUANTILE = 1.0` followed by the per-class
evaluation. Nothing is downloaded by hand.

**Each run takes roughly an hour on a T4 and about 1.5 h on an Apple M2**, and
the full head-to-head means running it twice. Colab's free tier usually
disconnects before that finishes, so `part2/logs/` holds the complete logs from
the original runs for comparison.

To only check the package without running anything (2 seconds, no dataset, no
PyTorch): `python3 verify.py`. It re-derives the report's numbers from the files
here and prints PASS or FAIL for each.

## Layout

```
run_all.sh         Part 1 in one command: verify, install, download, run
run_part2.sh       Part 2 in one command: clone TAP, patch, train 60 epochs
verify.py          self-check: no dataset or dependencies needed
get_dataset.sh     downloads Oxford-IIIT Pet (public, ~800 MB)
requirements.txt
part1/             training-free pipeline — all three machines   (my code)
part2/             TAP's training on the cleaned tree            (my changes to TAP)
```

- **`part1/`** is self-contained: one documented script that runs the whole
  training-free pipeline and prints every intermediate result.
- **`part2/`** holds my changes to TAP, the two trees, the configs, and the
  training and evaluation logs. TAP and Dassl.pytorch are third-party, so they
  are cloned rather than bundled; `part2/README.md` gives the exact steps.

Each folder has its own README with the method, the run commands and the
expected numbers.

## Results

> **One known discrepancy.** Everything up to and including the 30.93% baseline
> reproduces the report exactly. The Machine 3 gate does not: the report states
> 16 of 19 pairs and 41.40%, and the original gate was not preserved. Three
> candidate rules are implemented and selectable; they give 15, 17 and 19 pairs.
> No threshold has been tuned to recover the reported figure. See
> `part1/README.md` for the full comparison.


**Part 1 — no training at all.** Frozen CLIP ViT-B/32.

| Dataset | Original tree | Corrected | Tree size |
|---|---|---|---|
| CUB warblers | 31.5% | **48.3%** | 108 → 41 |
| Oxford Pets | 26.30% | **30.93%** | 651 → 305 |
| FGVC-Aircraft | 4.30% | **5.89%** | 1,442 → 237 |

Adding Machine 3 on Oxford Pets (37-way, 3,669 test images):

| Setting | Accuracy | Fixed | Broken |
|---|---|---|---|
| Corrected tree only | 30.93% | — | — |
| Control: tie-break on CLIP's own image features | 40.77% | 379 | 18 |
| **Proposed: tie-break on DINOv2 features** | **41.40%** | **388** | **4** |
| Top-2 recall (ceiling for any tie-breaker) | 51.40% | — | — |

The control already reaches 40.77%, so most of the gain comes from **staging the
decision**, not from DINOv2 specifically. DINOv2's contribution is that it is
safer: 4 spoiled photos against the control's 18.

**Part 2 — TAP's full 60-epoch training**, at the authors' true
`MAX_LEN_QUANTILE = 1.0`.

| Tree | Descriptions | Base accuracy | Correct / 1,881 | Elapsed |
|---|---|---|---|---|
| TAP original | 651 | 95.9% | 1,803 | 1:37:26 |
| **Cleaned (this work)** | **367** | **95.7%** | **1,801** | **1:31:02** |
| TAP paper, published | 651 | 95.80% | — | — |

Two images out of 1,881 is noise, not an accuracy change. The claim is that
**284 of 651 descriptions can be deleted with no measurable cost**, at 6.6% less
training time and 1.27 GiB per-epoch memory against 1.40 GiB.

## Running TAP at the published setting

Every attempt at `MAX_LEN_QUANTILE = 1.0` crashed out of memory at **epoch 6** —
the first text-training epoch — on Colab T4, Kaggle dual T4 and the M2 alike.
Five explanations were tested and rejected (large caches at model build:
measured 1.31 GB; fragmentation; image batch size; a leak across epochs:
measured flat at 1.27 GiB). The cause is a single-epoch spike in the text phase,
and the fix is gradient checkpointing per residual block in TAP's text encoder.
With it, both trees complete all 60 epochs on a 16 GB laptop.

Details and the exact diff are in `part2/README.md`.

## Environment

Part 1 needs only `requirements.txt` and runs on CPU, CUDA or Apple MPS.
Part 2 additionally needs TAP + Dassl.pytorch.

The runs in `part2/logs/` were produced on an Apple M2 (16 GB) with
Python 3.9.6, PyTorch 2.8.0, torchvision 0.23.0, numpy 2.0.2.

The package was also re-run end to end on a clean Google Colab T4 (Python 3.13,
PyTorch 2.14, CUDA): all 60 epochs, 95.2% against the 95.7% in `part2/logs/`,
with the same tree, split and memory profile. The 10-image difference is the
MPS/CUDA backend change, not the method. See `part2/README.md`.
