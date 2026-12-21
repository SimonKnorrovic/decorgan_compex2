# Study log: how DECOR-GAN learns features

The goal is to run DECOR-GAN, then use simple abstract shapes to document how it learns features, and apply what
we find to façades. This file holds the plan and what has been done. Newest work is at the bottom of the log.

## Status

| Step | State |
|---|---|
| Run the authors' trained chair model | done |
| Façade training check (4 iterations) | done |
| E0: memorize one feature | done |
| E1: several features, varied box sizes | next |
| E2–E5 | planned |
| Return to façades | planned |

## Plan

Each experiment changes one thing and gets one page: question, image timeline, curves and conclusion.

| # | Shapes | Question |
|---|---|---|
| E0 | One plain box, one grooved box | Can it memorize one feature? |
| E1 | Boxes of several heights and widths; then ridges, holes, steps, chamfers | Do varied sizes make a pattern carry over? Which features come first, and do the style codes separate? |
| E2 | Feature width 1, 2, 4, 8 voxels; spacing 8–32 | Where are the size and rhythm limits? |
| E3 | Ledges projecting 2, 4, 8, 12 voxels, with and without an edit region | Can it add volume that the coarse input lacks? This is the balcony question. |
| E4 | L-shapes, stepped blocks, cylinders, blended styles | Does a feature transfer to new forms? |
| E5 | Best cases with the style loss off (`alpha` 0), then reconstruction off (`beta` 0) | Which loss teaches what? |

Recorded in every run: all losses, plus the output, groove accuracy, layer activity and discriminator map of
fixed test boxes at iterations 0, 10, 25, 50, 100, 250, 500 and 1,000.

Expected in E2, not yet tested:
- 1-voxel plates disappear. The style targets are blurred, which lowers such a plate to 0.399, below the 0.4 output threshold.
- Spacing above about 18 voxels becomes unreliable, because the discriminator sees 18 voxels at a time.

## Findings about the façade setup

- **All 14 flat buildings are identical**, and so are their edit regions. The held-out buildings therefore equal the
  training inputs and cannot show generalization to a new mass.
- **The default training is short:** 10 buildings × 20 epochs = 200 iterations, against about 45,000 for the original chairs.
- **Balconies are larger than a coarse cell:** 1.2–1.6 m deep, with 0.4 m cells. The style examples show the balcony in their
  coarse input and the flat building does not, so reconstruction does not teach adding a balcony to a flat wall.
- **The discriminator sees 1.8 m at a time** and a storey is 2.8 m, so it cannot directly judge floor-to-floor rhythm.

## Log

### 2026-12-21: Authors' trained chair model

- Downloaded the authors' data (368 MB) and weights (311 MB), linked in `README_original.md`. Neither is in this repository.
- Ran `--prepvox` with `style_chair_64` on 4 test chairs in 16 styles: 64 outputs in about 22 seconds on the CPU.
- The weights were loaded in PyTorch's restricted mode and re-saved as a CPU copy.
- Result: the coarse input sets the overall form and the style sets the local detail. Thin parts sometimes break up.

### 2026-12-21: Façade training check

- Ran `bash facade/run.sh check`: 2 epochs, 4 iterations, 187 seconds on the CPU (about 47 seconds per iteration).
- Losses stayed finite. The checkpoint reloads and generates output.
- Result: training works on this Mac. After 4 iterations the output is a rough block with no façade features, as expected.

### 2026-12-21: E0, one groove pattern

- **Setup:** 32-voxel cube; grooves 4 voxels wide, 3 deep, every 8 voxels. The coarse inputs of the plain and grooved boxes are
  identical. Test boxes: the trained cube and a taller box (32 × 48 × 32) that was never trained on.
- **Run:** 1,000 iterations, seed 0, 18 minutes on the Apple GPU. CPU and GPU gave matching losses over a 10-iteration trial.

| Iteration | What appears | Trained box | Taller box |
|---|---|---|---|
| 10 | Soft blob | 0.01 | 0.00 |
| 50 | Most of the box form | −0.02 | −0.01 |
| 100 | First grooves, near the edges | 0.18 | 0.12 |
| 250 | Grooves nearly complete | 0.82 | 0.55 |
| 500 | Little change | 0.84 | 0.61 |
| 1,000 | Little change | 0.84 | 0.65 |

  Groove score: 0 = no groove pattern, 1 = perfect. Blurred targets limit a perfect copy to about 0.84.

- **Result:** form is learned first, then detail. The trained box is copied almost perfectly. On the taller box the grooves are clean
  for about 16 voxels from each end and irregular in the middle.
- **Reading, not yet tested:** the network learned groove positions relative to the ends of the box, not a repeating rule. E1 tests
  this by training on several heights and holding one back.
- **Limits:** one run, one seed, one pattern.
- **Results:** [`toy/results/E0/`](toy/results/E0/). Download `report.html` and open it in a browser; GitHub shows only its source.

## Code added

| File | Purpose |
|---|---|
| `modelAE.py` (lines marked `# TOY:`) | optional logging hook in `train()`; does nothing unless `TOY_LOG` is set |
| `toy/shapes.py` | makes the boxes and grooves in the original data format |
| `toy/hook.py` | records losses and measures the test boxes |
| `toy/run_e0.py` | runs E0 in its own folder, `toy/runs/<name>/` (not in git) |
| `toy/report.py`, `toy/report_template.html`, `toy/notes/` | build the learning page and hold its written findings |

Repeat E0 under a new name:

```bash
.venv/bin/python toy/run_e0.py --name E0_repeat --iterations 1000 --device mps
```
```bash
.venv/bin/python toy/report.py E0_repeat
```
