# AI Tool Usage

Guidelines §6 require that permitted AI use be acknowledged, and that code we wrote be clearly
distinguished from code we adapted. Keep this file current: whenever AI assistance touches a file, add a row.
Confirm that this usage is allowed under the course syllabus.

## Code

| Date | Tool | Files | What it did |
|---|---|---|---|
| 2026-10-06 | Grok (xAI) | none | Drafted the project scaffold specification (repo layout, split protocol, hyper-parameters, file list). |
| 2026-10-06 | Claude Code (Anthropic) | `configs/default.yaml`, `src/config.py`, `src/dataset.py`, `src/metrics.py`, `src/inference.py`, `src/evaluate.py`, `tests/*`, `README.md`, `.gitignore`, `.gitattributes`, `requirements.txt`, `pyproject.toml` | Wrote the shared infrastructure (config, frozen split, data loading, metrics, checkpoint format, evaluation CLI) and the tests. Generated the train/val split by running `src.dataset --make-split`. |
| 2026-10-06 | Claude Code (Anthropic) | `src/baseline.py`, `src/corrupt.py`, `src/model.py`, `src/train.py`, `src/failure_cases.py`, `notebooks/01_explore.ipynb` | Created **empty stubs only**: function signatures and requirements copied from the project spec, with no implementation hints. AI-written plumbing inside these files: `corruption_names` / `get_corruption` (corrupt.py), `build_model` (model.py), the argument-parsing/config/seed setup in `train.py` and `baseline.py`, and the notebook's setup cell. Everything marked `TODO(team)` is written by the team. |
| 2026-10-20 | GitHub Copilot | `src/train.py`, `src/model.py` | Used GitHub Copilot to help debug Python indentation and dataset path errors. Reviewed and tested the generated code locally.|
| 2026-10-20 | GitHub Copilot |  `src/model.py` | Used GitHub Copilot to implement the 'SmallCNN' and 'FrozenResNet18' architecture in 'src/model.py' |
| 2026-11-24 | Claude Code (Anthropic) | `src/failure_cases.py` | Wrote the selection of success and failure examples for the qualitative analysis, reviewed and approved by Andrew. |
| 2026-11-26 | Google Gemini | augmentation.py, robustness.py, failure_grids.py, data.py  | Helped me learn and guided me through the process of making the graphs and figures |
| 2026-11-27 | Claude Code (Anthropic) | `src/dataset.py`, `src/figures/__main__.py`, `src/figures/data.py` | Restored the official SmallCNN training history after an accidental overwrite, sped up the figure data lookup, and made the figure runner continue past a failing figure. Mistake was made by Andrew York in testing, fixed by Claude |
| 2026-11-28 | Claude Code (Anthropic) | `src/live_tracking.py`, `src/train.py`, `README.md` | Wrote live MLflow tracking (`--track`), ran the tracked reproduction run, and rewrote the README (results, reproduction steps, demo, tracking), reviewed and approved by Andrew. |
| 2026-11-28 | Claude Code (Anthropic) | `src/figures/failure_grids.py`, `src/figures/gradcam.py` | Explained a labeling bug in the failure grid and walked through the fixes and the Grad-CAM header polish; Andrew made the edits. |

## Ideas

| Date | Tool | Idea |
|---|---|---|
| 2026-10-21 | Claude Code (Anthropic) | Suggested checking whether REAL and FAKE files differ in JPEG compression, as a possible confounder (notebook section 4). |
| 2026-10-21 | Claude Code (Anthropic) | Suggested how to fix dataset paths for nested unzips; guided how to add training progress bars and timing to the training loop, adding the fake-image miss rate, and writing the train-vs-validation memorization check. |
| 2026-11-04 | Claude Code (Anthropic) | Suggested how to implement the test-time corruptions (JPEG, Gaussian blur, down/up-sampling) and the baseline’s --corrupt option. |
| 2026-11-24 | Claude Code (Anthropic) | Suggested how to write the frozen-ResNet18 feature caching and head training, including the check that cached-feature scores match the full model. |
| 2026-11-26 | Claude Code (Anthropic) | Suggested how to write the Grad-CAM computation (heatmaps and similarity scores, no plotting). |

## Team-owned

The `TODO(team)` implementations, the experiments, the analysis, the interpretation of results, and the
report and presentation text. If AI help is used on any of these (explanations, reviews, debugging,
or code), add a row above saying what it was.
