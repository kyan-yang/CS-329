# Edit anchoring

GRPO on Qwen3.5-9B with a pairwise Claude Opus 5.5 judge (standard arm), against the same recipe plus a DPO loss
toward Claude Opus 4.8's line edit of each rollout (anchored arm). This reproduces the November pre-analysis plan's
experiment, with the LAMP-fine-tuned editor replaced by a prompted model.

## Analysis rules

- Seed 0 (`run1`) is the primary contrast: anchored vs. standard, one output per held-out prompt, read blind.
  Seed 1 (`run2`) pairs are reported separately as a replication.
- The 12 held-out requests share no id or text with the 42-request training pool (closest train/held-out pair has
  character-level similarity 0.63, a book-report request about a different book).
- A vote is A, B, or "no real difference". The win rate and its exact 95% interval use decided pairs; ties are reported.
- Judge reward, edit likelihood, KL estimate, length and the editor's share of changed words describe training.
  None of them is treated as evidence of writing quality, because the judge and the editor are both Claude models.

## Files

- `train_anchor.py`: Modal app. `--mode smoke` (free check), `--mode train` (both arms), `--mode probe` (held-out likelihoods).
- `editor.py`: the editor prompt and client. `judges/`: the pairwise judge client and prompts (the `holistic` prompt is the one used).
- `blind.py`: blind pairwise reading page and unblinding report. `collect.py`: pull logs, measure share edited.
- `analyze.py`: regenerates `out/summary.json` and the figure from logs and votes.
- `prompts_train.json`, `prompts_eval.json`: real WildChat-1M / LMArena-100k requests filtered to short pieces by keyword.
- `out/`: logs, held-out outputs, blind pairs with keys, votes.

## Reproduce

Python 3.12; `pip install modal anthropic matplotlib`. The GPU image is Modal image `im-0rEYNxh87YVIBl48wA5xBt`
(vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.2, PEFT 0.22.0). Set `ANTHROPIC_API_KEY`.

    modal run train_anchor.py --mode smoke
    modal run --detach train_anchor.py --mode train --run run1 --steps 8 --seed 0
    modal run --detach train_anchor.py --mode train --run run2 --steps 8 --seed 1
    modal run --detach train_anchor.py --mode train --run run1x --steps 8 --seed 0 --resume-run run1 --start-step 9
    modal run --detach train_anchor.py --mode train --run run1 --steps 8 --seed 0 --arms anchored_nll
    python collect.py pull && python collect.py editshare
    modal run train_anchor.py --mode probe --run run1,run2
    modal run train_anchor.py --mode probe --run extra --adapters run1/standard,run1/anchored,run1/anchored_nll,run1x/standard,run1x/anchored,run2/standard,run2/anchored
    python blind.py build contrast ... && python blind.py serve contrast && python blind.py report contrast
    python blind.py report editorcheck; python blind.py report contrast_seed0; python blind.py report base_seed0
    python analyze.py && python fill_paper.py && (cd manuscript && tectonic -X compile main.tex)

Sampling seeds are fixed (`seed * 1000 + step` for training rollouts, 1234 for held-out outputs). The judge and editor
are API models, so their outputs are not bit-reproducible; every judge reward and edit used in training is saved in
`out/rollouts_*.jsonl`.

## Runs

| Run | Volume path | What it is |
|---|---|---|
| seed 0, 8 steps | `run1/standard`, `run1/anchored` | primary contrast |
| seed 1, 8 steps | `run2/standard`, `run2/anchored` | replication |
| seed 0, steps 9-16 | `run1x/standard`, `run1x/anchored` | exploratory continuation from the `run1` adapters, AdamW restarts at step 9, request pool cycles from step 11 |
| seed 0, 8 steps | `run1/anchored_nll` | exploratory: anchored loss plus a likelihood term on the edits |

## Blind sets

| Set | Texts |
|---|---|
| `editorcheck` | starting-checkpoint draft vs. its Opus 4.8 edit |
| `contrast_seed0` | 8-step seed-0 anchored vs. standard, the 12 held-out requests |
| `contrast_seed1` | seed-1 replication |
| `base_seed0` | 8-step seed-0 anchored vs. the untrained starting checkpoint, same requests |

`out/summary.json` holds every number in the paper, `fill_paper.py` writes the vote table and the macros in `results.tex`.
