# Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?

Code, prompts, per-problem outputs, analysis scripts, the supplement and the dated record of the analysis rules for the paper
*Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?* (Xinye Yang, Yuli Wang, Harrison Bai;
preprint: [arXiv:2611.38097](https://arxiv.org/abs/2611.38097) · [alphaXiv](https://www.alphaxiv.org/abs/2611.38097) · [paper page](https://yangxinyee.github.io/papers/steering-out-of-the-loop/)).

An AI agent edited 0.016% of the weights of Qwen3.5-0.8B, a small reasoning model that often loops until its token
budget runs out, and lifted its MATH-500 accuracy from 7.9% to 48.1%; its authors call such edits weight-space
programming. Accuracy gains in reasoning can come from releasing ability a model already has or from adding problems it
can newly solve; for this edit, the paper finds mostly release. It introduces the beyond-reach test for looping reasoning
models: the test estimates the unedited model's empirical reach under eight decoding fixes (32 samples) and reads correct
answers beyond that reach against decoding-only references (the unedited model sampled again and with thinking off),
fine-tunes on the model's own answers and a distilled positive control (a 0.8B distilled from a 9B model). Disabling
thinking alone recovers 93% of the MATH-500 gain we reproduce (7.6% to 51.7%), and nearly all of the edit's correct
answers on always-looping problems lie within the decoding reach, as do the controls'. Matched on finished samples, the
unedited model with thinking off solves more problems beyond reach than the edit on MATH-500 and GSM8K. The test detects
distillation on GSM8K but only bounds additions on MATH-500 and MMLU-Pro math. What the edit keeps is single-sample
reliability, which voting over thinking-off samples at no more tokens matches or exceeds on MATH-500 and GSM8K.

## What the paper says is released, and where it is

| The paper | Here |
|---|---|
| "Prompts, per-problem outputs and analysis code are released" (Section 1) | Prompts: `wsa/grade.py` (`user_prompt`, the evaluation prompt), `wsa/gen.py` (`PROTOCOLS`, the decoding settings), `agent/assets/` (the agents' task, verbatim from its authors). Per-problem outputs: `results/runs/**/*.per_problem.json` and `*.scores.json`. Analysis code: `wsa/`, `paper/figures/make_figures.py` |
| "the raw generations on Hugging Face" (Section 1) | The dataset [yangxinye/steering-out-of-the-loop-generations](https://huggingface.co/datasets/yangxinye/steering-out-of-the-loop-generations), zstd-compressed, with the layout of `results/runs/`. The scripts expect them at `results/runs/<folder>/<protocol>_<set>.jsonl`, next to the per-problem files |
| "The dated record, with each rule's commit and push times, is released with the code" (Table 11) | `REGISTRATION.md` |
| "A supplement released with the code" (Appendix) | `supplement.pdf` |
| The agents' task "in full in the supplement" (Appendix) | `supplement.pdf`, Section S9; the files in `agent/assets/` |

## Contents

```
wsa/                       generation, scoring, edits, fine-tunes and every analysis (python -m wsa.<module>)
paper/numbers.tex          every number in the paper's text, as LaTeX macros (written by wsa.paper_numbers)
paper/tables/              every table of the paper and the supplement (all generated except reg.tex, Table 11)
paper/figures/             make_figures.py, the figures it writes, and figlib/ (the plotting helpers it imports, MIT)
results/*.json             summary results; every table, figure and number reads from these
results/runs/              per-problem outputs of every run: <folder>/<protocol>_<set>.per_problem.json (correctness of
                           each sample) and .scores.json (accuracy, share cut, mean tokens), and a few arrays (.npz)
results/data/              the benchmark and practice rows we evaluated on (copies of public datasets, see below)
agent/assets/              the agents' task message, system prompt, notices and evaluation prompt format (verbatim)
third_party/               the audited edit as published by its authors, with their rebuild script and license
scripts/                   the CPU reproduction and its checks
supplement.pdf             the supplementary material
REGISTRATION.md            when each analysis rule of Table 11 was written down, and what was known then
MANIFEST.tsv               every file with its size and SHA-256
```

## Setup

Python 3.12. The versions are the ones we ran.

```bash
pip install -r requirements.txt            # analyses, tables, numbers, scoring (CPU)
pip install -r requirements-figures.txt    # figures (CPU; we drew them in a separate environment)
pip install -r requirements-gpu.txt        # generation, edits that read activations, fine-tunes (CUDA 12.9 wheels)
```

## Reproducing the paper

### 1. Every table, number and figure, from the released results (CPU, a few minutes)

From the repository root:

```bash
bash scripts/reproduce_cpu.sh
```

It runs, in order, `python -m wsa.paper_numbers` (`paper/numbers.tex` and 29 tables), `python -m wsa.paper_tables`
(`coverage.tex`, `riskcov.tex`), `python -m wsa.covref_tables` (`covref.tex`, `majk.tex`) and
`python paper/figures/make_figures.py` (the figures), then `python scripts/check_outputs.py`, which compares every
regenerated table and `numbers.tex` byte for byte with the released copies (`MANIFEST.tsv`) and every figure page by
page at 150 dpi. Set `PYTHON` and `PYTHON_FIGURES` if the two requirement sets live in different environments. No
number in the paper is typed by hand, except values quoted from other work and Table 11 (`paper/tables/reg.tex`, from
`REGISTRATION.md`). Numbers are rounded half-up from the value as computed (7.55 -> 7.6).

### 2. The main table from the raw generations (CPU; needs the raw generations and the Qwen3.5-0.8B tokenizer)

```bash
python scripts/main_table_from_samples.py --samples <raw generations folder> --tok ckpt/base --work rescore
```

`--samples` is the folder of the raw generations in the layout of `results/runs` (decompressed). The script scores the
24 sample files behind Table 2 (eleven settings on MATH-500 and GSM8K, four samples per problem, and the two
81,920-token runs) with the authors' answer checker (`wsa.score`), reruns `wsa.e3` and `wsa.e6` on them, and compares
the per-problem correctness, the summary results and every cell of Table 2 with the released ones. It writes only to
`--work`.

### 3. Summary results, from the raw generations (CPU)

Most analyses read the raw generations (one JSON line per sample: `id`, `k`, `text`, `finish`, `n_tok`, `protocol`).
Each module's docstring gives its command, for example:

```bash
python -m wsa.rescue --runs results/runs --out results/rescue
python -m wsa.coverage                 # writes results/coverage.json
python -m wsa.own32                    # writes results/own32.json
python -m wsa.decoding_refs            # writes results/decoding_refs.json (the two decoding-only references; REGISTRATION.md, rule 7)
python -m wsa.reanchor                 # writes results/reanchor.json (the reading against those references)
```

Modules that need a tokenizer expect the base model in `ckpt/base`.

### 4. Generations (GPU)

1. **Models.** Download each model at the revision below into `ckpt/<name>` (`ckpt/base` for Qwen3.5-0.8B).
2. **Data.** The rows we used are in `results/data/`. `wsa.prepare` and `wsa.prepare_med` show how they were built from
   the public datasets.
3. **Edited checkpoints.** `wsa.edits` builds them on CPU as copies of `ckpt/base` with the edited tensors replaced:
   - `python -m wsa.edits authors --base ckpt/base --out ckpt/edit_authors` rebuilds the audited edit bit for bit,
     using the authors' `third_party/lm_understand_logs/apply_edit.py` and checking SHA-256 per tensor.
   - The textbook (mean-difference) edits use the directions measured by `wsa.direction`:
     `results/runs/meandiff/dirs.npz` (Qwen3.5-0.8B), `results/runs/layers/traits_08b.npz` (its other layers),
     `results/runs/l2b/traits_2b.npz` (Qwen3.5-2B), `results/runs/r1d/dirs.npz` (R1-Distill-Qwen-1.5B) and
     `results/runs/med_md/dirs.npz` (the medical direction). The learned baseline is `wsa.learn_edit`
     (`results/runs/learned/`).
4. **Fine-tunes.** `wsa.sft_data` and `wsa.sft` (the distilled 0.8B), `wsa.planted` (the own-answer fine-tunes and the
   planted fine-tunes), `wsa.release_aligned` (the data-aligned own-answer runs). Training summaries are in
   `results/runs/sft_ref3*/ckpt/` and `results/runs/planted/*/ckpt/`.
5. **Serving and sampling.** Serve a checkpoint with vLLM, then sample and score:

   ```bash
   vllm serve ckpt/base --served-model-name m --port 8000 --dtype bfloat16 --max-model-len 34816 \
       --gpu-memory-utilization 0.90 --max-num-seqs 512 --seed 0 --generation-config vllm \
       --gdn-prefill-backend triton --limit-mm-per-prompt '{"image":0,"video":0}'
   python -m wsa.gen --url http://127.0.0.1:8000 --ckpt ckpt/base --rows results/data/math500.jsonl --samples 4 \
       --protocol think35 --out results/runs/base/think35_math500.jsonl
   python -m wsa.score --rows results/data/math500.jsonl --gen results/runs/base/think35_math500.jsonl --samples 4 \
       --ckpt ckpt/base --caps
   ```

   Drop the last two vLLM flags for text-only models (Qwen3, R1-Distill, Gemma). We set `VLLM_USE_FLASHINFER_SAMPLER=0`.
   - **Protocols** (`wsa/gen.py`, `PROTOCOLS`): `think35` is the authors' evaluation protocol (thinking on, T 0.6,
     top-p 0.95, top-k 20, presence penalty 1.5, 32,768 tokens). Each decoding fix is that protocol with one change:
     `nothink35` (thinking off, 8,192 tokens), `nothink35_32k` (thinking off, full budget), `card_think` (the model
     card's T 1.0), `think35_rep11` (repetition penalty), `think35_tb8` (end-of-thinking bias) and `think35_pr2`
     (prompt only).
   - **Budget forcing and loop stop** continue an existing run instead of regenerating it (`python -m wsa.force plan`,
     then `merge`).
   - **More samples of a run** (the 32-sample decoding reaches and references): `wsa.seed_samples` copies the samples a run
     already has, and `wsa.gen` draws only the missing ones, with a seed per problem and sample index.

We ran generation on NVIDIA H200 GPUs and on an NVIDIA RTX PRO 6000 workstation GPU.

## Where each table and figure comes from

Table and figure numbers follow the preprint; S numbers are the supplement's.

| Paper | Content | Written by |
|---|---|---|
| Figure 1 | One released answer per domain; reach | `make_figures.py` (`fig1_examples`) from `teaser_examples.json`, `rescue.json`, `coverage.json`, `coverage_match.json` |
| Figure 2 | Accuracy against answers finished; released minus own | `make_figures.py` (`fig2`) from `abstain.json`, `completion_points.json`, `part1b_grid.json`, `rescue.json`, `rescue_more.json`, `headroom.json` |
| Figure 3 | Correct answers beyond the decoding reach of k samples; planted fine-tunes | `make_figures.py` (`fig3`) from `coverage_match.json`, `ruler_contrasts.json`, `planted.json`, `b2_thinking_off.json` |
| Figure 4 | Medicine | `make_figures.py` (`fig4`) from `rescue.json`, `abstain.json` |
| Figures S1, S2 | The agent's search; deferral | `make_figures.py` (`fig5`, `fig_deferral`) from `csweep.json`, `defer_control.json` |
| Table 1 | Main results, by research question | `wsa.paper_numbers` (`tables/headline.tex`) |
| Table 2 | Qwen3.5-0.8B on MATH-500 and GSM8K | `wsa.paper_numbers` (`main.tex`) from `e3.json`, `e6.json`, `forced_cap.json` and `runs/prompt/think35_pr2_*.scores.json`, `runs/base/think35_rep11_*.scores.json` |
| Table 3 | The beyond-reach test on every set and decoding reach | `wsa.paper_numbers` (`rules.tex`) |
| Table 4 | Controls | `wsa.paper_numbers` (`ctrl.tex`) |
| Table 5 | The flag on Qwen3.5-2B | `wsa.paper_numbers` (`second.tex`) |
| Table 6 | Terms | hand-written in the paper's source |
| Table 7 | Table 1 in detail, with MedQA | `wsa.paper_numbers` (`summary.tex`) |
| Tables 8-10 | Per-run tables at 32 samples; accuracy | `wsa.paper_numbers` (`pass32runs.tex`, `acc12.tex`, `own32runs.tex`) |
| Table 11 | Analysis rules, when each was written | hand-written (`reg.tex`), from `REGISTRATION.md` |
| Table 12 | The two references, every count | `wsa.paper_numbers` (`refs.tex`) from `decoding_refs.json` |
| Tables 13-20 | Medicine, released against own, voting, shares by k, runs, both finished, mixtures, MMLU-Pro math | `wsa.paper_numbers` (`med`, `pair`, `kshare`, `runs`, `both`, `mix`, `mmlu`), `wsa.covref_tables` (`majk`) |
| Tables S1-S15 | The supplement's tables | `wsa.paper_numbers` (`ledger`, `calib`, `controls`, `controlsmmlu`, `levels`, `flagk`, `runsflag`, `rulesflag`, `kdiff`, `scale`, `planted`, `frontier`), `wsa.paper_tables` (`coverage`, `riskcov`), `wsa.covref_tables` (`covref`) |
| Text | Every number | `wsa.paper_numbers` (`numbers.tex`) |

Each table's block in `wsa/paper_numbers.py` ends with the line that writes it (search for `"tables" / "<name>.tex"`);
the result files it reads are loaded in that block or above it. The module that writes a result file is named in the
file's own module docstring command (`python -m wsa.<module> ... --out results/<file>`) or in its
`Path("results/<file>.json").write_text(...)` line.

## Names in the code and result files

Two of the paper's terms have other names in the code and result files. The own-answer fine-tunes are `release s0` to
`release s3`, `aligned s1` and `aligned s2` (data-aligned), `release pooled`, and `release-only fine-tune` in
`beyond_share.json`; the self-training runs are `thinking-off release s1` and `s2`. The decoding reach is `ruler`
(`rulers`, `ruler_samples`, `beyond_ruler_problems`), and the unedited model sampled again is
`unedited, second ruler draw`.

## Run folders

| Folder | What it holds |
|---|---|
| `base/` | Qwen3.5-0.8B unedited: the protocol and every decoding fix |
| `edit_authors/` | The agent's edit |
| `meandiff_*`, `random_s*` | Textbook (mean-difference) edits at several strengths; random directions on the same neurons |
| `e3/`, `e6/`, `prompt/` | End-of-thinking bias and the full-budget thinking-off arm; the 81,920-token cap; prompt only |
| `med_*`, `mmlu_*`, `medqa9b/` | MedQA and MMLU-Pro health; the medical-direction edit; Qwen3.5-9B for deferral |
| `headroom/` | MMLU-Pro math |
| `sft_ref3*/` | The distilled 0.8B (three training seeds) |
| `planted/` | Own-answer fine-tunes (seeds, data-aligned), self-training on thinking-off answers, and the planted fine-tunes |
| `pass32/`, `r12/`, `r13/` | 32 samples per model: the decoding reaches, the controls, the unedited model sampled again, the thinking-off reference |
| `c2b/`, `l2b/` | Qwen3.5-2B |
| `r1d/`, `lowtemp/`, `screen*/` | R1-Distill-Qwen-1.5B and the screens of other small models |
| `grid/`, `csweep/`, `layers/`, `learned/`, `e2/`, `loopwrite/` | Searches around the edit on practice problems |
| `agent_eval/` | The two frontier agents' edits on the test sets |

## Models and data

| Model | Hugging Face id | Revision |
|---|---|---|
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` |
| Qwen3.5-2B | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-0.6B (medical screen only) | `Qwen/Qwen3-0.6B` | not recorded |
| DeepSeek-R1-Distill-Qwen-1.5B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| Gemma 4 E2B-it | `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| Gemma 3 270M-it | `google/gemma-3-270m-it` | `ac82b4e` |

| Data | Source | Used for |
|---|---|---|
| MATH-500 | `HuggingFaceH4/MATH-500`, test | main test set |
| GSM8K | `openai/gsm8k`, main, test | main test set |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` at `b189ec765aa7ed75c8acfea42df31fdae71f97be`, test, math and health | mathematics with room above the model's own answers; medicine |
| MedQA | `GBaker/MedQA-USMLE-4-options`, test (train for the medical direction) | medicine |
| MedXpertQA | `TsinghuaC3I/MedXpertQA` at `7e7c465a68eb2b866926bfa59c8c9d17a8daba65`, Text, test | medical screen |
| PubMedQA | `qiaojin/PubMedQA`, pqa_labeled, the official 500-question test split | medical screen |
| Practice problems | MATH and GSM8K train, as decontaminated by the edit's authors ([lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs), `exp8_math`) | choosing settings and strengths, directions, fine-tune pools; never the test sets |
| AIME 2024-2025 | `HuggingFaceH4/aime_2024` and `MathArena/aime_2025`, 60 problems (ids, years and answers only here; see below) | screens of other models |
| MATH level 5 | MATH train, 200 level-5 problems | screens of other models |

The files in `results/data/` are copies of these public datasets and keep their licenses: MIT for GSM8K, MMLU-Pro,
MedXpertQA and PubMedQA; CC BY 4.0 for MedQA (the license of `GBaker/MedQA-USMLE-4-options`). The MATH-500 dataset
card names no license; the MATH dataset its problems come from, and the MATH training problems we used, are MIT.

AIME problems are copyrighted by the Mathematical Association of America and are not included.
`results/data/aime2425.jsonl` keeps each problem's `id`, `year` and `answer` only (`aime2024_I_1` is problem 1 of the
2024 AIME I). The problem text is in `HuggingFaceH4/aime_2024` and `MathArena/aime_2025`; add it as a `problem` field
before sampling these rows with `wsa.gen`. No table, number or figure reads it: the screen's results are in
`results/part4_screen_hard.json` and `results/runs/`.

## The audited edit and the agents' task

`third_party/lm_understand_logs/` holds the edit (`p50c`) published by Takehi, Teoh, Zhang and Khattab with their
blog post [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) and their logs
([RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)): the sparse diff of two `down_proj`
matrices (layers 15 and 19) and their rebuild script, under their license (CC BY 4.0 for logs and data, MIT for
scripts). `agent/assets/` copies their task message, the agents' instructions and notices, and their evaluation prompt
format (`agent/assets/SOURCE.md` lists each file's origin). `wsa/grade.py` is adapted from their answer checker (MIT).

## Not in this repository

- **Raw generations** (`results/runs/**/*.jsonl`): in the Hugging Face dataset
  [yangxinye/steering-out-of-the-loop-generations](https://huggingface.co/datasets/yangxinye/steering-out-of-the-loop-generations), without the AIME and Gemma 3 270M screen outputs
  (licenses), a fine-tuning reference the paper does not use and three unfinished practice runs. To unpack them in place: `hf download yangxinye/steering-out-of-the-loop-generations
  --repo-type dataset --local-dir results/runs`, then `zstd -d` on each `.jsonl.zst`.
- **Weights.** Edited checkpoints are rebuilt from the public models with `wsa.edits`. The fine-tuned checkpoints
  (distilled and own-answer runs) and the two frontier agents' submitted tensors are not released here.
- **The agents' harness** (the loop that sent the task to each frontier agent and ran its code in a sandbox); the
  agents' per-turn usage is summarised in `results/agent_usage.json`.

## License

MIT for our code (`LICENSE`). Third-party files keep their own licenses.

## Citation

If you use this code, the per-problem outputs or the raw generations, please cite:

```bibtex
@article{yang2026steering,
  title   = {Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?},
  author  = {Yang, Xinye and Wang, Yuli and Bai, Harrison},
  journal = {arXiv preprint arXiv:2611.38097},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.38097}
}
```

A machine-readable version is in `CITATION.cff`.
