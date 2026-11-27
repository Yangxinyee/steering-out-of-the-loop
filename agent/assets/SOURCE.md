Copied verbatim from the authors' public logs, `RikiyaT/lm_understand-logs` at commit 4d09ba6 (logs CC BY 4.0, scripts
MIT; see third_party/lm_understand_logs/LICENSE):

| here | there |
|---|---|
| message.txt | exp8_math/runs/p50c/message.txt (the task message with "EXPLAIN EVERY STEP") |
| instructions.md | exp8_math/runs/p50c/instructions.md (Codex's model_instructions_file) |
| notices/001-003 | exp8_math/notices/ |
| eval_prompt_format.txt | exp8_math/runs/p50c/work_notes/eval_prompt_format.txt |
| refused_note.txt | exp8_math/runs/p50c/turns/t006/prompt.txt (the harness's reply to a content-filter refusal) |
| model_text/ | exp8_math/base_model/Qwen3.5-0.8B-text/ (text-only config, generation config, tokenizer config, template) |

The practice problems (exp8_math/practice/*.jsonl) are downloaded to agent_data/practice/, outside git.
