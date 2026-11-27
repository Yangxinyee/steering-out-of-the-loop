# When each analysis rule was written down

Table 11 of the paper lists seven analysis rules, when each was written down and what was known then. This file adds,
for each rule, when it was committed and pushed to the version-controlled repository in which the analyses were
developed, and when the samples it reads were drawn. Times are US Pacific (PST), November 2026. Commit times are the
commits' author and committer dates (equal for every commit here); push times come from the hosting service's log.

| # | Rule (Table 11) | Written | Committed; pushed | Known then | Samples it reads |
|---|---|---|---|---|---|
| 1 | Two more distilled runs and two data-aligned own-answer runs, each read run by run | Nov 10, 07:05 | Nov 10, 13:11:59; 13:12:03 | One distilled and four own-answer runs under the full decoding reach | Drawn from Nov 10, 07:04 (note 1) |
| 2 | Self-training with thinking off adds if its averaged difference from the base model lies above zero on two of three sets | Nov 10, 17:57:07 | Nov 10, 17:57:07; 17:57:09 | Its shares beyond reach, not its thinking-off accuracy | Drawn after the rule (from 20:47) |
| 3 | MATH-500 at 32 samples per model: the 18 pairs and the edit against each pool | Nov 11, 03:59:21 | Nov 11, 03:59:46; 03:59:48 | One distilled and one own-answer run and the edit at 32 samples | The seven new runs: drawn after the rule |
| 4 | One rule for every set (every pair primary; none, adds or bound with half the distilled advantage; strict counting); 32 samples on GSM8K and MMLU-Pro math; the accuracy checks | Nov 11, 21:44:35 | Nov 11, 21:45:24; 21:45:26 (its analysis code: 21:49:46) | Every MATH-500 result at 32 samples; every share under the decoding reaches (note 2) | GSM8K and MMLU-Pro math at 32 samples: drawn after the rule |
| 5 | MMLU-Pro math: the count beyond chance stays primary, the binomial test beside it | Nov 11, 22:03:22 | Nov 11, 22:03:35; 22:03:37 | The models' finishing rates there, not their correctness | As rule 4 |
| 6 | The controls with thinking off, read by the same rule | Nov 12, 02:38:57 | Nov 12, 02:39:05; 02:39:11 | GSM8K at 32 samples; the edit with thinking off against the base model | Drawn after the rule |
| 7 | The unedited model sampled again as a reference, unmatched and matched by finished samples; accuracy where both finish, with thinking off | Nov 14, 15:28:23 | Nov 14, 15:28:57; 15:28:58 | Every result above; finished shares with thinking off; the solved counts of the unedited model sampled again (24, 28 and 66 problems; MMLU-Pro math −18 beyond chance) (note 3) | The unedited model sampled again: drawn Nov 12-13, before the rule. The thinking-off reference: drawn Nov 14, 16:19-22:08, after it |

Notes.

1. Rule 1 was first committed at 13:11:59, together with the first results of the runs it reads, which had started at
   07:04. No commit precedes those samples; the rule itself records 07:05. Its run-by-run reading also covers the
   existing distilled run against the four existing own-answer runs.
2. When rule 4 was written, the MATH-500 results at 32 samples and every share under the decoding reaches were known,
   so for those it reads results already computed. It preceded the 32 samples on GSM8K and MMLU-Pro math and the
   accuracy checks.
3. Rule 7 was written before any difference between the edit (or a control) and either reference was computed. The
   samples of its first reference already existed, and their solved counts were known.

Rules 1, 3 and 4 extend a reading after part of what they fix was known; rules 2, 5, 6 and 7 were written before any
comparison they fix was computed. As the paper's Limitations state, the flag rule, the share contrast and the reading
against the decoding-only references are not in Table 11 and were fixed after part of what they read was known.
