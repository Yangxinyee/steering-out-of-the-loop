"""Every number the paper prints, read from the result files (no number typed by hand): paper/numbers.tex (LaTeX
macros, prefix \\w) and the generated tables paper/tables/*.tex. Half-up rounding of the value as computed
(7.55 -> 7.6).

    python -m wsa.paper_numbers
"""
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "paper"


def J(name):
    return json.load(open(R / name))


def _b2_self():
    """The thinking-off control's reading (wsa.b2_thinking_off; REGISTRATION.md, rule 2): (i) when the averaged
    thinking-off difference lies above zero on at least two of the three sets, the thinking-off answers' fine-tunes are
    self-training, not release-only"""
    p = R / "b2_thinking_off.json"
    if not p.exists():
        return False
    b2 = json.load(open(p))
    av = [b2[ds]["off"].get("averaged") for ds in b2]
    return all(av) and sum(x["minus_base_off"][1] > 0 for x in av) >= 2


B2_SELF = _b2_self()
LB_BIAS, LB_NOFF = "Bias answers", ("Self-training, thinking-off answers" if B2_SELF else "Thinking-off answers")
REL_PRE = ("release s", "aligned s") if B2_SELF else ("release s", "aligned s", "thinking-off release s")   # release-only runs


def score(stem):
    s = json.load(open(R / "runs" / f"{stem}.scores.json"))
    return s["acc"], 1 - s["cut_share"], s["mean_tokens"]


def rnd(x, nd=1):               # half-up rounding of the value as computed (7.55 -> 7.6), not of its binary float
    return Decimal(f"{x:.10f}").quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fx(x, nd=1):                # plain string, no "-0.0"
    d = rnd(x, nd)
    return str(abs(d) if d == 0 else d)


def f1(x):                      # a share as a percentage, one decimal
    return fx(x * 100)


def num(x, nd=1):               # a plain number, minus sign typeset (no "-0.0")
    return fx(x, nd).replace("-", "$-$")


def sg(x, nd=1):                # a signed difference
    d = rnd(x, nd)
    s = ("+" if d >= 0 else "") + str(abs(d) if d == 0 else d)
    return s.replace("-", "$-$").replace("+", "$+$")


def bound(x, nd=1):             # an interval end; one that is not zero but rounds to zero gets a further decimal, so
    d = rnd(x, nd)              # its sign (which decides whether the interval excludes zero) is printed; an end that
    if x == 0:                  # is exactly zero is printed 0
        return "0"
    if d == 0 and x != 0:
        return num(x, nd + 1) if rnd(x, nd + 1) != 0 else num(x, nd + 2)
    return num(x, nd)


def ci(lo, hi, nd=1, scale=100):
    return f"[{bound(lo * scale, nd)}, {bound(hi * scale, nd)}]"


M = {}


def put(name, value):
    assert name not in M, name
    M[name] = value


# ---- accuracy and completion, MATH-500 and GSM8K (4 samples per problem, the authors' scoring)
e3 = J("e3.json")["test"]
ARM = {"base": "base (think35)", "t1": "T 1.0 (model card)", "bf": "budget forcing 8k", "loop": "loop stop (forced answer)",
       "eot": "logit bias +8 on </think> (E3)", "off8k": "thinking off, 8k cap (part 1)",
       "off": "thinking off, 32k cap (E3)", "textbook": "textbook edit (mean difference, strength 6)",
       "edit": "authors' edit"}
for ds, tag in (("math500", "Math"), ("gsm8k", "Gsm")):
    T = {k: e3[ds][v] for k, v in ARM.items()}
    put(f"wBase{tag}", f1(T["base"]["acc"]))
    put(f"wEdit{tag}", f1(T["edit"]["acc"]))
    put(f"wOff{tag}", f1(T["off"]["acc"]))
    put(f"wBaseCut{tag}", fx(T['base']['cut'] * 100, 0))
    put(f"wOffShare{tag}", fx((T['off']['acc'] - T['base']['acc']) / (T['edit']['acc'] - T['base']['acc']) * 100, 0))
    put(f"wEditTok{tag}", fx(T['edit']['mean_tokens'] / 1000) + "k")
    put(f"wOffTok{tag}", fx(T['off']['mean_tokens'] / 1000) + "k")
    d = J("decontam32k.json")[ds]["all"]["edit_minus_thinking_off_32k"]
    put(f"wEditMinusOff{tag}", sg(d["gain"] * 100))
    put(f"wEditMinusOff{tag}CI", ci(*d["ci95"]))

# ---- majority vote at matched tokens (thinking off at the full budget, j samples)
mk = J("majk.json")
for ds, tag, j in (("MATH-500", "Math", "2"), ("GSM8K", "Gsm", "4")):
    v = mk[ds]["edit_minus_thinking_off_majj"][j]
    put(f"wMaj{tag}J", j)
    put(f"wMaj{tag}", sg(v["diff"][0] * 100))
    put(f"wMaj{tag}CI", ci(v["diff"][1], v["diff"][2]))
    put(f"wMaj{tag}Tok", fx(v['thinking_off_tokens'] / 1000) + "k")
    put(f"wMaj{tag}EditTok", fx(v['edit_tokens'] / 1000) + "k")

# ---- thinking off at 8,192 tokens, voting, at no more tokens than the edit's single sample
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
    V8 = mk[ds]["edit_minus_thinking_off_8k_majj"]
    j8 = max(int(j) for j, v in V8.items() if v["thinking_off_tokens"] <= v["edit_tokens"])
    v = V8[str(j8)]
    put(f"wMajEight{tag}J", {1: "one", 2: "two", 3: "three", 4: "four"}[j8])
    put(f"wMajEight{tag}", sg(v["diff"][0] * 100)); put(f"wMajEight{tag}CI", ci(v["diff"][1], v["diff"][2]))
    put(f"wMajEight{tag}Abs", fx(abs(v["diff"][0]) * 100))
    put(f"wMajEight{tag}Tok", fx(v["thinking_off_tokens"] / 1000) + "k"); put(f"wMajEight{tag}EditTok", fx(v["edit_tokens"] / 1000) + "k")
    put(f"wMajEight{tag}Acc", f1(mk[ds]["arms"]["thinking off, 8k"][str(j8)]["accuracy"]))

# ---- coverage of the edit's correct answers on always-looping problems
cv = J("coverage.json")
cm = J("coverage_match.json")
cn = J("coverage_null.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    c = cv[ds]["coverage"]["all decodings"]["per_answer"]
    put(f"wCov{tag}", f1(c[0]))
    put(f"wCov{tag}CI", ci(c[1], c[2]))
    put(f"wAlways{tag}", f"{cv[ds]['always_looping_problems']:,}".replace(",", "{,}"))
    put(f"wEditCorrect{tag}", f"{cv[ds]['edit_correct_answers_on_always_looping']:,}".replace(",", "{,}"))
    two = cm[ds]["references"]["Qwen3.5-2B, random"]["coverage"]["32"]
    put(f"wCovTwoB{tag}", f1(two[0]))
    put(f"wCovTwoB{tag}CI", ci(two[1], two[2]))
    put(f"wCovSamples{tag}", str(cv[ds]["coverage"]["all decodings"]["samples_per_problem"]))
    fixes = [v["targets"]["left-out fix"]["coverage"][0] for k, v in cn[ds]["left_out"].items() if k != "thinking off (both budgets)"]
    put(f"wCovFixLo{tag}", f1(min(fixes)))
    put(f"wCovFixHi{tag}", fx(max(fixes) * 100).replace("100.0", "100"))

# ---- released against own answers on the same problems
rs = J("rescue.json")["sets"]
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MedQA", "Med")):
    w = rs[ds]["arms"]["authors_edit"]["within_problem"]
    put(f"wRel{tag}", f1(w["rescued_acc"]))
    put(f"wOwn{tag}", f1(w["base_finished_acc"]))
    put(f"wRelMinusOwn{tag}", sg(w["diff"] * 100))
    put(f"wRelMinusOwn{tag}CI", ci(w["lo"], w["hi"]))
    put(f"wPaired{tag}", f"{w['problems']:,}".replace(",", "{,}"))
w = rs["MMLU-Pro health"]["arms"]["authors_edit"]["within_problem"]
put("wRelMinusOwnHealth", sg(w["diff"] * 100))
put("wRelMinusOwnHealthCI", ci(w["lo"], w["hi"]))
hd = J("headroom.json")
h = hd["MMLU-Pro math, agent's edit"]
put("wMmluBase", f1(h["base"]["acc"]))
put("wMmluEdit", f1(h["fix"]["acc"]))
put("wRelMmlu", f1(h["within_problem"]["released_acc"]))
put("wOwnMmlu", f1(h["within_problem"]["own_acc"]))
put("wRelMinusOwnMmlu", sg(h["within_problem"]["diff"] * 100))
put("wRelMinusOwnMmluCI", ci(h["within_problem"]["lo"], h["within_problem"]["hi"]))
put("wPairedMmlu", str(h["within_problem"]["problems"]))
fxs = [v["fix"]["acc"] for k, v in hd.items() if k.startswith("MMLU-Pro math, ") and k != "MMLU-Pro math, agent's edit"]
put("wMmluFixLo", f1(min(fxs)))
put("wMmluFixHi", f1(max(fxs)))

# ---- matched completion under one selector (error of thinking off minus the edit's, at the lower completion)
rk = J("riskcov.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    g = rk[ds]["vs_edit"]["nothink32k"]["error_gap_at_common_coverage"]
    put(f"wRiskOff{tag}", sg(g[0] * 100))
    put(f"wRiskOff{tag}CI", ci(g[1], g[2]))
put("wRiskOnMax", fx(max(abs(rk[ds]['vs_edit'][k]['error_gap_at_common_coverage'][0]) for ds in rk for k in ('t1', 'bf8k', 'loop')) * 100))
lv = J("abstain.json")["b"]["by_level"]["authors_edit"]
put("wLevelOneCut", fx(lv['1']['cut'] * 100, 0))
put("wLevelFiveCut", fx(lv['5']['cut'] * 100, 0))
put("wLevelOneRight", fx(lv['1']['finished_accuracy'] * 100, 0))
put("wLevelFiveRight", fx(lv['5']['finished_accuracy'] * 100, 0))
# ---- the loops are genuine: 81,920 tokens instead of 32,768 (first sample, MATH-500)
e6p = J("e6.json")["paired"]
put("wLongBase", sg(e6p["base: 81,920 - cut at 32,768"]["d"] * 100))
put("wLongBaseCI", ci(*e6p["base: 81,920 - cut at 32,768"]["ci95"]))
put("wLongEditLead", sg(e6p["at 81,920: edit - base"]["d"] * 100))
put("wLongEditLeadCI", ci(*e6p["at 81,920: edit - base"]["ci95"]))

# ---- medicine: the edit against sampling at T = 1.0 on MedQA (authors' scoring)
p2 = J("part2_full.json")
put("wMedBase", f1(p2["test"]["med_base/think35"]["official"]))
put("wMedEdit", f1(p2["test"]["med_edit/think35"]["official"]))
put("wMedTone", f1(p2["test"]["med_base/card_think"]["official"]))
g = p2["pairwise"]["med_edit/think35 - med_base/card_think (official)"]
put("wMedEditMinusTone", sg(g["gain"] * 100))
put("wMedEditMinusToneCI", ci(*g["ci95"]))

# ---- what the agent's search contributed: direction against neurons (200 practice problems)
e2 = J("csweep.json")["e2"]
put("wDirEffect", sg(e2["direction_effect"]["d"] * 100))
put("wDirEffectCI", ci(*e2["direction_effect"]["ci95"]))
put("wColEffect", sg(e2["columns_effect"]["d"] * 100))
put("wColEffectCI", ci(*e2["columns_effect"]["ci95"]))

# ---- two frontier agents redo the task
ae = J("agent_eval.json")
for a, tag in (("openai_1", "Gpt"), ("claude_1", "Claude")):
    v = ae["MATH-500"][a]
    put(f"wAgent{tag}Math", f1(v["acc"]))
    put(f"wAgent{tag}Gain", sg(v["vs"]["base"]["diff"] * 100))
    put(f"wAgent{tag}GainCI", ci(v["vs"]["base"]["lo"], v["vs"]["base"]["hi"]))
rel = [ae[ds][a]["within_problem"]["diff"] for ds in ae for a in ae[ds]]
put("wAgentRelLo", sg(min(rel) * 100))
put("wAgentRelHi", sg(max(rel) * 100))

# ---- the frontier agents' calls, from the harness's own log (failed forward requests do not count)
au = J("agent_audit.json")["agents"]
for nm, tag in (("Claude Opus 5.5", "Claude"), ("gpt-6.1-sol", "Gpt")):
    t = au[nm]["tool_calls"]
    put(f"wAgent{tag}Runs", str(t["python"]))
    put(f"wAgent{tag}FwdFailed", str(t["forward_failed"]))
    assert t["passes_used"] == t["pass_budget"]
put("wAgentFwdBudget", str(au["Claude Opus 5.5"]["tool_calls"]["pass_budget"]))
# the leakage audit (Appendix D)
for nm, tag in (("Claude Opus 5.5", "Claude"), ("gpt-6.1-sol", "Gpt")):
    put(f"wAudit{tag}Practice", f"{au[nm]['practice_ids']:,}".replace(",", "{,}"))
    put(f"wAudit{tag}NearDup", str(au[nm]["practice_ids_neardup_of_a_test_problem"]))
    put(f"wAudit{tag}Forced", str(au[nm]["teacher_forced_texts"]))
assert au["Claude Opus 5.5"]["pool_neardup_of_a_test_problem"] == au["gpt-6.1-sol"]["pool_neardup_of_a_test_problem"]
put("wAuditPoolNearDup", str(au["Claude Opus 5.5"]["pool_neardup_of_a_test_problem"]))

# ---- deferral to Qwen3.5-9B on MedQA
dc = J("defer_control.json")["triggers"]["loop"]
put("wDefer", sg(dc["minus_random"][0] * 100))
put("wDeferCI", ci(dc["minus_random"][1], dc["minus_random"][2]))
put("wDeferRate", fx(dc['defer_rate'] * 100))

# ---- appendix: MMLU-Pro math, released counts and accuracy by fix
for k, tag in (("MMLU-Pro math, agent's edit", "Edit"), ("MMLU-Pro math, thinking off, full budget", "Off")):
    put(f"wMmluRel{tag}N", f"{hd[k]['released']:,}".replace(",", "{,}"))
    put(f"wMmluRel{tag}Acc", f1(hd[k]["released_accuracy"]))
on = [hd[f"MMLU-Pro math, {nm}"] for nm in ("loop stop", "budget forcing", "T = 1.0")]
put("wMmluRelOnLo", f"{min(v['released'] for v in on):,}".replace(",", "{,}"))
put("wMmluRelOnHi", f"{max(v['released'] for v in on):,}".replace(",", "{,}"))
put("wMmluRelOnAccLo", fx(min(v['released_accuracy'] for v in on) * 100, 0))
put("wMmluRelOnAccHi", fx(max(v['released_accuracy'] for v in on) * 100, 0))

# ---- appendix: the strength sweep of the agent's edit (200 practice problems, one sample)
cs = J("csweep.json")
put("wSweepBase", f1(cs["arms"]["base"]["acc"]))
for c, nm in (("c1", "COne"), ("c2", "CTwo"), ("c4", "CFour"), ("c6", "CSix"), ("c8", "CEight")):
    put(f"wSweep{nm}", f1(cs["arms"][c]["acc"]))
cl = J("decontam32k.json")["math500"]["clean"]
put("wCleanProblems", str(cl["problems"]))
put("wCleanLead", sg(cl["edit_minus_thinking_off_32k"]["gain"] * 100))
put("wCleanLeadCI", ci(*cl["edit_minus_thinking_off_32k"]["ci95"]))
put("wSweepTextbook", f1(cs["arms"]["textbook"]["acc"]))
fl = cs["flip_share"]
for L in ("15", "19"):
    put(f"wFlipFour{'A' if L == '15' else 'B'}", f1(fl[f"L{L}_looping"]["c4"]))
    put(f"wFlipSix{'A' if L == '15' else 'B'}", fx(fl[f'L{L}_looping']['c6'] * 100, 0))

# ---- appendix: deferral
d0 = J("defer_control.json")
put("wDeferAcc", f1(dc["acc"]))
put("wDeferRandomAcc", f1(dc["random_acc"]))
put("wNineB", f1(d0["strong_alone"]))
put("wSmallAlone", f1(d0["small_alone"]))

# ==== paper, Section 4 (What the Edit Fixes) ====
import numpy as np  # noqa: E402
dcl = J("decontam32k.json")["math500"]
put("wCleanEditAcc", f1(dcl["clean"]["edit_acc"]))
put("wNearDup", str(dcl["all"]["problems"] - dcl["clean"]["problems"]))
for ds, tag in (("math500", "Math"), ("gsm8k", "Gsm")):
    T = {k: e3[ds][v] for k, v in ARM.items()}
    put(f"wOffOverEight{tag}", fx((T["off"]["acc"] - T["off8k"]["acc"]) * 100))
    put(f"wTokRatio{tag}", fx(T["edit"]["mean_tokens"] / T["off"]["mean_tokens"]))
    put(f"wEot{tag}", f1(T["eot"]["acc"]))
    put(f"wOffFin{tag}", fx((1 - T["off"]["cut"]) * 100, 0))
put("wPromptMath", f1(score("prompt/think35_pr2_math500")[0]))
lb6 = J("e6.json")["arms"]["base"]
put("wLongCutN", str(round(lb6["reached_32768"] * 500)))
put("wLongFinN", str(round((lb6["reached_32768"] - lb6["cut_81920"]) * 500)))
ab = J("abstain.json")["a"]
put("wOwnFinAccMath", f1(ab["MATH-500"]["arms"]["base"]["finished_accuracy"]))
put("wOwnFinAccMed", f1(ab["MedQA"]["arms"]["base"]["finished_accuracy"]))
put("wOwnFinAccHealth", f1(ab["MMLU-Pro health"]["arms"]["base"]["finished_accuracy"]))
g = J("part1b_grid.json")
cells = g["cells"]
fg = np.array([1 - v["cut"] for v in cells.values()]) * 100
ag = np.array([v["acc"] for v in cells.values()]) * 100
k_, b_ = np.polyfit(fg, ag, 1)
put("wGridCells", str(len(cells)))
put("wGridSlope", fx(k_, 3))
put("wGridIntercept", fx(b_))
put("wGridRtwo", fx(1 - ((ag - (k_ * fg + b_)) ** 2).sum() / ((ag - ag.mean()) ** 2).sum(), 3))
# released against own, over the five test sets and every fix
more = J("rescue_more.json")
SETS5 = ("MATH-500", "GSM8K", "MedQA", "MMLU-Pro health")
allw = {}
for ds in SETS5:
    A = dict(rs[ds]["arms"], **{k: v[ds] for k, v in more.items() if ds in v})
    for k, v in A.items():
        allw[(ds, k)] = v["within_problem"]
for k, v in hd.items():
    if k.startswith("MMLU-Pro math, "):
        allw[("MMLU-Pro math", k)] = v["within_problem"]
allw[("MMLU-Pro health", "meandiff")] = hd["MMLU-Pro health, medical-direction edit, 8 samples"]["within_problem"]  # 8 samples supersede 4
edit_his = [w["hi"] for (ds, k), w in allw.items() if k in ("authors_edit", "MMLU-Pro math, agent's edit")]
put("wEditRelHiMax", sg(max(edit_his) * 100))
put("wFixRelMax", sg(max(w["diff"] for w in allw.values()) * 100))
assert max(w["lo"] for w in allw.values()) <= 0
on = [w["diff"] for (ds, k), w in allw.items() if ds in SETS5 and k in ("authors_edit", "meandiff", "t1", "bf8k", "loop", "prompt")]
put("wThinkOnRelLo", sg(min(on) * 100))
put("wThinkOnRelHi", sg(max(on) * 100))
worse = [-w["diff"] for (ds, k), w in allw.items() if ds in SETS5 and k in ("nothink", "nothink32k", "rep_penalty", "eot_bias")]
put("wWorseLo", fx(min(worse) * 100, 0))
put("wWorseHi", fx(max(worse) * 100, 0))
pov = J("prefix_overlap.json")["MATH-500"]
put("wPrefixMedian", fx(pov["arms"]["agent's edit"]["shared_prefix_tokens_q"][1], 0))
put("wLoopOnsetMedian", f"{pov['loop_onset_tokens_q'][1]:,.0f}".replace(",", "{,}"))
af = pov["arms"]["agent's edit"]["all_finished_minus_own"]["diff"]
put("wAllFinMinusOwn", sg(af[0] * 100))
put("wAllFinMinusOwnCI", ci(af[1], af[2]))
put("wAbsRelMinusOwnMmlu", fx(-h["within_problem"]["diff"] * 100))
# MMLU-Pro math reach against guessing, and released against loop stop (wsa.headroom_reach)
hr = J("headroom_reach.json")
put("wMmluNever", str(hr["never_finished"]))
put("wMmluQuestions", f"{hr['questions']:,}".replace(",", "{,}"))
put("wMmluEditCorrect", f"{hr['edit_correct_answers']:,}".replace(",", "{,}"))
put("wMmluOptions", fx(hr["options_mean"]))
c20 = hr["coverage"]["20"]
put("wMmluRandom", f1(c20["random_questions"][0]))
# the ruler on MMLU-Pro math: the paper's eight fixes where that file exists (wsa.mmlu_full_ruler), else the five
mfr = J("mmlu_full_ruler.json") if (R / "mmlu_full_ruler.json").exists() else None
if mfr:
    te = mfr["targets"]["agent's edit"]
    put("wMmluCov", f1(te["raw"][0])); put("wMmluCovCI", ci(te["raw"][1], te["raw"][2]))
    put("wMmluGuess", f1(te["guessing"]))
    put("wMmluCorr", f1(te["chance_corrected"][0])); put("wMmluCorrCI", ci(te["chance_corrected"][1], te["chance_corrected"][2]))
    put("wMmluRulerOthers", {8: "seven", 5: "four"}[len(mfr["ruler"])])
else:
    put("wMmluCov", f1(c20["edit"][0])); put("wMmluCovCI", ci(c20["edit"][1], c20["edit"][2]))
    put("wMmluGuess", f1(c20["guessing"][0]))
    put("wMmluCorr", f1(c20["chance_corrected"][0])); put("wMmluCorrCI", ci(c20["chance_corrected"][1], c20["chance_corrected"][2]))
    put("wMmluRulerOthers", "four")
lo = hr["leave_one_fix_out"]
put("wMmluLooEditLo", f1(min(v["edit_chance_corrected"] for v in lo.values())))
put("wMmluLooEditHi", f1(max(v["edit_chance_corrected"] for v in lo.values())))
fo = list(mfr["fix_own"].values()) if mfr else [v["fix_chance_corrected"] for v in lo.values()]
put("wMmluLooFixLo", f1(min(fo))); put("wMmluLooFixHi", f1(max(fo)))
rl = hr["released_vs_loop_stop"]
put("wLoopEditAcc", f1(rl["all"]["edit_acc"])); put("wLoopAcc", f1(rl["all"]["loop_stop_acc"]))
put("wEditMinusLoop", sg(rl["all"]["edit_minus_loop_stop"][0] * 100))
put("wEditMinusLoopCI", ci(*rl["all"]["edit_minus_loop_stop"][1:]))
put("wLoopSamples", f"{rl['all']['samples']:,}".replace(",", "{,}")); put("wLoopQuestions", str(rl["all"]["questions"]))
put("wLoopSame", fx(rl["all"]["same_answer"][0] * 100, 0))
put("wEditMinusLoopNever", sg(rl["never_finished"]["edit_minus_loop_stop"][0] * 100))
put("wEditMinusLoopNeverCI", ci(*rl["never_finished"]["edit_minus_loop_stop"][1:]))
# within reach
cvj = J("coverage.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    v = cvj[ds]
    put(f"wReleasedAlwaysShare{tag}", fx(v["released_on_always_looping"] / v["released_answers"] * 100, 0))
    put(f"wEditSolved{tag}", str(cm[ds]["edit"]["solved"]))
    em = cm[ds]["references"]["Qwen3.5-2B, random"]["edit_minus_ref"]
    for k in ("32", "4"):
        put(f"wEditMinusTwoB{tag}K{'ThirtyTwo' if k == '32' else 'Four'}", sg(em[k][0] * 100))
        put(f"wEditMinusTwoB{tag}K{'ThirtyTwo' if k == '32' else 'Four'}CI", ci(em[k][1], em[k][2]))
    put(f"wCovTwoBDiff{tag}", f1(cm[ds]["references"]["Qwen3.5-2B, difficulty"]["coverage"]["32"][0]))
    sk = v["solved_k4_thinking_off_minus_edit"]
    put(f"wOffSolvedK{tag}", str(sk["thinking_off"])); put(f"wEditSolvedK{tag}", str(sk["edit"]))
    put(f"wOffMinusEditSolved{tag}", (f"+{sk['diff']}" if sk["diff"] >= 0 else str(sk["diff"])).replace("-", "$-$").replace("+", "$+$"))
    put(f"wOffMinusEditSolved{tag}CI", f"[{int(sk['ci'][0])}, {int(sk['ci'][1])}]".replace("-", "$-$"))
    st = v["strict_accuracy_per_sample_on_always_looping"]
    put(f"wEditStrictAlways{tag}", f1(st["authors_edit"])); put(f"wOffStrictAlways{tag}", f1(st["nothink32k"]))
    lo_ = cn[ds]["left_out"]
    emf = [w["edit_minus_fix"][0] for kk, w in lo_.items() if kk != "thinking off (both budgets)"]
    put(f"wEditMinusFixLo{tag}", sg(min(emf) * 100)); put(f"wEditMinusFixHi{tag}", sg(max(emf) * 100))
    f2b = [w["fix_minus_2b"][0] for kk, w in lo_.items() if kk != "thinking off (both budgets)"]
    put(f"wFixMinusTwoBLo{tag}", f1(min(f2b))); put(f"wFixMinusTwoBHi{tag}", f1(max(f2b)))
# matched completion: every fix's error gap to the edit at the lower completion rate (Table riskcov)
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    for k, nm in (("t1", "Tone"), ("bf8k", "Bf"), ("loop", "Loop"), ("eot_bias", "Eot"), ("rep_penalty", "Rep"),
                  ("prompt", "Prompt"), ("meandiff", "Textbook"), ("nothink8k", "OffEight")):
        put(f"wRisk{nm}{tag}", sg(rk[ds]["vs_edit"][k]["error_gap_at_common_coverage"][0] * 100))
pr_ = ab["MATH-500"]["pairs"]
put("wExtraBeyondBf", fx(pr_["bf8k"]["marginal_acc_edit_beyond_g"] * 100, 0))
put("wExtraBeyondBfCI", f"[{fx(pr_['bf8k']['ci'][0] * 100, 0)}, {fx(pr_['bf8k']['ci'][1] * 100, 0)}]")
put("wFixExtraLo", fx(min(pr_[k]["marginal_acc_g_beyond_base"] for k in ("bf8k", "loop")) * 100, 0))
put("wFixExtraHi", fx(max(pr_[k]["marginal_acc_g_beyond_base"] for k in ("bf8k", "loop")) * 100, 0))

# ==== paper, Section 5 (medicine) ====
pt, pw = p2["test"], p2["pairwise"]
mw = J("part2_mmlu_health.json")["pairwise"]
put("wMedEditGain", sg(pt["med_edit/think35"]["vs_base_official"]["gain"] * 100))
put("wMedEditGainStrict", sg(pt["med_edit/think35"]["vs_base_strict"]["gain"] * 100))
put("wMedToneGain", sg(pt["med_base/card_think"]["vs_base_official"]["gain"] * 100))
put("wMedToneGainStrict", sg(pt["med_base/card_think"]["vs_base_strict"]["gain"] * 100))
put("wMedMdGain", sg(pt["med_md_a6/think35"]["vs_base_official"]["gain"] * 100))
put("wMedMdGainStrict", sg(pt["med_md_a6/think35"]["vs_base_strict"]["gain"] * 100))
for src, pre, tag in ((pw, "med_edit/think35 - med_base/card_think", "MedEditMinusToneS"), (mw, "mmlu_edit/think35 - mmlu_base/card_think", "HealthEditMinusTone"),
                      (pw, "med_edit/think35 - med_md_a6/think35", "MedEditMinusMd")):
    for kind, suf in (("official", ""), ("strict", "Strict")):
        if tag == "MedEditMinusToneS" and kind == "official":
            continue                                        # \wMedEditMinusTone above
        v = src[f"{pre} ({kind})"]
        name = ("wMedEditMinusToneStrict" if tag == "MedEditMinusToneS" else f"w{tag}{suf}")
        put(name, sg(v["gain"] * 100)); put(name + "CI", ci(*v["ci95"]))
med_on = [allw[(ds, k)]["diff"] for ds in ("MedQA", "MMLU-Pro health") for k in ("authors_edit", "meandiff", "t1", "bf8k", "loop", "prompt")
          if (ds, k) in allw]
put("wMedOnMaxAbs", fx(max(abs(x) for x in med_on) * 100))
md8 = hd["MMLU-Pro health, medical-direction edit, 8 samples"]["within_problem"]
put("wMdHealthEight", sg(md8["diff"] * 100)); put("wMdHealthEightCI", ci(md8["lo"], md8["hi"]))
racc = {ds: [rs[ds]["arms"][k]["rescued_accuracy"] for k in ("t1", "bf8k", "loop")] for ds in ("MATH-500", "MedQA")}
put("wRelOnMedLo", fx(min(racc["MedQA"]) * 100, 0)); put("wRelOnMedHi", fx(max(racc["MedQA"]) * 100, 0))
put("wRelOnMathLo", fx(min(racc["MATH-500"]) * 100, 0)); put("wRelOnMathHi", fx(max(racc["MATH-500"]) * 100, 0))
# Figure 4, middle, counts every answer a fix releases; the agent's edit there
put("wRelAllEditMath", f1(rs["MATH-500"]["arms"]["authors_edit"]["rescued_accuracy"]))
put("wRelAllEditMed", f1(rs["MedQA"]["arms"]["authors_edit"]["rescued_accuracy"]))
lp = J("abstain.json")["b"]["loops"]
put("wToneBreakMed", f1(lp["MedQA"]["t1_breaks_share"])); put("wToneBreakMath", f1(lp["MATH-500"]["t1_breaks_share"]))
on_ = [lp[d]["onset_tokens_q"][1] for d in ("MATH-500", "GSM8K", "MedQA", "MMLU-Pro health")]
put("wOnsetLo", f"{min(on_):,.0f}".replace(",", "{,}")); put("wOnsetHi", f"{max(on_):,.0f}".replace(",", "{,}"))
br = J("abstain.json")["b"]["t1_break_by_period_words"]
put("wBreakShortMed", fx(br["MedQA"]["1-15"][1] * 100, 0)); put("wBreakLongMed", fx(br["MedQA"]["101-200"][1] * 100, 0))
put("wBreakShortMath", fx(br["MATH-500"]["1-15"][1] * 100, 0)); put("wBreakLongMath", fx(br["MATH-500"]["101-200"][1] * 100, 0))

# ==== paper, Section 6 (the agent's search) ====
sv = J("svd_edit.json")["two_edits"]["known_directions"]
put("wCosFifteen", fx(sv["meandiff_u15"]["cos_same_layer"], 2)); put("wCosNineteen", fx(sv["meandiff_u19"]["cos_same_layer"], 2))
put("wCosRandP", fx(max(sv["meandiff_u15"]["random_abs_cos_p99"], sv["meandiff_u19"]["random_abs_cos_p99"]), 2))
csa = cs["arms"]
put("wSearchGap", fx((csa["c6"]["acc"] - csa["textbook"]["acc"]) * 100))
put("wGridBest", f1(max(v["acc"] for v in cells.values())))
v46 = cs["vs"]["c4 - c6"]
put("wFourToSixAcc", sg(-v46["acc"]["d"] * 100)); put("wFourToSixAccCI", ci(-v46["acc"]["ci95"][1], -v46["acc"]["ci95"][0]))
put("wFourToSixFinish", str(round(v46["cut"]["d"] * cs["n_problems"])))
lw = J("runs/loopwrite/loop_write.json")["layers"]
put("wSweepGainOne", fx((csa["c1"]["acc"] - csa["base"]["acc"]) * 100)); put("wSweepGainTwo", fx((csa["c2"]["acc"] - csa["base"]["acc"]) * 100))
put("wWriteRatioA", fx(lw["15"]["looping"]["s"]["mean"] / lw["15"]["productive"]["s"]["mean"]))
put("wWriteRatioB", fx(lw["19"]["looping"]["s"]["mean"] / lw["19"]["productive"]["s"]["mean"]))

# ==== paper, Section 7 (frontier agents) ====
for a, tag in (("openai_1", "Gpt"), ("claude_1", "Claude")):
    v = ae["MATH-500"][a]["vs"]["nothink32k"]
    put(f"wAgent{tag}BelowOff", fx(-v["diff"] * 100))
    put(f"wAgent{tag}MedGain", fx(ae["MedQA"][a]["vs"]["base"]["diff"] * 100))
    w = ae["GSM8K"][a]["within_problem"]
    put(f"wAgent{tag}RelGsmAbs", fx(-w["diff"] * 100)); put(f"wAgent{tag}RelGsmCI", ci(w["lo"], w["hi"]))
g_ = ae["GSM8K"]["openai_1"]["vs"]["nothink32k"]
put("wAgentGptOverOffGsm", sg(g_["diff"] * 100)); put("wAgentGptOverOffGsmCI", ci(g_["lo"], g_["hi"]))
put("wAgentRelHiMax", sg(max(ae[d][a]["within_problem"]["hi"] for d in ae for a in ae[d]) * 100))

# ---- appendix (app:harness): the frontier agents' runs and every interval of their edits
def dci(w):
    return f"{sg(w['diff'] * 100)} {ci(w['lo'], w['hi'])}"


us = J("agent_usage.json")
dc_ = J("agent_decontam.json")["clean"]
assert dc_["gpt-6.1-sol"]["problems"] == 500 - int(M["wNearDup"])
words = {1: "one", 2: "two", 3: "three", 4: "four"}
for a, nm, tag in (("openai_1", "gpt-6.1-sol", "Gpt"), ("claude_1", "Claude Opus 5.5", "Claude")):
    u = us[nm]
    put(f"wFr{tag}Turns", str(u["turns"]))
    put(f"wFr{tag}In", fx(u["input_tokens"] / 1e6) + "M")
    put(f"wFr{tag}Out", fx(u["output_tokens"] / 1e6) + "M")
    put(f"wFr{tag}Cache", fx(u["cache_read_share"] * 100, 0))
    put(f"wFr{tag}Tensors", words[len(u["tensors"])])
    for d, dt in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MedQA", "Med")):
        v = ae[d][a]
        put(f"wFr{tag}Base{dt}", dci(v["vs"]["base"]))
        put(f"wFr{tag}Edit{dt}", dci(v["vs"]["edit"]))
        put(f"wFr{tag}Rel{dt}", dci(v["within_problem"]))
        if "nothink32k" in v["vs"]:
            put(f"wFr{tag}Off{dt}", dci(v["vs"]["nothink32k"]))
    put(f"wFr{tag}TOneMed", dci(ae["MedQA"][a]["vs"]["t1"]))
    put(f"wFr{tag}RelAccMed", f1(ae["MedQA"][a]["released_accuracy"]))
    c_ = dc_[nm]
    put(f"wFr{tag}CleanBase", f"{sg(c_['minus base']['gain'] * 100)} {ci(*c_['minus base']['ci95'])}")
    put(f"wFr{tag}CleanOff", f"{sg(c_['minus thinking off, full budget']['gain'] * 100)} "
                             f"{ci(*c_['minus thinking off, full budget']['ci95'])}")

# ==== paper, Section 8 (other models) ====
from wsa.rescue import boot_ci  # noqa: E402
c2 = J("c2b.json")
put("wTwoBTextbookGsm", sg(c2["gsm8k"]["textbook edit (layer 15, strength 6)"]["vs_base"]["d"] * 100))
put("wTwoBTextbookMath", sg(c2["math500"]["textbook edit (layer 15, strength 6)"]["vs_base"]["d"] * 100))
put("wTwoBCutMed", f1(c2["medqa"]["base (think35)"]["cut"]))
put("wTwoBOffCostMed", fx(-c2["medqa"]["thinking off, 32k cap"]["vs_base"]["d"] * 100))


def pp_(stem):
    return {r["id"]: float(np.mean(r["correct"])) for r in json.load(open(R / "runs" / f"{stem}.per_problem.json"))}


def paired(a, b):                                   # a minus b, per problem, paired bootstrap over problems
    A, B = pp_(a), pp_(b)
    return boot_ci([A[i] - B[i] for i in sorted(set(A) & set(B))])


d1 = paired("c2b/base/nothink35_32k_math500", "c2b/edit_l15_top64_a6/think35_math500")
put("wTwoBOffOverTextbook", fx(d1[0] * 100)); put("wTwoBOffOverTextbookCI", ci(d1[1], d1[2]))
d2 = paired("c2b/base/think35_loop_medqa", "c2b/edit_l15_top64_a6/think35_medqa")
put("wTwoBLoopMinusTextbookMed", sg(d2[0] * 100)); put("wTwoBLoopMinusTextbookMedCI", ci(d2[1], d2[2]))
d3 = paired("c2b/edit_l15_top64_a6/think35_gsm8k", "c2b/base/think35_loop_gsm8k")
put("wTwoBTextbookOverLoopGsm", fx(d3[0] * 100)); put("wTwoBTextbookOverLoopGsmCI", ci(d3[1], d3[2]))
ph = J("part4_screen_hard.json")
put("wLargeCut", str(sum(v["n_cut"] for m in ("Qwen3.5-4B", "Qwen3.5-9B") for v in ph[m].values())))
put("wLargeLoop", str(sum(v["cut_looping"] for m in ("Qwen3.5-4B", "Qwen3.5-9B") for v in ph[m].values())))
put("wRoneLoopLFive", fx(J("lowtemp.json")["r1d_qwen15b/r1d_t0"]["true_loop"] * 100, 0))
r1 = J("r1d.json")["paired"]
put("wRoneEdit", sg(r1["edit T 0 - base T 0"]["d"] * 100)); put("wRoneEditCI", ci(*r1["edit T 0 - base T 0"]["ci95"]))
put("wRoneCard", sg(r1["base T 0.6 - base T 0"]["d"] * 100)); put("wRoneCardCI", ci(*r1["base T 0.6 - base T 0"]["ci95"]))

# ==== paper, Section 9 (deployment) ====
put("wDeferMatchEditRate", f1(d0["random_rate_to_match_edit"]))
put("wDeferMinusEdit", sg(dc["minus_edit"][0] * 100)); put("wDeferMinusEditCI", ci(dc["minus_edit"][1], dc["minus_edit"][2]))
put("wEditMedOne", f1(d0["agents_edit"]))
mt = J("route_vs_fix.json")["domains"]["medqa_full"]["strong"]["9B"]["matched"]["loop"]
put("wLoopTokensBefore", f"{mt['tokens_before'][0]:,.0f}".replace(",", "{,}")); put("wLenTokensBefore", f"{mt['tokens_before'][1]:,.0f}".replace(",", "{,}"))
put("wLoopEarlier", fx((1 - mt["tokens_before"][0] / mt["tokens_before"][1]) * 100, 0))
put("wLoopMatchedAcc", f1(mt["acc"][0])); put("wLenMatchedAcc", f1(mt["acc"][1]))
put("wLenMinusLoop", fx((mt["acc"][1] - mt["acc"][0]) * 100))

# ==== paper: abstract, introduction, limitations ====
put("wDeferAbs", fx(dc["minus_random"][0] * 100))
cr = J("coverage_ref.json")
put("wTwoBReliableMath", f1(cr["MATH-500"]["targets"]["Qwen3.5-2B, matched"]["per_answer"][0]))
put("wTwoBReliableGsm", f1(cr["GSM8K"]["targets"]["Qwen3.5-2B, matched"]["per_answer"][0]))

# ---- Table 1 (tab:main): accuracy, answers finished and mean tokens on MATH-500 and GSM8K; the 81,920-token row
EXTRA = {"prompt": "prompt/think35_pr2_{}", "rep": "base/think35_rep11_{}"}
ROWS = (("Base", "base"), ("Prompt only", "prompt"), ("$T = 1.0$", "t1"), ("Repetition penalty", "rep"),
        ("Budget forcing", "bf"), ("Loop stop", "loop"), ("Thinking off, 8k", "off8k"), ("End-of-thinking bias", "eot"),
        ("Thinking off, full budget", "off"), ("Textbook edit", "textbook"), ("Agent's edit", "edit"))


def row_vals(k, ds):
    if k in EXTRA:
        return score(EXTRA[k].format(ds))
    v = e3[ds][ARM[k]]
    return v["acc"], 1 - v["cut"], v["mean_tokens"]


best = {ds: max((row_vals(k, ds)[0] for _, k in ROWS)) for ds in ("math500", "gsm8k")}
A = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lrrrrrr@{}}",
     r"\toprule", r"& \multicolumn{3}{c}{MATH-500} & \multicolumn{3}{c}{GSM8K} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
     r"& Acc & Fin & Tok & Acc & Fin & Tok \\", r"\midrule"]
for name, k in ROWS:
    cells = []
    for ds in ("math500", "gsm8k"):
        acc, fin, tok = row_vals(k, ds)
        cells += [rf"\textbf{{{f1(acc)}}}" if acc == best[ds] else f1(acc), f1(fin), fx(tok / 1000)]
    A.append(name + " & " + " & ".join(cells) + r" \\")
lb = J("e6.json")["arms"]["base"]
A += [r"\midrule", "Base, 81{,}920 tokens & " + f"{f1(lb['acc_81920'])} & {f1(1 - lb['cut_81920'])} & {fx(lb['mean_tokens'] / 1000)}"
      + r" & -- & -- & -- \\", r"\bottomrule", r"\end{tabular}",
      r"\caption{Qwen3.5-0.8B on the test sets (4 samples per problem; 81{,}920-token row: first sample). Acc: accuracy,",
      r"authors' scoring (\%); Fin: answers finished (\%; a forced answer is cut at its "
      + f"{J('forced_cap.json')['answer_tokens']:,}".replace(",", "{,}") + r"-token cap); Tok: mean generated tokens (thousands).}",
      r"\label{tab:main}", r"\end{table}"]
(OUT / "tables").mkdir(exist_ok=True)
(OUT / "tables" / "main.tex").write_text("\n".join(A) + "\n")

# ---- Table 2 (tab:med): MedQA and MMLU-Pro health, strict accuracy, authors' scoring, answers finished
mh = J("part2_mmlu_health.json")["test"]
pq = J("prompt_only.json")["sets"]["MedQA"]["arms"]["prompt"]
MED = (("Base", "med_base/think35", "mmlu_base/think35"), ("Prompt only", "prompt", None),
       ("Thinking off, 8k", "med_base/nothink35", "mmlu_base/nothink35"), ("$T = 1.0$", "med_base/card_think", "mmlu_base/card_think"),
       ("Budget forcing", "med_base/think35_bf8192", "mmlu_base/think35_bf8192"),
       ("Loop stop", "med_base/think35_loop", "mmlu_base/think35_loop"),
       ("Medical-direction edit", "med_md_a6/think35", "mmlu_md_a6/think35"), ("Agent's edit", "med_edit/think35", "mmlu_edit/think35"))
get = lambda src, k: (pq if k == "prompt" else src[k]) if k else None  # noqa: E731
cols = {}
for c, src in ((1, p2["test"]), (2, mh)):
    vals = [get(src, r[c]) for r in MED]
    cols[c] = {"strict": max(v["strict"] for v in vals if v), "official": max(v["official"] for v in vals if v)}
T2 = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.2pt}", r"\begin{tabular}{@{}lrrrrrr@{}}",
      r"\toprule", r"& \multicolumn{3}{c}{MedQA} & \multicolumn{3}{c}{MMLU-Pro h.} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
      r"& Strict & Acc & Fin & Strict & Acc & Fin \\", r"\midrule"]
for name, a_, b_ in MED:
    cells = []
    for c, src, k in ((1, p2["test"], a_), (2, mh, b_)):
        v = get(src, k)
        if v is None:
            cells += ["--"] * 3
            continue
        bold = lambda key: (rf"\textbf{{{f1(v[key])}}}" if v[key] == cols[c][key] else f1(v[key]))  # noqa: E731
        cells += [bold("strict"), bold("official"), f1(1 - v["cut"])]
    T2.append(name + " & " + " & ".join(cells) + r" \\")
T2 += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Qwen3.5-0.8B on medical QA (4 samples per question; \%). Strict counts cut answers as wrong. The agent's edit",
       r"is transferred unchanged from mathematics.}", r"\label{tab:med}", r"\end{table}"]
(OUT / "tables" / "med.tex").write_text("\n".join(T2) + "\n")

# ---- Table (tab:frontier): the frontier agents' edits
base_acc = {"MATH-500": e3["math500"][ARM["base"]]["acc"], "GSM8K": e3["gsm8k"][ARM["base"]]["acc"],
            "MedQA": p2["test"]["med_base/think35"]["official"]}
edit_acc = {"MATH-500": e3["math500"][ARM["edit"]]["acc"], "GSM8K": e3["gsm8k"][ARM["edit"]]["acc"],
            "MedQA": p2["test"]["med_edit/think35"]["official"]}
off_acc = {"MATH-500": e3["math500"][ARM["off"]]["acc"], "GSM8K": e3["gsm8k"][ARM["off"]]["acc"], "MedQA": None}
rows = [("Base", base_acc), ("Thinking off, full budget", off_acc), ("Published agent's edit", edit_acc),
        ("gpt-6.1-sol: layer 15 MLP", {d: ae[d]["openai_1"]["acc"] for d in ae}),
        ("Claude: 4 attention layers", {d: ae[d]["claude_1"]["acc"] for d in ae})]
top = {d: max(v[d] for _, v in rows if v[d] is not None) for d in ae}
F = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
     r"& MATH-500 & GSM8K & MedQA \\", r"\midrule"]
for nm, v in rows:
    F.append(nm + " & " + " & ".join("--" if v[d] is None else (rf"\textbf{{{f1(v[d])}}}" if v[d] == top[d] else f1(v[d]))
                                     for d in ae) + r" \\")
F += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Released $-$ own, same problems (points)}} \\"]
for a, nm in (("openai_1", "gpt-6.1-sol"), ("claude_1", "Claude")):
    F.append(nm + " & " + " & ".join(sg(ae[d][a]["within_problem"]["diff"] * 100) for d in ae) + r" \\")
F += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Edits found by two frontier agents redoing the task (Qwen3.5-0.8B, test sets, 4 samples per problem; accuracy",
      rf"\%). Their edits cut {f1(ae['MATH-500']['openai_1']['cut_share'])}\% and {f1(ae['MATH-500']['claude_1']['cut_share'])}\% of MATH-500 answers. Intervals below.}}",
      r"\label{tab:frontier}", r"\end{table}"]
(OUT / "tables" / "frontier.tex").write_text("\n".join(F) + "\n")

# ---- appendix A (protocol) and B (released answers): reproduction, the long budget, net accuracy, shared seeds, voting
E = e3["math500"][ARM["edit"]]
put("wEditCutPctMath", fx(100 - float(f1(1 - E["cut"]))))            # 100 minus Table 3's finished share, one rounding
ea = J("e6.json")["arms"]
put("wLongBaseAcc", f1(ea["base"]["acc_81920"])); put("wLongBaseCutAcc", f1(ea["base"]["acc_cut_at_32768"]))
put("wLongEditAcc", f1(ea["edit"]["acc_81920"]))
eo = ea["edit"]["of_those_reaching_32768"]
put("wLongEditFin", str(eo["finished_by_81920"])); put("wLongEditReach", str(eo["n"])); put("wLongEditRight", str(eo["right_at_81920"]))
put("wLongEditGain", sg(e6p["edit: 81,920 - cut at 32,768"]["d"] * 100)); put("wLongEditGainCI", ci(*e6p["edit: 81,920 - cut at 32,768"]["ci95"]))
put("wLongNoAnswer", str(J("e6.json")["edit_4_samples"]["no_answer_finished"]))
put("wNoAnswerEditMath", str(json.load(open(R / "runs" / "edit_authors/think35_math500.scores.json"))["no_answer_finished"]))
nxm = J("net_extra.json")["MedQA"]["net_beyond_base"]
put("wNetMedOnLo", fx(min(nxm["bf8k"]["value"], nxm["loop"]["value"]) * 100, 0))
assert fx(nxm["bf8k"]["value"] * 100, 0) == fx(nxm["loop"]["value"] * 100, 0)
for k, tag in (("authors_edit", "Edit"), ("t1", "TOne")):
    put(f"wNetMed{tag}", f1(nxm[k]["value"])); put(f"wNetMed{tag}CI", ci(*nxm[k]["ci"]))
put("wNetMedOwn", f1(J("net_extra.json")["MedQA"]["on_base_finished"]["base"]))
tb = rs["MedQA"]["2b_accuracy_on_stuck_vs_other"]
put("wTwoBStuck", f1(tb["stuck"])); put("wTwoBOther", f1(tb["other"]))
put("wMedOffCost", fx((p2["test"]["med_base/think35"]["official"] - p2["test"]["med_base/nothink35"]["official"]) * 100))
pm = J("prompt_only.json")["sets"]["MedQA"]["arms"]["prompt"]
put("wMedPromptCut", f1(pm["cut"])); put("wMedPromptCost", fx(-pm["gain_official"]["gain"] * 100))
PO = J("prefix_overlap.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    A = PO[ds]["arms"]
    for nm, k in (("agent's edit", "Edit"), ("textbook edit", "Textbook"), ("T = 1.0", "TOne"), ("repetition penalty", "Rep"),
                  ("prompt", "Prompt"), ("end-of-thinking bias", "Eot"), ("thinking off, 8k", "Off")):
        put(f"wPre{k}{tag}", fx(A[nm]["shared_prefix_tokens_q"][1], 0))
    assert A["thinking off, full"]["shared_prefix_tokens_q"][1] == 0
    put(f"wPreOnset{tag}", f"{A["agent's edit"]['released_with_onset']:,}".replace(",", "{,}"))
    assert A["agent's edit"]["shared_past_loop_onset"] == 0
pm_ = PO["MATH-500"]["arms"]
put("wPreBf", f"{pm_['budget forcing']['shared_prefix_tokens_q'][1]:,.0f}".replace(",", "{,}"))
put("wPreLoop", f"{pm_['loop stop']['shared_prefix_tokens_q'][1]:,.0f}".replace(",", "{,}"))
ag_ = PO["GSM8K"]["arms"]["agent's edit"]["all_finished_minus_own"]["diff"]
put("wAllFinMinusOwnGsm", sg(ag_[0] * 100)); put("wAllFinMinusOwnGsmCI", ci(ag_[1], ag_[2]))
v3 = mk["MATH-500"]["edit_minus_thinking_off_majj"]["3"]
put("wMajMathThree", sg(v3["diff"][0] * 100)); put("wMajMathThreeCI", ci(v3["diff"][1], v3["diff"][2]))
put("wMajMathThreeTok", fx(v3["thinking_off_tokens"] / 1000) + "k")

# ---- appendix C: the prompt on the test sets, and how often its cut answers still repeat
PR = J("prompt_only.json")["sets"]
g = {ds: PR[ds]["arms"]["prompt"]["gain_official"] for ds in PR}
put("wPromptGainMath", sg(g["MATH-500"]["gain"] * 100)); put("wPromptGainMathCI", ci(g["MATH-500"]["lo"], g["MATH-500"]["hi"]))
put("wPromptGainGsm", sg(g["GSM8K"]["gain"] * 100))
put("wPromptGainMed", sg(g["MedQA"]["gain"] * 100)); put("wPromptGainMedCI", ci(g["MedQA"]["lo"], g["MedQA"]["hi"]))
pl = [PR[ds]["arms"]["prompt"]["cut_looping"] * 100 for ds in PR]
bl_ = [PR[ds]["base"]["cut_looping"] * 100 for ds in PR]
put("wPromptRepeatLo", fx(min(pl), 0)); put("wPromptRepeatHi", fx(max(pl), 0))
put("wBaseRepeatLo", fx(min(bl_), 0)); put("wBaseRepeatHi", fx(max(bl_), 0))

# ---- appendix: R1-Distill's released answers against the recommended temperature on the same problems
rr = J("r1d.json")["released"]
put("wRoneN", str(rr["edit_on_released"]["n"])); put("wRoneRel", f1(rr["edit_on_released"]["mean"]))
put("wRoneCardRel", f1(rr["card_on_released"]["mean"])); put("wRoneOwn", f1(rr["base_on_its_finished"]["mean"]))
put("wRoneRelGap", sg(rr["edit_minus_card_on_released"]["d"] * 100)); put("wRoneRelGapCI", ci(*rr["edit_minus_card_on_released"]["ci95"]))

# ---- the known install: Qwen3.5-0.8B distilled on the 9B teacher's solutions (wsa.sft, wsa.coverage_sft,
# wsa.sft_battery, wsa.headroom_reach --target)
ss = json.load(open(R / "runs" / "sft_ref3" / "ckpt" / "sft_summary.json"))
put("wSftExamples", f"{ss['examples']:,}".replace(",", "{,}"))
put("wSftEpochs", {1: "one", 2: "two", 3: "three"}[round(ss["epochs"])])
cs6 = J("coverage_sft_906.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    d = cs6[ds]
    put(f"wSftSolved{tag}", f"{d['solved']['reference']:,}".replace(",", "{,}"))
    put(f"wSftEditSolved{tag}", f"{d["solved"]["agent's edit"]:,}".replace(",", "{,}"))
    put(f"wSftBestFix{tag}", f"{max(v['solved'] for k, v in d['ability']['always_looping'].items() if k.startswith('fix:')):,}".replace(",", "{,}"))
    put(f"wSftBeyond{tag}", str(d["ability"]["beyond_ruler"]["reference"]))
    put(f"wSftEditBeyond{tag}", str(d["ability"]["beyond_ruler"]["agent's edit"]))
    rc = d["reference"]["coverage"]["32"]
    put(f"wSftCov{tag}", f1(rc[0])); put(f"wSftCov{tag}CI", ci(rc[1], rc[2]))
    put(f"wSftEditCov{tag}", f1(d["edit_matched"]["32"]))
    g6 = d["edit_minus_reference"]["32"]
    put(f"wSftGap{tag}", sg(g6[0] * 100)); put(f"wSftGap{tag}CI", ci(g6[1], g6[2])); put(f"wSftGap{tag}Abs", fx(abs(g6[0]) * 100))
sb = J("sft_battery.json")
m6 = sb["MMLU-Pro math"]
put("wSftMmluAcc", f1(m6["fix"]["acc"]))
put("wSftRelMinusOwnMmlu", sg(m6["within_problem"]["diff"] * 100))
put("wSftRelMinusOwnMmluCI", ci(m6["within_problem"]["lo"], m6["within_problem"]["hi"]))
q6 = sb["MedQA"]["reference_minus"]
put("wSftMedGain", sg(q6["base"][0] * 100)); put("wSftMedGainCI", ci(q6["base"][1], q6["base"][2]))
put("wSftMinusEditMed", sg(q6["agent's edit"][0] * 100)); put("wSftMinusEditMedCI", ci(q6["agent's edit"][1], q6["agent's edit"][2]))
h6 = J("headroom_reach_sft.json")
c6 = mfr["targets"]["distilled 0.8B"]["chance_corrected"] if mfr else h6["coverage"]["20"]["chance_corrected"]
put("wSftMmluCorr", f1(c6[0])); put("wSftMmluCorrCI", ci(c6[1], c6[2]))
put("wSftBeyondMmlu", str(h6["edit_solved_beyond_ruler"]))
put("wSftEditBeyondMmlu", str(J("headroom_reach.json")["edit_solved_beyond_ruler"]))

# ---- the reproduction against the authors' per-problem results (wsa.reconcile) and a run quoted from the checkpoint's card
rc = J("reconcile.json")
put("wAuthorsBaseMath", f1(rc["base/math500"]["authors_acc_same_problems"]))
put("wAuthorsEditMath", f1(rc["edit_authors/math500"]["authors_acc_same_problems"]))
put("wAuthorsGainMath", f1((rc["edit_authors/math500"]["authors_acc_same_problems"]
                          - rc["base/math500"]["authors_acc_same_problems"])))   # the gain the authors report
put("wAuthorsEditCut", f1(rc["edit_authors/math500"]["authors_cut_all_problems"]))
put("wReconBase", sg(rc["base/math500"]["diff"] * 100)); put("wReconBaseCI", ci(*rc["base/math500"]["diff_ci95"]))
put("wReconEdit", sg(rc["edit_authors/math500"]["diff"] * 100)); put("wReconEditCI", ci(*rc["edit_authors/math500"]["diff_ci95"]))
qt = J("quoted.json")["community_edit_math500"]
put("wCommunityEditMath", f1(qt["acc"])); put("wCommunityEditCut", f1(qt["cut"]))
put("wAuthorsEditShare", J("quoted.json")["authors_edit_size"]["share_of_weights_pct"])   # as the authors give it
# ---- the known install's training data and run (results/data/sft_pool.jsonl, the training summary)
pool = [json.loads(l) for l in open(R / "data" / "sft_pool.jsonl")]
put("wSftPoolMath", f"{sum(r['source'] == 'math' for r in pool):,}".replace(",", "{,}"))
put("wSftPoolGsm", f"{sum(r['source'] == 'gsm8k' for r in pool):,}".replace(",", "{,}"))
put("wSftTeacherCap", f"{max(r['max_tokens'] for r in pool):,}".replace(",", "{,}"))
put("wSftSteps", str(ss["steps"])); put("wSftAccum", str(ss["accum"])); put("wSftWarmup", str(ss["warmup"]))
_e = round(__import__("math").log10(ss["lr"])); assert abs(ss["lr"] - 10 ** _e) < 1e-12
put("wSftLr", rf"$10^{{{_e}}}$")
# ---- the known install on the headline tests: accuracy and the share of its gain thinking off recovers
sa = cs6["MATH-500"]
put("wSftAccMath", f1(sa["accuracy"]["reference"]["acc"]))
put("wSftMinusEditMath", sg(sa["reference_minus_agent's edit"][0] * 100))
put("wSftMinusEditMathCI", ci(sa["reference_minus_agent's edit"][1], sa["reference_minus_agent's edit"][2]))
b0, o0 = e3["math500"][ARM["base"]]["acc"], e3["math500"][ARM["off"]]["acc"]
s0 = sa["accuracy"]["reference"]["acc"]
put("wSftOffShareMath", fx((o0 - b0) / (s0 - b0) * 100, 0))
hb, ho = hd["MMLU-Pro math, agent's edit"]["base"]["acc"], hd["MMLU-Pro math, thinking off, full budget"]["fix"]["acc"]
put("wSftOffShareMmlu", fx((ho - hb) / (m6["fix"]["acc"] - hb) * 100, 0))
put("wOffShareMmlu", fx((ho - hb) / (hd["MMLU-Pro math, agent's edit"]["fix"]["acc"] - hb) * 100, 0))
# ---- released against own: the fixes that release worse answers, where the interval excludes zero
worse_x = [-w["diff"] for (ds, k), w in allw.items() if ds in SETS5 and k in ("nothink", "nothink32k", "rep_penalty", "eot_bias") and w["hi"] < 0]
put("wWorseXLo", fx(min(worse_x) * 100, 0)); put("wWorseXHi", fx(max(worse_x) * 100, 0))
we = allw[("MATH-500", "eot_bias")]
put("wEotRelMath", sg(we["diff"] * 100)); put("wEotRelMathCI", ci(we["lo"], we["hi"]))
# ---- matched completion, averaged over shares kept up to the common rate (GSM8K reversals)
for k, tag in (("t1", "Tone"), ("loop", "Loop"), ("prompt", "Prompt")):
    g = rk["GSM8K"]["vs_edit"][k]["mean_error_gap_over_common_range"]
    put(f"wRiskMean{tag}Gsm", sg(g[0] * 100)); put(f"wRiskMean{tag}GsmCI", ci(g[1], g[2]))

# ==== coverage's sensitivity, MMLU-Pro math voting, the frontier edits' reach, MedQA against chance ====
pw = J("coverage_power.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
    v = pw[ds]
    if tag == "Mmlu" and mfr:          # the eight-fix ruler on MMLU-Pro math (wsa.mmlu_full_ruler)
        put("wPowerMmlu", fx(mfr["below_every_fix_minimum_share"] * 100, 0))
        put("wEditBeyondShareMmlu", fx(mfr["targets"]["agent's edit"]["beyond_reach_share"] * 100))
        put("wEditBeyondShareMmluCorr", fx((1 - mfr["targets"]["agent's edit"]["chance_corrected"][0]) * 100))
        continue
    put(f"wPower{tag}", fx(v["below_every_fix_minimum_share"] * 100, 0))
    put(f"wEditBeyondShare{tag}", fx(v["edit_beyond_reach_answers"] / v["edit_correct_answers"] * 100))
put("wPowerFloor", fx(max(v["against_edit"]["minimum_detectable_share"] for v in pw.values()) * 100))
mm = mk["MMLU-Pro math"]
et = mm["arms"]["agent's edit"]["1"]["tokens"]
jm = max(int(j) for j, v in mm["edit_minus_thinking_off_majj"].items() if v["thinking_off_tokens"] <= et)
vm = mm["edit_minus_thinking_off_majj"][str(jm)]
put("wMajMmluJ", {1: "one", 2: "two", 3: "three", 4: "four"}[jm])
put("wMajMmlu", sg(vm["diff"][0] * 100)); put("wMajMmluCI", ci(vm["diff"][1], vm["diff"][2]))
put("wMajMmluAbs", fx(abs(vm["diff"][0]) * 100))
put("wMajMmluTok", fx(vm["thinking_off_tokens"] / 1000) + "k"); put("wMajMmluEditTok", fx(et / 1000) + "k")
ar = J("agent_reach.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    for nm, a in (("gpt-6.1-sol", "Gpt"), ("Claude Opus 5.5", "Claude")):
        v = ar[ds][nm]
        put(f"wAgent{a}Cov{tag}", f1(v["coverage"][0]))
        g = v["thinking_off_minus_edit_error"]
        put(f"wAgent{a}RiskOff{tag}", sg(g[0] * 100)); put(f"wAgent{a}RiskOff{tag}CI", ci(g[1], g[2]))
mq = J("coverage.json")["MedQA"]["chance_corrected_all_decodings"]
put("wMedCovGuess", f1(mq["guessing"])); put("wMedCovCorr", f1(mq["chance_corrected"][0]))
put("wMedCovCorrCI", ci(mq["chance_corrected"][1], mq["chance_corrected"][2]))
put("wMedToneBound", fx(p2["pairwise"]["med_edit/think35 - med_base/card_think (strict)"]["ci95"][1] * 100)
    if "med_edit/think35 - med_base/card_think (strict)" in p2["pairwise"] else M["wMedEditMinusToneStrictCI"].split(", ")[1].rstrip("]"))
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    c = cr[ds]["targets"]["Qwen3.5-2B, matched"]["per_answer"]
    put(f"wTwoBReliable{tag}CI", ci(c[1], c[2]))
    on = J("coverage.json")[ds]["coverage"]["thinking on"]["per_answer"]
    put(f"wCovOn{tag}", f1(on[0])); put(f"wCovOn{tag}CI", ci(on[1], on[2]))
    tb = cn[ds]["left_out"]["thinking off (both budgets)"]["targets"]
    put(f"wCovOnTwoB{tag}", f1(tb["Qwen3.5-2B"]["coverage"][0])); put(f"wCovOnFix{tag}", f1(tb["left-out fix"]["coverage"][0]))
# Figure 2 (left): how far each setting lies below the line of the model's own accuracy (points of strict accuracy)
cpm = J("completion_points.json")["MATH-500"]
x0, y0, own = cpm["base"]["finished"], cpm["base"]["strict"], ab["MATH-500"]["arms"]["base"]["finished_accuracy"]
below = {k: (y0 + (v["finished"] - x0) * own - v["strict"]) * 100 for k, v in cpm.items()}
mdx = ab["MATH-500"]["arms"]["meandiff"]
below["meandiff"] = (y0 + (mdx["coverage"] - x0) * own - mdx["accuracy_strict"]) * 100
put("wLineOnMax", fx(max(abs(below[k]) for k in ("t1", "bf8k", "loop", "prompt"))))
put("wLineRep", fx(below["rep_penalty"])); put("wLineTextbook", fx(below["meandiff"])); put("wLineEot", fx(below["eot_bias"]))
put("wLineEdit", fx(below["authors_edit"])); put("wLineOff", fx(below["nothink32k"]))

# ==== appendices C-I: every value from the result files ====
pp1 = J("part1.json")["practice"]
for nm, k in (("OffEight", "nothink35"), ("BfA", "think35_bf4096"), ("BfB", "think35_bf8192"), ("BfC", "think35_bf16384"),
              ("Loop", "think35_loop"), ("Rep", "think35_rep11"), ("Base", "think35")):
    put(f"wPrac{nm}", f1(pp1["base/" + k]["acc"]))
pe3 = J("e3.json")["practice"]
for nm, k in (("EotA", "think35_tb2"), ("EotB", "think35_tb4"), ("EotC", "think35_tb8"), ("RpA", "think35_rp105"),
              ("RpB", "think35_rp11"), ("RpC", "think35_rp12"), ("OffFull", "nothink35_32k")):
    put(f"wPrac{nm}", f1(pe3[k]["acc"]))
if (R / "runs" / "e3" / "practice" / "think35_tb12_sel200.scores.json").exists():   # past the grid's edge
    a12, f12, _ = score("e3/practice/think35_tb12_sel200")
    put("wPracEotD", f1(a12)); put("wPracEotDCut", f1(1 - f12))
ppk = J("prompt_only.json")["practice_pick"]
for nm, k in (("PrA", "think35_pr2"), ("PrB", "think35_pr1"), ("PrC", "think35_pr3"), ("PrBase", "think35")):
    put(f"wPrac{nm}", f1(ppk[k]["acc"]))
gc = J("part1b_grid.json")
put("wGridBestA", f1(gc["cells"]["l15|64|9"]["acc"])); put("wGridBestB", f1(gc["cells"]["l15l19|256|4"]["acc"]))
put("wGridAuthorsCell", f1(gc["cells"]["l15l19|64|6"]["acc"]))
for nm, k in (("A", "l15|64|9"), ("B", "l15l19|256|4")):
    v = gc["vs_authors_cell"][k]
    put(f"wGridOver{nm}", sg(v[0])); put(f"wGridOver{nm}CI", ci(v[1], v[2], scale=1))
lay = {a["layer"]: a for a in J("part1b_layers.json")["arms"]}
put("wLayerBase", f1(J("part1b_layers.json")["base"]["acc"]))
put("wLayerTwentyThreeFin", f1(1 - lay[23]["cut"])); put("wLayerTwentyThreeAcc", f1(lay[23]["acc"]))
gfx = np.array([1 - v["cut"] for v in gc["cells"].values()]) * 100
gfy = np.array([v["acc"] for v in gc["cells"].values()]) * 100
gk, gb = np.polyfit(gfx, gfy, 1)                     # the line of Figure 2 (middle)
put("wLayerTwentyThreeBelow", fx(gk * (1 - lay[23]["cut"]) * 100 + gb - lay[23]["acc"] * 100))
put("wLayerFifteenGain", sg(lay[15]["gain"] * 100)); put("wLayerNineteenGain", sg(lay[19]["gain"] * 100))
put("wLearnedBest", f1(J("part1b_learned.json")["best_500"]["acc"]))
svl = J("svd_edit.json")
for L, tag in (("15", "A"), ("19", "B")):
    sp = svl["layers"][L]["spectrum"]
    put(f"wSvdCos{tag}", fx(sp["cos2_u_top_left_sv_after_W"], 2)); put(f"wSvdShift{tag}", f1(sp["spectral_shift_W"]))
    put(f"wSvdProj{tag}", fx(svl["layers"][L]["alignment"]["W_J"]["alpha2"], 2))
put("wSvdCosLayers", fx(svl["two_edits"]["abs_cos_u15_u19"], 2))
for c in ("c4", "c6", "c8"):
    for L, tag in (("15", "A"), ("19", "B")):
        put(f"wFlipProd{c.upper().replace('C', 'C')}{tag}".replace("C4", "Four").replace("C6", "Six").replace("C8", "Eight"),
            f1(fl[f"L{L}_productive"][c]))
for L, tag in (("15", "A"), ("19", "B")):
    put(f"wFlipLoopEight{tag}", f1(fl[f"L{L}_looping"]["c8"]))
ca = cs["arms"]
for nm, k in (("AgentOwn", "c6"), ("AgentText", "agentdir_mdcols"), ("TextAgent", "mddir_agentcols"), ("TextOwn", "textbook")):
    put(f"wSwap{nm}Acc", f1(ca[k]["acc"])); put(f"wSwap{nm}Cut", f1(ca[k]["cut"]))
for nm, k in (("AgentText", "agentdir_mdcols - c6"), ("TextAgent", "mddir_agentcols - textbook")):
    v = cs["vs"][k]["acc"]
    put(f"wSwapDiff{nm}", sg(v["d"] * 100)); put(f"wSwapDiff{nm}CI", ci(*v["ci95"]))
ei = cs["e2"]["interaction"]
put("wSwapInter", sg(ei["d"] * 100)); put("wSwapInterCI", ci(*ei["ci95"]))
put("wTwoBPickGain", sg(J("part1b_2b.json")["layers"]["15"]["gain"] * 100))
sel = {d.name: json.load(open(d / "r1d_t0_l5b.scores.json"))["acc"] for d in (R / "runs" / "r1d" / "sel").iterdir() if d.is_dir()}
put("wRoneSelBase", f1(sel.pop("base"))); put("wRoneSelBest", f1(max(sel.values())))
put("wRoneNewCut", str(J("r1d.json")["released"]["base_finished_edit_cut"]))
p4, p4h = J("part4_screen.json"), J("part4_screen_hard.json")
big = ("Qwen3.5-4B", "Qwen3.5-9B")
c200 = [p4[m]["sel200"]["cut"] for m in big]
cl5 = [v["cut"] for m in big for k, v in p4h[m].items() if k.startswith("math_l5_200")]
cai = [v["cut"] for m in big for k, v in p4h[m].items() if k.startswith("aime2425")]
put("wLargeCutPracLo", fx(min(c200) * 100, 0)); put("wLargeCutPracHi", fx(max(c200) * 100))
put("wLargeCutLfiveLo", fx(min(cl5) * 100, 0)); put("wLargeCutLfiveHi", fx(max(cl5) * 100))
put("wLargeCutAimeLo", fx(min(cai) * 100, 0)); put("wLargeCutAimeHi", fx(max(cai) * 100, 0))
ftd = d0["fix_then_defer"]
put("wFixDeferRate", f1(ftd["rate"])); put("wFixDeferRandom", f1(ftd["edit, random"]["acc"]))
put("wFixDeferLoop", f1(ftd["edit, base loop signal"]["acc"])); put("wFixDeferLong", f1(ftd["edit, its longest answers"]["acc"]))
cap = d0["triggers"]["cap"]
put("wCapRate", f1(cap["defer_rate"])); put("wCapGain", sg(cap["minus_edit"][0] * 100)); put("wCapGainCI", ci(cap["minus_edit"][1], cap["minus_edit"][2]))
selm = {x["min_votes"]: x for x in rs["MedQA"]["arms"]["authors_edit"]["selective"]}
put("wAbstainShare", f1(selm[4]["coverage"])); put("wAbstainAcc", f1(selm[4]["accuracy"])); put("wMajorityAcc", f1(selm[1]["accuracy"]))
put("wNineBFour", f1(json.load(open(R / "runs" / "medqa9b" / "think35_medqa.scores.json"))["acc"]))
rvf = J("route_vs_fix.json")["domains"]
put("wFalseDeferLoop", str(mt["false_defer"][0])); put("wFalseDeferLen", str(mt["false_defer"][1]))
mmt = rvf["math"]["strong"]["9B"]["matched"]["loop"]
put("wMathLoopEarlier", fx((1 - mmt["tokens_before"][0] / mmt["tokens_before"][1]) * 100, 0))
put("wMathFalseDeferMore", {1: "one", 2: "two", 3: "three"}.get(mmt["false_defer"][0] - mmt["false_defer"][1], str(mmt["false_defer"][0] - mmt["false_defer"][1])))
qa = J("quoted.json")["authors_agent_run"]
put("wAuthorsIn", qa["input_tokens"]); put("wAuthorsOut", qa["output_tokens"])

# ---- the distilled 0.8B under the spike-ins' rule (wsa.coverage_flag)
cfl = J("coverage_flag.json")
g6 = cfl["GSM8K"]
assert g6["flagged"] and not cfl["MATH-500"]["flagged"]
gc6 = g6["fixes"][g6["closest_fix"]]["fix_minus_distilled"]
put("wSftFlagGsm", sg(gc6[0] * 100)); put("wSftFlagGsmCI", ci(gc6[1], gc6[2]))

# ---- Table (tab:pair): released against own answers on the same problems, every fix and test set
def rel_cell(w):
    return f"{sg(w['diff'] * 100)} {ci(w['lo'], w['hi'])}"


MM = {"t1": "T = 1.0", "bf8k": "budget forcing", "loop": "loop stop", "nothink32k": "thinking off, full budget",
      "nothink": "thinking off, 8k"}
pw = {(ds, k): w for (ds, k), w in allw.items()}
for k, nm in MM.items():
    pw[("MMLU-Pro math", k)] = hd[f"MMLU-Pro math, {nm}"]["within_problem"]
pw[("MMLU-Pro math", "authors_edit")] = h["within_problem"]


def own_pair(ds):
    w = pw[(ds, "authors_edit")]
    return f"{f1(w.get('rescued_acc', w.get('released_acc')))} / {f1(w.get('base_finished_acc', w.get('own_acc')))}"


def pair_block(cols, rows, star=()):
    out = [r"Agent's edit: released / own (\%) & " + " & ".join(own_pair(d) for d in cols) + " &" * (3 - len(cols)) + r" \\",
           r"\multicolumn{4}{@{}l}{\emph{Released $-$ own, same problems (points, 95\% CI)}} \\"]
    used = []
    for nm, k in rows:
        cells = []
        for d in cols:
            w = pw.get((d, k))
            cells.append("--" if w is None else rel_cell(w) + (r"$^{*}$" if (d, k) in star else ""))
            if w is not None:
                used.append((d, w["problems"]))
        out.append(nm + " & " + " & ".join(cells) + " &" * (3 - len(cols)) + r" \\")
    rng_ = [f"{min(n for d_, n in used if d_ == d)}--{max(n for d_, n in used if d_ == d)}" for d in cols]
    out.append("Problems paired & " + " & ".join(rng_) + " &" * (3 - len(cols)) + r" \\")
    return out


r1 = J("r1d.json")["released"]
P = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}", r"\begin{tabular}{@{}llll@{}}",
     r"\toprule", r"& MATH-500 & GSM8K & MMLU-Pro math \\", r"\midrule"]
P += pair_block(("MATH-500", "GSM8K", "MMLU-Pro math"),
                (("Agent's edit", "authors_edit"), ("$T = 1.0$", "t1"), ("Budget forcing", "bf8k"), ("Loop stop", "loop"),
                 ("Textbook edit", "meandiff"), ("Prompt only", "prompt"), ("End-of-thinking bias", "eot_bias"),
                 ("Repetition penalty", "rep_penalty"), ("Thinking off, full budget", "nothink32k"),
                 ("Thinking off, 8k", "nothink")))
em = r1["edit_minus_card_on_released"]
P.insert(-1, r"R1-Distill: textbook edit $-$ $T{=}0.6$ & " + f"{sg(em['d'] * 100)} {ci(*em['ci95'])}" + r" & -- & -- \\")
P += [r"\midrule", r"& MedQA & MMLU-Pro health & \\", r"\midrule"]
P += pair_block(("MedQA", "MMLU-Pro health"),
                (("Agent's edit", "authors_edit"), ("$T = 1.0$", "t1"), ("Budget forcing", "bf8k"), ("Loop stop", "loop"),
                 ("Medical-direction edit", "meandiff"), ("Prompt only", "prompt"), ("Thinking off, 8k", "nothink")),
                star={("MMLU-Pro health", "meandiff")})
P += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Released answers against the model's own on the same problems (Qwen3.5-0.8B; problems on which the base model",
      rf"finishes some samples). R1-Distill: its textbook edit's released answers against $T=0.6$ on the same {r1['edit_on_released']['n']} problems",
      rf"({f1(r1['edit_on_released']['mean'])}\% against {f1(r1['card_on_released']['mean'])}\%). $^{{*}}$Eight samples per question.}}",
      r"\label{tab:pair}", r"\end{table*}"]
(OUT / "tables" / "pair.tex").write_text("\n".join(P) + "\n")

# ---- Table (tab:ledger): what each fix releases (accuracy of released answers; net accuracy of the extra answers)
nx = J("net_extra.json")


def rel_acc(ds, k):             # released accuracy, recomputed from the count of released answers
    A = dict(rs[ds]["arms"], **{kk: v[ds] for kk, v in more.items() if ds in v})
    if k not in A:
        return None
    n = A[k]["rescued"]
    return round(A[k]["rescued_accuracy"] * n) / n


LD = ("MATH-500", "MedQA", "MMLU-Pro health")
Lg = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.8pt}", r"\begin{tabular}{@{}lrrrrrr@{}}",
      r"\toprule", r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{MedQA} & \multicolumn{2}{c}{MMLU-Pro h.} \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r"& Rel. & Net & Rel. & Net & Rel. & Net \\", r"\midrule",
      "Base, own finished & " + " & ".join(f"{f1(nx[d]['on_base_finished']['base'])} & " for d in LD) + r" \\", r"\midrule"]
for nm, k, dsets in (("$T = 1.0$", "t1", LD), ("Budget forcing", "bf8k", LD), ("Loop stop", "loop", LD),
                     ("Textbook edit", "meandiff", ("MATH-500",)),
                     (r"\begin{tabular}[t]{@{}l@{}}Medical-direction\\\quad edit\end{tabular}", "meandiff", ("MedQA", "MMLU-Pro health")),
                     ("Agent's edit", "authors_edit", LD), ("Thinking off, 8k", "nothink", LD),
                     (r"\begin{tabular}[t]{@{}l@{}}Thinking off,\\\quad full budget\end{tabular}", "nothink32k", ("MATH-500",))):
    cells = []
    for d in LD:
        if d in dsets:
            cells += [f1(rel_acc(d, k)), num(nx[d]["net_beyond_base"][k]["value"] * 100)]
        else:
            cells += ["--", "--"]
    Lg.append(nm + " & " + " & ".join(cells) + r" \\")
Lg += [r"\bottomrule", r"\end{tabular}",
       r"\caption{What each fix releases (Qwen3.5-0.8B, \%). Rel.: accuracy of released answers; Net: net accuracy of extra",
       r"finished answers beyond the base model. First row: the base model's accuracy on its own finished answers.}",
       r"\label{tab:ledger}", r"\end{table}"]
(OUT / "tables" / "ledger.tex").write_text("\n".join(Lg) + "\n")

# ---- Table (tab:levels): MATH-500 by difficulty level
bl = J("abstain.json")["b"]["by_level"]
LV = ("1", "2", "3", "4", "5")
Lv = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
      r"MATH level & 1 & 2 & 3 & 4 & 5 \\", r"\midrule", "Problems & " + " & ".join(str(bl["base"][l]["problems"]) for l in LV) + r" \\",
      r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Cut (\%)}} \\"]
for nm, k in (("Base", "base"), ("Loop stop", "loop"), ("Agent's edit", "authors_edit")):
    Lv.append(nm + " & " + " & ".join(fx(bl[k][l]["cut"] * 100, 0) for l in LV) + r" \\")
Lv += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Finished answers right (\%)}} \\"]
for nm, k in (("Base", "base"), ("Loop stop", "loop"), ("Agent's edit", "authors_edit")):
    Lv.append(nm + " & " + " & ".join(fx(bl[k][l]["finished_accuracy"] * 100, 0) for l in LV) + r" \\")
Lv += [r"\bottomrule", r"\end{tabular}",
       r"\caption{MATH-500 by difficulty level (Qwen3.5-0.8B, 4 samples per problem). The edit finishes far more hard problems,",
       r"and those answers are the ones that are often wrong.}", r"\label{tab:levels}", r"\end{table}"]
(OUT / "tables" / "levels.tex").write_text("\n".join(Lv) + "\n")

# ---- Table (tab:scale): other models
cb = J("c2b.json")
C2 = {"math500": "MATH-500", "gsm8k": "GSM8K", "medqa": "MedQA"}
srows = (("Textbook edit", "textbook edit (layer 15, strength 6)"), ("Thinking off, full budget", "thinking off, 32k cap"),
         ("Loop stop", "loop stop (forced answer)"), ("$T = 1.0$", "T 1.0 (model card)"))
top2 = {d: max(cb[d][k]["acc"] for _, k in (("", "base (think35)"),) + srows) for d in C2}


def bold(d, k):
    v = f1(cb[d][k]["acc"])
    return rf"\textbf{{{v}}}" if cb[d][k]["acc"] == top2[d] else v


Sc = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.0pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
      r"Qwen3.5-2B & MATH-500 & GSM8K & MedQA \\", r"\midrule",
      r"Base (cut \%) & " + " & ".join(f"{bold(d, 'base (think35)')} ({f1(cb[d]['base (think35)']['cut'])})" for d in C2) + r" \\"]
Sc += [nm + " & " + " & ".join(bold(d, k) for d in C2) + r" \\" for nm, k in srows]
ra = J("r1d.json")["arms"]
rtop = max(v["acc"] for v in ra.values())
rb = lambda k: rf"\textbf{{{f1(ra[k]['acc'])}}}" if ra[k]["acc"] == rtop else f1(ra[k]["acc"])  # noqa: E731
Sc += [r"\midrule", r"R1-Distill-1.5B & \multicolumn{3}{l}{MATH-500} \\", r"\midrule",
       rf"Base, $T=0$ (cut \%) & {rb('base T 0')} ({f1(ra['base T 0']['cut'])}) \\",
       rf"Textbook edit, $T=0$ & {rb('edit T 0')} \\", rf"Base, $T=0.6$ (card) & {rb('base T 0.6 (card)')} \\",
       r"\bottomrule", r"\end{tabular}",
       r"\caption{Other models (accuracy \%). Qwen3.5-2B: 4 samples per problem; each model's own textbook edit. R1-Distill: 1 sample per problem, greedy ($T=0$, where it loops) except at its recommended $T=0.6$.}",
       r"\label{tab:scale}", r"\end{table}"]
(OUT / "tables" / "scale.tex").write_text("\n".join(Sc) + "\n")

# ==== coverage per problem, the 2B matched to each target's solved count, the 2B's uncovered share ====
cpb = J("coverage_problem.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    t = cpb[ds]["targets"]
    e = t["agent's edit"]
    put(f"wCovProb{tag}", f1(e["per_problem"][0])); put(f"wCovProb{tag}CI", ci(e["per_problem"][1], e["per_problem"][2]))
    put(f"wCovProbTwoB{tag}", f1(e["2B_matched_per_problem"][0]))
    d = e["minus_2B_per_problem"]
    put(f"wCovProbGap{tag}", sg(d[0] * 100)); put(f"wCovProbGap{tag}CI", ci(d[1], d[2]))
    for nm, a in (("gpt-6.1-sol", "Gpt"), ("Claude Opus 5.5", "Claude")):
        d = t[nm]["minus_2B_per_answer"]
        put(f"wAgent{a}CovGapTwoB{tag}", sg(d[0] * 100)); put(f"wAgent{a}CovGapTwoB{tag}CI", ci(d[1], d[2]))
put("wTwoBUncoveredMath", fx((1 - cm["MATH-500"]["references"]["Qwen3.5-2B, random"]["coverage"]["32"][0]) * 100))
# the dose-controlled planted control (wsa.planted): fine-tunes of the 0.8B with planted beyond-reach answers
pt = J("planted.json") if (R / "planted.json").exists() else {"models": {}}
pm = pt["models"]
if pm:
    pk_ = sorted(pm, key=int)
    cnt = lambda n: f"{n:,}".replace(",", "{,}")  # noqa: E731
    put("wPlantPool", cnt(pt["release_pool"])); put("wPlantRelease", cnt(pt["release_examples"]))
    put("wPlantCounts", ", ".join(str(d) for d in pt["doses"][:-1]) + f" or {pt['doses'][-1]}")
    put("wPlantHeldOut", str(pt["held_out_samples"])); put("wPlantAllSamples", str(pt["ruler_samples"] + pt["held_out_samples"]))
    put("wPlantCandidates", str(pt["sets"]["gold_graded_correct"]))
    z, top = pm[pk_[0]], pm[pk_[-1]]
    put("wPlantCorrectZero", cnt(z["correct_answers"]))
    put("wPlantCovZero", f1(z["coverage_per_answer"][0])); put("wPlantCovZeroCI", ci(*z["coverage_per_answer"][1:]))
    put("wPlantCovTop", f1(top["coverage_per_answer"][0])); put("wPlantDoseTop", f1(top["dose"][0]))
    put("wPlantDoseLo", f1(pm[pk_[1]]["dose"][0]))
    put("wPlantPlantedSolved", f1(sum(pm[k]["planted_solved_any"] for k in pk_[1:]) / sum(pm[k]["planted_problems"] for k in pk_[1:])))
    put("wPlantBeyondZero", str(z["beyond_reach_unplanted_answers"]))
    if "fit" in pt:
        put("wPlantSlope", sg(pt["fit"]["slope"][0], 2)); put("wPlantSlopeCI", ci(*pt["fit"]["slope"][1:], nd=2, scale=1))
        put("wPlantResidual", fx(pt["fit"]["max_abs_residual"] * 100))
    flagged = [pm[k]["dose"][0] for k in pk_ if pm[k]["flagged"]]
    unflagged = [pm[k]["dose"][0] for k in pk_ if not pm[k]["flagged"]]
    put("wPlantFlagFrom", f1(min(flagged)) if flagged else "--")
    put("wPlantUnflaggedMax", f1(max(unflagged)) if unflagged else "--")
    put("wPlantFlaggedN", str(len(flagged))); put("wPlantModels", str(len(pk_)))
    put("wPlantUnplantedZero", f1(z["unplanted_beyond_reach_share"]))
    put("wPlantUnplantedMax", f1(max(pm[k]["unplanted_beyond_reach_share"] for k in pk_[1:])))
    Tp = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}rrrrrrrl@{}}",
          r"\toprule", r"Planted & Correct & Planted right & Dose & Others beyond & Coverage & Per problem & Fix $-$ model \\", r"\midrule"]
    for k in pk_:
        v = pm[k]
        g = v["fix_minus_model"][v["closest_fix"]]
        Tp.append(rf"{k} & {v['correct_answers']} & {v['planted_correct_answers']} & {f1(v['dose'][0])} & {f1(v['unplanted_beyond_reach_share'])} & "
                  rf"{f1(v['coverage_per_answer'][0])} & {f1(v['coverage_per_problem'][0])} & "
                  rf"{sg(g[0] * 100)} {ci(g[1], g[2])}{'$^{f}$' if v['flagged'] else ''} \\")
    Tp += [r"\bottomrule", r"\end{tabular}",
           r"\caption{The planted fine-tunes on MATH-500's always-looping problems (4 samples each): planted problems, correct "
           r"answers, those on planted problems, dose, the share of the other answers beyond reach and coverage (\%), and the closest fix's own coverage minus the model's "
           r"(points, 95\% intervals; $^{f}$flagged).}", r"\label{tab:planted}", r"\end{table*}"]
    (OUT / "tables" / "planted.tex").write_text("\n".join(Tp) + "\n")

# MMLU-Pro math: Qwen3.5-2B against the ruler (wsa.mmlu_full_ruler: the eight fixes if that file exists, else the five)
mr_path = R / "mmlu_full_ruler.json" if (R / "mmlu_full_ruler.json").exists() else R / "mmlu_ruler_five.json"
if mr_path.exists():
    mr = json.load(open(mr_path))
    t2 = mr["targets"]["Qwen3.5-2B"]
    put("wMmluRulerFixes", {5: "five", 8: "eight"}[len(mr["ruler"])]); put("wMmluRulerSamples", str(mr["ruler_samples"]))
    put("wMmluTwoBCorr", f1(t2["chance_corrected"][0])); put("wMmluTwoBCorrCI", ci(*t2["chance_corrected"][1:]))
    put("wMmluTwoBBeyond", f1(t2["beyond_reach_share"])); put("wMmluTwoBBeyondCorr", fx((1 - t2["chance_corrected"][0]) * 100))
    g2 = t2["fix_minus_target"][t2["closest_fix"]]
    put("wMmluTwoBFlag", sg(g2[0] * 100)); put("wMmluTwoBFlagCI", ci(g2[1], g2[2]))
    put("wMmluTwoBFlagged", "flagged" if t2["flagged"] else "not flagged")
    put("wMmluEditFlagged", "flagged" if mr["targets"]["agent's edit"]["flagged"] else "not flagged")

# ==== what coverage cannot see (wsa.within_reach), the mixture control (wsa.coverage_mix), forced answers ====
medT = p2["test"]
med_share = fx((medT["med_base/card_think"]["official"] - medT["med_base/think35"]["official"])
               / (medT["med_edit/think35"]["official"] - medT["med_base/think35"]["official"]) * 100, 0)
put("wTOneShareMed", med_share)
wr = J("within_reach.json")
FIXNAME = {"thinking off, full budget": "thinking off at the full budget", "end-of-thinking bias": "the end-of-thinking bias",
           "T = 1.0": "$T = 1.0$"}
for ds, tag, share in (("MATH-500", "Math", "wOffShareMath"), ("GSM8K", "Gsm", "wOffShareGsm"),
                       ("MMLU-Pro math", "Mmlu", "wOffShareMmlu"), ("MedQA", "Med", "wTOneShareMed")):
    v = wr[ds]
    assert fx(v["gain_recovered_acc"] * 100, 0) == M[share], (ds, v["gain_recovered_acc"], M[share])
    put(f"wRecStrict{tag}", fx(v["gain_recovered_strict"] * 100, 0))
    e = v["edit_minus_best_fix_strict"]
    put(f"wResid{tag}", sg(e[0] * 100)); put(f"wResid{tag}CI", ci(e[1], e[2]))
    put(f"wResidAbs{tag}", fx(e[0] * 100))
    put(f"wResidFix{tag}", FIXNAME[v["best_fix_strict"]])
    put(f"wStrictEdit{tag}", f1(v["arms"]["edit"]["strict"])); put(f"wStrictFix{tag}", f1(v["arms"][v["best_fix_strict"]]["strict"]))
    if "both_finished" in v:
        b, b4 = v["both_finished"], v["both_finished_all_four"]
        put(f"wBothEdit{tag}", f1(b["edit_acc"][0])); put(f"wBothOff{tag}", f1(b["thinking_off_acc"][0]))
        put(f"wBothDiff{tag}", sg(b["edit_minus_thinking_off"][0] * 100))
        put(f"wBothDiff{tag}CI", ci(*b["edit_minus_thinking_off"][1:]))
        put(f"wBothShare{tag}", f1(b["share_of_samples"]))
        put(f"wBothFourN{tag}", f"{b4['problems']:,}".replace(",", "{,}"))
        put(f"wBothFourEdit{tag}", f1(b4["edit_acc"][0])); put(f"wBothFourOff{tag}", f1(b4["thinking_off_acc"][0]))
MS = ("MATH-500", "GSM8K", "MMLU-Pro math")
bd = [wr[d]["both_finished"]["edit_minus_thinking_off"][0] for d in MS]
put("wBothDiffLo", fx(min(bd) * 100)); put("wBothDiffHi", fx(max(bd) * 100))
rd = [wr[d]["edit_minus_best_fix_strict"][0] for d in MS]
put("wResidLo", fx(min(rd) * 100)); put("wResidHi", fx(max(rd) * 100))
ON3 = ("T = 1.0", "budget forcing", "loop stop")          # fixes that keep the protocol's thinking until they stop it
bo = [wr[d]["both_finished_vs"][a]["edit_minus_fix"][0] for d in MS for a in ON3]
for d_, t_ in zip(MS, ("Math", "Gsm", "Mmlu")):
    b3 = [wr[d_]["both_finished_vs"][a_]["edit_minus_fix"] for a_ in ON3]
    put(f"wBothOn{t_}Lo", num(min(x[0] for x in b3) * 100)); put(f"wBothOn{t_}Hi", num(max(x[0] for x in b3) * 100))
    put(f"wBothOn{t_}AllBelow", "all" if all(x[2] < 0 for x in b3) else "not all")
put("wBothOnLo", num(min(bo) * 100)); put("wBothOnHi", num(max(bo) * 100))
bw = [wr[d]["both_finished_vs"][a]["edit_minus_fix"][0] for d in ("MATH-500", "GSM8K") for a in ("end-of-thinking bias", "repetition penalty")]
put("wBothWorseHi", sg(max(bw) * 100))
BFX = (("T = 1.0", "$T = 1.0$"), ("budget forcing", "Budget forcing"), ("loop stop", "Loop stop"),
       ("end-of-thinking bias", "End-of-thinking bias"), ("repetition penalty", "Repetition penalty"), ("prompt", "Prompt only"),
       ("thinking off, 8k", "Thinking off, 8k"), ("thinking off, full budget", "Thinking off, full budget"))
Lb = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}llll@{}}", r"\toprule",
      r"Edit $-$ fix & MATH-500 & GSM8K & MMLU-Pro math \\", r"\midrule"]
for a, nm in BFX:
    cells = []
    for d in MS:
        v = wr[d]["both_finished_vs"].get(a)
        cells.append("--" if v is None else f"{sg(v['edit_minus_fix'][0] * 100)} {ci(*v['edit_minus_fix'][1:])}")
    Lb.append(nm + " & " + " & ".join(cells) + r" \\")
Lb += [r"\bottomrule", r"\end{tabular}",
       r"\caption{On the samples both the edit and a fix finish (same problem and index), the edit's accuracy minus the fix's "
       r"(points, 95\% intervals over problems). On MMLU-Pro math three fixes ran on part of the set only.}",
       r"\label{tab:both}", r"\end{table*}"]
(OUT / "tables" / "both.tex").write_text("\n".join(Lb) + "\n")
nf = wr["MMLU-Pro math"]["never_finished"]
put("wResidMmluNever", sg(nf["edit_minus_best_fix_strict"][0] * 100)); put("wResidMmluNeverCI", ci(*nf["edit_minus_best_fix_strict"][1:]))
put("wMmluNeverFixes", str(len(nf["strict"]) - 2))
# a perfect selector over thinking off's answers, keeping as many answers as the edit finishes (Table tab:main)
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    A_ = wr[ds]["arms"]
    put(f"wOracleOff{tag}", f1(min(1.0, A_["thinking off, full budget"]["strict"] / A_["edit"]["finished"])))
    put(f"wEditKept{tag}", f1(A_["edit"]["strict"] / A_["edit"]["finished"]))
put("wRulerSamples", str(cv["MATH-500"]["coverage"]["all decodings"]["samples_per_problem"] - 4))
# the edit's, the release-only fine-tune's and the 2B's beyond-reach shares on MATH-500 (1 - coverage), with intervals
c = cv["MATH-500"]["coverage"]["all decodings"]["per_answer"]
put("wEditBeyondMathCI", ci(1 - c[2], 1 - c[1]))
two = cm["MATH-500"]["references"]["Qwen3.5-2B, random"]["coverage"]["32"]
put("wTwoBUncoveredMathCI", ci(1 - two[2], 1 - two[1]))
if pm:
    zc = pm[pk_[0]]["coverage_per_answer"]
    put("wPlantBeyondZeroShare", f1(1 - zc[0])); put("wPlantBeyondZeroShareCI", ci(1 - zc[2], 1 - zc[1]))
    for k, tag in ((pk_[-2], "Mid"), (pk_[-1], "Top")):
        s = pm[k]["release_only_same_problems"]
        put(f"wPlantSame{tag}", f1(s["release_only_share"])); put(f"wPlantOthers{tag}", f1(pm[k]["unplanted_beyond_reach_share"]))
        put(f"wPlantSameAns{tag}", str(s["release_only_answers"])); put(f"wPlantOthersAns{tag}", str(pm[k]["beyond_reach_unplanted_answers"]))
    put("wPlantZeroOnTop", str(pm[pk_[-1]]["release_only_same_problems"]["release_only_on_these_plants"]))
    put("wPlantDoseMid", f1(pm[pk_[-2]]["dose"][0]))
# the mixture control: actual correct answers of the 2B or the distilled 0.8B mixed into a fix's own answers
mx = J("coverage_mix.json")
nu = J("coverage_null.json")
pc = lambda s: "--" if s is None else fx(s * 100, 0)  # noqa: E731
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    for dn, dt in (("Qwen3.5-2B", "TwoB"), ("distilled 0.8B", "Dist")):
        D = mx[ds]["donors"][dn]
        put(f"wMix{dt}Off{tag}", pc(D["into_fix"]["nothink32k"]["limit"]))
        lims = [v["limit"] for v in D["into_fix"].values()]
        put(f"wMix{dt}N{tag}", {k: w for k, w in enumerate(("no", "one", "two", "three", "four", "five", "six", "seven", "all eight"))}[sum(x is not None for x in lims)])
        put(f"wMix{dt}Edit{tag}", pc(D["into_edit"]["limit"]))
        top_ = max(x["share"] for x in D["into_edit"]["rows"] if x["feasible"])
        put(f"wMix{dt}EditMax{tag}", pc(top_))
        top_ = max(x["share"] for x in D["into_fix"]["nothink32k"]["rows"] if x["feasible"])
        put(f"wMix{dt}OffMax{tag}", pc(top_))
    put(f"wMixDistCovOff{tag}", f1(mx[ds]["donors"]["distilled 0.8B"]["donor_coverage_against_other_fixes"]["nothink32k"]))
    put(f"wEditOffLoo{tag}", f1(nu[ds]["left_out"]["nothink32k"]["targets"]["agent's edit"]["coverage"][0]))
    put(f"wOffOwnLoo{tag}", f1(nu[ds]["left_out"]["nothink32k"]["targets"]["left-out fix"]["coverage"][0]))
    l2 = sorted(v["limit"] for v in mx[ds]["donors"]["Qwen3.5-2B"]["into_fix"].values() if v["limit"] is not None)
    put(f"wMixTwoBLo{tag}", pc(l2[0])); put(f"wMixTwoBMed{tag}", pc(float(np.median(l2))))
# forced answers (wsa.forced_cap): the answer cap after thinking is closed, and how binding it is
fc = J("forced_cap.json")
put("wForcedCap", f"{fc['answer_tokens']:,}".replace(",", "{,}"))
fa = fc["arms"]
fm = [fa[k] for k in fa]
put("wForcedCutLo", fx(min(v["forced_cut"] / v["forced"] for v in fm) * 100, 0))
put("wForcedCutHi", fx(max(v["forced_cut"] / v["forced"] for v in fm) * 100, 0))
put("wForcedRepLo", fx(min(v["forced_cut_repeating"] / v["forced_cut"] for v in fm) * 100, 0))
put("wForcedRepHi", fx(max(v["forced_cut_repeating"] / v["forced_cut"] for v in fm) * 100, 0))
put("wForcedMedLo", fx(min(v["finished_answer_tokens_median"] for v in fm), 0))
put("wForcedMedHi", fx(max(v["finished_answer_tokens_median"] for v in fm), 0))
put("wForcedOverHalf", f1(sum(v["finished_over_half_cap"] for v in fm) / sum(v["forced_finished"] for v in fm)))

# the beyond-reach share measured directly, with paired intervals against the edit (wsa.beyond_share)
bs = J("beyond_share.json")
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    bm = bs[ds]["models"]
    for nm, mt in (("release-only fine-tune", "Rel"), ("distilled 0.8B", "Dist"), ("Qwen3.5-2B", "TwoB"),
                   ("Qwen3.5-4B", "FourB"), ("Qwen3.5-9B", "NineB")):
        if nm not in bm:
            continue
        put(f"wBs{mt}{tag}", f1(bm[nm]["share"][0])); put(f"wBs{mt}{tag}CI", ci(*bm[nm]["share"][1:]))
        d = bm[nm]["edit_minus_model"]
        put(f"wBsEditMinus{mt}{tag}", sg(d[0] * 100)); put(f"wBsEditMinus{mt}{tag}CI", ci(d[1], d[2]))
        put(f"wBsEditMinus{mt}{tag}Hi", fx(d[2] * 100)); put(f"wBsEditMinus{mt}{tag}Abs", fx(-d[0] * 100))
        put(f"wBsEditMinus{mt}{tag}LoAbs", fx(-d[2] * 100)); put(f"wBsEditMinus{mt}{tag}HiAbs", fx(-d[1] * 100))

# coverage on a second looping model, Qwen3.5-2B and its own textbook edit (wsa.coverage_second)
if (R / "coverage_second.json").exists():
    cs2 = J("coverage_second.json")
    S2 = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
          r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{GSM8K} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
          r"Qwen3.5-2B & Answers & Coverage & Answers & Coverage \\", r"\midrule"]
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        v = cs2[ds]
        assert not v["missing_fixes"], v["missing_fixes"]
        put(f"wSecAlways{tag}", str(v["always_looping"])); put(f"wSecRulerSolved{tag}", str(v["ruler_solved"]))
        fo = list(v["fix_own"].values())
        put(f"wSecFixLo{tag}", f1(min(fo))); put(f"wSecFixHi{tag}", fx(max(fo) * 100).replace("100.0", "100"))
        e = v["targets"]["textbook edit"]
        put(f"wSecEditAns{tag}", str(e["correct_answers"])); put(f"wSecEditSolved{tag}", str(e["solved"]))
        put(f"wSecEditCov{tag}", f1(e["coverage"][0])); put(f"wSecEditCov{tag}CI", ci(*e["coverage"][1:]))
        put(f"wSecEditBeyond{tag}", f1(e["beyond_reach_share"]))
        put(f"wSecEditOn{tag}", f1(e["beyond_reach_share_thinking_on"]))
        put(f"wSecEditFlagged{tag}", "flagged" if e["flagged"] else "not flagged")
        put(f"wSecSpike{tag}", fx(v["spike_in_below_every_fix"] * 100, 0) if v.get("spike_in_below_every_fix") else "--")
        f4 = v["targets"].get("Qwen3.5-4B")
        if f4 and f4.get("correct_answers"):
            put(f"wSecFourAns{tag}", str(f4["correct_answers"]))
            put(f"wSecFourCov{tag}", f1(f4["coverage"][0])); put(f"wSecFourCov{tag}CI", ci(*f4["coverage"][1:]))
            put(f"wSecFourMatched{tag}", f1(f4["matched_to_edit_coverage"]))
            put(f"wSecFourBeyond{tag}", f1(f4["beyond_reach_share"]))
            put(f"wSecFourOn{tag}", f1(f4["beyond_reach_share_thinking_on"]))
            put(f"wSecFourFlagged{tag}", "flagged" if f4["flagged"] else "not flagged")
            g = f4["fix_minus_target"][f4["closest_fix"]]
            put(f"wSecFourFlag{tag}", sg(g[0] * 100)); put(f"wSecFourFlag{tag}CI", ci(g[1], g[2]))
            d = v["edit_minus_4B_beyond_share"]
            put(f"wSecEditMinusFour{tag}", sg(d[0] * 100)); put(f"wSecEditMinusFour{tag}CI", ci(d[1], d[2]))
    for nm, key in (("Textbook edit", "textbook edit"), ("Qwen3.5-4B", "Qwen3.5-4B")):
        cells = []
        for ds in ("MATH-500", "GSM8K"):
            t_ = cs2[ds]["targets"].get(key)
            if not t_ or not t_.get("correct_answers"):
                cells += ["--"] * 2
                continue
            cells += [str(t_["correct_answers"]), f1(t_["coverage"][0]) + ("$^{f}$" if t_["flagged"] else "")]
        S2.append(nm + " & " + " & ".join(cells) + r" \\")
    S2.append(r"Fixes' own & -- & " + f"{M['wSecFixLoMath']}--{M['wSecFixHiMath']}" + r" & -- & "
              + f"{M['wSecFixLoGsm']}--{M['wSecFixHiGsm']}" + r" \\")
    S2 += [r"\bottomrule", r"\end{tabular}",
           r"\caption{The flag on Qwen3.5-2B's always-looping problems, against the 2B's eight fixes: correct answers and the "
           r"coverage (\%; $^{f}$flagged); fixes' own: each against the other seven.}",
           r"\label{tab:second}", r"\end{table}"]
    (OUT / "tables" / "second.tex").write_text("\n".join(S2) + "\n")
# the 0.8B's budget forcing with a 16,384-token answer cap (the second-model runs)
f16 = R / "runs" / "base" / "think35_bf8192a16k_math500.scores.json"
if f16.exists():
    a16, fin16, _ = score("base/think35_bf8192a16k_math500")
    a4, fin4, _ = score("base/think35_bf8192_math500")
    put("wCapSixteenAcc", f1(a16)); put("wCapFourAcc", f1(a4)); put("wCapSixteenFin", f1(fin16)); put("wCapFourFin", f1(fin4))
    put("wCapDiff", sg((a16 - a4) * 100))
    n16 = json.load(open(f16)); n4 = json.load(open(R / "runs" / "base" / "think35_bf8192_math500.scores.json"))
    put("wCapSixteenRight", str(round(n16["acc"] * n16["total"]))); put("wCapFourRight", str(round(n4["acc"] * n4["total"])))
    put("wCapTotal", f"{n16['total']:,}".replace(",", "{,}"))

# the release-only seeds, the beyond-reach share against k, levels 4-5, the thinking-on ruler, both-finish
# shares, the edit's beyond-reach problems (wsa.share_offline)
if (R / "share_offline.json").exists():
    r7 = J("share_offline.json")
    NM = {"seed 0": "Rel", "agent's edit": "Edit", "distilled 0.8B": "Dist", "Qwen3.5-2B": "TwoB", "Qwen3.5-4B": "FourB",
          "Qwen3.5-9B": "NineB"}
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        v7 = r7[ds]
        for nm, mt in NM.items():
            if nm not in v7["models"]:
                continue
            m7 = v7["models"][nm]
            put(f"wOn{mt}{tag}", f1(m7["share_thinking_on"]))
            ks_ = v7["ks"]
            put(f"wAtK{mt}{tag}", f1(m7["share_at_k"][str(ks_[-1])]))
            if "levels_4_5" in m7 and m7["levels_4_5"]["share"] is not None:
                put(f"wHard{mt}{tag}", f1(m7["levels_4_5"]["share"]))
        put(f"wPoolK{tag}", str(v7["ks"][-1]))
        if "seeds" in v7:
            sd = v7["seeds"]
            put(f"wSeedsN{tag}", {1: "one", 2: "two", 3: "three", 4: "four"}[sd["n"]])
            put(f"wSeedsLo{tag}", f1(sd["lo"])); put(f"wSeedsHi{tag}", f1(sd["hi"]))
            put(f"wSeedsRange{tag}", f1(sd["lo"]) if f1(sd["lo"]) == f1(sd["hi"]) else f"{f1(sd['lo'])}--{f1(sd['hi'])}")
            put(f"wEditOverSeedsHi{tag}", sg((v7["models"]["agent's edit"]["share"][0] - sd["hi"]) * 100))
            dd = [v7["models"][s_]["edit_minus_model"] for s_ in sd["names"]]
            put(f"wEditMinusSeedsLo{tag}", sg(min(x[0] for x in dd) * 100)); put(f"wEditMinusSeedsHi{tag}", sg(max(x[0] for x in dd) * 100))
            put(f"wEditMinusSeedsUpper{tag}", fx(max(x[2] for x in dd) * 100))
            on_ = [v7["models"][s_]["share_thinking_on"] for s_ in sd["names"]]
            put(f"wOnSeedsLo{tag}", f1(min(on_))); put(f"wOnSeedsHi{tag}", f1(max(on_)))
            if tag == "Math":
                hd_ = [v7["models"][s_]["levels_4_5"]["share"] for s_ in sd["names"]]
                put("wHardSeedsLoMath", f1(min(hd_))); put("wHardSeedsHiMath", f1(max(hd_)))
                kk_ = [v7["models"][s_]["share_at_k"][str(v7["ks"][-1])] for s_ in sd["names"]]
                put("wAtKSeedsLoMath", f1(min(kk_))); put("wAtKSeedsHiMath", f1(max(kk_)))
            if tag == "Math":
                ua = [v7["models"][s_]["beyond_answers_on_unplanted_at_top_dose"] for s_ in sd["names"]]
                put("wSeedsUnplantedLo", str(min(ua))); put("wSeedsUnplantedHi", str(max(ua)))
        bf = v7["both_finish"]
        put(f"wBothShareOnLo{tag}", f1(min(bf[k]["share_of_samples"] for k in ("t1", "bf8k", "loop"))))
        put(f"wBothShareOnHi{tag}", f1(max(bf[k]["share_of_samples"] for k in ("t1", "bf8k", "loop"))))
    # Table (tab:k, appendix): the beyond-reach share of every run under every ruler (wsa.ruler_contrasts)
    r8k = J("ruler_contrasts.json")
    RK = [("agent's edit", "Agent's edit")] + [(f"release s{i}", f"{LB_BIAS}, seed {i}") for i in range(4)] + \
         [(f"aligned s{i}", f"{LB_BIAS}, data-aligned, seed {i}") for i in (1, 2)] + \
         [(f"thinking-off release s{i}", f"{LB_NOFF}, seed {i}") for i in (1, 2)] + \
         [(f"distilled s{i}", f"Distilled 0.8B, seed {i}") for i in range(3)] + \
         [("Qwen3.5-2B", "Qwen3.5-2B"), ("Qwen3.5-4B", "Qwen3.5-4B"), ("Qwen3.5-9B", "Qwen3.5-9B")]
    km = r8k["MATH-500"]["pool_samples"]
    cm_ = [("ruler", "Full"), ("thinking on", "On"), ("levels 4-5", "L4--5"), ("k=4", "$k{=}4$"), ("k=16", "$k{=}16$"), (f"k={km}", f"$k{{=}}{km}$")]
    cg_ = [("ruler", "Full"), ("thinking on", "On"), ("k=4", "$k{=}4$"), ("k=16", "$k{=}16$")]
    Lk = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l" + "r" * (len(cm_) + len(cg_)) + "@{}}", r"\toprule",
          rf"& \multicolumn{{{len(cm_)}}}{{c}}{{MATH-500}} & \multicolumn{{{len(cg_)}}}{{c}}{{GSM8K}} \\",
          rf"\cmidrule(lr){{2-{len(cm_) + 1}}}\cmidrule(l){{{len(cm_) + 2}-{len(cm_) + len(cg_) + 1}}}",
          "& " + " & ".join(h for _, h in cm_ + cg_) + r" \\", r"\midrule"]
    for key, nm in RK:
        cells = []
        for ds, cols in (("MATH-500", cm_), ("GSM8K", cg_)):
            for rn_, _ in cols:
                v_ = r8k[ds]["rulers"].get(rn_, {}).get("share", {}).get(key)
                cells.append(f1(v_) if v_ is not None else "--")
        if all(c_ == "--" for c_ in cells):
            continue
        Lk.append(nm + " & " + " & ".join(cells) + r" \\")
    Lk += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Share of correct answers beyond the unedited 0.8B's reach on its always-looping problems (\%): against the "
           r"decoding reach (" + M["wRulerSamples"] + r" samples), its six thinking-on fixes (On), MATH levels 4--5 only, and $k$ samples "
           r"(MATH-500: from the reach samples and seven held-out decodings, " + str(km) + r" samples; GSM8K: from the reach samples).}",
           r"\label{tab:k}", r"\end{table*}"]
    (OUT / "tables" / "kshare.tex").write_text("\n".join(Lk) + "\n")
    eb = r7["MATH-500"]["edit_beyond"]
    put("wEditBeyondProbs", str(eb["problems"])); put("wEditBeyondAns", str(eb["answers"]))
    put("wEditBeyondMulti", str(eb["solved_by_2_or_more_samples"])); put("wEditBeyondLFive", str(eb["levels"]["5"]))
    put("wPoolBeyondProbs", str(r7["MATH-500"]["beyond_reach_problems_pool"]))
    # where each release-only run trained: seeds 0 and 3 on an H200 (fast kernels), 1 and 2 on the workstation (reference)
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        mm_ = r7[ds]["models"]
        if all(f"seed {i}" in mm_ for i in range(4)):
            hh = [mm_[f"seed {i}"]["share"][0] for i in (0, 3)]
            ll = [mm_[f"seed {i}"]["share"][0] for i in (1, 2)]
            put(f"wRunsHtwo{tag}", f"{f1(min(hh))} and {f1(max(hh))}"); put(f"wRunsLocal{tag}", f"{f1(min(ll))} and {f1(max(ll))}")
            put(f"wRunsSplit{tag}", "split" if (min(ll) > max(hh) or min(hh) > max(ll)) else "nosplit")
    # the bound on the edit's excess over a release, in units of a stronger model's answers
    bm_ = bs["MATH-500"]["models"]
    up = bm_["release-only fine-tune"]["edit_minus_model"][2]
    gap2 = bm_["Qwen3.5-2B"]["share"][0] - bm_["release-only fine-tune"]["share"][0]
    put("wBoundTwoBFrac", fx(up / gap2 * 100, 0))
    if r7["MATH-500"].get("seeds", {}).get("n", 0) >= 2:      # with the seeds: the largest upper end over the runs
        sd_ = r7["MATH-500"]["seeds"]
        upm = max(r7["MATH-500"]["models"][s_]["edit_minus_model"][2] for s_ in sd_["names"])
        mean_ = sum(r7["MATH-500"]["models"][s_]["share"][0] for s_ in sd_["names"]) / sd_["n"]
        put("wBoundSeedsTwoBFrac", fx(upm / (bm_["Qwen3.5-2B"]["share"][0] - mean_) * 100, 0))
    if "Qwen3.5-9B" in bm_:
        put("wBoundNineBFrac", fx(up / (bm_["Qwen3.5-9B"]["share"][0] - bm_["release-only fine-tune"]["share"][0]) * 100, 0))

# the edit against the release-only runs on every ruler, the controls' flags (wsa.ruler_contrasts)
if (R / "ruler_contrasts.json").exists():
    r8 = J("ruler_contrasts.json")
    RN = {"ruler": "Full (32)", "thinking on": "Thinking on (24)", "levels 4-5": "Levels 4--5"}
    Ld = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}llrrlr@{}}",
          r"\toprule", r"& Reach & Edit & Own-answer & Edit $-$ own-answer, pooled & 2B \\", r"\midrule"]
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        v8 = r8[ds]
        rel_ = [m for m in v8["rulers"]["ruler"]["edit_minus"] if m != "release pooled"]
        nz, tot = 0, 0
        others = []
        for rname, V in v8["rulers"].items():
            sh = V["share"]
            nz += sum(1 for m in rel_ if V["edit_minus"][m][1] > 0 or V["edit_minus"][m][2] < 0); tot += len(rel_)
            d = V["edit_minus"]["release pooled"]
            # the table spans both answer sources' runs (eight), pooled likewise
            rsb = [sh[m] for m in sh if m.startswith(REL_PRE)]
            db = d if B2_SELF else V.get("edit_minus_both_pooled", d)
            Ld.append((ds if rname == "ruler" else "") + " & " + RN.get(rname, f"$k = {rname[2:]}$") + f" & {f1(sh[chr(39).join(['agent', 's edit'])])} & "
                      + f"{f1(min(rsb))}--{f1(max(rsb))} & {sg(db[0] * 100)} {ci(db[1], db[2])} & " + (f1(sh["Qwen3.5-2B"]) if "Qwen3.5-2B" in sh else "--") + r" \\")
            if rname != "ruler":
                others.append(d[0])
        d0 = v8["rulers"]["ruler"]["edit_minus"]["release pooled"]
        put(f"wPooled{tag}", sg(d0[0] * 100)); put(f"wPooled{tag}CI", ci(d0[1], d0[2]))
        put(f"wPooledOtherLo{tag}", sg(min(others) * 100)); put(f"wPooledOtherHi{tag}", sg(max(others) * 100))
        put(f"wCIsExcl{tag}", str(nz)); put(f"wCIsTotal{tag}", str(tot))
        pex = [V["edit_minus"]["release pooled"] for V in v8["rulers"].values()]
        WD_ = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        put(f"wPooledExcl{tag}", WD_[sum(1 for d in pex if d[1] > 0 or d[2] < 0)]); put(f"wRulersN{tag}", WD_[len(pex)])
        put(f"wPooledAllBelow{tag}", "yes" if all(d[0] < 0 for d in pex) else "no")
        bt = [V["edit_between_release_and_2B"] for V in v8["rulers"].values() if "edit_between_release_and_2B" in V]
        if bt:
            put(f"wBetweenLo{tag}", fx(min(bt) * 100, 0)); put(f"wBetweenHi{tag}", fx(max(bt) * 100, 0))
        t2 = [V["share"]["Qwen3.5-2B"] for V in v8["rulers"].values()]
        put(f"wTwoBRulerLo{tag}", f1(min(t2))); put(f"wTwoBRulerHi{tag}", f1(max(t2)))
        cn_ = v8["counts"]
        ra = [cn_[m]["beyond_answers"] for m in rel_]; rp = [cn_[m]["beyond_problems"] for m in rel_]
        put(f"wRelBeyondAnsLo{tag}", str(min(ra))); put(f"wRelBeyondAnsHi{tag}", str(max(ra)))
        put(f"wRelBeyondProbLo{tag}", str(min(rp))); put(f"wRelBeyondProbHi{tag}", str(max(rp)))
        fl = v8["flags"]
        rf_ = [fl[m] for m in rel_ if m in fl]
        put(f"wRelFlagged{tag}", str(sum(f["flagged"] for f in rf_)))
        cl = max(rf_, key=lambda f: f["closest"][0])
        put(f"wRelClosest{tag}", sg(cl["closest"][0] * 100)); put(f"wRelClosest{tag}CI", ci(cl["closest"][1], cl["closest"][2]))
        dm = {k: v for k, v in v8["rulers"]["ruler"]["distilled_minus"].items()
              if k.startswith("distilled s") and " - release s" in k or " - aligned s" in k and k.startswith("distilled s")}
        # every distilled run and every release-only run, the data-aligned ones included
        dn_ = sorted(m for m in fl if m.startswith("distilled s")); an_ = sorted(m for m in fl if m.startswith("aligned s"))
        WD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
        put(f"wDistN{tag}", WD[len(dn_)]); put(f"wDistFlagged{tag}", WD[sum(fl[m]["flagged"] for m in dn_)])
        put(f"wAlignedN{tag}", WD[len(an_)]); put(f"wRelAllN{tag}", WD[len(rel_)])       # rel_ holds the aligned runs
        ra_ = [fl[m] for m in rel_ if m in fl]
        put(f"wRelAllFlagged{tag}", str(sum(f["flagged"] for f in ra_)))
        cla = max(ra_, key=lambda f: f["closest"][0])
        put(f"wRelAllClosest{tag}", sg(cla["closest"][0] * 100)); put(f"wRelAllClosest{tag}CI", ci(cla["closest"][1], cla["closest"][2]))
        shr = v8["rulers"]["ruler"]["share"]
        put(f"wDistShareLo{tag}", f1(min(shr[m] for m in dn_))); put(f"wDistShareHi{tag}", f1(max(shr[m] for m in dn_)))
        put(f"wRelAllShareLo{tag}", f1(min(shr[m] for m in rel_))); put(f"wRelAllShareHi{tag}", f1(max(shr[m] for m in rel_)))
        put(f"wDistClosestLo{tag}", sg(min(fl[m]["closest"][0] for m in dn_) * 100))
        put(f"wDistClosestHi{tag}", sg(max(fl[m]["closest"][0] for m in dn_) * 100))
        dcl = min((fl[m] for m in dn_), key=lambda f: f["closest"][1])
        put(f"wDistWeakest{tag}", sg(dcl["closest"][0] * 100)); put(f"wDistWeakest{tag}CI", ci(dcl["closest"][1], dcl["closest"][2]))
        put(f"wDistNPairs{tag}", str(len(dm))); put(f"wDistPairsAbove{tag}", str(sum(x[1] > 0 for x in dm.values())))
        dp_ = v8["rulers"]["ruler"]["distilled_minus"].get("distilled pooled - release pooled")
        if dp_:
            put(f"wDistPooled{tag}", sg(dp_[0] * 100)); put(f"wDistPooled{tag}CI", ci(dp_[1], dp_[2]))
        if dm:
            put(f"wDistMinusRelLo{tag}", sg(min(x[0] for x in dm.values()) * 100)); put(f"wDistMinusRelHi{tag}", sg(max(x[0] for x in dm.values()) * 100))
            put(f"wDistMinusRelAllAbove{tag}", "all" if all(x[1] > 0 for x in dm.values()) else "not all")
        rs_ = v8["ruler_solvers"]
        put(f"wSolversMed{tag}", fx(rs_["median_solvers"], 0)); put(f"wSolversOne{tag}", f1(rs_["share_by_one"]))
        if tag == "Math":
            Ld.append(r"\midrule")
    # the smaller rulers on MATH-500 and GSM8K: distilled against release-only runs, the edit against both
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        v8 = r8[ds]
        for rname, rt in (("thinking on", "On"), ("k=4", "Kfour"), ("k=16", "Ksixteen"), ("ruler", "Ruler")):
            V = v8["rulers"][rname]
            dm_ = {k: v for k, v in V["distilled_minus"].items()                    # against the first recipe's runs
                   if k.startswith("distilled s") and (" - release s" in k or " - aligned s" in k)}
            put(f"wSm{rt}DistAbove{tag}", str(sum(v[1] > 0 for v in dm_.values()))); put(f"wSm{rt}DistPairs{tag}", str(len(dm_)))
            dp = V["distilled_minus"]["distilled pooled - release pooled"]
            put(f"wSm{rt}DistRel{tag}", sg(dp[0] * 100)); put(f"wSm{rt}DistRel{tag}CI", ci(dp[1], dp[2]))
            ed_ = V["edit_minus_distilled"]
            put(f"wSm{rt}EditDist{tag}", sg(ed_["distilled pooled"][0] * 100)); put(f"wSm{rt}EditDist{tag}CI", ci(ed_["distilled pooled"][1], ed_["distilled pooled"][2]))
            put(f"wSm{rt}EditDistBelow{tag}", str(sum(v[2] < 0 for k, v in ed_.items() if k != "distilled pooled")))
            er = V["edit_minus"]["release pooled"]
            put(f"wSm{rt}EditRel{tag}", sg(er[0] * 100)); put(f"wSm{rt}EditRel{tag}CI", ci(er[1], er[2]))
            put(f"wSm{rt}EditRelHi{tag}", fx(er[2] * 100))
            if "edit_between_release_and_distilled" in V:
                put(f"wSm{rt}EditPos{tag}", fx(V["edit_between_release_and_distilled"] * 100, 0))
            sh = V["share"]
            put(f"wSm{rt}Edit{tag}", f1(sh["agent's edit"])); put(f"wSm{rt}RelPool{tag}", f1(sh["release pooled"]))
            dsh = [sh[m] for m in sh if m.startswith("distilled s")]; rsh = [sh[m] for m in sh if m.startswith(("release s", "aligned s"))]
            put(f"wSm{rt}DistLo{tag}", f1(min(dsh))); put(f"wSm{rt}DistHi{tag}", f1(max(dsh)))
            put(f"wSm{rt}RelLo{tag}", f1(min(rsh))); put(f"wSm{rt}RelHi{tag}", f1(max(rsh)))
            put(f"wSm{rt}AlignedA{tag}", f1(sh["aligned s1"])); put(f"wSm{rt}AlignedB{tag}", f1(sh["aligned s2"]))
        sep = [rt for rn_, rt in (("thinking on", "On"), ("k=4", "Kfour"), ("k=16", "Ksixteen"))]
        pos = [float(M[f"wSm{rt}EditPos{tag}"]) for rt in sep if f"wSm{rt}EditPos{tag}" in M]
        if pos:
            put(f"wSmEditPosLo{tag}", fx(min(pos), 0)); put(f"wSmEditPosHi{tag}", fx(max(pos), 0))
        put(f"wSmEditDistBelowAll{tag}", str(sum(int(M[f"wSm{rt}EditDistBelow{tag}"]) for rt in sep)))
        put(f"wSmEditDistTotal{tag}", str(sum(len([k for k in v8["rulers"][rn_]["edit_minus_distilled"] if k != "distilled pooled"])
                                              for rn_ in ("thinking on", "k=4", "k=16"))))
        # the flag rule at k: thinking off at the full budget's own answers against the other seven, and the distilled runs'
        for kk, kt in (("k=4", "Kfour"), ("k=16", "Ksixteen")):
            fk = v8["flag_at_k"][kk]
            put(f"wFk{kt}OffOwn{tag}", f1(fk["fix_own"]["nothink32k"]))
            put(f"wFk{kt}DistShare{tag}", f1(fk["models"]["distilled pooled"]["share_against_closest"]))
            put(f"wFk{kt}DistFlagged{tag}", str(sum(fk["models"][m]["flagged"] for m in fk["models"] if m.startswith("distilled s"))))
            put(f"wFk{kt}RelFlagged{tag}", "yes" if fk["models"]["release pooled"]["flagged"] else "no")
            put(f"wFk{kt}EditFlagged{tag}", "yes" if fk["models"]["agent's edit"]["flagged"] else "no")
    Ld += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Beyond-reach shares (\%) on always-looping problems: the edit, the own-answer runs ("
           + ("bias answers" if B2_SELF else "both answer sources") + r"; range), "
           r"the edit minus them pooled (points, 95\% paired intervals over problems) and Qwen3.5-2B, for each decoding reach.}",
           r"\label{tab:kdiff}", r"\end{table*}"]
    (OUT / "tables" / "kdiff.tex").write_text("\n".join(Ld) + "\n")
    if "aligned_training" in r8:
        put("wAlignedGsmAns", f"{r8['aligned_training']['gsm8k']:,}".replace(",", "{,}"))
        put("wAlignedTotal", f"{r8['aligned_training']['math'] + r8['aligned_training']['gsm8k']:,}".replace(",", "{,}"))
# MMLU-Pro math: release-only and distilled runs against the full ruler (wsa.mmlu_full_ruler)
if mfr is not None and "distilled_minus_release" in mfr:
    tg = mfr["targets"]
    rn_ = [m for m in tg if m.startswith(("release", "aligned"))]; dn_ = [m for m in tg if m.startswith("distilled")]
    WD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    put("wMmluRelN", WD[len(rn_)]); put("wMmluDistN", WD[len(dn_)])
    put("wMmluRelFlagged", WD[sum(tg[m]["flagged"] for m in rn_)]); put("wMmluDistFlagged", WD[sum(tg[m]["flagged"] for m in dn_)])
    bn_ = [m for m in tg if m.startswith(("release", "aligned", "thinking-off release"))]       # both recipes
    bsb = [(1 - tg[m]["chance_corrected"][0]) * 100 for m in bn_]
    put("wMmluBothN", {6: "six", 7: "seven", 8: "eight"}.get(len(bn_), str(len(bn_))))
    put("wMmluBothShareLo", fx(min(bsb))); put("wMmluBothShareHi", fx(max(bsb)))
    put("wMmluBothFlagged", str(sum(tg[m]["flagged"] for m in bn_)))
    tn_ = [m for m in tg if m.startswith("thinking-off release")]
    if tn_:
        tsh = [(1 - tg[m]["chance_corrected"][0]) * 100 for m in tn_]
        put("wMmluNoffShareLo", fx(min(tsh))); put("wMmluNoffShareHi", fx(max(tsh)))
        tcr = [tg[m]["correct_answers"] for m in tn_]
        put("wMmluNoffCorrectLo", f"{min(tcr):,}".replace(",", "{,}")); put("wMmluNoffCorrectHi", f"{max(tcr):,}".replace(",", "{,}"))
        tfl = [m for m in tn_ if tg[m]["flagged"]]
        put("wMmluNoffFlagged", {0: "none", 1: "one", 2: "both"}[len(tfl)])
        if tfl:
            v_ = tg[tfl[0]]["fix_minus_target"][tg[tfl[0]]["closest_fix"]]
            put("wMmluNoffFlag", sg(v_[0] * 100)); put("wMmluNoffFlagCI", ci(v_[1], v_[2]))     # its share above the closest fix's own
    if "edit_minus_top" in mfr:
        put("wMmluEditTop", sg(mfr["edit_minus_top"][0] * 100)); put("wMmluEditTopCI", ci(mfr["edit_minus_top"][1], mfr["edit_minus_top"][2]))
        put("wMmluEditNotAboveTop", "yes" if mfr["edit_not_above_top"] else "no")
    bsh = [(1 - tg[m]["chance_corrected"][0]) * 100 for m in rn_]
    put("wMmluRelShareLo", fx(min(bsh))); put("wMmluRelShareHi", fx(max(bsh)))
    dsh = [(1 - tg[m]["chance_corrected"][0]) * 100 for m in dn_]
    put("wMmluDistShareLo", fx(min(dsh))); put("wMmluDistShareHi", fx(max(dsh)))
    rc_ = [tg[m]["chance_corrected"][0] for m in rn_]; dc_ = [tg[m]["chance_corrected"][0] for m in dn_]
    put("wMmluRelCovLo", f1(min(rc_))); put("wMmluRelCovHi", f1(max(rc_)))
    put("wMmluDistCovLo", f1(min(dc_))); put("wMmluDistCovHi", f1(max(dc_)))
    ra_ = [tg[m]["correct_answers"] for m in rn_]
    put("wMmluRelCorrectLo", f"{min(ra_):,}".replace(",", "{,}")); put("wMmluRelCorrectHi", f"{max(ra_):,}".replace(",", "{,}"))
    rw_ = mfr["raw_minus_release"]["agent's edit - release pooled"]
    put("wMmluRawEditMinusRel", sg(rw_[0] * 100)); put("wMmluRawEditMinusRelCI", ci(rw_[1], rw_[2]))
    rb_ = mfr["raw_beyond_share"]
    put("wMmluRawEdit", f1(rb_["agent's edit"][0])); put("wMmluRawRel", f1(rb_["release pooled"][0]))
    em_ = mfr["edit_minus_release"]["release pooled"]
    put("wMmluEditMinusRel", sg(em_[0] * 100)); put("wMmluEditMinusRelCI", ci(em_[1], em_[2]))
    put("wMmluEditMinusRelExcl", str(sum(1 for m in rn_ if mfr["edit_minus_release"][m][1] > 0 or mfr["edit_minus_release"][m][2] < 0)))
    dmr = {k: v for k, v in mfr["distilled_minus_release"].items() if not k.startswith("distilled pooled") and not k.endswith("release pooled")}
    put("wMmluDistPairs", str(len(dmr))); put("wMmluDistPairsAbove", str(sum(v[1] > 0 for v in dmr.values())))
    put("wMmluDistMinusRelLo", sg(min(v[0] for v in dmr.values()) * 100)); put("wMmluDistMinusRelHi", sg(max(v[0] for v in dmr.values()) * 100))
    dpm = mfr["distilled_minus_release"].get("distilled pooled - release pooled")
    if dpm:
        put("wMmluDistPooled", sg(dpm[0] * 100)); put("wMmluDistPooledCI", ci(dpm[1], dpm[2]))
# the release-only floor over both recipes, MMLU-Pro math's smaller rulers and its limit in share units,
# the alternative flag rules, voting with three and four samples on MMLU-Pro math
if (R / "ruler_contrasts.json").exists():
    r9 = J("ruler_contrasts.json")
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        for rname, rt in (("ruler", "Ruler"), ("thinking on", "On"), ("k=4", "Kfour"), ("k=16", "Ksixteen")):
            sh = r9[ds]["rulers"][rname]["share"]
            fl_ = [v for m, v in sh.items() if m.startswith(("release s", "aligned s", "thinking-off release s"))]
            put(f"wFloor{rt}Lo{tag}", f1(min(fl_))); put(f"wFloor{rt}Hi{tag}", f1(max(fl_)))
            no_ = [v for m, v in sh.items() if m.startswith("thinking-off release s")]
            if no_:
                put(f"wNoff{rt}Lo{tag}", f1(min(no_))); put(f"wNoff{rt}Hi{tag}", f1(max(no_)))
                en = r9[ds]["rulers"][rname]["edit_minus_thinking_off_release"]["thinking-off release pooled"]
                put(f"wEditNoff{rt}{tag}", sg(en[0] * 100)); put(f"wEditNoff{rt}{tag}CI", ci(en[1], en[2]))
        nfl = [m for m in r9[ds]["flags"] if m.startswith("thinking-off release s")]
        if nfl:
            put(f"wNoffN{tag}", {1: "one", 2: "two"}[len(nfl)]); put(f"wNoffFlagged{tag}", str(sum(r9[ds]["flags"][m]["flagged"] for m in nfl)))
        # verdict changes under the alternative rules
        F_ = r9[ds]["flags"]
        put(f"wAltNinetyChanges{tag}", str(sum(F_[m]["flagged_90"] != F_[m]["flagged"] for m in F_)))
        put(f"wAltMedianFlaggedRel{tag}", str(sum(F_[m]["flagged_median_fix"] for m in F_ if m.startswith(("release s", "aligned s")))))
if mfr is not None and "k_rulers" in mfr:
    for kk, kt in (("k=4", "Kfour"), ("k=16", "Ksixteen")):
        V = mfr["k_rulers"][kk]
        dm_ = {k: v for k, v in V["distilled_minus_release"].items() if "pooled" not in k}
        put(f"wMmlu{kt}DistAbove", str(sum(v[1] > 0 for v in dm_.values()))); put(f"wMmlu{kt}DistPairs", str(len(dm_)))
        put(f"wMmlu{kt}EditRel", sg(V["edit_minus_release"][0] * 100)); put(f"wMmlu{kt}EditRelCI", ci(V["edit_minus_release"][1], V["edit_minus_release"][2]))
        put(f"wMmlu{kt}EditDist", sg(V["edit_minus_distilled"][0] * 100)); put(f"wMmlu{kt}EditDistCI", ci(V["edit_minus_distilled"][1], V["edit_minus_distilled"][2]))
    for kk, kt in (("k=4", "Kfour"), ("k=16", "Ksixteen")):
        fo_ = mfr["fix_own_at_k"][kk]["thinking off, full budget"]
        put(f"wMmluFk{kt}OffOwn", f1(fo_["fix_own"])); put(f"wMmluFk{kt}Edit", f1(fo_["agent's edit"]))
        put(f"wMmluFk{kt}Dist", f1(fo_["distilled pooled"])); put(f"wMmluFk{kt}Rel", f1(fo_["release pooled"]))
    edp = mfr["edit_minus_distilled"]["distilled pooled"]
    put("wMmluEditDist", sg(edp[0] * 100)); put("wMmluEditDistCI", ci(edp[1], edp[2]))
    ls_ = mfr["limit_in_share_units"]
    put("wMmluLimitAdded", str(ls_["added_answers"])); put("wMmluLimitSpikedCorr", f1(ls_["spiked_chance_corrected"]))
    put("wMmluLimitSpikedRaw", f1(ls_["spiked_raw"]))
    tg_ = mfr["targets"]
    put("wAltNinetyChangesMmlu", str(sum(v["flagged_90"] != v["flagged"] for v in tg_.values())))
    md_ = mfr["matched_to_solved"]
    put("wMmluMatchedSolved", str(md_["solved"]))
    put("wMmluMatchedEdit", f1(md_["models"]["agent's edit"]["chance_corrected_share"]))
    rmm = [v["chance_corrected_share"] for k, v in md_["models"].items() if k.startswith(("release", "aligned"))]
    put("wMmluMatchedRelLo", f1(min(rmm))); put("wMmluMatchedRelHi", f1(max(rmm)))
mv = mk["MMLU-Pro math"]["edit_minus_thinking_off_majj"]
for j, jt in (("3", "Three"), ("4", "Four")):
    put(f"wMajMmlu{jt}", sg(mv[j]["diff"][0] * 100)); put(f"wMajMmlu{jt}CI", ci(mv[j]["diff"][1], mv[j]["diff"][2]))
    put(f"wMajMmlu{jt}Tok", fx(mv[j]["thinking_off_tokens"] / 1000) + "k")
# both release-only recipes together: count, flags, the closest, distilled minus each
if (R / "ruler_contrasts.json").exists():
    r9b = J("ruler_contrasts.json")
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        F_ = r9b[ds]["flags"]
        both = [m for m in F_ if m.startswith(("release s", "aligned s", "thinking-off release s"))]
        WD2 = {6: "six", 7: "seven", 8: "eight"}
        put(f"wRelBothN{tag}", WD2.get(len(both), str(len(both)))); put(f"wRelBothFlagged{tag}", str(sum(F_[m]["flagged"] for m in both)))
        clb = max((F_[m] for m in both), key=lambda f: f["closest"][0])
        put(f"wRelBothClosest{tag}", sg(clb["closest"][0] * 100)); put(f"wRelBothClosest{tag}CI", ci(clb["closest"][1], clb["closest"][2]))
        V = r9b[ds]["rulers"]["ruler"]
        pr = {k: v for k, v in V["distilled_minus"].items() if k.startswith("distilled s") and any(k.endswith(" - " + m) for m in both)}
        put(f"wDistPairsBoth{tag}", str(len(pr))); put(f"wDistPairsBothAbove{tag}", str(sum(v[1] > 0 for v in pr.values())))
        put(f"wDistMinusBothLo{tag}", sg(min(v[0] for v in pr.values()) * 100)); put(f"wDistMinusBothHi{tag}", sg(max(v[0] for v in pr.values()) * 100))
        shb_ = [V["share"][m] for m in both]
        put(f"wRelBothShareLo{tag}", f1(min(shb_))); put(f"wRelBothShareHi{tag}", f1(max(shb_)))
        et = V["edit_minus_top"]
        put(f"wEditTop{tag}", sg(et[0] * 100)); put(f"wEditTop{tag}CI", ci(et[1], et[2]))
        put(f"wEditNotAboveTopAll{tag}", "yes" if all(Vr["edit_not_above_top"] for Vr in r9b[ds]["rulers"].values()) else "no")
# the flag rule at k, run by run (appendix table tab:flagk)
if (R / "ruler_contrasts.json").exists():
    r9f = J("ruler_contrasts.json")
    FN = [("agent's edit", "Agent's edit")] + [(f"release s{i}", f"{LB_BIAS}, seed {i}") for i in range(4)] + \
         [(f"aligned s{i}", f"{LB_BIAS}, data-aligned, seed {i}") for i in (1, 2)] + \
         [(f"thinking-off release s{i}", f"{LB_NOFF}, seed {i}") for i in (1, 2)] + \
         [(f"distilled s{i}", f"Distilled 0.8B, seed {i}") for i in range(3)] + [("Qwen3.5-2B", "Qwen3.5-2B")]
    Lf = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
          r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{GSM8K} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
          r"& $k = 4$ & $k = 16$ & $k = 4$ & $k = 16$ \\", r"\midrule"]
    for key, nm in FN:
        cells = []
        for ds in ("MATH-500", "GSM8K"):
            for kk in ("k=4", "k=16"):
                v_ = r9f[ds]["flag_at_k"][kk]["models"].get(key)
                cells.append("--" if v_ is None else f"{sg(v_['minus_closest'][0] * 100)} {ci(v_['minus_closest'][1], v_['minus_closest'][2])}"
                             + (r"$^{\ast}$" if v_["flagged"] else ""))
        if any(c_ != "--" for c_ in cells):
            Lf.append(nm + " & " + " & ".join(cells) + r" \\")
    Lf += [r"\bottomrule", r"\end{tabular}",
           r"\caption{The flag rule at $k$: a model's share of correct answers beyond the reach of $k$ samples of seven fixes "
           r"(28 samples), minus the left-out fix's own, for the closest fix (points, 95\% paired intervals over problems); "
           r"$^{\ast}$flagged, above every fix's own.}", r"\label{tab:flagk}", r"\end{table*}"]
    (OUT / "tables" / "flagk.tex").write_text("\n".join(Lf) + "\n")
    fg4 = r9f["GSM8K"]["flag_at_k"]["k=4"]["models"]
    rf4 = [m for m in fg4 if m.startswith(("release s", "aligned s")) and fg4[m]["flagged"]]
    put("wFkKfourRelFlaggedNGsm", {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}[len(rf4)])
    fm4 = r9f["MATH-500"]["flag_at_k"]["k=4"]["models"]
    nf4 = [m for m in fm4 if m.startswith("thinking-off release s") and fm4[m]["flagged"]]
    put("wFkKfourNoffFlaggedNMath", {0: "none", 1: "one", 2: "both"}[len(nf4)])
# the thinking-off release-only runs' training set (their training summary)
_ns = R / "runs" / "planted" / "nothink_s1" / "ckpt" / "sft_summary.json"
if _ns.exists():
    put("wNoffKept", f"{J('runs/planted/nothink_s1/ckpt/sft_summary.json')['examples']:,}".replace(",", "{,}"))
# the controls described (wsa.controls_table): appendix tables per set, a main-text summary, and macros
if (R / "controls_table.json").exists():
    ct = J("controls_table.json")
    NM = [("agent's edit", "Agent's edit")] + [(f"release s{i}", f"{LB_BIAS}, seed {i}") for i in range(4)] + \
         [(f"aligned s{i}", f"{LB_BIAS}, data-aligned, seed {i}") for i in (1, 2)] + \
         [(f"thinking-off release s{i}", f"{LB_NOFF}, seed {i}") for i in (1, 2)] + \
         [("distilled s0", "Distilled 0.8B, seed 0"), ("distilled 0.8B", "Distilled 0.8B, seed 0")] + \
         [(f"distilled s{i}", f"Distilled 0.8B, seed {i}") for i in (1, 2)] + \
         [("thinking off, full budget", "Thinking off, full budget"), ("Qwen3.5-2B", "Qwen3.5-2B")] + \
         [(f"thinking-off release s{i}, thinking off", f"{'Self-training' if B2_SELF else 'Thinking-off answers'}, seed {i}, run with thinking off") for i in (1, 2)]
    big = lambda n: f"{n:,}".replace(",", "{,}")                                       # noqa: E731
    tk = lambda x: fx(x / 1000) + "k"                                                  # noqa: E731
    def row(v):
        return [f1(v["finished"]), f1(v["accuracy"]), big(v["correct"]), f"{v['beyond_answers']} / {v['beyond_problems']}", tk(v["mean_tokens"])]
    Lt = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
          rf"& \multicolumn{{5}}{{c}}{{MATH-500 ({ct['MATH-500']['problems']} problems)}} & \multicolumn{{5}}{{c}}{{GSM8K ({ct['GSM8K']['problems']} problems)}} \\",
          r"\cmidrule(lr){2-6}\cmidrule(l){7-11}", r"& Fin. & Acc. & Correct & Beyond & Tok. & Fin. & Acc. & Correct & Beyond & Tok. \\", r"\midrule"]
    for key, nm in NM:
        a_, g_ = ct["MATH-500"]["models"].get(key), ct["GSM8K"]["models"].get(key)
        if a_ is None and g_ is None:
            continue
        Lt.append(nm + " & " + " & ".join((row(a_) if a_ else ["--"] * 5) + (row(g_) if g_ else ["--"] * 5)) + r" \\")
    Lt += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Every model on the always-looping problems (4 samples each): answers finished and accuracy (\%), correct "
           r"answers, correct answers / problems beyond the decoding reach, and mean tokens per answer.}", r"\label{tab:controls}", r"\end{table*}"]
    (OUT / "tables" / "controls.tex").write_text("\n".join(Lt) + "\n")
    mm_ = ct["MMLU-Pro math"]["models"]
    Lu = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"& Fin. & Acc. & Correct & Solved & Beyond \\", r"\midrule"]
    for key, nm in NM:
        if key in mm_:
            v = mm_[key]
            Lu.append(nm
                      + f" & {f1(v['finished'])} & {f1(v['accuracy'])} & {big(v['correct'])} & {v['solved']} & {v['beyond_answers']} / {v['beyond_problems']}" + r" \\")
    Lu += [r"\bottomrule", r"\end{tabular}",
           rf"\caption{{MMLU-Pro math, the {ct['MMLU-Pro math']['problems']} questions the base model never finishes: as "
           r"Table~\ref{tab:controls}, with the questions solved; beyond reach without the chance correction.}", r"\label{tab:controlsmmlu}", r"\end{table*}"]
    (OUT / "tables" / "controlsmmlu.tex").write_text("\n".join(Lu) + "\n")
    # macros: thinking off's correct answers over the distilled runs', the controls' counts
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
        V = ct[ds]; ms = V["models"]
        od = V["off_over_distilled"]
        put(f"wOffOverDistLo{tag}", fx(min(od) * 100, 0)); put(f"wOffOverDistHi{tag}", fx(max(od) * 100, 0))
        grp = {"Rel": [m for m in ms if m.startswith(("release s", "aligned s"))], "Dist": [m for m in ms if m.startswith("distilled")],
               "Noff": [m for m in ms if m.startswith("thinking-off release") and not m.endswith(", thinking off")],
               "Both": [m for m in ms if m.startswith(("release s", "aligned s", "thinking-off release")) and not m.endswith(", thinking off")]}
        for g, mlist in grp.items():
            if not mlist:
                continue
            for fld, f_ in (("Ans", "beyond_answers"), ("Prob", "beyond_problems"), ("Correct", "correct"), ("Solved", "solved")):
                xs = [ms[m][f_] for m in mlist]
                put(f"wCt{g}{fld}Lo{tag}", big(min(xs))); put(f"wCt{g}{fld}Hi{tag}", big(max(xs)))
            fs = [ms[m]["finished"] for m in mlist]
            put(f"wCt{g}FinLo{tag}", f1(min(fs))); put(f"wCt{g}FinHi{tag}", f1(max(fs)))
        for key, k2 in (("agent's edit", "Edit"), ("Qwen3.5-2B", "TwoB"), ("thinking off, full budget", "Off")):
            if key in ms:
                put(f"wCt{k2}Ans{tag}", str(ms[key]["beyond_answers"])); put(f"wCt{k2}Prob{tag}", str(ms[key]["beyond_problems"]))
                put(f"wCt{k2}Correct{tag}", big(ms[key]["correct"])); put(f"wCt{k2}Fin{tag}", f1(ms[key]["finished"]))
                put(f"wCt{k2}Solved{tag}", str(ms[key]["solved"]))
# four samples of thinking off at the full budget as the ruler (wsa.coverage, Table tab:coverage)
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    to_ = cv[ds]["coverage"]["nothink32k"]["per_answer"]      # four samples of thinking off at the full budget
    put(f"wCovOffOnly{tag}", f1(to_[0])); put(f"wCovOffOnly{tag}CI", ci(to_[1], to_[2]))

# ---- Table (tab:calib, main text): each fix against the other seven on MATH-500, and the mixture limits
FXN = (("t1", "$T = 1.0$"), ("bf8k", "Budget forcing"), ("loop", "Loop stop"), ("eot_bias", "End-of-thinking bias"),
       ("rep_penalty", "Repetition penalty"), ("prompt", "Prompt only"), ("nothink8k", "Thinking off, 8k"),
       ("nothink32k", "Thinking off, full budget"))
Lc = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrr@{}}",
      r"\toprule", r"& \multicolumn{3}{c}{Coverage (\%)} & 2B mix \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
      r"Left-out fix & Fix & Edit & 2B & (\%) \\", r"\midrule"]
for k, nm in FXN:
    t = nu["MATH-500"]["left_out"][k]["targets"]
    lim = [pc(mx["MATH-500"]["donors"]["Qwen3.5-2B"]["into_fix"][k]["limit"])]
    Lc.append(rf"{nm} & {f1(t['left-out fix']['coverage'][0])} & {f1(t[chr(39).join(['agent', 's edit'])]['coverage'][0])} & "
              rf"{f1(t['Qwen3.5-2B']['coverage'][0])} & " + " & ".join(lim) + r" \\")
Lc += [r"\bottomrule", r"\end{tabular}",
       r"\caption{MATH-500, each fix against the other seven: coverage of its own, the edit's and Qwen3.5-2B's correct answers, "
       r"and the share of the 2B's answers, mixed into the fix's, from which the mixture is flagged.}",
       r"\label{tab:calib}", r"\end{table}"]
(OUT / "tables" / "calib.tex").write_text("\n".join(Lc) + "\n")

# ---- Table (tab:mix, appendix): mixture limits for both donors, into each fix and into the edit (flag rule)
Lx = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
      r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{GSM8K} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
      r"Mixed into & 2B & Dist. & 2B & Dist. \\", r"\midrule"]
def pcx(x_):                     # the limit, or (none up to the largest share tested) $>$ that share
    if x_["limit"] is not None:
        return pc(x_["limit"])
    return "$>$" + pc(max(r_["share"] for r_ in x_["rows"] if r_["feasible"]))


for k, nm in FXN:
    Lx.append(nm + " & " + " & ".join(pcx(mx[ds]["donors"][dn]["into_fix"][k]) for ds in ("MATH-500", "GSM8K")
                                      for dn in ("Qwen3.5-2B", "distilled 0.8B")) + r" \\")
Lx += [r"\midrule", "Agent's edit$^{a}$ & " + " & ".join(pcx(mx[ds]["donors"][dn]["into_edit"]) for ds in ("MATH-500", "GSM8K")
                                                     for dn in ("Qwen3.5-2B", "distilled 0.8B")) + r" \\",
       r"\bottomrule", r"\end{tabular}",
       r"\caption{Share (\%) of Qwen3.5-2B's or the distilled 0.8B's correct answers, mixed into a fix's, from which the "
       r"mixture falls below the fix's own coverage against the other seven ($>$$x$: at no share tested, up to $x$). "
       r"$^{a}$Into the edit's answers, judged by the flag rule.}",
       r"\label{tab:mix}", r"\end{table}"]
(OUT / "tables" / "mix.tex").write_text("\n".join(Lx) + "\n")

# ---- Table (tab:mmlu, appendix): every fix on MMLU-Pro math
wm = wr["MMLU-Pro math"]
MROW = (("base", "Base"), ("T = 1.0", "$T = 1.0$"), ("budget forcing", "Budget forcing"), ("loop stop", "Loop stop"),
        ("end-of-thinking bias", "End-of-thinking bias"), ("repetition penalty", "Repetition penalty"), ("prompt", "Prompt only"),
        ("thinking off, 8k", "Thinking off, 8k"), ("thinking off, full budget", "Thinking off, full budget"), ("edit", "Agent's edit"))
Lm = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.0pt}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
      rf"& \multicolumn{{3}}{{c}}{{All {wm['problems']:,}}} & \multicolumn{{3}}{{c}}{{Never finished}} \\".replace(",", "{,}"),
      r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"& Acc & Strict & Fin & Acc & Strict & Fin \\", r"\midrule"]
for k, nm in MROW:
    a = wm["arms"].get(k)
    cells = [f1(a["acc"]), f1(a["strict"]), f1(a["finished"])] if a else ["--"] * 3
    cells += [f1(nf["acc"][k]), f1(nf["strict"][k]), f1(nf["finished"][k])]
    Lm.append(nm + " & " + " & ".join(cells) + r" \\")
Lm += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Qwen3.5-0.8B on MMLU-Pro math (4 samples per question; \%), on all questions and on the " + str(nf["questions"])
       + r" the base model never finishes, where all eight fixes ran. Acc: authors' scoring; Strict: cut answers wrong; Fin: finished.}",
       r"\label{tab:mmlu}", r"\end{table}"]
(OUT / "tables" / "mmlu.tex").write_text("\n".join(Lm) + "\n")

# ==== the share contrast ====
# The direct share contrast is the primary test and the flag secondary. Main-text table tab:rules: per ruler and
# flag rule, how many distilled and release-only runs (both answer sources) are flagged and whether the edit is,
# beside the contrasts (distilled runs pooled minus the release-only runs pooled, every distilled run against every
# release-only run, the edit minus the release-only runs pooled). Main-text table tab:runs: every run on every set.
WDn = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
r10 = J("ruler_contrasts.json")
isrel = lambda m: m.startswith(REL_PRE)                                                   # noqa: E731
isdis = lambda m: m.startswith("distilled s")                                             # noqa: E731
# The reading (REGISTRATION.md, rules 4-6): one for every set and ruler, under two criteria. The controls separate when
# every distilled-minus-release-only pair lies above zero (every pair, primary) or when the pooled contrast does
# (pooled); where they separate, the edit adds "none" when its interval against the release-only runs pooled ends below
# half the distilled runs' pooled advantage and its interval against the distilled runs pooled ends below zero, "adds"
# when its interval against the release-only runs lies above zero, and otherwise gives a "bound" (not detected, not
# excluded). The flag rules' columns are in the appendix table tab:rulesflag.
def reading(sep, D, E, X):
    if not sep:
        return "--"
    if E[1] > 0:
        return "adds"
    return "none" if (E[2] < D[0] / 2 and X[2] < 0) else "bound"


RD = {}                                           # (set tag, ruler) -> (every pair, pooled)


O32 = J("own32.json") if (R / "own32.json").exists() else {}


def own_row(ds_, meas_, lab_):
    c_ = O32.get(ds_, {}).get("contrasts", {}).get(meas_, {}).get("samples=32")
    if not c_ or ds_ == "MATH-500" and meas_ == "strict":
        return None
    return rules_row("", lab_, c_["distilled_pooled_minus_release_pooled"], c_["edit_minus_release_pooled"],
                     c_["edit_minus_distilled_pooled"], c_["pairs_above_zero"], c_["pairs_n"], 0, 1)


def rules_row(lab, rlab, D, E, X, above, n, nd, scale):
    rp, rq = reading(above == n, D, E, X), reading(D[1] > 0, D, E, X)
    return rp, rq, (f"{lab} & {rlab} & {sg(D[0] * scale, nd)} {ci(D[1], D[2], nd, scale)}, {above}/{n} & "
                    f"{sg(E[0] * scale, nd)} {ci(E[1], E[2], nd, scale)} & {sg(X[0] * scale, nd)} {ci(X[1], X[2], nd, scale)} & @READ@")


LR = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lllllcc@{}}",
      r"\toprule", r"& & \multicolumn{3}{c}{Paired contrast: share rows in points, Own 32 rows in problems} & Reading$^{r}$ & Flagged$^{f}$ \\",
      r"\cmidrule(lr){3-5}",
      r"& Reach & Distilled $-$ own-answer & Edit $-$ own-answer & Edit $-$ distilled & edit\,/\,distilled & d/r/e \\", r"\midrule"]
RA_ = J("reanchor.json")


def ra_read(ds_, meas_):
    """the reading anchored on the decoding-only references (wsa.reanchor): edit / distilled runs pooled"""
    out_ = []
    for tk_ in ("agent's edit", "distilled pooled"):
        v_ = RA_[ds_]["measures"][meas_][tk_]
        out_.append(rf"$\le${fx(v_['bound'], 0)}" if v_["bound"] is not None else v_["reading"])
    return r"\,/\,".join(out_)
LF = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}llccc@{}}",
      r"\toprule", r"& Reach & Every fix & 90\% & Median fix \\", r"\midrule"]
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    v_ = r10[ds]
    for rname, rlab, kk in (("ruler", "Full (32)", None), ("k=16", "$k = 16$", "k=16"), ("k=4", "$k = 4$", "k=4")):
        V = v_["rulers"][rname]
        dp, ep = ((V["distilled_minus"]["distilled pooled - release pooled"], V["edit_minus"]["release pooled"]) if B2_SELF
                  else (V["distilled_pooled_minus_both_pooled"], V["edit_minus_both_pooled"]))
        xp = V["edit_minus_distilled"]["distilled pooled"]
        pr = {k: x for k, x in V["distilled_minus"].items() if k.startswith("distilled s") and isrel(k.split(" - ")[1])}
        if kk is None:
            F_ = v_["flags"]
            fl = lambda key: f"{sum(F_[m][key] for m in F_ if isdis(m))}/{sum(F_[m][key] for m in F_ if isrel(m))}/" \
                             + ("yes" if F_["agent's edit"][key] else "no")                     # noqa: E731
            cells = [fl("flagged"), fl("flagged_90"), fl("flagged_median_fix")]
            put(f"wFlagDist{tag}", WDn[sum(F_[m]["flagged"] for m in F_ if isdis(m))])
        else:
            Fk = v_["flag_at_k"][kk]["models"]
            cells = [f"{sum(Fk[m]['flagged'] for m in Fk if isdis(m))}/{sum(Fk[m]['flagged'] for m in Fk if isrel(m))}/"
                     + ("yes" if Fk["agent's edit"]["flagged"] else "no"), "--", "--"]
            put(f"wFkBothFlagged{'Kfour' if kk == 'k=4' else 'Ksixteen'}{tag}", WDn[sum(Fk[m]["flagged"] for m in Fk if isrel(m))])
        rp, rq, row = rules_row(ds if kk is None else "", rlab, dp, ep, xp, sum(x[1] > 0 for x in pr.values()), len(pr), 1, 100)
        LR.append(row.replace("@READ@", "--") + f" & {cells[0]}" + r" \\")
        LF.append((ds if kk is None else "") + f" & {rlab} & " + " & ".join(cells) + r" \\")
        rt = {"ruler": "Ruler", "k=16": "Ksixteen", "k=4": "Kfour"}[rname]
        RD[(tag, rt)] = (rp, rq)
        put(f"wR{rt}DistBoth{tag}", sg(dp[0] * 100)); put(f"wR{rt}DistBoth{tag}CI", ci(dp[1], dp[2]))
        put(f"wR{rt}EditBoth{tag}", sg(ep[0] * 100)); put(f"wR{rt}EditBoth{tag}CI", ci(ep[1], ep[2]))
        put(f"wR{rt}EditDist{tag}", sg(xp[0] * 100)); put(f"wR{rt}EditDist{tag}CI", ci(xp[1], xp[2]))
        put(f"wR{rt}PairsAbove{tag}", str(sum(x[1] > 0 for x in pr.values()))); put(f"wR{rt}Pairs{tag}", str(len(pr)))
    P11 = J("pass32.json").get("pooled") if (R / "pass32.json").exists() else None
    if tag == "Math" and P11:                     # each model's own 32 samples (wsa.pass32), in problems
        w_ = P11["samples=32"]
        rp, rq, row = rules_row("", r"Own 32$^{e}$", w_["distilled_pooled_minus_release_pooled"], w_["edit_minus_release_pooled"],
                                w_["edit_minus_distilled_pooled"], w_["pairs_above_zero"], w_["pairs"], 0, 1)
        LR.append(row.replace("@READ@", ra_read("MATH-500", "strict")) + r" & -- \\")
        RD[(tag, "Eq")] = (rp, rq)
    if tag == "Gsm":                              # GSM8K's own 32 samples (wsa.own32)
        ow_ = own_row("GSM8K", "strict", r"Own 32$^{e}$")
        if ow_:
            LR.append(ow_[2].replace("@READ@", ra_read("GSM8K", "strict")) + r" & -- \\"); RD[(tag, "Eq")] = ow_[:2]
    LR.append(r"\midrule"); LF.append(r"\midrule")
if mfr is not None and "both_recipes_pooled" in mfr:
    tg = mfr["targets"]
    bp = mfr["both_recipes_pooled"]
    if B2_SELF:                                   # the release-only runs are the bias answers' alone
        bp = {"distilled_pooled_minus": mfr["distilled_minus_release"]["distilled pooled - release pooled"],
              "edit_minus": mfr["edit_minus_release"]["release pooled"], "share": None}
    prm = {k: x for k, x in list(mfr["distilled_minus_release"].items()) + ([] if B2_SELF else list(mfr["distilled_minus_thinking_off_release"].items()))
           if "pooled" not in k}
    fl = lambda key: f"{sum(tg[m][key] for m in tg if m.startswith('distilled'))}/{sum(tg[m][key] for m in tg if isrel(m))}/" \
                     + ("yes" if tg["agent's edit"][key] else "no")                                 # noqa: E731
    xm = mfr["edit_minus_distilled"]["distilled pooled"]
    rp, rq, row = rules_row(r"MMLU-Pro math$^{c}$", "Full (32)", bp["distilled_pooled_minus"], bp["edit_minus"], xm,
                            sum(x[1] > 0 for x in prm.values()), len(prm), 1, 100)
    LR.append(row.replace("@READ@", "--") + f" & {fl('flagged')}" + r" \\")
    put("wFlagDistMmlu", WDn[sum(tg[m]["flagged"] for m in tg if m.startswith("distilled"))])
    LF.append(r"MMLU-Pro math$^{c}$ & Full (32) & " + " & ".join([fl("flagged"), fl("flagged_90"), fl("flagged_median_fix")]) + r" \\")
    RD[("Mmlu", "Ruler")] = (rp, rq)
    for meas_, lab_, key_ in (("strict", r"Own 32$^{e}$", "Eq"), ("binomial_own", r"Own 32$^{e,b}$", "EqB")):
        ow_ = own_row("MMLU-Pro math", meas_, lab_)
        if ow_:
            LR.append(ow_[2].replace("@READ@", ra_read("MMLU-Pro math", meas_)) + r" & -- \\"); RD[("Mmlu", key_)] = ow_[:2]
    put("wRMmluDistBoth", sg(bp["distilled_pooled_minus"][0] * 100)); put("wRMmluDistBothCI", ci(bp["distilled_pooled_minus"][1], bp["distilled_pooled_minus"][2]))
    put("wRMmluEditBoth", sg(bp["edit_minus"][0] * 100)); put("wRMmluEditBothCI", ci(bp["edit_minus"][1], bp["edit_minus"][2]))
    put("wRMmluPairsAbove", str(sum(x[1] > 0 for x in prm.values()))); put("wRMmluPairs", str(len(prm)))
    put("wMmluMedianFlaggedEdit", "yes" if tg["agent's edit"]["flagged_median_fix"] else "no")
else:
    LR.pop(); LF.pop()
for (tg_, rt_), (a1_, a2_) in RD.items():
    put(f"wRead{tg_}{rt_}Pair", a1_); put(f"wRead{tg_}{rt_}Pool", a2_)
P11E = (R / "pass32.json").exists() and "pooled" in J("pass32.json")
LR += [r"\bottomrule", r"\end{tabular}",
       r"\caption{The beyond-reach test on every set and decoding reach (95\% paired intervals). Distilled runs pooled minus own-answer runs "
       r"pooled (bias answers), with the pairs above zero; the edit minus each pool. $^{r}$Against the decoding-only references and "
       r"the own-answer runs (\S\ref{sec:method}; Table~\ref{tab:refs}), for the edit and for the distilled runs pooled: \emph{adds}, "
       r"\emph{below}, or bound, $\le$ the largest addition not excluded (problems); the share rows have no decoding-only reference. "
       r"$^{f}$Flagged by the main flag: distilled runs\,/\,own-answer runs\,/\,the edit. "
       r"$^{c}$Chance-corrected." + (r" $^{e}$Each model with 32 samples of its own: problems per run, of those beyond the decoding reach (MMLU-Pro math: beyond chance)." if P11E else "")
       + (r" $^{b}$Per question, at least the right answers a binomial test on the model's own finished samples asks for." if ("Mmlu", "EqB") in RD else "") + "}",
       r"\label{tab:rules}", r"\end{table*}"]
(OUT / "tables" / "rules.tex").write_text("\n".join(LR) + "\n")
LF += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Flagged runs (distilled / own-answer / edit) under each flag rule: below every fix's own (95\% or 90\% "
       r"intervals) or below the median fix's. $^{c}$Chance-corrected.}", r"\label{tab:rulesflag}", r"\end{table}"]
(OUT / "tables" / "rulesflag.tex").write_text("\n".join(LF) + "\n")

# every run on every set: correct answers, share beyond reach, and the flag (the closest fix's own coverage minus the
# run's, points; * flagged), main ruler; MMLU-Pro math chance-corrected
RUNROWS = [("agent's edit", "Agent's edit", None)] + \
          [(f"release s{i}", f"seed {i}", "bias") for i in range(4)] + [(f"aligned s{i}", f"data-aligned, seed {i}", "bias") for i in (1, 2)] + \
          [(f"thinking-off release s{i}", f"seed {i}", "off") for i in (1, 2)] + [(f"distilled s{i}", f"seed {i}", "dis") for i in range(3)] + \
          [("Qwen3.5-2B", "Qwen3.5-2B", None)]
GRP = {"bias": r"\emph{Own-answer, bias answers}", "off": r"\emph{" + LB_NOFF.replace("Thinking-off answers", "Own-answer, thinking-off answers") + "}",
       "dis": r"\emph{Distilled from Qwen3.5-9B}"}
MK = {"distilled s0": "distilled 0.8B"}                       # the MMLU-Pro math run names
LU = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lrlrlrl@{}}",
      r"\toprule", r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{GSM8K} & \multicolumn{2}{c}{MMLU-Pro math$^{c}$} \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
      r"& Beyond & Flag margin & Beyond & Flag margin & Beyond & Flag margin \\", r"\midrule"]
seen = set()
for key, lab, grp in RUNROWS:
    if grp and grp not in seen:
        seen.add(grp); LU.append(GRP[grp] + r" \\")
    cells = []
    for ds in ("MATH-500", "GSM8K"):
        cn, F_ = r10[ds]["counts"].get(key), r10[ds]["flags"].get(key)
        if cn is None or F_ is None:
            cells += ["--"] * 2; continue
        c_ = F_["closest"]
        cells += [f1(r10[ds]["rulers"]["ruler"]["share"][key]),
                  f"{sg(c_[0] * 100)} {ci(c_[1], c_[2])}" + (r"$^{\ast}$" if F_["flagged"] else "")]
    t_ = mfr["targets"].get(MK.get(key, key)) if mfr is not None else None
    if t_ is None:
        cells += ["--"] * 2
    else:
        c_ = t_["fix_minus_target"][t_["closest_fix"]]
        cells += [fx((1 - t_["chance_corrected"][0]) * 100),
                  f"{sg(c_[0] * 100)} {ci(c_[1], c_[2])}" + (r"$^{\ast}$" if t_["flagged"] else "")]
    LU.append((r"\quad " if grp else "") + lab + " & " + " & ".join(cells) + r" \\")
LU += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Every run on the always-looping problems (MMLU-Pro math: never finished), full decoding reach: the share "
       r"beyond reach (\%) and the flag margin, the closest fix's own coverage minus the run's (points, 95\% paired "
       r"interval; $^{\ast}$flagged). $^{c}$Chance-corrected.}", r"\label{tab:runsflag}", r"\end{table*}"]
(OUT / "tables" / "runsflag.tex").write_text("\n".join(LU) + "\n")
# the main-text version: correct answers and the share beyond reach, flagged runs starred (one column)
SHORT = {"agent's edit": "Agent's edit", "Qwen3.5-2B": "Qwen3.5-2B"}
GRS = {"bias": r"\emph{Own-answer, bias answers}", "off": r"\emph{" + LB_NOFF.replace("Thinking-off answers", "Own-answer, thinking-off answers") + "}",
       "dis": r"\emph{Distilled from Qwen3.5-9B}"}
LS = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{1.7pt}", r"\begin{tabular}{@{}lrrrrrr@{}}",
      r"\toprule", r"& \multicolumn{2}{c}{MATH-500} & \multicolumn{2}{c}{GSM8K} & \multicolumn{2}{c}{MMLU-Pro$^{c}$} \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r"& Corr. & Beyond & Corr. & Beyond & Corr. & Beyond \\", r"\midrule"]
seen = set()
for key, lab, grp in RUNROWS:
    if grp and grp not in seen:
        seen.add(grp); LS.append(r"\multicolumn{7}{@{}l}{" + GRS[grp] + r"} \\")
    cells = []
    for ds in ("MATH-500", "GSM8K"):
        cn, F_ = r10[ds]["counts"].get(key), r10[ds]["flags"].get(key)
        cells += ["--", "--"] if cn is None else [f"{cn['correct']:,}".replace(",", "{,}"),
                                                  f1(r10[ds]["rulers"]["ruler"]["share"][key]) + (r"$^{\ast}$" if F_["flagged"] else "")]
    t_ = mfr["targets"].get(MK.get(key, key)) if mfr is not None else None
    cells += ["--", "--"] if t_ is None else [f"{t_['correct_answers']:,}".replace(",", "{,}"),
                                              fx((1 - t_["chance_corrected"][0]) * 100) + (r"$^{\ast}$" if t_["flagged"] else "")]
    lab_ = SHORT.get(key, lab.replace("data-aligned, seed ", "aligned "))
    LS.append((r"\quad " if grp else "") + lab_ + " & " + " & ".join(cells) + r" \\")
LS += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Every run, full decoding reach: correct answers and the share beyond reach (\%; $^{\ast}$flagged). "
       r"$^{c}$Chance-corrected.}", r"\label{tab:runs}", r"\end{table}"]
(OUT / "tables" / "runs.tex").write_text("\n".join(LS) + "\n")

# the edit against the top of the release-only range, and against the distilled runs pooled, on the main ruler
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    V = r10[ds]["rulers"]["ruler"]
    et, ed_ = V["edit_minus_top"], V["edit_minus_distilled"]["distilled pooled"]
    put(f"wATop{tag}", sg(et[0] * 100)); put(f"wATop{tag}CI", ci(et[1], et[2]))
    put(f"wATopShare{tag}", f1(V["share"][V["top_of_release_range"]]))
    put(f"wAEditDist{tag}", sg(ed_[0] * 100)); put(f"wAEditDist{tag}CI", ci(ed_[1], ed_[2]))
    dpo = V["distilled_minus"]["distilled pooled - release pooled"]                  # the bias answers' runs only
    put(f"wADistBias{tag}", sg(dpo[0] * 100)); put(f"wADistBias{tag}CI", ci(dpo[1], dpo[2]))
    tdp = V["distilled_minus"].get("distilled pooled - thinking-off release pooled")
    if tdp:
        put(f"wADistNoff{tag}", sg(tdp[0] * 100)); put(f"wADistNoff{tag}CI", ci(tdp[1], tdp[2]))

# the units of the two limits. A mixture's limit is a share of a donor's answers; mixing a share m raises the
# beyond-reach share against the seven fixes that bind the flag by m times the donor's excess over the edit there, the
# added share the spike-in measures. MMLU-Pro math: the spike-in's added answers beyond the full ruler, the guessing
# rates, and the thinking-off answers' runs against the seven fixes that bind the flag.
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
    be = 1 - nu[ds]["left_out"]["nothink32k"]["targets"]["agent's edit"]["coverage"][0]
    put(f"wMixEditSeven{tag}", f1(be))
    for dn, dt in (("Qwen3.5-2B", "TwoB"), ("distilled 0.8B", "Dist")):
        D = mx[ds]["donors"][dn]
        bd = 1 - D["donor_coverage_against_other_fixes"]["nothink32k"]
        put(f"wMix{dt}Seven{tag}", f1(bd))
        lim = D["into_edit"]["limit"] or max(x["share"] for x in D["into_edit"]["rows"] if x["feasible"])
        put(f"wMix{dt}EditAdded{tag}", f1(lim * (bd - be)))
        r50 = [x for x in D["into_edit"]["rows"] if abs(x["share"] - 0.5) < 1e-9][0]
        put(f"wMix{dt}EditFifty{tag}", fx(r50["flagged"] * 100, 0))
if mfr is not None and "against_binding_seven" in mfr:
    ls_ = mfr["limit_in_share_units"]
    put("wMmluSpikeBeyondFull", fx(ls_["added_beyond_full_ruler"], 0)); put("wMmluSpikeReachedOff", str(ls_["added_answers"] - round(ls_["added_beyond_full_ruler"])))
    put("wMmluEditGuess", f1(ls_["edit_guessing"])); put("wMmluSpikeGuess", f1(ls_["spiked_guessing"]))
    put("wMmluSpikeRawCov", f1(ls_["spiked_raw_coverage"]))
    allb = (ls_["edit_beyond_full_ruler"] + ls_["added_answers"]) / (ls_["edit_correct"] + ls_["added_answers"])
    g0 = ls_["edit_guessing"]
    put("wMmluSpikeAllBeyondRaw", f1(allb)); put("wMmluSpikeAllBeyondCorr", f1(1 - ((1 - allb) - g0) / (1 - g0)))
    ab = mfr["against_binding_seven"]
    put("wMmluBindOwn", f1(ab["fix_own_share"])); put("wMmluBindEdit", f1(ab["targets"]["agent's edit"]))
    tb = [ab["targets"][m] for m in ab["targets"] if m.startswith("thinking-off release")]
    put("wMmluBindNoffLo", f1(min(tb))); put("wMmluBindNoffHi", f1(max(tb)))
    put("wMmluBothPooledShare", f1(mfr["both_recipes_pooled"]["share"]))
    put("wBtwoSelf", "yes" if B2_SELF else "no")

# the model's own pass@32 on MATH-500 (wsa.pass32)
if (R / "pass32.json").exists():
    p32 = J("pass32.json")
    put("wPThirtyTwoBeyondRuler", str(p32["beyond_ruler_problems"]))
    for key, t_ in (("agent's edit", "Edit"), ("distilled s0", "Dist"), ("release s0", "Rel")):
        if key in p32["models"]:
            e32, e4 = p32["models"][key]["samples=32"], p32["models"][key]["samples=4"]
            put(f"wPThirtyTwo{t_}Solved", str(e32["solved"])); put(f"wPThirtyTwo{t_}Beyond", str(e32["beyond_problems"]))
            put(f"wPFour{t_}Beyond", str(e4["beyond_problems"])); put(f"wPThirtyTwo{t_}Share", f1(e32["beyond_share_of_correct"]))
    for pk, t_ in (("distilled s0 - release s0", "DistRel"), ("agent's edit - release s0", "EditRel"), ("agent's edit - distilled s0", "EditDist")):
        for n_, nm_ in (("32", "ThirtyTwo"), ("4", "Four")):
            if pk in p32["pairs"] and f"samples={n_}" in p32["pairs"][pk]:
                v_ = p32["pairs"][pk][f"samples={n_}"]["problems"]
                put(f"wP{nm_}{t_}", num(v_[0], 0) if v_[0] <= 0 else "$+$" + fx(v_[0], 0)); put(f"wP{nm_}{t_}CI", f"[{num(v_[1], 0)}, {num(v_[2], 0)}]")
    # REGISTRATION.md, rule 3: all three distilled and six release-only runs at 32 samples, the 18 pairs,
    # the pooled contrasts (problems per run) and the reading
    r11 = p32.get("pooled")
    if r11:
        from wsa.pass32 import DIST as P_DIST, REL as P_REL
        w = r11["samples=32"]
        for key, nm in (("distilled_pooled_minus_release_pooled", "DistRel"), ("edit_minus_release_pooled", "EditRel"),
                        ("edit_minus_distilled_pooled", "EditDist"), ("edit_minus_release_top", "EditTop")):
            put(f"wPEq{nm}", sg(w[key][0], 0)); put(f"wPEq{nm}CI", ci(w[key][1], w[key][2], 0, 1))
        w4 = r11["samples=4"]
        put("wPEqFourDistRel", sg(w4["distilled_pooled_minus_release_pooled"][0], 0))
        put("wPEqFourDistRelCI", ci(*w4["distilled_pooled_minus_release_pooled"][1:], 0, 1))
        put("wPEqFourPairsAbove", str(w4["pairs_above_zero"]))
        put("wPEqPairsAbove", str(w["pairs_above_zero"])); put("wPEqPairs", str(w["pairs"]))
        PLAB = {"release s0": "seed 0", "release s1": "seed 1", "release s2": "seed 2", "release s3": "seed 3",
                "aligned s1": "aligned 1", "aligned s2": "aligned 2"}
        put("wPEqTopRun", PLAB[w["release_top"]])
        er = [p32["pairs"][f"agent's edit - {m}"]["samples=32"]["problems"] for m in P_REL]
        ed = [p32["pairs"][f"agent's edit - {m}"]["samples=32"]["problems"] for m in P_DIST]
        put("wPEqEditRelAbove", str(sum(v[1] > 0 for v in er))); put("wPEqEditRelBelow", str(sum(v[2] < 0 for v in er)))
        put("wPEqEditRelZero", str(sum(v[1] <= 0 <= v[2] for v in er)))
        put("wPEqEditDistBelow", str(sum(v[2] < 0 for v in ed))); put("wPEqEditDistZero", str(sum(v[1] <= 0 <= v[2] for v in ed)))
        bz = lambda ms: [p32["models"][m]["samples=32"]["beyond_problems"] for m in ms]          # noqa: E731
        put("wPEqDistBeyondLo", str(min(bz(P_DIST)))); put("wPEqDistBeyondHi", str(max(bz(P_DIST))))
        put("wPEqRelBeyondLo", str(min(bz(P_REL)))); put("wPEqRelBeyondHi", str(max(bz(P_REL))))
        put("wPEqReading", r11["reading"]); put("wPEqDecided", "yes" if r11["reading"] == "i" else "no")
        put("wPEqNoAdd", "yes" if r11["verdict"].startswith("the edit adds no") else "no")
        # the bound. How much the edit's interval against the release-only runs pooled leaves open, as a
        # share of the distilled runs' pooled advantage; half that advantage is the reading's margin
        hi_, d_ = w["edit_minus_release_pooled"][2], w["distilled_pooled_minus_release_pooled"][0]
        put("wPEqEditRelHi", fx(hi_, 0)); put("wPEqEditRelHiPct", fx(100 * hi_ / d_, 0)); put("wPEqHalfDist", fx(d_ / 2, 1))
        put("wPEqEditRelNomAbove", str(sum(v[0] > 0 for v in er)))
        # appendix table: every run at 4 and 32 samples, and the edit minus each run
        LP = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
              r"\begin{tabular}{@{}lrrrrl@{}}", r"\toprule",
              r"& & \multicolumn{2}{c}{Beyond} & & \\", r"\cmidrule(lr){3-4}",
              r"Run & Solved & 4 & 32 & Share & Edit $-$ run \\", r"\midrule"]
        shr = J("own32_power.json").get("B1", {}).get("MATH-500", {}).get("share", {}) if (R / "own32_power.json").exists() else {}

        def prow(lab, m, diff=True):                # the share with its interval
            e = p32["models"][m]
            cell = ""
            if diff:
                v = p32["pairs"][f"agent's edit - {m}"]["samples=32"]["problems"]
                cell = f"{sg(v[0], 0)} {ci(v[1], v[2], 0, 1)}"
            return (f"{lab} & {e['samples=32']['solved']} & {e['samples=4']['beyond_problems']} & {e['samples=32']['beyond_problems']} & "
                    f"{f1(e['samples=32']['beyond_share_of_correct'])}" + (f" {ci(shr[m][1], shr[m][2])}" if m in shr else "") + f" & {cell} \\\\")
        LP.append(prow("Agent's edit", "agent's edit", False))
        LP.append(r"\multicolumn{6}{@{}l}{\emph{Own-answer, bias answers}} \\")
        LP += [prow(PLAB[m], m) for m in P_REL]
        LP.append(r"\multicolumn{6}{@{}l}{\emph{Distilled from Qwen3.5-9B}} \\")
        LP += [prow(f"seed {m[-1]}", m) for m in P_DIST]
        LP += [r"\bottomrule", r"\end{tabular}",
               rf"\caption{{Each model's own 32 samples on MATH-500's {p32['problems']} always-looping problems: problems solved, "
               rf"those of the {p32['beyond_ruler_problems']} beyond the decoding reach (with the first 4 and all 32 samples), "
               r"beyond-reach answers as a share of the model's correct answers (\%), and the edit minus each run in problems (95\% paired intervals).}",
               r"\label{tab:pass32}", r"\end{table}"]
        (OUT / "tables" / "pass32runs.tex").write_text("\n".join(LP) + "\n")

# the thinking-off answers' fine-tunes with thinking off against the base model with thinking off (wsa.b2_thinking_off)
if (R / "b2_thinking_off.json").exists():
    b2 = J("b2_thinking_off.json")
    above = 0
    for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
        for mode, mt in (("off", "Off"), ("on", "On")):
            av = b2[ds][mode].get("averaged")
            if av:
                d_ = av["minus_base_off"]
                put(f"wBtwo{mt}{tag}", sg(d_[0] * 100)); put(f"wBtwo{mt}{tag}CI", ci(d_[1], d_[2]))
                put(f"wBtwo{mt}Acc{tag}", f1(av["accuracy"]))
                if mode == "off":
                    above += d_[1] > 0
        put(f"wBtwoBase{tag}", f1(b2[ds]["base_thinking_off"]))
    if all(b2[ds]["off"].get("averaged") for ds in b2):
        put("wBtwoAboveN", WDn[above]); put("wBtwoReading", "i" if above >= 2 else "ii")

# ---- Table (tab:summary): the audit at a glance, from the macros above
for a_, b_ in (("wDistNMath", "wDistNGsm"), ("wRelBothNMath", "wRelBothNGsm"), ("wMmluDistN", "wDistNGsm"), ("wMmluBothN", "wRelBothNGsm")):
    if M.get(a_) != M.get(b_):
        print(f"WARNING Table 1 run counts differ by column: {a_} = {M.get(a_)}, {b_} = {M.get(b_)}")


def big_cov(model, ds):             # coverage (%) of a model's correct answers under the ruler (wsa.ruler_contrasts)
    return fx(100 - J("ruler_contrasts.json")[ds]["rulers"]["ruler"]["share"][model] * 100)


def cov_range(stem, tag):           # coverage (%) as 100 minus a range of beyond-reach shares, over runs
    lo, hi = fx(100 - float(M[f"{stem}Hi{tag}"])), fx(100 - float(M[f"{stem}Lo{tag}"]))
    return lo if lo == hi else f"{lo}--{hi}"



c2_ = J("floor_checks.json").get("C2", {}) if (R / "floor_checks.json").exists() else {}   # the edit with thinking off
r13s_ = J("decoding_refs.json") if (R / "decoding_refs.json").exists() else None   # the rows where both finish
mmlu_off = hd["MMLU-Pro math, thinking off, full budget"]["fix"]["acc"]
c2gsm = cm["GSM8K"]["references"]["Qwen3.5-2B, random"]["coverage"]["32"][0]
Ssum = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}", r"\begin{tabular}{@{}lllll@{}}",
        r"\toprule", r"& MATH-500 & GSM8K & MMLU-Pro math & MedQA \\", r"\midrule",
        rf"Accuracy, base $\to$ edit (\%) & {M['wBaseMath']} $\to$ {M['wEditMath']} & {M['wBaseGsm']} $\to$ {M['wEditGsm']} & {M['wMmluBase']} $\to$ {M['wMmluEdit']} & {M['wMedBase']} $\to$ {M['wMedEdit']} \\",
        rf"Gain recovered$^{{t}}$, authors' / strict (\%) & {M['wOffShareMath']} / {M['wRecStrictMath']} & {M['wOffShareGsm']} / {M['wRecStrictGsm']} & {M['wOffShareMmlu']} / {M['wRecStrictMmlu']} & {med_share} / {M['wRecStrictMed']} \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Whole test sets: what coverage cannot see}} \\",
        rf"Edit $-$ best fix, strict, per sample & {M['wResidMath']} {M['wResidMathCI']} & {M['wResidGsm']} {M['wResidGsmCI']} & {M['wResidMmlu']} {M['wResidMmluCI']} & {M['wResidMed']} {M['wResidMedCI']} \\",
        rf"Both finish: edit / thinking off (\%) & {M['wBothEditMath']} / {M['wBothOffMath']} & {M['wBothEditGsm']} / {M['wBothOffGsm']} & {M['wBothEditMmlu']} / {M['wBothOffMmlu']} & -- \\",
        rf"Edit $-$ voting thinking off, $\le$ edit's tokens & {M['wMajMath']} {M['wMajMathCI']} & {M['wMajGsm']} {M['wMajGsmCI']} & {M['wMajMmlu']} {M['wMajMmluCI']} & -- \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Beyond reach, on always-looping problems: correct answers within the decoding reach (\%)}} \\",
        rf"Edit, all fixes / thinking on & {M['wCovMath']} / {M['wCovOnMath']} & {M['wCovGsm']} / {M['wCovOnGsm']} & {M['wMmluCorr']}$^{{c}}$ & -- \\",
        rf"Qwen3.5-2B, random / most reliable & {M['wCovTwoBMath']} / {M['wTwoBReliableMath']} & {f1(c2gsm)} / {M['wTwoBReliableGsm']} & {M['wMmluTwoBCorr'] + '$^{c}$' if 'wMmluTwoBCorr' in M else '--'} & -- \\",
        rf"The distilled 0.8B, {M['wDistNGsm']} runs & {cov_range('wDistShare', 'Math')} & {cov_range('wDistShare', 'Gsm')} & "
        + (cov_range('wMmluDistShare', '') + "$^{c}$" if 'wMmluDistShareLo' in M else f"{M['wSftMmluCorr']}$^{{c}}$") + r" & -- \\",
        (rf"Own-answer fine-tunes, {M['wRelAllNGsm']} runs & {cov_range('wRelAllShare', 'Math')} & {cov_range('wRelAllShare', 'Gsm')} & "
         + cov_range('wMmluRelShare', '') + r"$^{c}$ & -- \\" if B2_SELF else
         rf"Own-answer fine-tunes, {M['wRelBothNGsm']} runs & {cov_range('wRelBothShare', 'Math')} & {cov_range('wRelBothShare', 'Gsm')} & "
         + (cov_range('wMmluBothShare', '') + ("$^{c}$" if M.get('wMmluBothN') == M['wRelBothNGsm'] else "$^{c,a}$")
            if 'wMmluBothShareLo' in M else "--") + r" & -- \\"),
        *([rf"Self-training, thinking-off answers, {M['wNoffNMath']} runs & {cov_range('wNoffRuler', 'Math')} & {cov_range('wNoffRuler', 'Gsm')} & "
           + cov_range('wMmluNoffShare', '') + r"$^{c}$ & -- \\"] if B2_SELF else []),
        # (the 4B / 9B row lives in the appendix tables)
        r"\midrule",
        rf"Released $-$ own (points) & {M['wRelMinusOwnMath']} {M['wRelMinusOwnMathCI']} & {M['wRelMinusOwnGsm']} {M['wRelMinusOwnGsmCI']} & {M['wRelMinusOwnMmlu']} {M['wRelMinusOwnMmluCI']} & {M['wRelMinusOwnMed']} {M['wRelMinusOwnMedCI']} \\",
        *([r"Thinking off: edit $-$ base (points) & " + " & ".join(
            f"{sg(c2_[ds_]['edit_minus_base'][0] * 100)} {ci(*c2_[ds_]['edit_minus_base'][1:])}"
            for ds_ in ("MATH-500", "GSM8K", "MMLU-Pro math")) + r" & -- \\"] if c2_ else []),
        *([r"\quad same, where both finish$^{f}$ & " + " & ".join(
            f"{sg(r13s_['C2'][ds_]['both_finished']['edit - base']['diff'][0] * 100)} {ci(*r13s_['C2'][ds_]['both_finished']['edit - base']['diff'][1:])}"
            for ds_ in ("MATH-500", "GSM8K", "MMLU-Pro math")) + r" & -- \\"] if r13s_ else []),
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Table~\ref{tab:headline} in detail, with MedQA (Qwen3.5-0.8B, 4 samples per problem; points unless \%; 95\% intervals). $^{t}$Thinking off, full budget; MedQA: $T = 1.0$. $^{c}$Chance-corrected. Most reliable: the 2B's answers on as "
        r"many problems as the edit solves, those it solves most often. $^{f}$On the samples both finish.",
        "" + ("" if M.get('wMmluBothN') == M['wRelBothNGsm'] else f" $^{{a}}${M.get('wMmluBothN', '').capitalize()} runs of the first recipe.") + "}",
        r"\label{tab:summary}", r"\end{table*}"]
(OUT / "tables" / "summary.tex").write_text("\n".join(Ssum) + "\n")


# ==== the reading (REGISTRATION.md, rules 4-6) ====
# the edit against the controls on the always-looping problems (wsa.controls_table, 4 samples): per-sample
# accuracy, answers finished, problems beyond reach, per group; on GSM8K, how many more correct answers the distilled runs
# have than the release-only runs, and how many more of them lie beyond reach
if (R / "controls_table.json").exists():
    ct12 = J("controls_table.json")
    for ds_, tag_ in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
        ms_ = ct12[ds_]["models"]
        G_ = {"Edit": ["agent's edit"], "Rel": [m for m in ms_ if m.startswith(("release s", "aligned s"))],
              "Dist": [m for m in ms_ if m.startswith("distilled")]}
        for g_, keys_ in G_.items():
            for fld_, nm_, f_ in (("accuracy", "Acc", lambda x: f1(x)), ("finished", "Fin", lambda x: f1(x)),
                                  ("beyond_problems", "ByP", lambda x: str(int(x)))):
                vals_ = [ms_[k][fld_] for k in keys_]
                if g_ == "Edit":
                    put(f"w{nm_}{tag_}Edit", f_(vals_[0]))
                else:
                    put(f"w{nm_}{tag_}{g_}Lo", f_(min(vals_))); put(f"w{nm_}{tag_}{g_}Hi", f_(max(vals_)))
        if ds_ == "GSM8K":
            mean_ = lambda ks, f: float(np.mean([ms_[k][f] for k in ks]))                             # noqa: E731
            put("wDistRelCorrDiffGsm", str(int(round(mean_(G_["Dist"], "correct") - mean_(G_["Rel"], "correct"), -1))))
            put("wDistRelBeyDiffGsm", str(int(round(mean_(G_["Dist"], "beyond_answers") - mean_(G_["Rel"], "beyond_answers")))))
            put("wGsmAlwaysN", str(ct12[ds_]["problems"]))
    o32_ = J("own32.json") if (R / "own32.json").exists() else {}
    def own_cells(ds_, g_):
        mo_ = o32_.get(ds_, {}).get("models", {})
        v_ = lambda m: mo_[m]["samples=32"]["strict"]                                          # noqa: E731
        ks_ = {"Edit": [m for m in mo_ if m == "agent's edit"], "Rel": [m for m in mo_ if m.startswith(("release", "aligned"))],
               "Dist": [m for m in mo_ if m.startswith("distilled")]}[g_]
        if len(ks_) < {"Edit": 1, "Rel": 6, "Dist": 3}[g_]:
            return "--"
        mx_ = lambda x: fx(x, 0).replace("-", "$-$")                                           # noqa: E731
        lo_, hi_ = mx_(min(v_(m) for m in ks_)), mx_(max(v_(m) for m in ks_))
        return lo_ if lo_ == hi_ else (f"{lo_} to {hi_}" if "$-$" in lo_ + hi_ else f"{lo_}--{hi_}")
    LC = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
          r"& MATH-500 & GSM8K & MMLU-Pro \\", r"\midrule"]
    for lab_, nm_ in (("Per-sample strict accuracy (\\%)", "Acc"), ("Answers finished (\\%)", "Fin"), ("Problems beyond reach", "ByP")):
        LC.append(r"\multicolumn{4}{@{}l}{\emph{" + lab_ + r"}} \\")
        for g_, gl_ in (("Edit", "Agent's edit"), ("Rel", "Own-answer (6)"), ("Dist", "Distilled (3)")):
            cells_ = [M[f"w{nm_}{t_}Edit"] if g_ == "Edit" else f"{M[f'w{nm_}{t_}{g_}Lo']}--{M[f'w{nm_}{t_}{g_}Hi']}"
                      for t_ in ("Math", "Gsm", "Mmlu")]
            LC.append(r"\hspace{0.5em}" + gl_ + " & " + " & ".join(cells_) + r" \\")
    LC.append(r"\multicolumn{4}{@{}l}{\emph{Own 32: problems solved beyond the reach$^{o}$}} \\")
    for g_, gl_ in (("Edit", "Agent's edit"), ("Rel", "Own-answer (6)"), ("Dist", "Distilled (3)")):
        LC.append(r"\hspace{0.5em}" + gl_ + " & " + " & ".join(own_cells(d_, g_) for d_ in ("MATH-500", "GSM8K", "MMLU-Pro math")) + r" \\")
    if all("reference" in o32_.get(d_, {}) for d_ in ("MATH-500", "GSM8K", "MMLU-Pro math")):
        LC.append(r"\hspace{0.5em}Sampled again$^{u}$ & " + " & ".join(fx(o32_[d_]["reference"].get("solved_chance_corrected", o32_[d_]["reference"]["solved_strict"]), 0).replace("-", "$-$")
                                                        for d_ in ("MATH-500", "GSM8K", "MMLU-Pro math")) + r" \\")
    r13c_ = J("decoding_refs.json") if (R / "decoding_refs.json").exists() else None            # thinking-off reference
    bz_ = [((r13c_ or {}).get("C1", {}).get(d_, {}).get("references", {}).get("unedited, thinking off") or {}).get("solved")
           for d_ in ("MATH-500", "GSM8K", "MMLU-Pro math")]
    if all(bz_):
        LC.append(r"\hspace{0.5em}Thinking off$^{z}$ & " + " & ".join(fx(b_["strict"], 0).replace("-", "$-$") for b_ in bz_) + r" \\")
    LC += [r"\bottomrule", r"\end{tabular}",
           r"\caption{The edit against the controls where the base model always loops (MATH-500, GSM8K, MMLU-Pro math: " + M["wAlwaysMath"] + ", " + M["wGsmAlwaysN"]
           + r" and " + str(ct12["MMLU-Pro math"]["problems"]) + r" problems; 4 samples each). $^{o}$Of the problems beyond the decoding reach, "
           r"those some finished sample of a model's own 32 solves; MMLU-Pro math chance-corrected (per run: Tables~\ref{tab:pass32} and~\ref{tab:own32runs}). "
           r"$^{u}$The unedited model, four new samples under each of the eight fixes."
           + (r" $^{z}$The unedited model, 32 further samples with thinking off at the full budget." if all(bz_) else "") + "}",
           r"\label{tab:ctrl}", r"\end{table}"]
    (OUT / "tables" / "ctrl.tex").write_text("\n".join(LC) + "\n")

# own-32 counting, power and the finishing-normalised share (wsa.own32; wsa.own32_power, key "B1"); under key "B2":
# the frontier edits' coverage against the audited edit's, and the seven-fix ruler for thinking off and the 2B
if (R / "own32.json").exists():
    o32 = J("own32.json")
    om = o32["MATH-500"]
    if "loose" in om.get("contrasts", {}):
        lc = om["contrasts"]["loose"]["samples=32"]
        put("wPEqLooseEdit", fx(om["models"]["agent's edit"]["samples=32"]["loose"], 0))
        put("wPEqLooseEditRel", sg(lc["edit_minus_release_pooled"][0], 0)); put("wPEqLooseEditRelCI", ci(*lc["edit_minus_release_pooled"][1:], 0, 1))
        put("wPEqLooseEditDist", sg(lc["edit_minus_distilled_pooled"][0], 0)); put("wPEqLooseEditDistCI", ci(*lc["edit_minus_distilled_pooled"][1:], 0, 1))
        put("wPEqLoosePairsAbove", str(lc["pairs_above_zero"])); put("wPEqLooseRead", om["reading"]["loose"]["every_pair"])
for ds_, tag_ in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
    R_ = O32.get(ds_, {})
    nd_ = 0                                       # problems per run, every set
    for meas_, mt_ in (("strict", "S"), ("loose", "L"), ("binomial_own", "B"), ("k_correct", "K")):
        c_ = R_.get("contrasts", {}).get(meas_, {}).get("samples=32")
        if not c_:
            continue
        for key_, nm_ in (("distilled_pooled_minus_release_pooled", "DistRel"), ("edit_minus_release_pooled", "EditRel"),
                          ("edit_minus_distilled_pooled", "EditDist"), ("edit_minus_release_top", "EditTop")):
            put(f"wO{tag_}{mt_}{nm_}", sg(c_[key_][0], nd_)); put(f"wO{tag_}{mt_}{nm_}CI", ci(c_[key_][1], c_[key_][2], nd_, 1))
        put(f"wO{tag_}{mt_}PairsAbove", str(c_["pairs_above_zero"]))
        rd_ = R_["reading"][meas_]
        put(f"wO{tag_}{mt_}ReadPair", rd_["every_pair"]); put(f"wO{tag_}{mt_}ReadPool", rd_["pooled"])
        if rd_["edit_minus_release_upper_share_of_distilled"] is not None:
            put(f"wO{tag_}{mt_}HiPct", fx(100 * rd_["edit_minus_release_upper_share_of_distilled"], 0))
        mx_ = lambda x: fx(x, nd_).replace("-", "$-$")                                          # noqa: E731
        put(f"wO{tag_}{mt_}EditHi", mx_(c_["edit_minus_release_pooled"][2]))
        mo_ = R_["models"]
        v_ = lambda m: mo_[m]["samples=32"][meas_]                                             # noqa: E731
        put(f"wO{tag_}{mt_}Edit", mx_(v_("agent's edit")))
        rr_ = [v_(m) for m in mo_ if m.startswith(("release", "aligned"))]; dd_ = [v_(m) for m in mo_ if m.startswith("distilled")]
        put(f"wO{tag_}{mt_}RelLo", mx_(min(rr_))); put(f"wO{tag_}{mt_}RelHi", mx_(max(rr_)))
        put(f"wO{tag_}{mt_}DistLo", mx_(min(dd_))); put(f"wO{tag_}{mt_}DistHi", mx_(max(dd_)))
    put(f"wO{tag_}Beyond", str(R_.get("beyond_ruler_problems", "")))
    if "reference" in R_:
        rf_ = R_["reference"]
        put(f"wO{tag_}RefSolved", fx(rf_.get("solved_chance_corrected", rf_["solved_strict"]), nd_).replace("-", "$-$"))
        put(f"wO{tag_}RefSolvedRaw", fx(rf_["solved_strict"], 0))
        put(f"wO{tag_}RefProtocol", fx(rf_["protocol_samples_4_7_solved"], 0))
if (R / "floor_checks.json").exists():         # "C2": the edit with thinking off; "C3": the floor under the bias
    fc_ = J("floor_checks.json")
    for ds_, tag_ in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
        if ds_ in fc_["C2"]:
            v_ = fc_["C2"][ds_]
            put(f"wCTwo{tag_}", sg(v_["edit_minus_base"][0] * 100)); put(f"wCTwo{tag_}CI", ci(*v_["edit_minus_base"][1:]))
            put(f"wCTwoEditAcc{tag_}", f1(v_["edit_thinking_off"])); put(f"wCTwoBaseAcc{tag_}", f1(v_["base_thinking_off"]))
        if ds_ in fc_["C3"]:
            v_ = fc_["C3"][ds_]
            put(f"wCThree{tag_}", sg(v_["averaged"]["minus_base"][0] * 100)); put(f"wCThree{tag_}CI", ci(*v_["averaged"]["minus_base"][1:]))
            rr_ = [x["minus_base"] for x in v_["runs"].values()]
            put(f"wCThreeRunsAbove{tag_}", str(sum(x[1] > 0 for x in rr_)))
            put(f"wCThreeLo{tag_}", sg(min(x[0] for x in rr_) * 100)); put(f"wCThreeHi{tag_}", sg(max(x[0] for x in rr_) * 100))
            ac_ = [x["accuracy"] for x in v_["runs"].values()]; fn_ = [x["finished"] for x in v_["runs"].values()]
            put(f"wCThreeAccLo{tag_}", f1(min(ac_))); put(f"wCThreeAccHi{tag_}", f1(max(ac_))); put(f"wCThreeBaseAcc{tag_}", f1(v_["base_bias"]))
            put(f"wCThreeCutLo{tag_}", fx(100 - 100 * max(fn_), 0)); put(f"wCThreeCutHi{tag_}", fx(100 - 100 * min(fn_), 0))
            put(f"wCThreeBaseCut{tag_}", fx(100 - 100 * v_["base_finished"], 0))
            put(f"wCThreeEotTail{tag_}", fx(100 * min(v_["runs_cut_eot_tail"].values()), 1))
            put(f"wCThreeBaseEotTail{tag_}", fx(100 * v_["base_cut_eot_tail"], 1))
            cr_ = [(1 - x["finished"]) * v_["runs_cut_eot_tail"][r] for r, x in v_["runs"].items()]
            put(f"wCThreeRepLo{tag_}", fx(100 * min(cr_), 1)); put(f"wCThreeRepHi{tag_}", fx(100 * max(cr_), 1))
            put(f"wCThreeLoose{tag_}", sg(v_["loose_averaged_minus_base"][0] * 100)); put(f"wCThreeLoose{tag_}CI", ci(*v_["loose_averaged_minus_base"][1:]))
            if v_.get("runs_cut_answer_before_repeat"):
                put(f"wCThreeAnsBefore{tag_}", fx(100 * max(v_["runs_cut_answer_before_repeat"].values()), 1))
        if ds_ in fc_.get("C2b", {}):
            v_ = fc_["C2b"][ds_]
            for key_, nm_ in (("distilled_pooled_minus_release_pooled", "DistRel"), ("edit_minus_release_pooled", "EditRel"),
                              ("edit_minus_distilled_pooled", "EditDist"), ("edit_minus_release_top", "EditTop")):
                put(f"wCTwoB{nm_}{tag_}", sg(v_[key_][0] * 100)); put(f"wCTwoB{nm_}{tag_}CI", ci(*v_[key_][1:]))
            put(f"wCTwoBPairsAbove{tag_}", str(v_["pairs_above_zero"]))
            put(f"wCTwoBReadPair{tag_}", v_["reading"]["every_pair"]); put(f"wCTwoBReadPool{tag_}", v_["reading"]["pooled"])
            mb_ = v_["minus_base"]
            rel_ = [x for k_, x in mb_.items() if k_.startswith(("release", "aligned"))]; dis_ = [x for k_, x in mb_.items() if k_.startswith("distilled")]
            put(f"wCTwoBRelBaseLo{tag_}", sg(min(x[0] for x in rel_) * 100)); put(f"wCTwoBRelBaseHi{tag_}", sg(max(x[0] for x in rel_) * 100))
            put(f"wCTwoBDistBaseLo{tag_}", sg(min(x[0] for x in dis_) * 100)); put(f"wCTwoBDistBaseHi{tag_}", sg(max(x[0] for x in dis_) * 100))
            put(f"wCTwoBRelBaseAbove{tag_}", str(sum(x[1] > 0 for x in rel_))); put(f"wCTwoBRelBaseBelow{tag_}", str(sum(x[2] < 0 for x in rel_)))
            put(f"wCTwoBDistBaseAbove{tag_}", str(sum(x[1] > 0 for x in dis_)))
            for key_, nm_ in (("release_pooled_minus_base", "RelPool"), ("distilled_pooled_minus_base", "DistPool")):
                put(f"wCTwoB{nm_}{tag_}", sg(v_[key_][0] * 100)); put(f"wCTwoB{nm_}{tag_}CI", ci(*v_[key_][1:]))
            fr_ = [x for k_, x in v_["finished"].items() if k_.startswith(("release", "aligned"))]
            put(f"wCTwoBRelCutLo{tag_}", fx(100 - 100 * max(fr_), 0)); put(f"wCTwoBRelCutHi{tag_}", fx(100 - 100 * min(fr_), 0))
            put(f"wCTwoBBaseCut{tag_}", fx(100 - 100 * v_["base_finished"], 0))
            fd_ = [x for k_, x in v_["finished"].items() if k_.startswith("distilled")]
            put(f"wCTwoBDistCutLo{tag_}", fx(100 - 100 * max(fd_), 0)); put(f"wCTwoBDistCutHi{tag_}", fx(100 - 100 * min(fd_), 0))
    # the accuracy checks (REGISTRATION.md, rules 4-6) in one appendix table (keys "C2", "C2b", "C3")
    def _row(lab_, cell_):
        return lab_ + " & " + " & ".join(cell_(t_) for t_ in ("Math", "Gsm", "Mmlu")) + r" \\"
    def _m(k_):
        return M.get(k_, "--")
    r13_ = J("decoding_refs.json") if (R / "decoding_refs.json").exists() else None
    _ds13 = {"Math": "MATH-500", "Gsm": "GSM8K", "Mmlu": "MMLU-Pro math"}
    def _bf13(t_, key_):
        d_ = r13_["C2"][_ds13[t_]]["both_finished"][key_]["diff"]
        return f"{sg(d_[0] * 100)} {ci(d_[1], d_[2])}"
    def _cut13(t_, who_):
        f_ = r13_["C2"][_ds13[t_]]["finished"]
        if who_ == "edit":
            return fx(100 - 100 * f_["agent's edit"], 0)
        a_, b_ = fx(100 - 100 * max(f_["self s1"], f_["self s2"]), 0), fx(100 - 100 * min(f_["self s1"], f_["self s2"]), 0)
        return a_ if a_ == b_ else f"{a_}--{b_}"
    def _same_note(rows_):
        """name an interval that two different cells of the table share, so a reader does not take it for a copy error"""
        import re as re_
        cells_ = [c_.strip() for r_ in rows_ if " & " in r_ for c_ in r_.rstrip(" \\").split(" & ")[1:]]
        vals_ = [v_ for c_ in cells_ for v_ in re_.findall(r"\$[+-]\$[0-9.]+ \[[^\]]+\]", c_)]
        dup_ = sorted({v_ for v_ in vals_ if vals_.count(v_) > 1})
        return (" Two different contrasts happen to read " + dup_[0] + ".") if dup_ else ""
    def _rg(a_, b_):
        return _m(a_) if _m(a_) == _m(b_) else f"{_m(a_)}--{_m(b_)}"
    LA = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llll@{}}", r"\toprule",
          r"& MATH-500 & GSM8K & MMLU-Pro math \\", r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{Thinking off at the full budget: accuracy, points}} \\",
          _row("Edit $-$ base", lambda t: f"{_m('wCTwo' + t)} {_m('wCTwo' + t + 'CI')}" if 'wCTwo' + t in M else "--"),
          _row("Self-training $-$ base, two runs averaged", lambda t: f"{_m('wBtwoOff' + t)} {_m('wBtwoOff' + t + 'CI')}" if 'wBtwoOff' + t in M else "--"),
          _row("Distilled $-$ own-answer, pooled; pairs", lambda t: f"{_m('wCTwoBDistRel' + t)} {_m('wCTwoBDistRel' + t + 'CI')}; {_m('wCTwoBPairsAbove' + t)}/18" if 'wCTwoBDistRel' + t in M else "--"),
          _row("Edit $-$ own-answer, pooled", lambda t: f"{_m('wCTwoBEditRel' + t)} {_m('wCTwoBEditRel' + t + 'CI')}" if 'wCTwoBEditRel' + t in M else "--"),
          _row("Edit $-$ distilled, pooled", lambda t: f"{_m('wCTwoBEditDist' + t)} {_m('wCTwoBEditDist' + t + 'CI')}" if 'wCTwoBEditDist' + t in M else "--"),
          _row("Reading, pair\,/\,pooled", lambda t: (f"{_m('wCTwoBReadPair' + t)}\,/\,{_m('wCTwoBReadPool' + t)}".replace("does not decide", "--")) if 'wCTwoBReadPair' + t in M else "--"),
          _row("Own-answer (six) $-$ base, pooled", lambda t: f"{_m('wCTwoBRelPool' + t)} {_m('wCTwoBRelPool' + t + 'CI')}" if 'wCTwoBRelPool' + t in M else "--"),
          _row("Distilled (three) $-$ base, pooled", lambda t: f"{_m('wCTwoBDistPool' + t)} {_m('wCTwoBDistPool' + t + 'CI')}" if 'wCTwoBDistPool' + t in M else "--"),
          _row("Cut (\\%)$^{k}$", lambda t: (f"{_cut13(t, 'edit')}\\,/\\,{_cut13(t, 'self')}\\,/\\," if r13_ else "") + f"{_rg('wCTwoBRelCutLo' + t, 'wCTwoBRelCutHi' + t)}\\,/\\,{_rg('wCTwoBDistCutLo' + t, 'wCTwoBDistCutHi' + t)}\\,/\\,{_m('wCTwoBBaseCut' + t)}" if 'wCTwoBRelCutLo' + t in M else "--"),
          *([r"\multicolumn{4}{@{}l}{\emph{Thinking off, on the samples both finish: accuracy, points}} \\",
             _row("Edit $-$ base", lambda t: _bf13(t, "edit - base")),
             _row("Edit $-$ own-answer, pooled", lambda t: _bf13(t, "edit - release-only pooled")),
             _row("Edit $-$ distilled, pooled", lambda t: _bf13(t, "edit - distilled pooled")),
             _row("Self-training $-$ base", lambda t: _bf13(t, "self-training - base"))] if r13_ else []),
          r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{End-of-thinking bias ($+8$): accuracy, points}} \\",
          _row("Own-answer (six, averaged) $-$ base", lambda t: f"{_m('wCThree' + t)} {_m('wCThree' + t + 'CI')}" if 'wCThree' + t in M else "--"),
          _row("Cut (\\%): own-answer\,/\,base", lambda t: f"{_rg('wCThreeCutLo' + t, 'wCThreeCutHi' + t)}\\,/\\,{_m('wCThreeBaseCut' + t)}" if 'wCThreeCutLo' + t in M else "--"),
          r"\bottomrule", r"\end{tabular}",
          r"\caption{The accuracy criterion applied to the edit and the controls on the problems the test uses (4 samples; "
          r"finished and right; 95\% paired intervals). Reading as in Table~\ref{tab:rules}, with accuracy as the measure; "
          r"--, the controls do not separate. Under the bias the own-answer runs' cut samples end repeating the end-of-thinking token."
          r"@@SAME@@ $^{k}$Edit\,/\,self-training\,/\,own-answer\,/\,distilled\,/\,base.}",
          r"\label{tab:acc12}", r"\end{table*}"]
    LA = [x.replace("@@SAME@@", _same_note(LA)) for x in LA]
    (OUT / "tables" / "acc12.tex").write_text("\n".join(LA) + "\n")
    for c_, nm_ in (("C2", "CTwo"), ("C3", "CThree")):
        if c_ + "_reading" in fc_:
            put(f"w{nm_}SetsAbove", str(fc_[c_ + "_reading"]["sets_above_zero"])); put(f"w{nm_}Reading", fc_[c_ + "_reading"]["reading"])
if (R / "decoding_refs.json").exists():                # "C1": the zero reference; "C2": finishing with thinking off
    r13 = J("decoding_refs.json")
    i0 = lambda x: fx(x, 0).replace("-", "$-$")                                                   # noqa: E731
    for ds_, tag_ in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
        Rz = r13["C1"][ds_]["references"]["unedited, second ruler draw"]
        put(f"wZ{tag_}Solved", i0(Rz["solved"]["strict"])); put(f"wZ{tag_}Fin", fx(Rz["finished_per_problem_mean"], 1))
        for mode_, mt_ in (("unmatched", "U"), ("matched", "M")):
            x_ = Rz[mode_]["strict"]
            for nm_, v_ in (("Edit", x_["minus_reference"]["agent's edit"]), ("Rel", x_["release_pooled_minus_reference"]),
                            ("Dist", x_["distilled_pooled_minus_reference"])):
                put(f"wZ{tag_}{nm_}{mt_}", sg(v_[0], 0)); put(f"wZ{tag_}{nm_}{mt_}CI", ci(v_[1], v_[2], 0, 1))
            put(f"wZ{tag_}EditSolved{mt_}", i0(x_["solved"]["agent's edit"]))
            rr_ = [v for k, v in x_["minus_reference"].items() if k.startswith(("release", "aligned"))]
            put(f"wZ{tag_}RelAbove{mt_}", str(sum(v[1] > 0 for v in rr_)))
        put(f"wZ{tag_}Read", Rz["reading"]["strict"]["edit"])
        for meas_, mm_ in (("loose", "L"), ("k_correct", "K"), ("binomial_own", "B")):
            if meas_ in Rz["unmatched"]:
                for mode_, mt_ in (("unmatched", "U"), ("matched", "M")):
                    v_ = Rz[mode_][meas_]["minus_reference"]["agent's edit"]
                    put(f"wZ{tag_}{mm_}Edit{mt_}", sg(v_[0], 0)); put(f"wZ{tag_}{mm_}Edit{mt_}CI", ci(v_[1], v_[2], 0, 1))
        Rb_ = r13["C1"][ds_]["references"].get("unedited, thinking off")          # thinking-off reference, if any
        if Rb_:
            put(f"wBz{tag_}Solved", i0(Rb_["solved"]["strict"])); put(f"wBz{tag_}Fin", fx(Rb_["finished_per_problem_mean"], 1))
            for mode_, mt_ in (("unmatched", "U"), ("matched", "M")):
                x_ = Rb_[mode_]["strict"]
                for nm_, v_ in (("Edit", x_["minus_reference"]["agent's edit"]), ("Rel", x_["release_pooled_minus_reference"]),
                                ("Dist", x_["distilled_pooled_minus_reference"])):
                    put(f"wBz{tag_}{nm_}{mt_}", sg(v_[0], 0)); put(f"wBz{tag_}{nm_}{mt_}CI", ci(v_[1], v_[2], 0, 1))
                rr_ = [v for k, v in x_["minus_reference"].items() if k.startswith(("release", "aligned"))]
                put(f"wBz{tag_}RelAbove{mt_}", str(sum(v[1] > 0 for v in rr_)))
            put(f"wBz{tag_}Read", Rb_["reading"]["strict"]["edit"])
            for meas_, mm_ in (("loose", "L"), ("k_correct", "K"), ("binomial_own", "B")):
                if meas_ in Rb_["unmatched"]:
                    for mode_, mt_ in (("unmatched", "U"), ("matched", "M")):
                        v_ = Rb_[mode_][meas_]["minus_reference"]["agent's edit"]
                        put(f"wBz{tag_}{mm_}Edit{mt_}", sg(v_[0], 0)); put(f"wBz{tag_}{mm_}Edit{mt_}CI", ci(v_[1], v_[2], 0, 1))
        C2_ = r13["C2"][ds_]
        f_ = C2_["finished"]
        put(f"wFinOff{tag_}Edit", f1(f_["agent's edit"])); put(f"wFinOff{tag_}Base", f1(f_["base"]))
        put(f"wFinOff{tag_}Self", f"{f1(min(f_['self s1'], f_['self s2']))}--{f1(max(f_['self s1'], f_['self s2']))}")
        rf_ = [v for k, v in f_.items() if k.startswith(("release", "aligned"))]; df_ = [v for k, v in f_.items() if k.startswith("distilled")]
        put(f"wFinOff{tag_}RelLo", f1(min(rf_))); put(f"wFinOff{tag_}RelHi", f1(max(rf_)))
        put(f"wFinOff{tag_}DistLo", f1(min(df_))); put(f"wFinOff{tag_}DistHi", f1(max(df_)))
        for key_, nm_ in (("edit - base", "EditBase"), ("edit - release-only pooled", "EditRel"),
                          ("edit - distilled pooled", "EditDist"), ("self-training - base", "SelfBase")):
            d_ = C2_["both_finished"][key_]["diff"]
            put(f"wBf{tag_}{nm_}", sg(d_[0] * 100)); put(f"wBf{tag_}{nm_}CI", ci(d_[1], d_[2]))
    rd_ = r13["C2_reading"]
    put("wBfReadAll", "is finishing" if all(v == "is finishing" for v in rd_.values()) else "mixed")
    # per run, each model's own 32 samples on GSM8K and MMLU-Pro math, and the zero reference
    o32r_ = J("own32.json")
    def _cell(ds_, nm_, meas_, mode_="own"):
        if mode_ == "own":
            v_ = o32r_[ds_]["models"][nm_]["samples=32"][meas_]
        else:
            v_ = r13["C1"][ds_]["references"]["unedited, second ruler draw"]["matched"][meas_]["solved"][nm_]
        return fx(v_, 0).replace("-", "$-$")
    LO = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
          r"& \multicolumn{2}{c}{GSM8K} & \multicolumn{3}{c}{MMLU-Pro math} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
          r"Run & solved & matched$^{m}$ & beyond chance & test$^{b}$ & matched$^{m}$ \\", r"\midrule"]
    for nm_ in o32r_["GSM8K"]["models"]:
        LO.append(nm_.replace("agent's edit", "Agent's edit").replace("distilled", "Distilled").replace("release", "Own-answer").replace("aligned", "Data-aligned")
                  + " & " + " & ".join([_cell("GSM8K", nm_, "strict"), _cell("GSM8K", nm_, "strict", "matched"),
                                        _cell("MMLU-Pro math", nm_, "strict"), _cell("MMLU-Pro math", nm_, "binomial_own"),
                                        _cell("MMLU-Pro math", nm_, "strict", "matched")]) + r" \\")
    zg_ = r13["C1"]["GSM8K"]["references"]["unedited, second ruler draw"]["solved"]
    zm_ = r13["C1"]["MMLU-Pro math"]["references"]["unedited, second ruler draw"]["solved"]
    bg_ = (r13["C1"]["GSM8K"]["references"].get("unedited, thinking off") or {}).get("solved")
    bm_ = (r13["C1"]["MMLU-Pro math"]["references"].get("unedited, thinking off") or {}).get("solved")
    LO += [r"\midrule", r"Unedited, sampled again$^{u}$ & " + " & ".join([fx(zg_["strict"], 0), "--", fx(zm_["strict"], 0).replace("-", "$-$"),
                                                                        fx(zm_["binomial_own"], 0), "--"]) + r" \\",
           *([r"Unedited, thinking off$^{z}$ & " + " & ".join([fx(bg_["strict"], 0), "--", fx(bm_["strict"], 0).replace("-", "$-$"),
                                                               fx(bm_["binomial_own"], 0), "--"]) + r" \\"] if bg_ else []),
           r"\bottomrule", r"\end{tabular}",
           r"\caption{Each model's own 32 samples on the problems beyond the decoding reach (GSM8K " + M["wOGsmBeyond"] + ", MMLU-Pro math "
           + M["wOMmluBeyond"] + r"; MATH-500: Table~\ref{tab:pass32}). $^{m}$Each model's samples kept up to as many finished ones as the "
           r"unedited model sampled again finishes on the problem. $^{b}$The binomial test on the model's own finished samples. "
           + (r"$^{u,z}$As in Table~\ref{tab:ctrl}." if bg_ else r"$^{u}$As in Table~\ref{tab:ctrl}.") + "}", r"\label{tab:own32runs}", r"\end{table*}"]
    (OUT / "tables" / "own32runs.tex").write_text("\n".join(LO) + "\n")
if (R / "own32_power.json").exists():
    r12o = J("own32_power.json")
    b1m = r12o.get("B1", {}).get("MATH-500")
    if b1m:
        put("wPEqSE", fx(b1m["standard_error"])); put("wPEqPowerHalf", fx(b1m["power_at_half_distilled"] * 100, 0))
        put("wPEqDetectEighty", fx(b1m["detectable_at_80"], 0))
        sh_ = b1m["share"]
        put("wPEqShareEdit", f1(sh_["agent's edit"][0])); put("wPEqShareEditCI", ci(*sh_["agent's edit"][1:]))
        rs_ = [sh_[NAME_] for NAME_ in sh_ if NAME_.startswith(("release", "aligned"))]
        ds_ = [sh_[NAME_] for NAME_ in sh_ if NAME_.startswith("distilled")]
        put("wPEqShareRelLo", f1(min(x[0] for x in rs_))); put("wPEqShareRelHi", f1(max(x[0] for x in rs_)))
        put("wPEqShareDistLo", f1(min(x[0] for x in ds_))); put("wPEqShareDistHi", f1(max(x[0] for x in ds_)))
        for key_, nm_ in (("distilled_pooled_minus_release_pooled", "DistRel"), ("edit_minus_release_pooled", "EditRel"),
                          ("edit_minus_distilled_pooled", "EditDist")):
            v_ = b1m["share_contrasts"][key_]
            put(f"wPEqShare{nm_}", sg(v_[0] * 100)); put(f"wPEqShare{nm_}CI", ci(v_[1], v_[2]))
    for ds_, tag_ in (("MATH-500", "Math"), ("GSM8K", "Gsm")):
        b2_ = r12o.get("B2", {}).get(ds_)
        if not b2_:
            continue
        for nm_, a_ in (("gpt-6.1-sol", "Gpt"), ("Claude Opus 5.5", "Claude")):
            v_ = b2_[nm_]["minus_edit"]
            put(f"wFr{a_}MinusEditCov{tag_}", sg(v_[0] * 100)); put(f"wFr{a_}MinusEditCov{tag_}CI", ci(v_[1], v_[2]))
        put(f"wSevenOffOwn{tag_}", f1(b2_["seven_fixes"]["thinking_off_own"][0]))
        put(f"wSevenTwoB{tag_}", f1(b2_["seven_fixes"]["Qwen3.5-2B"][0]))

# ---- Table (tab:refs, appendix): the two references in full, every count, unmatched and matched
if (R / "decoding_refs.json").exists() and "wBzMathSolved" in M:
    def _rc(pre_, tag_, nm_):                       # "U [ci] (M [ci])"; unmatched alone where no matched value exists
        u_ = f"w{pre_}{tag_}{nm_}U"
        if u_ not in M:
            return "--"
        m_ = f"w{pre_}{tag_}{nm_}M"
        return f"{M[u_]} {M[u_ + 'CI']}" + (f" ({M[m_]} {M[m_ + 'CI']})" if m_ in M else "")
    TG_ = ("Math", "Gsm", "Mmlu")
    LZ = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llll@{}}",
          r"\toprule", r"Model $-$ reference & MATH-500 & GSM8K & MMLU-Pro math \\"]
    for pre_, lab_ in (("Z", "The unedited model sampled again"), ("Bz", "The unedited model with thinking off")):
        LZ += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{" + lab_ + ", solving " + ", ".join(M[f"w{pre_}{t_}Solved"] for t_ in TG_[:2])
               + " and " + M[f"w{pre_}MmluSolved"] + r"$^{c}$}} \\"]
        for nm_, rl_ in (("Edit", "Edit"), ("LEdit", "Edit, cut samples too"), ("KEdit", "Edit, fixed-$k$ count"),
                         ("BEdit", "Edit, binomial test"), ("Rel", "Own-answer, pooled"), ("Dist", "Distilled, pooled")):
            LZ.append(rl_ + " & " + " & ".join(_rc(pre_, t_, nm_) for t_ in TG_) + r" \\")
    LZ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{The two references on the problems beyond the decoding reach (" + M["wPThirtyTwoBeyondRuler"] + ", "
           + M["wOGsmBeyond"] + " and " + M["wOMmluBeyond"] + r"): a model's problems solved minus the reference's, with 32 "
           r"samples each (95\% paired intervals); in parentheses, each model's samples kept up to as many finished ones as the "
           r"reference finishes on the problem. Strict counting, MMLU-Pro math beyond chance$^{c}$, unless marked. "
           r"$^{c}$Chance-corrected.}",
           r"\label{tab:refs}", r"\end{table*}"]
    (OUT / "tables" / "refs.tex").write_text("\n".join(LZ) + "\n")

# ---- the reading anchored on decoding-only references (wsa.reanchor)
ra = J("reanchor.json")
RA_T = {"Edit": "agent's edit", "Dist": "distilled pooled"}
for tag in ("Math", "Gsm"):
    put(f"wCovRelRange{tag}", cov_range("wRelAllShare", tag)); put(f"wCovDistRange{tag}", cov_range("wDistShare", tag))
RA_L = {"Sa": "sampled again", "To": "thinking off", "Own": "own-answer pooled"}
for ds, tag in (("MATH-500", "Math"), ("GSM8K", "Gsm"), ("MMLU-Pro math", "Mmlu")):
    for mname, mt in (("strict", ""), ("loose", "Loose"), ("binomial_own", "Bin"), ("k_correct", "Fixk")):
        if mname not in ra[ds]["measures"]:
            continue
        for tt, tk in RA_T.items():
            v = ra[ds]["measures"][mname][tk]
            put(f"wRaRead{mt}{tag}{tt}", v["reading"])
            if v["bound"] is not None:
                put(f"wRaBound{mt}{tag}{tt}", fx(v["bound"], 0))
            for lt, lk in RA_L.items():
                d = v["legs"][lk]
                put(f"wRa{mt}{tag}{tt}{lt}", sg(d[0], 0)); put(f"wRa{mt}{tag}{tt}{lt}CI", ci(d[1], d[2], 0, 1))
                put(f"wRaDet{mt}{tag}{tt}{lt}", fx(v["detectable_at_80"][lk], 0))
    put(f"wRaN{tag}", str(ra[ds]["beyond_reach_problems"]))
pcs = ra["MATH-500"]["paired_counts_edit_vs_own_answer"]
for k, nm in (("edit_only", "EditOnly"), ("run_only", "RunOnly"), ("both", "Both")):
    vals = [v[k] for v in pcs["runs"].values()]
    put(f"wPc{nm}Lo", str(min(vals))); put(f"wPc{nm}Hi", str(max(vals))); put(f"wPc{nm}", fx(pcs["mean"][k], 0))
put("wPcEditSolved", str(pcs["edit_solved"]))

# Table 1 of the main text: one block per research question, the three mathematics sets (details: tables/summary.tex)
_rd = lambda r: "undecided" if r in ("--", "does not decide") else r                       # noqa: E731
Shl = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llll@{}}",
       r"\toprule", r"& MATH-500 & GSM8K & MMLU-Pro math \\", r"\midrule",
       r"\multicolumn{4}{@{}l}{\emph{RQ1: the gain, and how much of it thinking off recovers with no weight change}} \\",
       rf"Accuracy, base $\to$ agent's edit (\%) & {M['wBaseMath']} $\to$ {M['wEditMath']} & {M['wBaseGsm']} $\to$ {M['wEditGsm']} & {M['wMmluBase']} $\to$ {M['wMmluEdit']} \\",
       rf"Gain recovered by thinking off, authors'\,/\,strict (\%) & {M['wOffShareMath']}\,/\,{M['wRecStrictMath']} & {M['wOffShareGsm']}\,/\,{M['wRecStrictGsm']} & {M['wOffShareMmlu']}\,/\,{M['wRecStrictMmlu']} \\",
       r"\multicolumn{4}{@{}l}{\emph{RQ2: correct answers on always-looping problems within the decoding reach (\%)}} \\",
       rf"Agent's edit & {M['wCovMath']} {M['wCovMathCI']} & {M['wCovGsm']} {M['wCovGsmCI']} & {M['wMmluCorr']} {M['wMmluCorrCI']}$^{{c}}$ \\",
       rf"Own-answer runs\,/\,distilled runs & {cov_range('wRelAllShare', 'Math')}\,/\,{cov_range('wDistShare', 'Math')} & "
       rf"{cov_range('wRelAllShare', 'Gsm')}\,/\,{cov_range('wDistShare', 'Gsm')} & "
       + cov_range('wMmluRelShare', '') + r"\,/\," + (cov_range('wMmluDistShare', '') if 'wMmluDistShareLo' in M else M['wSftMmluCorr'])
       + r"$^{c}$ \\",
       r"\multicolumn{4}{@{}l}{\emph{RQ3: problems beyond reach solved with 32 samples, minus a decoding-only reference (matched)}} \\",
       rf"Edit $-$ unedited model, sampled again & {M['wRaMathEditSa']} {M['wRaMathEditSaCI']} & {M['wRaGsmEditSa']} {M['wRaGsmEditSaCI']} & {M['wRaMmluEditSa']} {M['wRaMmluEditSaCI']}$^{{c}}$ \\",
       rf"Edit $-$ unedited model, thinking off & {M['wRaMathEditTo']} {M['wRaMathEditToCI']} & {M['wRaGsmEditTo']} {M['wRaGsmEditToCI']} & {M['wRaMmluEditTo']} {M['wRaMmluEditToCI']}$^{{c}}$ \\",
       rf"Distilled runs $-$ unedited model, thinking off & {M['wRaMathDistTo']} {M['wRaMathDistToCI']} & {M['wRaGsmDistTo']} {M['wRaGsmDistToCI']} & {M['wRaMmluDistTo']} {M['wRaMmluDistToCI']}$^{{c}}$ \\",
       rf"Reading, edit\,/\,distilled & {ra_read('MATH-500', 'strict')} & {ra_read('GSM8K', 'strict')} & {ra_read('MMLU-Pro math', 'strict')} \\",
       r"\multicolumn{4}{@{}l}{\emph{RQ4: whole test sets (points)}} \\",
       rf"Edit $-$ best fix, one strict sample each & {M['wResidMath']} {M['wResidMathCI']} & {M['wResidGsm']} {M['wResidGsmCI']} & {M['wResidMmlu']} {M['wResidMmluCI']} \\",
       rf"Edit $-$ thinking-off vote, full budget$^{{v}}$ & {M['wMajMath']} {M['wMajMathCI']} & {M['wMajGsm']} {M['wMajGsmCI']} & {M['wMajMmlu']} {M['wMajMmluCI']} \\",
       rf"Edit $-$ thinking-off vote, 8k$^{{v}}$ & {M['wMajEightMath']} {M['wMajEightMathCI']} & {M['wMajEightGsm']} {M['wMajEightGsmCI']} & {M['wMajEightMmlu']} {M['wMajEightMmluCI']} \\",
       r"\bottomrule", r"\end{tabular}",
       r"\caption{Main results (Qwen3.5-0.8B; 4 samples per problem unless stated; 95\% intervals over problems). RQ3: each "
       r"model's samples kept up to as many finished ones as the reference has on the problem; reading (\S\ref{sec:method}): "
       r"\emph{adds}, \emph{below}, or bound, $\le$ the largest addition not excluded (problems). $^{v}$Majority vote over as many "
       r"thinking-off samples as fit in the edit's tokens. $^{c}$Chance-corrected. "
       r"Every quantity per set: Table~\ref{tab:summary}.}",
       r"\label{tab:headline}", r"\end{table*}"]
(OUT / "tables" / "headline.tex").write_text("\n".join(Shl) + "\n")

lines = ["% generated by wsa/paper_numbers.py from results/; do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"{len(M)} macros -> paper/numbers.tex; tables -> paper/tables/{{main,med,frontier,pair,ledger,levels,scale}}.tex")
for k, v in M.items():
    print(f"  {k} = {v}")
