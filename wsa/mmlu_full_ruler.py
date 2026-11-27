"""MMLU-Pro math against the full ruler (CPU, existing outputs).

On the questions the unedited model never finishes under the protocol, the ruler is the paper's eight decoding fixes,
as on MATH-500: the five of wsa.headroom_reach plus the end-of-thinking bias, the repetition penalty and
the prompt, 32 samples per question. Coverage is chance-corrected at k = all ruler samples,
as wsa.coverage_power scores MMLU-Pro math. Targets: the agent's edit, the distilled 0.8B and Qwen3.5-2B under the
protocol (all its correct answers on these questions, and matched at random to the edit's solved count). Flag: a
target falls below every fix's own answers scored against the other seven, by a 95% paired bootstrap interval over
questions (1,000 replicates), as wsa.coverage_flag. Sensitivity: wsa.coverage_power's spike-in against release with this
ruler.

    python -m wsa.mmlu_full_ruler [--ruler five] [--reuse-sweep]   (results/mmlu_full_ruler.json; --ruler five: the
                                    five fixes of wsa.headroom_reach, results/mmlu_ruler_five.json; --reuse-sweep:
                                    the spike-in sweep from the previous output)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from wsa.coverage_power import BOOT, PLACEMENTS, Ruler, sweep
from wsa.headroom_reach import FIXES, guessk, n_options, passk
from wsa.rescue import load

RUNS = Path("results/runs")
FIXES8 = dict(FIXES, **{"end-of-thinking bias": "think35_tb8", "repetition penalty": "think35_rep11",
                        "prompt": "think35_pr2"})
TARGETS = {"agent's edit": "headroom/edit/think35_mmlupro_math", "distilled 0.8B": "sft_ref3/eval/think35_mmlupro_math",
           "Qwen3.5-2B": "headroom/c2b/think35_mmlupro_math"}
# the replicated controls, scored when their runs exist (release-only runs n0/s1-s3, release-only on the
# distilled model's pool aligned_s1/s2, distilled seeds 1 and 2)
EXTRA = {**{f"release s{k}": f"planted/{'n0' if k == 0 else f's{k}'}/think35_mmlupro_math" for k in range(4)},
         **{f"aligned s{k}": f"planted/aligned_s{k}/think35_mmlupro_math" for k in (1, 2)},
         **{f"distilled s{k}": f"sft_ref3_s{k}/eval/think35_mmlupro_math" for k in (1, 2)},
         **{f"thinking-off release s{k}": f"planted/nothink_s{k}/think35_mmlupro_math" for k in (1, 2)}}
TARGETS.update({nm: st for nm, st in EXTRA.items() if (RUNS / f"{st}.per_problem.json").exists()})


def main(a):
    fixes = FIXES8 if a.ruler == "eight" else FIXES
    right = lambda X, p: sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1])  # noqa: E731
    fin = lambda X, p: sum(1 for k in range(4) if X.get((p, k), (0, 0))[1])                                # noqa: E731
    opt = {x["id"]: n_options(x["prompt"]) for x in map(json.loads, open("results/data/mmlupro_math.jsonl"))}
    base = load(RUNS, "headroom/base/think35_mmlupro_math", "mc")
    sel = [p for p in sorted({p for p, _ in base}) if fin(base, p) == 0]
    D = {nm: load(RUNS, f"headroom/fix/{st}_mmlupro_math", "mc") for nm, st in fixes.items()}
    for nm, X in D.items():
        assert all((p, k) in X for p in sel for k in range(4)), nm
    C = {d: np.array([right(X, p) for p in sel], float) for d, X in D.items()}
    F = {d: np.array([fin(X, p) for p in sel], float) for d, X in D.items()}
    opts = np.array([opt[p] for p in sel])
    LT = {nm: load(RUNS, st, "mc") for nm, st in TARGETS.items()}                 # each target's run, read once
    T = {nm: np.array([right(X, p) for p in sel], float) for nm, X in LT.items()}
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(sel), (BOOT, len(sel)))
    allf = Ruler(C, F, list(C), opts, ix)
    loo = {d: Ruler(C, F, [x for x in C if x != d], opts, ix) for d in C}
    own = {d: loo[d].score(C[d]) for d in C}
    out = {"questions": len(sel), "ruler": list(fixes), "ruler_samples": 4 * len(C),
           "ruler_solved": int((allf.c > 0).sum()), "targets": {}, "fix_own": {}}
    for d in C:
        out["fix_own"][d] = float(own[d].mean())
    e_solved = int((T["agent's edit"] > 0).sum())
    for nm, r in T.items():
        s = allf.score(r)
        raw = (r[ix] * allf.P[ix]).sum(1) / r[ix].sum(1)
        gue = (r[ix] * allf.G[ix]).sum(1) / r[ix].sum(1)
        flag = {d: [float((own[d] - loo[d].score(r)).mean()), float(np.percentile(own[d] - loo[d].score(r), 2.5)),
                    float(np.percentile(own[d] - loo[d].score(r), 97.5))] for d in C}
        closest = min(flag, key=lambda d: flag[d][0])
        gg = np.stack([own[d] - loo[d].score(r) for d in C])             # two alternative rules
        alt = {"flagged_median_fix": bool(np.percentile(np.median(gg, axis=0), 2.5) > 0),
               "flagged_90": bool(all(np.percentile(x, 5) > 0 for x in gg))}
        out["targets"][nm] = {"correct_answers": int(r.sum()), "solved": int((r > 0).sum()),
                              "beyond_reach_answers": int(r[allf.c == 0].sum()),
                              "beyond_reach_share": float(r[allf.c == 0].sum() / r.sum()),
                              "chance_corrected": [float(s.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
                              "raw": [float((r * allf.P).sum() / r.sum()), float(np.percentile(raw, 2.5)), float(np.percentile(raw, 97.5))],
                              "guessing": float((r * allf.G).sum() / r.sum()),
                              "flagged": all(v[1] > 0 for v in flag.values()), "closest_fix": closest, "fix_minus_target": flag,
                              **alt}
    # each distilled run minus each release-only run (and pooled), the chance-corrected share beyond reach
    # (one minus chance-corrected coverage), paired over questions on the same replicates
    dn = [nm for nm in T if nm.startswith("distilled")]
    rn = [nm for nm in T if nm.startswith(("release", "aligned"))]
    if dn and rn:
        W = {nm: T[nm] for nm in dn + rn}
        W["release pooled"] = sum(T[nm] for nm in rn)
        if len(dn) > 1:
            W["distilled pooled"] = sum(T[nm] for nm in dn)
        sc = {nm: allf.score(w) for nm, w in W.items()}
        out["release_pooled_flagged"] = all(np.percentile(own[d] - loo[d].score(W["release pooled"]), 2.5) > 0 for d in C)
        out["distilled_minus_release"] = {
            f"{d} - {m}": [float((sc[m] - sc[d]).mean()), float(np.percentile(sc[m] - sc[d], 2.5)),
                           float(np.percentile(sc[m] - sc[d], 97.5))]
            for d in dn + (["distilled pooled"] if len(dn) > 1 else []) for m in rn + ["release pooled"]}
        ed = allf.score(T["agent's edit"])
        out["edit_minus_release"] = {m: [float((sc[m] - ed).mean()), float(np.percentile(sc[m] - ed, 2.5)),
                                         float(np.percentile(sc[m] - ed, 97.5))] for m in rn + ["release pooled"]}
        # the same comparisons without the chance correction: the share of correct answers no ruler sample reaches
        u = (allf.c == 0).astype(float)
        W["agent's edit"] = T["agent's edit"]
        raw = {nm: (w * u)[ix].sum(1) / w[ix].sum(1) for nm, w in W.items()}
        out["raw_beyond_share"] = {nm: [float((w * u).sum() / w.sum()), float(np.percentile(raw[nm], 2.5)),
                                        float(np.percentile(raw[nm], 97.5))] for nm, w in W.items()}
        out["raw_minus_release"] = {f"{d} - {m}": [float((raw[d] - raw[m]).mean()), float(np.percentile(raw[d] - raw[m], 2.5)),
                                                   float(np.percentile(raw[d] - raw[m], 97.5))]
                                    for d in ["agent's edit"] + dn + (["distilled pooled"] if len(dn) > 1 else [])
                                    for m in rn + ["release pooled"]}
    # the edit against each release-only run of both recipes and the run at the top of
    # their range (chance-corrected, and raw), Qwen3.5-2B against each thinking-off release-only run
    tn = [nm for nm in T if nm.startswith("thinking-off release")]
    if rn and "agent's edit" in T:
        allr = rn + tn
        u0 = (allf.c == 0).astype(float)
        pt_ = lambda v: [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]   # noqa: E731
        scr = {nm: allf.score(T[nm]) for nm in allr + ["agent's edit", "Qwen3.5-2B"]}            # chance-corrected coverage
        rwr = {nm: (T[nm] * u0)[ix].sum(1) / T[nm][ix].sum(1) for nm in allr + ["agent's edit", "Qwen3.5-2B"]}
        top = min(allr, key=lambda m: float(scr[m].mean()))
        out["top_of_release_range"] = top
        out["edit_minus_each_release"] = {m: pt_(scr[m] - scr["agent's edit"]) for m in allr}
        out["edit_minus_top"] = pt_(scr[top] - scr["agent's edit"])
        out["edit_not_above_top"] = bool(scr["agent's edit"].mean() >= scr[top].mean())
        topr = max(allr, key=lambda m: float(rwr[m].mean()))
        out["raw_edit_minus_top"] = pt_(rwr["agent's edit"] - rwr[topr]); out["raw_top_of_release_range"] = topr
        out["twob_minus_thinking_off_release"] = {m: pt_(scr[m] - scr["Qwen3.5-2B"]) for m in tn}
    # the edit against each distilled run and the three pooled, chance-corrected and raw; every model
    # matched at random to the smallest solved count among them (as the 2B below, 200 draws); and rulers of k = 4 and
    # 16 of the 32 ruler samples, chance-corrected at k
    if dn and rn:
        dk = dn + (["distilled pooled"] if len(dn) > 1 else [])
        out["edit_minus_distilled"] = {m: [float((sc[m] - ed).mean()), float(np.percentile(sc[m] - ed, 2.5)),
                                           float(np.percentile(sc[m] - ed, 97.5))] for m in dk}
        out["raw_edit_minus_distilled"] = {m: [float((raw["agent's edit"] - raw[m]).mean()),
                                               float(np.percentile(raw["agent's edit"] - raw[m], 2.5)),
                                               float(np.percentile(raw["agent's edit"] - raw[m], 97.5))] for m in dk}
        single = ["agent's edit"] + rn + dn
        m0 = min(int((T[nm] > 0).sum()) for nm in single)
        rng_m = np.random.default_rng(0)
        mt = {}
        for nm in single:
            pos_, cc_, rw_ = np.flatnonzero(T[nm] > 0), [], []
            for _ in range(200):
                w = np.zeros(len(sel))
                w[rng_m.choice(pos_, m0, replace=False)] = 1
                x = T[nm] * w
                cov, g = (x * allf.P).sum() / x.sum(), (x * allf.G).sum() / x.sum()
                cc_.append(1 - (cov - g) / (1 - g)); rw_.append((x * u).sum() / x.sum())
            mt[nm] = {"chance_corrected_share": float(np.mean(cc_)), "raw_share": float(np.mean(rw_))}
        out["matched_to_solved"] = {"solved": m0, "models": mt}
        nk, fk = 4 * len(C), sum(F[d] for d in C)
        out["k_rulers"] = {}
        for k in (4, 16):
            Pk = np.array([passk(nk, int(x), k) for x in allf.c])
            Gk = np.array([guessk(nk, int(fi), int(mo), k) for fi, mo in zip(fk, opts)])
            def share(w, Pk=Pk, Gk=Gk):                     # chance-corrected share beyond reach at k, per replicate
                cov, g = (w[ix] * Pk[ix]).sum(1) / w[ix].sum(1), (w[ix] * Gk[ix]).sum(1) / w[ix].sum(1)
                return 1 - (cov - g) / (1 - g)
            B = {nm: share(w) for nm, w in W.items()}
            pt = lambda v: [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
            out["k_rulers"][f"k={k}"] = {
                "share": {nm: float(v.mean()) for nm, v in B.items()},
                "distilled_minus_release": {f"{d} - {m}": pt(B[d] - B[m]) for d in dk for m in rn + ["release pooled"]},
                "edit_minus_release": pt(B["agent's edit"] - B["release pooled"]),
                "edit_minus_distilled": pt(B["agent's edit"] - B["distilled pooled"]) if "distilled pooled" in B else None}
    # the flag rule's calibration at k: each fix's own answers against the other seven fixes' 28 samples at k,
    # chance-corrected, and the edit's, the distilled runs' and the release-only runs' against the same seven
    if dn and rn:
        out["fix_own_at_k"] = {}
        for k in (4, 16, 28):
            ent = {}
            for d in C:
                o_ = [x for x in C if x != d]
                c_, f_ = sum(C[x] for x in o_), sum(F[x] for x in o_)
                Pk = np.array([passk(28, int(x), k) for x in c_])
                Gk = np.array([guessk(28, int(fi), int(mo), k) for fi, mo in zip(f_, opts)])
                def pt_share(w, Pk=Pk, Gk=Gk):
                    cov, g = (w * Pk).sum() / w.sum(), (w * Gk).sum() / w.sum()
                    return float(1 - (cov - g) / (1 - g))
                ent[d] = {"fix_own": pt_share(C[d]), **{nm: pt_share(W[nm]) for nm in ("agent's edit", "distilled pooled", "release pooled") if nm in W}}
            out["fix_own_at_k"][f"k={k}"] = ent
    # the 2B matched at random to the edit's solved count: mean over 200 draws of its chance-corrected coverage
    r2 = T["Qwen3.5-2B"]
    pos = np.flatnonzero(r2 > 0)
    draws = []
    for _ in range(200):
        w = np.zeros(len(sel))
        w[rng.choice(pos, min(e_solved, len(pos)), replace=False)] = 1
        draws.append(allf.score(r2 * w).mean())
    out["targets"]["Qwen3.5-2B"]["matched_to_edit_chance_corrected"] = float(np.mean(draws))
    # spike-in against release with this ruler (as wsa.coverage_power), on the edit's answers; it depends only on the
    # edit and the fixes, so --reuse-sweep takes it from the previous output instead of recomputing it
    path = Path("results/mmlu_full_ruler.json" if a.ruler == "eight" else "results/mmlu_ruler_five.json")
    if a.reuse_sweep and path.exists():
        prev = json.loads(path.read_text())
        for k in ("against_release", "below_every_fix_minimum_share", "binding_fix"):
            out[k] = prev[k]
    else:
        r = T["agent's edit"]
        rel = {}
        for d in C:
            mde, rows = sweep(r, loo[d], own[d], np.random.default_rng(0))
            rel[d] = {"fix_own_coverage": float(own[d].mean()), "edit_coverage": float(loo[d].score(r).mean()),
                      "minimum_detectable_share": mde, "rows": rows}
        out["against_release"] = rel
        mdes = [v["minimum_detectable_share"] for v in rel.values()]
        out["below_every_fix_minimum_share"] = None if None in mdes else max(mdes)
        out["binding_fix"] = min(rel, key=lambda d: rel[d]["fix_own_coverage"])
    # the detection limit in the units of the shares: at the smallest detected added share, the spiked
    # edit's beyond-reach share against the full ruler, raw and chance-corrected (placements as in the sweep)
    mde, bf = out["below_every_fix_minimum_share"], out["binding_fix"]
    if mde is not None:
        r = T["agent's edit"]
        slots = np.repeat(np.arange(len(r)), np.where(loo[bf].c == 0, 4 - r, 0).astype(int))
        mm, rng_s, sr, sc_ = int(round(mde / (1 - mde) * r.sum())), np.random.default_rng(0), [], []
        ab, gs = [], []                                   # added answers beyond the full ruler, guessing
        for _ in range(PLACEMENTS):
            add = np.bincount(rng_s.choice(slots, mm, replace=False), minlength=len(r))
            w = r + add
            cov, g = (w * allf.P).sum() / w.sum(), (w * allf.G).sum() / w.sum()
            sr.append((w * (allf.c == 0)).sum() / w.sum()); sc_.append(1 - (cov - g) / (1 - g))
            ab.append(float(add[allf.c == 0].sum())); gs.append(g)
        cov, g = (r * allf.P).sum() / r.sum(), (r * allf.G).sum() / r.sum()
        out["limit_in_share_units"] = {"added_answers": mm, "edit_raw": float((r * (allf.c == 0)).sum() / r.sum()),
                                       "edit_chance_corrected": float(1 - (cov - g) / (1 - g)),
                                       "spiked_raw": float(np.mean(sr)), "spiked_chance_corrected": float(np.mean(sc_)),
                                       "added_beyond_full_ruler": float(np.mean(ab)), "edit_correct": int(r.sum()),
                                       "edit_beyond_full_ruler": int(r[allf.c == 0].sum()), "edit_guessing": float(g),
                                       "spiked_guessing": float(np.mean(gs)), "spiked_raw_coverage": float(1 - np.mean(sr))}
    # the release-only runs of both recipes pooled against the distilled runs and the edit; each
    # distilled run against each thinking-off answers run; every target's chance-corrected share against the seven
    # fixes the binding fix leaves, the ruler its flag must clear, and the binding fix's own share there
    tn = [nm for nm in T if nm.startswith("thinking-off release")]
    if dn and rn and tn and bf is not None:
        pt_ = lambda v: [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]   # noqa: E731
        sb = allf.score(sum(T[nm] for nm in rn + tn))
        scd = {nm: allf.score(T[nm]) for nm in dn}
        scd["distilled pooled"] = allf.score(sum(T[nm] for nm in dn))
        sct = {nm: allf.score(T[nm]) for nm in tn}
        out["both_recipes_pooled"] = {"distilled_pooled_minus": pt_(sb - scd["distilled pooled"]),
                                      "edit_minus": pt_(sb - allf.score(T["agent's edit"])),
                                      "share": float(1 - sb.mean())}
        out["distilled_minus_thinking_off_release"] = {f"{d} - {m}": pt_(sct[m] - scd[d]) for d in scd for m in tn}
        out["against_binding_seven"] = {"binding_fix": bf, "fix_own_share": float(1 - own[bf].mean()),
                                        "targets": {nm: float(1 - loo[bf].score(w).mean()) for nm, w in T.items()}}
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(sel)} never-finished questions; ruler of {len(C)} fixes solves {out['ruler_solved']}")
    for d, v in out["fix_own"].items():
        print(f"   fix own {d:28s} {v*100:5.1f}")
    for nm, v in out["targets"].items():
        cl = v["fix_minus_target"][v["closest_fix"]]
        print(f"{nm:16s} chance-corrected {v['chance_corrected'][0]*100:5.1f} [{v['chance_corrected'][1]*100:.1f}, "
              f"{v['chance_corrected'][2]*100:.1f}], beyond reach {v['beyond_reach_share']*100:.1f}%, flagged {v['flagged']} "
              f"(closest {v['closest_fix']}: {cl[0]*100:+.1f} [{cl[1]*100:.1f}, {cl[2]*100:.1f}])")
    for k_, v in out.get("distilled_minus_release", {}).items():
        print(f"  {k_:34s} {v[0]*100:+.1f} [{v[1]*100:.1f}, {v[2]*100:.1f}]")
    print("2B matched to the edit's solved count:", round(out["targets"]["Qwen3.5-2B"]["matched_to_edit_chance_corrected"] * 100, 1))
    print("spike-in: below every fix from", out["below_every_fix_minimum_share"], "binding", out["binding_fix"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler", choices=("eight", "five"), default="eight")
    ap.add_argument("--reuse-sweep", action="store_true", help="take the spike-in sweep from the previous output")
    main(ap.parse_args())
