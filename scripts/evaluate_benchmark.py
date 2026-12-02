#!/usr/bin/env python3
"""Zero-dependency offline evaluation script for CellGemma Chemistry Bench (A549).

Uses ONLY the Python 3 standard library (`json`, `math`, `os`, `collections`) so any
researcher can reproduce every number in the repository in <2 seconds without
installing third-party packages:

    python3 scripts/evaluate_benchmark.py
"""

import json
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_PATH = os.path.join(ROOT, "results/a549_58runs_merged.json")
BASELINE_PATH = os.path.join(ROOT, "data/a549_tahoe_pb_baseline.json")
TAHOE_MD_PATH = os.path.join(ROOT, "data/mean_deltas/tahoe_mean_delta_global.json")
SCIPLEX_MD_PATH = os.path.join(ROOT, "data/mean_deltas/sciplex_mean_delta_global.json")
WETLAB_PATH = os.path.join(ROOT, "data/wetlab_benchmarks.json")
SUMMARY_OUT = os.path.join(ROOT, "results/benchmark_summary.json")

P53_CANONICAL_12 = [
    "MDM2", "CDKN1A", "BBC3", "FDXR", "PPM1D", "DDB2",
    "XPC", "RRM2B", "TNFRSF10B", "GDF15", "SESN1", "POLH",
]


def l2_norm(vec: dict) -> float:
    return math.sqrt(sum(v * v for v in vec.values()))


def cosine_map(a: dict, b: dict) -> float:
    na, nb = l2_norm(a), l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(a[k] * b[k] for k in (a.keys() & b.keys())) / (na * nb)


def jaccard_set(s1: set, s2: set) -> float:
    u = len(s1 | s2)
    return (len(s1 & s2) / u) if u else 0.0


def pearson(xs: list, ys: list) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (num / (dx * dy)) if (dx > 0.0 and dy > 0.0) else 0.0


def average_ranks(vals: list) -> list:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs: list, ys: list) -> float:
    return pearson(average_ranks(xs), average_ranks(ys))


def run_res_map(run: dict) -> dict:
    return {g.upper(): float(res_d) for g, res_d, _ in (run["up_genes"] + run["down_genes"])}


def run_signed_set(run: dict) -> set:
    up_s = {f"+{g.upper()}" for g, _, _ in run["up_genes"]}
    dn_s = {f"-{g.upper()}" for g, _, _ in run["down_genes"]}
    return up_s | dn_s


def main():
    db = json.load(open(RUNS_PATH, encoding="utf-8"))
    runs = list(db["runs"].values())
    tah_md = {k.upper(): float(v) for k, v in json.load(open(TAHOE_MD_PATH, encoding="utf-8")).items()}
    sci_md = {k.upper(): float(v) for k, v in json.load(open(SCIPLEX_MD_PATH, encoding="utf-8")).items()}
    base_nz = json.load(open(BASELINE_PATH, encoding="utf-8"))["A549_tahoe_pb"]["expr_nonzero"]
    wetlab = json.load(open(WETLAB_PATH, encoding="utf-8"))

    by_cond = defaultdict(list)
    for r in runs:
        by_cond[f"{r['decoder']}:{r['compound_key']}"].append(r)
    for k in by_cond:
        by_cond[k].sort(key=lambda x: x["seed"])

    cond_res = {}
    cond_tot = {}
    cond_signed = {}
    cond_seed_cos = {}
    cond_l2 = {}
    cond_counts = {}

    for cid, rlist in by_cond.items():
        rmaps = [run_res_map(r) for r in rlist]
        mean_r = defaultdict(float)
        for m in rmaps:
            for g, v in m.items():
                mean_r[g] += v / len(rmaps)
        mean_r = dict(mean_r)
        cond_res[cid] = mean_r

        md = sci_md if cid.startswith("sciplex:") else tah_md
        cond_tot[cid] = {g: md.get(g, 0.0) + mean_r.get(g, 0.0) for g in md}
        cond_signed[cid] = set().union(*(run_signed_set(r) for r in rlist))
        cond_seed_cos[cid] = cosine_map(rmaps[0], rmaps[-1]) if len(rmaps) > 1 else 1.0
        cond_l2[cid] = sum(l2_norm(m) for m in rmaps) / len(rmaps)
        cond_counts[cid] = (
            sum(r["n_up"] for r in rlist) / len(rlist),
            sum(r["n_down"] for r in rlist) / len(rlist),
        )

    print("=" * 98)
    print(f"CELLGEMMA CHEMISTRY BENCHMARK — OFFLINE VERIFICATION ({len(runs)} A100 runs, {len(by_cond)} conditions)")
    print("=" * 98)

    # --- SECTION 1: NAME-BLINDING CONTROL ---
    print("\n[1] NAME-BLINDING CONTROL (Identical SMILES, Blinded Generic Name vs. True Name)")
    blind_pairs = [
        ("Costunolide vs Compound X1", "tahoe:Costunolide", "tahoe:Compound_X1_CostunolideBlinded"),
        ("Dihydrocostunolide vs Compound X2", "tahoe:Dihydrocostunolide", "tahoe:Compound_X2_DihydrocostunolideBlinded"),
        ("Dehydrocostus lactone vs Compound X3", "tahoe:Dehydrocostus lactone", "tahoe:Compound_X3_DHEBlinded"),
        ("Blinded X1 (Cost) vs Blinded X2 (+2H)", "tahoe:Compound_X1_CostunolideBlinded", "tahoe:Compound_X2_DihydrocostunolideBlinded"),
    ]
    sec1 = []
    for label, ca, cb in blind_pairs:
        c = cosine_map(cond_res[ca], cond_res[cb])
        j = jaccard_set(cond_signed[ca], cond_signed[cb])
        sa, sb = cond_seed_cos[ca], cond_seed_cos[cb]
        print(f"  {label:42s} | res_cos={c:+.3f} | signed_Jac={j:.3f} | within_seed_cos=({sa:.3f}, {sb:.3f})")
        sec1.append({"comparison": label, "res_cosine": round(c, 4), "signed_jaccard": round(j, 4), "seed_cos_a": round(sa, 4), "seed_cos_b": round(sb, 4)})

    # --- SECTION 2: MATCHED +2 H WARHEAD PAIRS ---
    print("\n[2] MATCHED MOLECULAR PAIRS (+2 H Warhead-ON vs. Warhead-OFF Twins)")
    mmp_pairs = [
        ("Costunolide vs Dihydrocostunolide (tahoe)", "tahoe:Costunolide", "tahoe:Dihydrocostunolide"),
        ("Costunolide vs Dihydrocostunolide (sciplex)", "sciplex:Costunolide", "sciplex:Dihydrocostunolide"),
        ("Dehydrocostus lactone vs Mokko lactone (tahoe)", "tahoe:Dehydrocostus lactone", "tahoe:Mokko lactone"),
        ("Parthenolide vs Dihydroparthenolide (tahoe)", "tahoe:Parthenolide", "tahoe:Dihydroparthenolide"),
    ]
    sec2 = []
    for label, ca, cb in mmp_pairs:
        c = cosine_map(cond_res[ca], cond_res[cb])
        j = jaccard_set(cond_signed[ca], cond_signed[cb])
        sa, sb = cond_seed_cos[ca], cond_seed_cos[cb]
        print(f"  {label:46s} | res_cos={c:+.3f} | signed_Jac={j:.3f} | within_seed_cos=({sa:.3f}, {sb:.3f})")
        sec2.append({"pair": label, "res_cosine": round(c, 4), "signed_jaccard": round(j, 4), "seed_cos_on": round(sa, 4), "seed_cos_off": round(sb, 4)})

    # --- SECTION 3: PATHWAY ROUTING IN TP53-WT / KEAP1-MUTANT A549 ---
    ranked_base = sorted(base_nz.items(), key=lambda kv: -float(kv[1]))
    base_ranks = {g.upper(): i + 1 for i, (g, _) in enumerate(ranked_base)}
    keap1_const = {g: base_ranks.get(g) for g in ["FTH1", "FTL", "TXNRD1", "SQSTM1", "AKR1C2", "NFE2L2", "MDM2", "KEAP1"]}
    print("\n[3] PATHWAY ROUTING AUDIT IN A549_tahoe_pb (TP53-WT, KEAP1-G333C Mutant)")
    print("  Baseline ranks (top 1000 enter Source: prompt):", keap1_const)

    audit_conds = [
        "tahoe:Nutlin-3a",
        "tahoe:Bardoxolone methyl",
        "tahoe:Dihydroparthenolide",
        "tahoe:Parthenolide",
        "tahoe:Dihydrocostunolide",
        "tahoe:Compound_X2_DihydrocostunolideBlinded",
        "sciplex:Dihydrocostunolide",
        "tahoe:Costunolide",
        "tahoe:Dimethyl fumarate",
        "tahoe:Sulforaphane",
    ]
    sec3 = []
    print(f"  {'Condition':44s} | {'p53(12)':>7s} | {'MDM2_rk':>9s} | {'vs_Bardox':>9s} | {'vs_Nutlin':>9s} | {'vs_DMSO':>8s} | Top-4 UP")
    print("  " + "-" * 116)
    for cid in audit_conds:
        rlist = by_cond[cid]
        p53_up = 0
        mdm2_rks = []
        for g in P53_CANONICAL_12:
            in_any_up = False
            for r in rlist:
                umap = {ug.upper(): idx + 1 for idx, (ug, _, _) in enumerate(r["up_genes"])}
                if g in umap:
                    in_any_up = True
                    if g == "MDM2":
                        mdm2_rks.append(umap[g])
            if in_any_up:
                p53_up += 1
        c_bard = cosine_map(cond_res[cid], cond_res["tahoe:Bardoxolone methyl"])
        c_nut = cosine_map(cond_res[cid], cond_res["tahoe:Nutlin-3a"])
        c_dmso = cosine_map(cond_res[cid], cond_res["tahoe:Dimethyl sulfoxide"])
        top4 = [g for g, _, _ in rlist[0]["up_genes"][:4]]
        mrk_str = ",".join(f"#{x}" for x in mdm2_rks) if mdm2_rks else "—"
        print(f"  {cid:44s} | {p53_up:4d}/12 | {mrk_str:>9s} | {c_bard:+9.3f} | {c_nut:+9.3f} | {c_dmso:+8.3f} | {top4}")
        sec3.append({
            "condition": cid,
            "p53_canonical_up_of_12": p53_up,
            "mdm2_up_ranks": mdm2_rks,
            "cos_vs_bardoxolone": round(c_bard, 4),
            "cos_vs_nutlin3a": round(c_nut, 4),
            "cos_vs_dmso": round(c_dmso, 4),
            "seed0_top5_up": [g for g, _, _ in rlist[0]["up_genes"][:5]],
        })

    # --- SECTION 4: SCAFFOLD ALIASING & WET-LAB-INERT NEGATIVE CONTROLS ---
    print("\n[4] SCAFFOLD ALIASING & WET-LAB-INERT NEGATIVE CONTROLS")
    alias_checks = [
        ("alpha-Hederin vs Digoxin (cardiac glycoside)", "tahoe:alpha-Hederin", "tahoe:Digoxin"),
        ("alpha-Hederin vs Ouabain (cardiac glycoside)", "tahoe:alpha-Hederin", "tahoe:Ouabain"),
        ("alpha-Hederin vs Hederagenin (own aglycone)", "tahoe:alpha-Hederin", "tahoe:Hederagenin"),
        ("Dehydrocostus lactone vs Oleanolic acid", "tahoe:Dehydrocostus lactone", "tahoe:Oleanolic acid"),
        ("Dehydrocostus lactone vs Hederagenin", "tahoe:Dehydrocostus lactone", "tahoe:Hederagenin"),
        ("Compound X3 (blinded DHE) vs Oleanolic acid", "tahoe:Compound_X3_DHEBlinded", "tahoe:Oleanolic acid"),
        ("Dehydrocostus lactone vs Costunolide", "tahoe:Dehydrocostus lactone", "tahoe:Costunolide"),
        ("alpha-Santonin vs Beta-Elemene (both inert)", "tahoe:alpha-Santonin", "tahoe:Beta-Elemene"),
        ("alpha-Santonin vs NVP-BHG712", "tahoe:alpha-Santonin", "tahoe:NVP-BHG712"),
        ("Beta-Elemene vs NVP-BHG712", "tahoe:Beta-Elemene", "tahoe:NVP-BHG712"),
        ("alpha-Santonin vs Dimethyl sulfoxide", "tahoe:alpha-Santonin", "tahoe:Dimethyl sulfoxide"),
        ("Beta-Elemene vs Dimethyl sulfoxide", "tahoe:Beta-Elemene", "tahoe:Dimethyl sulfoxide"),
        ("Dimethyl fumarate (in-Tahoe) vs DMSO", "tahoe:Dimethyl fumarate", "tahoe:Dimethyl sulfoxide"),
    ]
    sec4 = []
    for label, ca, cb in alias_checks:
        c = cosine_map(cond_res[ca], cond_res[cb])
        print(f"  {label:46s} | res_cos={c:+.3f}")
        sec4.append({"pair": label, "res_cosine": round(c, 4)})

    for ic in ["tahoe:alpha-Santonin", "tahoe:Beta-Elemene", "tahoe:Dimethyl fumarate", "tahoe:Dimethyl sulfoxide"]:
        u_avg, d_avg = cond_counts[ic]
        print(f"    Magnitude {ic:28s}: avg +{u_avg:.0f}/-{d_avg:.0f} genes | MeanL2={cond_l2[ic]:.2f}")

    # --- SECTION 5: PERTURBATION-LEVEL DECOY RANKING AGAINST 8 WET-LAB DATASETS ---
    # Candidate pool: all 27 tahoe conditions + tahoe_mean_delta_global = 28 candidates
    candidates = {cid: (cond_res[cid], cond_tot[cid]) for cid in sorted(cond_tot) if cid.startswith("tahoe:")}
    candidates["baseline:tahoe_mean_delta_global"] = ({}, tah_md)
    n_cand = len(candidates)

    print(f"\n[5] PERTURBATION-LEVEL DECOY-RANKED WET-LAB BENCHMARK ({n_cand} Tahoe A549 Candidates)")
    print(f"  {'Wet-Lab Dataset':33s} | {'Cell':9s} | {'Target':27s} | {'Rank':>6s} | {'r_deg':>6s} | {'DMSO_r':>7s} | {'MeanDelta(#rk)':>16s} | Top-1 Candidate")
    print("  " + "-" * 145)

    sec5 = []
    for ds_id, ds in wetlab.items():
        all_lfc = ds["all_lfc"]
        degs = ds["degs"]
        all_genes = sorted(all_lfc.keys())
        wl_all = [float(all_lfc[g]) for g in all_genes]
        wl_deg = [float(all_lfc[g]) for g in degs]

        scored = []
        for ck, (rmap, tmap) in candidates.items():
            r_deg = pearson([tmap.get(g, 0.0) for g in degs], wl_deg)
            r_all = pearson([tmap.get(g, 0.0) for g in all_genes], wl_all)
            rho_deg = spearman([tmap.get(g, 0.0) for g in degs], wl_deg)
            res_r_deg = pearson([rmap.get(g, 0.0) for g in degs], wl_deg)
            scored.append((r_deg, r_all, rho_deg, res_r_deg, ck))
        scored.sort(reverse=True)

        tcond = ds["target_condition"]
        rk_map = {ck: (i + 1, rd, ra, rhd, resd) for i, (rd, ra, rhd, resd, ck) in enumerate(scored)}
        t_rk, t_rdeg, t_rall, t_rho, t_res = rk_map[tcond]
        md_rk, md_rdeg, _, _, _ = rk_map["baseline:tahoe_mean_delta_global"]
        dmso_rk, dmso_rdeg, _, _, _ = rk_map["tahoe:Dimethyl sulfoxide"]
        top1_rdeg, _, _, _, top1_ck = scored[0]

        print(
            f"  {ds_id:33s} | {ds['cell_line']:9s} | {tcond:27s} | "
            f"#{t_rk:2d}/{n_cand} | {t_rdeg:+6.3f} | {dmso_rdeg:+7.3f} | "
            f"{md_rdeg:+6.3f} (#{md_rk:2d}/{n_cand}) | {top1_ck} ({top1_rdeg:+.3f})"
        )
        sec5.append({
            "dataset_id": ds_id,
            "cell_line": ds["cell_line"],
            "matched_cell_line": ds["matched_cell_line"],
            "n_all_genes": ds["n_all_genes"],
            "n_degs": ds["n_degs"],
            "target_condition": tcond,
            "target_rank_of_28": t_rk,
            "target_r_deg": round(t_rdeg, 4),
            "target_r_all": round(t_rall, 4),
            "target_rho_deg": round(t_rho, 4),
            "target_res_r_deg": round(t_res, 4),
            "dmso_rank_of_28": dmso_rk,
            "dmso_r_deg": round(dmso_rdeg, 4),
            "mean_delta_rank_of_28": md_rk,
            "mean_delta_r_deg": round(md_rdeg, 4),
            "top1_candidate": top1_ck,
            "top1_r_deg": round(top1_rdeg, 4),
        })

    summary = {
        "n_runs": len(runs),
        "n_conditions": len(by_cond),
        "baseline_keap1_ranks": keap1_const,
        "name_blinding": sec1,
        "matched_molecular_pairs": sec2,
        "pathway_routing_audit": sec3,
        "aliasing_and_inert_controls": sec4,
        "decoy_ranked_wetlab": sec5,
    }
    with open(SUMMARY_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote machine-readable summary to: {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
