import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from api_client import embed_texts
from engine import KiranaEngine, QUERY_INSTRUCTION, truncate_and_normalize

# (query, language_group, script_type, ground_truth_regex_on_product_or_type)
IN_DOMAIN_QUERIES = [
    # Hindi (Devanagari) - 10
    ("हिंग", "Hindi", "Indic", r"asafoetida|\bhing\b"),
    ("हल्दी पाउडर", "Hindi", "Indic", r"turmeric|haldi"),
    ("सरसों का तेल", "Hindi", "Indic", r"mustard oil|rai oil"),
    ("बर्तन धोने का लिक्विड", "Hindi", "Indic", r"dish\s*wash|dishwash|dish cleaner"),
    ("कपड़े धोने का डिटर्जेंट", "Hindi", "Indic", r"detergent|laundry|washing powder"),
    ("देसी घी", "Hindi", "Indic", r"\bghee\b"),
    ("चाय की पत्ती", "Hindi", "Indic", r"\btea\b|chai"),
    ("टूथपेस्ट", "Hindi", "Indic", r"tooth\s*paste"),
    ("नहाने का साबुन", "Hindi", "Indic", r"bathing soap|bath soap|\bsoap\b"),
    ("शहद", "Hindi", "Indic", r"\bhoney\b"),

    # Marathi (Devanagari) - 8
    ("तांदूळ", "Marathi", "Indic", r"\brice\b|basmati|sona masoori"),
    ("शेवग्याच्या शेंगा", "Marathi", "Indic", r"drumstick"),
    ("कांदा", "Marathi", "Indic", r"\bonion\b"),
    ("टोमॅटो", "Marathi", "Indic", r"\btomato\b"),
    ("दही", "Marathi", "Indic", r"\bcurd\b|\bdahi\b|yogurt|yoghurt"),
    ("मीठ", "Marathi", "Indic", r"\bsalt\b"),
    ("साखर", "Marathi", "Indic", r"\bsugar\b|jaggery"),
    ("नारळाचे तेल", "Marathi", "Indic", r"coconut oil"),

    # Tamil - 6
    ("மஞ்சள் தூள்", "Tamil", "Indic", r"turmeric"),
    ("பெருங்காயம்", "Tamil", "Indic", r"asafoetida|\bhing\b"),
    ("தேங்காய் எண்ணெய்", "Tamil", "Indic", r"coconut oil"),
    ("பூண்டு", "Tamil", "Indic", r"\bgarlic\b"),
    ("மிளகு", "Tamil", "Indic", r"black pepper|pepper"),
    ("காபி தூள்", "Tamil", "Indic", r"\bcoffee\b"),

    # Bengali - 6
    ("সরষের তেল", "Bengali", "Indic", r"mustard oil|rai oil"),
    ("হলুদ গুঁড়ো", "Bengali", "Indic", r"turmeric"),
    ("চিনি", "Bengali", "Indic", r"\bsugar\b"),
    ("আদা", "Bengali", "Indic", r"\bginger\b"),
    ("চাল", "Bengali", "Indic", r"\brice\b|basmati"),
    ("মধু", "Bengali", "Indic", r"\bhoney\b"),

    # Gujarati - 5
    ("બદામ", "Gujarati", "Indic", r"\balmond"),
    ("કાજુ", "Gujarati", "Indic", r"\bcashew"),
    ("જીરું", "Gujarati", "Indic", r"\bcumin\b|jeera"),
    ("ઘી", "Gujarati", "Indic", r"\bghee\b"),
    ("ચા", "Gujarati", "Indic", r"\btea\b|chai"),

    # Telugu - 5
    ("పసుపు", "Telugu", "Indic", r"turmeric"),
    ("ఉల్లిపాయ", "Telugu", "Indic", r"\bonion\b"),
    ("టమాటా", "Telugu", "Indic", r"\btomato\b"),
    ("బియ్యం", "Telugu", "Indic", r"\brice\b|basmati"),
    ("నూనె", "Telugu", "Indic", r"\boil\b"),

    # Kannada - 4
    ("ಅರಿಶಿನ ಪುಡಿ", "Kannada", "Indic", r"turmeric"),
    ("ತುಪ್ಪ", "Kannada", "Indic", r"\bghee\b"),
    ("ಕಾಫಿ", "Kannada", "Indic", r"\bcoffee\b"),
    ("ಬೆಳ್ಳುಳ್ಳಿ", "Kannada", "Indic", r"\bgarlic\b"),

    # Urdu - 4
    ("چائے کی پتی", "Urdu", "Indic", r"\btea\b|chai"),
    ("شہد", "Urdu", "Indic", r"\bhoney\b"),
    ("لہسن", "Urdu", "Indic", r"\bgarlic\b"),
    ("بادام", "Urdu", "Indic", r"\balmond"),

    # Romanized Hinglish / Code-Mixed - 6
    ("bartan dhone ka liquid", "Hinglish", "Romanized", r"dish\s*wash|dishwash|dish cleaner"),
    ("sarson ka tel", "Hinglish", "Romanized", r"mustard oil|rai oil"),
    ("haldi powder", "Hinglish", "Romanized", r"turmeric|haldi"),
    ("machhar bhagane ka liquid", "Hinglish", "Romanized", r"mosquito|repellent"),
    ("farsh saaf karne ka phenyl", "Hinglish", "Romanized", r"floor cleaner|phenyl|disinfectant"),
    ("chai patti", "Hinglish", "Romanized", r"\btea\b|chai"),

    # English Colloquial / Need-based - 6
    ("liquid for washing utensils", "English", "English", r"dish\s*wash|dishwash|dish cleaner"),
    ("oil for deep frying puris", "English", "English", r"sunflower oil|groundnut oil|mustard oil|oil"),
    ("something sweet for morning toast", "English", "English", r"\bjam\b|\bhoney\b|spread|butter|marmalade"),
    ("baby diaper rash cream or wipes", "English", "English", r"diaper|baby wipes|rash"),
    ("instant snack for evening tea", "English", "English", r"biscuit|namkeen|bhujia|chips|rusk|khakhra|mixture|noodle"),
    ("natural sweetener instead of white sugar", "English", "English", r"jaggery|\bhoney\b|stevia|brown sugar|dates"),
]

OOD_QUERIES = [
    ("train ticket to pune", "English"),
    ("how to renew Indian passport", "English"),
    ("IPL cricket match live score", "English"),
    ("iPhone 16 screen repair cost", "English"),
    ("2BHK flat for rent in Thane", "English"),
    ("आधार कार्ड कैसे अपडेट करें", "Hindi"),
    ("पुणे से मुंबई बस का समय", "Hindi"),
    ("माझा बँक पासवर्ड विसरलो", "Marathi"),
    ("कॉलेज अॅडमिशन फॉर्म", "Marathi"),
    ("ரயில் டிக்கெட் முன்பதிவு", "Tamil"),
    ("আজকের আবহাওয়া কেমন", "Bengali"),
    ("python code error fix karo", "Hinglish"),
    ("kal barish hogi kya mumbai me", "Hinglish"),
    ("flight booking delhi to goa", "English"),
    ("car insurance claim status", "English"),
]


def is_match(row, pattern: str) -> bool:
    import re
    haystack = f"{row['product']} | {row['type']} | {row['sub_category']}"
    return bool(re.search(pattern, haystack, flags=re.IGNORECASE))


def eval_scores(sim_matrix, df, valid_queries):
    hit1 = hit3 = hit5 = 0
    mrr5 = 0.0
    per_item = []
    for i, (q, lang, stype, pat) in enumerate(valid_queries):
        order = np.argsort(-sim_matrix[i])[:5]
        ranks = [r + 1 for r, idx in enumerate(order) if is_match(df.iloc[idx], pat)]
        first_rank = ranks[0] if ranks else None
        hit1 += int(first_rank == 1)
        hit3 += int(first_rank is not None and first_rank <= 3)
        hit5 += int(first_rank is not None and first_rank <= 5)
        if first_rank is not None:
            mrr5 += 1.0 / first_rank
        top1_row = df.iloc[order[0]]
        per_item.append({
            "query": q,
            "lang": lang,
            "script": stype,
            "first_rank": first_rank,
            "top1_product": top1_row["product"],
            "top1_score": round(float(sim_matrix[i][order[0]]), 4),
            "top5_products": [df.iloc[idx]["product"] for idx in order],
        })
    n = len(valid_queries)
    return {
        "n": n,
        "hit1": round(hit1 / n * 100, 1),
        "hit3": round(hit3 / n * 100, 1),
        "hit5": round(hit5 / n * 100, 1),
        "mrr5": round(mrr5 / n, 4),
        "details": per_item,
    }


def main():
    engine = KiranaEngine()
    df = engine.df

    # 1. Verify every ground-truth pattern has >= 1 real SKU in catalog.csv
    valid_queries = []
    skipped = []
    for q, lang, stype, pat in IN_DOMAIN_QUERIES:
        hits = sum(1 for _, r in df.iterrows() if is_match(r, pat))
        if hits > 0:
            valid_queries.append((q, lang, stype, pat))
        else:
            skipped.append((q, pat))
    print(f"Verified benchmark queries: {len(valid_queries)}/{len(IN_DOMAIN_QUERIES)} (skipped: {skipped})")

    q_texts = [q for q, _, _, _ in valid_queries]
    ood_texts = [q for q, _ in OOD_QUERIES]

    # 2. Embed benchmark queries (with instruction + without instruction for ablation)
    print("Embedding 60 in-domain + 15 OOD queries with Param 2 Embedding...")
    q_vecs_instr = embed_texts(q_texts, instruction=QUERY_INSTRUCTION, batch_size=64)
    q_vecs_plain = embed_texts(q_texts, instruction=None, batch_size=64)
    ood_vecs_instr = embed_texts(ood_texts, instruction=QUERY_INSTRUCTION, batch_size=64)

    # Save benchmark query vectors so evaluation is 100% reproducible offline
    np.savez_compressed(
        ROOT / "evaluation" / "eval_query_vectors.npz",
        in_domain_instr=q_vecs_instr.astype(np.float16),
        in_domain_plain=q_vecs_plain.astype(np.float16),
        ood_instr=ood_vecs_instr.astype(np.float16),
    )

    # 3. BM25 Keyword Baseline
    bm25_scores = np.zeros((len(valid_queries), len(df)), dtype=np.float32)
    bm25_zero_hits = 0
    for i, q in enumerate(q_texts):
        tokens = engine._tokenize(q)
        if tokens:
            s = engine.bm25.get_scores(tokens)
            bm25_scores[i] = s
            if np.max(s) <= 0:
                bm25_zero_hits += 1
        else:
            bm25_zero_hits += 1
    # Ensure zero-score items don't accidentally count as rank-1 matches
    bm25_hit1 = bm25_hit3 = bm25_hit5 = 0
    bm25_mrr5 = 0.0
    for i, (_, _, _, pat) in enumerate(valid_queries):
        s = bm25_scores[i]
        pos = np.where(s > 0)[0]
        if len(pos) == 0:
            continue
        order = pos[np.argsort(-s[pos])[:5]]
        ranks = [r + 1 for r, idx in enumerate(order) if is_match(df.iloc[idx], pat)]
        fr = ranks[0] if ranks else None
        bm25_hit1 += int(fr == 1)
        bm25_hit3 += int(fr is not None and fr <= 3)
        bm25_hit5 += int(fr is not None and fr <= 5)
        if fr is not None:
            bm25_mrr5 += 1.0 / fr
    n = len(valid_queries)
    bm25_res = {
        "n": n,
        "hit1": round(bm25_hit1 / n * 100, 1),
        "hit3": round(bm25_hit3 / n * 100, 1),
        "hit5": round(bm25_hit5 / n * 100, 1),
        "mrr5": round(bm25_mrr5 / n, 4),
        "zero_result_queries": bm25_zero_hits,
    }

    # 4. Param 2 Embedding: Matryoshka dimension sweep + Instruction ablation
    matryoshka_results = {}
    for dim in [2048, 1024, 512, 256]:
        idx_mat = engine.get_index(dim)
        qv = truncate_and_normalize(q_vecs_instr, dim)
        t0 = time.perf_counter()
        sims = qv @ idx_mat.T
        latency_ms = (time.perf_counter() - t0) * 1000 / len(valid_queries)
        res = eval_scores(sims, df, valid_queries)
        res["index_mb_fp16"] = round(len(df) * dim * 2 / 1e6, 2)
        res["search_ms_per_query"] = round(latency_ms, 3)
        matryoshka_results[str(dim)] = res

    sims_plain = q_vecs_plain @ engine.embeddings_full.T
    plain_res = eval_scores(sims_plain, df, valid_queries)

    # 5. Breakdown by script type & language (2048-d with instruction)
    full_details = matryoshka_results["2048"]["details"]
    by_lang = {}
    for lang in sorted(set(d["lang"] for d in full_details)):
        sub = [d for d in full_details if d["lang"] == lang]
        by_lang[lang] = {
            "n": len(sub),
            "hit1": round(sum(1 for d in sub if d["first_rank"] == 1) / len(sub) * 100, 1),
            "hit5": round(sum(1 for d in sub if d["first_rank"] is not None) / len(sub) * 100, 1),
            "avg_top1_sim": round(float(np.mean([d["top1_score"] for d in sub])), 3),
        }

    # 6. Out-of-Domain (OOD) rejection threshold calibration
    in_max = np.max(q_vecs_instr @ engine.embeddings_full.T, axis=1)
    ood_max = np.max(ood_vecs_instr @ engine.embeddings_full.T, axis=1)
    best_thr = 0.58
    best_f1 = -1.0
    ood_sweep = []
    for thr in np.round(np.arange(0.50, 0.70, 0.02), 2):
        tp = int(np.sum(ood_max < thr))   # correctly rejected OOD
        fn = int(np.sum(ood_max >= thr))  # missed OOD
        fp = int(np.sum(in_max < thr))    # falsely rejected valid grocery item
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        ood_sweep.append({
            "threshold": float(thr),
            "ood_recall": round(rec * 100, 1),
            "in_domain_kept": round((len(in_max) - fp) / len(in_max) * 100, 1),
            "f1": round(f1 * 100, 1),
        })
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    failures = [d for d in full_details if d["first_rank"] is None or d["first_rank"] > 1]

    summary = {
        "catalog_size": len(df),
        "in_domain_queries": len(valid_queries),
        "ood_queries": len(OOD_QUERIES),
        "bm25": bm25_res,
        "param2_no_instruction_2048": {k: v for k, v in plain_res.items() if k != "details"},
        "param2_matryoshka": {
            dim: {k: v for k, v in r.items() if k != "details"}
            for dim, r in matryoshka_results.items()
        },
        "by_language_2048": by_lang,
        "ood_calibration": {
            "in_domain_mean_max_sim": round(float(np.mean(in_max)), 3),
            "in_domain_min_max_sim": round(float(np.min(in_max)), 3),
            "ood_mean_max_sim": round(float(np.mean(ood_max)), 3),
            "ood_max_max_sim": round(float(np.max(ood_max)), 3),
            "best_threshold": best_thr,
            "best_f1_pct": round(best_f1 * 100, 1),
            "sweep": ood_sweep,
        },
        "ood_examples": [
            {"query": q, "lang": lang, "max_sim": round(float(s), 4)}
            for (q, lang), s in zip(OOD_QUERIES, ood_max)
        ],
        "misses_top1": failures,
    }

    out_json = ROOT / "evaluation" / "results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp console summary
    print("\n================ BENCHMARK SUMMARY ================")
    print(f"BM25 Keyword Search        | Hit@1: {bm25_res['hit1']:5.1f}% | Hit@3: {bm25_res['hit3']:5.1f}% | Hit@5: {bm25_res['hit5']:5.1f}% | MRR@5: {bm25_res['mrr5']:.4f} | Zero-hit: {bm25_res['zero_result_queries']}/{n}")
    print(f"Param 2 (2048d, NO instr)  | Hit@1: {plain_res['hit1']:5.1f}% | Hit@3: {plain_res['hit3']:5.1f}% | Hit@5: {plain_res['hit5']:5.1f}% | MRR@5: {plain_res['mrr5']:.4f}")
    for dim in ["2048", "1024", "512", "256"]:
        r = matryoshka_results[dim]
        print(f"Param 2 ({dim:4s}d, +instr)   | Hit@1: {r['hit1']:5.1f}% | Hit@3: {r['hit3']:5.1f}% | Hit@5: {r['hit5']:5.1f}% | MRR@5: {r['mrr5']:.4f} | Index: {r['index_mb_fp16']:5.2f} MB")

    print("\n=== By Language (Param 2 2048d + instruction) ===")
    for lang, stats in by_lang.items():
        print(f"  {lang:10s} (n={stats['n']:2d}) | Hit@1: {stats['hit1']:5.1f}% | Hit@5: {stats['hit5']:5.1f}% | Mean Sim: {stats['avg_top1_sim']:.3f}")

    print("\n=== Out-of-Domain (OOD) Gate ===")
    print(f"  In-domain max sim: mean={summary['ood_calibration']['in_domain_mean_max_sim']} (min={summary['ood_calibration']['in_domain_min_max_sim']})")
    print(f"  OOD max sim:       mean={summary['ood_calibration']['ood_mean_max_sim']} (max={summary['ood_calibration']['ood_max_max_sim']})")
    print(f"  Optimal threshold: {best_thr:.2f} (OOD F1 = {best_f1*100:.1f}%)")

    print("\n=== Sample Top-1 Misses (for Honest Error Analysis) ===")
    for m in failures[:10]:
        print(f"  [{m['lang']}] {m['query']} -> #1 {m['top1_product']} ({m['top1_score']}) | first_rank={m['first_rank']}")

if __name__ == "__main__":
    main()
