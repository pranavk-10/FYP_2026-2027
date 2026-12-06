"""
Sets and evaluates the quote-relevance rule in multi_agent/verification.py (direct / related / irrelevant).

Data: evaluation/quote_relevance_labels.json, hand-labelled guideline quote / claim pairs from saved Evidence-Checker
turns. Real debates rarely quote a passage about another condition, so the script also builds mismatched pairs (a
claim about one condition with a quote about another), labelled irrelevant, and reports them separately.

Method
- The rule (verification.relevance_label) has one threshold, DIRECT_TERM_OVERLAP. It is chosen by grid search;
  leave-one-out cross-validation (threshold chosen without the held-out pair) gives the accuracy to report.
- Baseline: the knowledge base's embedding model (multilingual-e5-large) alone, i.e. one similarity threshold for
  direct vs not, also leave-one-out, plus its AUROC. This is why the rule uses no embedding (see verification.py).
- Caveat: the rule itself (condition list, generic words) was written while reading these pairs, so the
  leave-one-out figure protects the threshold, not the rule. A fresh test on pairs from new debates, labelled
  before scoring, is in evaluation/results/quote_relevance_fresh_test.json when it has been run.

Run:  python evaluation/quote_relevance_eval.py       (the e5 baseline needs PINECONE_API_KEY; skipped without it)
Out:  evaluation/results/quote_relevance_eval.json
"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "multi_agent"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))
import verification as V  # noqa: E402

LABELS = ("direct", "related", "irrelevant")
GRID_OVERLAP = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]


def mismatched_pairs(pairs, n=20):
    """Claim about condition A + quote about a different condition B, labelled irrelevant."""
    out, used = [], set()
    quotes = [p for p in pairs if V._concepts(p["quote"])]
    for i, p in enumerate(pairs):
        cc = V._concepts(p["claim"])
        if not cc:
            continue
        for j in range(len(quotes)):
            q = quotes[(i * 7 + j) % len(quotes)]
            if q["quote"] not in used and not (V._concepts(q["quote"]) & cc) and \
                    not (V._concepts(q["claim"]) & cc):
                used.add(q["quote"])
                out.append({"id": f"m{len(out) + 1}", "claim": p["claim"], "quote": q["quote"],
                            "label": "irrelevant", "note": "constructed mismatch", "source": "constructed"})
                break
        if len(out) >= n:
            break
    return out


def predict(f, overlap):
    saved = V.DIRECT_TERM_OVERLAP
    V.DIRECT_TERM_OVERLAP = overlap
    try:
        return V.relevance_label(f)
    finally:
        V.DIRECT_TERM_OVERLAP = saved


def score(items, overlap):
    """(accuracy, precision of 'direct') for one threshold."""
    preds = [predict(it["features"], overlap) for it in items]
    acc = sum(p == it["label"] for p, it in zip(preds, items)) / len(items)
    said = [it for p, it in zip(preds, items) if p == "direct"]
    prec = sum(it["label"] == "direct" for it in said) / len(said) if said else 0.0
    return acc, prec


def best_overlap(items):
    # accuracy first; ties go to the more precise 'direct' calls (a false 'direct' counts an unrelated quote as
    # guideline support), then to the stricter threshold
    return max(GRID_OVERLAP, key=lambda t: (*score(items, t), t))


def report(items, preds):
    conf = {t: Counter() for t in LABELS}
    for it, p in zip(items, preds):
        conf[it["label"]][p] += 1
    acc = sum(p == it["label"] for p, it in zip(preds, items)) / len(items)
    binary = sum((p == "direct") == (it["label"] == "direct") for p, it in zip(preds, items)) / len(items)
    per = {}
    for t in LABELS:
        tp = conf[t][t]
        pred_t = sum(conf[x][t] for x in LABELS)
        true_t = sum(conf[t].values())
        per[t] = {"precision": round(tp / pred_t, 3) if pred_t else None,
                  "recall": round(tp / true_t, 3) if true_t else None, "n": true_t}
    return {"n": len(items), "accuracy": round(acc, 3), "direct_vs_not_accuracy": round(binary, 3),
            "per_label": per, "confusion (true -> predicted)": {t: dict(conf[t]) for t in LABELS}}


def auroc(scores, positives):
    pos = [s for s, y in zip(scores, positives) if y]
    neg = [s for s, y in zip(scores, positives) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg)) if pos and neg else None


def e5_baseline(items):
    """multilingual-e5-large similarity alone: AUROC and leave-one-out accuracy of direct vs not."""
    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

        def embed(texts, kind):
            out = []
            for i in range(0, len(texts), 90):
                out += [e["values"] for e in pc.inference.embed(
                    model="multilingual-e5-large", inputs=texts[i:i + 90],
                    parameters={"input_type": kind, "truncate": "END"})]
            return out
        claims, quotes = embed([it["claim"] for it in items], "query"), embed([it["quote"] for it in items], "passage")
    except Exception as e:
        return {"skipped": f"{type(e).__name__}: {str(e)[:120]}"}
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (sum(x * x for x in a) ** .5 * sum(y * y for y in b) ** .5)  # noqa: E731,E501
    sims = [cos(a, b) for a, b in zip(claims, quotes)]
    direct = [it["label"] == "direct" for it in items]
    grid = sorted(set(round(s, 3) for s in sims))

    def acc(idx, t):
        return sum((sims[i] >= t) == direct[i] for i in idx) / len(idx)
    loo = 0
    for i in range(len(items)):
        rest = [j for j in range(len(items)) if j != i]
        t = max(grid, key=lambda g: acc(rest, g))
        loo += (sims[i] >= t) == direct[i]
    by_label = {lab: sorted(s for s, it in zip(sims, items) if it["label"] == lab) for lab in LABELS}
    return {"auroc_direct_vs_not": round(auroc(sims, direct), 3),
            "leave_one_out_direct_vs_not_accuracy": round(loo / len(items), 3),
            "majority_class_accuracy": round(max(sum(direct), len(direct) - sum(direct)) / len(direct), 3),
            "similarity_by_label": {lab: {"min": round(s[0], 3), "median": round(s[len(s) // 2], 3),
                                          "max": round(s[-1], 3)} for lab, s in by_label.items() if s}}


def main():
    data = json.load(open(os.path.join(ROOT, "evaluation", "quote_relevance_labels.json"), encoding="utf-8"))
    real = data["pairs"]
    constructed = mismatched_pairs(real)
    items = real + constructed
    for it in items:
        it["features"] = V.relevance_features(it["quote"], it["claim"])

    final = best_overlap(items)
    loo = [predict(it["features"], best_overlap(items[:i] + items[i + 1:])) for i, it in enumerate(items)]
    in_use = [V.relevance_label(it["features"]) for it in items]
    real_idx = [i for i, it in enumerate(items) if it["source"] != "constructed"]
    con_idx = [i for i, it in enumerate(items) if it["source"] == "constructed"]
    sub = lambda preds, idx: ([items[i] for i in idx], [preds[i] for i in idx])  # noqa: E731

    result = {
        "chosen_DIRECT_TERM_OVERLAP": final,
        "in_verification_py": V.DIRECT_TERM_OVERLAP,
        "data": {"real_pairs": len(real), "constructed_mismatches": len(constructed),
                 "labels": dict(Counter(it["label"] for it in items))},
        "leave_one_out_real_pairs": report(*sub(loo, real_idx)),
        "leave_one_out_constructed": report(*sub(loo, con_idx)),
        "leave_one_out_all": report(items, loo),
        "rule_as_in_verification_py_all": report(items, in_use),
        "threshold_sensitivity (accuracy, direct precision)": {str(t): [round(x, 3) for x in score(items, t)]
                                                               for t in GRID_OVERLAP},
        "e5_similarity_only_baseline": e5_baseline(items),
        "errors_leave_one_out": [
            {"id": it["id"], "label": it["label"], "predicted": p, "claim_kind": it["features"]["claim_kind"],
             "shared_conditions": it["features"]["shared_conditions"], "term_overlap": it["features"]["term_overlap"],
             "claim": it["claim"][:120], "quote": it["quote"][:120]}
            for it, p in zip(items, loo) if p != it["label"]],
    }
    out = os.path.join(ROOT, "evaluation", "results", "quote_relevance_eval.json")
    json.dump(result, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"chosen DIRECT_TERM_OVERLAP = {final} (verification.py uses {V.DIRECT_TERM_OVERLAP})")
    for k in ("leave_one_out_real_pairs", "leave_one_out_constructed", "leave_one_out_all",
              "rule_as_in_verification_py_all"):
        r = result[k]
        print(f"{k:34s} n={r['n']:3d}  3-class {r['accuracy']:.3f}  direct-vs-not {r['direct_vs_not_accuracy']:.3f}"
              f"  direct precision {r['per_label']['direct']['precision']}")
    print("e5 baseline:", {k: v for k, v in result["e5_similarity_only_baseline"].items() if k != "similarity_by_label"})
    print("saved", out)


if __name__ == "__main__":
    main()
