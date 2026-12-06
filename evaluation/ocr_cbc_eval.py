"""Scores the blood-report reader (Tesseract OCR -> Groq extraction -> flags) on testing/cbc_test_set/.

For every synthetic report it runs process_blood_report_bytes (the same function the API uses) and compares
each of the 13 CBC parameters with testing/cbc_test_set/truth.json:
- value correct: within 1% of the expected value after unit normalisation
- flag correct: low / normal / high matches the expected flag
Usage (from the repository root, after python testing/make_cbc_test_set.py):
    python evaluation/ocr_cbc_eval.py
Cost: one gpt-oss-20b call per report on Groq (8,000 tokens/min); reports are spaced by --pause seconds.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ocr_pipeline.ocr_main import process_blood_report_bytes  # noqa: E402

SET = os.path.join(ROOT, "testing", "cbc_test_set")


def close(a, b, rel=0.01):
    return a is not None and b is not None and abs(a - b) <= rel * max(abs(b), 1e-9) + 1e-9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=float, default=15)
    parser.add_argument("--only", default=None, help="one report file name")
    args = parser.parse_args()
    truth = json.load(open(os.path.join(SET, "truth.json")))
    reports, totals = [], {"values": 0, "value_ok": 0, "flag_ok": 0, "abnormal": 0, "abnormal_caught": 0, "false_flags": 0}
    for i, (fname, t) in enumerate(truth.items()):
        if args.only and fname != args.only:
            continue
        if reports:
            time.sleep(args.pause)
        started = time.time()
        out = process_blood_report_bytes(open(os.path.join(SET, fname), "rb").read(), fname)
        secs = round(time.time() - started, 1)
        if "error" in out:
            print(f"{fname}: ERROR {out['error']}")
            reports.append({"file": fname, "error": out["error"]})
            continue
        rows, flags = [], out.get("flags", {})
        for key, exp in t["values"].items():
            got = flags.get(key) or {}
            v_ok, f_ok = close(got.get("value"), exp["value"]), got.get("flag") == exp["flag"]
            rows.append({"param": key, "expected": exp, "got": {"value": got.get("value"), "flag": got.get("flag"),
                         "range": [got.get("reference_low"), got.get("reference_high")], "range_source": got.get("range_source")},
                         "value_ok": v_ok, "flag_ok": f_ok})
            totals["values"] += 1
            totals["value_ok"] += v_ok
            totals["flag_ok"] += f_ok
            if exp["flag"] != "normal":
                totals["abnormal"] += 1
                totals["abnormal_caught"] += got.get("flag") == exp["flag"]
            elif got.get("flag") in ("low", "high"):
                totals["false_flags"] += 1
        n = len(rows)
        print(f"{fname:30} {secs:5}s  values {sum(r['value_ok'] for r in rows)}/{n}  flags {sum(r['flag_ok'] for r in rows)}/{n}"
              f"  sex={out.get('patient', {}).get('gender')} age={out.get('patient', {}).get('age')}")
        for r in rows:
            if not (r["value_ok"] and r["flag_ok"]):
                print(f"    {r['param']:12} expected {r['expected']['value']} {r['expected']['flag']:6} | got {r['got']['value']} "
                      f"{r['got']['flag']} range {r['got']['range']} ({r['got']['range_source']})")
        reports.append({"file": fname, "seconds": secs, "rows": rows, "abnormalities": out.get("other_abnormalities")})
    summary = {k: totals[k] for k in totals}
    if totals["values"]:
        summary.update({"value_accuracy": round(totals["value_ok"] / totals["values"], 3),
                        "flag_accuracy": round(totals["flag_ok"] / totals["values"], 3),
                        "abnormal_sensitivity": round(totals["abnormal_caught"] / max(1, totals["abnormal"]), 3)})
    print("SUMMARY", json.dumps(summary))
    out_path = os.path.join(ROOT, "evaluation", "results", "ocr_cbc_eval.json")
    json.dump({"summary": summary, "reports": reports}, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
