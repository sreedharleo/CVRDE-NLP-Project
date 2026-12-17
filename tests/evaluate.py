import sys
from pathlib import Path

import yaml

# Allow running directly as `python tests/evaluate.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.buckets.filler import NLPPipeline


def main() -> None:
    data_path = ROOT / "tests" / "test_data.yaml"
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = yaml.safe_load(f)["cases"]

    pipeline = NLPPipeline(ROOT / "config")

    total_in_scope = 0
    correct_in_scope = 0
    total_slots = 0
    correct_slots = 0

    off_topic_total = 0
    off_topic_rejected = 0

    classify_times = []
    extract_times = []
    total_times = []
    misclassified = []

    for expected_bucket, items in dataset.items():
        for entry in items:
            text = entry["text"]
            res = pipeline.process_text(text)

            classify_times.append(res.timings_ms.classify)
            extract_times.append(res.timings_ms.extract)
            total_times.append(res.timings_ms.total)

            if expected_bucket == "general_unclear":
                off_topic_total += 1
                if res.bucket == "general_unclear":
                    off_topic_rejected += 1
                else:
                    misclassified.append((expected_bucket, res.bucket, res.confidence, text))
            else:
                total_in_scope += 1
                if res.bucket == expected_bucket:
                    correct_in_scope += 1
                else:
                    misclassified.append((expected_bucket, res.bucket, res.confidence, text))

                expected_slots = entry.get("expected_slots", {})
                for k, v in expected_slots.items():
                    total_slots += 1
                    actual = res.template.get(k)
                    if actual is not None and str(actual).lower() == str(v).lower():
                        correct_slots += 1

    bucket_acc = (correct_in_scope / total_in_scope * 100.0) if total_in_scope else 0.0
    slot_acc = (correct_slots / total_slots * 100.0) if total_slots else 0.0
    reject_rate = (off_topic_rejected / off_topic_total * 100.0) if off_topic_total else 0.0

    avg_clf = sum(classify_times) / len(classify_times)
    avg_ext = sum(extract_times) / len(extract_times)
    avg_tot = sum(total_times) / len(total_times)

    print("=== Peaches NLP Pipeline Evaluation ===")
    print(f"In-scope bucket accuracy : {correct_in_scope}/{total_in_scope} ({bucket_acc:.1f}%)")
    print(f"Slot-filling accuracy    : {correct_slots}/{total_slots} ({slot_acc:.1f}%)")
    print(f"Off-topic rejection rate : {off_topic_rejected}/{off_topic_total} ({reject_rate:.1f}%)")
    print(f"Avg latency (classify)   : {avg_clf:.2f} ms")
    print(f"Avg latency (extract)    : {avg_ext:.2f} ms")
    print(f"Avg latency (total)      : {avg_tot:.2f} ms")

    if misclassified:
        print("\nMisclassified / leaked cases:")
        for exp, got, conf, txt in misclassified:
            print(f"  expected={exp} got={got} (conf={conf}) | {txt}")


if __name__ == "__main__":
    main()
