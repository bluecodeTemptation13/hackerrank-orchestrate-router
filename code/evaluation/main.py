import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402
from data_loader import Dataset  # noqa: E402
from decision_engine import decide  # noqa: E402
from main import build_msg_dict, enrich_with_media, maybe_refine_event, LLM_AVAILABLE  # noqa: E402


def run_eval(dataset_dir):
    ds = Dataset(dataset_dir)
    samples = ds.sample_messages
    if samples.empty:
        print("No sample_messages.csv found.")
        return

    if not LLM_AVAILABLE:
        print("NOTE: ANTHROPIC_API_KEY not set -- scoring rules-only, "
              "OCR/ASR/refinement will not run for this eval pass.\n")

    total = len(samples)
    action_correct = 0
    type_correct = 0
    both_correct = 0
    rows = []

    for r in samples.itertuples():
        msg = build_msg_dict(r)
        msg, visual_risk = enrich_with_media(ds, msg, dataset_dir)
        pred = decide(ds, msg)
        if visual_risk:
            pred = dict(pred)
            pred["action"] = "mute"
            pred["message_type"] = "scam"
            pred["reason"] = "The attached image shows visual signs of a scam/phishing poster."
            pred["confidence"] = max(pred["confidence"], 0.85)
        else:
            pred = maybe_refine_event(ds, msg, pred)

        a_ok = pred["action"] == r.action
        t_ok = pred["message_type"] == r.message_type
        action_correct += a_ok
        type_correct += t_ok
        both_correct += a_ok and t_ok
        rows.append({
            "message_id": r.message_id,
            "expected_action": r.action,
            "pred_action": pred["action"],
            "action_ok": a_ok,
            "expected_type": r.message_type,
            "pred_type": pred["message_type"],
            "type_ok": t_ok,
            "pred_reason": pred["reason"],
        })

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print()
    print(f"Action accuracy:  {action_correct}/{total} = {action_correct/total:.2%}")
    print(f"Type accuracy:    {type_correct}/{total} = {type_correct/total:.2%}")
    print(f"Both correct:     {both_correct}/{total} = {both_correct/total:.2%}")


if __name__ == "__main__":
    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "..", "..", "dataset"
    )
    run_eval(dataset_dir)