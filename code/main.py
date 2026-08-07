"""
Entry point. Reads dataset/messages.csv, runs every row through the
decision engine, and writes dataset/output.csv with exactly the required
columns:

    message_id,action,message_type,reason,confidence,evidence_message_ids

Usage:
    python code/main.py [dataset_dir] [output_path]
"""
import csv
import os
import sys

from data_loader import Dataset
from decision_engine import decide, is_admin_sender
import llm_layer

REQUIRED_COLUMNS = [
    "message_id", "action", "message_type", "reason", "confidence",
    "evidence_message_ids",
]

LLM_AVAILABLE = bool(os.environ.get("ANTHROPIC_API_KEY"))


def build_msg_dict(row):
    return {
        "message_id": row.message_id,
        "user_id": row.user_id,
        "conversation_type": row.conversation_type,
        "group_id": row.group_id,
        "business_id": row.business_id,
        "sender_user_id": row.sender_user_id,
        "created_at": row.created_at,
        "message_text": row.message_text,
        "media_type": row.media_type,
        "media_id": row.media_id,
        "forwarded_count": row.forwarded_count,
    }


def enrich_with_media(ds, msg, dataset_dir):
    """
    Fills in msg['message_text'] from OCR (images) or ASR (voice notes) so
    the rest of the pipeline has real content to reason over. Returns
    (msg, visual_risk_flag). Fails soft: if no API key / no whisper, the
    message just keeps flowing through on structured signals alone, same
    as before this layer existed.
    """
    visual_risk = False
    media_type = msg.get("media_type")
    media_id = msg.get("media_id")
    if not media_id:
        return msg, visual_risk

    if media_type == "image" and not ds.images.empty:
        match = ds.images[ds.images.image_id == media_id]
        if not match.empty and LLM_AVAILABLE:
            path = os.path.join(dataset_dir, match.iloc[0]["file_path"])
            result = llm_layer.extract_image_content(path)
            if result["text"]:
                msg["message_text"] = (msg.get("message_text", "") + " " + result["text"]).strip()
            visual_risk = result["risk_flag"]

    elif media_type == "voice" and not ds.voice_notes.empty:
        match = ds.voice_notes[ds.voice_notes.voice_note_id == media_id]
        if not match.empty:
            path = os.path.join(dataset_dir, match.iloc[0]["file_path"])
            transcript = llm_layer.transcribe_audio(path)
            if transcript:
                msg["message_text"] = transcript

    return msg, visual_risk


def maybe_refine_event(ds, msg, pred):
    """
    Narrow, optional LLM second opinion for group 'event' messages the
    rule engine routed to digest without a clear same-day urgency cue.
    Only fires if an API key is configured; keeps the rule-based decision
    otherwise.
    """
    if not LLM_AVAILABLE:
        return pred
    if not (pred["message_type"] == "event" and pred["action"] == "digest"
            and msg.get("conversation_type") == "group"):
        return pred
    admin = is_admin_sender(ds, msg.get("group_id"), msg.get("sender_user_id"))
    refined = llm_layer.resolve_ambiguous_event({**msg, "_is_admin_sender": admin})
    if refined and refined["action"] == "notify":
        pred = dict(pred)
        pred["action"] = "notify"
        pred["reason"] = refined["reason"]
        pred["confidence"] = refined["confidence"]
    return pred


def run(dataset_dir: str, output_path: str):
    ds = Dataset(dataset_dir)
    if ds.messages.empty:
        raise RuntimeError(f"No messages found in {dataset_dir}/messages.csv")

    if not LLM_AVAILABLE:
        print("NOTE: ANTHROPIC_API_KEY not set -- running on structured rules only, "
              "no OCR/ASR/LLM refinement this run.")

    results = []
    errors = []
    for row in ds.messages.itertuples():
        msg = build_msg_dict(row)
        try:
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
        except Exception as e:  # noqa: BLE001 - never let one bad row kill the run
            errors.append((row.message_id, str(e)))
            pred = {
                "action": "digest",
                "message_type": "unknown",
                "reason": "Fallback: the router hit an unexpected error while scoring this message.",
                "confidence": 0.5,
                "evidence_message_ids": "none",
            }
        results.append({
            "message_id": row.message_id,
            "action": pred["action"],
            "message_type": pred["message_type"],
            "reason": pred["reason"],
            "confidence": round(float(pred["confidence"]), 2),
            "evidence_message_ids": pred["evidence_message_ids"],
        })

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(f"Wrote {len(results)} predictions to {output_path}")
    if errors:
        print(f"WARNING: {len(errors)} rows fell back to a default decision due to errors:")
        for mid, err in errors[:10]:
            print(f"  {mid}: {err}")

    from collections import Counter
    action_counts = Counter(r["action"] for r in results)
    type_counts = Counter(r["message_type"] for r in results)
    print(f"Action distribution: {dict(action_counts)}")
    print(f"Type distribution:   {dict(type_counts)}")


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "dataset")
    output_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(dataset_dir, "output.csv")
    run(dataset_dir, output_path)