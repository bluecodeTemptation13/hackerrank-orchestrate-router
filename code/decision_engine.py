"""
Combines the hard safety layer, personalization layer, and lightweight
text-pattern heuristics into a final (action, message_type, reason,
confidence, evidence_message_ids) decision.

This module is deliberately deterministic / rule-based so it can be unit
tested against dataset/sample_messages.csv before any LLM call is wired in
for the harder text/OCR/ASR reasoning cases (see llm_layer.py, added
separately).
"""
import re

import safety_rules as sr
import personalization_rules as pr

GREETING_TERMS = [
    r"\bgood morning\b", r"\bstay blessed\b", r"\bsmile today\b",
    r"\bpositive energy\b", r"\bbhagwan\b", r"\bshare blessings\b",
]
FORWARD_TERMS = [
    r"\bforward(ed)? (this|to)\b", r"\bfwd\b", r"\bsend to \d+ people\b",
    r"\bshare with (everyone|\d+)\b", r"\bdon'?t (ignore|break the chain)\b",
    r"\bsending to all\b",
]
MARKETPLACE_TERMS = [
    r"\bselling\b", r"\bpickup (near|this weekend)\b", r"\bdm if interested\b",
    r"\bprice final\b", r"\bbarely used\b", r"\bbought\b.*\b(last|month|year)\b",
    r"\bphotos? (for|attached)\b", r"\bwarehouse pickup\b", r"\bcash or upi\b",
]
PROMO_TERMS = MARKETPLACE_TERMS + [
    r"\b\d{1,3}% ?off\b", r"\breply stop\b", r"\bdiscount\b", r"\boffer\b",
    r"\bsale\b", r"\bvoucher\b", r"\bcoupon\b", r"\bcashback\b",
    r"\blimited (time|window)\b", r"\bclaim (today|now)\b",
]
PAYMENT_TERMS = [
    r"\bpayment due\b", r"\bprocessing fee\b", r"\bpay .*(today|now)\b",
    r"\bmaintenance\b.*\bpay\b", r"\btoken\b.*\bpay\b", r"\bloan approved\b",
    r"\bpenalty\b", r"\bclearance amount\b", r"\bchallan\b",
]
EVENT_TERMS = [
    r"\bschool\b", r"\bconsent\b", r"\bfield trip\b", r"\bappointment\b",
    r"\bbooking\b", r"\bconfirmed\b", r"\bclass\b", r"\bevent\b",
    r"\bform is open\b", r"\bsheet\b", r"\bsign up\b", r"\bregister\b",
    r"\bcircular\b", r"\bcultural night\b",
]
URGENT_OPERATIONAL_TERMS = [
    r"\bwater pressure\b", r"\bgate\b.*\b(block|shift)\b", r"\bfire alarm\b",
    r"\bwithin \d+ min\b", r"\bin \d+ min(ute)?s?\b",
    r"\bescalation\b", r"\bincident\b", r"\bemergency\b",
    r"\b(come|join|call|decide)\b.*\bright now\b", r"\bneed you\b",
]
DEADLINE_TERMS = [
    r"\beod\b", r"\basap\b", r"\blast[- ]minute\b", r"\bpulled to\b",
    r"\bneed\b.*\btoday\b", r"\bclose the\b.*\b(note|deal)\b",
    r"\bbefore\b.*\b\d{1,2}(:\d{2})?\s?(am|pm)\b",
    r"\bleaving \d+ min(ute)?s? early\b", r"\bchange for today\b",
]
TIME_URGENCY_CUES = [
    r"\btoday\b", r"\bright now\b", r"\bexpected to reach\b", r"\bexpire[sd]?\b",
    r"\bbefore the scheduled time\b", r"\b\d{1,2}(:\d{2})?\s?(am|pm)\b",
    r"\bwithin \d+ (min|minutes|hour|hours)\b",
]


def _match(patterns, text_lower):
    return any(re.search(p, text_lower) for p in patterns)


def classify_message_type(msg, business_row, risk):
    text = (msg.get("message_text") or "").lower()
    conv_type = msg.get("conversation_type")

    if risk.get("unverified") and (risk.get("domain_mismatch") or risk.get("high_reports")):
        if _match(PROMO_TERMS, text):
            return "spam"
        return "scam"

    if conv_type == "business":
        if _match(PAYMENT_TERMS, text):
            return "payment"
        if _match(EVENT_TERMS, text) and not _match(PROMO_TERMS, text):
            return "event"
        if _match(PROMO_TERMS, text):
            return "promotion"
        return "business_update"

    if _match(FORWARD_TERMS, text):
        return "forward"
    if _match(GREETING_TERMS, text):
        return "greeting"
    if _match(PAYMENT_TERMS, text):
        return "payment"
    if _match(PROMO_TERMS, text):
        return "promotion"
    if _match(DEADLINE_TERMS, text) or _match(URGENT_OPERATIONAL_TERMS, text) or has_urgent_now(text):
        return "urgent"
    if _match(EVENT_TERMS, text):
        return "event"
    if not text and msg.get("media_type") in ("voice", "image"):
        return "personal"
    if not text:
        return "unknown"
    return "personal"


NEGATION_WINDOW = re.compile(r"\b(don'?t|do not|no need|not)\b")


def has_urgent_now(text_lower):
    """'now' as an urgency cue, but not when negated ('don't call now')."""
    for m in re.finditer(r"\bnow\b", text_lower):
        window = text_lower[max(0, m.start() - 30):m.start()]
        if NEGATION_WINDOW.search(window):
            continue
        return True
    return False


def has_time_urgency(text_lower):
    return _match(TIME_URGENCY_CUES, text_lower) or has_urgent_now(text_lower)


def is_admin_sender(ds, group_id, sender_user_id):
    if not group_id or not sender_user_id:
        return False
    gm = ds.get_group_member(group_id, sender_user_id)
    return gm is not None and getattr(gm, "role", "") == "admin"


def decide(ds, msg: dict) -> dict:
    """
    msg: dict with keys matching messages.csv columns for one row.
    Returns dict with action, message_type, reason, confidence,
    evidence_message_ids (semicolon-joined string).
    """
    user_id = msg["user_id"]
    business_id = msg.get("business_id") or None
    group_id = msg.get("group_id") or None
    sender_user_id = msg.get("sender_user_id") or None
    text = msg.get("message_text") or ""
    created_at = msg.get("created_at") or ""

    business_row = ds.get_business(business_id) if business_id else None

    # ---- Layer 1: hard safety --------------------------------------------
    hard = sr.evaluate_hard_safety(text, business_row)
    if hard is not None:
        rep = pr.repetition_signal(ds, user_id, sender_user_id, business_id, text)
        hard["evidence_message_ids"] = (
            ";".join(rep["evidence_ids"]) if rep["evidence_ids"] else "none"
        )
        return hard

    risk = sr.business_risk_flags(business_row) if business_row is not None else {
        "unverified": False, "domain_mismatch": False, "new_domain": False, "high_reports": False
    }
    message_type = classify_message_type(msg, business_row, risk)

    # Unverified + risky business that slipped past layer 1 (no explicit
    # credential ask, but still spammy/scam-flavored) -> mute.
    if risk.get("unverified") and (risk.get("domain_mismatch") and risk.get("high_reports")):
        rep = pr.repetition_signal(ds, user_id, sender_user_id, business_id, text)
        return {
            "action": "mute",
            "message_type": "scam" if message_type == "scam" else "spam",
            "reason": (
                "The sender is an unverified business using a domain that "
                "doesn't match its official one and has a high recent "
                "report rate."
            ),
            "confidence": 0.83,
            "evidence_message_ids": (
                ";".join(rep["evidence_ids"]) if rep["evidence_ids"] else "none"
            ),
        }

    rep = pr.repetition_signal(ds, user_id, sender_user_id, business_id, text)
    evidence = ";".join(rep["evidence_ids"]) if rep["evidence_ids"] else "none"

    # ---- conversation-type specific personalization ------------------------
    if msg.get("conversation_type") == "group" and group_id:
        gs = pr.group_signal(ds, group_id, user_id, text)
        if gs["muted"] and not gs["mentioned"]:
            action = "mute" if rep["mostly_ignored"] or message_type in (
                "greeting", "forward", "promotion"
            ) else "digest"
            return {
                "action": action,
                "message_type": message_type,
                "reason": (
                    "The user has muted this group and is not directly "
                    "mentioned, so this is held back rather than "
                    "interrupting them."
                ),
                "confidence": 0.8,
                "evidence_message_ids": evidence,
            }
        if message_type in ("greeting", "forward") and (
            rep["mostly_ignored"] or rep["repeat_count"] >= 2
        ):
            return {
                "action": "mute",
                "message_type": message_type,
                "reason": (
                    "The sender has a pattern of repeated forwards or "
                    "greetings that this user usually ignores."
                ),
                "confidence": 0.84,
                "evidence_message_ids": evidence,
            }
        if message_type == "urgent" or gs["mentioned"]:
            return {
                "action": "notify",
                "message_type": message_type if message_type in ("urgent", "personal") else "personal",
                "reason": (
                    "A same-day operational update or a direct mention in "
                    "an active group is likely to need the user's "
                    "attention now."
                ),
                "confidence": 0.87,
                "evidence_message_ids": evidence,
            }
        if message_type == "event":
            admin = is_admin_sender(ds, group_id, sender_user_id)
            urgent_now = admin and has_time_urgency(text.lower())
            return {
                "action": "notify" if urgent_now else "digest",
                "message_type": "event",
                "reason": (
                    "A group admin sent a same-day operational update the "
                    "user is likely to need immediately."
                    if urgent_now else
                    "Useful group/event information without an immediate action requirement."
                ),
                "confidence": 0.86 if urgent_now else 0.83,
                "evidence_message_ids": evidence,
            }
        if message_type == "promotion":
            action = "mute" if rep["mostly_ignored"] else "digest"
            return {
                "action": action,
                "message_type": "promotion",
                "reason": "A marketplace-style offer; relevance depends on the user's engagement history.",
                "confidence": 0.82,
                "evidence_message_ids": evidence,
            }
        # default group fallback
        return {
            "action": "digest",
            "message_type": message_type,
            "reason": "Safe group content without urgency or risk signals; can be reviewed later.",
            "confidence": 0.78,
            "evidence_message_ids": evidence,
        }

    if msg.get("conversation_type") == "business":
        rel = pr.business_relationship_signal(ds, user_id, business_id)
        if rel["opted_out"] or rel["dismiss_heavy"]:
            preserved_type = message_type if message_type in ("promotion", "spam", "scam") else "promotion"
            return {
                "action": "mute",
                "message_type": preserved_type,
                "reason": "The user has opted out of or repeatedly dismissed similar messages from this business.",
                "confidence": 0.82,
                "evidence_message_ids": evidence,
            }
        if message_type in ("business_update", "payment", "event") and rel["has_relationship"]:
            fatigue = pr.fatigue_signal(ds, user_id, created_at)
            urgent_now = has_time_urgency(text.lower()) and not fatigue["high_load"]
            return {
                "action": "notify" if urgent_now else "digest",
                "message_type": message_type,
                "reason": (
                    "A verified business is sending an update that matches "
                    "the user's recent relationship history."
                    if urgent_now else
                    "A verified business is sending a legitimate but non-urgent update."
                ),
                "confidence": 0.88 if urgent_now else 0.82,
                "evidence_message_ids": evidence,
            }
        if message_type == "promotion":
            action = "digest" if rel["allows_promotions"] or rel["has_relationship"] else "mute"
            return {
                "action": action,
                "message_type": "promotion",
                "reason": (
                    "Promotional content; routed based on whether the user "
                    "has an active opt-in relationship with this business."
                ),
                "confidence": 0.8,
                "evidence_message_ids": evidence,
            }
        return {
            "action": "digest",
            "message_type": message_type,
            "reason": "A legitimate but non-urgent update from a business sender.",
            "confidence": 0.78,
            "evidence_message_ids": evidence,
        }

    # ---- personal conversation_type ---------------------------------------
    if message_type == "urgent":
        return {
            "action": "notify",
            "message_type": "urgent",
            "reason": "A direct message with an explicit deadline or escalation.",
            "confidence": 0.86,
            "evidence_message_ids": evidence,
        }
    if not sender_user_id:
        # unknown first contact, no obvious risk or urgency
        return {
            "action": "digest",
            "message_type": "unknown",
            "reason": "The sender is unfamiliar, but the message shows no urgency, payment pressure, or safety risk.",
            "confidence": 0.78,
            "evidence_message_ids": "none",
        }
    return {
        "action": "digest",
        "message_type": message_type if message_type != "personal" else "personal",
        "reason": "A message from a known contact with no urgent action or safety relevance.",
        "confidence": 0.79,
        "evidence_message_ids": evidence,
    }