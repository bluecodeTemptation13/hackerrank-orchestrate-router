"""
Personalization layer. Runs after the hard safety layer has cleared a
message (i.e. it's not an outright scam/injection). Produces a
recommendation the contextual/LLM layer can refine, plus the signals used
to justify it.
"""
import re
from datetime import datetime

from safety_rules import business_risk_flags


def _to_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _to_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def in_dnd_window(created_at: str, window: str) -> bool:
    if not window or "-" not in window:
        return False
    try:
        t = datetime.strptime(created_at.split(" ")[1], "%H:%M").time()
        start_s, end_s = window.split("-")
        start = datetime.strptime(start_s, "%H:%M").time()
        end = datetime.strptime(end_s, "%H:%M").time()
    except (ValueError, IndexError):
        return False
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end  # wraps past midnight


def is_directly_mentioned(message_text: str, user_id: str) -> bool:
    if not message_text or not user_id:
        return False
    return bool(re.search(rf"@{re.escape(user_id)}\b", message_text))


def group_signal(ds, group_id, user_id, message_text):
    """Returns dict with muted, is_admin_sender-ish context, engagement."""
    gm = ds.get_group_member(group_id, user_id)
    group = ds.get_group(group_id)
    muted = bool(_to_int(getattr(gm, "group_muted_by_user", "0"))) if gm is not None else False
    mentioned = is_directly_mentioned(message_text, user_id)
    group_type = getattr(group, "group_type", "") if group is not None else ""
    return {
        "muted": muted,
        "mentioned": mentioned,
        "group_type": group_type,
        "member_row": gm,
    }


def business_relationship_signal(ds, user_id, business_id):
    ubh = ds.get_user_business_history(user_id, business_id)
    if ubh is None:
        return {"has_relationship": False, "opted_out": False, "allows_promotions": False,
                "dismiss_heavy": False}
    opted_out = bool(getattr(ubh, "promotions_opted_out_at", ""))
    allows = str(getattr(ubh, "allows_promotions", "0")) == "1"
    opened = _to_int(getattr(ubh, "messages_opened_30d", "0"))
    dismissed = _to_int(getattr(ubh, "messages_dismissed_30d", "0"))
    dismiss_heavy = dismissed > 0 and dismissed >= opened
    return {
        "has_relationship": True,
        "opted_out": opted_out,
        "allows_promotions": allows,
        "dismiss_heavy": dismiss_heavy,
        "why": getattr(ubh, "why_user_knows_account", ""),
    }


def repetition_signal(ds, user_id, sender_user_id, business_id, message_text):
    """
    Look at message_history for near-identical content from the same
    sender/business to this same user, and check message_events outcomes.
    Returns (evidence_ids, mostly_ignored: bool, mostly_engaged: bool).
    """
    candidates = []
    pool = ds.history_by_user.get(user_id, [])
    norm_target = _normalize(message_text)
    for row in pool:
        same_sender = sender_user_id and getattr(row, "sender_user_id", "") == sender_user_id
        same_business = business_id and getattr(row, "business_id", "") == business_id
        similar_text = norm_target and _normalize(row.message_text) == norm_target
        if same_sender or same_business or similar_text:
            candidates.append(row)

    evidence_ids = []
    ignored = 0
    engaged = 0
    for row in candidates[:5]:
        evidence_ids.append(row.message_id)
        ev = ds.get_event(user_id, row.message_id)
        if ev is None:
            continue
        if _to_int(getattr(ev, "message_opened", "0")) == 1 and (
            _to_int(getattr(ev, "message_replied", "0")) == 1
        ):
            engaged += 1
        if _to_int(getattr(ev, "notification_dismissed", "0")) == 1 or _to_int(
            getattr(ev, "muted_after_message", "0")
        ) == 1 or _to_int(getattr(ev, "message_reported", "0")) == 1:
            ignored += 1

    return {
        "evidence_ids": evidence_ids,
        "mostly_ignored": ignored > engaged and ignored > 0,
        "mostly_engaged": engaged > 0 and engaged >= ignored,
        "repeat_count": len(candidates),
    }


def _normalize(text):
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def fatigue_signal(ds, user_id, created_at):
    """Recent notification load / dismiss rate for this user, used only as
    a tie-breaker for borderline cases."""
    df = ds.daily_notification_summary
    if df.empty:
        return {"high_load": False, "dismiss_rate": 0.0}
    date = created_at.split(" ")[0]
    row = df[(df.user_id == user_id) & (df.date == date)]
    if row.empty:
        recent = df[df.user_id == user_id]
        if recent.empty:
            return {"high_load": False, "dismiss_rate": 0.0}
        sent = recent["notifications_sent"].astype(int).mean()
        dismissed = recent["notifications_dismissed"].astype(int).mean()
    else:
        sent = _to_int(row.iloc[0]["notifications_sent"])
        dismissed = _to_int(row.iloc[0]["notifications_dismissed"])
    rate = dismissed / sent if sent else 0.0
    return {"high_load": sent >= 9 and rate >= 0.4, "dismiss_rate": rate}


def user_report_history(ds, user_id):
    u = ds.get_user(user_id)
    if u is None:
        return 0
    return _to_int(getattr(u, "messages_reported_30d", "0"))