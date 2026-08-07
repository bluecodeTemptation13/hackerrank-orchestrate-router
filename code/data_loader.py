"""
Loads all dataset/*.csv files and builds convenient lookup indices used by
the rule engine and (later) the LLM/media reasoning layer.

Deterministic, no network calls, no hardcoded per-message answers.
"""
import os
import pandas as pd


class Dataset:
    def __init__(self, dataset_dir: str):
        self.dir = dataset_dir

        self.messages = self._read("messages.csv")
        self.sample_messages = self._read("sample_messages.csv", required=False)
        self.users = self._read("users.csv").set_index("user_id", drop=False)
        self.groups = self._read("groups.csv").set_index("group_id", drop=False)
        self.group_members = self._read("group_members.csv")
        self.business_accounts = self._read("business_accounts.csv").set_index(
            "business_id", drop=False
        )
        self.user_business_history = self._read("user_business_history.csv")
        self.message_history = self._read("message_history.csv")
        self.message_events = self._read("message_events.csv")
        self.images = self._read("images.csv", required=False)
        self.voice_notes = self._read("voice_notes.csv", required=False)
        self.daily_notification_summary = self._read(
            "daily_notification_summary.csv", required=False
        )

        self._build_indices()

    def _read(self, fname, required=True):
        path = os.path.join(self.dir, fname)
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(f"Required dataset file missing: {path}")
            return pd.DataFrame()
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        return df

    def _build_indices(self):
        # group_members indexed by (group_id, user_id)
        gm = self.group_members
        self.group_member_idx = {
            (r.group_id, r.user_id): r for r in gm.itertuples()
        } if not gm.empty else {}

        # user_business_history indexed by (user_id, business_id)
        ubh = self.user_business_history
        self.ubh_idx = {
            (r.user_id, r.business_id): r for r in ubh.itertuples()
        } if not ubh.empty else {}

        # message_events indexed by (user_id, message_id) -> row
        me = self.message_events
        self.event_idx = {
            (r.user_id, r.message_id): r for r in me.itertuples()
        } if not me.empty else {}

        # message_history grouped for fast lookup by user_id, and by
        # (sender_user_id or business_id) for cross-user pattern matches.
        mh = self.message_history
        self.history_by_user = {}
        self.history_by_sender = {}
        self.history_by_business = {}
        if not mh.empty:
            for r in mh.itertuples():
                self.history_by_user.setdefault(r.user_id, []).append(r)
                if getattr(r, "sender_user_id", ""):
                    self.history_by_sender.setdefault(r.sender_user_id, []).append(r)
                if getattr(r, "business_id", ""):
                    self.history_by_business.setdefault(r.business_id, []).append(r)

    # ---- convenience getters -------------------------------------------------
    def get_user(self, user_id):
        return self.users.loc[user_id] if user_id in self.users.index else None

    def get_group(self, group_id):
        return self.groups.loc[group_id] if group_id in self.groups.index else None

    def get_business(self, business_id):
        return (
            self.business_accounts.loc[business_id]
            if business_id in self.business_accounts.index
            else None
        )

    def get_group_member(self, group_id, user_id):
        return self.group_member_idx.get((group_id, user_id))

    def get_user_business_history(self, user_id, business_id):
        return self.ubh_idx.get((user_id, business_id))

    def get_event(self, user_id, message_id):
        return self.event_idx.get((user_id, message_id))