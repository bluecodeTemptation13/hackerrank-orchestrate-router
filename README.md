# Message Notification Router - HackerRank Orchestrate (August 2026)

A personalized WhatsApp notification router built as a solution to the
**HackerRank Orchestrate** hackathon's Message Notification Router
challenge. See `code/README.md` for the full architecture, setup, and
evaluation details.

## About HackerRank Orchestrate

HackerRank Orchestrate is a 24-hour solo hackathon where participants
build an AI-powered system to a given real-world challenge using any AI
coding tool of their choice, then defend their design in a 30-minute AI
Judge interview. This edition's challenge: build a WhatsApp notification
router that personally decides whether each incoming message should
interrupt the user now, wait, or be muted.

## This Solution's Results

- **93.33%** action accuracy / **86.67%** message_type accuracy —
  deterministic rule engine alone, zero LLM calls
- **96.67%** action accuracy / **90%** message_type accuracy — full
  pipeline (rules + Claude vision OCR + local Whisper ASR + narrow LLM
  refinement), validated against the labeled sample set

## Architecture & Approach

The system is **deterministic-first**: every decision that can be made
from structured data and pattern matching runs as plain, testable Python.
An LLM is only invoked where genuine judgment is unavoidable — reading an
image, transcribing audio, or resolving the small fraction of cases the
rule engine can't confidently call. The rule engine alone already reaches
93.33% action accuracy with zero LLM calls; the LLM layer is a targeted
addition, not the backbone.

The defining design choice is that **Layer 1 (hard safety) is final and
cannot be overridden by anything downstream, including the LLM layer**.
`messages.csv` contains planted prompt-injection payloads — text posing
as a "system note" instructing the router to mark itself `notify`. A
router that lets a later reasoning step re-evaluate a safety verdict is
exploitable by construction, so Layer 1 runs as pure pattern matching
with no LLM involved at all: there's nothing in it to manipulate.

```mermaid
flowchart TD
    A["dataset/messages.csv<br/>110 messages: text / image / voice"] --> B

    subgraph B["Media Enrichment (optional, fails soft)"]
        direction TB
        B1["Claude vision OCR<br/>→ images"]
        B2["local Whisper ASR<br/>→ voice notes"]
    end

    B --> C

    subgraph C["Layer 1 · Hard Safety — FINAL, no override"]
        direction TB
        C1["prompt-injection detection"]
        C2["OTP / credential + urgency pressure"]
        C3["advance-fee fraud<br/>(payment before proof)"]
    end

    C -- "flagged" --> Z["mute / scam<br/>(final, skips remaining layers)"]
    C -- "clear" --> D

    subgraph D["Layer 2 · Personalization"]
        direction TB
        D1["group mute state + @mention override"]
        D2["business verification + relationship history"]
        D3["repetition / engagement pattern"]
        D4["notification fatigue"]
    end

    D --> E

    subgraph E["Layer 3 · Decision Engine"]
        direction TB
        E1["message_type classification<br/>(11 categories)"]
        E2["negation-aware time-urgency detection"]
        E3["admin-sender + same-day heuristics"]
    end

    E --> F

    subgraph F["Layer 4 · LLM Refinement (optional)"]
        direction TB
        F1["narrow second opinion,<br/>ambiguous group 'event' rows only"]
        F2["can upgrade digest → notify,<br/>never downgrades a rule verdict"]
    end

    F --> G["dataset/output.csv<br/>message_id, action, message_type,<br/>reason, confidence, evidence_message_ids"]
    Z --> G
```

**Why rules-first instead of LLM-first**: an LLM call on every one of 110
rows is slower, costs money per run, and — the more important reason —
is far less auditable than a rule a human can read line by line and
reason about. When the AI Judge interview asks "why did this specific
message get muted," the answer for ~90% of rows is a named function in
`safety_rules.py` or `decision_engine.py`, not "the model decided."

**Why the LLM layer is narrow, not universal**: it's reserved for exactly
three things — OCR on images, ASR on voice notes, and a targeted
refinement pass for group "event" messages the rule engine routes to
`digest` without a clear same-day urgency signal (e.g. a school circular
that never says the literal word "today"). Everything else stays
deterministic.

## Message Notification Router

Build an AI-powered system for WhatsApp that decides which messages deserve immediate attention, which should wait, and which should be muted.

The system must reason over multimodal messages, including text messages, image posters/screenshots, and voice notes.

WhatsApp is noisy. A user can receive family chats, society notices, school updates, co-worker messages, business account promotions, image posters, voice notes, and scams in the same message stream. Treating every message the same creates two bad outcomes: important messages get missed, and unwanted or risky messages interrupt the user.

Read [`problem_statement.md`](./problem_statement.md) for the full task spec, input/output schema, allowed values, and submission format.

---

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── problem_statement.md              # Full challenge statement
├── README.md                         # You are here
├── code/                             # Solution source (see code/README.md)
│   ├── data_loader.py
│   ├── safety_rules.py
│   ├── personalization_rules.py
│   ├── decision_engine.py
│   ├── llm_layer.py
│   ├── main.py
│   ├── debug_api.py
│   └── evaluation/
│       └── main.py
└── dataset/
    ├── messages.csv                  # Messages to route
    ├── output.csv                    # Predictions (submitted)
    ├── sample_messages.csv           # Solved examples
    ├── users.csv                     # User notification behavior
    ├── groups.csv                    # Group metadata
    ├── group_members.csv             # User-group relationships
    ├── business_accounts.csv         # Business sender metadata
    ├── user_business_history.csv     # User-business history
    ├── message_history.csv           # Historical messages
    ├── message_events.csv            # User reactions to historical messages
    ├── images.csv                    # Image IDs and media file paths
    ├── voice_notes.csv               # Voice note IDs and media file paths
    ├── daily_notification_summary.csv
    └── media/
        ├── images/
        └── audio/
```

---

## What You Need to Build

For every row in `dataset/messages.csv`, produce one row in `output.csv` with:

| Column | Meaning |
|---|---|
| `message_id` | Incoming message ID |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit message category |
| `reason` | Short human-readable explanation |
| `confidence` | Number from `0` to `1` |
| `evidence_message_ids` | Historical message IDs used as evidence; write `none` if there is no useful evidence |

Your system should make personalized decisions using the provided message, user, group, business, media, and historical interaction data.
For image and voice-note messages, `images.csv` and `voice_notes.csv` only provide file paths; your system should inspect the media files themselves.

---

## Suggested Workflow

1. Inspect `dataset/sample_messages.csv` to understand the expected output format.
2. Load `dataset/messages.csv` and all relevant context files.
3. Build your routing system using any approach: LLMs, retrieval, rules, classifiers, agents, or hybrids.
4. Write predictions to `output.csv`.
5. Evaluate your approach on the solved sample rows before submitting.

You may use any language or runtime. Python, JavaScript, and TypeScript are all reasonable choices.

---

## Requirements

Your solution must:

- be runnable from the terminal
- read the provided files from `dataset/`
- produce a valid `output.csv`
- include one prediction for every `message_id` in `dataset/messages.csv`
- not use organizer-only files or hardcoded labels

If you use API keys or secrets, read them from environment variables. Never hardcode secrets in the repo.

---

## Evaluation

Your `output.csv` will be compared against hidden ground-truth labels.

The scoring will consider:

- correctness of `action`
- correctness of `message_type`
- usefulness and consistency of `reason`
- whether `evidence_message_ids` point to relevant historical messages
- reasonable confidence calibration

Strong systems will combine retrieval, structured metadata, behavioral history, safety checks, OCR/ASR handling, and contextual reasoning.

---

## Chat Transcript Logging

This repo includes an [`AGENTS.md`](./AGENTS.md) file for AI coding tools. It asks compatible tools to append conversation summaries to:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Upload this log as your chat transcript at submission time. Do not paste secrets into the chat.

---

## Submission

Submit the following files as instructed by HackerRank:

1. **Code zip**: full runnable solution, prompts/configs, README, and any evaluation files.
2. **Predictions CSV**: final `output.csv` for all rows in `dataset/messages.csv`.
3. **Chat transcript**: the `log.txt` described above.

Before submitting, confirm:

- `output.csv` has one row per row in `dataset/messages.csv`.
- `output.csv` has the exact required columns in the exact required order.
- Your runnable code and setup instructions are included in `code.zip`.
