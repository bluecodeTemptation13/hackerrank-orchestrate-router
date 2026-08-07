"""
One-off diagnostic: makes a single, minimal Claude API call and prints
the real error if it fails, instead of the silent fail-soft behavior in
llm_layer.py. Run this after rotating your API key to confirm the key +
billing are actually working before trusting a full main.py run.

Usage: python code/debug_api.py
"""
import os

try:
    from dotenv import load_dotenv
    loaded = load_dotenv()
    print(f".env loaded: {loaded}")
except ImportError:
    print("python-dotenv not installed -- .env will NOT be read. Run: pip install python-dotenv")

key = os.environ.get("ANTHROPIC_API_KEY")
if not key:
    print("ANTHROPIC_API_KEY is not set in this terminal session or .env.")
    raise SystemExit(1)

print(f"Key detected, starts with: {key[:12]}... (length {len(key)})")

try:
    import anthropic
except ImportError:
    print("The 'anthropic' package isn't installed. Run: pip install anthropic")
    raise SystemExit(1)

client = anthropic.Anthropic(api_key=key)

try:
    resp = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=20,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    print("SUCCESS. Model replied:", text)
except anthropic.APIStatusError as e:
    print(f"API ERROR - status {e.status_code}")
    print("Message:", e.message)
    print("This is almost always a billing (insufficient credit) or invalid-key issue "
          "if status is 401 or 400; check console.anthropic.com/settings/billing.")
except Exception as e:  # noqa: BLE001 - diagnostic script, we want to see everything
    print("UNEXPECTED ERROR:", type(e).__name__, str(e))