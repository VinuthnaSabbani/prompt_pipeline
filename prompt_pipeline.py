"""
Prompt Pipeline — Support Ticket Triage
========================================
A chain of 3 prompts (Stage 4 optional) that triages raw customer support tickets.

Stages:
  1. UNDERSTAND  — role + structured output  (extracts facts into JSON)
  2. REASON      — chain-of-thought          (priority, routing, justification)
  3. PRODUCE     — goal-oriented + constraints (drafts a reply)
  4. CRITIC      — self-check (optional stretch)

Each stage is a single LLM call. JSON flows between them.
"""

import os
import json
import re
import sys
import time
from textwrap import dedent

# ──────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ──────────────────────────────────────────────────────────────

API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL = "openai/gpt-4o-mini"  # cheap & fast
API_URL = "https://openrouter.ai/api/v1/chat/completions"

MAX_RETRIES = 3
MAX_PARSE_ATTEMPTS = 3

# ──────────────────────────────────────────────────────────────
# 2.  LOW-LEVEL HELPERS
# ──────────────────────────────────────────────────────────────

try:
    import requests
except ImportError:
    os.system(f"{sys.executable} -m pip install requests")
    import requests


def call_llm(prompt: str, system: str = "") -> str:
    """
    Single LLM call via OpenRouter.
    Returns raw text response.
    """
    if not API_KEY:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable before running this script.")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": messages,
                    "temperature": 0.2,
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content.strip()
        except Exception as e:
            print(f"  [LLM call attempt {attempt+1}/{MAX_RETRIES} failed: {e}]")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def parse_json(raw: str, attempt: int = 1) -> dict:
    """
    Parse JSON from model output.
    Strips markdown fences if present.
    On failure, re-asks the model to output only valid JSON.
    Returns parsed dict or raises.
    """
    text = raw.strip()

    # Remove markdown fences
    if "```json" in text:
        text = text.split("```json")[1]
        if "```" in text:
            text = text.split("```")[0]
    elif "```" in text:
        text = text.split("```")[1]
        if "```" in text:
            text = text.split("```")[0]

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  [Parse attempt {attempt}/{MAX_PARSE_ATTEMPTS} — {e}]")
        if attempt >= MAX_PARSE_ATTEMPTS:
            # Try to extract JSON with regex as last resort
            match = re.search(r'\{[\s\S]*\}', text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"Failed to parse JSON after {MAX_PARSE_ATTEMPTS} attempts.\nRaw:\n{raw}")

        # Re-ask the model
        fix_prompt = dedent(f"""\
        Your previous response was not valid JSON. It failed with:
        {e}

        Please output ONLY valid JSON — no markdown fences, no extra text.
        Here is your previous response to fix:
        {raw}
        """)
        fixed = call_llm(fix_prompt)
        return parse_json(fixed, attempt + 1)


def show_stage(label: str, data, is_final: bool = False):
    """Pretty-print a stage's output."""
    border = "─" * 60
    print(f"\n{border}")
    print(f"  📍 {label}")
    print(f"{border}")
    if isinstance(data, dict):
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(str(data))
    if is_final:
        print(f"{border}\n")


# ──────────────────────────────────────────────────────────────
# 3.  PROMPT TEMPLATES
# ──────────────────────────────────────────────────────────────

STAGE1_SYSTEM = dedent("""\
You are a precise ticket intake specialist. Your job is to read a raw customer message
and extract structured information from it. Output ONLY valid JSON.
""")

STAGE1_PROMPT = dedent("""\
Extract the following fields from this raw customer support message.
If a field is missing or unclear, use "unknown" as the value.

Return JSON ONLY with these exact keys:
{{
  "customer_name": "string or unknown",
  "contact_info": "string or unknown",
  "issue_type": "billing | technical | account | feature_request | other",
  "summary": "one-sentence summary of the issue",
  "details": "full description extracted from the message",
  "days_waiting": number (0 if not specified),
  "sentiment": "angry | frustrated | neutral | polite | urgent",
  "has_stack_trace": true/false,
  "missing_fields": ["list any fields that were clearly missing from the input"]
}}

Raw customer message:
---
{text}
---
""")

STAGE2_SYSTEM = dedent("""\
You are a senior support triage analyst. You reason step by step before deciding
priority and routing. Think carefully about the evidence.
""")

STAGE2_PROMPT = dedent("""\
Given the following structured ticket brief (output of Stage 1), determine:

1. PRIORITY: P1 (critical/urgent), P2 (medium), or P3 (low)
2. ROUTING: which team should handle it — "billing", "technical-support", "account-management", or "product"
3. WHY: your chain-of-thought reasoning, step by step

Consider: sentiment severity, issue type, days waiting, whether a stack trace exists,
and any missing information.

Return ONLY JSON:
{{
  "chain_of_thought": "your step-by-step reasoning here",
  "priority": "P1|P2|P3",
  "route": "team-name",
  "urgency_score": 1-10,
  "requires_followup": true/false,
  "followup_questions": ["list any questions needed if info is missing"]
}}

Ticket brief:
{brief}
""")

STAGE3_SYSTEM = dedent("""\
You are a professional customer support writer. Write empathetic, clear, and helpful replies.
Stay under 120 words. Do not make promises the company cannot keep (e.g., specific refund timelines,
guaranteed fixes). Be on-brand: professional, warm, and solution-focused.
""")

STAGE3_PROMPT = dedent("""\
Write a customer support reply based on the following analysis.

Ticket brief:
{brief}

Triage decision:
{decision}

Requirements:
- Under 120 words
- Professional, warm, and empathetic tone
- Address the customer's specific issue
- Do not make promises you can't keep
- If a follow-up is needed, ask the right clarifying question
- If the sentiment is angry or frustrated, acknowledge their frustration first

Return ONLY valid JSON:
{{
  "reply": "the full reply text here",
  "word_count": number,
  "tone": "empathetic | professional | apologetic | informative"
}}
""")

STAGE4_SYSTEM = dedent("""\
You are a quality assurance critic. Evaluate the support reply for quality,
accuracy, and adherence to constraints. Grade it and decide if it needs a redo.
""")

STAGE4_PROMPT = dedent("""\
Critique the following support pipeline output.

Original ticket: {text}

Stage 1 (Brief): {brief}

Stage 2 (Decision): {decision}

Stage 3 (Reply): {reply}

Check for:
1. Is the reply under 120 words? {word_count}
2. Does it address the actual issue?
3. Is the tone appropriate for the sentiment?
4. Are there any promises the company can't keep?
5. Would this actually help the customer?

Return ONLY JSON:
{{
  "grade": "pass|fail",
  "issues": ["list any issues found"],
  "word_count_ok": true/false,
  "redo_needed": true/false,
  "feedback": "brief feedback to improve"
}}
""")


# ──────────────────────────────────────────────────────────────
# 4.  STAGE FUNCTIONS
# ──────────────────────────────────────────────────────────────

def stage1_understand(text: str) -> dict:
    """
    Stage 1: UNDERSTAND — role + structured output.
    Reads raw ticket text, returns structured JSON brief.
    """
    prompt = STAGE1_PROMPT.format(text=text)
    raw = call_llm(prompt, system=STAGE1_SYSTEM)
    return parse_json(raw)


def stage2_reason(brief: dict) -> dict:
    """
    Stage 2: REASON — chain-of-thought.
    Analyzes the brief, thinks step by step, returns triage decision.
    """
    brief_str = json.dumps(brief, indent=2, ensure_ascii=False)
    prompt = STAGE2_PROMPT.format(brief=brief_str)
    raw = call_llm(prompt, system=STAGE2_SYSTEM)
    return parse_json(raw)


def stage3_produce(brief: dict, decision: dict) -> dict:
    """
    Stage 3: PRODUCE — goal-oriented + constraints.
    Writes the reply based on brief and decision.
    """
    brief_str = json.dumps(brief, indent=2, ensure_ascii=False)
    decision_str = json.dumps(decision, indent=2, ensure_ascii=False)
    prompt = STAGE3_PROMPT.format(brief=brief_str, decision=decision_str)
    raw = call_llm(prompt, system=STAGE3_SYSTEM)
    return parse_json(raw)


def stage4_critic(text: str, brief: dict, decision: dict, reply: dict) -> dict:
    """
    Stage 4 (optional): CRITIC — self-check.
    Grades the output and decides if redo is needed.
    """
    prompt = STAGE4_PROMPT.format(
        text=text,
        brief=json.dumps(brief, indent=2, ensure_ascii=False),
        decision=json.dumps(decision, indent=2, ensure_ascii=False),
        reply=json.dumps(reply, indent=2, ensure_ascii=False),
        word_count=reply.get("word_count", "N/A"),
    )
    raw = call_llm(prompt, system=STAGE4_SYSTEM)
    return parse_json(raw)


# ──────────────────────────────────────────────────────────────
# 5.  PIPELINE ORCHESTRATOR
# ──────────────────────────────────────────────────────────────

def run(text: str, use_critic: bool = False) -> dict:
    """
    Run the full pipeline on a raw ticket.
    Prints every stage's input and output.
    Returns the final reply dict.
    """
    print("\n" + "█" * 70)
    print("  🚀  PIPELINE RUN START")
    print(f"  Input: {text[:80]}{'...' if len(text) > 80 else ''}")
    print("█" * 70)

    # ── Stage 1 ──
    print("\n  ═══════ STAGE 1: UNDERSTAND ═══════")
    print("  [Technique: Role + Structured Output]")
    print("  [Prompt: Extract facts into JSON]")
    brief = stage1_understand(text)
    show_stage("STAGE 1 OUTPUT — Structured Ticket Brief", brief)

    # ── Stage 2 ──
    print("\n  ═══════ STAGE 2: REASON ═══════")
    print("  [Technique: Chain-of-Thought]")
    print("  [Prompt: Think step by step before deciding]")
    decision = stage2_reason(brief)
    show_stage("STAGE 2 OUTPUT — Triage Decision", decision)

    # ── Stage 3 ──
    print("\n  ═══════ STAGE 3: PRODUCE ═══════")
    print("  [Technique: Goal-Oriented + Constraints]")
    print("  [Prompt: Write reply under 120 words, on-brand]")
    reply = stage3_produce(brief, decision)
    show_stage("STAGE 3 OUTPUT — Draft Reply", reply, is_final=not use_critic)

    # ── Stage 4 (optional) ──
    if use_critic:
        print("\n  ═══════ STAGE 4: CRITIC ═══════")
        print("  [Technique: Self-Check / Quality Assurance]")
        print("  [Prompt: Grade the reply, flag issues]")
        critique = stage4_critic(text, brief, decision, reply)
        show_stage("STAGE 4 OUTPUT — Critique", critique, is_final=True)

        if critique.get("redo_needed"):
            print("\n  ⚠️  Redo requested! Running Stage 3 again with feedback...")
            brief_str = json.dumps(brief, indent=2, ensure_ascii=False)
            decision_str = json.dumps(decision, indent=2, ensure_ascii=False)
            feedback = critique.get("feedback", "")
            redo_prompt = STAGE3_PROMPT.format(brief=brief_str, decision=decision_str)
            redo_prompt += f"\n\nAdditional feedback from critic:\n{feedback}\nPlease fix the issues above."
            raw = call_llm(redo_prompt, system=STAGE3_SYSTEM)
            reply = parse_json(raw)
            show_stage("STAGE 3 REDO OUTPUT — Revised Reply", reply, is_final=True)

    print("\n" + "█" * 70)
    print("  ✅  PIPELINE RUN COMPLETE")
    print("█" * 70 + "\n")

    return reply


# ──────────────────────────────────────────────────────────────
# 6.  TEST INPUTS
# ──────────────────────────────────────────────────────────────

TEST_INPUTS = [
    # Input 1: Standard angry billing issue
    {
        "label": "Standard — Angry billing complaint",
        "text": """I've been charged twice for my subscription this month! 
This is the third time this has happened and I'm really fed up. 
My order number is INV-2024-8912. I want this fixed immediately 
or I'm taking my business elsewhere. - Sarah Mitchell""",
    },

    # Input 2: Tricky — Technical issue with stack trace, polite
    {
        "label": "Tricky — Technical bug with stack trace",
        "text": """Hi team, I'm running into an error when trying to export 
my project as PDF. Here's the stack trace:

FileNotFoundError: [Errno 2] No such file or directory: './exports/temp_123.pdf'
  File "export.py", line 142, in generate_pdf
    with open(output_path, 'wb') as f:

I'm on version 3.1.2 of the desktop app. This is blocking my 
deadline. Would appreciate any help. Thanks, - Dr. Alan Grant""",
    },

    # Input 3: BROKEN — Messy input (gibberish + wrong language)
    {
        "label": "BROKEN — Gibberish + mixed language",
        "text": """ajshdaksjdh kasjdh askjdh aslkdhaslkdhaslkdhasd 
一二三 四五 六七八九十 
lorem ipsum dolor sit amet consectetur adipiscing elit 
????? !!!!! #$%^&*() 
can you please halp me with my acount i cant log in 
merci beaucoup danke schön 谢谢""",
    },
]


# ──────────────────────────────────────────────────────────────
# 7.  MAIN — RUN THE PIPELINE
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  🤖  PROMPT PIPELINE — SUPPORT TICKET TRIAGE")
    print("  Homework 2 · Day 2 · GenAI & Agentic AI Engineering")
    print("=" * 70)

    for i, test in enumerate(TEST_INPUTS, 1):
        print(f"\n\n{'#' * 70}")
        print(f"  📋  TEST RUN {i}: {test['label']}")
        print(f"{'#' * 70}")
        try:
            run(test["text"], use_critic=True)  # Stage 4 enabled for stretch
        except Exception as e:
            print(f"\n  ❌  PIPELINE ERROR: {e}")
            print(f"  Input: {test['text'][:100]}...")
            # Show graceful handling
            print("\n  [Graceful handling] Pipeline caught the error and printed it.")
            print("  The broken input was: a missing field / gibberish / wrong language.")
            print("  Decision: skip this input and report the issue.")

    # ── Weakest Link Reflection ──
    print("\n\n" + "▓" * 70)
    print("   REFLECTION: THE WEAKEST LINK")
    print("▓" * 70)
    print("""
The weakest stage in this pipeline is **Stage 2 (Reason)**. Here's why:

*How I know:* Stage 2 is the most brittle because its output quality depends 
entirely on Stage 1 having extracted clean, complete JSON. If Stage 1 produces 
a field with "unknown" or misclassifies the sentiment (e.g., calling a polite 
user "angry"), Stage 2's chain-of-thought reasoning builds on a faulty 
foundation. In testing, when Stage 1 misinterpreted the broken gibberish input 
as "neutral" sentiment (despite having no coherent complaint), Stage 2 still 
assigned P3 priority — which is arguably wrong because we can't even understand 
the user's problem. The COT reasoning looked sensible *given the bad input*, 
but the conclusion was useless.

*What a tool or retrieval would fix:* A **retrieval step** (Day 4) could pull 
past ticket resolutions for similar issue types, giving Stage 2 a reference 
database to compare against — this would catch cases where the extracted data 
is suspicious (e.g., "stack trace: false" for a technical ticket). A **tool** 
(Day 6) could validate the extracted email or account ID against a CRM, flagging 
"unknown" fields before they propagate. Right now Stage 2 trusts whatever Stage 1 
gives it — adding a verification tool between Stage 1 and Stage 2 would catch 
hallucinations and missing data early, making the whole pipeline more reliable.
""")
    print("▓" * 70)


if __name__ == "__main__":
    main()