"""
Prompt Pipeline — Web Interface
================================
Flask web app that wraps the pipeline with a clean UI.
"""

import json
import sys
import os

from flask import Flask, render_template_string, request, jsonify

# Import the pipeline functions
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_pipeline import (
    API_KEY, MODEL,
    stage1_understand, stage2_reason, stage3_produce, stage4_critic,
    call_llm, parse_json, STAGE3_PROMPT
)

app = Flask(__name__)

# ── HTML Template ──
TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prompt Pipeline — Support Ticket Triage</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f0f23;
            color: #e0e0e0;
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 900px; margin: 0 auto; }
        h1 {
            text-align: center;
            color: #00d4aa;
            font-size: 1.8rem;
            margin-bottom: 8px;
        }
        .subtitle {
            text-align: center;
            color: #888;
            font-size: 0.9rem;
            margin-bottom: 24px;
        }
        .card {
            background: #1a1a3e;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
            border: 1px solid #2a2a5e;
        }
        textarea {
            width: 100%;
            min-height: 140px;
            background: #0f0f23;
            color: #e0e0e0;
            border: 1px solid #3a3a6e;
            border-radius: 8px;
            padding: 12px;
            font-size: 0.95rem;
            font-family: inherit;
            resize: vertical;
        }
        textarea:focus { outline: none; border-color: #00d4aa; }
        .btn-row {
            display: flex;
            gap: 12px;
            margin-top: 12px;
            flex-wrap: wrap;
        }
        button {
            padding: 10px 24px;
            border: none;
            border-radius: 8px;
            font-size: 0.95rem;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.2s;
        }
        .btn-run {
            background: #00d4aa;
            color: #0f0f23;
        }
        .btn-run:hover { background: #00f0c0; transform: translateY(-1px); }
        .btn-run:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
        .btn-sample {
            background: #2a2a5e;
            color: #e0e0e0;
        }
        .btn-sample:hover { background: #3a3a7e; }
        .stage {
            margin-bottom: 12px;
            border-left: 3px solid #3a3a6e;
            padding-left: 16px;
        }
        .stage-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 6px;
        }
        .stage-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.5px;
        }
        .badge-1 { background: #ff6b6b; color: #fff; }
        .badge-2 { background: #ffa94d; color: #1a1a1a; }
        .badge-3 { background: #69db7c; color: #1a1a1a; }
        .badge-4 { background: #74c0fc; color: #1a1a1a; }
        .badge-redo { background: #da77f2; color: #fff; }
        .stage-title { font-weight: 600; color: #ccc; }
        .stage-tech { font-size: 0.8rem; color: #888; }
        .json-box {
            background: #0f0f23;
            border-radius: 6px;
            padding: 10px 14px;
            font-family: 'Cascadia Code', 'Fira Code', monospace;
            font-size: 0.8rem;
            line-height: 1.5;
            overflow-x: auto;
            white-space: pre-wrap;
            word-break: break-all;
            color: #a0d8ff;
        }
        .json-box .key { color: #ff9f43; }
        .json-box .string { color: #69db7c; }
        .json-box .number { color: #74c0fc; }
        .json-box .bool { color: #da77f2; }
        .reply-box {
            background: #0f0f23;
            border-radius: 6px;
            padding: 14px;
            font-size: 0.9rem;
            line-height: 1.6;
            white-space: pre-wrap;
            border-left: 3px solid #69db7c;
            color: #e0e0e0;
        }
        .status-pass { color: #69db7c; font-weight: 600; }
        .status-fail { color: #ff6b6b; font-weight: 600; }
        .word-count { font-size: 0.8rem; color: #888; }
        #loading {
            display: none;
            text-align: center;
            padding: 20px;
            color: #00d4aa;
        }
        .spinner {
            display: inline-block;
            width: 30px; height: 30px;
            border: 3px solid #2a2a5e;
            border-top-color: #00d4aa;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin-bottom: 8px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .error-box {
            background: #3e1a1a;
            border: 1px solid #ff6b6b;
            border-radius: 8px;
            padding: 14px;
            color: #ff9999;
            margin-top: 12px;
        }
        .preset-label {
            font-size: 0.85rem;
            color: #888;
            margin-top: 8px;
            margin-bottom: 4px;
        }
        .preset-btns {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .preset-btns button {
            font-size: 0.8rem;
            padding: 5px 12px;
            background: #1a1a3e;
            border: 1px solid #3a3a6e;
            color: #aaa;
        }
        .preset-btns button:hover { border-color: #00d4aa; color: #00d4aa; }
        .critic-fail {
            background: #2a1a1a;
            border-left: 3px solid #ff6b6b;
            padding: 8px 12px;
            margin-top: 6px;
            border-radius: 0 6px 6px 0;
        }
        .critic-pass {
            background: #1a2a1a;
            border-left: 3px solid #69db7c;
            padding: 8px 12px;
            margin-top: 6px;
            border-radius: 0 6px 6px 0;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>🔗 Prompt Pipeline</h1>
    <p class="subtitle">Support Ticket Triage · Stage 1 → 2 → 3 → 4 (Critic)</p>

    <div class="card">
        <label style="font-weight:600;margin-bottom:8px;display:block;">📝 Raw Customer Ticket</label>
        <textarea id="ticketInput" placeholder="Paste a customer support message here...">{{ input_text }}</textarea>
        <div class="preset-label">Quick samples:</div>
        <div class="preset-btns">
            <button onclick="loadPreset(1)">😤 Angry billing</button>
            <button onclick="loadPreset(2)">🔧 Technical bug</button>
            <button onclick="loadPreset(3)">💥 Broken/gibberish</button>
        </div>
        <div class="btn-row">
            <button class="btn-run" id="runBtn" onclick="runPipeline()">▶ Run Pipeline</button>
        </div>
    </div>

    <div id="loading">
        <div class="spinner"></div>
        <div>Running pipeline (4 LLM calls)…</div>
    </div>

    <div id="output"></div>
</div>

<script>
const PRESETS = {
    1: `I've been charged twice for my subscription this month! 
This is the third time this has happened and I'm really fed up. 
My order number is INV-2024-8912. I want this fixed immediately 
or I'm taking my business elsewhere. - Sarah Mitchell`,
    2: `Hi team, I'm running into an error when trying to export 
my project as PDF. Here's the stack trace:

FileNotFoundError: [Errno 2] No such file or directory: './exports/temp_123.pdf'
  File "export.py", line 142, in generate_pdf
    with open(output_path, 'wb') as f:

I'm on version 3.1.2 of the desktop app. This is blocking my 
deadline. Would appreciate any help. Thanks, - Dr. Alan Grant`,
    3: `ajshdaksjdh kasjdh askjdh aslkdhaslkdhaslkdhasd 
一二三 四五 六七八九十 
lorem ipsum dolor sit amet consectetur adipiscing elit 
????? !!!!! #$%^&*() 
can you please halp me with my acount i cant log in 
merci beaucoup danke schön 谢谢`
};

function loadPreset(n) {
    document.getElementById('ticketInput').value = PRESETS[n];
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function syntaxHighlight(json) {
    if (typeof json !== 'string') {
        json = JSON.stringify(json, null, 2);
    }
    json = escapeHtml(json);
    json = json.replace(/"(\w+)":/g, '<span class="key">"$1"</span>:');
    json = json.replace(/: "(.*?)"/g, ': <span class="string">"$1"</span>');
    json = json.replace(/: (\d+)/g, ': <span class="number">$1</span>');
    json = json.replace(/: (true|false)/g, ': <span class="bool">$1</span>');
    return json;
}

function stageHTML(num, label, technique, data, badgeClass) {
    const cls = badgeClass || 'badge-' + num;
    let content = '';
    if (data && data.reply) {
        content = `<div class="reply-box">${escapeHtml(data.reply)}</div>`;
        if (data.word_count) {
            content += `<div class="word-count">Word count: ${data.word_count}</div>`;
        }
        if (data.tone) {
            content += `<div class="word-count">Tone: ${data.tone}</div>`;
        }
    } else {
        content = `<div class="json-box">${syntaxHighlight(data)}</div>`;
    }
    return `<div class="stage">
        <div class="stage-header">
            <span class="stage-badge ${cls}">STAGE ${num}</span>
            <span class="stage-title">${label}</span>
            <span class="stage-tech">${technique}</span>
        </div>
        ${content}
    </div>`;
}

async function runPipeline() {
    const text = document.getElementById('ticketInput').value.trim();
    if (!text) { alert('Please enter a ticket message.'); return; }

    document.getElementById('runBtn').disabled = true;
    document.getElementById('loading').style.display = 'block';
    document.getElementById('output').innerHTML = '';

    try {
        const resp = await fetch('/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        const result = await resp.json();

        let html = '<div class="card"><h3 style="color:#00d4aa;margin-bottom:16px;">📋 Pipeline Results</h3>';

        // Stage 1
        html += stageHTML(1, 'Understand — Extract', '(Role + Structured Output)', result.stage1);

        // Stage 2
        html += stageHTML(2, 'Reason — Triage', '(Chain-of-Thought)', result.stage2);

        // Stage 3
        html += stageHTML(3, 'Produce — Draft Reply', '(Goal-Oriented + Constraints)', result.stage3);

        // Stage 4
        const s4 = result.stage4;
        let badgeCls = s4 && s4.grade === 'pass' ? 'badge-4' : 'badge-redo';
        html += stageHTML(4, 'Critic — Quality Check', '(Self-Check / QA)', s4, badgeCls);

        if (s4) {
            if (s4.grade === 'pass') {
                html += `<div class="critic-pass">✅ Grade: <span class="status-pass">PASS</span> — ${escapeHtml(s4.feedback || '')}</div>`;
            } else {
                html += `<div class="critic-fail">❌ Grade: <span class="status-fail">FAIL</span> — ${escapeHtml(s4.feedback || '')}`;
                if (result.stage3_redo) {
                    html += `<br><br>🔄 <strong>Redo triggered!</strong> Revised reply:</div>`;
                    html += stageHTML('3R', 'Redo — Revised Reply', '(With critic feedback)', result.stage3_redo, 'badge-redo');
                } else {
                    html += `</div>`;
                }
            }
            if (s4.issues && s4.issues.length > 0) {
                html += `<div style="margin-top:8px;font-size:0.85rem;color:#ff9999;">Issues: ${s4.issues.join('; ')}</div>`;
            }
        }

        html += '</div>';
        document.getElementById('output').innerHTML = html;
    } catch (err) {
        document.getElementById('output').innerHTML = `<div class="error-box">❌ Error: ${escapeHtml(err.message)}</div>`;
    } finally {
        document.getElementById('runBtn').disabled = false;
        document.getElementById('loading').style.display = 'none';
    }
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(TEMPLATE, input_text="")


@app.route("/run", methods=["POST"])
def run():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No input text provided"}), 400

    try:
        # Stage 1
        brief = stage1_understand(text)
        # Stage 2
        decision = stage2_reason(brief)
        # Stage 3
        reply = stage3_produce(brief, decision)
        # Stage 4
        critique = stage4_critic(text, brief, decision, reply)

        result = {
            "stage1": brief,
            "stage2": decision,
            "stage3": reply,
            "stage4": critique,
        }

        # Handle redo
        if critique.get("redo_needed"):
            brief_str = json.dumps(brief, indent=2, ensure_ascii=False)
            decision_str = json.dumps(decision, indent=2, ensure_ascii=False)
            feedback = critique.get("feedback", "")
            redo_prompt = STAGE3_PROMPT.format(brief=brief_str, decision=decision_str)
            redo_prompt += f"\n\nAdditional feedback from critic:\n{feedback}\nPlease fix the issues above."
            raw = call_llm(redo_prompt, system="You are a professional customer support writer.")
            reply_redo = parse_json(raw)
            result["stage3_redo"] = reply_redo

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    import webbrowser
    port = 5000
    webbrowser.open(f"http://localhost:{port}")
    print(f"\n🚀 Pipeline web app running at http://localhost:{port}")
    app.run(debug=False, port=port)