import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from dotenv import load_dotenv

load_dotenv()

try:
    from groq import Groq
except Exception:  # lets the UI start even before requirements are installed
    Groq = None


APP_DIR = Path(__file__).parent
UPLOAD_DIR = APP_DIR / "uploads"
REPORT_DIR = APP_DIR / "reports"
UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

AUDIO_MODEL = os.getenv("GROQ_AUDIO_MODEL", "whisper-large-v3")
EVAL_MODEL = os.getenv("GROQ_EVAL_MODEL", "llama-3.3-70b-versatile")

app = FastAPI(title="Indian Language Sales Audio POC", version="0.1.0")


LANGUAGES = {
    "auto": "Auto detect",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "gu": "Gujarati",
    "bn": "Bengali",
    "pa": "Punjabi",
    "ur": "Urdu",
    "en": "English",
}


INDIAN_SALES_CONTEXT = """
This is a B2B mosquito net / home-fitment sales conversation in India. The audio may be in Hindi, Tamil, Telugu,
Kannada, Malayalam, Marathi, Gujarati, Bengali, Punjabi, Urdu, Indian English, or code-mixed speech.
Common business terms may include mosquito net, machhar dani, kosu valai, dealer, retailer, wholesale,
bulk order, margin, rate, quotation, sample, delivery, installation, warranty, discount, stock, advance,
payment, GST, transport, follow-up, conversion, order confirmation, certificate, ISO, PMB, pricing mind block,
Mix & Fix, calculator, fitment, door net, window net, 20 percent higher, 18 lakh installations,
after sales support, service, token advance, booking amount. Preserve business meaning.
""".strip()


class AnalysisResult(BaseModel):
    call_id: str
    created_at: str
    audio_file: str
    language: str
    audio_model: str
    eval_model: str
    original_transcript: Dict[str, Any]
    english_translation: Dict[str, Any]
    sales_report: Dict[str, Any]
    warnings: List[str] = []


def get_groq_client() -> Any:
    if Groq is None:
        raise HTTPException(status_code=500, detail="Groq package is not installed. Run: pip install -r requirements.txt")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set. Export your Groq API key and restart the server.")
    return Groq(api_key=api_key)


def safe_filename(name: str) -> str:
    name = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def model_to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    try:
        return json.loads(json.dumps(obj, default=str))
    except Exception:
        return {"text": str(obj)}


def seconds_to_timestamp(value: Any) -> str:
    try:
        total = int(float(value))
        return f"{total // 60:02d}:{total % 60:02d}"
    except Exception:
        return "00:00"


def compact_segments(transcript: Dict[str, Any], max_segments: int = 80) -> List[Dict[str, Any]]:
    segments = transcript.get("segments") or []
    output = []
    for seg in segments[:max_segments]:
        output.append(
            {
                "start": seconds_to_timestamp(seg.get("start", 0)),
                "end": seconds_to_timestamp(seg.get("end", 0)),
                "text": seg.get("text", "").strip(),
                "avg_logprob": seg.get("avg_logprob"),
                "no_speech_prob": seg.get("no_speech_prob"),
            }
        )
    return output


def detect_quality_warnings(transcript: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    segments = transcript.get("segments") or []
    low_conf = 0
    high_no_speech = 0
    for seg in segments:
        avg_logprob = seg.get("avg_logprob")
        no_speech_prob = seg.get("no_speech_prob")
        if isinstance(avg_logprob, (int, float)) and avg_logprob < -0.6:
            low_conf += 1
        if isinstance(no_speech_prob, (int, float)) and no_speech_prob > 0.5:
            high_no_speech += 1
    if low_conf:
        warnings.append(f"{low_conf} segment(s) have low ASR confidence. Review these timestamps before production use.")
    if high_no_speech:
        warnings.append(f"{high_no_speech} segment(s) may contain silence/noise rather than clear speech.")
    if not segments:
        warnings.append("No timestamped segments were returned. Check audio quality and response_format.")
    return warnings


def transcribe_original(client: Any, audio_path: Path, language: str) -> Dict[str, Any]:
    params = {
        "file": (audio_path.name, audio_path.read_bytes()),
        "model": AUDIO_MODEL,
        "prompt": INDIAN_SALES_CONTEXT,
        "response_format": "verbose_json",
        "temperature": 0.0,
    }
    if language and language != "auto":
        params["language"] = language
    result = client.audio.transcriptions.create(**params)
    return model_to_dict(result)


def translate_audio_to_english(client: Any, audio_path: Path) -> Dict[str, Any]:
    result = client.audio.translations.create(
        file=(audio_path.name, audio_path.read_bytes()),
        model="whisper-large-v3",  # translation is supported on large-v3
        prompt=INDIAN_SALES_CONTEXT,
        response_format="json",
        temperature=0.0,
    )
    return model_to_dict(result)



def normalize_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee the UI always receives a complete report shape."""
    metric_defs = {
        "self_and_company_intro": 10,
        "features_explained": 15,
        "certificate_mentioned": 10,
        "pricing_mind_block": 10,
        "mix_and_fix_calculator": 15,
        "twenty_percent_higher": 10,
        "eighteen_lakh_installation": 10,
        "after_sales_support": 10,
        "token_advance_pitched": 10,
    }
    report.setdefault("overall_score", 0)
    report.setdefault("conversion_probability", "Low")
    report.setdefault("summary", "No summary generated.")
    report.setdefault("metrics", {})
    for name, max_score in metric_defs.items():
        metric = report["metrics"].setdefault(name, {})
        metric.setdefault("score", 0)
        metric.setdefault("max_score", max_score)
        metric.setdefault("evidence", "Not found in transcript")
        metric.setdefault("timestamp", "Not found in transcript")
        metric.setdefault("comments", "")
    report.setdefault("positive_points", [])
    report.setdefault("missed_opportunities", [])
    report.setdefault("coaching_recommendations", [])
    report.setdefault("risk_flags", [])
    report.setdefault("next_best_action", "Review the transcript and retry analysis if needed.")
    return report


def repair_common_json_errors(text: str) -> str:
    """Small repair layer for common LLM JSON mistakes."""
    repaired = text.strip()
    repaired = re.sub(r"^```(?:json)?\s*", "", repaired)
    repaired = re.sub(r"\s*```$", "", repaired)

    # In the user's observed failure, a metric object ended with ] instead of }.
    repaired = repaired.replace('"comments": "The language clarity is good, but the content does not align with a sales conversation."]',
                                '"comments": "The language clarity is good, but the content does not align with a sales conversation."}')

    # Remove trailing commas before object/array close.
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    return repaired


def extract_json(text: str) -> Dict[str, Any]:
    text = repair_common_json_errors(text)
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = repair_common_json_errors(text[start : end + 1])
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return {
        "overall_score": 0,
        "conversion_probability": "Low",
        "summary": "Could not parse model output as JSON.",
        "raw_model_output": text,
        "metrics": {},
        "positive_points": [],
        "missed_opportunities": ["Model response was not valid JSON."],
        "coaching_recommendations": ["Retry analysis or simplify the prompt/transcript."],
        "risk_flags": ["Invalid JSON from evaluator model"],
        "next_best_action": "Retry the analysis with a cleaner transcript.",
    }


def analyze_sales_call(client: Any, original_transcript: Dict[str, Any], english_translation: Dict[str, Any]) -> Dict[str, Any]:
    segments = compact_segments(original_transcript)
    translation_text = english_translation.get("text", "")

    system_prompt = """
You are a senior sales quality analyst for a mosquito-net / home-fitment company. Return ONLY one valid JSON object. No markdown. No comments outside JSON.
Use double quotes for all JSON strings. Do not use trailing commas. Do not use square brackets for objects.
""".strip()

    user_prompt = f"""
Evaluate this B2B mosquito-net / home-fitment sales call using transcript evidence only.
Score each metric based ONLY on what is present in the transcript.

METRIC DEFINITIONS:
1. self_and_company_intro (max 10): The executive introduces themselves by name and clearly states the company name and what the company does.
2. features_explained (max 15): The executive explains product features — types of nets (velcro, frame, sliding, pleated), materials, models, customisation options.
3. certificate_mentioned (max 10): The executive mentions quality certifications, ISO standards, BIS marks, warranty certificates, or lab test reports.
4. pricing_mind_block (max 10): The executive uses the PMB technique — anchors a higher reference price first before revealing the actual (lower) price to set favourable expectations.
5. mix_and_fix_calculator (max 15): Using the Mix & Fix calculator, the executive explains all fitments individually for doors AND windows — sizes, quantities, pricing per fitment.
6. twenty_percent_higher (max 10): The executive mentions that the product quality, durability, or value is 20% higher compared to alternatives or competitors.
7. eighteen_lakh_installation (max 10): The executive mentions the company's track record of 18 lakh (1.8 million) installations as a trust / credibility signal.
8. after_sales_support (max 10): The executive discusses after-sales service — warranty support, maintenance, replacement policy, service visits, customer helpline.
9. token_advance_pitched (max 10): The executive pitches or asks for a token advance / booking amount to close the deal or confirm the order.

TIMESTAMPED ORIGINAL SEGMENTS:
{json.dumps(segments, ensure_ascii=False)}

ENGLISH TRANSLATION:
{translation_text}

Return exactly this JSON structure. Use numbers for scores. If evidence is missing, set score to 0 and use "Not found in transcript" for evidence.
{{
  "overall_score": 0,
  "conversion_probability": "Low",
  "summary": "short summary",
  "metrics": {{
    "self_and_company_intro": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "features_explained": {{"score": 0, "max_score": 15, "evidence": "", "timestamp": "", "comments": ""}},
    "certificate_mentioned": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "pricing_mind_block": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "mix_and_fix_calculator": {{"score": 0, "max_score": 15, "evidence": "", "timestamp": "", "comments": ""}},
    "twenty_percent_higher": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "eighteen_lakh_installation": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "after_sales_support": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}},
    "token_advance_pitched": {{"score": 0, "max_score": 10, "evidence": "", "timestamp": "", "comments": ""}}
  }},
  "positive_points": [],
  "missed_opportunities": [],
  "coaching_recommendations": [],
  "risk_flags": [],
  "next_best_action": ""
}}
""".strip()

    try:
        # Do NOT force response_format=json_object here. Some Groq models return HTTP 400
        # if their first attempt is almost-JSON but invalid. We parse and repair locally instead.
        response = client.chat.completions.create(
            model=EVAL_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        content = response.choices[0].message.content or "{}"
    except Exception as exc:
        # Groq JSON-mode errors sometimes include a useful failed_generation payload.
        content = str(exc)
        match = re.search(r"'failed_generation':\s*'(.*)'\}\}", content, flags=re.DOTALL)
        if match:
            content = match.group(1).encode("utf-8").decode("unicode_escape")

    return normalize_report(extract_json(content))


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return INDEX_HTML


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "groq_package_installed": Groq is not None,
        "groq_api_key_set": bool(os.getenv("GROQ_API_KEY")),
        "audio_model": AUDIO_MODEL,
        "eval_model": EVAL_MODEL,
    }


@app.post("/api/analyze")
async def analyze_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
) -> JSONResponse:
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language code")

    ext = Path(file.filename or "audio.wav").suffix.lower()
    if ext not in {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use mp3, wav, m4a, ogg, webm, flac, or mp4.")

    client = get_groq_client()
    call_id = str(uuid.uuid4())[:8]
    stored_name = f"{call_id}_{safe_filename(file.filename or 'audio.wav')}"
    audio_path = UPLOAD_DIR / stored_name

    with audio_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # This POC is designed for 1 min audio, but we do not hard-block longer files.
    try:
        original = transcribe_original(client, audio_path, language)
        english = translate_audio_to_english(client, audio_path)
        report = analyze_sales_call(client, original, english)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")

    warnings = detect_quality_warnings(original)
    if language == "auto":
        warnings.append("Language was auto-detected. For Indian-language accuracy, pass a language code when known, e.g. hi, ta, te.")

    result = AnalysisResult(
        call_id=call_id,
        created_at=datetime.utcnow().isoformat() + "Z",
        audio_file=stored_name,
        language=language,
        audio_model=AUDIO_MODEL,
        eval_model=EVAL_MODEL,
        original_transcript=original,
        english_translation=english,
        sales_report=report,
        warnings=warnings,
    )

    report_path = REPORT_DIR / f"{call_id}_report.json"
    report_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return JSONResponse(result.model_dump())


@app.get("/api/report/{call_id}")
def get_report(call_id: str) -> Dict[str, Any]:
    path = REPORT_DIR / f"{call_id}_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return json.loads(path.read_text(encoding="utf-8"))


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Indian Language Sales Audio POC</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #111c33;
      --panel-2: #17223b;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --accent-2: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
      --border: rgba(255,255,255,.12);
      --shadow: 0 20px 60px rgba(0,0,0,.35);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      background: radial-gradient(circle at top left, rgba(56,189,248,.18), transparent 35%), var(--bg);
      color: var(--text);
    }
    .container { max-width: 1180px; margin: 0 auto; padding: 32px 18px 64px; }
    .hero { display: grid; grid-template-columns: 1.15fr .85fr; gap: 24px; align-items: stretch; }
    @media (max-width: 900px) { .hero { grid-template-columns: 1fr; } }
    .card { background: linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.03)); border: 1px solid var(--border); border-radius: 22px; box-shadow: var(--shadow); }
    .intro { padding: 32px; }
    .eyebrow { color: var(--accent); font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-size: 12px; }
    h1 { font-size: clamp(32px, 4vw, 56px); line-height: 1.02; margin: 12px 0 16px; }
    .sub { color: var(--muted); font-size: 18px; line-height: 1.6; max-width: 820px; }
    .chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
    .chip { padding: 8px 11px; background: rgba(56,189,248,.1); border: 1px solid rgba(56,189,248,.25); color: #bae6fd; border-radius: 999px; font-size: 13px; }
    .upload { padding: 24px; }
    label { display: block; font-weight: 700; margin-bottom: 8px; }
    input[type="file"], select { width: 100%; padding: 13px; border-radius: 14px; color: var(--text); background: rgba(15,23,42,.85); border: 1px solid var(--border); }
    .field { margin-bottom: 16px; }
    .btn { width: 100%; border: 0; border-radius: 14px; padding: 14px 18px; font-weight: 800; color: #06111f; background: linear-gradient(90deg, #38bdf8, #22c55e); cursor: pointer; font-size: 16px; }
    .btn:disabled { opacity: .55; cursor: not-allowed; }
    .hint { color: var(--muted); font-size: 13px; line-height: 1.5; margin-top: 10px; }
    .status { margin-top: 14px; padding: 12px; border-radius: 14px; background: rgba(255,255,255,.05); color: var(--muted); min-height: 44px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 22px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .section { padding: 22px; }
    .section h2 { margin: 0 0 14px; font-size: 22px; }
    .score-wrap { display: flex; align-items: center; gap: 18px; }
    .score { width: 124px; height: 124px; border-radius: 50%; display: grid; place-items: center; background: conic-gradient(var(--accent-2) var(--p), rgba(255,255,255,.09) 0); position: relative; }
    .score::after { content: ""; position: absolute; inset: 10px; background: #101a30; border-radius: 50%; }
    .score span { position: relative; z-index: 1; font-size: 30px; font-weight: 900; }
    .summary { color: var(--muted); line-height: 1.55; }
    .metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
    @media (max-width: 700px) { .metrics { grid-template-columns: 1fr; } }
    .metric { padding: 14px; border-radius: 16px; border: 1px solid var(--border); background: rgba(255,255,255,.04); }
    .metric-top { display: flex; justify-content: space-between; gap: 12px; align-items: center; margin-bottom: 8px; }
    .metric-name { font-weight: 800; text-transform: capitalize; }
    .metric-score { color: #bbf7d0; font-weight: 900; }
    .metric small { color: var(--muted); line-height: 1.45; display: block; }
    .bar { height: 8px; background: rgba(255,255,255,.08); border-radius: 999px; overflow: hidden; margin: 10px 0; }
    .bar div { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); }
    pre { white-space: pre-wrap; word-break: break-word; background: rgba(0,0,0,.23); border: 1px solid var(--border); border-radius: 16px; padding: 14px; color: #d1d5db; max-height: 360px; overflow: auto; }
    ul { margin: 8px 0 0; padding-left: 20px; color: var(--muted); line-height: 1.6; }
    .warning { border-left: 4px solid var(--warn); padding: 10px 12px; border-radius: 10px; background: rgba(245,158,11,.09); color: #fde68a; margin-bottom: 8px; }
    .hidden { display: none; }
    .footer { margin-top: 24px; color: var(--muted); font-size: 13px; text-align: center; }
  </style>
</head>
<body>
  <main class="container">
    <div class="hero">
      <section class="card intro">
        <div class="eyebrow">Groq + Whisper Large V3 POC</div>
        <h1>Indian Language Sales Audio Analyzer</h1>
        <p class="sub">Upload a 1-minute mosquito-net B2B sales call. The app transcribes the original Indian language, translates to English, and generates an evidence-based sales quality report.</p>
        <div class="chips">
          <span class="chip">Hindi</span><span class="chip">Tamil</span><span class="chip">Telugu</span><span class="chip">Kannada</span><span class="chip">Malayalam</span><span class="chip">Code-mixed English</span>
        </div>
      </section>

      <section class="card upload">
        <form id="form">
          <div class="field">
            <label for="file">Audio file</label>
            <input id="file" name="file" type="file" accept="audio/*,.mp3,.wav,.m4a,.ogg,.webm,.flac,.mp4" required />
            <div class="hint">Recommended: clear 1-minute WAV/MP3/M4A. For best accuracy, use 16kHz mono audio.</div>
          </div>
          <div class="field">
            <label for="language">Language hint</label>
            <select id="language" name="language">
              <option value="auto">Auto detect</option>
              <option value="hi">Hindi</option>
              <option value="ta">Tamil</option>
              <option value="te">Telugu</option>
              <option value="kn">Kannada</option>
              <option value="ml">Malayalam</option>
              <option value="mr">Marathi</option>
              <option value="gu">Gujarati</option>
              <option value="bn">Bengali</option>
              <option value="pa">Punjabi</option>
              <option value="ur">Urdu</option>
              <option value="en">English</option>
            </select>
          </div>
          <button class="btn" id="submit" type="submit">Analyze Audio</button>
        </form>
        <div id="status" class="status">Ready. Make sure your backend has GROQ_API_KEY set.</div>
      </section>
    </div>

    <section id="results" class="hidden">
      <div class="grid">
        <div class="card section">
          <h2>Overall Report</h2>
          <div id="warnings"></div>
          <div class="score-wrap">
            <div id="scoreCircle" class="score" style="--p:0%"><span id="overallScore">0</span></div>
            <div>
              <strong>Conversion Probability</strong>
              <div id="conversion" class="summary">-</div>
              <p id="summary" class="summary"></p>
            </div>
          </div>
        </div>
        <div class="card section">
          <h2>Recommendations</h2>
          <strong>Positive points</strong><ul id="positive"></ul>
          <strong>Missed opportunities</strong><ul id="missed"></ul>
          <strong>Coaching</strong><ul id="coaching"></ul>
        </div>
      </div>

      <div class="card section" style="margin-top:18px">
        <h2>Metric Scorecard</h2>
        <div id="metrics" class="metrics"></div>
      </div>

      <div class="grid">
        <div class="card section">
          <h2>Original Transcript</h2>
          <pre id="original"></pre>
        </div>
        <div class="card section">
          <h2>English Translation</h2>
          <pre id="translation"></pre>
        </div>
      </div>
    </section>

    <div class="footer">POC limitation: speaker diarization is not included. For production, add pyannote/WhisperX diarization and human review for low-confidence segments.</div>
  </main>

<script>
const form = document.getElementById('form');
const submit = document.getElementById('submit');
const statusEl = document.getElementById('status');
const results = document.getElementById('results');

function setStatus(msg) { statusEl.textContent = msg; }
function list(el, arr) { el.innerHTML = ''; (arr || []).forEach(x => { const li = document.createElement('li'); li.textContent = x; el.appendChild(li); }); }
function titleCase(s) { return s.replaceAll('_',' ').replace(/\b\w/g, c => c.toUpperCase()); }
function fmtSegments(data) {
  const segs = data?.segments || [];
  if (!segs.length) return data?.text || JSON.stringify(data, null, 2);
  return segs.map(s => `${time(s.start)}-${time(s.end)}  ${s.text || ''}`).join('\n');
}
function time(v) { const n = Math.max(0, Math.floor(Number(v || 0))); return `${String(Math.floor(n/60)).padStart(2,'0')}:${String(n%60).padStart(2,'0')}`; }

function render(data) {
  const report = data.sales_report || {};
  const score = Number(report.overall_score || 0);
  document.getElementById('overallScore').textContent = score + '/100';
  document.getElementById('scoreCircle').style.setProperty('--p', score + '%');
  document.getElementById('conversion').textContent = report.conversion_probability || '-';
  document.getElementById('summary').textContent = report.summary || '';
  list(document.getElementById('positive'), report.positive_points || []);
  list(document.getElementById('missed'), report.missed_opportunities || []);
  list(document.getElementById('coaching'), report.coaching_recommendations || []);

  const warnings = document.getElementById('warnings');
  warnings.innerHTML = '';
  (data.warnings || []).forEach(w => { const div = document.createElement('div'); div.className = 'warning'; div.textContent = w; warnings.appendChild(div); });

  const metrics = document.getElementById('metrics');
  metrics.innerHTML = '';
  Object.entries(report.metrics || {}).forEach(([name, m]) => {
    const max = Number(m.max_score || 10);
    const val = Number(m.score || 0);
    const pct = max ? Math.max(0, Math.min(100, val / max * 100)) : 0;
    const div = document.createElement('div');
    div.className = 'metric';
    div.innerHTML = `
      <div class="metric-top"><div class="metric-name">${titleCase(name)}</div><div class="metric-score">${val}/${max}</div></div>
      <div class="bar"><div style="width:${pct}%"></div></div>
      <small><b>Evidence:</b> ${m.evidence || 'Not found'}</small>
      <small><b>Timestamp:</b> ${m.timestamp || '-'}</small>
      <small><b>Comments:</b> ${m.comments || ''}</small>`;
    metrics.appendChild(div);
  });

  document.getElementById('original').textContent = fmtSegments(data.original_transcript);
  document.getElementById('translation').textContent = data.english_translation?.text || JSON.stringify(data.english_translation, null, 2);
  results.classList.remove('hidden');
  results.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData(form);
  if (!fd.get('file') || !fd.get('file').name) { setStatus('Please select an audio file.'); return; }
  submit.disabled = true;
  setStatus('Uploading and analyzing... This may take 20-60 seconds depending on audio and network.');
  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Analysis failed');
    setStatus(`Completed. Call ID: ${data.call_id}`);
    render(data);
  } catch (err) {
    setStatus('Error: ' + err.message);
  } finally {
    submit.disabled = false;
  }
});
</script>
</body>
</html>
"""
