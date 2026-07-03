# Indian Language Sales Audio Analyzer POC

A simple web POC that analyzes a **1-minute B2B mosquito-net sales audio** in Indian languages using **Groq Whisper Large V3** and a Groq chat model.

## What it does

```text
Audio upload
  -> Groq Whisper transcription in original language
  -> Groq Whisper translation to English
  -> Sales metric evaluation using Groq LLM
  -> Web UI report with scorecard, evidence, transcript, and coaching suggestions
```

Supported Indian language hints:

- Hindi `hi`
- Tamil `ta`
- Telugu `te`
- Kannada `kn`
- Malayalam `ml`
- Marathi `mr`
- Gujarati `gu`
- Bengali `bn`
- Punjabi `pa`
- Urdu `ur`
- English `en`
- Auto detect

## Files

```text
app.py              FastAPI backend + embedded web UI
requirements.txt    Python dependencies
uploads/            Uploaded audio files, created at runtime
reports/            JSON reports, created at runtime
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Groq API key

Linux/macOS:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

Optional model overrides:

```bash
export GROQ_AUDIO_MODEL="whisper-large-v3"
export GROQ_EVAL_MODEL="llama-3.3-70b-versatile"
```

### 3. Run the web app

```bash
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## Recommended audio format

For best accuracy, use a clear 1-minute audio file. You can preprocess with ffmpeg:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

## POC scoring metrics

The app scores:

1. Greeting - 10
2. Self/company introduction - 10
3. Product explanation - 15
4. Needs discovery - 15
5. B2B value proposition - 10
6. Pricing/quantity/delivery discussion - 10
7. Objection handling - 10
8. Closing/next step - 10
9. Professional tone - 5
10. Language clarity - 5

Total: 100

## Important limitations

This is intentionally a small POC.

- It does **not** include speaker diarization.
- For production, add pyannote/WhisperX diarization to separate salesperson vs client.
- Tamil/Telugu/Hindi slang and code-mixed speech may still need human review.
- For best Indian-language accuracy, choose the correct language hint instead of auto-detect.
- Reports are based only on transcript/translation quality.

## Suggested production upgrade path

```text
1-minute POC
  -> Add diarization
  -> Add segment-level translation
  -> Add low-confidence review UI
  -> Add 45-minute audio chunking
  -> Add PDF export
  -> Add dashboard and CRM integration
```
