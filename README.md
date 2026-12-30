# 🎙️ SpeakUp AI

A public speaking practice web app. Spin a topic, record a 3 or 5 minute answer, and get scores with improvement tips.

**Live demo:** https://speakup-ai-d42b.onrender.com/

## Features

- Spinning topic wheel with 8 categories
- Webcam and microphone recording in the browser, with a countdown timer
- Transcript with speaking pace, filler words, pauses and vocabulary diversity
- Face visibility and framing checks
- Score out of 100, coaching tips, PDF report and session history

## Tech stack

Python, Gradio, JavaScript (MediaRecorder), Groq hosted Whisper (`whisper-large-v3-turbo`), OpenCV, FFmpeg and ReportLab. Hosted on Render.

## Run locally

You need Python 3.10 or newer, FFmpeg and a [Groq API key](https://console.groq.com/keys).

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-key"     # PowerShell: $env:GROQ_API_KEY="your-key"
python app.py
```

Open http://localhost:10000.

## Deploy on Render

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` |
| Environment variable | `GROQ_API_KEY` |

## Scoring

| Skill | Weight | How it is measured |
|---|---|---|
| Fluency | 30% | Long pauses and back-to-back repeated words |
| Speaking pace | 20% | Full marks at 120 to 160 words per minute |
| Visual presentation | 20% | Face visibility, framing and steadiness |
| Vocabulary | 15% | Variety of words in a moving 50-word window |
| Filler words | 15% | Fillers per 100 words |

Tips come from fixed rules based on these measurements.

## Limitations

- Face detection is basic and depends on lighting and camera angle.
- Recordings and history can be lost when the server restarts.

## Privacy

Speech audio is sent to Groq for transcription. Recordings are stored on the app server. Do not record anything sensitive.
