# SpeakUp AI - complete app.py
# Run in Google Colab after installing the packages listed below.

import os
import re
import json
import glob
import html
import wave
import shutil
import statistics
import datetime
import subprocess
import tempfile
import urllib.request
from collections import Counter

import cv2
import ctranslate2
import gradio as gr
import mediapipe as mp
import numpy as np
from faster_whisper import WhisperModel
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


# ============================================================
# 1. GOOGLE DRIVE STORAGE (Cell 2)
# ============================================================

# Files are stored next to app.py.
ROOT = os.path.dirname(os.path.abspath(__file__))
DIRS = {
    name: os.path.join(ROOT, name)
    for name in ["recordings", "reports", "transcripts", "session_history"]
}
for folder in DIRS.values():
    os.makedirs(folder, exist_ok=True)


def run(cmd):
    """Run a system command and show useful FFmpeg errors."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "Command failed")[-1800:])
    return result


def verify(path):
    """Verify that a recording exists and contains both audio and video."""
    if not path or not os.path.isfile(path):
        raise RuntimeError("Recording file does not exist.")
    if os.path.getsize(path) < 1000:
        raise RuntimeError("Recording is empty or too small.")

    info = json.loads(
        run([
            "ffprobe", "-v", "error", "-show_streams", "-show_format",
            "-of", "json", path
        ]).stdout
    )

    streams = info.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if not has_video:
        raise RuntimeError("Video stream is missing.")
    if not has_audio:
        raise RuntimeError("Audio stream is missing.")

    duration = float(info.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise RuntimeError("Recording duration is invalid.")

    return {
        "duration": duration,
        "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "audio": has_audio,
        "video": has_video,
    }


def store(src, name):
    """Save the browser recording without re-encoding, which is slow on small servers."""
    if not src or not os.path.isfile(src):
        raise RuntimeError("The browser recording was not received by Python.")

    extension = os.path.splitext(src)[1].lower() or ".webm"
    destination = os.path.join(DIRS["recordings"], f"{name}{extension}")

    # Stream copy: rewrites only the container, which also adds the missing duration.
    run(["ffmpeg", "-y", "-i", src, "-c", "copy", destination])
    details = verify(destination)
    return destination, details["duration"]


# Check FFmpeg tools early, so failures are clear.
if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
    raise RuntimeError("FFmpeg/ffprobe not found. Install FFmpeg before starting SpeakUp AI.")


# ============================================================
# 2. WHISPER MODEL + WAV COMPATIBILITY FIX (Cells 3, 3b, 3c)
# ============================================================


whisper = WhisperModel("tiny.en", device="cpu", compute_type="int8")
GPU = False  # libcublas is missing, so Whisper runs on CPU

# Keep the original Faster-Whisper method.
# Do NOT overwrite WhisperModel.transcribe: doing so and then calling
# WhisperModel.transcribe from inside the replacement causes recursion.
_original_whisper_transcribe = WhisperModel.transcribe


def transcribe_wav(audio, **options):
    """
    Compatibility helper for WAV files:
    load 16 kHz mono 16-bit PCM WAV into float32 NumPy audio,
    then call the original Faster-Whisper transcribe method.
    """
    if isinstance(audio, str):
        with wave.open(audio, "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())

        if sample_width != 2:
            raise RuntimeError("Audio WAV must be 16-bit PCM.")
        if sample_rate != 16000:
            raise RuntimeError(f"Expected 16 kHz WAV audio, received {sample_rate} Hz.")

        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)

    return _original_whisper_transcribe(whisper, audio, **options)


# ============================================================
# 3. TOPICS, SPEECH ANALYSIS, VIDEO ANALYSIS AND SCORING (Cell 3)
# ============================================================

TOPICS = {
    "Technology": [
        "Is artificial intelligence replacing human creativity?",
        "Does social media improve communication?"
    ],
    "Education": [
        "Is online education better than traditional education?",
        "Should everyone learn financial literacy?"
    ],
    "Personal development": [
        "Why is communication important in professional life?",
        "Is failure necessary for growth?"
    ],
    "Social issues": [
        "Should volunteering be part of school?",
        "How can cities become more inclusive?"
    ],
    "Business": [
        "Should students start businesses?",
        "What makes a good leader?"
    ],
    "Environment": [
        "Can individuals slow climate change?",
        "Should single-use plastic be banned?"
    ],
    "Health": [
        "Is a four-day work week healthier?",
        "How do screens affect sleep?"
    ],
    "General knowledge": [
        "Which invention changed the world most?",
        "Why should we study history?"
    ],
}
FLAT = [topic for group in TOPICS.values() for topic in group]


def clamp(value):
    return int(round(max(0, min(100, value))))


def speech(video, seconds):
    wav_path = os.path.join(tempfile.gettempdir(), "speakup_audio.wav")

    # Extract audio in the exact format expected by transcribe_wav.
    run([
        "ffmpeg", "-y", "-i", video,
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", wav_path
    ])

    segments, _ = transcribe_wav(
        wav_path,
        language="en",
        word_timestamps=True,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt="Um, uh, so, like, you know, actually..."
    )
    segments = list(segments)

    words = [word for segment in segments for word in (segment.words or [])]
    text = " ".join(segment.text.strip() for segment in segments).strip()

    tokens = [
        token for token in (
            re.sub(r"[^a-z']", "", word.word.lower()) for word in words
        ) if token
    ]

    if len(tokens) < 20:
        raise RuntimeError(
            f"Only {len(tokens)} words detected. Speak for longer and check your microphone."
        )

    fillers = {
        filler: tokens.count(filler)
        for filler in ["um", "uh", "er", "hmm", "like", "actually", "basically"]
    }
    fillers["you know"] = " ".join(tokens).count("you know")

    pauses = [
        round(next_word.start - previous_word.end, 1)
        for previous_word, next_word in zip(words, words[1:])
        if next_word.start - previous_word.end > 2
    ]

    n = len(tokens)
    window = min(50, n)
    diversity = statistics.mean(
        len(set(tokens[i:i + window])) / window
        for i in range(n - window + 1)
    )

    sentences = [sentence for sentence in re.split(r"[.!?]+", text) if sentence.strip()]
    certainty = (
        round(100 * statistics.mean(word.probability for word in words))
        if words else 0
    )

    return text, {
        "Total words": n,
        "Duration (s)": round(seconds),
        "Words per minute": round(n / max(seconds, 0.01) * 60),
        "Filler words": sum(fillers.values()),
        "Filler breakdown": {key: value for key, value in fillers.items() if value},
        "Vocabulary diversity (50-word window)": round(diversity, 2),
        "Long pauses (over 2 s)": len(pauses),
        "Back-to-back repeats": sum(a == b for a, b in zip(tokens, tokens[1:])),
        "Most repeated words": dict(
            Counter(token for token in tokens if len(token) > 4).most_common(5)
        ),
        "Sentences": len(sentences),
        "Average words per sentence": round(n / max(1, len(sentences)), 1),
        "Transcription certainty, approx. (%)": certainty,
    }


# Load the local MediaPipe face detector model
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
FACE_MODEL = str(APP_DIR / "face.tflite")

FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


def ensure_face_model():
    """Download the face detector model if it is missing or incomplete."""
    if os.path.isfile(FACE_MODEL) and os.path.getsize(FACE_MODEL) >= 1000:
        return
    print("Downloading face.tflite ...")
    partial = FACE_MODEL + ".part"
    urllib.request.urlretrieve(FACE_URL, partial)
    if os.path.getsize(partial) < 1000:
        raise RuntimeError("Downloaded face model is invalid. Run the app again.")
    os.replace(partial, FACE_MODEL)


ensure_face_model()


def visual(video):
    ensure_face_model()

    detector = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=mpt.BaseOptions(model_asset_path=FACE_MODEL)
        )
    )

    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        detector.close()
        raise RuntimeError("OpenCV could not open the saved video.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / 2))  # approximately two samples per second

    i = 0
    seen = 0
    centred = 0
    total = 0
    gap = 0
    longest = 0
    moves = []
    boxes = []
    previous = None

    try:
        while capture.grab():
            if i % step == 0:
                ok, frame = capture.retrieve()
                if ok:
                    total += 1
                    height, width = frame.shape[:2]

                    detections = detector.detect(
                        mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        )
                    ).detections

                    if detections:
                        box = max(
                            detections,
                            key=lambda detection: detection.bounding_box.width
                        ).bounding_box

                        x = (box.origin_x + box.width / 2) / width
                        y = (box.origin_y + box.height / 2) / height

                        seen += 1
                        gap = 0
                        boxes.append((x, y, box.width / width))
                        centred += 0.3 <= x <= 0.7 and 0.2 <= y <= 0.65

                        if previous:
                            moves.append(
                                ((x - previous[0]) ** 2 + (y - previous[1]) ** 2) ** 0.5
                            )
                        previous = (x, y)
                    else:
                        gap += 1
                        longest = max(longest, gap)
                        previous = None
            i += 1
    finally:
        capture.release()
        detector.close()

    if not total:
        raise RuntimeError("No video frames could be read.")

    movement = statistics.median(moves) if moves else 0
    mean_y = statistics.mean(box[1] for box in boxes) if boxes else 0
    mean_size = statistics.mean(box[2] for box in boxes) if boxes else 0

    return {
        "Face visible (%)": round(100 * seen / total),
        "Well framed (% of visible)": round(100 * centred / max(1, seen)),
        "Longest time out of view (s)": round(longest / 2, 1),
        "Head movement, approx. (% of width)": round(100 * movement, 1),
        "Head height in frame": (
            "not detected" if not boxes else
            "high" if mean_y < 0.3 else
            "low" if mean_y > 0.6 else
            "good"
        ),
        "Distance": (
            "not detected" if not boxes else
            "far" if mean_size < 0.15 else
            "close" if mean_size > 0.45 else
            "good"
        ),
    }


TIPS = {
    "Fluency": (
        "Pause briefly, then finish the thought instead of restarting it.",
        "Tell a 60-second story without restarting any sentence."
    ),
    "Speaking pace": (
        "Aim for 120 to 160 words per minute.",
        "Read 140 words aloud in exactly one minute."
    ),
    "Vocabulary": (
        "Swap your most repeated words for more precise ones.",
        "Explain one idea three ways."
    ),
    "Filler words": (
        "Replace fillers with a silent breath.",
        "Speak for one minute; restart on every filler."
    ),
    "Visual presentation": (
        "Keep your face centred, at eye level and well lit.",
        "Record 30 seconds and check your framing."
    ),
}


def score(speech_stats, video_stats):
    wpm = speech_stats["Words per minute"]
    word_count = speech_stats["Total words"]

    scores = {
        "Fluency": clamp(
            100
            - 8 * speech_stats["Long pauses (over 2 s)"] /
            max(speech_stats["Duration (s)"] / 60, 0.01)
            - 500 * speech_stats["Back-to-back repeats"] / max(word_count, 1)
        ),
        "Speaking pace": clamp(
            100 - 1.5 * max(120 - wpm, wpm - 160, 0)
        ),
        "Vocabulary": clamp(
            (speech_stats["Vocabulary diversity (50-word window)"] - 0.5) / 0.3 * 100
        ),
        "Filler words": clamp(
            100 - 1000 * speech_stats["Filler words"] / max(word_count, 1)
        ),
        "Visual presentation": clamp(
            0.6 * video_stats["Face visible (%)"]
            + 0.25 * video_stats["Well framed (% of visible)"]
            + 0.15 * (
                clamp(
                    100 - 8 * max(
                        0,
                        video_stats["Head movement, approx. (% of width)"] - 3
                    )
                ) if video_stats["Face visible (%)"] else 0
            )
        ),
    }

    weights = [0.30, 0.20, 0.15, 0.15, 0.20]
    overall = clamp(sum(a * b for a, b in zip(scores.values(), weights)))
    return overall, scores


RULES = """Overall = fluency 30%, pace 20%, vocabulary 15%, fillers 15%, visual 20%.
Fluency: 100, minus 8 per long pause per minute, minus 5 per repeat per 100 words.
Pace: 100 at 120-160 wpm, minus 1.5 per wpm outside. Vocabulary: diversity 0.50 = 0, 0.80 = 100.
Fillers: minus 10 per filler per 100 words. "like" and "actually" count even when used correctly; Whisper can miss "um".
Visual: visibility 60%, framing 25%, steadiness 15%. Confidence, emotion and eye contact are not measured."""


# ============================================================
# 4. GRADIO APP / FRONTEND (Cell 4)
# ============================================================

JS = """<script>
const T=__T__, C=Object.keys(T), FLAT=Object.values(T).flat();
window.addEventListener('load',()=>document.body.classList.add('dark'));
window.su={
 rot:0,topic:-1,busy:false,
 $:id=>document.getElementById(id),
 go(n){
  if(this.rec?.state==='recording')return this.say('Stop the recording first.');
  if(n>1&&this.topic<0){this.$('topic').textContent='Spin the wheel first.';return;}
  if(n===3&&!document.querySelector('#upload a'))return this.say('Record and save first.');
  if(n!==2)this.off();
  if(n===2)this.$('topic2').textContent=this.$('topic').textContent;
  document.body.dataset.step=n;
  window.scrollTo(0,0);
 },
 say(m){this.$('msg').textContent=m},
 spin(){
  if(this.rec?.state==='recording'||this.busy)return;
  this.busy=true;
  const c=Math.random()*C.length|0;
  const q=T[C[c]][Math.random()*T[C[c]].length|0];
  this.rot+=1800+((360-(c*45+22.5))-this.rot%360+360)%360;
  this.$('wheel').style.transform=`rotate(${this.rot}deg)`;
  this.$('topic').textContent='Spinning…';
  setTimeout(()=>{
   this.busy=false;
   this.topic=FLAT.indexOf(q);
   this.$('topic').textContent=C[c]+': '+q;
   this.$('spin').textContent='Spin again';
  },3100);
 },
 async camera(){
  try{
   if(!window.MediaRecorder)throw new Error('This browser cannot record. Use Chrome or Edge.');
   this.off();
   this.stream=await navigator.mediaDevices.getUserMedia({video:{width:480,height:360,frameRate:15},audio:true});
   const v=this.$('live');
   v.srcObject=this.stream;
   await v.play();
   this.ac=new AudioContext();
   const analyser=this.ac.createAnalyser();
   this.ac.createMediaStreamSource(this.stream).connect(analyser);
   const data=new Uint8Array(analyser.fftSize);
   this.meter=setInterval(()=>{
    analyser.getByteTimeDomainData(data);
    this.$('mic').value=Math.max(...data.map(x=>Math.abs(x-128)))/64;
   },100);
   this.say('Camera and microphone on. Speak to check the level bar.');
  }catch(e){
   this.say(e.name==='NotAllowedError'
    ?'Permission denied. Allow camera and microphone in the address bar, then try again.'
    :'Cannot start: '+e.message);
  }
 },
 off(){
  clearInterval(this.meter);
  if(this.ac){this.ac.close();this.ac=null;}
  if(this.stream){this.stream.getTracks().forEach(t=>t.stop());this.stream=null;}
 },
 async start(){
  if(this.topic<0)return this.say('Spin for a topic first.');
  if(this.rec?.state==='recording')return;
  if(document.querySelector('#upload a'))return this.say('Press “Retake recording” below first.');
  if(!this.stream)await this.camera();
  if(!this.stream)return;

  const type=[
   'video/webm;codecs=vp9,opus',
   'video/webm;codecs=vp8,opus',
   'video/webm',
   'video/mp4'
  ].find(t=>MediaRecorder.isTypeSupported(t));
  if(!type)return this.say('No supported video format in this browser.');

  const chunks=[];
  const mins=+this.$('mins').value;
  const topic=this.topic;
  this.rec=new MediaRecorder(this.stream,{mimeType:type,videoBitsPerSecond:400000});
  this.rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
  this.rec.onerror=()=>this.say('Recording was interrupted.');
  this.stream.getTracks().forEach(t=>t.onended=()=>this.stop());

  this.rec.onstop=()=>{
   clearInterval(this.tick);
   this.$('dot').hidden=true;
   this.off();
   const blob=new Blob(chunks,{type});
   if(!blob.size)return this.say('Nothing was recorded. Retake.');
   const extension=type.includes('mp4')?'mp4':'webm';
   const name=`take_${mins}_${topic}_${Date.now()}.${extension}`;
   const download=this.$('dl');
   download.href=URL.createObjectURL(blob);
   download.download=name;
   download.hidden=false;

   const input=document.querySelector('#upload input[type=file]');
   if(!input)return this.say('Upload box not found. Download the backup and upload it manually.');
   try{
    const dataTransfer=new DataTransfer();
    dataTransfer.items.add(new File([blob],name,{type}));
    input.files=dataTransfer.files;
    input.dispatchEvent(new Event('change',{bubbles:true}));
    this.say('Sending recording to Python. Wait for “Recording saved” before closing this tab.');
   }catch(e){
    this.say('Automatic transfer failed. Download the browser backup and upload it in the transfer box below.');
   }
  };

  this.rec.start(1000);
  this.$('dot').hidden=false;
  this.say('Recording…');
  const end=Date.now()+mins*60000;
  const show=()=>{
   const remaining=Math.max(0,Math.round((end-Date.now())/1000));
   this.$('clock').textContent=(remaining/60|0)+':'+String(remaining%60).padStart(2,'0');
   if(!remaining)this.stop();
  };
  show();
  this.tick=setInterval(show,250);
 },
 stop(){
  if(this.rec?.state==='recording')this.rec.stop();
 }
};
</script>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;700&display=swap" rel="stylesheet">""".replace(
    "__T__", json.dumps(TOPICS)
)

colors = ["#7c3aed", "#0891b2"] * 4
wheel_gradient = ",".join(
    f"{color} {i*45}deg {(i+1)*45}deg"
    for i, color in enumerate(colors)
)
labels = "".join(
    f'<span style="transform:rotate({i*45+22.5-90}deg) translate(48px,-50%)">{category.split()[0]}</span>'
    for i, category in enumerate(TOPICS)
)

STUDIO = f"""
<div class="su">
 <div class="card">
  <h4>1. Pick a topic</h4>
  <div class="pointer">▼</div>
  <div id="wheel" style="background:conic-gradient({wheel_gradient})">{labels}</div>
  <button id="spin" onclick="su.spin()">Spin the wheel</button>
  <h3 id="topic">Your topic appears here</h3>
  <button onclick="su.go(2)">Next: record →</button>
 </div>
</div>
"""

RECORDER = """
<div class="su">
 <div class="card">
  <h4>2. Record and save</h4>
  <h3 id="topic2"></h3>
  <video id="live" muted playsinline></video>
  <div>Microphone <meter id="mic" min="0" max="1" value="0"></meter></div>
  <div><select id="mins"><option value="3">3 minutes</option><option value="5">5 minutes</option></select>
  <b id="clock">--:--</b> <span id="dot" hidden>● Recording</span></div>
  <button onclick="su.camera()">Turn on camera</button>
  <button class="rec" onclick="su.start()">Start recording</button>
  <button onclick="su.stop()">Stop</button>
  <p id="msg" role="status"></p><a id="dl" hidden>Download browser backup</a>
 </div>
</div>
"""

CSS = """
.gradio-container{max-width:1100px!important;margin:auto;font-family:Sora,sans-serif}
body,.gradio-container{background:#0d1117!important}
.head{padding:24px;border-radius:20px;background:linear-gradient(120deg,#4c1d95,#0e7490);color:#fff}
.head h1{margin:0;color:#fff}
body[data-step="2"] .p1,body[data-step="3"] .p1{display:none!important}
body:not([data-step="2"]) .p2,body:not([data-step="3"]) .p3{display:none!important}
.su{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;text-align:center;color:#e8ecff}
.su .card,.res .card{background:#161b26;border:1px solid #2a3245;border-radius:18px;padding:18px}
.su #wheel{width:240px;height:240px;margin:auto;border-radius:50%;position:relative;transition:transform 3s cubic-bezier(.15,.8,.2,1)}
.su #wheel span{position:absolute;left:50%;top:50%;transform-origin:0 0;font-size:11px;color:#fff}
.su .pointer{color:#22d3ee}
.su button,.su select{background:#6d28d9;color:#fff;border:0;border-radius:999px;padding:10px 18px;margin:5px;cursor:pointer}
.su button.rec{background:#e11d48}
.su video{width:100%;border-radius:14px;background:#000;transform:scaleX(-1)}
#dot{color:#fb7185}#clock{font-size:2rem;color:#22d3ee}
.res{color:#e8ecff;text-align:center}
.res .hero b{font-size:4rem;color:#22d3ee}
.res .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;text-align:left}
.res .card strong{font-size:2rem}
.res .bar{height:8px;background:#2a3245;border-radius:8px}.res .bar i{display:block;height:8px;border-radius:8px}
"""


def coach(scores, s, v):
    """One entry per skill, weakest first: what was measured, what to do, and a drill."""
    wpm, fill = s["Words per minute"], s["Filler breakdown"]
    words = ", ".join(s["Most repeated words"]) or "none"
    seen = {
        "Fluency": f"{s['Long pauses (over 2 s)']} long pauses and {s['Back-to-back repeats']} repeated words in a row.",
        "Speaking pace": f"{wpm} words per minute. The target is 120 to 160.",
        "Vocabulary": f"Diversity {s['Vocabulary diversity (50-word window)']}. Words you repeated most: {words}.",
        "Filler words": f"{s['Filler words']} fillers" + (f", mostly “{max(fill, key=fill.get)}”." if fill else "."),
        "Visual presentation": f"Face visible {v['Face visible (%)']}%, well framed {v['Well framed (% of visible)']}%. "
                               f"Height: {v['Head height in frame']}. Distance: {v['Distance']}.",
    }
    advice = {key: tip[0] for key, tip in TIPS.items()}
    if wpm > 160:
        advice["Speaking pace"] = "Slow down. Take one breath at the end of each main point."
    elif wpm < 120:
        advice["Speaking pace"] = "Speed up a little. Plan your next point while finishing this one."
    return [(k, x, seen[k], advice[k] if x < 75 else "This is a strength. Keep doing it.",
             TIPS[k][1] if x < 75 else "")
            for k, x in sorted(scores.items(), key=lambda item: item[1])]


def cards(overall, items, take, spoken):
    out = (f'<div class="res"><div class="hero"><b>{overall}</b> out of 100</div>'
           f'<p>{html.escape(take["topic"])}<br>You recorded {spoken:.0f} of {take["mins"] * 60} seconds.</p><div class="grid">')
    for number, (key, value, saw, do, drill) in enumerate(items):
        tone = "#34d399" if value >= 75 else "#fbbf24" if value >= 50 else "#fb7185"
        first = " · fix this first" if number == 0 and value < 75 else ""
        out += (f'<div class="card"><h4>{key}{first}</h4><strong style="color:{tone}">{value}</strong>'
                f'<div class="bar"><i style="width:{value}%;background:{tone}"></i></div>'
                f'<p>{html.escape(saw)}</p><p><b>Next time:</b> {do}</p>'
                + (f'<p><b>Practise:</b> {drill}</p>' if drill else "") + '</div>')
    return out + ('<div class="card"><h4>Structure for your next talk</h4>'
                  '<p>Give your view, then two reasons with one example each, then repeat your view.</p></div></div></div>')


def load_history():
    history = []
    for file_path in sorted(glob.glob(f"{DIRS['session_history']}/*.json")):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                history.append(json.load(file))
        except Exception as error:
            print("Skipped history file:", file_path, error)
    return history


def dashboard():
    history = load_history()
    if not history:
        return "No sessions yet. Spin the wheel to start.", []

    overall_scores = [item["overall"] for item in history]
    bars = "\n".join(
        f"{item['date']}  {'█' * (item['overall'] // 5)} {item['overall']}"
        for item in history[-10:]
    )
    markdown = (
        f"**{len(history)} sessions**, average **{sum(overall_scores)//len(overall_scores)}**, "
        f"best **{max(overall_scores)}**\n\n```\n{bars}\n```"
    )

    rows = [
        [
            item["date"], item["topic"], item["mins"], item["overall"],
            *item["scores"].values(), os.path.basename(item["video"])
        ]
        for item in reversed(history)
    ]
    return markdown, rows


def save(path):
    try:
        if isinstance(path, dict):
            path = path.get("path") or path.get("name")
        if not path:
            raise RuntimeError("No recording was received. Record again or upload the backup.")

        match = re.search(r"take_(\d)_(\d+)_", os.path.basename(path))
        if not match:
            raise RuntimeError("Use a recording made with this app.")

        minutes = int(match.group(1))
        topic_index = int(match.group(2))
        if topic_index < 0 or topic_index >= len(FLAT):
            raise RuntimeError("The saved topic number is invalid.")

        name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        video, seconds = store(path, name)
        take = {
            "name": name,
            "video": video,
            "seconds": seconds,
            "mins": minutes,
            "topic": FLAT[topic_index],
        }

        return (
            take,
            video,
            f"✅ Recording saved: `{video}` "
            f"({os.path.getsize(video)//1024} KB, {seconds:.0f} s, audio and video verified)"
        )
    except Exception as error:
        return None, None, f"❌ Not saved: {error}"


def analyse(take, progress=gr.Progress()):
    if not take:
        raise gr.Error("Save a verified recording first.")

    try:
        verify(take["video"])

        progress(0.10, desc="Transcribing speech")
        transcript, speech_stats = speech(take["video"], take["seconds"])

        progress(0.60, desc="Checking sampled video frames")
        video_stats = visual(take["video"])

        progress(0.85, desc="Writing your report")
        overall, scores = score(speech_stats, video_stats)

        items = coach(scores, speech_stats, video_stats)
        report = "\n".join([
            f"# Overall score: {overall}/100",
            f"**{take['topic']}** ({take['mins']}-minute challenge)",
            "## Scores and improvement tips",
            *[f"- {k}: {x}/100. {saw} {do} {drill}" for k, x, saw, do, drill in items],
            "## Speech", *[f"- {k}: {x}" for k, x in speech_stats.items()],
            "## Video (approximate)", *[f"- {k}: {x}" for k, x in video_stats.items()],
            "## How scores work", RULES,
        ])

        name = take["name"]
        pdf_path = f"{DIRS['reports']}/{name}.pdf"
        styles = getSampleStyleSheet()
        story = []

        for line in (report + "\n## Transcript\n" + transcript).split("\n"):
            cleaned = html.escape(line.lstrip("#* ").replace("**", "")) or " "
            style = styles["Heading2"] if line.startswith("#") else styles["BodyText"]
            story.append(Paragraph(cleaned, style))
            story.append(Spacer(1, 4))

        SimpleDocTemplate(pdf_path).build(story)

        with open(f"{DIRS['transcripts']}/{name}.txt", "w", encoding="utf-8") as file:
            file.write(transcript)

        history_item = {
            **take,
            "date": name,
            "overall": overall,
            "scores": scores,
            "transcript": transcript,
            "report": report,
        }
        with open(
            f"{DIRS['session_history']}/{name}.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(history_item, file, indent=2, ensure_ascii=False)

        progress(1.0, desc="Done")
        stats_markdown, rows = dashboard()
        return cards(overall, items, take, take["seconds"]), transcript, pdf_path, stats_markdown, rows

    except Exception as error:
        raise gr.Error(f"Analysis failed: {error}")


with gr.Blocks(head=JS, css=CSS, title="SpeakUp AI") as app:
    gr.HTML('<div class="head"><h1>🎙️ SpeakUp AI</h1>Spin a topic, speak, and get your next steps.</div>')
    take_state = gr.State()

    with gr.Tab("Practice"):
        gr.HTML(STUDIO, elem_classes="p1")
        gr.HTML(RECORDER, elem_classes="p2")
        upload = gr.File(
            label="Recording transfer (fills in automatically)",
            elem_id="upload",
            elem_classes="p2",
            file_types=[".webm", ".mp4", ".mov"],
            type="filepath",
        )
        status = gr.Markdown(elem_classes="p2")
        player = gr.Video(label="Saved recording (play or download)", interactive=False, elem_classes="p2")
        retake = gr.Button("Retake recording", elem_classes="p2")
        to_analysis = gr.Button("Next: analysis →", variant="primary", elem_classes="p2")
        to_topic = gr.Button("← Back to topic", elem_classes="p2")
        to_record = gr.Button("← Back to recording", elem_classes="p3")
        go = gr.Button("Analyse my speech", variant="primary", elem_classes="p3")
        report_output = gr.HTML(elem_classes="p3")
        transcript_output = gr.Textbox(label="Transcript", lines=8, elem_classes="p3")
        pdf_output = gr.File(label="PDF report", elem_classes="p3")

    with gr.Tab("Dashboard and history"):
        stats = gr.Markdown()
        table = gr.Dataframe(
            headers=["Date", "Topic", "Minutes", "Overall", *TIPS.keys(), "Video"],
            interactive=False,
        )

    for button, page in [(to_analysis, 3), (to_topic, 1), (to_record, 2)]:
        button.click(None, None, None, js=f"() => {{ su.go({page}) }}")

    upload.upload(save, upload, [take_state, player, status])

    retake.click(
        lambda: (None, None, None, "Ready for a new take.", "", "", None),
        None,
        [upload, take_state, player, status, report_output, transcript_output, pdf_output],
    )

    upload.clear(
        lambda: (None, None, ""),
        None,
        [take_state, player, status],
    )

    go.click(
        analyse,
        take_state,
        [report_output, transcript_output, pdf_output, stats, table],
    )

    app.load(dashboard, None, [stats, table])


if __name__ == "__main__":
    print("SpeakUp AI starting...")
    print("Whisper device:", "GPU" if GPU else "CPU")
    print("Storage:", ROOT)
    app.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
        show_error=True,
        allowed_paths=[ROOT],
    )
