import os
import io
import re
import json
import time
import base64
import tempfile
from typing import List, Dict, Optional

import streamlit as st
import fitz  # PyMuPDF
import pandas as pd

# Optional deps
try:
    from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
    YT_OK = True
except Exception:
    YT_OK = False

try:
    from pytube import YouTube
    PYTUBE_OK = True
except Exception:
    PYTUBE_OK = False

OPENAI_OK = True
try:
    from openai import OpenAI
except Exception:
    OPENAI_OK = False

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="wide")

# ---------------- Utilities ----------------

def extract_pdf_text(file) -> str:
    text = []
    with fitz.open(stream=file.read(), filetype="pdf") as doc:
        for page in doc:
            text.append(page.get_text("text"))
    return "\n".join(text)

def extract_youtube_id(url: str) -> Optional[str]:
    pats = [r'(?:v=|/)([0-9A-Za-z_-]{11}).*', r'youtu\.be/([0-9A-Za-z_-]{11})']
    for p in pats:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

def fetch_youtube_transcript(url: str, languages=('en','en-IN')) -> Optional[str]:
    if not YT_OK:
        return None
    vid = extract_youtube_id(url)
    if not vid:
        return None
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(vid)
        # Try languages
        for lang in languages:
            try:
                t = transcript_list.find_transcript([lang])
                entries = t.fetch()
                return " ".join([e['text'] for e in entries if e.get('text')])
            except Exception:
                pass
    except (TranscriptsDisabled, NoTranscriptFound, Exception):
        return None
    return None

def transcribe_with_openai_whisper(url: str, client: "OpenAI") -> Optional[str]:
    if not PYTUBE_OK:
        return None
    try:
        yt = YouTube(url)
        audio_stream = yt.streams.filter(only_audio=True).order_by('abr').desc().first()
        if not audio_stream:
            return None
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            audio_stream.download(filename=tmp.name)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            tr = client.audio.transcriptions.create(model="whisper-1", file=f, response_format="text")
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        if isinstance(tr, str):
            return tr
        return getattr(tr, "text", None)
    except Exception:
        return None

def chunk_text(text: str, max_words: int = 1200) -> List[str]:
    text = re.sub(r'\s+',' ', text).strip()
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, cur, count = [], [], 0
    for s in sentences:
        w = s.split()
        if count + len(w) > max_words and cur:
            chunks.append(' '.join(cur))
            cur, count = [], 0
        cur.append(s)
        count += len(w)
    if cur:
        chunks.append(' '.join(cur))
    return chunks

def safe_json_loads(s: str) -> Optional[dict]:
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        i, j = s.find('{'), s.rfind('}')
        if i != -1 and j != -1 and j > i:
            return json.loads(s[i:j+1])
    except Exception:
        return None
    return None

# ---------------- Generation ----------------

def openai_generate_quiz(client: "OpenAI", text: str, difficulty: str, n_mcq: int, n_tf: int, n_short: int, model: str = "gpt-4o-mini") -> dict:
    sys_prompt = (
        "You are a strict Quiz Generator. Create high-quality assessment questions from the provided study text. "
        "Return ONLY valid JSON matching: {mcq:[], true_false:[], short:[].} "
        "MCQ: Exactly 4 options, 'answer' equals one option string. "
        "True/False: 'answer' must be boolean. "
        "Include 'explanation' and set 'difficulty' to one of ['easy','medium','hard']."
    )
    user_prompt = f"""
Generate a quiz from the following study material.

DIFFICULTY: {difficulty}
REQUESTED_COUNTS: MCQ={n_mcq}, TRUE_FALSE={n_tf}, SHORT={n_short}

TEXT:
{text}

Rules:
- Use the given difficulty label on each item.
- Cover diverse concepts.
- Output JSON ONLY (no markdown/code fences).
- Keys: mcq, true_false, short.
- MCQ must have 4 unique plausible options.
"""
    rsp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.4,
        response_format={"type": "json_object"}
    )
    content = rsp.choices[0].message.content
    data = safe_json_loads(content) or {"mcq":[], "true_false":[], "short":[]}
    for k in ["mcq","true_false","short"]:
        data.setdefault(k, [])
    return data

def offline_simple_generator(text: str, difficulty: str, n_mcq: int, n_tf: int, n_short: int) -> dict:
    words = re.findall(r"\b([A-Za-z][A-Za-z\-]{4,})\b", text)
    uniq, seen = [], set()
    for w in words:
        wl = w.lower()
        if wl not in seen:
            uniq.append(w)
            seen.add(wl)
    def pick(n):
        return uniq[:n] if len(uniq) >= n else uniq + ["N/A"]*(n-len(uniq))
    mcq = []
    for kw in pick(n_mcq):
        distractors = [w for w in uniq if w.lower()!=kw.lower()][:3]
        while len(distractors) < 3:
            distractors.append("None of the above")
        options = [kw] + distractors[:3]
        options = options[-1:] + options[:-1]
        mcq.append({
            "question": f"Identify the key term alluded to in the passage.",
            "options": options[:4],
            "answer": kw,
            "explanation": f"The key concept referenced is '{kw}'.",
            "difficulty": difficulty
        })
    tf = []
    for kw in pick(n_tf):
        tf.append({
            "question": f"The passage includes discussion of '{kw}'.",
            "answer": True if len(kw)%2==0 else False,
            "explanation": "Heuristic (offline generator).",
            "difficulty": difficulty
        })
    short = []
    for kw in pick(n_short):
        short.append({
            "question": f"Briefly define '{kw}' based on the passage.",
            "answer": f"'{kw}' is a central term in the text.",
            "explanation": "Heuristic (offline generator).",
            "difficulty": difficulty
        })
    return {"mcq": mcq, "true_false": tf, "short": short}

def generate_quiz(text: str, difficulty: str, n_mcq: int, n_tf: int, n_short: int, use_openai: bool, api_key: Optional[str]) -> dict:
    text = text.strip()
    if not text:
        return {"mcq": [], "true_false": [], "short": []}
    chunks = chunk_text(text, max_words=1200)
    results = {"mcq": [], "true_false": [], "short": []}
    if use_openai and api_key and OPENAI_OK:
        client = OpenAI(api_key=api_key)
        remaining = {"mcq": n_mcq, "true_false": n_tf, "short": n_short}
        for ch in chunks:
            need_mcq, need_tf, need_sh = remaining["mcq"], remaining["true_false"], remaining["short"]
            if sum(remaining.values()) == 0:
                break
            try:
                data = openai_generate_quiz(
            client, ch, difficulty,
            remaining["mcq"],
            remaining["true_false"],
            remaining["short"]
        )
            except Exception:
                data = offline_simple_generator(
             ch, difficulty,
            remaining["mcq"],
            remaining["true_false"],
            remaining["short"]
        )   
        results["mcq"].extend(data.get("mcq", []))
        results["true_false"].extend(data.get("true_false", []))
        results["short"].extend(data.get("short", []))


        remaining = {
        "mcq": max(0, n_mcq - len(results["mcq"])),
        "true_false": max(0, n_tf - len(results["true_false"])),
        "short": max(0, n_short - len(results["short"])),
    }
          
    else:
        results = offline_simple_generator(text, difficulty, n_mcq, n_tf, n_short)

    results["mcq"] = results["mcq"][:n_mcq]
    results["true_false"] = results["true_false"][:n_tf]
    results["short"] = results["short"][:n_short]
    return results

# ---------------- UI ----------------

st.title("🧠 AI Quiz Generator")
st.caption("Text / PDF / YouTube → MCQs, True/False, Short Questions with explanations & timer.")

with st.sidebar:
    st.header("Settings")
    use_openai = st.toggle("Use OpenAI (recommended)", value=True if OPENAI_OK else False)
    api_key = st.text_input("OpenAI API Key", type="password", value=os.environ.get("OPENAI_API_KEY",""))
    st.markdown("---")
    difficulty = st.selectbox("Difficulty", ["easy","medium","hard"], index=1)
    n_mcq = st.number_input("MCQ count", min_value=0, max_value=100, value=5, step=1)
    n_tf = st.number_input("True/False count", min_value=0, max_value=100, value=2, step=1)
    n_short = st.number_input("Short Qs count", min_value=0, max_value=100, value=2, step=1)
    st.markdown("---")
    allow_whisper = st.toggle("YouTube fallback: Whisper (needs OpenAI)", value=False)

tab_text, tab_pdf, tab_yt = st.tabs(["✍️ Paste Text", "📄 Upload PDF", "📺 YouTube URL"])


source_text = ""

with tab_text:
    source_text = st.text_area("Paste study material here", height=250, placeholder="Paste any article, notes, or chapter...")

with tab_pdf:
    pdf = st.file_uploader("Upload PDF", type=["pdf"])
    if pdf is not None:
        try:
            source_text = extract_pdf_text(pdf)
            st.success(f"Extracted ~{len(source_text.split())} words from PDF.")
        except Exception as e:
            st.error(f"Failed to read PDF: {e}")

with tab_yt:
    url = st.text_input("YouTube video URL")
    if url:
        tr = fetch_youtube_transcript(url)
        if tr:
            source_text = tr
            st.success(f"Fetched transcript (~{len(tr.split())} words).")
        elif allow_whisper and use_openai and api_key:
            try:
                client = OpenAI(api_key=api_key)
                tr2 = transcribe_with_openai_whisper(url, client)
                if tr2:
                    source_text = tr2
                    st.success(f"Transcribed audio (~{len(tr2.split())} words).")
                else:
                    st.warning("Could not transcribe audio.")
            except Exception as e:
                st.error(f"Whisper error: {e}")
        else:
            st.warning("No transcript found. Enable 'Whisper' toggle (and OpenAI) to try audio transcription.")

# Session state for quiz
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "start_time" not in st.session_state:
    st.session_state.start_time = None
if "completed" not in st.session_state:
    st.session_state.completed = False

st.markdown("---")
col1, col2 = st.columns([1,1])
with col1:
    if st.button("🛠️ Generate Quiz", use_container_width=True):
        if not source_text.strip():
            st.warning("Please provide text (paste, PDF, or YouTube).")
        else:
            with st.spinner("Generating quiz..."):
                data = generate_quiz(source_text, difficulty, int(n_mcq), int(n_tf), int(n_short), use_openai, api_key)
                st.session_state.quiz = data
                st.session_state.answers = {}
                st.session_state.completed = False
                st.success("Quiz generated. Click 'Start Quiz' to begin.")
with col2:
    if st.button("⏱️ Start Quiz", use_container_width=True, disabled=not st.session_state.quiz):
        st.session_state.start_time = time.time()
        st.session_state.completed = False
        st.session_state.answers = {}

quiz = st.session_state.quiz

def render_quiz(quiz: dict):
    if not quiz:
        return
    st.subheader("MCQs")
    for i, q in enumerate(quiz.get("mcq", []), start=1):
        key = f"mcq_{i}"
        question = q.get("question", "⚠️ Missing question text")
        options = q.get("options", [])
        choice = st.radio(f"**Q{i}. {question}**", options, key=key, index=None, horizontal=False) 
        st.session_state.answers[key] = choice

    st.subheader("True / False")
    for i, q in enumerate(quiz.get("true_false", []), start=1):
        key = f"tf_{i}"
        question = q.get("question", "⚠️ Missing question text")
        choice = st.radio(f"**Q{i}. {question}**", ["True", "False"], key=key, index=None, horizontal=True)
        st.session_state.answers[key] = choice


    st.subheader("Short Answer")
    for i, q in enumerate(quiz.get("short", []), start=1):
        key = f"short_{i}"
        question = q.get("question", "⚠️ Missing question text")
        ans = st.text_input(f"**Q{i}. {question}**", key=key)
        st.session_state.answers[key] = ans
if st.session_state.start_time and quiz:
    
    render_quiz(quiz)
    if st.button("✅ Submit", type="primary"):
        st.session_state.completed = True

def evaluate_and_show(quiz: dict, answers: dict):
    if not quiz:
        return
    elapsed = 0
    if st.session_state.start_time:
        elapsed = int(time.time() - st.session_state.start_time)
    st.markdown("---")
    st.header("📊 Results")

    total = 0
    score = 0

    # MCQ
    st.subheader("MCQs — Review")
    for i, q in enumerate(quiz.get("mcq", []), start=1):
        total += 1
        key = f"mcq_{i}"
        
        chosen = answers.get(key, None)
        correct = q["answer"]
        ok = (chosen == correct)
        if ok:
            score += 1
        correct = q.get("answer", "⚠ Missing answer")    
        st.write(f"**Q{i}. {q.get('question', '⚠ Missing question text')}**")
        st.write(f"- Your answer: {chosen}")
        st.write(f"- Correct answer: {correct}")
        st.write(f"- Difficulty: {q.get('difficulty','N/A')}")
        st.write(f"- Explanation: {q.get('explanation','No explanation provided')}")
        st.markdown("---")

    # True/False
    st.subheader("True/False — Review")
    for i, q in enumerate(quiz.get("true_false", []), start=1):
        total += 1
        key = f"tf_{i}"
        chosen = answers.get(key, None)
        chosen_bool = None
        if isinstance(chosen, str):
            chosen_bool = True if chosen.lower()=="true" else False if chosen.lower()=="false" else None
        ok = (chosen_bool == q["answer"])
        if ok:
            score += 1
        ok = (chosen_bool == q.get("answer", None))
        st.write(f"**Q{i}. {q.get('question','⚠️ Missing question text')}**")
        st.write(f"- Your answer: {chosen}")
        st.write(f"- Correct answer: {q.get('answer')}")
        st.write(f"- Difficulty: {q.get('difficulty','N/A')}")
        st.write(f"- Explanation: {q.get('explanation','No explanation provided')}")
        st.markdown("---")

    # Short
    st.subheader("Short Answers — Review")
    for i, q in enumerate(quiz.get("short", []), start=1):
        total += 1
        key = f"short_{i}"
        chosen = answers.get(key, "") or ""
        correct = q["answer"]
        ok = correct.lower() in chosen.lower() or chosen.strip().lower() == correct.strip().lower()
        if ok:
            score += 1
        correct = q.get("answer", "⚠ Missing answer")
        ok = correct.lower() in chosen.lower() if chosen else False
        st.write(f"**Q{i}. {q.get('question', '⚠ Missing question text')}**")
        st.write(f"- Your answer: {chosen}")
        st.write(f"- Suggested answer: {correct}")
        st.write(f"- Difficulty: {q.get('difficulty','N/A')}")
        st.write(f"- Explanation: {q.get('explanation','No explanation provided')}")
        st.markdown("---")

    st.success(f"Score: {score}/{total} | Time: {elapsed} seconds")

    # Export
    rows = []
    for q in quiz.get("mcq", []):
        rows.append({"type":"mcq","question":q.get("question",""),"options":" | ".join(q["options"]), "answer":q.get("answer",""), "explanation":q.get("explanation",""), "difficulty":q.get("difficulty","")})
    for q in quiz.get("true_false", []):
        rows.append({"type":"true_false","question":q.get("question",""),"options":"True|False", "answer":q.get("answer",""), "explanation":q.get("explanation",""), "difficulty":q.get("difficulty","")})
    for q in quiz.get("short", []):
        rows.append({"type":"short","question":q.get("question"),"options":"", "answer":q.get("answer",""), "explanation":q.get("explanation",""), "difficulty":q.get("difficulty","")})
    df = pd.DataFrame(rows)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Questions (CSV)", data=csv, file_name="quiz.csv", mime="text/csv")

if st.session_state.completed and quiz:
    evaluate_and_show(quiz, st.session_state.answers)

st.markdown("---")
st.caption("Tip: If quality is low in offline mode, enable OpenAI in the sidebar for best results.")
