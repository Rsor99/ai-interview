import os
import json
import time
import threading
import queue as queue_module
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
from utils.audio import start_recording, stop_recording
from utils.stt import transcribe, transcribe_debug, transcribe_pcm
from utils.llm import generate_response, correct_transcription, _get_claude_client
from utils.tts import speak, cancel_tts

CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "Candidate")

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")
DEEP_QUESTIONS_FILE = os.path.join(PROMPTS_DIR, "deep_interview_questions.json")

ROLES = {
    "interview": {
        "label": "Job Interview",
        "description": "Senior .NET engineer mock interview",
        "emoji": "💼",
        "file": "interview.md",
    },
    "deep_interview": {
        "label": "Deep Interview",
        "description": "Structured deep-dive with ordered question set",
        "emoji": "🧠",
        "file": "deep_interview.md",
    },
    "english_tutor": {
        "label": "English Tutor",
        "description": "Practice conversational English",
        "emoji": "📚",
        "file": "english_tutor.md",
    },
    "friend": {
        "label": "Friend",
        "description": "Just chill and chat",
        "emoji": "😊",
        "file": "friend.md",
    },
}

conversation = []
current_role = "interview"
interview_context = {"resume": "", "jd": "", "company": ""}
deep_interview_state = {
    "enabled": False,
    "questions": [],
    "current_index": -1,
    "completed": False,
}
_record_thread = None
_audio_result = {"path": None}


def load_prompt(role: str) -> str:
    file_path = os.path.join(PROMPTS_DIR, ROLES[role]["file"])
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().replace("{CANDIDATE_NAME}", CANDIDATE_NAME)


def load_deep_questions() -> list[str]:
    if not os.path.exists(DEEP_QUESTIONS_FILE):
        return []

    with open(DEEP_QUESTIONS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_questions = data.get("questions", data) if isinstance(data, dict) else data
    if not isinstance(raw_questions, list):
        return []

    questions = []
    for item in raw_questions:
        if isinstance(item, str):
            question = item.strip()
        elif isinstance(item, dict):
            question = str(item.get("question", "")).strip()
        else:
            continue

        if question:
            questions.append(question)

    return questions


def reset_deep_interview_state():
    deep_interview_state["enabled"] = False
    deep_interview_state["questions"] = []
    deep_interview_state["current_index"] = -1
    deep_interview_state["completed"] = False


def is_control_user_message(content: str) -> bool:
    control_prefixes = (
        "[START_INTERVIEW]",
        "[START_DEEP_INTERVIEW]",
        "REVIEW_LAST_ANSWER",
        "ASSESS_INTERVIEW_PASS_FAIL",
    )
    return content.startswith(control_prefixes)


def build_transcript_for_assessment() -> str:
    lines = []
    for msg in conversation:
        role = msg.get("role")
        content = msg.get("content", "")

        if role == "user":
            if is_control_user_message(content):
                continue
            lines.append(f"Candidate: {content}")
        elif role == "assistant":
            lines.append(f"Interviewer: {content}")

    return "\n".join(lines)


def init_conversation(role: str = "interview", extra_context: str = ""):
    global conversation
    reset_deep_interview_state()
    system_prompt = load_prompt(role)
    if extra_context and role in {"interview", "deep_interview"}:
        system_prompt += extra_context
    conversation = [{"role": "system", "content": system_prompt}]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/roles", methods=["GET"])
def get_roles():
    return jsonify({k: {kk: vv for kk, vv in v.items() if kk != "file"} for k, v in ROLES.items()})


def _build_context_block(data: dict) -> str:
    parts = []
    if data.get("resume"):
        parts.append(f"Candidate Resume:\n{data['resume'].strip()}")
    if data.get("jd"):
        parts.append(f"Job Description:\n{data['jd'].strip()}")
    if data.get("company"):
        parts.append(f"Company Info:\n{data['company'].strip()}")
    if not parts:
        return ""
    return "\n\n---\n\n" + "\n\n".join(parts)


def _llm_unavailable_response(error: Exception):
    app.logger.exception("LLM generation failed")
    return jsonify({"error": "AI service is temporarily unavailable. Please try again."}), 502


@app.route("/greet", methods=["POST"])
def greet():
    global current_role
    body = request.json or {}
    role = body.get("role", "interview")
    if role not in ROLES:
        return jsonify({"error": "Unknown role"}), 400
    current_role = role
    interview_context["resume"]  = body.get("resume", "")
    interview_context["jd"]      = body.get("jd", "")
    interview_context["company"] = body.get("company", "")
    init_conversation(role, extra_context=_build_context_block(body))
    if role == "deep_interview":
        questions = load_deep_questions()
        if not questions:
            return jsonify({
                "error": "No deep interview questions found. Please add prompts/deep_interview_questions.json"
            }), 400

        deep_interview_state["enabled"] = True
        deep_interview_state["questions"] = questions
        deep_interview_state["current_index"] = 0
        deep_interview_state["completed"] = False

        first_question = questions[0]
        start_msg = (
            "[START_DEEP_INTERVIEW]\n"
            f"Required question 1/{len(questions)}: {first_question}\n"
            "Greet briefly, then ask this required question first."
        )
    else:
        hardcore = body.get("hardcore", False)
        start_msg = "[START_INTERVIEW] HARDCORE" if hardcore else "[START_INTERVIEW]"

    conversation.append({"role": "user", "content": start_msg})
    try:
        ai_response = generate_response(conversation)
    except Exception as error:
        return _llm_unavailable_response(error)

    conversation.append({"role": "assistant", "content": ai_response})
    threading.Thread(target=speak, args=(ai_response,), daemon=True).start()
    return jsonify({"ai_response": ai_response})


@app.route("/start", methods=["POST"])
def start():
    global _record_thread, _audio_result
    cancel_tts()
    _audio_result = {"path": None}

    def run():
        path = start_recording()
        _audio_result["path"] = path

    _record_thread = threading.Thread(target=run, daemon=True)
    _record_thread.start()
    return jsonify({"status": "recording"})


def _get_last_ai_question() -> str:
    """Return the most recent assistant message to use as correction context."""
    for msg in reversed(conversation):
        if msg["role"] == "assistant":
            return msg["content"]
    return ""


# Roles where LLM correction is applied after Whisper transcription
_CORRECTION_ROLES = {"interview", "deep_interview"}


@app.route("/stop", methods=["POST"])
def stop():
    global _record_thread

    stop_recording()
    if _record_thread:
        _record_thread.join()

    audio_path = _audio_result.get("path")
    if not audio_path:
        return jsonify({"error": "No audio recorded."}), 400

    try:
        raw_text = transcribe(audio_path, current_role)
        if not raw_text.strip():
            return jsonify({"error": "Could not detect speech. Please try again."}), 400

        # LLM word-correction pass for interview roles
        if current_role in _CORRECTION_ROLES:
            question_ctx = _get_last_ai_question()
            user_text = correct_transcription(raw_text, question_ctx)
        else:
            user_text = raw_text

        was_corrected = (user_text.strip() != raw_text.strip())

        conversation.append({"role": "user", "content": user_text})
        return jsonify({
            "user_text": user_text,
            "raw_text": raw_text if was_corrected else None,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


@app.route("/suggest", methods=["POST"])
def suggest():
    # Find the last interviewer question
    last_question = None
    for msg in reversed(conversation):
        if msg["role"] == "assistant":
            last_question = msg["content"]
            break

    if not last_question:
        return jsonify({"error": "No question to answer yet."}), 400

    ctx_parts = []
    if interview_context.get("resume"):
        ctx_parts.append(f"Resume:\n{interview_context['resume']}")
    if interview_context.get("jd"):
        ctx_parts.append(f"Job Description:\n{interview_context['jd']}")
    if interview_context.get("company"):
        ctx_parts.append(f"Company Info:\n{interview_context['company']}")
    ctx_block = "\n\n".join(ctx_parts)

    suggest_messages = [
        {
            "role": "system",
            "content": (
                f"You are a helpful assistant generating a strong, natural interview answer on behalf of the candidate {CANDIDATE_NAME}.\n"
                "Use the provided resume, JD, and company info to make the answer specific and realistic.\n"
                f"Answer in first person as {CANDIDATE_NAME}. Be concise, clear, and technically solid.\n"
                "Keep the answer under 80 words. No emojis, no markdown, plain text only.\n\n"
                + ctx_block
            ),
        },
        {
            "role": "user",
            "content": f"Interview question: {last_question}\n\nGenerate a strong answer for {CANDIDATE_NAME}.",
        },
    ]

    try:
        suggested = generate_response(suggest_messages)
        conversation.append({"role": "user", "content": suggested})
        threading.Thread(target=speak, args=(suggested,), daemon=True).start()
        return jsonify({"suggested": suggested})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/respond", methods=["POST"])
def respond():
    try:
        if deep_interview_state["enabled"]:
            total = len(deep_interview_state["questions"])
            current_index = deep_interview_state["current_index"]

            if deep_interview_state["completed"]:
                control_message = (
                    "[DEEP_INTERVIEW_CONTROL]\n"
                    "All required questions are completed.\n"
                    f"Reply in 1-2 sentences and tell {CANDIDATE_NAME} to click Assessment for pass/fail result."
                )
            else:
                next_index = current_index + 1
                if next_index < total:
                    next_question = deep_interview_state["questions"][next_index]
                    control_message = (
                        "[DEEP_INTERVIEW_CONTROL]\n"
                        f"{CANDIDATE_NAME} has just answered required question {current_index + 1}/{total}.\n"
                        "First, give concise feedback in 1 sentence.\n"
                        f"Then ask required question {next_index + 1}/{total} naturally: {next_question}\n"
                        "Do not skip the required question."
                    )
                    deep_interview_state["current_index"] = next_index
                else:
                    control_message = (
                        "[DEEP_INTERVIEW_CONTROL]\n"
                        f"{CANDIDATE_NAME} has just answered the final required question {current_index + 1}/{total}.\n"
                        f"Give concise final feedback in 1-2 sentences and tell {CANDIDATE_NAME} to click Assessment for pass/fail result."
                    )
                    deep_interview_state["completed"] = True

            deep_messages = conversation + [{"role": "user", "content": control_message}]
            ai_response = generate_response(deep_messages)
        else:
            ai_response = generate_response(conversation)

        conversation.append({"role": "assistant", "content": ai_response})
        threading.Thread(target=speak, args=(ai_response,), daemon=True).start()
        return jsonify({"ai_response": ai_response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/review", methods=["POST"])
def review():
    """Trigger AI feedback on the last answer, passing the answer text explicitly."""
    # Find the last user message (excluding review triggers)
    last_answer = None
    for msg in reversed(conversation):
        if msg["role"] == "user" and not is_control_user_message(msg["content"]):
            last_answer = msg["content"]
            break

    if not last_answer:
        return jsonify({"error": "No answer to review yet."}), 400

    review_message = f"REVIEW_LAST_ANSWER {last_answer}"
    conversation.append({"role": "user", "content": review_message})
    try:
        ai_response = generate_response(conversation)
    except Exception as error:
        return _llm_unavailable_response(error)

    conversation.append({"role": "assistant", "content": ai_response})
    speak(ai_response)
    return jsonify({"ai_response": ai_response})


@app.route("/assessment", methods=["POST"])
def assessment():
    transcript = build_transcript_for_assessment()
    if not transcript.strip():
        return jsonify({"error": "No interview content to assess yet."}), 400

    context_parts = []
    if interview_context.get("resume"):
        context_parts.append(f"Resume:\n{interview_context['resume']}")
    if interview_context.get("jd"):
        context_parts.append(f"Job Description:\n{interview_context['jd']}")
    if interview_context.get("company"):
        context_parts.append(f"Company Info:\n{interview_context['company']}")
    context_block = "\n\n".join(context_parts)

    mode = "deep_interview" if deep_interview_state["enabled"] else current_role

    assessment_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict technical interviewer assessing pass/fail.\n"
                "Judge communication, technical depth, correctness, and problem-solving evidence.\n"
                "Output plain text only with this exact format:\n"
                "Result: PASS or FAIL\n"
                "Score: X/10\n"
                "Summary: 1-2 sentences\n"
                "Strengths: comma-separated\n"
                "Weaknesses: comma-separated\n"
                "Decision Reason: 1-2 sentences\n"
                "No markdown, no bullets, no emojis."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Mode: {mode}\n\n"
                f"Interview context:\n{context_block or 'None'}\n\n"
                f"Transcript:\n{transcript}\n\n"
                "Assess whether candidate should pass or fail this interview."
            ),
        },
    ]

    try:
        ai_response = generate_response(assessment_messages)
        speak(ai_response)
        return jsonify({"ai_response": ai_response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/reset", methods=["POST"])
def reset():
    cancel_tts()
    init_conversation("interview")
    return jsonify({"status": "ok"})


@app.route("/debug")
def debug_stt():
    return render_template("debug_stt.html")


_debug_record_thread = None
_debug_audio_result = {"path": None}


@app.route("/debug/start", methods=["POST"])
def debug_start():
    global _debug_record_thread, _debug_audio_result
    _debug_audio_result = {"path": None}

    def run():
        path = start_recording()
        _debug_audio_result["path"] = path

    _debug_record_thread = threading.Thread(target=run, daemon=True)
    _debug_record_thread.start()
    return jsonify({"status": "recording"})


@app.route("/debug/stop", methods=["POST"])
def debug_stop():
    global _debug_record_thread

    stop_recording()
    if _debug_record_thread:
        _debug_record_thread.join()

    audio_path = _debug_audio_result.get("path")
    if not audio_path:
        return jsonify({"error": "No audio recorded."}), 400

    try:
        role = request.args.get("role", "interview")
        result = transcribe_debug(audio_path, role)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


# ─────────────────────────────────────────────
# Real-time transcription — rolling buffer
# ─────────────────────────────────────────────
class RollingBuffer:
    """
    Ring buffer for incoming 16 kHz f32 PCM.

    capacity : 3 s  = 48 000 samples
    window   : 800 ms = 12 800 samples  (fed to Whisper)
    step     : 200 ms =  3 200 samples  (emit frequency)
    """
    CAPACITY = 48_000
    WINDOW   = 12_800
    STEP     =  3_200

    def __init__(self):
        self._buf      = np.zeros(self.CAPACITY, dtype=np.float32)
        self._head     = 0       # next write position (mod CAPACITY)
        self._count    = 0       # total samples written, capped at CAPACITY
        self._step_acc = 0       # samples accumulated toward next emit

    def push(self, samples: np.ndarray) -> list:
        """
        Write samples into the ring buffer.
        Returns a list of np.ndarray windows (each WINDOW long) ready to
        be transcribed — one per STEP worth of new data.
        """
        n = len(samples)
        if n == 0:
            return []

        # Clip to capacity so we never write more than one full rotation
        if n > self.CAPACITY:
            samples = samples[-self.CAPACITY:]
            n = self.CAPACITY

        # Write — may wrap around
        first = min(n, self.CAPACITY - self._head)
        self._buf[self._head:self._head + first] = samples[:first]
        if first < n:
            self._buf[:n - first] = samples[first:]

        self._head      = (self._head + n) % self.CAPACITY
        self._count     = min(self._count + n, self.CAPACITY)
        self._step_acc += n

        windows = []
        while self._step_acc >= self.STEP:
            self._step_acc -= self.STEP
            if self._count >= self.WINDOW:
                windows.append(self._extract())

        return windows

    def _extract(self) -> np.ndarray:
        """Return the most recent WINDOW samples as a contiguous f32 array."""
        end   = self._head
        start = (end - self.WINDOW) % self.CAPACITY
        if start < end:
            return self._buf[start:end].copy()
        return np.concatenate([self._buf[start:], self._buf[:end]])


# Per-socket-session state — interview real-time mode
_rt_sessions: dict = {}
_rt_sessions_lock  = threading.Lock()


@socketio.on("rt_start")
def on_rt_start():
    sid = request.sid
    q   = queue_module.Queue(maxsize=2)
    buf = RollingBuffer()

    def _worker():
        while True:
            item = q.get()
            if item is None:
                break
            try:
                text = transcribe_pcm(item)
                if text:
                    socketio.emit("rt_transcript", {"text": text}, to=sid)
            except Exception:
                pass
            finally:
                q.task_done()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    with _rt_sessions_lock:
        _rt_sessions[sid] = {"buffer": buf, "queue": q, "worker": t, "active": True}

    emit("rt_ready", {"status": "ok"})


@socketio.on("rt_pcm")
def on_rt_pcm(data):
    sid = request.sid

    with _rt_sessions_lock:
        rt_sess = _rt_sessions.get(sid)
    if rt_sess and rt_sess["active"]:
        samples = np.frombuffer(data, dtype=np.float32)
        for win in rt_sess["buffer"].push(samples):
            try:
                rt_sess["queue"].put_nowait(win)
            except queue_module.Full:
                pass


@socketio.on("rt_stop")
def on_rt_stop():
    _rt_cleanup(request.sid)


@socketio.on("disconnect")
def on_disconnect():
    _rt_cleanup(request.sid)


def _rt_cleanup(sid: str):
    with _rt_sessions_lock:
        session = _rt_sessions.pop(sid, None)
    if not session:
        return
    session["active"] = False
    try:
        session["queue"].put_nowait(None)   # sentinel → worker exits
    except queue_module.Full:
        session["queue"].put(None)           # block until space


# ─────────────────────────────────────────────

if __name__ == "__main__":
    init_conversation()
    socketio.run(app, debug=False, port=5001)
