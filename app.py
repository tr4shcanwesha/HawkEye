"""
Sentinel - AI CCTV Surveillance Dashboard (single-file Streamlit app)

Run:  pip install streamlit
      streamlit run sentinel_app.py

NOTE: Event detection and chat answers are SIMULATED (see analyze_video / answer_query).
Swap those two functions for your real vision model / video-LLM calls.
"""
import hashlib
import random
from datetime import datetime

import streamlit as st

st.set_page_config(page_title="Sentinel", page_icon="🛡️", layout="wide")

# ---------- Theme ----------
st.markdown(
    """
<style>
.stApp { background:#0b0e14; color:#e6e9ef; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.2rem; max-width:1600px; }
.brand { font-size:1.5rem; font-weight:800; letter-spacing:.12em; }
.brand span { color:#ff3b4e; }
.badge { display:inline-block; padding:3px 10px; border-radius:6px; font-size:.72rem;
         font-weight:700; letter-spacing:.08em; margin-right:8px; }
.badge.live { background:#ff3b4e; color:#fff; }
.badge.rec  { background:#1f2733; color:#9fb0c7; border:1px solid #2c3848; }
.meta { color:#8b97a8; font-size:.85rem; margin-bottom:.6rem; }
.alert { border-radius:10px; padding:10px 12px; margin-bottom:8px; border-left:5px solid; }
.alert .t { font-weight:700; font-size:.9rem; }
.alert .d { font-size:.78rem; opacity:.85; margin-top:2px; }
.alert .ts { float:right; font-family:monospace; font-size:.8rem; }
.sev-high { background:#3a1219; border-color:#ff3b4e; }
.sev-med  { background:#3a2c10; border-color:#ffb020; }
.sev-low  { background:#10283a; border-color:#3ea6ff; }
.panel-title { font-size:.75rem; letter-spacing:.14em; color:#8b97a8; margin:.2rem 0 .5rem; }
div[data-testid="stFileUploader"] section { background:#121823; border:1px dashed #2c3848; }
.stButton>button { background:#121823; color:#e6e9ef; border:1px solid #2c3848; border-radius:999px; }
.stButton>button:hover { border-color:#ff3b4e; color:#ff3b4e; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- State ----------
ss = st.session_state
ss.setdefault("videos", {})      # id -> dict(name, data, title, camera, uploaded, size, events, chat)
ss.setdefault("current", None)
ss.setdefault("start", 0)
ss.setdefault("up_n", 0)         # bump to reset file-uploader widgets
ss.setdefault("is_live", False)

SEV_CLASS = {"high": "sev-high", "med": "sev-med", "low": "sev-low"}
SEV_RANK = {"high": 0, "med": 1, "low": 2}


def fmt_t(s: int) -> str:
    return f"{s // 60:02d}:{s % 60:02d}"


# ---------- Simulated AI (replace with real model calls) ----------
def analyze_video(vid: str, duration: int = 180) -> list:
    rnd = random.Random(vid)
    kinds = [
        ("Motion Detected", "med", "Movement in frame near the doorway"),
        ("Unauthorized Entry", "high", "Person entered restricted zone"),
        ("Person Loitering", "med", "Person stationary for 30+ seconds"),
        ("Vehicle Arrived", "low", "Red car entered the parking area"),
        ("Vehicle Arrived", "low", "White van stopped at the gate"),
        ("Unattended Object", "high", "Bag left near entrance"),
    ]
    picks = rnd.sample(kinds, k=5)
    times = sorted(rnd.sample(range(5, duration - 5), k=5))
    return [{"t": t, "type": k[0], "sev": k[1], "desc": k[2]} for t, k in zip(times, picks)]


def answer_query(q: str, events: list) -> str:
    ql = q.lower()
    rules = [
        (("car", "vehicle", "van", "truck"), "Vehicle"),
        (("entry", "enter", "unauthor", "break", "intru"), "Unauthorized"),
        (("motion", "move"), "Motion"),
        (("loiter", "stand", "wait", "person", "people"), "Loitering"),
        (("bag", "object", "left", "unattended"), "Unattended"),
    ]
    for words, key in rules:
        if any(w in ql for w in words):
            hits = [e for e in events if key.lower() in e["type"].lower()]
            if hits:
                lines = "\n".join(f"- **{fmt_t(e['t'])}**: {e['desc']}" for e in hits)
                return f"I found {len(hits)} matching event(s):\n{lines}"
            return "I didn't find any matching events in this footage."
    lines = "\n".join(f"- **{fmt_t(e['t'])}** {e['type']}" for e in events)
    return f"Here is a summary of detected events:\n{lines}"


# ---------- Helpers ----------
def ingest(file, replace_current: bool = False):
    data = file.getvalue()
    vid = hashlib.md5(data).hexdigest()[:10]
    if replace_current and ss.current in ss.videos and ss.current != vid:
        del ss.videos[ss.current]
    if vid not in ss.videos:
        ss.videos[vid] = {
            "name": file.name,
            "data": data,
            "title": file.name.rsplit(".", 1)[0],
            "camera": "Cam 01 - Main Entrance",
            "uploaded": datetime.now(),
            "size": len(data) / 1_000_000,
            "events": analyze_video(vid),
            "chat": [{"role": "assistant",
                      "content": "Footage analyzed. Ask me anything, e.g. *When did the red car arrive?*"}],
        }
    ss.current, ss.start = vid, 0
    ss.up_n += 1


def seek(t: int):
    ss.start = t


# ---------- Layout ----------
left, right = st.columns([7, 3], gap="large")
cur = ss.videos.get(ss.current)

with left:
    st.markdown('<div class="brand">SENTINEL<span>.</span>AI</div>', unsafe_allow_html=True)
    tab_watch, tab_hist = st.tabs(["▶ Watch", "🗂 History"])

    # ----- Watch tab -----
    with tab_watch:
        if cur:
            badge = ('<span class="badge live">● LIVE</span>' if ss.is_live
                     else '<span class="badge rec">● RECORDED</span>')
            st.markdown(badge, unsafe_allow_html=True)
            ext = cur["name"].rsplit(".", 1)[-1].lower()
            st.video(cur["data"], start_time=int(ss.start))
            if ext == "avi":
                st.caption("⚠️ Browsers often can't play AVI. Analysis still works; convert to MP4 for playback.")

            cur["title"] = st.text_input("Video title", cur["title"], key=f"title_{ss.current}")
            cur["camera"] = st.text_input("Camera location", cur["camera"], key=f"cam_{ss.current}")
            st.markdown(
                f'<div class="meta">{cur["camera"]} · {cur["size"]:.1f} MB · '
                f'uploaded {cur["uploaded"]:%d %b %Y, %H:%M}</div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="panel-title">DETECTED EVENTS (click to jump)</div>', unsafe_allow_html=True)
            cols = st.columns(len(cur["events"]))
            for c, e in zip(cols, cur["events"]):
                c.button(f"{fmt_t(e['t'])} · {e['type']}", key=f"tag_{ss.current}_{e['t']}",
                         on_click=seek, args=(e["t"],), use_container_width=True)
        else:
            st.info("No footage loaded yet. Upload a video below to begin analysis.")

        st.markdown('<div class="panel-title">UPLOAD FOOTAGE</div>', unsafe_allow_html=True)
        up = st.file_uploader("Drag & drop or browse (MP4 / AVI / MOV / MKV)",
                              type=["mp4", "avi", "mov", "mkv"], key=f"up_{ss.up_n}")
        if up:
            ingest(up)
            st.rerun()

        if cur:
            with st.expander("🔁 Re-upload / replace current footage"):
                st.caption("Replaces the current video (and its analysis & chat) with a new file.")
                re_up = st.file_uploader("Choose replacement file", type=["mp4", "avi", "mov", "mkv"],
                                         key=f"reup_{ss.up_n}")
                if re_up:
                    ingest(re_up, replace_current=True)
                    st.rerun()

    # ----- History tab -----
    with tab_hist:
        if not ss.videos:
            st.info("Upload history is empty.")
        else:
            st.caption(f"{len(ss.videos)} video(s) this session, newest first.")
            for vid, v in sorted(ss.videos.items(), key=lambda kv: kv[1]["uploaded"], reverse=True):
                c1, c2, c3 = st.columns([6, 1.3, 1.3])
                marker = "▶ " if vid == ss.current else ""
                c1.markdown(
                    f"**{marker}{v['title']}**  \n"
                    f"<span class='meta'>{v['camera']} · {v['size']:.1f} MB · "
                    f"{v['uploaded']:%d %b, %H:%M} · {len(v['events'])} events · "
                    f"{len(v['chat']) - 1} queries</span>",
                    unsafe_allow_html=True,
                )
                if c2.button("Open", key=f"open_{vid}"):
                    ss.current, ss.start = vid, 0
                    st.rerun()
                if c3.button("Delete", key=f"del_{vid}"):
                    del ss.videos[vid]
                    if ss.current == vid:
                        ss.current = next(iter(ss.videos), None)
                    st.rerun()
                st.divider()

# ---------- Right: alerts + AI chat ----------
with right:
    st.markdown('<div class="panel-title">📌 PINNED ALERTS</div>', unsafe_allow_html=True)
    if cur:
        top = sorted(cur["events"], key=lambda e: (SEV_RANK[e["sev"]], e["t"]))[:3]
        for e in top:
            st.markdown(
                f'<div class="alert {SEV_CLASS[e["sev"]]}">'
                f'<span class="ts">{fmt_t(e["t"])}</span>'
                f'<div class="t">{e["type"]}</div><div class="d">{e["desc"]}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("Alerts will appear here after footage is analyzed.")

    st.markdown('<div class="panel-title">💬 ASK SENTINEL AI</div>', unsafe_allow_html=True)
    feed = st.container(height=420, border=True)
    if cur:
        with feed:
            for m in cur["chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

    prompt = st.chat_input("Ask about the video…", disabled=cur is None)
    if prompt and cur:
        cur["chat"].append({"role": "user", "content": prompt})
        cur["chat"].append({"role": "assistant", "content": answer_query(prompt, cur["events"])})
        st.rerun()