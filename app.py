"""Welfare Scheme Assistant — Streamlit application.

Supports English, Hindi, Marathi, Bengali and Tamil.

The UI delegates eligibility and chat processing to ``welfare_crew.run``.
Conversation/session state is managed by ``session_memory``.
"""

from __future__ import annotations

import html
import os
import sys
import traceback
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv

# Streamlit requires set_page_config() to be the first Streamlit command.
st.set_page_config(
    page_title="Welfare Scheme Assistant · कल्याण योजना",
    page_icon="🇮🇳",
    layout="centered",
)

# Load local .env values before importing the crew/LLM modules.
load_dotenv()

# Make Streamlit Cloud Secrets available to integrations that read os.environ.
# llm_client.py and tavily_search.py also read st.secrets directly, but this
# keeps local and cloud configuration consistent.
for _secret_name in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
    if not os.getenv(_secret_name, "").strip():
        try:
            _secret_value = str(st.secrets.get(_secret_name, "")).strip()
            if _secret_value:
                os.environ[_secret_name] = _secret_value
        except Exception:
            # Local runs may not have Streamlit Secrets configured.
            pass

# Imports from the project are kept after page configuration so modules that
# access Streamlit (including the LLM client) cannot precede set_page_config.
try:
    from src.data_pipeline.embedder import BM25
    from src.memory.session_memory import (
        init_db,
        get_session,
        save_session,
        reset_session,
        update_language,
        needs_binary_buttons,
        needs_occupation_buttons,
    )
    from src.utils.checklist import generate_checklist_pdf

    # Some persisted BM25 objects may have been pickled with __main__.BM25.
    # Keep this compatibility alias before any code attempts to load them.
    sys.modules["__main__"].BM25 = BM25

    from src.crew.welfare_crew import run

except Exception as exc:
    print(
        f"[STARTUP IMPORT ERROR] {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    traceback.print_exc()
    st.error(
        "The application could not load one of its components. "
        "Please check the deployment logs and application configuration."
    )
    st.stop()


# ---------------------------------------------------------------------------
# DATABASE INITIALIZATION
# ---------------------------------------------------------------------------

try:
    init_db()
except Exception as exc:
    print(
        f"[DATABASE INITIALIZATION ERROR] {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    traceback.print_exc()
    st.error(
        "The application could not initialize its session database. "
        "Please check the application logs."
    )
    st.stop()


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

LANG_OPTIONS = {
    "हिंदी (Hindi)": "hi",
    "English": "en",
    "मराठी (Marathi)": "mr",
    "বাংলা (Bengali)": "bn",
    "தமிழ் (Tamil)": "ta",
}

WELCOME_MSGS = {
    "en": (
        "🙏 Welcome to Welfare Scheme Assistant.\n\n"
        "I can help you with:\n"
        "• Which government schemes you may qualify for\n"
        "• Documents needed for a scheme\n"
        "• How to apply, step by step\n"
        "• Benefits, amounts and helpline numbers\n\n"
        "Ask me anything, or tap **Start Eligibility Check** below.\n\n"
        "_I remember our conversation — no need to repeat yourself!_"
    ),
    "hi": (
        "🙏 कल्याण योजना सहायक में आपका स्वागत है।\n\n"
        "मैं आपकी मदद कर सकता हूँ:\n"
        "• आपके लिए उपयुक्त सरकारी योजनाएँ ढूँढने में\n"
        "• योजना के लिए जरूरी दस्तावेज़ जानने में\n"
        "• आवेदन की प्रक्रिया समझने में\n"
        "• लाभ, राशि और हेल्पलाइन नंबर जानने में\n\n"
        "कुछ भी पूछें, या नीचे **Start Eligibility Check** दबाएँ।\n\n"
        "_मुझे हमारी बातचीत याद रहती है — बार-बार दोहराने की जरूरत नहीं!_"
    ),
    "mr": (
        "🙏 कल्याण योजना सहाय्यकामध्ये आपले स्वागत आहे.\n\n"
        "मी मदत करू शकतो:\n"
        "• तुमच्यासाठी योग्य सरकारी योजना शोधण्यात\n"
        "• आवश्यक कागदपत्रे जाणून घेण्यात\n"
        "• अर्ज करण्याची प्रक्रिया समजून घेण्यात\n\n"
        "काहीही विचारा किंवा **Start Eligibility Check** दाबा.\n\n"
        "_मला आपले संभाषण आठवते!_"
    ),
    "bn": (
        "🙏 কল্যাণ প্রকল্প সহকারীতে আপনাকে স্বাগত জানাই।\n\n"
        "আমি সাহায্য করতে পারি:\n"
        "• আপনার জন্য উপযুক্ত সরকারি প্রকল্প খুঁজে দিতে\n"
        "• প্রয়োজনীয় কাগজপত্র জানাতে\n"
        "• আবেদন করার পদ্ধতি বুঝিয়ে দিতে\n\n"
        "যেকোনো প্রশ্ন করুন, অথবা **Start Eligibility Check** চাপুন।\n\n"
        "_আমি আমাদের কথোপকথন মনে রাখি!_"
    ),
    "ta": (
        "🙏 நலன் திட்ட உதவியாளரில் உங்களை வரவேற்கிறோம்.\n\n"
        "நான் உதவ முடியும்:\n"
        "• உங்களுக்குப் பொருத்தமான அரசு திட்டங்களைக் கண்டறிய\n"
        "• தேவையான ஆவணங்களை அறிய\n"
        "• விண்ணப்பிக்கும் முறையைப் புரிந்துகொள்ள\n\n"
        "எதையும் கேளுங்கள் அல்லது **Start Eligibility Check** அழுத்தவும்.\n\n"
        "_உங்கள் உரையாடல் எனக்கு நினைவிருக்கும்!_"
    ),
}

CTA_LABELS = {
    "en": "🔍 Start Eligibility Check",
    "hi": "🔍 पात्रता जाँच शुरू करें",
    "mr": "🔍 पात्रता तपासणी सुरू करा",
    "bn": "🔍 যোগ্যতা পরীক্ষা শুরু করুন",
    "ta": "🔍 தகுதி சரிபார்ப்பை தொடங்குங்கள்",
}

YES_LABELS = {
    "en": "✅ Yes",
    "hi": "✅ हाँ",
    "mr": "✅ होय",
    "bn": "✅ হ্যাঁ",
    "ta": "✅ ஆம்",
}

NO_LABELS = {
    "en": "❌ No",
    "hi": "❌ नहीं",
    "mr": "❌ नाही",
    "bn": "❌ না",
    "ta": "❌ இல்லை",
}

OCCUPATION_LABELS = {
    "en": ["🌾 Farmer", "👷 Labourer", "👩 Woman HoH", "📚 Student"],
    "hi": ["🌾 किसान", "👷 मजदूर", "👩 महिला", "📚 छात्र"],
    "mr": ["🌾 शेतकरी", "👷 मजूर", "👩 महिला प्रमुख", "📚 विद्यार्थी"],
    "bn": ["🌾 কৃষক", "👷 শ্রমিক", "👩 মহিলা", "📚 ছাত্র"],
    "ta": ["🌾 விவசாயி", "👷 தொழிலாளர்", "👩 பெண் தலைவி", "📚 மாணவர்"],
}

PLACEHOLDERS = {
    "en": "Type your question...",
    "hi": "अपना सवाल लिखें...",
    "mr": "तुमचा प्रश्न लिहा...",
    "bn": "আপনার প্রশ্ন লিখুন...",
    "ta": "உங்கள் கேள்வியை தட்டச்சு செய்யுங்கள்...",
}

SEND_LABELS = {
    "en": "Send ➤",
    "hi": "भेजें ➤",
    "mr": "पाठवा ➤",
    "bn": "পাঠান ➤",
    "ta": "அனுப்பு ➤",
}

CHECKLIST_INFO = {
    "en": "Complete the eligibility check above to unlock your personalised PDF checklist.",
    "hi": "अपनी व्यक्तिगत PDF चेकलिस्ट पाने के लिए ऊपर पात्रता जाँच पूरी करें।",
    "mr": "वैयक्तिक PDF चेकलिस्ट मिळवण्यासाठी वरील पात्रता तपासणी पूर्ण करा.",
    "bn": "ব্যক্তিগত PDF চেকলিস্ট পেতে উপরে যোগ্যতা পরীক্ষা সম্পন্ন করুন।",
    "ta": "தனிப்பயன் PDF பட்டியலைப் பெற மேலே தகுதி சரிபார்ப்பை முடிக்கவும்.",
}


# ---------------------------------------------------------------------------
# PAGE STYLING
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #ECE5DD;
    }

    .wa-header {
        background: linear-gradient(135deg, #075E54, #128C7E);
        color: #FFFFFF;
        padding: 14px 20px;
        border-radius: 14px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
    }

    .wa-avatar {
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.2);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        flex-shrink: 0;
    }

    .wa-name {
        font-weight: 700;
        font-size: 17px;
    }

    .wa-sub {
        font-size: 11px;
        opacity: 0.85;
        margin-top: 2px;
    }

    .wa-langs {
        font-size: 11px;
        opacity: 0.75;
        margin-top: 2px;
    }

    .msg-user {
        background: #DCF8C6;
        color: #111111;
        padding: 10px 14px;
        border-radius: 18px 18px 4px 18px;
        margin: 5px 0 5px 80px;
        font-size: 15px;
        line-height: 1.6;
        overflow-wrap: anywhere;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.15);
    }

    .msg-bot {
        background: #FFFFFF;
        color: #111111;
        padding: 10px 14px;
        border-radius: 18px 18px 18px 4px;
        margin: 5px 80px 5px 0;
        font-size: 15px;
        line-height: 1.6;
        border: 1px solid #E8E8E8;
        overflow-wrap: anywhere;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }

    .section-label {
        font-size: 11px;
        font-weight: 700;
        color: #666666;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 14px 0 6px;
    }

    @media (max-width: 640px) {
        .msg-user {
            margin-left: 28px;
        }
        .msg-bot {
            margin-right: 28px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# SESSION STATE HELPERS
# ---------------------------------------------------------------------------

def _initialize_session_state() -> None:
    """Create Streamlit session keys once per browser session."""
    defaults: dict[str, Any] = {
        "sid": None,
        "messages": [],
        "eligible_ids": [],
        "started": False,
        "pending_input": None,
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            # Avoid sharing mutable defaults between sessions/reruns.
            st.session_state[key] = (
                list(default_value)
                if isinstance(default_value, list)
                else default_value
            )

    if st.session_state.sid is None:
        st.session_state.sid = str(uuid.uuid4())


def _get_current_session() -> dict[str, Any]:
    """Fetch the persisted session for the current browser session ID."""
    return get_session(st.session_state.sid) or {}


def _append_message(role: str, content: str) -> None:
    """Append a chat message in a consistent format."""
    st.session_state.messages.append(
        {
            "role": role,
            "content": str(content),
        }
    )


def _render_message(message: dict[str, Any]) -> None:
    """Render a chat bubble while escaping untrusted message content."""
    role = message.get("role", "assistant")
    css_class = "msg-user" if role == "user" else "msg-bot"

    # Escape HTML first. Only the small formatting tags added below are allowed.
    content = html.escape(str(message.get("content", "")))
    content = re_sub_markdown_bold(content)
    content = re_sub_markdown_italic(content)
    content = content.replace("\n", "<br>")

    st.markdown(
        f'<div class="{css_class}">{content}</div>',
        unsafe_allow_html=True,
    )


def re_sub_markdown_bold(text: str) -> str:
    """Support basic **bold** formatting in escaped text."""
    import re

    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def re_sub_markdown_italic(text: str) -> str:
    """Support basic *italic* and _italic_ formatting in escaped text."""
    import re

    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return re.sub(r"(?<!_)_([^_]+)_(?!_)", r"<em>\1</em>", text)


def _handle_run_error(action: str, exc: Exception) -> None:
    """Log the technical error and show a non-sensitive UI message."""
    print(
        f"[{action} ERROR] {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    traceback.print_exc()
    st.error(
        "The assistant is temporarily unavailable. "
        "Please try again shortly."
    )


_initialize_session_state()
sid = st.session_state.sid


# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="wa-header">
        <div class="wa-avatar">🤖</div>
        <div>
            <div class="wa-name">Welfare Scheme Assistant &nbsp;🇮🇳</div>
            <div class="wa-sub">
                कल्याण योजना सहायक · நலன் திட்ட உதவியாளர் ·
                কল্যাণ প্রকল্প · कल्याण योजना
            </div>
            <div class="wa-langs">
                Supports: English · हिंदी · मराठी · বাংলা · தமிழ்
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# LANGUAGE SELECTOR AND RESET CONTROL
# ---------------------------------------------------------------------------

col_language, col_reset = st.columns([4, 1])

with col_language:
    session = _get_current_session()
    current_language = session.get("language", "hi")

    language_labels = list(LANG_OPTIONS.keys())
    language_codes = list(LANG_OPTIONS.values())
    default_index = (
        language_codes.index(current_language)
        if current_language in language_codes
        else 0
    )

    selected_language_label = st.selectbox(
        "Language",
        options=language_labels,
        index=default_index,
        label_visibility="collapsed",
        key="lang_select",
    )
    selected_language = LANG_OPTIONS[selected_language_label]

    # Explicit user selection takes priority over automatic language detection.
    if selected_language != current_language:
        update_language(session, selected_language, "user_selected")
        save_session(sid, session)
        st.rerun()

with col_reset:
    if st.button("🔄 Reset", use_container_width=True):
        reset_session(sid)
        st.session_state.messages = []
        st.session_state.eligible_ids = []
        st.session_state.started = False
        st.session_state.pending_input = None
        st.session_state.sid = str(uuid.uuid4())
        st.rerun()

st.divider()


# ---------------------------------------------------------------------------
# WELCOME MESSAGE
# ---------------------------------------------------------------------------

if not st.session_state.started:
    session = _get_current_session()
    language_code = session.get("language", "hi")
    welcome_message = WELCOME_MSGS.get(
        language_code,
        WELCOME_MSGS["hi"],
    )

    _append_message("assistant", welcome_message)
    st.session_state.started = True
    st.rerun()


# ---------------------------------------------------------------------------
# RENDER CHAT HISTORY
# ---------------------------------------------------------------------------

for chat_message in st.session_state.messages:
    _render_message(chat_message)


# ---------------------------------------------------------------------------
# PROCESS PENDING USER INPUT
# ---------------------------------------------------------------------------

if st.session_state.pending_input is not None:
    pending_text = st.session_state.pending_input
    st.session_state.pending_input = None

    status_placeholder = st.empty()
    status_lines: list[str] = []

    def _on_status(status_message: str) -> None:
        """Show unique progress events, including explicit Tavily events."""
        clean_status = str(status_message).strip()
        if not clean_status:
            return

        # Guard against duplicate callback emissions from nested agent calls.
        if status_lines and status_lines[-1] == clean_status:
            return

        status_lines.append(clean_status)
        rendered_lines = [
            f"<div style='color:#666;font-size:13px;line-height:1.5;margin:4px 0'>"
            f"{html.escape(line)}</div>"
            for line in status_lines
        ]
        status_placeholder.markdown(
            "".join(rendered_lines),
            unsafe_allow_html=True,
        )

    try:
        reply, eligible_ids = run(
            sid,
            pending_text,
            status_cb=_on_status,
        )

        status_placeholder.empty()

        if eligible_ids:
            st.session_state.eligible_ids = eligible_ids

        _append_message("assistant", reply)
        st.rerun()

    except Exception as exc:
        status_placeholder.empty()
        _handle_run_error("CHAT", exc)


# ---------------------------------------------------------------------------
# ELIGIBILITY CHECK START BUTTON
# ---------------------------------------------------------------------------

session = _get_current_session()
in_eligibility_flow = session.get("in_eligibility_flow", False)
eligibility_done = session.get("eligibility_done", False)
confirmed_facts = session.get("confirmed_facts") or {}
language_code = session.get("language", "hi")

if (
    not in_eligibility_flow
    and not eligibility_done
    and not confirmed_facts.get("occupation")
):
    if st.button(
        CTA_LABELS.get(language_code, CTA_LABELS["en"]),
        use_container_width=True,
        type="primary",
    ):
        cta_placeholder = st.empty()
        cta_placeholder.caption("⏳ Starting eligibility check...")

        try:
            reply, eligible_ids = run(
                sid,
                "__init__",
                status_cb=lambda _message: None,
            )

            cta_placeholder.empty()

            if eligible_ids:
                st.session_state.eligible_ids = eligible_ids

            _append_message("assistant", reply)
            st.rerun()

        except Exception as exc:
            cta_placeholder.empty()
            _handle_run_error("ELIGIBILITY START", exc)


# ---------------------------------------------------------------------------
# YES / NO QUICK-REPLY BUTTONS
# ---------------------------------------------------------------------------

session = _get_current_session()

if needs_binary_buttons(session):
    language_code = session.get("language", "hi")
    yes_label = YES_LABELS.get(language_code, YES_LABELS["en"])
    no_label = NO_LABELS.get(language_code, NO_LABELS["en"])

    col_yes, col_no = st.columns(2)

    with col_yes:
        if st.button(
            yes_label,
            key="btn_yes",
            use_container_width=True,
        ):
            _append_message("user", yes_label)
            st.session_state.pending_input = yes_label
            st.rerun()

    with col_no:
        if st.button(
            no_label,
            key="btn_no",
            use_container_width=True,
        ):
            _append_message("user", no_label)
            st.session_state.pending_input = no_label
            st.rerun()


# ---------------------------------------------------------------------------
# OCCUPATION QUICK-REPLY BUTTONS
# ---------------------------------------------------------------------------

session = _get_current_session()

if needs_occupation_buttons(session):
    language_code = session.get("language", "hi")
    occupation_options = OCCUPATION_LABELS.get(
        language_code,
        OCCUPATION_LABELS["en"],
    )

    occupation_columns = st.columns(len(occupation_options))

    for index, label in enumerate(occupation_options):
        with occupation_columns[index]:
            if st.button(
                label,
                key=f"occupation_{index}",
                use_container_width=True,
            ):
                _append_message("user", label)
                st.session_state.pending_input = label
                st.rerun()


# ---------------------------------------------------------------------------
# TEXT INPUT FORM
# ---------------------------------------------------------------------------

session = _get_current_session()
language_code = session.get("language", "hi")

with st.form("chat_form", clear_on_submit=True):
    input_col, send_col = st.columns([5, 1])

    with input_col:
        user_input = st.text_input(
            "Message",
            label_visibility="collapsed",
            placeholder=PLACEHOLDERS.get(
                language_code,
                PLACEHOLDERS["en"],
            ),
        )

    with send_col:
        send_clicked = st.form_submit_button(
            SEND_LABELS.get(language_code, SEND_LABELS["en"]),
            use_container_width=True,
        )

if send_clicked and user_input.strip():
    cleaned_input = user_input.strip()
    _append_message("user", cleaned_input)
    st.session_state.pending_input = cleaned_input
    st.rerun()


# ---------------------------------------------------------------------------
# DOCUMENT CHECKLIST
# ---------------------------------------------------------------------------

st.divider()
st.markdown(
    '<div class="section-label">📋 Your Document Checklist</div>',
    unsafe_allow_html=True,
)

session = _get_current_session()
language_code = session.get("language", "en")
eligible_ids = st.session_state.eligible_ids or []

if eligible_ids:
    try:
        pdf_bytes = generate_checklist_pdf(eligible_ids, language_code)

        checklist_col, details_col = st.columns([2, 3])

        with checklist_col:
            st.download_button(
                label="⬇️ Download PDF",
                data=pdf_bytes,
                file_name="welfare_checklist.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with details_col:
            count = len(eligible_ids)
            st.success(
                f"✓ {count} eligible scheme{'s' if count != 1 else ''} found"
            )
            st.caption(
                "Bring this PDF to your nearest Common Service Centre "
                "(CSC) / Jan Seva Kendra."
            )
            st.caption("Schemes: " + ", ".join(map(str, eligible_ids)))

    except Exception as exc:
        print(
            f"[CHECKLIST ERROR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        st.warning(
            "Your eligibility results are available, but the PDF checklist "
            "could not be generated. Please try again later."
        )
else:
    st.info(
        CHECKLIST_INFO.get(
            language_code,
            CHECKLIST_INFO["en"],
        )
    )


# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "Powered by Google Gemini Flash-Lite · "
    "FAISS + BM25 Hybrid RAG · MyScheme.gov.in · Tavily Live Search"
)
