
"""
answer_agent.py — Answer generation + dedicated slot extractor.

Responsibilities:
    1. Extract individual eligibility slot values.
    2. Generate the next eligibility question.
    3. Answer welfare scheme, document and application questions.
    4. Perform confidence-based hybrid RAG.
    5. Trigger Tavily external search when local retrieval is insufficient.
    6. Generate general welfare answers.
    7. Maintain conversation summaries.

Architecture:
    Local Retrieval: FAISS + BM25
    External Search: Tavily
    Answer Generation: Configured LLM client

Progress transparency:
    - Avoid duplicate slot-extraction status messages.
    - Show when Tavily is triggered.
    - Display retrieval confidence.
    - Display the number of external sources returned.
    - Explicitly indicate when external search is skipped.
"""

from typing import Callable, Optional
import time

from src.tools.scheme_search_tool import (
    search,
    format_results_for_prompt,
    CONF_HIGH,
    CONF_MEDIUM,
)

from src.utils.tavily_search import (
    search_welfare_schemes,
    is_available,
)

from src.utils.llm_client import (
    call_strong,
    call_fast,
    parse_json_response,
)

from src.utils.prompts import (
    SCHEME_ANSWER_SYSTEM,
    SCHEME_ANSWER_PROMPT,
    GENERAL_ANSWER_SYSTEM,
    GENERAL_ANSWER_PROMPT,
    SLOT_QUESTION_PROMPT,
    SLOT_EXTRACTOR_SYSTEM,
    SLOT_EXTRACTOR_PROMPT,
    SUMMARY_PROMPT,
    TAVILY_BLOCK_TEMPLATE,
    get_status,
)

from src.utils.language import get_language_name

from src.memory.session_memory import (
    get_history_text,
    session_to_profile_text,
)

from src.memory.usage_logger import (
    log_retrieval,
    log_tavily,
    log_cache_hit,
)

from src.utils.cache import (
    get_cached,
    set_cached,
    make_key,
)


# =========================================================
# 1. PROGRESS MESSAGE HELPERS
# =========================================================

def _emit_status(
    status_cb: Callable[[str], None],
    message: str,
) -> None:
    """
    Emit progress safely.

    A UI callback failure must not interrupt answer generation.
    """

    if not message:
        return

    try:
        status_cb(message)
    except Exception as exc:
        print(f"[STATUS CALLBACK ERROR] {exc}")


def _get_tavily_status(
    lang: str,
    event: str,
    confidence: float = 0.0,
    source_count: int = 0,
) -> str:
    """
    Return localized progress messages for Tavily activity.

    Events:
        high       : Local retrieval was sufficient.
        medium     : Tavily enhancement triggered.
        low        : Tavily live search triggered.
        unavailable: Tavily is not configured.
        success    : Tavily returned usable information.
        empty      : Tavily returned no usable information.
    """

    messages = {

        "en": {
            "high": (
                "📚 Local retrieval confidence is high "
                f"({confidence:.2f}); Tavily external search "
                "was not triggered."
            ),
            "medium": (
                "🌐 Local retrieval confidence is moderate "
                f"({confidence:.2f}); triggering Tavily "
                "to supplement the local knowledge base..."
            ),
            "low": (
                "🌐 Local retrieval confidence is low "
                f"({confidence:.2f}); triggering Tavily "
                "external search..."
            ),
            "unavailable": (
                "⚠️ Tavily is not configured. "
                "External search was not performed. "
                "Continuing with local knowledge."
            ),
            "success": (
                f"✅ Tavily returned {source_count} usable sources. "
                "Combining external information with local results..."
            ),
            "success_unknown": (
                "✅ Tavily returned additional information. "
                "Combining it with local results..."
            ),
            "empty": (
                "⚠️ Tavily search was attempted but returned "
                "no usable sources. Continuing with local results."
            ),
        },

        "hi": {
            "high": (
                "📚 स्थानीय जानकारी पर्याप्त है "
                f"({confidence:.2f})। Tavily खोज की आवश्यकता नहीं है।"
            ),
            "medium": (
                "🌐 स्थानीय जानकारी की विश्वसनीयता मध्यम है "
                f"({confidence:.2f})। अतिरिक्त जानकारी के लिए "
                "Tavily खोज शुरू की जा रही है..."
            ),
            "low": (
                "🌐 स्थानीय जानकारी की विश्वसनीयता कम है "
                f"({confidence:.2f})। Tavily पर बाहरी खोज शुरू की जा रही है..."
            ),
            "unavailable": (
                "⚠️ Tavily कॉन्फ़िगर नहीं है। "
                "स्थानीय जानकारी का उपयोग जारी है।"
            ),
            "success": (
                f"✅ Tavily से {source_count} उपयोगी स्रोत मिले। "
                "स्थानीय और बाहरी जानकारी को जोड़ा जा रहा है..."
            ),
            "success_unknown": (
                "✅ Tavily से अतिरिक्त जानकारी मिली। "
                "स्थानीय जानकारी के साथ जोड़ा जा रहा है..."
            ),
            "empty": (
                "⚠️ Tavily खोज से उपयोगी जानकारी नहीं मिली। "
                "स्थानीय जानकारी का उपयोग जारी है।"
            ),
        },

        "mr": {
            "high": (
                "📚 स्थानिक माहिती पुरेशी आहे "
                f"({confidence:.2f}). Tavily शोध सुरू केलेला नाही."
            ),
            "medium": (
                "🌐 स्थानिक माहितीची विश्वासार्हता मध्यम आहे "
                f"({confidence:.2f}). अधिक माहितीसाठी Tavily शोध सुरू आहे..."
            ),
            "low": (
                "🌐 स्थानिक माहितीची विश्वासार्हता कमी आहे "
                f"({confidence:.2f}). Tavily बाह्य शोध सुरू आहे..."
            ),
            "unavailable": (
                "⚠️ Tavily कॉन्फिगर केलेले नाही. "
                "स्थानिक माहितीचा वापर सुरू आहे."
            ),
            "success": (
                f"✅ Tavily मधून {source_count} उपयुक्त स्रोत मिळाले. "
                "स्थानिक आणि बाह्य माहिती एकत्र केली जात आहे..."
            ),
            "success_unknown": (
                "✅ Tavily मधून अतिरिक्त माहिती मिळाली. "
                "ती स्थानिक माहितीसह एकत्र केली जात आहे..."
            ),
            "empty": (
                "⚠️ Tavily शोधातून उपयुक्त माहिती मिळाली नाही. "
                "स्थानिक माहितीचा वापर सुरू आहे."
            ),
        },

        "bn": {
            "high": (
                "📚 স্থানীয় তথ্য যথেষ্ট "
                f"({confidence:.2f})। Tavily অনুসন্ধান করা হয়নি।"
            ),
            "medium": (
                "🌐 স্থানীয় তথ্যের নির্ভরযোগ্যতা মাঝারি "
                f"({confidence:.2f})। অতিরিক্ত তথ্যের জন্য "
                "Tavily অনুসন্ধান শুরু হচ্ছে..."
            ),
            "low": (
                "🌐 স্থানীয় তথ্যের নির্ভরযোগ্যতা কম "
                f"({confidence:.2f})। Tavily বাহ্যিক অনুসন্ধান শুরু হচ্ছে..."
            ),
            "unavailable": (
                "⚠️ Tavily কনফিগার করা নেই। "
                "স্থানীয় তথ্য ব্যবহার করা হচ্ছে।"
            ),
            "success": (
                f"✅ Tavily থেকে {source_count}টি ব্যবহারযোগ্য উৎস পাওয়া গেছে। "
                "স্থানীয় ও বাহ্যিক তথ্য একত্র করা হচ্ছে..."
            ),
            "success_unknown": (
                "✅ Tavily থেকে অতিরিক্ত তথ্য পাওয়া গেছে। "
                "স্থানীয় তথ্যের সঙ্গে একত্র করা হচ্ছে..."
            ),
            "empty": (
                "⚠️ Tavily অনুসন্ধান থেকে ব্যবহারযোগ্য তথ্য পাওয়া যায়নি। "
                "স্থানীয় তথ্য ব্যবহার করা হচ্ছে।"
            ),
        },

        "ta": {
            "high": (
                "📚 உள்ளூர் தகவல்கள் போதுமானவை "
                f"({confidence:.2f}). Tavily தேடல் தொடங்கப்படவில்லை."
            ),
            "medium": (
                "🌐 உள்ளூர் தகவல்களின் நம்பகத்தன்மை மிதமாக உள்ளது "
                f"({confidence:.2f}). கூடுதல் தகவலுக்கு Tavily தேடல் தொடங்குகிறது..."
            ),
            "low": (
                "🌐 உள்ளூர் தகவல்களின் நம்பகத்தன்மை குறைவாக உள்ளது "
                f"({confidence:.2f}). Tavily வெளிப்புறத் தேடல் தொடங்குகிறது..."
            ),
            "unavailable": (
                "⚠️ Tavily அமைக்கப்படவில்லை. "
                "உள்ளூர் தகவல்கள் பயன்படுத்தப்படுகின்றன."
            ),
            "success": (
                f"✅ Tavily மூலம் {source_count} பயனுள்ள ஆதாரங்கள் கிடைத்தன. "
                "உள்ளூர் மற்றும் வெளிப்புறத் தகவல்கள் இணைக்கப்படுகின்றன..."
            ),
            "success_unknown": (
                "✅ Tavily மூலம் கூடுதல் தகவல்கள் கிடைத்தன. "
                "உள்ளூர் தகவல்களுடன் இணைக்கப்படுகின்றன..."
            ),
            "empty": (
                "⚠️ Tavily தேடலில் பயனுள்ள தகவல்கள் கிடைக்கவில்லை. "
                "உள்ளூர் தகவல்கள் பயன்படுத்தப்படுகின்றன."
            ),
        },
    }

    language_messages = messages.get(lang, messages["en"])

    return language_messages.get(event, "")


# =========================================================
# 2. SLOT EXTRACTOR
# =========================================================

def extract_slot_value(
    slot_name: str,
    user_reply: str,
    question_asked: str,
    session: dict,
    status_cb: Callable[[str], None] = lambda x: None,
    session_id: str = "unknown",
) -> Optional[object]:

    """
    Extract one value from the user's response.

    IMPORTANT:
        This function deliberately does not emit the
        'extracting_slot' progress message.

        welfare_crew.py already emits that status before
        calling this function. Emitting it again here
        caused duplicate UI messages.
    """

    raw = call_fast(
        system=SLOT_EXTRACTOR_SYSTEM,

        user=SLOT_EXTRACTOR_PROMPT.format(
            question_asked=question_asked,
            user_reply=user_reply,
            slot_name=slot_name,
        ),

        max_tokens=120,
        json_mode=True,
        session_id=session_id,
        call_type="slot_extractor",
    )

    parsed = parse_json_response(raw)

    value = parsed.get(slot_name)

    # Convert textual booleans into actual booleans.
    if isinstance(value, str):

        normalized = value.lower().strip()

        if normalized in ("true", "yes", "1"):
            value = True

        elif normalized in ("false", "no", "0"):
            value = False

    return value


# =========================================================
# 3. NEXT ELIGIBILITY SLOT QUESTION
# =========================================================

def ask_next_slot_question(
    slot_name: str,
    session: dict,
    session_id: str = "unknown",
) -> str:

    """
    Generate the next missing eligibility question.

    Cached using:
        slot_name
        language
        known fact keys
    """

    lang = session.get("language", "hi")

    lang_name = get_language_name(lang)

    profile = session_to_profile_text(session)

    known_keys = sorted(
        session.get("confirmed_facts", {}).keys()
    )

    cache_key = make_key(
        "slot_question",
        slot_name,
        lang,
        known_keys,
    )

    t0 = time.monotonic()

    cached = get_cached(cache_key)

    if cached is not None:

        log_cache_hit(
            session_id=session_id,
            call_type="slot_question",
            query_text=f"{slot_name}|{lang}|{known_keys}",
            latency_ms=(time.monotonic() - t0) * 1000,
        )

        return cached

    response = call_fast(

        system=(
            f"You are a warm welfare scheme assistant. "
            f"Respond in {lang_name} only."
        ),

        user=SLOT_QUESTION_PROMPT.format(
            language=lang,
            language_name=lang_name,
            known_facts=profile,
            slot_name=slot_name,
        ),

        max_tokens=150,
        session_id=session_id,
        call_type="slot_question",
    )

    set_cached(
        cache_key,
        response,
        call_type="slot_question",
        lang=lang,
    )

    return response


# =========================================================
# 4. TAVILY SEARCH HELPER
# =========================================================

def _run_tavily_search(
    resolved_query: str,
    confidence: float,
    lang: str,
    status_cb: Callable[[str], None],
    session_id: str,
    search_type: str,
) -> tuple[str, bool]:

    """
    Execute Tavily search and display progress.

    search_type:
        medium = Supplement local retrieval.
        low    = Local retrieval confidence is insufficient.

    Returns:
        tavily_block: Formatted external evidence.
        tavily_used:  Whether usable external evidence was obtained.
    """

    # -----------------------------------------------------
    # Check API availability
    # -----------------------------------------------------

    if not is_available():

        _emit_status(
            status_cb,
            _get_tavily_status(
                lang,
                "unavailable",
                confidence,
            ),
        )

        log_tavily(
            session_id=session_id,
            query_text=resolved_query,
            fired=False,
            confidence=confidence,
        )

        return "", False

    # -----------------------------------------------------
    # Show external search is being triggered
    # -----------------------------------------------------

    _emit_status(
        status_cb,
        _get_tavily_status(
            lang,
            search_type,
            confidence,
        ),
    )

    start_time = time.monotonic()

    try:

        tavily_text = search_welfare_schemes(
            resolved_query
        )

    except Exception as exc:

        print(
            f"[TAVILY SEARCH ERROR] "
            f"{type(exc).__name__}: {exc}"
        )

        tavily_text = ""

    latency_ms = (
        time.monotonic() - start_time
    ) * 1000

    # -----------------------------------------------------
    # Log the external search attempt
    # -----------------------------------------------------

    log_tavily(
        session_id=session_id,
        query_text=resolved_query,
        fired=True,
        confidence=confidence,
        latency_ms=latency_ms,
    )

    # -----------------------------------------------------
    # Handle successful results
    # -----------------------------------------------------

    if tavily_text and tavily_text.strip():

        # Count formatted source entries returned by
        # the project's tavily_search.py implementation.
        source_count = tavily_text.count("[Source:")

        if source_count > 0:

            completion_message = _get_tavily_status(
                lang,
                "success",
                confidence,
                source_count,
            )

        else:

            completion_message = _get_tavily_status(
                lang,
                "success_unknown",
                confidence,
            )

        _emit_status(
            status_cb,
            completion_message,
        )

        tavily_block = TAVILY_BLOCK_TEMPLATE.format(
            tavily_results=tavily_text
        )

        return tavily_block, True

    # -----------------------------------------------------
    # Search returned no usable information
    # -----------------------------------------------------

    _emit_status(
        status_cb,
        _get_tavily_status(
            lang,
            "empty",
            confidence,
        ),
    )

    return "", False


# =========================================================
# 5. MAIN SCHEME / DOCUMENT / APPLICATION ANSWER
# =========================================================

def answer_scheme_query(
    resolved_query: str,
    intent: str,
    session: dict,
    status_cb: Callable[[str], None] = lambda x: None,
    session_id: str = "unknown",
) -> str:

    """
    Answer scheme, documentation and application-related queries.

    Workflow:

        1. Check answer cache.
        2. Retrieve local FAISS + BM25 results.
        3. Calculate retrieval confidence.
        4. Route to Tavily when confidence is insufficient.
        5. Combine local and external evidence.
        6. Generate the final answer.
        7. Cache the response.

    Tavily routing:

        confidence >= CONF_HIGH:
            Local knowledge only.

        CONF_MEDIUM <= confidence < CONF_HIGH:
            Trigger Tavily to supplement local results.

        confidence < CONF_MEDIUM:
            Trigger Tavily external search.
    """

    lang = session.get("language", "hi")

    lang_name = get_language_name(lang)

    profile = session_to_profile_text(session)

    history = get_history_text(
        session,
        turns=4,
    )

    # -----------------------------------------------------
    # CACHE LOOKUP
    # -----------------------------------------------------

    cache_key = make_key(
        "scheme_answer",
        resolved_query,
        lang,
        intent,
    )

    t0 = time.monotonic()

    cached = get_cached(cache_key)

    if cached is not None:

        log_cache_hit(
            session_id=session_id,
            call_type="scheme_answer",
            query_text=resolved_query,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

        return cached

    # -----------------------------------------------------
    # STEP 1: LOCAL HYBRID RETRIEVAL
    # -----------------------------------------------------

    _emit_status(
        status_cb,
        get_status("searching_kb", lang),
    )

    t0 = time.monotonic()

    results, confidence = search(
        resolved_query,
        top_k=4,
        lang=lang,
    )

    retrieval_ms = (
        time.monotonic() - t0
    ) * 1000

    kb_text = format_results_for_prompt(results)

    log_retrieval(
        session_id=session_id,
        query_text=resolved_query,
        confidence=confidence,
        latency_ms=retrieval_ms,
    )

    print(
        f"[RETRIEVAL] "
        f"confidence={confidence:.3f}, "
        f"threshold_high={CONF_HIGH}, "
        f"threshold_medium={CONF_MEDIUM}"
    )

    # -----------------------------------------------------
    # STEP 2: CONFIDENCE-BASED TAVILY ROUTING
    # -----------------------------------------------------

    tavily_block = ""

    tavily_used = False

    if confidence >= CONF_HIGH:

        # High confidence:
        # Local retrieval is sufficient.
        # Tavily is NOT triggered.

        _emit_status(
            status_cb,
            _get_tavily_status(
                lang,
                "high",
                confidence,
            ),
        )

        log_tavily(
            session_id=session_id,
            query_text=resolved_query,
            fired=False,
            confidence=confidence,
        )

    elif confidence >= CONF_MEDIUM:

        # Medium confidence:
        # Supplement local retrieval with Tavily.

        tavily_block, tavily_used = _run_tavily_search(
            resolved_query=resolved_query,
            confidence=confidence,
            lang=lang,
            status_cb=status_cb,
            session_id=session_id,
            search_type="medium",
        )

    else:

        # Low confidence:
        # Trigger external Tavily search.

        tavily_block, tavily_used = _run_tavily_search(
            resolved_query=resolved_query,
            confidence=confidence,
            lang=lang,
            status_cb=status_cb,
            session_id=session_id,
            search_type="low",
        )

    # -----------------------------------------------------
    # STEP 3: GENERATE FINAL ANSWER
    # -----------------------------------------------------

    _emit_status(
        status_cb,
        get_status("generating_answer", lang),
    )

    response = call_strong(

        system=SCHEME_ANSWER_SYSTEM.format(
            language_name=lang_name,
        ),

        user=SCHEME_ANSWER_PROMPT.format(
            language_name=lang_name,
            user_profile=profile,
            intent=intent,
            resolved_query=resolved_query,
            confidence=confidence,
            kb_results=kb_text,
            tavily_block=tavily_block,
            history=history,
        ),

        max_tokens=1200,

        session_id=session_id,
        call_type="scheme_answer",
    )

    # -----------------------------------------------------
    # STEP 4: CACHE FINAL ANSWER
    # -----------------------------------------------------

    cache_call_type = (
        "scheme_answer_live"
        if tavily_used
        else "scheme_answer"
    )

    set_cached(
        cache_key,
        response,
        call_type=cache_call_type,
        lang=lang,
    )

    return response


# =========================================================
# 6. GENERAL WELFARE QUERY
# =========================================================

def answer_general_query(
    resolved_query: str,
    session: dict,
    status_cb: Callable[[str], None] = lambda x: None,
    session_id: str = "unknown",
) -> str:

    """
    Answer general conversational welfare questions.

    Uses the fast LLM function.

    This function does not automatically trigger Tavily.
    Scheme/document/application questions use
    answer_scheme_query() for confidence-based web search.
    """

    lang = session.get("language", "hi")

    lang_name = get_language_name(lang)

    profile = session_to_profile_text(session)

    history = get_history_text(
        session,
        turns=3,
    )

    cache_key = make_key(
        "general_answer",
        resolved_query,
        lang,
    )

    t0 = time.monotonic()

    cached = get_cached(cache_key)

    if cached is not None:

        log_cache_hit(
            session_id=session_id,
            call_type="general_answer",
            query_text=resolved_query,
            latency_ms=(time.monotonic() - t0) * 1000,
        )

        return cached

    _emit_status(
        status_cb,
        get_status("generating_answer", lang),
    )

    response = call_fast(

        system=GENERAL_ANSWER_SYSTEM.format(
            language_name=lang_name,
        ),

        user=GENERAL_ANSWER_PROMPT.format(
            language_name=lang_name,
            user_profile=profile,
            resolved_query=resolved_query,
            history=history,
        ),

        max_tokens=450,

        session_id=session_id,
        call_type="general_answer",
    )

    set_cached(
        cache_key,
        response,
        call_type="general_answer",
        lang=lang,
    )

    return response


# =========================================================
# 7. CONVERSATION SUMMARY
# =========================================================

def update_conversation_summary(
    session: dict,
    session_id: str = "unknown",
) -> str:

    """
    Regenerate conversation summary.

    Uses the fast model.

    Not cached because conversation history is
    unique to each session.
    """

    history = get_history_text(
        session,
        turns=8,
    )

    if (
        not history
        or history == "No previous conversation."
    ):
        return ""

    return call_fast(

        system=(
            "You summarise conversations in 2 sentences. "
            "Output only the summary."
        ),

        user=SUMMARY_PROMPT.format(
            history=history,
        ),

        max_tokens=150,

        session_id=session_id,
        call_type="summary",
    ).strip()
