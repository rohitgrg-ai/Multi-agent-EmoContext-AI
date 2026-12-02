"""EmoContext AI dashboard. Start the API first, then:

    uvicorn --app-dir src api.main:app --port 8000
    streamlit run src/dashboard.py

Architecture: Streamlit dashboard -> FastAPI -> LangGraph -> six agents. This file only
sends HTTP requests (through dashboard_client) and displays the JSON that comes back.
The original single-model app, src/app.py, is unchanged and still runs on its own.
"""
from html import escape
from pathlib import Path

import streamlit as st

from dashboard_client import (AGENT_TITLES, MAX_TEXT_CHARS, START_API_COMMAND, agent_mode, analyse_post,
                              describe_status, fallback_agents, fetch_health, source_label, validate_text)

EMOTION_COLOURS = {
    "anger": ("#d62828", "#ffffff"), "fear": ("#6a2cb8", "#ffffff"), "joy": ("#ffc233", "#15213b"),
    "love": ("#ff7aa8", "#15213b"), "neutral": ("#c3c9d8", "#15213b"), "sadness": ("#2563d9", "#ffffff"),
    "surprise": ("#17c7b2", "#15213b"),
}
EXAMPLES = [
    ("Happy", "I got the job!!!"),
    ("Sarcastic", "Wow, I just LOVE waiting two hours for a bus 🙄"),
    ("Angry", "The landlord ignored my repair request again. I'm furious."),
    ("May need support", "I can't sleep, everything feels hopeless lately"),
]
STATUS_TONE = {"Online": "ok", "LLM unavailable": "warn", "Degraded": "warn", "Offline": "bad"}
MODE_TONE = {"LLM": "ok", "Rules + LLM review": "ok", "Rule-based fallback": "warn"}


def pill(text, tone="neutral"):
    return f'<span class="pill {tone}">{escape(str(text))}</span>'


def emotion_chip(emotion):
    background, colour = EMOTION_COLOURS.get(emotion, ("#c3c9d8", "#15213b"))
    return f'<span class="chip" style="background:{background};color:{colour}">{escape(str(emotion).title())}</span>'


def tile(label, value_html, note=""):
    return (f'<div class="tile"><span class="label">{escape(label)}</span>{value_html}'
            + (f'<span class="small">{escape(note)}</span>' if note else "") + "</div>")


def value(text):
    return f'<p class="tile-value">{escape(str(text))}</p>'


def trace_modes(result):
    sources = {name: (result.get(name) or {}).get("source") for name in ("context", "intent", "response")}
    seen, steps = set(), []
    for step in result.get("trace") or []:
        agent = step.get("agent", "?")
        revision = agent in seen
        seen.add(agent)
        mode = agent_mode(agent, bool(step.get("used_llm")), sources.get(agent) if not revision else None)
        steps.append({"agent": agent, "revision": revision, "mode": mode, "step": step})
    return steps


def request_analysis():
    st.session_state.pending = True


def use_example(text):
    st.session_state.post_text = text
    st.session_state.pending = True


def run_pending_analysis():
    if not st.session_state.get("pending"):
        return
    st.session_state.pending = False
    text = st.session_state.get("post_text", "")
    problem = validate_text(text)
    if problem:
        st.session_state.result, st.session_state.error = None, problem
        return
    with st.spinner("Running the six agents… with the LLM active this usually takes 10–20 seconds."):
        result, error = analyse_post(text.strip())
    st.session_state.result, st.session_state.error = result, error
    st.session_state.analysed_text = text.strip()


def show_header():
    flow = "".join(f'<span class="flow-step {kind}"><b>{escape(name)}</b><small>{escape(role)}</small></span>'
                   for name, role, kind in (("Emotion", "RoBERTa", "ml"), ("Sentiment", "RoBERTa + rule", "ml"),
                                            ("Context", "LLM", "llm"), ("Intent", "LLM", "llm"),
                                            ("Response", "LLM", "llm"), ("Critic", "rules + LLM review", "critic")))
    st.html('<header class="masthead"><div class="masthead-text"><h1>EmoContext AI</h1>'
            '<p class="tagline">Multi-Agent Emotional Intelligence System</p>'
            '<p class="intro">Type a social media post: six agents read its emotion, sarcasm and intent, '
            'and suggest a reply.</p></div>'
            f'<div class="flow" aria-label="Agent workflow">{flow}</div></header>')


def show_status(status):
    with st.container(key="status"):
        cells = [("System", pill(status.overall, STATUS_TONE[status.overall])),
                 ("LLM", pill(status.llm_label, "ok") if status.llm_active else pill("Not available", "warn"))]
        cells_col, button_col = st.columns([7, 1], vertical_alignment="center")
        with cells_col:
            st.html('<div class="status-grid">' + "".join(
                f'<div class="status-cell"><span class="label">{escape(label)}</span>{cell}</div>' for label, cell in cells)
                + "</div>")
        with button_col:
            st.button("Refresh", key="refresh", width="stretch")
        if not status.api_online:
            st.code(START_API_COMMAND, language="bash")


def show_input(status):
    can_analyse = status.api_online and status.model_loaded
    st.text_area("Social media post", key="post_text", height=110, max_chars=MAX_TEXT_CHARS,
                 placeholder="Paste or type a post…")
    st.button("Analyze", key="analyze", type="primary", on_click=request_analysis, disabled=not can_analyse)
    if not can_analyse:
        st.caption("Analysis is unavailable until the API is online with the model loaded.")
    with st.container(key="examples"):
        columns = st.columns(len(EXAMPLES))
        for index, (column, (label, text)) in enumerate(zip(columns, EXAMPLES)):
            column.button(label, key=f"example_{index}", on_click=use_example, args=(text,),
                          disabled=not can_analyse, width="stretch", help=text)


def critic_verdict(result):
    critic, revisions = result.get("critic") or {}, int(result.get("revision_count") or 0)
    if critic.get("approved"):
        return ("Approved after revision" if revisions else "Approved by the Critic"), "ok"
    return ("Not approved after revision" if revisions else "Not approved by the Critic"), "bad"


def show_summary(result):
    emotion, sentiment = result.get("emotion") or {}, result.get("sentiment") or {}
    context, intent = result.get("context") or {}, result.get("intent") or {}
    probability = float(emotion.get("sarcasm_probability", 0))
    tiles = [
        tile("Emotion", emotion_chip(emotion.get("label", "unknown")), "RoBERTa model"),
        tile("Sentiment", value(str(sentiment.get("label", "unknown")).title())),
        tile("Sarcasm", value("Yes" if context.get("is_sarcastic") else "No"), f"model probability {probability:.0%}"),
        tile("Intent", value(str(intent.get("intent", "unknown")).replace("_", " ").title()),
             f'urgency {intent.get("urgency", "—")}'),
        tile("Needs support", value("Yes" if intent.get("needs_support") else "No")),
    ]
    st.html(f'<section class="summary" aria-label="Result summary">{"".join(tiles)}</section>')


def show_reply(result, status):
    response, context = result.get("response") or {}, result.get("context") or {}
    verdict, tone = critic_verdict(result)
    with st.container(border=True, key="card_response"):
        st.html(f'<p class="label">Suggested reply</p>'
                f'<blockquote class="reply">{escape(str(response.get("suggested_reply", "—")))}</blockquote>'
                f'<p class="small">{escape(source_label(response.get("source"), status.llm_label))} · {pill(verdict, tone)}</p>'
                f'<p class="label">Why</p><p>{escape(str(response.get("explanation", "—")))}</p>'
                f'<p class="label">Context</p><p>{escape(str(context.get("implied_meaning", "—")))}</p>')


def show_workflow(result):
    steps = trace_modes(result)
    seconds = sum(float(item["step"].get("duration_ms", 0)) for item in steps) / 1000
    with st.expander(f"Agent workflow ({len(steps)} steps, {seconds:.1f} s)" if steps else "Agent workflow"):
        nodes = "".join(
            f'<li class="node {MODE_TONE.get(item["mode"], "neutral")}{" revision" if item["revision"] else ""}">'
            f'<span class="node-num">{number}</span><span class="node-name">'
            f'{escape(AGENT_TITLES.get(item["agent"], item["agent"]) + (" (revision)" if item["revision"] else ""))}</span>'
            f'<span class="node-mode">{escape(item["mode"])} · {float(item["step"].get("duration_ms", 0)) / 1000:.1f} s</span></li>'
            for number, item in enumerate(steps, 1))
        st.html(f'<ol class="pipeline">{nodes}</ol>' if nodes else "<p>No trace was returned.</p>")


def show_result(result, status):
    st.html(f'<blockquote class="post">{escape(st.session_state.get("analysed_text", ""))}</blockquote>')
    fell_back = fallback_agents(result)
    if fell_back and status.llm_active:
        st.warning("The LLM was reported available, but these agents used their rule-based fallback "
                   f"for this post: {', '.join(fell_back)}.")
    show_summary(result)
    show_reply(result, status)
    show_workflow(result)
    errors = result.get("errors") or []
    if errors:
        with st.expander(f"Pipeline messages ({len(errors)})"):
            for message in errors:
                st.write(f"- {message}")


def main():
    st.set_page_config(page_title="EmoContext AI", layout="wide")
    st.html(f"<style>{(Path(__file__).parent / 'dashboard.css').read_text(encoding='utf-8')}</style>")
    show_header()
    status = describe_status(fetch_health())
    show_status(status)
    show_input(status)
    run_pending_analysis()
    if st.session_state.get("error"):
        st.error(st.session_state.error)
    if st.session_state.get("result"):
        show_result(st.session_state.result, status)


main()
