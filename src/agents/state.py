"""The single shared state that every agent reads from and writes to.

Agents never call each other. Each agent is a function that reads what it needs from
this state and returns a dict with only the keys it owns; LangGraph merges that dict back.

`intent_reading` is the intent part of the Context Agent's LLM reply. The Intent Agent turns it
into `intent`, or uses its fallback when it is missing.

`trace` and `errors` use `operator.add` so each agent's entries are appended instead of
replacing the previous ones.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, TypedDict

from agents.schemas import (ContextReport, CriticReport, EmotionResult, FinalResult, IntentReading, IntentReport,
                            ResponseDraft, SentimentResult, TraceStep)


class AgentState(TypedDict, total=False):
    text: str
    emotion: EmotionResult
    sentiment: SentimentResult
    context: ContextReport
    intent_reading: IntentReading
    intent: IntentReport
    response: ResponseDraft
    critic: CriticReport
    final: FinalResult
    revision_count: int
    trace: Annotated[List[TraceStep], operator.add]
    errors: Annotated[List[str], operator.add]
    response_history: Annotated[List[ResponseDraft], operator.add]
    critic_history: Annotated[List[CriticReport], operator.add]
