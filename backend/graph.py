"""Research-assistant workflow built with LangGraph's ``interrupt`` primitive.

This is the heart of the template: a multi-step graph that pauses at several
points to collect human decisions (approach, research direction, output
format), preserving and resuming state via a checkpointer. It demonstrates the
human-in-the-loop pattern end to end and is intentionally easy to adapt to your
own domain.

The graph is LLM- and provider-agnostic (see ``llm.py``) and runs with zero
configuration via a built-in mock model.
"""

from __future__ import annotations

import json as _json
import logging
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from llm import get_llm, using_mock_llm
from memory import get_active_store, load_user_memory, save_user_memory
from tools import web_search

logger = logging.getLogger(__name__)

# How many parallel sub-questions to research for each approach.
SUBQUERY_COUNT = {"simplified": 2, "focused": 2, "continue_context": 3, "proceed": 4}


def reset_or_append(existing: List[str], new: List[str]) -> List[str]:
    """Reducer: an empty write resets the list; otherwise append.

    This lets parallel sub-researchers accumulate findings within a single run
    (each appends its result) while a follow-up question can start clean by
    writing ``[]``.
    """
    if not new:
        return []
    return (existing or []) + new


class ResearchState(TypedDict):
    """State threaded through the research workflow."""

    messages: Annotated[List[AnyMessage], add_messages]
    user_query: str
    research_plan: str
    # Reducer so parallel sub-researchers (fanned out via Send) can append
    # findings concurrently; a follow-up question resets it by writing [].
    research_results: Annotated[List[str], reset_or_append]
    sub_queries: List[str]
    analysis: str
    final_response: str
    current_step: str
    requires_user_input: bool
    interrupt_data: Optional[Dict[str, Any]]
    user_choice: Optional[str]
    format_choice: Optional[str]
    research_direction: Optional[str]
    # Cross-thread long-term memory (loaded from / saved to the Store).
    user_id: Optional[str]
    user_memory: Optional[str]


class SubResearchState(TypedDict):
    """Input state for a single parallel sub-researcher (via Send)."""

    user_query: str
    sub_query: str
    sub_index: int
    sub_total: int
    user_choice: str


def _previous_exchange(messages: List[AnyMessage]) -> tuple[str, str]:
    """Return the (previous_query, previous_response) pair, if any."""
    user_messages = [m for m in messages if isinstance(m, HumanMessage)]
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    previous_query = user_messages[-2].content if len(user_messages) > 1 else ""
    previous_response = ai_messages[-1].content if ai_messages else ""
    return str(previous_query), str(previous_response)


# --- Node 1: Research planning (interrupt) ---------------------------------
async def research_planner_interrupt(state: ResearchState) -> Dict[str, Any]:
    """Pause to let the user choose how the research should proceed."""
    logger.info("Planning research strategy")
    messages = state.get("messages", [])
    previous_query, previous_response = _previous_exchange(
        messages + [HumanMessage(content=state["user_query"])]
    )
    is_followup = bool(previous_query and previous_response)

    if is_followup:
        interrupt_msg = f"""## Follow-up Question Analysis

**Previous Question**: {previous_query}

**Current Question**: {state['user_query']}

This looks like a follow-up to our previous conversation. How would you like me to proceed?

- **proceed**: Full comprehensive research with detailed analysis
- **simplified**: Quick overview with key points
- **focused**: Targeted research on specific aspects
- **continue_context**: Build upon our previous conversation
- **cancel**: Stop the research process"""
    else:
        interrupt_msg = f"""## Research Query Analysis

I've analyzed your question: **"{state['user_query']}"**

How would you like me to approach this research?

- **proceed**: Full comprehensive research with detailed analysis
- **simplified**: Quick overview with key points
- **focused**: Targeted research on specific aspects
- **cancel**: Stop the research process"""

    user_choice = interrupt(interrupt_msg)
    logger.info("research_planner_interrupt resumed with choice=%s", user_choice)

    return {
        "messages": [HumanMessage(content=state["user_query"])],
        "research_plan": "Comprehensive research and analysis",
        "user_choice": user_choice,
        "current_step": "information_gathering",
    }


def _emit(payload: dict) -> None:
    """Emit a custom progress event to any streaming consumer (no-op otherwise)."""
    try:
        get_stream_writer()(payload)
    except Exception:  # pragma: no cover - not in a streaming context
        pass


# --- Memory: recall (start) -------------------------------------------------
async def recall_memory(state: ResearchState) -> Dict[str, Any]:
    """Load cross-thread memory for this user before planning."""
    memory = await load_user_memory(get_active_store(), state.get("user_id"))
    if memory:
        logger.info("Recalled %d chars of long-term memory", len(memory))
    return {"user_memory": memory}


# --- Node 2a: Query planner (Send fan-out via Command) ----------------------
async def query_planner(
    state: ResearchState,
) -> Command[Literal["sub_researcher", "handle_cancel"]]:
    """Decompose the question and fan out parallel sub-researchers with ``Send``."""
    user_choice = state.get("user_choice", "proceed")
    if user_choice == "cancel":
        return Command(goto="handle_cancel")

    n = SUBQUERY_COUNT.get(user_choice, 4)
    memory = state.get("user_memory") or ""
    mem_section = f"\n\nWhat we already know about this user:\n{memory}" if memory else ""

    llm = get_llm()
    system = (
        "You are a research planner. Break the user's question into "
        f"{n} distinct, focused sub-questions that together cover it thoroughly. "
        "Return each sub-question on its own line with no numbering."
    )
    response = await llm.ainvoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=f"Question: {state['user_query']}{mem_section}"),
        ]
    )
    lines = [ln.strip(" -•\t") for ln in response.content.split("\n") if ln.strip()]
    sub_queries = lines[:n] or [state["user_query"]]
    while len(sub_queries) < min(n, 2):  # ensure at least a couple of workers
        sub_queries.append(f"{state['user_query']} (aspect {len(sub_queries) + 1})")

    _emit(
        {
            "type": "progress",
            "phase": "planning",
            "message": f"Planned {len(sub_queries)} parallel research threads",
            "total": len(sub_queries),
        }
    )

    sends = [
        Send(
            "sub_researcher",
            {
                "user_query": state["user_query"],
                "sub_query": q,
                "sub_index": i,
                "sub_total": len(sub_queries),
                "user_choice": user_choice,
            },
        )
        for i, q in enumerate(sub_queries)
    ]
    return Command(
        goto=sends,
        update={
            "sub_queries": sub_queries,
            "research_plan": f"Parallel research across {len(sub_queries)} sub-questions",
            "current_step": "information_gathering",
        },
    )


# --- Node 2b: Parallel sub-researcher (one per Send) ------------------------
async def sub_researcher(state: SubResearchState) -> Dict[str, Any]:
    """Research a single sub-question; results aggregate via the reducer."""
    sub = state["sub_query"]
    logger.info("Sub-researching: %s", sub)

    search_context = ""
    try:
        search_context = web_search.invoke({"query": sub})
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("web_search failed: %s", exc)

    llm = get_llm()
    response = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    "You are a focused researcher. Given a sub-question and reference "
                    "material, produce one concise, substantive finding (2-3 sentences)."
                )
            ),
            HumanMessage(content=f"Sub-question: {sub}\nReference:\n{search_context}"),
        ]
    )
    finding = f"[{sub}] {response.content.strip()}"

    _emit(
        {
            "type": "progress",
            "phase": "researching",
            "message": f"Researched: {sub}",
            "index": state.get("sub_index", 0) + 1,
            "total": state.get("sub_total", 1),
        }
    )
    return {"research_results": [finding]}


# --- Cancel branch ----------------------------------------------------------
async def handle_cancel(state: ResearchState) -> Dict[str, Any]:
    """Short-circuit when the user cancels at the planning interrupt."""
    message = "Research was cancelled at your request."
    return {
        "messages": [AIMessage(content=message)],
        "research_results": ["Research cancelled by user request"],
        "final_response": message,
        "current_step": "completed",
        "requires_user_input": False,
    }


# --- Node 3: Research direction (conditional interrupt) ---------------------
async def research_direction_interrupt(state: ResearchState) -> Dict[str, Any]:
    """For comprehensive runs, pause to refine the research direction."""
    logger.info("Checking research direction")
    user_choice = state.get("user_choice", "proceed")
    messages = state.get("messages", [])
    has_context = len(messages) > 1

    if user_choice in ("proceed", "comprehensive"):
        direction_msg = """## Research Direction Refinement

I've gathered substantial information. Would you like me to explore a specific angle further?

- **technical**: Deep dive into technical aspects and implementation details
- **practical**: Focus on real-world applications and use cases
- **recent**: Emphasize latest developments and current trends
- **comparative**: Compare different approaches or solutions
- **continue**: Proceed with general comprehensive analysis"""
        if has_context:
            direction_msg += "\n- **continue_context**: Build specifically on our previous conversation"

        direction_choice = interrupt(direction_msg)
        return {"research_direction": direction_choice, "current_step": "analysis"}

    # Non-comprehensive runs skip the interrupt.
    direction = "continue_context" if has_context else "continue"
    return {"research_direction": direction, "current_step": "analysis"}


# --- Node 4: Deep analysis --------------------------------------------------
async def deep_analyzer(state: ResearchState) -> Dict[str, Any]:
    """Synthesize the gathered findings into structured insight."""
    logger.info("Analyzing information")
    llm = get_llm()
    research_summary = "\n".join(state.get("research_results", []))
    research_direction = state.get("research_direction", "continue")
    previous_query, previous_response = _previous_exchange(state.get("messages", []))
    has_context = bool(previous_query and previous_response)

    if research_direction == "continue_context" and has_context:
        system_prompt = (
            "You are an expert analyst building on a previous conversation. "
            "Connect the current analysis to the earlier discussion, identify "
            "relationships, and synthesize insights that show progression.\n"
            f"Previous question: {previous_query}\n"
            f"Previous response: {previous_response[:400]}..."
        )
        content = (
            f"Current query: {state['user_query']}\n\n"
            f"Current research findings:\n{research_summary}"
        )
    else:
        system_prompt = (
            "You are an expert analyst. Synthesize the findings into coherent "
            "insights, identify patterns and implications, and prepare actionable "
            "conclusions while noting any limitations."
        )
        content = (
            f"User query: {state['user_query']}\n\n"
            f"Research findings to analyze:\n{research_summary}"
        )

    response = await llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=content)]
    )
    return {"analysis": response.content, "current_step": "format_selection"}


# --- Node 5: Format selection (interrupt) -----------------------------------
async def format_selection_interrupt(state: ResearchState) -> Dict[str, Any]:
    """Pause to let the user choose the final response format."""
    logger.info("Selecting response format")
    format_choices = (
        "comprehensive",
        "executive",
        "structured",
        "conversational",
        "bullet_points",
    )

    # If a format was already supplied (e.g. via the streaming endpoint), skip.
    user_choice = state.get("user_choice", "")
    if user_choice in format_choices:
        return {"format_choice": user_choice, "current_step": "response_formatting"}

    analysis = state.get("analysis", "")
    preview = analysis[:300] + ("..." if len(analysis) > 300 else "")
    format_msg = f"""## Research Complete — Choose Response Format

Here's a preview of the analysis:

**{preview}**

How would you like the final response presented?

- **comprehensive**: Thorough, detailed response with examples
- **executive**: Concise executive summary with key recommendations
- **structured**: Clear headings and bullet points
- **conversational**: Natural, professional tone
- **bullet_points**: Quick-reference lists and takeaways"""

    format_choice = interrupt(format_msg)
    return {"format_choice": format_choice, "current_step": "response_formatting"}


# --- Node 6: Response generation --------------------------------------------
async def response_generator(state: ResearchState) -> Dict[str, Any]:
    """Produce the final formatted response (streamed by the API)."""
    logger.info("Crafting final response")
    llm = get_llm()
    format_choice = state.get("format_choice", "comprehensive")
    research_direction = state.get("research_direction", "continue")
    previous_query, previous_response = _previous_exchange(state.get("messages", []))
    has_context = bool(previous_query and previous_response)

    format_instructions = {
        "comprehensive": "Create a thorough, detailed response with examples and clear headings.",
        "executive": "Create a concise executive summary with the most critical insights and recommendations.",
        "structured": "Format with clear sections, headings, and organized bullet points.",
        "conversational": "Write in a natural, conversational tone while staying professional.",
        "bullet_points": "Organize primarily as bullet points, lists, and key takeaways.",
    }
    style = format_instructions.get(format_choice, format_instructions["comprehensive"])

    if has_context:
        system_prompt = (
            "You are writing a follow-up response that builds on a previous "
            "conversation.\n"
            f"Previous question: {previous_query}\n"
            f"Previous response: {previous_response[:300]}...\n\n"
            f"Formatting style: {style}\n"
            "Reference the prior exchange naturally and maintain continuity."
        )
    else:
        system_prompt = (
            "You are writing the final response for the user.\n"
            f"Formatting style: {style}\n"
            "Be accurate, actionable, and directly address the question."
        )

    memory = state.get("user_memory") or ""
    if memory:
        system_prompt += f"\n\nRemembered context about this user:\n{memory}"

    context = (
        f"Original question: {state['user_query']}\n"
        f"Research findings: {'; '.join(state.get('research_results', []))}\n"
        f"Analysis insights: {state.get('analysis', 'N/A')}"
    )

    response = await llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=context)]
    )
    final_response = response.content

    return {
        "messages": [AIMessage(content=final_response)],
        "final_response": final_response,
        "current_step": "completed",
        "requires_user_input": False,
    }


# --- Memory: persist (end) --------------------------------------------------
async def persist_memory(state: ResearchState) -> Dict[str, Any]:
    """Save a memory note so future sessions remember this interaction."""
    note = f"Asked about: {state.get('user_query', '')[:120]}"
    if state.get("format_choice"):
        note += f" (preferred format: {state['format_choice']})"
    await save_user_memory(get_active_store(), state.get("user_id"), note)
    return {}


def build_research_graph(checkpointer: Any | None = None, store: Any | None = None):
    """Build and compile the research workflow.

    Args:
        checkpointer: A LangGraph checkpointer for durable, resumable state.
            When ``None`` (e.g. LangGraph Studio / langgraph dev), the runtime
            supplies its own persistence layer.
        store: A LangGraph ``BaseStore`` for cross-thread long-term memory.
            When ``None``, the memory nodes degrade to no-ops.
    """
    builder = StateGraph(ResearchState)
    builder.add_node("recall_memory", recall_memory)
    builder.add_node("research_planner_interrupt", research_planner_interrupt)
    builder.add_node("query_planner", query_planner)
    builder.add_node("sub_researcher", sub_researcher)
    builder.add_node("handle_cancel", handle_cancel)
    builder.add_node("research_direction_interrupt", research_direction_interrupt)
    builder.add_node("deep_analyzer", deep_analyzer)
    builder.add_node("format_selection_interrupt", format_selection_interrupt)
    builder.add_node("response_generator", response_generator)
    builder.add_node("persist_memory", persist_memory)

    builder.add_edge(START, "recall_memory")
    builder.add_edge("recall_memory", "research_planner_interrupt")
    builder.add_edge("research_planner_interrupt", "query_planner")
    # query_planner fans out to parallel sub_researchers (or cancels) via Command.
    builder.add_edge("sub_researcher", "research_direction_interrupt")
    builder.add_edge("research_direction_interrupt", "deep_analyzer")
    builder.add_edge("deep_analyzer", "format_selection_interrupt")
    builder.add_edge("format_selection_interrupt", "response_generator")
    builder.add_edge("response_generator", "persist_memory")
    builder.add_edge("persist_memory", END)
    builder.add_edge("handle_cancel", END)

    return builder.compile(checkpointer=checkpointer, store=store)


# Module-level graph for `langgraph dev` / LangGraph Studio. The FastAPI app
# builds its own instance with a durable checkpointer (see main.py).
research_graph = build_research_graph(checkpointer=MemorySaver())


# Nodes whose LLM output should be streamed to the client as the final answer.
STREAMING_NODES = {"response_generator"}


async def stream_research_response(
    graph, thread_id: str, user_choice: str, config: Optional[dict] = None
):
    """Resume the workflow and stream everything the client needs.

    Emits, as the run progresses:
    - ``progress`` events from the parallel sub-researchers (custom stream),
    - ``content`` tokens from the final-response node (messages stream),
    - a closing ``state`` event with the next interrupt / final answer.

    ``config`` can point at a past ``checkpoint_id`` to resume from there
    (time-travel / fork).
    """
    logger.info("Streaming research for thread=%s choice=%s", thread_id, user_choice)
    config = config or {"configurable": {"thread_id": thread_id}}

    try:
        interrupt_message = None
        async for mode, data in graph.astream(
            Command(resume=user_choice),
            config=config,
            stream_mode=["custom", "messages", "updates"],
        ):
            if mode == "custom":
                event = data if isinstance(data, dict) else {"message": str(data)}
                event.setdefault("type", "progress")
                yield event
            elif mode == "messages":
                chunk, meta = data
                if meta.get("langgraph_node") in STREAMING_NODES and getattr(
                    chunk, "content", None
                ):
                    yield {
                        "type": "content",
                        "content": chunk.content,
                        "done": False,
                        "node": meta.get("langgraph_node"),
                    }
            elif mode == "updates":
                if isinstance(data, dict) and "__interrupt__" in data:
                    interrupt_message = data["__interrupt__"][0].value

        state = await graph.aget_state(config)
        values = state.values or {}
        yield {
            "type": "state",
            "requires_input": bool(state.next),
            "interrupt_message": interrupt_message,
            "current_step": values.get("current_step", "unknown"),
            "final_response": values.get("final_response", ""),
            "research_results": values.get("research_results", []),
            "sub_queries": values.get("sub_queries", []),
            "next": list(state.next),
        }
        yield {"type": "done", "content": "", "done": True}
    except Exception as exc:  # pragma: no cover - surfaced to the client
        logger.exception("Streaming error")
        yield {"type": "error", "content": f"Error in streaming: {exc}", "done": True}


# ═══════════════════════════════════════════════════════════════════════════════
# NBA (Next Best Action) — Dynamic Routing Planner Graph
# ═══════════════════════════════════════════════════════════════════════════════

# --- Available specialized agent names (registry) --------------------------
NBA_AGENTS = ["risk_agent", "opportunity_agent"]


# --- Pydantic model for structured planner output ---------------------------
class PlannerDecision(BaseModel):
    """Structured output from the routing planner LLM call."""

    situation_type: Literal[
        "renewal_risk", "upsell_opportunity", "support_escalation", "general_checkin"
    ] = Field(description="Classification of the customer interaction type")
    selected_agents: List[str] = Field(
        description="Names of specialized agents to invoke"
    )
    planner_reasoning: str = Field(
        description="Short plain-English explanation of why those agents were chosen"
    )


# --- Reducer for merging parallel agent outputs ----------------------------
def merge_dicts(existing: dict, new: dict) -> dict:
    """Reducer: merge agent output dicts so parallel Send workers accumulate."""
    return {**(existing or {}), **(new or {})}


# --- State schemas ----------------------------------------------------------
class NBAState(TypedDict):
    """State threaded through the Next Best Action workflow."""

    messages: Annotated[List[AnyMessage], add_messages]
    interaction_text: str
    situation_type: str
    selected_agents: list[str]
    planner_reasoning: str
    # Reducer so parallel specialized agents can write concurrently.
    agent_outputs: Annotated[dict, merge_dicts]
    final_response: str
    current_step: str
    user_id: Optional[str]
    user_memory: Optional[str]


class AgentInputState(TypedDict):
    """Input state for a specialized agent invoked via Send."""

    interaction_text: str
    agent_name: str


# --- Mock keyword-based planner (for USE_MOCK_LLM=true) --------------------
_RISK_KEYWORDS = {"cancel", "competitor", "churn", "leaving", "unhappy", "switch", "threat", "risk"}
_OPPORTUNITY_KEYWORDS = {"expand", "more seats", "upsell", "upgrade", "grow", "add users", "scale", "additional"}


def _mock_planner_decision(text: str) -> PlannerDecision:
    """Keyword-based fallback so the graph runs without an API key."""
    lower = text.lower()
    has_risk = any(kw in lower for kw in _RISK_KEYWORDS)
    has_opp = any(kw in lower for kw in _OPPORTUNITY_KEYWORDS)

    if has_risk and has_opp:
        return PlannerDecision(
            situation_type="renewal_risk",
            selected_agents=["risk_agent", "opportunity_agent"],
            planner_reasoning=(
                "The interaction mentions both risk signals (e.g. competitor/cancel) "
                "and growth signals — dispatching both agents to cover all angles."
            ),
        )
    if has_risk:
        return PlannerDecision(
            situation_type="renewal_risk",
            selected_agents=["risk_agent"],
            planner_reasoning=(
                "The interaction contains risk signals such as competitor mentions or "
                "cancellation intent — routing to the risk agent for assessment."
            ),
        )
    if has_opp:
        return PlannerDecision(
            situation_type="upsell_opportunity",
            selected_agents=["opportunity_agent"],
            planner_reasoning=(
                "The interaction signals expansion interest (e.g. more seats, upgrade) "
                "— routing to the opportunity agent."
            ),
        )
    # Default: unsure, dispatch both.
    return PlannerDecision(
        situation_type="general_checkin",
        selected_agents=["risk_agent", "opportunity_agent"],
        planner_reasoning=(
            "No strong signal detected — dispatching both agents for a "
            "comprehensive assessment."
        ),
    )


# --- Node: NBA Planner (dynamic routing) -----------------------------------
async def nba_planner(
    state: NBAState,
) -> Command[Literal["risk_agent", "opportunity_agent"]]:
    """Classify the interaction and fan out to the right specialized agents."""
    logger.info("NBA planner: classifying interaction")
    interaction_text = state.get("interaction_text", "")

    if using_mock_llm():
        decision = _mock_planner_decision(interaction_text)
    else:
        llm = get_llm()
        structured_llm = llm.with_structured_output(PlannerDecision)
        system = (
            "You are a Customer Success routing planner. Given a customer interaction "
            "(meeting notes, email, CRM update), classify it and decide which "
            "specialized agents should handle it.\n\n"
            f"Available agents: {', '.join(NBA_AGENTS)}\n"
            "- risk_agent: assesses renewal risk, churn signals, competitor threats\n"
            "- opportunity_agent: identifies upsell/expansion opportunities\n\n"
            "You may select one or both agents. Always provide reasoning."
        )
        decision = await structured_llm.ainvoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=f"Customer interaction:\n{interaction_text}"),
            ]
        )

    # Validate that selected_agents only contains known agent names.
    valid_agents = [a for a in decision.selected_agents if a in NBA_AGENTS]
    if not valid_agents:
        valid_agents = list(NBA_AGENTS)  # fallback: run all

    _emit(
        {
            "type": "progress",
            "phase": "nba_planning",
            "message": (
                f"Classified as '{decision.situation_type}' — "
                f"dispatching {', '.join(valid_agents)}"
            ),
            "selected_agents": valid_agents,
        }
    )

    sends = [
        Send(
            agent_name,
            {
                "interaction_text": interaction_text,
                "agent_name": agent_name,
            },
        )
        for agent_name in valid_agents
    ]
    return Command(
        goto=sends,
        update={
            "situation_type": decision.situation_type,
            "selected_agents": valid_agents,
            "planner_reasoning": decision.planner_reasoning,
            "current_step": "agent_execution",
        },
    )


# --- Node: Risk Agent (stub) -----------------------------------------------
async def risk_agent(state: AgentInputState) -> Dict[str, Any]:
    """Assess renewal risk from the customer interaction."""
    interaction_text = state["interaction_text"]
    logger.info("risk_agent: analysing risk")

    if using_mock_llm():
        lower = interaction_text.lower()
        if any(kw in lower for kw in ("cancel", "competitor", "switch", "leaving")):
            result = {"risk_level": "high", "reason": "Customer mentioned cancellation or competitor."}
        elif any(kw in lower for kw in ("unhappy", "frustrat", "disappoint")):
            result = {"risk_level": "medium", "reason": "Customer expressed dissatisfaction."}
        else:
            result = {"risk_level": "low", "reason": "No strong risk signals detected."}
    else:
        llm = get_llm()
        response = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        "You are a customer-success risk analyst. Given a customer interaction, "
                        "assess renewal risk. Return a JSON object with exactly two keys: "
                        '"risk_level" (one of "low", "medium", "high") and "reason" (short explanation).'
                    )
                ),
                HumanMessage(content=f"Customer interaction:\n{interaction_text}"),
            ]
        )
        try:
            result = _json.loads(response.content)
        except _json.JSONDecodeError:
            result = {"risk_level": "unknown", "reason": response.content.strip()}

    _emit(
        {
            "type": "progress",
            "phase": "risk_analysis",
            "message": f"Risk assessment complete: {result.get('risk_level', 'unknown')}",
        }
    )
    return {"agent_outputs": {"risk_agent": result}}


# --- Node: Opportunity Agent (stub) ----------------------------------------
async def opportunity_agent(state: AgentInputState) -> Dict[str, Any]:
    """Identify upsell / expansion opportunities from the customer interaction."""
    interaction_text = state["interaction_text"]
    logger.info("opportunity_agent: scanning for opportunities")

    if using_mock_llm():
        lower = interaction_text.lower()
        if any(kw in lower for kw in ("expand", "more seats", "upgrade", "scale")):
            result = {
                "opportunity": "Expansion — customer wants to grow usage",
                "reason": "Customer explicitly mentioned expanding or adding seats.",
            }
        elif any(kw in lower for kw in ("happy", "love", "great")):
            result = {
                "opportunity": "Advocacy / case-study candidate",
                "reason": "Customer expressed strong satisfaction.",
            }
        else:
            result = {
                "opportunity": "None identified",
                "reason": "No clear expansion signals in this interaction.",
            }
    else:
        llm = get_llm()
        response = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        "You are a customer-success opportunity analyst. Given a customer "
                        "interaction, identify upsell or expansion opportunities. Return a JSON "
                        'object with exactly two keys: "opportunity" (short description) and '
                        '"reason" (short explanation).'
                    )
                ),
                HumanMessage(content=f"Customer interaction:\n{interaction_text}"),
            ]
        )
        try:
            result = _json.loads(response.content)
        except _json.JSONDecodeError:
            result = {"opportunity": "unknown", "reason": response.content.strip()}

    _emit(
        {
            "type": "progress",
            "phase": "opportunity_analysis",
            "message": f"Opportunity scan complete: {result.get('opportunity', 'unknown')}",
        }
    )
    return {"agent_outputs": {"opportunity_agent": result}}


# --- Node: NBA Aggregator ---------------------------------------------------
async def nba_aggregator(state: NBAState) -> Dict[str, Any]:
    """Merge agent outputs into a single human-readable response."""
    logger.info("NBA aggregator: merging agent outputs")
    agent_outputs = state.get("agent_outputs", {})
    situation_type = state.get("situation_type", "unknown")
    reasoning = state.get("planner_reasoning", "")

    sections = [
        f"## Next Best Action Analysis",
        f"",
        f"**Situation Type:** {situation_type}",
        f"**Planner Reasoning:** {reasoning}",
        f"",
        f"### Agent Findings",
    ]
    for agent_name, output in agent_outputs.items():
        sections.append(f"")
        sections.append(f"#### {agent_name}")
        if isinstance(output, dict):
            for k, v in output.items():
                sections.append(f"- **{k}**: {v}")
        else:
            sections.append(f"- {output}")

    final_response = "\n".join(sections)
    return {"final_response": final_response, "current_step": "review"}


# --- Node: NBA Human Review (HITL interrupt) --------------------------------
async def nba_human_review(state: NBAState) -> Dict[str, Any]:
    """Pause to let the human review the NBA analysis before acting on it."""
    logger.info("NBA human review: awaiting approval")
    interrupt_payload = {
        "type": "nba_review",
        "situation_type": state.get("situation_type", "unknown"),
        "planner_reasoning": state.get("planner_reasoning", ""),
        "agent_outputs": state.get("agent_outputs", {}),
        "final_response": state.get("final_response", ""),
        "actions": ["approve", "edit", "reject"],
        "message": (
            "Review the Next Best Action analysis below. "
            "**Approve** to accept, **Edit** to modify, or **Reject** to discard."
        ),
    }
    user_response = interrupt(interrupt_payload)

    # Normalize response.
    if isinstance(user_response, str):
        user_response = {"action": user_response}
    action = (user_response.get("action") or "approve").lower()

    if action == "edit":
        return {
            "messages": [AIMessage(content=user_response.get("content", state.get("final_response", "")))],
            "final_response": user_response.get("content", state.get("final_response", "")),
            "current_step": "completed",
        }

    if action == "reject":
        return {
            "messages": [AIMessage(content="NBA analysis was rejected by the reviewer.")],
            "final_response": "Analysis rejected.",
            "current_step": "completed",
        }

    # approve
    return {
        "messages": [AIMessage(content=state.get("final_response", ""))],
        "current_step": "completed",
    }


# --- Build the NBA graph ---------------------------------------------------
def build_nba_graph(checkpointer: Any | None = None, store: Any | None = None):
    """Build and compile the Next Best Action dynamic-routing workflow.

    Args:
        checkpointer: A LangGraph checkpointer for durable, resumable state.
        store: A LangGraph ``BaseStore`` for cross-thread long-term memory.
    """
    builder = StateGraph(NBAState)
    builder.add_node("nba_planner", nba_planner)
    builder.add_node("risk_agent", risk_agent)
    builder.add_node("opportunity_agent", opportunity_agent)
    builder.add_node("nba_aggregator", nba_aggregator)
    builder.add_node("nba_human_review", nba_human_review)

    builder.add_edge(START, "nba_planner")
    # nba_planner fans out to risk_agent / opportunity_agent via Command + Send.
    builder.add_edge("risk_agent", "nba_aggregator")
    builder.add_edge("opportunity_agent", "nba_aggregator")
    builder.add_edge("nba_aggregator", "nba_human_review")
    builder.add_edge("nba_human_review", END)

    return builder.compile(checkpointer=checkpointer, store=store)


# Module-level NBA graph for `langgraph dev` / LangGraph Studio.
nba_graph = build_nba_graph(checkpointer=MemorySaver())

