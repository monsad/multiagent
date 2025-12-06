from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated, List, Dict
import operator
import os
from tools import search_knowledge_base, process_refund, escalate_to_human

class SingleAgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    plan: str
    result_message: Dict
    reward: float
    policy: Dict
    improvement: str
    metrics: Dict

_llm = None

def _load_env():
    root = os.path.dirname(__file__)
    env_path = os.path.join(root, ".env")
    if os.path.exists(env_path):
        for line in open(env_path):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and (k not in os.environ):
                    os.environ[k] = v

def get_llm():
    global _llm
    if _llm is None:
        _load_env()
        api_key = os.environ.get("XAI_API_KEY")
        base_url = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
        model = os.environ.get("XAI_MODEL", "grok-2-1212")
        _llm = ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=0.7,
            max_tokens=8192,
        )
    return _llm

tools = [search_knowledge_base, process_refund, escalate_to_human]
tool_node = ToolNode(tools)

def plan_node(state: SingleAgentState):
    steps = (state.get("policy") or {}).get("plan_steps", 4)
    prompt = f"""
    Zaplanuj kroki rozwiązania na podstawie wiadomości użytkownika.
    Zwróć krótki plan w {steps} punktach.
    Wiadomość: {state['messages'][-1]['content']}
    """
    plan = get_llm().invoke(prompt).content
    return {"plan": plan}

def act_node(state: SingleAgentState):
    llm_tools = get_llm().bind_tools(tools)
    msgs = [
        {"role": "system", "content": "Wykonaj plan i użyj narzędzi jeśli to potrzebne."},
        {"role": "user", "content": state["messages"][-1]["content"]},
        {"role": "assistant", "content": state["plan"]},
    ]
    resp = llm_tools.invoke(msgs)
    return {"messages": [resp], "result_message": {"role": "assistant", "content": getattr(resp, "content", "")}}

def reflect_node(state: SingleAgentState):
    prompt = f"""
    Oceń jakość powyższej odpowiedzi w skali 1-10 i zaproponuj jedną konkretną poprawę.
    Odpowiedz w formacie: SCORE: <liczba> | IMPROVEMENT: <jedno zdanie>
    Odpowiedź: {state['result_message']['content']}
    """
    critique = get_llm().invoke(prompt).content
    score = 7.0
    try:
        if "SCORE:" in critique:
            part = critique.split("SCORE:")[-1].split("|")[0].strip()
            score = float(part)
    except Exception:
        score = 7.0
    improvement = ""
    if "IMPROVEMENT:" in critique:
        improvement = critique.split("IMPROVEMENT:")[-1].strip()
    metrics = state.get("metrics") or {"scores": []}
    scores = metrics.get("scores") or []
    scores.append(score)
    metrics["scores"] = scores
    try:
        episode = {
            "input": state["messages"][-1]["content"],
            "plan": state.get("plan", ""),
            "result": state.get("result_message", {}).get("content", ""),
            "critique": critique,
            "score": score,
            "policy": state.get("policy", {}),
        }
        root = os.path.dirname(__file__)
        log_path = os.path.join(root, "episodes.log")
        with open(log_path, "a") as f:
            import json
            f.write(json.dumps(episode, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return {"reward": score, "improvement": improvement, "metrics": metrics, "messages": [{"role": "assistant", "content": critique}]}

def react_node(state: SingleAgentState):
    llm_tools = get_llm().bind_tools(tools)
    msgs = [
        {"role": "system", "content": "Zastosuj wskazaną poprawę i przedstaw ulepszoną odpowiedź."},
        {"role": "user", "content": state["messages"][-1]["content"]},
        {"role": "assistant", "content": state.get("improvement", "")},
    ]
    resp = llm_tools.invoke(msgs)
    return {"messages": [resp], "result_message": {"role": "assistant", "content": getattr(resp, "content", "")}}

def update_node(state: SingleAgentState):
    policy = state.get("policy") or {"temperature": 0.7}
    temp = policy.get("temperature", 0.7)
    if state.get("reward", 7.0) < 6.0:
        temp = min(1.0, temp + 0.1)
    else:
        temp = max(0.3, temp - 0.05)
    policy["temperature"] = temp
    steps = policy.get("plan_steps", 4)
    if state.get("reward", 7.0) < 6.0:
        steps = min(7, steps + 1)
    else:
        steps = max(3, steps - 1)
    policy["plan_steps"] = steps
    return {"policy": policy}

builder = StateGraph(SingleAgentState)
builder.add_node("plan", plan_node)
builder.add_node("act", act_node)
builder.add_node("reflect", reflect_node)
builder.add_node("update", update_node)
builder.add_node("react", react_node)
builder.add_edge(START, "plan")
builder.add_edge("plan", "act")
builder.add_edge("act", "reflect")
builder.add_edge("reflect", "update")
builder.add_edge("update", "react")
builder.add_edge("react", END)
memory = MemorySaver()
graph_single = builder.compile(checkpointer=memory)
