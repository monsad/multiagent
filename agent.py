from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from tools import search_knowledge_base, process_refund, escalate_to_human
from memory import SupportState
import os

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

def _last_content(state: SupportState) -> str:
    last = state["messages"][-1]
    if isinstance(last, dict):
        return last.get("content", "")
    return getattr(last, "content", "") or ""

def triage_agent(state: SupportState):
    prompt = f"""
    Jesteś Triage Agent. Przeczytaj wiadomość klienta i zdecyduj, do kogo przekazać:
    - technical → problemy techniczne, błędy, aplikacja
    - billing → płatności, subskrypcje
    - refund → prośby o zwrot pieniędzy
    - resolved → proste pytania z bazy wiedzy

    Wiadomość klienta: {_last_content(state)}

    Odpowiedz TYLKO jednym słowem: technical / billing / refund / resolved
    """
    decision = get_llm().invoke(prompt).content.strip().lower()
    return {"next": decision, "current_agent": "supervisor"}

def technical_agent(state: SupportState):
    prompt = f"Rozwiąż problem techniczny klienta: {_last_content(state)}"
    resp = get_llm().invoke(prompt)
    return {"messages": [resp], "current_agent": "supervisor"}

def billing_agent(state: SupportState):
    prompt = f"Obsłuż kwestię płatności/subskrypcji: {_last_content(state)}"
    resp = get_llm().invoke(prompt)
    return {"messages": [resp], "current_agent": "supervisor"}

def refund_agent(state: SupportState):
    prompt = f"""
    Klient chce zwrot pieniędzy.
    Możesz zwrócić do 500 PLN bez pytania.
    Wiadomość: {_last_content(state)}

    Jeśli >500 PLN → escalade_to_human
    """
    resp = get_llm().invoke(prompt)
    return {"messages": [resp], "current_agent": "supervisor"}

def supervisor(state: SupportState):
    prompt = f"""
    Jesteś Supervisor w obsłudze klienta.
    Aktualny agent: {state['current_agent']}
    Historia: {[getattr(m, 'content', m.get('content', '')) if not isinstance(m, str) else m for m in state['messages'][-3:]]}

    Zdecyduj co dalej:
    - triage → jeśli nowy ticket
    - technical / billing / refund → przekieruj
    - human → jeśli escalation_level >= 2
    - END → jeśli problem rozwiązany

    Odpowiedz tylko jednym słowem.
    """
    decision = get_llm().invoke(prompt).content.strip().lower()
    if "human" in decision:
        state["human_in_loop"] = True
    return {"next": decision if decision != "end" else END}

builder = StateGraph(SupportState)

builder.add_node("supervisor", supervisor)
builder.add_node("triage", triage_agent)
builder.add_node("technical", technical_agent)
builder.add_node("billing", billing_agent)
builder.add_node("refund", refund_agent)
builder.add_node("tools", tool_node)

builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", lambda s: s["next"])
builder.add_conditional_edges("supervisor", lambda s: s["next"])
builder.add_edge("technical", "supervisor")
builder.add_edge("billing", "supervisor")
builder.add_edge("refund", "supervisor")
builder.add_edge("tools", "supervisor")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)
