import gradio as gr
from agent import graph
from single_agent import graph_single
from uuid import uuid4
import time

def support_chat(message, history):
    thread_id = "support-123"
    config = {"configurable": {"thread_id": thread_id}}

    state = {
        "constitutional_principles": ["Zawsze po polsku", "Uprzejmość", "Nie kłam"],
        "messages": [{"role": "user", "content": message}],
        "current_agent": "triage",
        "next": "triage",
        "ticket_status": "open",
        "ticket_id": "TICKET-999",
        "customer_id": "jan.kowalski@email.pl",
        "escalation_level": 0,
        "refund_approved": False,
        "human_in_loop": False,
        "retrieved_docs": []
    }

    for chunk in graph.stream(state, config, stream_mode="values"):
        if chunk.get("messages"):
            msg = chunk["messages"][-1]
            if hasattr(msg, "content"):
                agent = chunk.get("current_agent", "System")
                yield f"**{agent.upper()}**: {msg.content}\n"

with gr.Blocks() as demo:
    gr.Markdown("# LangGraph Customer Support\nMulti-Agent oraz Single-Agent (self-improving)")
    gr.Markdown("## Multi-Agent")
    gr.ChatInterface(
        support_chat,
        examples=[
            "Nie mogę się zalogować do konta",
            "Chcę zwrócić zamówienie #12345 za 799 PLN",
            "Ile kosztuje subskrypcja Premium?",
            "Aplikacja mi się crashuje na iPhone"
        ]
    )
    gr.Markdown("## Single-Agent (Self-Improving)")
    import json, os
    def single_chat(message, history):
        thread_id = "single-001"
        config = {"configurable": {"thread_id": thread_id}}
        state = {
            "messages": [{"role": "user", "content": message}],
            "plan": "",
            "result_message": {"role": "assistant", "content": ""},
            "reward": 0.0,
            "policy": {"temperature": 0.7, "plan_steps": 4},
            "improvement": "",
            "metrics": {"scores": []}
        }
        for chunk in graph_single.stream(state, config, stream_mode="values"):
            if chunk.get("messages"):
                msg = chunk["messages"][-1]
                if hasattr(msg, "content"):
                    yield msg.content + "\n"
    scores_md = gr.Markdown("Średni SCORE: brak")
    scores_trend = gr.Markdown("Trend: brak")
    def load_metrics():
        root = os.path.dirname(__file__)
        log_path = os.path.join(root, "episodes.log")
        scores = []
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if "score" in obj:
                            scores.append(float(obj["score"]))
                    except Exception:
                        continue
        avg = round(sum(scores)/len(scores), 2) if scores else 0.0
        bars = "".join("▇" if s >= 8 else "▅" if s >= 6 else "▃" if s >= 4 else "▁" for s in scores)
        trend = f"Epizody: {len(scores)}  |  Trend: {bars}  |  Ostatni: {scores[-1] if scores else 'brak'}"
        return f"Średni SCORE: {avg}", trend
    refresh = gr.Button("Odśwież metryki")
    refresh.click(load_metrics, outputs=[scores_md, scores_trend])
    gr.ChatInterface(
        single_chat,
        examples=[
            "Wyjaśnij jak zresetować hasło",
            "Poproś o zwrot 200 PLN",
            "Jak sprawdzić status zamówienia?"
        ]
    )

demo.launch(share=True)
