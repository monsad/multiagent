from typing import TypedDict, Annotated, List, Dict, Literal
import operator

class SupportState(TypedDict):
    constitutional_principles: List[str]

    messages: Annotated[List[dict], operator.add]

    current_agent: str
    next: str
    ticket_status: Literal["open", "waiting_for_customer", "escalated", "resolved"]

    ticket_id: str
    customer_id: str
    conversation_history: List[Dict]

    customer_profile: Dict
    retrieved_docs: List[str]

    available_agents: List[str]

  
    escalation_level: int  # 0–3
    refund_approved: bool
    human_in_loop: bool