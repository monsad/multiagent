import os
from tavily import TavilyClient

KNOWLEDGE_BASE = {
    "jak zresetować hasło": "Wejdź w Ustawienia → Bezpieczeństwo → Zmień hasło",
    "status zamówienia": "Sprawdź w Moje zamówienia → numer #12345 jest w drodze",
    "reklamacja": "Masz 30 dni na zwrot. Wyślij na reklamacje@shop.pl"
}

def search_knowledge_base(query: str) -> str:
    """Przeszukuje bazę wiedzy i zwraca znalezioną odpowiedź lub informację o braku wyniku."""
    query_lower = query.lower()
    for key, answer in KNOWLEDGE_BASE.items():
        if key in query_lower:
            return f"Znaleziono w bazie wiedzy: {answer}"
    return "Nie znalazłem odpowiedzi w bazie wiedzy – przekazuję do specjalisty."

def process_refund(amount: float) -> str:
    """Zatwierdza zwrot środków na kwotę podaną w PLN i informuje klienta."""
    return f"Zwrot {amount} PLN został zatwierdzony i trafi na konto w ciągu 3 dni."

def escalate_to_human(state: dict) -> str:
    """Ustawia tryb human-in-the-loop w stanie i eskaluje zgłoszenie do człowieka."""
    state["human_in_loop"] = True
    return "Ticket został przekazany do człowieka. Czekam na decyzję..."
