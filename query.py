import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta
from database import init_db, hybrid_search
from embeddings import get_embedding

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3:8b"
MAX_HISTORY_TURNS = 6


def _call_ollama(messages: list[dict], temperature: float = 0.0, num_ctx: int = 8192) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("message", {}).get("content", "").strip()
    except urllib.error.URLError as e:
        return f"[OLLAMA CONNECTION ERROR] Is Ollama running? ({e.reason})"
    except Exception as e:
        return f"[LLM ERROR] {type(e).__name__}: {e}"


def _resolve_time_bounds(time_scope: str) -> tuple[str | None, str | None]:
    now = datetime.now()
    if time_scope == "last_hour":
        return (now - timedelta(hours=1)).isoformat(timespec="seconds"), None
    if time_scope == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.isoformat(timespec="seconds"), None
    if time_scope == "yesterday":
        y_start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        y_end = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return y_start.isoformat(timespec="seconds"), y_end.isoformat(timespec="seconds")
    if time_scope == "last_7_days":
        return (now - timedelta(days=7)).isoformat(timespec="seconds"), None
    return None, None


def analyze_query(user_query: str, chat_history: list[dict]) -> tuple[str, str | None, str | None, int]:
    """Rewrites follow-up questions, resolves time filters, and sets dynamic top_k."""
    history_snippet = ""
    if chat_history:
        recent = chat_history[-(MAX_HISTORY_TURNS * 2):]
        history_snippet = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)

    system_prompt = (
        "You are a search query optimizer. Given optional chat history and the user's latest question, "
        "return ONLY valid JSON with three keys:\n"
        '1. "search_query": concise standalone search query preserving technical terms.\n'
        '2. "time_scope": one of ["last_hour", "today", "yesterday", "last_7_days", "all"] (default "all").\n'
        '3. "intent": "broad_summary" if user asks for an overview/summary of activities/days/documents, '
        'otherwise "specific".\n'
        "Do not output markdown or explanations."
    )
    user_prompt = f"Chat History:\n{history_snippet or 'None'}\n\nLatest Question: {user_query}"

    raw = _call_ollama(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        num_ctx=4096,
    )

    try:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        parsed = json.loads(cleaned)
        search_q = parsed.get("search_query", user_query).strip() or user_query
        time_scope = parsed.get("time_scope", "all")
        intent = parsed.get("intent", "specific")
        since_iso, until_iso = _resolve_time_bounds(time_scope)
        dynamic_k = 14 if intent == "broad_summary" else 5
        return search_q, since_iso, until_iso, dynamic_k
    except Exception:
        return user_query, None, None, 5


def format_context(results: list[dict]) -> str:
    if not results:
        return "NO MATCHING SCREEN CAPTURES FOUND."
    blocks = []
    for idx, r in enumerate(results, start=1):
        blocks.append(
            f"[Capture #{idx} | Time: {r['timestamp']} | Mon: {r.get('monitor_id', 1)} | "
            f"Window: {r['window_title']} | RRF: {r['rrf_score']}]\n"
            f"{r['ocr_text']}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(user_query: str, chat_history: list[dict]) -> str:
    search_query, since_iso, until_iso, dynamic_k = analyze_query(user_query, chat_history)
    query_vec = get_embedding(search_query, is_query=True)

    # Disable neighbor stitching on broad summaries to fit more distinct sessions in context
    use_stitching = dynamic_k <= 6
    results = hybrid_search(
        query_text=search_query,
        query_embedding=query_vec,
        top_k=dynamic_k,
        since_iso=since_iso,
        until_iso=until_iso,
        stitch_neighbors=use_stitching,
    )
    context_str = format_context(results)

    system_prompt = (
        "You are a strictly grounded local Screen-RAG memory assistant. "
        "Answer the user's question using ONLY the provided screen capture context. "
        "If the context does not contain enough information to answer accurately, explicitly state that you could not find it in the recorded screen history. "
        "Never guess or hallucinate details. Reply in the same language as the user's question."
    )

    messages = [{"role": "system", "content": system_prompt}]
    if chat_history:
        messages.extend(chat_history[-(MAX_HISTORY_TURNS * 2):])

    augmented_user_msg = (
        f"RETRIEVED SCREEN CONTEXT:\n{context_str}\n\n"
        f"USER QUESTION:\n{user_query}"
    )
    messages.append({"role": "user", "content": augmented_user_msg})

    ctx_window = 16384 if dynamic_k > 6 else 8192
    return _call_ollama(messages, temperature=0.0, num_ctx=ctx_window)


def main() -> None:
    init_db()
    print("=== Screen-RAG Query CLI (CPU ONNX + MMR + Dynamic Top-K + Neighbor Stitch) ===")
    print("Type 'exit' or 'quit' to close, '/clear' to reset conversation memory.\n")

    chat_history: list[dict] = []

    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "/clear":
            chat_history.clear()
            print("[Memory cleared]\n")
            continue

        reply = answer_question(user_input, chat_history)
        print(f"\nAssistant > {reply}\n")

        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()