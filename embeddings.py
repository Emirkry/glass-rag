import threading
from fastembed import TextEmbedding

EMBED_MODEL_NAME = "intfloat/multilingual-e5-large"
CPU_THREADS = 2

_model_instance: TextEmbedding | None = None
_model_lock = threading.Lock()


def _get_model() -> TextEmbedding:
    """Lazy-loads and caches the INT8/FP32 ONNX multilingual embedding model on CPU."""
    global _model_instance
    if _model_instance is None:
        with _model_lock:
            if _model_instance is None:
                _model_instance = TextEmbedding(
                    model_name=EMBED_MODEL_NAME,
                    threads=CPU_THREADS,
                    providers=["CPUExecutionProvider"],
                )
    return _model_instance


def get_embedding(text: str, is_query: bool = False) -> list[float]:
    """Generates a 1024-dimensional dense vector embedding on CPU via ONNX Runtime."""
    if not text or not text.strip():
        return []

    prefix = "query: " if is_query else "passage: "
    formatted_text = prefix + text.strip()

    try:
        model = _get_model()
        embedding_vec = next(model.embed([formatted_text]))
        return embedding_vec.tolist()
    except Exception as e:
        print(f"[EMBEDDING ERROR] {type(e).__name__}: {e}")
        return []