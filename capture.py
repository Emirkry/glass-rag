import sys
import time
import queue
import ctypes
from ctypes import wintypes
import threading
import mss
import imagehash
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from database import init_db, insert_capture, get_last_capture
from embeddings import get_embedding

# Configuration
POLL_INTERVAL_SEC = 1.0
CAPTURE_ALL_MONITORS = True
PHASH_DIFF_THRESHOLD = 5
JACCARD_SIM_THRESHOLD = 0.90
MIN_OCR_CHARS = 40
MIN_OCR_WORDS = 6
MAX_QUEUE_SIZE = 16

# Windows that should NEVER be captured (prevents UWP/WebView2 stalls & protects privacy)
PRIVACY_BLACKLIST = {
    "whatsapp",
    "1password", "bitwarden", "keepass", "lastpass", "dashlane",
    "incognito", "inprivate", "gizli pencere", "gizli sekme",
    "banka", "internet bankacılığı", "parola", "şifre", "password",
    "wallet", "metamask", "phantom", "ledger live",
}

ocr_engine = RapidOCR()
work_queue: queue.Queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
stop_event = threading.Event()


def set_low_process_priority() -> None:
    """Sets process priority to BELOW_NORMAL on Windows to prevent foreground app contention."""
    if sys.platform == "win32":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def get_active_window_title_safe() -> str:
    """Safely reads the foreground window title via Win32 API without hanging UWP apps."""
    if sys.platform != "win32":
        return "Active Desktop"
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "Active Desktop"
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return "Active Desktop"
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        return title if title else "Active Desktop"
    except Exception:
        return "Active Desktop"


def is_blacklisted(window_title: str) -> bool:
    lower_title = window_title.lower()
    return any(blocked in lower_title for blocked in PRIVACY_BLACKLIST)


def jaccard_similarity(text_a: str, text_b: str) -> float:
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = len(words_a & words_b)
    union = len(words_a | words_b)
    return intersection / union if union > 0 else 0.0


def is_meaningful_text(text: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < MIN_OCR_CHARS:
        return False
    words = [w for w in cleaned.split() if len(w) >= 2]
    return len(words) >= MIN_OCR_WORDS


def consumer_worker() -> None:
    last_text_by_monitor: dict[int, str] = {}

    while not stop_event.is_set() or not work_queue.empty():
        try:
            task = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        monitor_id, window_title, img, phash_str = task
        try:
            ocr_result, _ = ocr_engine(img)
            if not ocr_result:
                continue

            extracted_lines = [
                line[1].strip()
                for line in ocr_result
                if line and len(line) >= 2 and line[1].strip()
            ]
            full_text = "\n".join(extracted_lines)

            if not is_meaningful_text(full_text):
                continue

            prev_text = last_text_by_monitor.get(monitor_id)
            if prev_text is None:
                last_db_rec = get_last_capture(monitor_id=monitor_id)
                prev_text = last_db_rec["ocr_text"] if last_db_rec else ""

            if prev_text and jaccard_similarity(full_text, prev_text) >= JACCARD_SIM_THRESHOLD:
                continue

            emb_vec = get_embedding(full_text, is_query=False)
            if not emb_vec:
                continue

            row_id = insert_capture(
                window_title=window_title,
                ocr_text=full_text,
                phash=phash_str,
                embedding=emb_vec,
                monitor_id=monitor_id,
            )
            last_text_by_monitor[monitor_id] = full_text
            print(f"[SAVED #{row_id} | Mon {monitor_id}] {window_title[:45]} ({len(full_text)} chars)")
            time.sleep(0.2)
        except Exception as e:
            print(f"[WORKER ERROR] {type(e).__name__}: {e}")
        finally:
            work_queue.task_done()


def producer_loop() -> None:
    last_hashes: dict[int, imagehash.ImageHash] = {}

    with mss.MSS() as sct:
        monitors_to_watch = list(range(1, len(sct.monitors))) if CAPTURE_ALL_MONITORS else [1]
        print(f"=== Screen-RAG Capture Started (Monitors: {monitors_to_watch} | Safe Win32 Mode) ===")
        print("Press Ctrl+C to stop gracefully.\n")

        for mon_id in monitors_to_watch:
            last_rec = get_last_capture(monitor_id=mon_id)
            if last_rec and last_rec.get("phash"):
                try:
                    last_hashes[mon_id] = imagehash.hex_to_hash(last_rec["phash"])
                except Exception:
                    pass

        while not stop_event.is_set():
            loop_start = time.monotonic()
            win_title = get_active_window_title_safe()

            # Skip sct.grab completely when WhatsApp or blacklisted windows are active
            if not is_blacklisted(win_title):
                for mon_id in monitors_to_watch:
                    if mon_id >= len(sct.monitors):
                        continue
                    try:
                        raw_shot = sct.grab(sct.monitors[mon_id])
                        img = Image.frombytes("RGB", raw_shot.size, raw_shot.bgra, "raw", "BGRX")
                        current_hash = imagehash.phash(img)

                        prev_hash = last_hashes.get(mon_id)
                        if prev_hash is None or (current_hash - prev_hash) >= PHASH_DIFF_THRESHOLD:
                            if not work_queue.full():
                                work_queue.put_nowait((mon_id, win_title, img, str(current_hash)))
                                last_hashes[mon_id] = current_hash
                    except Exception as e:
                        print(f"[CAPTURE ERROR Mon {mon_id}] {type(e).__name__}: {e}")

            elapsed = time.monotonic() - loop_start
            sleep_time = max(0.1, POLL_INTERVAL_SEC - elapsed)
            time.sleep(sleep_time)


def main() -> None:
    set_low_process_priority()
    init_db()
    worker = threading.Thread(target=consumer_worker, daemon=True)
    worker.start()
    try:
        producer_loop()
    except KeyboardInterrupt:
        print("\nStopping capture gracefully, draining queue...")
        stop_event.set()
        worker.join(timeout=10)
        print("Screen-RAG Capture stopped.")


if __name__ == "__main__":
    main()