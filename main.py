"""
AI Fitness Trainer - Vision-Language Model Proof of Concept
============================================================
Hardware: MacBook Pro M3 Max, 64GB Unified Memory

How Unified Memory is leveraged:
---------------------------------
Unlike discrete GPU setups where data must be copied between CPU RAM and VRAM,
Apple Silicon's unified memory architecture gives the CPU, GPU (Metal), and Neural
Engine direct access to the same memory pool. When Ollama runs llava, it loads the
model weights once into this shared pool. The Metal-backed compute kernels then
operate on those weights in-place — no PCIe bus transfers, no VRAM cap separate
from RAM. On a 64GB M3 Max this means llava (7B, ~4-5GB quantized) fits
comfortably and leaves ample headroom for the OS and this Python process.
The ollama Python library handles all Metal dispatch internally; no torch.cuda
or device placement is needed here.
"""

import asyncio
import base64
import collections
import time
import threading

import cv2
import ollama

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_MODEL = "llava"          # llava:7b, llava:13b, or llava:34b — pull first
FRAME_INTERVAL_SEC = 1.0        # capture one frame every N seconds
BUFFER_SIZE = 4                 # keep the most recent N frames
INFERENCE_INTERVAL_SEC = 4.0    # run VLM inference every N seconds
WEBCAM_INDEX = 0                # primary webcam (change to 1 for external)

FITNESS_PROMPT = (
    "You are an AI fitness coach. Look at these sequential frames of a user "
    "exercising. Identify the workout pose (e.g., squats, lunges, high knees) "
    "and provide one short, single-sentence piece of advice on their form."
)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
# deque automatically discards the oldest frame once maxlen is reached,
# giving us a fixed-size rolling window at zero extra cost.
frame_buffer: collections.deque[bytes] = collections.deque(maxlen=BUFFER_SIZE)
buffer_lock = threading.Lock()

latest_feedback: str = "Waiting for first analysis..."
feedback_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Frame encoding helper
# ---------------------------------------------------------------------------
def encode_frame_to_base64(frame) -> str:
    """JPEG-encode an OpenCV BGR frame and return a base64 string."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# Async VLM inference
# ---------------------------------------------------------------------------
async def run_inference(frames_snapshot: list) -> None:
    """
    Send the buffered frames to Ollama (llava) and stream the response.

    Ollama's Python client uses httpx under the hood and communicates with
    the local Ollama daemon over HTTP (127.0.0.1:11434). The daemon itself
    uses llama.cpp compiled with Metal support, so inference runs on the
    M3 Max GPU cores entirely within the unified memory space.
    """
    global latest_feedback

    # Build the images list expected by the ollama chat API
    images = [encode_frame_to_base64(f) for f in frames_snapshot]

    print("\n--- VLM Analysis ---")
    collected = []

    try:
        # stream=True prints tokens as they arrive, keeping the UI responsive
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": FITNESS_PROMPT,
                    "images": images,
                }
            ],
            stream=True,
        )

        for chunk in response:
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            collected.append(token)

        print()  # newline after streamed output

        with feedback_lock:
            latest_feedback = "".join(collected).strip()

    except ollama.ResponseError as exc:
        err = f"[Ollama error {exc.status_code}]: {exc.error}"
        print(err)
        with feedback_lock:
            latest_feedback = err
    except Exception as exc:
        err = f"[Inference error]: {exc}"
        print(err)
        with feedback_lock:
            latest_feedback = err


# ---------------------------------------------------------------------------
# Background inference scheduler
# ---------------------------------------------------------------------------
def inference_thread_fn() -> None:
    """
    Runs in a daemon thread. Every INFERENCE_INTERVAL_SEC seconds it
    snapshots the current frame buffer and dispatches an async inference call.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    while True:
        time.sleep(INFERENCE_INTERVAL_SEC)

        with buffer_lock:
            if len(frame_buffer) < BUFFER_SIZE:
                print(
                    f"[Scheduler] Buffer has {len(frame_buffer)}/{BUFFER_SIZE} frames, "
                    "waiting..."
                )
                continue
            snapshot = list(frame_buffer)  # copy so the lock can be released

        loop.run_until_complete(run_inference(snapshot))


# ---------------------------------------------------------------------------
# OpenCV overlay helper
# ---------------------------------------------------------------------------
def draw_overlay(frame, text: str) -> None:
    """Render the latest feedback as wrapped text in a semi-transparent bar."""
    h, w = frame.shape[:2]
    bar_height = 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_height), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Truncate long lines so they fit in the bar
    max_chars = w // 9
    display = text if len(text) <= max_chars else text[: max_chars - 3] + "..."
    cv2.putText(
        frame,
        display,
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main capture loop
# ---------------------------------------------------------------------------
def main() -> None:
    # --- Camera setup -------------------------------------------------------
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open webcam at index {WEBCAM_INDEX}. "
            "Check that the camera is connected and not in use by another app."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Camera opened — resolution: "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    # --- Verify Ollama is reachable -----------------------------------------
    try:
        models = ollama.list()
        available = [m["name"] for m in models.get("models", [])]
        print(f"Ollama models available: {available}")
        if not any(OLLAMA_MODEL in m for m in available):
            print(
                f"[Warning] '{OLLAMA_MODEL}' not found in local models. "
                f"Run:  ollama pull {OLLAMA_MODEL}"
            )
    except Exception as exc:
        raise RuntimeError(
            "Cannot connect to Ollama daemon. Make sure 'ollama serve' is running.\n"
            f"  Detail: {exc}"
        ) from exc

    # --- Start background inference thread ----------------------------------
    t = threading.Thread(target=inference_thread_fn, daemon=True)
    t.start()
    print(f"Inference scheduler started (every {INFERENCE_INTERVAL_SEC}s).")
    print("Press  q  in the camera window to quit.\n")

    # --- Frame capture loop -------------------------------------------------
    last_capture_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[Warning] Dropped frame — retrying...")
            time.sleep(0.05)
            continue

        now = time.time()

        # Sample one frame per second into the rolling buffer
        if now - last_capture_time >= FRAME_INTERVAL_SEC:
            with buffer_lock:
                frame_buffer.append(frame.copy())
            last_capture_time = now

        # Overlay the latest feedback on the live view
        with feedback_lock:
            feedback_text = latest_feedback

        display_frame = frame.copy()
        draw_overlay(display_frame, feedback_text)

        # Show buffer fill indicator in the top-left corner
        with buffer_lock:
            buf_len = len(frame_buffer)
        cv2.putText(
            display_frame,
            f"Buffer: {buf_len}/{BUFFER_SIZE}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("AI Fitness Trainer (press q to quit)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --- Cleanup ------------------------------------------------------------
    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    main()
