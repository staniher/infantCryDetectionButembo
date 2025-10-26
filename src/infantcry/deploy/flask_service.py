# Import os for environment variables and paths
import os
# Import time and threading for background audio loop
import time, threading
# Import requests to call the WhatsApp (CallMeBot) API
import requests
# Import sounddevice to capture microphone audio on Raspberry Pi
import sounddevice as sd
# Import numpy for array handling
import numpy as np
# Import TensorFlow Lite interpreter to run the exported model
import tensorflow as tf
# Import Flask to expose a small HTTP API for status/health
from flask import Flask, jsonify
# Import datetime to timestamp alerts
from datetime import datetime
# Import EMA + hysteresis helpers from our utils module
from infantcry.utils.ema_hysteresis import update_ema_hysteresis, is_confirmed

# --------------------------
# Configuration parameters
# --------------------------
# Define model path (overridable via environment variable MODEL_PATH)
MODEL_PATH = os.getenv("MODEL_PATH", "model.tflite")
# Define audio sampling rate (must match training/export)
SR = int(os.getenv("SR", "16000"))
# Define window length in seconds for each inference chunk
WIN_SEC = float(os.getenv("WIN_SEC", "5"))
# Define probability threshold for cry detection after EMA smoothing
THRESH = float(os.getenv("THRESH", "0.7"))
# Define EMA smoothing factor (0<alpha<=1); higher = more responsive
EMA_ALPHA = float(os.getenv("EMA_ALPHA", "0.8"))
# Define hysteresis length: number of consecutive EMA hits to confirm an event
HYSTERESIS_K = int(os.getenv("HYSTERESIS_K", "3"))

# --------------------------
# WhatsApp (CallMeBot) config
# --------------------------
# Define target phone number in international format (e.g., +24397xxxxxxx)
PHONE = os.getenv("CALLMEBOT_PHONE", "")
# Define API key obtained from CallMeBot
APIKEY = os.getenv("CALLMEBOT_APIKEY", "")

# --------------------------
# Flask app initialization
# --------------------------
# Create a Flask application instance
app = Flask(__name__)

# --------------------------
# TensorFlow Lite model setup
# --------------------------
# Create a TFLite interpreter with the given model path
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
# Allocate interpreter tensors (required before inference)
interpreter.allocate_tensors()
# Retrieve input tensor details (index, dtype, expected shape)
input_details = interpreter.get_input_details()
# Retrieve output tensor details (index, dtype, expected shape)
output_details = interpreter.get_output_details()

# --------------------------
# Helper: run one inference
# --------------------------
def infer(audio: np.ndarray) -> float:
    # Ensure audio is float32 and add batch dimension [1, T]
    x = np.expand_dims(audio.astype(np.float32), axis=0)
    # Set input tensor data for the interpreter
    interpreter.set_tensor(input_details[0]["index"], x)
    # Invoke the interpreter to perform inference
    interpreter.invoke()
    # Read output tensor; assume index 1 corresponds to 'cry' probability
    probs = interpreter.get_tensor(output_details[0]["index"])[0]
    # Return probability as Python float
    return float(probs[1])

# --------------------------
# Helper: send WhatsApp alert
# --------------------------
def send_whatsapp(prob: float):
    # Compose a human-readable timestamp
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Build the alert message including probability
    msg = f"Infant cry detected at {ts} | p={prob:.2f}"
    # Encode message for URL and construct CallMeBot endpoint
    url = (
        "https://api.callmebot.com/whatsapp.php"
        f"?phone={PHONE}&text={requests.utils.quote(msg)}&apikey={APIKEY}"
    )
    # If credentials are missing, print a warning and skip the call
    if not PHONE or not APIKEY:
        print("[WARN] CALLMEBOT_PHONE or CALLMEBOT_APIKEY not set; skipping WhatsApp send.")
        return
    try:
        # Perform HTTPS GET to send the message
        r = requests.get(url, timeout=10)
        # Print delivery status code to console
        print(f"[ALERT] WhatsApp sent → HTTP {r.status_code}")
    except Exception as e:
        # Log any network/API error
        print(f"[ERROR] WhatsApp failed: {e}")

# --------------------------
# Background audio loop
# --------------------------
def audio_loop():
    # Initialize EMA value and hysteresis counter
    ema, counter = 0.0, 0
    # Compute number of samples per window from SR and WIN_SEC
    n_samples = int(WIN_SEC * SR)
    # Print a console banner for debugging on the Pi
    print(f"🎙️ Listening... SR={SR} Hz, window={WIN_SEC}s, threshold={THRESH}, EMA={EMA_ALPHA}, K={HYSTERESIS_K}")
    while True:
        try:
            # Record one window of mono audio from default input
            audio = sd.rec(n_samples, samplerate=SR, channels=1, dtype="float32")
            # Block until recording completes
            sd.wait()
            # Remove channel dimension to get shape [T]
            x = np.squeeze(audio, axis=1)
            # Run TensorFlow Lite inference to get raw probability
            prob = infer(x)
            # Update EMA and hysteresis using our utility helper
            ema, counter, _ = update_ema_hysteresis(
                prob=prob,
                ema_prev=ema,
                counter_prev=counter,
                alpha=EMA_ALPHA,
                threshold=THRESH
            )
            # Print a compact log line for monitoring
            print(f"[{datetime.now().strftime('%H:%M:%S')}] p={prob:.3f} ema={ema:.3f} count={counter}")
            # Check if we reached confirmed event according to hysteresis length
            if is_confirmed(counter, k_required=HYSTERESIS_K):
                # Send WhatsApp alert with the smoothed probability
                send_whatsapp(ema)
                # Reset counter after sending an alert
                counter = 0
            # Sleep a short time to avoid tight loop (tune if needed)
            time.sleep(0.25)
        except Exception as e:
            # Log any audio or inference exception and continue
            print(f"[ERROR] audio_loop: {e}")
            # Sleep briefly to avoid spamming on persistent errors
            time.sleep(1.0)

# --------------------------
# Flask endpoints
# --------------------------
@app.route("/status", methods=["GET"])
def status():
    # Return a JSON payload with current configuration
    return jsonify({
        "status": "running",
        "model": os.path.abspath(MODEL_PATH),
        "sr": SR,
        "win_sec": WIN_SEC,
        "threshold": THRESH,
        "ema_alpha": EMA_ALPHA,
        "hysteresis_k": HYSTERESIS_K,
        "whatsapp_enabled": bool(PHONE and APIKEY)
    })

# --------------------------
# Main entry point
# --------------------------
if __name__ == "__main__":
    # Start background thread that captures audio and performs inference
    threading.Thread(target=audio_loop, daemon=True).start()
    # Run Flask development server, listening on all interfaces
    app.run(host="0.0.0.0", port=5000)
