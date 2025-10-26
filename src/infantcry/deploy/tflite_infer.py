"""
tflite_infer.py — Unified TensorFlow Lite export and inference script.

This file replaces:
 - convert_to_tflite.py  (model conversion)
 - mic_infer_tflite.py   (real-time / local inference test)

Author: Nsenge Mpia Héritier et al. (UAC-Butembo, 2025)
"""

# Import standard libraries
import os, argparse, time
import numpy as np
import sounddevice as sd
import tensorflow as tf
import librosa

# ---------------------------------------------------------
# Helper function: Convert .keras model → .tflite
# ---------------------------------------------------------
def convert_model(model_path, out_path, quant="float32"):
    """
    Convert a trained Keras model into a TensorFlow Lite model.

    Args:
        model_path (str): Path to the .keras model.
        out_path (str): Output .tflite file.
        quant (str): Quantization mode ('float32', 'float16', 'int8').
    """
    print(f"[INFO] Loading Keras model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)

    print(f"[INFO] Converting to TFLite ({quant}) ...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Apply quantization
    if quant == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quant == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Default: float32 (no optimization)

    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(tflite_model)

    print(f"TFLite model saved to {out_path} ({len(tflite_model)/1024:.1f} KB)")
    return out_path

# ---------------------------------------------------------
# Helper function: Run inference on an audio clip
# ---------------------------------------------------------
def infer_file(model_path, audio_path, sr=16000):
    """
    Perform inference on a single .wav file using a TFLite model.
    """
    print(f"[INFO] Loading model {model_path}")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"[INFO] Loading and resampling {audio_path}")
    x, _ = librosa.load(audio_path, sr=sr, mono=True)
    x = np.expand_dims(x.astype(np.float32), axis=0)

    interpreter.set_tensor(input_details[0]['index'], x)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0]

    print(f"[RESULT] Probabilities: {pred}")
    print(f"Predicted class = {np.argmax(pred)} (cry probability = {pred[1]:.3f})")

# ---------------------------------------------------------
# Helper function: Real-time microphone inference
# ---------------------------------------------------------
def infer_mic(model_path, sr=16000, win_sec=5):
    """
    Capture live audio from microphone and run continuous inference.
    """
    print(f"Real-time inference started (SR={sr}, window={win_sec}s)")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    while True:
        print("\n[INFO] Recording window...")
        audio = sd.rec(int(sr * win_sec), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        x = np.squeeze(audio, axis=1)
        x = np.expand_dims(x.astype(np.float32), axis=0)

        interpreter.set_tensor(input_details[0]['index'], x)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]['index'])[0]
        cry_prob = float(pred[1])
        print(f"[{time.strftime('%H:%M:%S')}] Cry probability: {cry_prob:.3f}")

        time.sleep(0.25)

# ---------------------------------------------------------
# Main entry point
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Convert or run inference with a TensorFlow Lite model.")
    parser.add_argument("--export", help="Path to .keras model to convert")
    parser.add_argument("--out", help="Path to output .tflite model")
    parser.add_argument("--quant", default="float32", choices=["float32", "float16", "int8"], help="Quantization mode")
    parser.add_argument("--model", help="Path to .tflite model for inference")
    parser.add_argument("--test", help="Path to .wav file for inference test")
    parser.add_argument("--mic", action="store_true", help="Enable live microphone inference")
    parser.add_argument("--sr", type=int, default=16000, help="Sampling rate for inference")
    parser.add_argument("--win_sec", type=float, default=5, help="Microphone window size (seconds)")
    args = parser.parse_args()

    # Option 1: Convert model
    if args.export and args.out:
        convert_model(args.export, args.out, args.quant)

    # Option 2: Run inference on WAV
    elif args.model and args.test:
        infer_file(args.model, args.test, args.sr)

    # Option 3: Real-time inference with microphone
    elif args.model and args.mic:
        infer_mic(args.model, args.sr, args.win_sec)

    else:
        print("[ERROR] Please specify one mode: --export, --test, or --mic")
        parser.print_help()

# ---------------------------------------------------------
# Script execution
# ---------------------------------------------------------
if __name__ == "__main__":
    main()

