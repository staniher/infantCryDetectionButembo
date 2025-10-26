#!/usr/bin/env bash
# Exit on error
set -e

# -------- Environment variables for the Flask microservice --------
export MODEL_PATH=export/model_float16.tflite
export CALLMEBOT_PHONE="+24397XXXXXXX"
export CALLMEBOT_APIKEY="XXXXXXXX"
export SR=16000
export WIN_SEC=5
export THRESH=0.7
export EMA_ALPHA=0.8
export HYSTERESIS_K=3

# -------- Launch the Flask microservice --------
python -m src.infantcry.deploy.flask_service
