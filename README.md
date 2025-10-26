# UAC-Butembo Infant Cry Detection — End‑to‑End Project

This project implements a **complete, reproducible pipeline** for infant cry detection* 

Dataset: https://www.kaggle.com/datasets/staniherstaniher/uac-butembo-infant-cry


Default segment length detected from manuscript: **0.8 seconds**. Change in `config.yaml` if needed.

## Quickstart

```bash
# 1) Create and activate env (Python 3.10+ recommended)
python -m venv .venv && source .venv/bin/activate

# 2) Install deps (CPU)
pip install -r requirements.txt

# 3) Authenticate Kaggle (ensure kaggle.json is in ~/.kaggle/)
python -m src.infantcry.data.download_kaggle --owner staniherstaniher --dataset uac-butembo-infant-cry --out data/raw

# 4) Prepare data (validate, segment 0.8s, split)
python -m src.infantcry.data.prepare --raw_dir data/raw --out_dir data/processed

# 5) Extract YAMNet embeddings
python -m src.infantcry.features.yamnet_embed --in_dir data/processed --out data/features/yamnet.parquet

# 6) Train classifier
python -m src.infantcry.train_yamnet_classifier --features data/features/yamnet.parquet --out checkpoints

# 7) Evaluate
python -m src.infantcry.evaluate --ckpt checkpoints/best.keras --features data/features/yamnet.parquet --report_dir reports

# 8) Export to TFLite
python -m src.infantcry.convert_to_tflite --ckpt checkpoints/best.keras --out_dir export

# 9) Raspberry Pi realtime inference (copy export/*.tflite + labels.txt to the Pi)
python -m src.infantcry.raspberrypi.mic_infer_tflite --model export/model_int8.tflite --labels export/labels.txt
```

## Project Structure

```
infantCryDetectionButembo/
├── data/
│   ├── raw/               # Kaggle download (UAC-Butembo Infant Cry)
│   ├── processed/         # cry/non_cry audio segments
│   └── features/          # YAMNet embeddings, handcrafted features
│
├── src/
│   └── infantcry/
│       ├── data/
│       │   ├── download_kaggle.py   # fetch dataset from Kaggle
│       │   └── prepare.py           # preprocess + augment audio
│       │
│       ├── features/
│       │   ├── yamnet_embed.py      # mean 1024-D embeddings
│       │   ├── yamnet_frames.py     # frame-wise (Nx32x1024)
│       │   └── handcrafted.py       # MFCC/ZCR/spectral features
│       │
│       ├── trainers/
│       │   ├── mlp.py               # train MLP
│       │   ├── cnn_yamnet.py        # train CNN
│       │   └── rf_handcrafted.py    # train Random Forest
│       │
│       ├── models/
│       │   └── keras_head.py        # model heads (Dense/Conv1D)
│       │
│       ├── deploy/
│       │   ├── tflite_infer.py      # export + TFLite inference
│       │   └── flask_service.py     # realtime service (WhatsApp)
│       │
│       └── utils/
│           ├── ema_hysteresis.py    # smoothing utilities
│           └── evaluate.py          # metrics + visualizations
│
├── tests/
│   ├── test_features.py             # verify embedding & handcrafted extraction
│   ├── test_models.py               # ensure MLP/CNN compile & forward pass
│   ├── test_utils.py                # test EMA/hysteresis & evaluation helpers
│   └── conftest.py                  # (pytest fixtures)
│
├── scripts/
│   ├── train_all.sh                 # bash script: train MLP, CNN, RF sequentially
│   ├── export_tflite.sh             # export Keras → TFLite (float16)
│   ├── evaluate_all.sh              # compute reports & metrics
│   └── run_flask.sh                 # launch Flask microservice on Raspberry Pi
│
├── requirements.txt
└── README.md


```

## Raspberry Pi

- Recommended: **Raspberry Pi 4** with 64‑bit OS. Install `tflite_runtime`, `numpy`, and `sounddevice` or use `arecord` for capture.
- Latency/throughput is reported on device; adjust `--chunk_ms` and `--overlap`.

## License

CC BY-NC-SA 4.0
