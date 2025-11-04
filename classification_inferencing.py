# -*- coding: utf-8 -*-
"""
Entry-point for ONNX model inference inside Docker.
It loads model.onnx, runs inference on test_input/test_meta_data.csv,
and prints the final metrics JSON for orchestration tools.
"""

import os
import json
import librosa
import pandas as pd
import onnx
import onnxruntime as ort
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from utils_test import get_feature_img  # Ensure this file is copied into Docker

# ==========================================================
#                CONFIGURATION
# ==========================================================
SAMPLING_RATE = 4000
DURATION = 10  # seconds
WINDOW_LENGTH = SAMPLING_RATE * DURATION

TEST_DATA_PATH = "/test_input/test_meta_data.csv"   
OUTPUT_FOLDER = "/output"
MODEL_PATH = "model.onnx"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==========================================================
#                LOAD MODEL
# ==========================================================
onnx_model = onnx.load(MODEL_PATH)
onnx.checker.check_model(onnx_model)
ort_session = ort.InferenceSession(MODEL_PATH)
input_name = ort_session.get_inputs()[0].name

# ==========================================================
#                LOAD TEST DATA
# ==========================================================
df = pd.read_csv(TEST_DATA_PATH)
print("Classes count", df['label'].value_counts())

y_true, y_pred, scores = [], [], []
results_dict = {"audio_name": [], "prob_score": [], "ground_truth": [], "predicted": []}

# ==========================================================
#                INFERENCE LOOP
# ==========================================================
for _, row in df.iterrows():
    audio_name = row.iloc[0]
    audio_path = row.iloc[1]
    label = row.iloc[3]

    audio, sr = librosa.load(audio_path, sr=SAMPLING_RATE)
    input_data = get_feature_img(audio, sr).astype(np.float32)

    outputs = ort_session.run(None, {input_name: input_data})
    probs = outputs[0]

    y_pred_chunks = np.argmax(probs, axis=1)
    y_pred_audio = np.bincount(y_pred_chunks, minlength=3).argmax()
    avg_scores = np.mean(probs, axis=0)

    y_true.append(label)
    y_pred.append(y_pred_audio)
    scores.append(avg_scores)

    results_dict["audio_name"].append(audio_name)
    results_dict["prob_score"].append(avg_scores.tolist())
    results_dict["ground_truth"].append(label)
    results_dict["predicted"].append(y_pred_audio)

# ==========================================================
#                METRICS COMPUTATION
# ==========================================================
scores = np.array(scores)

metrics = {
    "accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
    "precision": round(precision_score(y_true, y_pred, average="macro"), 4),
    "recall": round(recall_score(y_true, y_pred, average="macro"), 4),
    "f1_score": round(f1_score(y_true, y_pred, average="macro"), 4),
}

try:
    metrics["roc_auc"] = round(roc_auc_score(y_true, scores, multi_class="ovr"), 4)
except Exception:
    metrics["roc_auc"] = None  # Handle single-class or degenerate cases

# ==========================================================
#                SAVE RESULTS
# ==========================================================

with pd.ExcelWriter(os.path.join(OUTPUT_FOLDER, "test_results.xlsx")) as writer:
    pd.DataFrame(results_dict).to_excel(writer, sheet_name="Predictions", index=False)
    pd.DataFrame([metrics]).to_excel(writer, sheet_name="Metrics", index=False)

# ==========================================================
#   Printing the metrics in JSON format for Orchestration
# ==========================================================
print("✅ Inference complete. Metrics:")
print(json.dumps(metrics, indent=4))

# metrics_path = os.path.join(OUTPUT_FOLDER, "metrics.json")
# with open(metrics_path, "w") as f:
#     json.dump(metrics, f, indent=4)




