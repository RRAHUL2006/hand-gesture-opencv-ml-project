"""
Sign Language Interpreter (Live CV Translator)
Single-file pipeline with three modes: collect, train, run

Usage:
  python sign_language_interpreter.py --mode collect --label HELLO --samples 200
  python sign_language_interpreter.py --mode train --datafile collected_data.csv --modelfile model.joblib
  python sign_language_interpreter.py --mode run --modelfile model.joblib

Dependencies:
  pip install mediapipe opencv-python scikit-learn joblib pyttsx3 pandas numpy

Notes:
  - Collection saves each frame's normalized 21 hand landmarks as a flattened vector plus label to a CSV (default: collected_data.csv)
  - Train builds an SVM (RBF) on the collected CSV and outputs a joblib model
  - Run performs realtime inference and overlays landmarks + predicted text, and speaks the predicted label

Author: ChatGPT (example template). Customize and expand dataset + model for production.
"""

import argparse
import time
import os
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
import pyttsx3

# ----------------------- Utilities -----------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

HAND_LANDMARKS = 21


def extract_hand_landmarks(features_from_results):
    """Given Mediapipe results, return a flattened normalized landmark vector or None."""
    if not features_from_results or not features_from_results.multi_hand_landmarks:
        return None
    hand = features_from_results.multi_hand_landmarks[0]
    # Collect x,y,z for each landmark
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
    # Normalize: translate so wrist (0) is origin, then scale by max distance
    origin = pts[0].copy()
    pts -= origin
    max_val = np.max(np.abs(pts))
    if max_val > 0:
        pts /= max_val
    return pts.flatten()


# ----------------------- Modes -----------------------

def collect_mode(label, samples, output_csv):
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
        collected = 0
        rows = []
        print(f"Collecting {samples} samples for label: {label}")
        time.sleep(1.0)
        while collected < samples:
            ret, frame = cap.read()
            if not ret:
                print("Camera frame not retrieved. Exiting.")
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            lm_vector = extract_hand_landmarks(results)
            vis = frame.copy()
            if results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(vis, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            cv2.putText(vis, f"Label: {label}  Collected: {collected}/{samples}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow('Collect - Press q to quit', vis)

            key = cv2.waitKey(1) & 0xFF
            # Automatically save valid frames; also allow manual capture with space
            if lm_vector is not None:
                rows.append(np.concatenate([lm_vector, [label]]))
                collected += 1
                time.sleep(0.05)  # small delay to avoid near-duplicate frames

            if key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if len(rows) > 0:
            df = pd.DataFrame(rows)
            # header: 63 coords + label
            col_names = [f"x{i}" for i in range(HAND_LANDMARKS*3)] + ["label"]
            df.columns = col_names
            if os.path.exists(output_csv):
                df.to_csv(output_csv, mode='a', header=False, index=False)
            else:
                df.to_csv(output_csv, index=False)
            print(f"Saved {len(rows)} samples to {output_csv}")
        else:
            print("No samples collected.")


def train_mode(datafile, modelfile, test_size=0.2, random_state=42):
    print(f"Loading data from {datafile}...")
    df = pd.read_csv(datafile)
    # last column is label
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    # simple train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    # pipeline with scaler + SVM
    model = make_pipeline(StandardScaler(), SVC(probability=True, kernel='rbf'))
    print("Training SVM... (this may take a while depending on data size)")
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"Test accuracy: {acc*100:.2f}%")
    joblib.dump(model, modelfile)
    print(f"Saved model to {modelfile}")


def run_mode(modelfile, speak=True, speak_threshold=0.6):
    if not os.path.exists(modelfile):
        print(f"Model file not found: {modelfile}")
        return
    model = joblib.load(modelfile)
    engine = None
    if speak:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)

    cap = cv2.VideoCapture(0)
    last_prediction = None
    last_time_spoken = 0
    cooldown = 1.2  # seconds between spoken outputs

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
        print("Starting realtime sign interpreter. Press q to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            vis = frame.copy()
            lm_vector = extract_hand_landmarks(results)
            if results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(vis, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            label_text = "-"
            conf = 0.0
            if lm_vector is not None:
                probs = model.predict_proba([lm_vector])[0]
                idx = np.argmax(probs)
                pred = model.classes_[idx]
                conf = probs[idx]
                label_text = f"{pred} ({conf*100:.0f}%)"
                # speak if above threshold and cooldown passed
                if speak and conf >= speak_threshold:
                    now = time.time()
                    if pred != last_prediction or (now - last_time_spoken) > cooldown:
                        try:
                            engine.say(str(pred))
                            engine.runAndWait()
                        except Exception as e:
                            print("TTS error:", e)
                        last_time_spoken = now
                        last_prediction = pred

            cv2.putText(vis, f"Pred: {label_text}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
            cv2.imshow('Real-time Sign Interpreter', vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------- Entry Point -----------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sign Language Interpreter pipeline')
    parser.add_argument('--mode', type=str, required=True, choices=['collect', 'train', 'run'], help='Mode: collect / train / run')
    parser.add_argument('--label', type=str, help='Label for collection mode')
    parser.add_argument('--samples', type=int, default=200, help='Number of samples to collect')
    parser.add_argument('--output', type=str, default='collected_data.csv', help='CSV file for collected data')
    parser.add_argument('--datafile', type=str, default='collected_data.csv', help='CSV data for training')
    parser.add_argument('--modelfile', type=str, default='model.joblib', help='Model file (.joblib)')
    parser.add_argument('--speak', action='store_true', help='Enable text-to-speech in run mode')
    args = parser.parse_args()

    if args.mode == 'collect':
        if not args.label:
            print('Please provide --label when using collect mode')
        else:
            collect_mode(args.label, args.samples, args.output)
    elif args.mode == 'train':
        train_mode(args.datafile, args.modelfile)
    elif args.mode == 'run':
        run_mode(args.modelfile, speak=args.speak)
