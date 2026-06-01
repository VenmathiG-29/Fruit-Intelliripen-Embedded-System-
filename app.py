from flask import Flask, render_template,render_template_string, request, jsonify
from ultralytics import YOLO
import threading
import cv2
import os
import uuid
import shutil
import json
import base64

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json
from datetime import datetime

app = Flask(__name__)

# Globals for live detection thread
detection_thread = None
detection_active = False

# Paths
UPLOAD_DIR = os.path.join("static", "uploads")
RESULTS_DIR = os.path.join("static", "results")
HISTORY_FILE = os.path.join("data", "history.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

# Initialize history file if missing
if not os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)


def load_history():
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_history(history):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)


def append_history(entry):
    history = load_history()
    history.append(entry)
    history = history[-1000:]
    save_history(history)


def compute_dashboard_stats():
    history = load_history()
    total = len(history)
    stats = {
        "total_entries": total,
        "waxed_count": 0,
        "non_waxed_count": 0,
        "confidence_series": [],
        "contamination_percentage": 0.0,
        "average_level": None,
        "last_results": history[-5:][::-1]
    }

    if total == 0:
        stats.update({
            "contamination_percentage": 0.0,
            "average_level": None
        })
        return stats

    contaminated = 0
    level_values = []
    for entry in history:
        ts = entry.get("timestamp")
        conf = entry.get("confidence") or 0.0
        stats["confidence_series"].append({"ts": ts, "confidence": conf})

        if entry.get("model_type") == "detection":
            cls = entry.get("predicted_class", "")
            if cls == "waxed":
                stats["waxed_count"] += 1
                level_values.append(1.0)
            elif cls == "non_waxed":
                stats["non_waxed_count"] += 1
                level_values.append(0.0)
                contaminated += 1
        else:
            cls = entry.get("predicted_class", "").lower()
            if cls == "rotten":
                contaminated += 1
                level_values.append(0.0)
            elif cls == "unripe":
                level_values.append(0.0)
            elif cls in ["ripe", "fresh"]:
                level_values.append(1.0)

    stats["contamination_percentage"] = round((contaminated / total) * 100, 2)
    stats["average_level"] = round(sum(level_values) / len(level_values), 3) if level_values else None

    return stats


# ===========================
# LIVE DETECTION THREAD
# ===========================
def run_detection():
    global detection_active
    try:
        model = YOLO('runs/detect/train7/weights/best.pt')
        print("Live Detection Model Loaded!")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Webcam not accessible.")
            detection_active = False
            return

        while detection_active:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated = results[0].plot()
            cv2.imshow("Apple Detection (Live) - press 'q' to close", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()

    except Exception as e:
        print(f"Detection error: {e}")
    finally:
        detection_active = False
        cv2.destroyAllWindows()


# ===========================
# ROUTES
# ===========================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/start_detection')
def start_detection():
    global detection_thread, detection_active
    if not detection_active:
        try:
            detection_active = True
            detection_thread = threading.Thread(target=run_detection, daemon=True)
            detection_thread.start()
            return jsonify({'status': 'started'})
        except Exception as e:
            detection_active = False
            return jsonify({'error': str(e)}), 500
    return jsonify({'status': 'already_running'})


@app.route('/stop_detection')
def stop_detection():
    global detection_active, detection_thread
    if detection_active:
        detection_active = False
        if detection_thread and detection_thread.is_alive():
            detection_thread.join(timeout=2)
        cv2.destroyAllWindows()
        return jsonify({'status': 'stopped'})
    return jsonify({'status': 'not_running'})


@app.route('/upload_image', methods=['POST'])
def upload_image():
    model_type = request.form.get('model_type', 'detection')

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        return jsonify({'error': 'Invalid file type'}), 400

    try:
        filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        upload_path = os.path.join(UPLOAD_DIR, filename)
        file.save(upload_path)

        entry = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat(),
            "model_type": model_type,
            "original_filename": file.filename,
            "confidence": None,
            "predicted_class": None,
            "annotated_image": None,
            "detections": []
        }

        if model_type == 'detection':
            model = YOLO('runs/detect/train7/weights/best.pt')
            results = model.predict(source=upload_path, save=True, conf=0.5)

            detect_root = 'runs/detect'
            predict_folders = sorted(
                [f for f in os.listdir(detect_root) if f.startswith("predict")],
                key=lambda x: os.path.getmtime(os.path.join(detect_root, x)),
                reverse=True
            )
            annotated_url = None
            if predict_folders:
                latest_folder = os.path.join(detect_root, predict_folders[0])
                candidate = os.path.join(latest_folder, filename)
                if os.path.exists(candidate):
                    dest = os.path.join(RESULTS_DIR, filename)
                    shutil.move(candidate, dest)
                    annotated_url = f'/static/results/{filename}'
                    entry['annotated_image'] = annotated_url

            detections = []
            for r in results:
                for box in r.boxes:
                    cls_idx = int(box.cls.item())
                    cls_label = 'non_waxed' if cls_idx == 0 else 'waxed'
                    conf = float(box.conf.item())
                    detections.append({"class": cls_label, "confidence": conf})
            entry['detections'] = detections

            if detections:
                best = max(detections, key=lambda d: d['confidence'])
                entry['predicted_class'] = best['class']
                entry['confidence'] = best['confidence']
            else:
                entry['predicted_class'] = None
                entry['confidence'] = 0.0

            append_history(entry)

            return jsonify({
                'status': 'success',
                'model_type': 'detection',
                'annotated_image': entry['annotated_image'],
                'detections': entry['detections'],
                'predicted_class': entry['predicted_class'],
                'confidence': entry['confidence']
            })

        elif model_type in ['ripe_unripe', 'fresh_rotten']:
            model_path = 'ripe_unripe_model.h5' if model_type == 'ripe_unripe' else 'fresh_rotten_model.h5'
            class_names = ['ripe', 'unripe'] if model_type == 'ripe_unripe' else ['fresh', 'rotten']

            if not os.path.exists(model_path):
                return jsonify({'error': f'Model {model_path} not found. Please train the model first.'}), 500

            model = load_model(model_path)
            img_obj = image.load_img(upload_path, target_size=(224, 224))
            img_array = image.img_to_array(img_obj)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            predictions = model.predict(img_array)
            predicted_class_idx = int(np.argmax(predictions[0]))
            predicted_class = class_names[predicted_class_idx]
            confidence = float(predictions[0][predicted_class_idx])

            entry['predicted_class'] = predicted_class
            entry['confidence'] = confidence

            dest = os.path.join(RESULTS_DIR, filename)
            shutil.copy2(upload_path, dest)
            entry['annotated_image'] = f'/static/results/{filename}'

            append_history(entry)

            return jsonify({
                'status': 'success',
                'model_type': model_type,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'result_image': entry['annotated_image']
            })

        else:
            return jsonify({'error': 'Invalid model type'}), 400

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/dashboard_data')
def dashboard_data():
    stats = compute_dashboard_stats()
    history = load_history()[-200:]
    return jsonify({"stats": stats, "history": history})


# ===========================
# CLEAR HISTORY API
# ===========================
@app.route('/clear_history', methods=['POST'])
def clear_history():
    try:
        save_history([])
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)})





# =====================================================
#              POWER SYSTEM ADDED BELOW
# =====================================================

sleep_mode = False

@app.route("/battery_status")
def battery_status():
    try:
        import psutil
        battery = psutil.sensors_battery()
        if battery:
            return jsonify({"battery": battery.percent})
        else:
            return jsonify({"battery": None})
    except Exception as e:
        return jsonify({"battery": None, "error": str(e)})


@app.route("/online_status")
def online_status():
    return jsonify({"status": "online"})


@app.route("/sleep", methods=["POST"])
def sleep():
    global sleep_mode
    sleep_mode = True
    return jsonify({"mode": "sleep"})


@app.route("/wake", methods=["POST"])
def wake():
    global sleep_mode
    sleep_mode = False
    return jsonify({"mode": "wake"})


# =====================================================
@app.route("/live_result")
def live_result():
    global latest_result
    return render_template("result.html", result=latest_result)


if __name__ == '__main__':
    app.run(debug=True)
