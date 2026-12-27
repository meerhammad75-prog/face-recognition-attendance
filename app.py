"""Face Recognition Attendance — production Flask API.
Frontend: static site (Vercel). Database: Firebase Firestore.
Run locally:  gunicorn app:app --bind 0.0.0.0:5000
"""
import csv, io, json, os, threading, urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
PKT = ZoneInfo("Asia/Karachi")
from functools import wraps

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from werkzeug.utils import secure_filename

import firebase_admin
from firebase_admin import credentials, firestore

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")

# ---------------- Firebase ----------------
def init_firebase():
    if firebase_admin._apps:
        return
    raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
    if raw:
        cred = credentials.Certificate(json.loads(raw))
    elif os.path.exists("serviceAccountKey.json"):
        cred = credentials.Certificate("serviceAccountKey.json")
    else:
        raise RuntimeError(
            "Set FIREBASE_SERVICE_ACCOUNT_JSON env var or add serviceAccountKey.json")
    firebase_admin.initialize_app(cred)

init_firebase()
fs = firestore.client()
students_ref = fs.collection("students")
attendance_ref = fs.collection("attendance")

# ---------------- Models ----------------
MODELS = {
    "models/face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "models/face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
os.makedirs("models", exist_ok=True)
os.makedirs("uploads", exist_ok=True)
for path, url in MODELS.items():
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)

detector = cv2.FaceDetectorYN.create(
    "models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.9, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(
    "models/face_recognition_sface_2021dec.onnx", "")
lock = threading.Lock()

# ---------------- Helpers ----------------
@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = ALLOWED_ORIGINS
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Admin-Token"
    return resp

def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if ADMIN_TOKEN and request.headers.get("X-Admin-Token") != ADMIN_TOKEN:
            return jsonify(ok=False, message="Admin token required."), 401
        return fn(*args, **kwargs)
    return wrapper

def get_encoding(image):
    if image is None:
        return None
    with lock:
        h, w = image.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(image)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        aligned = recognizer.alignCrop(image, face)
        return recognizer.feature(aligned).flatten().astype(np.float32)

def uploaded_image():
    f = request.files.get("photo")
    if not f or not f.filename:
        return None
    if not f.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        return None
    path = os.path.join("uploads", secure_filename(f.filename))
    f.save(path)
    return cv2.imread(path)

def recognize(image):
    unknown = get_encoding(image)
    if unknown is None:
        return None, "No face detected. Try a clearer photo."
    best, best_score = None, -1.0
    for doc in students_ref.stream():
        s = doc.to_dict() | {"student_id": doc.id}
        known = np.array(s["face_encoding"], dtype=np.float32)
        score = recognizer.match(unknown.reshape(1, -1), known.reshape(1, -1),
                                 cv2.FaceRecognizerSF_FR_COSINE)
        if score > best_score:
            best, best_score = s, float(score)
    if best is not None and best_score >= 0.363:
        return best, f"Recognized {best['name']} (score {best_score:.2f})"
    return None, "Unknown person."

# ---------------- API ----------------
@app.route("/api/health")
def health():
    return jsonify(ok=True, message="Face Attendance API is running")

@app.route("/api/students")
def list_students():
    rows = [{"student_id": d.id, "name": d.to_dict().get("name", ""),
             "created_at": d.to_dict().get("created_at", "")}
            for d in students_ref.stream()]
    return jsonify(sorted(rows, key=lambda x: x["name"]))

@app.route("/api/attendance")
def list_attendance():
    rows = [d.to_dict() | {"id": d.id} for d in attendance_ref.stream()]
    return jsonify(sorted(rows, key=lambda x: (x["date"], x["time"]), reverse=True))

@app.route("/api/register", methods=["POST"])
@admin_required
def register():
    sid = request.form.get("student_id", "").strip()
    name = request.form.get("name", "").strip()
    if not sid or not name:
        return jsonify(ok=False, message="Student ID and name are required."), 400
    enc = get_encoding(uploaded_image())
    if enc is None:
        return jsonify(ok=False, message="No face detected. Try another photo."), 400
    if students_ref.document(sid).get().exists:
        return jsonify(ok=False, message="This student ID already exists."), 409
    for doc in students_ref.stream():
        known = np.array(doc.to_dict()["face_encoding"], dtype=np.float32)
        score = recognizer.match(enc.reshape(1, -1), known.reshape(1, -1),
                                 cv2.FaceRecognizerSF_FR_COSINE)
        if score >= 0.363:
            return jsonify(ok=False, message=(
                f"This face is already registered as "
                f"{doc.to_dict().get('name', '')} ({doc.id}). "
                f"Duplicate registration blocked.")), 409
    students_ref.document(sid).set({
        "name": name, "face_encoding": enc.tolist(),
        "created_at": datetime.now(PKT).strftime("%Y-%m-%d %H:%M:%S")})
    return jsonify(ok=True, message=f"Student {name} registered successfully!")

@app.route("/api/attend", methods=["POST"])
def attend():
    student, msg = recognize(uploaded_image())
    if student is None:
        return jsonify(ok=False, message=msg), 404
    now = datetime.now(PKT)
    doc_id = f"{student['student_id']}_{now:%Y-%m-%d}"
    if attendance_ref.document(doc_id).get().exists:
        msg += " Attendance already marked today."
    else:
        attendance_ref.document(doc_id).set({
            "student_id": student["student_id"], "name": student["name"],
            "date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M:%S")})
        msg += " Attendance marked!"
    return jsonify(ok=True, message=msg,
                   student={"student_id": student["student_id"], "name": student["name"]})

@app.route("/api/students/<student_id>/edit", methods=["POST"])
@admin_required
def edit_student(student_id):
    name = ((request.get_json(silent=True) or {}).get("name")
            or request.form.get("name", "")).strip()
    if not name:
        return jsonify(ok=False, message="Name cannot be empty."), 400
    students_ref.document(student_id).update({"name": name})
    return jsonify(ok=True, message="Student updated.")

@app.route("/api/students/<student_id>/delete", methods=["POST"])
@admin_required
def delete_student(student_id):
    for d in attendance_ref.where("student_id", "==", student_id).stream():
        d.reference.delete()
    students_ref.document(student_id).delete()
    return jsonify(ok=True, message="Student deleted.")

@app.route("/api/attendance/<record_id>/delete", methods=["POST"])
@admin_required
def delete_attendance(record_id):
    attendance_ref.document(record_id).delete()
    return jsonify(ok=True, message="Attendance record deleted.")

@app.route("/api/attendance/clear", methods=["POST"])
@admin_required
def clear_attendance():
    for d in attendance_ref.stream():
        d.reference.delete()
    return jsonify(ok=True, message="All attendance cleared.")

@app.route("/api/export.csv")
def export_csv():
    rows = sorted((d.to_dict()["date"], d.to_dict()["time"],
                   d.to_dict()["student_id"], d.to_dict()["name"])
                  for d in attendance_ref.stream())
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["date", "time", "student_id", "name"])
    w.writerows(rows)
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=attendance.csv"})

@app.errorhandler(413)
def too_large(_):
    return jsonify(ok=False, message="Photo too large (max 8 MB)."), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
