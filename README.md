---
title: Face Recognition Attendance API
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Face Recognition Attendance System

Full-stack face-recognition attendance: static frontend on Vercel,
Flask API on Render, Firebase Firestore database, OpenCV YuNet + SFace.

## Architecture
- Frontend: https://face-attendance-hm-aa30.vercel.app (static HTML/JS)
- Backend: Flask + gunicorn (this repo), deployed on Render
- Database: Firebase Firestore (students, attendance)
- Face recognition: OpenCV YuNet detector + SFace recognizer

## Deploy backend on Render
1. Push this repo to GitHub.
2. Render.com > New > Web Service > connect the repo.
3. Build: `pip install -r requirements.txt`
   Start: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
4. Environment variables:
   - `FIREBASE_SERVICE_ACCOUNT_JSON` = full contents of serviceAccountKey.json (one line)
   - `ADMIN_TOKEN` = a long random secret (protects register/edit/delete)
   - `ALLOWED_ORIGINS` = https://face-attendance-hm-aa30.vercel.app
5. Deploy, then check `https://YOUR-APP.onrender.com/api/health`

## Firebase setup
1. console.firebase.google.com > create project
2. Firestore Database > create (production mode)
3. Project settings > Service accounts > Generate new private key

## API
- GET  /api/health
- GET  /api/students
- GET  /api/attendance
- POST /api/register            (admin) form: student_id, name, photo
- POST /api/attend              form: photo
- POST /api/students/<id>/edit  (admin) JSON: {"name": "..."}
- POST /api/students/<id>/delete (admin)
- POST /api/attendance/<id>/delete (admin)
- POST /api/attendance/clear    (admin)
- GET  /api/export.csv

Admin requests need header: `X-Admin-Token: <ADMIN_TOKEN>`

## Local run
pip install -r requirements.txt
# place serviceAccountKey.json next to app.py (never commit it)
python app.py
