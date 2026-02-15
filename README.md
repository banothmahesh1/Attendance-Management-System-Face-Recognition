# Face Based Attendance Management System

A full-stack attendance management system that uses **face recognition** to automatically identify and mark student attendance in real time.

Built with **Python**, **OpenCV**, **Flask**, **Next.js**, and **MongoDB**.

[![Made with Python](http://ForTheBadge.com/images/badges/made-with-python.svg)](https://www.python.org/)

---

## Features

- **Face Recognition** — Real-time face detection and recognition using DeepFace (Facenet512) and MTCNN
- **Student Registration** — Register students with multi-angle face capture (front, left, right, up, down)
- **Live Attendance** — Start a session, point the camera, and attendance is marked automatically
- **Role-Based Access** — Separate dashboards for students and teachers
- **Attendance Records** — View, filter, and export attendance data as CSV
- **Demo Mode** — Test face recognition without creating a session

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Next.js 15, React 19, Tailwind CSS |
| Backend | Flask, Flask-CORS, Flask-Bcrypt |
| Face Recognition | DeepFace (Facenet512), MTCNN, OpenCV |
| Database | MongoDB |
| Auth | Email/password with bcrypt hashing |

---

## Project Structure

```
├── backend/                  # Flask API server
│   ├── app.py                # Main app with model manager
│   ├── recognition.py        # Face recognition logic
│   ├── auth/routes.py        # Signup, signin, logout
│   ├── student/              # Student registration, update, demo, attendance
│   └── teacher/              # Teacher attendance session management
├── frontend/                 # Next.js web app
│   └── app/
│       ├── page.tsx           # Landing page
│       ├── signin/            # Sign in page
│       ├── signup/            # Sign up page
│       ├── dashboard/         # Student dashboard
│       ├── student/           # Registration, update, demo, view attendance
│       └── teacher/           # Teacher dashboard, start session, update
├── TrainingImageLabel/        # Trained model output
├── haarcascade_frontalface_default.xml
└── requirements.txt
```

---

## Prerequisites

- **Python 3.10+**
- **Node.js 18+**
- **MongoDB** (Community Server running locally on port 27017)

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/banothmahesh1/Attendance-Management-System-Face-Recognition.git
cd Attendance-Management-System-Face-Recognition
```

### 2. Backend setup

```bash
cd backend
pip install -r requirements.txt
```

### 3. Frontend setup

```bash
cd frontend
npm install
```

### 4. Start MongoDB

Make sure MongoDB is running on `localhost:27017`. On Windows:

```bash
net start MongoDB
```

---

## Running the Application

### Start the backend (Flask)

```bash
cd backend
python app.py
```

The backend starts on **http://localhost:5000**. It loads MTCNN and Facenet512 models on startup (takes ~10 seconds).

### Start the frontend (Next.js)

```bash
cd frontend
npm run dev
```

The frontend starts on **http://localhost:3000**.

---

## How It Works

1. **Sign Up** — Create a student or teacher account
2. **Register Face** — Capture 5 face images from different angles (front, left, right, up, down)
3. **Create Session** (Teacher) — Set date, subject, department, year, and division
4. **Start Recognition** — The camera detects faces and matches them against registered students
5. **View Attendance** — Filter by date, subject, or student and export records

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/signup` | Register new user |
| POST | `/api/signin` | Sign in |
| POST | `/api/logout` | Logout |
| POST | `/api/register-student` | Register student with face images |
| GET | `/api/students` | List students |
| PUT | `/api/students/:id` | Update student |
| DELETE | `/api/students/:id` | Delete student |
| POST | `/api/attendance/create_session` | Create attendance session |
| POST | `/api/attendance/real-mark` | Mark attendance via face recognition |
| GET | `/api/attendance` | Get attendance records |
| GET | `/api/attendance/export` | Export attendance as CSV |
| POST | `/api/demo/recognize` | Demo face recognition |
| GET | `/health` | Server health check |

---

## License

This project is for educational purposes.

---

## Author

**Banoth Mahesh**

If you found this useful, give it a ⭐!
