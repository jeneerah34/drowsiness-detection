import cv2
import mediapipe as mp
import numpy as np
import time
from flask import Flask, render_template, Response
import threading
import winsound

app = Flask(__name__)

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Eye landmarks
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def euclidean_distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))

def eye_aspect_ratio(eye_points, landmarks, frame_w, frame_h):
    # Get coordinates
    coords = []
    for point in eye_points:
        landmark = landmarks[point]
        coords.append((int(landmark.x * frame_w), int(landmark.y * frame_h)))
    
    # Calculate Euclidean distances
    A = euclidean_distance(coords[1], coords[5])
    B = euclidean_distance(coords[2], coords[4])
    C = euclidean_distance(coords[0], coords[3])
    
    # EAR
    ear = (A + B) / (2.0 * C)
    return ear

EAR_THRESHOLD = 0.20 # adjusted for better reliability
DROWSY_TIME = 2.0  # seconds
alarm_on = False
is_drowsy = False
current_ear = 0.0

def play_alarm():
    global alarm_on
    while alarm_on:
        winsound.Beep(1000, 500)

def generate_frames():
    global alarm_on, is_drowsy, current_ear
    camera = cv2.VideoCapture(0)
    
    start_time = None
    drowsy = False
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        frame_h, frame_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_ear = eye_aspect_ratio(LEFT_EYE, face_landmarks.landmark, frame_w, frame_h)
                right_ear = eye_aspect_ratio(RIGHT_EYE, face_landmarks.landmark, frame_w, frame_h)
                
                ear = (left_ear + right_ear) / 2.0
                current_ear = round(ear, 2)
                
                # Check drowsiness
                if ear < EAR_THRESHOLD:
                    if start_time is None:
                        start_time = time.time()
                    else:
                        elapsed = time.time() - start_time
                        if elapsed >= DROWSY_TIME:
                            drowsy = True
                            is_drowsy = True
                            if not alarm_on:
                                alarm_on = True
                                t = threading.Thread(target=play_alarm)
                                t.daemon = True
                                t.start()
                else:
                    start_time = None
                    drowsy = False
                    is_drowsy = False
                    alarm_on = False
                
                # Draw eye outlines
                for eye in [LEFT_EYE, RIGHT_EYE]:
                    pts = []
                    for point in eye:
                        lm = face_landmarks.landmark[point]
                        pts.append((int(lm.x * frame_w), int(lm.y * frame_h)))
                    cv2.polylines(frame, [np.array(pts)], True, (0, 255, 0), 1)
                
                # Display Text
                cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                
                if drowsy:
                    cv2.putText(frame, "DROWSINESS DETECTED!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                else:
                    cv2.putText(frame, "AWAKE", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    
        # Encode frame for web stream
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    return {
        "drowsy": is_drowsy,
        "ear": current_ear
    }

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True, threaded=True, port=5000)
