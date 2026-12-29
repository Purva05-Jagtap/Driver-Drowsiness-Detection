import winsound
import cv2
import threading
from utils import eye_aspect_ratio

# Thresholds (Haar Cascades are less precise, so we adjust these)
EYE_AR_THRESH = 0.30 
EYE_AR_CONSEC_FRAMES = 15
COUNTER = 0
ALARM_ON = False

def sound_alarm():
    try:
        winsound.PlaySound("alarm.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
       winsound.Beep(2500, 1000)

def start_detection():
    global COUNTER, ALARM_ON

    # Load built-in OpenCV detectors
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    cap = cv2.VideoCapture(0)

    print("--- System Active (Pure OpenCV Mode). Press 'q' to quit. ---")

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # Detect eyes within the face area
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            # If two eyes are detected, we can estimate drowsiness
            if len(eyes) < 2:
                COUNTER += 1
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    if not ALARM_ON:
                        ALARM_ON = True
                        threading.Thread(target=sound_alarm, daemon=True).start()
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                COUNTER = 0
                ALARM_ON = False

        cv2.imshow("Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()