import cv2
import pyttsx3
from ultralytics import YOLO
import time
# detect the object and alert using voice
# -----------------------------
# Initialize Text-to-Speech
# -----------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 160)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("yolov8s.pt")   # Better than nano

print("Model Classes Loaded:", len(model.names))

# -----------------------------
# Danger Scores
# -----------------------------
danger_scores = {
    "car": 9,
    "bus": 9,
    "truck": 9,
    "motorcycle": 8,
    "bicycle": 6,
    "person": 4,
    "chair": 2
}

# -----------------------------
# Connect to USB Camera
# -----------------------------
cap = cv2.VideoCapture(2)   # Try 0,1,2 if needed

if not cap.isOpened():
    print("❌ Error: Could not open USB camera")
    exit()

print("✅ USB Camera connected successfully")

last_spoken = 0
speech_delay = 1

# -----------------------------

# Main Loop
# -----------------------------
while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Failed to grab frame")
        break

    # Run YOLO detection
    results = model(frame, conf=0.2, imgsz=640) #threshold

    highest_score = 0
    danger_object = ""

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
 
            if label in danger_scores:
                score = danger_scores[label]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)

                # Increase score if object is large (closer)
                if area > 50000:
                    score += 2

                if score > highest_score:
                    highest_score = score
                    danger_object = label

    current_time = time.time()

    # Voice Alert
    if highest_score > 5 and (current_time - last_spoken > speech_delay):
        print("⚠ Danger:", danger_object)
        speak(f"Warning. {danger_object} ahead")
        last_spoken = current_time

    # Show detection
    annotated_frame = results[0].plot()
    cv2.imshow("AI Assistive System - USB Camera", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()