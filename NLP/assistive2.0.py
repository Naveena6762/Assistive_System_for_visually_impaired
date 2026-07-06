import cv2
import pytesseract
import spacy
import pyttsx3
import re
import time
import threading
from ultralytics import YOLO

# -------------------------------------------------
# IMPORTANT: Set Tesseract Path (Windows Only)
# -------------------------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------------------------------------------------
# Initialize NLP Model
# -------------------------------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------------------------------
# Initialize Text to Speech (SHARED)
# -------------------------------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 160)

def speak(text):
    """Threaded speech to avoid blocking"""
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

# -------------------------------------------------
# Warning Keywords (OCR)
# -------------------------------------------------
warning_keywords = [
    "danger", "warning", "stop", "caution",
    "fire", "exit", "emergency", "high voltage",
    "no entry", "restricted", "hazard"
]

# -------------------------------------------------
# Danger Scores (Object Detection)
# -------------------------------------------------
danger_scores = {
    "car": 9, "bus": 9, "truck": 9, "motorcycle": 8,
    "bicycle": 6, "person": 4, "chair": 2
}

# -------------------------------------------------
# Text Extraction (OCR)
# -------------------------------------------------
def extract_text(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    text = pytesseract.image_to_string(gray)
    return text

def clean_text(text):
    text = re.sub(r"http\S+", "", text)       # remove URLs
    text = re.sub(r"\d+", "", text)           # remove numbers
    text = re.sub(r"[^\w\s]", "", text)       # remove symbols
    return text.strip()

def detect_warning(text):
    doc = nlp(text.lower())
    for token in doc:
        if token.text in warning_keywords:
            return True, token.text
    return False, None

def classify_text(text):
    is_warning, word = detect_warning(text)
    if is_warning:
        return "HIGH", word
    if len(text.split()) > 6:
        return "MEDIUM", None
    return "LOW", None

# -------------------------------------------------
# Initialize Models & Camera
# -------------------------------------------------
model = YOLO("yolov8s.pt")
cap = cv2.VideoCapture(0)  # Use camera 0 (adjust if needed)

if not cap.isOpened():
    print("Camera error")
    exit()

# -------------------------------------------------
# Speech Control (SHARED - SPEAKS EVERY DETECTION)
# -------------------------------------------------
last_ocr_spoken = 0
last_obj_spoken = 0
ocr_speech_delay = 3.0   # OCR warnings every 3 seconds
obj_speech_delay = 1.5   # Object dangers every 1.5 seconds

print("🚨 INTEGRATED AI ASSISTIVE SYSTEM STARTED 🚨")
print("Press 'q' to quit")

# -------------------------------------------------
# MAIN LOOP
# -------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    current_time = time.time()
    
    # -----------------------------
    # 1. OCR Detection
    # -----------------------------
    text = extract_text(frame)
    cleaned = clean_text(text)
    
    ocr_danger = False
    ocr_message = ""
    
    if cleaned:
        level, keyword = classify_text(cleaned)
        print(f"\n📄 OCR Text: {cleaned}")
        print(f"📊 OCR Level: {level}")
        
        if level == "HIGH" and (current_time - last_ocr_spoken > ocr_speech_delay):
            ocr_danger = True
            ocr_message = f"Warning sign: {keyword}"
            speak(ocr_message)
            last_ocr_spoken = current_time
            print(f"🗣️  SPEAKING (OCR): {ocr_message}")

    # -----------------------------
    # 2. Object Detection
    # -----------------------------
    results = model(frame, conf=0.2, imgsz=640)
    boxes = results[0].boxes
    
    highest_score = 0
    danger_object = ""
    
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            
            if label in danger_scores:
                score = danger_scores[label]
                
                # Area-based danger boost
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                
                if area > 50000:  # Large object nearby
                    score += 3
                elif area > 20000:
                    score += 1
                
                if score > highest_score:
                    highest_score = score
                    danger_object = label

    obj_danger = highest_score >= 8
    if obj_danger and (current_time - last_obj_spoken > obj_speech_delay):
        obj_message = f"Danger! {danger_object} ahead"
        speak(obj_message)
        last_obj_spoken = current_time
        print(f"🗣️  SPEAKING (OBJ): {obj_message}")
        print(f"🚗 Object Danger Score: {highest_score}")

    # -----------------------------
    # 3. Display Results
    # -----------------------------
    annotated_frame = results[0].plot()
    
    # Add OCR info overlay
    cv2.putText(annotated_frame, f"OCR: {cleaned[:30]}...", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Obj Danger: {danger_object} ({highest_score})", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    if ocr_danger:
        cv2.putText(annotated_frame, "🚨 OCR WARNING!", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if obj_danger:
        cv2.putText(annotated_frame, "🚨 OBJECT DANGER!", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("🚨 INTEGRATED AI ASSISTIVE SYSTEM 🚨", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("System stopped.")