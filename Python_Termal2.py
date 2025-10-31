import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # suprime warnings TensorFlow

import cv2
from ultralytics import YOLO
import mediapipe as mp
import numpy as np

# ================== CONFIGURAÇÃO ==================
USAR_WEBCAM = True
CAMERA_ID = 0
IMAGEM_PATH = "foto.jpg"

# Limites aproximados
ALTURA_ADULTO_MIN = 120  # pixels da bounding box
ROSTO_ADULTO_MIN = 50    # pixels de altura do rosto
# ==================================================

# YOLOv8
model = YOLO("yolov8n.pt")

# MediaPipe Face Detection
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# Cria barra estilo termal
def criar_barra_escala(altura, largura=50):
    gradient = np.linspace(255, 0, altura).astype(np.uint8)
    gradient = np.repeat(gradient[:, np.newaxis], largura, axis=1)
    barra = cv2.applyColorMap(gradient, cv2.COLORMAP_HOT)
    return barra

def classificar_pessoa(box, face_height):
    x1, y1, x2, y2 = map(int, box)
    box_height = y2 - y1
    # Híbrido: adulto se bounding box ou rosto grande
    if box_height >= ALTURA_ADULTO_MIN or face_height >= ROSTO_ADULTO_MIN:
        return "Adulto", (0, 0, 255)
    else:
        return "Criança", (0, 255, 0)

def process_frame(frame):
    results = model(frame)[0]
    adultos = 0
    criancas = 0

    # Barra termal
    barra = criar_barra_escala(frame.shape[0])

    for r in results.boxes:
        cls = int(r.cls[0])
        if cls != 0:
            continue

        box = r.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, box)
        person_crop = frame[y1:y2, x1:x2]

        # Detecta rosto
        face_height = 0
        face_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        faces = face_detector.process(face_rgb)

        if faces.detections:
            for det in faces.detections:
                bboxC = det.location_data.relative_bounding_box
                h = int(bboxC.height * (y2 - y1))
                if h > face_height:
                    face_height = h

        label, color = classificar_pessoa(box, face_height)
        if label == "Adulto":
            adultos += 1
        else:
            criancas += 1

        # Desenha retângulo e label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Marca no mapa termal (simula “calor”)
        cv2.circle(barra, (25, (y1+y2)//2), (y2-y1)//2, (0,0,255) if label=="Adulto" else (0,255,0), -1)

    # Junta frame + barra
    combined = cv2.hconcat([frame, barra])

    # Contagem total
    cv2.putText(combined, f"Adultos: {adultos}  Crianças: {criancas}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    return combined

# ================== EXECUÇÃO ==================
if USAR_WEBCAM:
    cap = cv2.VideoCapture(CAMERA_ID)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = process_frame(frame)
        cv2.imshow("Contagem Adultos/Crianças - Termal Híbrido", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
else:
    frame = cv2.imread(IMAGEM_PATH)
    frame = process_frame(frame)
    cv2.imshow("Contagem Adultos/Crianças - Termal Híbrido", frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()
