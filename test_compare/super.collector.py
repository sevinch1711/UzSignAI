import cv2
import numpy as np
import os
import mediapipe as mp
import csv

# 1. Sozlamalar
DATA_PATH = os.path.join('MP_Data') # LSTM uchun
CSV_PATH = os.path.join('..', 'v1_static', 'uzbek_daktil_dataset.csv') # Static uchun

action = input("Yozilayotgan ishora nomini kiriting: ")
no_sequences = 30 # Har bir ishora uchun 30 ta video
sequence_length = 30 # Har bir video 30 kadr

# Papkalarni yaratish (LSTM uchun)
for sequence in range(no_sequences):
    os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

# 2. MediaPipe va Kamera
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with hands as hand_model:
    for sequence in range(no_sequences):
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hand_model.process(rgb_img)

            keypoints = np.zeros(21*3) # Bo'sh koordinatalar

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Nuqtalarni yig'ish
                    coords = [[res.x, res.y, res.z] for res in hand_landmarks.landmark]
                    keypoints = np.array(coords).flatten()

                    # --- STATIC MODEL UCHUN (CSV ga yozish) ---
                    # Faqat har bir videoning o'rtasidagi kadrni CSVga ham qo'shib ketamiz
                    if frame_num == 15: 
                        with open(CSV_PATH, mode='a', newline='') as f:
                            csv_writer = csv.writer(f)
                            row = list(keypoints)
                            row.insert(0, action)
                            csv_writer.writerow(row)

            # --- DYNAMIC MODEL UCHUN (NPY ga yozish) ---
            npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
            np.save(npy_path, keypoints)

            # Interfeys
            cv2.rectangle(frame, (0,0), (640, 40), (245, 117, 16), -1)
            cv2.putText(frame, f'ISHORA: {action} | VIDEO: {sequence} | KADR: {frame_num}', (15,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if frame_num == 0: 
                cv2.putText(frame, 'TAYYORLANING...', (200,250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 4)
                cv2.imshow('Super Collector', frame)
                cv2.waitKey(1000)
            else: 
                cv2.imshow('Super Collector', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
print(f"Bajarildi! {action} bazasi ikkala model uchun ham tayyor.")