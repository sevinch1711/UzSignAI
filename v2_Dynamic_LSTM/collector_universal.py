import cv2
import numpy as np
import os
import csv
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# 1. YO'LLARNI SOZLASH
DATA_PATH = os.path.join('MP_Data') 
CSV_PATH = os.path.abspath(os.path.join('..', 'v1_static', 'uzbek_daktil_dataset.csv'))

# Ishora nomini so'rash
action = input("Yozmoqchi bo'lgan harakatli ishorangizni kiriting: ")
no_sequences = 30 
sequence_length = 30 

# Papkalarni yaratish
for sequence in range(no_sequences):
    os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

# 2. MEDIAPIPE MODULLARI
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)

print(f"Baza yig'ish boshlandi: {action}")

with hands_model as hands:
    for sequence in range(no_sequences):
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret: break
            
            frame = cv2.flip(frame, 1)
            rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_img)

            keypoints = np.zeros(21*3) 

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    coords = [[res.x, res.y, res.z] for res in hand_landmarks.landmark]
                    keypoints = np.array(coords).flatten()

                    if frame_num == 15:
                        with open(CSV_PATH, mode='a', newline='') as f:
                            csv_writer = csv.writer(f)
                            row = list(keypoints)
                            row.insert(0, action)
                            csv_writer.writerow(row)

            npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
            np.save(npy_path, keypoints)

            cv2.rectangle(frame, (0,0), (640, 45), (245, 117, 16), -1)
            cv2.putText(frame, f'Yigilmoqda: {action} | Video: {sequence}/30 | Kadr: {frame_num}', (15,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if frame_num == 0: 
                cv2.putText(frame, 'TAYYOR TURing!', (200,250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 4)
                cv2.imshow('Super Collector v2', frame)
                cv2.waitKey(1000)
            else: 
                cv2.imshow('Super Collector v2', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()