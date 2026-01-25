import cv2
import mediapipe as mp
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

# 1. Miya (Model) ni yuklaymiz
with open('uz_sign_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. MediaPipe sozlamalari
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print("Jonli tarjima boshlandi! To'xtatish uchun 'ESC' ni bosing.")

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Koordinatalarni yig'ish
            coords = []
            for lm in hand_lms.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            
            # Model orqali bashorat qilish
            prediction = model.predict([coords])
            char = prediction[0]

            # Ekranga harfni chiroyli qilib yozish
            cv2.putText(img, f"Harf: {char}", (50, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    cv2.imshow("UzSignAI - Real Time Translator", img)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()