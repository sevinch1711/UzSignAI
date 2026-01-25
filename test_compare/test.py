import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Ortiqcha TensorFlow yozuvlarini o'chirish

import cv2
import numpy as np
import mediapipe as mp
import pickle
from tensorflow.keras.models import load_model

# Qolgan kod o'zgarishsiz qoladi...

# 1. MODELLAR VA PATHLAR (../ orqali bir pog'ona yuqoriga chiqish)
# Terminalda UzSignAI/test_compare ichida turganingiz uchun pathlarni to'g'riladik
STATIC_MODEL_PATH = '../v1_static/uz_sign_model.pkl'
DYNAMIC_MODEL_PATH = '../v2_Dynamic_LSTM/action_model.h5'
DATA_PATH = '../v2_Dynamic_LSTM/MP_Data'

# Modellarni yuklash
print("Modellar yuklanmoqda...")
try:
    model_dynamic = load_model(DYNAMIC_MODEL_PATH)
    with open(STATIC_MODEL_PATH, 'rb') as f:
        model_static = pickle.load(f)
    print("Barcha modellar muvaffaqiyatli yuklandi!")
except Exception as e:
    print(f"Xatolik yuz berdi: {e}")
    exit()

# Harflar ro'yxatini olish
actions = np.array(sorted([res for res in os.listdir(DATA_PATH)]))

# 2. MEDIAPIPE SOZLAMALARI
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    static_image_mode=False, # Tezlik uchun
    max_num_hands=1, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

# 3. O'ZGARUVCHILAR
sequence = []
threshold_dynamic = 0.25  # LSTM ishonch darajasi (min 25%)
final_label = "Kutilmoqda..."
prob_display = 0.0

cap = cv2.VideoCapture(0)
# Kamera kadr tezligini oshirish
cap.set(cv2.CAP_PROP_FPS, 30)

print("--- Tezkor Gibrid Tizim Ishga Tushdi (Chiqish uchun 'q' ni bosing) ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_model.process(rgb_img)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # 21 ta nuqta koordinatalarini yig'ish (63 ta qiymat)
            coords = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
            
            # LSTM uchun sequence yig'ish
            sequence.append(coords)
            sequence = sequence[-30:] 

            # --- MANTIQIY TEKSHIRUV ---
            if len(sequence) == 30:
                # 1. Avval Dynamic (LSTM) modeldan so'raymiz
                res_dynamic = model_dynamic.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                dynamic_prob = res_dynamic[np.argmax(res_dynamic)]
                
                if dynamic_prob > threshold_dynamic:
                    # LSTM ishonchi yetarli bo'lsa
                    final_label = actions[np.argmax(res_dynamic)]
                    prob_display = dynamic_prob
                else:
                    # LSTM ikkilansa, darhol Static modelga o'tamiz
                    static_res = model_static.predict([coords])
                    final_label = f"S: {static_res[0]}"
                    prob_display = 1.0 
            else:
                # 30 ta kadr to'lmaguncha Static model ishlayveradi (Kutib o'tirmaymiz)
                static_res = model_static.predict([coords])
                final_label = f"Kutilmoqda... {static_res[0]}"
                prob_display = 0.5
    else:
        # Qo'l ko'rinmasa
        sequence = []
        final_label = "Qo'lni ko'rsating"
        prob_display = 0.0

    # --- EKRANGA CHIQARISH ---
    # Tepada qora fon
    cv2.rectangle(frame, (0,0), (640, 55), (30, 30, 30), -1)
    
    # Natijani chiqarish
    display_text = f"{final_label} | Conf: {prob_display:.2f}"
    cv2.putText(frame, display_text, (15, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

    # Natijani ko'rsatish
    cv2.imshow('UzSignAI - Fast Gibrid Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()