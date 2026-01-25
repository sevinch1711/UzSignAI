import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. MODELLAR VA MEDIAPIPE SOZLAMALARI
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.5
)

# O'qitilgan modelni yuklaymiz (Fayl nomi to'g'riligiga ishonch hosil qiling)
model = load_model('action_model.h5')

# Harflar ro'yxati (Papka nomlarini alifbo tartibida olish juda muhim)
DATA_PATH = 'MP_Data'
actions = np.array(sorted([res for res in os.listdir(DATA_PATH)]))

# 2. O'ZGARUVCHILAR
sequence = []     # Oxirgi 30 ta kadrni saqlash uchun
sentence = []     # Aniqlangan harflar ketma-ketligi
threshold = 0.1   # 10% ishonch bo'lsa ham ekranga chiqaradi

cap = cv2.VideoCapture(0)

print("--- UzSignAI: Jonli tarjima boshlandi ---")
print(f"Tanilayotgan harflar: {actions}")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Tasvirni tayyorlash
    frame = cv2.flip(frame, 1) # Ko'zgu effekti
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_model.process(rgb_img)

    # Qo'l nuqtalarini olish (21 ta nuqta * 3 koordinata = 63)
    keypoints = np.zeros(63) 
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            coords = [[res.x, res.y, res.z] for res in hand_landmarks.landmark]
            keypoints = np.array(coords).flatten()

    # Kadrni xotiraga (sequence) qo'shish
    sequence.append(keypoints)
    sequence = sequence[-30:] # Faqat oxirgi 30 kadrni ushlab turamiz

    # BASHORAT (PREDICTION)
    if len(sequence) == 30:
        # Modelga 30 ta kadrni beramiz
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        max_prob_index = np.argmax(res)
        confidence = res[max_prob_index]
        predicted_action = actions[max_prob_index]

        # Terminalda modelning "fikrini" kuzatamiz
        print(f"Bashorat: {predicted_action} | Ishonch: {confidence:.2f}")

        # EKRANGA CHIQARISH SHARTI
        if confidence > threshold:
            if len(sentence) > 0:
                # Faqat yangi harf bo'lsa ro'yxatga qo'shamiz
                if predicted_action != sentence[-1]:
                    sentence.append(predicted_action)
            else:
                sentence.append(predicted_action)

        # Ekranda faqat oxirgi 5 ta harf tursin
        if len(sentence) > 5:
            sentence = sentence[-5:]

    # 3. INTERFEYS (EKRANGA YOZISH)
    # Tepada qora fon
    cv2.rectangle(frame, (0,0), (640, 50), (30, 30, 30), -1)
    
    # Harflarni yozish
    cv2.putText(frame, ' '.join(sentence), (15, 35), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Hozirgi ishonch darajasi (Ekranning o'ng tepasida)
    if len(sequence) == 30:
        cv2.putText(frame, f"Conf: {confidence:.2f}", (500, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # Natijani ko'rsatish
    cv2.imshow('UzSignAI - Jonli Tarjima', frame)

    # 'q' tugmasi bilan chiqish
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()