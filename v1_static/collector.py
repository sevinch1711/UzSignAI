import cv2
import mediapipe as mp
import pandas as pd
import os

print(mp.__file__) # Bu mediapipe qayerdan yuklanayotganini ko'rsatadi
# MediaPipe qo'lni aniqlash qismini sozlaymiz
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
all_data = []

print("--- KO'RSATMA ---")
print("1. Kameraga qo'lingizni ko'rsating.")
print("2. Kerakli harfni klaviaturada bosing (masalan 'A').")
print("3. To'xtatish uchun 'ESC' tugmasini bosing.")

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1) # Ko'zgu effekti
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            # Qo'l nuqtalarini ekranda chizamiz
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Klaviaturadan harfni o'qiymiz
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27: # ESC bosilsa
                break
            elif key != 255: # Agar biror harf bosilsa (masalan A, B, V)
                char = chr(key).upper()
                row = []
                for lm in hand_lms.landmark:
                    # Har bir nuqtaning X, Y, Z koordinatasini yig'amiz
                    row.extend([lm.x, lm.y, lm.z])
                
                row.append(char) # Oxiriga harf nomini (Label) qo'shamiz
                all_data.append(row)
                print(f"Saqlandi: {char} (Jami namunalar: {len(all_data)})")

    cv2.imshow("UzSignAI - Data Collector", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Ma'lumotlarni CSV faylga saqlaymiz
if all_data:
    cols = []
    for i in range(21):
        cols.extend([f'x{i}', f'y{i}', f'z{i}'])
    cols.append('label')
    
    df = pd.DataFrame(all_data, columns=cols)
    # Fayl mavjud bo'lsa oxiriga qo'shadi, bo'lmasa yangi ochadi
    df.to_csv('uzbek_daktil_dataset.csv', mode='a', index=False, header=not os.path.exists('uzbek_daktil_dataset.csv'))
    print("\nTABRIKLAYMIZ! Ma'lumotlar 'uzbek_daktil_dataset.csv' fayliga saqlandi.")

cap.release()
cv2.destroyAllWindows()