import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import cv2
import mediapipe as mp
import tensorflow as tf
import numpy as np

# 1. Modelni yuklash
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('v2_Dynamic_LSTM/action_model.h5')

model = load_my_model()

# 2. MediaPipe nastroykalari
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

class SignLanguageProcessor(VideoProcessorBase):
    def __init__(self):
        self.sequence = [] # Freymlarni yig'ish uchun
        self.prediction = "Kutilyapti..."

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1) # Ko'zgu effekti
        
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_img)
        
        keypoints = np.zeros(63) # Bo'sh nuqtalar
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                # Koordinatalarni olish (x, y, z)
                coords = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
                keypoints = coords

        # LSTM uchun 30 ta freym yig'amiz
        self.sequence.append(keypoints)
        self.sequence = self.sequence[-30:] 

        if len(self.sequence) == 30:
            res = model.predict(np.expand_dims(self.sequence, axis=0), verbose=0)[0]
            # Diqqat: Bu yerda o'z harflaringiz ro'yxatini yozing
            actions = ['A', 'B', 'C'] # Misol uchun
            self.prediction = actions[np.argmax(res)]

        # Ekranga yozuv chiqarish
        cv2.putText(img, f'Bashorat: {self.prediction}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        return img

# 3. Streamlit Interfeysi
st.title("UzSignAI: Real-time recognition")
st.write("Slovakiya Texnika Universiteti (STU) uchun tayyorlangan ilmiy prototip.")

webrtc_streamer(key="sign_lang", video_processor_factory=SignLanguageProcessor)