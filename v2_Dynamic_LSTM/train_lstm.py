import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint

# 1. PARAMETRLAR
DATA_PATH = 'MP_Data' 
MODEL_SAVE_PATH = 'action_model.h5'

# Harf papkalarini aniqlash
actions = np.array(sorted([res for res in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, res))]))
label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

print(f"Ma'lumotlar yuklanmoqda...")

# 2. MA'LUMOTLARNI YUKLASH (Xatolikdan himoyalangan)
for action in actions:
    action_dir = os.path.join(DATA_PATH, action)
    count = 0
    for root, dirs, files in os.walk(action_dir):
        for file in files:
            if file.endswith('.npy'):
                try:
                    # BU YERDA XATOLIK BO'LSA, EXCEPT QISMIGA O'TADI
                    res = np.load(os.path.join(root, file))
                    if res.shape == (30, 63):
                        sequences.append(res)
                        labels.append(label_map[action])
                        count += 1
                except (EOFError, ValueError, Exception):
                    # Buzilgan faylni shunchaki o'tkazib yuboramiz
                    continue
                    
    if count > 0:
        print(f"-> {action}: {count} ta namuna yuklandi.")

# 3. MA'LUMOTNI TAYYORLASH
if len(sequences) == 0:
    print("XATOLIK: O'qish uchun yaroqli ma'lumot topilmadi!")
    exit()

X = np.array(sequences)
y = to_categorical(labels).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# 4. MODEL
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)))
model.add(BatchNormalization())
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='categorical_accuracy', 
                             save_best_only=True, mode='max', verbose=1)

# 5. O'QITISH
print("\n[START]: O'qitish boshlanmoqda...")
model.fit(X_train, y_train, epochs=150, batch_size=32, validation_data=(X_test, y_test), callbacks=[checkpoint])

print(f"\n[TAYYOR]: Model saqlandi!")