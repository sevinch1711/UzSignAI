import numpy as np
import os

DATA_PATH = 'MP_Data' 
actions = np.array([res for res in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, res))])

def add_noise(data):
    # Qo'l harakatiga biroz "titrash" qo'shish (Sensor xatoligi simulyatsiyasi)
    noise = np.random.normal(0, 0.002, data.shape) 
    return data + noise

def shift_data(data):
    # Qo'lni kadrda biroz surish (Operator qo'li har xil joyda bo'lishi simulyatsiyasi)
    shift = np.random.uniform(-0.03, 0.03) 
    return data + shift

print("Sintetik kengaytirish (Augmentation) boshlandi...")

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    # Faqat original fayllarni olamiz (oldin ko'paytirilgan bo'lsa chalkashmaslik uchun)
    files = [f for f in os.listdir(action_path) if f.endswith('.npy') and '_' not in f]
    
    for file in files:
        full_path = os.path.join(action_path, file)
        data = np.load(full_path)
        
        # 1-variatsiya: Shovqinli
        np.save(full_path.replace('.npy', '_v1.npy'), add_noise(data))
        # 2-variatsiya: Surilgan
        np.save(full_path.replace('.npy', '_v2.npy'), shift_data(data))

print(f"Tayyor! Endi har bir harf uchun namunalar soni 3 barobar ko'p.")