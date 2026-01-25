import numpy as np
import os

DATA_PATH = 'MP_Data' 

print("--- Datasetni qayta tiklash boshlandi ---")

for root, dirs, files in os.walk(DATA_PATH):
    for file in files:
        if file.endswith('.npy'):
            file_path = os.path.join(root, file)
            try:
                data = np.load(file_path)
                
                # Agar ma'lumot 1D bo'lib qolgan bo'lsa (masalan 1890 ta raqam)
                # Uni (30, 63) shakliga qaytaramiz
                if data.ndim == 1:
                    if data.shape[0] == 1890: # 30 * 63 = 1890
                        fixed_data = data.reshape(30, 63)
                        np.save(file_path, fixed_data)
                    else:
                        # Agar soni kam bo'lsa, 0 lar bilan to'ldiramiz
                        temp = np.zeros(1890)
                        limit = min(data.shape[0], 1890)
                        temp[:limit] = data[:limit]
                        fixed_data = temp.reshape(30, 63)
                        np.save(file_path, fixed_data)
            except Exception as e:
                print(f"Xato: {file_path} ni tuzatib bo'lmadi: {e}")

print("\n[TAYYOR]: Dataset formatlari standart holatga keltirildi!")