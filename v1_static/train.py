import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Ma'lumotlarni (CSV) yuklaymiz
try:
    data = pd.read_csv('uzbek_daktil_dataset.csv')
    print("Ma'lumotlar yuklandi. Model o'qitilmoqda...")
except:
    print("Xato: 'uzbek_daktil_dataset.csv' fayli topilmadi!")
    exit()

# 2. X (koordinatalar) va y (harf nomi) ga ajratamiz
X = data.iloc[:, :-1] # Oxirgi ustundan boshqa hamma raqamlar
y = data.iloc[:, -1]  # Faqat oxirgi ustun (harf nomi)

# 3. Modelni yaratamiz va o'qitamiz
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# 4. Modelni saqlab qo'yamiz ('wb' - write binary rejimida)
with open('uz_sign_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Miya (Model) tayyor! Endi 'uz_sign_model.pkl' fayli orqali harflarni taniyman.")