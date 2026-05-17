import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, confusion_matrix, classification_report

# Загрузка и очистка
file_name = "train_processed.csv"
try:
    df = pd.read_csv(file_name)
    # Очистка от NaN
    money_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for col in money_cols:
        if col in df.columns: df[col] = df[col].fillna(0)
    if 'Age' in df.columns: df['Age'] = df['Age'].fillna(df['Age'].median())
    df = df.dropna()
    print(f"Файл загружен. Строк: {len(df)}")
except FileNotFoundError:
    print("Файл не найден!"); exit()

# Разделение
target_cls = 'Transported'
if df[target_cls].dtype != 'int': df[target_cls] = df[target_cls].astype(int)
X = df.drop(target_cls, axis=1)
y = df[target_cls]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  Регрессия
print("\n=== РЕГРЕССИЯ ===")
features_reg = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
avail = [f for f in features_reg if f in X_train.columns]
reg_model = LinearRegression().fit(X_train[avail], X_train['Age'])
y_pred_reg = reg_model.predict(X_test[avail])
print(f"MSE: {mean_squared_error(y_test['Age'] if 'Age' in y_test else X_test['Age'], y_pred_reg):.2f}")

# Классификация
print("\n=== КЛАССИФИКАЦИЯ ===")
X_train_num = X_train.select_dtypes(include=[np.number])
X_test_num = X_test.select_dtypes(include=[np.number])
log_model = LogisticRegression(max_iter=1000).fit(X_train_num, y_train)
y_pred_cls = log_model.predict(X_test_num)
print(f"Accuracy: {accuracy_score(y_test, y_pred_cls):.2f}")
print(classification_report(y_test, y_pred_cls))

#  Сохранение графика 
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_cls), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png') # СОХРАНЯЕМ В ФАЙЛ
print("\n[УСПЕХ] Результат сохранен в 'confusion_matrix.png'")