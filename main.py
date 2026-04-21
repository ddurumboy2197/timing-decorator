import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Feedbacklar uchun ma'lumotlar
feedbacklar = {
    'Feedback': ['Mashhur', 'Kamtar', 'Mashhur', 'Kamtar', 'Mashhur', 'Kamtar', 'Mashhur', 'Kamtar', 'Mashhur', 'Kamtar'],
    'Sentiment': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

# Ma'lumotlarni ma'lumotlar ramzi (DataFrame)ga aylantirish
df = pd.DataFrame(feedbacklar)

# Sentimentni qayta etkazib berish uchun TfidfVectorizerni ishlatish
vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(df['Feedback'])
y = df['Sentiment']

# Osonlik bilan ma'lumotlarni o'rganish uchun ma'lumotlarni bo'lish
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Sentimentni qayta etkazib berish uchun LogisticRegression modeli ishlatish
model = LogisticRegression()
model.fit(x_train, y_train)

# Modelni tekshirish uchun test ma'lumotlarini ishlatish
y_pred = model.predict(x_test)

# Modelni tekshirish uchun accuracy_score, classification_report va confusion_matrix funksiyalarini ishlatish
print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:')
print(classification_report(y_test, y_pred))
print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))
```

Kodda quyidagi funksiyalar ishlatilgan:

- `TfidfVectorizer`: Sentimentni qayta etkazib berish uchun TfidfVectorizerni ishlatish.
- `train_test_split`: Ma'lumotlarni o'rganish uchun ma'lumotlarni bo'lish.
- `LogisticRegression`: Sentimentni qayta etkazib berish uchun LogisticRegression modeli ishlatish.
- `accuracy_score`: Modelni tekshirish uchun accuracy_score funksiyasini ishlatish.
- `classification_report`: Modelni tekshirish uchun classification_report funksiyasini ishlatish.
- `confusion_matrix`: Modelni tekshirish uchun confusion_matrix funksiyasini ishlatish.
