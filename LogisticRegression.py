import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# as_frame=True -> return as pandas DataFrame
iris = load_iris(as_frame=True)
X = iris.data    # Input features
y = iris.target  # Input labels

print("Формат на данните (X):", X.shape)
print("Първите 3 реда от данните:\n", X.head(3))

# 80/20 Train/Test split
# stratify=y -> Equal number of each class
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model_pipeline = Pipeline([
    ('scaler', StandardScaler()),                    # Стъпка 1: Препроцесинг (Трансформатор)
    ('classifier', LogisticRegression(random_state=42)) # Стъпка 2: Обучение (Estimator)
    # ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# fit only training data to avoid data leak
model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)

print("\n--- Резултати от оценката ---")
print(f"Accuracy (Точност): {accuracy_score(y_test, y_pred):.2f}\n")

print("Детайлен репорт (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("Матрица на объркването (Confusion Matrix):")
print(confusion_matrix(y_test, y_pred))

# 1. Достъп до обучения алгоритъм вътре в поточната линия
trained_clf = model_pipeline.named_steps['classifier']

# 2. Извличане на откритото "знание" (математическите тегла)
print("Формат на коефициентите:", trained_clf.coef_.shape)
print("Тегла за клас Setosa:\n", trained_clf.coef_[0])