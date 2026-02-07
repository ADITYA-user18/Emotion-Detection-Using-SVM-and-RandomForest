import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------
# data.txt contains:
# [1404 face landmark values + 1 label] per row
data = np.loadtxt("data.txt")

# Features → face landmarks
X = data[:, :-1]

# Labels → emotion class (0,1,2,3...)
y = data[:, -1]


# --------------------------------------------------
# 2. TRAIN / TEST SPLIT
# --------------------------------------------------
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=True,
    stratify=y,
    random_state=42
)


# ==================================================
# 3. RANDOM FOREST CLASSIFIER
# ==================================================
print("\n--- Training Random Forest ---")

rf_classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
rf_classifier.fit(X_train, y_train)

# Predict on test data
rf_pred = rf_classifier.predict(X_test)

# Evaluate
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

# Save Random Forest model
with open("rf_model.pkl", "wb") as f:
    pickle.dump(rf_classifier, f)


# ==================================================
# 4. SUPPORT VECTOR CLASSIFIER (SVC)
# ==================================================
print("\n--- Training SVC ---")

# IMPORTANT:
# SVC needs feature scaling
scaler = StandardScaler()

# Scale features
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svc_classifier = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

# Train model
svc_classifier.fit(X_train_scaled, y_train)

# Predict on test data
svc_pred = svc_classifier.predict(X_test_scaled)

# Evaluate
svc_accuracy = accuracy_score(y_test, svc_pred)
print(f"SVC Accuracy: {svc_accuracy * 100:.2f}%")
print("SVC Confusion Matrix:")
print(confusion_matrix(y_test, svc_pred))

# Save SVC model AND scaler
with open("svc_model.pkl", "wb") as f:
    pickle.dump((svc_classifier, scaler), f)


# --------------------------------------------------
# 5. FINAL COMPARISON
# --------------------------------------------------
print("\n--- Model Comparison ---")
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
print(f"SVC Accuracy: {svc_accuracy * 100:.2f}%")
