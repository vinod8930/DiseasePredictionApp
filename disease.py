# ==========================
# Disease Prediction using Deep Learning
# ==========================

# ---- Import Libraries ----
import pandas as pd
import numpy as npD
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ---- Load Dataset ----
data = pd.read_csv("C:/Users/vinod/Desktop/DiseasePrediction/Uploaded_Disease_Dataset_modified.csv")
print(" Dataset Loaded Successfully")
print("\nShape of Data:", data.shape)
print("\nColumns:\n", data.columns.tolist())

# ---- Check for Missing Values ----
print("\nMissing Values:\n", data.isnull().sum())

# ---- Separate Features and Target ----
X = data.drop(columns=['Patient_ID', 'Disease'])
y = data['Disease']

# ---- Encode Target Labels ----
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\nDisease Classes:", list(le.classes_))

# ---- Scale Features ----
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---- Split Data ----
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---- Build Deep Learning Model ----
model = Sequential([
    Dense(128, input_dim=X_train.shape[1], activation='relu'),
    BatchNormalization(),
    Dropout(0.5),

    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),

    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(len(np.unique(y_encoded)), activation='softmax')
])

# ---- Compile Model ----
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---- Callbacks ----
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

# ---- Train Model ----
history = model.fit(
    X_train, y_train,
    epochs=45,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ---- Evaluate Model ----
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n Test Accuracy: {test_acc*100:.2f}%")

# ---- Save Model ----
model.save("disease_prediction_model.keras")
print("Model saved successfully!")
print("\nModel and scaler saved successfully on Desktop!")

# ---- Training Graphs ----
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

# ---- Predict on All Samples ----
y_pred_prob_all = model.predict(X_scaled)
y_pred_all = np.argmax(y_pred_prob_all, axis=1)
y_pred_labels_all = le.inverse_transform(y_pred_all)
y_actual_labels = le.inverse_transform(y_encoded)

# ---- Create DataFrame for Comparison ----
predictions_all_df = pd.DataFrame({
    'Patient_ID': data['Patient_ID'],
    'Actual Disease': y_actual_labels,
    'Predicted Disease': y_pred_labels_all,
    'Correct Prediction': y_actual_labels == y_pred_labels_all
})

# ---- Show Sample Predictions ----
print("\nSample Predictions:\n", predictions_all_df.head(10))
overall_acc = np.mean(predictions_all_df['Correct Prediction']) * 100
print(f"\nOverall Accuracy on all samples: {overall_acc:.2f}%")

# ---- Incorrect Predictions ----
print("\n🔍 Incorrect Predictions (first 10):")
print(predictions_all_df[predictions_all_df['Correct Prediction'] == False].head(10))

# ---- Save Predictions to Desktop ----
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"C:/Users/vinod/Desktop/disease_predictions_{timestamp}.csv"
predictions_all_df.to_csv(filename, index=False)
print(f"\n Predictions saved successfully as '{filename}' on Desktop!")

# ---- Classification Report ----
print("\nClassification Report:\n")
print(classification_report(y_actual_labels, y_pred_labels_all))

# ---- Confusion Matrix ----
cm = confusion_matrix(y_actual_labels, y_pred_labels_all, labels=le.classes_)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\n Execution Completed Successfully!")   