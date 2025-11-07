import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --------------------------
# Load dataset
# --------------------------
data = pd.read_csv("C:/Users/vinod/Downloads/Blood_samples_with_ID.csv")

# Separate features and target
X = data.drop(columns=['Patient_ID', 'Disease'])
y = data['Disease']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Split data for training
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# --------------------------
# Build deep learning model
# --------------------------
model = Sequential([
    Dense(128, input_dim=X_train.shape[1], activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(len(np.unique(y_encoded)), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

# --------------------------
# Train model
# --------------------------
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# --------------------------
# Predict disease for all samples
# --------------------------
y_pred_prob_all = model.predict(X_scaled)  # Predict all
y_pred_all = np.argmax(y_pred_prob_all, axis=1)
y_pred_labels_all = le.inverse_transform(y_pred_all)

# Convert actual labels back to original names
y_labels_all = le.inverse_transform(y_encoded)

# --------------------------
# Create DataFrame showing actual vs predicted and correctness
# --------------------------
predictions_all_df = pd.DataFrame({
    'Actual Disease': y_labels_all,
    'Predicted Disease': y_pred_labels_all,
    'Correct Prediction': y_labels_all == y_pred_labels_all
})

print(predictions_all_df.head(50))  # show first 50 samples

# --------------------------
# Overall accuracy
# --------------------------
overall_acc = np.mean(predictions_all_df['Correct Prediction']) * 100
print("\nOverall Accuracy on all samples: {:.2f}%".format(overall_acc))

# --------------------------
# Classification Report
# --------------------------
print("\nClassification Report:\n")
print(classification_report(y_labels_all, y_pred_labels_all))

# --------------------------
# Statistics of Diseases
# --------------------------
# Count actual diseases
actual_counts = predictions_all_df['Actual Disease'].value_counts()
# Count predicted diseases
predicted_counts = predictions_all_df['Predicted Disease'].value_counts()

print("\n--- Disease Statistics ---")

print("\nActual Disease Counts:\n", actual_counts)
print("\nPredicted Disease Counts:\n", predicted_counts)

# Maximum and Minimum actual diseases
max_actual = actual_counts.idxmax(), actual_counts.max()
min_actual = actual_counts.idxmin(), actual_counts.min()

# Maximum and Minimum predicted diseases
max_pred = predicted_counts.idxmax(), predicted_counts.max()
min_pred = predicted_counts.idxmin(), predicted_counts.min()

print(f"\nMost Common Actual Disease: {max_actual[0]} ({max_actual[1]} people)")
print(f"Least Common Actual Disease: {min_actual[0]} ({min_actual[1]} people)")

print(f"\nMost Common Predicted Disease: {max_pred[0]} ({max_pred[1]} people)")
print(f"Least Common Predicted Disease: {min_pred[0]} ({min_pred[1]} people)")
