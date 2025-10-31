🧠 Deep Learning-Based Multi-Disease Prediction from Blood Test Parameters


📘 Overview

This project aims to develop a deep learning-based system capable of predicting multiple diseases using blood test parameters.
By analyzing clinical biomarkers like glucose, cholesterol, and hemoglobin, the model identifies hidden patterns that help in early diagnosis and preventive healthcare.

🎯 Objectives

Predict multiple diseases using routine blood test data

Assist healthcare professionals in early and accurate diagnosis

Enhance diagnostic precision through deep learning

Promote affordable and accessible healthcare through automation

⚙️ Technologies Used

Programming Language: Python

Libraries & Frameworks:

TensorFlow / Keras

NumPy, Pandas, Scikit-learn

Matplotlib, Seaborn (for visualization)

Model Type: Neural Network (Fully Connected Deep Learning Model)

🧩 Dataset

The model uses blood test datasets containing parameters like:
Glucose, Cholesterol, Hemoglobin, RBC, WBC, Platelets, Creatinine, etc.

The dataset is either publicly available or simulated for research purposes.

🧠 Model Architecture
Input Layer  →  Dense(128, ReLU) → BatchNorm → Dropout(0.4)
              →  Dense(64, ReLU) → BatchNorm → Dropout(0.3)
              →  Dense(32, ReLU) → BatchNorm → Dropout(0.2)
              →  Output Layer (Softmax)


Loss Function: Sparse Categorical Cross-Entropy

Optimizer: Adam

Callbacks: EarlyStopping, ReduceLROnPlateau

Evaluation Metrics: Accuracy, Precision, Recall, F1-score

📊 Results

Achieved high accuracy and balanced classification across disease categories

Produced detailed classification reports and disease statistics

Demonstrated strong generalization on test data

🧾 How to Run

Clone the repository:

git clone https://github.com/vinod8930/Deep-Learning-Based-Multi-Disease-Prediction-from-Blood-Test-Parameters.git
cd Deep-Learning-Based-Multi-Disease-Prediction-from-Blood-Test-Parameters


Install dependencies:

pip install -r requirements.txt


Run the Python script:

python disease_prediction.py

📈 Output

The script will display:

Actual vs Predicted Disease

Model Accuracy

Classification Report

Most & Least Common Diseases

💡 Future Scope

Integration with live hospital data

Real-time disease risk dashboard

Web-based prediction interface for patients

📜 License

This project is open-source under the MIT License.
Feel free to use and modify it for educational or research purposes.
