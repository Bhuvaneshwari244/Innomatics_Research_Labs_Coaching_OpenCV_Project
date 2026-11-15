# 🍎 Fresh vs Rotten Fruit Classification Using OpenCV & Machine Learning

## 📌 Project Overview

The **Fresh vs Rotten Fruit Classification** project uses image processing and machine learning techniques to identify whether a fruit is fresh or rotten.

The system processes fruit images using OpenCV, extracts image pixel features, and applies machine learning algorithms to classify the fruit condition.

The project also includes a **Gradio web interface** that allows users to upload fruit images and receive predictions.

**Dataset Link:**  https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification?utm_source=chatgpt.com

## 🎯 Project Objectives

- Understand and process image datasets using OpenCV.
- Perform image preprocessing and feature extraction.
- Implement machine learning classification algorithms.
- Compare K-Nearest Neighbors (KNN) and Decision Tree models.
- Evaluate model performance using classification metrics.
- Save and load the selected model.
- Predict the condition of unseen fruit images.
- Deploy the trained model using Gradio.

## 📂 Dataset Information

**Dataset:** Fruits Fresh and Rotten for Classification

**Source:** Kaggle

[Download Dataset](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)

The dataset contains six categories:

| Category | Classification |
|---|---|
| Fresh Apples | Fresh |
| Fresh Banana | Fresh |
| Fresh Oranges | Fresh |
| Rotten Apples | Rotten |
| Rotten Banana | Rotten |
| Rotten Oranges | Rotten |

**Target Labels:**
- `0` – Fresh
- `1` – Rotten

## 🛠️ Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Gradio
- Jupyter Notebook

## ⚙️ Project Workflow

1. Business Problem Understanding
2. Dataset Collection
3. Data Loading and Exploration
4. Image Visualization
5. Image Preprocessing
6. Feature Extraction
7. Training and Validation Split
8. Model Building
9. KNN and Decision Tree Implementation
10. Model Comparison and Selection
11. Final Model Evaluation
12. Model Saving and Loading
13. Unseen Image Prediction
14. Gradio Deployment

## 🧠 Machine Learning Models

Two classification algorithms are implemented:

**1. K-Nearest Neighbors (KNN)**

Uses neighboring training samples to classify the condition of a fruit image.

**2. Decision Tree Classifier**

Uses learned decision rules to classify fruit images into Fresh or Rotten categories.

The selected model is determined using validation performance, followed by final evaluation on the separate test dataset.

## 📊 Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

The evaluation helps understand the model's ability to distinguish between fresh and rotten fruits.

*Add your final executed notebook results here.*

## 🚀 Gradio Web Application

The project includes an interactive Gradio interface.

**Application Features:**
- Upload fruit images.
- Preview uploaded images.
- Predict Fresh or Rotten condition.
- Display prediction probabilities.
- Interact with the trained model through a web interface.

### Application Preview

Run the application locally to access the interface.

## 📁 Project Structure

```text
Fresh-Rotten-Fruit-Classification/
│
├── dataset/
│   ├── train/
│   │   ├── freshapples/
│   │   ├── freshbanana/
│   │   ├── freshoranges/
│   │   ├── rottenapples/
│   │   ├── rottenbanana/
│   │   └── rottenoranges/
│   │
│   └── test/
│       ├── freshapples/
│       ├── freshbanana/
│       ├── freshoranges/
│       ├── rottenapples/
│       ├── rottenbanana/
│       └── rottenoranges/
│
├── Fresh_Rotten_Fruit_Classification.ipynb
├── best_fruit_classifier.pkl
├── best_fruit_classifier_name.pkl
├── app.py
├── requirements.txt
└── README.md
```

## 💻 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Fresh-Rotten-Fruit-Classification
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook and execute the cells in sequence.

### Step 5: Launch the Gradio Application

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

## ⚠️ Limitations

- The model supports only apples, bananas, and oranges.
- Other fruit types, such as strawberries and grapes, are outside the training categories.
- Predictions depend on image quality, lighting, background, and preprocessing consistency.
- Flattened pixel features may not capture complex visual characteristics as effectively as deep learning models.
- Prediction probabilities should not be interpreted as guaranteed real-world confidence.

## 🔮 Future Improvements

- Implement CNN-based image classification.
- Experiment with transfer learning models such as MobileNet and ResNet.
- Expand the dataset to include additional fruit categories.
- Improve image augmentation and preprocessing.
- Develop a more advanced deployment interface.
- Evaluate performance on images collected from real-world environments.

## 👨‍💻 Author

**Bhuvaneshwari Rebba**

Machine Learning | Python | OpenCV | Data Analytics

## 📜 Acknowledgements

Thanks to the dataset contributors for providing the fruit image dataset used in this project.

---

⭐ If you find this project useful, consider giving the repository a star!
