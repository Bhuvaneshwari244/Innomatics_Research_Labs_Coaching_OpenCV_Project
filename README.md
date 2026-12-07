# 🍎 Fresh vs Rotten Fruit Classification Using OpenCV & Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Computer%20Vision-OpenCV-green?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Interface-Gradio-yellow?style=for-the-badge&logo=gradio&logoColor=black" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Library-NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Library-Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Visualization-Matplotlib-11557C?style=flat-square" />
  <img src="https://img.shields.io/badge/Model%20Persistence-Joblib-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/Environment-Jupyter-orange?style=flat-square&logo=jupyter&logoColor=white" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Technique-Image%20Processing-success?style=flat-square" />
  <img src="https://img.shields.io/badge/Technique-Feature%20Extraction-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/Algorithm-KNN-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/Algorithm-Decision%20Tree-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/Method-Binary%20Classification-red?style=flat-square" />
  <img src="https://img.shields.io/badge/Deployment-Gradio-yellow?style=flat-square" />
</p>

**Key Skills:** Python | Computer Vision | OpenCV | Image Preprocessing | Image Feature Extraction | Machine Learning | KNN | Decision Tree | Model Evaluation | Model Saving and Loading | Gradio

---

## 📌 1. Project Overview

Fresh vs Rotten Fruit Classification is a Computer Vision and Machine Learning project that identifies whether a fruit image belongs to the **Fresh** or **Rotten** category.

The project uses OpenCV to process fruit images and extract image-based pixel features. These features are provided to machine learning classification algorithms to predict the condition of the fruit.

Two classification algorithms are implemented:

- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

The models are compared using classification evaluation metrics, and the selected model is saved for future predictions.

The project also includes a Gradio-based interface that allows users to upload fruit images and receive predictions.

### 🎯 Project Objectives

- Understand image datasets and Computer Vision concepts.
- Load and visualize fruit images using OpenCV.
- Perform image preprocessing.
- Extract numerical features from images.
- Build classification models using KNN and Decision Tree.
- Compare model performance.
- Evaluate predictions using classification metrics.
- Save and load the selected trained model.
- Predict the condition of unseen fruit images.
- Provide an interactive Gradio interface.

## 🛠️ 2. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image reading, processing, and manipulation |
| NumPy | Numerical operations and array handling |
| Pandas | Dataset organization and analysis |
| Matplotlib | Image and result visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| Joblib | Saving and loading trained model objects |
| Gradio | Interactive image prediction interface |
| Jupyter Notebook | Development and experimentation |

## 🧠 3. Techniques and Methods Used

| Technique / Method | Explanation |
|---|---|
| Computer Vision | Enabling computers to process and understand images |
| Image Loading | Reading fruit images using OpenCV |
| Image Visualization | Displaying and examining fruit images |
| Image Preprocessing | Preparing images for machine learning |
| Image Resizing | Standardizing image dimensions |
| Pixel Feature Extraction | Converting image pixels into numerical features |
| Array Flattening | Transforming image arrays into one-dimensional feature vectors |
| Train-Validation Split | Separating data for model selection |
| Supervised Learning | Training models using labeled fruit images |
| Binary Classification | Predicting Fresh or Rotten |
| K-Nearest Neighbors | Classifying images based on nearby training samples |
| Decision Tree | Classifying samples through learned decision rules |
| Model Comparison | Comparing algorithms using validation performance |
| Classification Evaluation | Measuring accuracy, precision, recall, and F1-score |
| Confusion Matrix | Examining correct and incorrect predictions |
| Model Persistence | Saving and loading the selected model |
| Unseen Image Prediction | Testing the model on images not used during training |
| Gradio Deployment | Providing an interactive image upload and prediction interface |

## 🍊 4. Dataset Information

**Dataset:** Fruits Fresh and Rotten for Classification

**Source:** Kaggle

**Dataset Link:** [Fruits Fresh and Rotten for Classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)

The dataset contains six fruit image categories.

### Dataset Categories

| Fruit Category | Condition | Target Label |
|---|---|---:|
| Fresh Apples | Fresh | 0 |
| Fresh Banana | Fresh | 0 |
| Fresh Oranges | Fresh | 0 |
| Rotten Apples | Rotten | 1 |
| Rotten Banana | Rotten | 1 |
| Rotten Oranges | Rotten | 1 |

### Target Variable

The classification task uses two output classes:

- `0` – Fresh
- `1` – Rotten

Although the dataset contains six fruit subcategories, the project combines them into two main condition classes.

This makes the task a **binary image classification problem**.

## 📷 5. Computer Vision and OpenCV

### What is Computer Vision?

Computer Vision is a field of Artificial Intelligence that enables computers to process, analyze, and interpret visual information such as images and videos.

It is used in:

- Image classification
- Object detection
- Face recognition
- Medical image analysis
- Quality inspection
- Autonomous systems

### What is OpenCV?

OpenCV (Open Source Computer Vision Library) is a library used for image processing and Computer Vision applications.

It provides functions for reading, displaying, resizing, converting, and manipulating images.

### Reading an Image Using OpenCV

```python
import cv2

image = cv2.imread("banana-fresh.jpg")

if image is not None:
    print("Image loaded successfully")
else:
    print("Unable to load image")
```

### Understanding Image Representation

An image is represented as a numerical array.

For a color image, each pixel contains three color-channel values:

- Blue
- Green
- Red

OpenCV generally loads color images in BGR format.

### Image Visualization

```python
import cv2
import matplotlib.pyplot as plt

image = cv2.imread("banana-fresh.jpg")

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

plt.imshow(image_rgb)
plt.axis("off")
plt.show()
```

The conversion from BGR to RGB is important when displaying OpenCV images using Matplotlib.

## ⚙️ 6. Image Preprocessing and Feature Extraction

Image preprocessing prepares images for machine learning.

Images must be represented in a consistent numerical format before they can be supplied to traditional machine learning algorithms.

### 6.1 Image Resizing

Images can have different dimensions. Resizing standardizes their dimensions.

```python
resized_image = cv2.resize(
    image,
    (100, 100)
)
```

The target dimensions should match the dimensions used during model training.

### 6.2 Pixel-Based Feature Extraction

Pixel-based feature extraction converts image information into numerical features.

Each pixel contributes numerical color information.

### 6.3 Array Flattening

A two-dimensional or three-dimensional image array can be transformed into a one-dimensional vector.

```python
import numpy as np

features = resized_image.flatten()
```

For example, a 100 × 100 RGB image contains:

\[
100 \times 100 \times 3 = 30,000
\]

numerical pixel values.

The resulting vector can be used as input to traditional machine learning algorithms.

### 6.4 Feature Matrix

After processing multiple images, the extracted features are organized into a feature matrix.

\[
X =
\begin{bmatrix}
x_{11} & x_{12} & \cdots & x_{1n}\\
x_{21} & x_{22} & \cdots & x_{2n}\\
\vdots & \vdots & \ddots & \vdots\\
x_{m1} & x_{m2} & \cdots & x_{mn}
\end{bmatrix}
\]

Where:

- \(m\) represents the number of images.
- \(n\) represents the number of extracted features.

The target vector contains the corresponding labels:

\[
y = [0, 1, 0, 1, \ldots]
\]

## 🤖 7. Machine Learning Models

The project implements and compares two supervised machine learning classification algorithms.

### 7.1 K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised learning algorithm used for classification and regression.

For classification, KNN identifies the nearest training samples to a new data point and predicts the class based on the majority vote of its neighbors.

**Working Process:**

1. Store the training samples and their labels.
2. Calculate the distance between a new image and training samples.
3. Identify the K nearest neighbors.
4. Count the class labels among those neighbors.
5. Predict the majority class.

**Euclidean Distance Formula:**

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

Where:

- \(x\) represents the new data point.
- \(y\) represents a training data point.
- \(n\) represents the number of features.

**Python Implementation:**

```python
from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)
```

**Advantages:**

- Simple to understand and implement.
- No complex model training process.
- Useful for classification problems.

**Limitations:**

- Prediction can become slower with large datasets.
- Sensitive to feature scaling and irrelevant features.
- Performance depends on the selected number of neighbors.

### 7.2 Decision Tree Classifier

A Decision Tree is a supervised learning algorithm that makes predictions using a sequence of decision rules.

It divides data into smaller groups based on feature values until it reaches a prediction.

**Working Process:**

1. Examine the available features.
2. Identify useful splitting conditions.
3. Divide the dataset into branches.
4. Continue splitting based on learned rules.
5. Assign a class prediction at the leaf node.

**Gini Impurity Formula:**

\[
Gini = 1-\sum_{i=1}^{C}p_i^2
\]

Where:

- \(C\) represents the number of classes.
- \(p_i\) represents the proportion of samples belonging to class \(i\).

**Python Implementation:**

```python
from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)
```

**Advantages:**

- Easy to understand and interpret.
- Can capture nonlinear decision boundaries.
- Does not require feature scaling in the same way as distance-based algorithms.

**Limitations:**

- Can overfit the training data.
- Small data changes may produce a different tree.
- Performance depends on tree complexity and data quality.

### 7.3 KNN vs Decision Tree

| Comparison | KNN | Decision Tree |
|---|---|---|
| Learning Type | Supervised | Supervised |
| Approach | Distance-based | Rule-based |
| Training | Stores training samples | Learns decision rules |
| Prediction | Based on nearest neighbors | Based on tree traversal |
| Feature Scaling | Often important | Generally not required |
| Interpretability | Moderate | Relatively high |
| Main Limitation | Prediction cost | Overfitting |

The final model is selected based on validation performance and evaluated using a separate test dataset.

## 📊 8. Model Evaluation

Model evaluation measures how well a classification algorithm predicts the correct class.

The project uses the following evaluation methods.

### 8.1 Accuracy

Accuracy measures the proportion of correct predictions among all predictions.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

### 8.2 Precision

Precision measures how many predicted positive cases are actually positive.

\[
Precision = \frac{TP}{TP+FP}
\]

### 8.3 Recall

Recall measures how many actual positive cases were correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

### 8.4 F1-Score

F1-score is the harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

### 8.5 Confusion Matrix

A confusion matrix shows the number of correct and incorrect predictions for each class.

| | Predicted Fresh | Predicted Rotten |
|---|---|---|
| Actual Fresh | True Negative | False Positive |
| Actual Rotten | False Negative | True Positive |

Here, Rotten is treated as the positive class.

### 8.6 Classification Report

Scikit-learn provides a classification report containing precision, recall, F1-score, and support for each class.

```python
from sklearn.metrics import classification_report

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Fresh", "Rotten"]
    )
)
```

### Model Comparison

The models are compared using their validation performance before selecting the final model.

| Evaluation Metric | KNN | Decision Tree |
|---|---|---|
| Accuracy | To be filled | To be filled |
| Precision | To be filled | To be filled |
| Recall | To be filled | To be filled |
| F1-Score | To be filled | To be filled |

*Update this table with the actual executed notebook results before publishing final performance claims.*

## 💾 9. Model Saving and Loading

After selecting the best-performing model, it is saved so that it can be reused without training again.

The repository contains the following saved model artifacts:

- `best_fruit_classifier.pkl`
- `best_fruit_classifier_name.pkl`

### Saving a Model

Joblib can serialize a trained Scikit-learn model.

```python
import joblib

joblib.dump(
    best_model,
    "best_fruit_classifier.pkl"
)
```

### Loading a Model

```python
loaded_model = joblib.load(
    "best_fruit_classifier.pkl"
)
```

### Why Save a Model?

- Avoid retraining every time.
- Reuse a trained classifier.
- Separate training from prediction.
- Support application development and deployment.

**Important:** The same image preprocessing and feature extraction steps used during training must also be applied to new images.

## 🧪 10. Unseen Image Prediction

Unseen image prediction tests whether the trained model can classify an image that was not part of the training data.

The prediction workflow is:

1. Load a new fruit image.
2. Apply the same image preprocessing steps.
3. Extract pixel-based features.
4. Convert the features into the expected input shape.
5. Load the saved model.
6. Generate the predicted class.
7. Display the result.

### Prediction Example

```python
import cv2
import joblib
import numpy as np

model = joblib.load(
    "best_fruit_classifier.pkl"
)

image = cv2.imread("my_unseen_fruit.jpg")

# Apply the same preprocessing
# and feature extraction used during training.

# Example only: use the exact training dimensions.
resized = cv2.resize(image, (100, 100))

features = resized.flatten().reshape(1, -1)

prediction = model.predict(features)

if prediction[0] == 0:
    print("Fresh Fruit")
else:
    print("Rotten Fruit")
```

*The example assumes 100 × 100 image dimensions and a compatible saved model. Replace these with the exact dimensions and preprocessing used in the notebook.*

## 🚀 11. Gradio Web Application

Gradio is a Python library used to create interactive machine learning applications without building a complete frontend from scratch.

This project includes a Gradio interface for image-based fruit condition prediction.

### Application Features

- Upload fruit images.
- Preview uploaded images.
- Predict Fresh or Rotten condition.
- Display prediction probabilities.
- Interact with the saved classification model through a web interface.

### How Gradio Works

A Gradio interface connects a Python prediction function to user interface components.

General example:

```python
import gradio as gr

def predict_fruit(image):
    # Apply the same preprocessing
    # and prediction workflow used by the model.
    return "Prediction result"

demo = gr.Interface(
    fn=predict_fruit,
    inputs=gr.Image(type="numpy"),
    outputs=gr.Label(),
    title="Fresh vs Rotten Fruit Classification"
)

demo.launch()
```

This is an illustrative interface example; the actual prediction function must load the saved model and apply the project's preprocessing pipeline.

## ⚙️ 12. Project Workflow

```text
             Problem Understanding
                       |
                       v
               Dataset Collection
                       |
                       v
              Image Loading & EDA
                       |
                       v
              Image Preprocessing
                       |
                       v
              Feature Extraction
                       |
                       v
               Train / Test Split
                       |
                       v
                Model Building
                 /           \
                v             v
               KNN       Decision Tree
                 \           /
                  v         v
                 Model Comparison
                       |
                       v
                Model Evaluation
                       |
                       v
                Best Model Selection
                       |
                       v
                 Model Saving
                       |
                       v
             Unseen Image Prediction
                       |
                       v
              Gradio Interface
```

## 📁 13. Repository Structure

```text
Innomatics_Research_Labs_Coaching_OpenCV_Project/
│
├── Fresh_Rotten_Fruit_Classification_OpenCV.ipynb
│   └── Complete project implementation
│
├── Image based ML project 3.docx
│   └── Project documentation
│
├── banana-fresh.jpg
│   └── Sample fresh fruit image
│
├── banana-rotten.jpg
│   └── Sample rotten fruit image
│
├── orange-rotten.jpg
│   └── Sample rotten fruit image
│
├── my_unseen_fruit.jpg
│   └── Sample unseen image for prediction
│
├── best_fruit_classifier.pkl
│   └── Saved trained classification model
│
├── best_fruit_classifier_name.pkl
│   └── Saved model information
│
└── README.md
    └── Project documentation
```

## 💻 14. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_OpenCV_Project.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Innomatics_Research_Labs_Coaching_OpenCV_Project
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv env
```

Activate it on Windows:

```bash
env\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install opencv-python numpy pandas matplotlib seaborn scikit-learn joblib gradio jupyter
```

### Step 5: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

`Fresh_Rotten_Fruit_Classification_OpenCV.ipynb`

Execute the notebook cells in sequence.

### Step 6: Run the Gradio Interface

Run the Gradio application code included in the project notebook. If you maintain it as a separate Python application, save the interface code as `app.py` and launch it using:

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

## ⚠️ 15. Project Limitations

- The model supports only apples, bananas, and oranges.
- Other fruit types, such as strawberries and grapes, are outside the training categories.
- Predictions depend on image quality, lighting, background, and preprocessing consistency.
- Flattened pixel features may not capture complex visual characteristics as effectively as deep learning models.
- Prediction probabilities should not be interpreted as guaranteed real-world confidence.
- Performance on real-world images may differ from performance on the dataset.

## 🌍 16. Real-World Applications

| Industry | Application |
|---|---|
| Agriculture | Fruit quality inspection |
| Food Processing | Automated sorting systems |
| Retail | Fresh produce quality checks |
| Warehousing | Inventory quality monitoring |
| Supply Chain | Identifying potentially spoiled produce |
| Food Industry | Supporting quality-control workflows |

These are potential applications of the project's classification approach, not additional implemented system features.

## 🔮 17. Future Improvements

- Implement CNN-based image classification.
- Experiment with transfer learning models such as MobileNet and ResNet.
- Expand the dataset to include additional fruit categories.
- Improve image augmentation and preprocessing.
- Experiment with color, texture, and shape-based features.
- Develop a more advanced deployment interface.
- Evaluate performance on images collected from real-world environments.

## 📖 18. Learning Outcomes

Through this project, I gained practical experience in:

- Understanding Computer Vision fundamentals.
- Working with OpenCV for image processing.
- Reading and visualizing image datasets.
- Converting images into numerical arrays.
- Performing image preprocessing and feature extraction.
- Implementing KNN and Decision Tree classifiers.
- Comparing machine learning models.
- Evaluating classification performance.
- Saving and loading trained models using Joblib.
- Predicting results on unseen images.
- Building interactive machine learning interfaces using Gradio.

## 📝 19. Conclusion

The Fresh vs Rotten Fruit Classification project demonstrates how Computer Vision and traditional Machine Learning algorithms can be combined to solve an image classification problem.

OpenCV is used to process fruit images and extract pixel-based features, while KNN and Decision Tree classifiers learn to distinguish between fresh and rotten fruits.

The project also demonstrates model evaluation, model persistence, unseen image prediction, and interactive application development using Gradio.

This project provided practical experience in image processing, machine learning, model evaluation, and deployment.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

**Areas of Interest:**
- Python Programming
- Machine Learning
- Computer Vision
- OpenCV
- Data Analytics

## 🙏 Acknowledgement

I would like to thank **Innomatics Research Labs** for the learning opportunity and guidance during the Machine Learning coaching program.

I also acknowledge the contributors of the Kaggle Fruits Fresh and Rotten dataset used in this project.

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!
