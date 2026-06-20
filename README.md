# Iris Flower Classification using Machine Learning

## Project Overview

This project uses Machine Learning to classify Iris flowers into three species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

The classification is based on the following flower measurements:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

A K-Nearest Neighbors (KNN) model is used for prediction, and the application is developed using Streamlit.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Pillow

---

## Project Structure

```
Iris_Flower_Classification
│
├── dataset
│     └── iris.csv
├── images
│     └── iris_bg.jpg
├── models
│     └── iris_model.pkl
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## How to Run

### Step 1: Activate Virtual Environment

```
venv\Scripts\activate
```

### Step 2: Train the Model

```
python train_model.py
```

### Step 3: Run Streamlit Application

```
streamlit run app.py
```

---

## Machine Learning Algorithm Used

K-Nearest Neighbors (KNN)

---

## Output

The application predicts the species of Iris flower based on user input measurements.

---

