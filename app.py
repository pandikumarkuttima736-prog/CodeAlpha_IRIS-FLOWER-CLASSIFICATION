import streamlit as st
import pandas as pd
import joblib
import base64
import plotly.express as px
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

# ---------------- BACKGROUND IMAGE ----------------
def get_base64(file_path):
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

img = get_base64("images/iris_bg.jpg")

page_bg = f"""
<style>

[data-testid="stAppViewContainer"] {{
background-image: url("data:image/jpg;base64,{img}");
background-size: cover;
background-position: center;
background-repeat: no-repeat;
}}

[data-testid="stHeader"] {{
background: rgba(0,0,0,0);
}}

[data-testid="stSidebar"] {{
background: linear-gradient(to bottom, #000000, #5a189a);
}}

[data-testid="stSidebar"] * {{
color:white;
}}

h1,h2,h3,p {{
color:white;
}}

</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🌸 Iris Flower Classification")
st.write("Machine Learning based Iris Species Prediction")

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/iris_model.pkl")

# ---------------- LOAD DATASET ----------------
df = pd.read_csv("dataset/iris.csv")

# ---------------- SIDEBAR ----------------
st.sidebar.title("Flower Measurements")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)",
    float(df["SepalLengthCm"].min()),
    float(df["SepalLengthCm"].max()),
    5.1
)

sepal_width = st.sidebar.slider(
    "Sepal Width (cm)",
    float(df["SepalWidthCm"].min()),
    float(df["SepalWidthCm"].max()),
    3.5
)

petal_length = st.sidebar.slider(
    "Petal Length (cm)",
    float(df["PetalLengthCm"].min()),
    float(df["PetalLengthCm"].max()),
    1.4
)

petal_width = st.sidebar.slider(
    "Petal Width (cm)",
    float(df["PetalWidthCm"].min()),
    float(df["PetalWidthCm"].max()),
    0.2
)

# ---------------- PREDICTION ----------------
if st.button("Predict Species"):

    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    species = prediction[0]

    st.success(f"🌸 Predicted Flower Species: {species}")

    # ---------- INPUT GRAPH ----------
    st.subheader("Input Values Visualization")

    input_df = pd.DataFrame({
        "Feature": [
            "Sepal Length",
            "Sepal Width",
            "Petal Length",
            "Petal Width"
        ],
        "Value": [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    })

    fig2 = px.line(
        input_df,
        x="Feature",
        y="Value",
        markers=True,
        title="Input Measurements"
    )

    fig2.update_traces(
        line_color="#C77DFF",
        marker_size=12
    )

    fig2.update_layout(
        plot_bgcolor="rgba(0,0,0,0.5)",
        paper_bgcolor="rgba(0,0,0,0.5)",
        font_color="white"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------- ACCURACY ----------------
X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")

st.metric(
    label="Accuracy",
    value=f"{accuracy*100:.2f}%"
)

# ---------------- SPECIES DISTRIBUTION GRAPH ----------------
st.subheader("Species Distribution")

species_count = df["Species"].value_counts().reset_index()
species_count.columns = ["Species", "Count"]

fig = px.bar(
    species_count,
    x="Species",
    y="Count",
    color="Species",
    color_discrete_sequence=[
        "#7B2CBF",
        "#9D4EDD",
        "#C77DFF"
    ],
    title="Distribution of Iris Species"
)

fig.update_layout(
    plot_bgcolor="rgba(0,0,0,0.5)",
    paper_bgcolor="rgba(0,0,0,0.5)",
    font_color="white"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- COMPLETE DATASET ----------------
st.subheader("Complete Dataset")

st.dataframe(df)