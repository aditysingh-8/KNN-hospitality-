"""Group 12 - Hospitality Management: K-Nearest Neighbors (KNN)
Streamlit app: predict whether a hotel guest is satisfied from service-feedback scores.

Run with:  streamlit run app.py
Note: the dataset is generated sample/demo data, not real guest records.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Hospitality KNN - Group 12", page_icon="🏨", layout="wide")

FEATURES = [
    "Room_Cleanliness",
    "Staff_Service",
    "Food_Quality",
    "Room_Comfort",
    "Value_for_Money",
    "Wait_Time_Minutes",
]


# ---------------------------------------------------------------- data / model
@st.cache_data
def create_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create the sample hospitality dataset (same logic as the notebook)."""
    np.random.seed(seed)
    data = pd.DataFrame({
        "Room_Cleanliness": np.random.randint(1, 6, n),
        "Staff_Service": np.random.randint(1, 6, n),
        "Food_Quality": np.random.randint(1, 6, n),
        "Room_Comfort": np.random.randint(1, 6, n),
        "Value_for_Money": np.random.randint(1, 6, n),
        "Wait_Time_Minutes": np.random.randint(1, 61, n),
    })
    score = (
        data["Room_Cleanliness"]
        + data["Staff_Service"]
        + data["Food_Quality"]
        + data["Room_Comfort"]
        + data["Value_for_Money"]
    ) - (data["Wait_Time_Minutes"] / 20)
    noise = np.random.normal(0, 1.4, n)
    data["Satisfied"] = ((score + noise) >= 15).astype(int)
    return data


@st.cache_resource
def train_model(data: pd.DataFrame, k: int, test_size: float):
    """Split, train the scaler + KNN pipeline and return model with test results."""
    X = data.drop("Satisfied", axis=1)
    y = data["Satisfied"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


# ---------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Model settings")
k = st.sidebar.slider("K (number of neighbors)", 1, 25, 5)
test_size = st.sidebar.slider("Test set size", 0.10, 0.50, 0.20, step=0.05)

data = create_dataset()
model, X_train, X_test, y_train, y_test, y_pred = train_model(data, k, test_size)

# ---------------------------------------------------------------- header
st.title("🏨 Hospitality Management: KNN Guest Satisfaction")
st.markdown(
    "**Goal:** Predict whether a hotel guest is satisfied using service-feedback scores.  \n"
    "_This app uses generated **sample/demo data**, not real guest records. "
    "If your teacher gave an official dataset, use that instead._"
)

tab_data, tab_viz, tab_model, tab_predict = st.tabs(
    ["📋 Dataset", "📊 Visualizations", "🤖 Model & Metrics", "🔮 Predict new guest"]
)

# ---------------------------------------------------------------- tab 1: dataset
with tab_data:
    st.subheader("Sample dataset")
    st.caption("Scores are 1-5. Target `Satisfied`: 1 = Satisfied, 0 = Not satisfied.")
    st.dataframe(data.head(20), width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", data.shape[0])
    c2.metric("Columns", data.shape[1])
    c3.metric("Missing values", int(data.isnull().sum().sum()))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Target distribution**")
        st.dataframe(
            data["Satisfied"]
            .map({0: "Not Satisfied (0)", 1: "Satisfied (1)"})
            .value_counts()
            .rename("Guests"),
            width="stretch",
        )
    with col_b:
        st.markdown("**Summary statistics**")
        st.dataframe(data.describe().T, width="stretch")

# ---------------------------------------------------------------- tab 2: visualizations
with tab_viz:
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(data=data, x="Satisfied", ax=ax)
        ax.set_title("Guest Satisfaction Distribution")
        ax.set_xlabel("Satisfied (0 = No, 1 = Yes)")
        ax.set_ylabel("Number of guests")
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f", ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------- tab 3: model
with tab_model:
    st.subheader("KNN model results")
    st.write(
        f"Training rows: **{len(X_train)}** | Testing rows: **{len(X_test)}** | K = **{k}**"
    )
    st.caption(
        "KNN compares a new guest with the K nearest training examples. "
        "Scaling is applied because the columns use different ranges."
    )

    accuracy = accuracy_score(y_test, y_pred)
    st.metric("Model accuracy", f"{accuracy * 100:.2f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Classification report**")
        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Not Satisfied", "Satisfied"],
            zero_division=0,
            output_dict=True,
        )
        st.dataframe(pd.DataFrame(report).T.round(3), width="stretch")
    with col_b:
        st.markdown("**Confusion matrix**")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Not Satisfied", "Satisfied"],
            yticklabels=["Not Satisfied", "Satisfied"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("KNN Confusion Matrix")
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------- tab 4: predict
with tab_predict:
    st.subheader("Try a prediction for a new guest")
    c1, c2 = st.columns(2)
    with c1:
        room_clean = st.slider("Room Cleanliness (1-5)", 1, 5, 5)
        staff = st.slider("Staff Service (1-5)", 1, 5, 4)
        food = st.slider("Food Quality (1-5)", 1, 5, 4)
    with c2:
        comfort = st.slider("Room Comfort (1-5)", 1, 5, 5)
        value = st.slider("Value for Money (1-5)", 1, 5, 4)
        wait = st.slider("Wait Time (minutes)", 1, 60, 10)

    new_guest = pd.DataFrame([{
        "Room_Cleanliness": room_clean,
        "Staff_Service": staff,
        "Food_Quality": food,
        "Room_Comfort": comfort,
        "Value_for_Money": value,
        "Wait_Time_Minutes": wait,
    }])[FEATURES]

    if st.button("Predict satisfaction", type="primary"):
        prediction = int(model.predict(new_guest)[0])
        proba = model.predict_proba(new_guest)[0]
        st.dataframe(new_guest, width="stretch")
        if prediction == 1:
            st.success("Prediction: Guest is likely to be SATISFIED. 😊")
        else:
            st.error("Prediction: Guest is likely to be NOT SATISFIED. 😞")
        st.caption(
            f"Neighbor vote share -> Not Satisfied: {proba[0]:.0%} | Satisfied: {proba[1]:.0%}"
        )

st.divider()
st.caption(
    "KNN is a supervised classification algorithm. Results depend on the dataset; "
    "this app uses generated sample data for learning and demonstration."
)
