# Streamlit App for EcoEnergy Project
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import numpy as np

st.title("⚡ EcoEnergy Sales Analysis Dashboard")
st.write("This dashboard performs **Classification** and **Time Series Prediction** for EcoEnergy's solar panel sales.")

uploaded_file = st.file_uploader("📂 Upload your dataset (ecoenergy_sales.csv)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    df['Month'] = pd.to_datetime(df['Month'])

    st.header("🎯 Classification: High vs Low Sales")
    df['Sales_Level'] = df['Sales'].apply(lambda x: 'High' if x >= 150 else 'Low')
    X = df[['Temperature', 'Advertising_Spend']]
    y = df['Sales_Level']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    st.write(f"**Model Accuracy:** {round(accuracy * 100, 2)}%")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax)
    st.pyplot(fig)

    st.header("⏰ Time Series Sales Prediction")
    df['Month_Num'] = df['Month'].dt.month
    X = df[['Month_Num']]
    y = df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred = lr_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.write("**Model Evaluation:**")
    st.write(f"MAE: {round(mae, 2)}")
    st.write(f"MSE: {round(mse, 2)}")
    st.write(f"R²: {round(r2, 2)}")

    future_months = np.array([13, 14, 15]).reshape(-1, 1)
    future_sales = lr_model.predict(future_months)
    future_dates = pd.date_range(start='2024-01-01', periods=3, freq='M')
    future_df = pd.DataFrame({'Month': future_dates, 'Predicted_Sales': future_sales})

    fig2, ax2 = plt.subplots()
    ax2.plot(df['Month'], df['Sales'], marker='o', label='Actual Sales')
    ax2.plot(future_df['Month'], future_df['Predicted_Sales'], marker='x', linestyle='--', color='red', label='Predicted Sales')
    ax2.set_title("Sales Prediction Over Time")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Sales")
    ax2.legend()
    st.pyplot(fig2)

    st.subheader("📅 Future Predictions (2024)")
    st.dataframe(future_df)

else:
    st.info("Please upload the dataset to start analysis.")
