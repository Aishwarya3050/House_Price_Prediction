import pandas as pd
import pickle
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load your dataset
# data = pd.read_csv("Data.csv")   # change filename
# print(data.columns)

#st.title("🏠 Real Estate Price Prediction")

model = pickle.load(open("model.pkl", "rb"))
df = pd.read_csv("Data.csv")

st.title("🏠 House Price Prediction")

# Simple inputs
# area = st.number_input("Enter Area (sq ft)", min_value=200, max_value=10000, step=50)
# bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, step=1)
# bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)

# Option 1: Manual input
st.header("🔹 Enter Feature Values Manually")
CRIM = st.number_input("CRIM", value=0.1)
ZN = st.number_input("ZN", value=0.0)
INDUS = st.number_input("INDUS", value=0.0)
CHAS = st.number_input("CHAS (0 or 1)", value=0)
NOX = st.number_input("NOX", value=0.5)
RM = st.number_input("RM (avg rooms)", value=5.0)
AGE = st.number_input("AGE", value=30.0)
DIS = st.number_input("DIS", value=4.0)
RAD = st.number_input("RAD", value=1)
TAX = st.number_input("TAX", value=200)
PTRATIO = st.number_input("PTRATIO", value=15.0)
B = st.number_input("B", value=300.0)
LSTAT = st.number_input("LSTAT", value=5.0)



# if st.button("Predict Price"):
  #  st.success("Your app is working — prediction will come here soon 🚀")



if st.button("Predict from user input"):
    input_data = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT]])
    prediction = model.predict(input_data)[0]
    # Convert to dollars
    prediction_usd = prediction * 1000  # because MEDV is in $1000

    st.success(f"🏡 Predicted House Price: ${prediction_usd:,.2f}")


X = df.drop("MEDV",axis=1)  #features
y = df['MEDV']   #target


# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ Model trained and saved as model.pkl")
if __name__ == "__main__":
    pass