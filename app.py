import streamlit as st
import pandas as pd
import numpy as np  
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import pickle
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model('model.h5', compile=False)

# Load the scaler and encoders
with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)     

with open('label_encoder_gender.pkl', 'rb') as file:
    le_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    ohe_encoder_geography = pickle.load(file)


## streamlit app
st.title("Customer Churn Prediction")

st.write("Please enter the customer details to predict churn:") 

# Input fields for customer details
geography = st.selectbox("Geography", ohe_encoder_geography.categories_[0])
gender = st.selectbox("Gender", le_encoder_gender.classes_)
age = st.slider("Age", 18, 92)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
estimated_salary = st.number_input("Estimated Salary")
tenure = st.number_input("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# Prepare the input data for prediction
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [le_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

## One hot encode the 'Geography' feature
geo_encoded = ohe_encoder_geography.transform([[geography]])
geo_encoded_df = pd.DataFrame(geo_encoded, columns=ohe_encoder_geography.get_feature_names_out(['Geography']))

# Combine the one-hot encoded 'Geography' features with the rest of the input data
input_df = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale the input data using the same scaler used during training
input_scaled = scaler.transform(input_df)

# Prediction using the trained ANN model
prediction = model.predict(input_scaled)
prediction_proba = prediction[0][0]

st.write(f'Churn Probablity: {prediction_proba: .2f}')

if prediction_proba > 0.5:
    st.write("The customer is likely to churn.")
else:
    st.write("The customer is not likely to churn.")
