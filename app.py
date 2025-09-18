import streamlit as st
import pandas as pd 
import joblib 

model=joblib.load("KNN_heart.pkl")
scaler=joblib.load("scaler.pkl")
expected_column=joblib.load("columns.pkl")

st.title("Heart stroke prediction by Anmol")

st.markdown("Provide the following details")

age=st.slider("Age",18,100,40)
sex=st.selectbox("SEX",['M','F'])
chest_pain=st.selectbox("Chest Pain Type",["ATA","NAP","TA","ASY"])
resting_BP=st.number_input("Resting Blood Pressure",80,200,120)
cholestrol=st.number_input("Cholestrol (mg/dL)",100,600,200)
fasting_bs=st.selectbox("Fasting Blood Sugar",[0,1])
resting_ecg=st.selectbox("Resting ECG",["Normal","ST","LVH"])
max_hr=st.slider("Max Heart Rate",60,220,150)
exercise_angina=st.selectbox("Excercise-Induced Angina",["Y","N"])
oldpeak=st.slider("Old Peak",0.0,0.6,1.0)
st_slope=st.selectbox("ST slope",["Up","Flat","Down"])

if st.button ("Predict"):
    raw_input ={
        'Age':age,
        'Chloestrol':cholestrol,
        'FastingBS':fasting_bs,
        'MAXHR':max_hr,
        'OLDpeak':oldpeak,
        'Sex'+ sex :1,
        'ChestPainType'+ chest_pain:1,
        'RestingECG'+ resting_ecg:1,
        'Excercise_Angina'+ exercise_angina:1,
        'ST_Slope' +st_slope:1

    }
    input_df=pd.DataFrame([raw_input])
#     expected_column = [
#     'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
#     'restecg', 'thalach', 'exang', 'oldpeak',
#     'slope', 'ca', 'thal'
# ]


    for col in expected_column:
      if col not in input_df.columns:
        input_df[col] = 0   # or handle missing columns however you need

    input_df=input_df[expected_column]

    scaled_input=scaler.transform(input_df)
    prediction=model.predict(scaled_input)[0]

    if prediction ==1:
        st.error("High Risk Of Heart Disease")
    else:
        st.success("Low Risk Of Heart Disease")