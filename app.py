import streamlit as st
import numpy as np
import h5py
import joblib
from m2_preprocess import preprocess_image
from m3_features import extract_features

model = joblib.load('D:/ML PROJECT/svm_model.pkl')
scaler = joblib.load('D:/ML PROJECT/scaler.pkl')
pca = joblib.load('D:/ML PROJECT/pca.pkl')

tumor_names = {1: 'Meningioma', 2: 'Glioma', 3: 'Pituitary Tumor'}

st.title('Brain Tumor Detection from MRI Images')
st.write('Upload a .mat MRI file to detect tumor type')

uploaded_file = st.file_uploader('Choose a .mat file', type='mat')

if uploaded_file is not None:
    with h5py.File(uploaded_file, 'r') as f:
        image = f['cjdata']['image'][:]

    processed = preprocess_image(image)
    features = extract_features(processed)
    features_scaled = scaler.transform([features])
    features_pca = pca.transform(features_scaled)
    prediction = model.predict(features_pca)[0]

    st.image(processed, caption='Uploaded MRI', use_column_width=True)
    st.success(f'Predicted Tumor Type: {tumor_names[int(prediction)]}')