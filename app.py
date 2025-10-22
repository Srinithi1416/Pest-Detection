import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Title
st.title("🌾 Crop Pest/Disease Prediction based on Weather Conditions")

# Load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv('cropdata.csv')
    data.columns = data.columns.str.strip()

    encoder_pest = LabelEncoder()
    data['Pest/Disease'] = encoder_pest.fit_transform(data['Pest/Disease'])

    encoder_location = LabelEncoder()
    data['Location'] = encoder_location.fit_transform(data['Location'])

    return data, encoder_pest, encoder_location

data, encoder_pest, encoder_location = load_data()

# Feature & target processing
features = data[['Observation Year', 'Standard Week', 'RH1(%)', 'RH2(%)', 'RF(mm)', 'WS(kmph)', 'SSH(hrs)', 'EVP(mm)', 'Location']]
target = data[['MaxT(°C)', 'MinT(°C)']]

scaler_features = MinMaxScaler()
features_scaled = scaler_features.fit_transform(features)

scaler_targets = MinMaxScaler()
target_scaled = scaler_targets.fit_transform(target)

# Create sequences
def create_sequences(X, y, time_steps=10):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i + time_steps])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

time_steps = 10
X, y = create_sequences(features_scaled, target_scaled, time_steps)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Temperature Prediction Model
model = Sequential()
model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True))
model.add(LSTM(64, return_sequences=False))
model.add(Dense(25, activation='relu'))
model.add(Dense(2)) 
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

# Predict temperature and prepare for pest prediction
y_pred = model.predict(X_test)
y_pred_rescaled = scaler_targets.inverse_transform(y_pred)
y_test_rescaled = scaler_targets.inverse_transform(y_test)

data_predicted = data.copy()
data_predicted['Pred_MaxT'] = np.nan
data_predicted['Pred_MinT'] = np.nan
data_predicted.iloc[-len(y_pred_rescaled):, data_predicted.columns.get_loc('Pred_MaxT')] = y_pred_rescaled[:, 0]
data_predicted.iloc[-len(y_pred_rescaled):, data_predicted.columns.get_loc('Pred_MinT')] = y_pred_rescaled[:, 1]

# Pest prediction
features_pest = data_predicted[['Observation Year', 'Standard Week', 'Pred_MaxT', 'Pred_MinT', 'RH1(%)', 'RH2(%)', 'RF(mm)', 'WS(kmph)', 'SSH(hrs)', 'EVP(mm)', 'Location']]
target_pest = data_predicted['Pest/Disease']
features_pest_scaled = scaler_features.fit_transform(features_pest)
X_pest, y_pest = create_sequences(features_pest_scaled, target_pest.values, time_steps)

X_pest_train, X_pest_test, y_pest_train, y_pest_test = train_test_split(X_pest, y_pest, test_size=0.2, random_state=42)

model_pest = Sequential()
model_pest.add(LSTM(64, input_shape=(X_pest_train.shape[1], X_pest_train.shape[2]), return_sequences=True))
model_pest.add(LSTM(64, return_sequences=False))
model_pest.add(Dense(25, activation='relu'))
model_pest.add(Dense(1))  
model_pest.compile(optimizer='adam', loss='mean_squared_error')
model_pest.fit(X_pest_train, y_pest_train, epochs=10, batch_size=32, verbose=0)

# Prediction Function
def predict_based_on_location(location):
    location_encoded = encoder_location.transform([location])[0]
    sample_features = np.mean(features_scaled, axis=0)
    sample_features[-1] = location_encoded

    sequence_input_temp = np.tile(sample_features, (time_steps, 1))
    sequence_input_temp = np.expand_dims(sequence_input_temp, axis=0)

    temp_pred_scaled = model.predict(sequence_input_temp)[0]
    temp_pred_rescaled = scaler_targets.inverse_transform([temp_pred_scaled])[0]
    predicted_maxt = temp_pred_rescaled[0]
    predicted_mint = temp_pred_rescaled[1]

    sample_features_pest = np.append(sample_features, [predicted_maxt, predicted_mint])
    sequence_input_pest = np.tile(sample_features_pest, (time_steps, 1))
    sequence_input_pest = np.expand_dims(sequence_input_pest, axis=0)

    pest_pred_scaled = model_pest.predict(sequence_input_pest)[0]
    pest_pred_rounded = np.round(pest_pred_scaled).astype(int)
    pest_pred_label = encoder_pest.inverse_transform(pest_pred_rounded.flatten())[0]

    return predicted_maxt, predicted_mint, pest_pred_label

# Streamlit UI
location_list = list(encoder_location.classes_)
selected_location = st.selectbox("Select a location", location_list)

if st.button("Predict"):
    try:
        max_temp, min_temp, pest = predict_based_on_location(selected_location)
        st.success(f"📍 Location: **{selected_location}**")
        st.write(f"🌡️ Predicted Max Temperature: `{max_temp:.2f}°C`")
        st.write(f"🌡️ Predicted Min Temperature: `{min_temp:.2f}°C`")
        st.write(f"🪲 Predicted Pest/Disease: `{pest}`")
    except Exception as e:
        st.error(f"Error in prediction: {e}")
