
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Rain Tomorrow | Weather AI",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F2F6FC;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #102A43, #176B87);
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 37px;
    font-weight: 750;
}

.hero p {
    color: #D9EAF5;
    font-size: 15px;
}

.section-heading {
    color: #17324D;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

div[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border: 1px solid #E1EAF2;
    border-radius: 18px;
}

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #176B87, #2496B5);
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: 650;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #102A43;
    color: white;
}

.result-card {
    background: white;
    padding: 30px;
    border-radius: 20px;
    border: 1px solid #DFE8F0;
    text-align: center;
    margin-top: 20px;
}

.result-title {
    font-size: 32px;
    font-weight: 750;
}

.rain-text {
    color: #1684B5;
}

.clear-text {
    color: #16865D;
}

.maybe-text {
    color: #B7791F;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    margin-top: 35px;
    border-top: 1px solid #DFE8F0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():

    model_path = BASE_DIR / "rain_tomorrow_classifier.joblib"

    return joblib.load(model_path)


try:

    model = load_model()

    feature_names = list(model.feature_names_in_)

    # The dropdown options come straight from the trained model's
    # encoder, so the app no longer needs the big CSV file.
    # Order = Location, WindGustDir, WindDir9am, WindDir3pm, RainToday
    _encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["onehot"]
    )
    _cats = [list(c) for c in _encoder.categories_]

except Exception as e:

    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()


locations = _cats[0]

wind_gust_directions = _cats[1]
wind_9am_directions = _cats[2]
wind_3pm_directions = _cats[3]


# ==========================================
# 4. HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🌧️ Rain Tomorrow Predictor</h1>

    <p>
        Smart weather prediction powered by
        Machine Learning and Random Forest Classification.
    </p>

    <p>
        Discover whether rainfall is predicted for tomorrow
        using today's weather conditions.
    </p>

</div>
""", unsafe_allow_html=True)


st.caption(
    "ℹ️ The model was trained on historical weather from Australian "
    "weather stations, so it only works for the Australian locations "
    "in the list. It is an educational data-mining project, not a live "
    "weather forecast."
)


# ==========================================
# 5. PREDICTION MODE
# ==========================================

st.markdown(
    '<div class="section-heading">Choose Prediction Mode</div>',
    unsafe_allow_html=True
)

mode = st.radio(
    "Select how you want to enter weather information:",
    ["⚡ Quick Prediction", "🌦️ Advanced Prediction"],
    horizontal=True,
    label_visibility="collapsed"
)

quick_mode = mode == "⚡ Quick Prediction"


if quick_mode:

    st.info(
        "Quick mode requires only 8 inputs. "
        "Other features are automatically handled by "
        "the trained preprocessing pipeline."
    )

else:

    st.info(
        "Advanced mode allows you to enter all 22 "
        "features used during model training."
    )


# ==========================================
# 6. CREATE INPUT FORM
# ==========================================

st.markdown(
    '<div class="section-heading">🌍 Weather Information</div>',
    unsafe_allow_html=True
)

# Start with missing values for all features.
# The trained pipeline handles these using its
# existing median and most-frequent imputers.

input_values = {
    feature: np.nan for feature in feature_names
}


with st.form("weather_form"):

    # --------------------------------------
    # LOCATION AND MONTH
    # --------------------------------------

    st.subheader("📍 Location and Date")

    col1, col2 = st.columns(2)

    with col1:

        location = st.selectbox(
            "Weather Location",
            locations
        )

    with col2:

        month = st.selectbox(
            "Month",
            list(range(1, 13)),
            format_func=lambda x: pd.Timestamp(
                year=2024,
                month=x,
                day=1
            ).strftime("%B")
        )

    input_values["Location"] = location
    input_values["Month"] = month

    st.divider()

    # ======================================
    # QUICK PREDICTION INPUTS
    # ======================================

    if quick_mode:

        st.subheader("🌤️ Essential Weather Conditions")

        c1, c2 = st.columns(2)

        with c1:

            humidity_3pm = st.number_input(
                "Humidity at 3 PM (%)",
                min_value=0.0,
                max_value=100.0,
                value=60.0
            )

            wind_gust_speed = st.number_input(
                "Wind Gust Speed (km/h)",
                min_value=0.0,
                value=35.0
            )

            pressure_3pm = st.number_input(
                "Pressure at 3 PM (hPa)",
                value=1012.0
            )

            temp_3pm = st.number_input(
                "Temperature at 3 PM (°C)",
                value=24.0
            )

        with c2:

            sunshine = st.number_input(
                "Sunshine (hours)",
                min_value=0.0,
                max_value=24.0,
                value=7.0
            )

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                value=0.0
            )

            pressure_9am = st.number_input(
                "Pressure at 9 AM (hPa)",
                value=1015.0
            )

            cloud_3pm = st.number_input(
                "Cloud at 3 PM (oktas)",
                min_value=0.0,
                max_value=8.0,
                value=4.0
            )

        input_values.update({

            "Humidity3pm": humidity_3pm,
            "WindGustSpeed": wind_gust_speed,
            "Pressure3pm": pressure_3pm,
            "Temp3pm": temp_3pm,
            "Sunshine": sunshine,
            "Rainfall": rainfall,
            "Pressure9am": pressure_9am,
            "Cloud3pm": cloud_3pm,

            # In the dataset, "rain today" means 1 mm or more
            "RainToday": "Yes" if rainfall >= 1 else "No"

        })

    # ======================================
    # ADVANCED PREDICTION INPUTS
    # ======================================

    else:

        # ----------------------------------
        # TEMPERATURE
        # ----------------------------------

        st.subheader("🌡️ Temperature Details")

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            min_temp = st.number_input(
                "Minimum Temperature (°C)",
                value=15.0
            )

        with c2:

            max_temp = st.number_input(
                "Maximum Temperature (°C)",
                value=25.0
            )

        with c3:

            temp_9am = st.number_input(
                "Temperature at 9 AM (°C)",
                value=20.0
            )

        with c4:

            temp_3pm = st.number_input(
                "Temperature at 3 PM (°C)",
                value=24.0
            )

        input_values.update({

            "MinTemp": min_temp,
            "MaxTemp": max_temp,
            "Temp9am": temp_9am,
            "Temp3pm": temp_3pm

        })

        st.divider()

        # ----------------------------------
        # RAINFALL AND HUMIDITY
        # ----------------------------------

        st.subheader("🌧️ Rainfall and Humidity")

        c1, c2 = st.columns(2)

        with c1:

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                value=0.0
            )

            rain_today = st.selectbox(
                "Did it rain today?",
                ["No", "Yes"]
            )

            humidity_9am = st.number_input(
                "Humidity at 9 AM (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            humidity_3pm = st.number_input(
                "Humidity at 3 PM (%)",
                min_value=0.0,
                max_value=100.0,
                value=50.0
            )

        with c2:

            evaporation = st.number_input(
                "Evaporation (mm)",
                min_value=0.0,
                value=5.0
            )

            sunshine = st.number_input(
                "Sunshine (hours)",
                min_value=0.0,
                max_value=24.0,
                value=7.0
            )

            pressure_9am = st.number_input(
                "Pressure at 9 AM (hPa)",
                value=1015.0
            )

            pressure_3pm = st.number_input(
                "Pressure at 3 PM (hPa)",
                value=1012.0
            )

        input_values.update({

            "Rainfall": rainfall,
            "RainToday": rain_today,
            "Humidity9am": humidity_9am,
            "Humidity3pm": humidity_3pm,
            "Evaporation": evaporation,
            "Sunshine": sunshine,
            "Pressure9am": pressure_9am,
            "Pressure3pm": pressure_3pm

        })

        st.divider()

        # ----------------------------------
        # CLOUD CONDITIONS
        # ----------------------------------

        st.subheader("☁️ Cloud Conditions")

        c1, c2 = st.columns(2)

        with c1:

            cloud_9am = st.number_input(
                "Cloud at 9 AM (oktas)",
                min_value=0.0,
                max_value=8.0,
                value=4.0
            )

        with c2:

            cloud_3pm = st.number_input(
                "Cloud at 3 PM (oktas)",
                min_value=0.0,
                max_value=8.0,
                value=4.0
            )

        input_values.update({

            "Cloud9am": cloud_9am,
            "Cloud3pm": cloud_3pm

        })

        st.divider()

        # ----------------------------------
        # WIND CONDITIONS
        # ----------------------------------

        st.subheader("💨 Wind Conditions")

        c1, c2 = st.columns(2)

        with c1:

            wind_gust_dir = st.selectbox(
                "Wind Gust Direction",
                wind_gust_directions
            )

            wind_gust_speed = st.number_input(
                "Wind Gust Speed (km/h)",
                min_value=0.0,
                value=35.0
            )

            wind_dir_9am = st.selectbox(
                "Wind Direction at 9 AM",
                wind_9am_directions
            )

            wind_speed_9am = st.number_input(
                "Wind Speed at 9 AM (km/h)",
                min_value=0.0,
                value=10.0
            )

        with c2:

            wind_dir_3pm = st.selectbox(
                "Wind Direction at 3 PM",
                wind_3pm_directions
            )

            wind_speed_3pm = st.number_input(
                "Wind Speed at 3 PM (km/h)",
                min_value=0.0,
                value=15.0
            )

        input_values.update({

            "WindGustDir": wind_gust_dir,
            "WindGustSpeed": wind_gust_speed,
            "WindDir9am": wind_dir_9am,
            "WindDir3pm": wind_dir_3pm,
            "WindSpeed9am": wind_speed_9am,
            "WindSpeed3pm": wind_speed_3pm

        })

    st.divider()

    # --------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------

    predict_button = st.form_submit_button(
        "🌦️  Predict Tomorrow's Weather",
        width="stretch"
    )


# ==========================================
# 7. VALIDATE AND PREDICT
# ==========================================

if predict_button:

    if "MinTemp" in input_values and pd.notna(input_values["MinTemp"]):

        if input_values["MinTemp"] > input_values["MaxTemp"]:

            st.error(
                "Minimum temperature cannot exceed maximum temperature."
            )
            st.stop()

    if input_values["Cloud9am"] is not np.nan and pd.notna(input_values["Cloud9am"]):

        if input_values["Cloud9am"] > 8:
            st.error("Cloud at 9 AM must be between 0 and 8.")
            st.stop()

    if pd.notna(input_values["Cloud3pm"]):

        if input_values["Cloud3pm"] > 8:
            st.error("Cloud at 3 PM must be between 0 and 8.")
            st.stop()

    try:

        # Arrange features in the exact training order
        input_data = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        # Get prediction
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        rain_probability = probabilities[
            classes.index(1)
        ]

        no_rain_probability = probabilities[
            classes.index(0)
        ]

        # ==================================
        # 8. DISPLAY RESULTS
        # ==================================

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">'
            '📊 Prediction Results'
            '</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.markdown("""
            <div class="result-card">
                <div style="font-size:60px;">🌧️</div>
                <div class="result-title rain-text">
                    Rain Tomorrow!
                </div>
                <p>Rainfall is predicted by the trained model.</p>
            </div>
            """, unsafe_allow_html=True)

        elif rain_probability >= 0.35:

            st.markdown("""
            <div class="result-card">
                <div style="font-size:60px;">🌦️</div>
                <div class="result-title maybe-text">
                    Rain Is Possible
                </div>
                <p>The model leans towards no rain, but the chance of
                rain is noticeable. Take an umbrella to be safe.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div style="font-size:60px;">☀️</div>
                <div class="result-title clear-text">
                    No Rain Tomorrow!
                </div>
                <p>No rainfall is predicted by the trained model.</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "🌧️ Rain Probability",
                f"{rain_probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "☀️ No Rain Probability",
                f"{no_rain_probability * 100:.2f}%"
            )

        st.write("Rain probability")

        st.progress(float(rain_probability))

        if quick_mode:

            st.caption(
                "Quick mode uses the model's trained imputers "
                "for the weather features you did not enter. "
                "Its estimate may be less reliable than "
                "Advanced mode."
            )

        else:

            st.caption(
                "Advanced mode uses all 22 supplied weather features."
            )

        with st.expander("View submitted weather information"):

            st.dataframe(
                input_data,
                width="stretch"
            )

    except Exception as e:

        st.error(
            "Prediction could not be completed. "
            "Please check your inputs and model compatibility."
        )

        st.code(str(e))


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("""
<div class="footer">

    <b>Rain Tomorrow Predictor</b><br>

    Machine Learning | Random Forest Classification<br>

    Data Mining Project

</div>
""", unsafe_allow_html=True)
