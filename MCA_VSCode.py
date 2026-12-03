import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Marketing Campaign Performance Predictor",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    revenue_model = joblib.load(
        "best_revenue_model.pkl"
    )

    classification_model = joblib.load(
        "best_profit_loss_model.pkl"
    )

    revenue_features = joblib.load(
        "revenue_model_features.pkl"
    )

    classification_features = joblib.load(
        "classification_model_features.pkl"
    )

    return (
        revenue_model,
        classification_model,
        revenue_features,
        classification_features
    )


(
    revenue_model,
    classification_model,
    revenue_features,
    classification_features
) = load_models()


# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

st.title("📊 Marketing Campaign Performance Predictor")

st.write(
    "Predict campaign Revenue and Profit/Loss performance "
    "using the trained machine-learning models."
)

st.divider()


# --------------------------------------------------
# CAMPAIGN DETAILS
# --------------------------------------------------

st.subheader("1. Campaign Information")

col1, col2, col3 = st.columns(3)

with col1:

    brand = st.selectbox(
        "Brand",
        ["Nykaa", "Purplle", "Tira"]
    )

    campaign_type = st.selectbox(
        "Campaign Type",
        [
            "Email",
            "Influencer",
            "Paid Ads",
            "SEO",
            "Social Media",
            "Unknown"
        ]
    )


with col2:

    target_audience = st.selectbox(
        "Target Audience",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Unknown",
            "Working Women",
            "Youth"
        ]
    )

    customer_segment = st.selectbox(
        "Customer Segment",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Unknown",
            "Working Women",
            "Youth"
        ]
    )


with col3:

    language = st.selectbox(
        "Language",
        [
            "Bengali",
            "English",
            "Hindi",
            "Tamil",
            "Unknown"
        ]
    )

    duration = st.slider(
        "Campaign Duration",
        min_value=5,
        max_value=30,
        value=15,
        step=1
    )


engagement_score = st.number_input(
    "Engagement Score",
    min_value=2.56,
    max_value=30.99,
    value=10.00,
    step=0.10
)


# --------------------------------------------------
# MARKETING FUNNEL
# --------------------------------------------------

st.divider()

st.subheader("2. Marketing Funnel")

col1, col2 = st.columns(2)

with col1:

    impressions = st.number_input(
        "Impressions",
        min_value=10001,
        max_value=100000,
        value=50000,
        step=100
    )

    clicks = st.number_input(
        "Clicks",
        min_value=202,
        max_value=14944,
        value=5000,
        step=10
    )


with col2:

    leads = st.number_input(
        "Leads",
        min_value=48,
        max_value=8876,
        value=2000,
        step=10
    )

    conversions = st.number_input(
        "Conversions",
        min_value=17,
        max_value=6686,
        value=1000,
        step=10
    )


# --------------------------------------------------
# MARKETING CHANNELS
# --------------------------------------------------

st.divider()

st.subheader("3. Marketing Channels")

channels = st.multiselect(
    "Select one or more channels",
    [
        "Email",
        "Facebook",
        "Google",
        "Instagram",
        "WhatsApp",
        "YouTube"
    ]
)


# --------------------------------------------------
# AUTOMATIC FEATURE ENGINEERING
# --------------------------------------------------

ctr = clicks / impressions if impressions > 0 else 0

lead_rate = leads / clicks if clicks > 0 else 0

conversion_rate = (
    conversions / leads
    if leads > 0
    else 0
)


channel_email = int("Email" in channels)
channel_facebook = int("Facebook" in channels)
channel_google = int("Google" in channels)
channel_instagram = int("Instagram" in channels)
channel_whatsapp = int("WhatsApp" in channels)
channel_youtube = int("YouTube" in channels)

channel_unknown = int(
    len(channels) == 0
)


# --------------------------------------------------
# DISPLAY CALCULATED METRICS
# --------------------------------------------------

st.divider()

st.subheader("4. Calculated Marketing Metrics")

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "CTR",
    f"{ctr * 100:.2f}%"
)

metric2.metric(
    "Lead Rate",
    f"{lead_rate * 100:.2f}%"
)

metric3.metric(
    "Conversion Rate",
    f"{conversion_rate * 100:.2f}%"
)


# --------------------------------------------------
# CREATE MODEL INPUT
# --------------------------------------------------

input_data = pd.DataFrame({

    "Duration": [duration],

    "Impressions": [impressions],

    "Clicks": [clicks],

    "Leads": [leads],

    "Conversions": [conversions],

    "Engagement_Score": [engagement_score],

    "CTR": [ctr],

    "Lead_Rate": [lead_rate],

    "Conversion_Rate": [conversion_rate],

    "Campaign_Type": [campaign_type],

    "Target_Audience": [target_audience],

    "Language": [language],

    "Customer_Segment": [customer_segment],

    "Brand": [brand],

    "Channel_Email": [channel_email],

    "Channel_Facebook": [channel_facebook],

    "Channel_Google": [channel_google],

    "Channel_Instagram": [channel_instagram],

    "Channel_Unknown": [channel_unknown],

    "Channel_WhatsApp": [channel_whatsapp],

    "Channel_YouTube": [channel_youtube]
})


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.divider()

if st.button(
    "🚀 Predict Campaign Performance",
    type="primary",
    use_container_width=True
):

    try:

        revenue_input = input_data[
            revenue_features
        ]

        classification_input = input_data[
            classification_features
        ]


        predicted_revenue = revenue_model.predict(
            revenue_input
        )[0]


        predicted_class = classification_model.predict(
            classification_input
        )[0]


        st.subheader("Prediction Results")

        result1, result2 = st.columns(2)


        with result1:

            st.metric(
                "Predicted Revenue",
                f"{predicted_revenue:,.2f}"
            )


        with result2:

            if predicted_class == 1:

                st.success(
                    "Predicted Campaign Result: PROFIT"
                )

            else:

                st.warning(
                    "Predicted Campaign Result: LOSS"
                )


    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Revenue Prediction")

    st.write(
        """
        **Selected Model:** Random Forest Regressor

        - R²: **0.7612**
        - RMSE: **240,186.77**
        - MAE: **158,232.52**
        """
    )


with col2:

    st.markdown("### Profit/Loss Classification")

    st.write(
        """
        **Selected Model:** Decision Tree Classifier

        - Loss Precision: **0.3333**
        - Loss Recall: **0.5000**
        - Loss F1-score: **0.4000**
        """
    )


st.warning(
    """
    Classification limitation: The labelled dataset contained
    only 11 Loss campaigns. Profit/Loss predictions should
    therefore be interpreted cautiously and should not be
    considered production-ready without additional Loss data.
    """
)