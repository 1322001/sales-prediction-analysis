import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- 1. MOCK DATA GENERATION ---
# (Replace this section with pd.read_csv('your_data.csv') if you have the file)
pd.read_csv(r"C:\Users\Admin\Downloads\advertising.csv\Advertising.csv")
def load_data():
    np.random.seed(42)
    data = {
        'Ad_Spend': np.random.randint(1000, 10000, 100),
        'Platform': np.random.choice(['Instagram', 'Google Ads', 'TikTok', 'Facebook'], 100),
        'Target_Segment': np.random.choice(['Gen Z', 'Millennials', 'Professionals'], 100),
        'Sales': []
    }
    # Create a synthetic relationship for the model to learn
    for i in range(100):
        base = data['Ad_Spend'][i] * 1.5
        if data['Platform'][i] == 'TikTok': base *= 1.2
        if data['Target_Segment'][i] == 'Gen Z': base *= 1.1
        data['Sales'].append(base + np.random.normal(0, 500))
    
    return pd.DataFrame(data)

df = load_data()

# --- 2. DATA PREPROCESSING ---
le_platform = LabelEncoder()
le_segment = LabelEncoder()

df['Platform_Enc'] = le_platform.fit_transform(df['Platform'])
df['Segment_Enc'] = le_segment.fit_transform(df['Target_Segment'])

X = df[['Ad_Spend', 'Platform_Enc', 'Segment_Enc']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. MODEL TRAINING ---
model = XGBRegressor(n_estimators=100, learning_rate=0.1)
model.fit(X_train, y_train)

# --- 4. STREAMLIT INTERACTIVE UI ---
st.title("🚀 Interactive Sales Predictor")
st.markdown("Adjust the marketing variables below to forecast total sales.")

# Sidebar Controls
st.sidebar.header("Campaign Inputs")
input_spend = st.sidebar.slider("Advertising Spend ($)", 0, 20000, 5000)
input_platform = st.sidebar.selectbox("Marketing Platform", le_platform.classes_)
input_segment = st.sidebar.selectbox("Target Audience", le_segment.classes_)

# Transformation for Prediction
platform_encoded = le_platform.transform([input_platform])[0]
segment_encoded = le_segment.transform([input_segment])[0]
user_input = np.array([[input_spend, platform_encoded, segment_encoded]])

# Prediction Logic
prediction = model.predict(user_input)[0]

# Display Result
st.metric(label="Predicted Sales Revenue", value=f"${prediction:,.2f}")

# --- 5. VISUALIZING IMPACT ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Feature Importance")
    # Show which factor influences sales the most
    fig, ax = plt.subplots()
    feat_importances = pd.Series(model.feature_importances_, index=['Spend', 'Platform', 'Segment'])
    feat_importances.nlargest(3).plot(kind='barh', color='skyblue')
    st.pyplot(fig)

with col2:
    st.subheader("Spend vs Sales Trend")
    fig, ax = plt.subplots()
    sns.regplot(data=df, x='Ad_Spend', y='Sales', scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    st.pyplot(fig)

st.success("Insight: Use the Feature Importance chart to identify your most efficient growth lever.")