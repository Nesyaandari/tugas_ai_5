import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Obesity Level Prediction",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B6B;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #4ECDC4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 20px 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF6B6B;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and encoders
@st.cache_resource
def load_models():
    with open('models/decision_tree_model.pkl', 'rb') as f:
        dt_model = pickle.load(f)
    with open('models/random_forest_model.pkl', 'rb') as f:
        rf_model = pickle.load(f)
    with open('models/label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open('models/target_encoder.pkl', 'rb') as f:
        target_encoder = pickle.load(f)
    return dt_model, rf_model, label_encoders, target_encoder

# Load data
@st.cache_data
def load_data():
    return pd.read_csv('ObesityDataSet_raw_and_data_sinthetic.csv')

# Main header
st.markdown('<div class="main-header">⚖️ Obesity Level Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Predict obesity levels based on eating habits & physical condition using Machine Learning</div>', unsafe_allow_html=True)

# Load resources
try:
    dt_model, rf_model, label_encoders, target_encoder = load_models()
    df = load_data()
    st.success("✅ Models loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.info("💡 Please run 'model_training.py' first to train and save the models!")
    st.stop()

# Sidebar
st.sidebar.header("🎯 Navigation")
page = st.sidebar.radio("Select Page:", ["🏠 Home", "🔮 Prediction", "📊 Data Analysis", "📈 Model Performance"])

# Obesity level descriptions
obesity_descriptions = {
    'Insufficient_Weight': '🟢 **Insufficient Weight** - BMI < 18.5',
    'Normal_Weight': '🟢 **Normal Weight** - BMI 18.5-24.9',
    'Overweight_Level_I': '🟡 **Overweight Level I** - BMI 25-27.4',
    'Overweight_Level_II': '🟡 **Overweight Level II** - BMI 27.5-29.9',
    'Obesity_Type_I': '🟠 **Obesity Type I** - BMI 30-34.9',
    'Obesity_Type_II': '🔴 **Obesity Type II** - BMI 35-39.9',
    'Obesity_Type_III': '🔴 **Obesity Type III** - BMI ≥ 40'
}

# ==========================================
# HOME PAGE
# ==========================================
if page == "🏠 Home":
    st.header("📖 About This Project")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Project Overview")
        st.write("""
        This application uses **Machine Learning** to predict obesity levels based on:
        - 🍽️ Eating habits
        - 💪 Physical activity
        - 📊 Personal measurements
        - 🚶 Lifestyle factors
        
        **Models Used:**
        - 🌳 Decision Tree Classifier
        - 🌲 Random Forest Classifier
        """)
        
    with col2:
        st.subheader("📊 Dataset Information")
        st.write(f"""
        - **Total Records:** {len(df):,}
        - **Features:** {df.shape[1] - 1}
        - **Target Classes:** {df['NObeyesdad'].nunique()}
        - **Source:** Kaggle - Obesity Levels Dataset
        """)
    
    st.subheader("🏷️ Obesity Level Categories")
    for level, desc in obesity_descriptions.items():
        st.markdown(f"- {desc}")
    
    st.subheader("📋 Features Description")
    
    feature_desc = pd.DataFrame({
        'Feature': ['Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight',
                   'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS'],
        'Description': [
            'Gender (Male/Female)',
            'Age in years',
            'Height in meters',
            'Weight in kg',
            'Family history with overweight',
            'Frequent consumption of high caloric food',
            'Frequency of consumption of vegetables',
            'Number of main meals',
            'Consumption of food between meals',
            'Smoking habit',
            'Consumption of water daily',
            'Calories consumption monitoring',
            'Physical activity frequency',
            'Time using technology devices',
            'Consumption of alcohol',
            'Transportation used'
        ]
    })
    st.dataframe(feature_desc, use_container_width=True)

# ==========================================
# PREDICTION PAGE
# ==========================================
elif page == "🔮 Prediction":
    st.header("🔮 Obesity Level Prediction")
    
    st.write("Fill in your information below to predict your obesity level:")
    
    # Create form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("👤 Personal Information")
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", min_value=10, max_value=100, value=25)
            height = st.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.70, step=0.01)
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.1)
            family_history = st.selectbox("Family History with Overweight", ["yes", "no"])
        
        with col2:
            st.subheader("🍽️ Eating Habits")
            favc = st.selectbox("Frequent consumption of high caloric food", ["yes", "no"])
            fcvc = st.slider("Frequency of vegetables consumption", 1.0, 3.0, 2.0, 0.1)
            ncp = st.slider("Number of main meals", 1.0, 4.0, 3.0, 0.1)
            caec = st.selectbox("Food between meals", ["no", "Sometimes", "Frequently", "Always"])
            smoke = st.selectbox("Do you smoke?", ["no", "yes"])
            ch2o = st.slider("Water consumption (liters/day)", 1.0, 3.0, 2.0, 0.1)
            scc = st.selectbox("Calories consumption monitoring", ["no", "yes"])
        
        with col3:
            st.subheader("💪 Physical Activity")
            faf = st.slider("Physical activity frequency (days/week)", 0.0, 3.0, 1.0, 0.1)
            tue = st.slider("Time using technology devices (hours/day)", 0.0, 2.0, 1.0, 0.1)
            calc = st.selectbox("Alcohol consumption", ["no", "Sometimes", "Frequently", "Always"])
            mtrans = st.selectbox("Transportation used", 
                                 ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"])
        
        # Model selection
        st.subheader("🤖 Select Model")
        model_choice = st.radio("Choose prediction model:", 
                               ["🌳 Decision Tree", "🌲 Random Forest"],
                               horizontal=True)
        
        submit_button = st.form_submit_button("🔮 Predict Obesity Level")
    
    if submit_button:
        # Prepare input data
        input_data = {
            'Gender': gender,
            'Age': age,
            'Height': height,
            'Weight': weight,
            'family_history_with_overweight': family_history,
            'FAVC': favc,
            'FCVC': fcvc,
            'NCP': ncp,
            'CAEC': caec,
            'SMOKE': smoke,
            'CH2O': ch2o,
            'SCC': scc,
            'FAF': faf,
            'TUE': tue,
            'CALC': calc,
            'MTRANS': mtrans
        }
        
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in label_encoders.keys():
            if col in input_df.columns:
                input_df[col] = label_encoders[col].transform(input_df[col])
        
        # Make prediction
        if "Decision Tree" in model_choice:
            prediction = dt_model.predict(input_df)[0]
            prediction_proba = dt_model.predict_proba(input_df)[0]
            model_name = "Decision Tree"
        else:
            prediction = rf_model.predict(input_df)[0]
            prediction_proba = rf_model.predict_proba(input_df)[0]
            model_name = "Random Forest"
        
        predicted_class = target_encoder.inverse_transform([prediction])[0]
        
        # Calculate BMI
        bmi = weight / (height ** 2)
        
        # Display results
        st.success("✅ Prediction Complete!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f'<div class="prediction-box">🎯 Predicted Obesity Level<br>{predicted_class}</div>', 
                       unsafe_allow_html=True)
            st.markdown(obesity_descriptions.get(predicted_class, ""))
            st.metric("📊 Your BMI", f"{bmi:.2f}")
            st.info(f"🤖 Model Used: **{model_name}**")
        
        with col2:
            # Probability chart
            proba_df = pd.DataFrame({
                'Class': target_encoder.classes_,
                'Probability': prediction_proba * 100
            }).sort_values('Probability', ascending=True)
            
            fig = px.bar(proba_df, x='Probability', y='Class', orientation='h',
                        title='Prediction Probabilities (%)',
                        color='Probability',
                        color_continuous_scale='RdYlGn_r')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Health recommendations
        st.subheader("💡 Health Recommendations")
        
        if 'Obesity' in predicted_class:
            st.warning("""
            ⚠️ **Your obesity level requires attention:**
            - 🏃 Increase physical activity to at least 150 minutes/week
            - 🥗 Adopt a balanced, calorie-controlled diet
            - 💧 Drink at least 2 liters of water daily
            - 👨‍⚕️ Consult with a healthcare professional
            - 📱 Reduce screen time and sedentary behavior
            """)
        elif 'Overweight' in predicted_class:
            st.info("""
            ℹ️ **You're slightly overweight. Consider:**
            - 🚶 Regular walking or jogging
            - 🥦 Increase vegetable consumption
            - 🍬 Reduce high-calorie food intake
            - ⚖️ Monitor your weight regularly
            """)
        else:
            st.success("""
            ✅ **Great! Maintain your healthy lifestyle:**
            - 💪 Continue regular physical activity
            - 🥗 Keep eating balanced meals
            - 💧 Stay hydrated
            - 😴 Get adequate sleep
            """)

# ==========================================
# DATA ANALYSIS PAGE
# ==========================================
elif page == "📊 Data Analysis":
    st.header("📊 Dataset Analysis & Insights")
    
    tab1, tab2, tab3 = st.tabs(["📈 Overview", "🔍 Feature Analysis", "📊 Correlations"])
    
    with tab1:
        st.subheader("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Features", df.shape[1] - 1)
        with col3:
            st.metric("Classes", df['NObeyesdad'].nunique())
        with col4:
            st.metric("Complete Records", f"{df.dropna().shape[0]:,}")
        
        st.subheader("📋 Sample Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("🎯 Target Distribution")
        target_dist = df['NObeyesdad'].value_counts().reset_index()
        target_dist.columns = ['Obesity Level', 'Count']
        
        fig = px.pie(target_dist, values='Count', names='Obesity Level',
                    title='Distribution of Obesity Levels',
                    color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("🔍 Feature Distribution Analysis")
        
        # Numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_feature = st.selectbox("Select feature to analyze:", numeric_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x=selected_feature, nbins=30,
                             title=f'Distribution of {selected_feature}',
                             color_discrete_sequence=['#FF6B6B'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df, y=selected_feature, x='NObeyesdad',
                        title=f'{selected_feature} by Obesity Level',
                        color='NObeyesdad')
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("📊 Feature Correlations")
        
        # Select only numeric columns for correlation
        numeric_df = df.select_dtypes(include=[np.number])
        
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(corr_matrix,
                       text_auto='.2f',
                       aspect='auto',
                       color_continuous_scale='RdBu_r',
                       title='Feature Correlation Heatmap')
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance if available
        try:
            feature_imp = pd.read_csv('models/feature_importance.csv')
            st.subheader("🌟 Feature Importance (Random Forest)")
            
            fig = px.bar(feature_imp.head(10), x='Importance', y='Feature',
                        orientation='h',
                        title='Top 10 Most Important Features',
                        color='Importance',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        except:
            pass

# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================
elif page == "📈 Model Performance":
    st.header("📈 Model Performance Comparison")
    
    # Load feature importance
    try:
        feature_imp = pd.read_csv('models/feature_importance.csv')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🌳 Decision Tree")
            st.info("""
            **Advantages:**
            - Easy to interpret and visualize
            - Fast training and prediction
            - Works well with both categorical and numerical data
            
            **Disadvantages:**
            - Prone to overfitting
            - Sensitive to small data variations
            """)
        
        with col2:
            st.subheader("🌲 Random Forest")
            st.info("""
            **Advantages:**
            - More accurate than single decision tree
            - Reduces overfitting through ensemble learning
            - Handles missing values well
            
            **Disadvantages:**
            - Slower than decision tree
            - Less interpretable
            """)
        
        st.subheader("🌟 Feature Importance Analysis")
        
        fig = px.bar(feature_imp.head(15), x='Importance', y='Feature',
                    orientation='h',
                    title='Top 15 Most Important Features for Prediction',
                    color='Importance',
                    color_continuous_scale='Plasma')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("💡 Insights from Feature Importance")
        
        top_3 = feature_imp.head(3)['Feature'].tolist()
        st.write(f"""
        The top 3 most important features for predicting obesity levels are:
        1. **{top_3[0]}** - The most significant predictor
        2. **{top_3[1]}** - Second most influential factor
        3. **{top_3[2]}** - Third key indicator
        
        These features have the greatest impact on determining a person's obesity level classification.
        """)
        
    except Exception as e:
        st.warning("⚠️ Feature importance data not available. Please run model training first.")
    
    st.subheader("🎯 How to Use This System")
    st.write("""
    1. **Collect Data**: Gather information about eating habits, physical activity, and measurements
    2. **Input Data**: Enter the collected data in the Prediction page
    3. **Select Model**: Choose between Decision Tree or Random Forest
    4. **Get Prediction**: Receive obesity level classification with recommendations
    5. **Take Action**: Follow the health recommendations provided
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Made with ❤️ using Streamlit | Dataset from Kaggle</p>
        <p>⚠️ Disclaimer: This is an educational project. Please consult healthcare professionals for medical advice.</p>
    </div>
""", unsafe_allow_html=True)