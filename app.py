"""
OBESITY LEVEL PREDICTION - WEB APPLICATION
===========================================
Aplikasi web untuk prediksi tingkat obesitas menggunakan Machine Learning

Author: Your Name
Dataset: Kaggle - Obesity Levels Dataset
Models: Decision Tree & Random Forest
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ========================================
# PAGE CONFIGURATION
# ========================================
st.set_page_config(
    page_title="Obesity Prediction System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================================
# CUSTOM CSS STYLING
# ========================================
st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Headers */
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        color: white;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        padding: 20px;
        margin-bottom: 10px;
    }
    
    .sub-header {
        font-size: 1.3rem;
        text-align: center;
        color: #E0E0E0;
        margin-bottom: 30px;
    }
    
    /* Prediction result box */
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 20px;
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin: 20px 0;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        text-align: center;
        margin: 10px 0;
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 10px;
        padding: 15px;
        font-size: 1.1rem;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 7px 20px rgba(0,0,0,0.3);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(255, 255, 255, 0.9);
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #667eea;
        margin: 10px 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: white;
        margin-top: 50px;
    }
    </style>
""", unsafe_allow_html=True)

# ========================================
# LOAD MODELS & DATA
# ========================================
@st.cache_resource
def load_models():
    """Load trained models and encoders"""
    try:
        with open('models/dt_model.pkl', 'rb') as f:
            dt_model = pickle.load(f)
        with open('models/rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        with open('models/label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
        with open('models/target_encoder.pkl', 'rb') as f:
            target_encoder = pickle.load(f)
        return dt_model, rf_model, label_encoders, target_encoder, None
    except Exception as e:
        return None, None, None, None, str(e)

@st.cache_data
def load_dataset():
    """Load original dataset"""
    try:
        df = pd.read_csv('ObesityDataSet_raw_and_data_sinthetic.csv')
        return df, None
    except Exception as e:
        return None, str(e)

# ========================================
# LOAD RESOURCES
# ========================================
dt_model, rf_model, label_encoders, target_encoder, model_error = load_models()
df, data_error = load_dataset()

# ========================================
# HEADER
# ========================================
st.markdown('<div class="main-header">⚖️ Obesity Level Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">🤖 AI-Powered Health Assessment using Machine Learning</div>', unsafe_allow_html=True)

# Check if models loaded successfully
if model_error:
    st.error(f"""
    ❌ **Error Loading Models**: {model_error}
    
    **Please follow these steps:**
    1. Make sure you have run: `python train_model.py`
    2. Check if 'models/' folder exists with all .pkl files
    3. Restart the Streamlit app
    """)
    st.stop()

if data_error:
    st.error(f"""
    ❌ **Error Loading Dataset**: {data_error}
    
    **Please make sure:**
    - Dataset file 'ObesityDataSet_raw_and_data_sinthetic.csv' is in the same folder
    """)
    st.stop()

st.success("✅ All models and data loaded successfully!")

# ========================================
# SIDEBAR NAVIGATION
# ========================================
st.sidebar.title("🧭 Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Choose a page:",
    ["🏠 Home", "🔮 Predict", "📊 Dataset Analysis", "📈 Model Performance", "ℹ️ About"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.info("""
    **Quick Guide:**
    - 🏠 Learn about the system
    - 🔮 Make predictions
    - 📊 Explore the data
    - 📈 Compare models
    - ℹ️ Get more info
""")

# Obesity level info
obesity_info = {
    'Insufficient_Weight': {'emoji': '🟢', 'level': 'Insufficient Weight', 'bmi': 'BMI < 18.5', 'color': '#4CAF50'},
    'Normal_Weight': {'emoji': '🟢', 'level': 'Normal Weight', 'bmi': 'BMI 18.5-24.9', 'color': '#8BC34A'},
    'Overweight_Level_I': {'emoji': '🟡', 'level': 'Overweight Level I', 'bmi': 'BMI 25-27.4', 'color': '#FFC107'},
    'Overweight_Level_II': {'emoji': '🟡', 'level': 'Overweight Level II', 'bmi': 'BMI 27.5-29.9', 'color': '#FF9800'},
    'Obesity_Type_I': {'emoji': '🟠', 'level': 'Obesity Type I', 'bmi': 'BMI 30-34.9', 'color': '#FF5722'},
    'Obesity_Type_II': {'emoji': '🔴', 'level': 'Obesity Type II', 'bmi': 'BMI 35-39.9', 'color': '#F44336'},
    'Obesity_Type_III': {'emoji': '🔴', 'level': 'Obesity Type III', 'bmi': 'BMI ≥ 40', 'color': '#B71C1C'}
}

# ========================================
# PAGE: HOME
# ========================================
if page == "🏠 Home":
    st.markdown("## 👋 Welcome to Obesity Prediction System")
    
    # Introduction
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>🎯 What is This System?</h3>
        <p style="font-size: 1.1rem;">
        This is an <b>AI-powered web application</b> that predicts your obesity level based on 
        your eating habits, physical activity, and lifestyle factors. Using <b>Machine Learning</b> 
        algorithms, it provides accurate predictions and personalized health recommendations.
        </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <h3>🤖 Machine Learning Models</h3>
        <ul style="font-size: 1.05rem;">
            <li><b>🌳 Decision Tree Classifier</b> - Fast and interpretable</li>
            <li><b>🌲 Random Forest Classifier</b> - High accuracy ensemble method</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>📊 Dataset</h2>
            <h1 style="color: #667eea;">2,111</h1>
            <p>Total Records</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
            <h2>🎯 Classes</h2>
            <h1 style="color: #f5576c;">7</h1>
            <p>Obesity Levels</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Features
    st.markdown("### 📋 Input Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **👤 Personal Info**
        - Gender
        - Age
        - Height
        - Weight
        - Family history
        """)
    
    with col2:
        st.markdown("""
        **🍽️ Eating Habits**
        - High caloric food
        - Vegetable intake
        - Main meals count
        - Snacking frequency
        - Water consumption
        """)
    
    with col3:
        st.markdown("""
        **💪 Lifestyle**
        - Physical activity
        - Technology usage
        - Smoking habit
        - Alcohol consumption
        - Transportation mode
        """)
    
    # Obesity levels
    st.markdown("### 🏷️ Obesity Level Categories")
    
    for key, info in obesity_info.items():
        st.markdown(f"""
        <div style="background: {info['color']}; color: white; padding: 10px; border-radius: 10px; margin: 5px 0;">
            {info['emoji']} <b>{info['level']}</b> - {info['bmi']}
        </div>
        """, unsafe_allow_html=True)
    
    # Call to action
    st.markdown("---")
    st.markdown("### 🚀 Ready to Get Started?")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔮 Start Prediction Now!", use_container_width=True):
            st.session_state.page = "🔮 Predict"
            st.rerun()

# ========================================
# PAGE: PREDICTION
# ========================================
elif page == "🔮 Predict":
    st.markdown("## 🔮 Obesity Level Prediction")
    st.write("Fill in your information below to get your obesity level prediction with AI.")
    
    # Create form
    with st.form("prediction_form"):
        st.markdown("### 📝 Enter Your Information")
        
        col1, col2, col3 = st.columns(3)
        
        # Column 1: Personal Info
        with col1:
            st.markdown("#### 👤 Personal Information")
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.slider("Age (years)", 10, 100, 25)
            height = st.number_input("Height (meters)", 1.0, 2.5, 1.70, 0.01, 
                                    help="Example: 1.70 for 170cm")
            weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0, 0.5)
            family_history = st.selectbox("Family History with Overweight", 
                                         ["yes", "no"])
        
        # Column 2: Eating Habits
        with col2:
            st.markdown("#### 🍽️ Eating Habits")
            favc = st.selectbox("Frequent consumption of high caloric food", 
                               ["yes", "no"])
            fcvc = st.slider("Vegetable consumption frequency", 1.0, 3.0, 2.0, 0.1,
                           help="1=Never, 2=Sometimes, 3=Always")
            ncp = st.slider("Number of main meals per day", 1.0, 4.0, 3.0, 0.1)
            caec = st.selectbox("Food between meals", 
                               ["no", "Sometimes", "Frequently", "Always"])
            smoke = st.selectbox("Do you smoke?", ["no", "yes"])
            ch2o = st.slider("Daily water consumption (liters)", 1.0, 3.0, 2.0, 0.1)
            scc = st.selectbox("Do you monitor calories?", ["no", "yes"])
        
        # Column 3: Physical Activity & Lifestyle
        with col3:
            st.markdown("#### 💪 Physical Activity & Lifestyle")
            faf = st.slider("Physical activity frequency (days/week)", 
                          0.0, 3.0, 1.0, 0.1)
            tue = st.slider("Time using technology (hours/day)", 
                          0.0, 2.0, 1.0, 0.1)
            calc = st.selectbox("Alcohol consumption", 
                               ["no", "Sometimes", "Frequently", "Always"])
            mtrans = st.selectbox("Main transportation", 
                                 ["Public_Transportation", "Walking", 
                                  "Automobile", "Motorbike", "Bike"])
        
        st.markdown("---")
        
        # Model selection
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("#### 🤖 Select AI Model")
            model_choice = st.radio(
                "Choose prediction model:",
                ["🌳 Decision Tree (Fast & Interpretable)", 
                 "🌲 Random Forest (High Accuracy)"],
                horizontal=False
            )
        
        # Submit button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            submit = st.form_submit_button("🔮 Predict My Obesity Level", 
                                          use_container_width=True)
    
    # Process prediction
    if submit:
        with st.spinner("🤖 AI is analyzing your data..."):
            # Prepare input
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
            
            # Encode
            for col in label_encoders.keys():
                if col in input_df.columns:
                    try:
                        input_df[col] = label_encoders[col].transform(input_df[col])
                    except:
                        st.error(f"Error encoding {col}")
            
            # Predict
            if "Decision Tree" in model_choice:
                prediction = dt_model.predict(input_df)[0]
                prediction_proba = dt_model.predict_proba(input_df)[0]
                model_name = "Decision Tree"
                model_icon = "🌳"
            else:
                prediction = rf_model.predict(input_df)[0]
                prediction_proba = rf_model.predict_proba(input_df)[0]
                model_name = "Random Forest"
                model_icon = "🌲"
            
            predicted_class = target_encoder.inverse_transform([prediction])[0]
            confidence = prediction_proba[prediction] * 100
            
            # Calculate BMI
            bmi = weight / (height ** 2)
        
        # Display results
        st.success("✅ Prediction Complete!")
        
        st.markdown("---")
        st.markdown("## 🎯 Your Results")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Prediction box
            info = obesity_info.get(predicted_class, {})
            st.markdown(f"""
            <div style="background: {info.get('color', '#667eea')}; padding: 30px; 
                        border-radius: 20px; text-align: center; color: white;
                        box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
                <h1 style="font-size: 3rem; margin: 0;">{info.get('emoji', '⚖️')}</h1>
                <h2 style="margin: 10px 0;">Predicted Obesity Level</h2>
                <h1 style="font-size: 2rem; margin: 10px 0;">{info.get('level', predicted_class)}</h1>
                <p style="font-size: 1.2rem; margin: 5px 0;">{info.get('bmi', '')}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # BMI and confidence
            st.markdown("<br>", unsafe_allow_html=True)
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>📊 Your BMI</h3>
                    <h1 style="color: {info.get('color', '#667eea')};">{bmi:.2f}</h1>
                </div>
                """, unsafe_allow_html=True)
            
            with col_b:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🎯 Confidence</h3>
                    <h1 style="color: {info.get('color', '#667eea')};">{confidence:.1f}%</h1>
                </div>
                """, unsafe_allow_html=True)
            
            st.info(f"{model_icon} **Model Used:** {model_name}")
        
        with col2:
            # Probability chart
            proba_df = pd.DataFrame({
                'Obesity Level': target_encoder.classes_,
                'Probability': prediction_proba * 100
            }).sort_values('Probability', ascending=True)
            
            fig = px.bar(proba_df, y='Obesity Level', x='Probability',
                        orientation='h',
                        title='🎯 Prediction Probabilities for All Classes',
                        color='Probability',
                        color_continuous_scale='RdYlGn_r',
                        text='Probability')
            
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(height=500, showlegend=False,
                            xaxis_title="Probability (%)",
                            yaxis_title="")
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Health recommendations
        st.markdown("---")
        st.markdown("## 💡 Health Recommendations")
        
        if 'Obesity' in predicted_class:
            st.error("""
            ### ⚠️ Your obesity level requires immediate attention!
            
            **Recommended Actions:**
            - 🏃 **Exercise:** Aim for at least 150 minutes of moderate activity per week
            - 🥗 **Diet:** Adopt a balanced, calorie-controlled diet with more vegetables
            - 💧 **Hydration:** Drink at least 2-3 liters of water daily
            - 👨‍⚕️ **Medical:** Consult with a healthcare professional or nutritionist
            - 📱 **Lifestyle:** Reduce screen time and sedentary behavior
            - 😴 **Sleep:** Ensure 7-9 hours of quality sleep per night
            - 🚶 **Daily:** Take at least 10,000 steps per day
            """)
        elif 'Overweight' in predicted_class:
            st.warning("""
            ### ⚡ You're slightly overweight. Let's work on it!
            
            **Suggested Improvements:**
            - 🚶 **Activity:** Regular walking or light jogging 30 min/day
            - 🥦 **Vegetables:** Increase vegetable portions in every meal
            - 🍬 **Snacks:** Reduce high-calorie snacks and beverages
            - ⚖️ **Monitoring:** Track your weight weekly
            - 🏊 **Sports:** Try swimming, cycling, or team sports
            - 🥤 **Drinks:** Replace sugary drinks with water or tea
            """)
        elif 'Insufficient' in predicted_class:
            st.info("""
            ### 📈 You're underweight. Let's build healthy mass!
            
            **Recommendations:**
            - 🍗 **Nutrition:** Increase calorie intake with nutritious foods
            - 💪 **Strength:** Focus on strength training exercises
            - 🥜 **Protein:** Include more protein-rich foods in your diet
            - 👨‍⚕️ **Checkup:** Consult doctor to rule out underlying conditions
            - 🍽️ **Meals:** Eat more frequent, smaller meals throughout the day
            - 🥛 **Supplements:** Consider nutritional supplements if needed
            """)
        else:
            st.success("""
            ### ✅ Excellent! You're at a healthy weight!
            
            **Maintain Your Lifestyle:**
            - 💪 **Stay Active:** Continue your current exercise routine
            - 🥗 **Balanced Diet:** Keep eating nutritious, balanced meals
            - 💧 **Hydrate:** Maintain good water intake
            - 😴 **Rest:** Get adequate sleep (7-9 hours)
            - 🧘 **Mental Health:** Practice stress management
            - 📊 **Monitor:** Regular health checkups
            """)
        
        # Download results
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            results_data = f"""
            OBESITY PREDICTION RESULTS
            ==========================
            
            Personal Information:
            - Gender: {gender}
            - Age: {age} years
            - Height: {height} m
            - Weight: {weight} kg
            - BMI: {bmi:.2f}
            
            Prediction:
            - Obesity Level: {predicted_class}
            - Confidence: {confidence:.2f}%
            - Model Used: {model_name}
            
            Generated by Obesity Prediction System
            """
            
            st.download_button(
                label="📥 Download Full Report",
                data=results_data,
                file_name="obesity_prediction_report.txt",
                mime="text/plain",
                use_container_width=True
            )

# ========================================
# PAGE: DATASET ANALYSIS
# ========================================
elif page == "📊 Dataset Analysis":
    st.markdown("## 📊 Dataset Analysis & Insights")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🎯 Target Analysis", 
                                       "🔍 Feature Analysis", "📊 Correlations"])
    
    with tab1:
        st.markdown("### 📋 Dataset Overview")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>📊 Records</h3>
                <h1 style="color: #667eea;">{:,}</h1>
            </div>
            """.format(len(df)), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>🎯 Features</h3>
                <h1 style="color: #f5576c;">{}</h1>
            </div>
            """.format(df.shape[1] - 1), unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3>🏷️ Classes</h3>
                <h1 style="color: #4CAF50;">{}</h1>
            </div>
            """.format(df['NObeyesdad'].nunique()), unsafe_allow_html=True)
        
        with col4:
            missing = df.isnull().sum().sum()
            st.markdown("""
            <div class="metric-card">
                <h3>✅ Complete</h3>
                <h1 style="color: #FF9800;">{}</h1>
            </div>
            """.format("Yes" if missing == 0 else "No"), unsafe_allow_html=True)
        
        # Sample data
        st.markdown("### 👁️ Sample Data")
        st.dataframe(df.head(20), use_container_width=True, height=400)
        
        # Statistics
        st.markdown("### 📊 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
    
    with tab2:
        st.markdown("### 🎯 Target Variable Analysis")
        
        # Distribution
        target_counts = df['NObeyesdad'].value_counts().reset_index()
        target_counts.columns = ['Obesity Level', 'Count']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fig = px.pie(target_counts, values='Count', names='Obesity Level',
                        title='Distribution of Obesity Levels',
                        color_discrete_sequence=px.colors.qualitative.Set3)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Bar chart
            fig = px.bar(target_counts, x='Obesity Level', y='Count',
                        title='Count by Obesity Level',
                        color='Count',
                        color_continuous_scale='Viridis')
            fig.update_layout(height=500, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Percentage table
        target_counts['Percentage'] = (target_counts['Count'] / target_counts['Count'].sum() * 100).round(2)
        st.markdown("### 📋 Detailed Distribution")
        st.dataframe(target_counts, use_container_width=True)
    
    with tab3:
        st.markdown("### 🔍 Feature Distribution Analysis")
        
        # Select feature
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_feature = st.selectbox("Select a feature to analyze:", numeric_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Histogram
            fig = px.histogram(df, x=selected_feature, nbins=30,
                             title=f'Distribution of {selected_feature}',
                             color_discrete_sequence=['#667eea'])
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistics
            st.markdown(f"**Statistics for {selected_feature}:**")
            stats = df[selected_feature].describe()
            st.write(stats)
        
        with col2:
            # Box plot by target
            fig = px.box(df, y=selected_feature, x='NObeyesdad',
                        title=f'{selected_feature} by Obesity Level',
                        color='NObeyesdad')
            fig.update_layout(height=400, showlegend=False)
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
            
            # Violin plot
            fig = px.violin(df, y=selected_feature, x='NObeyesdad',
                          title=f'{selected_feature} Distribution',
                          color='NObeyesdad', box=True)
            fig.update_layout(height=400, showlegend=False)
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### 📊 Feature Correlations")
        
        # Correlation matrix
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        # Heatmap
        fig = px.imshow(corr_matrix,
                       text_auto='.2f',
                       aspect='auto',
                       color_continuous_scale='RdBu_r',
                       title='Feature Correlation Heatmap')
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        try:
            feat_imp = pd.read_csv('models/feature_importance.csv')
            st.markdown("### 🌟 Feature Importance (Random Forest)")
            
            fig = px.bar(feat_imp.head(10), x='Importance', y='Feature',
                        orientation='h',
                        title='Top 10 Most Important Features',
                        color='Importance',
                        color_continuous_scale='Plasma')
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("Feature importance data will be available after training.")

# ========================================
# PAGE: MODEL PERFORMANCE
# ========================================
elif page == "📈 Model Performance":
    st.markdown("## 📈 Model Performance & Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>🌳 Decision Tree Classifier</h3>
        <p><b>How it works:</b></p>
        <ul>
            <li>Creates a tree-like model of decisions</li>
            <li>Each node represents a feature test</li>
            <li>Leaves represent class predictions</li>
        </ul>
        <p><b>✅ Advantages:</b></p>
        <ul>
            <li>Easy to interpret and visualize</li>
            <li>Fast training and prediction</li>
            <li>Works with both categorical and numerical data</li>
            <li>No need for feature scaling</li>
        </ul>
        <p><b>⚠️ Disadvantages:</b></p>
        <ul>
            <li>Prone to overfitting</li>
            <li>Sensitive to small data variations</li>
            <li>Can create biased trees</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
        <h3>🌲 Random Forest Classifier</h3>
        <p><b>How it works:</b></p>
        <ul>
            <li>Ensemble of multiple decision trees</li>
            <li>Each tree trained on random subset</li>
            <li>Final prediction by majority voting</li>
        </ul>
        <p><b>✅ Advantages:</b></p>
        <ul>
            <li>Higher accuracy than single tree</li>
            <li>Reduces overfitting through ensemble</li>
            <li>Handles missing values well</li>
            <li>Provides feature importance</li>
        </ul>
        <p><b>⚠️ Disadvantages:</b></p>
        <ul>
            <li>Slower than decision tree</li>
            <li>Less interpretable</li>
            <li>Requires more memory</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Feature importance
    try:
        feat_imp = pd.read_csv('models/feature_importance.csv')
        
        st.markdown("---")
        st.markdown("### 🌟 Feature Importance Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(feat_imp.head(15), x='Importance', y='Feature',
                        orientation='h',
                        title='Top 15 Most Important Features',
                        color='Importance',
                        color_continuous_scale='Viridis',
                        text='Importance')
            fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 💡 Key Insights")
            top_features = feat_imp.head(5)['Feature'].tolist()
            
            st.write("**Top 5 Most Influential Factors:**")
            for i, feat in enumerate(top_features, 1):
                st.write(f"{i}. **{feat}**")
            
            st.info("""
            These features have the greatest 
            impact on predicting obesity levels.
            Focus on these factors for best 
            health outcomes!
            """)
    
    except Exception as e:
        st.warning("⚠️ Feature importance data not available. Run training first.")
    
    # How to use
    st.markdown("---")
    st.markdown("### 🎯 How to Use This System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h4>1️⃣ Prepare Data</h4>
        <p>Gather information about:</p>
        <ul>
            <li>Personal measurements</li>
            <li>Eating habits</li>
            <li>Physical activity</li>
            <li>Lifestyle factors</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>2️⃣ Get Prediction</h4>
        <p>Steps to predict:</p>
        <ul>
            <li>Go to Predict page</li>
            <li>Fill in all fields</li>
            <li>Select a model</li>
            <li>Click predict button</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-box">
        <h4>3️⃣ Take Action</h4>
        <p>After prediction:</p>
        <ul>
            <li>Review your results</li>
            <li>Read recommendations</li>
            <li>Download report</li>
            <li>Consult professionals</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# ========================================
# PAGE: ABOUT
# ========================================
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Project")
    
    st.markdown("""
    <div class="info-box">
    <h3>🎯 Project Overview</h3>
    <p style="font-size: 1.1rem;">
    This <b>Obesity Level Prediction System</b> is a web-based machine learning application 
    designed to predict obesity levels based on various health and lifestyle factors. 
    It uses advanced AI algorithms to provide accurate predictions and personalized health recommendations.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>📊 Dataset Information</h3>
        <ul>
            <li><b>Source:</b> Kaggle</li>
            <li><b>Name:</b> Obesity Levels Dataset</li>
            <li><b>Records:</b> 2,111 samples</li>
            <li><b>Features:</b> 17 attributes</li>
            <li><b>Target:</b> 7 obesity categories</li>
            <li><b>Quality:</b> Clean, no missing values</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <h3>🤖 Technology Stack</h3>
        <ul>
            <li><b>Language:</b> Python 3.x</li>
            <li><b>Web Framework:</b> Streamlit</li>
            <li><b>ML Library:</b> Scikit-learn</li>
            <li><b>Visualization:</b> Plotly, Seaborn</li>
            <li><b>Data Processing:</b> Pandas, NumPy</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
        <h3>🎓 Machine Learning Models</h3>
        <p><b>1. Decision Tree Classifier</b></p>
        <ul>
            <li>Max depth: 15</li>
            <li>Min samples split: 10</li>
            <li>Criterion: Gini</li>
        </ul>
        <p><b>2. Random Forest Classifier</b></p>
        <ul>
            <li>Number of trees: 100</li>
            <li>Max depth: 15</li>
            <li>Ensemble method</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <h3>✨ Features</h3>
        <ul>
            <li>✅ Real-time predictions</li>
            <li>✅ Interactive visualizations</li>
            <li>✅ Model comparison</li>
            <li>✅ Health recommendations</li>
            <li>✅ Downloadable reports</li>
            <li>✅ Dataset exploration</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Contact
    st.markdown("### 📧 Contact & Support")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>💻 GitHub</h4>
            <p>View source code</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>📊 Kaggle</h4>
            <p>Dataset source</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h4>📧 Email</h4>
            <p>Get in touch</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("---")
    st.warning("""
    ⚠️ **Important Disclaimer:**
    
    This application is for **educational and informational purposes only**. 
    It should not be used as a substitute for professional medical advice, diagnosis, or treatment. 
    
    Always consult with qualified healthcare professionals for medical advice and before making 
    any decisions regarding your health.
    """)

# ========================================
# FOOTER
# ========================================
st.markdown("---")
st.markdown("""
<div class="footer">
    <p style="font-size: 1.1rem;"><b>⚖️ Obesity Level Prediction System</b></p>
    <p>Made with ❤️ using Python & Streamlit | Dataset from Kaggle</p>
    <p>© 2024 | Educational Project | Machine Learning Application</p>
</div>
""", unsafe_allow_html=True)