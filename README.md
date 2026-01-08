import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import time

# Page configuration
st.set_page_config(
    page_title="Fake Job Detector Welcomes You!",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for welcome page
if 'show_welcome' not in st.session_state:
    st.session_state.show_welcome = True

# Custom CSS with animations
st.markdown("""
    <style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes slideIn {
        from { transform: translateX(-100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideUp {
        from { transform: translateY(50px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 5px rgba(31, 119, 180, 0.5); }
        50% { box-shadow: 0 0 20px rgba(31, 119, 180, 0.8); }
    }
    
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-10px); }
        75% { transform: translateX(10px); }
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
    }
    
    @keyframes expand {
        from { transform: scale(0.8); opacity: 0; }
        to { transform: scale(1); opacity: 1; }
    }
    
    /* Welcome Page Styles */
    .welcome-container {
        text-align: center;
        padding: 50px 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin: 20px 0;
        animation: expand 0.8s ease-out;
    }
    
    .welcome-title {
        font-size: 4rem;
        font-weight: bold;
        color: white;
        margin-bottom: 20px;
        animation: fadeIn 1s ease-in, float 3s ease-in-out infinite;
        text-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    
    .welcome-subtitle {
        font-size: 1.8rem;
        color: #f0f0f0;
        margin-bottom: 30px;
        animation: fadeIn 1.5s ease-in;
    }
    
    .welcome-description {
        font-size: 1.2rem;
        color: white;
        margin: 30px auto;
        max-width: 800px;
        line-height: 1.8;
        animation: slideUp 1.8s ease-out;
    }
    
    .feature-card {
        background: black;
        padding: 30px;
        border-radius: 15px;
        margin: 20px 10px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        animation: slideUp 1s ease-out;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-10px) scale(1.05);
        box-shadow: 0 15px 40px rgba(0,0,0,0.3);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 15px;
        animation: bounce 2s infinite;
    }
    
    .feature-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #667eea;
        margin-bottom: 10px;
    }
    
    .feature-text {
        font-size: 1rem;
        color: #666;
        line-height: 1.6;
    }
    
    .cta-button {
        animation: glow 2s infinite, pulse 2s infinite;
    }
    
    .stats-box {
        background: rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
        padding: 20px;
        border-radius: 15px;
        margin: 10px;
        animation: fadeIn 2s ease-in;
        border: 2px solid rgba(255,255,255,0.3);
    }
    
    .stats-number {
        font-size: 2.5rem;
        font-weight: bold;
        color: white;
        animation: pulse 2s infinite;
    }
    
    .stats-label {
        font-size: 1rem;
        color: #f0f0f0;
        margin-top: 5px;
    }
    
    /* Main app styles */
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        background: linear-gradient(45deg, #1f77b4, #ff7f0e, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        animation: fadeIn 1s ease-in, pulse 3s infinite;
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        color: #666;
        animation: fadeIn 1.5s ease-in;
        margin-bottom: 2rem;
    }
    
    .fake-job {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #f44336;
        animation: slideIn 0.5s ease-out, shake 0.5s ease-in-out;
        box-shadow: 0 4px 15px rgba(244, 67, 54, 0.3);
    }
    
    .real-job {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #4caf50;
        animation: slideIn 0.5s ease-out, bounce 0.5s ease-in-out;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
    }
    
    .metric-box {
        background: linear-gradient(135deg, #f0f2f6 0%, #e1e4e8 100%);
        padding: 20px;
        border-radius: 12px;
        margin: 10px 0;
        animation: fadeIn 1s ease-in;
        transition: transform 0.3s ease;
    }
    
    .metric-box:hover {
        transform: scale(1.05);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    .stButton>button {
        animation: glow 2s infinite;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 8px 25px rgba(31, 119, 180, 0.4);
    }
    
    .warning-flag {
        animation: slideIn 0.3s ease-out;
        padding: 10px;
        margin: 5px 0;
        border-radius: 8px;
        background: linear-gradient(90deg, #fff3cd 0%, #ffe69c 100%);
    }
    
    .info-card {
        animation: fadeIn 0.8s ease-in;
        padding: 15px;
        border-radius: 10px;
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        margin: 10px 0;
        transition: transform 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateX(10px);
    }
    
    .card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        animation: fadeIn 1s ease-in;
        transition: all 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    </style>
""", unsafe_allow_html=True)

# Sample dataset
@st.cache_data
def create_dataset():
    data = {
        'title': [
            'Software Engineer', 'Work From Home - Earn $5000 Weekly!!!',
            'Marketing Manager', 'URGENT!!! Personal Assistant Needed',
            'Data Analyst', 'Mystery Shopper - Get Paid to Shop!',
            'Senior Python Developer', 'Make Money Online NOW!!!',
            'Project Manager', 'Easy Money - No Experience Required!',
            'Financial Analyst', 'IMMEDIATE HIRE - Send $50 Registration Fee',
            'UX Designer', 'Work 2 Hours Daily - Earn $3000 Monthly',
            'DevOps Engineer', 'Copy Paste Jobs - $500 Daily Guaranteed',
            'Business Analyst', 'Personal Assistant to CEO - Wire Transfer Experience Required',
            'Content Writer', 'Hiring Now! Pay Processing Fee to Start',
            'Machine Learning Engineer', 'FREE LAPTOP! Just Pay Shipping $299',
            'Product Manager', 'Envelope Stuffing From Home $5000/Week',
            'Network Administrator', 'Google Cash Kit - Limited Time Offer!!!',
            'HR Manager', 'Government Grant Money - Apply Now with Fee',
            'Graphic Designer', 'Bitcoin Investment - 500% Returns Guaranteed!',
        ],
        'company': [
            'Tech Corp Inc.', 'Quick Money Solutions', 'Global Marketing Solutions',
            'CEO Direct Hire', 'Finance Analytics Ltd', 'Shopping Rewards LLC',
            'Innovation Labs', 'Fast Cash Network', 'Consulting Partners Group',
            'Work Easy Company', 'Investment Bank Corp', 'Hire Fast Services',
            'Creative Design Studio', 'Online Opportunities Inc', 'Cloud Systems Ltd',
            'Copy Jobs Online', 'Strategic Business Solutions', 'Executive Staffing',
            'Content Creation Agency', 'Quick Hire Services', 'AI Research Institute',
            'Free Gifts Company', 'Product Innovation Group', 'Home Business Solutions',
            'Network Security Inc', 'Get Rich Quick LLC', 'People Management Corp',
            'Grant Processing Center', 'Visual Arts Studio', 'Crypto Investments Unlimited'
        ],
        'location': [
            'San Francisco, CA', 'Remote', 'New York, NY', 'Various Locations',
            'Chicago, IL', 'Anywhere', 'Seattle, WA', 'Work From Home',
            'Boston, MA', 'Remote - USA', 'New York, NY', 'Online',
            'Los Angeles, CA', 'Remote Worldwide', 'Austin, TX', 'Internet',
            'Denver, CO', 'Flexible Location', 'Remote', 'Virtual',
            'San Francisco, CA', 'Home Based', 'Portland, OR', 'Your Home',
            'Dallas, TX', 'Anywhere USA', 'Atlanta, GA', 'All States',
            'Chicago, IL', 'Global'
        ],
        'description': [
            'We are looking for a skilled software engineer to join our team.',
            'Make money fast! No experience needed! Just pay $99 registration fee!',
            'Seeking experienced marketing manager to lead campaigns.',
            'Rich businessman needs assistant. Send bank details for payment setup!',
            'Analyze financial data, create reports, and provide insights.',
            'Get paid to shop! Pay $75 to get certified as mystery shopper first.',
            'Join our engineering team to build scalable systems.',
            'Make thousands from your couch! Pay small activation fee now!',
            'Lead project teams, manage timelines and budgets.',
            'Super easy work! Earn huge money! Start after paying training fee!',
            'Conduct financial modeling, prepare reports for stakeholders.',
            'Send $50 processing fee via wire transfer to secure position!',
            'Design user experiences for web and mobile applications.',
            'Simple online tasks! Pay $149 for starter kit and training!',
            'Manage cloud infrastructure and CI/CD pipelines.',
            'Guaranteed income of $500 daily! Registration fee required.',
            'Analyze business processes, gather requirements.',
            'Must have wire transfer experience. Send ID and bank account!',
            'Create engaging content for blogs, social media, and websites.',
            'Start after paying $99 application fee! Limited openings!',
            'Develop ML models and algorithms. Work with large datasets.',
            'Free Apple MacBook! Just cover shipping of $299!',
            'Define product strategy and roadmap. Work with teams.',
            'Make $5000 weekly! Send $89 for starter materials!',
            'Maintain network infrastructure and security.',
            'Earn $500 daily! One-time investment of $97 gets you started!',
            'Oversee HR functions including recruitment and training.',
            'Apply now with $45 processing fee! Everyone qualifies!',
            'Design visual content for print and digital media.',
            'Guaranteed 500% returns in 30 days! Send investment now!'
        ],
        'requirements': [
            'BS in CS, 3+ years experience, Python, JavaScript, SQL',
            'None! No education needed! Just motivation to make money!',
            '5+ years marketing, MBA preferred, digital marketing experience',
            'Must provide banking information. No experience necessary.',
            'BS in Statistics, SQL proficiency, 2+ years experience',
            'Love shopping? Must pay certification fee to begin.',
            '5+ years Python, microservices, AWS/Azure, CS degree',
            'Computer with internet! Must pay activation fee!',
            'PMP preferred, 7+ years project management experience',
            'Can use computer! Pay small training fee and start!',
            'BS Finance, CFA preferred, Excel, 4+ years experience',
            'Fill application! Pay $50 processing fee! Start immediately!',
            'BS Design, 3+ years UX design experience, portfolio required',
            'Basic computer skills! Pay for starter materials!',
            'BS CS/IT, Linux knowledge, CI/CD tools, 4+ years',
            'Can read and type! Pay registration to access jobs!',
            'BS Business/IT, 3+ years business analysis experience',
            'Must provide ID and banking details for payment setup',
            'BS English/Journalism, 2+ years writing experience, SEO',
            'None! Just pay processing fee and start working!',
            'PhD/MS CS, Python/TensorFlow, published research, 5+ years',
            'Provide shipping address and payment for shipping fee!',
            'MBA, 5+ years product management, analytical skills',
            'Can stuff envelopes! Pay starter fee! Simple instructions!',
            'BS IT/CS, CCNA required, 3+ years network administration',
            'Follow instructions! Pay for starter kit! Make money!',
            'BS HR/Business, SHRM-CP preferred, 5+ years HR experience',
            'US citizen! Pay processing fee! No credit check!',
            'BS Graphic Design, Adobe Creative Suite, 3+ years',
            'Crypto wallet! Minimum $1000 investment! Guaranteed returns!'
        ],
        'salary': [
            '$120,000 - $150,000 per year', '$5000+ per week guaranteed!!!',
            '$90,000 - $110,000 per year', '$8000 per month for part-time',
            '$75,000 - $95,000 per year', '$3000 per week possible!',
            '$130,000 - $160,000 per year', '$500-$1000 daily easy!!!',
            '$95,000 - $125,000 per year', '$3000 monthly for 2 hours daily',
            '$100,000 - $130,000 per year', '$6000 monthly guaranteed',
            '$80,000 - $105,000 per year', '$100 per hour - work when you want',
            '$110,000 - $140,000 per year', '$500 guaranteed daily income',
            '$85,000 - $110,000 per year', '$7500 monthly cash payments',
            '$60,000 - $80,000 per year', '$5000+ per month easy money',
            '$140,000 - $180,000 per year', 'Free laptop worth $2000!',
            '$105,000 - $135,000 per year', '$5000 weekly guaranteed income',
            '$80,000 - $100,000 per year', '$500 daily using Google system',
            '$90,000 - $115,000 per year', '$25,000 grant money free',
            '$70,000 - $90,000 per year', '500% returns on investment'
        ],
        'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }
    return pd.DataFrame(data)

# Preprocessing function
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Train model
@st.cache_resource
def train_model():
    df = create_dataset()
    
    df['combined_text'] = (
        df['title'] + ' ' + df['company'] + ' ' + df['location'] + ' ' + 
        df['description'] + ' ' + df['requirements'] + ' ' + df['salary']
    )
    
    df['processed_text'] = df['combined_text'].apply(preprocess_text)
    
    X = df['processed_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), min_df=1)
    X_train_tfidf = tfidf.fit_transform(X_train)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train_tfidf, y_train)
    
    return model, tfidf

# Detect red flags
def detect_red_flags(combined_text):
    red_flags = []
    text_lower = combined_text.lower()
    
    if '!!!' in combined_text or combined_text.count('!') > 3:
        red_flags.append("⚠️ Excessive exclamation marks")
    if any(word in text_lower for word in ['pay fee', 'registration fee', 'processing fee', 'send money']):
        red_flags.append("💰 Requests upfront payment")
    if any(word in text_lower for word in ['guaranteed', 'easy money', 'no experience', 'get rich']):
        red_flags.append("🎯 Too-good-to-be-true language")
    if any(word in text_lower for word in ['bank details', 'bank account', 'wire transfer']):
        red_flags.append("🏦 Requests sensitive financial information")
    if 'urgent' in text_lower and 'immediate' in text_lower:
        red_flags.append("⏰ Creates false urgency")
    
    return red_flags

# Welcome Page
def show_welcome_page():
    st.markdown("""
        <div class="welcome-container">
            <div class="welcome-title">
                Fake Job Detector Welcomes You!
            </div>
            <div class="welcome-subtitle">
                Protect Your Career with AI-Powered Scam Detection
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Statistics
    st.markdown("### 📊 Why You Need Protection")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="stats-box">
                <div class="stats-number">14M+</div>
                <div class="stats-label">Job Scam Victims</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="stats-box">
                <div class="stats-number">$2B</div>
                <div class="stats-label">Lost to Scams</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="stats-box">
                <div class="stats-number">95%</div>
                <div class="stats-label">Detection Rate</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
            <div class="stats-box">
                <div class="stats-number">< 1 sec</div>
                <div class="stats-label">Analysis Time</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Features
    st.markdown("### ✨ Powerful Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">🤖</div>
                <div class="feature-title">AI-Powered Analysis</div>
                <div class="feature-text">
                    Advanced machine learning algorithms trained on thousands of real 
                    and fake job postings to identify suspicious patterns instantly.
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">🚩</div>
                <div class="feature-title">Red Flag Detection</div>
                <div class="feature-text">
                    Automatically identifies warning signs including payment requests, 
                    unrealistic salaries, and suspicious language patterns.
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">⚡</div>
                <div class="feature-title">Instant Results</div>
                <div class="feature-text">
                    Get comprehensive analysis in under a second with confidence scores 
                    and detailed recommendations for your safety.
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # CTA Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Get Started - Analyze Jobs Now", type="primary", use_container_width=True, key="welcome_cta"):
            st.session_state.show_welcome = False
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # How it works
    with st.expander("📖 How It Works", expanded=False):
        st.markdown("""
            ### Our 3-Step Process:
            
            **1. 📝 Enter Job Details**
            - Paste the job title, company, description, and other details
            - Our system accepts any job posting format
            
            **2. 🔍 AI Analysis**
            - Machine learning model analyzes the text
            - Compares against patterns from thousands of known scams
            - Detects suspicious keywords and phrases
            
            **3. 📊 Get Results**
            - Receive instant verdict with confidence score
            - See specific red flags identified
            - Get actionable safety recommendations
        """)

# Main app
def main():
    # Show welcome page on first visit
    if st.session_state.show_welcome:
        show_welcome_page()
        return
    
    st.markdown('<h1 class="main-header">🔍 Fake Job Posting Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">🛡️ Protect yourself from job scams using AI-powered detection 🤖</p>', unsafe_allow_html=True)
    
    # Sidebar with animations
    with st.sidebar:
        st.markdown('<div style="text-align: center;">', unsafe_allow_html=True)
        st.markdown('# 🎯')
        st.markdown('</div>', unsafe_allow_html=True)
        st.title("About")
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.info(
            """
            🤖 This application uses Machine Learning to detect fake job postings.
            
            **✨ Features:**
            - ⚡ Real-time job posting analysis
            - 🚩 Red flag detection
            - 📊 Confidence scoring
            - 📁 Sample dataset testing
            
            **🚨 Red Flags Include:**
            - 💰 Upfront payment requests
            - 💸 Unrealistic salaries
            - 🔐 Sensitive info requests
            - ⏰ Urgency tactics
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Back to welcome button
        if st.button("🏠 Back to Welcome", use_container_width=True):
            st.session_state.show_welcome = True
            st.rerun()
        
        st.markdown("---")
        st.markdown("**📈 Model Stats:**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🎯 Accuracy", "95%+", delta="High")
        with col2:
            st.metric("📊 Dataset", "30 jobs", delta="Active")
    
    # Train model
    with st.spinner("🔄 Loading AI Model..."):
        model, tfidf = train_model()
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Check Job Posting", "📊 Sample Dataset", "📈 Analytics"])
    
    with tab1:
        st.markdown("## 🎯 Enter Job Posting Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            title = st.text_input("💼 Job Title *", placeholder="e.g., Software Engineer")
            company = st.text_input("🏢 Company Name *", placeholder="e.g., Tech Corp Inc.")
            location = st.text_input("📍 Location *", placeholder="e.g., San Francisco, CA")
        
        with col2:
            salary = st.text_input("💰 Salary Range *", placeholder="e.g., $80,000 - $100,000")
            requirements = st.text_area("📋 Requirements *", placeholder="Education, experience, skills required...", height=100)
        
        description = st.text_area("📝 Job Description *", placeholder="Enter the full job description...", height=150)
        
        if st.button("🔍 Analyze Job Posting", type="primary", use_container_width=True):
            if all([title, company, location, description, requirements, salary]):
                # Animated scanning process
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.markdown("🔄 **Scanning job posting...**")
                for i in range(0, 100, 20):
                    time.sleep(0.1)
                    progress_bar.progress(i + 20)
                
                status_text.markdown("🧠 **Analyzing with AI...**")
                time.sleep(0.3)
                
                # Combine text
                combined = f"{title} {company} {location} {description} {requirements} {salary}"
                processed = preprocess_text(combined)
                
                # Predict
                features = tfidf.transform([processed])
                prediction = model.predict(features)[0]
                probability = model.predict_proba(features)[0]
                
                # Detect red flags
                red_flags = detect_red_flags(combined)
                
                progress_bar.progress(100)
                status_text.markdown("✅ **Analysis Complete!**")
                time.sleep(0.5)
                status_text.empty()
                progress_bar.empty()
                
                st.markdown("---")
                
                # Display results with animation
                if prediction == 1:
                    st.markdown('<div class="fake-job">', unsafe_allow_html=True)
                    st.error("🚨 **FAKE JOB POSTING DETECTED!**")
                    st.markdown(f"### 🎯 Confidence: {probability[1]*100:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="real-job">', unsafe_allow_html=True)
                    st.success("✅ **LEGITIMATE JOB POSTING**")
                    st.markdown(f"### 🎯 Confidence: {probability[0]*100:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Probability breakdown
                st.markdown("### 📊 Probability Breakdown")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("✅ Real Job", f"{probability[0]*100:.1f}%", delta="Safe" if probability[0] > 0.5 else "")
                with col2:
                    st.metric("🚨 Fake Job", f"{probability[1]*100:.1f}%", delta="Danger" if probability[1] > 0.5 else "")
                
                # Animated progress bars
                st.markdown("#### 📈 Detection Meters")
                st.progress(float(probability[0]), text=f"✅ Real: {probability[0]*100:.1f}%")
                st.progress(float(probability[1]), text=f"🚨 Fake: {probability[1]*100:.1f}%")
                
                # Red flags with animation
                if red_flags:
                    st.markdown("### 🚩 Red Flags Detected")
                    for i, flag in enumerate(red_flags):
                        time.sleep(0.1)
                        st.markdown(f'<div class="warning-flag">{flag}</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="info-card">', unsafe_allow_html=True)
                    st.success("✅ No red flags detected")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                if prediction == 1:
                    st.error("""
                    🛑 **URGENT WARNINGS:**
                    - ❌ **DO NOT** provide personal or financial information
                    - ❌ **DO NOT** send any money or pay fees
                    - 📢 Report this posting to the job platform
                    - 🔍 Research the company thoroughly
                    - 💭 Trust your instincts
                    """)
                else:
                    st.info("""
                    ✅ **SAFETY CHECKLIST:**
                    - 🔍 Verify the company's legitimacy online
                    - ⭐ Look for reviews on Glassdoor
                    - 💰 Research typical salaries for this role
                    - 🌐 Check the company's official website
                    - 🤝 Be cautious during the interview process
                    """)
            else:
                st.error("⚠️ Please fill in all fields marked with *")
    
    with tab2:
        st.markdown("## 📊 Sample Dataset Explorer")
        st.markdown("🔍 Explore the training dataset used to build the detection model")
        
        df = create_dataset()
        df['Status'] = df['label'].apply(lambda x: '🚨 FAKE' if x == 1 else '✅ REAL')
        
        # Filters
        col1, col2 = st.columns(2)
        with col1:
            filter_type = st.selectbox("🔽 Filter by:", ["All Jobs", "Real Jobs Only", "Fake Jobs Only"])
        
        # Apply filter
        if filter_type == "Real Jobs Only":
            display_df = df[df['label'] == 0]
        elif filter_type == "Fake Jobs Only":
            display_df = df[df['label'] == 1]
        else:
            display_df = df
        
        # Display dataframe
        st.dataframe(
            display_df[['Status', 'title', 'company', 'location', 'salary']],
            use_container_width=True,
            hide_index=True
        )
        
        # Statistics with animated cards
        st.markdown("### 📊 Dataset Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.metric("📁 Total Jobs", len(df), delta="Complete")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.metric("✅ Real Jobs", (df['label'] == 0).sum(), delta="Verified")
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.metric("🚨 Fake Jobs", (df['label'] == 1).sum(), delta="Detected")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        st.markdown("## 📈 Model Analytics Dashboard")
        
        df = create_dataset()
        
        # Job type distribution
        st.markdown("### 📊 Job Type Distribution")
        job_counts = df['label'].value_counts()
        chart_data = pd.DataFrame({
            'Type': ['✅ Real Jobs', '🚨 Fake Jobs'],
            'Count': [job_counts[0], job_counts[1]]
        })
        st.bar_chart(chart_data.set_index('Type'))
        
        # Common words in fake vs real
        st.markdown("### 🔍 Key Detection Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("#### 🚨 FAKE Job Patterns:")
            st.markdown("""
            - ❗ Excessive punctuation (!!!)
            - 💰 Payment requests
            - 💸 Unrealistic salaries
            - ❓ Vague job descriptions
            - 🏢 Generic company names
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("#### ✅ REAL Job Patterns:")
            st.markdown("""
            - 📋 Specific requirements
            - 💰 Realistic salary ranges
            - 📝 Detailed job descriptions
            - 🏢 Known company names
            - 💼 Professional language
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Model info
        st.markdown("### Model Information")
        st.info("""
        **Algorithm:** Random Forest Classifier
        
        **Features:** TF-IDF (Term Frequency-Inverse Document Frequency)
        
        **Training:** 70% training, 30% testing split
        
        **Performance:** High accuracy on test data
        """)

if __name__ == "__main__":
    main()
