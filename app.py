import streamlit as st
import os
import PyPDF2 as pdf
import json
import boto3
from dotenv import load_dotenv
import plotly.graph_objects as go
import requests
from typing import Dict, List, Tuple
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# Load environment variables
load_dotenv()

# Configure AWS credentials
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# OpenRouter API Key
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Initialize AWS Bedrock client
bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY
)

# Model options with their providers and IDs
MODEL_OPTIONS = {
    "Mistral Large (AWS Bedrock)": {
        "provider": "bedrock",
        "model_id": "mistral.mistral-large-2402-v1:0",
        "short_name": "Mistral"
    },
    "Qwen 2.5 72B (OpenRouter)": {
        "provider": "openrouter",
        "model_id": "qwen/qwen-2.5-72b-instruct",
        "short_name": "Qwen"
    },
    "Meta Llama 3.1 70B (OpenRouter)": {
        "provider": "openrouter",
        "model_id": "meta-llama/llama-3.1-70b-instruct",
        "short_name": "Llama"
    }
}

# Function to process PDF and extract text
@st.cache_data
def input_pdf_text(uploaded_file):
    reader = pdf.PdfReader(uploaded_file)
    text = ""
    for page in range(len(reader.pages)):
        page = reader.pages[page]
        text += str(page.extract_text())
    return text

# Function to get response from OpenRouter
def get_openrouter_response(model_id: str, prompt: str) -> str:
    try:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://sculptcv.app",
            "X-Title": "SculptCV"
        }
        
        data = {
            "model": model_id,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 4096
        }
        
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        return result['choices'][0]['message']['content']
        
    except Exception as e:
        return f"Error: {str(e)}"

# Function to get response from AWS Bedrock
def get_bedrock_response(model_id: str, prompt: str) -> str:
    try:
        body = json.dumps({
            "prompt": prompt,
            "max_tokens": 4096,
            "temperature": 0.7
        })
            
        response = bedrock_runtime.invoke_model(
            modelId=model_id,
            body=body
        )
        response_body = json.loads(response.get('body').read())
        return response_body.get('outputs', [{}])[0].get('text', '')
            
    except Exception as e:
        return f"Error: {str(e)}"

# Unified function to get response from any model
def get_model_response(provider: str, model_id: str, prompt: str) -> str:
    if provider == "bedrock":
        return get_bedrock_response(model_id, prompt)
    elif provider == "openrouter":
        return get_openrouter_response(model_id, prompt)
    else:
        return "Error: Unknown provider"

# ATS analysis prompt template
ats_prompt = """
Act like a skilled and experienced ATS (Application Tracking System) with deep understanding of tech fields including 
software engineering, data science, data analysis, and big data engineering. Your task is to evaluate the resume 
based on the given job description.

Consider that the job market is very competitive, and provide detailed feedback for improving the resume. 
Analyze the following aspects:
1. JD Match: Percentage matching between resume and job description (provide only the number with % symbol)
2. Missing Keywords: Critical keywords from job description missing in resume (provide exactly 8 keywords)
3. Profile Summary: Brief assessment of the candidate's overall suitability (2-3 sentences)
4. Strengths: List exactly 6 strengths found in the resume relevant to the job
5. Improvement Areas: List exactly 6 specific areas where the resume could be improved
6. Detailed_Skills_Gap_Analysis: Provide a detailed paragraph analyzing the skills gap

Resume: {text}
Job Description: {jd}

Return the response ONLY as a valid JSON string with this exact structure (no additional text):
{{"JD Match":"XX%","MissingKeywords":["keyword1","keyword2","keyword3","keyword4","keyword5","keyword6","keyword7","keyword8"],"Profile Summary":"summary text","Strengths":["strength1","strength2","strength3","strength4","strength5","strength6"],"Improvement Areas":["area1","area2","area3","area4","area5","area6"],"Detailed_Skills_Gap_Analysis":"detailed analysis text"}}
"""

# Cover letter generation prompt template
cover_letter_prompt = """
Create a professional and compelling cover letter for a job application based on the following resume and job description.

The cover letter should:
1. Have a strong opening that captures attention
2. Be personalized to match the candidate's experience with the job requirements
3. Highlight 3-4 relevant skills and achievements from the resume with specific examples
4. Demonstrate knowledge of the role and enthusiasm for the position
5. Explain why the candidate is an excellent fit for the position
6. Have a professional structure: greeting, compelling introduction, 2-3 body paragraphs, strong conclusion
7. Be approximately 350-400 words in length
8. Use a confident but not arrogant tone
9. Include a call to action in the conclusion
10. Do NOT include placeholder text for names, addresses, or contact details (start directly with "Dear Hiring Manager,")

Resume: {text}
Job Description: {jd}

Write the cover letter now:
"""

# NEW FEATURE: Interview Question Generator Prompt
interview_questions_prompt = """
Based on the following resume and job description, generate a comprehensive list of potential interview questions 
that the candidate should prepare for. Include both technical and behavioral questions.

Provide:
1. 8 Technical Questions: Specific to the role and technologies mentioned in the job description
2. 6 Behavioral Questions: Based on the candidate's experience and the job requirements
3. 4 Scenario-Based Questions: Real-world problem-solving questions relevant to the role
4. Suggested answers or talking points for the top 3 most challenging questions

Resume: {text}
Job Description: {jd}

Return the response as a JSON string with this structure:
{{"Technical_Questions":["q1","q2","q3","q4","q5","q6","q7","q8"],"Behavioral_Questions":["q1","q2","q3","q4","q5","q6"],"Scenario_Questions":["q1","q2","q3","q4"],"Key_Question_Prep":[{{"question":"","talking_points":["point1","point2","point3"]}},{{"question":"","talking_points":["point1","point2","point3"]}},{{"question":"","talking_points":["point1","point2","point3"]}}]}}
"""

# Function to parse JSON from model response
def parse_json_response(response: str) -> Dict:
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        json_match = re.search(r'(\{.*\})', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        return None

# Function to analyze with a single model (for parallel execution)
def analyze_single_model(model_name: str, resume_text: str, jd_text: str) -> Dict:
    model_config = MODEL_OPTIONS[model_name]
    provider = model_config["provider"]
    model_id = model_config["model_id"]
    
    prompt = ats_prompt.format(text=resume_text, jd=jd_text)
    response = get_model_response(provider, model_id, prompt)
    
    parsed_result = parse_json_response(response)
    if parsed_result:
        parsed_result["model"] = model_name
        parsed_result["short_name"] = model_config["short_name"]
    return parsed_result

# Function to calculate combined accuracy from multiple models (PARALLEL)
def get_combined_analysis_parallel(resume_text: str, jd_text: str, selected_models: List[str]) -> Tuple[Dict, List[Dict]]:
    all_results = []
    
    # Use ThreadPoolExecutor for parallel API calls
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_to_model = {
            executor.submit(analyze_single_model, model_name, resume_text, jd_text): model_name 
            for model_name in selected_models
        }
        
        for future in as_completed(future_to_model):
            result = future.result()
            if result:
                all_results.append(result)
    
    if not all_results:
        return None, []
    
    # Calculate combined/average results
    combined = {
        "JD Match": "0%",
        "MissingKeywords": [],
        "Profile Summary": "",
        "Strengths": [],
        "Improvement Areas": [],
        "Detailed_Skills_Gap_Analysis": ""
    }
    
    # Average match percentage
    match_scores = []
    for result in all_results:
        match_str = result.get("JD Match", "0%").strip('%')
        try:
            match_scores.append(float(match_str))
        except:
            pass
    
    if match_scores:
        avg_match = sum(match_scores) / len(match_scores)
        combined["JD Match"] = f"{avg_match:.1f}%"
    
    # Combine missing keywords (unique, prioritized by frequency)
    keyword_counts = {}
    for result in all_results:
        keywords = result.get("MissingKeywords", [])
        if isinstance(keywords, list):
            for kw in keywords:
                keyword_counts[kw] = keyword_counts.get(kw, 0) + 1
    
    sorted_keywords = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)
    combined["MissingKeywords"] = [kw for kw, _ in sorted_keywords[:12]]
    
    # Combine strengths (unique, prioritized by frequency)
    strength_counts = {}
    for result in all_results:
        strengths = result.get("Strengths", [])
        if isinstance(strengths, list):
            for s in strengths:
                strength_counts[s] = strength_counts.get(s, 0) + 1
    
    sorted_strengths = sorted(strength_counts.items(), key=lambda x: x[1], reverse=True)
    combined["Strengths"] = [s for s, _ in sorted_strengths[:10]]
    
    # Combine improvement areas (unique, prioritized by frequency)
    improvement_counts = {}
    for result in all_results:
        improvements = result.get("Improvement Areas", [])
        if isinstance(improvements, list):
            for i in improvements:
                improvement_counts[i] = improvement_counts.get(i, 0) + 1
    
    sorted_improvements = sorted(improvement_counts.items(), key=lambda x: x[1], reverse=True)
    combined["Improvement Areas"] = [i for i, _ in sorted_improvements[:10]]
    
    # Use the most detailed summary and analysis
    summaries = [r.get("Profile Summary", "") for r in all_results if r.get("Profile Summary")]
    if summaries:
        combined["Profile Summary"] = max(summaries, key=len)
    
    analyses = [r.get("Detailed_Skills_Gap_Analysis", "") for r in all_results if r.get("Detailed_Skills_Gap_Analysis")]
    if analyses:
        combined["Detailed_Skills_Gap_Analysis"] = max(analyses, key=len)
    
    return combined, all_results

# Initialize session state variables
if 'resume_text' not in st.session_state:
    st.session_state.resume_text = ""
if 'jd_text' not in st.session_state:
    st.session_state.jd_text = ""
if 'ats_results' not in st.session_state:
    st.session_state.ats_results = None
if 'individual_results' not in st.session_state:
    st.session_state.individual_results = []
if 'cover_letter' not in st.session_state:
    st.session_state.cover_letter = ""
if 'interview_questions' not in st.session_state:
    st.session_state.interview_questions = None
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = "Resume Analysis"
if 'analysis_mode' not in st.session_state:
    st.session_state.analysis_mode = "combined"
if 'single_model_result' not in st.session_state:
    st.session_state.single_model_result = None

# Custom CSS for better UI
st.set_page_config(page_title="SculptCV - Adaptive Resume Optimizer", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        color: #155724;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        color: #856404;
    }
    .error-box {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        color: #721c24;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 4px solid #17a2b8;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        color: #0c5460;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3rem;
        font-weight: 600;
    }
    .cover-letter-box {
        background-color: #f8f9fa;
        border: 2px solid #dee2e6;
        border-radius: 10px;
        padding: 2rem;
        line-height: 1.8;
        font-family: 'Georgia', serif;
        color: #212529;
    }
    .question-card {
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #000000;
    }
    .question-card strong {
        color: #000000;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.markdown("### 🚀 SculptCV")
    st.caption("Adaptive Resume Optimizer")
    
    st.divider()
    
    # Navigation
    tab_choice = st.radio("📍 Navigation", 
                         ["Resume Analysis", "Cover Letter Generator", "Interview Prep"], 
                         label_visibility="collapsed")
    st.session_state.current_tab = tab_choice
    
    st.divider()
    
    # Input Section
    st.markdown("#### 📄 Input Files")
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf", help="Upload your resume in PDF format")
    if uploaded_file:
        st.session_state.resume_text = input_pdf_text(uploaded_file)
        st.success("✓ Resume uploaded!")
    
    st.session_state.jd_text = st.text_area("Job Description", height=180, 
                                           placeholder="Paste the complete job description here...",
                                           help="Include all requirements and qualifications")
    
    # Model Selection based on tab
    st.divider()
    st.markdown("#### 🤖 AI Model Selection")
    
    if st.session_state.current_tab == "Resume Analysis":
        analysis_mode = st.radio("Analysis Mode", 
                                ["Combined (All 3 Models)", "Single Model"],
                                help="Choose between combined analysis or single model")
        
        if analysis_mode == "Combined (All 3 Models)":
            st.session_state.analysis_mode = "combined"
            st.info("Using all 3 models for comprehensive analysis")
            selected_models = list(MODEL_OPTIONS.keys())
        else:
            st.session_state.analysis_mode = "single"
            single_model = st.selectbox("Select Model", list(MODEL_OPTIONS.keys()))
            selected_models = [single_model]
        
        # Analyze button
        analyze_btn = st.button("🔍 Analyze Resume", type="primary", 
                              disabled=not (st.session_state.resume_text and st.session_state.jd_text))
        
        if analyze_btn and st.session_state.resume_text and st.session_state.jd_text:
            start_time = time.time()
            
            if st.session_state.analysis_mode == "combined":
                with st.spinner("Analyzing with all 3 AI models in parallel..."):
                    combined, individual = get_combined_analysis_parallel(
                        st.session_state.resume_text, 
                        st.session_state.jd_text, 
                        selected_models
                    )
                    
                    if combined:
                        st.session_state.ats_results = combined
                        st.session_state.individual_results = individual
                        elapsed = time.time() - start_time
                        st.success(f"✓ Analysis complete in {elapsed:.1f}s using 3 models!")
                    else:
                        st.error("Analysis failed. Please try again.")
            else:
                with st.spinner(f"Analyzing with {selected_models[0]}..."):
                    result = analyze_single_model(
                        selected_models[0],
                        st.session_state.resume_text,
                        st.session_state.jd_text
                    )
                    
                    if result:
                        st.session_state.single_model_result = result
                        st.session_state.ats_results = result
                        st.session_state.individual_results = [result]
                        elapsed = time.time() - start_time
                        st.success(f"✓ Analysis complete in {elapsed:.1f}s!")
                    else:
                        st.error("Analysis failed. Please try again.")
    
    elif st.session_state.current_tab == "Cover Letter Generator":
        model_choice = st.selectbox("Select Model", list(MODEL_OPTIONS.keys()))
        
        generate_btn = st.button("✍️ Generate Cover Letter", type="primary",
                               disabled=not (st.session_state.resume_text and st.session_state.jd_text))
        
        if generate_btn and st.session_state.resume_text and st.session_state.jd_text:
            with st.spinner("Crafting your personalized cover letter..."):
                model_config = MODEL_OPTIONS[model_choice]
                prompt = cover_letter_prompt.format(text=st.session_state.resume_text, jd=st.session_state.jd_text)
                st.session_state.cover_letter = get_model_response(
                    model_config["provider"], 
                    model_config["model_id"], 
                    prompt
                )
                st.success("✓ Cover letter generated!")
    
    else:  # Interview Prep
        model_choice = st.selectbox("Select Model", list(MODEL_OPTIONS.keys()))
        
        generate_btn = st.button("🎯 Generate Interview Questions", type="primary",
                               disabled=not (st.session_state.resume_text and st.session_state.jd_text))
        
        if generate_btn and st.session_state.resume_text and st.session_state.jd_text:
            with st.spinner("Generating personalized interview questions..."):
                model_config = MODEL_OPTIONS[model_choice]
                prompt = interview_questions_prompt.format(text=st.session_state.resume_text, jd=st.session_state.jd_text)
                response = get_model_response(
                    model_config["provider"], 
                    model_config["model_id"], 
                    prompt
                )
                parsed = parse_json_response(response)
                if parsed:
                    st.session_state.interview_questions = parsed
                    st.success("✓ Interview questions generated!")
                else:
                    st.error("Failed to generate questions. Please try again.")
    
    # Sample job descriptions
    st.divider()
    with st.expander("📋 Sample Job Descriptions"):
        sample_jds = {
            "Data Scientist": """Data Scientist - AI/ML Team

Requirements:
• 3+ years in data science or ML engineering
• Strong Python skills (pandas, scikit-learn, TensorFlow, PyTorch)
• Experience with statistical modeling and machine learning algorithms
• Proficiency in SQL and data manipulation
• Knowledge of cloud platforms (AWS/GCP/Azure)
• Experience with deep learning and NLP
• Strong communication skills
• Bachelor's/Master's in Computer Science, Statistics, or related field""",
            
            "Software Engineer": """Backend Software Engineer - Cloud Services

Requirements:
• 4+ years of software development experience
• Proficiency in Python, Java, or Go
• Experience with RESTful API design and microservices
• Strong knowledge of AWS/GCP/Azure
• Experience with Docker and Kubernetes
• Database design expertise (SQL and NoSQL)
• Understanding of CI/CD pipelines
• Strong problem-solving and debugging skills""",
            
            "Data Analyst": """Data Analyst - Business Intelligence

Requirements:
• 2+ years in data analysis or BI
• Advanced SQL skills for complex queries
• Proficiency with Tableau, Power BI, or Looker
• Experience with Python or R for analysis
• Understanding of statistical analysis and A/B testing
• Experience with data warehousing concepts
• Strong communication and presentation skills
• Bachelor's degree in relevant field""",
            
            "Full Stack Developer": """Full Stack Developer - Modern SaaS

Requirements:
• 3+ years full stack development
• Frontend: React, Vue, or Angular + TypeScript
• Backend: Node.js, Python Django, or similar
• RESTful APIs and GraphQL experience
• Database expertise (PostgreSQL, MongoDB)
• Cloud services knowledge (AWS/GCP/Azure)
• Version control with Git
• Agile/Scrum experience"""
        }
        
        selected_job = st.selectbox("Choose a sample", list(sample_jds.keys()))
        st.text_area("Preview", value=sample_jds[selected_job], height=150, disabled=True, key="sample_preview")
        
        if st.button("Use This Description", use_container_width=True):
            st.session_state.jd_text = sample_jds[selected_job]
            st.rerun()

# Main content area
st.markdown('<h1 class="main-header">SculptCV</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Adaptive Resume Optimizer & Career Tools</p>', unsafe_allow_html=True)

# Display content based on selected tab
if st.session_state.current_tab == "Resume Analysis":
    st.markdown("### 📊 Resume Analysis Dashboard")
    
    if not st.session_state.resume_text:
        st.info("👈 Upload your resume in the sidebar to begin")
    elif not st.session_state.jd_text:
        st.info("👈 Enter a job description in the sidebar to continue")
    
    if st.session_state.ats_results:
        # Display mode indicator
        if st.session_state.analysis_mode == "combined" and len(st.session_state.individual_results) > 1:
            st.info(f"📊 Combined Analysis from {len(st.session_state.individual_results)} AI Models (Parallel Processing)")
        else:
            model_name = st.session_state.ats_results.get("model", "Single Model")
            st.info(f"🤖 Analysis from: {model_name}")
        
        # Top metrics
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            match_pct = st.session_state.ats_results.get("JD Match", "0%")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Match Score</div>
                <div class="metric-value">{match_pct}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            num_strengths = len(st.session_state.ats_results.get("Strengths", []))
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Strengths Found</div>
                <div class="metric-value">{num_strengths}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            num_keywords = len(st.session_state.ats_results.get("MissingKeywords", []))
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Keywords to Add</div>
                <div class="metric-value">{num_keywords}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Results in tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🔑 Missing Keywords", "✅ Strengths", "📈 Improvements", "📊 Detailed Analysis"])
        
        with tab1:
            st.markdown("#### Critical Keywords to Add")
            st.caption("Add these keywords to your resume to improve your match score")
            
            missing_keywords = st.session_state.ats_results.get("MissingKeywords", [])
            if missing_keywords:
                # Display in a grid
                cols = st.columns(3)
                for idx, keyword in enumerate(missing_keywords):
                    with cols[idx % 3]:
                        st.markdown(f"""
                        <div class="error-box">
                            <strong>❌ {keyword}</strong>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.success("Great! No critical keywords missing.")
        
        with tab2:
            st.markdown("#### Your Key Strengths")
            strengths = st.session_state.ats_results.get("Strengths", [])
            if strengths:
                for strength in strengths:
                    st.markdown(f"""
                    <div class="success-box">
                        ✓ {strength}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No specific strengths identified.")
        
        with tab3:
            st.markdown("#### Areas for Improvement")
            improvement_areas = st.session_state.ats_results.get("Improvement Areas", [])
            if improvement_areas:
                for idx, area in enumerate(improvement_areas, 1):
                    st.markdown(f"""
                    <div class="warning-box">
                        <strong>{idx}.</strong> {area}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No specific improvement areas identified.")
        
        with tab4:
            st.markdown("#### Detailed Skills Gap Analysis")
            detailed_analysis = st.session_state.ats_results.get("Detailed_Skills_Gap_Analysis", "")
            if detailed_analysis:
                st.write(detailed_analysis)
            else:
                st.info("No detailed analysis available.")

elif st.session_state.current_tab == "Cover Letter Generator":
    st.markdown("### ✍️ AI Cover Letter Generator")
    
    if not st.session_state.resume_text:
        st.info("👈 Upload your resume in the sidebar first")
    elif not st.session_state.jd_text:
        st.info("👈 Enter a job description in the sidebar first")
    elif not st.session_state.cover_letter:
        st.info("👈 Click 'Generate Cover Letter' in the sidebar to create your personalized cover letter")
    
    if st.session_state.cover_letter:
        st.success("✅ Your cover letter has been generated successfully!")
        
        st.divider()
        
        # Display the cover letter
        st.markdown("#### Your Personalized Cover Letter")
        st.markdown(f'<div class="cover-letter-box">{st.session_state.cover_letter.replace(chr(10), "<br>")}</div>', 
                   unsafe_allow_html=True)
        
        st.divider()
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            # Download button
            cover_letter_download = st.session_state.cover_letter.encode()
            st.download_button(
                label="📥 Download as TXT",
                data=cover_letter_download,
                file_name="SculptCV_Cover_Letter.txt",
                mime="text/plain",
                use_container_width=True
            )
        
        with col2:
            # Copy instruction
            if st.button("📋 Copy Text", use_container_width=True):
                st.info("Select and copy the text above")
        
        with col3:
            st.caption("💡 Remember to personalize with your contact details before sending")
        
        # Tips section
        with st.expander("📚 Tips for Using Your Cover Letter"):
            st.markdown("""
            #### Best Practices:
            
            1. **Personalize Further:**
               - Add your full name and contact information at the top
               - Include the hiring manager's name if known
               - Add the company's address
            
            2. **Review & Edit:**
               - Read through carefully and adjust tone to match your style
               - Verify all specific details and achievements
               - Check for any technical terms or jargon
            
            3. **Format Professionally:**
               - Use a clean, professional font (11-12pt)
               - Maintain consistent spacing
               - Keep to one page
            
            4. **Final Checks:**
               - Proofread for grammar and spelling
               - Ensure it addresses the specific job posting
               - Have someone else review it
               - Save as PDF before sending
            
            5. **Customization:**
               - Adjust examples to be more specific
               - Add quantifiable achievements if missing
               - Ensure enthusiasm comes through naturally
            """)

elif st.session_state.current_tab == "Interview Prep":
    st.markdown("### 🎯 Interview Preparation Guide")
    
    if not st.session_state.resume_text:
        st.info("👈 Upload your resume in the sidebar first")
    elif not st.session_state.jd_text:
        st.info("👈 Enter a job description in the sidebar first")
    elif not st.session_state.interview_questions:
        st.info("👈 Click 'Generate Interview Questions' in the sidebar to get personalized interview prep")
    
    if st.session_state.interview_questions:
        st.success("✅ Personalized interview questions generated based on your resume and the job description!")
        
        st.divider()
        
        # Display questions in organized sections
        q_data = st.session_state.interview_questions
        
        # Technical Questions
        st.markdown("### 💻 Technical Questions")
        st.caption("Prepare detailed answers covering your technical expertise and experience")
        
        tech_questions = q_data.get("Technical_Questions", [])
        if tech_questions:
            for idx, question in enumerate(tech_questions, 1):
                st.markdown(f"""
                <div class="question-card">
                    <strong>{idx}.</strong> {question}
                </div>
                """, unsafe_allow_html=True)
        
        st.divider()
        
        # Behavioral Questions
        st.markdown("### 🤝 Behavioral Questions")
        st.caption("Use the STAR method (Situation, Task, Action, Result) for these questions")
        
        behavioral_questions = q_data.get("Behavioral_Questions", [])
        if behavioral_questions:
            for idx, question in enumerate(behavioral_questions, 1):
                st.markdown(f"""
                <div class="question-card">
                    <strong>{idx}.</strong> {question}
                </div>
                """, unsafe_allow_html=True)
        
        st.divider()
        
        # Scenario-Based Questions
        st.markdown("### 🧩 Scenario-Based Questions")
        st.caption("Think through these real-world problems and practice explaining your approach")
        
        scenario_questions = q_data.get("Scenario_Questions", [])
        if scenario_questions:
            for idx, question in enumerate(scenario_questions, 1):
                st.markdown(f"""
                <div class="question-card">
                    <strong>{idx}.</strong> {question}
                </div>
                """, unsafe_allow_html=True)
        
        st.divider()
        
        # Key Questions with Talking Points
        st.markdown("### ⭐ Priority Questions with Talking Points")
        st.caption("Focus on these challenging questions and use these talking points as guidance")
        
        key_prep = q_data.get("Key_Question_Prep", [])
        if key_prep:
            for idx, item in enumerate(key_prep, 1):
                question = item.get("question", "")
                talking_points = item.get("talking_points", [])
                
                with st.expander(f"**Question {idx}:** {question}"):
                    st.markdown("**Suggested Talking Points:**")
                    for point in talking_points:
                        st.markdown(f"""
                        <div class="info-box">
                            • {point}
                        </div>
                        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Download all questions
        col1, col2 = st.columns([1, 3])
        with col1:
            all_questions_text = f"""INTERVIEW PREPARATION GUIDE
Generated by SculptCV

=== TECHNICAL QUESTIONS ===
{chr(10).join([f"{i+1}. {q}" for i, q in enumerate(tech_questions)])}

=== BEHAVIORAL QUESTIONS ===
{chr(10).join([f"{i+1}. {q}" for i, q in enumerate(behavioral_questions)])}

=== SCENARIO-BASED QUESTIONS ===
{chr(10).join([f"{i+1}. {q}" for i, q in enumerate(scenario_questions)])}

=== PRIORITY QUESTIONS WITH TALKING POINTS ===
{chr(10).join([f"{i+1}. {item.get('question', '')}{chr(10)}   Talking Points:{chr(10)}" + chr(10).join([f"   - {p}" for p in item.get('talking_points', [])]) for i, item in enumerate(key_prep)])}
"""
            
            st.download_button(
                label="📥 Download Questions",
                data=all_questions_text.encode(),
                file_name="SculptCV_Interview_Prep.txt",
                mime="text/plain",
                use_container_width=True
            )
        
        with col2:
            st.info("💡 Practice answering these questions out loud and time yourself. Aim for 2-3 minute responses.")
        
        # Interview tips
        with st.expander("📖 General Interview Tips"):
            st.markdown("""
            #### Before the Interview:
            - Research the company thoroughly (products, culture, recent news)
            - Prepare 3-5 questions to ask the interviewer
            - Review your resume and be ready to explain each point
            - Practice your answers out loud
            - Prepare specific examples from your experience
            
            #### During the Interview:
            - Use the STAR method for behavioral questions
            - Ask clarifying questions if needed
            - Be honest about what you don't know
            - Show enthusiasm for the role and company
            - Take notes during the interview
            
            #### Technical Interviews:
            - Think out loud while solving problems
            - Ask about constraints and edge cases
            - Start with a simple solution, then optimize
            - Test your code with examples
            - Discuss trade-offs in your approach
            
            #### After the Interview:
            - Send a thank-you email within 24 hours
            - Reference specific topics discussed
            - Reiterate your interest in the position
            - Follow up if you don't hear back in the expected timeframe
            """)

# # Footer
# st.divider()
# col1, col2 = st.columns([2, 1])

# with col1:
#     with st.expander("📖 How to Use SculptCV"):
#         st.markdown("""
#         ### Quick Start Guide
        
#         **Resume Analysis:**
#         1. Upload your resume (PDF format)
#         2. Paste the complete job description
#         3. Choose between Combined Analysis (all 3 models) or Single Model
#         4. Click "Analyze Resume" and review results
#         5. Use insights to improve your resume
        
#         **Cover Letter Generator:**
#         1. Upload your resume and job description
#         2. Navigate to "Cover Letter Generator"
#         3. Select your preferred AI model
#         4. Click "Generate Cover Letter"
#         5. Download and customize as needed
        
#         **Interview Prep:**
#         1. Upload your resume and job description
#         2. Navigate to "Interview Prep"
#         3. Select your preferred AI model
#         4. Click "Generate Interview Questions"
#         5. Practice answers and download the prep guide
        
#         **Pro Tips:**
#         - Use Combined Analysis for comprehensive insights (faster with parallel processing)
#         - Use Single Model for quick checks or specific model preferences
#         - Add missing keywords naturally throughout your resume
#         - Focus on quantifiable achievements
#         - Practice interview answers out loud
#         """)

# with col2:
#     st.markdown("**⚡ Features:**")
#     st.caption("✓ Multi-Model Analysis")
#     st.caption("✓ Parallel Processing")
#     st.caption("✓ Interview Prep")
#     st.caption("✓ Cover Letter Generator")

#     st.caption("SculptCV v2.0.0 | © 2025 | Powered by AWS Bedrock & OpenRouter")
        
#     # Gauge Chart and Summary
#     match_str = st.session_state.ats_results.get("JD Match", "0%").strip('%')
#     try:
#         match_value = float(match_str)
#     except:
#         match_value = 0
    
#     if match_value < 50:
#         color = "#dc3545"
#         status = "Needs Improvement"
#     elif match_value < 70:
#         color = "#ffc107"
#         status = "Good Start"
#     else:
#         color = "#28a745"
#         status = "Excellent Match"
    
#     col1, col2 = st.columns([1, 1])
    
#     with col1:
#         fig = go.Figure(go.Indicator(
#             mode = "gauge+number",
#             value = match_value,
#             domain = {'x': [0, 1], 'y': [0, 1]},
#             title = {'text': f"<b>Status: {status}</b>", 'font': {'size': 20}},
#             gauge = {
#                 'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkgray"},
#                 'bar': {'color': color, 'thickness': 0.75},
#                 'bgcolor': "white",
#                 'borderwidth': 2,
#                 'bordercolor': "gray",
#                 'steps': [
#                     {'range': [0, 50], 'color': '#ffe6e6'},
#                     {'range': [50, 70], 'color': '#fff7e6'},
#                     {'range': [70, 100], 'color': '#e6ffe6'}
#                 ],
#                 'threshold': {
#                     'line': {'color': "black", 'width': 4},
#                     'thickness': 0.75,
#                     'value': match_value
#                 }
#             }
#         ))
        
#         fig.update_layout(
#             height=300, 
#             margin=dict(l=20, r=20, t=60, b=20),
#             paper_bgcolor='rgba(0,0,0,0)',
#             font={'size': 16}
#         )
#         st.plotly_chart(fig, use_container_width=True)
    
#     with col2:
#         st.markdown("#### 📝 Profile Summary")
#         profile_summary = st.session_state.ats_results.get("Profile Summary", "No summary available.")
#         st.info(profile_summary)
        
#         # Show individual model scores if combined mode
#         if len(st.session_state.individual_results) > 1:
#             st.markdown("##### Individual Model Scores:")
#             for result in st.session_state.individual_results:
#                 short_name = result.get("short_name", "Model")
#                 model_score = result.get("JD Match", "N/A")
#                 st.caption(f"• {short_name}: **{model_score}**")
    
#     st.divider()