"""
Streamlit Frontend for RAG System
Clean, user-friendly interface for asking questions
"""

import streamlit as st
import requests

# Configuration
API_URL = "http://localhost:8000/api/query"

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Base Q&A",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f8f9fa;
        border-left: 4px solid #1E88E5;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
    .score-badge {
        background-color: #1E88E5;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
    }
    .answer-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">🤖 AI Knowledge Base</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ask questions about Artificial Intelligence</p>', unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Question input
with st.form(key="query_form"):
    question = st.text_input(
        "Your Question",
        placeholder="e.g., What is Artificial Intelligence?",
        label_visibility="collapsed"
    )
    submit_button = st.form_submit_button("🔍 Ask Question")

# Handle form submission
if submit_button:
    # Validate input
    if not question or not question.strip():
        st.error("⚠️ Please enter a question before submitting.")
    else:
        with st.spinner("🔍 Searching knowledge base..."):
            try:
                # Make API request
                response = requests.post(
                    API_URL,
                    json={"question": question.strip()},
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Display answer
                    st.markdown("### 💡 Answer")
                    st.markdown(f'<div class="answer-box">{data["answer"]}</div>', unsafe_allow_html=True)
                    
                    # Display sources
                    if data["sources"]:
                        st.markdown("### 📚 Sources Used")
                        for i, source in enumerate(data["sources"], 1):
                            with st.expander(f"Source {i} (Relevance: {source['score']:.1%})"):
                                st.markdown(source["content"])
                    else:
                        st.info("No relevant sources found in the knowledge base.")
                        
                elif response.status_code == 400:
                    error_detail = response.json().get("detail", "Invalid request")
                    st.error(f"⚠️ {error_detail}")
                else:
                    st.error(f"❌ Server error: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to the API server. Please make sure the backend is running (uvicorn main:app --port 8000)")
            except requests.exceptions.Timeout:
                st.error("⏱️ Request timed out. Please try again.")
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")

# Footer with info
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem;">
    <p>This system uses RAG (Retrieval-Augmented Generation) to answer questions based on a curated AI knowledge base.</p>
    <p>Answers are grounded in the knowledge base and will indicate when information is not available.</p>
</div>
""", unsafe_allow_html=True)
