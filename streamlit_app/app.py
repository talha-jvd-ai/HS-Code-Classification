import streamlit as st
import requests
import pandas as pd
import json
import time
from io import BytesIO

# API configuration
API_URL = "http://localhost:8000/api/v1"

st.set_page_config(
    page_title="HS Code Classifier",
    page_icon="🏷️",
    layout="wide"
)

st.title("HS Code Classification System")
st.markdown("AI-powered goods classification for customs and international trade")

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("""
    This system uses RAG (Retrieval Augmented Generation) to classify goods 
    into HS (Harmonized System) codes based on short descriptions.
    
    **Features:**
    - Single item classification
    - Batch CSV/Excel upload
    - Confidence-based user feedback
    - Learning from corrections
    """)
    
    # Health check
    st.header("System Status")
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            health = response.json()
            st.success("✅ API Connected")
            st.write(f"Qdrant: {'✅' if health['qdrant_connected'] else '❌'}")
            st.write(f"PostgreSQL: {'✅' if health['postgres_connected'] else '❌'}")
            st.write(f"OpenAI: {'✅' if health['openai_configured'] else '❌'}")
        else:
            st.error("❌ API Error")
    except:
        st.error("❌ API Offline")

# Main content
tab1, tab2, tab3 = st.tabs(["Single Item", "Batch Upload", "Results"])

# Tab 1: Single Item Classification
# Tab 1: Single Item Classification
with tab1:
    st.header("Single Item Classification")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        description = st.text_area(
            "Item Description",
            placeholder="e.g., JACKET, IRON SWORD, SMARTPHONE",
            height=100,
            key="description_input"
        )
    
    with col2:
        country = st.text_input(
            "Country of Origin",
            value="CN",
            max_chars=2,
            help="2-letter country code (e.g., CN, US, DE)",
            key="country_input"
        ).upper()
    
    if st.button("Classify Item", type="primary"):
        if not description:
            st.error("Please enter an item description")
        elif len(country) != 2:
            st.error("Country code must be 2 letters")
        else:
            with st.spinner("Classifying..."):
                try:
                    response = requests.post(
                        f"{API_URL}/classify/single",
                        json={
                            "description": description,
                            "country": country
                        },
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        # Store result in session state
                        st.session_state.classification_result = response.json()
                        st.session_state.input_description = description
                        st.rerun()
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                
                except requests.exceptions.Timeout:
                    st.error("Request timed out. Please try again.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Display results if they exist in session state
    if "classification_result" in st.session_state:
        result = st.session_state.classification_result
        
        # Show enhanced description
        if result.get("enhanced_description") != st.session_state.get("input_description"):
            st.info(f"Enhanced: {result['enhanced_description']}")
        
        st.success(f"✅ Classification complete in {result['processing_time_ms']}ms")
        
        if result["requires_selection"]:
            st.warning("⚠️ Low confidence - Please select the correct HS code:")
            
            options = result["options"]
            
            selected_idx = st.radio(
                "Select correct HS Code:",
                range(len(options)),
                format_func=lambda i: (
                    f"**{options[i]['hs_code']}** - "
                    f"Confidence: {options[i]['confidence_8_digit']:.1f}% (8-digit), "
                    f"{options[i]['confidence_10_digit']:.1f}% (10-digit)\n"
                    f"Similar: {options[i].get('similar_description', 'N/A')}"
                ),
                key="hs_code_selection"
            )
            
            if st.button("Confirm Selection", key="confirm_btn"):
                try:
                    feedback_response = requests.post(
                        f"{API_URL}/feedback",
                        json={
                            "classification_id": result["classification_id"],
                            "selected_hs_code": options[selected_idx]["hs_code"]
                        },
                        timeout=10
                    )
                    
                    if feedback_response.status_code == 200:
                        st.success("Thank you! your selection has been recorded and the system will learn from it.")
                        st.balloons()
                        # Clear session state
                        del st.session_state.classification_result
                        del st.session_state.input_description
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(f"❌ Error submitting feedback: {feedback_response.text}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            # High confidence - show result
            st.markdown("### Classification Result")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("HS Code", result["predicted_hs_code"])
            with col2:
                st.metric("8-Digit Confidence", f"{result['confidence_8_digit']:.1f}%")
            with col3:
                st.metric("10-Digit Confidence", f"{result['confidence_10_digit']:.1f}%")
            
            # Clear button
            if st.button("🔄 Classify Another Item"):
                del st.session_state.classification_result
                del st.session_state.input_description
                st.rerun()

# Tab 2: Batch Upload
with tab2:
    st.header("Batch Classification")
    st.markdown("Upload a CSV or Excel file with your items for batch classification.")
    
    st.info("""
    **Required columns:**
    - `Item Description` - Product description
    - `Item Country Of Origin` - 2-letter country code (optional, defaults to CN)
    """)
    
    uploaded_file = st.file_uploader(
        "Choose file",
        type=["csv", "xlsx", "xls"],
        help="Upload CSV or Excel file"
    )
    
    if uploaded_file:
        # Preview file
        try:
            if uploaded_file.name.endswith('.csv'):
                preview_df = pd.read_csv(uploaded_file)
            else:
                preview_df = pd.read_excel(uploaded_file)
            
            st.subheader("File Preview")
            st.dataframe(preview_df.head(10), use_container_width=True)
            
            st.write(f"Total rows: {len(preview_df)}")
            
            # Reset file pointer
            uploaded_file.seek(0)
            
            if st.button("🚀 Process Batch", type="primary"):
                with st.spinner("Uploading and starting batch job..."):
                    try:
                        files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                        response = requests.post(
                            f"{API_URL}/classify/batch",
                            files=files,
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.success(f"✅ Batch job created: {result['batch_id']}")
                            st.session_state.batch_id = result['batch_id']
                        else:
                            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                    
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
    
    # Check batch status
    if 'batch_id' in st.session_state:
        st.divider()
        st.subheader("Batch Job Status")
        
        col1, col2 = st.columns([3, 1])
        
        with col2:
            if st.button("🔄 Refresh Status"):
                st.rerun()
        
        try:
            response = requests.get(
                f"{API_URL}/status/{st.session_state.batch_id}",
                timeout=10
            )
            
            if response.status_code == 200:
                status = response.json()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Status", status["status"].upper())
                with col2:
                    st.metric("Progress", f"{status['progress_percent']:.1f}%")
                with col3:
                    st.metric("Processed", f"{status['processed_items']}/{status['total_items']}")
                
                # Progress bar
                st.progress(status['progress_percent'] / 100)
                
                # Show results if completed
                if status["status"] == "completed" and status["results"]:
                    st.success("✅ Batch processing complete!")
                    
                    results_df = pd.DataFrame(status["results"])
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Download button
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results",
                        csv,
                        file_name=f"classification_results_{st.session_state.batch_id}.csv",
                        mime="text/csv"
                    )
        
        except Exception as e:
            st.error(f"Error checking status: {str(e)}")

# Tab 3: Results History
with tab3:
    st.header("Classification Results")
    st.info("Results history will be displayed here in future versions")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>HS Code Classification System v0.1.0 | Powered by RAG + OpenAI</p>
</div>
""", unsafe_allow_html=True)