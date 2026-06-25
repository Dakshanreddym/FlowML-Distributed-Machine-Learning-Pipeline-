import os
import time
import requests
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="FlowML Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Theme & Glassmorphism)
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #e0e6ed;
    }
    .stButton>button {
        background-color: #6366f1;
        color: white;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #4f46e5;
        box-shadow: 0 0 12px #6366f1;
    }
    .status-badge {
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .status-queued { background-color: #4b5563; color: white; }
    .status-running { background-color: #d97706; color: white; }
    .status-completed { background-color: #059669; color: white; }
    .status-failed { background-color: #dc2626; color: white; }
    
    .card {
        background-color: #1f2937;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);
        margin-bottom: 20px;
        border: 1px solid #374151;
    }
    </style>
""", unsafe_allowed_html=True)

# Helper functions to talk to FastAPI
def check_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def submit_experiment(spec):
    try:
        r = requests.post(f"{API_URL}/experiments", json=spec, timeout=5)
        if r.status_code == 201:
            return r.json()
        else:
            st.error(f"Error submitting experiment: {r.text}")
    except Exception as e:
        st.error(f"Failed to connect to API: {e}")
    return None

def get_experiments():
    try:
        r = requests.get(f"{API_URL}/experiments", timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []

def get_experiment_details(exp_id):
    try:
        r = requests.get(f"{API_URL}/experiments/{exp_id}", timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def delete_experiment(exp_id):
    try:
        r = requests.delete(f"{API_URL}/experiments/{exp_id}", timeout=5)
        return r.status_code == 200
    except Exception:
        return False

def run_inference(exp_id, input_data):
    try:
        r = requests.post(
            f"{API_URL}/experiments/{exp_id}/inference",
            json={"data": input_data},
            timeout=5
        )
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Inference error: {r.json().get('detail', r.text)}")
    except Exception as e:
        st.error(f"Failed to run inference: {e}")
    return None

# Sidebar layout
st.sidebar.markdown("# ⚡ FlowML Control Panel")
st.sidebar.markdown("Submit & monitor machine learning pipelines.")

# Health check display
health = check_health()
if health:
    st.sidebar.success(f"● API Status: ONLINE")
    st.sidebar.caption(f"Redis connected: Yes | Workers detected: {health.get('estimated_workers', 0)}")
else:
    st.sidebar.error(f"○ API Status: OFFLINE")
    st.sidebar.caption(f"URL: {API_URL}")

st.sidebar.divider()

# Create submission form
st.sidebar.subheader("🚀 Submit New Experiment")
model_type = st.sidebar.selectbox("Model Architecture", ["cnn", "mlp"], index=0)
dataset_type = st.sidebar.selectbox("Dataset", ["synthetic", "MNIST", "FashionMNIST"], index=0)
epochs = st.sidebar.slider("Epochs", min_value=1, max_value=10, value=3)
batch_size = st.sidebar.select_slider("Batch Size", options=[16, 32, 64, 128], value=64)
lr = st.sidebar.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.001, format="%.4f")
workers = st.sidebar.slider("DDP Worker Processes", min_value=1, max_value=4, value=2)
distributed_toggle = st.sidebar.checkbox("Distributed DDP Mode", value=True)

if st.sidebar.button("Launch Experiment"):
    spec = {
        "model_type": model_type,
        "dataset_type": dataset_type,
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr
        },
        "workers": workers,
        "distributed": distributed_toggle
    }
    res = submit_experiment(spec)
    if res:
        st.sidebar.toast(f"Experiment {res['id']} submitted!")
        st.rerun()

# Main page layout
st.title("📊 ML Orchestration & Distributed Training")

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📋 Experiments Queue")
    experiments = get_experiments()
    
    if not experiments:
        st.info("No experiments found. Submit one from the sidebar!")
    else:
        # Convert to pandas dataframe for nice rendering
        rows = []
        for exp in experiments:
            status = exp['status']
            badge = f'<span class="status-badge status-{status}">{status.upper()}</span>'
            rows.append({
                "ID": exp['id'],
                "Model": exp['spec']['model_type'],
                "Dataset": exp['spec']['dataset_type'],
                "Status": badge,
                "Epochs": exp['spec']['hyperparams']['epochs'],
                "Progress": f"{exp['progress']}%",
                "Created At": exp['created_at'].split("T")[1][:8] if "T" in exp['created_at'] else exp['created_at']
            })
            
        df = pd.DataFrame(rows)
        st.write(df.to_html(escape=False, index=False), unsafe_allowed_html=True)
        st.caption("Auto-refreshing status...")

with col_right:
    st.subheader("⚙️ System Control")
    if experiments:
        selected_id = st.selectbox("Select Experiment to Details / Inference", [e['id'] for e in experiments])
        
        # Action buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🗑️ Delete/Cancel"):
                if delete_experiment(selected_id):
                    st.success(f"Deleted {selected_id}")
                    time.sleep(1)
                    st.rerun()
        with col_btn2:
            if st.button("🔄 Refresh"):
                st.rerun()
    else:
        st.write("Submit experiments to unlock details and inference serving.")
        selected_id = None

st.divider()

# Live Metrics & Inference Panel
if selected_id:
    exp_details = get_experiment_details(selected_id)
    if exp_details:
        st.subheader(f"🔍 Experiment Details: {selected_id}")
        
        # Details metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Status", exp_details['status'].upper())
        c2.metric("Progress", f"{exp_details['progress']}%")
        c3.metric("Model Architecture", exp_details['spec']['model_type'].upper())
        c4.metric("Dataset", exp_details['spec']['dataset_type'])
        
        if exp_details['error_message']:
            st.error(f"Error Message: {exp_details['error_message']}")

        # Plots
        metrics_history = exp_details.get("metrics_history", [])
        if metrics_history:
            st.markdown("### 📈 Live Training Curves")
            df_metrics = pd.DataFrame([m for m in metrics_history])
            
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.line_chart(df_metrics.set_index("epoch")["loss"], use_container_width=True)
                st.caption("Validation Loss per Epoch")
            with p_col2:
                st.line_chart(df_metrics.set_index("epoch")["accuracy"], use_container_width=True)
                st.caption("Validation Accuracy per Epoch")
        else:
            if exp_details['status'] in ['queued', 'running']:
                st.info("Metrics will populate here as training starts and progresses.")
                # Auto refresh in running state
                time.sleep(2)
                st.rerun()
            else:
                st.warning("No metrics reported for this run.")

        # Inference Serving section
        st.markdown("---")
        st.markdown("### 🔮 Inference Serving Test Panel")
        
        if exp_details['status'] != 'completed':
            st.warning("Inference testing is only available for COMPLETED experiments.")
        else:
            # Generate a test pattern
            test_col1, test_col2 = st.columns([1, 2])
            
            with test_col1:
                st.write("Generate test inputs:")
                
                # Setup seed based on state to vary samples
                if "inference_seed" not in st.session_state:
                    st.session_state.inference_seed = 0
                
                if st.button("🎲 Generate Random Sample"):
                    st.session_state.inference_seed += 1
                
                # Create a sample input vector
                np.random.seed(st.session_state.inference_seed)
                
                # Let's create visualizable patterns depending on dataset
                if exp_details['spec']['dataset_type'] == "FashionMNIST":
                    # Generate a fake clothing layout (like a shirt or boot)
                    pattern = np.zeros((28, 28))
                    choice = st.session_state.inference_seed % 3
                    if choice == 0:  # Shirt: vertical body
                        pattern[4:24, 8:20] = 0.8
                        pattern[8:18, 5:8] = 0.5
                        pattern[8:18, 20:23] = 0.5
                    elif choice == 1:  # Boot: L shape
                        pattern[12:24, 16:22] = 0.9
                        pattern[20:24, 6:16] = 0.9
                    else:  # Trouser: Two legs
                        pattern[4:12, 10:18] = 0.8
                        pattern[12:26, 8:12] = 0.7
                        pattern[12:26, 16:20] = 0.7
                    pattern += np.random.normal(0, 0.1, (28, 28))
                    pattern = np.clip(pattern, 0.0, 1.0)
                    labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
                elif exp_details['spec']['dataset_type'] == "MNIST":
                    # Generate a digit structure (like a 1, 0, or 7)
                    pattern = np.zeros((28, 28))
                    choice = st.session_state.inference_seed % 3
                    if choice == 0:  # Zero: circle
                        for r in range(28):
                            for c in range(28):
                                dist = (r-14)**2 + (c-14)**2
                                if 40 < dist < 90:
                                    pattern[r, c] = 0.9
                    elif choice == 1:  # One: vertical line
                        pattern[4:24, 13:16] = 0.9
                    else:  # Seven: top horizontal and diagonal line
                        pattern[4:7, 6:22] = 0.9
                        for i in range(17):
                            pattern[6+i, 21-i] = 0.9
                    pattern += np.random.normal(0, 0.1, (28, 28))
                    pattern = np.clip(pattern, 0.0, 1.0)
                    labels = [str(i) for i in range(10)]
                else:  # Synthetic
                    # Random noise
                    pattern = np.random.normal(0, 0.5, (28, 28))
                    pattern = np.clip(pattern, -1.0, 1.0)
                    labels = [f"Class {i}" for i in range(10)]
                
                # Render representation of image
                fig, ax = plt.subplots(figsize=(3, 3))
                ax.imshow(pattern, cmap="gray")
                ax.axis("off")
                st.pyplot(fig)
            
            with test_col2:
                st.write("Perform prediction on server:")
                
                if st.button("🔮 Query Inference"):
                    flat_input = pattern.flatten().tolist()
                    with st.spinner("Calling model API..."):
                        inf_res = run_inference(selected_id, flat_input)
                        
                    if inf_res:
                        pred_idx = inf_res["prediction"]
                        pred_label = labels[pred_idx]
                        
                        st.success(f"Predicted Output: **{pred_label}** (Index {pred_idx})")
                        
                        # Bar chart for distribution
                        st.write("Probability Distribution:")
                        prob_df = pd.DataFrame({
                            "Category": labels,
                            "Probability": inf_res["probabilities"]
                        })
                        st.bar_chart(prob_df.set_index("Category"))
