import streamlit as st
import threading
import queue
import sys
import os

# ----------------------------------------------------------
# Fix Python path so Streamlit can import master_agent
# ----------------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from master_agent import run_master_pipeline

# ----------------------------------------------------------
# Queue to receive events from background thread
# ----------------------------------------------------------
events = queue.Queue()

# ----------------------------------------------------------
# Background pipeline runner
# ----------------------------------------------------------
def run_pipeline_thread(topic):
    try:
        events.put(("log", f"🚀 Starting pipeline for: {topic}"))

        summary = run_master_pipeline(
            topic=topic,
            n_rows=5000,          # safe size
            workdir="ui_run",
            progress_callback=lambda msg: events.put(("log", msg))
        )

        # ALWAYS send done event
        events.put(("done", summary))

    except Exception as e:
        # ALWAYS send error event
        events.put(("error", str(e)))


# ----------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------
st.set_page_config(page_title="Master AI Pipeline", layout="wide")

st.title("🔍 Automated AI Pipeline (Dataset → Research → Model → Summary)")

topic = st.text_input("Enter your topic", "lung cancer detection")

if st.button("Run Pipeline"):
    st.write("⚡ Starting agents... Please wait.")
    worker = threading.Thread(target=run_pipeline_thread, args=(topic,), daemon=True)
    worker.start()

    # Real-time event loop
    log_container = st.container()

    while True:
        try:
            event_type, data = events.get(timeout=0.1)

            if event_type == "log":
                log_container.write(data)

            elif event_type == "done":
                st.success("🎉 Pipeline Completed Successfully!")
                st.subheader("Final Summary")
                st.json(data)
                st.stop()

            elif event_type == "error":
                st.error("❌ Pipeline Failed")
                st.write(data)
                st.stop()

        except queue.Empty:
            # No events yet → continue looping
            pass
