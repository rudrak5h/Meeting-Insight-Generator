import streamlit as st
import whisper
import os
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(page_title="Meeting Insight Generator", layout="wide")

st.title("🎙️ AI-Powered Meeting Insight Generator")
st.markdown("Upload meeting audio or paste transcript to generate structured insights.")

# --------------------------------------------------
# Load Models
# --------------------------------------------------

@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

@st.cache_resource
def load_summarizer():
    model_name = "facebook/bart-large-cnn"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

whisper_model = load_whisper()
tokenizer, model = load_summarizer()

# --------------------------------------------------
# Summarization
# --------------------------------------------------

def summarize_text(text):
    text = text[:3000]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=250,
        min_length=100,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# --------------------------------------------------
# Clean Extraction Logic
# --------------------------------------------------

def extract_decisions(text):
    sentences = re.split(r'[.?!]', text)
    keywords = ["approved", "passed", "agreed", "decided", "carried", "adopted"]

    results = []
    for s in sentences:
        if any(k in s.lower() for k in keywords) and len(s.strip()) > 40:
            results.append(s.strip())

    if not results:
        return ["No clear decisions finalized."]

    return results[:8]

def extract_action_items(text):
    sentences = re.split(r'[.?!]', text)
    keywords = ["will", "shall", "action", "follow up", "assign", "prepare", "complete"]

    results = []
    for s in sentences:
        if any(k in s.lower() for k in keywords) and len(s.strip()) > 40:
            results.append(s.strip())

    if not results:
        return ["No action items assigned."]

    return results[:8]

def extract_key_points(summary):
    sentences = re.split(r'[.?!]', summary)
    points = [s.strip() for s in sentences if len(s.strip()) > 40]

    if not points:
        return ["No major discussion points identified."]

    return points[:6]

# --------------------------------------------------
# Input Section
# --------------------------------------------------

meeting_title = st.text_input("Meeting Title (Optional)")

meeting_type = st.selectbox(
    "Meeting Type",
    ["General", "Stand-up", "Planning", "Review", "Discussion"]
)

input_option = st.radio(
    "Choose Input Type",
    ["Paste Transcript", "Upload Audio File"]
)

transcript = ""

if input_option == "Paste Transcript":
    transcript = st.text_area("Paste Meeting Transcript Here", height=250)

elif input_option == "Upload Audio File":
    audio_file = st.file_uploader("Upload MP3 or WAV File", type=["mp3", "wav"])

    if audio_file is not None:
        temp_audio_path = "temp_audio.mp3"

        with open(temp_audio_path, "wb") as f:
            f.write(audio_file.read())

        with st.spinner("Transcribing audio..."):
            result = whisper_model.transcribe(temp_audio_path)
            transcript = result["text"]

        os.remove(temp_audio_path)

        st.subheader("📝 Transcribed Text")
        st.write(transcript)

# --------------------------------------------------
# Generate Insights
# --------------------------------------------------

if st.button("🚀 Generate Meeting Insights"):

    if transcript.strip() == "":
        st.warning("Please provide transcript or upload audio.")
    else:
        with st.spinner("Analyzing meeting content..."):

            summary = summarize_text(transcript)
            key_points = extract_key_points(summary)
            decisions = extract_decisions(transcript)
            action_items = extract_action_items(transcript)

        st.success("Insights Generated Successfully!")

        # Metrics for judges
        colA, colB, colC = st.columns(3)
        colA.metric("Discussion Points", len(key_points))
        colB.metric("Decisions Identified", len(decisions))
        colC.metric("Action Items", len(action_items))

        st.markdown("---")

        st.subheader("📌 Meeting Summary")
        st.write(summary)

        st.subheader("🗂️ Key Discussion Points")
        for point in key_points:
            st.markdown(f"- {point}")

        st.subheader("✅ Decisions Made")
        for d in decisions:
            st.markdown(f"- {d}")

        st.subheader("📋 Action Items")
        for a in action_items:
            st.markdown(f"- {a}")

        final_output = f"""
Meeting Title: {meeting_title}
Meeting Type: {meeting_type}

SUMMARY:
{summary}

KEY DISCUSSION POINTS:
{chr(10).join(key_points)}

DECISIONS MADE:
{chr(10).join(decisions)}

ACTION ITEMS:
{chr(10).join(action_items)}
"""

        st.download_button(
            label="📥 Download Insights as Text File",
            data=final_output,
            file_name="meeting_insights.txt",
            mime="text/plain"
        )
