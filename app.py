import streamlit as st
import os
import cv2
from openai import OpenAI

# Initialize OpenAI Client (Pulls from your system .bashrc setting automatically)
client = OpenAI()

# --- HELPER FUNCTIONS ---
def extract_audio_and_frames(video_path, output_dir, frame_interval_seconds=10):
    """Core extraction layers (Optimized for Streamlit playback)"""
    os.makedirs(output_dir, exist_ok=True)
    audio_path = os.path.join(output_dir, "extracted_audio.mp3")
    
    # Extract audio track
    os.system(f"ffmpeg -i {video_path} -q:a 0 -map a {audio_path} -y > /dev/null 2>&1")
    
    # Extract structural meta frames
    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = int(fps * frame_interval_seconds)
    
    frame_count = 0
    saved_frames = []
    
    while True:
        success, frame = video.read()
        if not success:
            break
        if frame_count % frame_interval == 0:
            timestamp_sec = int(frame_count / fps)
            frame_filename = os.path.join(output_dir, f"frame_{timestamp_sec}s.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_frames.append({"timestamp": timestamp_sec, "path": frame_filename})
        frame_count += 1
        
    video.release()
    return audio_path, saved_frames

def cloud_transcribe_audio(audio_path):
    """Instantly pulls speech data via Cloud API"""
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1", 
            file=audio_file,
            response_format="verbose_json"
        )
    
    if hasattr(response, "segments") and response.segments is not None:
        formatted_segments = []
        for seg in response.segments:
            formatted_segments.append({
                "start": seg.start if hasattr(seg, "start") else 0,
                "end": seg.end if hasattr(seg, "end") else 10,
                "text": seg.text if hasattr(seg, "text") else ""
            })
        return formatted_segments
    return [{"start": 0, "end": 10, "text": response.text if hasattr(response, "text") else ""}]

def synthesize_to_markdown(transcript_segments, frames):
    """Generates structured documentation text"""
    timeline_context = ""
    for seg in transcript_segments:
        timeline_context += f"[{int(seg['start'])}s - {int(seg['end'])}s]: {seg['text']}\n"
    frame_context = ", ".join([f"Keyframe at {f['timestamp']}s" for f in frames])

    system_prompt = "You are an expert technical writer. Take the video audio timeline and markers to construct a clean, step-by-step markdown manual."
    user_prompt = f"--- TIMELINE ---\n{timeline_context}\n\n--- MARKERS ---\n{frame_context}\n\nBuild detailed tutorial manual text now."

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    )
    return response.choices[0].message.content

# --- STREAMLIT UI DESIGN ---
st.set_page_config(page_title="Video-to-Action AI Pipeline", page_icon="🎬", layout="wide")

st.title("🎬 Video-to-Action AI Documentation Pipeline")
st.markdown("Upload any technical tutorial or coding video, and let AI compile it into functional Markdown docs instantly.")

# Create a clean side-by-side web layout
col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Upload Media")
    uploaded_file = st.file_uploader("Choose a video file...", type=["mp4", "mov", "avi", "mkv","webm"])
    
    if uploaded_file is not None:
        # Create directories and save uploaded video file locally
        os.makedirs("./app_storage", exist_ok=True)
        video_save_path = os.path.join("./app_storage", uploaded_file.name)
        with open(video_save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.video(video_save_path)
        
        # Trigger button execution
        if st.button("🚀 Generate Action Documentation", use_container_width=True):
            with st.spinner("Processing video layers... Please wait."):
                
                # Setup output folder paths
                output_folder = "./app_output"
                
                # Run Pipeline Steps with UI Status updates
                status = st.empty()
                
                status.info("🔄 Step 1: Splitting video streams and pulling frames...")
                audio, frames = extract_audio_and_frames(video_save_path, output_folder, frame_interval_seconds=10)
                
                status.info("🔄 Step 2: Uploading audio stream to cloud transcriber...")
                transcript = cloud_transcribe_audio(audio)
                
                status.info("🔄 Step 3: Compiling documentation via LLM Synthesis...")
                final_markdown = synthesize_to_markdown(transcript, frames)
                
                status.empty()
                st.success("🎉 Complete! Documentation generated successfully below.")
                
                # Store output inside a session variable to avoid layout refreshes
                st.session_state["markdown_result"] = final_markdown

with col2:
    st.header("2. AI Generated Manual")
    if "markdown_result" in st.session_state:
        # Provide a quick download button directly inside the interface
        st.download_button(
            label="💾 Download Guide as README.md",
            data=st.session_state["markdown_result"],
            file_name="README.md",
            mime="text/markdown",
            use_container_width=True
        )
        # Live visual preview rendering matching standard markdown formats
        st.markdown("---")
        st.markdown(st.session_state["markdown_result"])
    else:
        st.info("Upload a file and press the action button on the left to populate documentation notes.")
