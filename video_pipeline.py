import cv2
import os
from openai import OpenAI

# Initialize OpenAI client (Ensure OPENAI_API_KEY is set in environment)
client = OpenAI()

def extract_audio_and_frames(video_path, output_dir, frame_interval_seconds=5):
    """Splits video into an audio track and local visual frame references."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Extract Audio using FFmpeg via system terminal
    audio_path = os.path.join(output_dir, "extracted_audio.mp3")
    os.system(f"ffmpeg -i {video_path} -q:a 0 -map a {audio_path} -y > /dev/null 2>&1")
    
    # 2. Extract Basic Video Meta-Frames using OpenCV
    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30  # Fallback frame rate default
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
    """Transcribes audio instantly using OpenAI's high-speed Cloud Whisper API."""
    print("Uploading and transcribing audio via OpenAI Cloud API...")
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1", 
            file=audio_file,
            response_format="verbose_json"
        )
    
    # Correct handling for the structured TranscriptionVerbose object
    if hasattr(response, "segments") and response.segments is not None:
        # Convert segments objects to a format our synthesis loop understands
        formatted_segments = []
        for seg in response.segments:
            formatted_segments.append({
                "start": seg.start if hasattr(seg, "start") else 0,
                "end": seg.end if hasattr(seg, "end") else 10,
                "text": seg.text if hasattr(seg, "text") else ""
            })
        return formatted_segments
    
    # Fallback if no timeline segments are available
    fallback_text = response.text if hasattr(response, "text") else ""
    return [{"start": 0, "end": 10, "text": fallback_text}]



def synthesize_to_markdown(transcript_segments, frames):
    """Combines text transcripts and timeline logs into a crisp Markdown guide."""
    print("Synthesizing final Markdown document via LLM...")
    
    timeline_context = ""
    for seg in transcript_segments:
        timeline_context += f"[{int(seg['start'])}s - {int(seg['end'])}s]: {seg['text']}\n"
        
    frame_context = ", ".join([f"Keyframe at {f['timestamp']}s" for f in frames])

    system_prompt = (
        "You are an expert technical documentation assistant. Take the chronological text timeline and "
        "video markers provided to form a clear, professional, step-by-step instruction manual or tutorial script."
    )
    
    user_prompt = (
        f"--- RAW AUDIO TRANSCRIPT TIMELINE ---\n{timeline_context}\n\n"
        f"--- CAPTURED MARKERS ---\n{frame_context}\n\n"
        f"Create an actionable structural Markdown guide from this material."
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    return response.choices[0].message.content

# --- MAIN EXECUTION LAYOUT ---
if __name__ == "__main__":
    VIDEO_FILE = "tutorial.mp4" # Ensure your test video file is in this directory
    OUTPUT_FOLDER = "./pipeline_output"
    
    if not os.path.exists(VIDEO_FILE):
        print(f"❌ Error: Please drop a video named '{VIDEO_FILE}' into this directory first.")
    else:
        # Step 1: Media Extraction
        audio, frames = extract_audio_and_frames(VIDEO_FILE, OUTPUT_FOLDER, frame_interval_seconds=10)
        
        # Step 2: Instant Cloud Audio Transcription
        transcript = cloud_transcribe_audio(audio)
        
        # Step 3: Global Context Synthesis
        markdown_guide = synthesize_to_markdown(transcript, frames)
        
        # Save Result
        final_output_path = os.path.join(OUTPUT_FOLDER, "final_guide.md")
        with open(final_output_path, "w", encoding="utf-8") as f:
            f.write(markdown_guide)
            
        print(f"\n🎉 Process Complete! Open your file here: {final_output_path}")
