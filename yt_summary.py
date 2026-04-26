import streamlit as st
import yt_dlp
import os
from pathlib import Path
import time
from llama_cpp import Llama
import whisper

# Add FFmpeg to PATH - try multiple common locations
ffmpeg_locations = [
    r"C:\ProgramData\chocolatey\bin",
    r"C:\ffmpeg\bin",
    Path("ffmpeg_portable/bin"),
]

for location in ffmpeg_locations:
    location_path = Path(location)
    if location_path.exists() and (location_path / "ffmpeg.exe").exists():
        os.environ["PATH"] = str(location_path.absolute()) + os.pathsep + os.environ["PATH"]
        break

st.set_page_config(layout="wide", page_title="YouTube Video Summarizer")

@st.cache_resource
def load_whisper_model():
    """Load Whisper model once and cache it"""
    return whisper.load_model("base")

@st.cache_resource
def load_llama_model():
    """Load LLaMA model once and cache it"""
    from llama_cpp import Llama
    full_path = "llama-2-7b-chat.Q4_K_M.gguf"
    
    try:
        model = Llama(
            model_path=full_path,
            n_ctx=4096,  # Increased to match training context
            n_threads=8,
            n_gpu_layers=0,
            verbose=False
        )
        return model
    except Exception as e:
        st.error(f"Error loading LLaMA model: {e}")
        st.info("Make sure 'llama-2-7b-chat.Q4_K_M.gguf' is in the same directory as this script.")
        return None

def download_youtube_audio(url: str, output_path: str = "downloads"):
    """
    Downloads audio from YouTube video using yt-dlp (more reliable than pytube)
    """
    try:
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        ydl_opts = {
            'format': 'bestaudio[ext=m4a]',
            'outtmpl': os.path.join(output_path, '%(title)s.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
            'socket_timeout': 30,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            file_path = ydl.prepare_filename(info)
            video_title = info.get('title', 'Unknown')
            duration = info.get('duration', 0)
            return file_path, video_title, duration
            
    except Exception as e:
        return None, None, None

def transcribe_audio(file_path, whisper_model):
    """Transcribe audio using Whisper"""
    try:
        result = whisper_model.transcribe(file_path)
        return result["text"]
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return None

def summarize_text(text, llama_model):
    """Summarize text using LLaMA"""
    try:
        # Truncate text if too long (keep first 1500 chars for context)
        text_to_summarize = text[:1500] if len(text) > 1500 else text
        
        prompt = f"""[INST] <<SYS>>
You are a helpful assistant that summarizes text concisely.
<</SYS>>

Summarize the following transcription in 3-5 bullet points:

{text_to_summarize}

Provide a clear, concise summary. [/INST]

Summary:
"""
        
        # Call the model correctly - llama_model is callable
        output = llama_model(
            prompt,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            stop=["[INST]", "</s>", "[/INST]"],
            echo=False
        )
        
        summary = output["choices"][0]["text"].strip()
        
        # Clean up the summary if needed
        if not summary or len(summary) < 10:
            return "Summary could not be generated. The transcription may be too short or unclear."
        
        return summary
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        st.error(f"Summarization error: {e}")
        st.code(error_details)
        return None

def main():
    st.title("🎥 YouTube Video Summarizer")
    
    with st.expander("About this App"):
        st.write("""
        This app allows you to summarize any YouTube video:
        1. Enter a YouTube URL
        2. The app downloads the audio
        3. Transcribes it using OpenAI's Whisper
        4. Generates a summary using Llama 2
        
        **Note:** Processing time depends on video length. Longer videos take more time.
        """)
    
    # User input
    youtube_url = st.text_input("🔗 Enter YouTube URL:", placeholder="https://www.youtube.com/watch?v=...")
    
    # Process button
    if st.button("🚀 Summarize Video", type="primary"):
        if not youtube_url:
            st.warning("⚠️ Please enter a YouTube URL")
            return
        
        if not youtube_url.startswith(("https://www.youtube.com", "https://youtube")):
            st.error("❌ Invalid YouTube URL")
            return
        
        # Create progress container
        progress_container = st.container()
        
        with progress_container:
            with st.spinner("⏳ Loading models..."):
                try:
                    whisper_model = load_whisper_model()
                    llama_model = load_llama_model()
                    st.success("✅ Models loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading models: {e}")
                    return
        
        # Download audio
        with st.spinner("📥 Downloading audio from YouTube..."):
            start_time = time.time()
            file_path, video_title, duration = download_youtube_audio(youtube_url)
            
            if not file_path:
                st.error("❌ Failed to download video. Please check the URL and try again.")
                return
            
            download_time = time.time() - start_time
            st.success(f"✅ Downloaded: {video_title}")
            
            if duration:
                minutes = duration // 60
                seconds = duration % 60
                st.info(f"⏱️ Video duration: {minutes}m {seconds}s")
                
                if duration > 600:  # 10 minutes
                    st.warning("⚠️ Long video detected. Processing may take several minutes...")
        
        # Create two columns for output
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📹 Video")
            st.video(youtube_url)
        
        with col2:
            st.subheader("📝 Summary")
            
            # Transcribe
            with st.spinner("🎤 Transcribing audio... (this may take a few minutes)"):
                transcribe_start = time.time()
                transcription = transcribe_audio(file_path, whisper_model)
                transcribe_time = time.time() - transcribe_start
                
                if not transcription:
                    st.error("❌ Transcription failed")
                    return
                
                st.success(f"✅ Transcription completed in {transcribe_time:.1f}s")
            
            # Show transcription in expander
            with st.expander("📄 View Full Transcription"):
                st.text_area("Transcription:", transcription, height=200)
            
            # Summarize
            with st.spinner("🤖 Generating summary with Llama 2..."):
                summary_start = time.time()
                summary = summarize_text(transcription, llama_model)
                summary_time = time.time() - summary_start
                
                if not summary:
                    st.error("❌ Summarization failed")
                    return
            
            # Display summary
            st.markdown("#### 📌 Summary:")
            st.success(summary)
            
            # Timing info
            total_time = time.time() - start_time
            st.markdown("---")
            st.markdown(f"""
            **⏱️ Processing Times:**
            - Download: {download_time:.1f}s
            - Transcription: {transcribe_time:.1f}s
            - Summarization: {summary_time:.1f}s
            - **Total: {total_time:.1f}s**
            """)
        
        # Clean up downloaded file option
        if st.button("🗑️ Delete downloaded audio file"):
            try:
                os.remove(file_path)
                st.success("✅ File deleted successfully!")
            except:
                st.warning("⚠️ Could not delete file")

if __name__ == "__main__":
    main()