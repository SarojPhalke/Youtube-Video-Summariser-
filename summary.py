import yt_dlp
import os
from pathlib import Path
import sys
from model_add import LlamaCPPInvocationLayer
from llama_cpp import Llama

# Add FFmpeg to PATH - try multiple common locations
ffmpeg_locations = [
    r"C:\ProgramData\chocolatey\bin",
    r"C:\ffmpeg\bin",
    Path("ffmpeg_portable/bin"),
]

ffmpeg_found = False
for location in ffmpeg_locations:
    location_path = Path(location)
    if location_path.exists() and (location_path / "ffmpeg.exe").exists():
        os.environ["PATH"] = str(location_path.absolute()) + os.pathsep + os.environ["PATH"]
        print(f"✓ Found and added FFmpeg to PATH: {location_path}")
        ffmpeg_found = True
        break

def youtube2audio(url: str, output_path: str = "downloads"):
    """Downloads audio from a YouTube video using yt-dlp."""
    try:
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        ydl_opts = {
            'format': 'bestaudio[ext=m4a]',
            'outtmpl': os.path.join(output_path, '%(title)s.%(ext)s'),
            'quiet': False,
            'socket_timeout': 30,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print(f"Downloading audio from: {url}")
            info = ydl.extract_info(url, download=True)
            file_path = ydl.prepare_filename(info)
            print(f"Successfully downloaded to: {file_path}")
            return file_path
            
    except Exception as e:
        print(f"Error downloading YouTube video: {e}")
        return None

# Initialize Whisper
try:
    import whisper
    print("Loading Whisper model...")
    whisper_model = whisper.load_model("base")
    print("✓ Whisper model loaded!")
except ImportError:
    print("Installing whisper...")
    os.system("pip install openai-whisper")
    import whisper
    whisper_model = whisper.load_model("base")

# Load LLaMA model directly
full_path = "llama-2-7b-chat.Q4_K_M.gguf"

try:
    print("Loading LLaMA model...")
    llama_model = Llama(
        model_path=full_path,
        n_ctx=4096,  # Increased to match training context (removes warning)
        n_threads=8,
        n_gpu_layers=0,
        verbose=False
    )
    print("✓ LLaMA model loaded!")
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

# Download YouTube video audio
youtube_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
file_path = youtube2audio(youtube_url)

if not file_path:
    sys.exit("Failed to download YouTube video.")

# Transcribe audio
print("\n" + "="*60)
print("TRANSCRIPTION")
print("="*60)

try:
    abs_file_path = os.path.abspath(file_path)
    if not os.path.exists(abs_file_path):
        raise FileNotFoundError(f"Audio file not found at: {abs_file_path}")
    
    print(f"Transcribing: {abs_file_path}")
    print("This may take a few minutes...\n")
    
    result = whisper_model.transcribe(abs_file_path)
    transcribed_text = result["text"]
    
    print(transcribed_text)
    
    # Summarize using LLaMA
    print("\n" + "="*60)
    print("GENERATING SUMMARY")
    print("="*60)
    print("Processing with LLaMA 2...\n")
    
    # Create a proper Llama 2 chat prompt
    prompt = f"""[INST] <<SYS>>
You are a helpful assistant that summarizes text concisely.
<</SYS>>

Summarize the following transcription in 3-5 bullet points, focusing on the main topics and key information:

{transcribed_text[:1500]}

Provide a clear, concise summary. [/INST]

Summary:
"""
    
    # Generate summary
    output = llama_model(
        prompt,
        max_tokens=256,
        temperature=0.7,
        top_p=0.9,
        stop=["[INST]", "</s>", "[/INST]"],
        echo=False
    )
    
    summary = output["choices"][0]["text"].strip()
    
    print("="*60)
    print("SUMMARY")
    print("="*60)
    print(summary)
    print("="*60)
    
    # Save results to file
    output_file = "summary_output.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("TRANSCRIPTION\n")
        f.write("="*60 + "\n")
        f.write(transcribed_text + "\n\n")
        f.write("="*60 + "\n")
        f.write("SUMMARY\n")
        f.write("="*60 + "\n")
        f.write(summary + "\n")
        f.write("="*60 + "\n")
    
    print(f"\n✓ Results saved to: {output_file}")
    
except Exception as e:
    print(f"Error during transcription/summarization: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)