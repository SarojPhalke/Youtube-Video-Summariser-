# YouTube Video Summarizer

A local Streamlit app that:
- downloads audio from a YouTube URL (`yt-dlp`)
- transcribes speech to text (`openai-whisper`)
- summarizes the transcript with a local GGUF model (`llama-cpp-python`)

The main app file is `yt_summary.py`.

## Run Locally

### 1) Open the project folder

```powershell
cd "d:\Study\sem_7\Gen ai\Source Code-20260310T155259Z-1-001\Video_summariser"
```

### 2) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install Python dependencies

```powershell
pip install streamlit yt-dlp openai-whisper llama-cpp-python
```

## Install FFmpeg (Required)

Whisper and audio processing require FFmpeg.

Option A (recommended with Chocolatey):

```powershell
choco install ffmpeg -y
```

Option B:
- Install FFmpeg manually and make sure `ffmpeg.exe` is in your system `PATH`.

Note: `yt_summary.py` also checks these common locations automatically:
- `C:\ProgramData\chocolatey\bin`
- `C:\ffmpeg\bin`
- `ffmpeg_portable/bin`

## Add Llama GGUF Model (Required)

Place a GGUF model file named exactly:

`llama-2-7b-chat.Q4_K_M.gguf`

in the same folder as `yt_summary.py` (project root `Video_summariser`).

Without this file, summarization will fail at model load time.

## Start the App

```powershell
streamlit run yt_summary.py
```

Streamlit will open a local URL (usually `http://localhost:8501`).

## Description:
YouTube Video Summarization App, is a powerful and customizable tool at your disposal, capable of automatically summarizing YouTube videos. 

## Requirements:

- **🔍 Haystack: Your AI-Powered Search Engine**
Haystack is a versatile framework that allows you to harness the power of Generative AI to efficiently search, extract, and summarize information from vast amounts of text data. 

- **Llama 2: The AI Brain**
Meet Llama 2, a massive language model that will assist you in understanding and summarizing the content of YouTube videos. You'll learn how to leverage Llama 2's language capabilities to extract key insights from video transcripts. That too 32K context length model in the GGUF format.

- **Whisper: Transforming Speech to Text**
Whisper, a state-of-the-art automatic speech recognition (ASR) model, will be your go-to tool for transcribing spoken content from your YouTube videos. I'll show you how to integrate Whisper from Haystack inbuilt class seamlessly into your application, enabling it to work with both spoken and textual data.

- **Streamlit: The User-Friendly Interface**
Streamlit is the secret sauce that ties it all together. With its user-friendly interface design, you can effortlessly create a visually appealing front end for your YouTube Video Summarization App. We'll guide you through building an intuitive interface that allows users to interact with your app easily.

