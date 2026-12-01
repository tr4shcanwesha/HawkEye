




# Hawkeye — Smart Surveillance and Monitoring System

Hawkeye is a local-first prototype for searching CCTV footage with computer vision and natural-language queries. Upload a video, process people and frames, then search for visual descriptions and retrieve relevant timestamps.

## Features

- Upload and process CCTV videos in Streamlit
- Detect people with YOLO26n and track them with ByteTrack
- Create person crops and CLIP embeddings
- Search footage using text descriptions
- Retrieve matching frames, timestamps, and temporary track IDs
- Store vectors in FAISS CPU and metadata in SQLite
- Ask questions using a local Qwen2.5 3B model through Ollama
- View processed footage with detection and tracking annotations

## How it works

```text
Video upload
    ↓
OpenCV frame sampling
    ↓
YOLO26n person detection → ByteTrack tracking
    ↓
Person crops → CLIP image embeddings
    ↓
FAISS vector search + SQLite metadata
    ↓
Text query → matching frames and timestamps
    ↓
Optional local answer generation with Ollama
```

## Tech stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Video processing | OpenCV |
| Detection | YOLO26n (`yolo26n.pt`) |
| Tracking | ByteTrack (`bytetrack.yaml`) |
| Image-text embeddings | CLIP (`openai/clip-vit-base-patch32`) |
| Vector index | FAISS CPU |
| Metadata | SQLite |
| Local LLM | Qwen2.5 3B (`qwen2.5:3b`) via Ollama |
| Orchestration | LangChain |

## Project structure

```text
Hawkeye/
├── app.py                 # Streamlit interface
├── video_processor.py     # Detection, tracking, crops, and processing
├── storage.py             # FAISS and SQLite operations
├── rag_pipeline.py        # Search and question-answering pipeline
├── requirements.txt
├── data/
│   ├── uploads/
│   ├── processed/
│   └── crops/
├── database/
└── vector_store/
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed
- A machine capable of running the selected computer-vision models

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Hawkeye
```

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up the local language model

```bash
ollama pull qwen2.5:3b
ollama serve
```

Keep Ollama running while using the chatbot.

### 5. Run the application

```bash
streamlit run app.py
```

## Example queries

- `When does a person wearing a red shirt appear?`
- `Find frames with a person carrying a backpack.`
- `Show the timestamps for track 12.`
- `When was a person first observed near the entrance?`

## Notes and limitations

- Processing speed depends on video resolution, frame sampling, and hardware.
- CLIP similarity is a retrieval score, not a probability or proof.
- Track IDs can change and are not persistent identity labels.
- The first observed appearance is not necessarily the person's actual entrance.
- Entry and exit events depend on configured zones or virtual lines.
- Video quality, occlusion, lighting, and camera angle affect results.
- The intended workflow is local. Do not expose uploaded footage or generated data publicly.
