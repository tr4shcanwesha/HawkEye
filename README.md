# HawkEye — Smart Surveillance and Monitoring System

HawkEye is a local-first prototype for processing CCTV footage and searching
sampled person detections with natural-language visual descriptions.

## Features

- Upload MP4, AVI, MOV, and MKV videos through Streamlit
- Detect and track people with Ultralytics YOLO26n and ByteTrack
- Detect selectable COCO categories with color-coded boxes: people, bicycles,
  motorcycles/scooters, cars, buses, trucks, traffic lights, and stop signs
- Save annotated video and sampled person crops
- Embed person crops and search them with CLIP
- Store video metadata in SQLite and embeddings in a FAISS CPU index
- Optionally answer questions about search results with Qwen2.5 3B through Ollama

## Project structure

The four application modules are in the repository root. Storage directories
are created automatically when the app starts:

```text
HawkEye/
├── app.py                 # Streamlit interface
├── video_processor.py     # Detection, tracking, crops, and embeddings
├── storage.py             # FAISS and SQLite operations
├── rag_pipeline.py        # CLIP search and optional Ollama answers
├── requirements.txt
├── data/
│   ├── uploads/            # Original uploaded videos
│   ├── processed/          # Annotated MP4 videos
│   └── crops/              # Sampled person crops
├── database/               # SQLite metadata database
└── vector_store/           # Persisted FAISS index
```

Generated videos, crops, database files, and indexes are local runtime data and
are ignored by Git.

## Getting started

### Prerequisites

- Python 3.10 or newer
- A machine capable of running the selected computer-vision models
- Ollama is optional and only needed for generated answers

### 1. Create and activate a virtual environment

**Windows**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

PyTorch and Transformers download the YOLO and CLIP model weights on first use.
The first video analysis may take longer while models are downloaded and loaded.

### 3. Start the application

```bash
streamlit run app.py
```

Upload a video, save it to the local library, choose the object categories, and
select **Analyze video**. Matching objects are tracked and drawn in their
category color. People are sampled for CLIP embeddings and natural-language
search; other categories appear in the annotated video but are not searchable.
Analysis saves an H.264 MP4 that browser players can play. Legacy analyzed
videos are converted the first time they are opened.

### 4. Optional: enable generated answers with Ollama

Install Ollama, then run:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Keep Ollama running and select **Generate a summary with local Ollama** in the
app's search panel. Retrieval works without Ollama.

## Notes and limitations

- Processing speed depends on video length, resolution, hardware, and model
  downloads. The detector currently analyzes every frame; CLIP embeddings are
  sampled once per second.
- CLIP similarity is a retrieval score, not a probability or proof.
- Search results are sampled person crops, not a complete semantic description
  of all objects or events in the scene.
- Road-sign detection is limited to the model's COCO stop-sign class; it does
  not recognize arbitrary road signs. Scooter detections use the motorcycle
  class.
- Track IDs are temporary and are not persistent identity labels.
- Video quality, occlusion, lighting, and camera angle affect results.
- Uploaded footage and generated files remain local in the project directories.
  Do not expose those directories or the Streamlit app publicly without adding
  appropriate access controls.
