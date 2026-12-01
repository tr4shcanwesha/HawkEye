"""Streamlit interface for local CCTV video processing and retrieval."""

from pathlib import Path

import streamlit as st

from rag_pipeline import answer_with_ollama, search_footage
from storage import (
    delete_video,
    get_video,
    initialize_storage,
    list_detections,
    list_videos,
    save_detections,
    save_upload,
    set_video_status,
)
from video_processor import (
    DEFAULT_CLASS_IDS,
    OBJECT_CLASSES,
    ensure_browser_compatible,
    process_video,
)

st.set_page_config(page_title="HawkEye", page_icon="👁️", layout="wide")
initialize_storage()

st.title("HawkEye")
st.caption("Local-first CCTV analysis: detect, track, and search people in footage.")

with st.sidebar:
    st.header("Upload footage")
    uploaded_file = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported formats: MP4, AVI, MOV, and MKV.",
    )
    if uploaded_file and st.button("Save video", use_container_width=True):
        video = save_upload(uploaded_file.name, uploaded_file.getvalue())
        st.session_state["selected_video_id"] = video["id"]
        st.success(f"Saved {video['filename']}.")
        st.rerun()

videos = list_videos()
if not videos:
    st.info("Upload a video to begin. Videos and generated data stay in this project.")
    st.stop()

video_by_id = {video["id"]: video for video in videos}
selected_id = st.session_state.get("selected_video_id")
if selected_id not in video_by_id:
    selected_id = videos[0]["id"]
selected_index = next(
    index for index, video in enumerate(videos) if video["id"] == selected_id
)
selected_id = st.selectbox(
    "Video library",
    [video["id"] for video in videos],
    index=selected_index,
    format_func=lambda video_id: (
        f"{video_by_id[video_id]['filename']} "
        f"· {video_by_id[video_id]['status']}"
    ),
)
st.session_state["selected_video_id"] = selected_id
video = get_video(selected_id)
if video is None:
    st.error("The selected video is no longer available.")
    st.stop()

left, right = st.columns([2, 1], gap="large")
with left:
    st.subheader(video["filename"])
    selected_labels = st.multiselect(
        "Object categories",
        options=[OBJECT_CLASSES[class_id]["label"] for class_id in DEFAULT_CLASS_IDS],
        default=[
            OBJECT_CLASSES[class_id]["label"] for class_id in video["class_ids"]
        ],
        key=f"classes_{selected_id}",
        disabled=video["status"] == "complete",
        help=(
            "Scooters use the model's motorcycle class. Road-sign detection is "
            "limited to stop signs in the current model."
        ),
    )
    selected_classes = [
        class_id
        for class_id in DEFAULT_CLASS_IDS
        if OBJECT_CLASSES[class_id]["label"] in selected_labels
    ]
    legend_columns = st.columns(max(1, len(selected_classes)))
    for column, class_id in zip(legend_columns, selected_classes):
        class_info = OBJECT_CLASSES[class_id]
        column.markdown(
            f"<span style='color:{class_info['hex']}'>■</span> "
            f"{class_info['label']}",
            unsafe_allow_html=True,
        )
    if not selected_classes:
        st.warning("Select at least one object category to analyze.")

    if video["status"] == "complete" and video["processed_path"]:
        playback_path = Path(video["processed_path"])
        if playback_path.is_file():
            try:
                browser_path = ensure_browser_compatible(playback_path)
                if browser_path != playback_path:
                    set_video_status(
                        selected_id,
                        "complete",
                        processed_path=str(browser_path),
                    )
                st.video(str(browser_path))
            except Exception as error:
                st.error(f"Could not prepare the analyzed video for playback: {error}")
                if Path(video["upload_path"]).is_file():
                    st.caption("Showing the original upload instead.")
                    st.video(video["upload_path"])
        else:
            st.warning("The annotated video file is missing.")
            if Path(video["upload_path"]).is_file():
                st.video(video["upload_path"])
    elif Path(video["upload_path"]).is_file():
        st.video(video["upload_path"])

    if video["status"] != "complete":
        if video["status"] == "failed":
            st.error(f"Previous processing failed: {video['error'] or 'Unknown error'}")
        if st.button(
            "Analyze video",
            type="primary",
            disabled=not selected_classes,
        ):
            progress_bar = st.progress(0.0, text="Preparing video analysis...")
            try:
                set_video_status(
                    selected_id,
                    "processing",
                    error=None,
                    class_ids=selected_classes,
                )
                result = process_video(
                    video["upload_path"],
                    selected_id,
                    progress=lambda value: progress_bar.progress(
                        value, text=f"Analyzing video: {value:.0%}"
                    ),
                    class_ids=selected_classes,
                )
                save_detections(selected_id, result["detections"])
                set_video_status(
                    selected_id,
                    "complete",
                    duration=result["duration"],
                    frame_count=result["frame_count"],
                    processed_path=result["processed_path"],
                    error=None,
                )
                st.success(
                    f"Analysis complete. Indexed {len(result['detections'])} "
                    "person crop(s)."
                )
                st.rerun()
            except Exception as error:
                set_video_status(selected_id, "failed", error=str(error))
                st.error(f"Video analysis failed: {error}")
                st.exception(error)
    else:
        duration = video["duration"] or 0
        st.caption(
            f"{duration:.1f}s · {video['frame_count'] or 0} frames · "
            f"{video['detection_count']} indexed person crops"
        )

    if st.button("Delete video and generated data"):
        delete_video(selected_id)
        st.session_state.pop("selected_video_id", None)
        st.rerun()

with right:
    st.subheader("Ask about the footage")
    st.caption(
        "Describe clothing or visible attributes to find matching person crops. "
        "CLIP scores are similarity measures, not probabilities."
    )
    with st.form("search_form"):
        query = st.text_input(
            "Visual description",
            placeholder="A person wearing a red shirt",
            disabled=video["status"] != "complete" or 0 not in selected_classes,
        )
        result_limit = st.slider("Maximum matches", 1, 20, 8)
        use_ollama = st.checkbox(
            "Generate a summary with local Ollama",
            help="Requires Ollama running with qwen2.5:3b pulled.",
        )
        submitted = st.form_submit_button(
            "Search footage",
            disabled=video["status"] != "complete" or 0 not in selected_classes,
        )

    if submitted:
        try:
            matches = search_footage(
                query, video_id=selected_id, limit=result_limit
            )
            st.session_state["last_search_matches"] = matches
            st.session_state["last_search_query"] = query
            st.session_state["last_search_video_id"] = selected_id
            if use_ollama:
                with st.spinner("Generating an answer with Ollama..."):
                    answer = answer_with_ollama(query, matches)
                st.markdown(answer)
            if not matches:
                st.info("No matching person crops were found.")
        except Exception as error:
            st.session_state["last_search_matches"] = []
            st.session_state["last_search_query"] = query
            st.session_state["last_search_video_id"] = selected_id
            st.error(f"Search failed: {error}")
            st.exception(error)

    has_previous_search = (
        st.session_state.get("last_search_video_id") == selected_id
    )
    if (
        has_previous_search
        and st.session_state.get("last_search_query")
        and not submitted
    ):
        matches = st.session_state.get("last_search_matches", [])
        st.caption(f"Previous search: {st.session_state['last_search_query']}")
    elif submitted:
        matches = st.session_state.get("last_search_matches", [])
    else:
        matches = []

    for match in matches:
        with st.container(border=True):
            st.markdown(
                f"**{match['timestamp']:.1f}s** · "
                f"Track {match['track_id'] if match['track_id'] is not None else 'untracked'}"
            )
            crop_path = Path(match["crop_path"])
            if crop_path.is_file():
                st.image(str(crop_path), use_container_width=True)
            st.caption(f"CLIP similarity: {match['score']:.3f}")

with st.expander("Sampled person detections"):
    if video["status"] != "complete":
        st.caption("Analyze this video to see detections.")
    else:
        detections = list_detections(selected_id)
        if not detections:
            st.info("No people were detected in the sampled frames.")
        else:
            st.dataframe(
                [
                    {
                        "Timestamp (seconds)": round(item["timestamp"], 2),
                        "Track ID": item["track_id"],
                        "Frame": item["frame_number"],
                    }
                    for item in detections
                ],
                use_container_width=True,
                hide_index=True,
            )
