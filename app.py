#!/usr/bin/env python3
"""
Web application for audio/video transcription using Whisper models.
Launch: streamlit run app.py
"""

import os
import sys
import tempfile
import subprocess
import torch
import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import Optional
import time
import platform
import psutil

# Оптимизация памяти GPU
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Set cache directory to project folder
PROJECT_DIR = Path(__file__).parent
MODELS_CACHE_DIR = PROJECT_DIR / "models_cache"
MODELS_CACHE_DIR.mkdir(exist_ok=True)

# Configure Hugging Face to use single unified cache directory
# All HF libraries will use the same cache location
os.environ["HF_HOME"] = str(MODELS_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(MODELS_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(MODELS_CACHE_DIR)

# Disable symlinks warning on Windows (we don't need symlinks for single cache)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

try:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
except ImportError:
    st.error("❌ Не установлена библиотека transformers")
    st.info("Установите: pip install -r requirements.txt")
    st.stop()


# Page configuration
st.set_page_config(
    page_title="Whisper Transcription",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Стили
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Whisper Models
WHISPER_MODELS = {
    "antony66/whisper-large-v3-russian": {
        "name": "Whisper Large V3 Russian",
        "author": "antony66",
        "url": "https://huggingface.co/antony66/whisper-large-v3-russian",
        "description": "Fine-tuned on Common Voice 17.0 Russian dataset (200k+ recordings). Trained for 60+ hours on dual Tesla A100 80GB. WER: 6.39 vs 9.84 for original Whisper v3.",
        "language": "Russian",
        "size": "~3GB (2B params)",
        "training": "1M hours weakly labeled + 4M hours pseudo-labeled audio",
    },
    "openai/whisper-large-v3": {
        "name": "Whisper Large V3 Multilingual",
        "author": "OpenAI",
        "url": "https://huggingface.co/openai/whisper-large-v3",
        "description": "Original OpenAI model supporting 99 languages. Trained on 5M+ hours of labeled data. State-of-the-art multilingual ASR and translation.",
        "language": "99 languages",
        "size": "~3GB (2B params)",
        "training": "5M+ hours labeled data across 99 languages",
    },
}


def check_dependencies():
    """Check dependencies"""
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def get_device_info():
    """Get device information"""
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "device": "cpu",
        "device_name": "CPU",
    }

    # CPU info
    info["cpu_model"] = platform.processor() or "Unknown"
    info["cpu_cores"] = psutil.cpu_count(logical=False)
    info["cpu_threads"] = psutil.cpu_count(logical=True)

    # RAM info
    ram = psutil.virtual_memory()
    info["ram_total"] = ram.total / 1024**3  # In GB
    info["ram_available"] = ram.available / 1024**3  # In GB

    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["device_name"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_memory"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    elif torch.backends.mps.is_available():
        info["device"] = "mps"
        info["device_name"] = "Apple Silicon"

    return info


def get_cache_size():
    """Get total size of models cache directory"""
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(MODELS_CACHE_DIR):
            for filename in filenames:
                filepath = Path(dirpath) / filename
                total_size += filepath.stat().st_size
    except:
        pass
    return total_size / 1024**3  # Return in GB


def normalize_audio(input_path: Path, output_path: Path) -> bool:
    """Normalize audio for better recognition quality"""
    try:
        result = subprocess.run(["sox", "--version"], capture_output=True, check=False)

        if result.returncode != 0:
            cmd = [
                "ffmpeg",
                "-i",
                str(input_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-acodec",
                "pcm_s16le",
                "-af",
                "loudnorm",
                "-y",
                str(output_path),
            ]
        else:
            cmd = [
                "sox",
                str(input_path),
                "-r",
                "16000",
                str(output_path),
                "norm",
                "-0.5",
                "compand",
                "0.3,1",
                "-90,-90,-70,-70,-60,-20,0,0",
                "-5",
                "0",
                "0.2",
            ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return result.returncode == 0
    except Exception:
        return False


def extract_and_normalize_audio(
    file_path: Path, temp_dir: Path, progress_callback
) -> Optional[Path]:
    """Extract audio from video and normalize"""
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
    audio_extensions = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma", ".aac"}

    file_ext = file_path.suffix.lower()
    temp_extracted = temp_dir / f"{file_path.stem}_extracted.wav"
    temp_normalized = temp_dir / f"{file_path.stem}_normalized.wav"

    try:
        progress_callback(0.1, "Extracting audio...")

        if file_ext in video_extensions:
            cmd = [
                "ffmpeg",
                "-i",
                str(file_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-y",
                str(temp_extracted),
            ]
        elif file_ext in audio_extensions:
            cmd = [
                "ffmpeg",
                "-i",
                str(file_path),
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-y",
                str(temp_extracted),
            ]
        else:
            return None

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            return None

        progress_callback(0.3, "Normalizing audio...")

        if normalize_audio(temp_extracted, temp_normalized):
            return temp_normalized
        else:
            return temp_extracted
    except Exception:
        return None


@st.cache_resource
def load_model(model_id: str, device: str):
    """Load Whisper model (with caching in project folder)"""
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    if device == "cuda":
        torch.cuda.empty_cache()

    whisper = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        device_map="auto",
        cache_dir=MODELS_CACHE_DIR,
    ).eval()

    processor = WhisperProcessor.from_pretrained(
        model_id,
        cache_dir=MODELS_CACHE_DIR,
    )

    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=whisper,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=256,
        chunk_length_s=30,
        batch_size=1,
        return_timestamps=False,
    )

    return asr_pipeline


def transcribe_file(
    file_path: Path, asr_pipeline, temp_dir: Path, progress_callback
) -> Optional[str]:
    """Transcribe a single file"""
    try:
        progress_callback(0.0, f"Processing file: {file_path.name}")

        # Create progress bar for audio extraction
        audio_path = extract_and_normalize_audio(file_path, temp_dir, progress_callback)

        if audio_path is None:
            return None

        progress_callback(0.5, "Transcribing (may take time)...")

        result = asr_pipeline(
            str(audio_path),
            generate_kwargs={
                "language": "russian",
                "max_new_tokens": 256,
                "num_beams": 1,
                "temperature": 0.0,
                "use_cache": True,
            },
            return_timestamps=False,
            chunk_length_s=30,
            batch_size=1,
        )

        transcript_text = result["text"].strip()

        progress_callback(1.0, "Done!")

        # Delete temporary files
        if audio_path and audio_path.exists():
            try:
                audio_path.unlink()
            except:
                pass

        return transcript_text if transcript_text else None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def main():
    # Header
    st.markdown(
        '<div class="main-header">Whisper Transcription</div>', unsafe_allow_html=True
    )
    st.markdown("---")

    # Check dependencies
    if not check_dependencies():
        st.error("FFmpeg not found!")
        st.info("Install FFmpeg: https://ffmpeg.org/download.html")
        st.stop()

    # Sidebar - Settings
    with st.sidebar:
        st.header("Settings")

        # Device information
        device_info = get_device_info()

        with st.expander("System Information", expanded=True):
            st.write(f"**PyTorch:** {device_info['pytorch_version']}")

            # CPU and RAM
            st.write(f"**CPU:** {device_info['cpu_model']}")
            st.write(
                f"**Cores/Threads:** {device_info['cpu_cores']}/{device_info['cpu_threads']}"
            )
            st.write(
                f"**RAM:** {device_info['ram_total']:.1f} GB (available: {device_info['ram_available']:.1f} GB)"
            )

            st.markdown("---")

            # GPU information
            st.write(f"**Device:** {device_info['device_name']}")

            if device_info["cuda_available"]:
                st.success(f"CUDA {device_info['cuda_version']} available")
                st.write(f"**GPU:** {device_info['device_name']}")
                st.write(f"**VRAM:** {device_info['gpu_memory']:.1f} GB")
            elif device_info["mps_available"]:
                st.success("Apple Silicon available")
            else:
                st.warning("CPU mode (slower)")
                st.info("To use GPU, install PyTorch with CUDA:")
                st.code(
                    "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121",
                    language="bash",
                )

            st.markdown("---")

            # Cache information
            cache_size = get_cache_size()
            st.write(f"**Models Cache:** {cache_size:.2f} GB")
            st.write(f"**Cache Location:** `{MODELS_CACHE_DIR.name}/`")

        st.markdown("---")

        # Model selection
        st.subheader("Model Selection")

        selected_model_id = st.selectbox(
            "Whisper Model",
            options=list(WHISPER_MODELS.keys()),
            format_func=lambda x: WHISPER_MODELS[x]["name"],
            index=0,
        )

        model_info = WHISPER_MODELS[selected_model_id]

        # Model information (always visible)
        st.write(f"**{model_info['name']}**")
        st.write(f"**Author:** {model_info['author']}")
        st.markdown(f"**URL:** [{model_info['url']}]({model_info['url']})")
        st.write(f"{model_info['description']}")
        st.write(f"**Size:** {model_info['size']}")
        st.write(f"**Language:** {model_info['language']}")
        st.write(f"**Training:** {model_info['training']}")

        st.markdown("---")

        # Load model
        if st.button("Load Model", type="primary", use_container_width=True):
            st.session_state.load_model = True

        if st.session_state.get("model_loaded", False):
            st.success("Model loaded")
            if st.button("Change Model", use_container_width=True):
                st.session_state.model_loaded = False
                st.session_state.asr_pipeline = None
                st.cache_resource.clear()
                st.rerun()

    # Global status (top of main area)
    st.markdown("---")
    st.subheader("Status")

    # Determine model status
    current_model_id = st.session_state.get("current_model")
    current_model_name = (
        WHISPER_MODELS[current_model_id]["name"] if current_model_id else "None"
    )

    # Text info
    st.write(f"**Selected model:** {WHISPER_MODELS[selected_model_id]['name']}")
    st.write(f"**Loaded model:** {current_model_name}")

    # Main area
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("File Upload")

        uploaded_files = st.file_uploader(
            "Select audio/video files",
            type=[
                "mp3",
                "wav",
                "m4a",
                "flac",
                "ogg",
                "wma",
                "aac",
                "mp4",
                "avi",
                "mov",
                "mkv",
                "webm",
                "flv",
                "wmv",
                "m4v",
            ],
            accept_multiple_files=True,
            help="Audio and video formats supported",
        )

        if uploaded_files:
            st.info(f"Selected files: {len(uploaded_files)}")

            with st.expander("File list", expanded=False):
                for i, file in enumerate(uploaded_files, 1):
                    file_size_mb = file.size / (1024 * 1024)
                    st.write(f"{i}. **{file.name}** ({file_size_mb:.2f} MB)")

    # Right column can be used later for additional info / logs if needed

    # Load model
    if st.session_state.get("load_model", False):
        st.session_state.load_model = False

        with st.spinner("Loading model... (first load may take 5-10 minutes)"):
            try:
                asr_pipeline = load_model(selected_model_id, device_info["device"])

                st.session_state.asr_pipeline = asr_pipeline
                st.session_state.model_loaded = True
                st.session_state.current_model = selected_model_id

                st.success(f"Model {model_info['name']} loaded successfully!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Model loading error: {e}")
                import traceback

                st.code(traceback.format_exc())
                st.session_state.model_loaded = False

    # Transcription
    st.markdown("---")

    if st.button(
        "Start Transcription",
        type="primary",
        disabled=not (st.session_state.get("model_loaded", False) and uploaded_files),
        use_container_width=True,
    ):

        st.session_state.transcribing = True

        temp_dir = Path(tempfile.mkdtemp())
        results = []

        try:
            asr_pipeline = st.session_state.asr_pipeline

            # Clear GPU cache before starting
            if device_info["device"] == "cuda":
                torch.cuda.empty_cache()

            # File progress
            st.subheader("Processing Progress")
            overall_progress = st.progress(0)
            overall_status = st.empty()

            for i, uploaded_file in enumerate(uploaded_files):
                overall_status.text(
                    f"Processing file {i+1}/{len(uploaded_files)}: {uploaded_file.name}"
                )

                # Save temporary file
                temp_input = temp_dir / uploaded_file.name
                temp_input.write_bytes(uploaded_file.read())

                # Create expander for each file
                with st.expander(f"{uploaded_file.name}", expanded=True):
                    file_progress = st.progress(0)
                    file_status = st.empty()

                    def update_progress(value, text):
                        file_progress.progress(value, text)

                    # Transcribe
                    transcript = transcribe_file(
                        temp_input, asr_pipeline, temp_dir, update_progress
                    )

                    if transcript:
                        st.success(
                            f"Successfully processed ({len(transcript)} characters)"
                        )
                        st.text_area("Transcript", transcript, height=150)

                        results.append(
                            {
                                "filename": uploaded_file.name,
                                "transcript": transcript,
                                "status": "success",
                            }
                        )

                        # Download button
                        output_text = f"# Transcript: {uploaded_file.name}\n"
                        output_text += (
                            f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        )
                        output_text += f"# Model: {model_info['name']}\n"
                        output_text += f"# Language: {model_info['language']}\n"
                        output_text += "=" * 70 + "\n\n"
                        output_text += transcript + "\n"

                        st.download_button(
                            label="Download Transcript",
                            data=output_text,
                            file_name=f"{Path(uploaded_file.name).stem}_transcript.txt",
                            mime="text/plain",
                        )
                    else:
                        st.error("Failed to process file")
                        results.append(
                            {"filename": uploaded_file.name, "status": "failed"}
                        )

                # Update overall progress
                overall_progress.progress((i + 1) / len(uploaded_files))

                # Clear GPU cache between files
                if device_info["device"] == "cuda":
                    torch.cuda.empty_cache()

            # Final statistics
            overall_status.text("Processing complete!")

            st.markdown("---")
            st.subheader("Summary Statistics")

            success_count = sum(1 for r in results if r.get("status") == "success")
            failed_count = len(results) - success_count

            col1, col2, col3 = st.columns(3)
            col1.metric("Successful", success_count)
            col2.metric("Failed", failed_count)
            col3.metric("Total", len(results))

            # Download all transcripts
            if success_count > 0:
                all_transcripts = ""
                for result in results:
                    if result.get("status") == "success":
                        all_transcripts += f"\n{'=' * 70}\n"
                        all_transcripts += f"File: {result['filename']}\n"
                        all_transcripts += f"{'=' * 70}\n\n"
                        all_transcripts += result["transcript"] + "\n\n"

                st.download_button(
                    label="Download All Transcripts",
                    data=all_transcripts,
                    file_name=f"all_transcripts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    type="primary",
                )

        finally:
            # Delete temporary directory
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)
            st.session_state.transcribing = False


if __name__ == "__main__":
    main()
