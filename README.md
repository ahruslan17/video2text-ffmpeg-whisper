## Whisper Transcription Web App / Веб‑приложение для транскрипции Whisper

**Stack / Стек:** Python · Streamlit · PyTorch · Transformers · FFmpeg · Hugging Face  
**Language / Язык:** [English](#english) | [Русский](#русский)

English version first, Russian version below.  
Сначала английская версия, ниже — русская.

---

## English

### 1. Overview

This project is a **local web application** for transcribing audio and video files using Whisper models from Hugging Face:

- **Russian‑optimized model**
  - **ID**: `antony66/whisper-large-v3-russian`
  - Finetuned on Common Voice 17.0 Russian subset (~200k recordings)
  - WER: 6.39 vs 9.84 for original Whisper v3 ([model card](https://huggingface.co/antony66/whisper-large-v3-russian))
  - Recommended for Russian speech (phone calls, recordings, etc.)

- **Multilingual model**
  - **ID**: `openai/whisper-large-v3`
  - Supports 99+ languages, 5M+ hours of labeled data ([model card](https://huggingface.co/openai/whisper-large-v3))
  - Good if you have mixed‑language audio

**Key features:**
- Web UI in browser (Streamlit)
- Local only (no external API calls)
- Batch transcription for multiple audio/video files
- Automatic audio extraction and normalization
- Device auto‑detection (CUDA / MPS / CPU)
- Local model cache inside the project (`models_cache/`)

---

### 2. Requirements

#### 2.1 Software

- **Python**: 3.9+ (3.10/3.11 recommended)
- **Git** (optional, for version control / GitHub)
- **FFmpeg** (required for audio/video processing)
- (Optional) **NVIDIA GPU with CUDA** for acceleration

#### 2.2 Python dependencies

All dependencies are in `requirements.txt`, for example:

- `streamlit` – web UI
- `transformers` – Whisper models
- `torch`, `torchaudio` – PyTorch + audio
- `accelerate`, `sentencepiece`, `protobuf`
- `psutil` – system information

Install:

```bash
pip install -r requirements.txt
```

#### 2.3 FFmpeg installation

**Windows**

1. Download FFmpeg from `https://ffmpeg.org/download.html` (e.g. gyan.dev builds).
2. Unzip to a folder, e.g. `C:\ffmpeg`.
3. Add `C:\ffmpeg\bin` to your `PATH` environment variable.
4. Restart your terminal.
5. Check:

```bash
ffmpeg -version
```

**Linux (Debian/Ubuntu)**

```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS (Homebrew)**

```bash
brew install ffmpeg
```

If FFmpeg is missing, the app will show an error and exit.

#### 2.4 Optional: PyTorch with CUDA (GPU)

For NVIDIA GPU acceleration:

```bash
pip uninstall -y torch torchaudio torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

The app automatically picks:

- `cuda` if available
- `mps` for Apple Silicon
- `cpu` fallback otherwise

Device details (CPU, GPU, RAM, cache size) are shown in the left sidebar.

---

### 3. Python Virtual Environment

Using a virtual environment is strongly recommended.

**Windows (PowerShell)**:

```bash
cd C:\Users\ruslan\voice2text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS (bash/zsh)**:

```bash
cd /path/to/voice2text
python3 -m venv .venv
source .venv/bin/activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

---

### 4. Running the App

From the project root, inside the virtualenv:

```bash
streamlit run app.py
```

You should see:

```text
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

Open the local URL in your browser if it does not open automatically.

---

### 5. How the App Works

High‑level sequence of operations (Mermaid diagram):

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant S as Streamlit App (app.py)
    participant C as Models Cache (models_cache/)
    participant F as FFmpeg
    participant W as Whisper Model
    participant FS as File System

    U->>S: Open app
    U->>S: Select model
    S->>C: Check/download model weights
    C-->>S: Load model into memory

    U->>S: Upload audio/video files

    loop For each file
        S->>F: Extract/convert audio (16 kHz mono, normalize)
        F-->>S: Processed WAV audio
        S->>W: Run transcription
        W-->>S: Transcript text
        S->>FS: Save transcript as .txt
        S-->>U: Show transcript & download button
    end

    S-->>U: Show summary statistics (successful/failed/total)
```

The left sidebar shows system info (device, RAM/VRAM, PyTorch version, model cache size and path),  
while the main area shows file list, per‑file progress and final transcripts.

---

### 6. Using the Web UI

1. **Select model (sidebar)**

   - `Whisper Large V3 Russian` (`antony66/whisper-large-v3-russian`)
   - `Whisper Large V3 Multilingual` (`openai/whisper-large-v3`)

2. **Load model**

   - Click **Load Model**
   - First load may take **5–10 minutes** (3 GB download)
   - Models are cached in `models_cache/`
   - In the **Status** block (top of main area) you see:
     - **Selected model**
     - **Loaded model** (or `None`)

3. **Upload files**

   In the **File Upload** section:

   - Click **Browse files** and select one or more files.
   - Supported formats:
     - Audio: `mp3`, `wav`, `m4a`, `flac`, `ogg`, `wma`, `aac`
     - Video: `mp4`, `avi`, `mov`, `mkv`, `webm`, `flv`, `wmv`, `m4v`
   - File list (name + size) is shown in an expander.

4. **Start transcription**

   - Click **Start Transcription**.
   - For each file:
     - If it’s video, audio is extracted with FFmpeg.
     - Audio is converted to 16 kHz mono WAV.
     - Audio volume is normalized (SoX or FFmpeg).
     - Whisper transcribes the audio.
   - **Processing Progress** section shows progress and per‑file expanders.

5. **View and download results**

   - Inside each file expander:
     - Full transcript in a text area.
     - **Download Transcript** button downloads a `.txt` file that includes:
       - File name
       - Date
       - Model name
       - Language
       - Transcript text
   - At the bottom:
     - **Summary Statistics** (Successful / Failed / Total)
     - **Download All Transcripts** button (if at least one success).

---

### 7. Troubleshooting
#### 7.1 FFmpeg not found

Symptom:

- App shows an error about FFmpeg and exits.

Fix:

- Install FFmpeg and add it to `PATH` (see section 2.3).

#### 7.2 CUDA not detected

Symptom:

- Sidebar shows `CPU mode (slower)` even though you have an NVIDIA GPU.

Fix:

```bash
pip uninstall -y torch torchaudio torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 7.3 Out of GPU memory

Tips:

- Close other GPU‑heavy apps.
- Process fewer/smaller files at a time.
- If OOM keeps happening, switch to CPU (slower but more RAM) or use a machine with more VRAM.

---

## Русский

### 1. Обзор

Этот проект — **локальное веб‑приложение** для транскрипции аудио и видео
с помощью моделей Whisper из Hugging Face:

- **Русскоязычная модель**
  - **ID**: `antony66/whisper-large-v3-russian`
  - Дообучена на Common Voice 17.0 (русская часть, ~200k записей)
  - WER: 6.39 против 9.84 у оригинальной Whisper v3  
    (страница модели: [`https://huggingface.co/antony66/whisper-large-v3-russian`](https://huggingface.co/antony66/whisper-large-v3-russian))

- **Мультиязычная модель**
  - **ID**: `openai/whisper-large-v3`
  - 99+ языков, 5M+ часов обучающих данных  
    (страница модели: [`https://huggingface.co/openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3))

**Возможности:**

- Веб‑интерфейс в браузере (Streamlit)
- Работа полностью локально (без OpenAI API)
- Пакетная обработка нескольких файлов
- Автоматическое извлечение и нормализация аудио
- Автоопределение устройства (CUDA / MPS / CPU)
- Локальный кэш моделей в папке проекта (`models_cache/`)

---

### 2. Требования

#### 2.1 ПО

- Python 3.9+
- Git (для работы с GitHub, если нужно)
- FFmpeg (обязательно)
- (Опционально) GPU NVIDIA с поддержкой CUDA

#### 2.2 Python‑зависимости

Все зависимости описаны в `requirements.txt`.

Установка:

```bash
pip install -r requirements.txt
```

#### 2.3 Установка FFmpeg

**Windows**

1. Скачайте FFmpeg с `https://ffmpeg.org/download.html`.
2. Распакуйте, например, в `C:\ffmpeg`.
3. Добавьте `C:\ffmpeg\bin` в переменную окружения `PATH`.
4. Перезапустите терминал.
5. Проверьте:

```bash
ffmpeg -version
```

**Linux (Debian/Ubuntu)**

```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS (Homebrew)**

```bash
brew install ffmpeg
```

Если FFmpeg не найден, приложение при запуске покажет ошибку и завершится.

#### 2.4 PyTorch с CUDA (опционально)

Для ускорения на GPU:

```bash
pip uninstall -y torch torchaudio torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Приложение автоматически выберет `cuda` / `mps` / `cpu` в зависимости от
доступных устройств.

---

### 3. Виртуальное окружение Python

**Windows (PowerShell)**:

```bash
cd C:\Users\ruslan\voice2text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**:

```bash
cd /path/to/voice2text
python3 -m venv .venv
source .venv/bin/activate
```

Далее:

```bash
pip install -r requirements.txt
```

---

### 4. Запуск приложения

В корне проекта, из активированного виртуального окружения:

```bash
streamlit run app.py
```

В терминале появится:

```text
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

Откройте `http://localhost:8501` в браузере.

---

### 5. Как устроено приложение

Высокоуровневая последовательность действий (диаграмма Mermaid):

```mermaid
sequenceDiagram
    participant U as Пользователь (браузер)
    participant S as Streamlit-приложение (app.py)
    participant C as Кэш моделей (models_cache/)
    participant F as FFmpeg
    participant W as Модель Whisper
    participant FS as Файловая система

    U->>S: Открывает приложение
    U->>S: Выбирает модель
    S->>C: Проверка/загрузка весов модели
    C-->>S: Загрузка модели в память

    U->>S: Загружает аудио/видео файлы

    loop Для каждого файла
        S->>F: Извлечение/конвертация аудио (16 kHz mono, нормализация)
        F-->>S: Обработанный WAV
        S->>W: Распознавание речи
        W-->>S: Текст транскрипта
        S->>FS: Сохранение транскрипта в .txt
        S-->>U: Показ текста и кнопки скачивания
    end

    S-->>U: Показ сводной статистики (успешно/ошибка/всего)
```

#### 5.1 Кэш моделей

Модели кэшируются в каталоге:

- `models_cache/`

В `app.py` устанавливаются:

- `HF_HOME = models_cache`
- `HF_HUB_CACHE = models_cache`
- `TRANSFORMERS_CACHE = models_cache`

Каждая модель занимает примерно 3 ГБ, две модели — около 6 ГБ.

#### 5.2 Информация о системе

В левой панели:

- версия PyTorch
- модель CPU, ядра/потоки
- общий и доступный объём ОЗУ
- устройство (CPU / CUDA / Apple Silicon)
- объём VRAM (для CUDA)
- размер и расположение кэша моделей

---

### 6. Использование веб‑интерфейса

1. **Выбор модели (сайдбар)**
   - `Whisper Large V3 Russian` — для русской речи
   - `Whisper Large V3 Multilingual` — для мультиязычного аудио

2. **Загрузка модели**
   - Нажмите **Load Model**.
   - Первая загрузка может занять 5–10 минут.
   - Модели сохраняются в `models_cache/`.
   - В блоке **Status**:
     - `Selected model: ...`
     - `Loaded model: ...` (или `None`)

3. **Загрузка файлов**
   - В секции **File Upload** выберите один или несколько файлов.
   - Поддерживаемые форматы:
     - Аудио: `mp3`, `wav`, `m4a`, `flac`, `ogg`, `wma`, `aac`
     - Видео: `mp4`, `avi`, `mov`, `mkv`, `webm`, `flv`, `wmv`, `m4v`

4. **Запуск транскрипции**
   - Нажмите **Start Transcription**.
   - Для каждого файла:
     - Из видео извлекается аудио (FFmpeg).
     - Аудио конвертируется в WAV 16 kHz, mono.
     - Нормализуется уровень громкости.
     - Модель Whisper распознаёт речь.

5. **Результаты**
   - Для каждого файла:
     - Отображается текст транскрипта.
     - Кнопка **Download Transcript** скачивает `.txt` с:
       - именем файла
       - датой
       - названием модели
       - языком
       - полным текстом
   - Внизу:
     - **Summary Statistics** — успешные / с ошибками / всего
     - **Download All Transcripts** — все транскрипты в одном файле.

---

### 7. Частые проблемы

#### 7.1 FFmpeg не найден

Решение:

- Установите FFmpeg и добавьте его в `PATH` (см. раздел 2.3).

#### 7.2 CUDA не определяется

Решение:

```bash
pip uninstall -y torch torchaudio torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 7.3 Не хватает памяти GPU

- Закройте программы, использующие видеокарту.
- Обрабатывайте по одному файлу.
- При необходимости выполняйте распознавание на CPU.