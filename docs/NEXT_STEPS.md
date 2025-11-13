# Next Steps - Unified Neural Pipeline

## Current Status ✅

### Completed
- ✅ Project structure and scaffolding
- ✅ Core pipeline modules (preprocessing, separation, diarization, ASR)
- ✅ REST/WebSocket APIs
- ✅ Visualization (timeline HTML/JSON)
- ✅ Speaker separation output (individual audio files)
- ✅ Validation testing framework
- ✅ Configuration system (Hydra)

### Current Limitations ⚠️
- ⚠️ **ASR**: Shows "[transcription pending]" - Whisper not integrated
- ⚠️ **Separation**: Returns original mixture - MossFormer2 not integrated
- ⚠️ **Speaker Embeddings**: Using random vectors - ERes2NetV2 not integrated
- ⚠️ **Diarization**: Using fallback - pyannote models not loaded
- ⚠️ **Punctuation**: Not implemented - CT-Transformer not integrated

---

## Priority 1: Integrate Real Models 🎯

### Step 1: Install Whisper (Easiest - Start Here)
**Why**: Get actual transcriptions working first

```bash
pip install openai-whisper
```

**Update config** (`configs/default.yaml`):
```yaml
asr:
  backend: "whisper"
  model_path: "large-v3"  # or "base", "small", "medium", "large-v2", "large-v3"
  device: "cuda"  # or "cpu"
  language: null  # auto-detect, or "en", "hi", etc.
```

**Test**: Run pipeline and check if transcriptions appear (not "[transcription pending]")

---

### Step 2: Download and Integrate Speaker Embedding Model (ERes2NetV2)
**Why**: Accurate target speaker matching

**Download Options**:
1. **ModelScope** (Recommended for Chinese models):
   ```python
   from modelscope import snapshot_download
   model_dir = snapshot_download('iic/ERes2NetV2_Large', cache_dir='models/')
   ```

2. **Hugging Face**:
   ```python
   from huggingface_hub import snapshot_download
   model_dir = snapshot_download('speechbrain/spkrec-ecapa-voxceleb', cache_dir='models/')
   ```

**Update config** (`configs/default.yaml`):
```yaml
speaker_embedding:
  model_path: "models/eres2net/eres2netv2-large.ckpt"
  device: "cuda"
  embedding_dim: 192
```

**Code Changes**: Update `src/unified_pipeline/separation/embedding.py` to load and use the actual model

---

### Step 3: Download and Integrate Separation Model (MossFormer2)
**Why**: Actual speaker separation (currently returns original mixture)

**Download**:
- GitHub: https://github.com/espnet/espnet (MossFormer2 implementation)
- Or use pre-trained weights from ModelScope/HuggingFace

**Update config** (`configs/default.yaml`):
```yaml
separation:
  model_path: "models/mossformer2/mossformer2.pt"
  sample_rate: 16000
  max_speakers: 4
  detection_threshold: 0.5
  similarity_threshold: 0.6
  device: "cuda"
```

**Code Changes**: Update `src/unified_pipeline/separation/separator.py` to load and use MossFormer2

---

### Step 4: Integrate pyannote Diarization
**Why**: Accurate speaker diarization with overlap detection

**Install**:
```bash
pip install pyannote.audio
```

**Download Models** (requires HuggingFace token):
1. Get token from https://huggingface.co/settings/tokens
2. Accept model licenses:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

**Update config** (`configs/default.yaml`):
```yaml
diarization:
  overlap_model_path: "pyannote/segmentation-3.0"
  diarization_model_path: "pyannote/speaker-diarization-3.1"
  device: "cuda"
  min_speech_duration: 0.5
  max_speakers: 4
```

**Code Changes**: Update `src/unified_pipeline/diarization/diarizer.py` to use actual pyannote pipeline

---

### Step 5: Integrate Punctuation Model (CT-Transformer)
**Why**: Clean, punctuated transcripts

**Download** (ModelScope):
```python
from modelscope import snapshot_download
model_dir = snapshot_download('damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', cache_dir='models/')
```

**Update config** (`configs/default.yaml`):
```yaml
punctuation:
  model_path: "models/ct_transformer/punctuation.pt"
  device: "cuda"
  enabled: true
```

**Code Changes**: Update `src/unified_pipeline/asr/transcriber.py` to load and use CT-Transformer

---

## Priority 2: Testing & Validation 🧪

### Test with Real Multi-Speaker Audio
1. Get audio with 2-4 speakers
2. Extract reference clip for target speaker
3. Run pipeline and verify:
   - ✅ Multiple speakers separated correctly
   - ✅ Target speaker identified accurately
   - ✅ Transcriptions are accurate
   - ✅ Timestamps are correct

### Performance Benchmarking
- Measure processing time per minute of audio
- GPU memory usage
- Latency for streaming mode

---

## Priority 3: Enhancements 🚀

### API Improvements
- [ ] Add progress tracking for long audio
- [ ] Add error handling and user-friendly messages
- [ ] Add batch processing endpoint (multiple files)

### Visualization Enhancements
- [ ] Add speaker labels to timeline
- [ ] Add confidence score visualization
- [ ] Add playback controls for each speaker

### Documentation
- [ ] Complete API documentation
- [ ] Model download guide
- [ ] Deployment guide (Docker, etc.)

---

## Quick Start: Get Transcriptions Working Now

**Fastest path to see real results**:

1. **Install Whisper** (5 minutes):
   ```bash
   pip install openai-whisper
   ```

2. **Update config** - Add to `configs/default.yaml`:
   ```yaml
   asr:
     backend: "whisper"
     model_path: "base"  # Start with small model
     device: "cpu"  # Use CPU if no GPU
   ```

3. **Run pipeline**:
   ```bash
   $env:PYTHONPATH = 'D:\hacthon\src'
   python -m unified_pipeline.cli.batch --mixture data/mixture_audio.wav --target data/target_sample.wav --output outputs/test_whisper
   ```

4. **Check output** - Open `outputs/test_whisper/diarization.json` - should see actual text instead of "[transcription pending]"

---

## Model Download Checklist

- [ ] Whisper (ASR) - `pip install openai-whisper`
- [ ] ERes2NetV2 (Speaker Embeddings) - Download from ModelScope/HuggingFace
- [ ] MossFormer2 (Separation) - Download from GitHub/ModelScope
- [ ] pyannote (Diarization) - `pip install pyannote.audio` + HuggingFace models
- [ ] CT-Transformer (Punctuation) - Download from ModelScope

---

## Need Help?

- Check `docs/architecture.md` for system design
- Check `configs/default.yaml` for all configuration options
- Check `tests/validate_pipeline.py` for testing examples

