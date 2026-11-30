---
language:
- hi
license: cc-by-4.0
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model:
- ai4bharat/IndicConformer
- FrontiersMind/Nandi-Mini-150M-Instruct
datasets:
- ai4bharat/IndicVoices
{{DATASET_TAGS}}tags:
- automatic-speech-recognition
- hindi
- conformer
- speech-llm
- custom_code
---

# Chiraiya: Hindi speech recognition

Chiraiya is a compact (about 764M parameters) Hindi speech recogniser that connects a pretrained speech encoder to a
small language model, in the style of SLAM-ASR. Audio goes in, a Devanagari transcript comes out.

- **Training:** {{TRAINING_SUMMARY}}
- **Weights:** {{DTYPE}}, LoRA adapters already merged into the LLM; training step {{STEP}}.
- **Code:** <https://github.com/AdityaKulshrestha/Chiraiya> (data preparation, SFT, GRPO, evaluation, this export).

## Architecture

```
16 kHz audio -> log-mel (80) -> Conformer encoder (24 layers, d=1024, 12.5 Hz)
             -> frame stacking (k=2) + 2-layer MLP projector -> [BOS | audio | prompt] -> Nandi-Mini-150M LLM -> text
```

| Component | Details | Parameters |
|---|---|---|
| Speech encoder | [IndicConformer](https://huggingface.co/ai4bharat/IndicConformer) encoder, re-implemented in plain PyTorch, fully fine-tuned | 608M |
| Projector | stacks 2 encoder frames (6.25 Hz LLM input), then Linear - GELU - Linear to the LLM width (832) | 2.4M |
| Language model | [{{LLM}}](https://huggingface.co/{{LLM}}) (factorised embeddings, 832 hidden), adapted with LoRA (r=32, alpha=64, all attention and MLP projections) and merged into the weights | 153M |

Decoding is greedy with a repetition penalty of 1.1 and a no-repeat 4-gram guard (both configurable). The prompt is the
fixed instruction `Transcribe the audio:` in the LLM's chat format.

## Training data

| Stage | Data | Notes |
|---|---|---|
| SFT | [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (Hindi, train split) | 355,222 training clips (about 760 h including 3,588 held-out validation clips) kept after filtering: 1 to 30 s, estimated SNR of at least 15 dB, sane words-per-second, at least 3 words, NFC-normalised text. 2 epochs, batch 128, bf16 |
{{POST_TRAINING_ROW}}
## Evaluation

Scores are corpus-level **WER / CER in percent after normalisation** (NFC, punctuation removed, Devanagari digits
mapped to ASCII, Latin lowercased). Spelling variants, compound-word spacing and English words written in Devanagari
all count as errors, so absolute numbers are strict.

{{RESULTS}}

## Usage

```python
import soundfile as sf
from transformers import AutoModel, AutoFeatureExtractor, AutoTokenizer

repo = "{{REPO_ID}}"
model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().to("cuda")
extractor = AutoFeatureExtractor.from_pretrained(repo, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)

wav, sr = sf.read("sample.wav", dtype="float32")        # any sample rate, mono or stereo
batch = extractor([wav], sampling_rate=sr, return_tensors="pt").to("cuda")
ids = model.generate(**batch)                           # greedy decoding
print(tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip())
```

Several clips can be passed together: `extractor([wav1, wav2], sampling_rate=sr)`. A shortcut that does all of the
above is `model.transcribe([wav], tokenizer, sampling_rate=sr)`, which returns a list of strings.

`trust_remote_code=True` is required: the model class ships in this repo, and the Nandi-Mini architecture code is
fetched from [{{LLM}}](https://huggingface.co/{{LLM}}). Requires `transformers>=5`, `torch` and `torchaudio`.

## Limitations

- Hindi only. Clips longer than about 30 s should be split first.
- Transcripts have no punctuation and keep the training data's spelling conventions; English words are usually
  written in Devanagari.
- Trained on clean-ish speech (estimated SNR of at least 15 dB); accuracy drops on noisy audio, short fillers and
  one-word utterances.
- It can occasionally split or merge compound words and acronyms, which inflates WER relative to CER.

## Acknowledgements and credits

- **Speech encoder:** [IndicConformer](https://huggingface.co/ai4bharat/IndicConformer) by
  [AI4Bharat](https://ai4bharat.iitm.ac.in/) (CC-BY-4.0).
- **Language model:** [{{LLM}}](https://huggingface.co/{{LLM}}) by FrontiersMind (Apache-2.0).
- **Data:** [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices){{DATA_CREDITS}} by AI4Bharat (CC-BY-4.0).
- **Evaluation data:** [RinggAI/ASR-Benchmarking-Dataset](https://huggingface.co/datasets/RinggAI/ASR-Benchmarking-Dataset)
  (Vistaar-derived parts: IndicTTS, FLEURS, Common Voice, Kathbath, MUCS) and
  [sarvamai/contextual_asr_benchmark](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark).
- **Method:** the recipe follows [SLAM-ASR](https://arxiv.org/abs/2402.08846) (speech encoder + projector + LLM);
  fine-tuning uses [LoRA](https://arxiv.org/abs/2106.09685), the encoder is a
  [Conformer](https://arxiv.org/abs/2005.08100){{METHOD_CREDITS}}.

This model is a derivative of the CC-BY-4.0 and Apache-2.0 works above and is released under **CC-BY-4.0**; please
attribute the sources if you use it. Check the original dataset and model terms before commercial use.
