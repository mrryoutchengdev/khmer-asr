# Khmer ASR

**កម្មវិធីបំប្លែងសំឡេងភាសាខ្មែរទៅជាអត្ថបទដោយផ្ទាល់ (Real-time) ដំណើរការលើ CPU និងអាចប្រើ Offline បាន។**

Khmer ASR ផ្តល់ជូននូវ Python library, CLI (`khmer-asr`), និង Web UI ភាសាខ្មែរសុទ្ធ សម្រាប់ការស្គាល់សំឡេងភាសាខ្មែរដោយស្វ័យប្រវត្តិ (ASR / Speech-to-Text)។ តាមលំនាំដើម វាប្រើម៉ូដែល [`mrryoutchengdev/khmer-asr-small`](https://huggingface.co/mrryoutchengdev/khmer-asr-small) ពី Hugging Face ដែលកែសម្រួលពី [`mrryoutchengdev/cam-asr`](https://github.com/mrryoutchengdev/cam-asr) និង [`mrrtmob/kiri-asr`](https://github.com/mrrtmob/kiri-asr) ក្រោមអាជ្ញាប័ណ្ណ Apache-2.0។

```python
from khmer_asr import KhmerASR

asr = KhmerASR()
print(asr.transcribe("hello.wav").text)
```

## ទាញយកកម្មវិធី Android APK (Offline)

ទាញយក **All-in-One Android APK** (`khmer-asr-debug.apk`, ភ្ជាប់ម៉ូដែល `int8` Offline រួចស្រាប់ — មិនបាច់ទាញយកបន្ថែម ឬ log in GitHub ទេ)៖

- **ទាញយកផ្ទាល់:** https://github.com/mrryoutchengdev/khmer-asr/releases/download/v0.1.1/khmer-asr-debug.apk
- **ទំព័រ Releases:** https://github.com/mrryoutchengdev/khmer-asr/releases/tag/v0.1.1
- មាន ៣ ផ្ទាំង៖ **តេស្ត ASR** (Offline speech-to-text), **ថតទ្រេន** (ថត 16 kHz WAV + Export ZIP), និង **Colab** (តំណភ្ជាប់ train ម៉ូដែលផ្ទាល់ខ្លួន)។

## មុខងារពិសេសៗ

- **បំប្លែងផ្ទាល់ (Streaming):** អត្ថបទលោតឡើងភ្លាមៗពេលសំឡេងចូល (ឯកសារ, arrays, មីក្រូហ្វូន ឬ WebSocket)។
- **ប្រើលើ CPU និង Offline:** មិនបាច់មាន GPU ឬ Cloud API ទេ — ទាញយកម៉ូដែលតែម្តង ហើយរក្សាទុកក្នុងម៉ាស៊ីន។
- **ម៉ោងតាមពាក្យ & កាត់ពាក្យខ្មែរ:** មានឧបករណ៍កាត់ពាក្យខ្មែរស្រាប់ (`khmer_asr.split_words`) ជាមួយម៉ោងចាប់ផ្តើម និងបញ្ចប់តាមពាក្យ។
- **កាត់ប្រយោគ & ពាក្យគន្លឹះ (Hotwords):** កាត់ប្រយោគពេលឈប់និយាយ និងបន្ថែមពាក្យអាទិភាពជាមួយ `modified_beam_search`។
- **ឧបករណ៍គ្រប់ជ្រុងជ្រោយ:** Python package, `khmer-asr` CLI, និង Web UI (`khmer-asr ui`) ជាភាសាខ្មែរសុទ្ធ។
- **កូដចំហ (Open source):** អាជ្ញាប័ណ្ណ Apache License 2.0 (មើល [LICENSE](LICENSE) និង [NOTICE](NOTICE))។

## ការដំឡើង

ត្រូវការ Python 3.9 ឬថ្មីជាងនេះ។

```bash
pip install .
```

ដំឡើងបន្ថែមសម្រាប់ Web UI (`fastapi` + `uvicorn`):

```bash
pip install '.[ui]'
```

សម្រាប់ការអភិវឌ្ឍ និងធ្វើតេស្ត:

```bash
pip install -e '.[dev,ui]'
```

## ចាប់ផ្តើមរហ័ស

### បំប្លែងឯកសារសំឡេង

```python
from khmer_asr import KhmerASR

asr = KhmerASR()                          # ទាញយក mrryoutchengdev/khmer-asr-small ម្តង ហើយរក្សាទុកក្នុងម៉ាស៊ីន

result = asr.transcribe("meeting.wav")    # គាំទ្រ wav, flac, ogg ឬ mp3 គ្រប់ sample rate
print(result.text)
print(f"រយៈពេល {result.duration:.1f} វិនាទី, {result.rtf:.2f}x ពេលពិត")
```

### បំប្លែងផ្ទាល់ (Streaming)

```python
for partial in asr.stream_file("meeting.wav"):
    print(partial)

# ឬបញ្ចូលកំណាត់សំឡេងឆៅ (float32 ក្នុង [-1, 1] ឬ int16 PCM):
stream = asr.create_stream()
for chunk in audio_chunks:
    print(stream.feed(chunk, sample_rate=16000))
final_text = stream.finish()
```

### ម៉ោងតាមពាក្យ & សំឡេងវែង

```python
asr = KhmerASR(endpointing=True)
result = asr.transcribe("lecture.mp3")

for seg in result.segments:
    print(f"[{seg.start:6.1f} - {seg.end:6.1f}]  {seg.text}")

for w in result.words:
    print(f"{w.start:6.2f} {w.end:6.2f}  {w.text}")
```

### បង្កើនភាពត្រឹមត្រូវ & ពាក្យគន្លឹះ

```python
asr = KhmerASR(
    decoding_method="modified_beam_search",
    blank_penalty=1.5,
    hotwords=["ភ្នំពេញ", "អង្គរវត្ត", "សៀមរាប"],
)
```

## ពាក្យបញ្ជា CLI

```bash
khmer-asr --version
khmer-asr transcribe clip.wav
khmer-asr transcribe --live clip.wav
khmer-asr transcribe --json --segments --words lecture.mp3
khmer-asr transcribe --decoding-method modified_beam_search --blank-penalty 1.5 clip.wav
```

| ជម្រើស | ការពិពណ៌នា |
|---|---|
| `--live` | បង្ហាញអត្ថបទលោតឡើងបន្តិចម្តងៗពេលសំឡេងចូល |
| `--segments` | កាត់ប្រយោគពេលឈប់និយាយ មួយជួរមួយប្រយោគ |
| `--words` | បង្ហាញម៉ោងចាប់ផ្តើម និងបញ្ចប់តាមពាក្យនីមួយៗ |
| `--json` | បញ្ចេញលទ្ធផលជា JSON |
| `--precision` | `fp32` (លំនាំដើម) ឬ `int8` |
| `--threads N` | ចំនួន CPU threads |
| `--model DIR` | ប្រើថតឯកសារម៉ូដែលក្នុងម៉ាស៊ីន |
| `--hub user/repo` | ទាញយកម៉ូដែលពី Hugging Face repo ផ្សេង |

## Web UI

```bash
khmer-asr ui
```

បើក `http://localhost:8790` ដែលមាន:
- **បញ្ចូលឯកសារ** (ទាញដាក់ wav, mp3, m4a, flac, ogg)
- **មីក្រូហ្វូនផ្ទាល់** តាម WebSocket ជាមួយរង្វាស់កម្រិតសំឡេង
- ជ្រើសរើស `modified_beam_search` / `greedy_search` និងប្រអប់ `ពាក្យគន្លឹះ`

អាចប្រើ `--port`, `--host 0.0.0.0`, ឬ `--no-browser` តាមតម្រូវការ។

## ការកំណត់ម៉ូដែល

តាមលំនាំដើម Khmer ASR ទាញយក [`mrryoutchengdev/khmer-asr-small`](https://huggingface.co/mrryoutchengdev/khmer-asr-small) ពី Hugging Face។ អាចប្តូរបានដោយ:

- `KhmerASR("path/to/model")` — ថតឯកសារក្នុងម៉ាស៊ីនដែលមាន `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt` (និង `bpe.model`)
- `KhmerASR("user/repo")` — Hugging Face Hub repository ផ្សេង
- អថេរបរិស្ថាន `KHMER_ASR_REPO`

## រចនាសម្ព័ន្ធ

![រចនាសម្ព័ន្ធ Khmer ASR: log-mel features, streaming Zipformer encoder, stateless decoder, joiner និង search step](docs/architecture.svg)

ម៉ូឌុលសំខាន់ៗក្នុង `src/khmer_asr/`:

| ឯកសារ | តួនាទី |
|---|---|
| `recognizer.py` | Public API: `KhmerASR`, `Stream`, `Result`, `Segment` |
| `model/resample.py` | បំប្លែង sample rate ណាមួយទៅ 16 kHz |
| `model/features.py` | គណនា 80-band log-mel features |
| `model/engine.py` | ដំណើរការ Zipformer ONNX transducer |
| `model/hotwords.py` | Tokenize ពាក្យគន្លឹះ & context-graph biasing |
| `khmer_words.py` | ឧបករណ៍កាត់ពាក្យខ្មែរ (`split_words`) |
| `words.py` | តម្រឹមម៉ោង token → ពាក្យ |
| `cli.py` | ឧបករណ៍បញ្ជា `khmer-asr` |
| `ui.py` / `ui.html` | FastAPI + WebSocket Web UI ភាសាខ្មែរសុទ្ធ |

## ការធ្វើតេស្ត

```bash
pytest
```

ដើម្បីតេស្តផ្ទាល់ជាមួយម៉ូដែល (End-to-end):

```bash
KHMER_ASR_MODEL=path/to/model KHMER_ASR_WAV=clip.wav pytest
```

## បង្កើតម៉ូដែលថ្មី

មើល [`training/README.md`](training/README.md) សម្រាប់ដំណាក់កាលបណ្តុះបណ្តាល Zipformer transducer, បំប្លែង ONNX, វាយតម្លៃ និង upload ទៅ Hugging Face ឬបើក [`training/KhmerASR_Train_Colab.ipynb`](training/KhmerASR_Train_Colab.ipynb) លើ Google Colab / Kaggle GPU។

## Publish ឡើង PyPI

Repository នេះមាន GitHub Actions workflows ក្នុង `.github/workflows/ci.yml` និង `.github/workflows/publish.yml` សម្រាប់ធ្វើតេស្ត build និង publish ទៅ PyPI តាមរយៈ **Trusted Publishing (OIDC)** ដោយមិនបាច់ប្រើ API token៖

1. ចូល **pypi.org** → **Account settings** → **Publishing** → **Add a new pending publisher**
   - **PyPI Project Name:** `khmer-asr`
   - **Owner:** `mrryoutchengdev`
   - **Repository name:** `khmer-asr`
   - **Workflow name:** `publish.yml`
   - **Environment name:** `pypi`
2. *(ជម្រើសសម្រាប់តេស្តជាមុន)* ធ្វើដូចគ្នាលើ **test.pypi.org** ដោយដាក់ **Environment name:** `testpypi` រួចដំណើរការ workflow **Publish to PyPI** ដោយដៃ (`Run workflow` → `target: testpypi`)។
3. បង្កើត **GitHub Release** ថ្មីជាមួយ tag ត្រូវគ្នានឹងកំណែក្នុង `pyproject.toml` និង `src/khmer_asr/__init__.py` (ឧ. `v0.1.1`) — GitHub Actions នឹងរត់ `pytest`, `python -m build`, `twine check --strict`, ហើយ publish ទៅ PyPI ដោយស្វ័យប្រវត្តិ។

## ប្រភព & អាជ្ញាប័ណ្ណ

- អាជ្ញាប័ណ្ណ: **Apache License 2.0** — មើល [LICENSE](LICENSE) និង [NOTICE](NOTICE)។
- កែសម្រួលពី: [mrryoutchengdev/cam-asr](https://github.com/mrryoutchengdev/cam-asr) និង [mrrtmob/kiri-asr](https://github.com/mrrtmob/kiri-asr)។
- ម៉ូដែលលំនាំដើម: [mrryoutchengdev/khmer-asr-small](https://huggingface.co/mrryoutchengdev/khmer-asr-small) លើ Hugging Face។
