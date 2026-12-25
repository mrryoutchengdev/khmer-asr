# ការបណ្តុះបណ្តាលម៉ូដែល Khmer ASR ផ្ទាល់ខ្លួន (ខ្មែរជាចម្បង + អង់គ្លេស)

ថតឯកសារនេះមានដំណាក់កាលពេញលេញសម្រាប់បណ្តុះបណ្តាល វាយតម្លៃ បំប្លែងទៅ ONNX និងផ្សព្វផ្សាយម៉ូដែល **streaming Zipformer-style transducer ផ្ទាល់ខ្លួន** (មិនពឹងលើ `kiri-asr`) ដែលផ្ដោតលើ **ភាសាខ្មែរជាចម្បង** និងគាំទ្រ **ភាសាអង់គ្លេសជាជំនួយ**។

> **ចំណាំផ្នែករឹង:** ការបណ្តុះបណ្តាលម៉ូដែល `small` ពីដំបូងត្រូវការ GPU (ដូចជា Google Colab T4/L4/A100 ឬ Kaggle T4)។ ប្រើ notebook **[`KhmerASR_Train_Colab.ipynb`](KhmerASR_Train_Colab.ipynb)** សម្រាប់បណ្តុះបណ្តាលលើ GPU។ លើ CPU សូមប្រើ `--preset tiny` សម្រាប់សាកល្បងដំណើរការប៉ុណ្ណោះ។

## ដំឡើងកញ្ចប់បណ្តុះបណ្តាល

```bash
pip install -e '.[train]'
```

## 1. រៀបចំទិន្នន័យ (ខ្មែរជាចម្បង + អង់គ្លេស)

`training/prepare_data.py` បង្កើតឯកសារ `train.jsonl`, `dev.jsonl`, និង `test.jsonl` ដោយប្រើ `khmer_asr.normalize_text` (រក្សាទាំងអក្សរខ្មែរ និងឡាតាំង) និងដាក់ស្លាក `lang` (`km`, `en`, `mixed`)។

```bash
# ខ្មែរជាចម្បង (~80%) + អង់គ្លេស (~20%) ដោយប្រើ --en-ratio 0.25
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs \
  --fleurs-en \
  --en-ratio 0.25

# បើចង់ train ភាសាខ្មែរសុទ្ធ គ្រាន់តែដក --fleurs-en ចេញ
# បន្ថែមទិន្នន័យ CSV/TSV ផ្ទាល់ខ្លួន (ជួរឈរ: audio_path,text):
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs \
  --fleurs-en \
  --en-ratio 0.25 \
  --custom my_dataset.csv --audio-root my_wavs/

# កាត់សំឡេងវែងពី YouTube/podcast ជាមួយ SRT ឬ VTT subtitles ជាមុន:
python training/segment_audio.py \
  --audio episode.wav \
  --subtitles episode.km.vtt \
  --out-dir data/youtube_clips

python training/prepare_data.py \
  --out-dir data/manifests \
  --manifest data/youtube_clips/episode.jsonl
```

## 2. បណ្តុះបណ្តាល Tokenizer (ខ្មែរ + អង់គ្លេស)

```bash
python training/train_tokenizer.py \
  --manifest data/manifests/train.jsonl \
  --out-dir data/lang_bpe \
  --vocab-size 600
```

បង្កើត `data/lang_bpe/tokens.txt` (ដោយមាន `<blk> 0`) និង `data/lang_bpe/bpe.model` ហើយបង្ហាញចំនួន tokens ខ្មែរ (`km`) និងអង់គ្លេស (`latin`)។

## 3. បណ្តុះបណ្តាលម៉ូដែល streaming transducer

Presets ដែលអាចប្រើបាន:
- `tiny`: សាកល្បងលឿនលើ CPU (`d_model=64`, 2 layers)
- `small`: គោលដៅសម្រាប់ប្រើប្រាស់ពិត (`d_model=256`, 12 layers, ណែនាំលើ T4/L4 GPU)
- `medium`: ម៉ូដែលធំជាងសម្រាប់ GPU (`d_model=384`, 16 layers)

```bash
python training/train.py \
  --train-manifest data/manifests/train.jsonl \
  --dev-manifest data/manifests/dev.jsonl \
  --tokens data/lang_bpe/tokens.txt \
  --bpe-model data/lang_bpe/bpe.model \
  --preset small \
  --epochs 30 \
  --batch-size 16 \
  --spec-augment \
  --out-dir exp/khmer-asr-small
```

## 4. បំប្លែងទៅទម្រង់ ONNX របស់ Khmer ASR

```bash
python training/export_onnx.py \
  --checkpoint exp/khmer-asr-small/best.pt \
  --tokens data/lang_bpe/tokens.txt \
  --bpe-model data/lang_bpe/bpe.model \
  --out-dir models/khmer-asr-small \
  --quantize-int8
```

## 5. វាយតម្លៃតាមភាសា (`km` / `en` / `mixed`) និងប្តូរទៅម៉ូដែលផ្ទាល់ខ្លួន

```bash
python training/evaluate.py \
  --model models/khmer-asr-small \
  --manifest data/manifests/test.jsonl \
  --decoding-method modified_beam_search \
  --blank-penalty 1.5 \
  --out-json models/khmer-asr-small/eval.json
```

Upload ម៉ូដែលផ្ទាល់ខ្លួនទៅ Hugging Face Hub:

```bash
python training/upload_hf.py \
  --model-dir models/khmer-asr-small \
  --repo-id mrryoutchengdev/khmer-asr-small \
  --eval-json models/khmer-asr-small/eval.json
```

បន្ទាប់ពី upload រួច អ្នកអាចឈប់ពឹងលើ `kiri-asr` ទាំងស្រុងដោយប្រើ៖

```python
from khmer_asr import KhmerASR

asr = KhmerASR("mrryoutchengdev/khmer-asr-small")
print(asr.transcribe("clip.wav").text)
```

ឬកំណត់ `KHMER_ASR_REPO=mrryoutchengdev/khmer-asr-small` (ហើយប្តូរ `DEFAULT_REPO` ក្នុង `src/khmer_asr/recognizer.py` ទៅ `"mrryoutchengdev/khmer-asr-small"`)។
