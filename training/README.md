# ការបណ្តុះបណ្តាលម៉ូដែល Khmer ASR ថ្មី

ថតឯកសារនេះមានដំណាក់កាលពេញលេញសម្រាប់បណ្តុះបណ្តាល វាយតម្លៃ បំប្លែងទៅ ONNX និងផ្សព្វផ្សាយម៉ូដែល **streaming Khmer Zipformer-style transducer** ដែលអាចប្រើជាមួយ `KhmerASR` បាន 100% (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt`, `bpe.model`)។

> **ចំណាំផ្នែករឹង:** ការបណ្តុះបណ្តាលម៉ូដែល `small` ពីដំបូងត្រូវការ GPU (ដូចជា Google Colab T4/L4/A100 ឬ Kaggle T4)។ ប្រើ notebook **[`KhmerASR_Train_Colab.ipynb`](KhmerASR_Train_Colab.ipynb)** សម្រាប់បណ្តុះបណ្តាលលើ GPU។ លើ CPU សូមប្រើ `--preset tiny` សម្រាប់សាកល្បងដំណើរការប៉ុណ្ណោះ។

## ដំឡើងកញ្ចប់បណ្តុះបណ្តាល

```bash
pip install -e '.[train]'
```

## 1. រៀបចំទិន្នន័យភាសាខ្មែរ

`training/prepare_data.py` បង្កើតឯកសារ `train.jsonl`, `dev.jsonl`, និង `test.jsonl` ដោយប្រើការសម្អាតអត្ថបទខ្មែរ `khmer_asr.normalize_text`។

```bash
# OpenSLR-42 + Google FLEURS (km_kh)
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs

# បន្ថែមទិន្នន័យ CSV/TSV ផ្ទាល់ខ្លួន (ជួរឈរ: audio_path,text)
python training/prepare_data.py \
  --out-dir data/manifests \
  --openslr42 \
  --fleurs \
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

## 2. បណ្តុះបណ្តាល Khmer tokenizer

```bash
python training/train_tokenizer.py \
  --manifest data/manifests/train.jsonl \
  --out-dir data/lang_bpe \
  --vocab-size 500
```

បង្កើត `data/lang_bpe/tokens.txt` (ដោយមាន `<blk> 0`) និង `data/lang_bpe/bpe.model` (ប្រសិនបើបានដំឡើង `sentencepiece` បើមិនដូច្នោះទេវានឹងបង្កើត `tokens.txt` កម្រិតតួអក្សរ)។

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

វានឹងបង្កើត:
- `encoder.onnx` (និង `encoder.int8.onnx`) ជាមួយ metadata `T` និង `decode_chunk_len`
- `decoder.onnx` (និង `decoder.int8.onnx`)
- `joiner.onnx` (និង `joiner.int8.onnx`)
- `tokens.txt`, `bpe.model` (ប្រសិនបើមាន), និង `config.json`

## 5. វាយតម្លៃ និងប្រើប្រាស់ជាមួយ Khmer ASR

```bash
python training/evaluate.py \
  --model models/khmer-asr-small \
  --manifest data/manifests/test.jsonl \
  --decoding-method modified_beam_search \
  --blank-penalty 1.5 \
  --out-json models/khmer-asr-small/eval.json
```

ផ្ទុកម៉ូដែលថ្មីរបស់អ្នក:

```python
from khmer_asr import KhmerASR

asr = KhmerASR("models/khmer-asr-small")
print(asr.transcribe("clip.wav").text)
```

ឬផ្សព្វផ្សាយទៅ Hugging Face Hub:

```bash
python training/upload_hf.py \
  --model-dir models/khmer-asr-small \
  --repo-id mrryoutchengdev/khmer-asr-small \
  --eval-json models/khmer-asr-small/eval.json
```
