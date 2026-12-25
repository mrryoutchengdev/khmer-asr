"""Make src/khmer_asr/data/khmer_words.json.gz from the khmer-nltk word segmentation model.

    pip install khmer-nltk==1.6
    python scripts/export_khmer_words.py [MIN_WEIGHT]

The CRF has two labels: "1" (a word starts at this cluster) and "0" (the word goes on). Only the
difference between the two weights of a feature changes the result, so one number is kept per
feature. Features whose difference is below MIN_WEIGHT are left out.
"""
import glob
import gzip
import json
import os
import pickle
import sys

import khmernltk

MIN_WEIGHT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "src", "khmer_asr", "data", "khmer_words.json.gz")

path = glob.glob(os.path.join(os.path.dirname(khmernltk.__file__), "word_tokenize", "sklearn_crf_ner_10000.sav"))[0]
crf = pickle.load(open(path, "rb"))
diff = {}
for (name, label), w in crf.state_features_.items():
    diff[name] = diff.get(name, 0.0) + (w if label == "1" else -w)
weights = {k: round(v, 4) for k, v in sorted(diff.items()) if abs(v) >= MIN_WEIGHT and round(v, 4) != 0}
t = crf.transition_features_
data = dict(source="khmer-nltk 1.6 (Apache License 2.0), sklearn_crf_ner_10000", min_weight=MIN_WEIGHT,
            transitions=[t[("0", "0")], t[("0", "1")], t[("1", "0")], t[("1", "1")]], weights=weights)
with gzip.GzipFile(OUT, "wb", mtime=0) as f:
    f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
print(f"{len(weights)} of {len(diff)} features, {os.path.getsize(OUT) / 1e6:.2f} MB -> {os.path.normpath(OUT)}")
