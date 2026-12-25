import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_detect_lang():
    pd = _load("khmer_asr_prepare_data", "training/prepare_data.py")
    assert pd.detect_lang("សួស្តី កម្ពុជា") == "km"
    assert pd.detect_lang("hello world") == "en"
    assert pd.detect_lang("សួស្តី hello world") == "mixed"
    assert pd.detect_lang("១២៣ 45") == "km"


def test_balance_english_records():
    pd = _load("khmer_asr_prepare_data", "training/prepare_data.py")
    km = [{"duration": 10.0, "lang": "km", "split": "train"} for _ in range(10)]  # 100s
    en = [
        {"duration": 10.0, "lang": "en", "split": "train"} for _ in range(10)
    ] + [
        {"duration": 5.0, "lang": "en", "split": "dev"} for _ in range(4)
    ]  # 120s total

    kept = pd.balance_english_records(km, en, en_ratio=0.25, seed=42)
    kept_s = sum(r["duration"] for r in kept)
    assert 0 < kept_s <= 40.0
    assert {r["split"] for r in kept} == {"train", "dev"}
    assert pd.balance_english_records(km, en, en_ratio=0.0) == []
    assert len(pd.balance_english_records([], en, en_ratio=0.25)) == len(en)


def test_tokenizer_script_stats(tmp_path):
    tt = _load("khmer_asr_train_tokenizer", "training/train_tokenizer.py")
    km, latin = tt._script_stats(["<blk>", "▁", "ក", "ខា", "he", "llo"])
    assert km == 2
    assert latin == 2

    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"text": "សួស្តី កម្ពុជា hello"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    out = tt.train_bpe(manifest, tmp_path / "lang", vocab_size=600)
    assert out.is_file()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "<blk> 0"
    pieces = [line.rsplit(" ", 1)[0] for line in lines]
    km_c, latin_c = tt._script_stats(pieces)
    assert km_c > 0 and latin_c > 0


def test_download_verified_cleans_corrupt_and_falls_back(tmp_path, monkeypatch):
    import io
    import zipfile

    pd = _load("khmer_asr_prepare_data", "training/prepare_data.py")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("line_index.tsv", "id\ttext\n")
    good_zip = buf.getvalue()

    dst = tmp_path / "km_kh_male.zip"
    dst.write_bytes(b"<html>not a zip</html>")  # simulate corrupted cache

    class FakeResp(io.BytesIO):
        def __init__(self, data: bytes):
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    seen = []

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen.append(url)
        if "bad" in url:
            return FakeResp(b"<html>blocked</html>")
        return FakeResp(good_zip)

    monkeypatch.setattr(pd.urllib.request, "urlopen", fake_urlopen)
    out = pd._download_verified(["https://bad.example/a.zip", "https://good.example/a.zip"], dst, zipfile.is_zipfile, "test")
    assert out == dst
    assert zipfile.is_zipfile(dst)
    assert not dst.with_name(dst.name + ".part").exists()
    assert seen == ["https://bad.example/a.zip", "https://good.example/a.zip"]

