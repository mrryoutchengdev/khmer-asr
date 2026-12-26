"""ពាក្យបញ្ជា CLI: khmer-asr transcribe file1.wav [file2.wav ...]   (--model DIR សម្រាប់ម៉ូដែលក្នុងម៉ាស៊ីន)"""
import argparse
import json
import math
import sys


def main(argv=None) -> int:
    from . import __version__

    p = argparse.ArgumentParser(prog="khmer-asr", description="Khmer ASR: កម្មវិធីស្គាល់សំឡេងភាសាខ្មែរដោយផ្ទាល់ (Real-time)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="បំប្លែងឯកសារសំឡេងទៅជាអត្ថបទ")
    t.add_argument("files", nargs="+", help="ឯកសារសំឡេង (wav, flac, ogg, mp3)")
    src = t.add_mutually_exclusive_group()
    src.add_argument("--model", help="ថតឯកសារម៉ូដែលក្នុងម៉ាស៊ីន; លំនាំដើម: mrryoutchengdev/khmer-asr-small ពី Hugging Face Hub")
    src.add_argument("--hub", help="Hugging Face repo id ផ្សេងសម្រាប់ទាញយកម៉ូដែល")
    t.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                   help="fp32 (លំនាំដើម) ឬ int8 (តូចជាង និងលឿនជាង)")
    t.add_argument("--threads", type=int, default=1, help="ចំនួន CPU threads")
    t.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search",
                   help="វិធីសាស្ត្រស្វែងរកពាក្យ (decoding method)")
    t.add_argument("--blank-penalty", type=float, default=0.0,
                   help="0 = បិទ; 1.5 ជាមួយ modified_beam_search ជួយកាត់បន្ថយការបាត់អក្សរ")
    t.add_argument("--hotwords-file", default="", help="ឯកសារអត្ថបទពាក្យគន្លឹះ មួយជួរមួយពាក្យ "
                   "(ត្រូវការ --decoding-method modified_beam_search)")
    t.add_argument("--hotwords-score", type=float, default=3.0, help="3 = ស្រាល (លំនាំដើម), 6 = ខ្លាំង")
    t.add_argument("--provider", default="cpu", help="onnxruntime provider: cpu, cuda, coreml")
    t.add_argument("--segments", action="store_true", help="កាត់ប្រយោគពេលឈប់និយាយ ហើយបង្ហាញមួយជួរមួយប្រយោគ")
    t.add_argument("--words", action="store_true",
                   help="បង្ហាញម៉ោងចាប់ផ្តើម និងបញ្ចប់តាមពាក្យនីមួយៗ (ជាមួយ --json: បន្ថែមបញ្ជី words)")
    t.add_argument("--live", action="store_true", help="បង្ហាញអត្ថបទលោតឡើងបន្តិចម្តងៗពេលសំឡេងចូល")
    t.add_argument("--json", action="store_true", help="បញ្ចេញលទ្ធផលជា JSON មួយ object ក្នុងមួយឯកសារ")
    u = sub.add_parser("ui", help="បើកទំព័រ Web UI សម្រាប់សាកល្បងឯកសារ និងមីក្រូហ្វូន")
    usrc = u.add_mutually_exclusive_group()
    usrc.add_argument("--model", help="ថតឯកសារម៉ូដែលក្នុងម៉ាស៊ីន; លំនាំដើម: mrryoutchengdev/khmer-asr-small ពី Hugging Face Hub")
    usrc.add_argument("--hub", help="Hugging Face repo id ផ្សេងសម្រាប់ទាញយកម៉ូដែល")
    u.add_argument("--precision", choices=["fp32", "int8"], default="fp32",
                   help="fp32 (លំនាំដើម) ឬ int8 (តូចជាង និងលឿនជាង)")
    u.add_argument("--threads", type=int, default=2, help="ចំនួន CPU threads")
    u.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search",
                   help="វិធីសាស្ត្រស្វែងរកពាក្យ (decoding method)")
    u.add_argument("--blank-penalty", type=float, default=0.0,
                   help="0 = បិទ; 1.5 ជាមួយ modified_beam_search ជួយកាត់បន្ថយការបាត់អក្សរ")
    u.add_argument("--hotwords-file", default="", help="ឯកសារអត្ថបទពាក្យគន្លឹះ មួយជួរមួយពាក្យ "
                   "(ត្រូវការ --decoding-method modified_beam_search)")
    u.add_argument("--hotwords-score", type=float, default=3.0, help="3 = ស្រាល (លំនាំដើម), 6 = ខ្លាំង")
    u.add_argument("--provider", default="cpu", help="onnxruntime provider: cpu, cuda, coreml")
    u.add_argument("--host", default="127.0.0.1", help="ប្រើ 0.0.0.0 ដើម្បីចូលប្រើពីឧបករណ៍ផ្សេង")
    u.add_argument("--port", type=int, default=8790, help="លេខ port (លំនាំដើម: 8790)")
    u.add_argument("--no-browser", action="store_true", help="កុំបើក browser ដោយស្វ័យប្រវត្តិ")
    args = p.parse_args(argv)
    if args.command == "ui":
        args.segments = True   # កាត់ប្រយោគពេលឈប់និយាយដើម្បីឱ្យការថតវែងកាន់តែត្រឹមត្រូវ

    from .recognizer import KhmerASR, default_repo

    kwargs = dict(precision=args.precision, num_threads=args.threads, decoding_method=args.decoding_method,
                  blank_penalty=args.blank_penalty,
                  hotwords_file=args.hotwords_file, hotwords_score=args.hotwords_score,
                  provider=args.provider, endpointing=args.segments)
    try:
        asr = KhmerASR(args.model or args.hub, **kwargs)     # មិនបញ្ជាក់: ប្រើម៉ូដែលលំនាំដើមពី Hub
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"khmer-asr: {e}", file=sys.stderr)
        return 2

    if args.command == "ui":
        from pathlib import Path
        from .ui import serve
        try:
            serve(asr, host=args.host, port=args.port, open_browser=not args.no_browser,
                  model_name=f"{Path(args.model).name if args.model else (args.hub or default_repo())} · {args.precision}"
                             + (f" · blank penalty {args.blank_penalty:g}" if args.blank_penalty else ""))
        except ImportError as e:
            print(f"khmer-asr: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            pass
        return 0

    status = 0
    for f in args.files:
        try:
            if args.live and not args.json:
                for partial in asr.stream_file(f):
                    print(f"\r\033[K{partial}", end="", flush=True)
                print()
                continue
            r = asr.transcribe(f)
        except Exception as e:  # ឯកសារអានមិនបាន: រាយការណ៍ហើយបន្តទៅឯកសារបន្ទាប់
            print(f"khmer-asr: {f}: {e}", file=sys.stderr)
            status = 1
            continue
        if args.json:
            rtf_val = round(r.rtf, 4) if math.isfinite(r.rtf) else 0.0
            out = dict(file=f, text=r.text, duration=round(r.duration, 3), rtf=rtf_val,
                       segments=[dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text)
                                 for s in r.segments])
            if args.words:
                out["words"] = [dict(start=w.start, end=w.end, text=w.text) for w in r.words]
            print(json.dumps(out, ensure_ascii=False))
        elif args.words:
            print(f"# {f}")
            for w in r.words:
                print(f"[{w.start:7.2f} - {w.end:7.2f}] {w.text}")
        elif args.segments:
            print(f"# {f}")
            for s in r.segments:
                print(f"[{s.start:7.2f} - {s.end:7.2f}] {s.text}")
        else:
            print(f"{f}\t{r.text}" if len(args.files) > 1 else r.text)
    return status


if __name__ == "__main__":
    sys.exit(main())
