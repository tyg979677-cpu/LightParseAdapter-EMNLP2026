from __future__ import annotations

import argparse
import traceback
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/taslp/trankit_probe.txt"))
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "trankit")
    args = parser.parse_args()

    lines = []
    try:
        import trankit

        lines.append(f"trankit import: ok")
        lines.append(f"trankit version: {getattr(trankit, '__version__', 'unknown')}")
        pipeline = trankit.Pipeline("chinese", gpu=False, cache_dir=str(args.cache_dir))
        lines.append("pipeline load: ok")
        out = pipeline("我喜欢学习中文。")
        lines.append(f"sample output: {out}")
    except Exception as exc:
        lines.append(f"pipeline load/evaluation: failed")
        lines.append(f"error_type: {type(exc).__name__}")
        lines.append(f"error_message: {exc}")
        lines.append("traceback:")
        lines.append(traceback.format_exc())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
