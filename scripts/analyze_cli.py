"""Command-line tool to analyze one palm photo and save annotated image + JSON report."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from palm_core.pipeline.analyzer import PalmAnalyzer
from palm_core.pipeline.types import UserProfile


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a palm image with AIHand v2.")
    parser.add_argument("image", type=Path, help="Input palm image path")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/cli_out"))
    parser.add_argument("--age", type=int, default=None, help="Optional user age (10-99)")
    parser.add_argument(
        "--gender",
        type=str,
        default="unspecified",
        choices=["male", "female", "unspecified"],
        help="Optional gender",
    )
    parser.add_argument("--offline", action="store_true", help="Disable DeepSeek API calls")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    profile = UserProfile(age=args.age, gender=args.gender)  # type: ignore[arg-type]
    analyzer = PalmAnalyzer(
        enable_deepseek_classifier=not args.offline,
        enable_deepseek_interpreter=not args.offline,
    )
    try:
        art = analyzer.analyze_file(args.image, user_profile=profile)
    finally:
        analyzer.close()

    stem = args.image.stem
    cv2.imwrite(str(args.out_dir / f"{stem}_classified.jpg"), art.classified_original_bgr)
    cv2.imwrite(str(args.out_dir / f"{stem}_roi_classified.jpg"), art.classified_roi_bgr)
    cv2.imwrite(str(args.out_dir / f"{stem}_topology.jpg"), art.candidate_overlay_bgr)
    report_path = args.out_dir / f"{stem}_report.json"
    report_path.write_text(art.response.model_dump_json(indent=2), encoding="utf-8")

    r = art.response
    print(f"Headline: {r.interpretation.headline}")
    print(f"Classifier: {r.classifier_backend} | Interpreter: {r.interpretation.generated_by}")
    print(f"Total time: {r.timing_ms.get('total_ms')} ms")
    print(f"Saved outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
