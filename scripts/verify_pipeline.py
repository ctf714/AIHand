"""Visual verification script for Stage 2 + Stage 3 (Topology Cutting) + DeepSeek Classification.

Runs the full PalmAnalyzer on real_palm_01.jpg plus held-out PLSU test images,
saving a 4-panel visual diagnostic strip for every sample:
  [1. Aligned ROI | 2. Seg Prob Heatmap | 3. Topology Numbered Segments | 4. DeepSeek Classified Main Lines]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from palm_core.config.settings import PROJECT_ROOT
from palm_core.pipeline.analyzer import PalmAnalyzer


def build_diagnostic_strip(artifacts, title: str) -> np.ndarray:
    sz = (360, 360)
    roi = cv2.resize(artifacts.alignment.roi_bgr, sz)
    heat = cv2.applyColorMap(
        (np.clip(artifacts.prob_map, 0.0, 1.0) * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    heat = cv2.resize(heat, sz)
    cand = cv2.resize(artifacts.candidate_overlay_bgr, sz)
    clf = cv2.resize(artifacts.classified_roi_bgr, sz)

    labels = [
        f"{title} | ROI",
        "Seg Prob",
        f"Topology ({len(artifacts.topology.segments)} segs)",
        f"Classified ({artifacts.response.classifier_backend})",
    ]
    panels = []
    for panel, text in zip((roi, heat, cand, clf), labels):
        p = panel.copy()
        cv2.rectangle(p, (0, 0), (sz[0], 26), (15, 20, 30), -1)
        cv2.putText(p, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        panels.append(p)
    return np.hstack(panels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify topology + DeepSeek main-line classification visually.")
    parser.add_argument("--plsu-count", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "debug" / "verify_e2e")
    parser.add_argument("--no-deepseek-interp", action="store_true", help="Skip LLM prose polish during batch verify")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = PalmAnalyzer(
        enable_deepseek_classifier=True,
        enable_deepseek_interpreter=not args.no_deepseek_interp,
    )

    sample_paths: list[tuple[str, Path]] = []
    real_sample = PROJECT_ROOT / "data" / "samples" / "real_palm_01.jpg"
    if real_sample.exists():
        sample_paths.append(("real_palm_01", real_sample))

    splits_file = PROJECT_ROOT / "data" / "processed" / "plsu_roi" / "splits.json"
    if splits_file.exists():
        splits = json.loads(splits_file.read_text(encoding="utf-8"))
        test_stems = splits.get("test", [])[: args.plsu_count]
        for stem in test_stems:
            p = PROJECT_ROOT / "data" / "raw" / "plsu" / "img" / f"{stem}.jpg"
            if p.exists():
                sample_paths.append((stem, p))

    strips = []
    summary = []
    try:
        for name, path in sample_paths:
            print(f"\n=== Verifying: {name} ({path.name}) ===", flush=True)
            art = analyzer.analyze_file(path)
            strip = build_diagnostic_strip(art, name)
            strips.append(strip)
            cv2.imwrite(str(args.out_dir / f"{name}_strip.jpg"), strip)
            cv2.imwrite(str(args.out_dir / f"{name}_orig_classified.jpg"), art.classified_original_bgr)

            r = art.response
            line_brief = {
                k: {
                    "detected": v.detected,
                    "seg_ids": v.segment_ids,
                    "conf": v.confidence,
                    "len": v.features.norm_length if v.features else None,
                    "end_zone": v.features.end_zone if v.features else None,
                    "reason": v.reason,
                }
                for k, v in r.lines.items()
            }
            rec = {
                "sample": name,
                "handedness": r.hand_shape.handedness,
                "candidate_segments": len(art.topology.segments),
                "junctions": len(art.topology.junction_points),
                "backend": r.classifier_backend,
                "timing_ms": r.timing_ms,
                "lines": line_brief,
                "headline": r.interpretation.headline,
            }
            summary.append(rec)
            print(json.dumps(rec, indent=2, ensure_ascii=False), flush=True)
    finally:
        analyzer.close()

    if strips:
        grid = np.vstack(strips)
        cv2.imwrite(str(args.out_dir / "verify_all_strips.jpg"), grid)
    (args.out_dir / "verify_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved visual verification strips to: {args.out_dir}")


if __name__ == "__main__":
    main()
