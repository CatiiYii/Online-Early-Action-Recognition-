import argparse
import ast
import bisect
import copy
import csv
import json
import re
from itertools import product

DEFAULT_IOU_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)


def read_eval_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read()

    proposals = _read_named_list(content, "proposals")
    grounds = _read_named_list(content, "grounds")

    return _normalize_proposals(proposals), _normalize_grounds(grounds)


def _read_named_list(content, name):
    match = re.search(
        rf"{re.escape(name)}:\s*(\[\[.*?\]\])",
        content,
        re.DOTALL,
    )
    if match is None:
        return []

    text = match.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _normalize_proposals(proposals):
    normalized = []
    for proposal in proposals:
        if len(proposal) < 4:
            continue
        label, start, end, confidence = proposal[:4]
        start = int(start)
        end = int(end)
        if end < start:
            continue
        normalized.append([int(label), start, end, float(confidence)])
    return sorted(normalized, key=lambda item: (item[1], item[2]))


def _normalize_grounds(grounds):
    normalized = []
    for ground in grounds:
        if len(ground) < 3:
            continue
        label, start, end = ground[:3]
        start = int(start)
        end = int(end)
        if end < start:
            continue
        normalized.append([int(label), start, end])
    return sorted(normalized, key=lambda item: (item[1], item[2]))


def segment_length(segment):
    return int(segment[2]) - int(segment[1]) + 1


def temporal_gap(left, right):
    return int(right[1]) - int(left[2]) - 1


def weighted_confidence(segments):
    total_length = sum(segment_length(s) for s in segments)
    if total_length <= 0:
        return max(float(s[3]) for s in segments)

    return sum(float(s[3]) * segment_length(s) for s in segments) / total_length


def aggregate_confidence(segments, mode="weighted"):
    if mode == "max":
        return max(float(s[3]) for s in segments)
    return weighted_confidence(segments)


def merge_same_class(proposals, max_gap, max_span=None):
    if not proposals:
        return []

    ordered = sorted(copy.deepcopy(proposals), key=lambda x: (x[1], x[2]))
    merged = []
    cur = ordered[0]

    for nxt in ordered[1:]:
        gap = temporal_gap(cur, nxt)
        span_ok = max_span is None or (nxt[2] - cur[1] + 1) <= max_span

        if cur[0] == nxt[0] and 0 <= gap <= max_gap and span_ok:
            cur[2] = max(cur[2], nxt[2])
            cur[3] = weighted_confidence([cur, nxt])
        else:
            merged.append(cur)
            cur = nxt

    merged.append(cur)
    return merged


def absorb_short_islands(
    proposals,
    island_max_length,
    adjacency_gap,
    confidence_margin,
    max_span=None,
    confidence_mode="weighted",
    return_absorbed=False,
):
    if not proposals:
        return ([], []) if return_absorbed else []

    data = sorted(copy.deepcopy(proposals), key=lambda x: (x[1], x[2]))
    absorbed = []
    changed = True

    while changed and len(data) >= 3:
        changed = False
        out = []
        i = 0

        while i < len(data):
            if i + 2 >= len(data):
                out.extend(data[i:])
                break

            l, m, r = data[i], data[i + 1], data[i + 2]

            lg = temporal_gap(l, m)
            rg = temporal_gap(m, r)

            ok_span = max_span is None or (r[2] - l[1] + 1) <= max_span

            can = (
                l[0] == r[0]
                and m[0] != l[0]
                and segment_length(m) <= island_max_length
                and 0 <= lg <= adjacency_gap
                and 0 <= rg <= adjacency_gap
                and float(m[3]) <= aggregate_confidence([l, r], confidence_mode) + confidence_margin
                and ok_span
            )

            if can:
                absorbed.append(copy.deepcopy(m))
                out.append([l[0], l[1], r[2], aggregate_confidence([l, r], confidence_mode)])
                i += 3
                changed = True
            else:
                out.append(l)
                i += 1

        data = out

    return (data, absorbed) if return_absorbed else data


def absorb_interruption_runs(
    proposals,
    max_middle_segments,
    interruption_max_span,
    adjacency_gap,
    confidence_margin,
    max_span=None,
    confidence_mode="max",
    return_absorbed=False,
):
    if not proposals:
        return ([], []) if return_absorbed else []

    data = sorted(copy.deepcopy(proposals), key=lambda x: (x[1], x[2]))
    absorbed = []
    changed = True

    while changed and len(data) >= 3:
        changed = False
        out = []
        i = 0

        while i < len(data):
            left = data[i]
            chosen = None
            limit = min(len(data) - 1, i + max_middle_segments + 1)

            for j in range(i + 2, limit + 1):
                right = data[j]

                if left[0] != right[0]:
                    continue

                middle = data[i + 1 : j]
                if any(s[0] == left[0] for s in middle):
                    continue

                chain = [left] + middle + [right]
                if any(temporal_gap(a, b) < 0 or temporal_gap(a, b) > adjacency_gap for a, b in zip(chain, chain[1:])):
                    continue

                span = middle[-1][2] - middle[0][1] + 1
                if span > interruption_max_span:
                    continue

                if max(s[3] for s in middle) > aggregate_confidence([left, right], confidence_mode) + confidence_margin:
                    continue

                if max_span is not None and (right[2] - left[1] + 1) > max_span:
                    continue

                chosen = j
                break

            if chosen is None:
                out.append(left)
                i += 1
            else:
                right = data[chosen]
                absorbed.extend(copy.deepcopy(data[i + 1 : chosen]))
                out.append([left[0], left[1], right[2], aggregate_confidence([left, right], confidence_mode)])
                i = chosen + 1
                changed = True

        data = out

    return (data, absorbed) if return_absorbed else data


def unique_proposals(proposals):
    seen = set()
    out = []
    for p in sorted(proposals, key=lambda x: (x[1], x[2], x[0])):
        k = (p[0], p[1], p[2])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def legacy_merge_gap(proposals, max_gap):
    if not proposals:
        return []

    ordered = sorted(copy.deepcopy(proposals), key=lambda x: x[1])
    cur = ordered[0]
    out = []

    for nxt in ordered[1:]:
        gap = nxt[1] - cur[2]
        if cur[0] == nxt[0] and gap <= max_gap:
            cur[2] = max(cur[2], nxt[2])
            cur[3] = max(cur[3], nxt[3])
        else:
            out.append(cur)
            cur = nxt

    out.append(cur)
    return out


def apply_inference_safe_pipeline(
    proposals,
    min_length=5,
    input_confidence=0.5,
    max_gap=20,
    island_length=60,
    island_adjacency_gap=40,
    island_confidence_margin=0.0,
    bridge_max_segments=2,
    bridge_span=70,
    bridge_adjacency_gap=30,
    bridge_confidence_margin=0.5,
):
    # Pipeline (exactly 4 steps, in order):
    #   1) Input filter   2) Baseline gap-merge
    #   3) Absorb short islands   4) Bridge interruptions  -> final
    input_filtered = [
        p for p in proposals
        if segment_length(p) >= min_length and float(p[3]) >= input_confidence
    ]

    # Confidence aggregation is UNIFORM = "max" across every merge step
    # (NMS convention: when fusing same-class pieces of one action, keep the
    # strongest evidence). legacy_merge_gap already uses max.
    baseline = legacy_merge_gap(input_filtered, max_gap)

    island, island_abs = absorb_short_islands(
        baseline,
        island_length,
        island_adjacency_gap,
        island_confidence_margin,
        confidence_mode="max",
        return_absorbed=True,
    )

    bridge, bridge_abs = absorb_interruption_runs(
        island,
        bridge_max_segments,
        bridge_span,
        bridge_adjacency_gap,
        bridge_confidence_margin,
        confidence_mode="max",
        return_absorbed=True,
    )

    # bridge is the final result (no confidence filter, no rescue, no final
    # gap-merge). `absorbed` is kept as a diagnostic count only.
    absorbed = unique_proposals(island_abs + bridge_abs)
    final = bridge

    return final, {
        "raw": len(proposals),
        "input_filtered": len(input_filtered),
        "baseline": len(baseline),
        "island": len(island),
        "bridge": len(bridge),
        "final": len(final),
        "absorbed": len(absorbed),
    }


def print_metrics(proposals, grounds, thresholds, num_classes):
    """Print AP / mAP / F1 + confusion matrix per IoU threshold, in the same
    format as postprocess2/5. Metrics are computed with postprocess5.evaluate
    so the numbers match postprocess5 exactly (this module has no evaluate())."""
    try:
        import postprocess5 as pp5
    except Exception as exc:  # pragma: no cover
        print(f"[metrics skipped] could not import postprocess5: {exc}")
        return

    res = pp5.evaluate(proposals, grounds, list(thresholds), num_classes,
                       compute_dense_ap=True)

    print("\n=== AP / mAP / F1 summary by IoU threshold ===")
    print(f"2D-AP: {res['dense_ap']:.3f}")
    for th, apv, map_a, f1v, (tp, fp, fn) in zip(
        thresholds, res["ap"], res["map"], res["f1"], res["confusion"]
    ):
        print(f"Threshold {th:.2f}:")
        print(f"\tAP Score:      {apv:.3f}")
        print(f"\tmAP_action:    {map_a:.3f}")
        print(f"\tF1 Score:      {f1v:.3f}")
        print("\tConfusion matrix:")
        print(f"\t\t[{tp:>6}  {fn:>6}]")
        print(f"\t\t[{fp:>6}  {0:>6}]\n")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the inference-safe proposal pipeline on an eval file, "
                    "print per-stage diagnostics and AP/mAP/F1 + confusion "
                    "matrix (metrics computed via postprocess5.evaluate)."
    )
    parser.add_argument("eval_file",
                        help="eval file containing proposals:/grounds: blocks")
    parser.add_argument("--num-classes", type=int, default=52,
                        help="number of action classes for mAP_action")
    parser.add_argument("--no-metrics", action="store_true",
                        help="only print per-stage counts, skip AP/mAP/F1")
    parser.add_argument("--min-length", type=int, default=5)
    parser.add_argument("--input-confidence", type=float, default=0.5)
    parser.add_argument("--max-gap", type=int, default=20)
    parser.add_argument("--island-length", type=int, default=60)
    parser.add_argument("--island-adjacency-gap", type=int, default=40)
    parser.add_argument("--island-confidence-margin", type=float, default=0.0)
    parser.add_argument("--bridge-max-segments", type=int, default=2)
    parser.add_argument("--bridge-span", type=int, default=70)
    parser.add_argument("--bridge-adjacency-gap", type=int, default=30)
    parser.add_argument("--bridge-confidence-margin", type=float, default=0.5)
    parser.add_argument("--output", default=None,
                        help="optional path to save the final proposals as a "
                             "'proposals: [[...]]' / 'grounds: [[...]]' block "
                             "(reusable by postprocess5.py / print_step_tables.py)")
    return parser


def main():
    args = build_parser().parse_args()

    proposals, grounds = read_eval_file(args.eval_file)
    print(f"Loaded proposals={len(proposals)}, grounds={len(grounds)}")

    final, diagnostics = apply_inference_safe_pipeline(
        proposals,
        min_length=args.min_length,
        input_confidence=args.input_confidence,
        max_gap=args.max_gap,
        island_length=args.island_length,
        island_adjacency_gap=args.island_adjacency_gap,
        island_confidence_margin=args.island_confidence_margin,
        bridge_max_segments=args.bridge_max_segments,
        bridge_span=args.bridge_span,
        bridge_adjacency_gap=args.bridge_adjacency_gap,
        bridge_confidence_margin=args.bridge_confidence_margin,
    )

    print("Per-stage counts: "
          + ", ".join(f"{name}={count}" for name, count in diagnostics.items()))
    print(f"Final segments: {len(final)}")

    if not args.no_metrics:
        print_metrics(final, grounds, DEFAULT_IOU_THRESHOLDS, args.num_classes)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write("proposals: " + json.dumps(final) + "\n")
            handle.write("grounds: " + json.dumps(grounds) + "\n")
        print(f"Saved final proposals + grounds to {args.output}")


if __name__ == "__main__":
    main()