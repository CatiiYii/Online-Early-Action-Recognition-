import argparse
import copy
import os
import sys
from collections import OrderedDict

import postprocess3 as pp3
import postprocess5 as pp5

# Metrics always come from postprocess5.evaluate (postprocess3 has no
# evaluate()), so AP/mAP/F1/2D-AP match postprocess5 regardless of which
# proposal pipeline (3 or 5) produced the segments.
EVAL = pp5

# IoU thresholds shown in the screenshot.
THRESHOLDS = [0.1, 0.3, 0.5, 0.7]

# Fixed optimized profile. Superset of both pipelines' knobs; each pipeline
# reads only the keys it needs (pp3 ignores output_confidence / rescue_*).
DEFAULT_PARAMS = dict(
    min_length=5,
    input_confidence=0.5,
    max_gap=20,
    island_length=60,
    island_adjacency_gap=80,
    island_confidence_margin=0.0,
    bridge_max_segments=2,
    bridge_span=70,
    bridge_adjacency_gap=30,
    bridge_confidence_margin=0.5,
    output_confidence=0.6,
    rescue_confidence=0.7,
    rescue_min_length=30,
)

# postprocess5 pipeline: 7 stages (incl. output-confidence filter + rescue).
STAGE_KEYS_5 = [
    "0 · Raw input",
    "1 · Initial filter",
    "2 · Merge adjacent",
    "3a · Absorb 1 island",
    "3b · Absorb 1-2 islands",
    "4a · Confidence filter",
    "4b · Rescue + final merge",
]

# postprocess3 pipeline: 5 stages (no confidence filter, no rescue, no final
# gap-merge -- ends right after absorb_interruption_runs).
STAGE_KEYS_3 = [
    "0 · Raw input",
    "1 · Initial filter",
    "2 · Merge adjacent",
    "3 · Absorb short islands",
    "4 · Bridge interruptions (final)",
]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def synthetic_data():
    """Small deterministic scenario where every step has a visible job."""
    grounds = [
        [5, 0, 500], [9, 200, 235], [2, 720, 810],
        [4, 820, 930], [1, 940, 1000],
    ]
    proposals = [
        [5, 0, 195, 0.90], [9, 200, 235, 0.78], [5, 238, 500, 0.88],
        [3, 600, 650, 0.32], [7, 700, 702, 0.80],
        [2, 400, 440, 0.55],
        [2, 720, 760, 0.70], [2, 775, 810, 0.72],
        [4, 820, 860, 0.85], [6, 863, 872, 0.50],
        [8, 875, 884, 0.52], [4, 887, 930, 0.86],
        [1, 940, 968, 0.83], [3, 970, 978, 0.55], [1, 980, 1000, 0.84],
    ]
    return proposals, grounds


def num_classes_of(proposals, grounds):
    labels = [int(p[0]) for p in proposals] + [int(g[0]) for g in grounds]
    return (max(labels) + 1) if labels else 1


# --------------------------------------------------------------------------- #
# Instrumented pipelines (each mirrors its module's apply_inference_safe_pipeline)
# --------------------------------------------------------------------------- #
def run_stages_5(proposals, params):
    p = params
    raw = [list(x) for x in proposals]
    input_filtered = [
        copy.deepcopy(x) for x in proposals
        if pp5.segment_length(x) >= p["min_length"]
        and float(x[3]) >= p["input_confidence"]
    ]
    baseline = pp5.legacy_merge_gap(input_filtered, p["max_gap"])
    island_grouped, isl_abs = pp5.refine_legacy_pipeline(
        baseline, max_gap=p["max_gap"], island_max_length=p["island_length"],
        adjacency_gap=p["island_adjacency_gap"],
        confidence_margin=p["island_confidence_margin"],
        max_span=None, confidence_mode="max", return_absorbed=True)
    bridge_grouped, br_abs = pp5.refine_grouped_pipeline(
        island_grouped, max_gap=p["max_gap"],
        max_middle_segments=p["bridge_max_segments"],
        interruption_max_span=p["bridge_span"],
        bridge_adjacency_gap=p["bridge_adjacency_gap"],
        bridge_confidence_margin=p["bridge_confidence_margin"],
        max_span=None, confidence_mode="max", return_absorbed=True)
    output_filtered = pp5.filter_output_confidence(bridge_grouped, p["output_confidence"])
    absorbed = pp5.unique_proposals([*isl_abs, *br_abs])
    final = pp5.restore_absorbed_proposals(
        output_filtered, absorbed,
        confidence_threshold=p["rescue_confidence"],
        min_length=p["rescue_min_length"], max_gap=p["max_gap"])
    return OrderedDict([
        (STAGE_KEYS_5[0], raw),
        (STAGE_KEYS_5[1], input_filtered),
        (STAGE_KEYS_5[2], baseline),
        (STAGE_KEYS_5[3], island_grouped),
        (STAGE_KEYS_5[4], bridge_grouped),
        (STAGE_KEYS_5[5], output_filtered),
        (STAGE_KEYS_5[6], final),
    ])


def run_stages_3(proposals, params):
    """Mirrors postprocess3.apply_inference_safe_pipeline exactly."""
    p = params
    raw = [list(x) for x in proposals]
    input_filtered = [
        copy.deepcopy(x) for x in proposals
        if pp3.segment_length(x) >= p["min_length"]
        and float(x[3]) >= p["input_confidence"]
    ]
    baseline = pp3.legacy_merge_gap(input_filtered, p["max_gap"])
    # absorb_short_islands: positional like apply_inference_safe_pipeline
    # (confidence_mode defaults to "weighted", max_span=None).
    island, _isl_abs = pp3.absorb_short_islands(
        baseline, p["island_length"], p["island_adjacency_gap"],
        p["island_confidence_margin"], return_absorbed=True)
    # absorb_interruption_runs: positional (confidence_mode defaults to "max").
    # No final gap-merge: bridge output is the final result.
    bridge, _br_abs = pp3.absorb_interruption_runs(
        island, p["bridge_max_segments"], p["bridge_span"],
        p["bridge_adjacency_gap"], p["bridge_confidence_margin"],
        return_absorbed=True)
    return OrderedDict([
        (STAGE_KEYS_3[0], raw),
        (STAGE_KEYS_3[1], input_filtered),
        (STAGE_KEYS_3[2], baseline),
        (STAGE_KEYS_3[3], island),
        (STAGE_KEYS_3[4], bridge),
    ])


def run_stages(proposals, params, pipeline):
    return run_stages_3(proposals, params) if pipeline == "3" \
        else run_stages_5(proposals, params)


def run_final(proposals, params, pipeline):
    stages = run_stages(proposals, params, pipeline)
    return next(reversed(stages.values()))


# --------------------------------------------------------------------------- #
# Detailed explanation of the two absorption steps + why the postprocess3 params
# --------------------------------------------------------------------------- #
ISLAND_MODE = "weighted"   # pp3.absorb_short_islands default confidence_mode
BRIDGE_MODE = "max"        # pp3.absorb_interruption_runs default confidence_mode

# Absolute values are the empirically-tuned inference-safe profile (see the
# grid-search in postprocess2 / tune_gap.csv). The "role" column states what
# each parameter gates; the relative ordering (island_gap=80 > bridge_gap=30,
# island_margin=0.0 < bridge_margin=0.5) is the meaningful part.
ISLAND_PARAMS = [
    ("island_length", "max island length; short middle = noise to swallow"),
    ("island_adjacency_gap", "max L-M and M-R gap; keep the trio contiguous"),
    ("island_confidence_margin", "swallow only if conf(M) <= conf(L,R)+margin"),
]
BRIDGE_PARAMS = [
    ("bridge_max_segments", "max interrupting segments to bridge over"),
    ("bridge_span", "max total length of the interrupting run"),
    ("bridge_adjacency_gap", "max gap within the chain (tighter than island)"),
    ("bridge_confidence_margin", "bridge only if max conf(mid) <= conf(L,R)+margin"),
]


def _segc(s):
    return f"c{int(s[0])}[{int(s[1])}:{int(s[2])}]"


def _segcf(s):
    return f"c{int(s[0])}[{int(s[1])}:{int(s[2])}]@{float(s[3]):.2f}"


def _ck(ok):
    return "✓" if ok else "✗"


def print_param_table(title, param_list, params):
    rows = [[k, str(params[k]), role] for k, role in param_list]
    print_table(title, ["param", "value", "role"], rows)


def explain_islands(baseline, p, limit):
    """Mirror pp3.absorb_short_islands; report each candidate triple as a
    table row. Returns the resulting data (identical to pp3)."""
    IL, IG = p["island_length"], p["island_adjacency_gap"]
    print_param_table(
        f"Step 3 · Absorb short islands  (mode={ISLAND_MODE}; pattern L|M|R, "
        f"class(L)=class(R)!=class(M))",
        ISLAND_PARAMS, p)

    headers = ["#", "L", "M (island)", "R",
               f"len<={IL}", f"lgap<={IG}", f"rgap<={IG}", "conf<=thr", "action"]
    rows = []
    idx = 0
    data = sorted(copy.deepcopy(baseline), key=lambda x: (x[1], x[2]))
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
            lg = pp3.temporal_gap(l, m)
            rg = pp3.temporal_gap(m, r)
            thr = pp3.aggregate_confidence([l, r], ISLAND_MODE) + p["island_confidence_margin"]
            lenm = pp3.segment_length(m)
            c_len = lenm <= IL
            c_lg = 0 <= lg <= IG
            c_rg = 0 <= rg <= IG
            c_conf = float(m[3]) <= thr
            candidate = (l[0] == r[0] and m[0] != l[0])
            can = candidate and c_len and c_lg and c_rg and c_conf
            if candidate and len(rows) < limit:
                idx += 1
                rows.append([
                    str(idx), _segc(l), _segcf(m), _segc(r),
                    f"{lenm}<={IL}{_ck(c_len)}",
                    f"{lg}<={IG}{_ck(c_lg)}",
                    f"{rg}<={IG}{_ck(c_rg)}",
                    f"{float(m[3]):.2f}<={thr:.2f}{_ck(c_conf)}",
                    "ABSORB" if can else "skip",
                ])
            if can:
                out.append([l[0], l[1], r[2], pp3.aggregate_confidence([l, r], ISLAND_MODE)])
                i += 3
                changed = True
            else:
                out.append(l)
                i += 1
        data = out
    if rows:
        print_table("  events:", headers, rows)
    else:
        print("\n  events: (no island candidates on this data)")
    return data


def explain_bridges(island_data, p, limit):
    """Mirror pp3.absorb_interruption_runs; report each candidate run as a
    table row. Returns the resulting data (identical to pp3)."""
    MS, SP, BG = p["bridge_max_segments"], p["bridge_span"], p["bridge_adjacency_gap"]
    print_param_table(
        f"Step 4 · Bridge interruptions  (mode={BRIDGE_MODE}; pattern L .. R, "
        f"class(L)=class(R))",
        BRIDGE_PARAMS, p)

    headers = ["#", "L", "middle", "R",
               f"#mid<={MS}", f"span<={SP}", f"gaps in[0,{BG}]", "maxc<=thr", "action"]
    rows = []
    idx = 0
    data = sorted(copy.deepcopy(island_data), key=lambda x: (x[1], x[2]))
    changed = True
    while changed and len(data) >= 3:
        changed = False
        out = []
        i = 0
        while i < len(data):
            left = data[i]
            chosen = None
            limit_j = min(len(data) - 1, i + MS + 1)
            for j in range(i + 2, limit_j + 1):
                right = data[j]
                if left[0] != right[0]:
                    continue
                middle = data[i + 1 : j]
                if any(s[0] == left[0] for s in middle):
                    continue
                chain = [left] + middle + [right]
                gaps = [pp3.temporal_gap(a, b) for a, b in zip(chain, chain[1:])]
                span = middle[-1][2] - middle[0][1] + 1
                thr = pp3.aggregate_confidence([left, right], BRIDGE_MODE) + p["bridge_confidence_margin"]
                max_mid = max(s[3] for s in middle)
                c_gap = all(0 <= g <= BG for g in gaps)
                c_span = span <= SP
                c_conf = max_mid <= thr
                ok = c_gap and c_span and c_conf
                if len(rows) < limit:
                    idx += 1
                    rows.append([
                        str(idx), _segc(left),
                        ",".join(_segcf(s) for s in middle), _segc(right),
                        f"{len(middle)}<={MS}✓",
                        f"{span}<={SP}{_ck(c_span)}",
                        f"{gaps}{_ck(c_gap)}",
                        f"{max_mid:.2f}<={thr:.2f}{_ck(c_conf)}",
                        "BRIDGE" if ok else "skip",
                    ])
                if ok:
                    chosen = j
                    break
            if chosen is None:
                out.append(left)
                i += 1
            else:
                right = data[chosen]
                out.append([left[0], left[1], right[2], pp3.aggregate_confidence([left, right], BRIDGE_MODE)])
                i = chosen + 1
                changed = True
        data = out
    if rows:
        print_table("  events:", headers, rows)
    else:
        print("\n  events: (no interruption candidates on this data)")
    return data


def explain_steps(proposals, params, limit):
    """Run input-filter + baseline-merge, then explain islands and bridges."""
    inp = [
        copy.deepcopy(x) for x in proposals
        if pp3.segment_length(x) >= params["min_length"]
        and float(x[3]) >= params["input_confidence"]
    ]
    baseline = pp3.legacy_merge_gap(inp, params["max_gap"])
    print(f"\n[input]  raw={len(proposals)} -> filtered={len(inp)} -> baseline={len(baseline)}")
    island = explain_islands(baseline, params, limit)
    bridge = explain_bridges(island, params, limit)
    print(f"\n[result]  islands -> {len(island)} segs,  bridges -> {len(bridge)} segs (final)")


# --------------------------------------------------------------------------- #
# Per-parameter sweep: vary ONE param over a range (others fixed at official),
# show metrics so the chosen official value can be justified.
# --------------------------------------------------------------------------- #
# Regular-step ranges, each including the official default (marked * in output).
SWEEP_GRID = {
    "min_length":               [1, 5, 10, 15, 20, 25, 30],
    "input_confidence":         [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "max_gap":                  [0, 5, 10, 15, 20, 25, 30],
    "island_length":            [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
    "island_adjacency_gap":     [10, 20, 30, 40, 50, 60, 70, 80],
    "island_confidence_margin": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "bridge_max_segments":      [1, 2, 3, 4, 5],
    "bridge_span":              [10, 20, 30, 40, 50, 60, 70, 80, 90],
    "bridge_adjacency_gap":     [5, 10, 15, 20, 25, 30, 35, 40],
    "bridge_confidence_margin": [0.0, 0.25, 0.5, 0.75, 1.0],
    "output_confidence":        [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # postprocess5 only
    "rescue_confidence":        [0.5, 0.6, 0.7, 0.8, 0.9],            # postprocess5 only
    "rescue_min_length":        [0, 10, 20, 30, 40, 50],              # postprocess5 only
}
SWEEP_ORDER = list(SWEEP_GRID.keys())
PP5_ONLY = {"output_confidence", "rescue_confidence", "rescue_min_length"}

# Group thresholds by the pipeline step that uses them (for --sweep-steps:
# one consolidated table per step).
STEP_GROUPS = [
    ("absorb_short_islands",
     ["island_length", "island_adjacency_gap", "island_confidence_margin"]),
    ("absorb_interruption_runs",
     ["bridge_max_segments", "bridge_span", "bridge_adjacency_gap",
      "bridge_confidence_margin"]),
]


def _is_official(v, official):
    try:
        return abs(float(v) - float(official)) < 1e-9
    except (TypeError, ValueError):
        return v == official


def sweep_param(proposals, grounds, num_classes, param, values, pipeline, brief=False):
    official = DEFAULT_PARAMS[param]
    if brief:
        headers = ["value", "#prop", "mAP@0.5", "mean_F1", "2D-AP"]
    else:
        headers = ["value", "#prop", "mAP@0.5", "mean_F1", "F1_per_threshold",
                   "APs_per_threshold", "mAPs_per_threshold", "2D-AP"]
    rows = []
    for v in values:
        params = dict(DEFAULT_PARAMS)
        params[param] = v
        final = run_final(proposals, params, pipeline)
        m = metrics_row(final, grounds, num_classes)
        label = f"{v}"
        if brief:
            rows.append([label, str(m["n"]), f"{m['map_05']:.3f}",
                         f"{m['mean_f1']:.3f}", f"{m['dense_ap']:.3f}"])
        else:
            rows.append([
                label, str(m["n"]), f"{m['map_05']:.3f}", f"{m['mean_f1']:.3f}",
                _fmt_list(m["f1_list"]), _fmt_list(m["ap_list"]),
                _fmt_list(m["map_list"]), f"{m['dense_ap']:.3f}",
            ])
    print_box_table(
        f"Sweep {param}  (others fixed at official = {official})",
        headers, rows)


def sweep_all(proposals, grounds, num_classes, pipeline, only=None, brief=False):
    print(f"\nPer-parameter sweep on postprocess{pipeline}  "
          f"(metrics via postprocess5.evaluate)  [IoU = {THRESHOLDS}]")
    for param in SWEEP_ORDER:
        if only is not None and param not in only:
            continue
        if pipeline == "3" and param in PP5_ONLY:
            continue
        sweep_param(proposals, grounds, num_classes, param,
                    SWEEP_GRID[param], pipeline, brief)


# Short labels for the "held-fixed" companion columns in --sweep-steps.
SHORT_LABEL = {
    "island_length": "len",
    "island_adjacency_gap": "gap",
    "island_confidence_margin": "mrg",
    "bridge_max_segments": "seg",
    "bridge_span": "span",
    "bridge_adjacency_gap": "gap",
    "bridge_confidence_margin": "mrg",
}


def sweep_step(proposals, grounds, num_classes, step_name, param_list, pipeline):
    """One consolidated view for a whole step: each threshold is its own block
    printed SIDE BY SIDE. The swept threshold is the 'value' column; the OTHER
    same-step thresholds are shown as constant columns (their official value)
    so it is explicit what is held fixed."""
    blocks = []
    for param in param_list:
        official = DEFAULT_PARAMS[param]
        others = [q for q in param_list if q != param]
        headers = (["value"] + [SHORT_LABEL[q] for q in others]
                   + ["#prop", "F1_per_threshold", "APs_per_threshold",
                      "mAPs_per_threshold", "2D-AP"])
        fixed_cells = [str(DEFAULT_PARAMS[q]) for q in others]
        rows = []
        for v in SWEEP_GRID[param]:
            params = dict(DEFAULT_PARAMS)
            params[param] = v
            final = run_final(proposals, params, pipeline)
            m = metrics_row(final, grounds, num_classes)
            label = f"{v}"
            rows.append([label] + fixed_cells
                        + [str(m["n"]), _fmt_list(m["f1_list"]),
                           _fmt_list(m["ap_list"]), _fmt_list(m["map_list"]),
                           f"{m['dense_ap']:.3f}"])
        caption = f"{param}  (fixed: " + ", ".join(
            f"{SHORT_LABEL[q]}={DEFAULT_PARAMS[q]}" for q in others) + ")"
        blocks.append((caption, headers, rows))
    print_side_by_side(
        f"Step · {step_name}  (each threshold swept; companions held at official)",
        blocks)


def sweep_steps(proposals, grounds, num_classes, pipeline):
    print(f"\nPer-step threshold sweep on postprocess{pipeline}  "
          f"(metrics via postprocess5.evaluate)  [IoU = {THRESHOLDS}]")
    for step_name, param_list in STEP_GROUPS:
        sweep_step(proposals, grounds, num_classes, step_name, param_list, pipeline)


# --------------------------------------------------------------------------- #
# Metrics (postprocess5.evaluate so numbers match the repo)
# --------------------------------------------------------------------------- #
def metrics_row(props, grounds, num_classes):
    res = EVAL.evaluate(props, grounds, THRESHOLDS, num_classes, compute_dense_ap=True)
    idx_05 = min(range(len(THRESHOLDS)), key=lambda i: abs(THRESHOLDS[i] - 0.5))
    mean_f1 = sum(res["f1"]) / len(res["f1"]) if res["f1"] else 0.0
    return dict(
        n=len(props),
        map_05=res["map"][idx_05],
        mean_f1=mean_f1,
        f1_list=res["f1"],
        ap_list=res["ap"],
        map_list=res["map"],
        dense_ap=res["dense_ap"],
    )


# --------------------------------------------------------------------------- #
# Pretty console table (screenshot style: header, dashed rule, rows)
# --------------------------------------------------------------------------- #
def _fmt_list(vals):
    return ", ".join(f"{v:.3f}" for v in vals)


def print_table(title, headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(f"\n{title}\n")
    print(line)
    print("-" * len(line))
    for row in rows:
        print(" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def print_box_table(title, headers, rows):
    """Render a table with box-drawing borders and a rule between every row."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _rule(left, mid, right):
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _row(cells):
        return "│ " + " │ ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " │"

    print(f"\n{title}\n")
    print(_rule("┌", "┬", "┐"))
    print(_row(headers))
    print(_rule("├", "┼", "┤"))
    for idx, row in enumerate(rows):
        print(_row(row))
        if idx != len(rows) - 1:
            print(_rule("├", "┼", "┤"))
    print(_rule("└", "┴", "┘"))


def box_table_lines(caption, headers, rows):
    """Build a box-drawing table as a list of equal-width lines (with a caption
    line on top), so several tables can be printed side by side."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _rule(left, mid, right):
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _row(cells):
        return "│ " + " │ ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " │"

    lines = [_rule("┌", "┬", "┐"), _row(headers), _rule("├", "┼", "┤")]
    for idx, row in enumerate(rows):
        lines.append(_row(row))
        if idx != len(rows) - 1:
            lines.append(_rule("├", "┼", "┤"))
    lines.append(_rule("└", "┴", "┘"))
    width = len(lines[0])
    return [caption.ljust(width)] + lines, width


def print_side_by_side(title, blocks, gap="   "):
    """Print several (caption, headers, rows) tables horizontally aligned."""
    rendered = [box_table_lines(cap, hdr, rows) for cap, hdr, rows in blocks]
    height = max(len(lines) for lines, _ in rendered)
    for lines, width in rendered:
        lines.extend([" " * width] * (height - len(lines)))
    print(f"\n{title}\n")
    for i in range(height):
        print(gap.join(lines[i] for lines, _ in rendered))


def table_a_per_step(stages, grounds, num_classes):
    headers = ["Step", "#prop", "mAP@0.5", "mean_F1",
               "F1_per_threshold", "APs_per_threshold",
               "mAPs_per_threshold", "2D-AP"]
    rows = []
    for name, props in stages.items():
        m = metrics_row(props, grounds, num_classes)
        rows.append([
            name, str(m["n"]), f"{m['map_05']:.3f}", f"{m['mean_f1']:.3f}",
            _fmt_list(m["f1_list"]), _fmt_list(m["ap_list"]),
            _fmt_list(m["map_list"]), f"{m['dense_ap']:.3f}",
        ])
    print_table(
        f"Per-step metrics (optimized pipeline)  [IoU = {THRESHOLDS}]:",
        headers, rows)


def table_b_per_config(proposals, grounds, num_classes,
                       min_lengths, confs, max_gaps, top_k, pipeline):
    headers = ["Rank", "min_len", "conf", "max_gap", "#prop", "mAP@0.5",
               "mean_F1", "F1_per_threshold", "APs_per_threshold",
               "mAPs_per_threshold", "2D-AP"]
    configs = []
    for ml in min_lengths:
        for cf in confs:
            for mg in max_gaps:
                params = dict(DEFAULT_PARAMS)
                params.update(min_length=ml, input_confidence=cf, max_gap=mg)
                final = run_final(proposals, params, pipeline)
                m = metrics_row(final, grounds, num_classes)
                configs.append((ml, cf, mg, m))
    # rank by mAP@0.5 (desc), like the screenshot
    configs.sort(key=lambda t: t[3]["map_05"], reverse=True)
    rows = []
    for rank, (ml, cf, mg, m) in enumerate(configs[:top_k], start=1):
        rows.append([
            str(rank), str(ml), f"{cf:.2f}", str(mg), str(m["n"]),
            f"{m['map_05']:.3f}", f"{m['mean_f1']:.3f}",
            _fmt_list(m["f1_list"]), _fmt_list(m["ap_list"]),
            _fmt_list(m["map_list"]), f"{m['dense_ap']:.3f}",
        ])
    print_table("Top configurations ranked by mAP @ IoU=0.5:", headers, rows)


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #
def parse_int_list(text):
    """'1-15' -> [1..15]; '5,7,9' -> [5,7,9]; '20' -> [20]."""
    out = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif chunk:
            out.append(int(chunk))
    return out


def parse_float_list(text):
    return [float(c.strip()) for c in str(text).split(",") if c.strip()]


# --------------------------------------------------------------------------- #
# Output saving: mirror everything printed to stdout into a .txt file as well.
# --------------------------------------------------------------------------- #
class _Tee:
    """Write to several streams at once (e.g. console + file)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _default_save_path(args):
    """Auto filename from the data file + which mode is running."""
    base = os.path.splitext(os.path.basename(args.data))[0] if args.data else "demo"
    if args.sweep_steps:
        mode = "sweep_steps"
    elif args.sweep:
        mode = "sweep"
        if args.sweep_param:
            mode += "_" + args.sweep_param.replace(",", "-")
    elif args.explain:
        mode = "explain"
    else:
        mode = "per_step"
    return f"{base}_pp{args.pipeline}_{mode}.txt"


def _run(args):
    """Original program body: loads data and prints the requested tables."""
    if args.data:
        proposals, grounds = pp5.read_eval_file(args.data)
    else:
        proposals, grounds = synthetic_data()
        print("[demo] dùng dữ liệu tổng hợp — chạy với --data eval.txt để có số thật.")
    nc = num_classes_of(proposals, grounds)

    print(f"\nPipeline: postprocess{args.pipeline}  "
          f"(metrics via postprocess5.evaluate)")

    # profile header line (so the per-step table's context is explicit)
    pr = DEFAULT_PARAMS
    print(f"Fixed profile: min_len={pr['min_length']}, conf={pr['input_confidence']}, "
          f"max_gap={pr['max_gap']}, island_len={pr['island_length']}, "
          f"island_gap={pr['island_adjacency_gap']}, margin={pr['island_confidence_margin']}, "
          f"bridge_seg={pr['bridge_max_segments']}, bridge_span={pr['bridge_span']}, "
          f"bridge_gap={pr['bridge_adjacency_gap']}, bridge_margin={pr['bridge_confidence_margin']}"
          + ("" if args.pipeline == "3" else
             f", out_conf={pr['output_confidence']}, rescue_conf={pr['rescue_confidence']}, "
             f"rescue_min_len={pr['rescue_min_length']}"))

    if args.sweep_steps:
        sweep_steps(proposals, grounds, nc, args.pipeline)
        return

    if args.sweep:
        only = ({s.strip() for s in args.sweep_param.split(",")}
                if args.sweep_param else None)
        sweep_all(proposals, grounds, nc, args.pipeline, only, args.sweep_brief)
        return

    if args.explain:
        explain_steps(proposals, DEFAULT_PARAMS, args.explain_limit)

    stages = run_stages(proposals, DEFAULT_PARAMS, args.pipeline)
    table_a_per_step(stages, grounds, nc)

    if not args.explain and not args.no_config_table:
        table_b_per_config(
            proposals, grounds, nc,
            parse_int_list(args.min_lengths),
            parse_float_list(args.confs),
            parse_int_list(args.max_gaps),
            args.top_k, args.pipeline)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None,
                    help="eval file with proposals:/grounds: blocks")
    ap.add_argument("--pipeline", choices=["3", "5"], default="5",
                    help="which postprocess pipeline to visualize (default 5)")
    ap.add_argument("--min-lengths", default="1-15")
    ap.add_argument("--confs", default="0.5")
    ap.add_argument("--max-gaps", default="20")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--no-config-table", action="store_true",
                    help="print only the per-step table")
    ap.add_argument("--explain", action="store_true",
                    help="giải thích chi tiết bước absorb islands & bridge "
                         "interruptions (sự kiện NUỐT/CẦU + lý do từng tham số)")
    ap.add_argument("--explain-limit", type=int, default=20,
                    help="số sự kiện tối đa in ra mỗi bước khi --explain")
    ap.add_argument("--sweep", action="store_true",
                    help="per-parameter sweep: vary each postprocess param over "
                         "a range (others fixed at official) and show metrics to "
                         "justify the chosen official values")
    ap.add_argument("--sweep-param", default=None,
                    help="comma list of params to sweep (default: all applicable)")
    ap.add_argument("--sweep-brief", action="store_true",
                    help="sweep tables with only value/#prop/mAP@0.5/mean_F1/2D-AP")
    ap.add_argument("--sweep-steps", action="store_true",
                    help="one consolidated table per step (absorb_short_islands, "
                         "absorb_interruption_runs) sweeping all its thresholds")
    ap.add_argument("--save", nargs="?", const="__auto__", default=None,
                    metavar="PATH",
                    help="lưu toàn bộ output ra file .txt. Dùng '--save' để tự đặt "
                         "tên theo --data và chế độ, hoặc '--save path.txt' để chỉ "
                         "định đường dẫn. Không có cờ này thì chỉ in ra màn hình.")
    args = ap.parse_args()

    orig_stdout = sys.stdout
    save_fh = None
    save_path = None
    if args.save is not None:
        save_path = _default_save_path(args) if args.save == "__auto__" else args.save
        save_fh = open(save_path, "w", encoding="utf-8")
        sys.stdout = _Tee(orig_stdout, save_fh)

    try:
        _run(args)
    finally:
        if save_fh is not None:
            sys.stdout = orig_stdout
            save_fh.close()
            print(f"\n[saved]: {save_path}")


if __name__ == "__main__":
    main()
