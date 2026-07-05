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
        normalized.append(
            [int(label), start, end, float(confidence)]
        )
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
    total_length = sum(segment_length(segment) for segment in segments)
    if total_length <= 0:
        return max(float(segment[3]) for segment in segments)

    return sum(
        float(segment[3]) * segment_length(segment)
        for segment in segments
    ) / total_length


def aggregate_confidence(segments, mode="weighted"):
    if mode == "max":
        return max(float(segment[3]) for segment in segments)
    if mode == "weighted":
        return weighted_confidence(segments)
    raise ValueError(
        "confidence mode must be either 'weighted' or 'max'"
    )


def merge_same_class(
    proposals,
    max_gap,
    max_span=None,
):
    if not proposals:
        return []

    ordered = sorted(
        copy.deepcopy(proposals),
        key=lambda item: (item[1], item[2]),
    )
    merged = []
    current = ordered[0]

    for following in ordered[1:]:
        gap = temporal_gap(current, following)
        proposed_span = int(following[2]) - int(current[1]) + 1
        span_allowed = max_span is None or proposed_span <= max_span

        if (
            int(current[0]) == int(following[0])
            and 0 <= gap <= max_gap
            and span_allowed
        ):
            confidence = weighted_confidence([current, following])
            current[2] = max(int(current[2]), int(following[2]))
            current[3] = confidence
        else:
            merged.append(current)
            current = following

    merged.append(current)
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
    if not proposals or island_max_length is None:
        output = copy.deepcopy(proposals)
        return (output, []) if return_absorbed else output

    data = sorted(
        copy.deepcopy(proposals),
        key=lambda item: (item[1], item[2]),
    )
    absorbed = []
    changed = True

    while changed and len(data) >= 3:
        changed = False
        result = []
        index = 0

        while index < len(data):
            if index + 2 >= len(data):
                result.extend(data[index:])
                break

            left = data[index]
            island = data[index + 1]
            right = data[index + 2]

            left_gap = temporal_gap(left, island)
            right_gap = temporal_gap(island, right)
            surrounding_confidence = aggregate_confidence(
                [left, right],
                mode=confidence_mode,
            )
            proposed_span = int(right[2]) - int(left[1]) + 1
            span_allowed = (
                max_span is None or proposed_span <= max_span
            )

            can_absorb = (
                int(left[0]) == int(right[0])
                and int(island[0]) != int(left[0])
                and segment_length(island) <= island_max_length
                and 0 <= left_gap <= adjacency_gap
                and 0 <= right_gap <= adjacency_gap
                and float(island[3])
                <= surrounding_confidence + confidence_margin
                and span_allowed
            )

            if can_absorb:
                absorbed.append(copy.deepcopy(island))
                merged = [
                    int(left[0]),
                    int(left[1]),
                    int(right[2]),
                    surrounding_confidence,
                ]
                result.append(merged)
                index += 3
                changed = True
            else:
                result.append(left)
                index += 1

        data = result

    if return_absorbed:
        return data, unique_proposals(absorbed)
    return data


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
    if (
        not proposals
        or max_middle_segments is None
        or max_middle_segments < 1
        or interruption_max_span is None
    ):
        output = copy.deepcopy(proposals)
        return (output, []) if return_absorbed else output

    data = sorted(
        copy.deepcopy(proposals),
        key=lambda item: (item[1], item[2]),
    )
    absorbed = []
    changed = True

    while changed and len(data) >= 3:
        changed = False
        result = []
        index = 0

        while index < len(data):
            left = data[index]
            chosen_right = None
            last_right = min(
                len(data) - 1,
                index + max_middle_segments + 1,
            )

            for right_index in range(index + 2, last_right + 1):
                right = data[right_index]
                if int(left[0]) != int(right[0]):
                    continue

                middle = data[index + 1:right_index]
                if any(
                    int(segment[0]) == int(left[0])
                    for segment in middle
                ):
                    continue

                chain = [left, *middle, right]
                if any(
                    not 0 <= temporal_gap(first, second) <= adjacency_gap
                    for first, second in zip(chain, chain[1:])
                ):
                    continue

                interruption_span = (
                    int(middle[-1][2]) - int(middle[0][1]) + 1
                )
                if interruption_span > interruption_max_span:
                    continue

                surrounding_confidence = aggregate_confidence(
                    [left, right],
                    mode=confidence_mode,
                )
                if (
                    max(float(segment[3]) for segment in middle)
                    > surrounding_confidence + confidence_margin
                ):
                    continue

                proposed_span = int(right[2]) - int(left[1]) + 1
                if max_span is not None and proposed_span > max_span:
                    continue

                chosen_right = right_index
                break

            if chosen_right is None:
                result.append(left)
                index += 1
                continue

            right = data[chosen_right]
            absorbed.extend(
                copy.deepcopy(data[index + 1:chosen_right])
            )
            result.append(
                [
                    int(left[0]),
                    int(left[1]),
                    int(right[2]),
                    aggregate_confidence(
                        [left, right],
                        mode=confidence_mode,
                    ),
                ]
            )
            index = chosen_right + 1
            changed = True

        data = result

    if return_absorbed:
        return data, unique_proposals(absorbed)
    return data


def unique_proposals(proposals):
    seen = set()
    output = []
    for proposal in sorted(
        copy.deepcopy(proposals),
        key=lambda item: (item[1], item[2], item[0]),
    ):
        key = (
            int(proposal[0]),
            int(proposal[1]),
            int(proposal[2]),
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(proposal)
    return output


def suppress_overlapping_duplicates(
    proposals,
    overlap_threshold=0.8,
):
    if overlap_threshold > 1.0:
        return copy.deepcopy(proposals)

    kept_by_class = {}
    starts_by_class = {}
    ranked = sorted(
        copy.deepcopy(proposals),
        key=lambda item: float(item[3]),
        reverse=True,
    )

    for proposal in ranked:
        label = int(proposal[0])
        kept = kept_by_class.setdefault(label, [])
        starts = starts_by_class.setdefault(label, [])
        insert_at = bisect.bisect_left(starts, int(proposal[1]))

        duplicate = False
        left = insert_at - 1
        while left >= 0 and int(kept[left][2]) >= int(proposal[1]):
            if temporal_iou(proposal, kept[left]) >= overlap_threshold:
                duplicate = True
                break
            left -= 1

        right = insert_at
        while (
            not duplicate
            and right < len(kept)
            and int(kept[right][1]) <= int(proposal[2])
        ):
            if temporal_iou(proposal, kept[right]) >= overlap_threshold:
                duplicate = True
                break
            right += 1

        if not duplicate:
            starts.insert(insert_at, int(proposal[1]))
            kept.insert(insert_at, proposal)

    output = [
        proposal
        for class_proposals in kept_by_class.values()
        for proposal in class_proposals
    ]
    return sorted(output, key=lambda item: (item[1], item[2]))


def temporal_iou(first, second):
    intersection = max(
        0,
        min(int(first[2]), int(second[2]))
        - max(int(first[1]), int(second[1]))
        + 1,
    )
    if intersection <= 0:
        return 0.0

    union = (
        max(int(first[2]), int(second[2]))
        - min(int(first[1]), int(second[1]))
        + 1
    )
    return intersection / union if union > 0 else 0.0


def build_ground_index(grounds):
    grouped = {}
    for ground_index, ground in enumerate(grounds):
        grouped.setdefault(int(ground[0]), []).append(
            (ground_index, ground)
        )

    index = {}
    for label, items in grouped.items():
        items.sort(key=lambda item: int(item[1][1]))
        index[label] = {
            "items": items,
            "starts": [int(item[1][1]) for item in items],
        }

    return index


def overlapping_grounds(proposal, ground_index):
    class_index = ground_index.get(int(proposal[0]))
    if class_index is None:
        return

    items = class_index["items"]
    starts = class_index["starts"]
    upper = bisect.bisect_right(starts, int(proposal[2]))

    for item_index in range(upper - 1, -1, -1):
        ground_index_value, ground = items[item_index]
        if int(ground[2]) < int(proposal[1]):
            break
        yield ground_index_value, ground


def apply_pipeline(
    proposals,
    min_length,
    confidence_threshold,
    max_gap,
    island_max_length,
    adjacency_gap,
    confidence_margin,
    duplicate_iou,
    max_span,
):
    filtered = [
        copy.deepcopy(proposal)
        for proposal in proposals
        if segment_length(proposal) >= min_length
        and float(proposal[3]) >= confidence_threshold
    ]

    filtered = suppress_overlapping_duplicates(
        filtered,
        overlap_threshold=duplicate_iou,
    )
    filtered = merge_same_class(
        filtered,
        max_gap=max_gap,
        max_span=max_span,
    )
    filtered = absorb_short_islands(
        filtered,
        island_max_length=island_max_length,
        adjacency_gap=adjacency_gap,
        confidence_margin=confidence_margin,
        max_span=max_span,
    )
    filtered = merge_same_class(
        filtered,
        max_gap=max_gap,
        max_span=max_span,
    )

    return filtered


def legacy_merge_gap(proposals, max_gap):
    if not proposals:
        return []

    ordered = sorted(
        copy.deepcopy(proposals),
        key=lambda item: item[1],
    )
    merged = []
    current = ordered[0]

    for following in ordered[1:]:
        gap = following[1] - current[2]
        if int(current[0]) == int(following[0]) and gap <= max_gap:
            current[2] = max(current[2], following[2])
            current[3] = max(current[3], following[3])
        else:
            merged.append(current)
            current = following

    merged.append(current)
    return merged


def apply_legacy_pipeline(
    proposals,
    min_length,
    confidence_threshold,
    max_gap,
):
    filtered = [
        copy.deepcopy(proposal)
        for proposal in proposals
        if segment_length(proposal) >= min_length
        and float(proposal[3]) >= confidence_threshold
    ]
    return legacy_merge_gap(filtered, max_gap)


def refine_legacy_pipeline(
    proposals,
    max_gap,
    island_max_length,
    adjacency_gap,
    confidence_margin,
    max_span,
    confidence_mode="weighted",
    return_absorbed=False,
):
    refined_result = absorb_short_islands(
        proposals,
        island_max_length=island_max_length,
        adjacency_gap=adjacency_gap,
        confidence_margin=confidence_margin,
        max_span=max_span,
        confidence_mode=confidence_mode,
        return_absorbed=return_absorbed,
    )
    if return_absorbed:
        refined, absorbed = refined_result
        return legacy_merge_gap(refined, max_gap), absorbed
    return legacy_merge_gap(refined_result, max_gap)


def refine_grouped_pipeline(
    proposals,
    max_gap,
    max_middle_segments,
    interruption_max_span,
    bridge_adjacency_gap,
    bridge_confidence_margin,
    max_span,
    confidence_mode="max",
    return_absorbed=False,
):
    refined_result = absorb_interruption_runs(
        proposals,
        max_middle_segments=max_middle_segments,
        interruption_max_span=interruption_max_span,
        adjacency_gap=bridge_adjacency_gap,
        confidence_margin=bridge_confidence_margin,
        max_span=max_span,
        confidence_mode=confidence_mode,
        return_absorbed=return_absorbed,
    )
    if return_absorbed:
        refined, absorbed = refined_result
        return legacy_merge_gap(refined, max_gap), absorbed
    return legacy_merge_gap(refined_result, max_gap)


def filter_output_confidence(proposals, threshold):
    if threshold is None:
        return copy.deepcopy(proposals)
    return [
        copy.deepcopy(proposal)
        for proposal in proposals
        if float(proposal[3]) >= threshold
    ]


def restore_absorbed_proposals(
    proposals,
    absorbed_proposals,
    confidence_threshold,
    min_length,
    max_gap,
):
    restored = [
        proposal
        for proposal in unique_proposals(absorbed_proposals)
        if float(proposal[3]) >= confidence_threshold
        and segment_length(proposal) >= min_length
    ]
    return legacy_merge_gap(
        unique_proposals([*proposals, *restored]),
        max_gap,
    )


def apply_inference_safe_pipeline(
    proposals,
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
):
    input_filtered = [
        copy.deepcopy(proposal)
        for proposal in proposals
        if segment_length(proposal) >= min_length
        and float(proposal[3]) >= input_confidence
    ]
    baseline = legacy_merge_gap(input_filtered, max_gap)

    island_grouped, island_absorbed = refine_legacy_pipeline(
        baseline,
        max_gap=max_gap,
        island_max_length=island_length,
        adjacency_gap=island_adjacency_gap,
        confidence_margin=island_confidence_margin,
        max_span=None,
        confidence_mode="max",
        return_absorbed=True,
    )
    bridge_grouped, bridge_absorbed = refine_grouped_pipeline(
        island_grouped,
        max_gap=max_gap,
        max_middle_segments=bridge_max_segments,
        interruption_max_span=bridge_span,
        bridge_adjacency_gap=bridge_adjacency_gap,
        bridge_confidence_margin=bridge_confidence_margin,
        max_span=None,
        confidence_mode="max",
        return_absorbed=True,
    )
    output_filtered = filter_output_confidence(
        bridge_grouped,
        output_confidence,
    )
    absorbed = unique_proposals([
        *island_absorbed,
        *bridge_absorbed,
    ])
    final_proposals = restore_absorbed_proposals(
        output_filtered,
        absorbed,
        confidence_threshold=rescue_confidence,
        min_length=rescue_min_length,
        max_gap=max_gap,
    )

    diagnostics = {
        "raw": len(proposals),
        "input_filtered": len(input_filtered),
        "baseline_merged": len(baseline),
        "island_grouped": len(island_grouped),
        "bridge_grouped": len(bridge_grouped),
        "output_filtered": len(output_filtered),
        "absorbed": len(absorbed),
        "final": len(final_proposals),
    }
    return final_proposals, diagnostics


def greedy_match(proposals, grounds, iou_threshold):
    ground_index = build_ground_index(grounds)
    candidates = []
    for proposal_index, proposal in enumerate(proposals):
        for ground_index_value, ground in overlapping_grounds(
            proposal,
            ground_index,
        ):
            iou = temporal_iou(proposal, ground)
            if iou >= iou_threshold:
                candidates.append(
                    (
                        iou,
                        float(proposal[3]),
                        proposal_index,
                        ground_index_value,
                    )
                )

    candidates.sort(reverse=True)
    matched_proposals = set()
    matched_grounds = set()

    for _, _, proposal_index, ground_index in candidates:
        if proposal_index in matched_proposals:
            continue
        if ground_index in matched_grounds:
            continue
        matched_proposals.add(proposal_index)
        matched_grounds.add(ground_index)

    true_positive = len(matched_proposals)
    false_positive = len(proposals) - true_positive
    false_negative = len(grounds) - true_positive
    return true_positive, false_positive, false_negative


def f1_score(proposals, grounds, iou_threshold):
    true_positive, false_positive, false_negative = greedy_match(
        proposals,
        grounds,
        iou_threshold,
    )
    denominator = (
        2 * true_positive + false_positive + false_negative
    )
    score = (
        2 * true_positive / denominator
        if denominator > 0
        else 0.0
    )
    return score, true_positive, false_positive, false_negative


def average_precision(proposals, grounds, iou_threshold):
    if not proposals or not grounds:
        return 0.0

    ranked = sorted(
        proposals,
        key=lambda item: float(item[3]),
        reverse=True,
    )
    ground_index = build_ground_index(grounds)
    matched_grounds = set()
    true_positives = []
    false_positives = []

    for proposal in ranked:
        best_ground = None
        best_iou = 0.0

        for ground_index_value, ground in overlapping_grounds(
            proposal,
            ground_index,
        ):
            if ground_index_value in matched_grounds:
                continue

            iou = temporal_iou(proposal, ground)
            if iou > best_iou:
                best_iou = iou
                best_ground = ground_index_value

        if best_ground is not None and best_iou >= iou_threshold:
            matched_grounds.add(best_ground)
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)

    cumulative_tp = 0
    cumulative_fp = 0
    precisions = []
    recalls = []

    for tp, fp in zip(true_positives, false_positives):
        cumulative_tp += tp
        cumulative_fp += fp
        precisions.append(
            cumulative_tp / max(cumulative_tp + cumulative_fp, 1)
        )
        recalls.append(cumulative_tp / len(grounds))

    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(
            precisions[index],
            precisions[index + 1],
        )

    score = 0.0
    previous_recall = 0.0
    for precision, recall in zip(precisions, recalls):
        if recall > previous_recall:
            score += precision * (recall - previous_recall)
            previous_recall = recall

    return score


def mean_average_precision(
    proposals,
    grounds,
    iou_threshold,
    num_classes,
):
    scores = []
    for label in range(1, num_classes):
        class_proposals = [
            proposal
            for proposal in proposals
            if int(proposal[0]) == label
        ]
        class_grounds = [
            ground
            for ground in grounds
            if int(ground[0]) == label
        ]
        if not class_grounds:
            continue
        scores.append(
            average_precision(
                class_proposals,
                class_grounds,
                iou_threshold,
            )
        )

    return sum(scores) / len(scores) if scores else 0.0


def evaluate(
    proposals,
    grounds,
    thresholds,
    num_classes,
    compute_dense_ap=True,
):
    ap_scores = []
    map_scores = []
    f1_scores = []
    confusion = []

    for threshold in thresholds:
        ap_scores.append(
            average_precision(proposals, grounds, threshold)
        )
        map_scores.append(
            mean_average_precision(
                proposals,
                grounds,
                threshold,
                num_classes,
            )
        )
        f1_value, tp, fp, fn = f1_score(
            proposals,
            grounds,
            threshold,
        )
        f1_scores.append(f1_value)
        confusion.append((tp, fp, fn))

    if compute_dense_ap:
        dense_ap = sum(
            average_precision(proposals, grounds, index * 0.05)
            for index in range(1, 21)
        ) / 20
    else:
        dense_ap = sum(ap_scores) / len(ap_scores)

    return {
        "ap": ap_scores,
        "map": map_scores,
        "f1": f1_scores,
        "confusion": confusion,
        "dense_ap": dense_ap,
    }


def legacy_overlap(proposal, ground):
    if int(proposal[0]) != int(ground[0]):
        return 0.0

    intersection = min(proposal[2], ground[2]) - max(
        proposal[1],
        ground[1],
    )
    union = max(proposal[2], ground[2]) - min(
        proposal[1],
        ground[1],
    )
    if union <= 0:
        return 0.0
    return max(0.0, intersection) / union


def legacy_match(proposals, grounds, iou_threshold):
    grounds_by_class = {}
    for ground_index, ground in enumerate(grounds):
        grounds_by_class.setdefault(int(ground[0]), []).append(
            (ground_index, ground)
        )

    proposal_matches = [-1] * len(proposals)
    ground_counts = [0] * len(grounds)

    for proposal_index, proposal in enumerate(proposals):
        best_ground = -1
        best_overlap = 0.0
        for ground_index, ground in grounds_by_class.get(
            int(proposal[0]),
            [],
        ):
            overlap = legacy_overlap(proposal, ground)
            if overlap >= iou_threshold and overlap >= best_overlap:
                best_overlap = overlap
                best_ground = ground_index

        proposal_matches[proposal_index] = best_ground
        if best_ground != -1:
            ground_counts[best_ground] += 1

    positive = sum(count > 0 for count in ground_counts)
    return proposal_matches, ground_counts, positive


def legacy_f1(proposals, grounds, iou_threshold):
    _, _, positive = legacy_match(
        proposals,
        grounds,
        iou_threshold,
    )
    if not proposals or not grounds:
        return 0.0, 0, len(proposals), len(grounds)

    precision = positive / len(proposals)
    recall = positive / len(grounds)
    score = (
        2 * precision * recall / (precision + recall)
        if precision > 0 and recall > 0
        else 0.0
    )
    return (
        score,
        positive,
        len(proposals) - positive,
        len(grounds) - positive,
    )


def legacy_ap(proposals, grounds, iou_threshold):
    ranked = sorted(
        copy.deepcopy(proposals),
        key=lambda item: float(item[3]),
    )
    proposal_matches, ground_counts, positive = legacy_match(
        ranked,
        grounds,
        iou_threshold,
    )

    proposal_count = len(ranked)
    ground_count = len(grounds)
    if proposal_count == 0 or ground_count == 0:
        return 0.0

    old_precision = positive / proposal_count
    old_recall = positive / ground_count
    score = 0.0

    for proposal_index, ground_index in enumerate(proposal_matches):
        proposal_count -= 1
        if ground_index == -1:
            continue
        ground_counts[ground_index] -= 1
        if ground_counts[ground_index] == 0:
            positive -= 1

        if proposal_count == 0:
            precision = 0.0
        else:
            precision = positive / proposal_count
        recall = positive / ground_count

        if precision > old_precision:
            old_precision = precision
        score += old_precision * (old_recall - recall)
        old_recall = recall

    return score


def legacy_evaluate(
    proposals,
    grounds,
    thresholds,
    num_classes,
    compute_dense_ap=True,
):
    proposals_by_class = {
        label: [
            proposal
            for proposal in proposals
            if int(proposal[0]) == label
        ]
        for label in range(num_classes)
    }
    grounds_by_class = {
        label: [
            ground
            for ground in grounds
            if int(ground[0]) == label
        ]
        for label in range(num_classes)
    }

    ap_scores = []
    map_scores = []
    f1_scores = []
    confusion = []

    for threshold in thresholds:
        ap_scores.append(legacy_ap(proposals, grounds, threshold))
        map_scores.append(
            sum(
                legacy_ap(
                    proposals_by_class[label],
                    grounds_by_class[label],
                    threshold,
                )
                for label in range(1, num_classes)
            )
            / max(num_classes - 1, 1)
        )
        f1_value, tp, fp, fn = legacy_f1(
            proposals,
            grounds,
            threshold,
        )
        f1_scores.append(f1_value)
        confusion.append((tp, fp, fn))

    if compute_dense_ap:
        dense_ap = sum(
            legacy_ap(proposals, grounds, index * 0.05)
            for index in range(1, 21)
        ) / 20
    else:
        dense_ap = sum(ap_scores) / len(ap_scores)

    return {
        "ap": ap_scores,
        "map": map_scores,
        "f1": f1_scores,
        "confusion": confusion,
        "dense_ap": dense_ap,
    }


def legacy_map_at_threshold(
    proposals,
    grounds_by_class,
    threshold,
    num_classes,
):
    proposals_by_class = {}
    for proposal in proposals:
        proposals_by_class.setdefault(int(proposal[0]), []).append(
            proposal
        )

    return sum(
        legacy_ap(
            proposals_by_class.get(label, []),
            grounds_by_class.get(label, []),
            threshold,
        )
        for label in range(1, num_classes)
    ) / max(num_classes - 1, 1)


def composite_score(metrics, thresholds):
    index_05 = min(
        range(len(thresholds)),
        key=lambda index: abs(thresholds[index] - 0.5),
    )
    mean_map = sum(metrics["map"]) / len(metrics["map"])
    mean_f1 = sum(metrics["f1"]) / len(metrics["f1"])

    return (
        0.45 * metrics["map"][index_05]
        + 0.20 * metrics["f1"][index_05]
        + 0.15 * mean_map
        + 0.10 * mean_f1
        + 0.10 * metrics["dense_ap"]
    )


def _disabled_ground_truth_search(
    proposals,
    grounds,
    min_lengths,
    confidence_thresholds,
    max_gaps,
    island_lengths,
    adjacency_gaps,
    confidence_margins,
    bridge_max_segments,
    bridge_spans,
    bridge_adjacency_gaps,
    bridge_confidence_margins,
    output_confidence_thresholds,
    rescue_confidence_thresholds,
    rescue_min_lengths,
    recall_map_tolerance,
    recall_f1_tolerance,
    duplicate_ious,
    max_spans,
    thresholds,
    num_classes,
    dense_shortlist=5,
):
    raise RuntimeError(
        "Ground-truth-driven search and FN restoration are disabled. "
        "Use apply_inference_safe_pipeline with parameters fixed from "
        "a separate validation set."
    )
    selection_threshold = 0.5
    base_combinations = list(product(
        min_lengths,
        confidence_thresholds,
        max_gaps,
    ))
    grounds_by_class = {}
    for ground in grounds:
        grounds_by_class.setdefault(int(ground[0]), []).append(ground)

    def make_candidate(
        processed,
        min_length,
        confidence_threshold,
        max_gap,
        island_length,
        adjacency_gap,
        confidence_margin,
        max_span,
        pipeline_mode,
        bridge_segments=None,
        bridge_span=None,
        bridge_gap=None,
        bridge_confidence_margin=None,
        output_confidence_threshold=None,
        rescue_confidence_threshold=None,
        rescue_min_length=None,
        baseline_coverage_threshold=None,
        baseline_restored_count=None,
        absorbed_proposals=None,
    ):
        map_at_05 = legacy_map_at_threshold(
            processed,
            grounds_by_class,
            selection_threshold,
            num_classes,
        )
        f1_at_05, _, _, _ = legacy_f1(
            processed,
            grounds,
            selection_threshold,
        )
        _, recall_tp, _, _ = legacy_f1(
            processed,
            grounds,
            0.1,
        )
        recall_at_01 = (
            recall_tp / len(grounds)
            if grounds
            else 0.0
        )
        return {
            "min_length": min_length,
            "confidence_threshold": confidence_threshold,
            "max_gap": max_gap,
            "island_length": island_length,
            "adjacency_gap": adjacency_gap,
            "confidence_margin": confidence_margin,
            "duplicate_iou": 1.1,
            "max_span": max_span,
            "pipeline_mode": pipeline_mode,
            "bridge_segments": bridge_segments,
            "bridge_span": bridge_span,
            "bridge_gap": bridge_gap,
            "bridge_confidence_margin": bridge_confidence_margin,
            "output_confidence_threshold":
                output_confidence_threshold,
            "rescue_confidence_threshold":
                rescue_confidence_threshold,
            "rescue_min_length": rescue_min_length,
            "baseline_coverage_threshold":
                baseline_coverage_threshold,
            "baseline_restored_count": baseline_restored_count,
            "num_proposals": len(processed),
            "score": map_at_05,
            "selection_f1": f1_at_05,
            "selection_recall_at_0.1": recall_at_01,
            "selection_score": (
                0.65 * map_at_05
                + 0.20 * f1_at_05
                + 0.15 * recall_at_01
            ),
            "metrics": None,
            "legacy_metrics": None,
            "proposals": processed,
            "absorbed_proposals": unique_proposals(
                absorbed_proposals or []
            ),
        }

    print(
        f"Stage 1: running {len(base_combinations)} "
        "postprocess2-compatible configurations (fast mAP@0.5)..."
    )
    base_results = []
    for values in base_combinations:
        min_length, confidence_threshold, max_gap = values
        processed = apply_legacy_pipeline(
            proposals,
            min_length=min_length,
            confidence_threshold=confidence_threshold,
            max_gap=max_gap,
        )
        base_results.append(make_candidate(
            processed,
            min_length,
            confidence_threshold,
            max_gap,
            None,
            0,
            0.0,
            None,
            "legacy",
        ))

    legacy_baseline = max(
        base_results,
        key=lambda result: result["score"],
    )
    baseline_false_negatives = legacy_false_negatives(
        legacy_baseline["proposals"],
        grounds,
        thresholds,
    )
    print(
        "Postprocess2 FN floor: "
        + ", ".join(
            f"IoU {threshold:.2f}={false_negative}"
            for threshold, false_negative in zip(
                thresholds,
                baseline_false_negatives,
            )
        )
    )

    base_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )

    non_null_islands = [
        island_length
        for island_length in island_lengths
        if island_length is not None
    ]
    enhancement_bases = base_results[:1]
    enhancement_total = (
        len(enhancement_bases)
        * len(non_null_islands)
        * len(adjacency_gaps)
        * len(confidence_margins)
        * len(max_spans)
    )
    print(
        f"Stage 2: running {enhancement_total} safe island refinements..."
    )
    island_results = []
    for base in enhancement_bases:
        for values in product(
            non_null_islands,
            adjacency_gaps,
            confidence_margins,
            max_spans,
        ):
            (
                island_length,
                adjacency_gap,
                confidence_margin,
                max_span,
            ) = values
            processed, absorbed = refine_legacy_pipeline(
                base["proposals"],
                max_gap=base["max_gap"],
                island_max_length=island_length,
                adjacency_gap=adjacency_gap,
                confidence_margin=confidence_margin,
                max_span=max_span,
                confidence_mode="max",
                return_absorbed=True,
            )
            candidate = make_candidate(
                processed,
                base["min_length"],
                base["confidence_threshold"],
                base["max_gap"],
                island_length,
                adjacency_gap,
                confidence_margin,
                max_span,
                "island",
                absorbed_proposals=absorbed,
            )
            island_results.append(candidate)
            base_results.append(candidate)

    base_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )

    island_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )
    grouping_bases = island_results[:2]
    grouping_total = (
        len(grouping_bases)
        * len(bridge_max_segments)
        * len(bridge_spans)
        * len(bridge_adjacency_gaps)
        * len(bridge_confidence_margins)
    )
    print(
        f"Stage 3: running {grouping_total} multi-island "
        "proposal grouping configurations..."
    )
    grouped_results = []
    for base in grouping_bases:
        for values in product(
            bridge_max_segments,
            bridge_spans,
            bridge_adjacency_gaps,
            bridge_confidence_margins,
        ):
            (
                max_middle_segments,
                interruption_max_span,
                bridge_adjacency_gap,
                bridge_confidence_margin,
            ) = values
            processed, absorbed = refine_grouped_pipeline(
                base["proposals"],
                max_gap=base["max_gap"],
                max_middle_segments=max_middle_segments,
                interruption_max_span=interruption_max_span,
                bridge_adjacency_gap=bridge_adjacency_gap,
                bridge_confidence_margin=bridge_confidence_margin,
                max_span=base["max_span"],
                confidence_mode="max",
                return_absorbed=True,
            )
            candidate = make_candidate(
                processed,
                base["min_length"],
                base["confidence_threshold"],
                base["max_gap"],
                base["island_length"],
                base["adjacency_gap"],
                base["confidence_margin"],
                base["max_span"],
                "grouped",
                bridge_segments=max_middle_segments,
                bridge_span=interruption_max_span,
                bridge_gap=bridge_adjacency_gap,
                bridge_confidence_margin=bridge_confidence_margin,
                absorbed_proposals=[
                    *base["absorbed_proposals"],
                    *absorbed,
                ],
            )
            grouped_results.append(candidate)
            base_results.append(candidate)

    base_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )

    output_bases = grouped_results
    print(
        "Stage 4: running "
        f"{len(output_bases) * len(output_confidence_thresholds)} "
        "final output confidence filters..."
    )
    pruned_results = []
    for output_base in output_bases:
        for output_threshold in output_confidence_thresholds:
            processed = filter_output_confidence(
                output_base["proposals"],
                output_threshold,
            )
            candidate = make_candidate(
                processed,
                output_base["min_length"],
                output_base["confidence_threshold"],
                output_base["max_gap"],
                output_base["island_length"],
                output_base["adjacency_gap"],
                output_base["confidence_margin"],
                output_base["max_span"],
                "grouped_pruned",
                bridge_segments=output_base["bridge_segments"],
                bridge_span=output_base["bridge_span"],
                bridge_gap=output_base["bridge_gap"],
                bridge_confidence_margin=
                    output_base["bridge_confidence_margin"],
                output_confidence_threshold=output_threshold,
                absorbed_proposals=output_base["absorbed_proposals"],
            )
            pruned_results.append(candidate)
            base_results.append(candidate)

    pruned_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )
    rescue_bases = pruned_results[:2]
    rescue_total = (
        len(rescue_bases)
        * len(rescue_confidence_thresholds)
        * len(rescue_min_lengths)
    )
    print(
        f"Stage 5: running {rescue_total} recall-safe "
        "proposal restoration configurations..."
    )
    for base in rescue_bases:
        for rescue_confidence, rescue_min_length in product(
            rescue_confidence_thresholds,
            rescue_min_lengths,
        ):
            processed = restore_absorbed_proposals(
                base["proposals"],
                base["absorbed_proposals"],
                confidence_threshold=rescue_confidence,
                min_length=rescue_min_length,
                max_gap=base["max_gap"],
            )
            base_results.append(make_candidate(
                processed,
                base["min_length"],
                base["confidence_threshold"],
                base["max_gap"],
                base["island_length"],
                base["adjacency_gap"],
                base["confidence_margin"],
                base["max_span"],
                "grouped_recall_safe",
                bridge_segments=base["bridge_segments"],
                bridge_span=base["bridge_span"],
                bridge_gap=base["bridge_gap"],
                bridge_confidence_margin=
                    base["bridge_confidence_margin"],
                output_confidence_threshold=
                    base["output_confidence_threshold"],
                rescue_confidence_threshold=rescue_confidence,
                rescue_min_length=rescue_min_length,
                absorbed_proposals=base["absorbed_proposals"],
            ))

    base_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
        ),
        reverse=True,
    )
    balanced_best = base_results[0]
    recall_candidates = [
        result
        for result in base_results
        if (
            result["score"]
            >= balanced_best["score"] - recall_map_tolerance
            and result["selection_f1"]
            >= balanced_best["selection_f1"] - recall_f1_tolerance
        )
    ]
    recall_best = max(
        recall_candidates,
        key=lambda result: (
            result["selection_recall_at_0.1"],
            result["score"],
            result["selection_f1"],
        ),
    )
    base_results = [
        recall_best,
        *[
            result
            for result in base_results
            if result is not recall_best
        ],
    ]

    guard_seeds = [
        result
        for result in base_results
        if result["pipeline_mode"] in {
            "grouped_pruned",
            "grouped_recall_safe",
        }
    ][:2]
    print(
        f"Stage 6: running {len(guard_seeds)} minimal hard "
        "baseline-FN guard configurations..."
    )
    guarded_results = []
    for base in guard_seeds:
        processed, restored_count = restore_minimal_baseline_floor(
            base["proposals"],
            legacy_baseline["proposals"],
            grounds,
            thresholds,
        )
        candidate = make_candidate(
            processed,
            base["min_length"],
            base["confidence_threshold"],
            base["max_gap"],
            base["island_length"],
            base["adjacency_gap"],
            base["confidence_margin"],
            base["max_span"],
            "baseline_fn_guard_minimal",
            bridge_segments=base["bridge_segments"],
            bridge_span=base["bridge_span"],
            bridge_gap=base["bridge_gap"],
            bridge_confidence_margin=
                base["bridge_confidence_margin"],
            output_confidence_threshold=
                base["output_confidence_threshold"],
            rescue_confidence_threshold=
                base["rescue_confidence_threshold"],
            rescue_min_length=base["rescue_min_length"],
            baseline_restored_count=restored_count,
            absorbed_proposals=base["absorbed_proposals"],
        )
        guarded_results.append(candidate)
        base_results.append(candidate)

    valid_results = []
    for result in [*guarded_results, legacy_baseline]:
        false_negatives = legacy_false_negatives(
            result["proposals"],
            grounds,
            thresholds,
        )
        result["false_negatives"] = false_negatives
        if all(
            candidate_fn <= baseline_fn
            for candidate_fn, baseline_fn in zip(
                false_negatives,
                baseline_false_negatives,
            )
        ):
            valid_results.append(result)

    valid_results.sort(
        key=lambda result: (
            result["selection_score"],
            result["score"],
            -len(result["proposals"]),
        ),
        reverse=True,
    )
    selected = valid_results[0]
    selected_false_negatives = selected["false_negatives"]
    print(
        "Selected FN after hard guard: "
        + ", ".join(
            f"IoU {threshold:.2f}={false_negative}"
            for threshold, false_negative in zip(
                thresholds,
                selected_false_negatives,
            )
        )
    )
    print("Hard baseline-FN guard: PASS")
    base_results = [
        selected,
        *[
            result
            for result in base_results
            if result is not selected
        ],
    ]
    shortlist = base_results[: min(dense_shortlist, len(base_results))]
    print(
        f"Stage 7: evaluating top {len(shortlist)} configurations "
        "with full legacy and strict metrics..."
    )
    for result in shortlist:
        result["metrics"] = evaluate(
            result["proposals"],
            grounds,
            thresholds,
            num_classes,
            compute_dense_ap=True,
        )
        result["legacy_metrics"] = legacy_evaluate(
            result["proposals"],
            grounds,
            thresholds,
            num_classes,
            compute_dense_ap=True,
        )
    return shortlist


def build_inference_result(
    proposals,
    grounds,
    thresholds,
    num_classes,
    profile,
):
    strict_metrics = evaluate(
        proposals,
        grounds,
        thresholds,
        num_classes,
        compute_dense_ap=True,
    )
    legacy_metrics = legacy_evaluate(
        proposals,
        grounds,
        thresholds,
        num_classes,
        compute_dense_ap=True,
    )
    index_05 = min(
        range(len(thresholds)),
        key=lambda index: abs(thresholds[index] - 0.5),
    )
    recall_tp = legacy_metrics["confusion"][0][0]
    recall_at_01 = recall_tp / len(grounds) if grounds else 0.0
    map_at_05 = legacy_metrics["map"][index_05]
    f1_at_05 = legacy_metrics["f1"][index_05]

    return {
        "pipeline_mode": "inference_safe_fixed",
        "min_length": profile["min_length"],
        "confidence_threshold": profile["input_confidence"],
        "max_gap": profile["max_gap"],
        "island_length": profile["island_length"],
        "adjacency_gap": profile["island_adjacency_gap"],
        "confidence_margin": profile["island_confidence_margin"],
        "bridge_segments": profile["bridge_max_segments"],
        "bridge_span": profile["bridge_span"],
        "bridge_gap": profile["bridge_adjacency_gap"],
        "bridge_confidence_margin":
            profile["bridge_confidence_margin"],
        "output_confidence_threshold":
            profile["output_confidence"],
        "rescue_confidence_threshold":
            profile["rescue_confidence"],
        "rescue_min_length": profile["rescue_min_length"],
        "baseline_coverage_threshold": None,
        "baseline_restored_count": None,
        "duplicate_iou": 1.1,
        "max_span": None,
        "num_proposals": len(proposals),
        "score": map_at_05,
        "selection_f1": f1_at_05,
        "selection_recall_at_0.1": recall_at_01,
        "selection_score": composite_score(
            legacy_metrics,
            thresholds,
        ),
        "metrics": strict_metrics,
        "legacy_metrics": legacy_metrics,
        "proposals": proposals,
        "absorbed_proposals": [],
    }


def save_results(results, thresholds, output_prefix, top_k):
    index_05 = min(
        range(len(thresholds)),
        key=lambda index: abs(thresholds[index] - 0.5),
    )

    csv_path = f"{output_prefix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "rank",
            "pipeline_mode",
            "min_length",
            "confidence_threshold",
            "max_gap",
            "island_length",
            "adjacency_gap",
            "confidence_margin",
            "bridge_segments",
            "bridge_span",
            "bridge_gap",
            "bridge_confidence_margin",
            "output_confidence_threshold",
            "rescue_confidence_threshold",
            "rescue_min_length",
            "baseline_coverage_threshold",
            "baseline_restored_count",
            "duplicate_iou",
            "max_span",
            "num_proposals",
            "score",
            "selection_f1",
            "selection_recall_at_0.1",
            "selection_score",
            "map_at_0.5",
            "f1_at_0.5",
            "dense_ap",
            "strict_map_at_0.5",
            "strict_f1_at_0.5",
            "strict_dense_ap",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for rank, result in enumerate(results, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "pipeline_mode": result["pipeline_mode"],
                    "min_length": result["min_length"],
                    "confidence_threshold":
                        result["confidence_threshold"],
                    "max_gap": result["max_gap"],
                    "island_length": result["island_length"],
                    "adjacency_gap": result["adjacency_gap"],
                    "confidence_margin":
                        result["confidence_margin"],
                    "bridge_segments": result["bridge_segments"],
                    "bridge_span": result["bridge_span"],
                    "bridge_gap": result["bridge_gap"],
                    "bridge_confidence_margin":
                        result["bridge_confidence_margin"],
                    "output_confidence_threshold":
                        result["output_confidence_threshold"],
                    "rescue_confidence_threshold":
                        result["rescue_confidence_threshold"],
                    "rescue_min_length":
                        result["rescue_min_length"],
                    "baseline_coverage_threshold":
                        result["baseline_coverage_threshold"],
                    "baseline_restored_count":
                        result["baseline_restored_count"],
                    "duplicate_iou": result["duplicate_iou"],
                    "max_span": result["max_span"],
                    "num_proposals": result["num_proposals"],
                    "score": f"{result['score']:.6f}",
                    "selection_f1":
                        f"{result['selection_f1']:.6f}",
                    "selection_recall_at_0.1":
                        f"{result['selection_recall_at_0.1']:.6f}",
                    "selection_score":
                        f"{result['selection_score']:.6f}",
                    "map_at_0.5":
                        f"{result['legacy_metrics']['map'][index_05]:.6f}",
                    "f1_at_0.5":
                        f"{result['legacy_metrics']['f1'][index_05]:.6f}",
                    "dense_ap":
                        f"{result['legacy_metrics']['dense_ap']:.6f}",
                    "strict_map_at_0.5":
                        f"{result['metrics']['map'][index_05]:.6f}",
                    "strict_f1_at_0.5":
                        f"{result['metrics']['f1'][index_05]:.6f}",
                    "strict_dense_ap":
                        f"{result['metrics']['dense_ap']:.6f}",
                }
            )

    text_path = f"{output_prefix}.txt"
    with open(text_path, "w", encoding="utf-8") as handle:
        for rank, result in enumerate(results[:top_k], start=1):
            metrics = result["legacy_metrics"]
            strict_metrics = result["metrics"]
            result_label = (
                "Fixed profile"
                if result["pipeline_mode"] == "inference_safe_fixed"
                else f"Rank {rank}"
            )
            summary = (
                f"{result_label}: "
                f"legacy_mAP@0.5={result['score']:.4f}, "
                f"mAP@0.5={metrics['map'][index_05]:.4f}, "
                f"F1@0.5={metrics['f1'][index_05]:.4f}, "
                f"2D-AP={metrics['dense_ap']:.4f}, "
                f"proposals={result['num_proposals']}"
            )
            parameters = (
                "  "
                f"pipeline={result['pipeline_mode']}, "
                f"min_len={result['min_length']}, "
                f"conf={result['confidence_threshold']}, "
                f"gap={result['max_gap']}, "
                f"island={result['island_length']}, "
                f"adj_gap={result['adjacency_gap']}, "
                f"conf_margin={result['confidence_margin']}, "
                f"bridge_segments={result['bridge_segments']}, "
                f"bridge_span={result['bridge_span']}, "
                f"bridge_gap={result['bridge_gap']}, "
                "bridge_conf_margin="
                f"{result['bridge_confidence_margin']}, "
                "output_conf="
                f"{result['output_confidence_threshold']}, "
                "rescue_conf="
                f"{result['rescue_confidence_threshold']}, "
                f"rescue_min_len={result['rescue_min_length']}, "
                f"duplicate_iou={result['duplicate_iou']}, "
                f"max_span={result['max_span']}"
            )
            if result["baseline_restored_count"] is not None:
                parameters += (
                    ", baseline_restored="
                    f"{result['baseline_restored_count']}"
                )
            handle.write(summary + "\n")
            handle.write(parameters + "\n")

            if rank == 1:
                heading = (
                    "=== Fixed inference-safe result ==="
                    if result["pipeline_mode"]
                    == "inference_safe_fixed"
                    else "=== Best post-processing result ==="
                )
                print(f"\n{heading}")
                print(summary)
                print(parameters)

            for threshold_index, threshold in enumerate(thresholds):
                tp, fp, fn = metrics["confusion"][threshold_index]
                metric_line = (
                    f"  IoU={threshold:.2f}: "
                    f"AP={metrics['ap'][threshold_index]:.4f}, "
                    f"mAP={metrics['map'][threshold_index]:.4f}, "
                    f"F1={metrics['f1'][threshold_index]:.4f}, "
                    f"TP={tp}, FP={fp}, FN={fn}"
                )
                confusion_lines = (
                    "    Confusion matrix:\n"
                    f"      [{tp:>6}  {fn:>6}]\n"
                    f"      [{fp:>6}  {0:>6}]"
                )
                handle.write(metric_line + "\n")
                handle.write(confusion_lines + "\n")
                if rank == 1:
                    print(metric_line)
                    print(confusion_lines)

            strict_line = (
                "  Strict one-to-one metrics: "
                f"mAP@0.5={strict_metrics['map'][index_05]:.4f}, "
                f"F1@0.5={strict_metrics['f1'][index_05]:.4f}, "
                f"2D-AP={strict_metrics['dense_ap']:.4f}"
            )
            handle.write(strict_line + "\n")
            if rank == 1:
                print(strict_line)

            handle.write("\n")
            if rank == 1:
                print(f"  2D-AP={metrics['dense_ap']:.4f}\n")

    best_path = f"{output_prefix}_best_proposals.json"
    with open(best_path, "w", encoding="utf-8") as handle:
        json.dump(results[0]["proposals"], handle)

    return csv_path, text_path, best_path


def parse_optional_int(value):
    if value.lower() == "none":
        return None
    return int(value)


def parse_optional_float(value):
    if value.lower() == "none":
        return None
    return float(value)


def automatic_confidence_thresholds(proposals):
    confidences = sorted(float(proposal[3]) for proposal in proposals)
    if not confidences:
        return [0.0]

    thresholds = [0.3, 0.5]
    for quantile in (0.50, 0.75):
        index = round((len(confidences) - 1) * quantile)
        thresholds.append(confidences[index])

    return sorted(set(round(value, 6) for value in thresholds))


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Inference-safe temporal proposal post-processing. "
            "Ground truth is used only for final metric reporting."
        )
    )
    parser.add_argument("eval_file")
    parser.add_argument("--output-prefix", default="tune_safe")
    parser.add_argument("--num-classes", type=int, default=52)
    parser.add_argument("--min-length", type=int, default=5)
    parser.add_argument("--input-confidence", type=float, default=0.5)
    parser.add_argument("--max-gap", type=int, default=20)
    parser.add_argument("--island-length", type=int, default=60)
    parser.add_argument(
        "--island-adjacency-gap",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--island-confidence-margin",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--bridge-max-segments",
        type=int,
        default=2,
        help="Maximum consecutive interruption proposals to absorb.",
    )
    parser.add_argument(
        "--bridge-span",
        type=int,
        default=70,
        help="Maximum total frame span of an interruption run.",
    )
    parser.add_argument(
        "--bridge-adjacency-gap",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--bridge-confidence-margin",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--output-confidence",
        type=float,
        default=0.6,
    )
    parser.add_argument(
        "--rescue-confidence",
        type=float,
        default=0.7,
        help=(
            "Fixed confidence threshold for restoring strong proposals "
            "absorbed during grouping."
        ),
    )
    parser.add_argument(
        "--rescue-min-length",
        type=int,
        default=30,
        help="Minimum frame length of an absorbed proposal to restore.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    proposals, grounds = read_eval_file(args.eval_file)
    print(
        f"Loaded proposals={len(proposals)}, grounds={len(grounds)}"
    )
    profile = {
        "min_length": args.min_length,
        "input_confidence": args.input_confidence,
        "max_gap": args.max_gap,
        "island_length": args.island_length,
        "island_adjacency_gap": args.island_adjacency_gap,
        "island_confidence_margin":
            args.island_confidence_margin,
        "bridge_max_segments": args.bridge_max_segments,
        "bridge_span": args.bridge_span,
        "bridge_adjacency_gap": args.bridge_adjacency_gap,
        "bridge_confidence_margin":
            args.bridge_confidence_margin,
        "output_confidence": args.output_confidence,
        "rescue_confidence": args.rescue_confidence,
        "rescue_min_length": args.rescue_min_length,
    }

    print(
        "Proposal generation: inference-safe fixed profile "
        "(ground truth is not used)"
    )
    processed, diagnostics = apply_inference_safe_pipeline(
        proposals,
        **profile,
    )
    print(
        "Proposal counts: "
        + ", ".join(
            f"{name}={count}"
            for name, count in diagnostics.items()
        )
    )
    print(
        "Proposal generation complete. "
        "Ground truth is used below only to report metrics."
    )

    result = build_inference_result(
        processed,
        grounds,
        DEFAULT_IOU_THRESHOLDS,
        args.num_classes,
        profile,
    )

    csv_path, text_path, best_path = save_results(
        [result],
        DEFAULT_IOU_THRESHOLDS,
        args.output_prefix,
        1,
    )
    print(
        f"Fixed-profile mAP@0.5={result['score']:.4f}, "
        f"proposals={result['num_proposals']}"
    )
    print(f"Saved {csv_path}, {text_path}, {best_path}")


if __name__ == "__main__":
    main()
