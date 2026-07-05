import copy
import csv
from itertools import product

import re
import json


number_label = 52
# theta = 0.5

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def aggregate_mapa(segments, num_classes):
    a_props = [[] for _ in range(num_classes)]
    for seg in segments:
        lab = int(seg[0])
        a_props[lab].append(list(seg)) 

    for c in range(num_classes):
        if a_props[c]:
            a_props[c].sort(key=lambda s: int(s[1]))
            
    return a_props

def calc_pr(positive, proposal, ground):
	if (proposal == 0): return 0,0
	if (ground == 0): return 0,0
	return (1.0*positive)/proposal, (1.0*positive)/ground

def match(lst, ratio, ground):
	def overlap(prop, ground):
		l_p, s_p, e_p, c_p = prop
		l_g, s_g, e_g = ground
		if (int(l_p) != int(l_g)): return 0
		if int(l_p) != int(l_g):
			return 0

		intersection = min(e_p, e_g) - max(s_p, s_g)
		union = max(e_p, e_g) - min(s_p, s_g)

		# prevent division by zero
		if union <= 0:
			return 0

		return max(0, intersection) / union
		# return (min(e_p, e_g)-max(s_p, s_g))/(max(e_p, e_g)-min(s_p, s_g))

	cos_map = [-1 for x in range(len(lst))]
	count_map = [0 for x in range(len(ground))]
	#generate index_map to speed up
	index_map = [[] for x in range(number_label)]
	for x in range(len(ground)):
		index_map[int(ground[x][0])].append(x)

	for x in range(len(lst)):
		for y in index_map[int(lst[x][0])]:
			if (overlap(lst[x], ground[y]) < ratio): continue
			if (overlap(lst[x], ground[y]) < overlap(lst[x], ground[cos_map[x]])): continue
			cos_map[x] = y
		if (cos_map[x] != -1): count_map[cos_map[x]] += 1
	positive = sum([(x>0) for x in count_map])
	return cos_map, count_map, positive

def f1(lst, ratio, ground):
	cos_map, count_map, positive = match(lst, ratio, ground)
	precision, recall = calc_pr(positive, len(lst), len(ground))

	if precision == 0 or recall == 0: return 0.0, positive, len(lst)-positive, len(ground)-positive
	
	score = 2*precision*recall/(precision+recall)
	return score, positive, len(lst)-positive, len(ground)-positive # F1, TP, FP, FN

def ap(lst, ratio, ground):
	lst.sort(key = lambda x:x[3]) # sorted by confidence
	cos_map, count_map, positive = match(lst, ratio, ground)
	score = 0
	number_proposal = len(lst)
	number_ground = len(ground)
	old_precision, old_recall = calc_pr(positive, number_proposal, number_ground)
 
	for x in range(len(lst)):
		number_proposal -= 1
		if (cos_map[x] == -1): continue
		count_map[cos_map[x]] -= 1
		if (count_map[cos_map[x]] == 0): positive -= 1

		precision, recall = calc_pr(positive, number_proposal, number_ground)   
		if precision>old_precision: 
			old_precision = precision
		score += old_precision*(old_recall-recall)
		old_recall = recall
	return score

def evaluation(thresholds, lst, ground):
    number_label = 52
    ap_list, mAP_list, F1_list, TP_list, FN_list, FP_list = [], [], [], [], [], []
    lst_a = aggregate_mapa(lst, number_label)
    ground_a = aggregate_mapa(ground, number_label)
    for th in thresholds:
        try:
            ap_score = ap(lst, th, ground) if len(lst) > 0 and len(ground) > 0 else 0.0
        except Exception as e:
            ap_score = 0.0
    
        mAP_action = sum([ap(lst_a[x+1], th, ground_a[x+1]) \
                        for x in range(number_label-1)])/(number_label-1)
        try:
            f1_score, TP, FP, FN = f1(lst, th, ground)
        except Exception:
            f1_score, TP, FP, FN = 0.0, 0, 0, 0
    
        ap_list.append(ap_score)
        mAP_list.append(mAP_action)
        F1_list.append(f1_score)
        TP_list.append(TP)
        FP_list.append(FP)
        FN_list.append(FN)
    
    dAP = sum([ap(lst, (ratio+1)*0.05, ground) \
            for ratio in range(20)])/20
    print("=== AP / mAP / F1 summary by IoU threshold ===")
    print(f"2D-AP: {dAP:.3f}") 
    for th, apv, map_a, f1v, tp, fp, fn in zip(thresholds, ap_list, mAP_list, F1_list, TP_list, FP_list, FN_list):
        print(f"Threshold {th:.2f}:")
        print(f"\tAP Score:      {apv:.3f}")
        print(f"\tmAP_action:    {map_a:.3f}")
        print(f"\tF1 Score:      {f1v:.3f}")
        print("\tConfusion matrix:")
        print(f"\t\t[{tp:>6}  {fn:>6}]")
        print(f"\t\t[{fp:>6}  {0:>6}]\n")


# POST PROCESS
def read_file(path):
    with open(path, 'r') as f:
        content = f.read()
    
    proposals_match = re.search(r'proposals:\s*(\[\[.*?\]\])', content, re.DOTALL)
    lst = json.loads(proposals_match.group(1)) if proposals_match else []
    
    grounds_match = re.search(r'grounds:\s*(\[\[.*?\]\])', content, re.DOTALL)
    ground = json.loads(grounds_match.group(1)) if grounds_match else []
    
    print(f"\nNumber of proposals: {len(lst)}")
    print(f"Number of grounds: {len(ground)}")

    return lst, ground
    
def filter_by_length(proposals, min_length=3):
    return [p for p in proposals if p[2] - p[1] + 1 >= min_length]

def filter_by_confidence(proposals, threshold=0.6):
    return [p for p in proposals if p[3] >= threshold]

def count_in_ranges(proposals):
    """Count proposals in confidence ranges."""
    ranges = [
        (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4),
        (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8),
        (0.8, 0.9), (0.9, 1.0)
    ]
    
    counts = {r: 0 for r in ranges}
    
    for p in proposals:
        conf = p[3]
        for low, high in ranges:
            if low <= conf < high:
                counts[(low, high)] += 1
                break
        if conf == 1.0:  # Edge case
            counts[(0.9, 1.0)] += 1
    
    return counts

def merge_gap(data, max_gap=5):
    if not data:
        return []
    
    data.sort(key=lambda x: x[1])
    merged = []
    current = data[0].copy()
    
    for i in range(1, len(data)):
        curr_class, curr_start, curr_end, curr_conf = current
        next_class, next_start, next_end, next_conf = data[i]
        
        gap = next_start - curr_end
        
        if curr_class == next_class and gap <= max_gap:
            current[2] = max(curr_end, next_end)
            current[3] = max(curr_conf, next_conf) 
        else:
            merged.append(current)
            current = data[i].copy()
    
    merged.append(current)
    return merged

# --- Add this function (returns metrics instead of only printing) ---
def evaluation_return(thresholds, lst, ground, number_label=52):
    """
    Same logic as your `evaluation` but returns metrics instead of printing.
    Returns a dict with:
      - 'thresholds', 'ap_list', 'mAP_list', 'F1_list', 'TP_list', 'FP_list', 'FN_list', 'dAP'
    """
    ap_list, mAP_list, F1_list, TP_list, FN_list, FP_list = [], [], [], [], [], []
    # aggregate per-class lists (uses your aggregate_mapa)
    lst_a = aggregate_mapa(lst, number_label)
    ground_a = aggregate_mapa(ground, number_label)
    for th in thresholds:
        try:
            ap_score = ap(lst, th, ground) if len(lst) > 0 and len(ground) > 0 else 0.0
        except Exception:
            ap_score = 0.0

        # per-action mAP (skip class 0 if you intended that)
        try:
            mAP_action = sum([ap(lst_a[x+1], th, ground_a[x+1]) \
                            for x in range(number_label-1)])/(number_label-1)
        except Exception:
            mAP_action = 0.0

        try:
            f1_score, TP, FP, FN = f1(lst, th, ground)
        except Exception:
            f1_score, TP, FP, FN = 0.0, 0, 0, 0

        ap_list.append(ap_score)
        mAP_list.append(mAP_action)
        F1_list.append(f1_score)
        TP_list.append(TP)
        FP_list.append(FP)
        FN_list.append(FN)

    # overall 2D-AP (same logic you had)
    try:
        dAP = sum([ap(lst, (ratio+1)*0.05, ground) for ratio in range(20)])/20
    except Exception:
        dAP = 0.0

    return {
        'thresholds': thresholds,
        'ap_list': ap_list,
        'mAP_list': mAP_list,
        'F1_list': F1_list,
        'TP_list': TP_list,
        'FP_list': FP_list,
        'FN_list': FN_list,
        'dAP': dAP
    }

def find_closest_threshold_index(thresholds, target=0.5):
    """Return index of the threshold in `thresholds` closest to `target`."""
    if not thresholds:
        return 0
    best_idx = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - target))
    return best_idx

def sweep_grid(min_lengths, conf_thresholds, max_gaps,
               lst_original, ground_original,
               thresholds=[0.1, 0.3, 0.5, 0.7],
               number_label=52,
               save_csv_path=None,
               top_k_print=20):
    """
    Grid-search over (min_length, conf_thresh, max_gap).
    For each combo:
      - apply filters: length -> confidence -> merge
      - evaluate (using evaluation_return)
      - record: mean_F1, mAP_list, mAP_at_0.5, num_proposals_after_filter, dAP, etc.

    Returns:
      - sorted_results: list of dicts sorted by mAP_at_0.5 (descending).
    """
    # ensure evaluation_return is available in the namespace
    threshold_idx_for_05 = find_closest_threshold_index(thresholds, target=0.5)

    all_results = []

    total_runs = len(min_lengths) * len(conf_thresholds) * len(max_gaps)
    print(f"Running grid search: {total_runs} combinations ...")

    for ml, conf_t, mg in product(min_lengths, conf_thresholds, max_gaps):
        # copy originals
        lst = copy.deepcopy(lst_original)
        ground = copy.deepcopy(ground_original)

        # apply pipeline in exact order
        lst = filter_by_length(lst, min_length=ml)
        lst = filter_by_confidence(lst, threshold=conf_t)
        lst = merge_gap(lst, max_gap=mg)

        # evaluate
        metrics = evaluation_return(thresholds, lst, ground, number_label=number_label)

        # collect key metrics
        F1_list = metrics['F1_list']
        mAP_list = metrics['mAP_list']  # list of mAP for each threshold in `thresholds`
        # guard if list shorter/empty
        if len(mAP_list) == 0:
            mAP_at_05 = 0.0
        else:
            mAP_at_05 = mAP_list[threshold_idx_for_05]

        mean_F1 = sum(metrics['F1_list']) / len(metrics['F1_list']) if metrics['F1_list'] else 0.0

        all_results.append({
            'min_length': ml,
            'conf_thresh': conf_t,
            'max_gap': mg,
            'num_proposals_after_filter': len(lst),
            'mean_F1': mean_F1,
            'F1_list': F1_list,
            'ap_list': metrics['ap_list'],
            'mAP_list': mAP_list,
            'mAP_at_0.5': mAP_at_05,
            'dAP': metrics.get('dAP', 0.0),
            'ap_list': metrics['ap_list'],
            'TP_list': metrics['TP_list'],
            'FP_list': metrics['FP_list'],
            'FN_list': metrics['FN_list'],
        })

    # sort by mAP at 0.5 descending
    sorted_results = sorted(all_results, key=lambda r: r['mAP_at_0.5'], reverse=True)

    # Optionally save everything to CSV for offline analysis
    if save_csv_path:
        with open(save_csv_path+'.csv', 'w', newline='') as csvfile:
            fieldnames = ['min_length', 'conf_thresh', 'max_gap',
                          'num_proposals_after_filter', 'mean_F1', 'mAP_at_0.5', 'dAP', 'F1_list', 'ap_list','mAP_list']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for r in sorted_results:
                writer.writerow({
                    'min_length': r['min_length'],
                    'conf_thresh': r['conf_thresh'],
                    'max_gap': r['max_gap'],
                    'num_proposals_after_filter': r['num_proposals_after_filter'],
                    'mean_F1': f"{r['mean_F1']:.6f}",
                    'mAP_at_0.5': f"{r['mAP_at_0.5']:.6f}",
                    'dAP': f"{r['dAP']:.6f}",
                    'F1_list': ";".join([f"{v:.6f}" for v in r['F1_list']]),
                    'ap_list': ";".join([f"{v:.6f}" for v in r['ap_list']]),
                    'mAP_list': ";".join([f"{v:.6f}" for v in r['mAP_list']]) if r['mAP_list'] else ""
                })

    # print a ranked summary (top_k_print)
    rows = []

    # Header names
    # headers = [
    #     "Rank", "min_len", "conf", "max_gap", "#prop",
    #     "mAP@0.5", "mean_F1", "F1_per_threshold", "APs_per_threshold", "mAPs_per_threshold", "2D-AP"
    # ]
    headers = [
    "Rank", "min_len", "conf", "max_gap", "#prop",
    "mAP@0.5",
    "F1@0.1", "F1@0.3", "F1@0.5", "F1@0.7",
    "mean_F1",
    "APs_per_threshold", "mAPs_per_threshold", "2D-AP"
    ]



    for rank, r in enumerate(sorted_results[:top_k_print], start=1):
        # f1s = ", ".join([f"{v:.3f}" for v in r['F1_list']])
        aps = ", ".join([f"{v:.3f}" for v in r['ap_list']])
        mAPs_str = ", ".join([f"{v:.3f}" for v in r['mAP_list']]) if r['mAP_list'] else "[]"

        # rows.append([
        #     str(rank),
        #     str(r['min_length']),
        #     f"{r['conf_thresh']:.2f}",
        #     str(r['max_gap']),
        #     str(r['num_proposals_after_filter']),
        #     f"{r['mAP_at_0.5']:.3f}",
        #     f"{r['mean_F1']:.3f}",
        #     f1s,
        #     aps,
        #     mAPs_str,
        #     f"{r['dAP']:.3f}"
        # ])
        f1_01 = r['F1_list'][0] if len(r['F1_list']) > 0 else 0.0
        f1_03 = r['F1_list'][1] if len(r['F1_list']) > 1 else 0.0
        f1_05 = r['F1_list'][2] if len(r['F1_list']) > 2 else 0.0
        f1_07 = r['F1_list'][3] if len(r['F1_list']) > 3 else 0.0

        rows.append([
            str(rank),
            str(r['min_length']),
            f"{r['conf_thresh']:.2f}",
            str(r['max_gap']),
            str(r['num_proposals_after_filter']),
            f"{r['mAP_at_0.5']:.3f}",
            f"{f1_01:.3f}",
            f"{f1_03:.3f}",
            f"{f1_05:.3f}",
            f"{f1_07:.3f}",
            f"{r['mean_F1']:.3f}",
            aps,
            mAPs_str,
            f"{r['dAP']:.3f}"
        ])


    # Compute column widths (max width of header vs rows)
    col_widths = [
        max(len(headers[i]), max(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    # Build format string dynamically
    fmt = " | ".join([f"{{:<{w}}}" for w in col_widths])

    # Output result to screen AND text file
    output_lines = []

    output_lines.append("\nTop configurations ranked by mAP @ IoU=0.5:\n")
    output_lines.append(fmt.format(*headers))
    output_lines.append("-" * (sum(col_widths) + 3 * (len(col_widths) - 1)))

    for row in rows:
        output_lines.append(fmt.format(*row))

    # Print to console
    for line in output_lines:
        print(line)

    # Save to TXT file
    with open(save_csv_path+'.txt', "w") as f:
        for line in output_lines:
            f.write(line + "\n")

    print("\nSaved table to {save_csv_path}.txt")

    # also print best single config details
    best = sorted_results[0]
    print("\nBest configuration (by mAP @0.5):")
    print(f" min_length = {best['min_length']}, conf_thresh = {best['conf_thresh']}, max_gap = {best['max_gap']}")
    print(f" #proposals after filtering: {best['num_proposals_after_filter']}")
    print(f" mAP @ thresholds {thresholds}: {best['mAP_list']}")
    print(f" mAP @ 0.5 = {best['mAP_at_0.5']:.6f}")
    print(f" mean F1 across thresholds = {best['mean_F1']:.6f}")
    print(f" dAP (2D-AP averaged) = {best['dAP']:.6f}")

    return sorted_results

# -------------------------
# Example usage (append to your script)
# -------------------------
if __name__ == "__main__":
# I; work_dir/msg3d_ssnet_huber0.2-a1_AP-mAP_th-all/eval_AP_epoch1.txt
# II work_dir/pkummd/Window192/eval_AP_epoch1.txt
#III; work_dir/pkummd/msg3d_ssnet_128-64-35eporch/eval_AP_epoch1.txt

    path = 'work_dir/pkummd/STGCNpp_SSNet_Att_Dropout_W128/eval_AP_epoch40.txt'



    
    lst_orig, ground_orig = read_file(path)   # uses your read_file function

    # choose ranges to search
    min_lengths_to_try = [5]  # try 1..15
    conf_thresholds_to_try = [0.5]    # try 1..10
    # conf_thresholds_to_try = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # include 0.0 up to 0.8
    max_gaps_to_try = [5, 8, 10, 13, 15, 18, 20]                  # gap merging options

    # thresholds you evaluate mAP/F1 at (must include 0.5 or nearest will be chosen)
    THRESHOLDS = [0.1, 0.3, 0.5, 0.7]

    # run the grid search
    results_sorted = sweep_grid(min_lengths_to_try, conf_thresholds_to_try, max_gaps_to_try,
                                lst_orig, ground_orig,
                                thresholds=THRESHOLDS,
                                number_label=number_label,
                                save_csv_path="tune_gap",
                                top_k_print=20)
    target_min_len = 5
    target_conf = 0.50
    target_max_gap = 20

    target = next(
        r for r in results_sorted
        if r['min_length'] == target_min_len
        and abs(r['conf_thresh'] - target_conf) < 1e-9
        and r['max_gap'] == target_max_gap
    )

    print("\n=== Metrics AFTER postprocess ===")
    print(f"Only config: min_len={target_min_len}, conf={target_conf:.2f}, max_gap={target_max_gap}")
    print(f"#proposals after postprocess: {target['num_proposals_after_filter']}")
    print(f"2D-AP: {target['dAP']:.3f}\n")

    for th, apv, map_a, f1v, tp, fp, fn in zip(
        THRESHOLDS,
        target['ap_list'],
        target['mAP_list'],
        target['F1_list'],
        target['TP_list'],
        target['FP_list'],
        target['FN_list']
    ):
        print(f"Threshold {th:.2f}:")
        print(f"\tAP Score:      {apv:.3f}")
        print(f"\tmAP_action:    {map_a:.3f}")
        print(f"\tF1 Score:      {f1v:.3f}")
        print("\tConfusion matrix:")
        print(f"\t\t[{tp:>6}  {fn:>6}]")
        print(f"\t\t[{fp:>6}  {0:>6}]\n")

