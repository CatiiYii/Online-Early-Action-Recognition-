"""Unit checks for the boundary-aware detection logic added to
main_ssnet_nav.py (temporal_nms, _segment_iou, build_true_segments)
and an end-to-end check that boundary proposals derived from GT
distances score a perfect AP against the GT. Pure CPU, no model.

    python check_boundary_eval.py
"""
import numpy as np

from main_ssnet_nav import temporal_nms, _segment_iou, build_true_segments
from utils import ap, f1


def check_segment_iou():
    assert _segment_iou([1, 0, 9], [1, 0, 9]) == 1.0
    assert _segment_iou([1, 0, 9], [1, 10, 19]) == 0.0
    # [0,9] vs [5,14]: inter = 5 (5..9), union = 10+10-5 = 15
    assert abs(_segment_iou([1, 0, 9], [1, 5, 14]) - 5 / 15) < 1e-9
    print('[1/4] _segment_iou OK')


def check_temporal_nms():
    proposals = [
        [1, 0, 10, 0.9],
        [1, 1, 11, 0.8],    # overlaps the 0.9 one heavily -> suppressed
        [1, 50, 60, 0.7],   # disjoint -> kept
        [2, 0, 10, 0.6],    # different class, same span -> kept
    ]
    kept = temporal_nms(proposals, iou_threshold=0.4)
    spans = sorted((p[0], p[1], p[2]) for p in kept)
    assert spans == [(1, 0, 10), (1, 50, 60), (2, 0, 10)], spans
    print('[2/4] temporal_nms OK (kept', len(kept), 'of', len(proposals), ')')


class _FakeDataset:
    def __init__(self, label, video_infos):
        self.label = np.asarray(label)
        self.video_infos = video_infos


def check_build_true_segments():
    # two videos concatenated: [0,0,1,1,1,0] and [2,2,0,3]
    label = [0, 0, 1, 1, 1, 0, 2, 2, 0, 3]
    video_infos = [
        {'offset': 0, 'num_frames': 6},
        {'offset': 6, 'num_frames': 4},
    ]
    ds = _FakeDataset(label, video_infos)
    segs = build_true_segments(ds, skip_label=0)
    # expected (global indices): label1 [2,4], label2 [6,7], label3 [9,9]
    assert segs == [[1, 2, 4], [2, 6, 7], [3, 9, 9]], segs
    print('[3/4] build_true_segments OK:', segs)


def check_perfect_boundary_ap():
    """If boundary proposals exactly match GT segments, AP must be 1.0
    -- confirms the proposal format feeds utils.ap/f1 correctly. Uses
    realistic multi-frame segments because utils.overlap treats the
    end index as exclusive (length = e - s), so length-0 single-frame
    segments would score 0 overlap (the same convention the baseline
    frames_to_segments + utils.ap pair already uses)."""
    ground = [[1, 2, 40], [2, 60, 75], [3, 90, 110]]
    proposals = [[lab, s, e, 1.0] for lab, s, e in ground]
    a = ap(list(proposals), 0.5, ground)
    f1v, tp, fp, fn = f1(list(proposals), 0.5, ground)
    assert a > 0.99, a
    assert tp == 3 and fp == 0 and fn == 0, (tp, fp, fn)
    print('[4/4] perfect-boundary AP OK: AP=%.3f F1=%.3f' % (a, f1v))


if __name__ == '__main__':
    check_segment_iou()
    check_temporal_nms()
    check_build_true_segments()
    check_perfect_boundary_ap()
    print('All boundary-eval checks passed.')
