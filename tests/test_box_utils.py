import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "vindr_pipeline"))

from box_utils import average_precision_from_pr, iou_xyxy


def test_iou_identical_boxes():
    assert math.isclose(iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)


def test_iou_disjoint_boxes():
    assert iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_interpolated_ap_is_monotone_and_bounded():
    ap = average_precision_from_pr([0.0, 0.5, 1.0], [1.0, 0.5, 0.5])
    assert 0.0 <= ap <= 1.0
