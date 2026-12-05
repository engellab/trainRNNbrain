"""The comparison and trend rules of sorscher_dog_read.py (rules entry 2026-11-29_0902) on hand-made fractions.

Run: python tests/test_sorscher_dog_rules.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "trainRNNbrain", "experiments_and_analysis"))
import sorscher_dog_read as rd  # noqa: E402


def main():
    """Assert each outcome of `compare` and `trend` once, including the separation and size conditions."""
    assert rd.compare([79, 75, 82], [20, 18, 30]) == "lower"
    assert rd.compare([79, 75, 82], [50, 52, 76]) == "unclear"   # 20+ points apart in the mean, but overlapping
    assert rd.compare([79, 75, 82], [74, 80, 77]) == "same"
    assert rd.compare([20, 18, 30], [79, 75, 82]) == "higher"
    assert rd.compare([79], [20, 18]) == "not testable"
    assert rd.trend([-3, -2.5, -4]) == "falling"
    assert rd.trend([0.5, -0.9, 0.1]) == "flat"
    assert rd.trend([-3, 0.5, -4]) == "mixed"
    assert rd.trend([2, 3, 2.1]) == "rising"
    print("sorscher_dog rules check passed")


if __name__ == "__main__":
    main()
