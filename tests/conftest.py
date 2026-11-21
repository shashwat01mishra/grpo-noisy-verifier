"""Make the tier_a experiment importable (it is a script folder, not an installed package)."""
import os
import sys

TIER_A = os.path.join(os.path.dirname(__file__), "..", "experiments", "tier_a")
sys.path.insert(0, os.path.abspath(TIER_A))
