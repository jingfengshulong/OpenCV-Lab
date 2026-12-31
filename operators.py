"""先注册基础算子，再注册扩展算子，向调用方提供统一、按定义排序的注册表。"""

from standard_ops import FUNCS as FUNCS
from standard_ops import OPS as OPS

BASE_KEYS = frozenset(OPS)
import explore_ops  # noqa: E402,F401

EXTRA_KEYS = tuple(k for k in OPS if k not in BASE_KEYS)

from pair_ops import HELPERS as HELPERS  # noqa: E402

PAIR_KEYS = tuple(HELPERS)
TERMINAL = {"sift", "akaze", "brisk", "match_lines"}
MEASURED = TERMINAL | {"register_pair", "pair_diff", "pair_hist"}
for key in PAIR_KEYS:
    OPS[key]["terminal"] = key in TERMINAL
    OPS[key]["measured"] = key in MEASURED

from mask_ops import MASK_HELPERS  # noqa: E402

MASK_KEYS = tuple(MASK_HELPERS)
HELPERS.update(MASK_HELPERS)
MEASURED.update(MASK_KEYS)
for key in MASK_KEYS:
    OPS[key].update(paint=True, measured=True)

before_shape = frozenset(OPS)
import shape_ops  # noqa: E402,F401

SHAPE_KEYS = tuple(k for k in OPS if k not in before_shape)

before_atlas = frozenset(OPS)
import atlas_ops  # noqa: E402,F401

ATLAS_KEYS = tuple(k for k in OPS if k not in before_atlas)
MEASURED.add("phase_shift")
OPS["phase_shift"]["measured"] = True
