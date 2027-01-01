"""先注册基础算子，再注册扩展算子，向调用方提供统一、按定义排序的注册表。"""

from standard_ops import FUNCS as FUNCS
from standard_ops import OPS as OPS
from standard_ops import (
    automatic_threshold,
    clip_polar_line,
    morph_element,
    segment_record,
    template_peak,
)

BASE_KEYS = frozenset(OPS)
import explore_ops  # noqa: E402,F401

EXTRA_KEYS = tuple(k for k in OPS if k not in BASE_KEYS)

from pair_ops import HELPERS as HELPERS  # noqa: E402

PAIR_KEYS = tuple(HELPERS)
TERMINAL = {"sift", "akaze", "brisk", "match_lines"}
MEASURED = TERMINAL | {"register_pair", "pair_diff", "pair_hist"}
for key in (
    "orb",
    "corners",
    "circles",
    "lines",
    "polar_lines",
    "lsd",
    "components",
    "flood",
    "rotate",
    "measure",
    "distance_map",
    "template",
    "external_match",
    "otsu",
    "triangle",
):
    MEASURED.add(key)
    OPS[key]["measured"] = True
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
MEASURED.add("ellipse_fit")
OPS["ellipse_fit"]["measured"] = True

before_atlas = frozenset(OPS)
import atlas_ops  # noqa: E402,F401

ATLAS_KEYS = tuple(k for k in OPS if k not in before_atlas)
MEASURED.add("phase_shift")
OPS["phase_shift"]["measured"] = True

HELPERS["template"] = HELPERS["external_match"] = (template_peak,)
HELPERS["lines"] = HELPERS["lsd"] = (segment_record,)
HELPERS["polar_lines"] = (clip_polar_line,)
HELPERS["morphology"] = (morph_element,)
HELPERS["otsu"] = HELPERS["triangle"] = (automatic_threshold,)

from silhouette_ops import contour_panel, require_reference, silhouette  # noqa: E402

PAIR_KEYS += ("shape_compare",)
HELPERS["shape_compare"] = (require_reference, silhouette, contour_panel)
TERMINAL.add("shape_compare")
MEASURED.add("shape_compare")
OPS["shape_compare"].update(terminal=True, measured=True)

import fit_ops  # noqa: E402,F401

ATLAS_KEYS += ("fit_canvas",)
MEASURED.add("fit_canvas")
OPS["fit_canvas"]["measured"] = True

from kernel_ops import correlate_square  # noqa: E402

ATLAS_KEYS += ("custom_filter", "custom_filter5")
for key in ("custom_filter", "custom_filter5"):
    HELPERS[key] = (correlate_square,)
    MEASURED.add(key)
    OPS[key]["measured"] = True

from mask_metrics_ops import same_grid  # noqa: E402

PAIR_KEYS += ("mask_metrics",)
HELPERS["mask_metrics"] = (require_reference, same_grid)
TERMINAL.add("mask_metrics")
MEASURED.add("mask_metrics")
OPS["mask_metrics"].update(terminal=True, measured=True)

import ssim_ops  # noqa: E402,F401

PAIR_KEYS += ("ssim_map",)
HELPERS["ssim_map"] = (require_reference, same_grid)
TERMINAL.add("ssim_map")
MEASURED.add("ssim_map")
OPS["ssim_map"].update(terminal=True, measured=True)

import histogram_match_ops  # noqa: E402,F401

PAIR_KEYS += ("histogram_match",)
HELPERS["histogram_match"] = (require_reference,)
MEASURED.add("histogram_match")
OPS["histogram_match"].update(terminal=False, measured=True)

import notch_ops  # noqa: E402,F401

ATLAS_KEYS += ("notch_reject",)
MEASURED.add("notch_reject")
OPS["notch_reject"]["measured"] = True

import ecc_ops  # noqa: E402,F401
from pair_math import affine_with_overlap, overlap_gray_metrics  # noqa: E402

PAIR_KEYS += ("ecc_align",)
HELPERS["ecc_align"] = (
    require_reference,
    same_grid,
    overlap_gray_metrics,
    affine_with_overlap,
)
MEASURED.add("ecc_align")
OPS["ecc_align"].update(terminal=False, measured=True)

import noise_ops  # noqa: E402,F401

ATLAS_KEYS += ("seeded_noise",)

from psf_ops import discrete_psf  # noqa: E402

ATLAS_KEYS += ("psf_blur", "psf_restore")
HELPERS["psf_blur"] = HELPERS["psf_restore"] = (discrete_psf,)
MEASURED.add("psf_blur")
OPS["psf_blur"]["measured"] = True

import deltae_ops  # noqa: E402,F401

PAIR_KEYS += ("deltae76",)
HELPERS["deltae76"] = (require_reference, same_grid)
TERMINAL.add("deltae76")
MEASURED.add("deltae76")
OPS["deltae76"].update(terminal=True, measured=True)

PAIR_KEYS += ("mask_boundary",)
HELPERS["mask_boundary"] = (require_reference, same_grid)
TERMINAL.add("mask_boundary")
MEASURED.add("mask_boundary")
OPS["mask_boundary"].update(terminal=True, measured=True)

import landmark_ops  # noqa: E402,F401

PAIR_KEYS += ("landmark_affine",)
HELPERS["landmark_affine"] = (
    require_reference,
    overlap_gray_metrics,
    affine_with_overlap,
)
MEASURED.add("landmark_affine")
OPS["landmark_affine"].update(terminal=False, measured=True)

import topology_ops  # noqa: E402,F401

ATLAS_KEYS += ("contour_tree",)
TERMINAL.add("contour_tree")
MEASURED.add("contour_tree")
OPS["contour_tree"].update(terminal=True, measured=True)

ATLAS_KEYS += ("guo_hall",)
MEASURED.add("guo_hall")
OPS["guo_hall"].update(terminal=False, measured=True)

import rotated_crop_ops  # noqa: E402,F401

ATLAS_KEYS += ("rotated_crop", "triangle")
MEASURED.add("rotated_crop")
OPS["rotated_crop"]["measured"] = True

import guided_ops  # noqa: E402,F401

ATLAS_KEYS += ("guided_smooth",)
MEASURED.add("guided_smooth")
OPS["guided_smooth"]["measured"] = True

import mser_ops  # noqa: E402,F401

ATLAS_KEYS += ("mser_regions",)
TERMINAL.add("mser_regions")
MEASURED.add("mser_regions")
OPS["mser_regions"].update(
    terminal=True,
    measured=True,
    doc="https://docs.opencv.org/4.13.0/d3/d28/classcv_1_1MSER.html",
)

import tone_curve_ops  # noqa: E402,F401

ATLAS_KEYS += ("tone_curve", "polar_lines")
MEASURED.add("tone_curve")
OPS["tone_curve"]["measured"] = True

import contour_line_ops  # noqa: E402,F401

ATLAS_KEYS += ("contour_line",)
HELPERS["contour_line"] = (clip_polar_line,)
TERMINAL.add("contour_line")
MEASURED.add("contour_line")
OPS["contour_line"].update(terminal=True, measured=True)

import zero_cross_ops  # noqa: E402,F401

ATLAS_KEYS += ("zero_crossing",)
MEASURED.add("zero_crossing")
OPS["zero_crossing"]["measured"] = True

from dct_restore_ops import dct8_blocks  # noqa: E402

ATLAS_KEYS += ("dct_restore",)
HELPERS["dct_restore"] = (dct8_blocks,)
MEASURED.add("dct_restore")
OPS["dct_restore"]["measured"] = True

import lens_ops  # noqa: E402,F401

ATLAS_KEYS += ("lens_correct", "calibrated_lens")
HELPERS["calibrated_lens"] = (lens_ops.calibration_arrays, lens_ops.apply_model)
MEASURED.add("calibrated_lens")
OPS["calibrated_lens"]["measured"] = True
MEASURED.add("lens_correct")
OPS["lens_correct"]["measured"] = True

import chessboard_ops  # noqa: E402,F401

ATLAS_KEYS += ("chessboard_corners",)
TERMINAL.add("chessboard_corners")
MEASURED.add("chessboard_corners")
OPS["chessboard_corners"].update(terminal=True, measured=True)

import local_normalize_ops  # noqa: E402,F401

ATLAS_KEYS += ("local_normalize",)
MEASURED.add("local_normalize")
OPS["local_normalize"]["measured"] = True

import reconstruction_ops  # noqa: E402,F401

ATLAS_KEYS += ("morph_reconstruct",)
MEASURED.add("morph_reconstruct")
OPS["morph_reconstruct"]["measured"] = True

import morph_prominence_ops  # noqa: E402,F401

ATLAS_KEYS += ("morph_prominence",)
MEASURED.add("morph_prominence")
OPS["morph_prominence"]["measured"] = True

import detail_enhance_ops  # noqa: E402,F401

ATLAS_KEYS += ("detail_enhance",)
MEASURED.add("detail_enhance")
OPS["detail_enhance"]["measured"] = True

import nearest_seed_ops  # noqa: E402,F401

PAIR_KEYS += ("nearest_seed",)
HELPERS["nearest_seed"] = (require_reference, same_grid)
MEASURED.add("nearest_seed")
OPS["nearest_seed"].update(terminal=False, measured=True)

import hog_ops  # noqa: E402,F401

ATLAS_KEYS += ("hog_cells",)
TERMINAL.add("hog_cells")
MEASURED.add("hog_cells")
OPS["hog_cells"].update(terminal=True, measured=True)

import hog_compare_ops  # noqa: E402,F401

PAIR_KEYS += ("hog_compare",)
HELPERS["hog_compare"] = (require_reference, same_grid)
TERMINAL.add("hog_compare")
MEASURED.add("hog_compare")
OPS["hog_compare"].update(terminal=True, measured=True)

from lbp_compare_ops import uniform_lbp_lut  # noqa: E402
from shape_ops import lbp_codes  # noqa: E402

PAIR_KEYS += ("lbp_compare",)
HELPERS["texture_code"] = (lbp_codes,)
HELPERS["lbp_compare"] = (require_reference, same_grid, lbp_codes, uniform_lbp_lut)
TERMINAL.add("lbp_compare")
MEASURED.add("lbp_compare")
OPS["lbp_compare"].update(terminal=True, measured=True)

from contour_fourier_ops import contour_spectrum, resample_closed_contour  # noqa: E402

PAIR_KEYS += ("contour_fourier_compare",)
HELPERS["contour_fourier_compare"] = (
    require_reference,
    silhouette,
    contour_panel,
    resample_closed_contour,
    contour_spectrum,
)
TERMINAL.add("contour_fourier_compare")
MEASURED.add("contour_fourier_compare")
OPS["contour_fourier_compare"].update(terminal=True, measured=True)
