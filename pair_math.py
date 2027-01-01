"""被界面、批处理和独立脚本共用的双图计算函数。"""

import cv2
import numpy as np

from runtime import bgr, gray


def require_reference(ref):
    if ref is None:
        raise ValueError("请上传参考图或选用配对样例，脚本需 --template 参考图路径")
    return ref


def same_grid(a, ref):
    ref = require_reference(ref)
    if a.shape[:2] != ref.shape[:2]:
        raise ValueError("两图尺寸不同，请先配准或显式缩放到参考图尺寸")
    return ref


def overlap_gray_metrics(diff, valid):
    """Only measure 8-bit grayscale error on fully supported reference pixels."""
    overlap = diff[valid]
    mse = cv2.norm(overlap, cv2.NORM_L2SQR) / overlap.size if overlap.size else None
    rmse = float(np.sqrt(mse)) if mse is not None else None
    return dict(
        coverage=float(valid.mean()),
        valid_pixels=int(overlap.size),
        mae_gray=float(overlap.mean()) if overlap.size else None,
        mse_gray=mse,
        rmse_gray=rmse,
        psnr_gray_db=float(20 * np.log10(255.0 / rmse)) if rmse else None,
    )


def affine_with_overlap(a, ref, matrix, flags):
    def warp(img):
        return cv2.warpAffine(
            img,
            matrix,
            ref.shape[1::-1],
            flags=flags,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    aligned = warp(a)
    valid = warp(np.ones(a.shape[:2], np.float32)) >= 1.0
    diff = cv2.absdiff(gray(aligned), gray(ref))
    return aligned, overlap_gray_metrics(diff, valid)


def feature_input(a):
    h, w = a.shape[:2]
    if min(w, h) < 48 or w * h > 1_000_000:
        raise ValueError("特征图像短边至少 48 像素，每张最多 100 万像素，请先缩放")
    return gray(a)


def keypoint_map(a, detector, count):
    detected = detector.detect(feature_input(a), None)
    points = sorted(detected, key=lambda p: -p.response)[:count]
    if not points:
        raise ValueError("没有检测到关键点，请降低检测阈值或换用纹理更丰富的图")
    view = cv2.drawKeypoints(
        bgr(a),
        points,
        None,
        color=(16, 176, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return view, dict(
        size=[a.shape[1], a.shape[0]],
        detected_count=len(detected),
        count=len(points),
        fields=["x", "y", "size_px", "angle_deg", "response", "octave_raw"],
        points=[[*p.pt, p.size, p.angle, p.response, p.octave] for p in points],
    )


def correspond(a, ref, method, count, check, ratio, model, tolerance):
    # 坐标和变换方向固定为本步输入 → 参考图，误差单位为参考图像素。
    ref = require_reference(ref)
    left, right = feature_input(a), feature_input(ref)
    cv2.setRNGSeed(42)
    detector = {
        "SIFT": cv2.SIFT_create,
        "AKAZE": cv2.AKAZE_create,
        "BRISK": cv2.BRISK_create,
        "ORB": lambda: cv2.ORB_create(nfeatures=count),
    }[method]()

    def describe(g):
        kp = sorted(detector.detect(g, None), key=lambda p: -p.response)[:count]
        if len(kp) < 2:
            raise ValueError("关键点不足，试试其他检测器或换用有纹理的图")
        kp, des = detector.compute(g, kp)
        if des is None or len(des) < 2:
            raise ValueError("可用描述子不足，无法执行双近邻匹配")
        return kp, des

    p, x = describe(left)
    q, y = describe(right)
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm, crossCheck=False)
    pairs = bf.knnMatch(x, y, k=2)
    use_ratio, use_mutual = check != "互检", check != "比值"
    reverse = {m.queryIdx: m.trainIdx for m in bf.match(y, x)} if use_mutual else {}
    matches = []
    knn_pairs = zero_second = ratio_pass = mutual_pass = 0
    for pair in pairs:
        if len(pair) != 2:
            continue
        m, n = pair
        knn_pairs += 1
        zero_second += n.distance == 0
        # 两道筛选各以全部双近邻为分母；未启用项不计算。
        ratio_ok = not use_ratio or m.distance < ratio * n.distance
        mutual_ok = not use_mutual or reverse.get(m.trainIdx) == m.queryIdx
        if use_ratio and ratio_ok:
            ratio_pass += 1
        if use_mutual and mutual_ok:
            mutual_pass += 1
        if ratio_ok and mutual_ok:
            matches.append(m)
    matches.sort(key=lambda m: (m.distance, m.queryIdx, m.trainIdx))
    if not matches:
        raise ValueError("筛选后无匹配，请核对两图是否有共同纹理")
    src = np.float64([p[m.queryIdx].pt for m in matches])
    dst = np.float64([q[m.trainIdx].pt for m in matches])
    report = dict(
        method=method,
        norm="L2" if method == "SIFT" else "Hamming",
        model=model,
        source_size=list(left.shape[::-1]),
        reference_size=list(right.shape[::-1]),
        keypoints=[len(p), len(q)],
        knn_pairs=knn_pairs,
        zero_second_distance=zero_second,
        ratio_pass=ratio_pass if use_ratio else None,
        ratio_reject=knn_pairs - ratio_pass if use_ratio else None,
        mutual_pass=mutual_pass if use_mutual else None,
        mutual_reject=knn_pairs - mutual_pass if use_mutual else None,
        both_pass=len(matches) if use_ratio and use_mutual else None,
        candidates=len(matches),
        fields=["x", "y", "ref_x", "ref_y", "distance", "inlier", "error_px"],
    )
    matrix = None
    keep = [None] * len(matches)
    errors = [None] * len(matches)
    if model != "不估计":
        if len(matches) < 6:
            raise ValueError(f"仅 {len(matches)} 对候选，至少需要 6 对才能检验模型")
        if model == "单应":
            matrix, mask = cv2.findHomography(
                src, dst, cv2.RANSAC, tolerance, maxIters=2500, confidence=0.995
            )
        else:
            affine, mask = cv2.estimateAffine2D(
                src,
                dst,
                method=cv2.RANSAC,
                ransacReprojThreshold=tolerance,
                maxIters=2500,
                confidence=0.995,
            )
            if affine is not None:
                matrix = np.vstack((affine, [0.0, 0.0, 1.0]))
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            raise ValueError("RANSAC 找不到可靠模型，可能缺少对应点或点共线")
        h, w = left.shape
        corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        z = corners @ matrix[2, :2] + matrix[2, 2]
        if np.min(z) <= 1e-7 or abs(np.linalg.det(matrix)) < 1e-10:
            raise ValueError("变换退化或投影跨越无穷远，请更换对应点")
        projected = cv2.perspectiveTransform(src[:, None], matrix)[:, 0]
        error = np.linalg.norm(projected - dst, axis=1)
        ok = mask.ravel().astype(bool) & (error <= tolerance)
        if not np.isfinite(error).all() or ok.sum() < 6 or ok.mean() < 0.25:
            raise ValueError(
                f"模型不可靠，内点 {ok.sum()}/{len(matches)}，至少 6 对且占 25%"
            )
        for coords, image in ((src, left), (dst, right)):
            area = cv2.contourArea(cv2.convexHull(coords[ok].astype(np.float32)))
            if area < image.size * 0.005:
                raise ValueError("内点分布过于集中或近乎共线，请换用覆盖范围更广的纹理")
        keep = ok.tolist()
        errors = error.tolist()
        report.update(
            matrix=matrix.tolist(),
            inliers=int(ok.sum()),
            inlier_ratio=float(ok.mean()),
            rmse_px=float(np.sqrt(np.mean(error[ok] ** 2))),
            median_px=float(np.median(error[ok])),
        )
    report["matches"] = [
        [*s.tolist(), *d.tolist(), m.distance, k, e]
        for s, d, m, k, e in zip(src, dst, matches, keep, errors)
    ]
    return matrix, report
