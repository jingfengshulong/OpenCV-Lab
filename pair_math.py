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


def feature_input(a):
    h, w = a.shape[:2]
    if min(w, h) < 48 or w * h > 1_000_000:
        raise ValueError("特征图像短边至少 48 像素，每张最多 100 万像素，请先缩放")
    return gray(a)


def keypoint_map(a, detector, count):
    points = sorted(detector.detect(feature_input(a), None), key=lambda p: -p.response)[
        :count
    ]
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
    reverse = (
        {m.queryIdx: m.trainIdx for m in bf.match(y, x)} if check != "比值" else {}
    )
    matches = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        m, n = pair
        if check != "互检" and not m.distance < ratio * n.distance:
            continue
        if check != "比值" and reverse.get(m.trainIdx) != m.queryIdx:
            continue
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
