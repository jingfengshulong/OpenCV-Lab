// Export exactly the measured/painted objects from the accepted report.
// No arbitrary strings (including imported names or formulas) enter the CSV.
function geometryCsv(report, step) {
  if (!report || !Number.isSafeInteger(step) || step < 1) return null;
  if (report.op === "chessboard_corners") return chessboardCsv(report, step);
  if (report.op === "ellipse_fit" || report.op === "polar_lines")
    return geometryExtendedCsv(report, step);
  const circle = report.op === "circles";
  if (!circle && report.op !== "lines" && report.op !== "lsd") return null;
  const records = circle ? report.circles : report.segments;
  if (!Array.isArray(records) || report.drawn_count !== records.length) return null;

  const common = ["step", "object_index", "input_width_px", "input_height_px",
    "detected_count", "retained_count", "drawn_count", "detail_limit", "truncated"];
  const fields = circle
    ? ["center_x_px", "center_y_px", "radius_px", "diameter_px",
       "drawn_center_x_px", "drawn_center_y_px", "drawn_radius_px"]
    : ["start_x_px", "start_y_px", "end_x_px", "end_y_px", "length_px",
       "orientation_clockwise_from_x_mod180_deg",
       "drawn_start_x_px", "drawn_start_y_px", "drawn_end_x_px", "drawn_end_y_px"];
  const header = [...common, ...fields];
  const pair = (v) => Array.isArray(v) && v.length === 2 ? v : [undefined, undefined];
  const prefix = [step, ...pair(report.input_wh), report.detected_count,
    circle ? report.detected_count : report.retained_count,
    report.drawn_count, report.detail_limit, report.truncated ? 1 : 0];
  if (!prefix.every(v => Number.isFinite(v))) return null;

  const rows = [header.join(",")];
  for (const [i, obj] of records.entries()) {
    if (!obj || typeof obj !== "object") return null;
    const v = circle
      ? [...pair(obj.center_xy), obj.radius_px, obj.diameter_px,
         ...pair(obj.drawn_center_xy), obj.drawn_radius_px]
      : [...pair(obj.start_xy), ...pair(obj.end_xy), obj.length_px,
         obj.orientation_deg, ...pair(obj.drawn_start_xy), ...pair(obj.drawn_end_xy)];
    if (!v.every((n, j) => Number.isFinite(n) || (!circle && j === 5 && n === null)))
      return null;
    rows.push([prefix[0], i + 1, ...prefix.slice(1), ...v].join(","));
  }
  return "\uFEFF" + rows.join("\r\n") + "\r\n";
}
// Ellipses have one row per successful fit, not per attempted contour.
// Polar rows represent every examined peak, whether clipped for drawing or not.
function geometryExtendedCsv(report, step) {
  const ellipse = report.op === "ellipse_fit";
  const records = ellipse ? report.ellipses : report.polar_lines;
  if (!Array.isArray(records) || records.length !== (ellipse ? report.drawn_count : report.examined_count))
    return null;
  const pair = v => Array.isArray(v) && v.length === 2 ? v : [undefined, undefined];
  const counts = ellipse
    ? ["contour_count", "eligible_count", "examined_count", "drawn_count", "rejected_fit_count"]
    : ["detected_count", "examined_count", "drawn_count"];
  const values = ellipse
    ? ["contour_points", "contour_area_px2", "center_x_px", "center_y_px",
       "major_diameter_px", "minor_diameter_px", "major_orientation_clockwise_from_x_mod180_deg",
       "minor_major_ratio", "drawn_width_px", "drawn_height_px", "drawn_angle_deg"]
    : ["rho_px", "normal_angle_rad", "normal_angle_deg", "drawn",
       "drawn_start_x_px", "drawn_start_y_px", "drawn_end_x_px", "drawn_end_y_px"];
  const common = ["step", "object_index", "input_width_px", "input_height_px",
    ...counts, "detail_limit", "truncated"];
  const prefix = [...pair(report.input_wh), ...counts.map(k => report[k]),
    report.detail_limit, report.truncated ? 1 : 0];
  if (!prefix.every(Number.isFinite)) return null;
  const rows = [[...common, ...values].join(",")];
  let drawn = 0;
  for (const [i, obj] of records.entries()) {
    if (!obj || typeof obj !== "object") return null;
    let v, nullable;
    if (ellipse) {
      v = [obj.contour_points, obj.contour_area_px2, ...pair(obj.center_xy),
        obj.major_diameter_px, obj.minor_diameter_px, obj.major_orientation_deg,
        obj.minor_major_ratio, ...pair(obj.drawn_size_wh), obj.drawn_angle_deg];
      nullable = new Set([6]);
    } else {
      const undrawn = obj.drawn_start_xy === null && obj.drawn_end_xy === null;
      if (!undrawn) drawn++;
      v = [obj.rho_px, obj.normal_angle_rad, obj.normal_angle_deg, undrawn ? 0 : 1,
        ...(undrawn ? [null, null, null, null] : [...pair(obj.drawn_start_xy), ...pair(obj.drawn_end_xy)])];
      nullable = new Set(undrawn ? [4, 5, 6, 7] : []);
    }
    if (!v.every((n, j) => Number.isFinite(n) || (nullable.has(j) && n === null))) return null;
    rows.push([step, i + 1, ...prefix, ...v].join(","));
  }
  if (!ellipse && drawn !== report.drawn_count) return null;
  return "\uFEFF" + rows.join("\r\n") + "\r\n";
}
// Full checkerboard only: per-point index and row/column in the native detection list,
// not a globally identified physical corner across different source images.
function chessboardCsv(report, step) {
  const inRangeInteger = (v, lo, hi) => Number.isSafeInteger(v) && v >= lo && v <= hi;
  const pair = v => Array.isArray(v) && v.length === 2;
  if (!pair(report.input_wh) || !pair(report.pattern_inner_cols_rows)) return null;
  const [w, h] = report.input_wh, [cols, rows] = report.pattern_inner_cols_rows;
  if (![w,h].every(v => inRangeInteger(v, 1, 4096)) || w*h > 1_000_000 ||
      ![cols,rows].every(v => inRangeInteger(v, 3, 15))) return null;
  const expected = cols*rows, detected = report.detected_corners;
  const records = report.corners_xy;
  if (report.expected_corners !== expected || typeof report.found !== "boolean" ||
      !Array.isArray(records) || detected !== records.length ||
      (report.found ? detected !== expected || report.status !== "ok" :
        detected !== 0 || !["not_found","image_too_small","invalid_detection"].includes(report.status))) return null;
  const lines = ["step,point_index,detection_row_index,detection_col_index,input_width_px,input_height_px,pattern_inner_cols,pattern_inner_rows,expected_corners,detected_corners,x_px,y_px"];
  for (const [i, xy] of records.entries()) {
    if (!pair(xy) || !xy.every(Number.isFinite) ||
        xy[0] < 0 || xy[0] > w-1 || xy[1] < 0 || xy[1] > h-1) return null;
    lines.push([step,i+1,Math.floor(i/cols)+1,i%cols+1,w,h,cols,rows,expected,detected,...xy].join(","));
  }
  return "\uFEFF" + lines.join("\r\n") + "\r\n";
}
if (typeof module === "object") module.exports = geometryCsv;
