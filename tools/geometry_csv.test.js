"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const geometryCsv = require("../static/geometry-csv.js");

const common = {
  input_wh: [320, 240], detected_count: 303, drawn_count: 300,
  detail_limit: 300, truncated: true,
};
test("circle CSV includes the full reported cap and exact report values", () => {
  const rec = {center_xy: [12.125, 5.75], radius_px: 4.55, diameter_px: 9.1,
    drawn_center_xy: [12, 6], drawn_radius_px: 5};
  const r = {op: "circles", ...common, circles: Array.from({length: 300}, () => ({...rec}))};
  const before = structuredClone(r);
  const rows = geometryCsv(r, 3).split("\r\n");
  assert.equal(rows.length, 302);
  assert.equal(rows[0], "\uFEFFstep,object_index,input_width_px,input_height_px,detected_count,retained_count,drawn_count,detail_limit,truncated,center_x_px,center_y_px,radius_px,diameter_px,drawn_center_x_px,drawn_center_y_px,drawn_radius_px");
  assert.equal(rows[1], "3,1,320,240,303,303,300,300,1,12.125,5.75,4.55,9.1,12,6,5");
  assert.equal(rows[300], "3,300,320,240,303,303,300,300,1,12.125,5.75,4.55,9.1,12,6,5");
  assert.deepEqual(r, before);
});

for (const op of ["lines", "lsd"]) {
  test(op + " preserves negative coordinates, subpixels and undefined direction", () => {
    const rec = {start_xy: [-0.125, 0.5], end_xy: [0.25, 1.25], length_px: 0.8385254915624212,
      orientation_deg: 63.43494882292201, drawn_start_xy: [0, 0], drawn_end_xy: [0, 1]};
    const r = {op, ...common, drawn_count: 2, retained_count: 4, segments: [rec,
      {...rec, end_xy: rec.start_xy, length_px: 0, orientation_deg: null, drawn_end_xy: rec.drawn_start_xy}]};
    const rows = geometryCsv(r, 1).split("\r\n");
    assert.match(rows[0], /length_px,orientation_clockwise_from_x_mod180_deg,drawn_start_x_px/);
    assert.equal(rows[1], "1,1,320,240,303,4,2,300,1,-0.125,0.5,0.25,1.25,0.8385254915624212,63.43494882292201,0,0,0,1");
    assert.equal(rows[2], "1,2,320,240,303,4,2,300,1,-0.125,0.5,-0.125,0.5,0,,0,0,0,0");
  });
}
test("empty and unsupported reports; invalid geometry cannot export spreadsheet-active text", () => {
  const r = {...common, op: "circles", detected_count: 0, drawn_count: 0, truncated: false, circles: []};
  assert.equal(geometryCsv(r, 1).split("\r\n").length, 2);
  assert.equal(geometryCsv({...r, op: "unknown"}, 1), null);
  assert.equal(geometryCsv(r, 0), null);
  assert.equal(geometryCsv({...r, drawn_count: 1}, 1), null);
  const obj = {center_xy: ["=1+1", 1], radius_px: 4, diameter_px: 8,
    drawn_center_xy: [0, 1], drawn_radius_px: 4};
  assert.equal(geometryCsv({...r, drawn_count: 1, circles: [obj]}, 1), null);
});

test("ellipse CSV keeps the native float rotated rectangle, nullable major angle, and rejected attempt count", () => {
  const obj = {contour_points: 90, contour_area_px2: 200, center_xy: [0.25, 9.75],
    major_diameter_px: 10.5, minor_diameter_px: 10.5, major_orientation_deg: null,
    minor_major_ratio: 1, drawn_size_wh: [10.5, 10.5], drawn_angle_deg: 41.125};
  const r = {op: "ellipse_fit", input_wh: [320, 240], contour_count: 5, eligible_count: 4,
    examined_count: 2, drawn_count: 1, rejected_fit_count: 1, detail_limit: 2, truncated: true, ellipses: [obj]};
  const rows = geometryCsv(r, 5).split("\r\n");
  assert.match(rows[0], /rejected_fit_count,detail_limit,truncated,contour_points,contour_area_px2/);
  assert.match(rows[0], /major_orientation_clockwise_from_x_mod180_deg,minor_major_ratio,drawn_width_px,drawn_height_px,drawn_angle_deg$/);
  assert.equal(rows[1], "5,1,320,240,5,4,2,1,1,2,1,90,200,0.25,9.75,10.5,10.5,,1,10.5,10.5,41.125");
  assert.equal(geometryCsv({...r, drawn_count: 0, ellipses: []}, 1).split("\r\n").length, 2);
  assert.equal(geometryCsv({...r, ellipses: [{...obj, drawn_angle_deg: "=-1"}]}, 1), null);
});

test("polar CSV includes examined but undrawn peaks without inventing endpoints or lengths", () => {
  const obj = {rho_px: -3.5, normal_angle_rad: 2.25, normal_angle_deg: 128.91550390443524,
    drawn_start_xy: [0, 5], drawn_end_xy: [12, 19]};
  const r = {op: "polar_lines", input_wh: [320, 240], detected_count: 4,
    examined_count: 2, drawn_count: 1, detail_limit: 2, truncated: true,
    polar_lines: [obj, {...obj, drawn_start_xy: null, drawn_end_xy: null}]};
  const rows = geometryCsv(r, 1).split("\r\n");
  assert.match(rows[0], /detected_count,examined_count,drawn_count,detail_limit,truncated,rho_px,normal_angle_rad,normal_angle_deg,drawn,/);
  assert.ok(!rows[0].includes("length"));
  assert.equal(rows[1], "1,1,320,240,4,2,1,2,1,-3.5,2.25,128.91550390443524,1,0,5,12,19");
  assert.equal(rows[2], "1,2,320,240,4,2,1,2,1,-3.5,2.25,128.91550390443524,0,,,,");
  assert.equal(geometryCsv({...r, drawn_count: 2}, 1), null);
  assert.equal(geometryCsv({...r, polar_lines: [obj, {...obj, drawn_end_xy: null}]}, 1), null);
  assert.equal(geometryCsv({...r, examined_count: 0, drawn_count: 0, polar_lines: []}, 1).split("\r\n").length, 2);
});

const board = {
  op: "chessboard_corners", input_wh: [320, 240], pattern_inner_cols_rows: [9,6],
  found: true, status: "ok", expected_corners: 54, detected_corners: 54,
  corners_xy: Array.from({length: 54}, (_,i) => [23.125+(i%9)*18.25, 40.5+Math.floor(i/9)*18.125]),
};
test("chessboard CSV preserves all native coordinates and one-based detection-list rows and columns", () => {
  const before = structuredClone(board);
  const rows = geometryCsv(board, 4).split("\r\n");
  assert.equal(rows.length, 56);
  assert.equal(rows[0], "\uFEFFstep,point_index,detection_row_index,detection_col_index,input_width_px,input_height_px,pattern_inner_cols,pattern_inner_rows,expected_corners,detected_corners,x_px,y_px");
  assert.equal(rows[1], "4,1,1,1,320,240,9,6,54,54,23.125,40.5");
  assert.equal(rows[10], "4,10,2,1,320,240,9,6,54,54,23.125,58.625");
  assert.equal(rows[54], "4,54,6,9,320,240,9,6,54,54,169.125,131.125");
  assert.deepEqual(board,before);
});
test("chessboard failure exports a header only; partial/malformed data never exports", () => {
  const failed = {...board, found:false, status:"not_found", detected_corners:0, corners_xy:[]};
  for (const status of ["not_found","image_too_small","invalid_detection"])
    assert.equal(geometryCsv({...failed,status}, 1).split("\r\n").length,2);
  for (const malformed of [
    {...board, found:false}, {...board, status:"not_found"}, {...failed, status:"ok"},
    {...board, expected_corners:53}, {...board, detected_corners:53},
    {...board, corners_xy:board.corners_xy.slice(0,53), detected_corners:53},
    {...board,input_wh:[0,240]}, {...board,input_wh:[4096,4096]},
    {...board,pattern_inner_cols_rows:[2,6]}, {...board,pattern_inner_cols_rows:[9.5,6]},
    {...board,corners_xy:[["=1+1",1], ...board.corners_xy.slice(1)]},
    {...board,corners_xy:[[Infinity,1], ...board.corners_xy.slice(1)]},
    {...board,corners_xy:[[320,1], ...board.corners_xy.slice(1)]},
    {...board,corners_xy:[[1,-1], ...board.corners_xy.slice(1)]}
  ]) assert.equal(geometryCsv(malformed,1),null);
});
