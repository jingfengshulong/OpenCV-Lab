# 五条实用工作流：从图片实验到可复用代码

当前源码有 **139 个注册算子、10 类、15 张内置样图、25 份 JSON 示例配方**；图鉴另有 8 组、47 张参数对照卡，不重复计算子。完整参数及输入输出约束见[算子目录](../OPERATORS.md)。

按 [README 启动说明](../README.md#启动) 安装并启动（Windows 双击 run.bat；已装 uv 可运行 uv run app.py），打开 http://127.0.0.1:8765/ 。下面的命令都在项目根目录、已激活同一 Python 环境时运行；Windows 未激活环境时可将 python 换为 .venv\Scripts\python.exe。

**通用边界：** 静态 PNG/JPEG/BMP/WebP 或兼容单页 TIFF，≤12 MiB、每边 ≤4096、总计 ≤4,194,304 像素；16 位整数按 1/257 转 8 位、丢弃 alpha、不自动应用 EXIF 旋转。个别算子有更低上限。配方最多 16 步、64 KiB，只存配置不存图片。应用仅供本机使用，缓存不是备份；分享前检查导出的图片与报告内容。

## 1. 调好一张图片，带走可独立运行的代码

1. 「导入图片」或选内置样图，进入「效果图鉴」先比较默认效果。算子库可搜中文名、函数或参数名，如「核尺寸 cv2.GaussianBlur」，再确认实际目标名称。
2. 点名称替换选中步骤，点 ＋ 追加。选中步骤，在右栏调参、查看实际 OpenCV 调用和「查看本步 Python 实现」，用「当前步骤」与「最终结果」区分中间图和全流程输出。
3. 选中要复用的步骤并点击「导出本步」，下载输入 PNG、Python 脚本、单步 JSON 和所需参考 PNG。输入来自前面启用步骤的真实输出，不必然是最初的原图。右侧「↓ 数据 JSON」可保存流水线测量报告。按下载对话框的命令在新目录复跑：

       python lab.py input.png result.png --report report.json

   如果本步需要参考图，加 --template template.png；如需单独掩码输出，按对话框命令加 --mask mask.png。选择新输出文件名。顶栏「Python 代码」始终导出完整流水线，而「保存预览」保存当前查看的图。
4. 跨机继续调参时，保存配方与图片，或「下载实验包 ZIP」带走全流程素材、脚本、结果和报告；用「恢复实验包 ZIP」恢复本工具原始 ZIP（≤48 MiB），不执行包内脚本。

**动手例子：** 「示例配方 → 纹理与轮廓 · DCT → LoG」（也可「载入 JSON」选择 [dct-log.json](../recipes/dct-log.json)）。它依次执行灰度化、分块 DCT 重建、LoG 零交叉边缘。选第 2 步调横/纵保留频率后导出本步，对比网页与独立脚本结果。

## 2. 匹配实验：先决定比较亮度、纹理还是外形

| 目标 | 从这些算子入手 | 适用边界 |
| --- | --- | --- |
| 检查照明、尺度影响 | 局部对比度标准化、参考直方图匹配、定尺寸适配 · 模型输入 | 灰度或补边不保证忽略任意颜色和几何差异。 |
| 观察方向纹理 | [HOG 梯度方向直方图](http://127.0.0.1:8765/?demo=hog_cells)、[双图 HOG 描述子比较](http://127.0.0.1:8765/?demo=hog_compare) | 前者为梯度投票图，后者才是原生 L2-Hys 描述子比较；双图同尺寸，明确裁去不足整格区域。 |
| 比较纹理分布 | [双图 LBP 纹理直方图比较](http://127.0.0.1:8765/?demo=lbp_compare) | 同尺寸；256 类或循环均匀 10 类，可分区；白色是编码不同位置，不是距离热图。 |
| 比较外形 | [双图傅里叶轮廓描述子](http://127.0.0.1:8765/?demo=contour_fourier_compare)、双图剪影比较（Hu） | 可不同尺寸、独立阈值/极性；取最大外轮廓，不含孔洞、内部纹理，理想数学不变性不保证实际任意变换不变。 |
| 已配准双图的结构差异 | 双图结构相似度 SSIM | 同尺寸同位置，不是身份预测。 |

推荐图先调参数，再「导入图片」与「上传参考图」试自己的双图。如需统一几何，先分别处理查询和参考，不能把显示缩放当作配准；HOG/LBP 双图每图 ≤100 万像素，HOG 向量 ≤50 万元素，傅里叶/Hu 剪影每图 ≤150 万像素。

要从一对图扩展到参考图库，选中比较步骤并「导出本步」，取单步配方 step.json、实际查询图和一个参考目录：

    python rank_references.py step.json query.png references ranks.json
    # 可选：新建 PNG 排名联系表（JSON 不截断）
    python rank_references.py step.json query.png references ranks-sheet.json --sheet top.png --top-k 12

HOG 可选 --metric l2_distance（小优）；默认余弦大优。LBP 默认 Hellinger 小优，傅里叶/Hu 默认距离小优，SSIM 默认大优。工具只收一个启用比较步骤，采用同一配置逐图运行，不递归、不跟随链接、最多 256 张。错误或未定义分数不排有效名次，同分按名称稳定排列。JSON 保存实际报告和分数，默认不剔除与查询相同的文件，也不覆盖输出。可同时生成最多 24 张有效排名缩略图及查询图，放在同一图库外目录，按 JSON 名次核对精确名称/分数。传统基线不等于检索准确率评估或向量数据库；准确率需要另外准备独立、有标签的图库和查询集。

如需避免查询图自身占据第一名，可在排名时启用精确副本排除：

    python rank_references.py step.json query.png references ranks-filtered.json --exclude-query-copies --sheet filtered.png --top-k 12

查询文件本身或其硬链接（`same_file_as_query`）、与查询图文件字节完全相同的独立副本（`identical_query_bytes`）都不参与评分、排名或缩略图。JSON 仍列出这些行，状态为 `excluded`，名次和分数为 null；无效文件仍按原规则报错。最多 256 个候选的限制在排除前检查。即使解码后像素一致，不同编码或元数据的文件也不会按副本排除；此选项不判断近重复，也不在参考图之间去重。要判断是否找全匹配，仍需独立清单标注同次拍摄的分组和每个查询的全部正例。

## 3. 棋盘格检测 → 标定 K/D → 校正

1. 打开 [棋盘格内角点检测](http://127.0.0.1:8765/?demo=chessboard_corners)。内置图 10×7 方格对应 **9×6 内角点**，自己拍摄请按实际内角点数设置。检查完整检出及亚像素细化，使用「本步测量 CSV」或「↓ 数据 JSON」查看坐标。
2. 保存只含棋盘格检测的配方 chessboard.json。拍摄同一相机、焦距、分辨率、规格的多张棋盘照片，改变距离、位置和倾斜方向，覆盖图像边缘。
3. 批量检测，再从已有报告拟合（25 mm 方格边长换为实测值）：

       python batch.py chessboard.json "标定照片" "角点结果" --reports
       python calibrate_chessboard.py "角点结果/manifest.jsonl" camera.json --step 1 --square-size 25 --unit mm

   清单最多 250 行，至少 5 张不同有效视图、最多 60 张；无效/规格或尺寸不同的视图会跳过，过于退化的拟合会被拒绝。报告含完整 K、五系数 D、总体和逐视图 RMS（像素）；拟合内误差小不代表真实精度。
4. 打开 [标定校正 · 完整 K/D](http://127.0.0.1:8765/?demo=calibrated_lens)，点「导入标定 JSON」，上传同拍摄设置且尺寸完全一致的新图，或离线：

       python undistort_calibrated.py camera.json input.png corrected.png --border black --interpolation linear

   ≤100 万像素，不自动更改 K 或省略 k3。使用未参与拟合的独立照片验证，手动假定内参的「镜头校正 · 相机模型」不是实测标定。

## 4. 量化 ROI、剖面、几何和掩码

- 选「当前步骤」或「最终结果」，点「擦拭分析」，展开「像素强度剖面与矩形统计」，选择「水平行」「垂直列」「两点连线」、通道与坐标，下载「剖面 CSV」。不同尺寸图的对应采样不等于配准。坐标属于实际图，不是屏幕缩放。
- 选「矩形统计」测区域均值、总体标准差、最小/最大值及直方图，可「下载选区 JSON」。只测量不裁剪；真正裁剪请用「裁剪 ROI」和「在本步输入图上选取」。
- 几何测量试「轮廓几何测量」「椭圆拟合」「LSD 亚像素线段」，支持的步骤可「查看对象明细」「↓ 本步测量 CSV」。面积、长度为本步像素单位，不是未经标定的实物尺寸。
- [多孔支架掩码配方](../recipes/flange-mask-score.json)（阈值 → 闭运算 → 双图掩码评估）需要输入主图、同尺寸已对齐的人工标注。选上游阈值，用「参数扫描」对不同值读末步 IoU/Dice 等实际指标；未定义值不能当 0。评估依赖标注质量与对齐。

## 5. 批量重复配方、汇总及测量本机耗时

准备独立输入和新输出目录，可先用实际 [DCT-LoG 配方](../recipes/dct-log.json)：

    python batch.py recipes/dct-log.json "待处理图库" "处理结果" --reports
    python summarize_batch.py "处理结果/manifest.jsonl" "测量.csv"
    python benchmark_recipe.py recipes/dct-log.json input.png --warmup 2 --repeats 5 --output timings.json
    python benchmark_slider_recipe.py recipes/dct-log.json input.png --step 2 --param keep_x --values '[1,2,4,8]' --trials 1 --preview selected --output slider.json

批处理递归；双图加 --template ref.png（统一参考）或 --template-dir "标注"（同相对路径和完整文件名配对），二选一，不自动缩放。已有结果不覆盖，换配置用新结果目录，清单记录失败也记录成功。汇总从既有报表提取，不重算图像；单指标可用 --metric 3:iou（上述三步掩码评估配方例），几何对象用 --geometry。

benchmark_recipe 禁用预览缓存，分别测计算与 PNG 编码；benchmark_slider_recipe 核对同一调参序列在有/无可用前缀缓存的输出一致性并记录实际耗时（1–5 轮、2–12 个值）。不包含网页端到端延迟，不是 GPU 或跨机性能基准；复杂算子仍受原有边界限制。指定的 JSON 输出不覆盖旧文件；Windows shell 的 JSON 数组引号按实际终端调整。

---

**开发者复验：** [开发与测试](DEVELOPMENT.md) 中列出命令、依赖与浏览器路径设置。[交接报告](../HANDOFF.md) 的历史章节仅保留各阶段当时的验收范围。
