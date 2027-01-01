# 维护指南：从调参预览到可复现的 Python

这里以“改一个算子，网页和导出脚本仍给出相同结果”为主线。启动方式见 [README](../README.md)，典型使用场景见[五条工作流](WORKFLOWS.md)，现有 **137 个算子**的接口见[算子目录](../OPERATORS.md)。算子数按注册 ID 统计，不包括同一算子的图鉴变体。

## 一次预览走过哪些代码？

1. **读图。** [前端 lab.js](../static/lab.js) 把原始文件发给 [app.py](../app.py) 的 `POST /api/upload`（参考图用 `/api/template`）。[runtime.decode](../runtime.py) 先用 Pillow 检查格式与尺寸，再用 OpenCV 解码；静态 PNG/JPEG/BMP/WebP 及受限单页 TIFF（标准方向、无额外通道、无符号 8/16 位灰度或 RGB、交错条带与常用无损压缩；解码后的位深和通道数还需核对 TIFF 标记），非空、至多 12 MiB、最长边 4096、最多 4,194,304 像素。16 位无符号图按 1/257 舍入为 8 位；输入透明度丢弃。服务返回随机 token 和用于显示的 PNG，而不是可重开的磁盘路径。
2. **选函数、调参数。** `GET /api/init` 从 [operators.py](../operators.py) 的 `OPS` 返回名称、参数规格、输入输出说明、实际调用和实现。页面把控件值写成版本 1 配方：`{"version":1,"steps":[{"op":"invert","params":{},"enabled":true}]}`。配方最多 16 步。独立校验走 `/api/recipe`；渲染时照样重新校验，不能只依赖前端控件。
3. **看哪一步。** `POST /api/render` 解析原图与参考图 token，调用 [engine.validate_recipe → pipeline → run](../engine.py)。禁用的步骤仍校验，但不执行。请求中的 `preview` 选显示的步骤（−1 表示末步），`focus` 选要看代码或掩码的步骤。响应包括 PNG、各步尺寸/通道/耗时及可选报告；后续步骤出错时，已取得的中间图可带警告返回，不能当作整条成功。步骤总览走单独的 `/api/step-previews`。
4. **带走结果。** `engine.script` 提取同一个注册函数、显式列出的辅助函数和共享 runtime，生成不依赖本仓库或 Web 服务的脚本；不会把 JS 滑块逻辑翻译成另一套算法。下载的脚本可用 `python lab.py input.png result.png` 重放，有外部参考时传 `--template`；用 `--report` 或适用时的 `--mask` 带走附加结果。[batch.py](../batch.py) 用 JSON 配方处理目录，[summarize_batch.py](../summarize_batch.py) 将一次批处理的 manifest 汇总为 CSV。

## 最小改动：加一个确定性的单图算子

- **照已有实现改，而不是另写预览。** 打开 [standard_ops.py](../standard_ops.py)：`invert(a)` 是无参数的完整例子，`gaussian(a, k, sigma)` 展示了带步长的参数。`@op` 同时登记规格和函数；函数名就是配方里的稳定 ID，形参必须依次为 `a`、声明的各参数、以及仅外部算子才有的 `template_image`。填真实的主函数、OpenCV 文档组、通道和输出说明。新增独立模块须在 [operators.py](../operators.py) 导入以触发注册，并仿同类算子补分组。
- **把影响像素的行为写清楚。** 灰度/BGR、阈值边界、坐标、插值或种子等必须能从实现、说明和配方重现。返回 uint8，不修改输入；声明“二值”的只输出 0/255。会新建画布时，分配前调用 `runtime.bounds`。不要偷偷读取 UI 状态、文件或网络。新增辅助函数列入 `HELPERS[id]`（包括所调用的非 runtime 辅助函数），否则在线预览可能正常，独立脚本却缺定义。
- **保留旧配方。** `engine.validate` 严格校验字段集合、枚举、范围和步长，并单独处理笔画或结构元素。改已有算子时，不要用“缺啥补啥”掩盖损坏的配方。参照 `perspective`、`external_match`、`corners`，只迁移**完整已知的旧字段集合**；分别测试旧版成功、部分字段或未知字段失败。
- **按输出选择扩展，不要默认全开。** 普通算子直接返回图。需报告时加入 `MEASURED` 并同步规格，返回 `(图, 报告字典)`；绘制掩码类 [mask_ops.py](../mask_ops.py) 返回 `(图, 报告, 掩码)`，通过 `MASK_KEYS` 区分。外部参考用 `external=True`，按算法显式检查参考图及尺寸；仅供观察的末步图按需加入 `TERMINAL` 并同步规格。`engine.advance_annotation` 也区分透明/叠加图和可继续处理的二值掩码。普通单图算子不需要这些标记。
- **旧配方专项。** `python -m pytest -q tests/test_original_recipes.py` 使用最初主分支实际 20 份配方的原始 JSON 和当时对应的内置图/参考图，可独立验证旧字段迁移、真实 API 载入/渲染、现行等价配方及下载脚本/数据复现。曾在同一 OpenCV 环境对照原始提交与当前实现：10 张旧样图及航图参考像素不变，20 份配方的 50 个实际步骤输出逐像素一致，旧报告字段保持一致，11 项报告增补字段。这个实测限于这些输入和该环境，不能冻结其他平台的视觉算法输出哈希；测试夹具只保留原配方和样图映射，不复制旧源码或外部数据。

**缓存不是验收条件。** [preview_cache.py](../preview_cache.py) 的 `_SAFE` 是显式白名单；新增算子默认不命中。只有整条配方均为启用的白名单算子、且存在合格前缀等条件满足时，预览才复用结果。要加入前，先用 [缓存测试](../tests/test_preview_cache.py) 验证命中/未命中像素和报告一致；实际使用参考图、现场掩码捕获或逐步观察的执行保留无缓存路径。不使用的参考图引用不进入单图缓存键，也不查询或延长其生命周期。

## 图鉴、目录与验证

[gallery.py](../gallery.py) 按注册 ID 自动生成基础卡；`RECOMMENDED` 选能看清效果的内置样图，`GROUPS` 才是同图对比的参数变体。双图示例在 `entry` 指定参考图，必要时在 `demo_refs` 构造。缩略卡不等于原尺寸输出。不要手改 OPERATORS.md：运行 `python -m tools.catalog` 重建，更新 README 等文档里的实际数量；只检查是否漂移用 `python -m tools.catalog --check`。

在项目根目录、已激活的开发环境执行；依赖用 `python -m pip install -r requirements-test.txt` 安装。

| 命令 | 证明什么 |
| --- | --- |
| `python -m tools.checks --quick` | 目录与本地文档链接一致，所有注册规格与函数签名匹配，检查器自身测试通过；不是像素回归。 |
| `python -m pytest -q tests/test_registry.py tests/test_gallery.py -k invert` | 最小示例：原图不被修改、灰度/彩色预览与脚本像素相同、完整导出 CLI 的结果与 API 一致。用新 ID 替换 invert，并另加能区分“正确算法”和“只是两边犯同一个错”的已知答案样例。 |
| `python -m tools.checks` | 目录、本地文档链接 + 全量 pytest。完整版和 quick 都检测 Node 单测与 Ruff 检查/格式；未安装时显示 SKIP。两者都不启动浏览器。 |
| `python -m tools.browser_suite` | 另起临时本地服务，用真实 Chromium 检查实验包恢复和参数扫描报告；`python -m tools.browser_suite workbench` 检查工作台。可设置 `CHROMIUM_PATH` 指向已安装的浏览器，运行器不自动下载。双图比较及搜索专项可执行 `python -m tools.browser_suite operator-search hog-compare lbp-compare contour-fourier`。浏览器测试应按算子 ID 精确定位，不依赖多关键词搜索后的第一行顺序。错误配方导入与原预览保留/恢复可运行 `python -m tools.browser_suite recipe-errors`。 |

**触屏专项。** `python -m tools.browser_suite touch-workflow` 在 Chromium 的 390×844 与 820×1180 触屏模拟中验证原生滑块触摸、ROI 双点、裁剪拖选、单步导出、焦点与页面宽度，并核对真实 PNG 和 ROI 数据。它不等同于 Android 真机、系统输入法或 Safari 验收；使用实际 CDP 触摸事件和带时间跨度的拖动轨迹，不以瞬间合成鼠标点击代替触屏。

**本地文档链接检查。** 单独运行 `python -m tools.check_docs`，也在 quick/full 检查中执行。只检查 README、HANDOFF、PROGRESS、OPERATORS、DEVELOPMENT、WORKFLOWS 六份维护文档的常见单行内联链接/图片（含百分号编码、尖括号路径及可选引号标题），本地 Markdown 的 ATX/Setext 标题片段采用常见 GitHub 风格 Unicode 小写、标点去除和重名后缀。忽略外站/其他 URI、代码围栏、缩进/行内代码和 HTML 注释；拒绝越出项目、符号链接或重定向路径。错误打印文档、行号和目标。非 Markdown 目标片段只检查文件，不验证行号等语义；引用式链接、复杂嵌套 Markdown/HTML 自定义锚点、多行链接不是此小型检查器的覆盖范围，不检查线上可达性。

**本地数据边界。** 默认地址为 `127.0.0.1:8765`，不应把本机服务当作有账号隔离的公网服务。上传原图只保存在服务进程内（最多 4 张）；[参考图缓存](../reference_cache.py) 最多 8 张且总计不超过 36 MiB，空闲两小时失效。标签页的 sessionStorage 记配方、文件名等信息和短期 token，不是像素备份；localStorage 的收藏和命名配方可跨会话保留。重启服务或逐出缓存后，旧 token 不能恢复图片。需要可搬走的完整实验时由用户主动下载实验包；ZIP 可含原图、参考图和报告，分享前检查内容。

### 重拍 README 示例图

当前 DCT 工作区和单步导出示例图由真实运行的本机工作台及 Playwright 捕获，仅使用内置方向织纹，不使用私人文件。安装 `requirements-test.txt` 和 Chromium 后，可在新的目录复现（如需固定 Chromium 路径，请设置 `CHROMIUM_PATH`）：

```sh
python -m tools.capture_readme --output readme-screens
```

脚本打开实际 DCT 示例、设置 2×4 保留范围并核对能量图，再运行灰度化→DCT 配方、打开实际第 2 步导出。输出两个 lossless WebP，不覆盖已有图；目视检查后再选择性复制到 `docs/images`。屏幕耗时读数随本机环境不同，不是性能基准。
