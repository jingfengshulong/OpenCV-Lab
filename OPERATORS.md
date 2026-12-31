# 算子参考

共 102 个算子。函数链接指向 OpenCV 4.13 官方对应分组。参数名对应配方 JSON 和导出脚本中的 Python 包装函数。

## 颜色与亮度

### 灰度化 · `grayscale`

[cv2.cvtColor](https://docs.opencv.org/4.13.0/d8/d01/group__imgproc__color__conversions.html)　灰度或 BGR → 灰度

按亮度权重合并 BGR 三通道，灰度输入直接保留。

### 颜色通道 · `channel`

[cv2.extractChannel](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

把指定通道显示为灰度。HSV 色相 H 从 0–179 拉伸至 0–255。

- **通道** `channel`　B / G / R / H / S / V / Lab-L / Lab-a / Lab-b，默认 S。S 是饱和度，V 是明度。Lab 的 a、b 编码相对色度。

### HSV 选色 · `hsv_mask`

[cv2.inRange](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 二值

提取给定 HSV 范围。色相起点大于终点时跨过 179 回到 0，适合选红色。

- **色相起点** `h1`　0–179，步长 1，默认 170。H 每单位约 2°。
- **色相终点** `h2`　0–179，步长 1，默认 10。包含端点。
- **最低饱和度** `s`　0–255，步长 1，默认 100。提高可排除灰白色。
- **最低明度** `v`　0–255，步长 1，默认 65。提高可排除暗部。

### 灰度直方图 · `histogram`

[cv2.calcHist](https://docs.opencv.org/4.13.0/d6/dc7/group__imgproc__hist.html)　灰度或 BGR → BGR

绘制 512×256 的灰度频数图，左暗右亮，高度按最大值缩放。后续步骤处理图表。

- **分箱数** `bins`　16 / 32 / 64 / 128 / 256，默认 64。更多分箱显示更细的灰度分布。
- **纵轴** `axis`　线性 / 对数，默认 对数。对数可突出低频灰度。

### 直方图均衡化 · `equalize`

[cv2.equalizeHist](https://docs.opencv.org/4.13.0/d6/dc7/group__imgproc__hist.html)　灰度或 BGR → 灰度

转灰度后按累计分布重新映射亮度，增强全局对比。

### 局部均衡 CLAHE · `clahe`

[cv2.createCLAHE](https://docs.opencv.org/4.13.0/d6/dc7/group__imgproc__hist.html)　灰度或 BGR → 同输入

在灰度或 Lab 的 L 通道分块均衡，限制局部对比放大。

- **对比度限制** `clip`　0.5–12，步长 0.5，默认 2.0。值越大，允许局部直方图峰值越高。
- **每轴分块数** `tiles`　2–32，步长 1，默认 8。分块越多，越关注小范围变化。

### 伽马校正 · `gamma_curve`

[cv2.LUT](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

按 255 × (通道值 / 255)^γ 映射。

- **指数 γ** `gamma`　0.05–4，步长 0.05，默认 0.65。小于 1 提亮中间调，大于 1 压暗。

### 线性亮度与对比 · `contrast`

[cv2.addWeighted](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

输出为原值乘增益再加偏移，裁剪到 0–255。

- **增益** `gain`　0–3，步长 0.05，默认 1.2。斜率控制对比度，过高会损失高光。
- **偏移** `offset`　-255–255，步长 1，默认 5。正值提亮，负值压暗。

### 反色 · `invert`

[cv2.bitwise_not](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

每通道用 255 减原值，也可交换二值图前景与背景。

### 伪彩映射 · `palette`

[cv2.applyColorMap](https://docs.opencv.org/4.13.0/d3/d50/group__imgproc__colormap.html)　灰度或 BGR → BGR

以灰度查颜色表，适合观察距离或强度变化。

- **色表** `palette`　VIRIDIS / TURBO / INFERNO / JET / BONE，默认 VIRIDIS。色表只改变灰度的显示颜色。

### 色相与饱和度 · `tint`

[cv2.cvtColor](https://docs.opencv.org/4.13.0/d8/d01/group__imgproc__color__conversions.html)　灰度或 BGR → BGR

在 HSV 中循环平移色相并调节饱和度，保留明度，再转回 BGR。灰度图无色相可变。

- **色相偏移 °** `degrees`　-180–180，步长 2，默认 40。每 2° 对应 OpenCV 的 1 个 H 单位，超过范围环绕。
- **饱和度倍率** `saturation`　0–3，步长 0.05，默认 1.1。0 去色，超过 255 的饱和度会截断。

### 灰世界白平衡 · `white_balance`

[cv2.mean](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → BGR

假设全图平均颜色中性，按三通道均值调节增益。大面积单色场景可能产生色偏。

- **校正强度 %** `strength`　0–100，步长 1，默认 90。0 保留输入；100 采用估计增益。
- **增益上限** `limit`　1–5，步长 0.1，默认 2.0。防止近空通道被过度放大。

### 归一化色度 · `chromaticity`

[cv2.divide](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → BGR

用各通道占 B+G+R 的比例表示颜色。可削弱整体亮度差异，也会放大暗部噪声。

- **最低亮度和** `floor`　0–765，步长 1，默认 30。通道和低于此值的像素置黑。纯黑始终为黑。

### 色彩空间并排图 · `color_atlas`

[cv2.cvtColor](https://docs.opencv.org/4.13.0/d8/d01/group__imgproc__color__conversions.html)　灰度或 BGR → 灰度

三张 256×256 的灰度缩略图从左到右显示编码通道，几何比例会改变。HSV 的 H 放大到 0–255。

- **通道顺序** `space`　HSV / Lab / YCrCb / BGR，默认 Lab。依次为 H/S/V、L/a/b、Y/Cr/Cb 或 B/G/R。色度中点约为 128。

### Lab 色距选区 · `lab_key`

[cv2.cvtColor](https://docs.opencv.org/4.13.0/d8/d01/group__imgproc__color__conversions.html)　灰度或 BGR → 二值

用浮点 CIELAB 空间的欧氏距离选择近似色。适合背景色稳定的图片，反光可能超出色距。

- **目标 R** `red`　0–255，步长 1，默认 32。目标红色分量。
- **目标 G** `green`　0–255，步长 1，默认 137。目标绿色分量。
- **目标 B** `blue`　0–255，步长 1，默认 146。目标蓝色分量。
- **色距上限** `delta`　0–180，步长 1，默认 30。保留 ΔE76 不超过此值的像素，不等价于 ΔE2000。

### 分位拉伸 · `percent_stretch`

[cv2.LUT](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

按通道剪去极暗、极亮尾部后线性拉伸，减轻离群像素影响。独立拉伸可能改变色相。

- **低端截去 (%)** `low`　0–20，步长 0.5，默认 2。此分位以下映射到 0。
- **高端截去 (%)** `high`　0–20，步长 0.5，默认 2。上尾映射到 255。上下分位相同则保留该通道。

### 重排颜色平面 · `mix_planes`

[cv2.mixChannels](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → BGR

灰度先扩展至 BGR。逐平面复制，允许重复同一通道或填零。默认交换红蓝。

- **输出 B** `blue`　B / G / R / 零，默认 R。选择该输出平面的来源。零对应 fromTo 的负索引。
- **输出 G** `green`　B / G / R / 零，默认 G。选择该输出平面的来源。零对应 fromTo 的负索引。
- **输出 R** `red`　B / G / R / 零，默认 B。选择该输出平面的来源。零对应 fromTo 的负索引。

### 选区颜色反向投影 · `backproject`

[cv2.calcBackProject](https://docs.opencv.org/4.13.0/d6/dc7/group__imgproc__hist.html)　灰度或 BGR → 灰度

以矩形 ROI 的 HSV 色相与饱和度联合直方图为模型。按最大箱计数缩放至 255，越亮表示该颜色在选区越常见。灰度图无色彩区分。

- **左边界 %** `x`　0–99.9999，步长 0.0001，默认 35。相对于当前图像宽度，从左侧算起。
- **上边界 %** `y`　0–99.9999，步长 0.0001，默认 25。相对于当前图像高度，从上方算起。
- **区域宽度 %** `width`　0.0001–100，步长 0.0001，默认 25。左边界加宽度不能超过 100。
- **区域高度 %** `height`　0.0001–100，步长 0.0001，默认 35。上边界加高度不能超过 100。
- **色相分箱数** `bins`　2–90，步长 1，默认 24。H 范围 [0,180)，S 范围 [0,256) 固定 16 箱。分箱多则颜色容差小。

## 滤波与增强

### 高斯模糊 · `gaussian`

[cv2.GaussianBlur](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

用高斯加权平均抑制细小纹理与噪声。

- **核尺寸** `k`　3–51，步长 2，默认 9。奇数边长，越大覆盖的邻域越宽。
- **标准差 σ** `sigma`　0–20，步长 0.1，默认 2.0。越大越平滑，0 表示根据核尺寸估算。

### 均值滤波 · `average`

[cv2.blur](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

邻域中每个像素等权，平滑同时会模糊边界。

- **核尺寸** `k`　3–51，步长 2，默认 7。奇数边长，越大覆盖的邻域越宽。

### 中值滤波 · `median`

[cv2.medianBlur](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

以邻域中位数替代中心像素，常用于去椒盐噪声。

- **核尺寸** `k`　3–21，步长 2，默认 5。奇数边长，越大覆盖的邻域越宽。

### 双边滤波 · `bilateral`

[cv2.bilateralFilter](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

结合空间距离和像素差异加权，尽量保留边界。

- **核尺寸** `k`　3–13，步长 2，默认 7。奇数边长，越大覆盖的邻域越宽。
- **颜色标准差** `color`　1–200，步长 1，默认 55。越大越容易混合颜色差异大的点。
- **空间标准差** `space`　1–80，步长 1，默认 8。越大越重视核内较远的点。

### 反锐化掩模 · `sharpen`

[cv2.addWeighted](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

将原图与高斯模糊图的差异加回原图以增强细节。

- **模糊范围** `sigma`　0.5–5，步长 0.5，默认 2.0。提高会增强更宽的边缘。
- **锐化强度** `amount`　0–4，步长 0.1，默认 1.2。过大会产生光晕或放大噪声。

### 非局部均值去噪 · `nlmeans`

[cv2.fastNlMeansDenoising](https://docs.opencv.org/4.13.0/d1/d79/group__photo__denoise.html)　灰度或 BGR → 灰度

按相似图块加权灰度像素，模板固定为 5×5，限 100 万像素。

- **去噪强度 h** `strength`　1–50，步长 1，默认 10。值越大越能抹去噪声，也可能损失纹理。
- **搜索窗边长 px** `window`　7–25，步长 2，默认 13。奇数，越大可比较更多图块。

### 傅里叶幅度谱 · `spectrum`

[cv2.dft](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

二维灰度频谱，直流分量移至中心。亮点表示强周期分量，按 log(1+幅度) 归一化。

- **均值** `dc`　去除 / 保留，默认 去除。去均值可减弱中心亮点，使弱周期更明显。
- **窗函数** `window`　汉宁 / 无，默认 汉宁。汉宁窗减弱边界不连续引起的频谱泄漏。

### 频域高低通 · `frequency`

[cv2.idft](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

灰度频谱乘高斯权重后逆变换，边界视为周期延拓。高通取绝对值显示。

- **模式** `mode`　低通 / 高通，默认 低通。低通保留缓慢变化，高通突出细节。
- **频率标准差 %** `cutoff`　1–100，步长 1，默认 12。相对于奈奎斯特频率。值越大，低通保留的细节越多。
- **结果增益** `gain`　0.1–6，步长 0.1，默认 1.0。放大逆变换绝对值，超过 255 截断。

### 单尺度 Retinex · `retinex`

[cv2.log](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

用灰度与其高斯平滑结果的对数差强调相对反射变化，零响应显示为中灰。边缘可能出现光晕。

- **背景尺度 σ · px** `sigma`　1–35，步长 1，默认 12。值越大，保留的中尺度结构越多。
- **对数差增益** `gain`　10–300，步长 1，默认 100。放大自然对数差后加 128，再截断到 8 位。

### 平场光照校正 · `flat_field`

[cv2.divide](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

灰度图除以大窗口局部均值，适合浅色纸张的渐变阴影。窗口应宽于笔画。

- **核尺寸** `k`　3–201，步长 2，默认 61。奇数边长，越大覆盖的邻域越宽。
- **背景目标灰度** `target`　10–255，步长 1，默认 205。均匀非黑区域映射到此亮度，极暗区域可能放大噪声。

### Gabor 方向纹理 · `gabor`

[cv2.getGaborKernel](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

用零均值 Gabor 核提取指定方向与周期的灰度纹理。绝对响应按本图范围归一化。

- **法线角度 °** `angle`　0–175，步长 5，默认 0。0° 对竖条敏感，90° 对横条敏感。
- **波长 px** `period`　3–32，步长 1，默认 10。设为相邻条纹间距附近以增强响应。
- **包络 σ · px** `sigma`　1–10，步长 1，默认 5。越大涵盖的条纹越多，核固定 31×31。

### 局部标准差 · `local_std`

[cv2.sqrBoxFilter](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

用滑动窗口灰度标准差刻画纹理与局部对比度，平坦区域接近黑色。

- **核尺寸** `k`　3–81，步长 2，默认 11。奇数边长，越大覆盖的邻域越宽。
- **标准差增益** `gain`　0.5–12，步长 0.5，默认 3.0。每单位标准差对应的输出灰度增量。

### 拉普拉斯金字塔细节 · `pyramid_detail`

[cv2.pyrUp](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

取指定灰度层与下一层上采样重建图的有符号差。中灰表示零，亮暗对应正负细节。

- **细节层** `layer`　0–5，步长 1，默认 0。第 0 层为原图尺寸，每升一层分辨率约减半。
- **残差增益** `gain`　0.5–12，步长 0.5，默认 3.0。差值乘增益后加 128。

### 保边递归平滑 · `preserve`

[cv2.edgePreservingFilter](https://docs.opencv.org/4.13.0/df/dac/group__photo__render.html)　灰度或 BGR → BGR

适合磨砂纹理去细节，颜色跨度大的边缘较易保留。灰度扩展为 BGR。

- **滤波方式** `mode`　递归 / 归一卷积，默认 递归。选择 RECURS_FILTER 或 NORMCONV_FILTER。
- **空间范围** `sigma`　1–160，步长 1，默认 40。sigma_s 越大，参与平滑的空间范围越广。
- **颜色范围** `range_sigma`　0.05–1，步长 0.05，默认 0.3。sigma_r 越大，跨颜色边缘的平滑越明显。

### 均值漂移色块 · `shift_regions`

[cv2.pyrMeanShiftFiltering](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　最多 100 万像素 → BGR

联合空间和颜色距离将近似像素平坦化，用于分割前减少小色差。输出色块图，不含区域编号。

- **空间半径 (px)** `sp`　1–20，步长 1，默认 8。特征窗口在图像中的空间搜索半径。
- **颜色半径** `sr`　1–80，步长 1，默认 24。BGR 空间容许的颜色距离。
- **最粗层级** `levels`　0–3，步长 1，默认 1。0 仅在原尺寸计算。大半径会显著增加耗时。

### 铅笔明暗素描 · `sketch`

[cv2.pencilSketch](https://docs.opencv.org/4.13.0/df/dac/group__photo__render.html)　灰度或 BGR → 灰度

用非写实渲染观察亮暗转折与外形，白底输出便于查看轮廓。

- **空间范围** `sigma`　1–140，步长 1，默认 50。控制笔触涉及的空间尺度。
- **颜色范围** `tone`　0.05–1，步长 0.05，默认 0.1。越大越允许混合不同颜色。
- **明暗系数** `shade`　0.01–0.1，步长 0.01，默认 0.03。shade_factor 增大会使画面更亮。

### 余弦频谱 · `dct_map`

[cv2.dct](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

灰度浮点 DCT，奇数边在右下复制补偶。输出完整偶数尺寸的 log(1+|系数|) 拉伸图，低频在左上。

- **直流分量** `dc`　隐藏 / 保留，默认 隐藏。隐藏将左上均值项置零，便于观察纹理方向。

### 仅相位重建 · `phase_only`

[cv2.idft](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

组合实验。对灰度 DFT 去直流，将保留频点幅值归一为 1，逆变换后拉伸至 8 位。观察空间结构。

- **幅度门限 ‰** `floor`　0–200，步长 1，默认 1。相对去直流后最大幅值，剔除等于或低于门限的频点及数值噪声。

## 边缘与阈值

### Canny 边缘 · `canny`

[cv2.Canny](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → 二值

转灰度后以双阈值连接边缘，适合提取形状。

- **低阈值** `low`　0–500，步长 1，默认 55。剔除低于该梯度的弱响应。
- **高阈值** `high`　0–500，步长 1，默认 145。高于此值视为强边缘，须大于低阈值。
- **梯度范数** `norm`　L1 / L2，默认 L2。L2 使用欧氏长度，L1 使用绝对值之和。

### 全局阈值 · `binary`

[cv2.threshold](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 二值

转灰度后用统一阈值分离前景和背景。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **前景** `invert`　亮 / 暗，默认 亮。暗前景会反转二值结果。

### Sobel 梯度 · `sobel`

[cv2.Sobel](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

对灰度求一阶导数，先保留浮点符号，再显示强度。

- **梯度方向** `axis`　水平 X / 垂直 Y / 幅值，默认 幅值。X 突出竖直边缘，Y 突出水平边缘，幅值合并两方向。
- **核尺寸** `k`　3–7，步长 2，默认 3。奇数边长，越大覆盖的邻域越宽。
- **响应增益** `gain`　0.01–3，步长 0.01，默认 1.0。取绝对值并乘增益，超过 255 截断。

### Scharr 梯度 · `scharr`

[cv2.Scharr](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

使用固定 3×3 Scharr 核计算灰度梯度，原始响应较强。

- **梯度方向** `axis`　水平 X / 垂直 Y / 幅值，默认 幅值。X 突出竖直边缘，Y 突出水平边缘，幅值合并两方向。
- **响应增益** `gain`　0.01–2，步长 0.01，默认 0.2。绝对值乘增益后饱和到 8 位。

### 拉普拉斯响应 · `laplacian`

[cv2.Laplacian](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 灰度

显示灰度二阶导数之和的绝对值，对噪声也敏感。

- **核尺寸** `k`　3–7，步长 2，默认 3。奇数边长，越大覆盖的邻域越宽。
- **响应增益** `gain`　0.01–3，步长 0.01，默认 1.0。取绝对值并乘增益，超过 255 截断。

### 自适应阈值 · `adaptive`

[cv2.adaptiveThreshold](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 二值

以局部均值减常量为阈值，对光照不均的灰度图有用。

- **核尺寸** `k`　3–101，步长 2，默认 15。奇数边长，越大覆盖的邻域越宽。
- **减去常量 C** `bias`　-40–40，步长 1，默认 4。越大越容易判为白色。
- **邻域权重** `method`　均值 / 高斯，默认 高斯。高斯权重更关注中心。

### 大津法 Otsu · `otsu`

[cv2.threshold](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 二值

在灰度直方图上自动寻找使类间方差最大的阈值。

- **前景** `invert`　亮 / 暗，默认 亮。暗前景会反转输出。

### Sauvola 文档二值化 · `sauvola`

[cv2.sqrBoxFilter](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 二值

按局部均值 m、标准差 s 和因子 k 计算阈值 m×[1+k×(s/128−1)]。低于阈值的暗字显示为白色。

- **核尺寸** `k`　3–101，步长 2，默认 31。奇数边长，越大覆盖的邻域越宽。
- **因子 k** `weight`　0.0–1.0，步长 0.01，默认 0.22。在低对比区域，增大 k 会降低阈值，保留更暗的笔画。

### 灰度滞后阈值 · `hysteresis`

[cv2.connectedComponents](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → 二值

灰度达到高阈值的种子向低阈值连通区域扩展。直接分析亮度，不计算梯度。

- **候选下限** `low`　0–255，步长 1，默认 100。亮度低于此值的像素不能连接。
- **种子下限** `high`　0–255，步长 1，默认 200。必须高于候选下限。
- **连通方式** `connect`　4 / 8，默认 8。8 邻域允许通过对角像素连接。

### 梯度方向色相 · `phase_color`

[cv2.phase](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → BGR

以 HSV 色相表示亮度上升方向，明度表示强度。向右为 0°，图像 Y 轴向下，顺时针为正。

- **梯度下限** `floor`　0–500，步长 1，默认 40。小于此 Sobel 幅值的像素置黑。
- **亮度倍率** `gain`　0.1–3，步长 0.1，默认 0.6。幅值乘倍率再截断到 255。

## 形态学

### 形态学运算 · `morphology`

[cv2.morphologyEx](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

各通道独立运算。开运算去小亮点，闭运算填小暗孔。

- **运算** `mode`　腐蚀 / 膨胀 / 开运算 / 闭运算 / 梯度 / 顶帽 / 黑帽，默认 闭运算。腐蚀收缩亮区，膨胀扩展亮区，梯度突出边界。
- **结构元素** `shape`　矩形 / 十字 / 椭圆，默认 椭圆。控制参与比较的邻域形状。
- **核尺寸** `k`　3–21，步长 2，默认 5。奇数边长，越大覆盖的邻域越宽。
- **迭代次数** `n`　1–4，步长 1，默认 1。每个基本腐蚀或膨胀操作的重复次数。

### 距离变换 · `distance_map`

[cv2.distanceTransform](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 灰度

灰度阈值分割后，计算前景到最近背景的距离，归一化到 0–255。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **距离** `metric`　L1 / L2 / C，默认 L2。L1 为曼哈顿，L2 为 5×5 近似欧氏，C 为棋盘距离。

### 孔洞填充 · `fill_holes`

[cv2.floodFill](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 二值

将亮前景二值化，从外加黑边漫水标记外部背景，再填补未连到画面外的孔洞。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **背景连通性** `connect`　4 / 8，默认 4。8 邻域允许沿对角线连通外部。
- **输出** `output`　填充结果 / 仅孔洞，默认 填充结果。仅孔洞可用于独立测量内部缺口。

### 形态学骨架 · `skeleton`

[cv2.erode](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 二值

逐层腐蚀并累加每层减去开运算的残差。保留中心结构，结果不保证连通或仅一像素宽。限 100 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **邻域** `shape`　十字 / 矩形，默认 十字。3×3 结构元素决定骨架的距离度量。
- **最大层数** `limit`　1–512，步长 1，默认 128。达到上限即停，厚度较大的物体可能仅保留部分骨架。

### 凸包实心包络 · `hull_mask`

[cv2.convexHull](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　最多 150 万像素 → 二值

把阈值轮廓填成凸形遮罩，补齐缺口与孔洞。可选联合包络，可能连起无关物体。

- **前景阈值** `level`　0–255，步长 1，默认 127。灰度严格大于阈值为前景。
- **最小轮廓面积** `area`　0–30000，步长 1，默认 100。按外轮廓几何面积筛选，单位 px²。
- **包络范围** `group`　分别 / 联合，默认 分别。联合模式以所有合格轮廓点求一个凸包。

### 击中击不中 · `hitmiss`

[cv2.morphologyEx](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 二值

亮前景二值化后用四个直角方向的 3×3 有符号核做 MORPH_HITMISS。1 要求前景，−1 要求背景，0 忽略。

- **灰度门限** `threshold`　0–255，步长 1，默认 128。大于门限记为前景。
- **结构** `pattern`　凸角 / 细线端点 / 孤立点，默认 凸角。凸角要求中心与两邻边亮、外侧暗。细线仅一个四邻点亮，其余七邻点暗。
- **显示半径 px** `radius`　0–8，步长 1，默认 2。0 保留真实命中像素，其余用方核膨胀，方便观察。

### 最近区域分区 · `voronoi`

[cv2.distanceTransformWithLabels](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → BGR

以阈值连通块为种子，按近似欧氏距离给每个像素分配最近种子。输出为固定种子的伪彩色标签示意，颜色不表示距离。

- **种子** `side`　亮区 / 暗区，默认 亮区。亮区取大于门限的像素，暗区取小于等于门限的像素。
- **灰度门限** `level`　0–255，步长 1，默认 190。相邻种子共用编号。只剩一个连通块时整图同色。

## 几何变换

### 中心旋转 · `rotate`

[cv2.warpAffine](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

绕图像中心旋转，保留画布大小，画布外内容裁掉。

- **角度 °** `angle`　-180–180，步长 1，默认 15。正值逆时针，负值顺时针。
- **缩放倍率** `scale`　0.1–3，步长 0.05，默认 1.0。小于 1 缩小，空白区域填黑。

### 裁剪 ROI · `crop`

[cv2.getRectSubPix](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

按比例截取矩形区域。边界向下取整，最小为 1 像素。

- **左边界 %** `x`　0–99.9999，步长 0.0001，默认 55。相对于当前图像宽度，从左侧算起。
- **上边界 %** `y`　0–99.9999，步长 0.0001，默认 5。相对于当前图像高度，从上方算起。
- **区域宽度 %** `width`　0.0001–100，步长 0.0001，默认 30。左边界加宽度不能超过 100。
- **区域高度 %** `height`　0.0001–100，步长 0.0001，默认 68。上边界加高度不能超过 100。

### 缩放尺寸 · `resize`

[cv2.resize](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

等比缩放并四舍五入尺寸，检查中间图像上限。

- **比例 %** `percent`　5–300，步长 1，默认 60。100 保持尺寸，放大不能增加真实细节。
- **插值** `interp`　最近邻 / 线性 / 三次 / 区域 / Lanczos，默认 区域。缩小推荐区域，标签和二值图建议最近邻。

### 平移与错切 · `affine`

[cv2.warpAffine](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

横向错切以水平中线为基准，叠加两个方向的平移。画布大小不变。

- **水平平移 %** `tx`　-100–100，步长 1，默认 5。正数向右。
- **垂直平移 %** `ty`　-100–100，步长 1，默认 0。正数向下。
- **水平错切** `shear`　-1–1，步长 0.01，默认 0.2。垂直每移动一个像素，水平偏移的像素数。

### 四点透视 · `perspective`

[cv2.warpPerspective](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

将四个源点按左上、右上、右下、左下顺序拉正至整个画布。须为顺时针凸四边形。

- **左上 X %** `x1`　0–100，步长 0.0001，默认 12。按当前图像跨度的百分比定位，左上为原点。
- **左上 Y %** `y1`　0–100，步长 0.0001，默认 8。按当前图像跨度的百分比定位，左上为原点。
- **右上 X %** `x2`　0–100，步长 0.0001，默认 87。按当前图像跨度的百分比定位，左上为原点。
- **右上 Y %** `y2`　0–100，步长 0.0001，默认 8。按当前图像跨度的百分比定位，左上为原点。
- **右下 X %** `x3`　0–100，步长 0.0001，默认 100。按当前图像跨度的百分比定位，左上为原点。
- **右下 Y %** `y3`　0–100，步长 0.0001，默认 100。按当前图像跨度的百分比定位，左上为原点。
- **左下 X %** `x4`　0–100，步长 0.0001，默认 0。按当前图像跨度的百分比定位，左上为原点。
- **左下 Y %** `y4`　0–100，步长 0.0001，默认 100。按当前图像跨度的百分比定位，左上为原点。

### 镜像翻转 · `flip`

[cv2.flip](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

沿水平或垂直方向翻转图像。

- **方向** `direction`　左右 / 上下 / 双向，默认 左右。双向等效于旋转 180°。

### 极坐标展开 · `polar`

[cv2.warpPolar](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

把圆周变化展开为纵向角度，横向为半径。以画面中心为极点。

- **半径 %** `radius`　5–100，步长 1，默认 50。相对于较短边，超出原图部分填黑。
- **径向尺度** `mode`　线性 / 对数，默认 线性。对数刻度更多地展示中心附近。

### 高斯金字塔 · `gaussian_pyramid`

[cv2.pyrDown](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html)　灰度或 BGR → 同输入

每层先用 5×5 核低通再隔点降采样。输出该层实际尺寸，每轴除二向上取整。

- **下降层数** `layers`　1–6，步长 1，默认 2。每增加一层，像素总数约为原来的四分之一。

### 径向畸变映射 · `radial`

[cv2.remap](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

从输出点反查输入坐标，半对角线为单位半径。可手动抵消桶形或枕形变形，无需标定文件。

- **径向系数** `k1`　-0.3–0.8，步长 0.01，默认 0.25。输入半径 r × (1+k1×r²)。正值向更远处采样，边缘可能超出画面。
- **超界像素** `edge`　填黑 / 镜像，默认 填黑。镜像延拓可能引入重复结构。

### 前景主轴对齐 · `align_axis`

[cv2.moments](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → 同输入

对所有过阈值像素计算二阶中心矩，围绕前景质心将主轴旋到水平方向。保留画布，方向有 180° 歧义。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **前景** `polarity`　亮 / 暗，默认 亮。亮取大于阈值的部分，暗取其余部分。
- **对齐到** `target`　水平 / 竖直，默认 水平。近似圆形的主轴不稳定，完全对称时会提示错误。

### 边界扩展 · `border`

[cv2.copyMakeBorder](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 同输入

给画布四边增加相同像素宽度。观察不同外推方式对后续卷积和边缘检测的影响。

- **每边宽度 px** `margin`　1–300，步长 1，默认 28。输出宽和高各增加两倍宽度，仍受尺寸上限约束。
- **外推方式** `mode`　镜像 / 复制 / 周期 / 常量，默认 镜像。镜像不重复端点；复制使用最近的边界像素。
- **常量亮度** `value`　0–255，步长 1，默认 0。仅常量模式有效，三通道使用同一值。

### 正弦坐标重映射 · `wave_remap`

[cv2.remap](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

组合实验。构造目标像素到源坐标的浮点映射，双线性采样，越界按 REFLECT_101 镜像。

- **偏移轴** `axis`　水平 / 垂直，默认 水平。水平时源 x 随 y 变化，垂直时源 y 随 x 变化。
- **振幅 px** `amplitude`　0–128，步长 1，默认 12。源坐标相对目标坐标的最大偏移。
- **周期 px** `period`　4–1024，步长 1，默认 96。沿另一轴多少像素重复一次波形。

### 亚像素取样窗口 · `subpixel`

[cv2.getRectSubPix](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html)　灰度或 BGR → 同输入

以浮点像素为中心取矩形块。双线性插值，偶数窗口中心位于中间两像素之间，越界复制边缘。

- **中心 X %** `cx`　0–100，步长 0.1，默认 50.5。从首列到末列，以宽度减一换算。
- **中心 Y %** `cy`　0–100，步长 0.1，默认 45.5。从首行到末行，以高度减一换算。
- **宽度 %** `width`　1–100，步长 1，默认 42。按输入宽度取整，最少一列。
- **高度 %** `height`　1–100，步长 1，默认 42。按输入高度取整，最少一行。

## 特征与轮廓

### Shi-Tomasi 角点 · `corners`

[cv2.goodFeaturesToTrack](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → BGR

在灰度图上检测角点并用粉色圆环标出。

- **最多角点** `count`　1–800，步长 1，默认 120。最多保留的高响应点数。
- **质量系数** `quality`　0.01–1，步长 0.01，默认 0.03。相对于最强角点的最低响应比例。
- **最小间距** `distance`　1–100，步长 1，默认 12。相邻角点至少相隔的像素数。

### 外轮廓 · `contours`

[cv2.findContours](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → BGR

在灰度阈值图上找最外层轮廓，按几何面积过滤后叠加。限 150 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **最小面积** `area`　0–20000，步长 1，默认 80。过滤小区域，单位为平方像素。
- **显示** `style`　描边 / 外接框 / 凸包 / 最小外接矩形，默认 描边。凸包包住凹陷，最小外接矩形可倾斜。

### ORB 关键点 · `orb`

[cv2.ORB_create](https://docs.opencv.org/4.13.0/da/d9b/group__features2d.html)　灰度或 BGR → BGR

检测多尺度关键点，蓝色圆环表示尺度，短线表示方向。

- **关键点目标数** `count`　10–1500，步长 1，默认 250。控制保留的关键点数量。
- **FAST 阈值** `threshold`　1–100，步长 1，默认 18。越低越容易检出弱角点。
- **金字塔层数** `levels`　1–10，步长 1，默认 6。更多层可处理更多尺度。

### Harris 响应 · `harris`

[cv2.cornerHarris](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → 灰度

计算灰度角点响应，负值截零，正值归一化到 0–255。

- **邻域边长** `block`　2–15，步长 1，默认 3。越大则聚合更宽范围的梯度。
- **常量 k** `sensitivity`　0.01–0.15，步长 0.01，默认 0.04。越大越抑制沿边缘的响应。

### 线段检测 · `lines`

[cv2.HoughLinesP](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → BGR

灰度图经 Canny (50, 150) 后用概率霍夫变换检测，最多显示 500 条。限 150 万像素。

- **投票阈值** `votes`　5–300，步长 1，默认 50。直线得到足够像素支持才入选。
- **最短长度** `length`　1–500，步长 1，默认 40。以像素计。
- **最大断点间距** `gap`　0–100，步长 1，默认 8。同一直线上可连接的空隙长度。

### 同图模板匹配 · `template`

[cv2.matchTemplate](https://docs.opencv.org/4.13.0/df/dfb/group__imgproc__object.html)　灰度或 BGR → BGR

从当前灰度图裁出模板。热图展示各左上角的相关度；查重时排除与模板重叠的位置。

- **结果** `view`　相关热图 / 查找重复，默认 相关热图。热图尺寸为原宽高减模板宽高再加 1。查重用青框标模板，红框标最佳非重叠候选。
- **左边界 %** `x`　0–99.9999，步长 0.0001，默认 63。相对于当前图像宽度，从左侧算起。
- **上边界 %** `y`　0–99.9999，步长 0.0001，默认 16。相对于当前图像高度，从上方算起。
- **区域宽度 %** `width`　0.0001–100，步长 0.0001，默认 10。左边界加宽度不能超过 100。
- **区域高度 %** `height`　0.0001–100，步长 0.0001，默认 12。上边界加高度不能超过 100。

### 外部模板匹配 · `external_match`

[cv2.matchTemplate](https://docs.opencv.org/4.13.0/df/dfb/group__imgproc__object.html)　当前图 + 模板 → BGR

上传额外模板。以灰度归一化相关系数搜索同尺度图案，红框只标出达标的最佳位置。

- **模板引用** `ref`　template.png，默认 template.png。所有外部匹配步骤共用这张模板。导出时传 --template 指定它。
- **输出** `view`　最佳位置 / 相关热图，默认 最佳位置。热图坐标表示模板左上角，相关系数从 −1 到 1 映射到颜色表。
- **最低相关系数** `minimum`　-1–1，步长 0.01，默认 0.75。仅用于最佳位置，低于此值只显示分数。

### 霍夫圆检测 · `circles`

[cv2.HoughCircles](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → BGR

中值平滑后用梯度法找圆，绿色圆周、红色圆心。限 100 万像素，最多画 300 个。

- **最小半径 px** `min_r`　1–400，步长 1，默认 140。排除过小的圆。
- **最大半径 px** `max_r`　2–600，步长 1，默认 190。须大于最小半径，较窄区间可减少误检。
- **最小圆心距 px** `spacing`　8–500，步长 1，默认 45。减小可检出更密集的圆。
- **边缘高阈值** `edge`　10–500，步长 1，默认 55。内部 Canny 的高阈值，低阈值约为一半。
- **圆心累加阈值** `votes`　10–150，步长 1，默认 70。越小越容易接受不完整的圆。

### 多边形拟合 · `polygons`

[cv2.approxPolyDP](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → BGR

拟合阈值图的外轮廓，青色为简化边界，红点为顶点，数字为顶点数。最多绘制面积最大的 200 个对象。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **最小面积** `area`　0–20000，步长 1，默认 80。过滤小区域，单位为平方像素。
- **逼近误差 %** `epsilon`　0.1–15，步长 0.1，默认 2.0。以闭合轮廓周长为基准。越大通常顶点越少。
- **指定顶点数** `sides`　0–30，步长 1，默认 0。0 表示不限，例如设为 4 只保留四边形。

### 轮廓几何测量 · `measure`

[cv2.minEnclosingCircle](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → BGR

灰度分割后分析外轮廓。A 为几何面积 px²，P 为闭合周长 px，R 为最小包围圆半径 px，孔洞不扣除。限 150 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **最小面积** `area`　0–20000，步长 1，默认 80。过滤小区域，单位为平方像素。
- **最多标注** `count`　1–30，步长 1，默认 5。按轮廓面积从大到小保留。
- **参照几何** `shape`　最小包围圆 / 等效面积圆，默认 最小包围圆。等效圆中心为轮廓质心，半径使圆面积与轮廓面积相同，文字 R 始终为包围圆半径。

### LSD 亚像素线段 · `lsd`

[cv2.createLineSegmentDetector](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → BGR

直接在灰度梯度区域拟合线段，以亚像素端点检测后取整绘制，无需先做 Canny。限 100 万像素。

- **最短长度 px** `length`　2–500，步长 1，默认 28。按原始端点间欧氏距离过滤。
- **角度容差 °** `angle`　5.0–45.0，步长 0.5，默认 22.5。允许归为同一支撑区域的梯度方向偏差。
- **最多显示** `count`　1–500，步长 1，默认 150。较长线段优先显示。

### 局部二值纹理 · `texture_code`

[cv2.compare](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　灰度或 BGR → 灰度

将八邻点与中心灰度比较，从左上顺时针编码到低位至高位。灰度值是纹理码，不代表强度。

- **网格步长 (px)** `radius`　1–10，步长 1，默认 1。取正方形的角点与边中点，边界作反射填充。
- **灰度偏移** `offset`　-50–50，步长 1，默认 0。邻点 ≥ 中心值加偏移时对应位为 1。

### 椭圆拟合 · `ellipse_fit`

[cv2.fitEllipse](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　最多 150 万像素 → BGR

为圆孔及近似椭圆轮廓拟合长短轴，橙色轮廓与青色椭圆便于比较偏离程度。未找到时保留底图。

- **前景阈值** `level`　0–255，步长 1，默认 127。对亮区及内部孔洞边界取点。
- **最小面积 (px²)** `area`　1–30000，步长 1，默认 120。忽略小于此面积的轮廓和少于五点的轮廓。
- **最多绘制** `limit`　1–60，步长 1，默认 12。取面积靠前的合格轮廓。

### 结构张量方向一致性 · `coherence`

[cv2.cornerEigenValsAndVecs](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html)　灰度或 BGR → 灰度

组合实验。取灰度结构张量的两个特征值，用绝对差除以和。单方向边缘亮，平坦或多方向区暗。

- **邻域边长 px** `block`　3–31，步长 2，默认 9。局部累积范围，梯度使用固定 3×3 Sobel。

### 凸缺陷深度标记 · `defects`

[cv2.convexityDefects](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → BGR

对最大亮外轮廓画青色凸包，橙线标出符合深度的弦，红点为最远凹点。跳过退化或自交轮廓。最多 150 万像素。

- **亮区门限** `level`　0–255，步长 1，默认 128。灰度大于门限为前景，不分析内部孔洞。
- **轮廓上限** `count`　1–30，步长 1，默认 5。按面积降序，忽略面积小于 16 px² 的轮廓。
- **最小深度 px** `depth`　1–200，步长 1，默认 6。OpenCV 返回定点深度，先除 256 再筛选。

## 分割与测量

### 连通域着色 · `components`

[cv2.connectedComponentsWithStatsWithAlgorithm](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → BGR

对亮前景按连通标签着色，背景为黑，面积为像素数。上限 150 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **最小面积** `area`　0–20000，步长 1，默认 80。过滤小区域，单位为平方像素。
- **连通性** `connect`　4 / 8，默认 8。4 只连接上下左右，8 也连接对角。

### 种子漫水填充 · `flood`

[cv2.floodFill](https://docs.opencv.org/4.13.0/d7/d1b/group__imgproc__misc.html)　灰度或 BGR → 二值

输出与种子颜色相近的连通区域掩模，以各通道绝对差判断。

- **种子 X %** `x`　0–100，步长 1，默认 34。0 为左端，100 为右端。
- **种子 Y %** `y`　0–100，步长 1，默认 38。0 为顶端，100 为底端。
- **颜色容差** `diff`　0–255，步长 1，默认 18。各通道相对种子的最大允许差值。

### 颜色聚类 · `quantize`

[cv2.kmeans](https://docs.opencv.org/4.13.0/d5/d38/group__core__cluster.html)　灰度或 BGR → BGR

按 BGR 颜色分组，以聚类中心重绘。固定随机种子，最多 30 万像素拟合，再分块分类。

- **颜色簇数** `clusters`　2–16，步长 1，默认 6。目标颜色数量，颜色单一时簇中心可重复。

### GrabCut 主体提取 · `grabcut`

[cv2.grabCut](https://docs.opencv.org/4.13.0/d3/d47/group__imgproc__segmentation.html)　灰度或 BGR → 二值或 BGR

矩形外为确定背景，框内估计前景。紧贴主体留少量余量。限 100 万像素。

- **左边界 %** `x`　0–99.9999，步长 0.0001，默认 60。相对于当前图像宽度，从左侧算起。
- **上边界 %** `y`　0–99.9999，步长 0.0001，默认 7。相对于当前图像高度，从上方算起。
- **区域宽度 %** `width`　0.0001–100，步长 0.0001，默认 17。左边界加宽度不能超过 100。
- **区域高度 %** `height`　0.0001–100，步长 0.0001，默认 60。上边界加高度不能超过 100。
- **迭代次数** `iterations`　1–5，步长 1，默认 2。额外迭代可能细化边缘，计算也更慢。
- **输出** `output`　前景掩模 / 黑底主体 / 白底主体，默认 前景掩模。掩模为单通道 0/255，可接形状分析。

### 连通域筛选 · `region_filter`

[cv2.connectedComponentsWithStatsWithAlgorithm](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html)　灰度或 BGR → 二值

灰度阈值分割后按面积、外接框宽高比与是否触边筛选。返回掩模，可继续分析。限 150 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **最小面积** `area`　0–20000，步长 1，默认 80。过滤小区域，单位为平方像素。
- **最大面积 %** `max_area`　0.1–100，步长 0.1，默认 100。以整张图的像素数为基准。
- **最小宽高比** `min_ratio`　0–10，步长 0.05，默认 0.0。外接矩形宽除以高，0 表示无下限。
- **最大宽高比** `max_ratio`　0–30，步长 0.05，默认 0.0。0 表示无上限。
- **触边区域** `edge`　保留 / 去除，默认 保留。去除贴边的连通块可减少背景干扰。
- **保留对象** `mode`　全部 / 最大一个，默认 全部。只在通过以上筛选的区域中比较面积。

### 标记分水岭 · `watershed`

[cv2.watershed](https://docs.opencv.org/4.13.0/d3/d47/group__imgproc__segmentation.html)　灰度或 BGR → BGR

阈值提取亮前景，以距离变换的高值连通区为种子，在 BGR 上分水岭。红线含图像外边框。限 100 万像素。

- **灰度阈值** `level`　0–255，步长 1，默认 127。灰度大于阈值的像素判为前景。
- **种子阈值 %** `fraction`　5–95，步长 1，默认 60。相对全图最大内部距离。过低会合并种子，过高会丢失较小对象。
- **显示** `output`　区域着色 / 原图叠线，默认 区域着色。着色图背景为黑；原图叠线保留输入颜色。

## 局部特征与配准

### SIFT 关键点 · `sift`

[cv2.SIFT_create](https://docs.opencv.org/4.13.0/da/d9b/group__features2d.html)　短边 ≥48 px，≤100 万像素 → BGR

尺度空间极值检测，适合观察缩放与旋转。 圆环和短线表示尺度和方向，标记图仅供末步查看。

- **关键点上限** `count`　30–1500，步长 1，默认 450。按响应从高到低保留，实际数量受图像与检测参数影响。
- **对比度阈值** `contrast`　0.01–0.2，步长 0.01，默认 0.04。越高越排斥低对比度点，内部除以每组层数。
- **边缘阈值** `edge`　2–30，步长 1，默认 10。越大允许保留的边缘响应越多。
- **每组层数** `layers`　1–5，步长 1，默认 3。尺度空间每个 octave 的层数。

### AKAZE 关键点 · `akaze`

[cv2.AKAZE_create](https://docs.opencv.org/4.13.0/da/d9b/group__features2d.html)　短边 ≥48 px，≤100 万像素 → BGR

在非线性扩散尺度空间检测局部结构。 圆环和短线表示尺度和方向，标记图仅供末步查看。

- **关键点上限** `count`　30–1500，步长 1，默认 450。按响应从高到低保留，实际数量受图像与检测参数影响。
- **响应阈值 × 10⁻⁴** `threshold`　1–100，步长 1，默认 10。传给 threshold 的值为此数除以一万，越小检测越多。
- **尺度组数** `octaves`　1–5，步长 1，默认 4。范围越广越容易覆盖大结构。

### BRISK 关键点 · `brisk`

[cv2.BRISK_create](https://docs.opencv.org/4.13.0/da/d9b/group__features2d.html)　短边 ≥48 px，≤100 万像素 → BGR

用尺度空间的快速角点检测观察纹理。 圆环和短线表示尺度和方向，标记图仅供末步查看。

- **关键点上限** `count`　30–1500，步长 1，默认 450。按响应从高到低保留，实际数量受图像与检测参数影响。
- **AGAST 阈值** `threshold`　20–120，步长 1，默认 30。越大越偏向高对比度角点。
- **尺度组数** `octaves`　0–4，步长 1，默认 3。设为 0 时只使用原图尺度。

### 双图匹配连线 · `match_lines`

[cv2.BFMatcher](https://docs.opencv.org/4.13.0/da/d9b/group__features2d.html)　本步输入与参考图各短边 ≥48 px，≤100 万像素 → 横向拼接 BGR

左为本步输入，右为参考。绿为内点，橙为剔除点，蓝为未验证候选。仅末步展示，重复纹理可能误配。

- **描述子** `method`　SIFT / AKAZE / BRISK / ORB，默认 SIFT。SIFT 使用 L2，其他三种默认二进制描述子使用 Hamming。
- **每图关键点上限** `count`　50–1500，步长 1，默认 850。每图按响应保留后计算描述子，控制暴力匹配开销。
- **候选筛选** `check`　比值 + 互检 / 比值 / 互检，默认 比值 + 互检。互检要求双向第一近邻一致。组合模式还要求通过正向比值测试。
- **近邻距离比** `ratio`　0.4–0.99，步长 0.01，默认 0.75。正向最近距离须小于次近距离乘此值。仅互检时忽略。
- **几何验证** `model`　单应 / 仿射 / 不估计，默认 单应。平面透视选单应，平移、旋转与剪切可选仿射。不估计仅展示候选。
- **内点阈值 (px)** `tolerance`　0.5–10，步长 0.5，默认 3。RANSAC 及复核使用的参考图正向重投影误差上限。不估计模型时忽略。
- **绘制上限** `limit`　1–250，步长 1，默认 65。按描述子距离升序绘制，数据文件保留全部筛选后的候选。

### 特征配准 · `register_pair`

[cv2.findHomography](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)　本步输入与参考图各短边 ≥48 px，≤100 万像素 → 参考尺寸 · 原通道 / 灰度 / BGR

将本步输入映射至参考坐标。单应用于近似平面，仿射不描述透视。重复纹理与视差可能误导模型。

- **描述子** `method`　SIFT / AKAZE / BRISK / ORB，默认 SIFT。SIFT 使用 L2，其他三种默认二进制描述子使用 Hamming。
- **每图关键点上限** `count`　50–1500，步长 1，默认 850。每图按响应保留后计算描述子，控制暴力匹配开销。
- **候选筛选** `check`　比值 + 互检 / 比值 / 互检，默认 比值 + 互检。互检要求双向第一近邻一致。组合模式还要求通过正向比值测试。
- **近邻距离比** `ratio`　0.4–0.99，步长 0.01，默认 0.75。正向最近距离须小于次近距离乘此值。仅互检时忽略。
- **几何模型** `model`　单应 / 仿射，默认 单应。findHomography 或 estimateAffine2D。至少 6 内点、占比 ≥25%，且两侧各覆盖 ≥0.5%。
- **内点阈值 (px)** `tolerance`　0.5–10，步长 0.5，默认 3。RANSAC 及复核使用的参考图正向重投影误差上限。不估计模型时忽略。
- **输出** `view`　配准图 / 有效掩码 / 重叠差异 / 重叠叠加，默认 配准图。配准图保留输入通道。掩码为完整插值覆盖区。灰度绝对差或等权混合仅显示有效区，其他像素填黑。

## 双图运算

### 双图绝对差 · `pair_diff`

[cv2.absdiff](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　同尺寸双图 → 灰度 / BGR

同尺寸逐像素相减取绝对值。适合对齐前后检查，光照变化也会产生响应。

- **计算通道** `space`　灰度 / BGR，默认 灰度。灰度先各自转换再相减，BGR 按通道独立计算。
- **显示增益** `gain`　1–10，步长 1，默认 1。放大绝对差，超过 255 截断。

### 双图加权叠加 · `pair_blend`

[cv2.addWeighted](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　同尺寸双图 → BGR

在 8 位 BGR 上交叉淡化，观察双边缘或错位。

- **输入图权重** `weight`　0–1，步长 0.01，默认 0.5。参考图权重为 1 减此值。0 只看参考，1 只看本步输入。

### 参考图遮罩 · `pair_mask`

[cv2.copyTo](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　同尺寸双图 → 同输入

将第二图亮度转成硬遮罩，选取本步输入像素，未选区域填黑。透明 PNG 解码时已丢弃 alpha。

- **亮度界线** `level`　0–255，步长 1，默认 127。保留亮侧时选取严格大于界线的区域，暗侧包含等号。
- **保留区域** `side`　亮侧 / 暗侧，默认 亮侧。遮罩取自参考图灰度，输入图保持原通道。

### 双图直方图比较 · `pair_hist`

[cv2.compareHist](https://docs.opencv.org/4.13.0/d6/dc7/group__imgproc__hist.html)　灰度或 BGR 双图，可不同尺寸 → 灰度 / 同输入

比较两图各自归一化的全图分布，忽略像素位置。可检查检索预处理对颜色分布的影响。灰度图请选灰度。

- **分布** `space`　HSV H-S / Lab a-b / 灰度，默认 HSV H-S。H-S 统计色相和饱和度，a-b 统计色度，两者均忽略明度。灰度只比较亮度。
- **每轴分箱数** `bins`　2–64，步长 1，默认 16。彩色用二维联合直方图。分箱越细，越容易受色偏和噪声影响。
- **输出** `view`　偏多区域 / 重合区域 / 保留输入，默认 偏多区域。偏多图越亮，参考图中该箱占比相对输入越低。重合图取反。保留输入只测量，方便继续处理。

### 相位相关平移 · `phase_shift`

[cv2.phaseCorrelate](https://docs.opencv.org/4.13.0/d7/df3/group__imgproc__motion.html)　同尺寸双图，最短边 ≥ 8 px → 同输入

同尺寸灰度浮点图去均值后估计输入→参考的平移，以 warpAffine 线性插值。只适合平移，周期纹理可能多解。

- **加窗** `window`　关闭 / 汉宁窗，默认 关闭。汉宁窗减弱边界突变，但会降低大位移下的重叠。
- **平移边界** `edge`　循环 / 填黑，默认 循环。循环回卷或补零，只影响输出图，不参与估计。

## 主体与掩码

### 手绘选区 · `paint_mask`

[cv2.fillPoly](https://docs.opencv.org/4.13.0/d6/d6e/group__imgproc__draw.html)　灰度或 BGR → 掩码 / 前景 / 叠加 / BGRA

用多边形勾勒主体，用画笔补回边缘或挖去孔洞。标注之后可反选。

- **图上标注** `marks`　按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。 最多 100 笔、共 1800 点。
- **边界调整 (px)** `edge`　-20–20，步长 1，默认 0。负值以椭圆核向内收缩，正值扩张，图外为背景。
- **选择方向** `invert`　正常 / 反选，默认 正常。先调整边界，再交换 0 和 255。
- **输出** `output`　二值掩码 / 前景黑底 / 叠加检查 / 透明抠图 / 紧裁透明，默认 二值掩码。掩码白色为前景。叠加和透明图仅用于末步。紧裁按非零外接框裁切，独立掩码仍为本步输入尺寸。

### 标注 GrabCut · `seed_cut`

[cv2.grabCut](https://docs.opencv.org/4.13.0/d3/d47/group__imgproc__segmentation.html)　短边 ≥8 px，最多 100 万像素 → 掩码 / 前景 / 叠加 / BGRA

四类标注初始化图割。未画区为可能背景，确定类别保持不变。颜色接近时请检查漏选与孔洞。

- **图上标注** `marks`　按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。 最多 100 笔、共 1800 点。
- **迭代次数** `iterations`　1–5，步长 1，默认 2。每轮更新前景与背景模型，更多迭代不保证更好。
- **边界调整 (px)** `edge`　-20–20，步长 1，默认 0。负值以椭圆核向内收缩，正值扩张，图外为背景。
- **选择方向** `invert`　正常 / 反选，默认 正常。先调整边界，再交换 0 和 255。
- **输出** `output`　二值掩码 / 前景黑底 / 叠加检查 / 透明抠图 / 紧裁透明，默认 二值掩码。掩码白色为前景。叠加和透明图仅用于末步。紧裁按非零外接框裁切，独立掩码仍为本步输入尺寸。

### 手绘分水岭 · `seed_water`

[cv2.watershed](https://docs.opencv.org/4.13.0/d3/d47/group__imgproc__segmentation.html)　灰度或 BGR → 掩码 / 前景 / 叠加 / BGRA

用确定前景与背景标记两片区域，其余未知像素沿颜色梯度分配。分水岭脊线归入背景。

- **图上标注** `marks`　按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。 最多 100 笔、共 1800 点。
- **边界调整 (px)** `edge`　-20–20，步长 1，默认 0。负值以椭圆核向内收缩，正值扩张，图外为背景。
- **选择方向** `invert`　正常 / 反选，默认 正常。先调整边界，再交换 0 和 255。
- **输出** `output`　二值掩码 / 前景黑底 / 叠加检查 / 透明抠图 / 紧裁透明，默认 二值掩码。掩码白色为前景。叠加和透明图仅用于末步。紧裁按非零外接框裁切，独立掩码仍为本步输入尺寸。

### 画笔修补 · `retouch`

[cv2.inpaint](https://docs.opencv.org/4.13.0/d7/d8b/group__photo__inpaint.html)　最多 150 万像素 → 同输入

在前景笔画标出的区域内用邻域重建纹理，适合小划痕。背景笔画取消修补。掩码和统计对应修补前区域。

- **图上标注** `marks`　按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。 最多 100 笔、共 1800 点。
- **修补算法** `algorithm`　Telea / Navier-Stokes，默认 Telea。Telea 逐步从边界填入，NS 沿等照度线传播。
- **邻域半径 (px)** `radius`　1–7，步长 1，默认 3。用于估计受损像素的邻域，过大会模糊。

### 参考掩码合成 · `mask_logic`

[cv2.bitwise_and](https://docs.opencv.org/4.13.0/d2/de8/group__core__array.html)　同尺寸双图，最多 150 万像素 → 掩码 / 前景 / 叠加 / BGRA

上传同尺寸灰度遮罩，配合手绘选区求交、补选或扣除。参考图的 alpha 在上传时丢弃，需用可见亮度表示遮罩。

- **图上标注** `marks`　按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。 最多 100 笔、共 1800 点。
- **参考灰度阈值** `threshold`　0–255，步长 1，默认 127。严格大于此值的参考像素选中。
- **合成方式** `combine`　交集 / 并集 / 参考减手绘 / 异或 / 仅参考，默认 交集。仅参考会忽略所有手绘区域。参考减手绘适合排除遮挡物。
- **边界调整 (px)** `edge`　-20–20，步长 1，默认 0。负值以椭圆核向内收缩，正值扩张，图外为背景。
- **选择方向** `invert`　正常 / 反选，默认 正常。先调整边界，再交换 0 和 255。
- **输出** `output`　二值掩码 / 前景黑底 / 叠加检查 / 透明抠图 / 紧裁透明，默认 二值掩码。掩码白色为前景。叠加和透明图仅用于末步。紧裁按非零外接框裁切，独立掩码仍为本步输入尺寸。
