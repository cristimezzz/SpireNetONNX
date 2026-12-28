# SpireNet ONNX

将 [SpireNet](https://github.com/YuuLuo/spirenet/releases) 的 EMA 权重转换成单局推理用的 FP32 ONNX 模型。每个角色一个文件，使用 opset 18 和动态维度，权重内嵌。

[下载最新 ONNX 模型](https://github.com/cristimezzz/SpireNetONNX/releases/latest) · [查看自动转换记录](https://github.com/cristimezzz/SpireNetONNX/actions/workflows/convert.yml)

## 本地转换

在仓库根目录使用 Python 3.11 虚拟环境。首次运行会下载并校验 [SpireAdvisor v1.7.4](https://github.com/YuuLuo/spire-advisor/tree/5ee19efb6a881a64a13aa5c5f99d633559843925) 的模型定义和词表。[上游许可证](https://github.com/YuuLuo/spire-advisor/blob/v1.7.4/LICENSE)

~~~sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -m spirenet_onnx --input IRONCLAD-s49r4-h18-v97070-ema.pt --output ironclad.onnx
~~~

直接运行 `python -m spirenet_onnx` 会下载最新正式版的六份权重，并写入 `output/<版本>/`。模型通过 ONNX 结构检查和七组 PyTorch 与 ONNX Runtime CPU 数值对比后才会替换输出。验证日志显示在终端。

## 输入约定

使用同版本 [Tokenizer](https://github.com/YuuLuo/spire-advisor/blob/v1.7.4/server/spire/tokenize.py) 和词表编码单个局面，按 ONNX 会话的输入名称和类型传入张量。v2.2 的 int16 特征在模型边界转为 int32。动作数按 8 对齐，子项、变量和边按 64 对齐。储君的 `ban_card_ids` 在无禁用卡牌时填 0。选择动作前过滤 `logits` 中的负无穷和填充项。

## 自动发布

GitHub Actions 每天北京时间 08:17 检查上游正式版，也可以手动运行。首次处理最新模型版本，之后按文件名和 SHA-256 检查新增版本与已处理版本的权重。没有变化且附件完整时跳过转换。

每次发布包含 `ironclad.onnx`、`silent.onnx`、`defect.onnx`、`regent.onnx`、`necrobinder.onnx` 和 `fool.onnx`。首次发布沿用上游标签，同标签更新或附件缺失时追加 `-r2`、`-r3` 等修订号。工作流核对草稿附件的 SHA-256 后公开发布。缺失角色、格式不兼容或验证失败时可在 Actions 日志中查看原因。
