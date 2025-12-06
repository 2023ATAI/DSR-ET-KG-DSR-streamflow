import torch
print(torch.cuda.is_available())  # 如果输出 False，说明 PyTorch 没有检测到 GPU
print(torch.__version__)  # 检查 PyTorch 版本
