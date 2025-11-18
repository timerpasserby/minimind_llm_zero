import torch
import torch.nn as nn
# 均支持 element-wise affine（可学习增益 g 和偏置 b，RMSNorm 通常只用 g）
class RMSNorm(nn.Module):
    """
    RMSNorm : x -> x / RMS(x) * g
    其中 RMS(x) = sqrt(1/sum(x_i **2) * d)
    若 affine=True，则再乘可学习参数 g（及可选偏置 b）
    """
    def __init__(self, d : int, eps : float = 1e-6, 
                 affine: bool = True, bias :bool = False):
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d)) if affine else None #g
        self.bias = nn.Parameter(torch.zeros(d)) if (affine and bias) else None #b
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 计算方均根
        var = x.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(var + self.eps)

        # 2.归一化
        x_morm = x / rms

        # if affine
        if self.weight is not None:
            x_morm = x_morm * self.weight  # 逐个通道*g
        if self.bias is not None:
            x_morm = x_morm + self.bias
        return x_morm

x = torch.randn(2, 128, 512)      # batch=2, seq=128, hidden=512
rms = RMSNorm(512)
y = rms(x)                        # 同样 shape
print(y.shape)  