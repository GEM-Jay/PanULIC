# utils/learned_blend.py
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.jit.script
def tv_l1(x: torch.Tensor) -> torch.Tensor:
    """Total Variation (L1)，鼓励权重在 H/W 上平滑。"""
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = x[..., :, 1:] - x[..., :, :-1]
    return dy.abs().mean() + dx.abs().mean()

class LearnedCircularBlend(nn.Module):
    """
    在左右边各取一个 band（宽度 band_width），学习一个逐像素权重 w∈[0,1]：
      左侧融合:  y_L = w_L * x_L + (1 - w_L) * x_R→L
      右侧融合:  y_R = w_R * x_R + (1 - w_R) * x_L→R
    其中 x_R→L 表示把右边对应 band 滚到左边对齐后的内容，x_L→R 反之。
    仅 band 内像素被覆盖，其他区域保持原样；输出尺寸与输入一致。
    """
    def __init__(self, band_width: int = 16, in_channels: int = 3, hidden: int = 32):
        super().__init__()
        self.band_width = int(band_width)
        ch = in_channels * 4  # [A, B, A-B, A*B]
        self.predictor = nn.Sequential(
            nn.Conv2d(ch, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1)
        )

    def _w(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """预测权重，A/B 形状: [B,C,H,Wb] -> w: [B,1,H,Wb]"""
        feat = torch.cat([A, B, A - B, A * B], dim=1)
        return torch.sigmoid(self.predictor(feat))

    @torch.no_grad()
    def _pair_bands(self, x: torch.Tensor, bw: int):
        """
        返回 (left, right, right_as_left, left_as_right)
        右边 band 滚到左边对齐: torch.roll(x, shifts=bw, dim=-1)[..., :bw]
        左边 band 滚到右边对齐: torch.roll(x, shifts=-bw, dim=-1)[..., -bw:]
        """
        left  = x[..., :bw]       # [B,C,H,bw]
        right = x[..., -bw:]      # [B,C,H,bw]
        right_as_left = torch.roll(x, shifts=bw,  dims=-1)[..., :bw]
        left_as_right = torch.roll(x, shifts=-bw, dims=-1)[..., -bw:]
        return left, right, right_as_left, left_as_right

    def forward(self, x: torch.Tensor):
        """
        x: [B,C,H,W] (取值 [-1,1] 或 [0,1] 均可)
        返回:
          y:   融合后的图像，shape 同 x
          aux: 中间量（权重/带宽），便于计算损失
        """
        B, C, H, W = x.shape
        bw = min(self.band_width, max(1, W // 4))  # 兜底，且避免 bw>W/2
        if bw <= 0:
            return x, {"bw": 0}

        # 取左右 band 以及对齐的对应边内容
        with torch.no_grad():
            left, right, right_as_left, left_as_right = self._pair_bands(x, bw)

        wL = self._w(left,  right_as_left)  # [B,1,H,bw]
        wR = self._w(right, left_as_right)  # [B,1,H,bw]

        y = x.clone()
        y[..., :bw]   = wL * left  + (1.0 - wL) * right_as_left
        y[..., -bw:]  = wR * right + (1.0 - wR) * left_as_right

        return y, {"wL": wL, "wR": wR, "bw": bw}

    @staticmethod
    def seam_losses(x_in: torch.Tensor,
                    x_out: torch.Tensor,
                    aux: dict,
                    w_pix: float = 1.0,
                    w_grad: float = 0.5,
                    w_id: float = 0.1,
                    w_tv: float = 0.05):
        """
        自监督损失（只更新小网）：
          - seam_pix：拼缝两侧像素一致（0 列 vs -1 列）
          - seam_grad：拼缝两侧一阶梯度一致（避免亮度突变）
          - id_band：band 内保持接近原图（避免过度改动）
          - tv_w：权重的 TV 平滑（避免闪烁/噪声）
        """
        # 1) 拼缝像素连续
        seam_pix = (x_out[..., 0] - x_out[..., -1]).abs().mean()

        # 2) 拼缝梯度连续（横向一阶差分）
        grad_l = (x_out[..., 1] - x_out[..., 0])
        grad_r = (x_out[..., -1] - x_out[..., -2])
        seam_grad = (grad_l - grad_r).abs().mean()

        # 3) band 内尽量保持原貌（小权重，防止过拟合）
        bw = int(aux.get("bw", 0))
        if bw > 0:
            band_mask = torch.zeros_like(x_in)
            band_mask[..., :bw]  = 1.0
            band_mask[..., -bw:] = 1.0
            id_band = ((x_out - x_in).abs() * band_mask).mean()
        else:
            id_band = x_out.new_tensor(0.0)

        # 4) 权重平滑
        wL, wR = aux.get("wL", None), aux.get("wR", None)
        tv_w = tv_l1(wL) + tv_l1(wR) if (wL is not None and wR is not None) else x_out.new_tensor(0.0)

        loss = w_pix * seam_pix + w_grad * seam_grad + w_id * id_band + w_tv * tv_w
        stats = {
            "seam_pix": seam_pix.detach(),
            "seam_grad": seam_grad.detach(),
            "id_band": id_band.detach(),
            "tv_w": tv_w.detach()
        }
        return loss, stats
