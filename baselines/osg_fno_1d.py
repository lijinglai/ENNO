"""One-dimensional OSG-FNO: Fourier layers on (u, step), output u + step * net (PyTorch)."""
import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.modes = modes
        self.scale = 1 / (in_ch * out_ch)
        self.weights = nn.Parameter(
            self.scale * torch.rand(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x):
        B = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(B, self.weights.shape[1], x.size(-1)//2+1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes] = torch.einsum(
            "bix,iox->box", x_ft[:, :, :self.modes], self.weights)
        return torch.fft.irfft(out_ft, n=x.size(-1))


class MLP1d(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch, activation):
        super().__init__()
        self.mlp1 = nn.Conv1d(in_ch, mid_ch, 1)
        self.mlp2 = nn.Conv1d(mid_ch, out_ch, 1)
        self.act = activation

    def forward(self, x):
        return self.mlp2(self.act(self.mlp1(x)))


class OSG_FNO_1d(nn.Module):
    def __init__(self, modes, width, depth, tmin, tmax):
        super().__init__()
        self.tmin = tmin
        self.tmax = tmax
        self.width = width
        self.depth = depth

        self.en = nn.Linear(2, width)  # input: [u, dt]
        self.conv = nn.ModuleList()
        self.mlp = nn.ModuleList()
        self.w = nn.ModuleList()
        act = nn.GELU()
        for _ in range(depth):
            self.conv.append(SpectralConv1d(width, width, modes))
            self.mlp.append(MLP1d(width, width, width, act))
            self.w.append(nn.Conv1d(width, width, 1))
        self.de = MLP1d(width, 1, width * 4, act)
        self.act = act

    def forward(self, x):
        # x: (B, Nx, 2) — [u_normalized, dt_normalized]
        u0 = x[..., :1]  # (B, Nx, 1)
        dt = x[..., -1:] * 0.5 * (self.tmax - self.tmin) + 0.5 * (self.tmax + self.tmin)

        x = self.en(x)            # (B, Nx, width)
        x = x.permute(0, 2, 1)    # (B, width, Nx)

        for i in range(self.depth):
            x1 = self.conv[i](x)
            x1 = self.mlp[i](x1)
            x2 = self.w[i](x)
            x = self.act(x1 + x2)

        x = self.de(x)             # (B, 1, Nx)
        x = x.permute(0, 2, 1)     # (B, Nx, 1)
        return u0 + x * dt         # OSG skip connection
