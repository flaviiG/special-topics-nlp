import torch
import torch.nn as nn
import torch.nn.functional as F


def scan(a, b, c, u):
    B, T, D = u.shape
    s = torch.zeros(B, D, device=u.device, dtype=u.dtype)
    ys = []
    for t in range(T):
        s = a[:, t] * s + b[:, t] * u[:, t]    # update memory
        ys.append(c[:, t] * s)                 # read out
    return torch.stack(ys, dim=1)              # [B, T, D]


class MambaLiteBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.ln = nn.LayerNorm(d_model)

        # per-token selective parameter projections]
        self.proj_u = nn.Linear(d_model, d_model)        # input write content
        self.proj_b = nn.Linear(d_model, d_model)        # write rule  B_t
        self.proj_c = nn.Linear(d_model, d_model)        # read rule   C_t
        self.proj_g = nn.Linear(d_model, d_model)        # gate        g_t
        self.proj_delta = nn.Linear(d_model, d_model)    # step size   delta_t

        # base dynamics A — one vector, reused at every step
        self.A_raw = nn.Parameter(torch.zeros(d_model))

        # output projection on the gated sequence
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: [B, T, D]
        z = self.ln(x)

        # project all per-token tensors first (slide 20)
        u = self.proj_u(z)                   
        b = self.proj_b(z)                   
        c = self.proj_c(z)                   
        g = self.proj_g(z)                   
        delta_raw = self.proj_delta(z)       

        # stable parameterisation
        #   A < 0, delta > 0  =>  a = exp(delta * A) in (0, 1]
        A = -F.softplus(self.A_raw)          # [D]
        delta = F.softplus(delta_raw)        
        a = torch.exp(delta * A)             

        # causal scan: emit one output vector per time step
        y = scan(a, b, c, u)                 

        # sigmoid gate + residual
        o = torch.sigmoid(g) * y             
        return x + self.W_o(o)               
