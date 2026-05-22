import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np

# ------------------- 1. Data -------------------
def generate_complex_timeseries(T=1500, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t = torch.linspace(0, 15, T)
    trend = 0.02*t**2 - 0.5*t + 3.0
    s1 = 2.0*torch.sin(2*torch.pi*t/1.0)
    s2 = 1.5*torch.sin(2*torch.pi*t/3.0+0.5)
    s3 = 3.0*torch.sin(2*torch.pi*t/7.0)
    amp = 1.0 + 0.8*torch.sin(torch.pi*t/10.0)**2
    regime = torch.zeros_like(t)
    for i,sh in enumerate([300,600,900,1200]):
        if i%2==0:
            regime[sh:] += 2.0*(i//2+1)
        else:
            regime[sh:] -= 1.5*(i//2+1)
    noise = 0.1*torch.randn(T)
    scale = 0.05 + 0.2*(t/t.max())
    spike = torch.zeros(T)
    for loc in torch.rand(10)*T:
        i = int(loc); spike[max(0,i-5):min(T,i+5)] = 1.0
    data = trend + amp*(s1+s2+s3) + regime + scale*noise + 3*spike*torch.randn(T)
    return (data-data.mean())/(data.std()+1e-8)

def train_test_split(d, r=0.7):
    i = int(len(d)*r)
    return d[:i], d[i:]

# ------------------- 2. Local Specialist -------------------
class LocalTransformer(nn.Module):
    def __init__(self, d=32, h=4, L=10, nl=2):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(1, L, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=h, dim_feedforward=64,
                                         dropout=0.1, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, nl)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        x = self.inp(x) + self.pos
        x = self.enc(x)
        return self.out(x[:, -1, :]).squeeze(-1)

    def qkv_weight(self):
        return self.enc.layers[0].self_attn.in_proj_weight.detach().clone()  # (3*d, d)

# ------------------- 3. Convolutional Synthesizer -------------------
class ConvSynthesizer(nn.Module):
    def __init__(self, K=10, d_loc=32, d_glob=64, kernel_size=(3,3)):
        super().__init__()
        self.K = K
        self.d_loc = d_loc
        self.d_glob = d_glob
        in_channels = 1
        out_channels = 4
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=(kernel_size[0]//2, kernel_size[1]//2))
        self.pool = nn.AdaptiveAvgPool2d((3 * d_glob, d_glob))

    def forward(self, stack):
        batch = stack.unsqueeze(1)
        conv_out = torch.relu(self.conv(batch))
        pooled = self.pool(conv_out)
        channel_mean = pooled.mean(dim=1)
        channel_mean = channel_mean.squeeze(1)
        x = channel_mean.mean(dim=0)
        return x

# ------------------- 4. ChronoFormer (Wrapper for Conv Synth) -------------------
class ChronoFormer(nn.Module):
    def __init__(self, K=10, d_loc=32, d_glob=64):
        super().__init__()
        self.synth = ConvSynthesizer(K=K, d_loc=d_loc, d_glob=d_glob)

    def forward(self, stack):
        return self.synth(stack)

# ------------------- 5. Global Predictor -------------------
class GlobalTransformer(nn.Module):
    def __init__(self, d=64, h=8, L=10, nl=3):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(1, L, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=h, dim_feedforward=128,
                                         dropout=0.1, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, nl)
        self.out = nn.Linear(d, 1)

    def set_qkv(self, w):
        self.enc.layers[0].self_attn.in_proj_weight = nn.Parameter(w)

    def forward(self, x):
        x = self.inp(x) + self.pos
        x = self.enc(x)
        return self.out(x[:, -1, :]).squeeze(-1)

# ------------------- 5. Standard Transformer -------------------
class StdTransformer(nn.Module):
    def __init__(self, d=64, h=8, L=10, nl=3):
        super().__init__()
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(1, L, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=h, dim_feedforward=128,
                                         dropout=0.1, batch_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, nl)
        self.out = nn.Linear(d, 1)
    def forward(self, x):
        x = self.inp(x) + self.pos
        x = self.enc(x)
        return self.out(x[:, -1, :]).squeeze(-1)

# ------------------- 6. Helpers -------------------
def windows(data, ws=10):
    X, y = [], []
    for i in range(len(data)-ws):
        X.append(data[i:i+ws])
        y.append(data[i+ws])
    return torch.stack(X), torch.stack(y)

# ------------------- 7. ChronoFormer Training -------------------
def train_chronoformer(train, test, epochs=100, ws=10, K=10):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {dev}')
    cl = len(train)//K
    chunks = [train[i*cl:(i+1)*cl] for i in range(K)]
    loc = [LocalTransformer(d=32, L=ws).to(dev) for _ in range(K)]
    synth = ChronoFormer(K=K, d_loc=32, d_glob=64).to(dev)
    glob = GlobalTransformer(d=64, L=ws).to(dev)

    opt_loc = [optim.Adam(m.parameters(), 1e-3) for m in loc]
    opt_synth = optim.Adam(synth.parameters(), 1e-3)
    opt_glob = optim.Adam(glob.parameters(), 1e-3)
    loss_fn = nn.MSELoss()

    t0 = time.time()
    for ep in range(epochs):
        ep_loss = 0.0
        for k in range(K):
            ch = chunks[k]
            if len(ch) <= ws+1: continue
            i = torch.randint(0, len(ch)-ws-1, (1,)).item()
            x = ch[i:i+ws].unsqueeze(0).unsqueeze(-1).to(dev)
            y = ch[i+ws].unsqueeze(0).to(dev)
            # 1. Train local
            opt_loc[k].zero_grad()
            loss_loc = loss_fn(loc[k](x), y)
            loss_loc.backward()
            opt_loc[k].step()
            # 2. Synthesize (detached)
            with torch.no_grad():
                w_loc = torch.stack([m.qkv_weight() for m in loc])
                w_s = synth(w_loc)
            glob.set_qkv(w_s.detach())
            # 3. Train global
            opt_glob.zero_grad()
            pg = glob(x)
            loss_g = loss_fn(pg, y)
            loss_g.backward()
            opt_glob.step()
            # 4. Train synthesizer
            opt_synth.zero_grad()
            w_loc_g = torch.stack([m.qkv_weight() for m in loc])
            w_s_g = synth(w_loc_g)
            glob.set_qkv(w_s_g)
            pg_g = glob(x)
            loss_s = loss_fn(pg_g, y)
            loss_s.backward()
            opt_synth.step()
            ep_loss += loss_s.item()

        if ep % 10 == 0 or ep == epochs - 1:
            print(f'ChronoFormer [Epoch {ep+1:3d}] Loss: {ep_loss/K:.6f}')

    train_t = time.time() - t0
    # Test
    with torch.no_grad():
        Xt, yt = windows(test, ws)
        Xt = Xt.unsqueeze(-1).to(dev)
        yt = yt.to(dev)
        w_loc = torch.stack([m.qkv_weight() for m in loc])
        w_s = synth(w_loc)
        glob.set_qkv(w_s)
        preds = glob(Xt)
        mse = loss_fn(preds, yt).item()
    # Param count
    params = (
        sum(p.numel() for m in loc for p in m.parameters()) +
        sum(p.numel() for p in synth.parameters()) +
        sum(p.numel() for p in glob.parameters() if p is not glob.enc.layers[0].self_attn.in_proj_weight)
    )
    return mse, train_t, params

# ------------------- 8. RUN -------------------

def train_std_transformer(train, test, epochs=100, ws=10):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StdTransformer(d=64, L=ws).to(dev)
    opt = optim.Adam(model.parameters(), 1e-3)
    loss_fn = nn.MSELoss()

    X, y = windows(train, ws)
    X = X.unsqueeze(-1).to(dev)
    y = y.to(dev)

    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        L = 0.0
        for i in perm:
            opt.zero_grad()
            loss = loss_fn(model(X[i:i+1]), y[i:i+1])
            loss.backward()
            opt.step()
            L += loss.item()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f'StdTrans [Epoch {ep+1:3d}] Loss: {L/len(X):.6f}')
    train_t = time.time() - t0

    model.eval()
    with torch.no_grad():
        Xt, yt = windows(test, ws)
        Xt = Xt.unsqueeze(-1).to(dev)
        yt = yt.to(dev)
        mse = loss_fn(model(Xt), yt).item()

    params = sum(p.numel() for p in model.parameters())
    return mse, train_t, params


# ------------------- 8. RUN -------------------
if __name__ == '__main__':
    data = generate_complex_timeseries(T=1500, seed=42)
    tr, te = train_test_split(data, 0.7)

    print('='*80)
    print('CHRONOFORMER – FINAL, NO UP-PROJECTION')
    print('='*80)

    cf_mse, cf_t, cf_p = train_chronoformer(tr, te, epochs=100, ws=10, K=10)

    print('\n' + '='*80)
    print('STANDARD TRANSFORMER')
    print('='*80)

    std_mse, std_t, std_p = train_std_transformer(tr, te, epochs=100, ws=10)

    print('\n' + '='*80)
    print('FINAL RESULTS')
    print('='*80)
    print(f'{"Method":<20} {"Test MSE":<12} {"Time (s)":<10} {"Params"}')
    print('-'*80)
    print(f'{"ChronoFormer":<20} {cf_mse:<12.6f} {cf_t:<10.1f} {cf_p}')
    print(f'{"Standard":<20} {std_mse:<12.6f} {std_t:<10.1f} {std_p}')
    print('-'*80)
    winner = 'ChronoFormer' if cf_mse < std_mse else 'Standard'
    print(f'WINNER: {winner} by {abs(cf_mse - std_mse):.6f} MSE')
