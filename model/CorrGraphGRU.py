import torch
import torch.nn as nn

class CorrGraphGRU(nn.Module):
    def __init__(self, A_corr, hidden_dim, past, future):
        super().__init__()

        self.num_nodes = A_corr.shape[0]
        self.past = past
        self.future = future
        self.hidden_dim = hidden_dim
        A = torch.tensor(A_corr, dtype=torch.float32)
        self.register_buffer("A", A)  # 自动 .to(device)

        self.gru = nn.GRU(
            input_size=self.num_nodes,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, self.num_nodes * future)

    def forward(self, x):
        """
        x: (B, 10, 11) or (B, 11, 10)
        """

        # 保证 (B, T, N)
        if x.shape[1] == self.num_nodes:
            x = x.transpose(1, 2)

        B, T, N = x.shape

        x_g = []

        for t in range(T):
            xt = x[:, t]            # (B, 11)
            xt = torch.matmul(xt, self.A.T)  # Graph convolution
            x_g.append(xt)

        x_g = torch.stack(x_g, dim=1)  # (B, 10, 11)

        h, _ = self.gru(x_g)
        h_last = h[:, -1]

        out = self.fc(h_last)
        out = out.view(B, self.future, self.num_nodes)

        return out

class CorrGraphGRUWrapper:
    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")

        self.model = CorrGraphGRU(
            A_corr=ckpt["A_corr"],
            hidden_dim=ckpt["hidden_dim"],
            past=ckpt["past"],
            future=ckpt["future"]
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.past = ckpt["past"]
        self.num_nodes = ckpt["A_corr"].shape[0]
        mean_speed = ckpt["mean_speed"]  # (N,)
        std_speed = ckpt["std_speed"]  # (N,)
        self.mean = torch.tensor(mean_speed, dtype=torch.float32)
        self.std = torch.tensor(std_speed, dtype=torch.float32)
    def infer(self, payload):
        if isinstance(payload, list):
            flat_x = payload
        elif isinstance(payload, dict):
            flat_x = payload["x"]
        else:
            raise TypeError(f"Unsupported payload type: {type(payload)}")

        x = torch.tensor(flat_x, dtype=torch.float32)
        x = x.view(self.past, self.num_nodes)  # (T, N)

        if x.shape != (self.past, self.num_nodes):
            raise ValueError(f"Expected {(self.past, self.num_nodes)}, got {tuple(x.shape)}")

        x = x.unsqueeze(0)  # (1, T, N)

        with torch.no_grad():
            y = self.model(x)  # (1, future, num_nodes)
            y_real = y * self.std + self.mean
            print(y_real)
        y_real = y_real.squeeze(0).tolist()


        response = {
            "y": y_real
        }
        return response







