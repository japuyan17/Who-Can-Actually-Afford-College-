import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from src.config import FEATURES, SEED
from src.features import preprocessor


class TorchNet:
    def __init__(self, classify):
        self.classify = classify

    def fit(self, train, target):
        torch.manual_seed(SEED)
        fit_i, val_i = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED)
                            .split(train, groups=train.institution))
        self.prep = preprocessor()
        x_fit = self._tensor(self.prep.fit_transform(train.iloc[fit_i][FEATURES]))
        x_val = self._tensor(self.prep.transform(train.iloc[val_i][FEATURES]))
        y = train[target].to_numpy(dtype=float)
        self.mu, self.sd = (0, 1) if self.classify else (y[fit_i].mean(), y[fit_i].std())
        t = self._tensor((y - self.mu) / self.sd)

        self.net = nn.Sequential(nn.Linear(x_fit.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.005, weight_decay=0.01)
        loss_fn = nn.BCEWithLogitsLoss() if self.classify else nn.MSELoss()

        best, wait, state = np.inf, 0, None
        for _ in range(300):
            self.net.train()
            for batch in torch.randperm(len(x_fit)).split(128):
                optimizer.zero_grad()
                loss_fn(self.net(x_fit[batch]).squeeze(1), t[fit_i][batch]).backward()
                optimizer.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(x_val).squeeze(1), t[val_i]).item()
            if val_loss < best:
                best, wait = val_loss, 0
                state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait == 25:
                    break
        self.net.load_state_dict(state)
        return self

    def predict(self, df):
        with torch.no_grad():
            out = self.net(self._tensor(self.prep.transform(df[FEATURES]))).squeeze(1)
        if self.classify:
            return torch.sigmoid(out).numpy()
        return out.numpy() * self.sd + self.mu

    @staticmethod
    def _tensor(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32)
