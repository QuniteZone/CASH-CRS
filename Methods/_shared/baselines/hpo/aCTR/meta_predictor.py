"""
MetaPredictor — AutoCTR 元预测器 (DEmb + SEmb + MLP, 无 GCN)。

对应 AutoCTR 论文 Section 3.1，以及原始代码 CTRAPI/core/MetaLearning.py。

核心结构:
  DEmb: nn.Embedding(n_datasets, em_size)  → 数据集嵌入
  SEmb: nn.Embedding(n_solutions, em_size) → 模型配置嵌入
  MLP:  Concat(DEmb[d], SEmb[s]) → (pred_auc, pred_logloss)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

log = logging.getLogger(__name__)


class MetaDataSet(Dataset):
    """MetaPredictor 训练数据集。

    每行: [dataset_id, solution_id, auc, logloss]
    """

    def __init__(self, data: np.ndarray):
        self.data = data

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index: int):
        dataset_id = int(self.data[index, 0])
        solution_id = int(self.data[index, 1])
        y = torch.tensor(self.data[index, 2:], dtype=torch.float32)
        return dataset_id, solution_id, y


class MetaPredictor(nn.Module):
    """AutoCTR 元预测器 (无 GCN 版本)。

    输入 (dataset_id, solution_id) → 输出 (pred_auc, pred_logloss)。

    Parameters
    ----------
    n_datasets : int
        预训练数据集数量 (=KB 中分类数据集数)。
    n_solutions : int
        解空间总大小 (=discrete_search_space.N_SOLUTIONS)。
    em_size : int
        Embedding 维度 (默认 32)。
    device : str
        'cpu' 或 'cuda:N'。
    """

    def __init__(
        self,
        n_datasets: int,
        n_solutions: int,
        em_size: int = 32,
        device: str = "cpu",
    ):
        super().__init__()
        self.device = device
        self.em_size = em_size
        self.n_datasets = n_datasets
        self.n_solutions = n_solutions

        # ── 嵌入层 ──
        self.Demb = nn.Embedding(n_datasets, em_size).to(device)
        self.Semb = nn.Embedding(n_solutions, em_size).to(device)

        # ── MLP ──
        self.dnnD = nn.Sequential(
            nn.Linear(em_size, em_size),
            nn.ReLU(),
        ).to(device)
        self.dnnS = nn.Sequential(
            nn.Linear(em_size, em_size),
            nn.ReLU(),
        ).to(device)
        self.output = nn.Sequential(
            nn.Linear(em_size * 2, 2),
            nn.Sigmoid(),
        ).to(device)

        self.loss_func = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=5e-4)

        # ── 数据归一化 (logloss) ──
        self.mms = MinMaxScaler(feature_range=(0, 1))

    def forward(
        self,
        dataset_id: torch.Tensor,
        solution_emb: torch.Tensor,
    ) -> torch.Tensor:
        """前向传播。

        Parameters
        ----------
        dataset_id : Tensor(B)
            数据集 ID。
        solution_emb : Tensor(B, E)
            配置的 embedding 向量。

        Returns
        -------
        Tensor(B, 2): (pred_auc, pred_logloss)
        """
        dt_emb = self.Demb(dataset_id)               # (B, E)
        dt_ten = self.dnnD(dt_emb)                   # (B, H)
        sl_ten = self.dnnS(solution_emb)              # (B, H)

        cat_ten = torch.cat((dt_ten, sl_ten), dim=1)  # (B, H*2)
        return self.output(cat_ten).to(torch.float32)

    def load_meta_data(
        self,
        meta_path: str,
        batch_size: int = 32,
        test_size: float = 0.2,
    ):
        """加载并准备元数据。

        meta_full.json 格式: [[dataset_id, solution_id, auc, logloss], ...]
        """
        with open(meta_path, "r") as f:
            meta_info = json.load(f)

        # 过滤异常 logloss
        meta_info = [t for t in meta_info if t[3] < 2]
        data = np.array(meta_info, dtype=np.float64)

        # 归一化 logloss
        data[:, 3] = self.mms.fit_transform(
            data[:, 3].reshape(-1, 1)
        ).reshape(1, -1)

        self.train_data, self.test_data = train_test_split(
            data, test_size=test_size, random_state=2022,
        )

        self.train_loader = DataLoader(
            MetaDataSet(self.train_data), batch_size=batch_size, shuffle=True,
        )
        self.test_loader = DataLoader(
            MetaDataSet(self.test_data), batch_size=batch_size, shuffle=True,
        )

        log.info(
            "Loaded meta data: %d train + %d test samples",
            len(self.train_data), len(self.test_data),
        )

    def evaluate(self, loader: DataLoader) -> float:
        """评估损失。"""
        with torch.no_grad():
            total_loss = 0.0
            for di, si, y in loader:
                di = di.to(self.device)
                si = si.to(self.device)
                solution_emb = self.Semb(si)
                y = y.to(self.device)
                y_pred = self(di, solution_emb)
                total_loss += self.loss_func(y_pred, y).item()
            return total_loss / max(len(loader), 1)

    def fit(
        self,
        epochs: int = 30,
        batch_size: int = 32,
        sample_num: int = 300,
    ):
        """预训练 MetaPredictor。

        注意: 此简单版没有 GCN，因此不需要 sample_num 参数。
        保留参数签名以兼容后续扩展。
        """
        if not hasattr(self, "train_loader"):
            raise RuntimeError(
                "Call load_meta_data() before fit()",
            )

        steps_per_epoch = len(self.train_data) // batch_size + 1
        log.info(
            "Training MetaPredictor: %d samples, %d epochs",
            len(self.train_data), epochs,
        )

        for epoch in range(epochs):
            total_loss = 0.0
            with tqdm(enumerate(self.train_loader), desc=f"Epoch {epoch+1}") as t:
                for _, (di, si, y) in t:
                    di = di.to(self.device)
                    si = si.to(self.device)
                    solution_emb = self.Semb(si)
                    y = y.to(self.device)

                    y_pred = self(di, solution_emb)
                    loss = self.loss_func(y_pred, y)

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    total_loss += loss.item()
                    t.set_postfix(loss=loss.item())

            avg_loss = total_loss / steps_per_epoch
            test_loss = self.evaluate(self.test_loader)
            log.info(
                "Epoch %d/%d: train_loss=%.6f, test_loss=%.6f",
                epoch + 1, epochs, avg_loss, test_loss,
            )

    def predict_solutions(
        self,
        dataset_id: int,
        solution_ids: list[int],
    ) -> np.ndarray:
        """批量预测 (auc, logloss)。

        Returns
        -------
        ndarray of shape (len(solution_ids), 2): [[auc, logloss], ...]
        """
        self.eval()
        with torch.no_grad():
            di = torch.tensor([dataset_id], device=self.device)
            si = torch.tensor(solution_ids, device=self.device)
            solution_emb = self.Semb(si)
            di_batch = di.expand(len(solution_ids), -1).squeeze(-1)
            y_pred = self(di_batch, solution_emb)
            return y_pred.cpu().numpy()

    def fine_tune_demb(
        self,
        new_info: list[tuple[int, float, float]],
        epochs: int = 5,
        batch_size: int = 32,
        lr_demb: float = 1e-3,
        lr_other: float = 5e-4,
    ):
        """仅更新 DEmb 的微调 (交替优化 Step 1)。

        Parameters
        ----------
        new_info : list of (solution_id, auc, logloss)
            新数据集上的评估记录。
        epochs : int
            微调 epoch 数。
        """
        if not new_info:
            log.warning("fine_tune_demb: empty new_info, skipping")
            return

        # 构造训练集 (dataset_id=0 表示新数据集)
        rows = [[0, sid, auc, min(ll, 1)] for sid, auc, ll in new_info]
        data = np.array(rows, dtype=np.float64)
        data[:, 3] = self.mms.transform(data[:, 3].reshape(-1, 1)).reshape(1, -1)

        loader = DataLoader(
            MetaDataSet(data), batch_size=batch_size, shuffle=True,
        )

        # 分组优化: DEmb 高学习率 / 其他冻结
        all_params = [
            {
                "params": [
                    p for n, p in self.named_parameters() if "Demb" not in n
                ],
                "lr": lr_other,
            },
            {
                "params": [
                    p for n, p in self.named_parameters() if "Demb" in n
                ],
                "lr": lr_demb,
            },
        ]
        optimizer = torch.optim.Adam(all_params)

        self.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for di, si, y in loader:
                di = di.to(self.device)
                si = si.to(self.device)
                solution_emb = self.Semb(si)
                y = y.to(self.device)

                y_pred = self(di, solution_emb)
                loss = self.loss_func(y_pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            log.info(
                "  DEmb fine-tune epoch %d/%d: loss=%.6f",
                epoch + 1, epochs, total_loss / max(len(loader), 1),
            )

    def save(self, path: str):
        """保存模型权重。"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "n_datasets": self.n_datasets,
                "n_solutions": self.n_solutions,
                "em_size": self.em_size,
                "mms": self.mms,
            },
            path,
        )
        log.info("MetaPredictor saved to %s", path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "MetaPredictor":
        """加载模型权重。"""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            n_datasets=checkpoint["n_datasets"],
            n_solutions=checkpoint["n_solutions"],
            em_size=checkpoint["em_size"],
            device=device,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "mms" in checkpoint:
            model.mms = checkpoint["mms"]
        log.info("MetaPredictor loaded from %s", path)
        return model
