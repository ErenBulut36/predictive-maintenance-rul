"""PyTorch GPU (CUDA) derin öğrenme eğitimi: 1D-CNN ve Attention Bi-LSTM (5-Fold GroupKFold)."""

from __future__ import annotations

import json
import random
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    CYCLE_COL,
    DATA_PROCESSED_DIR,
    DEFAULT_SUBSET,
    ID_COL,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_SEED,
    SEQ_LEN,
)
from src.data_loader import load_cmapss
from src.deep_models import create_deep_model
from src.metrics import evaluate_predictions


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_deep_channel_cols(feature_config: Dict[str, object]) -> List[str]:
    """Derin modeller için zaman serisi kanallarını seçer (sensörler + başlangıç sapmaları + yaş)."""
    selected_sensors = list(feature_config["selected_sensors"])  # type: ignore[arg-type]
    selected_ops = list(feature_config.get("selected_ops", []))  # type: ignore[arg-type]
    channels: List[str] = [CYCLE_COL] + selected_ops + selected_sensors
    channels += [f"{s}_base_delta" for s in selected_sensors]
    channels += [f"{s}_ema_diff" for s in selected_sensors]
    return channels


def build_causal_sequences(
    df: pd.DataFrame,
    channel_cols: Sequence[str],
    seq_len: int = SEQ_LEN,
    scaler: StandardScaler | None = None,
    last_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Her motorun zaman serisinden sol-dolgulu (causal) kayar pencereler oluşturur.

    Returns:
        (X_seq [N, seq_len, C], unit_ids [N], cycles [N])
    """
    sorted_df = df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)
    raw_matrix = sorted_df[list(channel_cols)].to_numpy(dtype=np.float32)
    if scaler is not None:
        raw_matrix = scaler.transform(raw_matrix).astype(np.float32)

    n_channels = raw_matrix.shape[1]
    unit_ids = sorted_df[ID_COL].to_numpy()
    cycles = sorted_df[CYCLE_COL].to_numpy()

    seq_list: List[np.ndarray] = []
    out_units: List[int] = []
    out_cycles: List[int] = []

    # Motor sınırlarını indeksle
    unique_units, start_indices, counts = np.unique(unit_ids, return_index=True, return_counts=True)
    for uid, start, count in zip(unique_units, start_indices, counts):
        eng_arr = raw_matrix[start : start + count]
        eng_cycles = cycles[start : start + count]

        if last_only:
            indices = [count - 1]
        else:
            indices = range(count)

        # Başına (seq_len - 1) adet ilk döngü tekrarı ekleyerek tek dilimlemeyle hızlandır
        pad = np.repeat(eng_arr[0:1], seq_len - 1, axis=0)
        padded = np.concatenate([pad, eng_arr], axis=0)  # (count + seq_len - 1, C)

        for idx in indices:
            # idx anı padded dizisinde (idx + seq_len - 1) konumundadır
            window = padded[idx : idx + seq_len]
            seq_list.append(window)
            out_units.append(int(uid))
            out_cycles.append(int(eng_cycles[idx]))

    X_seq = np.asarray(seq_list, dtype=np.float32)
    assert X_seq.shape[1:] == (seq_len, n_channels)
    return X_seq, np.asarray(out_units, dtype=np.int64), np.asarray(out_cycles, dtype=np.int64)


def _predict_batched(model: nn.Module, X_seq: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            xb = torch.from_numpy(X_seq[start : start + batch_size]).to(device)
            yb = model(xb).detach().cpu().numpy()
            preds.append(yb)
    return np.clip(np.concatenate(preds, axis=0), 0.0, None)


def _train_single_fold(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int,
    max_epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    patience: int = 8,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, float]:
    _seed_everything(seed)
    model = create_deep_model(arch=arch, in_channels=X_tr.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_rmse = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    best_va_preds = np.zeros_like(y_va, dtype=np.float64)
    stale = 0

    for _epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        va_preds = _predict_batched(model, X_va, device=device)
        va_rmse = float(np.sqrt(np.mean((va_preds - y_va) ** 2)))
        if va_rmse < best_rmse - 1e-4:
            best_rmse = va_rmse
            best_va_preds = va_preds
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    return best_state, best_va_preds, best_rmse


def predict_deep_ensemble(
    bundle_path: str,
    df: pd.DataFrame,
    last_only: bool = False,
    device: torch.device | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kaydedilmiş 5-katmanlı PyTorch ensemble dosyasıyla tahmin üretir."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location=dev, weights_only=False)
    arch = bundle["arch"]
    channel_cols = bundle["channel_cols"]
    seq_len = int(bundle["seq_len"])

    fold_preds: List[np.ndarray] = []
    units_ref = np.array([])
    cycles_ref = np.array([])

    for fold_item in bundle["folds"]:
        scaler = StandardScaler()
        scaler.mean_ = fold_item["scaler_mean"]
        scaler.scale_ = fold_item["scaler_scale"]
        scaler.var_ = fold_item["scaler_var"]
        scaler.n_features_in_ = len(channel_cols)

        X_seq, units_ref, cycles_ref = build_causal_sequences(
            df, channel_cols=channel_cols, seq_len=seq_len, scaler=scaler, last_only=last_only
        )
        model = create_deep_model(arch=arch, in_channels=len(channel_cols)).to(dev)
        model.load_state_dict(fold_item["state_dict"])
        fold_preds.append(_predict_batched(model, X_seq, device=dev))

    mean_preds = np.clip(np.mean(fold_preds, axis=0), 0.0, None)
    return mean_preds, units_ref, cycles_ref


def train_all_deep(subset: str = DEFAULT_SUBSET) -> Dict[str, Dict[str, object]]:
    """1D-CNN ve Attention Bi-LSTM modellerini RTX 3060 GPU (CUDA) üzerinde eğitir."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[DEEP] Eğitim cihazı: {device} ({gpu_name})")

    feature_config = json.loads((MODELS_DIR / "feature_config.json").read_text(encoding="utf-8"))
    channel_cols = get_deep_channel_cols(feature_config)

    train_feat = pd.read_parquet(DATA_PROCESSED_DIR / f"train_features_{subset}.parquet")
    test_feat = pd.read_parquet(DATA_PROCESSED_DIR / f"test_features_{subset}.parquet")
    _, _, y_test = load_cmapss(subset=subset)

    train_feat = train_feat.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)
    test_feat = test_feat.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)
    y_test_sorted = y_test.sort_values(ID_COL).reset_index(drop=True)
    y_test_true = y_test_sorted["rul_true"].to_numpy(dtype=np.float64)

    y_all = train_feat["rul"].to_numpy(dtype=np.float64)
    groups = train_feat[ID_COL].to_numpy()
    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(train_feat, y_all, groups=groups))

    model_specs = [
        ("cnn1d", "1D-CNN (Temporal ConvNet)", "Derin Öğrenme (PyTorch)"),
        ("bilstm", "Attention Bi-LSTM", "Derin Öğrenme (PyTorch)"),
    ]

    results: Dict[str, Dict[str, object]] = {}
    pred_last_df = y_test_sorted[[ID_COL, "max_cycle", "rul_true"]].copy()
    pred_traj_df = test_feat[[ID_COL, CYCLE_COL, "rul_true_cycle"]].copy()

    for arch, display_name, category in model_specs:
        print(f"\n[DEEP] Eğitiliyor: {display_name} ({N_SPLITS}-Fold GroupKFold, seq_len={SEQ_LEN})...")
        t0 = time.perf_counter()
        oof_preds = np.zeros(len(train_feat), dtype=np.float64)
        saved_folds: List[Dict[str, object]] = []
        test_last_fold_preds: List[np.ndarray] = []
        test_traj_fold_preds: List[np.ndarray] = []

        for fold, (tr_idx, va_idx) in enumerate(splits):
            tr_df = train_feat.iloc[tr_idx]
            va_df = train_feat.iloc[va_idx]

            # Scaler yalnızca bu katmanın eğitim motorları üzerinde fit edilir (sıfır sızıntı)
            scaler = StandardScaler()
            scaler.fit(tr_df[channel_cols].to_numpy(dtype=np.float32))

            X_tr_seq, _, _ = build_causal_sequences(tr_df, channel_cols, seq_len=SEQ_LEN, scaler=scaler)
            X_va_seq, _, _ = build_causal_sequences(va_df, channel_cols, seq_len=SEQ_LEN, scaler=scaler)
            y_tr_fold = tr_df["rul"].to_numpy(dtype=np.float64)
            y_va_fold = va_df["rul"].to_numpy(dtype=np.float64)

            best_state, va_preds, best_va_rmse = _train_single_fold(
                arch=arch,
                X_tr=X_tr_seq,
                y_tr=y_tr_fold,
                X_va=X_va_seq,
                y_va=y_va_fold,
                device=device,
                seed=RANDOM_SEED + fold,
            )
            oof_preds[va_idx] = va_preds

            # Test tahminleri (son döngü + tam yörünge)
            model = create_deep_model(arch=arch, in_channels=len(channel_cols)).to(device)
            model.load_state_dict(best_state)

            X_te_last, te_units, _ = build_causal_sequences(
                test_feat, channel_cols, seq_len=SEQ_LEN, scaler=scaler, last_only=True
            )
            assert np.array_equal(te_units, y_test_sorted[ID_COL].to_numpy())
            test_last_fold_preds.append(_predict_batched(model, X_te_last, device=device))

            X_te_traj, _, _ = build_causal_sequences(
                test_feat, channel_cols, seq_len=SEQ_LEN, scaler=scaler, last_only=False
            )
            test_traj_fold_preds.append(_predict_batched(model, X_te_traj, device=device))

            saved_folds.append(
                {
                    "fold": fold,
                    "val_rmse": round(best_va_rmse, 4),
                    "state_dict": best_state,
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                    "scaler_var": scaler.var_,
                }
            )
            print(f"    Fold {fold + 1}/{N_SPLITS} -> Val RMSE: {best_va_rmse:.2f}")

        elapsed = time.perf_counter() - t0
        test_last_preds = np.clip(np.mean(test_last_fold_preds, axis=0), 0.0, None)
        test_traj_preds = np.clip(np.mean(test_traj_fold_preds, axis=0), 0.0, None)

        cv_metrics = evaluate_predictions(y_all, oof_preds)
        test_metrics = evaluate_predictions(y_test_true, test_last_preds)

        bundle_path = MODELS_DIR / f"{arch}_ensemble.pt"
        torch.save(
            {
                "arch": arch,
                "display_name": display_name,
                "channel_cols": channel_cols,
                "seq_len": SEQ_LEN,
                "folds": saved_folds,
            },
            bundle_path,
        )

        pred_last_df[f"pred_{arch}"] = test_last_preds
        pred_traj_df[f"pred_{arch}"] = test_traj_preds

        results[arch] = {
            "model_key": arch,
            "display_name": display_name,
            "category": category,
            "device": f"{device} ({gpu_name})",
            "seq_len": SEQ_LEN,
            "num_channels": len(channel_cols),
            "train_seconds": round(elapsed, 2),
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
        }
        print(
            f"  -> CV RMSE: {cv_metrics['rmse']:.2f} | "
            f"Test RMSE: {test_metrics['rmse']:.2f} | "
            f"Test MAE: {test_metrics['mae']:.2f} | "
            f"NASA Skoru: {test_metrics['nasa_score']:.1f} | "
            f"Süre: {elapsed:.1f}s"
        )

    (MODELS_DIR / "deep_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pred_last_df.to_parquet(MODELS_DIR / "test_last_preds_deep.parquet", index=False)
    pred_traj_df.to_parquet(MODELS_DIR / "test_traj_preds_deep.parquet", index=False)
    print(f"\n[DEEP] Tüm sonuçlar kaydedildi -> {MODELS_DIR / 'deep_results.json'}")
    return results


if __name__ == "__main__":
    train_all_deep(DEFAULT_SUBSET)
