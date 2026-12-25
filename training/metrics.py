import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, hamming_loss


def compute_metrics(
    sent_preds: np.ndarray,
    sent_targets: np.ndarray,
    emo_probs: np.ndarray = None,
    emo_targets: np.ndarray = None,
    has_emotion: bool = False,
) -> dict:
    """Tính đầy đủ độ đo chuẩn CMU-MOSI / CMU-MOSEI: MAE, Corr, Acc-2 (Non-zero), F1, Acc-7 & Multi-label Emotion."""
    sent_preds = np.asarray(sent_preds, dtype=np.float32).reshape(-1)
    sent_targets = np.asarray(sent_targets, dtype=np.float32).reshape(-1)

    mae = float(np.mean(np.abs(sent_preds - sent_targets)))
    corr = (
        float(pearsonr(sent_preds, sent_targets)[0])
        if np.std(sent_preds) > 1e-6 and np.std(sent_targets) > 1e-6
        else 0.0
    )

    non_zeros = sent_targets != 0
    if np.any(non_zeros):
        y_true_bin = (sent_targets[non_zeros] > 0).astype(int)
        y_pred_bin = (sent_preds[non_zeros] > 0).astype(int)
    else:
        y_true_bin = (sent_targets >= 0).astype(int)
        y_pred_bin = (sent_preds >= 0).astype(int)

    acc2 = float(accuracy_score(y_true_bin, y_pred_bin))
    f1 = float(f1_score(y_true_bin, y_pred_bin, average="weighted", zero_division=0))

    pred_7 = np.clip(np.round(sent_preds), -3, 3).astype(int)
    true_7 = np.clip(np.round(sent_targets), -3, 3).astype(int)
    acc7 = float(accuracy_score(true_7, pred_7))

    metrics = {"mae": mae, "corr": corr, "acc2": acc2, "f1": f1, "acc7": acc7}

    if has_emotion and emo_probs is not None and emo_targets is not None:
        emo_pred_bin = (emo_probs >= 0.5).astype(int)
        emo_true_bin = (emo_targets >= 0.5).astype(int)
        metrics["emo_micro_f1"] = float(f1_score(emo_true_bin, emo_pred_bin, average="micro", zero_division=0))
        metrics["emo_macro_f1"] = float(f1_score(emo_true_bin, emo_pred_bin, average="macro", zero_division=0))
        metrics["emo_weighted_f1"] = float(f1_score(emo_true_bin, emo_pred_bin, average="weighted", zero_division=0))
        metrics["emo_hamming_loss"] = float(hamming_loss(emo_true_bin, emo_pred_bin))
        metrics["emo_label_acc"] = float(accuracy_score(emo_true_bin.flatten(), emo_pred_bin.flatten()))

    return metrics
