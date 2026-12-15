import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from skimage.morphology import skeletonize

def compute_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, fov: np.ndarray | None = None):
    """Vectorized confusion matrix calculation strictly restricted inside the FOV mask."""
    yt = (y_true > 0.5)
    yp = (y_prob >= float(threshold))
    if fov is not None:
        mask = (fov > 0.5)
        yt = yt[mask]
        yp = yp[mask]

    tp = float(np.sum(yt & yp))
    tn = float(np.sum((~yt) & (~yp)))
    fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp)))
    return tp, tn, fp, fn

def compute_cldice(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, fov: np.ndarray | None = None) -> float:
    """Centerline Dice (clDice) for topology and vascular graph continuity."""
    gt = (y_true > 0.5)
    pr = (y_prob >= float(threshold))
    if fov is not None:
        mask = (fov > 0.5)
        gt = gt & mask
        pr = pr & mask

    s_gt = skeletonize(gt)
    s_pr = skeletonize(pr)

    tprec = np.sum(s_pr & gt) / (np.sum(s_pr) + 1e-8)
    tsens = np.sum(s_gt & pr) / (np.sum(s_gt) + 1e-8)
    return float(2.0 * tprec * tsens / (tprec + tsens + 1e-8))

def evaluate_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, fov: np.ndarray | None = None) -> dict:
    """Computes all 9 standard clinical metrics."""
    tp, tn, fp, fn = compute_confusion_matrix(y_true, y_prob, threshold=threshold, fov=fov)

    sens = tp / (tp + fn + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + 1e-8
    mcc = float((tp * tn - fp * fn) / mcc_den)

    # AUC-ROC
    if fov is not None:
        mask = (fov > 0.5)
        yt_f = (y_true[mask] > 0.5).astype(int)
        yp_f = y_prob[mask]
    else:
        yt_f = (y_true > 0.5).flatten().astype(int)
        yp_f = y_prob.flatten()

    try:
        auc_roc = float(roc_auc_score(yt_f, yp_f))
        p_curve, r_curve, _ = precision_recall_curve(yt_f, yp_f)
        auc_pr = float(auc(r_curve, p_curve))
    except Exception:
        auc_roc, auc_pr = 0.0, 0.0

    cldice = compute_cldice(y_true, y_prob, threshold=threshold, fov=fov)

    return {
        "f1": float(f1),
        "dice": float(f1),
        "iou": float(iou),
        "sensitivity": float(sens),
        "sen": float(sens),
        "specificity": float(spec),
        "spe": float(spec),
        "precision": float(prec),
        "accuracy": float(acc),
        "acc": float(acc),
        "mcc": float(mcc),
        "auc_roc": float(auc_roc),
        "auc_pr": float(auc_pr),
        "cldice": float(cldice),
    }
