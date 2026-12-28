"""Prior adjustment for a linear probe fitted on a class-stratified node sample."""

import numpy as np
from scipy.special import softmax


def calibrate_logits(logits, train_rows, train_labels, validation_rows, validation_labels):
    """Select an intercept change using unlabelled predictions and stratified validation data.

    EM estimates deployment class frequencies under label shift. Since validation
    also samples a fixed quota per class, compare candidate decisions using
    validation recalls averaged with the estimated deployment frequencies.
    Temperature calibrates the confidence scale before EM. Final logits retain
    the probabilities' class ordering and compensate for the training prior.
    """
    x = np.asarray(logits, dtype=np.float64)
    train, val = np.asarray(train_rows), np.asarray(validation_rows)
    train_y, val_y = np.asarray(train_labels), np.asarray(validation_labels)
    if (x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all()
            or any(rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) == 0
                   or rows.min() < 0 or rows.max() >= len(x) or np.unique(rows).size != rows.size
                   for rows in (train, val))
            or np.intersect1d(train, val).size):
        raise ValueError("expected finite category logits and disjoint training/validation node rows")
    classes = x.shape[1]
    for labels, rows in ((train_y, train), (val_y, val)):
        if labels.shape != rows.shape or labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= classes:
            raise ValueError("label IDs must match the selected rows")
    source = np.bincount(train_y, minlength=classes).astype(np.float64)
    val_counts = np.bincount(val_y, minlength=classes)
    if (source == 0).any() or (val_counts == 0).any():
        raise ValueError("stratified class-prior calibration requires every class in both labelled masks")
    source /= source.sum()
    # Bound the temperature search and choose it using held-out cross-entropy.
    temperatures = (1., .75, 1.5, 2.)
    validation_prob = [softmax(x[val] / temp, axis=1) for temp in temperatures]
    nll = [-np.log(np.maximum(prob[np.arange(len(val)), val_y], 1e-15)).mean() for prob in validation_prob]
    temp = temperatures[int(np.argmin(nll))]
    unlabeled = np.ones(len(x), dtype=bool)
    unlabeled[train] = False
    unlabeled[val] = False
    if not unlabeled.any():
        raise ValueError("deployment prior estimation requires unlabelled nodes")
    posterior = softmax(x[unlabeled] / temp, axis=1)
    prior = source.copy()
    for iteration in range(80):
        responsibilities = posterior * (prior / source)
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
        # One pseudo-observation per category prevents disappearance of a class.
        updated = (responsibilities.sum(axis=0) + 1.) / (len(posterior) + classes)
        change = np.max(np.abs(updated - prior))
        prior = updated
        if change < 1e-6:
            break
    offset = temp * np.log(prior / source)
    best_score, best_strength = -1., 0.
    records = {}
    for strength in (0., .5, 1.):
        hits = (x[val] + strength * offset).argmax(axis=1) == val_y
        recall = np.bincount(val_y, weights=hits, minlength=classes) / val_counts
        score = float(recall @ prior)
        records[str(strength)] = score
        if score > best_score:
            best_score, best_strength = score, strength
    return (x + best_strength * offset).astype(np.float32), {
        "selection": "deployment-prior-weighted validation accuracy",
        "estimated_target_prior": prior.tolist(), "training_prior": source.tolist(),
        "temperature": temp, "em_iterations": iteration + 1,
        "selected_strength": best_strength, "weighted_validation_accuracies": records,
        "selected_validation_score": best_score,
    }
