"""Select frozen graph readouts on stratified or official validation masks."""

import numpy as np

from .frozen_calibration import calibrate_logits
from .representation_eval import fit_linear_probe


def select_readout(readouts, owner, split, y, seed, device, epochs, stratified):
    train = np.flatnonzero(split.train_mask)
    validation = np.flatnonzero(split.validation_mask)
    stopping = None if split.stopping_mask is None else np.flatnonzero(split.stopping_mask)
    best_key, best_logits, best_name = None, None, None
    diagnostics = {}
    for name, compact in readouts.items():
        logits, probe = fit_linear_probe(compact if owner is None else compact[owner], train, y[train], num_classes=int(y[train].max()) + 1,
                                        stop_rows=stopping, stop_labels=y[stopping] if stopping is not None else None,
                                        seed=seed, epochs=epochs, device=device)
        if stratified:
            logits, calibration = calibrate_logits(logits, train, y[train], validation, y[validation])
        else:
            calibration = {"selection": "official split"}
        accuracy = float(np.mean(logits[validation].argmax(1) == y[validation]))
        key = (float(calibration.get("selected_validation_score", accuracy)), -compact.shape[1])
        diagnostics[name] = {"validation_accuracy": accuracy, "dimension": compact.shape[1],
                             "probe": probe, "calibration": calibration}
        if best_key is None or key > best_key:
            best_key, best_name, best_logits = key, name, logits
    return best_name, best_logits, diagnostics
