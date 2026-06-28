import h5py
import numpy as np
import builtins
import subprocess
from .constants import NUM_ASTROPARAMS, CLASSIFIER_MODEL_TYPE, REGRESSOR_MODEL_TYPE, UNIFORM_REGRESSOR_INF_VAL, UNIFORM_THRESHOLD_SMF, POSTERIOR_REGRESSOR_INF_VAL, POSTERIOR_THRESHOLD_SMF
import tensorflow as tf

def get_gpu_count():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            encoding="utf-8"
        )
        gpus = [line.strip() for line in output.strip().split("\n") if line.strip()]
        return len(gpus)
    except Exception:
        return 0

def get_data(path, inf_val, log=True):
    with h5py.File(path, "r") as f:
        data = np.array(f["data"], dtype=np.float32)
        x = data[:, :NUM_ASTROPARAMS]
        y = data[:, NUM_ASTROPARAMS:]
        if log:
            y = np.log10(y)
            y[y == -np.inf] = inf_val
    return x, y

def get_data_for_reg(path, inf_val):
    return get_data(path, inf_val=inf_val, log=True)

def get_data_for_cls(path, inf_val):
    x, y = get_data(path, inf_val=inf_val, log=True)
    y = np.where(y == inf_val, 1.0, 0.0)
    return x, y

def load_train_test_data(train_path, val_path, test_path, inf_val, model=REGRESSOR_MODEL_TYPE):
    if model == REGRESSOR_MODEL_TYPE:
        x_train, y_train = get_data_for_reg(train_path, inf_val)
        x_val, y_val = get_data_for_reg(val_path, inf_val)
        x_test,  y_test  = get_data_for_reg(test_path, inf_val)
        return x_train, y_train, x_val, y_val, x_test, y_test
    elif model == CLASSIFIER_MODEL_TYPE:
        x_train, y_train = get_data_for_cls(train_path, inf_val)
        x_val, y_val = get_data_for_cls(val_path, inf_val)
        x_test,  y_test  = get_data_for_cls(test_path, inf_val)
        return x_train, y_train, x_val, y_val, x_test, y_test

def uniform_masked_mse(y_true, y_pred):
    masked_mse_value = masked_mse(y_true, y_pred, inf_val=UNIFORM_REGRESSOR_INF_VAL, threshold=UNIFORM_THRESHOLD_SMF)
    return masked_mse_value

def posterior_masked_mse(y_true, y_pred):
    masked_mse_value = masked_mse(y_true, y_pred, inf_val=POSTERIOR_REGRESSOR_INF_VAL, threshold=POSTERIOR_THRESHOLD_SMF)
    return masked_mse_value

def masked_mse(y_true, y_pred, inf_val, threshold):
    normal_mask = tf.math.not_equal(y_true, inf_val)
    zero_mask = tf.equal(y_true, inf_val)
    zero_contrib_mask = tf.logical_and(zero_mask, tf.greater(y_pred, threshold))
    final_mask = tf.logical_or(normal_mask, zero_contrib_mask)
    y_true_masked = tf.boolean_mask(y_true, final_mask)
    y_pred_masked = tf.boolean_mask(y_pred, final_mask)
    return tf.reduce_mean(tf.square(y_true_masked - y_pred_masked))

def print(*args, color='blue', **kwargs):
    COLOR_CODES = {
        'red': '\033[31m',
        'green': '\033[32m',
        'yellow': '\033[33m',
        'blue': '\033[34m',
        'reset': '\033[0m',
    }
    if color in COLOR_CODES:
        colored_args = (COLOR_CODES[color] + ' '.join(str(a) for a in args) + COLOR_CODES['reset'],)
        builtins.print(*colored_args, **kwargs)
    else:
        builtins.print(*args, **kwargs)