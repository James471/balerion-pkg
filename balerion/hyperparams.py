from .constants import REGRESSOR_MODEL_TYPE, CLASSIFIER_MODEL_TYPE, UNIFORM_REGRESSOR_INF_VAL, POSTERIOR_REGRESSOR_INF_VAL, UNIFORM_THRESHOLD_SMF, POSTERIOR_THRESHOLD_SMF, UNIFORM_TRAINING_DATASET, POSTERIOR_TRAINING_DATASET, COMPLETE_TRAINING_DATASET
from .utils import masked_mse, uniform_masked_mse, posterior_masked_mse
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.metrics import BinaryAccuracy

class TrainingHyperparams:
    def __init__(self, model_type, epochs, batch_size, init_lr, lr_patience, early_stopping_patience, training_data_type=UNIFORM_TRAINING_DATASET):
        self.model_type = model_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.init_lr = init_lr
        self.lr_patience = lr_patience
        self.early_stopping_patience = early_stopping_patience
        self.training_data_type = training_data_type

    def get_callbacks(self):
        lr_callback = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=self.lr_patience,
            min_lr=1e-7
        )
        if self.model_type == REGRESSOR_MODEL_TYPE:
            mode = 'min'
            early_stopping_monitor = 'val_loss'
        elif self.model_type == CLASSIFIER_MODEL_TYPE:
            mode = 'max'
            early_stopping_monitor = 'val_binary_accuracy'

        early_stopping_callback = EarlyStopping(
            monitor=early_stopping_monitor,
            patience=self.early_stopping_patience,
            mode=mode,
            restore_best_weights=True
        )
        return [lr_callback, early_stopping_callback]

    def get_loss(self):
        if self.model_type == REGRESSOR_MODEL_TYPE:
            if self.training_data_type == UNIFORM_TRAINING_DATASET:
                return uniform_masked_mse
            elif self.training_data_type == POSTERIOR_TRAINING_DATASET:
                return posterior_masked_mse
            else:
                return masked_mse
        elif self.model_type == CLASSIFIER_MODEL_TYPE:
            return 'binary_crossentropy'
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def get_metrics(self):
        if self.model_type == REGRESSOR_MODEL_TYPE:
            return []
        elif self.model_type == CLASSIFIER_MODEL_TYPE:
            return [BinaryAccuracy()]
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")