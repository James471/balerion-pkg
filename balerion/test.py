import os
from datetime import datetime
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Layer, Input
from tensorflow.keras.losses import BinaryCrossentropy, MeanSquaredError

from .constants import NUM_ASTROPARAMS, NUM_OUTPUTS, CLASSIFIER_MODEL_TYPE, REGRESSOR_MODEL_TYPE
from . import utils
from .utils import print
from .hyperparams import TrainingHyperparams
from .model import Model
from .manager import TestRunJobManager

class Test:
    def __init__(self, outdir, tag):
        self.outdir = outdir
        self.tag = tag

    def create_test(self):
        if os.path.exists(self.outdir):
            append = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            self.outdir += f"_{append}"
        os.makedirs(self.outdir, exist_ok=False)
        with open(os.path.join(self.outdir, "tag.txt"), "w") as f:
            f.write(self.tag)

    def run_test(self):
        self.create_test()
        
class TestRun(Test):
    def __init__(self, model, outdir, name, train_data, val_data, training_hyperparams, verbose=2, model_type=REGRESSOR_MODEL_TYPE):
        super().__init__(outdir, name)
        self.model = model
        self.tf_model = None
        self.outdir = outdir
        self.x_train, self.y_train = train_data
        self.x_val, self.y_val = val_data
        self.training_hyperparams = training_hyperparams
        self.model_type = model_type
        self.name = name
        self.verbose = verbose

    def get_test_info(self):
        info = ""
        info += f"Model type: {self.model_type}\n"
        info += f"Layer sizes: {self.model.layer_sizes}\n"
        info += f"Output size: {self.model.output_size}\n"
        info += f"Training hyperparameters:\n"
        info += f"  Epochs: {self.training_hyperparams.epochs}\n"
        info += f"  Batch size: {self.training_hyperparams.batch_size}\n"
        info += f"  Initial learning rate: {self.training_hyperparams.init_lr}\n"
        info += f"  LR patience: {self.training_hyperparams.lr_patience}\n"
        info += f"  Early stopping patience: {self.training_hyperparams.early_stopping_patience}\n"
        return info

    def adapt_normalizer(self):
        for layer in self.tf_model.layers:
            if isinstance(layer, tf.keras.layers.Normalization):
                layer.adapt(self.x_train)
                break

    def evaluate_model(self):
        self.evaluation = self.tf_model.evaluate(self.x_val, self.y_val, verbose=0, return_dict=True, batch_size=len(self.x_val))

    def compile_model(self):
        training_hyperparams = self.training_hyperparams
        self.tf_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=training_hyperparams.init_lr),
                           loss=training_hyperparams.get_loss(),
                           metrics=training_hyperparams.get_metrics())

    def fit_model(self):
        print("Starting training...")
        print(self.get_test_info())
        self.history = self.tf_model.fit(self.x_train, self.y_train,
                       epochs=self.training_hyperparams.epochs,
                       batch_size=self.training_hyperparams.batch_size,
                       validation_data=(self.x_val, self.y_val),
                       callbacks=self.training_hyperparams.get_callbacks(),
                       verbose=self.verbose)

    def save_test(self):
        save_at = os.path.join(self.outdir, f"model_{self.name}.keras")
        self.tf_model.save(save_at)
        with open(os.path.join(self.outdir, f"history_{self.name}.pkl"), "wb") as f:
            pickle.dump(self.history.history, f)
        # with open(os.path.join(self.outdir, f"evaluation_{self.name}.pkl"), "wb") as f:
        #     pickle.dump(self.evaluation, f)

    def run_test(self):
        super().run_test()
        self.tf_model = self.model.get_tf_model()
        self.compile_model()
        self.adapt_normalizer()
        self.fit_model()
        self.evaluate_model()
        self.save_test()

class TestRunClassifier(TestRun):
    def __init__(self, model, outdir, name, train_data, val_data, training_hyperparams, verbose=2):
        super().__init__(model, outdir, name, train_data, val_data, training_hyperparams, model_type=CLASSIFIER_MODEL_TYPE, verbose=verbose)

class TestRunRegressor(TestRun):
    def __init__(self, model, outdir, name, train_data, val_data, training_hyperparams, verbose=2):
        super().__init__(model, outdir, name, train_data, val_data, training_hyperparams, model_type=REGRESSOR_MODEL_TYPE, verbose=verbose)

class StatisticalModelTest(Test):
    def __init__(self, model, outdir, name, train_data, val_data, training_hyperparams, model_type, verbose=2, num_tests=10):
        super().__init__(outdir, name)
        self.model = model
        self.outdir = outdir
        self.x_train, self.y_train = train_data
        self.x_val, self.y_val = val_data
        self.training_hyperparams = training_hyperparams
        self.model_type = model_type
        self.num_tests = num_tests
        self.name = name
        self.num_gpus = utils.get_gpu_count()
        self.test_run_class = self.get_test_run_class()
        self.verbose = verbose

    def get_test_run_class(self):
        if self.model_type == CLASSIFIER_MODEL_TYPE:
            return TestRunClassifier
        else:
            return TestRunRegressor

    def get_test_run_list(self):
        super().run_test()
        test_run_list = []
        for i in range(self.num_tests):
            test_run = self.test_run_class(self.model, os.path.join(self.outdir, str(i)), f"{self.name}_{i}",
                                      (self.x_train, self.y_train),
                                      (self.x_val, self.y_val),
                                      self.training_hyperparams, 
                                      verbose=self.verbose)
            test_run_list.append(test_run)
        return test_run_list

    def run_test(self):
        test_run_list = self.get_test_run_list()
        manager = TestRunJobManager(test_run_list)
        manager.run_test()

class StatisticalArchitectureTest(Test):
    def __init__(self, outdir, name, layer_sizes_list, train_data, val_data, training_hyperparams_list, model_type, verbose=2, num_tests=10):
        super().__init__(outdir, name)
        self.outdir = outdir
        self.name = name
        self.layer_sizes_list = layer_sizes_list
        self.x_train, self.y_train = train_data
        self.x_val, self.y_val = val_data
        self.training_hyperparams_list = training_hyperparams_list
        self.model_type = model_type
        self.num_tests = num_tests
        self.verbose = verbose

    def get_name_from_layer_sizes(self, layer_sizes):
        return "_".join(map(str, layer_sizes))

    def get_test_run_list(self):
        super().run_test()
        test_run_list = []
        output_size = NUM_OUTPUTS
        for i, layer_sizes in enumerate(self.layer_sizes_list):
            smt = StatisticalModelTest(
                model=Model(layer_sizes, self.model_type, output_size=output_size),
                outdir=os.path.join(self.outdir, self.get_name_from_layer_sizes(layer_sizes)),
                name=f"{self.name}_{self.get_name_from_layer_sizes(layer_sizes)}",
                train_data=(self.x_train, self.y_train),
                val_data=(self.x_val, self.y_val),
                training_hyperparams=self.training_hyperparams_list[i],
                model_type=self.model_type,
                verbose=self.verbose,
                num_tests=self.num_tests
            )
            smt_test_run_list = smt.get_test_run_list()
            test_run_list.extend(smt_test_run_list)
        return test_run_list

    def run_test(self):
        test_run_list = self.get_test_run_list()
        manager = TestRunJobManager(test_run_list)
        manager.run_test()

class DatasetSizeTest(Test):
    def __init__(self, outdir, name, model, train_data, val_data, training_hyperparams, model_type, dataset_fractions, verbose=2):
        super().__init__(outdir, name)
        self.outdir = outdir
        self.model = model
        self.x_train, self.y_train = train_data
        self.x_val, self.y_val = val_data
        self.training_hyperparams = training_hyperparams
        self.model_type = model_type
        self.dataset_fractions = dataset_fractions
        self.name = name
        self.verbose = verbose
        self.test_run_class = self.get_test_run_class()

    def get_test_run_class(self):
        if self.model_type == CLASSIFIER_MODEL_TYPE:
            return TestRunClassifier
        else:
            return TestRunRegressor

    def get_test_run_list(self):
        super().run_test()
        test_run_list = []
        for frac in self.dataset_fractions:
            size = int(len(self.x_train) * frac)
            test_run = self.test_run_class(
                model=self.model,
                outdir=os.path.join(self.outdir, str(frac)),
                name=f"{self.name}_{frac}",
                train_data=(self.x_train[:size], self.y_train[:size]),
                val_data=(self.x_val, self.y_val),
                training_hyperparams=self.training_hyperparams,
                verbose=self.verbose
            )
            test_run_list.append(test_run)
        return test_run_list

    def run_test(self):
        test_run_list = self.get_test_run_list()
        manager = TestRunJobManager(test_run_list)
        manager.run_test()

class DatasetSizeTestClassifier(DatasetSizeTest):
    def __init__(self, outdir, name, model, train_data, val_data, training_hyperparams, dataset_percent, verbose=2):
        super().__init__(outdir, name, model, train_data, val_data, training_hyperparams, CLASSIFIER_MODEL_TYPE, dataset_percent, verbose=verbose)

class DatasetSizeTestRegressor(DatasetSizeTest):
    def __init__(self, outdir, name, model, train_data, val_data, training_hyperparams, dataset_percent, verbose=2):
        super().__init__(outdir, name, model, train_data, val_data, training_hyperparams, REGRESSOR_MODEL_TYPE, dataset_percent, verbose=verbose)