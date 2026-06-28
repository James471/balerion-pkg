import multiprocessing as mp
import tensorflow as tf
from . import utils

# class TestRunJobManager:
#     def __init__(self, test_run_list):
#         """
#         test_run_list: List of TestRun instances to be managed, preferably in load balanced manner.
#         """
#         self.test_run_list = test_run_list
#         self.num_gpus = utils.get_gpu_count()

#     def train_model(self, i, gpu_id=None):
#         if gpu_id is not None:
#             gpus = tf.config.list_physical_devices('GPU')
#             tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
#             tf.config.experimental.set_memory_growth(gpus[gpu_id], True)
#         print(f"Training model {i} on GPU {gpu_id}")
#         self.test_run_list[i].run_test()
#         print(f"Test run {i} completed and saved in {self.test_run_list[i].outdir}")

#     def run_test_in_serial(self):
#         for i in range(len(self.test_run_list)):
#             self.train_model(i, gpu_id=None)
    
#     def run_test_in_parallel(self):
#         processes = []
#         assert self.num_gpus > 0, "No GPUs available for parallel training."
#         tests_submitted = 0
#         for i in range(len(self.test_run_list)):
#             gpu_id = tests_submitted % self.num_gpus
#             p = mp.Process(target=self.train_model, args=(i, gpu_id))
#             print(f"Submitting test {i} to GPU {gpu_id}")
#             p.start()
#             processes.append(p)
#             tests_submitted += 1
#             if tests_submitted % self.num_gpus == 0:
#                 for p in processes:
#                     p.join()
#                 processes = []
#         for p in processes:
#             p.join()

#     def run_test(self):
#         if self.num_gpus <= 1:
#             print("Running test runs in serial.")
#             self.run_test_in_serial()
#         else:
#             print("Running test runs in parallel.")
#             self.run_test_in_parallel()

class TestRunJobManager:
    def __init__(self, test_run_list):
        self.test_run_list = test_run_list
        self.num_gpus = utils.get_gpu_count()

    def train_model(self, i, gpu_id):
        if gpu_id is not None:
            gpus = tf.config.list_physical_devices('GPU')
            tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
            tf.config.experimental.set_memory_growth(gpus[gpu_id], True)
            print(f"[GPU {gpu_id}] Training model {i}")
        else:
            print(f"[CPU] Training model {i}")
        self.test_run_list[i].run_test()
        if gpu_id is not None:
            print(f"[GPU {gpu_id}] Completed test {i} → {self.test_run_list[i].outdir}")
        else:
            print(f"[CPU] Completed test {i} → {self.test_run_list[i].outdir}")

    def _worker(self, gpu_id, task_queue):
        while True:
            try:
                i = task_queue.get(timeout=3)
            except:
                break  # Queue is empty

            if i is None:
                break

            self.train_model(i, gpu_id)

    def run_test_in_parallel(self):
        task_queue = mp.Queue()
        for i in range(len(self.test_run_list)):
            task_queue.put(i)

        workers = []
        for gpu_id in range(self.num_gpus):
            p = mp.Process(target=self._worker, args=(gpu_id, task_queue))
            p.start()
            workers.append(p)

        for p in workers:
            p.join()

    def run_test_in_serial(self):
        for i in range(len(self.test_run_list)):
            self.train_model(i, gpu_id=None)

    def run_test(self):
        if self.num_gpus <= 1:
            print("Running test runs in serial.")
            self.run_test_in_serial()
        else:
            print("Running test runs in parallel.")
            self.run_test_in_parallel()
