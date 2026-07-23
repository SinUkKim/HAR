import os
import numpy as np
import pandas as pd
import time


class UCI_HAR:
    """
    Human Activity Recognition Using Smartphones.
    1) 30 volunteers within an age bracket of 19-48 years.
    2) 6 activities.
    3) Sampling frequency: 50 Hz.
    4) Segmentation: 128 readings/window with 50% overlap.
    5) In the case of the hand-crafted features, features are normalized and bounded within [-1, 1].
    6) Website: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
    7) Citation:
       Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J.L. (2013).
       A public domain dataset for human activity recognition using smartphones.
       In Proceedings of International Conference on European Symposium on Artificial Neural Networks (ESANN),
       pp. 437–442.
    """

    def __init__(self, path: str, delimiter: str, encoding: str = 'utf-8', use_hand_crafted_feature: bool = False,
                 verbose: bool = True):
        """
        Initialize class members.
        :param path: a root path.
        :param delimiter: a delimiter.
        :param encoding: an encoding.
        :param use_hand_crafted_feature: True if using the hand crafted features data; False otherwise.
        :param verbose: True if you would like to show the summary information; False otherwise.
        """
        self.activities = {
            0: 'WALKING',
            1: 'WALKING_UPSTAIRS',
            2: 'WALKING_DOWNSTAIRS',
            3: 'SITTING',
            4: 'STANDING',
            5: 'LAYING'
        }
        self.signal_types = [
            'body_acc_x', 'body_acc_y', 'body_acc_z',
            'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
            'total_acc_x', 'total_acc_y', 'total_acc_z'
        ]

        self.path = path
        self.delimiter = delimiter
        self.encoding = encoding
        self.use_hcf = use_hand_crafted_feature
        self.verbose = verbose

        self.train_subjects = None
        self.X_train, self.y_train = None, None
        self.test_subjects = None
        self.X_test, self.y_test = None, None
        self.tr_gen_time, self.te_gen_time = 0, 0

    def execute(self):
        """
        Generate a training and a test data-sets.
        """
        self.extract_train_data()
        self.extract_test_data()

        if self.verbose:
            print('===== Train Raw Data =====') if not self.use_hcf else print('===== Train Data (Hand-Crafted) =====')
            print('- CPU-Time: %.4f' % self.tr_gen_time)
            print('- Train Subjects: %d' % len(np.unique(self.train_subjects)))
            print('- Train X: {}; Train y: {}\n'.format(str(self.X_train.shape), str(self.y_train.shape)))

            print('===== Test Raw Data =====') if not self.use_hcf else print('===== Test Data (Hand-Crafted) =====')
            print('- CPU-Time: %.4f' % self.te_gen_time)
            print('- Test Subjects: %d' % len(np.unique(self.test_subjects)))
            print('- Test X: {}; Test y: {}\n'.format(str(self.X_test.shape), str(self.y_test.shape)))

    def extract_train_data(self):
        """
        Extract a training dataset.
        """
        start = time.perf_counter()

        self.train_subjects = pd.read_csv(filepath_or_buffer=self.path + 'train/subject_train.txt',
                                          sep=self.delimiter,
                                          header=None,
                                          encoding=self.encoding)
        self.train_subjects = self.train_subjects.values.flatten().astype('int')

        if not self.use_hcf:
            self.X_train = list()
            for prefix in self.signal_types:
                file_path = self.path + '%s/%s/%s_train.txt' % ('train', 'inertial signals', prefix)
                data = pd.read_csv(filepath_or_buffer=file_path,
                                   sep=self.delimiter,
                                   header=None,
                                   encoding=self.encoding)
                self.X_train.append(data.values)
                print('* %s: %r' % (file_path, data.shape))
            print()
            self.X_train = np.array(self.X_train, dtype=np.float32).transpose((1, 2, 0))
        else:
            self.X_train = pd.read_csv(filepath_or_buffer=self.path + 'train/X_train.txt',
                                       sep=self.delimiter,
                                       header=None,
                                       encoding=self.encoding)
            self.X_train = self.X_train.to_numpy(dtype=np.float32)

        self.y_train = pd.read_csv(filepath_or_buffer=self.path + 'train/y_train.txt',
                                   sep=self.delimiter,
                                   header=None,
                                   encoding=self.encoding)
        self.y_train = self.y_train.values.astype('int') - 1
        self.y_train = self.y_train[:, 0]
        self.tr_gen_time = time.perf_counter() - start

    def extract_test_data(self):
        """
        Extract a test dataset.
        """
        start = time.perf_counter()

        self.test_subjects = pd.read_csv(filepath_or_buffer=self.path + 'test/subject_test.txt',
                                         sep=self.delimiter,
                                         header=None,
                                         encoding=self.encoding)
        self.test_subjects = self.test_subjects.values.flatten().astype('int')

        if not self.use_hcf:
            self.X_test = list()
            for prefix in self.signal_types:
                file_path = self.path + '%s/%s/%s_test.txt' % ('test', 'inertial signals', prefix)
                data = pd.read_csv(filepath_or_buffer=file_path,
                                   sep=self.delimiter,
                                   header=None,
                                   encoding=self.encoding)
                self.X_test.append(data)
                print('* %s: %r' % (file_path, data.shape))
            print()
            self.X_test = np.array(self.X_test, dtype=np.float32).transpose((1, 2, 0))
        else:
            self.X_test = pd.read_csv(filepath_or_buffer=self.path + 'test/X_test.txt',
                                      sep=self.delimiter,
                                      header=None,
                                      encoding=self.encoding)
            self.X_test = self.X_test.to_numpy(dtype=np.float32)

        self.y_test = pd.read_csv(filepath_or_buffer=self.path + 'test/y_test.txt',
                                  sep=self.delimiter,
                                  header=None,
                                  encoding='utf-8')
        self.y_test = self.y_test.values.astype('int') - 1
        self.y_test = self.y_test[:, 0]
        self.te_gen_time = time.perf_counter() - start


if __name__ == '__main__':

    save_path = 'datasets/uci_har/'

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    dataset = UCI_HAR(path='/mnt/d/dataset/uci-har/uci har dataset/',
                      delimiter='\\s+',
                      encoding='utf-8',
                      use_hand_crafted_feature=False,
                      verbose=True)
    dataset.execute()

    raw = {
        'activities': dataset.activities,
        'signal_types': dataset.signal_types,
        'train_subjects': dataset.train_subjects,
        'X_train': dataset.X_train,
        'y_train': dataset.y_train,
        'test_subjects': dataset.test_subjects,
        'X_test': dataset.X_test,
        'y_test': dataset.y_test
    }

    pd.to_pickle(obj=raw, filepath_or_buffer='%s%s.pickle' % (save_path, 'uci_har_raw'))

    print('***** Raw Info. *****')
    print('* Activities: {}'.format(raw['activities']))
    print('* Signal Types: {}'.format(raw['signal_types']))
    print('----- Training Set -----')
    subjects = np.unique(raw['train_subjects'])
    print('* Subjects (N={}): {}'.format(len(subjects), subjects))
    print('* X: {}; y: {}'.format(raw['X_train'].shape, raw['y_train'].shape))
    print('----- Test Set -----')
    subjects = np.unique(raw['test_subjects'])
    print('* Subjects (N={}): {}'.format(len(subjects), subjects))
    print('* X: {}; y: {}\n'.format(raw['X_test'].shape, raw['y_test'].shape))
