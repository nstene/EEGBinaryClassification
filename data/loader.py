import os

import numpy as np
import random

import mne
import kagglehub

OPEN_CAT = 0
CLOSE_CAT = 1

class Loader:
    def __init__(self, dataset_path: str=None):
        if not dataset_path:
            dataset_path = kagglehub.dataset_download("brianleung2020/eeg-motor-movementimagery-dataset")

        if not os.path.isdir(dataset_path):
            raise FileNotFoundError("Provided dataset path does not exist.")

        self.training_split = 0.8  # Use 80% of dataset subjects for training, 20% for testing
        self.subjects_folder_path = os.path.join(dataset_path, 'files')

        self.training_subjects = None
        self.testing_subjects = None
        self.all_subjects = None
        self.fs = None

        self._set_subjects()

    def _set_subjects(self):
        # In \subjects, I have a number of subjects SXXX. Each subject has 14 runs. First run is eyes open, second is eyes closed.
        # For the purpose of this project that's all we need
        subject_paths = [os.path.join(self.subjects_folder_path, path) for path in os.listdir(self.subjects_folder_path)
                         if (os.path.isdir(os.path.join(self.subjects_folder_path, path)) and path.startswith('S'))]

        # Shuffle patients
        random.shuffle(subject_paths)
        n_subs = len(subject_paths)
        n_subs_training = int(np.ceil(self.training_split * n_subs))
        self.training_subjects = subject_paths[:n_subs_training]
        self.testing_subjects = subject_paths[n_subs_training:]
        self.all_subjects = subject_paths

    def _extract_data_from_sub_path(self, sub_path: str):
        sub_code = sub_path.split('\\')[-1]

        open_runcode = sub_code + 'R01'
        close_runcode = sub_code + 'R02'

        open_filepath = os.path.join(sub_path, open_runcode) + '.edf'
        close_filepath = os.path.join(sub_path, close_runcode) + '.edf'

        if not os.path.exists(open_filepath):
            raise FileNotFoundError(f"File {open_filepath} does not exist.")

        if not os.path.exists(close_filepath):
            raise FileNotFoundError(f"File {close_filepath} does not exist.")

        data_open = mne.io.read_raw_edf(open_filepath)
        raw_data_open = data_open.get_data()
        data_close = mne.io.read_raw_edf(close_filepath)
        raw_data_close = data_close.get_data()

        # Recordings are 61s long. We want to split them into 2s epochs. Loose the 1.5s start, 1.5s end. End up with 58s = 29 epochs per recording.
        fs = data_open.info['sfreq']
        if not self.fs:
            self.fs = fs
        samples_cut = int(1.5 * fs)
        raw_data_open_cut = raw_data_open[:, samples_cut: -samples_cut]
        raw_data_close_cut = raw_data_close[:, samples_cut: -samples_cut]

        rest = raw_data_open_cut.shape[1] % (2 * fs)
        raw_data_open_cut = raw_data_open_cut[:, int(rest / 2): -int(rest / 2)] if rest else raw_data_open_cut

        rest = raw_data_close_cut.shape[1] % (2 * fs)
        raw_data_close_cut = raw_data_close_cut[:, int(rest / 2): -int(rest / 2)] if rest else raw_data_close_cut

        n_sections_open = int(raw_data_open_cut.shape[1] / (2 * fs))
        n_sections_close = int(raw_data_close_cut.shape[1] / (2 * fs))

        epochs_data_open = np.split(raw_data_open_cut, n_sections_open, axis=1)
        epochs_data_close = np.split(raw_data_close_cut, n_sections_close, axis=1)

        chan_names_clean = np.array([chan.strip('.') for chan in data_open.info['ch_names']])

        subject_epochs = []
        for epoch_data in epochs_data_open:
            epoch = {'data': epoch_data, 'chans': chan_names_clean, 'state': OPEN_CAT}
            subject_epochs.append(epoch)

        for epoch_data in epochs_data_close:
            epoch = {'data': epoch_data, 'chans': chan_names_clean, 'state': CLOSE_CAT}
            subject_epochs.append(epoch)

        return subject_epochs

    def get_training_data(self):
        epochs = []
        for sub_path in self.training_subjects:
            subject_epochs = self._extract_data_from_sub_path(sub_path)
            epochs.extend(subject_epochs)
        return epochs

    def get_testing_data(self):
        epochs = []
        for sub_path in self.testing_subjects:
            subject_epochs = self._extract_data_from_sub_path(sub_path)
            epochs.extend(subject_epochs)
        return epochs

    def get_all_data(self):
        epochs = []
        for sub_path in self.all_subjects:
            subject_epochs = self._extract_data_from_sub_path(sub_path)
            epochs.extend(subject_epochs)
        return epochs