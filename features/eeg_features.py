from scipy import signal
import numpy as np

from config import FILTER_ORDER

class EEGFeatures:
    def __init__(self, fs):
        self.fs = fs
        self.included_channels = ['pz', 'p3', 'p4', 'fz', 'cz', 'o1', 'o2', 'oz']

        # Define bands
        self.alpha_band = [8, 12]
        self.beta_band = [13, 30]
        self.theta_band = [4, 7]

        self.chan_mask = None
        self.chan_names = None
        self.idx = {}

    def fit_channels(self, data):
        chans = data[0]['chans']
        self.chan_mask = np.array(
            [chan.lower() in self.included_channels for chan in chans]
        )

        self.chan_names = [chan.lower() for chan in chans if chan.lower() in self.included_channels]

        # Cache indices (IMPORTANT)
        self.idx = {
            'o1': self.chan_names.index('o1'),
            'o2': self.chan_names.index('o2'),
            'p3': self.chan_names.index('p3'),
            'p4': self.chan_names.index('p4'),
        }

    def transform(self, data):
        for epoch in data:
            epoch['processed_data'] = epoch['data'][self.chan_mask, :]

        for epoch in data:
            X = epoch['processed_data']

            alpha = self.band_power(X, self.alpha_band)
            beta = self.band_power(X, self.beta_band)
            theta = self.band_power(X, self.theta_band)

            _, alpha_std = self.band_stats_per_chan(X, self.alpha_band)
            _, beta_std = self.band_stats_per_chan(X, self.beta_band)

            a_b_ratio = alpha - beta

            # per-channel features
            per_channel = np.stack([
                alpha,
                beta,
                theta,
                a_b_ratio,
                alpha_std,
                beta_std
            ], axis=1)  # (n_chans, n_features)

            # global features
            feats = self.add_global_features(per_channel)

            epoch['features'] = feats

        return data

    def band_power(self, data, band):
        freqs, psd = signal.welch(data, fs=self.fs, nperseg=self.fs, axis=1)
        band_mask = (freqs >= band[0]) & (freqs <= band[1])

        # average power in band. Using log alone made the model gain more than 1% accuracy
        return np.log(np.mean(psd[:, band_mask], axis=1))

    def band_stats_per_chan(self, data, band):
        [b, a] = signal.butter(N=FILTER_ORDER, Wn=band, btype='band', fs=self.fs)
        filtered = signal.filtfilt(b, a, data, axis=1)
        return np.mean(filtered, axis=1), np.std(filtered, axis=1)

    @staticmethod
    def compute_stats(data):
        X = np.stack([epoch['features'] for epoch in data])
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1
        return mean, std

    def add_global_features(self, per_channel):
        alpha = per_channel[:, 0]
        ratio = per_channel[:, 3]

        feats = per_channel.flatten().tolist()

        feats.extend([
            alpha[self.idx['o1']] - alpha[self.idx['o2']],
            alpha[self.idx['p3']] - alpha[self.idx['p4']],
            np.mean(alpha),
            np.mean(ratio),
        ])

        return np.array(feats)

    @staticmethod
    def normalize(data, mean, std):
        for epoch in data:
            epoch['features'] = (epoch['features'] - mean) / std
        return data