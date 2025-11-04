# -*- coding: utf-8 -*-
"""
Created on Mon Sep  1 15:13:57 2025

@author: Dr. Mousumi Das
"""
import scipy.signal as signal
import numpy as np
from scipy.fftpack import fft
import librosa

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, Activation, MaxPooling2D,
    Dropout, Flatten, Bidirectional, LSTM, TimeDistributed, Dense, GlobalAveragePooling1D
)
from tensorflow.keras.models import Model


def get_feature_img(audio, sr):
    """
    Extract mel-spectrogram features of size (1000,129) for 10s audio.
    Handles 3 cases: shorter → pad, longer → chunk, exact → direct.
    
    Returns:
        np.ndarray: shape (N, 1000, 129), where N = number of 10s segments
    """
    target_duration = 10
    target_samples = target_duration * sr
    n_fft = 1024
    n_mels = 129

    features = []

    # -------- Case 1: Shorter than 10s → pad --------
    if len(audio) < target_samples:
        padded = np.pad(audio, (0, target_samples - len(audio)))
        hop_length = int(len(padded) / 1000)  # force ~1000 frames
        mel_spec = librosa.feature.melspectrogram(
            y=padded, sr=sr, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels,
            fmin=0, fmax=sr//2
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_db = mel_spec_db[:, :1000]  # ensure 1000 frames
        features.append(mel_spec_db.T)       # (1000,128)

    # -------- Case 2: Longer than 10s → chunk --------
    elif len(audio) > target_samples:
        N = len(audio) // target_samples
        for i in range(N):
            chunk = audio[i*target_samples:(i+1)*target_samples]
            hop_length = int(len(chunk) / 1000)
            mel_spec = librosa.feature.melspectrogram(
                y=chunk, sr=sr, n_fft=n_fft,
                hop_length=hop_length, n_mels=n_mels,
                fmin=0, fmax=sr//2
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_spec_db = mel_spec_db[:, :1000]
            features.append(mel_spec_db.T)

        # Handle leftover tail ≥ 5s
        leftover = audio[N*target_samples:]
        if len(leftover) >= 5*sr:
            padded = np.pad(leftover, (0, target_samples - len(leftover)))
            hop_length = int(len(padded) / 1000)
            mel_spec = librosa.feature.melspectrogram(
                y=padded, sr=sr, n_fft=n_fft,
                hop_length=hop_length, n_mels=n_mels,
                fmin=0, fmax=sr//2
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_spec_db = mel_spec_db[:, :1000]
            features.append(mel_spec_db.T)

    # -------- Case 3: Exact length = 10s --------
    else:
        hop_length = int(len(audio) / 1000)
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=n_fft,
            hop_length=hop_length, n_mels=n_mels,
            fmin=0, fmax=sr//2
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_db = mel_spec_db[:, :1000]
        features.append(mel_spec_db.T)

    return np.stack(features, axis=0)  # shape (N,1000,128)


#%%

def BiLSTM(input_shape, n_class=3):
    
    # Input Layer
    inputs = Input(shape=input_shape)

    # Recurrent Layers (BiLSTM or BiGRU)
    x = Bidirectional(LSTM(128, return_sequences=True))(inputs)                     #(N*469*256) 
    # print(x.shape)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)                      #(N*469*128)
    # print(x.shape)
    x = Dropout(0.3)(x)                                                        #(N*469*128)
    x = GlobalAveragePooling1D()(x)                                                           #(N*60032)

    # TimeDistributed Fully Connected Layers
    x = Dense(64, activation='tanh')(x) 
    x = Dense(32, activation='tanh')(x)                       #(N*469*32)
    out = Dense(n_class, activation="softmax")(x)  # Shape: (750, num_classes)
    # Build the model
    model = Model(inputs, out, name="BiLSTM_Model")
    print(out.shape)
    return model

# model = BiLSTM(input_shape=(1000,129), n_class=3)
# model.summary()



    