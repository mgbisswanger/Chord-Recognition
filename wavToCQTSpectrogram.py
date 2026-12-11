"""
Takes in the .wav files in audio_mono-mic, converts it to a cqt spectrogram with 84 bins and 12 bins per octave,
converts the values of the spectrogram to decibels, then saves the spectrogram as a numpy array in chroma_rep. 
Values are converted to decibels (-80 to 0 as the range) to allow the ML model to pick up on softer harmonics
as well as lower the difference between mic quality. Decibels are closer representation to how a human hears sound.
Numpy arrays are in the format (84 bins, # of windows). The bins are on the y axis and the windows are on the x axis.
"""

import librosa
import numpy as np
import time
from pathlib import Path

HOP_LENGTH = 512
SAMPLE_RATE = 22050
N_BINS = 84
BINS_PER_OCTAVE = 12

def singleWavToSpectrogram(input_folder_name, filename):
    print(f"{filename}: ", end = "| ")
    try:
        start_time = time.perf_counter()
        # Load an audio file
        y, sr = librosa.load(f'{input_folder_name}\\{filename}.wav', sr=SAMPLE_RATE)
        end_time = time.perf_counter()
        print (f"Load time: {end_time - start_time:.6f} seconds", end = ", ")

        start_time = time.perf_counter()
        #Convert to cqt spectrogram starting at C1 and ending at B7, then converting amplitudes (complex numbers) to decibels (float32)
        cqt = librosa.cqt(y, sr=sr, hop_length=HOP_LENGTH, n_bins=N_BINS, bins_per_octave=BINS_PER_OCTAVE)
        cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
        # cqt_db = cqt_db.T # transpose to (# windows, 84 bins) or x-axis=84 bins and y-axis=# of frames
        end_time = time.perf_counter()
        print (f"To Spectrogram converion time: {end_time - start_time:.6f} seconds", end = ", ")

        return cqt_db

        # start_time = time.perf_counter()
        # #Save chroma representation as new file in chroma_rep folder
        # np.save(f"{output_folder_name}\\{filename}.npy", cqt_db)
        # end_time = time.perf_counter()
        # print (f"Save time: {end_time - start_time:.6f} seconds")

    except Exception as e:
        #error message prints in red
        print(f"\033[31mError occurred during loading or converting to chroma.\033[0m")

def allWavToSpectrograms(input_folder_name, output_folder_name):
    folder_path = Path(input_folder_name)

    for file in folder_path.iterdir():
        if file.is_file() and file.suffix == ".wav":
            np.save(f"{output_folder_name}\\{file.stem}.npy", singleWavToSpectrogram(input_folder_name, file.stem, output_folder_name))
            

if __name__ == "__main__":
    allWavToSpectrograms("audio_mono-mic", "chroma_rep")