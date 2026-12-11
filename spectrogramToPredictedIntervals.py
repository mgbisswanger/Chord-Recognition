from pathlib import Path
import numpy as np
import librosa
import wavToCQTSpectrogram as wts

chords = {
    # C
    "C:maj":  [0, 4, 7],
    "C:min": [0, 3, 7],

    # C#/Db
    "C#:maj":  [1, 5, 8],
    "C#:min": [1, 4, 8],

    # D
    "D:maj":  [2, 6, 9],
    "D:min": [2, 5, 9],

    # Eb
    "Eb:maj":  [3, 7, 10],
    "Eb:min": [3, 6, 10],

    # E
    "E:maj":  [4, 8, 11],
    "E:min": [4, 7, 11],

    # F
    "F:maj":  [5, 9, 0],
    "F:min": [5, 8, 0],

    # F#/Gb
    "F#:maj":  [6, 10, 1],
    "F#:min": [6, 9, 1],

    # G
    "G:maj":  [7, 11, 2],
    "G:min": [7, 10, 2],

    # Ab
    "Ab:maj":  [8, 0, 3],
    "Ab:min": [8, 11, 3],

    # A
    "A:maj":  [9, 1, 4],
    "A:min": [9, 0, 4],

    # Bb
    "Bb:maj":  [10, 2, 5],
    "Bb:min": [10, 1, 5],

    # B
    "B:maj":  [11, 3, 6],
    "B:min": [11, 2, 6],
}


#for each chord that exists, it will add the intesity of each note present in the window of the chroma
def scoreEachPotentialChordApproach(spectrogram, filename):
    # this model needs the values as linear values (not log decibels) for addition, so we convert back to amplitude here
    linear_cqt = librosa.db_to_amplitude(spectrogram)
    print(filename)
    results = []
    #loop through 0 to # of windows - 1
    for i in range(linear_cqt[0].size):
        highest_score = -100.0
        likely_chord = "C"
        # loop through the 24 chords and assign a score to each chord
        for key, value in chords.items():
            score = 0.0
            # for each note in a chord, add up the decibels of that note appearing for window i across all octaves
            # for note in value:
            #     for j in range (wts.N_BINS // wts.BINS_PER_OCTAVE):
            #         score += linear_cqt[note + (j * wts.BINS_PER_OCTAVE)][i]

            for note in value:
                for j in range(wts.N_BINS):
                    if (j % wts.BINS_PER_OCTAVE == note):
                        score += linear_cqt[j][i] # add score for amplitudes present in chord
                    else:
                        score += (linear_cqt[j][i] * -0.33) # penalize for amplitudes of notes not in chord

            # if a particular chord's score was the highest, remeber the score and the chord
            if score > highest_score:
                    highest_score = score
                    likely_chord = key

        #print(f"{likely_chord} | {librosa.frames_to_time(i, sr=wts.SAMPLE_RATE, hop_length=wts.HOP_LENGTH)}")
        results.append(likely_chord)
    return convertFramesToIntervals(results, spectrogram)



def convertFramesToIntervals(frames, spectrogram):
    boundaries = []
    chords = []
    curr_chord = ""
    for i in range(len(frames)):
        if i == 0:
            boundaries.append(i) # initial start time interval
            chords.append(frames[i])
            curr_chord = frames[i]
        elif frames[i] != curr_chord:
            boundaries.append(i) # end time interval
            boundaries.append(i) # start time interval
            chords.append(frames[i])
            curr_chord = frames[i]
            
    boundaries.append(len(frames)) # final end time interval

    boundary_times = librosa.frames_to_time(boundaries, sr=wts.SAMPLE_RATE, hop_length=wts.HOP_LENGTH)

    # set final boundary to the exact audio duration and first to 0.0
    boundary_times[0] = 0.0
    boundary_times[-1] = librosa.get_duration(S=spectrogram, sr=22050, hop_length=512)

    time_intervals = np.asarray(boundary_times).reshape(-1, 2)
    chords = np.asarray(chords)

    # gets rid of intervals that have a start time greater than or equal to end time
    valid = time_intervals[:, 1] > time_intervals[:, 0]
    return time_intervals[valid], chords[valid].tolist()



def runModel(model_func, input_folder_name, output_folder_name):
    folder_path = Path(input_folder_name)
     
    for file in folder_path.iterdir():
        if file.is_file() and file.suffix == ".npy":
            spectrogram = np.load(f"{input_folder_name}\\{file.stem}.npy")
            intervals, labels = model_func(spectrogram, file.stem)
            np.savez(f"{output_folder_name}\\{file.stem}.npz", intervals=intervals, labels=labels)

if __name__ == "__main__":
    runModel(scoreEachPotentialChordApproach, "chroma_rep", "model_output")