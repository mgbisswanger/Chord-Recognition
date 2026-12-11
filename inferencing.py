import wavToCQTSpectrogram as wts
import spectrogramToPredictedIntervals as stpi
import numpy as np

cqt_dp = np.asarray(wts.singleWavToSpectrogram("toBeInferenced", "test1"))
intervals, labels = stpi.scoreEachPotentialChordApproach(cqt_dp, "test1")

with open("chordSheets\\chord_sheet.txt", "w") as file:
    file.write("toBeInferenced\n")
    for interval, label in zip(intervals, labels):
        file.write(f"Predicted Chord: {label}\nInterval: {interval[0]}s - {interval[1]}s\n\n")