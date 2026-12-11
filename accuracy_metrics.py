import numpy as np
from pathlib import Path
import mir_eval
import jams
from sklearn.metrics import classification_report, confusion_matrix

ENHARMONIC_MAP = {
    'Db': 'C#',
    'Eb': 'D#',
    'Gb': 'F#',
    'Ab': 'G#',
    'Bb': 'A#'
}

def openPredictions(input_folder_name, ref_input_folder_name, run_name, output_folder_name):
    folder_path = Path(input_folder_name)
    total_duration = 0.0
    weighted_sum = 0.0
    with open(f"{output_folder_name}\\{run_name}.txt", "w", encoding="utf-8") as outfile:
        for file in folder_path.iterdir():
            if file.is_file() and file.suffix == ".npz":
                data = np.load(f"{input_folder_name}\\{file.stem}.npz")
                predicted_intervals = data["intervals"]
                predicted_labels = [simplify_chord(c) for c in data["labels"]]
                ref_intervals, ref_labels = openReference(ref_input_folder_name, file.stem)
                ref_labels = [simplify_chord(c) for c in ref_labels]
                result, track_dur, score = evaluate(ref_intervals, ref_labels, predicted_intervals, predicted_labels)

                weighted_sum += score * track_dur
                total_duration += track_dur
                outfile.write(f"{file.stem}:\n{result["confusionMatrix"]}\n{result["classificationReport"]}\n{result["mir_eval_accuracy"]}\n\n\n")

        outfile.write(f"WCSR: {weighted_sum/total_duration}")

    


def openReference(input_folder_name, filename):
    jam = jams.load(f"{input_folder_name}\\{filename}.jams")
    ann = jam.search(namespace="chord")[0]
    return ann.to_interval_values() # returns intervals, labels

# break vectors into the itty bitty pieces denoted by time_grid
def rasterize_intervals(intervals, labels, time_grid, default_label="N"):
  frame_labels = np.full(len(time_grid), default_label, dtype=object)

  for (start, end), label in zip(intervals, labels):
    # Find all grid timestamps that fall inside [start, end)
    mask = (time_grid >= start) & (time_grid < end)
    frame_labels[mask] = label

  return frame_labels

# make ref and pred labels match
def simplify_chord(label):
  root, quality, _, _ = mir_eval.chord.split(label)
  root = ENHARMONIC_MAP.get(root, root)

  if quality.startswith('min'):
    return f'{root}:min'
  elif quality.startswith(('maj', '7', '9', '11', '13', 'sus', 'aug')):
    return f'{root}:maj'
  else:
    return 'N'


def evaluate(ref_intervals, ref_labels, predicted_intervals, predicted_labels):
    # np.set_printoptions(suppress=True, precision=4)
    # print(predicted_intervals)
    scores = mir_eval.chord.evaluate(ref_intervals, list(ref_labels), predicted_intervals, list(predicted_labels))
    track_dur = np.sum(ref_intervals[:, 1] - ref_intervals[:, 0])

    # create a shared timeline
    max_time = max(ref_intervals[-1, 1], predicted_intervals[-1, 1])
    step = 0.05
    time_grid = np.arange(0, max_time, step)

    # convert pred and ref intervals to aligned frame-by-frame arrays
    y_true = rasterize_intervals(ref_intervals, ref_labels, time_grid)
    y_pred = rasterize_intervals(predicted_intervals, predicted_labels, time_grid)

    # run sklearn metrics and set the classes to all the chord classes in the song
    all_classes = sorted(list(set(ref_labels) | set(predicted_labels)))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred, labels=all_classes))
    print(
        "\nReport:\n",
        classification_report(y_true, y_pred, labels=all_classes, zero_division=0),
    )
    print(scores["root"])

    result = {
       "confusionMatrix": confusion_matrix(y_true, y_pred, labels=all_classes),
       "classificationReport": classification_report(y_true, y_pred, labels=all_classes, zero_division=0),
       "mir_eval_accuracy": scores["majmin"]
    }

    return result, track_dur, scores["majmin"]

    

if __name__ == "__main__":
    openPredictions("model_output", "annotation", "baseline", "eval_metric_output")
