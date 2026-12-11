import random
import time

import serial
from pylsl import StreamInfo, StreamOutlet

FREQS = [9, 11, 13]
TRIAL, REST = 4.0, 2.0
CALIBRATION_TRIALS_PER_CLASS = 30
TEST_TRIALS_PER_CLASS = 10
# so in total 40 trials per class 
BLOCK_PAUSE = 5.0
PORT = "/dev/ttyACM0" #COM3 on Windows 
BAUD_RATE = 115200

# Publish a marker to the LSL stream
def publish_marker(outlet, event, phase=None, class_index=None, frequency=None):
    fields = [event]
    if phase is not None:
        fields.append(f"phase={phase}")
    if class_index is not None:
        fields.append(f"class={class_index}")
    if frequency is not None:
        fields.append(f"freq={frequency}")
    outlet.push_sample([";".join(fields)])

# Generate a random order for the trials
def trial_order(trials_per_class, rng):
    order = [
        class_index
        for class_index in range(len(FREQS))
        for _ in range(trials_per_class)
    ]
    rng.shuffle(order)
    return order

# Run a single trial for a given class and phase
def run_trial(ser, outlet, class_index, phase):
    frequency = FREQS[class_index]
    publish_marker(outlet, "rest_start", phase, class_index, frequency)
    time.sleep(REST)

    ser.reset_input_buffer()
    ser.write(f"S {frequency}\n".encode())
    response = ser.readline().decode().strip()
    if response != "STARTED":
        raise RuntimeError(f"Arduino did not confirm start for {frequency} Hz: {response!r}")

    publish_marker(outlet, "trial_start", phase, class_index, frequency)
    try:
        time.sleep(TRIAL)
    finally:
        ser.write(b"X\n")
        publish_marker(outlet, "trial_end", phase, class_index, frequency)

# Run a block of trials for a given phase
def run_block(ser, outlet, phase, trials_per_class, rng):
    publish_marker(outlet, "block_start", phase)
    try:
        for trial_number, class_index in enumerate(trial_order(trials_per_class, rng), start=1):
            print(
                f"{phase.title()} trial {trial_number}/"
                f"{trials_per_class * len(FREQS)}: {FREQS[class_index]} Hz"
            )
            run_trial(ser, outlet, class_index, phase)
    finally:
        publish_marker(outlet, "block_end", phase)


def main():
    marker_info = StreamInfo(
        "ssvep_markers", "Markers", 1, 0, "string", "ssvep_paradigm"
    )
    outlet = StreamOutlet(marker_info)
    rng = random.Random()

    print("Start LabRecorder with the EEG stream and ssvep_markers before continuing.")
    input(
        "In LabRecorder, select the EEG stream and 'ssvep_markers', start recording, "
        "then press Enter here."
    )
    with serial.Serial(PORT, BAUD_RATE, timeout=2) as ser:
        time.sleep(2)
        publish_marker(outlet, "session_start")
        try:
            run_block(ser, outlet, "calibration", CALIBRATION_TRIALS_PER_CLASS, rng)
            publish_marker(outlet, "calibration_complete")
            time.sleep(BLOCK_PAUSE)
            run_block(ser, outlet, "test", TEST_TRIALS_PER_CLASS, rng)
        except KeyboardInterrupt:
            print("Session interrupted. Stopping the stimulus.")
        else:
            print("Session complete. Stop LabRecorder and save the XDF recording.")
        finally:
            ser.write(b"X\n")
            publish_marker(outlet, "session_end")


if __name__ == "__main__":
    main()

