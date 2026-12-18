import random
import time

import serial
from pylsl import StreamInfo, StreamOutlet

FREQS = [9, 11, 13]
TRIAL, REST = 4.0, 2.0 #s
TRIALS_PER_CLASS = 10
NUM_BLOCKS = 3
BLOCK_PAUSE = 30.0 #s
#PORT = "/dev/ttyACM0" #COM# on Windows, depends on wich usb port you use you see it in the arduino ide 
PORT = "COM5"
BAUD_RATE = 115200

# Publish a marker to the LSL stream
def publish_marker(outlet, event, class_index=None, trial_number=None, block_number=None):
    """Publish a marker to the LSL stream.
    event: one of "session_start", "session_end", "block_start", "block_end", "trial_start", "trial_end"
    class_index: 0, 1, or 2 (corresponding to frequencies 9, 11, or 13 Hz)
    trial_number: 1-based index of the trial within the block
    block_number: 1-based index of the block
    it would look like this: trial_start;block_1;class_0;freq_9;trial_1"""
    inputs = [event]
    if block_number is not None:
        inputs.append(f"block_{block_number}")
    if class_index is not None:
        inputs.append(f"class_{class_index}")
    if trial_number is not None:
        inputs.append(f"trial_{trial_number}")
    outlet.push_sample([";".join(inputs)])

# Generate a random order for the trials, the order is a list of class indices, with each class repeated trials_per_class times
def trial_order(trials_per_class, rng):
    """trials_per_class: number of trials per class (int)"""
    order = [class_index
        for class_index in range(len(FREQS))
        for _ in range(trials_per_class)]
    rng.shuffle(order)
    return order

# Run a single trial for a given class
def run_trial(ser, outlet, class_index, trial_number, block_number):
    """Run a single trial for a given class.
    ser: serial connection to the Arduino
    outlet: LSL outlet for publishing markers"""
    frequency = FREQS[class_index]
    publish_marker(outlet, "rest_start", class_index, trial_number, block_number)
    time.sleep(REST)

    #send start to the arduino and wait for confirmation
    ser.reset_input_buffer()
    ser.write(f"S {frequency}\n".encode())
    response = ser.readline().decode().strip()
    if response != "STARTED":
        raise RuntimeError(f"Arduino did not confirm start for {frequency} Hz: {response!r}")
    publish_marker(outlet, "trial_start", class_index, trial_number, block_number)
    try:
        time.sleep(TRIAL)
    finally:
        ser.write(b"X\n")
        publish_marker(outlet, "trial_end", class_index, trial_number, block_number)

# Run a block of trials
def run_block(ser, outlet, block_number, trials_per_class, rng):

    publish_marker(outlet, "block_start", block_number=block_number)
    try:
        for trial_number, class_index in enumerate(trial_order(trials_per_class, rng), start=1):
            print(
                f"Block_{block_number}_trial_{trial_number}/"
                f"{trials_per_class * len(FREQS)}: {FREQS[class_index]} Hz"
            )
            run_trial(ser, outlet, class_index, trial_number, block_number)
    finally:
        publish_marker(outlet, "block_end", block_number=block_number)

def main():
    marker_info = StreamInfo("ssvep_markers", "Markers", 1, 0, "string", "ssvep_paradigm_3classes")
    outlet = StreamOutlet(marker_info)
    rng = random.Random()

    print("Start LabRecorder with the EEG stream and ssvep_markers before continuing.")
    input("In LabRecorder, select the EEG stream and 'ssvep_markers', start recording, "
          "then press Enter here.")

    with serial.Serial(PORT, BAUD_RATE, timeout=2) as ser:
        time.sleep(2)
        publish_marker(outlet, "session_start")
        try:
            for block_number in range(1, NUM_BLOCKS + 1):
                run_block(ser, outlet, block_number, TRIALS_PER_CLASS_PER_BLOCK, rng)
                if block_number < NUM_BLOCKS:
                    print(f"Block {block_number} done. Break for {BLOCK_PAUSE:.0f} s.")
                    time.sleep(BLOCK_PAUSE)
            publish_marker(outlet, "session_complete")
        except KeyboardInterrupt:
            print("Session interrupted. Stopping the stimulus.")
        else:
            print("Session complete. Stop LabRecorder and save the XDF recording.")
        finally:
            ser.write(b"X\n")
            publish_marker(outlet, "session_end")

if __name__ == "__main__":
    main()