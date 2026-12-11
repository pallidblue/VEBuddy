import joblib
import mne_lsl
from pylsl import StreamInfo, StreamOutlet
import time
import numpy as np
import mne

#TODO: implement this after you have implemented the preprocessing.py file and know the calibration paradigm 

# loading the saved Classifier model
filename = "calibration_slda.joblib"
lda = joblib.load(filename)