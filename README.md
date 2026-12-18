# VEBuddy

Using VEPs to control a 3D-printed robot. Comparing CCA, calibrated CCA, and cVEP.

## Recorded SSVEP analysis

Install the analysis dependencies with `pip install numpy pandas mne pyxdf scikit-learn`, then run:

```bash
python main.py
```

The script reads `test1.xdf`. To use another recording, choose EEG channels, or change the plotted channel, edit `XDF_FILE`, `EEG_CHANNELS_TO_INCLUDE`, or `PLOT_CHANNEL` at the top of `main.py`. `PLOT_CHANNEL` must be one of the included channels. It creates four-second epochs from `trial_start` markers and uses the marker's frequency, class, and block fields. The final two blocks are held out for testing; earlier blocks are used to train the calibrated SVM. Blocks stay intact across the split to avoid testing on trials from a block used for training.

After evaluation, it saves a representative time trace and the mean Hann-windowed FFT magnitude for each stimulus class to `test1_signal_fft.png` beside the XDF, and displays the plot when an interactive backend is available.

`fake_sig.py` remains available for synthetic experiments, but it is no longer part of the main analysis path.
