# -*- coding: utf-8 -*-
"""
check_flicker.py - is there 100 Hz flicker / slow drift in a recording?

Panel A/B : analog column 1, raw snippet and spectrum (is the 100 Hz sawtooth there?)
Panel C   : whole-frame mean brightness across the session (drift / warm-up)
Panel D   : spectrum of that mean (a peak near ~0.15 Hz = 100 Hz flicker beating
            with the 99.9 Hz camera)

Uses the cached binned movie written by hemo_analysis.py, so it runs in seconds.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import hemo_sync as hs

DATA_DIR = Path(r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\Everything Warm\26-Nov-2026_1")     # <-- edit
ANALOG = r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\Everything Warm\26-Nov-2026_1\Analog_1.dat"
FRAMETIMES = r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\Everything Warm\26-Nov-2026_1\frameTimes_0001.mat"
BINNED = DATA_DIR / 'hemo_check' / 'binned_s4_t10.npy'
TBIN = 10
FS_ANALOG = 1000.

fig, ax = plt.subplots(2, 2, figsize=(13, 8))

# --- A/B: analog column 1 -----------------------------------------------------
_, a = hs.read_analog_dat(ANALOG)
c1 = a[:, 1].astype(float)
i0 = len(c1) // 2
ax[0, 0].plot(np.arange(300) / FS_ANALOG * 1e3, c1[i0:i0 + 300], '.-', ms=3)
ax[0, 0].set(title='Analog col 1, 300 ms snippet', xlabel='ms', ylabel='counts')

f = np.fft.rfftfreq(c1.size, 1 / FS_ANALOG)
P = np.abs(np.fft.rfft(c1 - c1.mean())) / c1.size
ax[0, 1].semilogy(f, P, lw=0.5)
ax[0, 1].set(title='Analog col 1 spectrum', xlabel='Hz', xlim=(0, 300))
k = np.argmax(P[f > 1]) + np.searchsorted(f, 1)
print(f'Analog col 1: strongest peak {f[k]:.2f} Hz, peak-to-peak {np.ptp(c1[i0:i0 + 1000]):.0f} counts')

# --- C/D: whole-frame brightness from the camera ------------------------------
ft = hs.load_frametimes(FRAMETIMES)
dt = TBIN * ft['period']
b = np.load(BINNED)
g = b.reshape(len(b), -1).mean(axis=1)
t = np.arange(g.size) * dt
ax[1, 0].plot(t / 60, (g / g[:50].mean() - 1) * 100, lw=0.5)
ax[1, 0].set(title='Whole-frame mean brightness', xlabel='min',
             ylabel='change from start (%)')

# remove slow drift (60 s running mean) before the spectrum
w = int(round(60 / dt))
hp = g - np.convolve(g, np.ones(w) / w, mode='same')
hp = hp[w:-w] / g.mean()
fg = np.fft.rfftfreq(hp.size, dt)
Pg = np.abs(np.fft.rfft(hp)) / hp.size
ax[1, 1].semilogy(fg, Pg, lw=0.5)
ax[1, 1].axvspan(0.1, 0.25, color='r', alpha=0.15, label='expected beat (~0.15 Hz)')
ax[1, 1].axvline(1 / 24., color='k', ls=':', lw=0.8, label='trial rate (1/24 s)')
ax[1, 1].set(title='Spectrum of whole-frame mean (drift removed)', xlabel='Hz',
             xlim=(0, 1))
ax[1, 1].legend(frameon=False)
band = (fg > 0.1) & (fg < 0.25)
ref = (fg > 0.3) & (fg < 1.0)
print(f'Camera: power 0.10-0.25 Hz / power 0.3-1 Hz = '
      f'{np.median(Pg[band]) / np.median(Pg[ref]):.1f} (about 1 = no beat)')
print(f'Brightness change over session: {(g[-50:].mean() / g[:50].mean() - 1) * 100:+.2f} %')

fig.tight_layout()
fig.savefig(DATA_DIR / 'hemo_check' / 'flicker_check.png', dpi=150)
plt.show()
