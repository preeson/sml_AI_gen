# -*- coding: utf-8 -*-
"""
hemo_analysis.py - hemodynamic sanity check: is there a reliable, stimulus-locked
intrinsic signal in visual cortex?

Run cell by cell in PyCharm (# %% cells, Scientific Mode) or as a script.
Needs hemo_sync.py in the same folder.

Pipeline
  1. timing      : block onsets in camera frames (hemo_sync)
  2. binning     : stream the ~66 GB video once, bin space (SBIN) and time (TBIN),
                   cache the result as .npy (~0.8 GB)
  3. trials      : cut -PRE..+POST s around every block onset, dR/R vs pre-onset baseline
  4. maps        : mean response map (stim, blank, stim-blank) + per-pixel t-map
  5. time course : ROI picked on even trials, time course plotted from odd trials
                   (cross-validated, so the ROI choice cannot create the response)
  6. reliability : per-trial ROI response, stim vs blank

Expected under red (~620-630 nm) light: negative dR/R (darkening) in V1,
onset ~0.5-1 s, peak ~2-5 s after stimulus onset, amplitude ~1e-4 to 1e-3.
"""

# %% 0. Paths and parameters ---------------------------------------------------
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

import hemo_sync as hs

DATA_DIR = Path(r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\No LED\24-Nov-2026")     # <-- edit
PKL = Path(r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\No LED\24-Nov-2026\261124104356-KSstimAllDir-MNo_LED_Test-plr-plr-notTriggered-complete.pkl")
FRAMES_DAT = r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\No LED\24-Nov-2026\Frames_1_640_540_uint16_0001.dat"   # <-- edit
FRAMETIMES_MAT = r"\\157.136.61.135\eq-gbouvier\Patrick\IOS Testing\24112026_Test\No LED\24-Nov-2026\frameTimes_0001.mat"
OUT_DIR = DATA_DIR / 'hemo_check'

SBIN = 4            # spatial binning: 540x640 -> 135x160
TBIN = 10           # temporal binning: ~100 Hz -> ~10 Hz
PRE = 3.0           # s before onset (block 0 only has 3.54 s of saved baseline)
POST = 18.0         # s after onset (next onset is at +24 s)
BASE_WIN = (-3.0, 0.0)    # baseline window for dR/R, s
RESP_WIN = (1.5, 6.0)     # response window for maps / per-trial amplitudes, s
ROI_FRACTION = 0.02       # ROI = most negative 2 % of pixels in the even-trial t-map
CHUNK_FRAMES = 1000       # frames read per chunk while binning (~0.7 GB of uint16)


# %% 1. Timing -----------------------------------------------------------------
def load_timing(pkl, frametimes_mat):
    log = hs.load_stim_log(pkl)
    blocks = hs.block_schedule(log)
    ft = hs.load_frametimes(frametimes_mat)
    hs.align_blocks_to_frames(blocks, ft)
    return blocks, ft


# %% 2. Binning ----------------------------------------------------------------
def bin_movie(frames, sbin, tbin, chunk=1000, cache=None):
    """
    Stream frames (n, H, W) through memory, average sbin x sbin pixels and tbin
    consecutive frames. Returns float32 array (n // tbin, H // sbin, W // sbin).
    """
    if cache is not None and Path(cache).exists():
        print(f'Loading cached binned movie {cache}')
        return np.load(cache)
    n, H, W = frames.shape
    nb, h, w = n // tbin, H // sbin, W // sbin
    chunk -= chunk % tbin
    out = np.empty((nb, h, w), dtype=np.float32)
    for start in range(0, nb * tbin, chunk):
        stop = min(start + chunk, nb * tbin)
        x = np.asarray(frames[start:stop, :h * sbin, :w * sbin], dtype=np.float32)
        x = x.reshape((stop - start) // tbin, tbin, h, sbin, w, sbin).mean(axis=(1, 3, 5))
        out[start // tbin: stop // tbin] = x
        print(f'\r  binned {stop}/{nb * tbin} frames', end='')
    print()
    if cache is not None:
        np.save(cache, out)
    return out


# %% 3. Trials -----------------------------------------------------------------
def extract_trials(binned, blocks, period, tbin, pre, post, base_win):
    """
    Cut a window around each block onset and convert to dR/R.

    Bin k covers raw frames [k*tbin, (k+1)*tbin). Window times are relative to the
    onset frame, quantised to one bin (tbin * period, ~0.1 s).
    Returns dRR (n_trials, n_t, h, w), t (n_t,), is_blank (n_trials,), kept blocks.
    """
    dt = tbin * period
    n_pre, n_post = int(round(pre / dt)), int(round(post / dt))
    t = np.arange(-n_pre, n_post) * dt
    base = (t >= base_win[0]) & (t < base_win[1])
    trials, blank, kept = [], [], []
    for b in blocks:
        if b['cam_frame'] is None:
            continue
        k0 = b['cam_frame'] // tbin
        if k0 - n_pre < 0 or k0 + n_post > binned.shape[0]:
            print(f"  block {b['block']} skipped (window outside recording)")
            continue
        x = binned[k0 - n_pre: k0 + n_post]
        f0 = x[base].mean(axis=0)
        trials.append((x - f0) / f0)
        blank.append(b['is_blank'])
        kept.append(b)
    return np.stack(trials).astype(np.float32), t, np.array(blank), kept


# %% 4. Maps -------------------------------------------------------------------
def response_maps(dRR, t, is_blank, resp_win):
    """Per-trial response amplitude (mean dR/R in resp_win) and summary maps."""
    w = (t >= resp_win[0]) & (t < resp_win[1])
    amp = dRR[:, w].mean(axis=1)                      # (n_trials, h, w)
    a_s, a_b = amp[~is_blank], amp[is_blank]
    maps = dict(stim=a_s.mean(0), blank=a_b.mean(0), diff=a_s.mean(0) - a_b.mean(0))
    # stim vs blank, per pixel (Welch). Negative t = darker during stimulus.
    maps['t'] = stats.ttest_ind(a_s, a_b, axis=0, equal_var=False).statistic
    return amp, maps


# %% 5. Cross-validated ROI ----------------------------------------------------
def cv_roi(amp, is_blank, fraction):
    """
    Choose ROI from even-numbered stimulus/blank trials, so the time course and
    per-trial amplitudes plotted from odd trials are not biased by the selection.
    """
    idx = np.arange(len(is_blank))
    even = idx % 2 == 0
    t_even = stats.ttest_ind(amp[even & ~is_blank], amp[even & is_blank],
                             axis=0, equal_var=False).statistic
    thr = np.nanpercentile(t_even, 100 * fraction)
    roi = t_even <= thr
    return roi, t_even, ~even      # test set = odd trials


# %% 6. Figures ----------------------------------------------------------------
def plot_summary(anat, maps, roi, dRR, t, is_blank, test, amp, resp_win, out_png):
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 4)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(anat, cmap='gray')
    ax.contour(roi, levels=[0.5], colors='r', linewidths=1)
    ax.set_title('Mean frame + ROI (even trials)')

    lim = np.nanpercentile(np.abs(maps['diff']), 99)
    for i, (key, title) in enumerate([('stim', 'Stim dR/R'), ('blank', 'Blank dR/R'),
                                      ('diff', 'Stim - blank')]):
        ax = fig.add_subplot(gs[0, i + 1])
        im = ax.imshow(maps[key], cmap='RdBu_r', vmin=-lim, vmax=lim)
        ax.set_title(f'{title}, {resp_win[0]}-{resp_win[1]} s')
        plt.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(maps['t'], cmap='RdBu_r', vmin=-6, vmax=6)
    ax.set_title('t (stim vs blank), all trials')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # time course from held-out (odd) trials
    ax = fig.add_subplot(gs[1, 1:3])
    tc = dRR[:, :, roi].mean(axis=2)                  # (n_trials, n_t)
    for sel, col, lab in [(test & ~is_blank, 'k', 'stimulus'), (test & is_blank, 'C1', 'blank')]:
        m = tc[sel].mean(0)
        se = tc[sel].std(0, ddof=1) / np.sqrt(sel.sum())
        ax.plot(t, m * 100, col, label=f'{lab} (n={sel.sum()})')
        ax.fill_between(t, (m - se) * 100, (m + se) * 100, color=col, alpha=0.25, lw=0)
    ax.axvspan(0, 4, color='0.85', zorder=0, label='grating on')
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_xlabel('time from onset (s)')
    ax.set_ylabel('dR/R (%)')
    ax.set_title('ROI time course, held-out (odd) trials, mean +/- SEM')
    ax.legend(frameon=False)

    # per-trial reliability from held-out trials
    ax = fig.add_subplot(gs[1, 3])
    a_roi = amp[:, roi].mean(axis=1) * 100
    xs = np.where(test & ~is_blank)[0]
    xb = np.where(test & is_blank)[0]
    ax.plot(xs, a_roi[xs], 'ko', label='stimulus')
    ax.plot(xb, a_roi[xb], 'o', color='C1', label='blank')
    ax.axhline(0, color='0.5', lw=0.5)
    p = stats.mannwhitneyu(a_roi[xs], a_roi[xb]).pvalue
    frac = np.mean(a_roi[xs] < 0)
    ax.set_title(f'Per-trial ROI response (held out)\n'
                 f'{frac:.0%} of stim trials < 0; Mann-Whitney p = {p:.2g}')
    ax.set_xlabel('trial number')
    ax.set_ylabel(f'mean dR/R {resp_win[0]}-{resp_win[1]} s (%)')
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return fig


# %% Run -----------------------------------------------------------------------
if __name__ == '__main__':
    OUT_DIR.mkdir(exist_ok=True)
    blocks, ft = load_timing(PKL, FRAMETIMES_MAT)
    print(f"{len(blocks)} blocks, camera period {ft['period'] * 1e3:.3f} ms")

    hdr, frames = hs.open_frames(FRAMES_DAT, ft['img_size'])
    binned = bin_movie(frames, SBIN, TBIN, CHUNK_FRAMES,
                       cache=OUT_DIR / f'binned_s{SBIN}_t{TBIN}.npy')
    print('binned movie', binned.shape)

    dRR, t, is_blank, kept = extract_trials(binned, blocks, ft['period'], TBIN,
                                            PRE, POST, BASE_WIN)
    print(f'{len(kept)} trials: {(~is_blank).sum()} stimulus, {is_blank.sum()} blank')

    amp, maps = response_maps(dRR, t, is_blank, RESP_WIN)
    roi, t_even, test = cv_roi(amp, is_blank, ROI_FRACTION)

    anat = binned[:200].mean(0)
    fig = plot_summary(anat, maps, roi, dRR, t, is_blank, test, amp, RESP_WIN,
                       OUT_DIR / 'hemo_check_summary.png')
    np.savez(OUT_DIR / 'hemo_check_results.npz', t=t, is_blank=is_blank, amp=amp,
             roi=roi, anat=anat, **{f'map_{k}': v for k, v in maps.items()})
    plt.show()
