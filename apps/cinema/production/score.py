"""Original stereo cues for An Unlikely Morning, synthesized at 48 kHz."""

import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt


RATE = 48000
SECONDS = 32
TAU = 2 * np.pi


def timeline(duration):
    return np.arange(round(RATE * duration)) / RATE


class Score:
    def __init__(self):
        self.track = np.zeros((RATE * SECONDS, 2))
        self.rng = np.random.default_rng(17)

    def place(self, start, signal, pan=0):
        pos = round(start * RATE)
        length = min(len(signal), len(self.track) - pos)
        balance = np.sqrt([0.5 - 0.5 * pan, 0.5 + 0.5 * pan])
        self.track[pos:pos + length] += signal[:length, None] * balance

    def note(self, start, pitch, gain, decay, pan=0, ratio=2.01):
        t = timeline(5 * decay)
        fundamental = np.sin(TAU * pitch * t)
        partial = np.sin(TAU * pitch * ratio * t)
        tone = fundamental + partial * 0.32 * np.exp(-4 * t / decay)
        envelope = (1 - np.exp(-380 * t)) * np.exp(-t / decay)
        self.place(start, gain * tone * envelope, pan)

    def swell(self, start, frequencies, gain):
        t = timeline(5.2)
        env = np.sin(np.pi * t / 5.2) ** 2
        for i, hz in enumerate(frequencies):
            drift = 0.19 * np.sin(TAU * (0.21 + i * 0.035) * t)
            wave_a = np.sin(TAU * hz * t + drift)
            wave_b = np.sin(TAU * (hz + 0.32) * t - drift)
            self.place(start, gain * (wave_a + 0.6 * wave_b) * env, 0.46 * (i - 1))

    def air(self, start, duration, band, gain, pan=0, sharp=False):
        t = timeline(duration)
        filt = butter(3, band, btype="bandpass", fs=RATE, output="sos")
        noise = sosfilt(filt, self.rng.standard_normal(len(t)))
        if sharp:
            env = (1 - np.exp(-1800 * t)) * np.exp(-7 * t / duration)
        else:
            env = np.sin(t * np.pi / duration) ** 2
        self.place(start, noise / np.std(noise) * env * gain, pan)

    def glide(self, start, lo, hi, duration, gain, pan):
        t = timeline(duration)
        phase = TAU * (lo * t + 0.5 * (hi - lo) * t * t / duration)
        signal = np.sin(phase) * np.sin(t * np.pi / duration) ** 2
        self.place(start, signal * gain, pan)

    def music(self):
        # Seven four-second phrases and a final suspended chord.
        for i, chord in enumerate([
            (146.83, 220, 329.63), (110, 164.81, 277.18),
            (98, 146.83, 246.94), (130.81, 196, 293.66),
            (110, 164.81, 329.63), (98, 146.83, 220),
            (82.41, 123.47, 196), (146.83, 220, 369.99),
        ]):
            self.swell(i * 4, chord, 0.061)
            for j, degree in enumerate([1, 2, 0, 1]):
                if i in (1, 6) and j > 0:
                    continue
                start = 0.22 + i * 4 + [0, 0.75, 1.5, 2.75][j]
                self.note(start, chord[degree] * 2, 0.089, 0.69, (-1) ** j * 0.4, 3.01)
        for i, hz in enumerate([440, 554.37, 659.25, 880, 1108.73]):
            self.note(27.0 + i * 0.31, hz, 0.079, 1.1, i * 0.24 - 0.5)

    def effects(self):
        # Drop at frame 45, followed by a short scatter.
        self.air(3.21, 0.72, (130, 960), 0.021)
        self.note(3.88, 92, 0.56, 0.13)
        self.air(3.88, 0.26, (750, 5200), 0.091, sharp=True)
        for i in range(12):
            self.note(3.9 + 0.053 * i, 430 + self.rng.random() * 940,
                      0.084, 0.085, self.rng.uniform(-0.8, 0.8), 2.75)
        # Swing, steel fracture and fragment impacts.
        self.air(6.95, 0.52, (210, 2050), 0.046)
        self.note(7.36, 69, 0.48, 0.16)
        self.air(7.36, 0.58, (300, 9000), 0.186, sharp=True)
        for hz in (545, 871, 1872, 2910):
            self.note(7.36, hz, 0.115, 0.49, 0, 2.71)
        for i in range(40):
            at = 7.8 + 1.72 * self.rng.random()
            pan = self.rng.uniform(-0.86, 0.86)
            self.note(at, self.rng.uniform(510, 2490), 0.046, 0.07, pan, 2.43)
            self.air(at, 0.084, (1900, 7000), 0.037, pan, sharp=True)
        for i in range(5):
            self.glide(10.35 + 0.16 * i, 168 + 20 * i, 335 + 39 * i, 0.72, 0.043, i * 0.29 - 0.6)
        self.air(10.26, 1.83, (790, 3350), 0.011)
        self.note(14.875, 126, 0.39, 0.17)
        self.air(14.87, 1.7, (220, 1880), 0.103, sharp=True)
        self.air(14.78, 1.6, (1200, 7400), 0.027)
        for i in range(66):
            at = 15.1 + 2.48 * self.rng.random()
            hz = self.rng.uniform(330, 1180)
            self.glide(at, hz, hz * 1.4, 0.057, 0.038, self.rng.uniform(-1, 1))
        for i, hz in enumerate((880, 659, 1174, 1320, 880)):
            self.glide(18.24 + 0.71 * i, hz * 0.54, hz, 0.109, 0.073, 0.65 * (-1) ** i)
            self.note(18.31 + 0.71 * i, hz, 0.051, 0.42)
        self.air(23.15, 0.81, (110, 1260), 0.071)
        self.air(23.35, 1.9, (4700, 8800), 0.009)
        self.air(26.48, 0.28, (1700, 4800), 0.048, sharp=True)
        self.glide(26.55, 120, 240, 2.13, 0.038, 0.24)
        self.note(28.39, 308, 0.11, 0.19, 0.43)

    def save(self, path: Path):
        dry = self.track.copy()
        for delay, attenuation in [(0.082, 0.14), (0.153, 0.105), (0.288, 0.081), (0.43, 0.045)]:
            size = round(delay * RATE)
            self.track[size:] += dry[:-size, ::-1] * attenuation
        self.track[-RATE:] *= np.linspace(1, 0, RATE)[:, None]
        stereo = np.tanh(self.track * 1.56)
        stereo *= 0.86 / np.max(np.abs(stereo))
        with wave.open(str(path), "wb") as out:
            out.setparams((2, 2, RATE, 0, "NONE", "none"))
            out.writeframes(np.round(stereo * 32767).astype("<i2").tobytes())


def compose(path):
    score = Score()
    score.music()
    score.effects()
    score.save(path)
