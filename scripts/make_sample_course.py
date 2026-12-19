"""Generate a small synthetic course (slides + 4 past exams + syllabus) as real PDFs.

Useful for a smoke test and the offline demo; for the graded evaluation use MIT OCW
material (see data/README.md).

    python scripts/make_sample_course.py [--out data] [--name sample_signals]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf

TOPICS = {
    "LTI systems and convolution": (
        "linearity, time invariance, impulse response, convolution",
        ["An LTI system is fully described by its impulse response h(t).",
         "Convolution: y(t) = integral of x(tau) h(t - tau) dtau.",
         "Convolution is commutative, associative and distributive.",
         "A system is causal if h(t) = 0 for t < 0.",
         "BIBO stability requires the impulse response to be absolutely integrable."]),
    "Fourier series": (
        "periodic, harmonics, fourier coefficients, fourier series",
        ["A periodic signal x(t) with period T can be written as a Fourier series.",
         "Fourier coefficients: a_k = (1/T) integral over T of x(t) e^{-jk w0 t} dt.",
         "The fundamental frequency is w0 = 2 pi / T and harmonics are multiples k w0.",
         "Parseval: average power equals the sum of |a_k|^2 over all harmonics.",
         "A square wave has only odd harmonics with coefficients decaying as 1/k."]),
    "Fourier transform": (
        "fourier transform, spectrum, frequency response, modulation",
        ["The Fourier transform X(jw) = integral x(t) e^{-jwt} dt.",
         "Convolution in time corresponds to multiplication of spectra.",
         "The frequency response H(jw) is the Fourier transform of h(t).",
         "Modulation shifts the spectrum: x(t) cos(w0 t) has spectrum at +/- w0."]),
    "Laplace transform": (
        "laplace, poles, zeros, region of convergence",
        ["The Laplace transform X(s) = integral x(t) e^{-st} dt.",
         "Poles of H(s) in the left half plane give a stable causal system.",
         "The region of convergence of a right-sided signal is to the right of the rightmost pole.",
         "Partial fractions are used to invert rational Laplace transforms."]),
    "Sampling": (
        "sampling, nyquist, aliasing, reconstruction",
        ["The Nyquist rate is twice the highest frequency in the signal.",
         "Sampling below the Nyquist rate causes aliasing.",
         "Ideal reconstruction uses a low-pass filter with cutoff at half the sampling rate."]),
    "Z-transform": (
        "z-transform, discrete-time, unit circle, difference equation",
        ["The Z-transform X(z) = sum x[n] z^{-n}.",
         "A causal discrete-time system is stable if all poles lie inside the unit circle.",
         "Difference equations become algebraic equations in the z domain."]),
}

# (year_term, [(topic, marks, question text)])
EXAMS = [
    ("2019_spring", [("LTI systems and convolution", 30, "Compute the convolution of x(t)=u(t) with h(t)=e^{-t}u(t)."),
                     ("Fourier series", 30, "Find the Fourier coefficients a_k of a square wave with period T."),
                     ("Laplace transform", 20, "Find the poles of H(s) and state whether the system is stable."),
                     ("Sampling", 20, "What is the Nyquist rate for a signal band-limited to 4 kHz?")]),
    ("2020_spring", [("LTI systems and convolution", 25, "Determine whether the impulse response h(t)=e^{2t}u(t) is BIBO stable and causal."),
                     ("Fourier series", 35, "Use Parseval to compute the average power of the harmonics of a periodic signal."),
                     ("Fourier transform", 20, "Find the spectrum of x(t) cos(w0 t) (modulation)."),
                     ("Z-transform", 20, "Find the Z-transform of x[n] = a^n u[n] and its region of convergence.")]),
    ("2021_spring", [("Fourier series", 30, "Compute the Fourier series coefficients of a periodic triangle wave."),
                     ("LTI systems and convolution", 30, "Compute the output y(t) of an LTI system by convolution."),
                     ("Fourier transform", 25, "Find the frequency response H(jw) of the system and sketch the spectrum."),
                     ("Sampling", 15, "Explain aliasing when sampling below the Nyquist rate.")]),
    ("2022_spring", [("Fourier series", 35, "Find the harmonics and fourier coefficients of a periodic pulse train."),
                     ("LTI systems and convolution", 25, "Compute the convolution of two rectangular pulses."),
                     ("Laplace transform", 20, "Use partial fractions to invert the Laplace transform X(s)."),
                     ("Fourier transform", 20, "State the convolution property of the Fourier transform and apply it.")]),
]


def _pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=720, height=540)
        page.insert_textbox(pymupdf.Rect(40, 40, 680, 500), text, fontsize=16)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def make(out: Path, name: str) -> Path:
    base = out / name
    for i, (topic, (_, lines)) in enumerate(TOPICS.items(), 1):
        pages = [f"Lecture {i}: {topic}\nSignals and Systems"]
        pages += [f"{topic}\n\n{line}" for line in lines]
        _pdf(base / "slides" / f"L{i:02d}_{topic.split()[0].lower()}.pdf", pages)
    for term, qs in EXAMS:
        pages = [f"Final exam {term.replace('_', ' ')}\nAnswer all questions. Total 100 marks."]
        pages += [f"Q{j} ({marks} marks) {text}" for j, (_, marks, text) in enumerate(qs, 1)]
        _pdf(base / "exams" / f"final_{term}.pdf", pages)
    (base / "syllabus.txt").write_text(
        "Signals and Systems - syllabus\n" +
        "\n".join(f"- {t}: {kw}" for t, (kw, _) in TOPICS.items()) + "\n", encoding="utf-8")
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--name", default="sample_signals")
    a = ap.parse_args()
    print("created", make(Path(a.out), a.name))
