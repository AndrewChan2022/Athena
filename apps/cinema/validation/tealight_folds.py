"""Estimate contours, signed curvature and ridge contrast above the cup."""
import numpy as np


def smooth(field):
    # Separable binomial kernel. Replicate borders to avoid frame wrap.
    for axis in (1, 2):
        padded = np.swapaxes(field, axis, -1)
        padded = np.pad(padded, ((0, 0), (0, 0), (1, 1)), mode="edge")
        blurred = (padded[..., :-2] + 2. * padded[..., 1:-1] + padded[..., 2:]) * 0.25
        field = np.swapaxes(blurred, axis, -1)
    return field


def tiles(field):
    # Preserve location across folds while allowing small local translations.
    n = len(field)
    return field.reshape(n, 8, 16, 16, 16).mean(axis=(2, 4)).reshape(n, -1)


def contours(blue):
    # The two level sets follow outer wisps and bright interior folds.
    # Weighted curvature is div(grad I / |grad I|) in inverse pixels.
    fine = smooth(blue)
    field = smooth(smooth(fine))
    dy, dx = np.gradient(field, axis=(1, 2))
    speed = np.sqrt(dx * dx + dy * dy + 0.16)
    bend = np.gradient(dx / speed, axis=2) + np.gradient(dy / speed, axis=1)
    outline = []
    curvature = []
    for level, width in [(9., 3.), (24., 6.)]:
        band = np.exp(-0.5 * ((field - level) / width) ** 2)
        weight = band * (speed - 0.4) / width
        outline.append(tiles(weight))
        for sign in (-1., 1.):
            curvature.append(tiles(weight * np.clip(sign * bend, 0., 1.)))
    # A two-pixel ridge response perpendicular to each image axis.
    ridge = np.zeros_like(fine)
    for axis in (1, 2):
        stripe = np.swapaxes(fine, axis, -1)
        response = stripe[..., 2:-2] - 0.5 * (stripe[..., :-4] + stripe[..., 4:])
        np.swapaxes(ridge, axis, -1)[..., 2:-2] += 0.5 * response ** 2
    return {
        "outline": np.column_stack(outline),
        "curvature": np.column_stack(curvature),
        "ridge": np.sqrt(tiles(ridge)),
    }


def geometry(frames):
    return contours(frames[:, 112:240, 128:384, 2].astype(np.float32))


def errors(measured, reference, mask):
    return {
        name: (values[mask] - reference[name][mask]).astype(np.float64)
        for name, values in measured.items()
    }
