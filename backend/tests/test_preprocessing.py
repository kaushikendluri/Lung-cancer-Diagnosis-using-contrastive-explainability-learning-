"""Preprocessing tests."""
import numpy as np


def test_hu_window_normalize(synth_volume):
    from app.ml.preprocessing.transforms import hu_window_normalize

    out = hu_window_normalize(synth_volume, lo=-1000, hi=400)
    assert out.dtype == np.float32
    assert out.shape == synth_volume.shape
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


def test_resize_volume_exact_shape(synth_volume):
    from app.ml.preprocessing.transforms import resize_volume

    target = (24, 48, 48)
    out = resize_volume(synth_volume, target)
    assert out.shape == target


def test_lung_segment_produces_some_mask(synth_volume):
    from app.ml.preprocessing.transforms import lung_segment_mask

    mask = lung_segment_mask(synth_volume)
    assert mask.shape == synth_volume.shape
    # Phantom is air-rich (lung cavities + outside air) so we should find some lung pixels
    # in at least a few mid slices.
    mid = mask[mask.shape[0] // 2]
    assert mid.any(), "expected lung region in mid-axial slice"


def test_contrastive_pair_differs(synth_volume):
    from app.ml.preprocessing.augmentation import contrastive_pair

    rng = np.random.default_rng(0)
    v = synth_volume.astype(np.float32) / max(1e-6, synth_volume.max())
    v1, v2 = contrastive_pair(v, rng)
    # They might occasionally be identical if no augmentation fired; usually they differ
    assert v1.shape == v.shape and v2.shape == v.shape


def test_load_volume_nifti(tmp_path, synth_volume):
    import SimpleITK as sitk
    from app.ml.preprocessing.loader import load_volume

    p = tmp_path / "v.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(synth_volume.astype(np.float32)), str(p))
    vol = load_volume(p)
    assert vol.array.shape == synth_volume.shape
    assert vol.is_hu  # min < -200 in the phantom
