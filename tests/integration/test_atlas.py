"""Exercise the actual registration path with phantoms only."""

import nibabel as nib
import numpy as np
import pytest

from neurovision.analysis.atlas import align
from neurovision.data.geometry import save_like
from neurovision.provenance import read, write


@pytest.mark.parametrize("mode", ["shared", "rigid"])
def test_registration_review(tmp_path, mode):
    pytest.importorskip("SimpleITK")
    folder = tmp_path / "mapping"
    folder.mkdir()
    x, y, z = np.indices((48, 48, 48))
    t1 = np.exp(-((x - 20) ** 2 + (y - 18) ** 2 + (z - 16) ** 2) / 150)
    t1 += 0.7 * np.exp(-((x - 28) ** 2 + (y - 23) ** 2 + (z - 31) ** 2) / 70)
    mri = nib.Nifti1Image(np.stack([t1] * 4, axis=-1), np.diag([-1, 1, 1, 1]))
    mri.header.set_xyzt_units("mm")
    save_like(mri, t1.astype("float32"), tmp_path / "template.nii.gz")
    save_like(mri, (t1 > 0.4).astype("uint8"), tmp_path / "labels.nii.gz")
    write(
        tmp_path / "source.json",
        dict(
            source="fixture",
            version="fixture",
            license="fixture",
            verified=True,
            mode=mode,
            space="fixture",
        ),
    )
    (tmp_path / "atlas_labels.tsv").write_text(
        "id\tname\themisphere\tlobe\tsource\n1\tzone\tL\tA\tfixture\n"
    )
    with pytest.raises(ValueError, match="Review overlay"):
        align(mri, folder, tmp_path)
    assert (folder / "template_to_subject_lps.tfm").exists()
    if mode == "shared":
        info = read(folder / "review.example.json")
        info.update(
            approved=True,
            landmark_pairs_ras_mm=[[p, p.copy()] for p in [[-8, 20, 20], [-5, 2, 20], [-17, 8, 2]]],
        )
        write(folder / "review.json", info)
        labels, lookup = align(mri, folder, tmp_path)
        assert np.array_equal(labels, t1 > 0.4) and lookup[1] == ("L", "A")
        info["landmark_pairs_ras_mm"][0][1][0] += 10
        write(folder / "review.json", info)
        with pytest.raises(ValueError, match="Landmark"):
            align(mri, folder, tmp_path)
