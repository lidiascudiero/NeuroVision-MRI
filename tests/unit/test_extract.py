import io
import tarfile

from scripts.extract_task01 import extract


def test_allowlisted_extraction(tmp_path):
    source = tmp_path / "fixture.tar"
    with tarfile.open(source, "w") as archive:
        for path in [
            "dataset.json",
            "labelsTr/f.nii.gz",
            "imagesTr/f.nii.gz",
            "imagesTs/g.nii.gz",
            "imagesTr/._f.nii.gz",
            "../../escaped",
            "/abs",
        ]:
            member = tarfile.TarInfo("Task01_BrainTumour/" + path)
            member.size = 2
            archive.addfile(member, io.BytesIO(b"{}"))
    out = extract(source, tmp_path / "extracted")
    assert len(list(out.rglob("*.nii.gz"))) == 2 and not (tmp_path / "escaped").exists()
