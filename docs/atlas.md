# Approximate atlas location

An anatomical atlas is a separate resource. The synthetic zones illustrate intersection arithmetic only. They are never used on a real run.

## Local setup for final01

The workstation has the SRI24 skull-stripped SPGR T1, LPBA40 parcellation, lookup and provenance in `data/atlas`. Notebook 09 uses this directory automatically. Run `python -m scripts.setup_sri24 --offline` to check the installation. On a new machine run `python -m scripts.setup_sri24` once from the installed checkout. Originals are kept in `data/atlas-source`. Both directories are local and excluded from Git and Kaggle bundles. If the atlas changes, do not reuse existing approvals.

The [pinned SRI24 mirror](https://github.com/muschellij2/sri24/tree/1910b84536976ba5c72498ac19a6ebca40d8d943/inst/extdata) supplies the three source files. The [SRI24 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2915788/) specifies 240 × 240 × 155 at 1 mm isotropic resolution. Both original files have a trailing length-one axis and unspecified spatial units. The installer removes that axis and writes millimetres, preserving the affine and voxel values. The [NITRC laterality notice](https://www.nitrc.org/forum/forum.php?forum_id=2770) describes a historical left/right swap. The installer checks all 27 bilateral centroid pairs in physical RAS coordinates against the grid midpoint and verifies every nonzero label against the supplied table. The precise source identifier is the mirror commit. Binary equivalence to a specific NITRC ZIP has not been established.

LPBA40 supplies the names and sides. The coarser grouping in `scripts/setup_sri24.py` is a project convention. Frontal, parietal, occipital, temporal and insular groups are keyed by explicit region names. The cingulate, parahippocampal, lingual and fusiform gyri are conservatively left Unassigned rather than imposing a single lobar classification. Caudate, putamen, hippocampus, cerebellum and brainstem also remain Unassigned. Hemisphere is retained when specified. Background and uncovered voxels count toward the denominator. The result is partial atlas coverage. Record this grouping before freezing.

The local template check registered the reference volume to itself through the actual rigid path. All candidate labels matched and the manual review gate stayed closed. This does not evaluate alignment on patient scans. See steps 4–6 below for review. In this project use `final01` for the run ID.

## Manual setup for a different installation

Obtain a licensed release of the [SRI24 atlas](https://www.nitrc.org/projects/sri24/) and confirm that the LPBA40 parcellation corresponds to the same version, space and grid.

1. Place the corresponding T1 volume and integer label map in `data/atlas/template.nii.gz` and `data/atlas/labels.nii.gz`. Both must be 3D, in mm, with coded transforms. Use `--atlas-dir` for another location.
2. Copy the header from [atlas_labels.tsv](atlas_labels.tsv). Fill one tab-separated row for every nonzero label from the release's authoritative lookup table. Include name, hemisphere, lobe and source. Mark nonlobar structures Unassigned. Do not infer lobes from array indices. The code counts background and out-of-field voxels as Unassigned.
3. Copy [source.example.json](source.example.json) to `data/atlas/source.json`. Fill in provenance and set `verified` to true only after checking the licence, version, space and label definitions. Use `rigid` to estimate a rigid alignment from T1 images. Use `shared` only for a documented common physical space. Alignment by matching array sizes is insufficient.
4. Run `neurovision analyze --run final01 --split val --atlas` or notebook 09. Inspect `val/atlas_qc.csv`. Under each `val/CASE/mapping/`, review `overlay.png` and `candidate.nii.gz` against the anatomical MRI in all three planes. The saved template-to-subject transform uses SimpleITK LPS mm. Label interpolation is nearest neighbour.
5. If visually satisfactory, copy `review.example.json` to `review.json` next to it. Preserve identity hashes. Supply three or more asymmetric, non-collinear landmark pairs as numbers in RAS mm. The array format is `[[[template_x,template_y,template_z],[subject_x,subject_y,subject_z]], ...]`. Set `approved` to true only after independent visual review. Run the same command again. Missing approval, changed inputs, invalid landmarks or mismatches over 3 mm disable that case. Repeat the same review process for test after freezing, without modifying the method.
6. Read `atlas.csv` together with `atlas_qc.csv`. Volumes and shares include both mask sources. Percentages use the entire region as denominator. Empty regions give NA. Delta is predicted minus reference in percentage points. The report remains usable when every case is disabled.

Rigid alignment cannot correct mass effect and local deformation. Report only approximate atlas locations, never conclusions about cognition, neurological impairment or treatment.
