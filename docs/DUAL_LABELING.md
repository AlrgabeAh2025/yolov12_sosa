# Dual-class labeling guide (`infestation_damage`)

This project trains two YOLO detection classes:

| ID | Name | What to box |
|----|------|-------------|
| 0 | `weevil_insect` | Visible red palm weevil (body clearly on the image) |
| 1 | `infestation_damage` | Visible **signs of RPW infestation on the palm**, without requiring the insect in the same box |

Labeling rules follow the project plan: after inference, insect-only ⇒ confirmed infestation; damage-only ⇒ suspicion; both ⇒ higher confidence.

## What counts as `infestation_damage`

Draw a tight axis-aligned box around the **visible affected region** (one box per distinct damage patch when patches are separated). Include:

- **Frass / chewed fiber** — reddish-brown wet mass, “sawdust”, or packing at trunk crown, leaf bases, or wound openings
- **Oozing / fermentation exudate** — dark or fermented liquid streaks associated with palm wounds
- **Leaf wilting / collapse** — clearly abnormal frond droop, desiccation, or “skirt” of dead lower leaves **when linked to trunk/crown injury** (not generic nutrient deficiency unless RPW context is documented)
- **Tunnel or bore openings** — visible holes, galleries, or crushed fiber at trunk or petiole base
- **Crown / heart rot exposure** — torn or collapsed crown tissue with fiber damage typical of borer activity

## What **not** to label as `infestation_damage`

- Healthy green tissue with no injury sign
- Mechanical damage with no RPW context (e.g. clear pruning cut only)
- Distant background palms where damage is not readable
- The weevil body itself — use class `weevil_insect` (you may use **both** classes on one image if insect and damage are both visible)

## Box quality

- Prefer boxes that a field inspector would agree are “actionable” damage, not the whole tree
- Partial occlusion is OK if the damage type is still identifiable
- Segmentation exports: the merge script converts polygons to boxes automatically

## Folder layout for damage-only data

Place new damage labels under the damage root (default `data/infestation_damage/`):

```text
data/infestation_damage/
  train/images/   train/labels/
  valid/images/   valid/labels/
  test/images/    test/labels/    # optional
```

- Image and label stems must match (standard YOLO)
- Class id in source files may be `0`; the dual merge script remaps all damage labels to **class 1**
- Optional `data.yaml` in the damage root is supported but not required

## After labeling

Re-run the dual merge to refresh `merged_rpw_dual_dataset/`:

```bash
python scripts/merge_dual_datasets.py --weevil-auto --damage-root data/infestation_damage
```

See `merged_rpw_dual_dataset/data.yaml` for class names and paths used by training.
