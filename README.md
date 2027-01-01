# Cigarette Vending Dataset

Finds cigarette vending machines in open street-level photos and publishes their positions with a picture of the location. Nobody has to report a machine by hand. The data feeds the [Cigarette Vending Finder](https://github.com/seb5594/hass-cigarette_vending_finder-integration) for Home Assistant.

## How it works

1. **Plan:** inhabited places from GeoNames are split into small map cells, largest towns first. Forests and fields are never scanned.
2. **Fetch:** all photos of a cell are listed through Mapillary and Panoramax. Only the newest photo per position and viewing direction is analyzed, spread evenly over all streets.
3. **Detect:** [OmDet-Turbo](https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf) proposes boxes in both halves of a photo, then a small classifier on top of [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) decides whether it really is a cigarette machine.
4. **Locate:** viewing direction and apparent size give a position. Further photos of the same machine refine it like a triangulation.
5. **Publish:** everything ends up on the [`data`](../../tree/data) branch as static files.

A machine seen in one photo is a `candidate`, in two or more photos it is `confirmed`. Uncertain finds are not published; they wait for a decision in [REVIEW.md](../../blob/data/REVIEW.md).

## Setup

1. Keep the repository public, otherwise clients cannot read the data.
2. Create a free client token in the [Mapillary developer dashboard](https://www.mapillary.com/dashboard/developers) and save it as repository secret `MAPILLARY_TOKEN`. Scans stop with an error until it is set. To use only Panoramax, which covers very little of Germany, remove `mapillary` from `config.json`.
3. Start **Actions → Scan street imagery → Run workflow**, for a first try with 20 minutes. For nightly runs, enable the `schedule` in [`scan.yml`](.github/workflows/scan.yml).

Every run continues where the last one stopped.

## Settings

All settings are in [`config.json`](config.json).

| Key | Meaning |
| --- | --- |
| `countries` | ISO codes in scan order, for example `["DE", "AT", "CH"]` |
| `first_points` | Coordinates `[lat, lon]` in the first country; 600 m around them are scanned before everything else |
| `first_places` | Towns to scan before all others, spelled as in GeoNames |
| `providers` | `mapillary`, `panoramax` |
| `shards`, `minutes_per_shard` | Parallel jobs and their time budget |
| `rescan_after_days` | When a finished cell is due again |
| `max_photo_age_years` | Ignore older photos |
| `max_photos_per_cell` | Upper limit per cell and provider |
| `min_score` | Certainty from which a find is published automatically |
| `review_score` | Certainty from which a find appears in the review list |

Machines look different in other countries. Before adding one, check a small run and train the classifier with local examples.

## Review and train

Add the ID of a wrong machine to [`review/rejected.txt`](review/rejected.txt) and it disappears with the next run. IDs in [`review/confirmed.txt`](review/confirmed.txt) count as verified. Both lists also improve the classifier:

```bash
git clone --depth 1 --branch data https://github.com/seb5594/cigarette-vending-dataset data
pip install -r requirements.txt
python -m vending_scanner train
```

Commit the new `training/classifier.npz` afterwards.

## A machine is missing?

Start **Actions → Check location** with its coordinates, for example `50.10715,8.74667`. The result contains every photo that looks at this spot with the detected boxes and scores. Photos marked `not scanned` were skipped by the photo selection. If no photo shows the machine, take some with the Mapillary app.

## Accuracy

Six-fold cross-validation with `min_score` 0.7, each photo tested by a classifier that had not seen it:

| Test photos | Result |
| --- | --- |
| 45 close-ups of cigarette machines | 43 found |
| The same machines pasted into street scenes at 6 % of the image width | 43 of 45 found |
| 112 ordinary street photos | 0 false alarms |
| 140 other machines, mailboxes, chargers and lockers | 1 false alarm |

This is a small test set made of Panoramax photos. Real drive-by photos are harder, and across millions of photos even a rare mistake adds up. Check the first results before relying on them.

## Why not Google Street View?

Google's terms forbid bulk downloads, storing the pictures and running object detection on them. Mapillary and Panoramax publish under open licenses.

## License

Code: [MIT](LICENSE). Data and photos: see [DATA_LICENSE.md](DATA_LICENSE.md).
