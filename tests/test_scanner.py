"""Check the scan logic without network access or model downloads."""

import json
import math
import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

from vending_scanner.geo import Cell, distance_m, move
from vending_scanner.locate import Sighting, locate
from vending_scanner.places import Place, parse_places, scan_order
from vending_scanner.providers import Photo, ProviderError, create_providers, mapillary, panoramax
from vending_scanner.publish import run_publish
from vending_scanner.selection import select_photos
from vending_scanner.store import Dataset, read_progress, write_progress
from vending_scanner.views import View, split_views

MACHINE = (50.11, 8.68)
NOW = datetime.now(UTC)


def sighting(photo_id="a", east=0.0, north=-10.0, **changes):
    """Create a sighting whose camera stands at an offset from MACHINE and looks at it."""
    lat, lon = move(MACHINE, east, north)
    values = {
        "provider": "test", "photo_id": photo_id, "lat": lat, "lon": lon,
        "bearing": math.degrees(math.atan2(-east, -north)) % 360,
        "distance": math.hypot(east, north), "score": 0.9,
        "captured_at": "2026-05-01T12:00:00+00:00", "author": "someone", "license": "CC-BY-SA-4.0",
        "page_url": "https://example.org", "preview": f"{photo_id}.jpg", "box": (0.3, 0.3, 0.7, 0.7),
    }
    return Sighting(**{**values, **changes})


def photo(photo_id="a", **changes):
    values = {
        "provider": "test", "id": photo_id, "lat": 50.11, "lon": 8.68, "heading": 90.0,
        "horizontal_fov": 90.0, "is_panorama": False, "captured_at": NOW, "author": "someone",
        "license": "CC-BY-SA-4.0", "page_url": "", "download_url": "",
    }
    return Photo(**{**values, **changes})


class GeometryTests(unittest.TestCase):
    def test_cell_contains_its_coordinate(self):
        west, south, east, north = Cell.at(*MACHINE).bbox
        self.assertTrue(south <= MACHINE[0] <= north and west <= MACHINE[1] <= east)

    def test_bearing_and_distance_of_a_box(self):
        view = View(Image.new("RGB", (1000, 800)), heading=350, fov=90)
        self.assertAlmostEqual(view.bearing((450, 0, 550, 100)), 350)
        self.assertAlmostEqual(view.bearing((950, 0, 1050, 100)), 35)
        self.assertAlmostEqual(view.distance((0, 0, 50, 95)), 5)

    def test_panorama_views_point_in_their_direction(self):
        panorama = Image.new("RGB", (400, 200))
        panorama.paste((255, 0, 0), (290, 0, 310, 200))  # 90 degrees right of the center.
        views = list(split_views(photo(is_panorama=True, heading=10.0), panorama))
        red = [view.heading for view in views if view.image.getpixel((384, 384)) == (255, 0, 0)]
        self.assertEqual(red, [100.0])

    def test_two_viewpoints_correct_a_wrong_distance(self):
        seen = [sighting("a", 0, -15, distance=25), sighting("b", -15, 0, distance=25)]
        self.assertLess(distance_m(locate(seen), MACHINE), 4)
        self.assertGreater(distance_m(locate(seen[:1]), MACHINE), 9)


class SelectionTests(unittest.TestCase):
    def test_keeps_newest_photo_per_viewpoint(self):
        photos = [
            photo("old", captured_at=NOW - timedelta(days=90)), photo("new"),
            photo("other direction", heading=270.0), photo("elsewhere", lat=50.111),
            photo("outdated", lat=50.112, captured_at=NOW - timedelta(days=4000)),
        ]
        kept = {item.id for item in select_photos(photos, 8, 10)}
        self.assertEqual(kept, {"new", "other direction", "elsewhere"})

    def test_limit_is_spread_over_street_sections(self):
        drive = [photo(f"drive {n}", lat=50.11 + n * 0.00012) for n in range(5)]
        older = photo("side street", lat=50.113, captured_at=NOW - timedelta(days=900))
        kept = {item.id for item in select_photos([*drive, older], 8, 4)}
        self.assertIn("side street", kept)
        self.assertEqual(len(kept), 4)

    def test_scan_order_prefers_large_and_chosen_places(self):
        city, village = Place("City", 50, 8, 100_000), Place("Village", 51, 9, 0)
        self.assertEqual(next(scan_order([village, city], [])), Cell.at(50, 8))
        self.assertEqual(next(scan_order([village, city], ["Village"])), Cell.at(51, 9))
        self.assertEqual(next(scan_order([city], ["City"], [[52, 10]])), Cell.at(52, 10))
        cells = list(scan_order([city, city], []))
        self.assertEqual(len(cells), len(set(cells)))

    def test_parse_places_ignores_other_features(self):
        row = ["1", "Town", "Town", "", "50", "8", "P", "PPL", "DE", *[""] * 5, "500", *[""] * 4]
        lake = [*row[:6], "H", *row[7:]]
        places = parse_places("\t".join(row) + "\n" + "\t".join(lake) + "\n")
        self.assertEqual(places, [Place("Town", 50, 8, 500)])


class ProviderTests(unittest.TestCase):
    ITEM = {
        "id": "1", "captured_at": 1_760_000_000_000, "is_pano": False, "width": 4000, "height": 3000,
        "creator": {"username": "mapper", "id": "2"}, "camera_parameters": [0.5, 0, 0],
        "geometry": {"type": "Point", "coordinates": [8.0, 50.0]},
        "computed_geometry": {"type": "Point", "coordinates": [8.1, 50.1]},
        "compass_angle": 10, "computed_compass_angle": 20, "thumb_2048_url": "https://example.org/1.jpg",
    }

    def test_mapillary_record(self):
        result = mapillary.parse_photo(self.ITEM)
        self.assertEqual((result.lat, result.lon, result.heading), (50.1, 8.1, 20))
        self.assertAlmostEqual(result.horizontal_fov, 90)
        self.assertIsNone(mapillary.parse_photo({"id": "1"}))

    def test_mapillary_splits_dense_areas(self):
        provider = mapillary.Mapillary("token")
        answers = [ProviderError("too much data")] + [{"data": [self.ITEM]}] * 4
        with patch.object(provider, "_get_json", side_effect=answers) as request:
            self.assertEqual(len(provider.photos(Cell.at(50, 8))), 1)
        self.assertEqual(request.call_count, 5)

    def test_panoramax_record(self):
        result = panoramax.parse_photo({
            "id": "x", "geometry": {"coordinates": [8, 50]},
            "assets": {"sd": {"href": "https://example.org/x.jpg"}},
            "providers": [{"name": "mapper", "roles": ["producer"]}],
            "properties": {"datetime": "2026-05-01T12:00:00+00:00", "license": "CC-BY-SA-4.0",
                           "pers:interior_orientation": {"field_of_view": 360}},
        })
        self.assertTrue(result.is_panorama)
        self.assertEqual(result.author, "mapper")

    def test_unreachable_host_is_skipped_after_repeated_failures(self):
        provider = panoramax.Panoramax()
        broken = photo(download_url="https://broken.example/x.jpg")
        with patch.object(provider._session, "get", side_effect=requests.ConnectionError) as request:
            for _ in range(8):
                with self.assertRaises(ProviderError):
                    provider.download(broken)
        self.assertEqual(request.call_count, 5)

    def test_mapillary_needs_a_token(self):
        with patch.dict("os.environ", clear=True):
            with self.assertRaisesRegex(ValueError, "MAPILLARY_TOKEN"):
                create_providers(["mapillary", "panoramax"])
            self.assertEqual(len(create_providers(["panoramax"])), 1)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def machines(self):
        return [item for path in (self.root / "machines").glob("*.json")
                for item in json.loads(path.read_text())]

    def test_second_photo_confirms_a_machine(self):
        dataset = Dataset(self.root)
        dataset.add(sighting("a"))
        dataset.add(sighting("a"))
        self.assertEqual(dataset.write(set(), set(), 0.7), {"candidate": 1})
        dataset = Dataset(self.root)
        dataset.add(sighting("b", 8, -8))
        dataset.add(sighting("c", 200, 200, bearing=None))
        self.assertEqual(dataset.write(set(), set(), 0.7), {"confirmed": 1, "candidate": 1})

    def test_rejected_machines_are_hidden_but_remembered(self):
        dataset = Dataset(self.root)
        dataset.add(sighting("a"))
        dataset.write(set(), set(), 0.7)
        machine_id = self.machines()[0]["id"]
        self.assertEqual(Dataset(self.root).write(set(), {machine_id}, 0.7), {})
        self.assertEqual(Dataset(self.root).write({machine_id}, set(), 0.7), {"confirmed": 1})

    def test_uncertain_finds_wait_for_review(self):
        dataset = Dataset(self.root)
        dataset.add(sighting("a", score=0.4))
        dataset.add(sighting("b", 8, -8, score=0.5))
        self.assertEqual(dataset.write(set(), set(), 0.7), {})
        review = (self.root / "REVIEW.md").read_text()
        self.assertIn("50%", review)
        machine_id = review.split("`")[1]
        self.assertEqual(Dataset(self.root).write({machine_id}, set(), 0.7), {"confirmed": 1})
        self.assertIn("Nothing to review", (self.root / "REVIEW.md").read_text())

    def test_publish_without_results_changes_nothing(self):
        with self.assertRaises(FileNotFoundError):
            run_publish(self.root / "data", self.root / "results", self.root)
        self.assertFalse((self.root / "data").exists())

    def test_publish_merges_shards(self):
        data, results = self.root / "data", self.root / "results"
        write_progress(data / "progress" / "DE.csv", {"1/1": date(2026, 1, 1)})
        for shard, name in enumerate("ab"):
            part = results / str(shard)
            (part / "images").mkdir(parents=True)
            Image.new("RGB", (10, 10)).save(part / "images" / f"{name}.jpg")
            (part / "sightings.jsonl").write_text(json.dumps(sighting(name).as_dict()) + "\n")
            write_progress(part / "progress" / "DE.csv", {f"2/{shard}": date(2026, 2, 1)})
        self.assertEqual(run_publish(data, results, self.root), {"confirmed": 1})
        self.assertEqual(len(read_progress(data / "progress" / "DE.csv")), 3)
        self.assertEqual(len(list((data / "images").glob("*.jpg"))), 2)


if __name__ == "__main__":
    unittest.main()
