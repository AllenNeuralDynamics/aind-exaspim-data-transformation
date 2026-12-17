"""Tests for the OME-Zarr v3 reader and tile reader factory."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import tensorstore as ts

from aind_exaspim_data_transformation.imaris_job import ImarisCompressionJob
from aind_exaspim_data_transformation.models import ImarisJobSettings
from aind_exaspim_data_transformation.utils.io_utils import (
    MissingDatasetError,
)
from aind_exaspim_data_transformation.utils.readers import (
    detect_input_format,
    discover_tiles,
    open_tile_reader,
    tile_stem,
)
from aind_exaspim_data_transformation.utils.zarr_reader import (
    OmeZarrV3Reader,
    is_zarr_v3_store,
)

BASE_SHAPE = (20, 30, 40)
CHUNKS = (8, 16, 16)


def _write_array(path: Path, data: np.ndarray, chunks=CHUNKS) -> None:
    """Write a 4D or 5D array as a Zarr v3 array at ``path``."""
    lead = [1] * (data.ndim - len(chunks))
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(path)},
            "metadata": {
                "shape": list(data.shape),
                "data_type": str(data.dtype),
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [*lead, *chunks]},
                },
            },
        },
        create=True,
    ).result()
    store.write(data).result()


def make_ome_zarr(
    root: Path,
    n_levels: int = 2,
    n_channels: int = 1,
    unit: Optional[str] = "micrometer",
    axes: Optional[List[str]] = None,
    scale=(1.0, 2.0, 0.75, 0.75),
    translation=(0.0, 10.0, 20.0, 30.0),
    multiscale_transforms: Optional[List[Dict[str, Any]]] = None,
    nest_under_ome: bool = True,
) -> np.ndarray:
    """Build a small OME-Zarr 0.5 store and return its level-0 data."""
    root.mkdir(parents=True)
    axes = axes or ["c", "z", "y", "x"]
    # Extra leading axes (e.g. "t") get size 1 and identity transforms.
    lead = max(len(axes) - 4, 0)
    scale = (1.0,) * lead + tuple(scale)
    translation = (0.0,) * lead + tuple(translation)
    shape = (1,) * lead + (n_channels, *BASE_SHAPE)
    base = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    n_fixed = lead + 1
    datasets = []
    for lvl in range(n_levels):
        factor = 2**lvl
        _write_array(root / str(lvl), base[..., ::factor, ::factor, ::factor])
        datasets.append(
            {
                "path": str(lvl),
                "coordinateTransformations": [
                    {
                        "type": "scale",
                        "scale": list(scale[:n_fixed])
                        + [s * factor for s in scale[n_fixed:]],
                    },
                    {"type": "translation", "translation": list(translation)},
                ],
            }
        )
    axis_types = {"c": "channel", "t": "time"}
    multiscale: Dict[str, Any] = {
        "axes": [
            {"name": name, "type": axis_types.get(name, "space")}
            for name in axes
        ],
        "datasets": datasets,
    }
    for axis in multiscale["axes"][-3:]:
        if unit is not None:
            axis["unit"] = unit
    if multiscale_transforms is not None:
        multiscale["coordinateTransformations"] = multiscale_transforms
    ome = {"version": "0.5", "multiscales": [multiscale]}
    attributes = {"ome": ome} if nest_under_ome else ome
    (root / "zarr.json").write_text(
        json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": attributes}
        )
    )
    return base[(0,) * n_fixed]


def _edit_multiscale(path: Path, edit) -> None:
    """Apply ``edit`` to the first multiscale entry of a store's zarr.json."""
    meta = json.loads((path / "zarr.json").read_text())
    edit(meta["attributes"]["ome"]["multiscales"][0])
    (path / "zarr.json").write_text(json.dumps(meta))


class TempDirTestCase(unittest.TestCase):
    """Test case providing a fresh temporary directory as ``tmp_path``."""

    def setUp(self) -> None:
        """Create the temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def make_store(self, name: str = "tile_000000_ch_488.ome.zarr") -> Path:
        """Create a two-level single-channel OME-Zarr store."""
        path = self.tmp_path / name
        make_ome_zarr(path)
        return path


class TestOmeZarrV3Reader(TempDirTestCase):
    """Tests for :class:`OmeZarrV3Reader`."""

    def test_metadata(self) -> None:
        """Shape, chunks, dtype and physical metadata are reported."""
        store = self.make_store()
        with OmeZarrV3Reader(str(store)) as reader:
            self.assertEqual(reader.n_levels, 2)
            self.assertEqual(reader.get_shape(), BASE_SHAPE)
            self.assertEqual(reader.get_metadata_shape(), BASE_SHAPE)
            self.assertEqual(reader.get_true_shape_for_level(1), (10, 15, 20))
            self.assertEqual(reader.get_chunks(), CHUNKS)
            self.assertEqual(reader.get_dtype(), np.uint16)
            self.assertEqual(
                reader.get_voxel_size(), ([2.0, 0.75, 0.75], b"um")
            )
            self.assertEqual(reader.get_origin(), [10.0, 20.0, 30.0])
            self.assertEqual(reader.get_extent(), [50.0, 42.5, 60.0])
            self.assertEqual(reader.level_data_path(1), "1")
            self.assertIn("open", repr(reader))
        self.assertIn("closed", repr(reader))

    def test_data_access(self) -> None:
        """Block, full, dask and iterator reads match the source data."""
        path = self.tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path)
        with OmeZarrV3Reader(str(path)) as reader:
            region = (slice(2, 9), slice(0, 17), slice(5, 40))
            np.testing.assert_array_equal(
                reader.read_block(region), expected[region]
            )
            np.testing.assert_array_equal(reader.as_array(), expected)
            dask_arr = reader.as_dask_array()
            self.assertEqual(dask_arr.chunksize, CHUNKS)
            np.testing.assert_array_equal(dask_arr.compute(), expected)
            rechunked = reader.as_dask_array(chunks=(10, 10, 10))
            self.assertEqual(rechunked.chunksize, (10, 10, 10))

            out = np.zeros_like(expected)
            for slices, block in reader.iter_superchunks(
                (16, 32, 32), (8, 16, 16)
            ):
                out[slices] = block
            np.testing.assert_array_equal(out, expected)

            out = np.zeros_like(expected)
            for slices, block in reader.iter_blocks((7, 11, 13)):
                out[slices] = block
            np.testing.assert_array_equal(out, expected)

    def test_dask_pyramid(self) -> None:
        """Pyramid levels are returned finest first with clamped chunks."""
        path = self.tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path)
        with OmeZarrV3Reader(str(path)) as reader:
            pyramid = reader.get_dask_pyramid(2, chunks=(16, 16, 32))
            self.assertEqual(
                [p.shape for p in pyramid], [BASE_SHAPE, (10, 15, 20)]
            )
            self.assertEqual(pyramid[1].chunksize, (10, 15, 20))
            np.testing.assert_array_equal(
                pyramid[1].compute(), expected[::2, ::2, ::2]
            )
            native = reader.get_dask_pyramid(1)
            self.assertEqual(native[0].chunksize, CHUNKS)

    def test_unit_conversion(self) -> None:
        """Spatial units are converted to micrometers."""
        cases = [(None, 1.0), ("nanometer", 1e-3), ("millimeter", 1e3)]
        for unit, factor in cases:
            with self.subTest(unit=unit):
                path = self.tmp_path / f"{unit}.ome.zarr"
                make_ome_zarr(path, n_levels=1, unit=unit)
                with OmeZarrV3Reader(str(path)) as reader:
                    voxel_size, _ = reader.get_voxel_size()
                    np.testing.assert_allclose(
                        voxel_size, np.array([2.0, 0.75, 0.75]) * factor
                    )
                    np.testing.assert_allclose(
                        reader.get_origin(),
                        np.array([10.0, 20.0, 30.0]) * factor,
                    )

    def test_multiscale_level_transforms(self) -> None:
        """Multiscale-level transforms compose with dataset transforms."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(
            path,
            n_levels=1,
            nest_under_ome=False,
            multiscale_transforms=[
                {"type": "scale", "scale": [1.0, 2.0, 2.0, 2.0]},
                {"type": "translation", "translation": [0.0, 1.0, 1.0, 1.0]},
            ],
        )
        with OmeZarrV3Reader(str(path)) as reader:
            self.assertEqual(reader.get_voxel_size()[0], [4.0, 1.5, 1.5])
            self.assertEqual(reader.get_origin(), [21.0, 41.0, 61.0])

    def test_identity_transforms(self) -> None:
        """Missing transforms default to unit scale and zero origin."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        _edit_multiscale(
            path, lambda ms: ms["datasets"][0].pop("coordinateTransformations")
        )
        with OmeZarrV3Reader(str(path)) as reader:
            self.assertEqual(reader.get_voxel_size()[0], [1.0, 1.0, 1.0])
            self.assertEqual(reader.get_origin(), [0.0, 0.0, 0.0])

    def test_rejects_multichannel(self) -> None:
        """Arrays with more than one channel are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, n_channels=2)
        with OmeZarrV3Reader(str(path)) as reader:
            with self.assertRaisesRegex(ValueError, r"Expected a \(1, Z"):
                reader.get_shape()

    def test_tczyx_store(self) -> None:
        """Stores with t, c, z, y, x axes read as 3D (Z, Y, X)."""
        path = self.tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path, axes=["t", "c", "z", "y", "x"])
        with OmeZarrV3Reader(str(path)) as reader:
            self.assertEqual(reader.get_shape(), BASE_SHAPE)
            self.assertEqual(reader.get_chunks(), CHUNKS)
            self.assertEqual(
                reader.get_voxel_size(), ([2.0, 0.75, 0.75], b"um")
            )
            self.assertEqual(reader.get_origin(), [10.0, 20.0, 30.0])
            region = (slice(2, 9), slice(0, 17), slice(5, 40))
            np.testing.assert_array_equal(
                reader.read_block(region), expected[region]
            )
            np.testing.assert_array_equal(
                reader.get_dask_pyramid(2)[1].compute(),
                expected[::2, ::2, ::2],
            )

    def test_tczyx_rejects_multichannel(self) -> None:
        """5D arrays with more than one channel are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(
            path, n_levels=1, n_channels=2, axes=["t", "c", "z", "y", "x"]
        )
        with OmeZarrV3Reader(str(path)) as reader:
            with self.assertRaisesRegex(ValueError, r"Expected a \(1, 1, Z"):
                reader.get_shape()

    def test_rejects_rank_mismatch(self) -> None:
        """Arrays whose rank disagrees with the declared axes are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        _edit_multiscale(
            path,
            lambda ms: ms["axes"].insert(0, {"name": "t", "type": "time"}),
        )
        with OmeZarrV3Reader(str(path)) as reader:
            with self.assertRaisesRegex(ValueError, "Expected a"):
                reader.get_shape()

    def test_rejects_wrong_axes(self) -> None:
        """Stores whose axes are not (t,) c, z, y, x are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, axes=["t", "z", "y", "x"])
        with self.assertRaisesRegex(ValueError, "Expected axes"):
            OmeZarrV3Reader(str(path))

    def test_rejects_unsupported_unit(self) -> None:
        """Unknown spatial units are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, unit="parsec")
        with self.assertRaisesRegex(ValueError, "Unsupported spatial unit"):
            OmeZarrV3Reader(str(path))

    def test_rejects_missing_multiscales(self) -> None:
        """Stores without multiscales metadata are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        path.mkdir()
        (path / "zarr.json").write_text(
            json.dumps({"zarr_format": 3, "attributes": {"ome": {}}})
        )
        with self.assertRaisesRegex(ValueError, "No OME 'multiscales'"):
            OmeZarrV3Reader(str(path))

    def test_rejects_empty_datasets(self) -> None:
        """Multiscales without datasets are rejected."""
        path = self.tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        _edit_multiscale(path, lambda ms: ms.update(datasets=[]))
        with self.assertRaisesRegex(ValueError, "No multiscale datasets"):
            OmeZarrV3Reader(str(path))

    def test_rejects_non_v3_store(self) -> None:
        """Zarr v2 and non-store directories are rejected."""
        path = self.tmp_path / "t.zarr"
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "not a Zarr v3 store"):
            OmeZarrV3Reader(str(path))

    def test_errors(self) -> None:
        """Bad levels, timepoints, missing arrays and closed reads raise."""
        reader = OmeZarrV3Reader(str(self.make_store()))
        with self.assertRaises(MissingDatasetError):
            reader.level_data_path(2)
        with self.assertRaises(MissingDatasetError):
            reader.get_dask_pyramid(3)
        with self.assertRaisesRegex(ValueError, "single timepoint"):
            reader.get_dask_pyramid(1, timepoint=1)
        with self.assertRaisesRegex(MissingDatasetError, "Array not found"):
            reader.get_shape("missing")
        reader.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            reader.get_shape()


class TestIsZarrV3Store(TempDirTestCase):
    """Tests for :func:`is_zarr_v3_store`."""

    def test_detection(self) -> None:
        """Only directories with a v3 ``zarr.json`` qualify."""
        self.assertTrue(is_zarr_v3_store(self.make_store()))
        self.assertFalse(is_zarr_v3_store(self.tmp_path / "missing"))

        cases = {
            "v2.zarr": json.dumps({"zarr_format": 2}),
            "bad.zarr": "{not json",
            "list.zarr": "[]",
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                path = self.tmp_path / name
                path.mkdir()
                (path / "zarr.json").write_text(content)
                self.assertFalse(is_zarr_v3_store(path))


class TestReaderFactory(TempDirTestCase):
    """Tests for format detection, reader opening and tile naming."""

    def test_detect_input_format(self) -> None:
        """Imaris suffixes and Zarr v3 stores are recognized."""
        self.assertEqual(detect_input_format("a/tile.ims"), "imaris")
        self.assertEqual(detect_input_format(Path("a/tile.H5")), "imaris")
        self.assertEqual(detect_input_format(self.make_store()), "zarr")
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            detect_input_format(self.tmp_path / "tile.tif")

    def test_open_tile_reader(self) -> None:
        """The matching reader class is returned."""
        store = self.make_store()
        with open_tile_reader(store) as reader:
            self.assertIsInstance(reader, OmeZarrV3Reader)
        with open_tile_reader(str(store), input_format="zarr") as reader:
            self.assertIsInstance(reader, OmeZarrV3Reader)

    def test_open_tile_reader_imaris(self) -> None:
        """Imaris paths open an ``ImarisReader``."""
        target = "aind_exaspim_data_transformation.utils.readers.ImarisReader"
        with patch(target) as mock_cls:
            reader = open_tile_reader(self.tmp_path / "tile.ims")
        mock_cls.assert_called_once_with(str(self.tmp_path / "tile.ims"))
        self.assertIs(reader, mock_cls.return_value)

    def test_tile_stem(self) -> None:
        """Format suffixes, including ``.ome.zarr``, are stripped."""
        cases = [
            ("tile_000000_ch_488.ome.zarr", "tile_000000_ch_488"),
            ("/data/tile_1.zarr", "tile_1"),
            ("tile_1.OME.ZARR", "tile_1"),
            ("/data/tile_1.ims", "tile_1"),
        ]
        for name, stem in cases:
            with self.subTest(name=name):
                self.assertEqual(tile_stem(name), stem)


class TestDiscoverTiles(TempDirTestCase):
    """Tests for :func:`discover_tiles`."""

    @staticmethod
    def _names(paths: List[Path]) -> List[str]:
        """Return file names of discovered tiles."""
        return [p.name for p in paths]

    def test_imaris_and_h5_fallback(self) -> None:
        """Imaris files are found recursively, ``.h5`` only as a fallback."""
        (self.tmp_path / "sub").mkdir()
        (self.tmp_path / "sub" / "b.ims").touch()
        (self.tmp_path / "a.ims").touch()
        (self.tmp_path / "c.h5").touch()
        (self.tmp_path / "dir.ims").mkdir()
        self.assertEqual(
            self._names(discover_tiles(self.tmp_path)), ["a.ims", "b.ims"]
        )

        h5_only = self.tmp_path / "h5"
        h5_only.mkdir()
        (h5_only / "z.h5").touch()
        self.assertEqual(
            self._names(discover_tiles(h5_only, "imaris")), ["z.h5"]
        )

    def test_zarr(self) -> None:
        """Top-level Zarr v3 stores are found; others are skipped."""
        make_ome_zarr(self.tmp_path / "tile_b.ome.zarr", n_levels=1)
        make_ome_zarr(self.tmp_path / "tile_a.zarr", n_levels=1)
        (self.tmp_path / "plain_dir").mkdir()
        (self.tmp_path / "not_v3.zarr").mkdir()
        self.assertEqual(
            self._names(discover_tiles(self.tmp_path)),
            ["tile_a.zarr", "tile_b.ome.zarr"],
        )
        self.assertEqual(discover_tiles(self.tmp_path, "imaris"), [])

    def test_auto_prefers_imaris(self) -> None:
        """``auto`` returns Imaris tiles when both formats exist."""
        make_ome_zarr(self.tmp_path / "tile.ome.zarr", n_levels=1)
        (self.tmp_path / "tile.ims").touch()
        self.assertEqual(
            self._names(discover_tiles(self.tmp_path)), ["tile.ims"]
        )
        self.assertEqual(
            self._names(discover_tiles(self.tmp_path, "zarr")),
            ["tile.ome.zarr"],
        )

    def test_missing_dir_and_bad_format(self) -> None:
        """A missing directory yields no tiles; bad formats raise."""
        self.assertEqual(discover_tiles(self.tmp_path / "missing"), [])
        with self.assertRaisesRegex(ValueError, "Unknown input_format"):
            discover_tiles(self.tmp_path, "tiff")


def _read_output_level(stack_path: str, level: int) -> np.ndarray:
    """Read one level of a written 5D output store as (Z, Y, X)."""
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": f"{stack_path}/{level}"},
        }
    ).result()
    return store.read().result()[0, 0]


class TestZarrInputConversion(TempDirTestCase):
    """End-to-end conversion of Zarr v3 tiles with the TensorStore paths."""

    def _source(self) -> Tuple[Path, np.ndarray]:
        """Create a two-level source tile and return it with level-0 data."""
        path = self.tmp_path / "tile_000000_ch_488.ome.zarr"
        return path, make_ome_zarr(path)

    def _assert_output(self, out: str, expected: np.ndarray) -> None:
        """Check the stack name and both translated levels."""
        self.assertEqual(Path(out).name, "tile_000000_ch_488.ome.zarr")
        np.testing.assert_array_equal(_read_output_level(out, 0), expected)
        np.testing.assert_array_equal(
            _read_output_level(out, 1), expected[::2, ::2, ::2]
        )

    def test_distributed(self) -> None:
        """The shard-distributed writer translates both levels."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        path, expected = self._source()
        out = imaris_to_zarr_distributed(
            imaris_path=str(path),
            output_path=str(self.tmp_path / "out"),
            chunk_shape=(8, 16, 16),
            shard_shape=(16, 16, 32),
            n_lvls=2,
            translate_pyramid_levels=True,
        )
        self._assert_output(out, expected)

    def test_translate_pyramid(self) -> None:
        """The pyramid-translation writer copies every source level."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_translate_pyramid,
        )

        path, expected = self._source()
        out = imaris_to_zarr_translate_pyramid(
            imaris_path=str(path),
            output_path=str(self.tmp_path / "out"),
            chunk_shape=(8, 16, 16),
            shard_shape=(16, 16, 32),
        )
        self._assert_output(out, expected)


class TestZarrInputJob(TempDirTestCase):
    """Shard-partitioned :class:`ImarisCompressionJob` runs on Zarr input."""

    TILE = "tile_000000_ch_488.ome.zarr"

    def setUp(self) -> None:
        """Create ``<tmp>/SPIM/<tile>`` and an output directory."""
        super().setUp()
        self.input_dir = self.tmp_path / "SPIM"
        self.expected = make_ome_zarr(self.input_dir / self.TILE)
        self.output_dir = self.tmp_path / "out"

    def _job(
        self, partition: int, n_partitions: int, dask_workers: int = 0
    ) -> ImarisCompressionJob:
        """Build a local shard-mode job over the synthetic tile."""
        return ImarisCompressionJob(
            job_settings=ImarisJobSettings(
                input_source=str(self.input_dir),
                output_directory=str(self.output_dir),
                num_of_partitions=n_partitions,
                partition_to_process=partition,
                input_format="zarr",
                partition_mode="shard",
                chunk_size=[8, 16, 16],
                shard_size=[16, 16, 32],
                downsample_levels=2,
                dask_workers=dask_workers,
            )
        )

    def test_all_partitions_reproduce_source(self) -> None:
        """Running every partition writes both levels exactly."""
        for partition in range(2):
            response = self._job(partition, 2).run_job()
            self.assertEqual(response.status_code, 200)
        out = self.output_dir / self.TILE
        np.testing.assert_array_equal(
            _read_output_level(str(out), 0), self.expected
        )
        np.testing.assert_array_equal(
            _read_output_level(str(out), 1), self.expected[::2, ::2, ::2]
        )
        with OmeZarrV3Reader(str(out)) as reader:
            self.assertEqual(reader.get_origin(), [10.0, 20.0, 30.0])
            self.assertEqual(reader.get_voxel_size()[0], [2.0, 0.75, 0.75])

    def test_partition_without_shards(self) -> None:
        """A partition with no assigned shards writes nothing."""
        with self.assertLogs(level="INFO") as logs:
            self._job(partition=19, n_partitions=20).run_job()
        self.assertTrue(any("no shards assigned" in m for m in logs.output))
        self.assertFalse(self.output_dir.exists())

    def test_unreadable_acquisition_falls_back(self) -> None:
        """A corrupt acquisition.json warns and falls back to the tile."""
        (self.tmp_path / "acquisition.json").write_text("{not json")
        with self.assertLogs(level="WARNING") as logs:
            self._job(1, 2).run_job()
        self.assertTrue(
            any("Could not read acquisition.json" in m for m in logs.output)
        )
        self.assertTrue((self.output_dir / self.TILE / "0").is_dir())

    def test_dask_client_created_and_closed(self) -> None:
        """With ``dask_workers`` > 0 a client is passed on and closed."""
        client, cluster = MagicMock(), MagicMock()
        with (
            patch(
                "dask.distributed.LocalCluster", return_value=cluster
            ) as mock_cluster,
            patch("dask.distributed.Client", return_value=client),
            patch(
                "aind_exaspim_data_transformation.imaris_job."
                "imaris_to_zarr_distributed"
            ) as mock_write,
        ):
            self._job(1, 2, dask_workers=3).run_job()
        mock_cluster.assert_called_once_with(n_workers=3, threads_per_worker=1)
        self.assertIs(mock_write.call_args.kwargs["dask_client"], client)
        client.close.assert_called_once()
        cluster.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
