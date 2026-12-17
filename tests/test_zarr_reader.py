"""Tests for the OME-Zarr v3 reader and tile reader factory."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import numpy as np
import pytest
import tensorstore as ts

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


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A two-level single-channel OME-Zarr store."""
    path = tmp_path / "tile_000000_ch_488.ome.zarr"
    make_ome_zarr(path)
    return path


class TestOmeZarrV3Reader:
    """Tests for :class:`OmeZarrV3Reader`."""

    def test_metadata(self, store: Path) -> None:
        """Shape, chunks, dtype and physical metadata are reported."""
        with OmeZarrV3Reader(str(store)) as reader:
            assert reader.n_levels == 2
            assert reader.get_shape() == BASE_SHAPE
            assert reader.get_metadata_shape() == BASE_SHAPE
            assert reader.get_true_shape_for_level(1) == (10, 15, 20)
            assert reader.get_chunks() == CHUNKS
            assert reader.get_dtype() == np.uint16
            assert reader.get_voxel_size() == ([2.0, 0.75, 0.75], b"um")
            assert reader.get_origin() == [10.0, 20.0, 30.0]
            assert reader.get_extent() == [50.0, 42.5, 60.0]
            assert reader.level_data_path(1) == "1"
            assert "open" in repr(reader)
        assert "closed" in repr(reader)

    def test_data_access(self, tmp_path: Path) -> None:
        """Block, full, dask and iterator reads match the source data."""
        path = tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path)
        with OmeZarrV3Reader(str(path)) as reader:
            region = (slice(2, 9), slice(0, 17), slice(5, 40))
            np.testing.assert_array_equal(
                reader.read_block(region), expected[region]
            )
            np.testing.assert_array_equal(reader.as_array(), expected)
            dask_arr = reader.as_dask_array()
            assert dask_arr.chunksize == CHUNKS
            np.testing.assert_array_equal(dask_arr.compute(), expected)
            rechunked = reader.as_dask_array(chunks=(10, 10, 10))
            assert rechunked.chunksize == (10, 10, 10)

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

    def test_dask_pyramid(self, tmp_path: Path) -> None:
        """Pyramid levels are returned finest first with clamped chunks."""
        path = tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path)
        with OmeZarrV3Reader(str(path)) as reader:
            pyramid = reader.get_dask_pyramid(2, chunks=(16, 16, 32))
            assert [p.shape for p in pyramid] == [BASE_SHAPE, (10, 15, 20)]
            assert pyramid[1].chunksize == (10, 15, 20)
            np.testing.assert_array_equal(
                pyramid[1].compute(), expected[::2, ::2, ::2]
            )
            native = reader.get_dask_pyramid(1)
            assert native[0].chunksize == CHUNKS

    @pytest.mark.parametrize(
        "unit, factor", [(None, 1.0), ("nanometer", 1e-3), ("millimeter", 1e3)]
    )
    def test_unit_conversion(
        self, tmp_path: Path, unit: Optional[str], factor: float
    ) -> None:
        """Spatial units are converted to micrometers."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, unit=unit)
        with OmeZarrV3Reader(str(path)) as reader:
            voxel_size, _ = reader.get_voxel_size()
            assert voxel_size == pytest.approx(
                [2.0 * factor, 0.75 * factor, 0.75 * factor]
            )
            assert reader.get_origin() == pytest.approx(
                [10.0 * factor, 20.0 * factor, 30.0 * factor]
            )

    def test_multiscale_level_transforms(self, tmp_path: Path) -> None:
        """Multiscale-level transforms compose with dataset transforms."""
        path = tmp_path / "t.ome.zarr"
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
            assert reader.get_voxel_size()[0] == [4.0, 1.5, 1.5]
            assert reader.get_origin() == [21.0, 41.0, 61.0]

    def test_identity_transforms(self, tmp_path: Path) -> None:
        """Missing transforms default to unit scale and zero origin."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        meta = json.loads((path / "zarr.json").read_text())
        ms = meta["attributes"]["ome"]["multiscales"][0]
        ms["datasets"][0].pop("coordinateTransformations")
        (path / "zarr.json").write_text(json.dumps(meta))
        with OmeZarrV3Reader(str(path)) as reader:
            assert reader.get_voxel_size()[0] == [1.0, 1.0, 1.0]
            assert reader.get_origin() == [0.0, 0.0, 0.0]

    def test_rejects_multichannel(self, tmp_path: Path) -> None:
        """Arrays with more than one channel are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, n_channels=2)
        with OmeZarrV3Reader(str(path)) as reader:
            with pytest.raises(ValueError, match=r"Expected a \(1, Z"):
                reader.get_shape()

    def test_tczyx_store(self, tmp_path: Path) -> None:
        """Stores with t, c, z, y, x axes read as 3D (Z, Y, X)."""
        path = tmp_path / "t.ome.zarr"
        expected = make_ome_zarr(path, axes=["t", "c", "z", "y", "x"])
        with OmeZarrV3Reader(str(path)) as reader:
            assert reader.get_shape() == BASE_SHAPE
            assert reader.get_chunks() == CHUNKS
            assert reader.get_voxel_size() == ([2.0, 0.75, 0.75], b"um")
            assert reader.get_origin() == [10.0, 20.0, 30.0]
            region = (slice(2, 9), slice(0, 17), slice(5, 40))
            np.testing.assert_array_equal(
                reader.read_block(region), expected[region]
            )
            np.testing.assert_array_equal(
                reader.get_dask_pyramid(2)[1].compute(),
                expected[::2, ::2, ::2],
            )

    def test_tczyx_rejects_multichannel(self, tmp_path: Path) -> None:
        """5D arrays with more than one channel are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(
            path, n_levels=1, n_channels=2, axes=["t", "c", "z", "y", "x"]
        )
        with OmeZarrV3Reader(str(path)) as reader:
            with pytest.raises(ValueError, match=r"Expected a \(1, 1, Z"):
                reader.get_shape()

    def test_rejects_rank_mismatch(self, tmp_path: Path) -> None:
        """Arrays whose rank disagrees with the declared axes are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        meta = json.loads((path / "zarr.json").read_text())
        axes = meta["attributes"]["ome"]["multiscales"][0]["axes"]
        axes.insert(0, {"name": "t", "type": "time"})
        (path / "zarr.json").write_text(json.dumps(meta))
        with OmeZarrV3Reader(str(path)) as reader:
            with pytest.raises(ValueError, match="Expected a"):
                reader.get_shape()

    def test_rejects_wrong_axes(self, tmp_path: Path) -> None:
        """Stores whose axes are not (t,) c, z, y, x are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, axes=["t", "z", "y", "x"])
        with pytest.raises(ValueError, match="Expected axes"):
            OmeZarrV3Reader(str(path))

    def test_rejects_unsupported_unit(self, tmp_path: Path) -> None:
        """Unknown spatial units are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1, unit="parsec")
        with pytest.raises(ValueError, match="Unsupported spatial unit"):
            OmeZarrV3Reader(str(path))

    def test_rejects_missing_multiscales(self, tmp_path: Path) -> None:
        """Stores without multiscales metadata are rejected."""
        path = tmp_path / "t.ome.zarr"
        path.mkdir()
        (path / "zarr.json").write_text(
            json.dumps({"zarr_format": 3, "attributes": {"ome": {}}})
        )
        with pytest.raises(ValueError, match="No OME 'multiscales'"):
            OmeZarrV3Reader(str(path))

    def test_rejects_empty_datasets(self, tmp_path: Path) -> None:
        """Multiscales without datasets are rejected."""
        path = tmp_path / "t.ome.zarr"
        make_ome_zarr(path, n_levels=1)
        meta = json.loads((path / "zarr.json").read_text())
        meta["attributes"]["ome"]["multiscales"][0]["datasets"] = []
        (path / "zarr.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="No multiscale datasets"):
            OmeZarrV3Reader(str(path))

    def test_rejects_non_v3_store(self, tmp_path: Path) -> None:
        """Zarr v2 and non-store directories are rejected."""
        path = tmp_path / "t.zarr"
        path.mkdir()
        with pytest.raises(ValueError, match="not a Zarr v3 store"):
            OmeZarrV3Reader(str(path))

    def test_errors(self, store: Path) -> None:
        """Bad levels, timepoints, missing arrays and closed reads raise."""
        reader = OmeZarrV3Reader(str(store))
        with pytest.raises(MissingDatasetError):
            reader.level_data_path(2)
        with pytest.raises(MissingDatasetError):
            reader.get_dask_pyramid(3)
        with pytest.raises(ValueError, match="single timepoint"):
            reader.get_dask_pyramid(1, timepoint=1)
        with pytest.raises(MissingDatasetError, match="Array not found"):
            reader.get_shape("missing")
        reader.close()
        with pytest.raises(RuntimeError, match="closed"):
            reader.get_shape()


class TestIsZarrV3Store:
    """Tests for :func:`is_zarr_v3_store`."""

    def test_detection(self, tmp_path: Path, store: Path) -> None:
        """Only directories with a v3 ``zarr.json`` qualify."""
        assert is_zarr_v3_store(store)
        assert not is_zarr_v3_store(tmp_path / "missing")

        v2 = tmp_path / "v2.zarr"
        v2.mkdir()
        (v2 / "zarr.json").write_text(json.dumps({"zarr_format": 2}))
        assert not is_zarr_v3_store(v2)

        bad = tmp_path / "bad.zarr"
        bad.mkdir()
        (bad / "zarr.json").write_text("{not json")
        assert not is_zarr_v3_store(bad)

        listing = tmp_path / "list.zarr"
        listing.mkdir()
        (listing / "zarr.json").write_text("[]")
        assert not is_zarr_v3_store(listing)


class TestReaderFactory:
    """Tests for format detection, reader opening and tile naming."""

    def test_detect_input_format(self, tmp_path: Path, store: Path) -> None:
        """Imaris suffixes and Zarr v3 stores are recognized."""
        assert detect_input_format("a/tile.ims") == "imaris"
        assert detect_input_format(Path("a/tile.H5")) == "imaris"
        assert detect_input_format(store) == "zarr"
        with pytest.raises(ValueError, match="Unrecognized"):
            detect_input_format(tmp_path / "tile.tif")

    def test_open_tile_reader(self, store: Path) -> None:
        """The matching reader class is returned."""
        with open_tile_reader(store) as reader:
            assert isinstance(reader, OmeZarrV3Reader)
        with open_tile_reader(str(store), input_format="zarr") as reader:
            assert isinstance(reader, OmeZarrV3Reader)

    def test_open_tile_reader_imaris(self, tmp_path: Path) -> None:
        """Imaris paths open an ``ImarisReader``."""
        target = "aind_exaspim_data_transformation.utils.readers.ImarisReader"
        with patch(target) as mock_cls:
            reader = open_tile_reader(tmp_path / "tile.ims")
        mock_cls.assert_called_once_with(str(tmp_path / "tile.ims"))
        assert reader is mock_cls.return_value

    @pytest.mark.parametrize(
        "name, stem",
        [
            ("tile_000000_ch_488.ome.zarr", "tile_000000_ch_488"),
            ("/data/tile_1.zarr", "tile_1"),
            ("tile_1.OME.ZARR", "tile_1"),
            ("/data/tile_1.ims", "tile_1"),
        ],
    )
    def test_tile_stem(self, name: str, stem: str) -> None:
        """Format suffixes, including ``.ome.zarr``, are stripped."""
        assert tile_stem(name) == stem


class TestDiscoverTiles:
    """Tests for :func:`discover_tiles`."""

    def test_imaris_and_h5_fallback(self, tmp_path: Path) -> None:
        """Imaris files are found recursively, ``.h5`` only as a fallback."""
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.ims").touch()
        (tmp_path / "a.ims").touch()
        (tmp_path / "c.h5").touch()
        (tmp_path / "dir.ims").mkdir()
        assert [p.name for p in discover_tiles(tmp_path)] == ["a.ims", "b.ims"]

        h5_only = tmp_path / "h5"
        h5_only.mkdir()
        (h5_only / "z.h5").touch()
        assert [p.name for p in discover_tiles(h5_only, "imaris")] == ["z.h5"]

    def test_zarr(self, tmp_path: Path) -> None:
        """Top-level Zarr v3 stores are found; others are skipped."""
        make_ome_zarr(tmp_path / "tile_b.ome.zarr", n_levels=1)
        make_ome_zarr(tmp_path / "tile_a.zarr", n_levels=1)
        (tmp_path / "plain_dir").mkdir()
        (tmp_path / "not_v3.zarr").mkdir()
        names = [p.name for p in discover_tiles(tmp_path)]
        assert names == ["tile_a.zarr", "tile_b.ome.zarr"]
        assert discover_tiles(tmp_path, "imaris") == []

    def test_auto_prefers_imaris(self, tmp_path: Path) -> None:
        """``auto`` returns Imaris tiles when both formats exist."""
        make_ome_zarr(tmp_path / "tile.ome.zarr", n_levels=1)
        (tmp_path / "tile.ims").touch()
        assert [p.name for p in discover_tiles(tmp_path)] == ["tile.ims"]
        names = [p.name for p in discover_tiles(tmp_path, "zarr")]
        assert names == ["tile.ome.zarr"]

    def test_missing_dir_and_bad_format(self, tmp_path: Path) -> None:
        """A missing directory yields no tiles; bad formats raise."""
        assert discover_tiles(tmp_path / "missing") == []
        with pytest.raises(ValueError, match="Unknown input_format"):
            discover_tiles(tmp_path, "tiff")


def _read_output_level(stack_path: str, level: int) -> np.ndarray:
    """Read one level of a written 5D output store as (Z, Y, X)."""
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": f"{stack_path}/{level}"},
        }
    ).result()
    return store.read().result()[0, 0]


class TestZarrInputConversion:
    """End-to-end conversion of Zarr v3 tiles with the TensorStore paths."""

    @pytest.fixture
    def source(self, tmp_path: Path):
        """A two-level source tile and its level-0 data."""
        path = tmp_path / "tile_000000_ch_488.ome.zarr"
        return path, make_ome_zarr(path)

    def _assert_output(self, out: str, expected: np.ndarray) -> None:
        """Check the stack name and both translated levels."""
        assert Path(out).name == "tile_000000_ch_488.ome.zarr"
        np.testing.assert_array_equal(_read_output_level(out, 0), expected)
        np.testing.assert_array_equal(
            _read_output_level(out, 1), expected[::2, ::2, ::2]
        )

    def test_distributed(self, tmp_path: Path, source) -> None:
        """The shard-distributed writer translates both levels."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        path, expected = source
        out = imaris_to_zarr_distributed(
            imaris_path=str(path),
            output_path=str(tmp_path / "out"),
            chunk_shape=(8, 16, 16),
            shard_shape=(16, 16, 32),
            n_lvls=2,
            translate_pyramid_levels=True,
        )
        self._assert_output(out, expected)

    def test_translate_pyramid(self, tmp_path: Path, source) -> None:
        """The pyramid-translation writer copies every source level."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_translate_pyramid,
        )

        path, expected = source
        out = imaris_to_zarr_translate_pyramid(
            imaris_path=str(path),
            output_path=str(tmp_path / "out"),
            chunk_shape=(8, 16, 16),
            shard_shape=(16, 16, 32),
        )
        self._assert_output(out, expected)
