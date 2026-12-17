"""Input tile format detection and reader construction."""

from __future__ import annotations

from pathlib import Path
from typing import (
    Any,
    Iterator,
    List,
    Literal,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import dask.array as da
import numpy as np

from aind_exaspim_data_transformation.utils.io_utils import ImarisReader
from aind_exaspim_data_transformation.utils.zarr_reader import (
    OmeZarrV3Reader,
    is_zarr_v3_store,
)

InputFormat = Literal["imaris", "zarr"]

IMARIS_SUFFIXES: Tuple[str, ...] = (".ims", ".h5")
# Longest first so ".ome.zarr" is stripped whole by ``tile_stem``.
ZARR_SUFFIXES: Tuple[str, ...] = (".ome.zarr", ".zarr")


class TileReader(Protocol):
    """Read-only 3D (Z, Y, X) tile interface shared by all readers."""

    filepath: str

    def __enter__(self) -> "TileReader": ...  # noqa: D105

    def __exit__(self, exc_type, exc_val, exc_tb) -> None: ...  # noqa: D105

    @property
    def n_levels(self) -> int:
        """Number of resolution levels."""
        ...

    def level_data_path(self, level: int) -> str:
        """Return the reader-specific data path of a level."""
        ...

    def as_dask_array(
        self, data_path: Any = ..., chunks: Any = ...
    ) -> da.Array:
        """Return a level as a Dask array."""
        ...

    def as_array(self, data_path: Any = ...) -> np.ndarray:
        """Load a level into memory."""
        ...

    def read_block(
        self, slices: Tuple[slice, ...], data_path: Any = ...
    ) -> np.ndarray:
        """Read a region of a level."""
        ...

    def iter_superchunks(
        self,
        superchunk_shape: Tuple[int, int, int],
        yield_shape: Tuple[int, int, int],
        data_path: Any = ...,
    ) -> Iterator[Tuple[Tuple[slice, ...], np.ndarray]]:
        """Yield blocks read through larger superchunks."""
        ...

    def get_dask_pyramid(
        self,
        num_levels: int,
        timepoint: int = ...,
        channel: int = ...,
        chunks: Any = ...,
    ) -> List[da.Array]:
        """Return several levels as Dask arrays."""
        ...

    def get_shape(self, data_path: Any = ...) -> Tuple[int, ...]:
        """Return the stored shape of a level."""
        ...

    def get_metadata_shape(self) -> Tuple[int, int, int]:
        """Return the true level-0 shape."""
        ...

    def get_true_shape_for_level(self, level: int) -> Tuple[int, int, int]:
        """Return the true shape of a level."""
        ...

    def get_chunks(self, data_path: Any = ...) -> Tuple[int, ...]:
        """Return the native chunk shape of a level."""
        ...

    def get_dtype(self, data_path: Any = ...) -> np.dtype:
        """Return the dtype of a level."""
        ...

    def get_voxel_size(self) -> Tuple[List[float], bytes]:
        """Return the voxel size and unit."""
        ...

    def get_origin(self) -> List[float]:
        """Return the physical origin."""
        ...

    def close(self) -> None:
        """Release resources."""
        ...


def detect_input_format(path: Union[str, Path]) -> InputFormat:
    """
    Detect whether ``path`` is an Imaris file or a Zarr v3 store.

    Parameters
    ----------
    path : Union[str, Path]
        Tile path.

    Returns
    -------
    InputFormat
        ``"imaris"`` for ``.ims``/``.h5`` files, ``"zarr"`` for
        directories containing a Zarr v3 ``zarr.json``.

    Raises
    ------
    ValueError
        If the format cannot be determined.
    """
    path = Path(path)
    if path.suffix.lower() in IMARIS_SUFFIXES:
        return "imaris"
    if is_zarr_v3_store(path):
        return "zarr"
    raise ValueError(f"Unrecognized tile input format: {path}")


def open_tile_reader(
    path: Union[str, Path], input_format: Optional[InputFormat] = None
) -> TileReader:
    """
    Open the reader matching a tile's format.

    Parameters
    ----------
    path : Union[str, Path]
        Tile path.
    input_format : Optional[InputFormat]
        Force a format. If None, the format is detected from ``path``.

    Returns
    -------
    TileReader
        An open ``ImarisReader`` or ``OmeZarrV3Reader``.
    """
    fmt = input_format or detect_input_format(path)
    if fmt == "zarr":
        return OmeZarrV3Reader(str(path))
    return ImarisReader(str(path))


def tile_stem(file_name: str) -> str:
    """
    Return a tile name without its input format suffix.

    Unlike ``Path.stem`` this strips the full ``.ome.zarr`` suffix.

    Parameters
    ----------
    file_name : str
        Tile file or directory name, e.g. ``tile_000000_ch_488.ome.zarr``.

    Returns
    -------
    str
        The name without suffix, e.g. ``tile_000000_ch_488``.
    """
    name = Path(file_name).name
    for suffix in ZARR_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def _discover_imaris(root: Path) -> List[Path]:
    """Find Imaris files recursively, falling back to ``.h5``."""
    for suffix in IMARIS_SUFFIXES:
        found = [p for p in root.glob(f"**/*{suffix}") if p.is_file()]
        if found:
            return found
    return []


def _discover_zarr(root: Path) -> List[Path]:
    """Find top-level Zarr v3 stores without descending into them."""
    return [
        p
        for p in root.iterdir()
        if p.name.lower().endswith(ZARR_SUFFIXES) and is_zarr_v3_store(p)
    ]


def discover_tiles(
    input_source: Union[str, Path], input_format: str = "auto"
) -> List[Path]:
    """
    List the input tiles of a dataset in deterministic order.

    Parameters
    ----------
    input_source : Union[str, Path]
        Directory holding the tiles.
    input_format : str
        ``"imaris"``, ``"zarr"`` or ``"auto"``. ``"auto"`` returns
        Imaris tiles when any exist, otherwise Zarr v3 stores.

    Returns
    -------
    List[Path]
        Tile paths sorted by their string form.

    Raises
    ------
    ValueError
        If ``input_format`` is not recognized.
    """
    root = Path(input_source)
    if input_format not in ("auto", "imaris", "zarr"):
        raise ValueError(f"Unknown input_format: {input_format!r}")
    if not root.is_dir():
        return []

    tiles: List[Path] = []
    if input_format in ("auto", "imaris"):
        tiles = _discover_imaris(root)
    if input_format == "zarr" or (input_format == "auto" and not tiles):
        tiles = _discover_zarr(root)
    return sorted(tiles, key=str)
