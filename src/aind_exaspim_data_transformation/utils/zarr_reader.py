"""Reader for OME-Zarr 0.5 (Zarr v3) image tiles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, cast

import dask.array as da
import numpy as np
import tensorstore as ts

from aind_exaspim_data_transformation.utils.io_utils import (
    MissingDatasetError,
    iter_blocks_from,
    iter_superchunks_from,
)

# Accepted axis layouts. Leading non-spatial axes must have size 1.
SUPPORTED_AXES = (["c", "z", "y", "x"], ["t", "c", "z", "y", "x"])

# Conversion factors from OME-NGFF space units to micrometers.
_UNIT_TO_UM: Dict[Optional[str], float] = {
    None: 1.0,
    "micrometer": 1.0,
    "nanometer": 1e-3,
    "millimeter": 1e3,
    "centimeter": 1e4,
    "meter": 1e6,
}


class _ChannelView:
    """
    Array-like 3D (Z, Y, X) view of a 4D or 5D TensorStore.

    Leading non-spatial axes (``c`` or ``t, c``) are indexed at 0.
    Exposes ``shape``, ``dtype``, ``ndim`` and NumPy-returning
    ``__getitem__`` so it can back ``dask.array.from_array`` and the
    shared block iterators.
    """

    def __init__(self, store: ts.TensorStore):
        self._store = store
        self._lead: Tuple[int, ...] = (0,) * (store.rank - 3)
        self.shape: Tuple[int, ...] = tuple(int(s) for s in store.shape[-3:])
        self.dtype = np.dtype(store.dtype.numpy_dtype)
        self.ndim = 3

    def __getitem__(self, key: Any) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        return np.asarray(self._store[self._lead + key].read().result())


class OmeZarrV3Reader:
    """
    Reader for single-channel OME-Zarr 0.5 (Zarr v3) tiles.

    The store must hold a ``multiscales`` image with axes ``c, z, y, x``
    or ``t, c, z, y, x`` whose non-spatial axes have size 1. All public
    methods return 3D (Z, Y, X)
    data so the reader is interchangeable with
    :class:`~aind_exaspim_data_transformation.utils.io_utils.ImarisReader`.

    Parameters
    ----------
    filepath : str
        Path to the ``.ome.zarr`` / ``.zarr`` directory.

    Raises
    ------
    ValueError
        If the store is not Zarr v3, has no ``multiscales`` metadata,
        has unexpected axes, or uses unsupported units.

    Examples
    --------
    >>> with OmeZarrV3Reader("tile_000000_ch_488.ome.zarr") as reader:
    ...     voxel_size, unit = reader.get_voxel_size()
    ...     block = reader.read_block((slice(0, 64),) * 3)
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._root = Path(filepath)
        self._multiscale = _load_multiscale(self._root)
        self._datasets: List[Dict[str, Any]] = self._multiscale["datasets"]
        self._views: Optional[Dict[str, _ChannelView]] = {}
        self._unit_factors = _axis_unit_factors(self._multiscale["axes"])

    def __enter__(self) -> "OmeZarrV3Reader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "open" if self._views is not None else "closed"
        return f"OmeZarrV3Reader({self.filepath!r}, {status})"

    def level_data_path(self, level: int) -> str:
        """
        Return the array path of a resolution level within the store.

        Parameters
        ----------
        level : int
            Resolution level index (0 = full resolution).

        Returns
        -------
        str
            Relative array path from the ``multiscales`` datasets.

        Raises
        ------
        MissingDatasetError
            If ``level`` is outside the available levels.
        """
        if not 0 <= level < len(self._datasets):
            raise MissingDatasetError(
                f"Resolution level {level} not found in {self.filepath}"
            )
        return str(self._datasets[level]["path"])

    # -------------------------------------------------------------------------
    # Data access
    # -------------------------------------------------------------------------

    def as_dask_array(
        self, data_path: Optional[str] = None, chunks: Any = "native"
    ) -> da.Array:
        """
        Return a level as a lazy Dask array of shape (Z, Y, X).

        Parameters
        ----------
        data_path : Optional[str]
            Level array path. Defaults to level 0.
        chunks : Any
            ``"native"`` for the stored read-chunk shape, otherwise any
            chunk specification accepted by ``dask.array.from_array``.

        Returns
        -------
        da.Array
            Dask array backed by TensorStore reads.
        """
        if chunks == "native":
            chunks = self.get_chunks(data_path)
        # name=False skips content tokenization of the TensorStore handle.
        return da.from_array(self._view(data_path), chunks=chunks, name=False)

    def as_array(self, data_path: Optional[str] = None) -> np.ndarray:
        """
        Load a full level into memory as (Z, Y, X).

        Parameters
        ----------
        data_path : Optional[str]
            Level array path. Defaults to level 0.

        Returns
        -------
        np.ndarray
            The level data.
        """
        return self._view(data_path)[...]

    def read_block(
        self, slices: Tuple[slice, ...], data_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Read a (Z, Y, X) region.

        Parameters
        ----------
        slices : Tuple[slice, ...]
            Region to read in (Z, Y, X).
        data_path : Optional[str]
            Level array path. Defaults to level 0.

        Returns
        -------
        np.ndarray
            The requested region.
        """
        return self._view(data_path)[tuple(slices)]

    def iter_superchunks(
        self,
        superchunk_shape: Tuple[int, int, int],
        yield_shape: Tuple[int, int, int],
        data_path: Optional[str] = None,
    ) -> Iterator[Tuple[Tuple[slice, ...], np.ndarray]]:
        """
        Read superchunks and yield smaller blocks.

        See :func:`~aind_exaspim_data_transformation.utils.io_utils.
        iter_superchunks_from` for details.

        Parameters
        ----------
        superchunk_shape : Tuple[int, int, int]
            Shape read at once (Z, Y, X).
        yield_shape : Tuple[int, int, int]
            Shape of each yielded block (Z, Y, X).
        data_path : Optional[str]
            Level array path. Defaults to level 0.

        Returns
        -------
        Iterator[Tuple[Tuple[slice, ...], np.ndarray]]
            Global slices and block data.
        """
        return iter_superchunks_from(
            self._view(data_path), superchunk_shape, yield_shape
        )

    def iter_blocks(
        self,
        block_shape: Tuple[int, int, int],
        data_path: Optional[str] = None,
    ) -> Iterator[Tuple[Tuple[slice, ...], np.ndarray]]:
        """
        Read a level one block at a time.

        Parameters
        ----------
        block_shape : Tuple[int, int, int]
            Shape of each block (Z, Y, X).
        data_path : Optional[str]
            Level array path. Defaults to level 0.

        Returns
        -------
        Iterator[Tuple[Tuple[slice, ...], np.ndarray]]
            Block slices and block data.
        """
        return iter_blocks_from(self._view(data_path), block_shape)

    def get_dask_pyramid(
        self,
        num_levels: int,
        timepoint: int = 0,
        channel: int = 0,
        chunks: Any = "native",
    ) -> List[da.Array]:
        """
        Return the first ``num_levels`` levels as Dask arrays.

        Parameters
        ----------
        num_levels : int
            Number of levels to return.
        timepoint : int
            Must be 0; accepted for API compatibility.
        channel : int
            Must be 0; accepted for API compatibility.
        chunks : Any
            ``"native"``, a (Z, Y, X) tuple (clamped per level), or any
            ``dask.array.from_array`` chunk specification.

        Returns
        -------
        List[da.Array]
            One array per level, finest first.

        Raises
        ------
        ValueError
            If ``timepoint`` or ``channel`` is not 0.
        MissingDatasetError
            If a requested level does not exist.
        """
        if timepoint != 0 or channel != 0:
            raise ValueError(
                "OME-Zarr tiles hold a single timepoint and channel"
            )
        pyramid: List[da.Array] = []
        for lvl in range(num_levels):
            path = self.level_data_path(lvl)
            lvl_chunks = chunks
            if isinstance(chunks, tuple):
                lvl_chunks = tuple(
                    min(c, s) for c, s in zip(chunks, self.get_shape(path))
                )
            pyramid.append(self.as_dask_array(path, chunks=lvl_chunks))
        return pyramid

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    @property
    def n_levels(self) -> int:
        """Number of resolution levels in the store."""
        return len(self._datasets)

    def get_shape(self, data_path: Optional[str] = None) -> Tuple[int, ...]:
        """Return the (Z, Y, X) shape of a level (default level 0)."""
        return self._view(data_path).shape

    def get_metadata_shape(self) -> Tuple[int, int, int]:
        """Return the (Z, Y, X) shape of level 0."""
        return cast(Tuple[int, int, int], self.get_shape())

    def get_true_shape_for_level(self, level: int) -> Tuple[int, int, int]:
        """
        Return the (Z, Y, X) shape of a level.

        Zarr arrays carry no padding, so this is the stored shape.

        Parameters
        ----------
        level : int
            Resolution level index.

        Returns
        -------
        Tuple[int, int, int]
            Level shape.
        """
        return cast(
            Tuple[int, int, int],
            self.get_shape(self.level_data_path(level)),
        )

    def get_chunks(self, data_path: Optional[str] = None) -> Tuple[int, ...]:
        """Return the (Z, Y, X) read-chunk shape of a level."""
        store = self._view(data_path)._store
        read_chunk = store.chunk_layout.read_chunk.shape
        return tuple(int(c) for c in read_chunk[-3:])

    def get_dtype(self, data_path: Optional[str] = None) -> np.dtype:
        """Return the dtype of a level (default level 0)."""
        return self._view(data_path).dtype

    def get_voxel_size(self) -> Tuple[List[float], bytes]:
        """
        Return the level-0 voxel size in micrometers.

        Returns
        -------
        voxel_size : List[float]
            Voxel size as [Z, Y, X] in micrometers.
        unit : bytes
            Always ``b"um"``, matching ``ImarisReader``.
        """
        scale, _ = self._level0_transform()
        return scale, b"um"

    def get_origin(self) -> List[float]:
        """
        Return the level-0 translation as [Z, Y, X] in micrometers.

        Returns
        -------
        List[float]
            Origin, or zeros when no translation is declared.
        """
        _, translation = self._level0_transform()
        return translation

    def get_extent(self) -> List[float]:
        """Return the maximum physical bound as [Z, Y, X] in micrometers."""
        scale, origin = self._level0_transform()
        shape = self.get_metadata_shape()
        return [o + s * n for o, s, n in zip(origin, scale, shape)]

    # -------------------------------------------------------------------------
    # Resource management
    # -------------------------------------------------------------------------

    def close(self) -> None:
        """Release open TensorStore handles."""
        self._views = None

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _view(self, data_path: Optional[str]) -> _ChannelView:
        """Open (and cache) the channel-0 view of a level."""
        if self._views is None:
            raise RuntimeError("OME-Zarr reader is closed")
        if data_path is None:
            data_path = self.level_data_path(0)
        if data_path not in self._views:
            self._views[data_path] = self._open_level(data_path)
        return self._views[data_path]

    def _open_level(self, data_path: str) -> _ChannelView:
        """Open a level array and validate its non-spatial axes."""
        level_dir = self._root / data_path
        if not (level_dir / "zarr.json").is_file():
            raise MissingDatasetError(f"Array not found: {level_dir}")
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(level_dir)},
            },
            open=True,
            read=True,
        ).result()
        n_lead = len(self._multiscale["axes"]) - 3
        if store.rank != n_lead + 3 or any(
            int(s) != 1 for s in store.shape[:n_lead]
        ):
            expected = ", ".join(["1"] * n_lead + ["Z", "Y", "X"])
            raise ValueError(
                f"Expected a ({expected}) array at {level_dir}, "
                f"got shape {tuple(store.shape)}"
            )
        return _ChannelView(store)

    def _level0_transform(self) -> Tuple[List[float], List[float]]:
        """Return level-0 (scale, translation) in µm for Z, Y, X."""
        ndim = len(self._multiscale["axes"])
        ds_scale, ds_trans = _parse_transforms(
            self._datasets[0].get("coordinateTransformations", []), ndim
        )
        ms_scale, ms_trans = _parse_transforms(
            self._multiscale.get("coordinateTransformations", []), ndim
        )
        # world = ms_scale * (ds_scale * index + ds_trans) + ms_trans
        scale = [m * d for m, d in zip(ms_scale, ds_scale)]
        trans = [m * d + t for m, d, t in zip(ms_scale, ds_trans, ms_trans)]
        factors = self._unit_factors
        return (
            [float(v * f) for v, f in zip(scale[-3:], factors)],
            [float(v * f) for v, f in zip(trans[-3:], factors)],
        )


def is_zarr_v3_store(path: Path) -> bool:
    """
    Return whether ``path`` is a directory holding a Zarr v3 root.

    Parameters
    ----------
    path : Path
        Candidate store directory.

    Returns
    -------
    bool
        True if ``path/zarr.json`` exists and declares ``zarr_format: 3``.
    """
    zarr_json = Path(path) / "zarr.json"
    if not zarr_json.is_file():
        return False
    try:
        meta = json.loads(zarr_json.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(meta, dict) and meta.get("zarr_format") == 3


def _load_multiscale(root: Path) -> Dict[str, Any]:
    """Read and validate the first ``multiscales`` entry of a store."""
    if not is_zarr_v3_store(root):
        raise ValueError(f"{root} is not a Zarr v3 store")
    meta = json.loads((root / "zarr.json").read_text())
    attrs = meta.get("attributes", {})
    # OME-Zarr 0.5 nests metadata under "ome"; tolerate it at top level.
    ome = attrs.get("ome", attrs)
    multiscales = ome.get("multiscales")
    if not multiscales:
        raise ValueError(f"No OME 'multiscales' metadata in {root}")
    multiscale = multiscales[0]
    axes = [str(a.get("name", "")).lower() for a in multiscale["axes"]]
    if axes not in SUPPORTED_AXES:
        raise ValueError(
            f"Expected axes in {list(SUPPORTED_AXES)} in {root}, got {axes}"
        )
    if not multiscale.get("datasets"):
        raise ValueError(f"No multiscale datasets declared in {root}")
    return multiscale


def _axis_unit_factors(axes: List[Dict[str, Any]]) -> List[float]:
    """Return µm conversion factors for the Z, Y, X axes."""
    factors = []
    for axis in axes[-3:]:
        unit = axis.get("unit")
        if unit not in _UNIT_TO_UM:
            raise ValueError(f"Unsupported spatial unit: {unit!r}")
        factors.append(_UNIT_TO_UM[unit])
    return factors


def _parse_transforms(
    transforms: List[Dict[str, Any]], ndim: int
) -> Tuple[List[float], List[float]]:
    """Return ``ndim``-D (scale, translation), defaulting to identity."""
    scale = [1.0] * ndim
    translation = [0.0] * ndim
    for transform in transforms:
        if transform.get("type") == "scale":
            scale = [float(v) for v in transform["scale"]]
        elif transform.get("type") == "translation":
            translation = [float(v) for v in transform["translation"]]
    return scale, translation
