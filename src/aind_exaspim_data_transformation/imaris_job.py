"""Module to handle zeiss data compression"""

import json
import logging
import multiprocessing
import os
import sys
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional, Tuple, cast
from urllib.parse import urlparse

from aind_data_transformation.core import GenericEtl, JobResponse, get_parser
from botocore.exceptions import BotoCoreError, ClientError
from packaging import version

from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
    enumerate_shard_indices,
    imaris_to_zarr_distributed,
    imaris_to_zarr_parallel,
    imaris_to_zarr_translate_pyramid,
    imaris_to_zarr_writer,
)
from aind_exaspim_data_transformation.models import (
    CompressorName,
    ImarisJobSettings,
)
from aind_exaspim_data_transformation.neuroglancer_state import (
    build_neuroglancer_state,
    compute_contrast_limits_by_channel,
    generate_neuroglancer_url,
    parse_tiles_from_acquisition,
)
from aind_exaspim_data_transformation.utils import utils
from aind_exaspim_data_transformation.utils.readers import (
    detect_input_format,
    discover_tiles,
    open_tile_reader,
    tile_stem,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "DEBUG"))

# Metadata files that live at the dataset root (one level above the tile
# folder) and are mirrored to the S3 dataset root by worker 0. The boolean
# marks files whose absence from S3 leaves the uploaded dataset unusable, and
# whose upload failure therefore aborts the job rather than being logged.
_ROOT_METADATA_FILES: Tuple[Tuple[str, bool], ...] = (
    ("acquisition.json", True),
    ("instrument.json", False),
)


class ImarisCompressionJob(GenericEtl[ImarisJobSettings]):
    """Job to handle compressing and uploading Imaris data."""

    @staticmethod
    def partition_list(
        lst: List[Any], num_of_partitions: int
    ) -> List[List[Any]]:
        """Partitions a list"""
        accumulated_list = []
        for _ in range(num_of_partitions):
            accumulated_list.append([])
        for list_item_index, list_item in enumerate(lst):
            a_index = list_item_index % num_of_partitions
            accumulated_list[a_index].append(list_item)
        return accumulated_list

    def _get_partitioned_list_of_stack_paths(self) -> List[List[Path]]:
        """
        Scans through the input source and partitions a list of stack
        paths that it finds there. Looks for Imaris (.ims/.h5) files or
        Zarr v3 stores according to ``input_format``.
        """
        all_stack_paths = discover_tiles(
            self.job_settings.input_source, self.job_settings.input_format
        )
        logging.info(f"Found {len(all_stack_paths)} tiles to process")

        # Filter to single tile if requested
        if self.job_settings.single_tile_upload and all_stack_paths:
            logging.info(
                "Single tile upload mode enabled (file partition mode): "
                "selecting first tile '%s'",
                all_stack_paths[0].name,
            )
            all_stack_paths = all_stack_paths[:1]

        return self.partition_list(
            all_stack_paths, self.job_settings.num_of_partitions
        )

    def _get_sorted_stack_paths(self) -> List[Path]:
        """Return a deterministically sorted list of stack paths."""
        all_stack_paths = discover_tiles(
            self.job_settings.input_source, self.job_settings.input_format
        )

        # Filter to single tile if requested
        if self.job_settings.single_tile_upload and all_stack_paths:
            logging.info(
                "Single tile upload mode enabled: selecting first tile '%s'",
                all_stack_paths[0].name,
            )
            all_stack_paths = all_stack_paths[:1]

        return all_stack_paths

    @staticmethod
    def _get_voxel_resolution(acquisition_path: Path) -> List[float]:
        """
        Get the voxel resolution from an acquisition.json file.

        This method is kept for backward compatibility with datasets that
        have acquisition.json. For Imaris files, voxel size can be extracted
        directly from the file metadata.
        """

        if not acquisition_path.is_file():
            raise FileNotFoundError(
                f"acquisition.json file not found at: {acquisition_path}"
            )

        acquisition_config = utils.read_json_as_dict(acquisition_path)

        schema_version = acquisition_config.get("schema_version")
        logging.info(f"Schema version: {schema_version}")

        schema_version_str = schema_version or "0.0.0"

        if version.parse(schema_version_str) >= version.parse("2.0.0"):
            return ImarisCompressionJob._get_voxel_resolution_schema_2(
                acquisition_config
            )

        # Grabbing a tile with metadata from acquisition - we assume all
        # dataset was acquired with the same resolution
        tile_coord_transforms = acquisition_config["tiles"][0][
            "coordinate_transformations"
        ]

        scale_transform = [
            x["scale"] for x in tile_coord_transforms if x["type"] == "scale"
        ][0]

        x = float(scale_transform[0])
        y = float(scale_transform[1])
        z = float(scale_transform[2])

        return [z, y, x]

    @staticmethod
    def _get_voxel_size_from_imaris(imaris_path: Path) -> List[float]:
        """
        Extract voxel size directly from a tile's own metadata.

        Works for both Imaris files and Zarr v3 stores.

        Parameters
        ----------
        imaris_path : Path
            Path to the tile

        Returns
        -------
        List[float]
            Voxel size in [Z, Y, X] order in micrometers
        """
        with open_tile_reader(str(imaris_path)) as reader:
            voxel_size, unit = reader.get_voxel_size()
            unit_display = unit.decode() if isinstance(unit, bytes) else unit
            logging.info(
                "Extracted voxel size from %s: %s %s",
                imaris_path.name,
                voxel_size,
                unit_display,
            )
            return voxel_size

    @staticmethod
    def _get_voxel_resolution_schema_2(
        acquisition_config: Dict,
    ) -> List[float]:
        """Get the voxel resolution from an acquisition.json file
        for aind-data-schema==2.0.0"""

        # Grabbing a tile with metadata from acquisition - we assume all
        # dataset was acquired with the same resolution
        try:
            data_stream = acquisition_config.get("data_streams", [])[0]
            configuration = data_stream.get("configurations", [])[0]
            image = configuration.get("images", [])[0]
            image_to_acquisition_transform = image[
                "image_to_acquisition_transform"
            ]
        except (IndexError, AttributeError, KeyError) as e:
            raise ValueError(
                "acquisition_config structure is invalid or missing "
                "required fields"
            ) from e

        scale_transform = [
            x["scale"]
            for x in image_to_acquisition_transform
            if x["object_type"] == "Scale"
        ][0]

        x = float(scale_transform[0])
        y = float(scale_transform[1])
        z = float(scale_transform[2])

        return [z, y, x]

    @staticmethod
    def _get_tile_voxel_resolution_from_acquisition(
        acquisition_path: Path,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """
        Get the per-tile voxel resolution from an ``acquisition.json`` file.

        Tiles in an acquisition can be acquired at different resolutions
        (e.g. one channel imaged at higher Z-step than another). This
        method matches the requested tile by ``file_name`` and returns the
        scale transform declared for that specific tile, so each channel's
        ``zarr.json`` can carry its own ``coordinateTransformations``.

        The acquisition.json schema stores ``scale`` in ``[X, Y, Z]``
        order; this method returns ``[Z, Y, X]`` to match the convention
        used by the writer pipeline.

        Parameters
        ----------
        acquisition_path : Path
            Path to the ``acquisition.json`` file.
        tile_filename : str
            Basename of the Imaris file to look up (e.g.
            ``"tile_000000_ch_561.ims"``).

        Returns
        -------
        List[float] or None
            Voxel size as ``[Z, Y, X]`` in micrometres, or ``None`` if the
            file does not exist, the tile is not found in the manifest, or
            no scale transform is present for that tile. Callers are
            expected to fall back to the dataset-level resolution or to
            the Imaris file metadata in that case.
        """
        if not acquisition_path.is_file():
            return None

        try:
            acquisition_config = utils.read_json_as_dict(acquisition_path)
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning(
                "Could not parse acquisition.json for tile voxel "
                "resolution: %s",
                exc,
            )
            return None

        schema_version_str = (
            acquisition_config.get("schema_version") or "0.0.0"
        )

        if version.parse(schema_version_str) >= version.parse("2.0.0"):
            return ImarisCompressionJob._get_tile_voxel_resolution_schema_2(
                acquisition_config, tile_filename
            )

        return ImarisCompressionJob._get_tile_voxel_resolution_schema_1(
            acquisition_config, tile_filename
        )

    @staticmethod
    def _get_tile_voxel_resolution_schema_1(
        acquisition_config: Dict,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """Look up a per-tile scale transform in schema v1 ``tiles``."""
        for tile in acquisition_config.get("tiles", []):
            if tile.get("file_name") != tile_filename:
                continue

            for transform in tile.get("coordinate_transformations", []):
                if transform.get("type") != "scale":
                    continue

                scale = transform.get("scale", [])
                if len(scale) != 3:
                    logging.warning(
                        "Unexpected scale length %d for tile %s; "
                        "expected 3 (X, Y, Z).",
                        len(scale),
                        tile_filename,
                    )
                    return None

                # acquisition.json: scale = [X, Y, Z]
                x = float(scale[0])
                y = float(scale[1])
                z = float(scale[2])
                voxel_size_zyx = [z, y, x]
                logging.info(
                    "Tile %s: acquisition.json voxel resolution ZYX (µm)"
                    " = %s",
                    tile_filename,
                    voxel_size_zyx,
                )
                return voxel_size_zyx

            logging.warning(
                "Tile '%s' has no scale transform in acquisition.json; "
                "falling back to dataset-level resolution.",
                tile_filename,
            )
            return None

        logging.warning(
            "Tile '%s' not found in acquisition.json tiles list; "
            "falling back to dataset-level resolution.",
            tile_filename,
        )
        return None

    @staticmethod
    def _get_tile_voxel_resolution_schema_2(
        acquisition_config: Dict,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """Look up a per-tile scale transform in schema v2 ``data_streams``."""
        for stream in acquisition_config.get("data_streams", []):
            for config in stream.get("configurations", []):
                for image in config.get("images", []):
                    if image.get("file_name") != tile_filename:
                        continue

                    transforms = image.get(
                        "image_to_acquisition_transform", []
                    )
                    for transform in transforms:
                        if transform.get("object_type") != "Scale":
                            continue

                        scale = transform.get("scale", [])
                        if len(scale) != 3:
                            logging.warning(
                                "Unexpected scale length %d for tile %s; "
                                "expected 3 (X, Y, Z).",
                                len(scale),
                                tile_filename,
                            )
                            return None

                        # acquisition.json: scale = [X, Y, Z]
                        x = float(scale[0])
                        y = float(scale[1])
                        z = float(scale[2])
                        voxel_size_zyx = [z, y, x]
                        logging.info(
                            "Tile %s: acquisition.json voxel resolution "
                            "ZYX (µm) = %s",
                            tile_filename,
                            voxel_size_zyx,
                        )
                        return voxel_size_zyx

                    logging.warning(
                        "Tile '%s' has no Scale transform in "
                        "acquisition.json (schema v2); falling back to "
                        "dataset-level resolution.",
                        tile_filename,
                    )
                    return None

        logging.warning(
            "Tile '%s' not found in acquisition.json data_streams "
            "(schema v2); falling back to dataset-level resolution.",
            tile_filename,
        )
        return None

    @staticmethod
    def _get_tile_translation_from_acquisition(
        acquisition_path: Path,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """
        Get the physical world-space translation for a specific tile from
        acquisition.json.

        Handles both schema v1 (``tiles`` array, ``translation``
        coordinate transform) and schema v2 (``data_streams`` array,
        ``Translation`` entry in ``image_to_acquisition_transform``).
        Tile positions are matched by ``file_name`` in both cases.

        Falling back to the Imaris ``ExtMin`` values is a last resort:
        on some exaSPIM datasets the ``ExtMin0``/``ExtMin1`` stage
        coordinates are transposed relative to the array's X/Y axes, which
        silently mis-tiles the mosaic. acquisition.json is authoritative.

        The acquisition.json schema stores tile positions in **millimetres**
        (X, Y, Z order); this method converts them to **micrometres** in
        **Z, Y, X** order so the result can be passed directly to
        ``write_ome_ngff_metadata`` as the ``origin`` parameter.

        .. note::
            The mm → µm conversion factor assumes the snapshot of
            aind-data-schema seen in production (schema_version 1.x).
            Verify against a known tile by comparing the returned value to
            expected neuroglancer world coordinates before relying on this
            in production.

        Parameters
        ----------
        acquisition_path : Path
            Path to the ``acquisition.json`` file.
        tile_filename : str
            Basename of the Imaris file to look up (e.g.
            ``"tile_000000_ch_561.ims"``).

        Returns
        -------
        List[float] or None
            Translation as ``[Z, Y, X]`` in micrometres, or ``None`` if the
            file does not exist, the tile is not found in the manifest, or no
            translation transform is present for that tile.
        """
        if not acquisition_path.is_file():
            return None

        try:
            acquisition_config = utils.read_json_as_dict(acquisition_path)
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning(
                "Could not parse acquisition.json for tile translation: %s",
                exc,
            )
            return None

        schema_version_str = (
            acquisition_config.get("schema_version") or "0.0.0"
        )

        if version.parse(schema_version_str) >= version.parse("2.0.0"):
            return ImarisCompressionJob._get_tile_translation_schema_2(
                acquisition_config, tile_filename
            )

        return ImarisCompressionJob._get_tile_translation_schema_1(
            acquisition_config, tile_filename
        )

    @staticmethod
    def _translation_mm_to_zyx_um(
        raw: List, tile_filename: str
    ) -> Optional[List[float]]:
        """Convert an ``[X, Y, Z]`` mm translation to ``[Z, Y, X]`` µm.

        Parameters
        ----------
        raw : list
            Translation as ``[X, Y, Z]`` in millimetres.
        tile_filename : str
            Basename of the tile, used for logging.

        Returns
        -------
        List[float] or None
            Translation as ``[Z, Y, X]`` in micrometres, or ``None`` if
            ``raw`` does not have exactly three components.
        """
        # acquisition.json stores tile positions in mm; convert to µm.
        # NOTE: verify this factor against a real acquisition before
        # deploying to a new instrument or schema version.
        _MM_TO_UM = 1000.0

        if len(raw) != 3:
            logging.warning(
                "Unexpected translation length %d for tile %s; "
                "expected 3 (X, Y, Z).",
                len(raw),
                tile_filename,
            )
            return None

        # acquisition.json: translation = [X, Y, Z] in mm
        x_mm = float(raw[0])
        y_mm = float(raw[1])
        z_mm = float(raw[2])

        translation_zyx_um = [
            z_mm * _MM_TO_UM,
            y_mm * _MM_TO_UM,
            x_mm * _MM_TO_UM,
        ]
        logging.info(
            "Tile %s: acquisition.json translation ZYX (µm) = %s",
            tile_filename,
            translation_zyx_um,
        )
        return translation_zyx_um

    @staticmethod
    def _get_tile_translation_schema_1(
        acquisition_config: Dict,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """Look up a per-tile translation in schema v1 ``tiles``."""
        for tile in acquisition_config.get("tiles", []):
            if tile.get("file_name") != tile_filename:
                continue

            for transform in tile.get("coordinate_transformations", []):
                if transform.get("type") != "translation":
                    continue

                return ImarisCompressionJob._translation_mm_to_zyx_um(
                    transform.get("translation", []), tile_filename
                )

        logging.warning(
            "Tile '%s' not found in acquisition.json or has no translation "
            "transform; falling back to Imaris ExtMin values.",
            tile_filename,
        )
        return None

    @staticmethod
    def _get_tile_translation_schema_2(
        acquisition_config: Dict,
        tile_filename: str,
    ) -> Optional[List[float]]:
        """Look up a per-tile translation in schema v2 ``data_streams``."""
        for stream in acquisition_config.get("data_streams", []):
            for config in stream.get("configurations", []):
                for image in config.get("images", []):
                    if image.get("file_name") != tile_filename:
                        continue

                    transforms = image.get(
                        "image_to_acquisition_transform", []
                    )
                    for transform in transforms:
                        if transform.get("object_type") != "Translation":
                            continue

                        return ImarisCompressionJob._translation_mm_to_zyx_um(
                            transform.get("translation", []),
                            tile_filename,
                        )

                    logging.warning(
                        "Tile '%s' has no Translation transform in "
                        "acquisition.json (schema v2); falling back to "
                        "Imaris ExtMin values.",
                        tile_filename,
                    )
                    return None

        logging.warning(
            "Tile '%s' not found in acquisition.json data_streams "
            "(schema v2); falling back to Imaris ExtMin values.",
            tile_filename,
        )
        return None

    def _get_compressor(self) -> Optional[Dict]:
        """
        Utility method to construct a compressor class.
        Returns
        -------
        Blosc | None
          An instantiated Blosc compressor. Return None if not set in configs.

        """
        if self.job_settings.compressor_name == CompressorName.BLOSC:
            return self.job_settings.compressor_kwargs
        else:
            return None

    def _write_stacks(self, stacks_to_process: List) -> None:
        """
        Write a list of Imaris stacks to OME-Zarr format.

        Parameters
        ----------
        stacks_to_process : List
            List of Path objects pointing to Imaris files

        Returns
        -------
        None

        """

        if not len(stacks_to_process):
            logging.info("No stacks to process!")
            return

        compressor = self._get_compressor()

        input_source_path = Path(self.job_settings.input_source)
        chunk_shape: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.chunk_size)
        )
        shard_shape: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.shard_size)
        )
        scale_factor: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.scale_factor)
        )

        # Try to get a dataset-level voxel resolution from acquisition.json
        # if it exists. This is used only as a fallback when a tile is not
        # listed in the acquisition manifest or has no per-tile scale
        # transform. Per-tile resolution is preferred and resolved inside
        # the loop below so multi-channel datasets with different
        # resolutions get distinct ``zarr.json`` scale transforms.
        # acquisition.json lives one level above the input_source (exaSPIM) folder
        acquisition_path = input_source_path.parent.joinpath(
            "acquisition.json"
        )

        dataset_voxel_size_zyx: Optional[List[float]] = None
        if acquisition_path.exists():
            try:
                dataset_voxel_size_zyx = self._get_voxel_resolution(
                    acquisition_path=acquisition_path
                )
                logging.info(
                    "Dataset-level voxel size from acquisition.json: %s",
                    dataset_voxel_size_zyx,
                )
            except Exception as e:
                logging.warning(
                    f"Could not read acquisition.json: {e}. "
                    "Will extract voxel size from individual Imaris files."
                )

        # Output path for VAST
        output_path = Path(self.job_settings.output_directory)
        bucket_name = None

        # If s3_location is provided, we define the bucket name
        # and parse the output path to the prefix
        if self.job_settings.s3_location:
            parsed = urlparse(self.job_settings.s3_location)
            bucket_name = parsed.netloc
            output_path = Path(parsed.path.lstrip("/"))

        # Converting Imaris files to Multiscale OMEZarr
        for stack in stacks_to_process:
            logging.info(f"Converting {stack}")
            stack_name = tile_stem(stack.name)
            self._check_output_not_input(
                stack, output_path, stack_name, bucket_name
            )

            # Resolve voxel size per stack so each channel/tile can carry
            # its own scale transform in the written zarr.json.
            # Priority: per-tile acquisition lookup → dataset-level
            # acquisition value → Imaris file metadata.
            voxel_size_zyx = self._get_tile_voxel_resolution_from_acquisition(
                acquisition_path, stack.name
            )
            if voxel_size_zyx is None:
                voxel_size_zyx = dataset_voxel_size_zyx
            if voxel_size_zyx is None:
                voxel_size_zyx = self._get_voxel_size_from_imaris(stack)

            # Look up this tile's world-space position from acquisition.json.
            # Returns ZYX in µm, or None (fall back to Imaris ExtMin values).
            tile_origin = self._get_tile_translation_from_acquisition(
                acquisition_path, stack.name
            )
            msg = (
                f"Voxel resolution ZYX {voxel_size_zyx} for {stack} "
                f"with name {stack_name} - output: {output_path} "
                f"with bucket name: {bucket_name}"
            )
            logging.info(msg)

            if self.job_settings.use_tensorstore:
                # Use TensorStore-based distributed writer (Zarr v3 with sharding)
                # Each worker independently reads and writes one shard at a time
                if self.job_settings.translate_imaris_pyramid:
                    # Translate existing Imaris pyramid levels (faster)
                    logging.info(
                        "Using TensorStore pyramid translator "
                        "(translating existing Imaris pyramids)"
                    )
                    imaris_to_zarr_translate_pyramid(
                        imaris_path=str(stack),
                        output_path=str(output_path),
                        voxel_size=voxel_size_zyx,
                        chunk_shape=chunk_shape,
                        shard_shape=shard_shape,
                        n_lvls=self.job_settings.downsample_levels,
                        channel_name=stack_name,
                        stack_name=f"{stack_name}.ome.zarr",
                        bucket_name=bucket_name,
                        max_concurrent_writes=(
                            self.job_settings.tensorstore_batch_size
                        ),
                        origin=tile_origin,
                    )
                else:
                    # Use distributed worker-centric processing
                    # Each worker reads one shard from Imaris and writes it
                    dask_client = None
                    dask_cluster = None

                    if self.job_settings.dask_workers > 0:
                        try:
                            from dask.distributed import Client, LocalCluster

                            logging.info(
                                f"Creating Dask cluster with "
                                f"{self.job_settings.dask_workers} workers"
                            )
                            dask_cluster = LocalCluster(
                                n_workers=self.job_settings.dask_workers,
                                threads_per_worker=1,
                            )
                            dask_client = Client(dask_cluster)
                            logging.info(
                                f"Dask dashboard: {dask_client.dashboard_link}"
                            )
                        except ImportError:
                            logging.warning(
                                "dask.distributed not available, "
                                "falling back to sequential processing"
                            )

                    logging.info(
                        "Using distributed worker-centric writer "
                        f"(shard-per-worker, workers={self.job_settings.dask_workers})"
                    )

                    try:
                        imaris_to_zarr_distributed(
                            imaris_path=str(stack),
                            output_path=str(output_path),
                            voxel_size=voxel_size_zyx,
                            chunk_shape=chunk_shape,
                            shard_shape=shard_shape,
                            n_lvls=self.job_settings.downsample_levels,
                            scale_factor=scale_factor,
                            downsample_mode=self.job_settings.downsample_mode,
                            channel_name=stack_name,
                            stack_name=f"{stack_name}.ome.zarr",
                            bucket_name=bucket_name,
                            dask_client=dask_client,
                            origin=tile_origin,
                        )
                    finally:
                        # Clean up Dask resources
                        if dask_client is not None:
                            dask_client.close()
                        if dask_cluster is not None:
                            dask_cluster.close()
            else:
                # The legacy writer only reads Imaris files.
                if detect_input_format(str(stack)) != "imaris":
                    raise ValueError(
                        f"{stack} is not an Imaris file; set "
                        "use_tensorstore=True or partition_mode='shard'"
                    )
                # Use standard dask-based writer
                imaris_to_zarr_writer(
                    imaris_path=str(stack),
                    output_path=str(output_path),
                    voxel_size=voxel_size_zyx,
                    chunk_size=self.job_settings.chunk_size,
                    scale_factor=self.job_settings.scale_factor,
                    n_lvls=self.job_settings.downsample_levels,
                    channel_name=stack_name,
                    stack_name=f"{stack_name}.ome.zarr",
                    compressor_kwargs=compressor,
                    bucket_name=bucket_name,
                )

    @staticmethod
    def _get_dataset_root_s3(s3_location: str) -> str:
        """Strip the modality subfolder from an S3 location URI.

        The pipeline passes ``s3_location`` as
        ``s3://{bucket}/{dataset_name}/{modality}`` (e.g. ``…/SPIM``).
        Metadata files must be written to the dataset root, one level up.

        Parameters
        ----------
        s3_location : str
            Full S3 URI that may include a trailing modality segment.

        Returns
        -------
        str
            S3 URI pointing to the dataset root (modality segment removed).
        """
        parsed = urlparse(s3_location)
        dataset_root_path = str(Path(parsed.path.rstrip("/")).parent)
        return f"s3://{parsed.netloc}{dataset_root_path}"

    def _generate_neuroglancer_state(self):
        """Generate and upload a Neuroglancer JSON state file to S3.

        Parses ``acquisition.json`` to extract tile layout and voxel sizes,
        groups tiles by channel (wavelength), builds a neuroglancer state
        pointing to the ``zarr3://`` sources on S3, and uploads the result
        to the dataset root.

        Only runs when ``s3_location`` is configured.  Errors are logged
        but do **not** abort the compression pipeline.
        """
        import boto3

        if self.job_settings.s3_location is None:
            logging.info(
                "No s3_location configured — skipping neuroglancer "
                "state generation."
            )
            return

        input_source_path = Path(self.job_settings.input_source)
        acquisition_path = input_source_path.parent.joinpath(
            "acquisition.json"
        )

        if not acquisition_path.is_file():
            logging.warning(
                "acquisition.json not found at %s — cannot generate "
                "neuroglancer state.",
                acquisition_path,
            )
            return

        try:
            acquisition_config = utils.read_json_as_dict(acquisition_path)
            tiles_by_channel, voxel_sizes_um = parse_tiles_from_acquisition(
                acquisition_config
            )

            if not tiles_by_channel:
                logging.warning(
                    "No tiles found in acquisition.json — skipping "
                    "neuroglancer state generation."
                )
                return

            # Resolve the S3 destination + self-referential viewer URL
            # first so it can be embedded as the first key of the state.
            s3_dataset_root = self._get_dataset_root_s3(
                self.job_settings.s3_location
            )
            parsed = urlparse(s3_dataset_root)
            bucket = parsed.netloc
            key = (
                parsed.path.lstrip("/").rstrip("/")
                + "/"
                + self.job_settings.neuroglancer_json_filename
            )
            s3_json_uri = f"s3://{bucket}/{key}"
            viewer_url = generate_neuroglancer_url(
                s3_json_uri=s3_json_uri,
                viewer_url=self.job_settings.neuroglancer_viewer_url,
            )

            # Sample the Imaris tiles to derive per-channel contrast limits.
            contrast_limits_by_channel = compute_contrast_limits_by_channel(
                tiles_by_channel=tiles_by_channel,
                input_source_dir=str(input_source_path),
            )

            state = build_neuroglancer_state(
                tiles_by_channel=tiles_by_channel,
                voxel_sizes_um=voxel_sizes_um,
                s3_modality_path=self.job_settings.s3_location,
                contrast_limits_by_channel=contrast_limits_by_channel,
                ng_link=viewer_url,
            )

            s3_client = boto3.client("s3")
            state_json = json.dumps(state, indent=2)
            s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=state_json.encode("utf-8"),
                ContentType="application/json",
            )

            logging.info(
                "Neuroglancer state uploaded to %s", s3_json_uri
            )
            logging.info("Neuroglancer viewer URL: %s", viewer_url)

        except (
            OSError,
            ValueError,
            RuntimeError,
            ClientError,
            BotoCoreError,
        ) as exc:
            logging.error(
                "NEUROGLANCER STATE GENERATION FAILED — continuing with "
                "compression. Error: %s",
                exc,
                exc_info=True,
            )

    def _upload_metadata_files(self) -> None:
        """Mirror dataset-root metadata files to the S3 dataset root.

        Copies ``acquisition.json`` and, when present, ``instrument.json``
        from the local dataset root to the S3 dataset root. Uploading these
        from within the job -- rather than relying on a separate transfer
        step -- guarantees that the acquisition published to S3 is the same
        one used to place the tiles, so the geometry described by the
        metadata always matches the geometry baked into the Zarr.

        A file that is simply absent is skipped. A file that is present but
        cannot be uploaded is treated as a failure, and for
        ``acquisition.json`` that failure aborts the job: a dataset on S3
        without an acquisition is not usable, so continuing would only
        produce a broken upload more quietly.

        Raises
        ------
        RuntimeError
            If a required metadata file exists locally but cannot be
            uploaded.
        """
        if self.job_settings.s3_location is None:
            logging.info(
                "No s3_location configured — skipping metadata upload."
            )
            return

        dataset_root = Path(self.job_settings.input_source).parent
        s3_dataset_root = self._get_dataset_root_s3(
            self.job_settings.s3_location
        )

        for filename, required in _ROOT_METADATA_FILES:
            local_path = dataset_root.joinpath(filename)
            s3_uri = f"{s3_dataset_root}/{filename}"

            try:
                utils.upload_file_to_s3(
                    local_path,
                    s3_uri,
                    content_type="application/json",
                )
                logging.info("Uploaded %s to %s", local_path, s3_uri)
            except FileNotFoundError:
                # Absent is not an error: instrument.json is optional, and
                # acquisition.json absence is reported by the neuroglancer
                # step that runs next.
                logging.info(
                    "%s not found at %s — nothing to upload.",
                    filename,
                    local_path,
                )
            except (OSError, ClientError, BotoCoreError) as exc:
                if required:
                    raise RuntimeError(
                        f"Failed to upload required metadata file "
                        f"{local_path} to {s3_uri}"
                    ) from exc

                logging.error(
                    "METADATA UPLOAD FAILED for optional file %s — "
                    "continuing with compression. Error: %s",
                    local_path,
                    exc,
                    exc_info=True,
                )

    def _upload_derivatives_folder(self):
        """
        Uploads the 'derivatives' folder if it exists in the dataset root.
        This is optional and will be skipped if the folder doesn't exist.
        """
        dataset_root = Path(self.job_settings.input_source).parent
        derivatives_path = dataset_root.joinpath("derivatives")

        if not derivatives_path.exists():
            logging.info(
                f"No derivatives folder found at {derivatives_path}, "
                "skipping upload."
            )
            return

        if self.job_settings.s3_location is not None:
            s3_dataset_root = self._get_dataset_root_s3(
                self.job_settings.s3_location
            )
            s3_derivatives_dir = f"{s3_dataset_root}/derivatives"
            logging.info(
                f"Uploading {derivatives_path} to {s3_derivatives_dir}"
            )
            try:
                utils.upload_dir_to_s3(derivatives_path, s3_derivatives_dir)
                logging.info(f"{derivatives_path} uploaded to s3.")
            except (
                OSError,
                ValueError,
                RuntimeError,
                ClientError,
                BotoCoreError,
            ) as exc:
                logging.error(
                    "DERIVATIVES UPLOAD FAILED — continuing with "
                    "compression. Error: %s",
                    exc,
                    exc_info=True,
                )

    @staticmethod
    def _check_output_not_input(
        stack: Path,
        output_path: Path,
        stack_name: str,
        bucket_name: Optional[str],
    ) -> None:
        """
        Refuse to write a local output store over its own input tile.

        Zarr inputs may share the output name (``<stem>.ome.zarr``), and
        the writers recreate the output store, which would destroy the
        input when both resolve to the same directory.

        Parameters
        ----------
        stack : Path
            Input tile path.
        output_path : Path
            Local output directory (ignored when writing to S3).
        stack_name : str
            Output store name without the ``.ome.zarr`` suffix.
        bucket_name : Optional[str]
            S3 bucket, or None for local output.

        Raises
        ------
        ValueError
            If the local output store path equals the input path.
        """
        if bucket_name:
            return
        target = (Path(output_path) / f"{stack_name}.ome.zarr").resolve()
        if target == Path(stack).resolve():
            raise ValueError(
                f"Output store {target} would overwrite input tile {stack}"
            )

    def _build_global_shard_task_list(
        self, stack_paths: List[Path]
    ) -> List[tuple[Path, tuple[int, int, int]]]:
        """Enumerate all (file, shard_index) pairs across all stacks."""

        shard_shape: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.shard_size)
        )
        tasks: List[tuple[Path, tuple[int, int, int]]] = []

        for stack_path in stack_paths:
            with open_tile_reader(str(stack_path)) as reader:
                # Use the authoritative metadata shape (no HDF5 chunk-alignment
                # padding) so shard enumeration is consistent with the zarr
                # store shape declared in imaris_to_zarr_distributed().
                data_shape = cast(
                    Tuple[int, int, int], reader.get_metadata_shape()
                )
            for shard_idx in enumerate_shard_indices(data_shape, shard_shape):
                tasks.append((stack_path, shard_idx))

        return tasks

    def _run_shard_partitioned(self, all_stacks: List[Path]):
        """Process shard-level work across all files for this partition."""

        global_tasks = self._build_global_shard_task_list(all_stacks)
        logging.info(
            "Global shard task list: %s shards across %s files",
            len(global_tasks),
            len(all_stacks),
        )

        partitioned = self.partition_list(
            global_tasks, self.job_settings.num_of_partitions
        )
        my_tasks = partitioned[self.job_settings.partition_to_process]
        if not my_tasks:
            logging.info(
                "Worker %s: no shards assigned",
                self.job_settings.partition_to_process,
            )
            return

        # Read a dataset-level voxel size from acquisition.json once as a
        # fallback. The per-tile lookup happens inside
        # ``_process_file_shards`` so each channel/tile can carry its own
        # scale transform in the written zarr.json.
        # acquisition.json lives one level above the input_source (exaSPIM) folder
        acquisition_path = Path(
            self.job_settings.input_source
        ).parent.joinpath("acquisition.json")
        dataset_voxel_size_zyx: Optional[List[float]] = None
        if acquisition_path.exists():
            try:
                dataset_voxel_size_zyx = self._get_voxel_resolution(
                    acquisition_path=acquisition_path
                )
                logging.info(
                    "Dataset-level voxel size from acquisition.json: %s",
                    dataset_voxel_size_zyx,
                )
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(
                    "Could not read acquisition.json: %s. "
                    "Will extract voxel size from individual Imaris files.",
                    exc,
                )

        # Group tasks by file
        from collections import defaultdict

        tasks_by_file: dict[Path, List[tuple[int, int, int]]] = defaultdict(
            list
        )
        for stack_path, shard_idx in my_tasks:
            tasks_by_file[stack_path].append(shard_idx)

        # Create Dask client once and reuse across all files
        dask_client = None
        dask_cluster = None

        if self.job_settings.dask_workers > 0:
            try:
                from dask.distributed import Client, LocalCluster

                logging.info(
                    "Creating Dask cluster with %s workers",
                    self.job_settings.dask_workers,
                )
                dask_cluster = LocalCluster(
                    n_workers=self.job_settings.dask_workers,
                    threads_per_worker=1,
                )
                dask_client = Client(dask_cluster)
                logging.info("Dask dashboard: %s", dask_client.dashboard_link)
            except ImportError:
                logging.warning(
                    "dask.distributed not available, "
                    "falling back to sequential processing"
                )

        try:
            for stack_path, shard_indices in tasks_by_file.items():
                self._process_file_shards(
                    stack_path=stack_path,
                    shard_indices=shard_indices,
                    dataset_voxel_size_zyx=dataset_voxel_size_zyx,
                    dask_client=dask_client,
                    acquisition_path=acquisition_path,
                )
        finally:
            if dask_client is not None:
                dask_client.close()
            if dask_cluster is not None:
                dask_cluster.close()

    def _process_file_shards(
        self,
        stack_path: Path,
        shard_indices: List[tuple[int, int, int]],
        dataset_voxel_size_zyx: Optional[List[float]] = None,
        dask_client: Optional[Any] = None,
        acquisition_path: Optional[Path] = None,
    ) -> None:
        """Write assigned shards (and pyramid levels) for a single file."""

        if not shard_indices:
            logging.info("No shards for %s", stack_path)
            return

        output_path = Path(self.job_settings.output_directory)
        bucket_name = None

        if self.job_settings.s3_location:
            parsed = urlparse(self.job_settings.s3_location)
            bucket_name = parsed.netloc
            output_path = Path(parsed.path.lstrip("/"))

        # Resolve voxel size per stack so each channel/tile can carry
        # its own scale transform in the written zarr.json.
        # Priority: per-tile acquisition lookup → dataset-level
        # acquisition value → Imaris file metadata.
        voxel_size_zyx: Optional[List[float]] = None
        if acquisition_path is not None:
            voxel_size_zyx = (
                self._get_tile_voxel_resolution_from_acquisition(
                    acquisition_path, stack_path.name
                )
            )
        if voxel_size_zyx is None:
            voxel_size_zyx = dataset_voxel_size_zyx
        if voxel_size_zyx is None:
            voxel_size_zyx = self._get_voxel_size_from_imaris(stack_path)

        chunk_shape: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.chunk_size)
        )
        shard_shape: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.shard_size)
        )
        scale_factor: Tuple[int, int, int] = cast(
            Tuple[int, int, int], tuple(self.job_settings.scale_factor)
        )

        logging.info(
            "Worker %s processing %s shards for %s",
            self.job_settings.partition_to_process,
            len(shard_indices),
            stack_path,
        )

        # Look up this tile's world-space position from acquisition.json.
        # Returns ZYX in µm, or None (fall back to Imaris ExtMin values).
        tile_origin = None
        if acquisition_path is not None:
            tile_origin = self._get_tile_translation_from_acquisition(
                acquisition_path, stack_path.name
            )

        stack_name = tile_stem(stack_path.name)
        self._check_output_not_input(
            stack_path, output_path, stack_name, bucket_name
        )

        imaris_to_zarr_distributed(
            imaris_path=str(stack_path),
            output_path=str(output_path),
            voxel_size=voxel_size_zyx,
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            n_lvls=self.job_settings.downsample_levels,
            scale_factor=scale_factor,
            downsample_mode=self.job_settings.downsample_mode,
            channel_name=stack_name,
            stack_name=f"{stack_name}.ome.zarr",
            bucket_name=bucket_name,
            dask_client=dask_client,
            shard_indices=shard_indices,
            translate_pyramid_levels=True,
            partition_to_process=self.job_settings.partition_to_process,
            num_of_partitions=self.job_settings.num_of_partitions,
            origin=tile_origin,
        )

    def run_job(self):
        """Main entrypoint to run the job."""
        job_start_time = time()

        # Worker 0 handles one-time setup: metadata + derivatives +
        # neuroglancer state
        logging.info(
            "Running partition %s of %s",
            self.job_settings.partition_to_process,
            self.job_settings.num_of_partitions,
        )
        logging.info(
            "partition_to_process type=%s value=%r",
            type(self.job_settings.partition_to_process).__name__,
            self.job_settings.partition_to_process,
        )
        if self.job_settings.partition_to_process == 0:
            self._upload_metadata_files()
            self._generate_neuroglancer_state()
            self._upload_derivatives_folder()

        if self.job_settings.partition_mode == "shard":
            # Shard-level partitioning: each worker processes a subset of
            # (file, shard_index) tuples across all files.
            all_stacks = self._get_sorted_stack_paths()
            logging.info(
                "Using shard-level partitioning (partition %s of %s)",
                self.job_settings.partition_to_process,
                self.job_settings.num_of_partitions,
            )
            self._run_shard_partitioned(all_stacks)
        else:
            # File-level partitioning: each worker processes whole files.
            partitioned_list = self._get_partitioned_list_of_stack_paths()
            stacks_to_process = partitioned_list[
                self.job_settings.partition_to_process
            ]
            self._write_stacks(stacks_to_process=stacks_to_process)

        total_job_duration = time() - job_start_time
        return JobResponse(
            status_code=200,
            message=f"Job finished in {total_job_duration}",
            data=None,
        )


def job_entrypoint(sys_args: list):
    """Main function"""
    multiprocessing.set_start_method("spawn", force=True)

    parser = get_parser()
    cli_args = parser.parse_args(sys_args)
    if cli_args.job_settings is not None:
        job_settings_json = json.loads(cli_args.job_settings)
        job_settings = ImarisJobSettings(**job_settings_json)
    elif cli_args.config_file is not None:
        with open(cli_args.config_file, "r", encoding="utf-8") as f:
            file_contents = json.load(f)
        job_settings = ImarisJobSettings(**file_contents)
    else:
        # Construct settings from env vars or defaults (backwards compatible)
        job_settings = ImarisJobSettings()  # type: ignore[call-arg]
    job = ImarisCompressionJob(job_settings=job_settings)
    job_response = job.run_job()
    logging.info(job_response.model_dump_json())


if __name__ == "__main__":
    job_entrypoint(sys.argv[1:])
