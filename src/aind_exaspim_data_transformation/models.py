"""Helpful models used in the compression job"""

from enum import Enum
from pathlib import Path
from typing import List, Literal, Optional, Union

from aind_data_transformation.core import BasicJobSettings
from numcodecs import Blosc
from pydantic import Field, model_validator

PathLike = Union[str, Path]


class CompressorName(str, Enum):
    """Enum for compression algorithms a user can select"""

    BLOSC = Blosc.codec_id


class ImarisJobSettings(BasicJobSettings):
    """ImarisCompressionJob settings."""

    input_source: PathLike = Field(
        ...,
        description=("Source of the Imaris stack data."),
    )
    output_directory: PathLike = Field(
        ...,
        description=("Where to write the data to locally."),
    )
    s3_location: Optional[str] = None
    num_of_partitions: int = Field(
        ...,
        description=(
            "This script will generate a list of individual stacks, "
            "and then partition the list into this number of partitions."
        ),
    )
    partition_to_process: int = Field(
        ...,
        description=("Which partition of stacks to process. "),
    )
    compressor_name: Optional[CompressorName] = Field(
        default=CompressorName.BLOSC,
        description="Compressor to use. Set to None to disable compression.",
        title="Compressor Name.",
    )
    # It will be safer if these kwargs fields were objects with known schemas
    compressor_kwargs: dict = Field(
        default={"cname": "zstd", "clevel": 3, "shuffle": "shuffle"},
        description="Arguments to be used for the compressor.",
        title="Compressor Kwargs",
    )
    compress_job_save_kwargs: dict = Field(
        default={"n_jobs": -1},  # -1 to use all available cpu cores.
        description="Arguments for recording save method.",
        title="Compress Job Save Kwargs",
    )
    shard_size: List[int] = Field(
        default=[512, 512, 512],  # Default list with three integers
        description="Shard size in axis, a list of three integers",
        title="Shard Size",
    )
    chunk_size: List[int] = Field(
        default=[128, 256, 256],  # Default list with three integers
        description="Chunk size in axis, a list of three integers",
        title="Chunk Size",
    )
    scale_factor: List[int] = Field(
        default=[2, 2, 2],  # Default list with three integers
        description="Scale factors in axis, a list of three integers",
        title="Scale Factors",
    )
    downsample_levels: int = Field(
        default=9,
        description="The number of levels of the image pyramid",
        title="Downsample Levels",
    )
    downsample_mode: Literal[
        "stride", "median", "mode", "mean", "min", "max"
    ] = Field(
        default="mean",
        description="Downsample mode",
        title="Downsample Mode",
    )
    tensorstore_batch_size: int = Field(
        default=1,
        description="Batch size to execute concurrent tensorstore tasks",
        title="Tensorstore batch size",
    )
    use_tensorstore: bool = Field(
        default=False,
        description=(
            "Use TensorStore-based parallel writer for Zarr v3 with sharding. "
            "Enables horizontal scaling for distributed execution."
        ),
        title="Use TensorStore",
    )
    translate_imaris_pyramid: bool = Field(
        default=True,
        description=(
            "If True, translate existing Imaris pyramid levels to Zarr "
            "instead of re-computing downsampled levels. Faster and uses "
            "less memory. If False, pyramid levels are re-computed using "
            "downsample_mode. Only applies when use_tensorstore=True."
        ),
        title="Translate Imaris Pyramid",
    )
    dask_workers: int = Field(
        default=4,
        description=(
            "Number of Dask workers for distributed processing. "
            "If 0, processing is sequential (no Dask cluster). "
            "If > 0, creates a local Dask cluster with this many workers. "
            "For external Dask clusters (e.g., SLURM), set to 0 and provide "
            "an external client."
        ),
        title="Dask Workers",
    )

    partition_mode: Literal["file", "shard"] = Field(
        default="shard",
        description=(
            "Partitioning granularity. 'file' = legacy round-robin over files. "
            "'shard' = round-robin over (file, shard_index) tuples for sub-file "
            "parallelism (required for multi-worker-per-file)."
        ),
        title="Partition Mode",
    )

    input_format: Literal["auto", "imaris", "zarr"] = Field(
        default="auto",
        description=(
            "Format of the input tiles. 'imaris' = .ims (or .h5) files. "
            "'zarr' = OME-Zarr 0.5 (Zarr v3) stores with CZYX or TCZYX "
            "axes and a single channel/timepoint. 'auto' = use Imaris files "
            "if present, "
            "otherwise Zarr v3 stores. Zarr input is not supported by the "
            "legacy writer (partition_mode='file' with "
            "use_tensorstore=False)."
        ),
        title="Input Format",
    )

    single_tile_upload: bool = Field(
        default=False,
        description=(
            "If True, process only the first tile/file from the dataset. "
            "The selected tile will still be distributed across workers "
            "using the configured partitioning strategy (shard or file mode). "
            "Useful for integration testing and performance validation of "
            "very large datasets (e.g., 6TB tiles) without processing the "
            "entire dataset (e.g., 120TB). The first tile is selected after "
            "deterministic sorting to ensure all workers select the same file."
        ),
        title="Single Tile Upload Mode",
    )

    neuroglancer_json_filename: str = Field(
        default="neuroglancer.json",
        description=(
            "Filename for the generated Neuroglancer state JSON file. "
            "Uploaded to the S3 dataset root alongside other metadata files."
        ),
        title="Neuroglancer JSON Filename",
    )
    neuroglancer_viewer_url: str = Field(
        default="https://neuroglancer-demo.appspot.com",
        description=(
            "Base URL of the Neuroglancer web viewer instance. "
            "Used to construct the clickable viewer link."
        ),
        title="Neuroglancer Viewer URL",
    )

    @model_validator(mode="after")
    def _validate_partition_index(self) -> "ImarisJobSettings":
        """Ensure partition_to_process is within [0, num_of_partitions)."""
        if self.partition_to_process < 0:
            raise ValueError(
                f"partition_to_process must be >= 0, "
                f"got {self.partition_to_process}"
            )
        if self.partition_to_process >= self.num_of_partitions:
            raise ValueError(
                f"partition_to_process ({self.partition_to_process}) must be "
                f"< num_of_partitions ({self.num_of_partitions})"
            )
        return self

    @model_validator(mode="after")
    def _validate_input_format(self) -> "ImarisJobSettings":
        """Reject Zarr input for the legacy (zarr-python v2) writer."""
        uses_legacy_writer = (
            self.partition_mode == "file" and not self.use_tensorstore
        )
        if self.input_format == "zarr" and uses_legacy_writer:
            raise ValueError(
                "input_format='zarr' requires partition_mode='shard' or "
                "use_tensorstore=True"
            )
        return self
