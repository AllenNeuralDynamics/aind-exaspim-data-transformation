"""Tests for the TensorStore-based parallel writer functions."""

import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np


class TestCreateTensorstoreSpec(unittest.TestCase):
    """Test suite for create_tensorstore_spec function."""

    def test_local_spec_without_sharding(self):
        """Test creating a local file spec without sharding."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_tensorstore_spec,
        )

        spec = create_tensorstore_spec(
            path="/tmp/test.zarr",
            shape=(100, 200, 300),
            dtype=np.dtype("uint16"),
            chunk_shape=(64, 64, 64),
            shard_shape=None,
            codec="zstd",
            codec_level=3,
            is_s3=False,
        )

        self.assertEqual(spec["driver"], "zarr3")
        self.assertEqual(spec["kvstore"]["driver"], "file")
        self.assertEqual(spec["kvstore"]["path"], "/tmp/test.zarr")
        self.assertEqual(spec["metadata"]["shape"], [100, 200, 300])
        self.assertEqual(
            spec["metadata"]["chunk_grid"]["configuration"]["chunk_shape"],
            [64, 64, 64],
        )
        self.assertTrue(spec["create"])
        self.assertTrue(spec["delete_existing"])

    def test_local_spec_with_sharding(self):
        """Test creating a local file spec with sharding."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_tensorstore_spec,
        )

        spec = create_tensorstore_spec(
            path="/tmp/test.zarr",
            shape=(100, 200, 300),
            dtype=np.dtype("uint16"),
            chunk_shape=(64, 64, 64),
            shard_shape=(128, 128, 128),
            codec="zstd",
            codec_level=3,
            is_s3=False,
        )

        # With sharding, the outer chunk_shape should be the shard shape
        self.assertEqual(
            spec["metadata"]["chunk_grid"]["configuration"]["chunk_shape"],
            [128, 128, 128],
        )

        # Check for sharding codec
        codecs = spec["metadata"]["codecs"]
        self.assertEqual(len(codecs), 1)
        self.assertEqual(codecs[0]["name"], "sharding_indexed")
        self.assertEqual(
            codecs[0]["configuration"]["chunk_shape"], [64, 64, 64]
        )

    def test_s3_spec(self):
        """Test creating an S3 spec."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_tensorstore_spec,
        )

        spec = create_tensorstore_spec(
            path="s3://my-bucket/path/to/test.zarr",
            shape=(100, 200, 300),
            dtype=np.dtype("uint16"),
            chunk_shape=(64, 64, 64),
            shard_shape=None,
            codec="zstd",
            codec_level=3,
            is_s3=True,
        )

        self.assertEqual(spec["driver"], "zarr3")
        self.assertEqual(spec["kvstore"]["driver"], "s3")
        self.assertEqual(spec["kvstore"]["bucket"], "my-bucket")
        self.assertEqual(spec["kvstore"]["path"], "path/to/test.zarr")


class TestS3Kvstore(unittest.TestCase):
    """Test suite for _s3_kvstore function."""

    def test_valid_s3_url(self):
        """Test parsing a valid S3 URL."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            _s3_kvstore,
        )

        result = _s3_kvstore("s3://my-bucket/some/path")
        self.assertEqual(result["driver"], "s3")
        self.assertEqual(result["bucket"], "my-bucket")
        self.assertEqual(result["path"], "some/path")

    def test_s3_url_no_path(self):
        """Test parsing an S3 URL with no path."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            _s3_kvstore,
        )

        result = _s3_kvstore("s3://my-bucket")
        self.assertEqual(result["bucket"], "my-bucket")
        self.assertEqual(result["path"], "")

    def test_invalid_url(self):
        """Test that invalid URLs raise ValueError."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            _s3_kvstore,
        )

        with self.assertRaises(ValueError):
            _s3_kvstore("/local/path")


class TestIterBlockAlignedSlices(unittest.TestCase):
    """Test suite for iter_block_aligned_slices function."""

    def test_exact_fit(self):
        """Test when shape is exact multiple of block shape."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            iter_block_aligned_slices,
        )

        shape = (100, 100, 100)
        block_shape = (50, 50, 50)

        slices = list(iter_block_aligned_slices(shape, block_shape))

        # Should have 2x2x2 = 8 blocks
        self.assertEqual(len(slices), 8)

        # Check first and last slices
        self.assertEqual(slices[0], (slice(0, 50), slice(0, 50), slice(0, 50)))
        self.assertEqual(
            slices[-1], (slice(50, 100), slice(50, 100), slice(50, 100))
        )

    def test_partial_blocks(self):
        """Test when shape doesn't evenly divide by block shape."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            iter_block_aligned_slices,
        )

        shape = (75, 75, 75)
        block_shape = (50, 50, 50)

        slices = list(iter_block_aligned_slices(shape, block_shape))

        # Should have 2x2x2 = 8 blocks (with partial blocks at edges)
        self.assertEqual(len(slices), 8)

        # Check that last block is clamped to shape
        last_slice = slices[-1]
        self.assertEqual(last_slice[0], slice(50, 75))  # Not slice(50, 100)
        self.assertEqual(last_slice[1], slice(50, 75))
        self.assertEqual(last_slice[2], slice(50, 75))

    def test_single_block(self):
        """Test when entire array fits in one block."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            iter_block_aligned_slices,
        )

        shape = (50, 50, 50)
        block_shape = (100, 100, 100)

        slices = list(iter_block_aligned_slices(shape, block_shape))

        self.assertEqual(len(slices), 1)
        self.assertEqual(slices[0], (slice(0, 50), slice(0, 50), slice(0, 50)))

    def test_covers_entire_array(self):
        """Test that all slices together cover the entire array."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            iter_block_aligned_slices,
        )

        shape = (123, 234, 345)
        block_shape = (64, 64, 64)

        # Create a coverage array
        coverage = np.zeros(shape, dtype=bool)

        for slices in iter_block_aligned_slices(shape, block_shape):
            coverage[slices] = True

        # All elements should be covered
        self.assertTrue(np.all(coverage))


class TestWriteBlockToTensorstore(unittest.TestCase):
    """Test suite for write_block_to_tensorstore function."""

    def test_write_block(self):
        """Test writing a block to TensorStore."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            write_block_to_tensorstore,
        )

        # Create mock store
        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_store.__getitem__.return_value.write.return_value = mock_future

        data = np.random.randint(0, 1000, size=(64, 64, 64), dtype=np.uint16)
        slices = (slice(0, 64), slice(0, 64), slice(0, 64))

        result = write_block_to_tensorstore(mock_store, data, slices)

        mock_store.__getitem__.assert_called_once_with(slices)
        mock_store.__getitem__.return_value.write.assert_called_once()
        self.assertEqual(result, mock_future)


class TestImarisToZarrParallel(unittest.TestCase):
    """Test suite for imaris_to_zarr_parallel function."""

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "_write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_basic_parallel_conversion(
        self,
        mock_path_cls,
        mock_imaris_reader_cls,
        mock_write_zarr_metadata,
        mock_write_metadata,
        mock_ts,
    ):
        """Test basic parallel Imaris to Zarr conversion."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_parallel,
        )

        # Setup mocks
        mock_reader = MagicMock()
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 64, 64)  # Small for testing
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 32, 32)
        mock_reader.n_levels = 1

        # Create mock dask array
        mock_dask_array = MagicMock()
        mock_dask_array.__getitem__ = MagicMock(return_value=MagicMock())
        mock_dask_array.__getitem__.return_value.compute.return_value = (
            np.zeros((64, 64, 64), dtype=np.uint16)
        )
        mock_reader.as_dask_array.return_value = mock_dask_array

        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_path = MagicMock()
        mock_path.stem = "test"
        mock_path.__truediv__ = lambda self, other: MagicMock(
            mkdir=MagicMock(),
            __str__=lambda s: "/fake/output/test.ome.zarr",
        )
        mock_path_cls.return_value = mock_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        # Mock metadata
        mock_write_metadata.return_value = {"multiscales": []}

        # Call function
        result = imaris_to_zarr_parallel(
            imaris_path="/fake/input/test.ims",
            output_path="/fake/output",
            chunk_shape=(32, 32, 32),
            shard_shape=(64, 64, 64),
            n_lvls=1,
        )

        self.assertIsNotNone(result)
        mock_write_zarr_metadata.assert_called_once()

        # Assertions
        mock_imaris_reader_cls.assert_called_once_with("/fake/input/test.ims")
        mock_ts.open.assert_called()
        mock_write_metadata.assert_called_once()

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "_write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_s3_output(
        self,
        mock_path_cls,
        mock_imaris_reader_cls,
        mock_write_zarr_metadata,
        mock_write_metadata,
        mock_ts,
    ):
        """Test parallel conversion with S3 output."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_parallel,
        )

        # Setup mocks
        mock_reader = MagicMock()
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 64, 64)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 32, 32)
        mock_reader.n_levels = 1

        mock_dask_array = MagicMock()
        mock_dask_array.__getitem__ = MagicMock(return_value=MagicMock())
        mock_dask_array.__getitem__.return_value.compute.return_value = (
            np.zeros((64, 64, 64), dtype=np.uint16)
        )
        mock_reader.as_dask_array.return_value = mock_dask_array

        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_path = MagicMock()
        mock_path.stem = "test"
        mock_path.__truediv__ = lambda self, other: MagicMock(
            __str__=lambda s: "fake/output/test.ome.zarr"
        )
        mock_path_cls.return_value = mock_path

        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        mock_write_metadata.return_value = {"multiscales": []}

        # Call function with S3 bucket
        result = imaris_to_zarr_parallel(
            imaris_path="/fake/input/test.ims",
            output_path="output",
            bucket_name="test-bucket",
            n_lvls=1,
        )

        mock_write_zarr_metadata.assert_called_once()

        # Verify S3 path was constructed
        self.assertIn("s3://", result)
        self.assertIn("test-bucket", result)

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr."
        "_write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_voxel_size_extraction(
        self,
        mock_path_cls,
        mock_imaris_reader_cls,
        mock_write_zarr_metadata,
        mock_write_metadata,
        mock_ts,
    ):
        """Test voxel size extraction when not provided."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_parallel,
        )

        mock_reader = MagicMock()
        mock_reader.get_voxel_size.return_value = ([2.5, 0.75, 0.75], b"um")
        mock_reader.get_shape.return_value = (64, 64, 64)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 32, 32)
        mock_reader.n_levels = 1

        mock_dask_array = MagicMock()
        mock_dask_array.__getitem__ = MagicMock(return_value=MagicMock())
        mock_dask_array.__getitem__.return_value.compute.return_value = (
            np.zeros((64, 64, 64), dtype=np.uint16)
        )
        mock_reader.as_dask_array.return_value = mock_dask_array

        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_path = MagicMock()
        mock_path.stem = "test"
        mock_path.__truediv__ = lambda self, other: MagicMock(
            mkdir=MagicMock(),
            __str__=lambda s: "/fake/output/test.ome.zarr",
        )
        mock_path_cls.return_value = mock_path

        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        mock_write_metadata.return_value = {"multiscales": []}

        # Call function without voxel_size
        imaris_to_zarr_parallel(
            imaris_path="/fake/input/test.ims",
            output_path="/fake/output",
            n_lvls=1,
        )
        mock_write_zarr_metadata.assert_called_once()

        # Verify voxel size was extracted
        mock_reader.get_voxel_size.assert_called_once()


class TestShardUtilities(unittest.TestCase):
    """Test suite for shard computation utilities."""

    def test_compute_shard_grid_exact_division(self):
        """Test compute_shard_grid with exact division."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            compute_shard_grid,
        )

        data_shape = (256, 512, 1024)
        shard_shape = (128, 256, 512)

        grid = compute_shard_grid(data_shape, shard_shape)

        self.assertEqual(grid, (2, 2, 2))

    def test_compute_shard_grid_with_remainder(self):
        """Test compute_shard_grid with non-exact division."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            compute_shard_grid,
        )

        data_shape = (300, 500, 700)
        shard_shape = (128, 256, 512)

        grid = compute_shard_grid(data_shape, shard_shape)

        # ceil(300/128)=3, ceil(500/256)=2, ceil(700/512)=2
        self.assertEqual(grid, (3, 2, 2))

    def test_shard_index_to_slices_basic(self):
        """Test shard_index_to_slices computes correct slices."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            shard_index_to_slices,
        )

        shard_index = (1, 2, 0)
        shard_shape = (128, 256, 512)
        data_shape = (512, 1024, 2048)

        slices = shard_index_to_slices(shard_index, shard_shape, data_shape)

        self.assertEqual(slices[0], slice(128, 256))  # Z: 1*128 to 2*128
        self.assertEqual(slices[1], slice(512, 768))  # Y: 2*256 to 3*256
        self.assertEqual(slices[2], slice(0, 512))  # X: 0*512 to 1*512

    def test_shard_index_to_slices_edge_case(self):
        """Test shard_index_to_slices handles edge shards correctly."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            shard_index_to_slices,
        )

        # Last shard in a dimension that doesn't divide evenly
        shard_index = (2, 0, 0)
        shard_shape = (128, 256, 512)
        data_shape = (300, 256, 512)  # Z only goes to 300, not 384

        slices = shard_index_to_slices(shard_index, shard_shape, data_shape)

        # Edge shard should be clamped to data_shape
        self.assertEqual(slices[0], slice(256, 300))  # Clamped to 300

    def test_enumerate_shard_indices(self):
        """Test enumerate_shard_indices yields correct indices."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            enumerate_shard_indices,
        )

        data_shape = (256, 768, 512)
        shard_shape = (128, 256, 256)

        indices = enumerate_shard_indices(data_shape, shard_shape)

        # 2 x 3 x 2 = 12 shards
        self.assertEqual(len(indices), 12)

        # Check first and last
        self.assertEqual(indices[0], (0, 0, 0))
        self.assertEqual(indices[-1], (1, 2, 1))

    def test_create_shard_tasks(self):
        """Test create_shard_tasks generates correct task list."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_shard_tasks,
        )

        tasks = create_shard_tasks(
            imaris_path="/path/to/input.ims",
            output_spec={"driver": "zarr3"},
            data_shape=(256, 512, 512),
            shard_shape=(128, 256, 256),
            data_path="/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data",
        )

        # 2 x 2 x 2 = 8 shards
        self.assertEqual(len(tasks), 8)

        # Check first task structure
        task = tasks[0]
        self.assertEqual(task["imaris_path"], "/path/to/input.ims")
        self.assertEqual(task["shard_index"], (0, 0, 0))
        self.assertIn("output_spec", task)


class TestProcessSingleShard(unittest.TestCase):
    """Test suite for process_single_shard function."""

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    def test_process_single_shard(self, mock_imaris_reader_cls, mock_ts):
        """Test process_single_shard reads and writes correctly."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            process_single_shard,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        test_data = np.zeros((128, 256, 256), dtype=np.uint16)
        mock_reader.read_block.return_value = test_data

        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock TensorStore
        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        result = process_single_shard(
            imaris_path="/path/to/input.ims",
            output_spec={"driver": "zarr3"},
            shard_index=(0, 0, 0),
            shard_shape=(128, 256, 256),
            data_shape=(256, 512, 512),
            data_path="/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data",
        )

        # Check result structure
        self.assertEqual(result["shard_index"], (0, 0, 0))
        self.assertIn("bytes_written", result)
        self.assertIn("elapsed_seconds", result)
        self.assertGreater(result["bytes_written"], 0)

        # Verify read was called with correct slices
        mock_reader.read_block.assert_called_once()

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    def test_process_single_shard_overrides_create_to_false(
        self, mock_imaris_reader_cls, mock_ts
    ):
        """Workers must always open with create=False — the coordinator
        is responsible for creating all stores upfront in Step 2."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            process_single_shard,
        )

        mock_reader = MagicMock()
        test_data = np.zeros((128, 256, 256), dtype=np.uint16)
        mock_reader.read_block.return_value = test_data
        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        # Even if the spec carries create=True, the worker must override it
        output_spec = {
            "driver": "zarr3",
            "create": True,
            "open": True,
            "delete_existing": False,
        }

        process_single_shard(
            imaris_path="/path/to/input.ims",
            output_spec=output_spec,
            shard_index=(0, 0, 0),
            shard_shape=(128, 256, 256),
            data_shape=(256, 512, 512),
        )

        # Inspect the spec that was passed to ts.open
        actual_spec = mock_ts.open.call_args[0][0]
        self.assertFalse(
            actual_spec["create"],
            "process_single_shard must always set create=False",
        )

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    def test_process_single_shard_defaults_create_false(
        self, mock_imaris_reader_cls, mock_ts
    ):
        """When output_spec does NOT carry a create key the worker must
        default to create=False."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            process_single_shard,
        )

        mock_reader = MagicMock()
        test_data = np.zeros((128, 256, 256), dtype=np.uint16)
        mock_reader.read_block.return_value = test_data
        mock_imaris_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_imaris_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.__getitem__.return_value.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        output_spec = {"driver": "zarr3"}  # No create key

        process_single_shard(
            imaris_path="/path/to/input.ims",
            output_spec=output_spec,
            shard_index=(0, 0, 0),
            shard_shape=(128, 256, 256),
            data_shape=(256, 512, 512),
        )

        actual_spec = mock_ts.open.call_args[0][0]
        self.assertFalse(
            actual_spec["create"],
            "create should default to False when not in output_spec",
        )


class TestWriteZarrMetadata(unittest.TestCase):
    """Test suite for _write_zarr_metadata function."""

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts")
    def test_write_zarr_metadata_s3(self, mock_ts):
        """Test writing metadata to S3."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            _write_zarr_metadata,
        )

        mock_store = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_store.write.return_value = mock_future
        mock_ts.open.return_value.result.return_value = mock_store

        metadata = {"multiscales": [{"name": "test"}]}

        _write_zarr_metadata(
            store_path="s3://bucket/path/zarr",
            metadata_dict=metadata,
            is_s3=True,
        )

        mock_ts.open.assert_called_once()
        mock_store.write.assert_called_once()

    @patch("builtins.open", new_callable=MagicMock)
    @patch("json.dump")
    def test_write_zarr_metadata_local(self, mock_json_dump, mock_open):
        """Test writing metadata to local file."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            _write_zarr_metadata,
        )

        metadata = {"multiscales": [{"name": "test"}]}

        _write_zarr_metadata(
            store_path="/local/path/zarr",
            metadata_dict=metadata,
            is_s3=False,
        )

        mock_open.assert_called_once()
        mock_json_dump.assert_called_once()


class TestComputeDownsampledShape(unittest.TestCase):
    """Test suite for compute_downsampled_shape function."""

    def test_compute_downsampled_shape_basic(self):
        """Test compute_downsampled_shape with basic input."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            compute_downsampled_shape,
        )

        shape = (100, 200, 300)
        factor = (2, 2, 2)

        result = compute_downsampled_shape(shape, factor)

        self.assertEqual(result, (50, 100, 150))

    def test_compute_downsampled_shape_uneven(self):
        """Test compute_downsampled_shape with uneven division."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            compute_downsampled_shape,
        )

        shape = (101, 201, 301)
        factor = (2, 2, 2)

        result = compute_downsampled_shape(shape, factor)

        # ceil(101/2)=51, ceil(201/2)=101, ceil(301/2)=151
        self.assertEqual(result, (51, 101, 151))

    def test_compute_downsampled_shape_different_factors(self):
        """Test compute_downsampled_shape with different factors."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            compute_downsampled_shape,
        )

        shape = (100, 200, 300)
        factor = (1, 2, 4)

        result = compute_downsampled_shape(shape, factor)

        self.assertEqual(result, (100, 100, 75))


class TestCreateScaleSpec(unittest.TestCase):
    """Test suite for create_scale_spec function."""

    def test_create_scale_spec_local(self):
        """Test create_scale_spec for local storage."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_scale_spec,
        )

        spec = create_scale_spec(
            output_path="/path/to/output.zarr",
            data_shape=(1, 1, 64, 128, 256),
            data_dtype="uint16",
            shard_shape=(1, 1, 32, 64, 128),
            chunk_shape=(1, 1, 16, 32, 64),
            scale=0,
            codec="zstd",
            codec_level=3,
            bucket_name=None,
        )

        self.assertEqual(spec["driver"], "zarr3")
        self.assertIn("kvstore", spec)
        self.assertTrue(spec["create"])

    def test_create_scale_spec_s3(self):
        """Test create_scale_spec for S3 storage."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_scale_spec,
        )

        spec = create_scale_spec(
            output_path="path/to/output.zarr",
            data_shape=(1, 1, 64, 128, 256),
            data_dtype="uint16",
            shard_shape=(1, 1, 32, 64, 128),
            chunk_shape=(1, 1, 16, 32, 64),
            scale=0,
            codec="zstd",
            codec_level=3,
            bucket_name="my-bucket",
        )

        self.assertEqual(spec["driver"], "zarr3")
        self.assertIn("kvstore", spec)
        self.assertEqual(spec["kvstore"]["driver"], "s3")


class TestImarisToZarrDistributed(unittest.TestCase):
    """Test suite for imaris_to_zarr_distributed function."""

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_distributed_sequential_local(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed with sequential processing (no Dask)."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        # n_levels: high enough that the per-tile clamp is a no-op here
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 128, 256)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard to return success
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            voxel_size=[1.0, 0.5, 0.5],
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,  # No downsampling
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,  # Sequential
        )

        # Verify ImarisReader was used
        mock_reader_cls.assert_called_once_with("/input/test.ims")

        # Verify TensorStore was opened
        mock_ts_open.assert_called()

        # Verify process_single_shard was called for each shard
        # With shape (64, 128, 256) and shard (64, 128, 256), there's 1 shard
        self.assertEqual(mock_process_shard.call_count, 1)

        # Verify metadata was written
        mock_write_ome.assert_called_once()
        mock_write_metadata.assert_called_once()

        # Should return the store path
        self.assertIsNotNone(result)

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_distributed_with_downsampling(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed with downsampling levels."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (128, 256, 512)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=3,  # Request 3 levels
            scale_factor=(2, 2, 2),
            downsample_mode="mean",
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
        )

        # Verify downsampling was called (since n_lvls > 1)
        mock_downsample.assert_called_once()
        call_kwargs = mock_downsample.call_args[1]
        self.assertEqual(call_kwargs["n_levels"], 3)
        self.assertEqual(call_kwargs["downsample_factor"], (2, 2, 2))
        self.assertEqual(call_kwargs["downsample_mode"], "mean")

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_translate_pyramid_full_coverage_small_tile(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Every pyramid-level shard is written exactly once.

        Regression test: previously the downsample levels were partitioned
        across ``num_of_partitions`` independently of base-shard ownership.
        A worker only enters ``imaris_to_zarr_distributed`` for a tile when
        it owns a base shard of that tile, so downsample shards assigned to
        partitions that never processed the tile were silently dropped --
        leaving small (488) tiles without pyramid levels below level 0.

        Here a tile's base shards are owned only by a block of high-numbered
        partitions (emulating the global scheduler landing this small tile's
        base shards away from the low partition indices). Every downsample
        shard must still be written exactly once.
        """
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            enumerate_shard_indices,
            imaris_to_zarr_distributed,
        )

        base_shape = (2560, 1536, 2048)
        shard_shape = (512, 512, 512)
        level_shapes = {
            1: (1280, 768, 1024),
            2: (640, 384, 512),
        }
        n_lvls = 3

        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = base_shape
        mock_reader.get_metadata_shape.return_value = base_shape
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (128, 128, 128)
        mock_reader.get_true_shape_for_level.side_effect = (
            lambda lvl: level_shapes[lvl]
        )
        mock_reader.level_data_path.side_effect = (
            lambda lvl: f"/DataSet/ResolutionLevel {lvl}/TimePoint 0"
            "/Channel 0/Data"
        )
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        mock_ts_open.return_value.result.return_value = MagicMock()
        mock_write_ome.return_value = {"multiscales": []}

        # Record every (level, shard_index) written across all workers.
        written = []

        def _record(**task):
            data_path = task["data_path"]
            level = int(
                data_path.split("ResolutionLevel ")[1].split("/")[0]
            )
            written.append((level, task["shard_index"]))
            return {
                "shard_index": task["shard_index"],
                "bytes_written": 1024,
                "elapsed_seconds": 0.1,
            }

        mock_process_shard.side_effect = _record

        # Assign the tile's base shards ONLY to a block of high-numbered
        # partitions, leaving the low partition indices (where the old code
        # concentrated downsample shards) without any base shard.
        base_shards = enumerate_shard_indices(base_shape, shard_shape)
        num_of_partitions = 256
        first_partition = 100

        for offset, base_shard in enumerate(base_shards):
            imaris_to_zarr_distributed(
                imaris_path="/input/test.ims",
                output_path="/output",
                voxel_size=[1.0, 0.5, 0.5],
                chunk_shape=(128, 128, 128),
                shard_shape=shard_shape,
                n_lvls=n_lvls,
                scale_factor=(2, 2, 2),
                channel_name="ch0",
                stack_name="test.ome.zarr",
                bucket_name=None,
                dask_client=None,
                shard_indices=[base_shard],
                translate_pyramid_levels=True,
                partition_to_process=first_partition + offset,
                num_of_partitions=num_of_partitions,
            )

        expected = set()
        for lvl, shape in level_shapes.items():
            for shard in enumerate_shard_indices(shape, shard_shape):
                expected.add((lvl, shard))

        written_levels = [item for item in written if item[0] >= 1]

        # No pyramid-level shard is written by more than one worker.
        self.assertEqual(
            len(written_levels),
            len(set(written_levels)),
            "A pyramid-level shard was written by more than one worker",
        )
        # Every pyramid-level shard is written.
        self.assertEqual(
            set(written_levels),
            expected,
            "Some pyramid-level shards were never written",
        )

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    def test_distributed_with_s3(
        self,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed with S3 output."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 128, 256)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/prefix",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name="my-bucket",  # S3 output
            dask_client=None,
        )

        # Verify S3 path is returned
        self.assertIn("s3://", result)
        self.assertIn("my-bucket", result)

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.as_completed"
    )
    def test_distributed_with_dask_client(
        self,
        mock_as_completed,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed with Dask client for parallel processing."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (128, 256, 512)  # Multiple shards
        mock_reader.get_metadata_shape.return_value = (128, 256, 512)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        # Mock Dask client
        mock_client = MagicMock()

        # Mock future results
        mock_future = MagicMock()
        mock_future.result.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }
        mock_client.submit.return_value = mock_future

        # Configure mock as_completed to return the mock futures
        mock_as_completed.return_value = iter([mock_future] * 8)

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=mock_client,  # Use Dask
        )

        # Verify client.submit was called for each shard
        # Shape (128, 256, 512) with shards (64, 128, 256) = 2x2x2 = 8 shards
        self.assertEqual(mock_client.submit.call_count, 8)

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_distributed_extracts_voxel_size(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed extracts voxel size when not provided."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([2.0, 1.0, 1.0], b"um")
        mock_reader.get_shape.return_value = (64, 128, 256)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            voxel_size=None,  # Don't provide voxel size
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,
            dask_client=None,
        )

        # Verify voxel size was extracted from file
        mock_reader.get_voxel_size.assert_called_once()

        # Verify the extracted voxel size was passed to metadata writer
        mock_write_ome.assert_called_once()
        call_kwargs = mock_write_ome.call_args[1]
        self.assertEqual(call_kwargs["voxel_size"], (2.0, 1.0, 1.0))

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_distributed_uses_defaults(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """Test imaris_to_zarr_distributed uses default chunk/shard shapes."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 128, 256)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/input.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        result = imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            # Don't provide chunk_shape, shard_shape, or stack_name
            n_lvls=1,
            dask_client=None,
        )

        # Verify defaults were used - check the TensorStore spec
        mock_ts_open.assert_called()

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_metadata_written_by_origin_shard_owner(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """A non-zero worker that owns base shard (0, 0, 0) writes metadata."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (128, 256, 512)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }
        mock_write_ome.return_value = {"multiscales": []}

        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            voxel_size=[1.0, 0.5, 0.5],
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
            # Non-zero worker, but it owns the base-origin shard.
            shard_indices=[(0, 0, 0)],
            partition_to_process=5,
            num_of_partitions=8,
        )

        mock_write_ome.assert_called_once()
        mock_write_metadata.assert_called_once()

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_metadata_skipped_when_not_origin_shard_owner(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """A worker that does not own base shard (0, 0, 0) skips metadata."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (128, 256, 512)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        mock_process_shard.return_value = {
            "shard_index": (1, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }
        mock_write_ome.return_value = {"multiscales": []}

        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            voxel_size=[1.0, 0.5, 0.5],
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=1,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
            # This worker owns a non-origin shard only.
            shard_indices=[(1, 0, 0)],
            partition_to_process=3,
            num_of_partitions=8,
        )

        mock_write_ome.assert_not_called()
        mock_write_metadata.assert_not_called()


class TestProcessSingleShardFunction(unittest.TestCase):
    """Test suite for process_single_shard function - additional tests."""

    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    def test_process_single_shard_basic(self, mock_reader_cls, mock_ts_open):
        """Test process_single_shard reads and writes a shard."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            process_single_shard,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        test_data = np.zeros((32, 64, 128), dtype=np.uint16)
        mock_reader.read_block.return_value = test_data
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock TensorStore - use MagicMock which auto-chains
        # TensorStore uses: store[slices].write(data).result()
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        output_spec = {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": "/output/test.zarr/0"},
        }

        result = process_single_shard(
            imaris_path="/input/test.ims",
            output_spec=output_spec,
            shard_index=(0, 0, 0),
            shard_shape=(32, 64, 128),
            data_shape=(64, 128, 256),
            data_path="/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data",
        )

        # Verify result structure
        self.assertIn("shard_index", result)
        self.assertIn("bytes_written", result)
        self.assertIn("elapsed_seconds", result)
        self.assertEqual(result["shard_index"], (0, 0, 0))

        # Verify read_block was called with correct slices
        mock_reader.read_block.assert_called_once()

        # Verify TensorStore was subscripted and write was called
        # TensorStore uses: store[slices].write(data).result()
        mock_store.__getitem__.assert_called()
        mock_store.__getitem__().write.assert_called()


class TestTranslatePyramidLevels(unittest.TestCase):
    """Tests for the translate_pyramid_levels path in imaris_to_zarr_distributed."""

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_translate_pyramid_creates_zarr_for_each_level(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """When translate_pyramid_levels=True, ts.open must be called for
        every pyramid level upfront (in Step 2) to create all Zarr stores
        before any shard tasks are submitted."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Track call ordering: ts.open vs process_single_shard
        call_order = []
        orig_ts_open_rv = MagicMock()
        orig_ts_open_rv.result.return_value = MagicMock()

        def _track_ts_open(spec):
            call_order.append(
                ("ts.open", spec.get("metadata", {}).get("shape"))
            )
            return orig_ts_open_rv

        mock_ts_open.side_effect = _track_ts_open

        def _track_process(**kwargs):
            call_order.append(
                ("process_single_shard", kwargs.get("shard_index"))
            )
            return {
                "shard_index": kwargs.get("shard_index", (0, 0, 0)),
                "bytes_written": 1024 * 1024,
                "bytes_read": 1024 * 1024,
                "elapsed_seconds": 0.5,
                "shape": (32, 64, 128),
            }

        mock_process_shard.side_effect = _track_process

        # Mock ImarisReader - provide shapes for base + 2 pyramid levels
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")

        # Return different shapes per resolution level
        def _get_shape(data_path):
            if "ResolutionLevel 0" in data_path:
                return (128, 256, 512)
            elif "ResolutionLevel 1" in data_path:
                return (64, 128, 256)
            elif "ResolutionLevel 2" in data_path:
                return (32, 64, 128)
            return (128, 256, 512)

        mock_reader.get_shape.side_effect = _get_shape
        mock_reader.get_metadata_shape.return_value = (128, 256, 512)
        mock_reader.get_true_shape_for_level.side_effect = lambda lvl: {
            0: (128, 256, 512),
            1: (64, 128, 256),
            2: (32, 64, 128),
        }.get(lvl, (128, 256, 512))
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=3,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
            translate_pyramid_levels=True,
        )

        # ts.open must be called exactly 3 times:
        #   1x for base level 0, 1x for level 1, 1x for level 2
        self.assertEqual(mock_ts_open.call_count, 3)

        # All ts.open calls must happen BEFORE any process_single_shard call
        ts_open_indices = [
            i for i, (name, _) in enumerate(call_order) if name == "ts.open"
        ]
        process_indices = [
            i
            for i, (name, _) in enumerate(call_order)
            if name == "process_single_shard"
        ]
        self.assertTrue(
            max(ts_open_indices) < min(process_indices),
            f"All ts.open calls must precede all process_single_shard calls. "
            f"ts.open indices={ts_open_indices}, "
            f"process indices={process_indices}",
        )

        # Verify process_single_shard was called for pyramid levels too
        base_shard_count = 2 * 2 * 2  # 128/64 x 256/128 x 512/256
        total_calls = mock_process_shard.call_count
        self.assertGreater(
            total_calls,
            base_shard_count,
            "process_single_shard should be called for pyramid levels too",
        )

        # create_downsample_levels should NOT be called when translating
        mock_downsample.assert_not_called()

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.as_completed"
    )
    def test_translate_pyramid_with_dask_submits_level_tasks(
        self,
        mock_as_completed,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """When translate_pyramid_levels=True with a Dask client, all
        pyramid level stores are created upfront (Step 2) and shard tasks
        are submitted via client.submit."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Track call ordering
        call_order = []
        orig_ts_open_rv = MagicMock()
        orig_ts_open_rv.result.return_value = MagicMock()

        def _track_ts_open(spec):
            call_order.append("ts.open")
            return orig_ts_open_rv

        mock_ts_open.side_effect = _track_ts_open

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")

        def _get_shape(data_path):
            if "ResolutionLevel 0" in data_path:
                return (128, 256, 512)
            elif "ResolutionLevel 1" in data_path:
                return (64, 128, 256)
            return (128, 256, 512)

        mock_reader.get_shape.side_effect = _get_shape
        mock_reader.get_metadata_shape.return_value = (128, 256, 512)
        mock_reader.get_true_shape_for_level.side_effect = lambda lvl: {
            0: (128, 256, 512),
            1: (64, 128, 256),
        }.get(lvl, (128, 256, 512))
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        # Mock Dask client
        mock_client = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }
        mock_client.submit.return_value = mock_future

        # as_completed is called once per level that has tasks — return a
        # fresh iterator each time so both base and pyramid calls work.
        def _as_completed(futures):
            call_order.append("as_completed")
            return iter(futures)

        mock_as_completed.side_effect = _as_completed

        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=2,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=mock_client,
            translate_pyramid_levels=True,
        )

        # ts.open must be called exactly 2 times (base + level 1),
        # both BEFORE any as_completed (which signals shard processing).
        self.assertEqual(mock_ts_open.call_count, 2)

        first_as_completed = call_order.index("as_completed")
        ts_open_indices = [
            i for i, v in enumerate(call_order) if v == "ts.open"
        ]
        self.assertTrue(
            all(idx < first_as_completed for idx in ts_open_indices),
            f"All ts.open calls must happen before first as_completed. "
            f"call_order={call_order}",
        )

        # client.submit should be called for base + pyramid shards
        base_shards = 2 * 2 * 2  # 128/64 x 256/128 x 512/256 = 8
        total_submitted = mock_client.submit.call_count
        self.assertGreater(
            total_submitted,
            base_shards,
            "Dask submit should include pyramid level shard tasks",
        )

        # create_downsample_levels should NOT be called
        mock_downsample.assert_not_called()

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.process_single_shard"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open")
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_translate_false_uses_downsample_levels(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """When translate_pyramid_levels=False (default) and n_lvls>1,
        create_downsample_levels is called and ts.open is only called
        once (for the base level)."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        # Mock ImarisReader
        mock_reader = MagicMock()
        mock_reader.n_levels = 99
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_shape.return_value = (64, 128, 256)
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(return_value=mock_reader)
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        # Mock Path
        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(return_value="/output/test.ome.zarr")
        mock_path_cls.return_value = mock_output_path

        # Mock TensorStore
        mock_store = MagicMock()
        mock_ts_open.return_value.result.return_value = mock_store

        # Mock process_single_shard
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024 * 1024,
            "elapsed_seconds": 0.5,
        }

        # Mock metadata writer
        mock_write_ome.return_value = {"multiscales": []}

        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=3,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
            translate_pyramid_levels=False,  # Default path
        )

        # ts.open should be called only once for the base level
        self.assertEqual(mock_ts_open.call_count, 1)

        # create_downsample_levels should be called for pyramid generation
        mock_downsample.assert_called_once()
        call_kwargs = mock_downsample.call_args[1]
        self.assertEqual(call_kwargs["n_levels"], 3)

    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr"
        ".write_ome_ngff_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr"
        "._write_zarr_metadata"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr"
        ".create_downsample_levels"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr"
        ".process_single_shard"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.ts.open"
    )
    @patch(
        "aind_exaspim_data_transformation.compress.imaris_to_zarr.open_tile_reader"
    )
    @patch("aind_exaspim_data_transformation.compress.imaris_to_zarr.Path")
    def test_translate_pyramid_clamps_to_available_levels(
        self,
        mock_path_cls,
        mock_reader_cls,
        mock_ts_open,
        mock_process_shard,
        mock_downsample,
        mock_write_metadata,
        mock_write_ome,
    ):
        """When the caller requests more pyramid levels than this tile
        actually contains, ``imaris_to_zarr_distributed`` must clamp
        ``n_lvls`` to ``reader.n_levels``. This guards against tiles
        with heterogeneous pyramid counts (e.g. a campaign where some
        tiles have 5 levels and others have 8).
        """
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            imaris_to_zarr_distributed,
        )

        mock_ts_open.return_value.result.return_value = MagicMock()
        mock_process_shard.return_value = {
            "shard_index": (0, 0, 0),
            "bytes_written": 1024,
            "bytes_read": 1024,
            "elapsed_seconds": 0.1,
            "shape": (32, 64, 128),
        }

        # Tile only has 4 resolution levels available.
        mock_reader = MagicMock()
        mock_reader.n_levels = 4
        mock_reader.get_voxel_size.return_value = ([1.0, 0.5, 0.5], b"um")
        mock_reader.get_metadata_shape.return_value = (128, 256, 512)
        mock_reader.get_true_shape_for_level.side_effect = lambda lvl: {
            0: (128, 256, 512),
            1: (64, 128, 256),
            2: (32, 64, 128),
            3: (16, 32, 64),
        }.get(lvl, (16, 32, 64))
        mock_reader.get_dtype.return_value = np.dtype("uint16")
        mock_reader.get_chunks.return_value = (32, 64, 128)
        mock_reader_cls.return_value.__enter__ = Mock(
            return_value=mock_reader
        )
        mock_reader_cls.return_value.__exit__ = Mock(return_value=False)

        mock_output_path = MagicMock()
        mock_output_path.__truediv__ = Mock(return_value=mock_output_path)
        mock_output_path.__str__ = Mock(
            return_value="/output/test.ome.zarr"
        )
        mock_path_cls.return_value = mock_output_path

        mock_write_ome.return_value = {"multiscales": []}

        # Request 8 levels even though only 4 are available.
        imaris_to_zarr_distributed(
            imaris_path="/input/test.ims",
            output_path="/output",
            chunk_shape=(32, 64, 128),
            shard_shape=(64, 128, 256),
            n_lvls=8,
            channel_name="ch0",
            stack_name="test.ome.zarr",
            bucket_name=None,
            dask_client=None,
            translate_pyramid_levels=True,
        )

        # Only the 4 available levels should be queried (level 0 happens
        # via get_metadata_shape; levels 1..3 via get_true_shape_for_level).
        true_shape_calls = [
            c.args[0] if c.args else c.kwargs.get("lvl")
            for c in mock_reader.get_true_shape_for_level.call_args_list
        ]
        self.assertEqual(sorted(set(true_shape_calls)), [1, 2, 3])

        # Metadata must reflect the clamped count, not the requested 8.
        mock_write_ome.assert_called_once()
        self.assertEqual(mock_write_ome.call_args.kwargs["n_lvls"], 4)


class TestCreateShardTasksFunction(unittest.TestCase):
    """Test suite for create_shard_tasks function - additional tests."""

    def test_create_shard_tasks_single_shard(self):
        """Test create_shard_tasks with a single shard."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_shard_tasks,
        )

        output_spec = {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": "/output/test.zarr/0"},
        }

        tasks = create_shard_tasks(
            imaris_path="/input/test.ims",
            output_spec=output_spec,
            data_shape=(64, 128, 256),
            shard_shape=(64, 128, 256),  # Single shard
            data_path="/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data",
        )

        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["shard_index"], (0, 0, 0))
        self.assertEqual(tasks[0]["shard_shape"], (64, 128, 256))
        self.assertEqual(tasks[0]["data_shape"], (64, 128, 256))

    def test_create_shard_tasks_multiple_shards(self):
        """Test create_shard_tasks with multiple shards."""
        from aind_exaspim_data_transformation.compress.imaris_to_zarr import (
            create_shard_tasks,
        )

        output_spec = {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": "/output/test.zarr/0"},
        }

        tasks = create_shard_tasks(
            imaris_path="/input/test.ims",
            output_spec=output_spec,
            data_shape=(128, 256, 512),
            shard_shape=(64, 128, 256),  # 2x2x2 = 8 shards
            data_path="/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data",
        )

        self.assertEqual(len(tasks), 8)

        # Check first shard
        self.assertEqual(tasks[0]["shard_index"], (0, 0, 0))

        # Check last shard
        self.assertEqual(tasks[-1]["shard_index"], (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
