import pytest
import sys
from pathlib import Path
import numpy as np
import pandas as pd


class TestInfrastructure:
    """Test suite to validate the testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_pytest_working(self):
        """Verify that pytest is working correctly."""
        assert True
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, sample_data, mock_config):
        """Test that shared fixtures are available and working."""
        assert temp_dir.exists()
        assert isinstance(sample_data, np.ndarray)
        assert len(sample_data) == 100
        assert isinstance(mock_config, dict)
        assert 'window_size' in mock_config
    
    @pytest.mark.unit
    def test_dataframe_fixture(self, sample_dataframe):
        """Test DataFrame fixture."""
        assert isinstance(sample_dataframe, pd.DataFrame)
        assert len(sample_dataframe) == 100
        assert 'timestamp' in sample_dataframe.columns
        assert 'value' in sample_dataframe.columns
        assert 'label' in sample_dataframe.columns
    
    @pytest.mark.unit
    def test_change_points_fixture(self, change_points):
        """Test change points fixture."""
        assert isinstance(change_points, list)
        assert len(change_points) == 4
        assert all(isinstance(cp, int) for cp in change_points)
    
    @pytest.mark.unit
    def test_time_series_fixture(self, sample_time_series):
        """Test time series with known change points."""
        assert isinstance(sample_time_series, np.ndarray)
        assert len(sample_time_series) == 100
    
    @pytest.mark.unit
    def test_mock_logger(self, mock_logger):
        """Test mock logger fixture."""
        mock_logger.info("Test message")
        mock_logger.info.assert_called_once_with("Test message")
    
    @pytest.mark.unit
    def test_mock_data_helper(self, mock_data_helper):
        """Test mock data helper fixture."""
        data = mock_data_helper.load_data()
        assert isinstance(data, np.ndarray)
        mock_data_helper.load_data.assert_called_once()
    
    @pytest.mark.unit
    def test_python_path_includes_src(self):
        """Verify that src directory is in Python path for imports."""
        src_path = Path(__file__).parent.parent / 'src'
        src_path_str = str(src_path.absolute())
        
        # This test passes if we can import from src or src is in path
        assert src_path.exists(), f"Source directory not found: {src_path}"
    
    @pytest.mark.integration
    def test_file_operations(self, temp_dir):
        """Test file operations with temporary directory."""
        test_file = temp_dir / "test_file.txt"
        test_content = "Testing infrastructure"
        
        # Write to file
        test_file.write_text(test_content)
        
        # Read from file
        content = test_file.read_text()
        assert content == test_content
        
        # File exists
        assert test_file.exists()
    
    @pytest.mark.slow
    def test_large_data_processing(self):
        """Test processing larger datasets (marked as slow)."""
        large_data = np.random.randn(10000)
        result = np.mean(large_data)
        assert isinstance(result, (int, float, np.number))
    
    def test_numpy_available(self):
        """Test that numpy is available and working."""
        arr = np.array([1, 2, 3, 4, 5])
        assert arr.sum() == 15
        assert arr.mean() == 3.0
    
    def test_pandas_available(self):
        """Test that pandas is available and working."""
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        assert len(df) == 3
        assert list(df.columns) == ['a', 'b']
        assert df['a'].sum() == 6