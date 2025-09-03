import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pandas as pd


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_data():
    """Provide sample time series data for testing."""
    np.random.seed(42)
    data = np.random.randn(100)
    return data


@pytest.fixture
def sample_dataframe():
    """Provide sample DataFrame for testing."""
    np.random.seed(42)
    data = {
        'timestamp': pd.date_range('2023-01-01', periods=100, freq='1H'),
        'value': np.random.randn(100),
        'label': np.random.choice(['A', 'B', 'C'], 100)
    }
    return pd.DataFrame(data)


@pytest.fixture
def mock_config():
    """Provide mock configuration for testing."""
    return {
        'window_size': 10,
        'threshold': 0.5,
        'method': 'test_method',
        'data_path': '/test/path',
        'output_path': '/test/output'
    }


@pytest.fixture
def mock_logger():
    """Provide a mock logger for testing."""
    logger = MagicMock()
    logger.info = MagicMock()
    logger.error = MagicMock()
    logger.warning = MagicMock()
    logger.debug = MagicMock()
    return logger


@pytest.fixture
def change_points():
    """Provide sample change points for testing."""
    return [10, 25, 50, 75]


@pytest.fixture
def mock_data_helper():
    """Provide mock DataHelper for testing."""
    data_helper = MagicMock()
    data_helper.load_data.return_value = np.random.randn(100)
    data_helper.preprocess.return_value = np.random.randn(100)
    return data_helper


@pytest.fixture
def sample_time_series():
    """Create a sample time series with known change points."""
    np.random.seed(42)
    segment1 = np.random.normal(0, 1, 30)
    segment2 = np.random.normal(5, 1, 30)
    segment3 = np.random.normal(-2, 1, 40)
    return np.concatenate([segment1, segment2, segment3])


@pytest.fixture(autouse=True)
def reset_random_seed():
    """Reset random seed before each test for reproducibility."""
    np.random.seed(42)