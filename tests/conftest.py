"""
Shared pytest fixtures for the GAN ensembling project.
"""

import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
import numpy as np
import torch


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_image_tensor():
    """Create a sample image tensor for testing."""
    return torch.randn(3, 64, 64)


@pytest.fixture
def sample_batch_tensor():
    """Create a sample batch of image tensors."""
    return torch.randn(4, 3, 64, 64)


@pytest.fixture
def sample_latent_vector():
    """Create a sample latent vector for GAN testing."""
    return torch.randn(512)


@pytest.fixture
def sample_latent_batch():
    """Create a batch of latent vectors."""
    return torch.randn(4, 512)


@pytest.fixture
def mock_cuda_available():
    """Mock CUDA availability for testing."""
    with patch('torch.cuda.is_available', return_value=False):
        yield


@pytest.fixture
def mock_device():
    """Mock device selection for testing."""
    with patch('torch.device') as mock_device:
        mock_device.return_value = Mock()
        yield mock_device


@pytest.fixture
def sample_config():
    """Sample configuration dictionary for testing."""
    return {
        'model_name': 'test_model',
        'batch_size': 4,
        'learning_rate': 0.001,
        'epochs': 10,
        'device': 'cpu',
        'seed': 42
    }


@pytest.fixture
def mock_model():
    """Mock neural network model for testing."""
    model = Mock()
    model.eval.return_value = model
    model.train.return_value = model
    model.forward.return_value = torch.randn(4, 3, 64, 64)
    model.parameters.return_value = [torch.randn(10, 10, requires_grad=True)]
    return model


@pytest.fixture
def mock_dataloader():
    """Mock DataLoader for testing."""
    dataloader = Mock()
    sample_data = [
        (torch.randn(4, 3, 64, 64), torch.randint(0, 10, (4,)))
        for _ in range(3)
    ]
    dataloader.__iter__.return_value = iter(sample_data)
    dataloader.__len__.return_value = len(sample_data)
    return dataloader


@pytest.fixture
def sample_numpy_array():
    """Create a sample numpy array for testing."""
    return np.random.randn(64, 64, 3)


@pytest.fixture
def sample_labels():
    """Create sample classification labels."""
    return torch.randint(0, 10, (4,))


@pytest.fixture
def mock_file_system(temp_dir):
    """Set up a mock file system structure for testing."""
    # Create some sample directories and files
    (temp_dir / "data").mkdir()
    (temp_dir / "models").mkdir()
    (temp_dir / "results").mkdir()
    
    # Create some sample data files
    (temp_dir / "data" / "sample.txt").write_text("test data")
    (temp_dir / "models" / "config.json").write_text('{"test": true}')
    
    return temp_dir


@pytest.fixture
def mock_checkpoint():
    """Mock model checkpoint for testing."""
    return {
        'model_state_dict': {'weight': torch.randn(10, 10)},
        'optimizer_state_dict': {'state': {}},
        'epoch': 5,
        'loss': 0.123
    }


@pytest.fixture(autouse=True)
def seed_random():
    """Seed random number generators for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.info = Mock()
    logger.warning = Mock()
    logger.error = Mock()
    logger.debug = Mock()
    return logger


@pytest.fixture
def sample_metrics():
    """Sample metrics dictionary for testing."""
    return {
        'accuracy': 0.85,
        'loss': 0.234,
        'precision': 0.82,
        'recall': 0.88,
        'f1_score': 0.85
    }