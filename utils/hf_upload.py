"""
HuggingFace upload utilities and signal handling for graceful shutdown.
"""
import os
import sys
import signal
import glob
import threading
import queue
from typing import Optional, Dict, List, Tuple

try:
    from huggingface_hub import HfApi, create_repo, login
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

from model.set_diffusion import logger


class GracefulInterruptHandler:
    """
    Context manager for handling interruption signals (SIGINT, SIGTERM) gracefully.

    Sets a flag when signal is received instead of immediately terminating,
    allowing the current operation to complete before shutdown.

    Example:
        with GracefulInterruptHandler() as handler:
            while not handler.interrupted:
                # Do work
                pass
            # Clean up before exit
    """

    def __init__(self):
        self.interrupted = False
        self.force_exit = False
        self.original_handlers = {}

    def __enter__(self):
        """Enter context manager and register signal handlers."""
        self.interrupted = False
        self.force_exit = False
        self.original_handlers[signal.SIGINT] = signal.signal(
            signal.SIGINT, self._signal_handler
        )
        self.original_handlers[signal.SIGTERM] = signal.signal(
            signal.SIGTERM, self._signal_handler
        )
        return self

    def _signal_handler(self, signum, frame):
        """
        Handle interrupt signals.

        First signal: Sets interrupted flag for graceful shutdown.
        Second signal: Forces immediate exit.
        """
        if self.interrupted:
            # Second signal - force exit
            logger.log("Received second interrupt signal. Forcing exit.")
            self.force_exit = True
            sys.exit(1)
        else:
            # First signal - set flag for graceful shutdown
            signal_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
            logger.log(f"Received {signal_name}. Saving checkpoint before exit...")
            self.interrupted = True

    def __exit__(self, exc_type, exc_value, traceback):
        """Exit context manager and restore original signal handlers."""
        for sig, handler in self.original_handlers.items():
            signal.signal(sig, handler)


class HuggingFaceUploader:
    """
    Handles uploading model checkpoints and training artifacts to HuggingFace Hub.

    Features:
    - Automatic repo creation
    - Upload of model checkpoints, EMA weights, optimizer state
    - Upload of training logs (CSV, JSON, text)
    - Model card generation with training config
    - Graceful error handling (doesn't crash training on upload failure)

    Args:
        repo_name: HuggingFace repo ID (e.g., "username/model-name")
        token: HuggingFace API token
        local_dir: Local directory containing checkpoints
        enabled: Whether upload is enabled
    """

    def __init__(
        self,
        repo_name: str,
        token: str,
        local_dir: str,
        enabled: bool = True
    ):
        self.repo_name = repo_name
        self.token = token
        self.local_dir = local_dir
        self.enabled = enabled
        self.api = None
        self.repo_url = None

        if not HF_AVAILABLE:
            logger.log(
                "Warning: huggingface_hub not installed. "
                "Install with: pip install huggingface-hub"
            )
            self.enabled = False

        if self.enabled:
            self._initialize()

    def _initialize(self):
        """Initialize HuggingFace API and create/verify repo exists."""
        try:
            # Login with token
            login(token=self.token, add_to_git_credential=False)
            self.api = HfApi()

            # Create repo if doesn't exist (private by default)
            create_repo(
                repo_id=self.repo_name,
                token=self.token,
                private=True,
                exist_ok=True,
                repo_type="model"
            )

            self.repo_url = f"https://huggingface.co/{self.repo_name}"
            logger.log(f"HuggingFace repo initialized: {self.repo_url}")

        except Exception as e:
            logger.log(f"Failed to initialize HuggingFace repo: {e}")
            logger.log("HuggingFace upload will be disabled.")
            self.enabled = False

    def upload_checkpoint_files(
        self,
        step: int,
        args_dict: Optional[Dict] = None
    ):
        """
        Upload all checkpoint files for a given training step.

        Files uploaded:
        - Model checkpoint: model{step:06d}.pt
        - EMA checkpoints: ema_{rate}_{step:06d}.pt
        - Optimizer state: opt{step:06d}.pt
        - Training logs: progress.csv, progress.json, log.txt

        Args:
            step: Training step number
            args_dict: Training arguments dict (for model card generation)
        """
        if not self.enabled:
            return

        try:
            # Find all files to upload
            files_to_upload = self._get_checkpoint_files(step)

            if not files_to_upload:
                logger.log(f"Warning: No checkpoint files found for step {step}")
                return

            # Upload files to HF Hub
            uploaded_count = 0
            for local_path, hf_path in files_to_upload:
                try:
                    self.api.upload_file(
                        path_or_fileobj=local_path,
                        path_in_repo=hf_path,
                        repo_id=self.repo_name,
                        token=self.token,
                    )
                    uploaded_count += 1
                except Exception as e:
                    logger.log(f"Failed to upload {local_path}: {e}")

            logger.log(
                f"Uploaded {uploaded_count}/{len(files_to_upload)} files "
                f"for checkpoint {step} to {self.repo_url}"
            )

            # Create/update model card on first upload
            if args_dict and step == 0:
                self._create_model_card(args_dict)

        except Exception as e:
            logger.log(f"Failed to upload checkpoint {step}: {e}")
            # Don't crash training on upload failure

    def _get_checkpoint_files(self, step: int) -> List[Tuple[str, str]]:
        """
        Get list of (local_path, hf_path) tuples for all files to upload.

        Args:
            step: Training step number

        Returns:
            List of (local_path, repo_path) tuples
        """
        files = []

        # Model checkpoint
        model_file = os.path.join(self.local_dir, f"model{step:06d}.pt")
        if os.path.exists(model_file):
            files.append((model_file, f"checkpoints/model{step:06d}.pt"))

        # EMA checkpoints (may be multiple with different rates)
        ema_pattern = os.path.join(self.local_dir, f"ema_*_{step:06d}.pt")
        for ema_file in glob.glob(ema_pattern):
            basename = os.path.basename(ema_file)
            files.append((ema_file, f"checkpoints/{basename}"))

        # Optimizer state
        opt_file = os.path.join(self.local_dir, f"opt{step:06d}.pt")
        if os.path.exists(opt_file):
            files.append((opt_file, f"checkpoints/opt{step:06d}.pt"))

        # Training logs (always upload latest versions)
        for log_file in ["log.txt", "progress.csv", "progress.json"]:
            log_path = os.path.join(self.local_dir, log_file)
            if os.path.exists(log_path):
                files.append((log_path, log_file))

        return files

    def _create_model_card(self, args_dict: Dict):
        """
        Create/update README.md model card with training configuration.

        Args:
            args_dict: Dictionary of training arguments
        """
        try:
            model_card = self._generate_model_card(args_dict)

            self.api.upload_file(
                path_or_fileobj=model_card.encode(),
                path_in_repo="README.md",
                repo_id=self.repo_name,
                token=self.token,
            )

            logger.log("Created model card on HuggingFace")

        except Exception as e:
            logger.log(f"Failed to create model card: {e}")

    def _generate_model_card(self, args_dict: Dict) -> str:
        """
        Generate model card markdown content.

        Args:
            args_dict: Dictionary of training arguments

        Returns:
            Model card content as string
        """
        dataset = args_dict.get('dataset', 'unknown')
        model_type = args_dict.get('model', 'unknown')
        encoder = args_dict.get('encoder_mode', 'unknown')

        return f"""---
tags:
- diffusion
- few-shot-learning
- image-generation
- denoising-diffusion
datasets:
- {dataset}
library_name: pytorch
---

# Few-Shot Diffusion Model: {dataset.upper()} with {encoder.upper()}

## Model Description

This is a few-shot diffusion model for conditional image generation. The model learns to generate images conditioned on a small set of example images from the same class.

**Dataset**: {dataset}
**Architecture**: {model_type} with {encoder} encoder
**Task**: Few-shot conditional image generation

## Training Configuration

### Model Architecture
- **Model Type**: {model_type}
- **Encoder**: {encoder}
- **Image Size**: {args_dict.get('image_size', 'unknown')}x{args_dict.get('image_size', 'unknown')}
- **Input Channels**: {args_dict.get('in_channels', 'unknown')}
- **Context Channels**: {args_dict.get('context_channels', 'unknown')}
- **Num Channels**: {args_dict.get('num_channels', 'unknown')}

### Conditioning
- **Conditioning Mode**: {args_dict.get('mode_conditioning', 'unknown')}
- **Context Mode**: {args_dict.get('mode_context', 'unknown')}
- **Pooling**: {args_dict.get('pool', 'unknown')}

### Training Hyperparameters
- **Sample Size**: {args_dict.get('sample_size', 'unknown')} images per set
- **Batch Size**: {args_dict.get('batch_size', 'unknown')}
- **Eval Batch Size**: {args_dict.get('batch_size_eval', 'unknown')}
- **Learning Rate**: {args_dict.get('lr', 'unknown')}
- **EMA Rate**: {args_dict.get('ema_rate', 'unknown')}
- **Diffusion Steps**: {args_dict.get('diffusion_steps', 'unknown')}
- **Noise Schedule**: {args_dict.get('noise_schedule', 'unknown')}
- **Save Interval**: {args_dict.get('save_interval', 'unknown')} steps

### Other Settings
- **Learn Sigma**: {args_dict.get('learn_sigma', 'unknown')}
- **Dropout**: {args_dict.get('dropout', 'unknown')}
- **Num Res Blocks**: {args_dict.get('num_res_blocks', 'unknown')}

## Checkpoints

Model checkpoints are saved every {args_dict.get('save_interval', 10000)} training steps.

Files in this repository:
- `checkpoints/model*.pt`: Main model weights
- `checkpoints/ema_*.pt`: Exponential Moving Average (EMA) model weights
- `checkpoints/opt*.pt`: Optimizer state (for resuming training)
- `progress.csv`, `progress.json`: Training metrics and logs

## Usage

```python
import torch
from huggingface_hub import hf_hub_download

# Download checkpoint
checkpoint_path = hf_hub_download(
    repo_id="{self.repo_name}",
    filename="checkpoints/model010000.pt"
)

# Load model
state_dict = torch.load(checkpoint_path, map_location="cuda")
# Load into your model architecture
```

## Citation

If you use this model in your research, please cite:

```bibtex
@misc{{fsdm-{dataset}-{encoder},
  author = {{LamTNguyen}},
  title = {{Few-Shot Diffusion Model for {dataset}}},
  year = {{2025}},
  publisher = {{HuggingFace}},
  howpublished = {{\\url{{{self.repo_url}}}}}
}}
```

## License

Please refer to the original repository for license information.

---

*This model card was automatically generated during training.*
"""


class AsyncUploader:
    """
    Background thread for uploading checkpoints without blocking training.

    Uses a queue-based system to upload checkpoints asynchronously.
    Training can continue while uploads happen in the background.

    Args:
        hf_uploader: HuggingFaceUploader instance to use for uploads
    """

    def __init__(self, hf_uploader: HuggingFaceUploader):
        self.hf_uploader = hf_uploader
        self.upload_queue = queue.Queue()
        self.worker_thread = None
        self.running = False

    def start(self):
        """Start background upload worker thread."""
        if not self.hf_uploader.enabled:
            return

        self.running = True
        self.worker_thread = threading.Thread(
            target=self._worker,
            daemon=True,
            name="HF-Uploader"
        )
        self.worker_thread.start()
        logger.log("Started async HuggingFace uploader thread")

    def _worker(self):
        """Background worker that processes upload queue."""
        while self.running:
            try:
                # Wait for upload task with timeout
                task = self.upload_queue.get(timeout=1.0)
                step, args_dict = task

                # Perform upload
                self.hf_uploader.upload_checkpoint_files(step, args_dict)

                # Mark task as done
                self.upload_queue.task_done()

            except queue.Empty:
                # No tasks in queue, continue waiting
                continue
            except Exception as e:
                # Log error but don't crash worker thread
                logger.log(f"Error in async uploader: {e}")
                self.upload_queue.task_done()

    def enqueue_upload(self, step: int, args_dict: Optional[Dict] = None):
        """
        Add upload task to queue for background processing.

        Args:
            step: Training step number
            args_dict: Training arguments dict
        """
        if not self.hf_uploader.enabled:
            return

        self.upload_queue.put((step, args_dict))
        logger.log(f"Enqueued checkpoint {step} for async upload")

    def wait_for_completion(self):
        """Wait for all pending uploads to complete."""
        if not self.hf_uploader.enabled:
            return

        if not self.upload_queue.empty():
            logger.log("Waiting for pending HuggingFace uploads to complete...")
            self.upload_queue.join()
            logger.log("All uploads completed")

    def stop(self):
        """Stop background worker thread."""
        if not self.running:
            return

        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5.0)
            logger.log("Stopped async uploader thread")


class HeartbeatSaver:
    """
    Periodically saves and uploads training state to prevent data loss.

    Critical for cloud environments (Kaggle, Colab) that may terminate
    sessions without warning. Saves "latest" checkpoints every N minutes
    independently of regular checkpoint saves.

    Args:
        save_callback: Function to call to save current state
        hf_uploader: HuggingFaceUploader instance for uploads
        interval_minutes: How often to save (in minutes)
        enabled: Whether heartbeat saving is enabled
    """

    def __init__(
        self,
        save_callback,
        hf_uploader: Optional[HuggingFaceUploader],
        interval_minutes: float = 10.0,
        enabled: bool = True
    ):
        self.save_callback = save_callback
        self.hf_uploader = hf_uploader
        self.interval_minutes = interval_minutes
        self.enabled = enabled and (hf_uploader is not None and hf_uploader.enabled)
        self.worker_thread = None
        self.running = False
        self.stop_event = threading.Event()

    def start(self):
        """Start heartbeat saver background thread."""
        if not self.enabled:
            return

        self.running = True
        self.stop_event.clear()
        self.worker_thread = threading.Thread(
            target=self._worker,
            daemon=True,
            name="Heartbeat-Saver"
        )
        self.worker_thread.start()
        logger.log(
            f"Started heartbeat auto-save thread "
            f"(interval: {self.interval_minutes} minutes)"
        )

    def _worker(self):
        """Background worker that periodically saves state."""
        import time

        interval_seconds = self.interval_minutes * 60

        while self.running:
            # Wait for interval or stop signal
            if self.stop_event.wait(timeout=interval_seconds):
                # Stop signal received
                break

            if not self.running:
                break

            try:
                logger.log("Heartbeat: Saving latest checkpoint to HuggingFace...")

                # Call the save callback to save current state
                self.save_callback(is_heartbeat=True)

                logger.log("Heartbeat: Checkpoint saved and uploaded")

            except Exception as e:
                logger.log(f"Heartbeat save failed: {e}")
                # Don't crash on error, just continue

    def stop(self):
        """Stop heartbeat saver thread."""
        if not self.running:
            return

        self.running = False
        self.stop_event.set()

        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5.0)
            logger.log("Stopped heartbeat saver thread")
