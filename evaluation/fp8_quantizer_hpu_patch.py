"""
Patch transformers FP8 quantizer to support Habana HPU

The default FP8 quantizer in transformers only supports CUDA (GPU) and XPU.
This patch extends support to Habana HPU devices.
"""
import torch
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer


def is_hpu_available():
    """
    Check if Habana HPU is available.
    
    Returns:
        bool: True if HPU is available, False otherwise
    """
    try:
        import habana_frameworks.torch as ht
        # Try to check if HPU devices are available
        if hasattr(ht.hpu, 'is_available'):
            return ht.hpu.is_available()
        elif hasattr(ht.hpu, 'device_count'):
            return ht.hpu.device_count() > 0
        else:
            # If we can import, assume it's available
            return True
    except ImportError:
        return False


def patch_fp8_quantizer_for_hpu():
    """
    Patch FineGrainedFP8HfQuantizer to support HPU devices.
    
    This modifies the validate_environment method to accept HPU as a valid device.
    """
    original_validate = FineGrainedFP8HfQuantizer.validate_environment
    
    def patched_validate_environment(self, *args, **kwargs):
        """
        Patched version that accepts HPU in addition to GPU/XPU.
        """
        # Import here to avoid circular dependency
        from transformers.utils.import_utils import is_accelerate_available, is_torch_available, is_torch_xpu_available
        
        if not is_torch_available():
            raise ImportError(
                "Using fp8 quantization requires torch >= 2.1.0"
                "Please install the latest version of torch ( pip install --upgrade torch )"
            )

        if not is_accelerate_available():
            raise ImportError("Loading an FP8 quantized model requires accelerate (`pip install accelerate`)")

        if kwargs.get("from_tf", False) or kwargs.get("from_flax", False):
            raise ValueError(
                "Converting into FP8 weights from tf/flax weights is currently not supported, "
                "please make sure the weights are in PyTorch format."
            )

        # ========== PATCHED: Add HPU support ==========
        has_accelerator = (
            torch.cuda.is_available() or 
            is_torch_xpu_available() or 
            is_hpu_available()  # ← Added HPU support
        )
        
        if not has_accelerator:
            raise RuntimeError(
                "No GPU, XPU, or HPU found. An accelerator is needed for FP8 quantization. "
                "Supported: CUDA GPU, Intel XPU, Habana HPU"
            )
        # ========== End of patch ==========

        # Skip CUDA compute capability check for non-CUDA devices
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            major, minor = compute_capability
            if (major < 8) or (major == 8 and minor < 9):
                raise ValueError(
                    "FP8 quantized models is only supported on GPUs with compute capability >= 8.9 (e.g 4090/H100)"
                    f", actual = `{major}.{minor}`"
                )

        # Rest of the original validation (device_map check, etc.)
        device_map = kwargs.get("device_map")
        if device_map is None:
            # Don't warn for HPU
            if torch.cuda.is_available() or is_torch_xpu_available():
                from transformers.utils import logging
                logger = logging.get_logger(__name__)
                logger.warning_once(
                    "You have loaded an FP8 model on CPU and have a CUDA or XPU device available, make sure to set "
                    "your model on a GPU or XPU device in order to run your model. To remove this warning, "
                    "pass device_map = 'cuda' or 'xpu'. "
                )
        elif device_map is not None:
            if (
                not self.pre_quantized
                and isinstance(device_map, dict)
                and ("cpu" in device_map.values() or "disk" in device_map.values())
            ):
                raise ValueError(
                    "You are attempting to load an FP8 model with a device_map that contains a cpu/disk device."
                    "This is not supported when the model is quantized on the fly. "
                    "Please use a quantized checkpoint or remove the cpu/disk device from the device_map."
                )
    
    FineGrainedFP8HfQuantizer.validate_environment = patched_validate_environment
    print("✅ [FP8 Quantizer Patch] Extended FP8 quantizer to support Habana HPU")


# Auto-apply patch when module is imported
patch_fp8_quantizer_for_hpu()


"""
The default FP8 quantizer in transformers only supports CUDA (GPU) and XPU.
This patch extends support to Habana HPU devices.
"""
import torch
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer


def is_hpu_available():
    """
    Check if Habana HPU is available.
    
    Returns:
        bool: True if HPU is available, False otherwise
    """
    try:
        import habana_frameworks.torch as ht
        # Try to check if HPU devices are available
        if hasattr(ht.hpu, 'is_available'):
            return ht.hpu.is_available()
        elif hasattr(ht.hpu, 'device_count'):
            return ht.hpu.device_count() > 0
        else:
            # If we can import, assume it's available
            return True
    except ImportError:
        return False


def patch_fp8_quantizer_for_hpu():
    """
    Patch FineGrainedFP8HfQuantizer to support HPU devices.
    
    This modifies the validate_environment method to accept HPU as a valid device.
    """
    original_validate = FineGrainedFP8HfQuantizer.validate_environment
    
    def patched_validate_environment(self, *args, **kwargs):
        """
        Patched version that accepts HPU in addition to GPU/XPU.
        """
        # Import here to avoid circular dependency
        from transformers.utils.import_utils import is_accelerate_available, is_torch_available, is_torch_xpu_available
        
        if not is_torch_available():
            raise ImportError(
                "Using fp8 quantization requires torch >= 2.1.0"
                "Please install the latest version of torch ( pip install --upgrade torch )"
            )

        if not is_accelerate_available():
            raise ImportError("Loading an FP8 quantized model requires accelerate (`pip install accelerate`)")

        if kwargs.get("from_tf", False) or kwargs.get("from_flax", False):
            raise ValueError(
                "Converting into FP8 weights from tf/flax weights is currently not supported, "
                "please make sure the weights are in PyTorch format."
            )

        # ========== PATCHED: Add HPU support ==========
        has_accelerator = (
            torch.cuda.is_available() or 
            is_torch_xpu_available() or 
            is_hpu_available()  # ← Added HPU support
        )
        
        if not has_accelerator:
            raise RuntimeError(
                "No GPU, XPU, or HPU found. An accelerator is needed for FP8 quantization. "
                "Supported: CUDA GPU, Intel XPU, Habana HPU"
            )
        # ========== End of patch ==========

        # Skip CUDA compute capability check for non-CUDA devices
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            major, minor = compute_capability
            if (major < 8) or (major == 8 and minor < 9):
                raise ValueError(
                    "FP8 quantized models is only supported on GPUs with compute capability >= 8.9 (e.g 4090/H100)"
                    f", actual = `{major}.{minor}`"
                )

        # Rest of the original validation (device_map check, etc.)
        device_map = kwargs.get("device_map")
        if device_map is None:
            # Don't warn for HPU
            if torch.cuda.is_available() or is_torch_xpu_available():
                from transformers.utils import logging
                logger = logging.get_logger(__name__)
                logger.warning_once(
                    "You have loaded an FP8 model on CPU and have a CUDA or XPU device available, make sure to set "
                    "your model on a GPU or XPU device in order to run your model. To remove this warning, "
                    "pass device_map = 'cuda' or 'xpu'. "
                )
        elif device_map is not None:
            if (
                not self.pre_quantized
                and isinstance(device_map, dict)
                and ("cpu" in device_map.values() or "disk" in device_map.values())
            ):
                raise ValueError(
                    "You are attempting to load an FP8 model with a device_map that contains a cpu/disk device."
                    "This is not supported when the model is quantized on the fly. "
                    "Please use a quantized checkpoint or remove the cpu/disk device from the device_map."
                )
    
    FineGrainedFP8HfQuantizer.validate_environment = patched_validate_environment
    print("✅ [FP8 Quantizer Patch] Extended FP8 quantizer to support Habana HPU")


# Auto-apply patch when module is imported
patch_fp8_quantizer_for_hpu()



