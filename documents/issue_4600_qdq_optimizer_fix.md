# Fix for Issue #4600: QDQ ONNX Optimizer Error on TensorRT 8.4

## Issue Description

**Error Message:**
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
```

**Environment:**
- TensorRT Version: 8.4
- Platform: NVIDIA Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX with INT8 quantization

## Root Cause Analysis

This error occurs during the TensorRT graph optimization phase when:

1. The optimizer cannot find a valid kernel implementation (tactic) for a specific node
2. The cost vector for the node remains empty after autotuning
3. This typically happens with complex QDQ models that have:
   - Custom plugins (e.g., NvLayerNormPlugin)
   - Mixed precision operations
   - Complex fusion patterns

The error is triggered in the internal TensorRT optimizer code (closed-source) when it tries to select the best tactic for a node but finds no valid options.

## Workarounds and Solutions

### Solution 1: Simplify ONNX Model (Recommended)

Simplify the ONNX model to reduce complexity and improve compatibility:

```python
import onnx
from onnxsim import simplify

# Load your model
model = onnx.load("your_model.onnx")

# Simplify the model
model_simp, check = simplify(model)

assert check, "Simplified ONNX model could not be validated"

# Save simplified model
onnx.save(model_simp, "your_model_simplified.onnx")
```

Then build with:
```bash
trtexec --onnx=your_model_simplified.onnx --int8 --fp16 --verbose
```

### Solution 2: Adjust Builder Configuration

Modify trtexec flags to provide more flexibility to the optimizer:

```bash
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --verbose \
    --noTF32 \
    --tacticSources=-CUDNN,-CUBLAS,+CUBLAS_LT \
    --precisionConstraints=obey \
    --layerPrecisions=layer_name:fp16 \
    --skipInference
```

**Key flags:**
- `--workspace=8192`: Increase workspace memory (in MB)
- `--tacticSources`: Control which tactic sources are used
- `--noTF32`: Disable TF32 to avoid precision issues
- `--precisionConstraints=obey`: Strictly follow precision constraints

### Solution 3: Use Timing Cache

Create and use a timing cache to help the optimizer:

```bash
# First attempt - may fail but creates cache
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --saveEngine=engine.trt \
    --timingCacheFile=timing.cache \
    --verbose 2>&1 | tee build.log

# If it fails, try again with the cache
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --saveEngine=engine.trt \
    --timingCacheFile=timing.cache \
    --verbose
```

### Solution 4: Disable Problematic Plugins

If the model uses custom plugins, try disabling them:

```bash
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --plugins= \
    --verbose
```

Or rebuild the ONNX model without custom plugins by replacing them with native TensorRT layers.

### Solution 5: Update to TensorRT 8.6+ (Strongly Recommended)

TensorRT 8.4 has known issues with QDQ models on Orin. Upgrade to TensorRT 8.6 or later:

```bash
# Install TensorRT 8.6+
pip install tensorrt>=8.6.0

# Or use the latest version
pip install tensorrt
```

**Benefits of upgrading:**
- Improved QDQ support
- Better optimizer stability
- Enhanced plugin compatibility
- Bug fixes for Orin platform

### Solution 6: Modify QDQ Model Structure

If you control the model training/export process:

```python
import torch
from pytorch_quantization import nn as quant_nn
from pytorch_quantization import calib

# During model export, use per-tensor quantization instead of per-channel
# This is more compatible with TensorRT 8.4

# Example: Configure quantization
quant_nn.TensorQuantizer.use_fb_fake_quant = True

# Export with specific opset
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=13,  # Use opset 13 for better compatibility
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)
```

### Solution 7: Use Alternative Quantization Approach

Instead of QDQ, use TensorRT's native INT8 calibration:

```python
import tensorrt as trt

# Create calibrator
class MyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, data_loader, cache_file):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.data_loader = data_loader
        self.cache_file = cache_file
        # ... implement required methods

# Build engine with calibration
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = MyCalibrator(data_loader, "calibration.cache")
```

## Debugging Steps

### Step 1: Enable Verbose Logging

```bash
export TRT_LOGGER_VERBOSITY=VERBOSE
trtexec --onnx=your_model.onnx --int8 --fp16 --verbose 2>&1 | tee debug.log
```

### Step 2: Identify Problematic Layer

Look for the last successful layer before the error:

```bash
grep "Autotuning format combination" debug.log | tail -20
```

### Step 3: Visualize ONNX Model

```python
import netron
netron.start("your_model.onnx")
```

Identify complex patterns around the failing node.

### Step 4: Test Layer by Layer

Create a script to test subgraphs:

```python
import onnx
from onnx import helper

# Load model
model = onnx.load("your_model.onnx")

# Extract subgraph up to a certain layer
# This helps identify which layer causes the issue
```

## Prevention Best Practices

1. **Use Latest TensorRT Version**: Always use the latest stable TensorRT release
2. **Validate ONNX Models**: Use `onnx.checker.check_model()` before conversion
3. **Simplify Models**: Use onnx-simplifier to reduce graph complexity
4. **Test Incrementally**: Build and test models layer by layer during development
5. **Use Native Layers**: Prefer native TensorRT layers over custom plugins when possible
6. **Proper Quantization**: Follow TensorRT quantization best practices

## Additional Resources

- [TensorRT Developer Guide - INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [ONNX-TensorRT Parser](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)

## Known Issues and Limitations

- TensorRT 8.4 has limited support for complex QDQ patterns on Orin
- Some plugin combinations may not have valid tactics for all precision modes
- LayerNorm plugins may have compatibility issues with certain input formats

## Reporting Issues

If none of these solutions work, please report the issue with:

1. Complete ONNX model (or minimal reproducible example)
2. Full trtexec command and output log
3. TensorRT version and platform details
4. CUDA and cuDNN versions

## Conclusion

This issue is typically resolved by:
1. **Upgrading to TensorRT 8.6+** (most effective)
2. **Simplifying the ONNX model**
3. **Adjusting builder configuration**
4. **Using alternative quantization methods**

For production deployments on Orin, we strongly recommend using TensorRT 8.6 or later, which has significantly improved QDQ support and optimizer stability.
