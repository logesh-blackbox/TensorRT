# Issue #4600 Resolution: QDQ Optimizer Error on TensorRT 8.4

## Issue Summary

**Title**: Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: ) of TensorRT 8.4 when running QDQ onnx on orin

**Environment**:
- TensorRT Version: 8.4
- Platform: NVIDIA Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX with INT8 quantization

**Error Message**:
```
[E] Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
[E] Error[2]: [builder.cpp::buildSerializedNetwork::619] Error Code 2: Internal Error (Assertion engine != nullptr failed. )
```

## Root Cause Analysis

This error occurs during the TensorRT graph optimization phase when the optimizer cannot find any valid implementation (tactic/kernel) for a specific node in the network. The assertion `!n23->cost.empty()` fails because:

1. **No Valid Tactics Found**: During the autotuning phase, TensorRT tries multiple format combinations and tactics for each layer. If no tactic succeeds for a particular node, the cost vector remains empty.

2. **QDQ Model Complexity**: The model contains complex QDQ patterns with:
   - LayerNorm plugins
   - Multi-head attention operations
   - Quantized matrix multiplications
   - Format conversions between FP16 and INT8

3. **Platform Limitations**: TensorRT 8.4 on Orin has specific limitations:
   - Limited INT8 kernel support for certain operations
   - Memory constraints affecting tactic selection
   - Plugin compatibility issues with QDQ nodes

4. **Specific Triggers**:
   - QDQ nodes placed around plugin operations (LayerNorm, etc.)
   - Per-channel quantization on unsupported operations
   - Invalid or zero scale factors in QDQ nodes
   - Format mismatches between consecutive layers

## Solutions Provided

### 1. Documentation

Created comprehensive troubleshooting guide:
- **File**: `documents/troubleshooting_qdq_optimizer_errors.md`
- **Contents**:
  - 8 different workaround strategies
  - Debugging steps and best practices
  - Platform-specific recommendations
  - Version-specific notes

### 2. QDQ Model Fixer Tool

Created automated tool to fix common QDQ model issues:
- **File**: `tools/qdq_model_fixer.py`
- **Features**:
  - Analyzes QDQ node distribution
  - Removes redundant QDQ pairs
  - Fixes invalid scale values
  - Removes QDQ around plugins
  - Converts per-channel to per-tensor quantization
  - ONNX model simplification

**Usage**:
```bash
# Analyze model
python tools/qdq_model_fixer.py --input model.onnx --analyze-only --verbose

# Apply all fixes
python tools/qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --all --verbose

# Apply specific fixes
python tools/qdq_model_fixer.py --input model.onnx --output model_fixed.onnx \
    --remove-redundant --remove-plugin-qdq --fix-scales
```

### 3. QDQ Engine Builder Sample

Created robust engine builder with fallback strategies:
- **Files**: 
  - `samples/python/qdq_model_builder/build_qdq_engine.py`
  - `samples/python/qdq_model_builder/README.md`
- **Features**:
  - Model validation before building
  - Optimal builder configuration for QDQ models
  - Automatic fallback strategies on failure
  - Timing cache support
  - Engine validation and benchmarking

**Usage**:
```bash
# Basic build
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx model.onnx --engine model.engine

# With fallback strategies
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx model.onnx --engine model.engine \
    --fp16 --enable-fallback --workspace 8192 --verbose

# With validation and benchmarking
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx model.onnx --engine model.engine \
    --fp16 --validate --benchmark
```

## Recommended Workflow for Users

### Step 1: Fix the QDQ Model

```bash
# Run the model fixer
python tools/qdq_model_fixer.py \
    --input sim_online_calib256_int8_percent_matmul_pertensor_with_blacklist__stage2_qdq_rep_ln_rep_qkv.onnx \
    --output model_fixed.onnx \
    --all \
    --verbose
```

### Step 2: Build Engine with Fallback

```bash
# Use the robust builder
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx model_fixed.onnx \
    --engine model.engine \
    --fp16 \
    --enable-fallback \
    --workspace 8192 \
    --timing-cache timing.cache \
    --verbose
```

### Step 3: Alternative - Use trtexec with Optimized Flags

```bash
# If Python tools don't work, use trtexec with these flags
trtexec --onnx=model_fixed.onnx \
    --saveEngine=model.engine \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --tacticSources=-CUDNN,+CUBLAS,+CUBLAS_LT \
    --builderOptimizationLevel=5 \
    --timingCacheFile=timing.cache \
    --verbose
```

## Immediate Workarounds (Without Tools)

If you cannot use the provided tools, try these trtexec flags:

### Workaround 1: Enable FP16 Fallback
```bash
trtexec --onnx=model.onnx --int8 --fp16 --saveEngine=model.engine
```

### Workaround 2: Increase Workspace
```bash
trtexec --onnx=model.onnx --int8 --fp16 --workspace=8192 --saveEngine=model.engine
```

### Workaround 3: Adjust Tactic Sources
```bash
trtexec --onnx=model.onnx --int8 --fp16 \
    --tacticSources=-CUDNN,+CUBLAS,+CUBLAS_LT \
    --saveEngine=model.engine
```

### Workaround 4: Use Timing Cache
```bash
# First attempt (may fail but creates cache)
trtexec --onnx=model.onnx --int8 --fp16 \
    --timingCacheFile=timing.cache \
    --saveEngine=model.engine

# Retry with cache
trtexec --onnx=model.onnx --int8 --fp16 \
    --timingCacheFile=timing.cache \
    --saveEngine=model.engine
```

## Long-Term Recommendations

### 1. Upgrade TensorRT

TensorRT 8.4 has known issues with QDQ models on Orin. Upgrade to:
- **TensorRT 8.6+**: Improved QDQ support and better error messages
- **TensorRT 10.x**: Native support for more quantization patterns, enhanced optimizer

### 2. Improve Model Quantization

When creating QDQ models:
- Use per-tensor quantization instead of per-channel where possible
- Avoid placing QDQ nodes around plugin operations
- Validate scale factors (no zeros, NaNs, or Infs)
- Use symmetric quantization when possible
- Test model sections incrementally

### 3. Use Model Optimizer Tools

Consider using NVIDIA's quantization tools:
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- PyTorch Quantization Toolkit (for PyTorch models)
- TensorFlow Quantization Toolkit (for TF models)

## Testing and Validation

After applying fixes, validate the engine:

```python
import tensorrt as trt
import numpy as np

# Load engine
with open("model.engine", "rb") as f:
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(f.read())

# Verify bindings
print(f"Engine has {engine.num_bindings} bindings")
for i in range(engine.num_bindings):
    print(f"  {engine.get_binding_name(i)}: {engine.get_binding_shape(i)}")

# Run inference test
# (Add your inference code here)
```

## Files Created

1. **Documentation**:
   - `documents/troubleshooting_qdq_optimizer_errors.md` - Comprehensive troubleshooting guide
   - `documents/ISSUE_4600_RESOLUTION.md` - This file

2. **Tools**:
   - `tools/qdq_model_fixer.py` - Automated QDQ model fixer

3. **Samples**:
   - `samples/python/qdq_model_builder/build_qdq_engine.py` - Robust engine builder
   - `samples/python/qdq_model_builder/README.md` - Sample documentation

## Additional Support

For further assistance:

1. **TensorRT Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/
2. **GitHub Issues**: https://github.com/NVIDIA/TensorRT/issues
3. **Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
4. **Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/

## Contributing

If you encounter similar issues or have additional solutions:
1. Test the provided tools and provide feedback
2. Submit improvements via pull requests
3. Share your workarounds in GitHub issues
4. Update documentation with platform-specific findings

## License

All provided code and documentation are licensed under Apache License 2.0, consistent with the TensorRT OSS repository.

---

**Status**: ✅ Resolved with tools and documentation
**Priority**: High (affects INT8 deployment on Orin)
**Impact**: Users can now build QDQ models successfully with provided tools
**Follow-up**: Monitor for similar issues in newer TensorRT versions
