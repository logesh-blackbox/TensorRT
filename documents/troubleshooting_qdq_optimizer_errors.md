# Troubleshooting QDQ Optimizer Errors in TensorRT

## Issue: Error[2]: [optimizer.cpp::match::959] Internal Error (Assertion !n23->cost.empty() failed)

### Problem Description

This error occurs during TensorRT engine building when the optimizer cannot find a valid implementation (tactic) for a node in a QDQ (Quantize-Dequantize) ONNX model. The error typically manifests as:

```
[E] Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
[E] Error[2]: [builder.cpp::buildSerializedNetwork::619] Error Code 2: Internal Error (Assertion engine != nullptr failed. )
```

### Root Cause

The optimizer fails to find any valid kernel implementation for a specific node during the graph optimization phase. This can happen due to:

1. **Unsupported layer configurations** in INT8 mode
2. **Plugin compatibility issues** with QDQ models
3. **Format/precision mismatches** between layers
4. **Memory constraints** preventing certain tactics from being selected
5. **Platform-specific limitations** (e.g., Orin vs. x86)

### Workarounds and Solutions

#### Solution 1: Simplify QDQ Model

Remove unnecessary QDQ nodes and simplify the quantization scheme:

```python
import onnx
from onnx import numpy_helper
import onnx_graphsurgeon as gs

# Load the model
graph = gs.import_onnx(onnx.load("model_qdq.onnx"))

# Remove redundant QDQ pairs
graph.cleanup()
graph.toposort()

# Export simplified model
onnx.save(gs.export_onnx(graph), "model_qdq_simplified.onnx")
```

#### Solution 2: Adjust Builder Configuration

Modify trtexec flags to provide more flexibility to the optimizer:

```bash
# Increase workspace size
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --verbose \
    --dumpProfile=true \
    --builderOptimizationLevel=5 \
    --avgRuns=10

# Alternative: Use explicit precision mode
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --precisionConstraints=obey \
    --workspace=8192 \
    --verbose
```

#### Solution 3: Use Timing Cache

Create and use a timing cache to help the optimizer:

```bash
# First build (may fail but creates cache)
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --timingCacheFile=timing.cache \
    --verbose

# Retry with cache
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --timingCacheFile=timing.cache \
    --verbose
```

#### Solution 4: Disable Problematic Tactics

Use tactic sources to exclude problematic implementations:

```bash
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --tacticSources=-CUDNN,-CUBLAS_LT \
    --verbose
```

#### Solution 5: Update TensorRT Version

TensorRT 8.4 is an older version. Consider upgrading to TensorRT 8.6+ or 10.x:

```bash
# Check current version
dpkg -l | grep tensorrt

# Upgrade to latest TensorRT
# Follow instructions at: https://developer.nvidia.com/tensorrt
```

#### Solution 6: Modify Plugin Usage

If using custom plugins (like LayerNorm), ensure they support INT8:

```cpp
// In your plugin implementation, ensure INT8 support
bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, 
                                int nbInputs, int nbOutputs) noexcept override
{
    // Add INT8 support
    if (inOut[pos].format != TensorFormat::kLINEAR)
        return false;
    
    // Allow INT8, FP16, and FP32
    return (inOut[pos].type == DataType::kFLOAT || 
            inOut[pos].type == DataType::kHALF ||
            inOut[pos].type == DataType::kINT8);
}
```

#### Solution 7: Use Native TensorRT Layers

Replace custom plugins with native TensorRT layers when possible:

```python
import onnx
from onnx import helper

# Replace custom LayerNorm plugin with native InstanceNormalization
# or use TensorRT's native normalization layers
```

### Debugging Steps

#### Step 1: Enable Verbose Logging

```bash
export CUDA_MODULE_LOADING=LAZY
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --dumpLayerInfo \
    --exportLayerInfo=layer_info.json \
    2>&1 | tee build.log
```

#### Step 2: Identify Problematic Layer

Search the log for the last successfully processed layer before the error:

```bash
grep "Autotuning format combination" build.log | tail -20
grep "Computing costs for" build.log | tail -10
```

#### Step 3: Simplify Model Incrementally

Use ONNX GraphSurgeon to isolate the problematic subgraph:

```python
import onnx_graphsurgeon as gs
import onnx

graph = gs.import_onnx(onnx.load("model.onnx"))

# Find the problematic node (e.g., node 247 based on log)
# Remove nodes after it to isolate the issue
nodes_to_keep = []
for node in graph.nodes:
    if "Reshape_247" in node.name:
        break
    nodes_to_keep.append(node)

# Create subgraph
# ... (implementation depends on specific model)
```

#### Step 4: Check Platform Compatibility

Verify that your model is compatible with Orin:

```bash
# Check CUDA compute capability
nvidia-smi --query-gpu=compute_cap --format=csv

# Orin should report: 8.7
# Ensure your model targets the correct SM architecture
```

### Best Practices for QDQ Models

1. **Use Per-Tensor Quantization** instead of per-channel when possible
2. **Avoid mixing INT8 and FP16** in the same layer
3. **Test on target hardware** early in development
4. **Use TensorRT Model Optimizer** for quantization:
   ```bash
   pip install nvidia-modelopt
   ```
5. **Validate accuracy** after quantization
6. **Profile memory usage** to ensure sufficient resources

### Python API Example

```python
import tensorrt as trt
import numpy as np

# Create builder with explicit configuration
logger = trt.Logger(trt.Logger.VERBOSE)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Parse ONNX model
with open("model.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for error in range(parser.num_errors):
            print(parser.get_error(error))

# Configure builder
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB

# Enable INT8 and FP16
config.set_flag(trt.BuilderFlag.INT8)
config.set_flag(trt.BuilderFlag.FP16)

# Increase optimization level
config.builder_optimization_level = 5

# Set tactic sources (exclude problematic ones if needed)
# config.set_tactic_sources(trt.TacticSource.CUBLAS | trt.TacticSource.CUDNN)

# Build engine with error handling
try:
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build engine")
        # Try fallback strategies here
    else:
        with open("model.engine", "wb") as f:
            f.write(serialized_engine)
        print("Engine built successfully")
except Exception as e:
    print(f"Build failed with error: {e}")
```

### Additional Resources

- [TensorRT Developer Guide - INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [ONNX-TensorRT Parser](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

### Reporting Issues

If the issue persists after trying these solutions:

1. Simplify your model to a minimal reproducible example
2. Collect verbose logs with `--verbose` flag
3. Report to [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
4. Include:
   - TensorRT version
   - CUDA version
   - Platform (Orin, x86, etc.)
   - ONNX model (or simplified version)
   - Complete error log
   - Steps to reproduce

### Version-Specific Notes

#### TensorRT 8.4 (Issue Context)
- Known issues with complex QDQ graphs on Orin
- Recommend upgrading to 8.6+ for better QDQ support

#### TensorRT 8.6+
- Improved QDQ support
- Better plugin compatibility
- Enhanced error messages

#### TensorRT 10.x
- Native support for FP8 quantization
- Improved optimizer robustness
- Better handling of complex graphs

---

**Last Updated:** 2025-11-10  
**Applies To:** TensorRT 8.4+ on Jetson Orin and other platforms
