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

Use tactic sources to control which implementations are used:

```bash
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --tacticSources=-CUDNN,+CUBLAS,+CUBLAS_LT \
    --verbose
```

#### Solution 5: Update Plugin Versions

For models using LayerNorm or other plugins, ensure you're using the latest plugin versions:

```python
import tensorrt as trt

# Register plugin library
trt.init_libnvinfer_plugins(None, "")

# Build with explicit plugin usage
builder = trt.Builder(logger)
config = builder.create_builder_config()

# Enable INT8 with calibration or explicit scales
config.set_flag(trt.BuilderFlag.INT8)
config.set_flag(trt.BuilderFlag.FP16)

# Disable problematic optimizations if needed
config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
```

#### Solution 6: Modify QDQ Placement

Adjust where QDQ nodes are placed in the model:

```python
import onnx
import onnx_graphsurgeon as gs
import numpy as np

def remove_qdq_around_plugins(graph):
    """Remove QDQ nodes around plugin operations"""
    
    plugin_ops = ["LayerNormalization", "InstanceNormalization"]
    
    for node in graph.nodes:
        if node.op in plugin_ops:
            # Check for DQ before plugin
            for inp in node.inputs:
                if inp.inputs and inp.inputs[0].op == "DequantizeLinear":
                    dq_node = inp.inputs[0]
                    # Bypass DQ node
                    node.inputs[node.inputs.index(inp)] = dq_node.inputs[0]
                    dq_node.outputs.clear()
            
            # Check for Q after plugin
            for out in node.outputs:
                if out.outputs and out.outputs[0].op == "QuantizeLinear":
                    q_node = out.outputs[0]
                    # Bypass Q node
                    for consumer in q_node.outputs[0].outputs:
                        consumer_input_idx = consumer.inputs.index(q_node.outputs[0])
                        consumer.inputs[consumer_input_idx] = out
                    q_node.outputs.clear()
    
    graph.cleanup()
    return graph

# Apply fix
graph = gs.import_onnx(onnx.load("model_qdq.onnx"))
graph = remove_qdq_around_plugins(graph)
onnx.save(gs.export_onnx(graph), "model_qdq_fixed.onnx")
```

#### Solution 7: Use Per-Tensor Quantization

Switch from per-channel to per-tensor quantization if applicable:

```python
# When exporting from PyTorch with quantization
import torch
from pytorch_quantization import nn as quant_nn
from pytorch_quantization.tensor_quant import QuantDescriptor

# Use per-tensor quantization
quant_desc_input = QuantDescriptor(calib_method='histogram', axis=None)
quant_nn.QuantConv2d.set_default_quant_desc_input(quant_desc_input)
```

#### Solution 8: Platform-Specific Build

For Orin/Jetson platforms, use platform-specific optimizations:

```bash
# Build with Jetson-specific flags
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --workspace=4096 \
    --useDLACore=0 \
    --allowGPUFallback \
    --verbose
```

### Debugging Steps

1. **Enable verbose logging:**
   ```bash
   ./trtexec --onnx=model.onnx --int8 --fp16 --verbose 2>&1 | tee build.log
   ```

2. **Identify the problematic layer:**
   Look for the last successful layer before the error in the verbose output.

3. **Simplify the model:**
   Use ONNX GraphSurgeon to isolate the problematic subgraph:
   ```python
   import onnx_graphsurgeon as gs
   import onnx
   
   graph = gs.import_onnx(onnx.load("model.onnx"))
   
   # Mark outputs at different points to isolate issue
   for i, node in enumerate(graph.nodes):
       if i == 100:  # Test first 100 nodes
           node.outputs[0].dtype = None
           graph.outputs = [node.outputs[0]]
           break
   
   onnx.save(gs.export_onnx(graph), "model_partial.onnx")
   ```

4. **Check ONNX model validity:**
   ```python
   import onnx
   
   model = onnx.load("model.onnx")
   onnx.checker.check_model(model)
   ```

5. **Visualize the model:**
   ```bash
   # Use Netron to visualize
   pip install netron
   netron model.onnx
   ```

### Best Practices for QDQ Models

1. **Use latest TensorRT version:** Upgrade to TensorRT 8.6+ or 10.x for better QDQ support
2. **Validate quantization:** Ensure QDQ nodes have valid scales and zero points
3. **Test incrementally:** Build and test model sections independently
4. **Use calibration cache:** For INT8, provide proper calibration data
5. **Monitor memory:** Ensure sufficient workspace and device memory
6. **Check plugin compatibility:** Verify all plugins support INT8 precision

### Additional Resources

- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [TensorRT Developer Guide - INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [ONNX-TensorRT Parser Documentation](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

### Reporting Issues

If the issue persists after trying these solutions:

1. Simplify the model to a minimal reproducible example
2. Collect verbose logs with `--verbose` flag
3. Note the TensorRT version, CUDA version, and platform
4. Report to [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
5. Include ONNX model (if shareable) or architecture details

### Version-Specific Notes

**TensorRT 8.4 (Issue Context):**
- Known issues with complex QDQ graphs on Orin
- Recommendation: Upgrade to TensorRT 8.6+ or 10.x

**TensorRT 8.6+:**
- Improved QDQ support
- Better plugin integration with INT8

**TensorRT 10.x:**
- Native support for more quantization patterns
- Enhanced optimizer for QDQ models
- Better error messages for debugging
