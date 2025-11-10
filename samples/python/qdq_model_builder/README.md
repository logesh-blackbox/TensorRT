# QDQ Model Builder Sample

This sample demonstrates how to build TensorRT engines from QDQ (Quantize-Dequantize) ONNX models with proper error handling and fallback strategies.

## Description

This sample shows:
- How to load and build QDQ ONNX models in TensorRT
- Proper error handling for optimizer failures
- Fallback strategies when INT8 build fails
- Best practices for QDQ model deployment
- Debugging techniques for optimizer errors

## How does this sample work?

The sample implements multiple strategies for building QDQ models:

1. **Primary Strategy**: Build with INT8 and FP16 enabled
2. **Fallback Strategy 1**: Build with relaxed precision constraints
3. **Fallback Strategy 2**: Build with FP16 only (no INT8)
4. **Fallback Strategy 3**: Build with increased workspace and different tactic sources

## Prerequisites

1. Install TensorRT (version 8.4 or later recommended)
2. Install required Python packages:
   ```bash
   pip install numpy onnx
   ```

## Running the sample

```bash
# Basic usage
python3 qdq_model_builder.py --onnx model.onnx --engine model.engine

# With verbose logging
python3 qdq_model_builder.py --onnx model.onnx --engine model.engine --verbose

# With custom workspace size
python3 qdq_model_builder.py --onnx model.onnx --engine model.engine --workspace 8192

# With timing cache
python3 qdq_model_builder.py --onnx model.onnx --engine model.engine --timing-cache timing.cache

# Force fallback to FP16
python3 qdq_model_builder.py --onnx model.onnx --engine model.engine --fp16-fallback
```

## Sample Output

```
[INFO] Loading ONNX model: model.onnx
[INFO] Creating TensorRT builder
[INFO] Parsing ONNX model
[INFO] Building engine with INT8 + FP16 (Strategy 1)
[INFO] Setting workspace size: 4096 MB
[INFO] Enabling INT8 and FP16 modes
[INFO] Building serialized network...
[ERROR] Build failed: Assertion !n23->cost.empty() failed
[INFO] Attempting fallback strategy 2: Relaxed precision constraints
[INFO] Building serialized network...
[SUCCESS] Engine built successfully with fallback strategy 2
[INFO] Saving engine to: model.engine
[INFO] Engine size: 45.2 MB
```

## Additional Resources

- [TensorRT Developer Guide - INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [QDQ Model Troubleshooting Guide](../../../documents/troubleshooting_qdq_optimizer_errors.md)
- [ONNX-TensorRT Parser](https://github.com/onnx/onnx-tensorrt)

## Known Issues

### Issue #4600: Optimizer Error on Orin with TensorRT 8.4

**Symptom**: `Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )`

**Workaround**: This sample implements automatic fallback strategies. If you encounter this error:
1. The sample will automatically try alternative build configurations
2. Consider upgrading to TensorRT 8.6+ for better QDQ support
3. Use the QDQ Model Optimizer tool to simplify your model:
   ```bash
   python3 ../../../tools/qdq_model_optimizer.py --input model.onnx --output model_opt.onnx --all
   ```

## License

Apache License 2.0
