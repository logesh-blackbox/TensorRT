# QDQ Model Builder Sample

This sample demonstrates best practices for building TensorRT engines from QDQ (Quantize-Dequantize) ONNX models, with specific focus on avoiding optimizer errors like the "cost.empty()" assertion failure.

## Description

This sample shows how to:
- Load and validate QDQ ONNX models
- Configure TensorRT builder for INT8 precision
- Handle common QDQ model issues
- Build engines with proper error handling
- Benchmark and validate INT8 inference

## Prerequisites

```bash
pip install tensorrt onnx onnx-graphsurgeon numpy
```

## How does this sample work?

The sample includes several components:

1. **Model Validation**: Checks QDQ model structure before building
2. **Builder Configuration**: Sets up TensorRT builder with optimal settings for QDQ models
3. **Error Handling**: Implements fallback strategies when build fails
4. **Performance Testing**: Validates accuracy and performance of INT8 engine

## Running the sample

### Basic usage:

```bash
python build_qdq_engine.py --onnx model_qdq.onnx --engine model.engine
```

### With custom builder options:

```bash
python build_qdq_engine.py \
    --onnx model_qdq.onnx \
    --engine model.engine \
    --workspace 8192 \
    --fp16 \
    --verbose
```

### With fallback strategies:

```bash
python build_qdq_engine.py \
    --onnx model_qdq.onnx \
    --engine model.engine \
    --enable-fallback \
    --timing-cache timing.cache
```

## Command line arguments

- `--onnx`: Path to input QDQ ONNX model (required)
- `--engine`: Path to output TensorRT engine (required)
- `--workspace`: Workspace size in MB (default: 4096)
- `--fp16`: Enable FP16 precision in addition to INT8
- `--verbose`: Enable verbose logging
- `--enable-fallback`: Enable fallback strategies on build failure
- `--timing-cache`: Path to timing cache file
- `--validate`: Validate engine accuracy after build
- `--benchmark`: Run performance benchmark

## Troubleshooting

### Issue: "Assertion !n23->cost.empty() failed"

**Solution 1**: Enable FP16 fallback
```bash
python build_qdq_engine.py --onnx model.onnx --engine model.engine --fp16
```

**Solution 2**: Increase workspace
```bash
python build_qdq_engine.py --onnx model.onnx --engine model.engine --workspace 8192
```

**Solution 3**: Use timing cache
```bash
python build_qdq_engine.py --onnx model.onnx --engine model.engine --timing-cache cache.bin
```

### Issue: Build fails with specific layers

Use the QDQ model fixer tool first:
```bash
python ../../tools/qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --all
python build_qdq_engine.py --onnx model_fixed.onnx --engine model.engine
```

## Additional resources

- [TensorRT Developer Guide - Working with INT8](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [QDQ Model Troubleshooting Guide](../../../documents/troubleshooting_qdq_optimizer_errors.md)

## License

Apache License 2.0
