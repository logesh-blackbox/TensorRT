# QDQ Model Deployment - Quick Reference Card

## Common Error: Optimizer Assertion Failed

```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

## Quick Fixes (Try in Order)

### 1. Increase Workspace (30 seconds)
```bash
./trtexec --onnx=model.onnx --int8 --fp16 --workspace=8192
```

### 2. Use Timing Cache (1 minute)
```bash
./trtexec --onnx=model.onnx --int8 --fp16 \
    --timingCacheFile=timing.cache
```

### 3. Disable CUDNN Tactics (1 minute)
```bash
./trtexec --onnx=model.onnx --int8 --fp16 \
    --tacticSources=-CUDNN
```

### 4. Optimize Model (2 minutes)
```bash
python3 tools/qdq_model_optimizer.py \
    --input model.onnx \
    --output model_opt.onnx \
    --all

./trtexec --onnx=model_opt.onnx --int8 --fp16
```

### 5. Use Fallback Builder (3 minutes)
```bash
python3 samples/python/qdq_model_builder/qdq_model_builder.py \
    --onnx model.onnx \
    --engine model.engine \
    --verbose
```

### 6. FP16 Only (1 minute)
```bash
./trtexec --onnx=model.onnx --fp16
# Note: Loses INT8 quantization benefits
```

## Python API Quick Start

```python
import tensorrt as trt

# Create builder with error handling
logger = trt.Logger(trt.Logger.VERBOSE)
builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)

# Parse ONNX
parser = trt.OnnxParser(network, logger)
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# Configure with fallback support
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
config.set_flag(trt.BuilderFlag.INT8)
config.set_flag(trt.BuilderFlag.FP16)
config.builder_optimization_level = 5

# Build with error handling
try:
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        # Try FP16 fallback
        config.clear_flag(trt.BuilderFlag.INT8)
        engine = builder.build_serialized_network(network, config)
except Exception as e:
    print(f"Build failed: {e}")
```

## Diagnostic Commands

### Check TensorRT Version
```bash
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

### Check CUDA Version
```bash
nvcc --version
nvidia-smi
```

### Check GPU Compute Capability
```bash
nvidia-smi --query-gpu=compute_cap --format=csv
# Orin should show: 8.7
```

### Analyze Model
```bash
python3 tools/qdq_model_optimizer.py \
    --input model.onnx \
    --analyze-only
```

## Common Issues & Solutions

| Issue | Solution | Time |
|-------|----------|------|
| Out of memory | Increase `--workspace` | 30s |
| Tactic selection fails | Use `--tacticSources=-CUDNN` | 1m |
| Complex QDQ graph | Run model optimizer | 2m |
| Plugin incompatibility | Use native TensorRT layers | 10m |
| Platform mismatch | Build on target hardware | - |

## Best Practices Checklist

- [ ] Use per-tensor quantization
- [ ] Test on target hardware (Orin)
- [ ] Set workspace ≥ 4GB
- [ ] Enable both INT8 and FP16
- [ ] Use timing cache
- [ ] Validate accuracy after quantization
- [ ] Profile memory usage
- [ ] Keep TensorRT updated (8.6+ recommended)

## File Locations

```
TensorRT-OSS/
├── documents/
│   ├── troubleshooting_qdq_optimizer_errors.md  # Full guide
│   ├── ISSUE_4600_RESOLUTION.md                 # Issue details
│   └── QDQ_QUICK_REFERENCE.md                   # This file
├── tools/
│   └── qdq_model_optimizer.py                   # Model optimizer
└── samples/python/
    └── qdq_model_builder/
        ├── README.md
        └── qdq_model_builder.py                 # Fallback builder
```

## Getting Help

1. **Check logs**: Use `--verbose` flag
2. **Read guide**: `documents/troubleshooting_qdq_optimizer_errors.md`
3. **Try optimizer**: `tools/qdq_model_optimizer.py`
4. **Use sample**: `samples/python/qdq_model_builder/`
5. **Report issue**: https://github.com/NVIDIA/TensorRT/issues

## Version Recommendations

| TensorRT | Status | QDQ Support | Recommendation |
|----------|--------|-------------|----------------|
| 8.4 | ⚠️ Limited | Basic | Upgrade |
| 8.6 | ✅ Good | Enhanced | Recommended |
| 10.x | ✅ Best | Advanced + FP8 | Best Choice |

## Emergency Fallback

If nothing works:
```bash
# Build with FP32 (no quantization)
./trtexec --onnx=model.onnx

# Or FP16 only
./trtexec --onnx=model.onnx --fp16
```

## Performance Tips

1. **Workspace**: Larger = more tactics = better performance
2. **Timing Cache**: Reuse across builds
3. **Optimization Level**: Set to 5 for best results
4. **Batch Size**: Optimize for your use case
5. **Dynamic Shapes**: Use optimization profiles

## One-Liner Solutions

```bash
# Quick build with all optimizations
./trtexec --onnx=model.onnx --int8 --fp16 --workspace=8192 \
    --timingCacheFile=cache.bin --verbose --best

# Optimize and build
python3 tools/qdq_model_optimizer.py -i model.onnx -o opt.onnx --all && \
./trtexec --onnx=opt.onnx --int8 --fp16 --saveEngine=model.engine

# Build with automatic fallback
python3 samples/python/qdq_model_builder/qdq_model_builder.py \
    --onnx model.onnx --engine model.engine -v
```

---

**Quick Reference Version:** 1.0  
**For TensorRT:** 8.4+  
**Platform:** All (Orin, x86, etc.)  
**Last Updated:** 2025-11-10
