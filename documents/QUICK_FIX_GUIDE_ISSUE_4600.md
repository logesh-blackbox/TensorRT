# Quick Fix Guide: TensorRT QDQ Optimizer Error

## Problem
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

## Quick Solutions (Try in Order)

### ✅ Solution 1: Use Model Fixer + Builder (Recommended)

```bash
# Step 1: Fix the model
python tools/qdq_model_fixer.py \
    --input your_model.onnx \
    --output model_fixed.onnx \
    --all --verbose

# Step 2: Build with fallback
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx model_fixed.onnx \
    --engine model.engine \
    --fp16 --enable-fallback --verbose
```

### ✅ Solution 2: trtexec with FP16 Fallback

```bash
trtexec --onnx=your_model.onnx \
    --int8 --fp16 \
    --workspace=8192 \
    --saveEngine=model.engine \
    --verbose
```

### ✅ Solution 3: trtexec with Timing Cache

```bash
# First run (creates cache)
trtexec --onnx=your_model.onnx \
    --int8 --fp16 \
    --timingCacheFile=timing.cache \
    --saveEngine=model.engine

# Retry if failed
trtexec --onnx=your_model.onnx \
    --int8 --fp16 \
    --timingCacheFile=timing.cache \
    --saveEngine=model.engine
```

### ✅ Solution 4: Adjust Tactic Sources

```bash
trtexec --onnx=your_model.onnx \
    --int8 --fp16 \
    --tacticSources=-CUDNN,+CUBLAS,+CUBLAS_LT \
    --workspace=8192 \
    --saveEngine=model.engine
```

### ✅ Solution 5: Reduce Optimization Level

```bash
trtexec --onnx=your_model.onnx \
    --int8 --fp16 \
    --builderOptimizationLevel=3 \
    --workspace=8192 \
    --saveEngine=model.engine
```

## Installation

```bash
# Install required packages
pip install tensorrt onnx onnx-graphsurgeon numpy

# Optional: for model simplification
pip install onnxsim
```

## Tool Locations

- **Model Fixer**: `tools/qdq_model_fixer.py`
- **Engine Builder**: `samples/python/qdq_model_builder/build_qdq_engine.py`
- **Full Guide**: `documents/troubleshooting_qdq_optimizer_errors.md`

## Common Issues

### Issue: "No module named 'tensorrt'"
```bash
pip install tensorrt
```

### Issue: "No module named 'onnx_graphsurgeon'"
```bash
pip install onnx-graphsurgeon
```

### Issue: Still failing after all solutions
1. Check TensorRT version: `python -c "import tensorrt; print(tensorrt.__version__)"`
2. Upgrade to TensorRT 8.6+ or 10.x
3. Report issue with logs: `trtexec ... --verbose 2>&1 | tee build.log`

## Best Practice

**Always use this workflow**:
```bash
# 1. Analyze model
python tools/qdq_model_fixer.py --input model.onnx --analyze-only

# 2. Fix model
python tools/qdq_model_fixer.py --input model.onnx --output fixed.onnx --all

# 3. Build engine
python samples/python/qdq_model_builder/build_qdq_engine.py \
    --onnx fixed.onnx --engine model.engine \
    --fp16 --enable-fallback --validate --benchmark
```

## Need Help?

- Full documentation: `documents/ISSUE_4600_RESOLUTION.md`
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues

---
**Quick Tip**: For Orin/Jetson, always use `--fp16` flag with INT8 models!
