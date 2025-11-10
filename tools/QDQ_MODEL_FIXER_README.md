# QDQ Model Fixer for TensorRT

A utility tool to diagnose and fix QDQ (Quantize-Dequantize) ONNX models that encounter optimizer errors in TensorRT, specifically addressing Issue #4600.

## Problem Statement

When building TensorRT engines from QDQ ONNX models (especially on TensorRT 8.4 with Orin), you may encounter:

```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
```

This tool helps diagnose and fix such models.

## Installation

### Prerequisites

```bash
pip install onnx numpy
```

### Optional (for model simplification)

```bash
pip install onnx-simplifier
```

## Usage

### 1. Analyze Model

First, analyze your model to understand potential issues:

```bash
python qdq_model_fixer.py --input model.onnx --analyze-only
```

**Output:**
```
============================================================
MODEL ANALYSIS
============================================================
Total nodes: 1247
QuantizeLinear nodes: 156
DequantizeLinear nodes: 158
Estimated QDQ pairs: 156
Custom plugins: 12

Top 10 layer types:
  MatMul: 234
  Add: 189
  DequantizeLinear: 158
  QuantizeLinear: 156
  ...

Problematic patterns found: 23
  - Consecutive DQ->Q pattern at node_123
  - QDQ before plugin NvLayerNormPlugin at node_456
  ...
============================================================
```

### 2. Apply All Fixes (Recommended)

Apply all available fixes to maximize compatibility:

```bash
python qdq_model_fixer.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --all
```

This will:
- Remove redundant QDQ pairs
- Convert per-channel to per-tensor quantization
- Simplify the model (if onnx-simplifier is installed)
- Update to opset 13

### 3. Apply Specific Fixes

#### Remove Redundant QDQ Pairs

```bash
python qdq_model_fixer.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --remove-redundant-qdq
```

#### Convert to Per-Tensor Quantization

Per-tensor quantization is more compatible with TensorRT 8.4:

```bash
python qdq_model_fixer.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --per-tensor
```

#### Simplify Model

```bash
python qdq_model_fixer.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --simplify
```

#### Update Opset Version

```bash
python qdq_model_fixer.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --opset 13
```

### 4. Build TensorRT Engine

After fixing the model, build the engine:

```bash
trtexec --onnx=model_fixed.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --saveEngine=engine.trt \
    --verbose
```

## Features

### 1. Model Analysis
- Counts QDQ nodes and pairs
- Identifies custom plugins
- Detects problematic patterns
- Provides layer type statistics

### 2. Redundant QDQ Removal
Removes patterns like:
```
Input -> QuantizeLinear -> DequantizeLinear -> Next Layer
```
Simplified to:
```
Input -> Next Layer
```

### 3. Per-Channel to Per-Tensor Conversion
Converts per-channel quantization (which may have limited support) to per-tensor quantization (better compatibility).

### 4. Model Simplification
Uses onnx-simplifier to:
- Fold constants
- Eliminate dead code
- Simplify subgraphs
- Reduce model complexity

### 5. Opset Management
Updates model to use a specific ONNX opset version for better compatibility.

## Command-Line Options

```
usage: qdq_model_fixer.py [-h] --input INPUT [--output OUTPUT]
                          [--analyze-only] [--all]
                          [--remove-redundant-qdq] [--per-tensor]
                          [--simplify] [--opset OPSET] [--verbose]

optional arguments:
  -h, --help            show this help message and exit
  --input INPUT, -i INPUT
                        Input ONNX model path
  --output OUTPUT, -o OUTPUT
                        Output ONNX model path
  --analyze-only        Only analyze the model without modifications
  --all                 Apply all fixes
  --remove-redundant-qdq
                        Remove redundant QDQ pairs
  --per-tensor          Convert per-channel to per-tensor quantization
  --simplify            Simplify the model
  --opset OPSET         Target opset version (default: 13)
  --verbose, -v         Verbose output
```

## Examples

### Example 1: Quick Fix

```bash
# Analyze
python qdq_model_fixer.py -i model.onnx --analyze-only

# Fix with all optimizations
python qdq_model_fixer.py -i model.onnx -o model_fixed.onnx --all

# Build engine
trtexec --onnx=model_fixed.onnx --int8 --fp16 --saveEngine=engine.trt
```

### Example 2: Conservative Fix

```bash
# Only remove redundant QDQ pairs
python qdq_model_fixer.py \
    -i model.onnx \
    -o model_fixed.onnx \
    --remove-redundant-qdq \
    --verbose
```

### Example 3: Maximum Compatibility

```bash
# Apply all fixes for maximum compatibility
python qdq_model_fixer.py \
    -i model.onnx \
    -o model_fixed.onnx \
    --all \
    --opset 13 \
    --verbose

# Build with conservative settings
trtexec --onnx=model_fixed.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --noTF32 \
    --tacticSources=-CUDNN,-CUBLAS,+CUBLAS_LT \
    --saveEngine=engine.trt \
    --verbose
```

## Troubleshooting

### Issue: "Model validation failed"

**Solution:** The fixes may have introduced incompatibilities. Try applying fixes individually:

```bash
# Try each fix separately
python qdq_model_fixer.py -i model.onnx -o model_v1.onnx --remove-redundant-qdq
python qdq_model_fixer.py -i model.onnx -o model_v2.onnx --per-tensor
python qdq_model_fixer.py -i model.onnx -o model_v3.onnx --simplify
```

### Issue: "Still getting optimizer error"

**Solutions:**

1. **Upgrade TensorRT** (most effective):
   ```bash
   pip install tensorrt>=8.6.0
   ```

2. **Increase workspace**:
   ```bash
   trtexec --onnx=model_fixed.onnx --int8 --fp16 --workspace=16384
   ```

3. **Try different tactic sources**:
   ```bash
   trtexec --onnx=model_fixed.onnx --int8 --fp16 --tacticSources=+CUDNN,+CUBLAS,+CUBLAS_LT
   ```

4. **Use timing cache**:
   ```bash
   trtexec --onnx=model_fixed.onnx --int8 --fp16 --timingCacheFile=timing.cache
   ```

### Issue: "onnx-simplifier not found"

**Solution:**
```bash
pip install onnx-simplifier
```

Or skip simplification:
```bash
python qdq_model_fixer.py -i model.onnx -o model_fixed.onnx --remove-redundant-qdq --per-tensor
```

## Best Practices

1. **Always analyze first**: Use `--analyze-only` to understand your model
2. **Backup original model**: Keep a copy of your original ONNX file
3. **Test incrementally**: Apply fixes one at a time if `--all` fails
4. **Validate accuracy**: After fixing, verify model accuracy hasn't degraded
5. **Use latest TensorRT**: Upgrade to TensorRT 8.6+ for best results

## Integration with Workflow

### Training to Deployment Pipeline

```bash
# 1. Train and export QDQ model
python train.py --output model.onnx

# 2. Analyze model
python qdq_model_fixer.py -i model.onnx --analyze-only

# 3. Fix model
python qdq_model_fixer.py -i model.onnx -o model_fixed.onnx --all

# 4. Build TensorRT engine
trtexec --onnx=model_fixed.onnx --int8 --fp16 --saveEngine=engine.trt

# 5. Validate accuracy
python validate_accuracy.py --engine engine.trt
```

## Limitations

- Cannot fix issues in closed-source TensorRT core optimizer
- Some complex models may still fail after fixes
- Per-tensor conversion may slightly impact accuracy
- Requires valid ONNX model as input

## Related Resources

- [Issue #4600 Fix Documentation](../documents/issue_4600_qdq_optimizer_fix.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [ONNX Operators](https://github.com/onnx/onnx/blob/main/docs/Operators.md)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)

## Contributing

If you find additional patterns that cause issues or have fixes to suggest, please contribute to the TensorRT OSS repository.

## License

Apache 2.0 - See LICENSE file for details
