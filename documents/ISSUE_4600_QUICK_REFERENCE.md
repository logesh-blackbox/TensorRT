# Issue #4600 Quick Reference Card

## Error Signature
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

## Quick Fix (3 Steps)

### 1. Analyze
```bash
cd /vercel/sandbox/tools
python qdq_model_fixer.py --input your_model.onnx --analyze-only
```

### 2. Fix
```bash
python qdq_model_fixer.py --input your_model.onnx --output fixed.onnx --all
```

### 3. Build
```bash
trtexec --onnx=fixed.onnx --int8 --fp16 --workspace=8192 --saveEngine=engine.trt
```

## Alternative Quick Fixes

### Option A: Upgrade TensorRT (Recommended)
```bash
pip install tensorrt>=8.6.0
```

### Option B: Adjust Build Flags
```bash
trtexec --onnx=model.onnx \
    --int8 --fp16 \
    --workspace=8192 \
    --tacticSources=-CUDNN,-CUBLAS,+CUBLAS_LT \
    --noTF32
```

### Option C: Simplify Model
```bash
pip install onnx-simplifier
python -c "
import onnx
from onnxsim import simplify
model = onnx.load('model.onnx')
model_simp, check = simplify(model)
onnx.save(model_simp, 'model_simp.onnx')
"
```

## Common Causes
- ✗ Redundant QDQ pairs
- ✗ Per-channel quantization
- ✗ Complex plugin interactions
- ✗ Unsupported format combinations

## Tool Options

| Flag | Purpose |
|------|---------|
| `--analyze-only` | Just analyze, don't modify |
| `--all` | Apply all fixes |
| `--remove-redundant-qdq` | Remove Q→DQ patterns |
| `--per-tensor` | Convert to per-tensor quant |
| `--simplify` | Simplify model graph |
| `--opset N` | Update to opset N |

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Still fails after fix | Upgrade to TRT 8.6+ |
| Validation error | Try fixes individually |
| Accuracy drop | Use `--remove-redundant-qdq` only |
| Tool not found | `pip install onnx numpy` |

## Documentation Links

- **Full Guide**: `/vercel/sandbox/documents/issue_4600_qdq_optimizer_fix.md`
- **Tool Docs**: `/vercel/sandbox/tools/QDQ_MODEL_FIXER_README.md`
- **Summary**: `/vercel/sandbox/documents/ISSUE_4600_SOLUTION_SUMMARY.md`

## One-Liner Solutions

```bash
# Complete fix pipeline
python tools/qdq_model_fixer.py -i model.onnx -o fixed.onnx --all && \
trtexec --onnx=fixed.onnx --int8 --fp16 --saveEngine=engine.trt

# Conservative fix
python tools/qdq_model_fixer.py -i model.onnx -o fixed.onnx --remove-redundant-qdq

# Maximum compatibility
python tools/qdq_model_fixer.py -i model.onnx -o fixed.onnx --all --opset 13 && \
trtexec --onnx=fixed.onnx --int8 --fp16 --workspace=16384 --noTF32
```

## Success Checklist

- [ ] Model analyzed successfully
- [ ] Fixes applied without errors
- [ ] ONNX validation passed
- [ ] TensorRT engine built
- [ ] Inference runs correctly
- [ ] Accuracy validated

## Need Help?

1. Run test: `python tools/test_qdq_fixer.py`
2. Check logs with `--verbose` flag
3. Try fixes one at a time
4. Report issue with full logs

---
**Last Updated**: 2025-11-10  
**TensorRT Version**: 8.4+ (8.6+ recommended)  
**Platform**: All (especially Orin)
