#!/usr/bin/env python3
"""
QDQ Model Fixer for TensorRT

This utility helps diagnose and fix common issues with QDQ (Quantize-Dequantize) ONNX models
that cause TensorRT optimizer errors, particularly the "cost.empty()" assertion failure.

Usage:
    python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx [options]

Author: NVIDIA TensorRT Team
License: Apache 2.0
"""

import argparse
import sys
from typing import List, Set, Tuple
import numpy as np

try:
    import onnx
    from onnx import numpy_helper
    import onnx_graphsurgeon as gs
except ImportError:
    print("Error: Required packages not installed.")
    print("Please install: pip install onnx onnx-graphsurgeon")
    sys.exit(1)


class QDQModelFixer:
    """Utility class to fix common QDQ model issues"""
    
    def __init__(self, model_path: str, verbose: bool = False):
        self.model_path = model_path
        self.verbose = verbose
        self.graph = None
        self.fixes_applied = []
        
    def load_model(self):
        """Load ONNX model"""
        if self.verbose:
            print(f"Loading model from {self.model_path}")
        
        try:
            model = onnx.load(self.model_path)
            onnx.checker.check_model(model)
            self.graph = gs.import_onnx(model)
            
            if self.verbose:
                print(f"Model loaded successfully")
                print(f"  Nodes: {len(self.graph.nodes)}")
                print(f"  Inputs: {len(self.graph.inputs)}")
                print(f"  Outputs: {len(self.graph.outputs)}")
            
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def analyze_qdq_nodes(self) -> dict:
        """Analyze QDQ node distribution and patterns"""
        stats = {
            'quantize_nodes': 0,
            'dequantize_nodes': 0,
            'qdq_pairs': 0,
            'orphan_q': 0,
            'orphan_dq': 0,
            'invalid_scales': 0,
            'zero_scales': 0,
        }
        
        q_nodes = []
        dq_nodes = []
        
        for node in self.graph.nodes:
            if node.op == "QuantizeLinear":
                stats['quantize_nodes'] += 1
                q_nodes.append(node)
                
                # Check scale validity
                if len(node.inputs) >= 2:
                    scale_tensor = node.inputs[1]
                    if isinstance(scale_tensor, gs.Constant):
                        scale_val = scale_tensor.values
                        if np.any(scale_val == 0):
                            stats['zero_scales'] += 1
                        if np.any(np.isnan(scale_val)) or np.any(np.isinf(scale_val)):
                            stats['invalid_scales'] += 1
                            
            elif node.op == "DequantizeLinear":
                stats['dequantize_nodes'] += 1
                dq_nodes.append(node)
                
                # Check scale validity
                if len(node.inputs) >= 2:
                    scale_tensor = node.inputs[1]
                    if isinstance(scale_tensor, gs.Constant):
                        scale_val = scale_tensor.values
                        if np.any(scale_val == 0):
                            stats['zero_scales'] += 1
                        if np.any(np.isnan(scale_val)) or np.any(np.isinf(scale_val)):
                            stats['invalid_scales'] += 1
        
        # Count QDQ pairs
        for q_node in q_nodes:
            if q_node.outputs:
                output = q_node.outputs[0]
                if output.outputs:
                    for consumer in output.outputs:
                        if consumer.op == "DequantizeLinear":
                            stats['qdq_pairs'] += 1
                            break
        
        if self.verbose:
            print("\nQDQ Analysis:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
        
        return stats
    
    def remove_redundant_qdq_pairs(self) -> int:
        """Remove Q->DQ pairs that cancel each other out"""
        removed = 0
        
        nodes_to_remove = []
        
        for node in self.graph.nodes:
            if node.op == "QuantizeLinear" and node.outputs:
                output = node.outputs[0]
                
                # Check if only consumer is a DQ node
                if len(output.outputs) == 1 and output.outputs[0].op == "DequantizeLinear":
                    dq_node = output.outputs[0]
                    
                    # Check if scales match
                    if len(node.inputs) >= 2 and len(dq_node.inputs) >= 2:
                        q_scale = node.inputs[1]
                        dq_scale = dq_node.inputs[1]
                        
                        if isinstance(q_scale, gs.Constant) and isinstance(dq_scale, gs.Constant):
                            if np.allclose(q_scale.values, dq_scale.values):
                                # Bypass the Q->DQ pair
                                dq_output = dq_node.outputs[0]
                                q_input = node.inputs[0]
                                
                                # Reconnect consumers
                                for consumer in dq_output.outputs:
                                    for i, inp in enumerate(consumer.inputs):
                                        if inp == dq_output:
                                            consumer.inputs[i] = q_input
                                
                                nodes_to_remove.extend([node, dq_node])
                                removed += 1
        
        # Remove marked nodes
        for node in nodes_to_remove:
            if node in self.graph.nodes:
                node.outputs.clear()
                node.inputs.clear()
        
        if removed > 0:
            self.graph.cleanup()
            self.fixes_applied.append(f"Removed {removed} redundant QDQ pairs")
            if self.verbose:
                print(f"Removed {removed} redundant QDQ pairs")
        
        return removed
    
    def remove_qdq_around_plugins(self, plugin_ops: List[str] = None) -> int:
        """Remove QDQ nodes around plugin operations that may not support INT8"""
        if plugin_ops is None:
            plugin_ops = [
                "LayerNormalization",
                "InstanceNormalization",
                "GroupNormalization",
            ]
        
        removed = 0
        
        for node in self.graph.nodes:
            if node.op in plugin_ops:
                # Remove DQ before plugin
                for i, inp in enumerate(node.inputs):
                    if inp.inputs and len(inp.inputs) > 0:
                        producer = inp.inputs[0]
                        if producer.op == "DequantizeLinear":
                            # Bypass DQ
                            node.inputs[i] = producer.inputs[0]
                            producer.outputs.clear()
                            removed += 1
                
                # Remove Q after plugin
                for out in node.outputs:
                    if out.outputs:
                        consumers = list(out.outputs)
                        for consumer in consumers:
                            if consumer.op == "QuantizeLinear":
                                # Bypass Q
                                q_output = consumer.outputs[0] if consumer.outputs else None
                                if q_output:
                                    for next_consumer in q_output.outputs:
                                        for j, inp in enumerate(next_consumer.inputs):
                                            if inp == q_output:
                                                next_consumer.inputs[j] = out
                                consumer.outputs.clear()
                                removed += 1
        
        if removed > 0:
            self.graph.cleanup()
            self.fixes_applied.append(f"Removed {removed} QDQ nodes around plugins")
            if self.verbose:
                print(f"Removed {removed} QDQ nodes around plugins")
        
        return removed
    
    def fix_invalid_scales(self) -> int:
        """Fix invalid scale values (zero, NaN, Inf)"""
        fixed = 0
        
        for node in self.graph.nodes:
            if node.op in ["QuantizeLinear", "DequantizeLinear"]:
                if len(node.inputs) >= 2:
                    scale_tensor = node.inputs[1]
                    
                    if isinstance(scale_tensor, gs.Constant):
                        scale_val = scale_tensor.values
                        original_scale = scale_val.copy()
                        
                        # Fix zero scales
                        if np.any(scale_val == 0):
                            scale_val = np.where(scale_val == 0, 1e-5, scale_val)
                            fixed += 1
                        
                        # Fix NaN/Inf scales
                        if np.any(np.isnan(scale_val)) or np.any(np.isinf(scale_val)):
                            scale_val = np.where(np.isnan(scale_val) | np.isinf(scale_val), 1.0, scale_val)
                            fixed += 1
                        
                        # Update if changed
                        if not np.array_equal(original_scale, scale_val):
                            scale_tensor.values = scale_val
        
        if fixed > 0:
            self.fixes_applied.append(f"Fixed {fixed} invalid scale values")
            if self.verbose:
                print(f"Fixed {fixed} invalid scale values")
        
        return fixed
    
    def convert_per_channel_to_per_tensor(self, target_ops: List[str] = None) -> int:
        """Convert per-channel quantization to per-tensor for problematic ops"""
        if target_ops is None:
            target_ops = ["Conv", "Gemm", "MatMul"]
        
        converted = 0
        
        for node in self.graph.nodes:
            if node.op in target_ops:
                # Check inputs for per-channel quantization
                for inp in node.inputs:
                    if inp.inputs and len(inp.inputs) > 0:
                        producer = inp.inputs[0]
                        if producer.op == "DequantizeLinear" and len(producer.inputs) >= 2:
                            scale_tensor = producer.inputs[1]
                            
                            if isinstance(scale_tensor, gs.Constant):
                                scale_val = scale_tensor.values
                                
                                # Check if per-channel (multi-dimensional scale)
                                if scale_val.ndim > 0 and scale_val.size > 1:
                                    # Convert to per-tensor (use mean)
                                    new_scale = np.mean(scale_val)
                                    scale_tensor.values = np.array([new_scale], dtype=scale_val.dtype)
                                    converted += 1
                                    
                                    # Also update axis attribute if present
                                    if hasattr(producer, 'attrs') and 'axis' in producer.attrs:
                                        del producer.attrs['axis']
        
        if converted > 0:
            self.fixes_applied.append(f"Converted {converted} per-channel to per-tensor quantization")
            if self.verbose:
                print(f"Converted {converted} per-channel to per-tensor quantization")
        
        return converted
    
    def simplify_model(self) -> bool:
        """Apply ONNX simplification"""
        try:
            import onnxsim
            
            if self.verbose:
                print("Applying ONNX simplification...")
            
            model = gs.export_onnx(self.graph)
            model_simp, check = onnxsim.simplify(model)
            
            if check:
                self.graph = gs.import_onnx(model_simp)
                self.fixes_applied.append("Applied ONNX simplification")
                if self.verbose:
                    print("ONNX simplification successful")
                return True
            else:
                if self.verbose:
                    print("ONNX simplification failed validation")
                return False
                
        except ImportError:
            if self.verbose:
                print("onnxsim not installed, skipping simplification")
            return False
        except Exception as e:
            if self.verbose:
                print(f"Error during simplification: {e}")
            return False
    
    def save_model(self, output_path: str) -> bool:
        """Save fixed model"""
        try:
            self.graph.cleanup()
            self.graph.toposort()
            
            model = gs.export_onnx(self.graph)
            onnx.checker.check_model(model)
            onnx.save(model, output_path)
            
            if self.verbose:
                print(f"\nModel saved to {output_path}")
                print(f"Fixes applied: {len(self.fixes_applied)}")
                for fix in self.fixes_applied:
                    print(f"  - {fix}")
            
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Fix QDQ ONNX models for TensorRT compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx
  
  # Apply all fixes with verbose output
  python qdq_model_fixer.py -i model.onnx -o model_fixed.onnx --all --verbose
  
  # Only remove redundant QDQ pairs
  python qdq_model_fixer.py -i model.onnx -o model_fixed.onnx --remove-redundant
  
  # Analyze model without fixing
  python qdq_model_fixer.py -i model.onnx --analyze-only
        """
    )
    
    parser.add_argument("-i", "--input", required=True, help="Input ONNX model path")
    parser.add_argument("-o", "--output", help="Output ONNX model path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    # Fix options
    parser.add_argument("--all", action="store_true", help="Apply all fixes")
    parser.add_argument("--remove-redundant", action="store_true", help="Remove redundant QDQ pairs")
    parser.add_argument("--remove-plugin-qdq", action="store_true", help="Remove QDQ around plugins")
    parser.add_argument("--fix-scales", action="store_true", help="Fix invalid scale values")
    parser.add_argument("--per-tensor", action="store_true", help="Convert per-channel to per-tensor")
    parser.add_argument("--simplify", action="store_true", help="Apply ONNX simplification")
    
    # Analysis
    parser.add_argument("--analyze-only", action="store_true", help="Only analyze, don't fix")
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.analyze_only and not args.output:
        parser.error("--output is required unless --analyze-only is specified")
    
    # Create fixer
    fixer = QDQModelFixer(args.input, verbose=args.verbose)
    
    # Load model
    if not fixer.load_model():
        return 1
    
    # Analyze
    stats = fixer.analyze_qdq_nodes()
    
    if args.analyze_only:
        print("\nAnalysis complete. No fixes applied.")
        return 0
    
    # Apply fixes
    if args.all or args.remove_redundant:
        fixer.remove_redundant_qdq_pairs()
    
    if args.all or args.remove_plugin_qdq:
        fixer.remove_qdq_around_plugins()
    
    if args.all or args.fix_scales:
        fixer.fix_invalid_scales()
    
    if args.all or args.per_tensor:
        fixer.convert_per_channel_to_per_tensor()
    
    if args.all or args.simplify:
        fixer.simplify_model()
    
    # Save model
    if fixer.fixes_applied:
        if fixer.save_model(args.output):
            print("\nSuccess! Model fixed and saved.")
            return 0
        else:
            print("\nError: Failed to save model.")
            return 1
    else:
        print("\nNo fixes were applied. Model unchanged.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
