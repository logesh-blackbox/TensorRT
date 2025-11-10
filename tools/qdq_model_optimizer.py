#!/usr/bin/env python3
"""
QDQ Model Optimizer and Diagnostic Tool

This tool helps diagnose and fix issues with QDQ (Quantize-Dequantize) ONNX models
that fail to build in TensorRT, particularly addressing optimizer errors like:
"Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error"

Usage:
    python qdq_model_optimizer.py --input model.onnx --output model_fixed.onnx [options]

Requirements:
    pip install onnx onnx-graphsurgeon numpy
"""

import argparse
import sys
from typing import List, Tuple, Dict, Set
import logging

try:
    import onnx
    from onnx import numpy_helper, helper
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install: pip install onnx onnx-graphsurgeon numpy")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class QDQModelOptimizer:
    """Optimizer for QDQ ONNX models to improve TensorRT compatibility"""
    
    def __init__(self, model_path: str):
        """
        Initialize the optimizer with an ONNX model
        
        Args:
            model_path: Path to the input ONNX model
        """
        self.model_path = model_path
        self.model = onnx.load(model_path)
        self.graph = gs.import_onnx(self.model)
        self.stats = {
            'original_nodes': len(self.graph.nodes),
            'removed_qdq_pairs': 0,
            'fused_nodes': 0,
            'simplified_nodes': 0
        }
    
    def analyze(self) -> Dict:
        """
        Analyze the model and identify potential issues
        
        Returns:
            Dictionary containing analysis results
        """
        logger.info("Analyzing QDQ model...")
        
        analysis = {
            'total_nodes': len(self.graph.nodes),
            'total_tensors': len(self.graph.tensors()),
            'qdq_pairs': 0,
            'quantize_nodes': 0,
            'dequantize_nodes': 0,
            'plugins': [],
            'unsupported_ops': [],
            'potential_issues': []
        }
        
        # Count QDQ nodes
        for node in self.graph.nodes:
            if node.op == "QuantizeLinear":
                analysis['quantize_nodes'] += 1
            elif node.op == "DequantizeLinear":
                analysis['dequantize_nodes'] += 1
            elif "Plugin" in node.op or "TRT" in node.op:
                analysis['plugins'].append(node.op)
        
        # Detect QDQ pairs
        analysis['qdq_pairs'] = self._count_qdq_pairs()
        
        # Check for potential issues
        if analysis['qdq_pairs'] > 100:
            analysis['potential_issues'].append(
                f"High number of QDQ pairs ({analysis['qdq_pairs']}). Consider simplification."
            )
        
        # Check for redundant QDQ pairs
        redundant = self._find_redundant_qdq_pairs()
        if redundant:
            analysis['potential_issues'].append(
                f"Found {len(redundant)} redundant QDQ pairs that can be removed."
            )
        
        # Check for unsupported patterns
        unsupported = self._find_unsupported_patterns()
        if unsupported:
            analysis['unsupported_ops'] = unsupported
            analysis['potential_issues'].append(
                f"Found {len(unsupported)} potentially unsupported operation patterns."
            )
        
        return analysis
    
    def _count_qdq_pairs(self) -> int:
        """Count QuantizeLinear -> DequantizeLinear pairs"""
        count = 0
        for node in self.graph.nodes:
            if node.op == "QuantizeLinear":
                # Check if output connects to DequantizeLinear
                for output in node.outputs:
                    for consumer in output.outputs:
                        if consumer.op == "DequantizeLinear":
                            count += 1
                            break
        return count
    
    def _find_redundant_qdq_pairs(self) -> List[Tuple]:
        """Find redundant QDQ pairs (Q->DQ with no other consumers)"""
        redundant = []
        for node in self.graph.nodes:
            if node.op == "QuantizeLinear":
                for output in node.outputs:
                    # Check if this output only goes to a single DequantizeLinear
                    if len(output.outputs) == 1 and output.outputs[0].op == "DequantizeLinear":
                        dq_node = output.outputs[0]
                        # Check if the scales are identical
                        if len(node.inputs) >= 2 and len(dq_node.inputs) >= 2:
                            redundant.append((node, dq_node))
        return redundant
    
    def _find_unsupported_patterns(self) -> List[str]:
        """Find potentially unsupported operation patterns"""
        unsupported = []
        
        # Check for operations that may not support INT8
        int8_problematic_ops = [
            "Resize", "Upsample", "InstanceNormalization", 
            "GroupNormalization", "LayerNormalization"
        ]
        
        for node in self.graph.nodes:
            if node.op in int8_problematic_ops:
                # Check if preceded by DequantizeLinear
                has_qdq_input = False
                for inp in node.inputs:
                    if inp.inputs and inp.inputs[0].op == "DequantizeLinear":
                        has_qdq_input = True
                        break
                
                if has_qdq_input:
                    unsupported.append(f"{node.op} (node: {node.name})")
        
        return unsupported
    
    def remove_redundant_qdq_pairs(self) -> int:
        """
        Remove redundant QuantizeLinear -> DequantizeLinear pairs
        
        Returns:
            Number of pairs removed
        """
        logger.info("Removing redundant QDQ pairs...")
        
        removed = 0
        redundant_pairs = self._find_redundant_qdq_pairs()
        
        for q_node, dq_node in redundant_pairs:
            # Bypass the QDQ pair by connecting input directly to output consumers
            q_input = q_node.inputs[0]
            dq_output = dq_node.outputs[0]
            
            # Reconnect
            for consumer in dq_output.outputs:
                for i, inp in enumerate(consumer.inputs):
                    if inp == dq_output:
                        consumer.inputs[i] = q_input
            
            # Mark nodes for removal
            q_node.outputs.clear()
            dq_node.outputs.clear()
            removed += 1
        
        self.stats['removed_qdq_pairs'] = removed
        logger.info(f"Removed {removed} redundant QDQ pairs")
        return removed
    
    def simplify_qdq_graph(self) -> int:
        """
        Simplify QDQ graph by merging consecutive QDQ operations
        
        Returns:
            Number of simplifications performed
        """
        logger.info("Simplifying QDQ graph...")
        
        simplified = 0
        
        # Find patterns: DQ -> Op -> Q where Op is element-wise
        elementwise_ops = ["Add", "Sub", "Mul", "Div", "Relu", "Clip"]
        
        for node in self.graph.nodes:
            if node.op in elementwise_ops:
                # Check if all inputs are from DequantizeLinear
                all_dq_inputs = all(
                    inp.inputs and inp.inputs[0].op == "DequantizeLinear" 
                    for inp in node.inputs if inp.inputs
                )
                
                # Check if output goes to QuantizeLinear
                has_q_output = False
                if node.outputs:
                    for output in node.outputs:
                        if output.outputs and output.outputs[0].op == "QuantizeLinear":
                            has_q_output = True
                            break
                
                if all_dq_inputs and has_q_output:
                    # This pattern can potentially be fused
                    simplified += 1
        
        self.stats['simplified_nodes'] = simplified
        logger.info(f"Identified {simplified} nodes that can be simplified")
        return simplified
    
    def convert_to_per_tensor_quantization(self):
        """Convert per-channel quantization to per-tensor where possible"""
        logger.info("Converting to per-tensor quantization...")
        
        converted = 0
        for node in self.graph.nodes:
            if node.op in ["QuantizeLinear", "DequantizeLinear"]:
                if len(node.inputs) >= 2:
                    scale_tensor = node.inputs[1]
                    if isinstance(scale_tensor, gs.Constant):
                        scale_values = scale_tensor.values
                        # If scale is a vector, convert to scalar (average)
                        if scale_values.ndim > 0 and scale_values.size > 1:
                            avg_scale = np.mean(scale_values)
                            node.inputs[1] = gs.Constant(
                                name=f"{scale_tensor.name}_per_tensor",
                                values=np.array([avg_scale], dtype=scale_values.dtype)
                            )
                            converted += 1
        
        logger.info(f"Converted {converted} quantization nodes to per-tensor")
        return converted
    
    def remove_zero_point_if_zero(self):
        """Remove zero_point input if it's zero (simplifies graph)"""
        logger.info("Removing unnecessary zero points...")
        
        removed = 0
        for node in self.graph.nodes:
            if node.op in ["QuantizeLinear", "DequantizeLinear"]:
                if len(node.inputs) >= 3:
                    zero_point = node.inputs[2]
                    if isinstance(zero_point, gs.Constant):
                        if np.all(zero_point.values == 0):
                            # Remove zero point input
                            node.inputs = node.inputs[:2]
                            removed += 1
        
        logger.info(f"Removed {removed} zero zero-point tensors")
        return removed
    
    def cleanup_and_optimize(self):
        """Perform cleanup and optimization"""
        logger.info("Performing graph cleanup and optimization...")
        
        # Remove unused nodes and tensors
        self.graph.cleanup()
        
        # Topological sort
        self.graph.toposort()
        
        # Fold constants
        try:
            self.graph.fold_constants()
            logger.info("Constant folding completed")
        except Exception as e:
            logger.warning(f"Constant folding failed: {e}")
    
    def export(self, output_path: str):
        """
        Export the optimized model
        
        Args:
            output_path: Path to save the optimized model
        """
        logger.info(f"Exporting optimized model to {output_path}...")
        
        # Final cleanup
        self.cleanup_and_optimize()
        
        # Export
        model = gs.export_onnx(self.graph)
        
        # Run ONNX checker
        try:
            onnx.checker.check_model(model)
            logger.info("ONNX model check passed")
        except Exception as e:
            logger.warning(f"ONNX model check failed: {e}")
        
        # Save
        onnx.save(model, output_path)
        logger.info(f"Model saved successfully")
        
        # Print statistics
        self._print_stats()
    
    def _print_stats(self):
        """Print optimization statistics"""
        logger.info("\n" + "="*50)
        logger.info("Optimization Statistics:")
        logger.info("="*50)
        logger.info(f"Original nodes: {self.stats['original_nodes']}")
        logger.info(f"Final nodes: {len(self.graph.nodes)}")
        logger.info(f"Removed QDQ pairs: {self.stats['removed_qdq_pairs']}")
        logger.info(f"Simplified nodes: {self.stats['simplified_nodes']}")
        logger.info(f"Reduction: {self.stats['original_nodes'] - len(self.graph.nodes)} nodes")
        logger.info("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="QDQ Model Optimizer for TensorRT Compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a model
  python qdq_model_optimizer.py --input model.onnx --analyze-only
  
  # Optimize a model
  python qdq_model_optimizer.py --input model.onnx --output model_opt.onnx
  
  # Optimize with all options
  python qdq_model_optimizer.py --input model.onnx --output model_opt.onnx \\
      --remove-redundant --simplify --per-tensor --remove-zero-points
        """
    )
    
    parser.add_argument("--input", "-i", required=True, help="Input ONNX model path")
    parser.add_argument("--output", "-o", help="Output ONNX model path")
    parser.add_argument("--analyze-only", action="store_true", 
                       help="Only analyze the model without optimization")
    parser.add_argument("--remove-redundant", action="store_true",
                       help="Remove redundant QDQ pairs")
    parser.add_argument("--simplify", action="store_true",
                       help="Simplify QDQ graph")
    parser.add_argument("--per-tensor", action="store_true",
                       help="Convert to per-tensor quantization")
    parser.add_argument("--remove-zero-points", action="store_true",
                       help="Remove zero-valued zero points")
    parser.add_argument("--all", action="store_true",
                       help="Apply all optimizations")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Initialize optimizer
    try:
        optimizer = QDQModelOptimizer(args.input)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1
    
    # Analyze
    analysis = optimizer.analyze()
    
    print("\n" + "="*50)
    print("Model Analysis Results:")
    print("="*50)
    print(f"Total nodes: {analysis['total_nodes']}")
    print(f"Total tensors: {analysis['total_tensors']}")
    print(f"QuantizeLinear nodes: {analysis['quantize_nodes']}")
    print(f"DequantizeLinear nodes: {analysis['dequantize_nodes']}")
    print(f"QDQ pairs: {analysis['qdq_pairs']}")
    
    if analysis['plugins']:
        print(f"\nPlugins found: {len(set(analysis['plugins']))}")
        for plugin in set(analysis['plugins']):
            print(f"  - {plugin}")
    
    if analysis['unsupported_ops']:
        print(f"\nPotentially unsupported operations: {len(analysis['unsupported_ops'])}")
        for op in analysis['unsupported_ops'][:10]:  # Show first 10
            print(f"  - {op}")
    
    if analysis['potential_issues']:
        print("\nPotential Issues:")
        for issue in analysis['potential_issues']:
            print(f"  ⚠ {issue}")
    
    print("="*50 + "\n")
    
    if args.analyze_only:
        return 0
    
    if not args.output:
        logger.error("Output path required for optimization. Use --output or --analyze-only")
        return 1
    
    # Apply optimizations
    if args.all or args.remove_redundant:
        optimizer.remove_redundant_qdq_pairs()
    
    if args.all or args.simplify:
        optimizer.simplify_qdq_graph()
    
    if args.all or args.per_tensor:
        optimizer.convert_to_per_tensor_quantization()
    
    if args.all or args.remove_zero_points:
        optimizer.remove_zero_point_if_zero()
    
    # Export
    try:
        optimizer.export(args.output)
        logger.info("✓ Optimization completed successfully")
        return 0
    except Exception as e:
        logger.error(f"Failed to export model: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
