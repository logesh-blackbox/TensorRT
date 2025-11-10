#!/usr/bin/env python3
"""
QDQ Model Fixer for TensorRT
Helps diagnose and fix QDQ ONNX models that fail with optimizer errors in TensorRT 8.4

Usage:
    python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx [options]

Author: TensorRT Team
License: Apache 2.0
"""

import argparse
import sys
import os
from typing import List, Dict, Set, Tuple
import logging

try:
    import onnx
    from onnx import helper, numpy_helper
    import numpy as np
except ImportError:
    print("Error: Please install required packages:")
    print("  pip install onnx numpy")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QDQModelFixer:
    """Utility class to fix QDQ ONNX models for TensorRT compatibility"""
    
    def __init__(self, model_path: str):
        """
        Initialize the fixer with an ONNX model
        
        Args:
            model_path: Path to the ONNX model file
        """
        self.model_path = model_path
        self.model = None
        self.graph = None
        self.load_model()
        
    def load_model(self):
        """Load the ONNX model"""
        try:
            logger.info(f"Loading model from {self.model_path}")
            self.model = onnx.load(self.model_path)
            self.graph = self.model.graph
            logger.info(f"Model loaded successfully. Opset version: {self.model.opset_import[0].version}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            sys.exit(1)
    
    def analyze_model(self) -> Dict:
        """
        Analyze the model and return statistics
        
        Returns:
            Dictionary containing model statistics
        """
        stats = {
            'total_nodes': len(self.graph.node),
            'quantize_nodes': 0,
            'dequantize_nodes': 0,
            'qdq_pairs': 0,
            'custom_plugins': 0,
            'layer_types': {},
            'problematic_patterns': []
        }
        
        # Count node types
        for node in self.graph.node:
            op_type = node.op_type
            stats['layer_types'][op_type] = stats['layer_types'].get(op_type, 0) + 1
            
            if op_type == 'QuantizeLinear':
                stats['quantize_nodes'] += 1
            elif op_type == 'DequantizeLinear':
                stats['dequantize_nodes'] += 1
            elif op_type.endswith('_TRT') or 'Plugin' in op_type:
                stats['custom_plugins'] += 1
        
        # Estimate QDQ pairs
        stats['qdq_pairs'] = min(stats['quantize_nodes'], stats['dequantize_nodes'])
        
        # Check for problematic patterns
        stats['problematic_patterns'] = self._find_problematic_patterns()
        
        return stats
    
    def _find_problematic_patterns(self) -> List[str]:
        """Find patterns that might cause issues in TensorRT"""
        patterns = []
        
        # Build a map of outputs to nodes
        output_map = {}
        for node in self.graph.node:
            for output in node.output:
                output_map[output] = node
        
        # Check for consecutive QDQ operations
        for node in self.graph.node:
            if node.op_type == 'QuantizeLinear':
                for inp in node.input:
                    if inp in output_map:
                        prev_node = output_map[inp]
                        if prev_node.op_type == 'DequantizeLinear':
                            patterns.append(f"Consecutive DQ->Q pattern at {node.name}")
        
        # Check for QDQ around plugins
        for node in self.graph.node:
            if 'Plugin' in node.op_type or node.op_type.endswith('_TRT'):
                for inp in node.input:
                    if inp in output_map and output_map[inp].op_type == 'DequantizeLinear':
                        patterns.append(f"QDQ before plugin {node.op_type} at {node.name}")
        
        return patterns
    
    def remove_redundant_qdq(self) -> int:
        """
        Remove redundant QDQ pairs (Q immediately followed by DQ)
        
        Returns:
            Number of removed QDQ pairs
        """
        removed = 0
        nodes_to_remove = set()
        value_map = {}  # Maps output names to their replacement
        
        # Build output to node mapping
        output_map = {}
        for node in self.graph.node:
            for output in node.output:
                output_map[output] = node
        
        # Find Q->DQ patterns
        for i, node in enumerate(self.graph.node):
            if node.op_type == 'QuantizeLinear' and node.output[0] in output_map:
                next_nodes = [n for n in self.graph.node if node.output[0] in n.input]
                
                # Check if all consumers are DequantizeLinear
                if len(next_nodes) == 1 and next_nodes[0].op_type == 'DequantizeLinear':
                    dq_node = next_nodes[0]
                    # Map DQ output to Q input (bypass both)
                    value_map[dq_node.output[0]] = node.input[0]
                    nodes_to_remove.add(node.name)
                    nodes_to_remove.add(dq_node.name)
                    removed += 1
        
        # Remove nodes and update references
        new_nodes = []
        for node in self.graph.node:
            if node.name not in nodes_to_remove:
                # Update inputs
                new_inputs = []
                for inp in node.input:
                    new_inputs.append(value_map.get(inp, inp))
                node.ClearField('input')
                node.input.extend(new_inputs)
                new_nodes.append(node)
        
        # Update graph
        self.graph.ClearField('node')
        self.graph.node.extend(new_nodes)
        
        logger.info(f"Removed {removed} redundant QDQ pairs")
        return removed
    
    def convert_per_channel_to_per_tensor(self) -> int:
        """
        Convert per-channel quantization to per-tensor (more compatible with TRT 8.4)
        
        Returns:
            Number of converted nodes
        """
        converted = 0
        
        for node in self.graph.node:
            if node.op_type in ['QuantizeLinear', 'DequantizeLinear']:
                # Check if it has axis attribute (per-channel)
                axis_attr = None
                for attr in node.attribute:
                    if attr.name == 'axis':
                        axis_attr = attr
                        break
                
                if axis_attr is not None:
                    # Remove axis attribute to make it per-tensor
                    node.attribute.remove(axis_attr)
                    converted += 1
                    logger.debug(f"Converted {node.name} from per-channel to per-tensor")
        
        logger.info(f"Converted {converted} nodes from per-channel to per-tensor quantization")
        return converted
    
    def simplify_model(self) -> bool:
        """
        Simplify the model using ONNX simplifier if available
        
        Returns:
            True if simplification was successful
        """
        try:
            from onnxsim import simplify
            logger.info("Simplifying model...")
            
            self.model, check = simplify(self.model)
            if check:
                self.graph = self.model.graph
                logger.info("Model simplified successfully")
                return True
            else:
                logger.warning("Model simplification validation failed")
                return False
        except ImportError:
            logger.warning("onnx-simplifier not installed. Skipping simplification.")
            logger.info("Install with: pip install onnx-simplifier")
            return False
        except Exception as e:
            logger.error(f"Simplification failed: {e}")
            return False
    
    def update_opset(self, target_opset: int = 13):
        """
        Update model opset version
        
        Args:
            target_opset: Target opset version (default: 13)
        """
        current_opset = self.model.opset_import[0].version
        if current_opset != target_opset:
            logger.info(f"Updating opset from {current_opset} to {target_opset}")
            self.model.opset_import[0].version = target_opset
        else:
            logger.info(f"Model already uses opset {target_opset}")
    
    def validate_model(self) -> bool:
        """
        Validate the model
        
        Returns:
            True if model is valid
        """
        try:
            onnx.checker.check_model(self.model)
            logger.info("Model validation passed")
            return True
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return False
    
    def save_model(self, output_path: str):
        """
        Save the modified model
        
        Args:
            output_path: Path to save the model
        """
        try:
            logger.info(f"Saving model to {output_path}")
            onnx.save(self.model, output_path)
            logger.info("Model saved successfully")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            sys.exit(1)
    
    def print_statistics(self, stats: Dict):
        """Print model statistics"""
        print("\n" + "="*60)
        print("MODEL ANALYSIS")
        print("="*60)
        print(f"Total nodes: {stats['total_nodes']}")
        print(f"QuantizeLinear nodes: {stats['quantize_nodes']}")
        print(f"DequantizeLinear nodes: {stats['dequantize_nodes']}")
        print(f"Estimated QDQ pairs: {stats['qdq_pairs']}")
        print(f"Custom plugins: {stats['custom_plugins']}")
        
        print("\nTop 10 layer types:")
        sorted_layers = sorted(stats['layer_types'].items(), key=lambda x: x[1], reverse=True)
        for op_type, count in sorted_layers[:10]:
            print(f"  {op_type}: {count}")
        
        if stats['problematic_patterns']:
            print(f"\nProblematic patterns found: {len(stats['problematic_patterns'])}")
            for pattern in stats['problematic_patterns'][:5]:
                print(f"  - {pattern}")
            if len(stats['problematic_patterns']) > 5:
                print(f"  ... and {len(stats['problematic_patterns']) - 5} more")
        
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Fix QDQ ONNX models for TensorRT compatibility',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze model only
  python qdq_model_fixer.py --input model.onnx --analyze-only
  
  # Fix model with all optimizations
  python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --all
  
  # Remove redundant QDQ pairs only
  python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --remove-redundant-qdq
  
  # Convert to per-tensor quantization
  python qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --per-tensor
        """
    )
    
    parser.add_argument('--input', '-i', required=True, help='Input ONNX model path')
    parser.add_argument('--output', '-o', help='Output ONNX model path')
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze the model without modifications')
    parser.add_argument('--all', action='store_true', help='Apply all fixes')
    parser.add_argument('--remove-redundant-qdq', action='store_true', help='Remove redundant QDQ pairs')
    parser.add_argument('--per-tensor', action='store_true', help='Convert per-channel to per-tensor quantization')
    parser.add_argument('--simplify', action='store_true', help='Simplify the model')
    parser.add_argument('--opset', type=int, default=13, help='Target opset version (default: 13)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate arguments
    if not args.analyze_only and not args.output:
        parser.error("--output is required unless --analyze-only is specified")
    
    # Initialize fixer
    fixer = QDQModelFixer(args.input)
    
    # Analyze model
    stats = fixer.analyze_model()
    fixer.print_statistics(stats)
    
    if args.analyze_only:
        logger.info("Analysis complete. No modifications made.")
        return 0
    
    # Apply fixes
    modifications_made = False
    
    if args.all or args.remove_redundant_qdq:
        removed = fixer.remove_redundant_qdq()
        if removed > 0:
            modifications_made = True
    
    if args.all or args.per_tensor:
        converted = fixer.convert_per_channel_to_per_tensor()
        if converted > 0:
            modifications_made = True
    
    if args.all or args.simplify:
        if fixer.simplify_model():
            modifications_made = True
    
    if args.opset:
        fixer.update_opset(args.opset)
        modifications_made = True
    
    if not modifications_made:
        logger.warning("No modifications were made to the model")
        logger.info("Use --all or specify individual fixes to apply")
        return 1
    
    # Validate and save
    if fixer.validate_model():
        fixer.save_model(args.output)
        logger.info(f"\nSuccess! Fixed model saved to: {args.output}")
        logger.info("\nNext steps:")
        logger.info(f"  trtexec --onnx={args.output} --int8 --fp16 --verbose")
        return 0
    else:
        logger.error("Model validation failed. Not saving.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
