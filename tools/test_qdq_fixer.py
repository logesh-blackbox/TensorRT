#!/usr/bin/env python3
"""
Test script for QDQ Model Fixer
Creates a sample QDQ model and tests the fixer functionality

Author: TensorRT Team
License: Apache 2.0
"""

import sys
import os
import tempfile
import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    print("Error: Please install onnx")
    print("  pip install onnx")
    sys.exit(1)


def create_sample_qdq_model(output_path: str):
    """
    Create a sample ONNX model with QDQ nodes for testing
    
    Args:
        output_path: Path to save the model
    """
    print("Creating sample QDQ model...")
    
    # Create input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 1000])
    
    # Create scale and zero-point initializers for quantization
    scale_init = numpy_helper.from_array(np.array([0.1], dtype=np.float32), name='scale1')
    zp_init = numpy_helper.from_array(np.array([0], dtype=np.uint8), name='zp1')
    
    scale_init2 = numpy_helper.from_array(np.array([0.05], dtype=np.float32), name='scale2')
    zp_init2 = numpy_helper.from_array(np.array([0], dtype=np.uint8), name='zp2')
    
    scale_init3 = numpy_helper.from_array(np.array([0.08], dtype=np.float32), name='scale3')
    zp_init3 = numpy_helper.from_array(np.array([0], dtype=np.uint8), name='zp3')
    
    # Create weight initializers
    weight1 = numpy_helper.from_array(
        np.random.randn(64, 3, 3, 3).astype(np.float32), 
        name='weight1'
    )
    bias1 = numpy_helper.from_array(
        np.random.randn(64).astype(np.float32), 
        name='bias1'
    )
    
    weight2 = numpy_helper.from_array(
        np.random.randn(1000, 64).astype(np.float32), 
        name='weight2'
    )
    bias2 = numpy_helper.from_array(
        np.random.randn(1000).astype(np.float32), 
        name='bias2'
    )
    
    # Create nodes with QDQ pattern
    nodes = [
        # Input quantization
        helper.make_node('QuantizeLinear', ['input', 'scale1', 'zp1'], ['input_q'], name='quant1'),
        helper.make_node('DequantizeLinear', ['input_q', 'scale1', 'zp1'], ['input_dq'], name='dequant1'),
        
        # Conv layer
        helper.make_node('Conv', ['input_dq', 'weight1', 'bias1'], ['conv1_out'], 
                        name='conv1',
                        kernel_shape=[3, 3],
                        pads=[1, 1, 1, 1],
                        strides=[2, 2]),
        
        # Redundant QDQ pair (this should be removed by fixer)
        helper.make_node('QuantizeLinear', ['conv1_out', 'scale2', 'zp2'], ['conv1_q'], name='quant2'),
        helper.make_node('DequantizeLinear', ['conv1_q', 'scale2', 'zp2'], ['conv1_dq'], name='dequant2'),
        
        # ReLU
        helper.make_node('Relu', ['conv1_dq'], ['relu1_out'], name='relu1'),
        
        # Global Average Pool
        helper.make_node('GlobalAveragePool', ['relu1_out'], ['gap_out'], name='gap'),
        
        # Flatten
        helper.make_node('Flatten', ['gap_out'], ['flatten_out'], name='flatten', axis=1),
        
        # Output quantization
        helper.make_node('QuantizeLinear', ['flatten_out', 'scale3', 'zp3'], ['flatten_q'], name='quant3'),
        helper.make_node('DequantizeLinear', ['flatten_q', 'scale3', 'zp3'], ['flatten_dq'], name='dequant3'),
        
        # FC layer
        helper.make_node('Gemm', ['flatten_dq', 'weight2', 'bias2'], ['output'], name='fc1'),
    ]
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        'sample_qdq_model',
        [input_tensor],
        [output_tensor],
        [scale_init, zp_init, scale_init2, zp_init2, scale_init3, zp_init3,
         weight1, bias1, weight2, bias2]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='qdq_test')
    model.opset_import[0].version = 13
    
    # Save model
    onnx.save(model, output_path)
    print(f"Sample model saved to: {output_path}")
    
    return output_path


def test_fixer():
    """Test the QDQ fixer functionality"""
    print("\n" + "="*60)
    print("QDQ Model Fixer Test")
    print("="*60 + "\n")
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample model
        input_model = os.path.join(tmpdir, "sample_qdq_model.onnx")
        create_sample_qdq_model(input_model)
        
        # Import the fixer
        try:
            from qdq_model_fixer import QDQModelFixer
        except ImportError:
            print("Error: Could not import qdq_model_fixer")
            print("Make sure qdq_model_fixer.py is in the same directory")
            return False
        
        # Test 1: Analyze model
        print("\n" + "-"*60)
        print("Test 1: Analyzing model")
        print("-"*60)
        fixer = QDQModelFixer(input_model)
        stats = fixer.analyze_model()
        fixer.print_statistics(stats)
        
        assert stats['quantize_nodes'] > 0, "Should have QuantizeLinear nodes"
        assert stats['dequantize_nodes'] > 0, "Should have DequantizeLinear nodes"
        print("✓ Analysis test passed")
        
        # Test 2: Remove redundant QDQ
        print("\n" + "-"*60)
        print("Test 2: Removing redundant QDQ pairs")
        print("-"*60)
        initial_nodes = len(fixer.graph.node)
        removed = fixer.remove_redundant_qdq()
        final_nodes = len(fixer.graph.node)
        
        print(f"Initial nodes: {initial_nodes}")
        print(f"Removed QDQ pairs: {removed}")
        print(f"Final nodes: {final_nodes}")
        assert removed > 0, "Should remove at least one redundant QDQ pair"
        assert final_nodes < initial_nodes, "Node count should decrease"
        print("✓ Redundant QDQ removal test passed")
        
        # Test 3: Validate model
        print("\n" + "-"*60)
        print("Test 3: Validating model")
        print("-"*60)
        is_valid = fixer.validate_model()
        assert is_valid, "Model should be valid after modifications"
        print("✓ Validation test passed")
        
        # Test 4: Save model
        print("\n" + "-"*60)
        print("Test 4: Saving model")
        print("-"*60)
        output_model = os.path.join(tmpdir, "sample_qdq_model_fixed.onnx")
        fixer.save_model(output_model)
        assert os.path.exists(output_model), "Output model should exist"
        
        # Verify saved model can be loaded
        loaded_model = onnx.load(output_model)
        onnx.checker.check_model(loaded_model)
        print("✓ Save and load test passed")
        
        # Test 5: Compare model sizes
        print("\n" + "-"*60)
        print("Test 5: Comparing model sizes")
        print("-"*60)
        input_size = os.path.getsize(input_model)
        output_size = os.path.getsize(output_model)
        print(f"Original model size: {input_size:,} bytes")
        print(f"Fixed model size: {output_size:,} bytes")
        print(f"Size reduction: {input_size - output_size:,} bytes ({(1 - output_size/input_size)*100:.1f}%)")
        print("✓ Size comparison test passed")
        
        print("\n" + "="*60)
        print("All tests passed! ✓")
        print("="*60 + "\n")
        
        return True


def main():
    """Main test function"""
    try:
        success = test_fixer()
        return 0 if success else 1
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
