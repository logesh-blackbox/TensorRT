#!/usr/bin/env python3
"""
TensorRT QDQ Model Builder Sample

This sample demonstrates best practices for building TensorRT engines from QDQ ONNX models,
with robust error handling and fallback strategies to avoid common optimizer errors.

Copyright 2024 NVIDIA Corporation
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import sys
import os
from typing import Optional, Tuple
import numpy as np

try:
    import tensorrt as trt
    import onnx
except ImportError as e:
    print(f"Error: Required package not installed: {e}")
    print("Please install: pip install tensorrt onnx")
    sys.exit(1)


# TensorRT logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class QDQEngineBuilder:
    """Builder class for QDQ ONNX models with error handling"""
    
    def __init__(self, onnx_path: str, verbose: bool = False):
        self.onnx_path = onnx_path
        self.verbose = verbose
        
        if self.verbose:
            TRT_LOGGER.min_severity = trt.Logger.VERBOSE
        
        # Initialize TensorRT plugins
        trt.init_libnvinfer_plugins(TRT_LOGGER, namespace="")
        
    def validate_qdq_model(self) -> bool:
        """Validate QDQ ONNX model structure"""
        try:
            model = onnx.load(self.onnx_path)
            onnx.checker.check_model(model)
            
            # Count QDQ nodes
            q_count = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
            dq_count = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
            
            if self.verbose:
                print(f"Model validation passed")
                print(f"  QuantizeLinear nodes: {q_count}")
                print(f"  DequantizeLinear nodes: {dq_count}")
            
            if q_count == 0 and dq_count == 0:
                print("Warning: No QDQ nodes found in model. Is this a quantized model?")
            
            return True
            
        except Exception as e:
            print(f"Model validation failed: {e}")
            return False
    
    def create_builder_config(
        self,
        workspace_mb: int = 4096,
        enable_fp16: bool = False,
        timing_cache_path: Optional[str] = None,
        optimization_level: int = 5
    ) -> Tuple[trt.Builder, trt.IBuilderConfig]:
        """Create TensorRT builder and config with optimal settings for QDQ models"""
        
        builder = trt.Builder(TRT_LOGGER)
        config = builder.create_builder_config()
        
        # Set workspace size
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
        
        # Enable INT8 mode (required for QDQ models)
        config.set_flag(trt.BuilderFlag.INT8)
        
        # Enable FP16 as fallback if requested
        if enable_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            if self.verbose:
                print("FP16 fallback enabled")
        
        # Set optimization level
        config.builder_optimization_level = optimization_level
        
        # Enable timing cache if provided
        if timing_cache_path:
            if os.path.exists(timing_cache_path):
                with open(timing_cache_path, "rb") as f:
                    cache_data = f.read()
                    cache = config.create_timing_cache(cache_data)
                    config.set_timing_cache(cache, ignore_mismatch=False)
                if self.verbose:
                    print(f"Loaded timing cache from {timing_cache_path}")
            else:
                # Create new cache
                cache = config.create_timing_cache(b"")
                config.set_timing_cache(cache, ignore_mismatch=False)
                if self.verbose:
                    print("Created new timing cache")
        
        # Enable profiling for debugging
        if self.verbose:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        
        return builder, config
    
    def build_engine(
        self,
        workspace_mb: int = 4096,
        enable_fp16: bool = False,
        timing_cache_path: Optional[str] = None,
        enable_fallback: bool = False
    ) -> Optional[trt.ICudaEngine]:
        """Build TensorRT engine from QDQ ONNX model"""
        
        # Validate model first
        if not self.validate_qdq_model():
            return None
        
        # Create builder and config
        builder, config = self.create_builder_config(
            workspace_mb=workspace_mb,
            enable_fp16=enable_fp16,
            timing_cache_path=timing_cache_path
        )
        
        # Parse ONNX model
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        if self.verbose:
            print(f"Parsing ONNX model: {self.onnx_path}")
        
        with open(self.onnx_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print("Failed to parse ONNX model")
                for error_idx in range(parser.num_errors):
                    print(f"  Error {error_idx}: {parser.get_error(error_idx)}")
                return None
        
        if self.verbose:
            print(f"ONNX model parsed successfully")
            print(f"  Network inputs: {network.num_inputs}")
            print(f"  Network outputs: {network.num_outputs}")
            print(f"  Network layers: {network.num_layers}")
        
        # Build engine
        if self.verbose:
            print("Building TensorRT engine...")
            print("This may take several minutes...")
        
        try:
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                print("Failed to build engine")
                
                if enable_fallback:
                    print("\nAttempting fallback strategies...")
                    return self._build_with_fallback(builder, network, config, enable_fp16)
                
                return None
            
            # Save timing cache if path provided
            if timing_cache_path:
                cache = config.get_timing_cache()
                with open(timing_cache_path, "wb") as f:
                    f.write(cache.serialize())
                if self.verbose:
                    print(f"Saved timing cache to {timing_cache_path}")
            
            # Deserialize engine
            runtime = trt.Runtime(TRT_LOGGER)
            engine = runtime.deserialize_cuda_engine(serialized_engine)
            
            if self.verbose:
                print("Engine built successfully")
                self._print_engine_info(engine)
            
            return engine
            
        except Exception as e:
            print(f"Error building engine: {e}")
            
            if enable_fallback:
                print("\nAttempting fallback strategies...")
                return self._build_with_fallback(builder, network, config, enable_fp16)
            
            return None
    
    def _build_with_fallback(
        self,
        builder: trt.Builder,
        network: trt.INetworkDefinition,
        config: trt.IBuilderConfig,
        fp16_already_enabled: bool
    ) -> Optional[trt.ICudaEngine]:
        """Attempt to build engine with fallback strategies"""
        
        strategies = []
        
        # Strategy 1: Enable FP16 if not already enabled
        if not fp16_already_enabled:
            strategies.append(("Enable FP16 fallback", lambda c: c.set_flag(trt.BuilderFlag.FP16)))
        
        # Strategy 2: Increase workspace
        strategies.append((
            "Increase workspace to 8GB",
            lambda c: c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8192 * (1 << 20))
        ))
        
        # Strategy 3: Disable timing cache
        strategies.append((
            "Disable timing cache",
            lambda c: c.set_timing_cache(c.create_timing_cache(b""), ignore_mismatch=True)
        ))
        
        # Strategy 4: Reduce optimization level
        strategies.append((
            "Reduce optimization level",
            lambda c: setattr(c, 'builder_optimization_level', 3)
        ))
        
        # Try each strategy
        for strategy_name, strategy_func in strategies:
            print(f"Trying: {strategy_name}")
            
            try:
                strategy_func(config)
                serialized_engine = builder.build_serialized_network(network, config)
                
                if serialized_engine is not None:
                    print(f"Success with strategy: {strategy_name}")
                    runtime = trt.Runtime(TRT_LOGGER)
                    return runtime.deserialize_cuda_engine(serialized_engine)
                    
            except Exception as e:
                print(f"  Failed: {e}")
                continue
        
        print("All fallback strategies failed")
        return None
    
    def _print_engine_info(self, engine: trt.ICudaEngine):
        """Print engine information"""
        print("\nEngine Information:")
        print(f"  Number of bindings: {engine.num_bindings}")
        print(f"  Number of optimization profiles: {engine.num_optimization_profiles}")
        
        for i in range(engine.num_bindings):
            binding_name = engine.get_binding_name(i)
            binding_shape = engine.get_binding_shape(i)
            binding_dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            
            print(f"  Binding {i}: {binding_name}")
            print(f"    Shape: {binding_shape}")
            print(f"    Dtype: {binding_dtype}")
            print(f"    Is Input: {is_input}")
    
    def save_engine(self, engine: trt.ICudaEngine, output_path: str) -> bool:
        """Save engine to file"""
        try:
            with open(output_path, "wb") as f:
                f.write(engine.serialize())
            
            if self.verbose:
                file_size_mb = os.path.getsize(output_path) / (1 << 20)
                print(f"\nEngine saved to {output_path}")
                print(f"  File size: {file_size_mb:.2f} MB")
            
            return True
            
        except Exception as e:
            print(f"Error saving engine: {e}")
            return False


def validate_engine(engine_path: str, onnx_path: str) -> bool:
    """Validate engine by comparing with ONNX model"""
    print("\nValidating engine...")
    
    try:
        # Load engine
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            engine = runtime.deserialize_cuda_engine(f.read())
        
        if engine is None:
            print("Failed to load engine")
            return False
        
        # Basic validation
        print("Engine loaded successfully")
        print(f"  Bindings: {engine.num_bindings}")
        
        # TODO: Add inference validation with sample data
        
        return True
        
    except Exception as e:
        print(f"Validation error: {e}")
        return False


def benchmark_engine(engine_path: str, iterations: int = 100) -> bool:
    """Benchmark engine performance"""
    print(f"\nBenchmarking engine ({iterations} iterations)...")
    
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        # Load engine
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            engine = runtime.deserialize_cuda_engine(f.read())
        
        if engine is None:
            print("Failed to load engine")
            return False
        
        # Create execution context
        context = engine.create_execution_context()
        
        # Allocate buffers
        bindings = []
        for i in range(engine.num_bindings):
            shape = engine.get_binding_shape(i)
            dtype = trt.nptype(engine.get_binding_dtype(i))
            size = trt.volume(shape)
            
            # Allocate device memory
            device_mem = cuda.mem_alloc(size * np.dtype(dtype).itemsize)
            bindings.append(int(device_mem))
        
        # Warmup
        for _ in range(10):
            context.execute_v2(bindings)
        
        # Benchmark
        import time
        cuda.Context.synchronize()
        start = time.time()
        
        for _ in range(iterations):
            context.execute_v2(bindings)
        
        cuda.Context.synchronize()
        end = time.time()
        
        avg_time_ms = (end - start) * 1000 / iterations
        throughput = 1000 / avg_time_ms
        
        print(f"Benchmark results:")
        print(f"  Average latency: {avg_time_ms:.2f} ms")
        print(f"  Throughput: {throughput:.2f} inferences/sec")
        
        return True
        
    except ImportError:
        print("PyCUDA not installed, skipping benchmark")
        return False
    except Exception as e:
        print(f"Benchmark error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine from QDQ ONNX model",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--onnx", required=True, help="Input QDQ ONNX model path")
    parser.add_argument("--engine", required=True, help="Output TensorRT engine path")
    parser.add_argument("--workspace", type=int, default=4096, help="Workspace size in MB (default: 4096)")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--enable-fallback", action="store_true", help="Enable fallback strategies on failure")
    parser.add_argument("--timing-cache", help="Path to timing cache file")
    parser.add_argument("--validate", action="store_true", help="Validate engine after build")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark engine performance")
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.onnx):
        print(f"Error: Input file not found: {args.onnx}")
        return 1
    
    # Create builder
    builder = QDQEngineBuilder(args.onnx, verbose=args.verbose)
    
    # Build engine
    engine = builder.build_engine(
        workspace_mb=args.workspace,
        enable_fp16=args.fp16,
        timing_cache_path=args.timing_cache,
        enable_fallback=args.enable_fallback
    )
    
    if engine is None:
        print("\nEngine build failed!")
        print("\nTroubleshooting suggestions:")
        print("1. Try enabling FP16 fallback: --fp16")
        print("2. Increase workspace: --workspace 8192")
        print("3. Enable fallback strategies: --enable-fallback")
        print("4. Use timing cache: --timing-cache cache.bin")
        print("5. Fix model with: python ../../tools/qdq_model_fixer.py --input model.onnx --output model_fixed.onnx --all")
        return 1
    
    # Save engine
    if not builder.save_engine(engine, args.engine):
        return 1
    
    print("\n✓ Engine built successfully!")
    
    # Validate if requested
    if args.validate:
        if not validate_engine(args.engine, args.onnx):
            print("Warning: Engine validation failed")
    
    # Benchmark if requested
    if args.benchmark:
        benchmark_engine(args.engine)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
