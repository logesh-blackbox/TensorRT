#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
QDQ Model Builder Sample

This sample demonstrates how to build TensorRT engines from QDQ ONNX models
with proper error handling and fallback strategies to address optimizer errors
like "Error[2]: [optimizer.cpp::match::959]".

This addresses GitHub Issue #4600 and similar optimizer failures.
"""

import argparse
import sys
import os
from typing import Optional, Tuple
import logging

try:
    import tensorrt as trt
    import numpy as np
except ImportError as e:
    print(f"Error: TensorRT Python package not found: {e}")
    print("Please install: pip install tensorrt")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


class QDQEngineBuilder:
    """
    Builder for QDQ ONNX models with automatic fallback strategies
    """
    
    def __init__(self, onnx_path: str, verbose: bool = False):
        """
        Initialize the builder
        
        Args:
            onnx_path: Path to the ONNX model
            verbose: Enable verbose logging
        """
        self.onnx_path = onnx_path
        self.verbose = verbose
        
        # Create logger
        log_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
        self.logger = trt.Logger(log_level)
        
        # Initialize builder components
        self.builder = None
        self.network = None
        self.parser = None
        self.config = None
        
    def _create_builder_and_network(self) -> bool:
        """
        Create builder and network
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.builder = trt.Builder(self.logger)
            
            # Create network with explicit batch
            network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            self.network = self.builder.create_network(network_flags)
            
            # Create ONNX parser
            self.parser = trt.OnnxParser(self.network, self.logger)
            
            return True
        except Exception as e:
            logger.error(f"Failed to create builder: {e}")
            return False
    
    def _parse_onnx_model(self) -> bool:
        """
        Parse the ONNX model
        
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Parsing ONNX model: {self.onnx_path}")
        
        try:
            with open(self.onnx_path, 'rb') as f:
                model_data = f.read()
            
            if not self.parser.parse(model_data):
                logger.error("Failed to parse ONNX model")
                for i in range(self.parser.num_errors):
                    error = self.parser.get_error(i)
                    logger.error(f"  Parser error {i}: {error}")
                return False
            
            logger.info(f"Successfully parsed ONNX model")
            logger.info(f"  Network inputs: {self.network.num_inputs}")
            logger.info(f"  Network outputs: {self.network.num_outputs}")
            logger.info(f"  Network layers: {self.network.num_layers}")
            
            return True
        except Exception as e:
            logger.error(f"Exception during parsing: {e}")
            return False
    
    def _create_config(self, workspace_mb: int = 4096) -> trt.IBuilderConfig:
        """
        Create builder configuration
        
        Args:
            workspace_mb: Workspace size in MB
            
        Returns:
            Builder configuration
        """
        config = self.builder.create_builder_config()
        
        # Set workspace size
        workspace_bytes = workspace_mb * (1 << 20)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        logger.info(f"Setting workspace size: {workspace_mb} MB")
        
        return config
    
    def _build_strategy_1(self, workspace_mb: int, timing_cache_path: Optional[str] = None) -> Optional[bytes]:
        """
        Strategy 1: Standard INT8 + FP16 build
        
        Args:
            workspace_mb: Workspace size in MB
            timing_cache_path: Path to timing cache file
            
        Returns:
            Serialized engine or None if failed
        """
        logger.info("Building engine with INT8 + FP16 (Strategy 1)")
        
        config = self._create_config(workspace_mb)
        
        # Enable INT8 and FP16
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("Enabling INT8 and FP16 modes")
        
        # Set optimization level
        config.builder_optimization_level = 5
        
        # Load timing cache if provided
        if timing_cache_path and os.path.exists(timing_cache_path):
            logger.info(f"Loading timing cache: {timing_cache_path}")
            try:
                with open(timing_cache_path, 'rb') as f:
                    cache_data = f.read()
                cache = config.create_timing_cache(cache_data)
                config.set_timing_cache(cache, ignore_mismatch=False)
            except Exception as e:
                logger.warning(f"Failed to load timing cache: {e}")
        
        # Build engine
        try:
            logger.info("Building serialized network...")
            serialized_engine = self.builder.build_serialized_network(self.network, config)
            
            # Save timing cache if path provided
            if timing_cache_path and serialized_engine:
                try:
                    cache = config.get_timing_cache()
                    with open(timing_cache_path, 'wb') as f:
                        f.write(cache.serialize())
                    logger.info(f"Saved timing cache: {timing_cache_path}")
                except Exception as e:
                    logger.warning(f"Failed to save timing cache: {e}")
            
            return serialized_engine
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return None
    
    def _build_strategy_2(self, workspace_mb: int) -> Optional[bytes]:
        """
        Strategy 2: INT8 + FP16 with relaxed precision constraints
        
        Args:
            workspace_mb: Workspace size in MB
            
        Returns:
            Serialized engine or None if failed
        """
        logger.info("Building engine with relaxed precision constraints (Strategy 2)")
        
        config = self._create_config(workspace_mb)
        
        # Enable INT8 and FP16
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        
        # Relax precision constraints
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        logger.info("Enabling OBEY_PRECISION_CONSTRAINTS flag")
        
        # Increase optimization level
        config.builder_optimization_level = 5
        
        try:
            logger.info("Building serialized network...")
            return self.builder.build_serialized_network(self.network, config)
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return None
    
    def _build_strategy_3(self, workspace_mb: int) -> Optional[bytes]:
        """
        Strategy 3: FP16 only (fallback from INT8)
        
        Args:
            workspace_mb: Workspace size in MB
            
        Returns:
            Serialized engine or None if failed
        """
        logger.info("Building engine with FP16 only (Strategy 3)")
        
        config = self._create_config(workspace_mb)
        
        # Enable only FP16
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("Enabling FP16 mode only (INT8 disabled)")
        
        # Set optimization level
        config.builder_optimization_level = 5
        
        try:
            logger.info("Building serialized network...")
            return self.builder.build_serialized_network(self.network, config)
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return None
    
    def _build_strategy_4(self, workspace_mb: int) -> Optional[bytes]:
        """
        Strategy 4: INT8 + FP16 with limited tactic sources
        
        Args:
            workspace_mb: Workspace size in MB
            
        Returns:
            Serialized engine or None if failed
        """
        logger.info("Building engine with limited tactic sources (Strategy 4)")
        
        config = self._create_config(workspace_mb * 2)  # Double workspace
        
        # Enable INT8 and FP16
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        
        # Limit tactic sources (exclude potentially problematic ones)
        tactic_sources = (
            1 << int(trt.TacticSource.CUBLAS) |
            1 << int(trt.TacticSource.CUBLAS_LT)
        )
        config.set_tactic_sources(tactic_sources)
        logger.info("Using limited tactic sources (CUBLAS, CUBLAS_LT)")
        
        # Increase optimization level
        config.builder_optimization_level = 5
        
        try:
            logger.info("Building serialized network...")
            return self.builder.build_serialized_network(self.network, config)
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return None
    
    def _build_strategy_5(self, workspace_mb: int) -> Optional[bytes]:
        """
        Strategy 5: FP32 fallback (last resort)
        
        Args:
            workspace_mb: Workspace size in MB
            
        Returns:
            Serialized engine or None if failed
        """
        logger.info("Building engine with FP32 (Strategy 5 - last resort)")
        
        config = self._create_config(workspace_mb)
        
        # No precision flags - use FP32
        logger.info("Using FP32 precision")
        
        try:
            logger.info("Building serialized network...")
            return self.builder.build_serialized_network(self.network, config)
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return None
    
    def build(
        self, 
        workspace_mb: int = 4096,
        timing_cache_path: Optional[str] = None,
        force_fp16_fallback: bool = False
    ) -> Optional[bytes]:
        """
        Build the engine with automatic fallback strategies
        
        Args:
            workspace_mb: Workspace size in MB
            timing_cache_path: Path to timing cache file
            force_fp16_fallback: Skip INT8 and use FP16 directly
            
        Returns:
            Serialized engine or None if all strategies failed
        """
        # Create builder and network
        if not self._create_builder_and_network():
            return None
        
        # Parse ONNX model
        if not self._parse_onnx_model():
            return None
        
        # Define build strategies
        if force_fp16_fallback:
            strategies = [
                ("FP16 only (forced)", lambda: self._build_strategy_3(workspace_mb)),
            ]
        else:
            strategies = [
                ("INT8 + FP16", lambda: self._build_strategy_1(workspace_mb, timing_cache_path)),
                ("INT8 + FP16 with relaxed constraints", lambda: self._build_strategy_2(workspace_mb)),
                ("FP16 only", lambda: self._build_strategy_3(workspace_mb)),
                ("INT8 + FP16 with limited tactics", lambda: self._build_strategy_4(workspace_mb)),
                ("FP32 fallback", lambda: self._build_strategy_5(workspace_mb)),
            ]
        
        # Try each strategy
        for i, (strategy_name, strategy_func) in enumerate(strategies, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Attempting strategy {i}/{len(strategies)}: {strategy_name}")
            logger.info(f"{'='*60}")
            
            serialized_engine = strategy_func()
            
            if serialized_engine is not None:
                logger.info(f"✓ Engine built successfully with strategy {i}")
                return serialized_engine
            else:
                logger.warning(f"✗ Strategy {i} failed, trying next strategy...")
        
        logger.error("All build strategies failed")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine from QDQ ONNX model with fallback strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python3 qdq_model_builder.py --onnx model.onnx --engine model.engine
  
  # With verbose logging
  python3 qdq_model_builder.py --onnx model.onnx --engine model.engine --verbose
  
  # With timing cache
  python3 qdq_model_builder.py --onnx model.onnx --engine model.engine \\
      --timing-cache timing.cache
  
  # Force FP16 fallback
  python3 qdq_model_builder.py --onnx model.onnx --engine model.engine \\
      --fp16-fallback
        """
    )
    
    parser.add_argument("--onnx", required=True, help="Input ONNX model path")
    parser.add_argument("--engine", required=True, help="Output engine path")
    parser.add_argument("--workspace", type=int, default=4096,
                       help="Workspace size in MB (default: 4096)")
    parser.add_argument("--timing-cache", help="Path to timing cache file")
    parser.add_argument("--fp16-fallback", action="store_true",
                       help="Skip INT8 and use FP16 directly")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.onnx):
        logger.error(f"Input ONNX file not found: {args.onnx}")
        return 1
    
    # Create builder
    logger.info(f"Loading ONNX model: {args.onnx}")
    builder = QDQEngineBuilder(args.onnx, verbose=args.verbose)
    
    # Build engine
    serialized_engine = builder.build(
        workspace_mb=args.workspace,
        timing_cache_path=args.timing_cache,
        force_fp16_fallback=args.fp16_fallback
    )
    
    if serialized_engine is None:
        logger.error("Failed to build engine")
        logger.info("\nTroubleshooting tips:")
        logger.info("1. Try simplifying your model with the QDQ optimizer:")
        logger.info("   python3 tools/qdq_model_optimizer.py --input model.onnx --output model_opt.onnx --all")
        logger.info("2. Increase workspace size: --workspace 8192")
        logger.info("3. Use FP16 fallback: --fp16-fallback")
        logger.info("4. Check the troubleshooting guide: documents/troubleshooting_qdq_optimizer_errors.md")
        return 1
    
    # Save engine
    logger.info(f"\nSaving engine to: {args.engine}")
    try:
        with open(args.engine, 'wb') as f:
            f.write(serialized_engine)
        
        engine_size_mb = len(serialized_engine) / (1 << 20)
        logger.info(f"✓ Engine saved successfully")
        logger.info(f"  Engine size: {engine_size_mb:.1f} MB")
        
        return 0
    except Exception as e:
        logger.error(f"Failed to save engine: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
