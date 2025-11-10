#!/usr/bin/env python3
"""
Test script to verify the fix for GitHub Issue #4161
This script tests that the list comprehension in clean_df produces the correct column names.
"""

import sys
sys.path.insert(0, '/vercel/sandbox/tools/experimental/trt-engine-explorer')

from trex.df_preprocessing import layer_attributes

# Test the fixed list comprehension
columns = set([col for col_dict in layer_attributes.values() for col in col_dict.keys()])

print("Columns extracted from layer_attributes:")
print(sorted(columns))
print(f"\nTotal number of unique columns: {len(columns)}")

# Expected columns based on the issue description
expected_columns = [
    'subtype', 'Groups', 'OutMaps', 'Stride', 'Kernel', 'HasBias', 'Activation', 
    'HasReLU', 'PaddingMode', 'PrePadding', 'PostPadding', 'Dilation', 'AllowSparse', 
    'Weights', 'Bias', 'Dimensions', 'ConvolutionTacticIndex', 'Operations', 
    'NbOperations', 'NbInputArgs', 'InputArgs', 'NbOutputVars', 'OutputVars', 
    'NbLiterals', 'Literals', 'NbParams', 'Params', 'Instructions', 'NbInstructions', 
    'NbInputs', 'Origin', 'PoolingType', 'WindowSize', 'AverageCountExcludesPadding', 
    'BlendFactor', 'Mode', 'Shift', 'Scale', 'Power', 'ChannelAxis', 'FirstTranspose', 
    'SecondTranspose', 'Reshape', 'ZeroIsPlaceholder', 'ParameterSubType', 'ResizeMode', 
    'ResizeScales', 'NNRounding', 'Start', 'CoordTransform', 'ResizeSelector', 'Size', 
    'negativeInfinityPadding', 'ParameterType', 'weights', 'dimensions', 'TacticValue'
]

print("\n" + "="*80)
print("VERIFICATION:")
print("="*80)

# Check if we got proper column names (not individual characters)
has_single_chars = any(len(col) == 1 for col in columns)
if has_single_chars:
    print("❌ FAILED: Found single character columns (bug still present)")
    print(f"   Single character columns: {sorted([col for col in columns if len(col) == 1])}")
    sys.exit(1)
else:
    print("✓ PASSED: No single character columns found")

# Check if we have reasonable column names
if len(columns) > 20:  # Should have many attribute names
    print(f"✓ PASSED: Found {len(columns)} columns (expected > 20)")
else:
    print(f"❌ FAILED: Only found {len(columns)} columns (expected > 20)")
    sys.exit(1)

# Check for some expected columns
sample_expected = ['Groups', 'OutMaps', 'Stride', 'Kernel', 'Operations', 'Origin']
found_expected = [col for col in sample_expected if col in columns]
if len(found_expected) == len(sample_expected):
    print(f"✓ PASSED: All sample expected columns found: {sample_expected}")
else:
    missing = [col for col in sample_expected if col not in columns]
    print(f"❌ FAILED: Missing expected columns: {missing}")
    sys.exit(1)

print("\n" + "="*80)
print("✓ ALL TESTS PASSED - Fix is working correctly!")
print("="*80)
