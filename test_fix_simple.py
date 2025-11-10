#!/usr/bin/env python3
"""
Test script to verify the fix for GitHub Issue #4161
This script tests that the list comprehension produces the correct column names
without requiring pandas or other dependencies.
"""

# Reproduce the layer_attributes structure from df_preprocessing.py
layer_attributes = {
    'Convolution': {
        'subtype': 'subtype',
        'Groups': 'attr.groups',
        'OutMaps': 'attr.out_maps',
        'Stride': 'attr.stride',
        'Kernel': 'attr.kernel',
        'HasBias': 'attr.has_bias',
        'Activation': 'attr.activation',
        'HasReLU': 'attr.has_relu',
        'PaddingMode': None,
        'PrePadding': None,
        'PostPadding': None,
        'Dilation': 'attr.dilation',
        'AllowSparse': None,
        'Weights': 'Weights',
        'Bias': None,
        'Dimensions': None,
        'ConvolutionTacticIndex': None,
        'Operations': 'attr.operations',
        'NbOperations': 'attr.n_operations',
    },

    'PointWiseV2': {
        'Operations': 'attr.operations',
        'NbOperations': 'attr.n_operations',
        'NbInputArgs': 'attr.n_input_args',
        'InputArgs': None,
        'NbOutputVars': None,
        'OutputVars': None,
        'NbLiterals': None,
        'Literals': None,
        'NbParams':  None,
        'Params': None,
    },

    'PointWise': {
        'Instructions': 'attr.operations',
        'NbInstructions': 'attr.n_operations',
        'NbInputs': 'attr.n_input_args',
        'InputArgs': None,
        'NbOutputVars': None,
        'OutputVars': None,
        'NbLiterals': None,
        'Literals': None,
        'NbParams':  None,
        'Params': None,
    },
    'Reformat': {
        'Origin': 'attr.origin',
    },

    'Pooling': {
        'PoolingType': 'attr.pooling_type',
        'WindowSize': 'attr.window_size',
        'AverageCountExcludesPadding': None,
        'PaddingMode': 'attr.padding_mode',
        'Stride': 'attr.stride',
        'PrePadding': None,
        'PostPadding': None,
        'BlendFactor': None,
    },

    'Scale': {
        'Mode': 'attr.mode',
        'Shift': 'attr.shift',
        'Scale': 'attr.scale',
        'Power': 'attr.power',
        'Activation': 'attr.activation',
        'ChannelAxis': 'attr.ch_axis',
    },

    'Shuffle': {
        'FirstTranspose': 'attr.first_transpose',
        'SecondTranspose': 'attr.second_transpose',
        'Reshape': 'attr.reshape',
        'ZeroIsPlaceholder': None,
        'ParameterSubType': None,
    },

    'Resize': {
        'ResizeMode': 'attr.mode',
        'ResizeScales': 'attr.scales',
        'NNRounding': 'attr.scale',
        'Start': None,
        'CoordTransform': None,
        'ResizeSelector': None,
    },

    'Slice': {
        'Start': 'attr.start',
        'Stride': 'attr.stride',
        'Size': 'attr.size',
        'Mode': 'attr.mode',
        'negativeInfinityPadding': None,
    },

    'Common': {
        'ParameterType': None,
        'weights': None,
        'dimensions': None,
        'TacticValue': None,
    },
}

print("="*80)
print("Testing the BUGGY list comprehension (original code):")
print("="*80)

# This is the BUGGY version from the original code
buggy_columns = set([col for col_list in layer_attributes.keys() for col in col_list])
print(f"\nBuggy result (iterating over string characters):")
print(f"Columns: {sorted(buggy_columns)}")
print(f"Total: {len(buggy_columns)} items")
print(f"\nThis is WRONG - it's iterating over individual characters!")

print("\n" + "="*80)
print("Testing the FIXED list comprehension (corrected code):")
print("="*80)

# This is the FIXED version
fixed_columns = set([col for col_dict in layer_attributes.values() for col in col_dict.keys()])
print(f"\nFixed result (iterating over dictionary keys):")
print(f"Columns: {sorted(fixed_columns)}")
print(f"Total: {len(fixed_columns)} items")

print("\n" + "="*80)
print("VERIFICATION:")
print("="*80)

# Check if buggy version has single characters (the bug)
has_single_chars_buggy = any(len(col) == 1 for col in buggy_columns)
if has_single_chars_buggy:
    print("✓ Confirmed: Buggy version produces single character columns")
else:
    print("❌ Unexpected: Buggy version didn't produce single characters")

# Check if fixed version has NO single characters
has_single_chars_fixed = any(len(col) == 1 for col in fixed_columns)
if not has_single_chars_fixed:
    print("✓ PASSED: Fixed version has no single character columns")
else:
    print("❌ FAILED: Fixed version still has single character columns")
    exit(1)

# Check if we have reasonable column names
if len(fixed_columns) > 20:
    print(f"✓ PASSED: Found {len(fixed_columns)} columns (expected > 20)")
else:
    print(f"❌ FAILED: Only found {len(fixed_columns)} columns (expected > 20)")
    exit(1)

# Check for some expected columns
sample_expected = ['Groups', 'OutMaps', 'Stride', 'Kernel', 'Operations', 'Origin', 
                   'PoolingType', 'Mode', 'Activation', 'Instructions']
found_expected = [col for col in sample_expected if col in fixed_columns]
if len(found_expected) == len(sample_expected):
    print(f"✓ PASSED: All sample expected columns found")
    print(f"  Expected: {sample_expected}")
else:
    missing = [col for col in sample_expected if col not in fixed_columns]
    print(f"❌ FAILED: Missing expected columns: {missing}")
    exit(1)

# Verify the buggy version is different from fixed
if buggy_columns != fixed_columns:
    print("✓ PASSED: Fixed version produces different (correct) results")
else:
    print("❌ FAILED: Fixed version produces same results as buggy version")
    exit(1)

print("\n" + "="*80)
print("✓ ALL TESTS PASSED - Fix is working correctly!")
print("="*80)
print("\nThe fix changes:")
print("  FROM: columns = set([col for col_list in layer_attributes.keys() for col in col_list])")
print("  TO:   columns = set([col for col_dict in layer_attributes.values() for col in col_dict.keys()])")
