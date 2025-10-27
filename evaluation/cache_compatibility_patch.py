"""
Backward compatibility patch for DynamicCache API changes in transformers 4.54+

This patch adds the get_usable_length method back to DynamicCache for compatibility
with models that were written for older versions of transformers (< 4.54).

In transformers 4.54+, get_usable_length(seq_length) was renamed to get_seq_length().
"""
from transformers.cache_utils import DynamicCache


def patch_dynamic_cache_api():
    """
    Add get_usable_length method to DynamicCache for backward compatibility.
    
    This allows models written for transformers < 4.54 to work with transformers 4.54+.
    """
    if not hasattr(DynamicCache, 'get_usable_length'):
        def get_usable_length(self, seq_length=None, layer_idx=None):
            """
            Backward compatibility wrapper for get_seq_length.
            
            In transformers 4.54+, get_usable_length(seq_length, layer_idx) was 
            renamed to get_seq_length() with no arguments.
            
            Old API: get_usable_length(seq_length, layer_idx)
            New API: get_seq_length()
            
            Args:
                seq_length: Ignored (kept for API compatibility)
                layer_idx: Ignored (kept for API compatibility)
            
            Returns:
                int: Current sequence length in the cache
            """
            # New transformers uses get_seq_length() with no arguments
            return self.get_seq_length()
        
        DynamicCache.get_usable_length = get_usable_length
        print("✅ [Cache Compatibility Patch] Added get_usable_length to DynamicCache")
        print("   This fixes compatibility with DeepSeek and other models using transformers < 4.54 API")
    else:
        print("ℹ️  [Cache Compatibility Patch] DynamicCache already has get_usable_length, no patch needed")


# Auto-apply patch when module is imported
patch_dynamic_cache_api()



"""
This patch adds the get_usable_length method back to DynamicCache for compatibility
with models that were written for older versions of transformers (< 4.54).

In transformers 4.54+, get_usable_length(seq_length) was renamed to get_seq_length().
"""
from transformers.cache_utils import DynamicCache


def patch_dynamic_cache_api():
    """
    Add get_usable_length method to DynamicCache for backward compatibility.
    
    This allows models written for transformers < 4.54 to work with transformers 4.54+.
    """
    if not hasattr(DynamicCache, 'get_usable_length'):
        def get_usable_length(self, seq_length=None, layer_idx=None):
            """
            Backward compatibility wrapper for get_seq_length.
            
            In transformers 4.54+, get_usable_length(seq_length, layer_idx) was 
            renamed to get_seq_length() with no arguments.
            
            Old API: get_usable_length(seq_length, layer_idx)
            New API: get_seq_length()
            
            Args:
                seq_length: Ignored (kept for API compatibility)
                layer_idx: Ignored (kept for API compatibility)
            
            Returns:
                int: Current sequence length in the cache
            """
            # New transformers uses get_seq_length() with no arguments
            return self.get_seq_length()
        
        DynamicCache.get_usable_length = get_usable_length
        print("✅ [Cache Compatibility Patch] Added get_usable_length to DynamicCache")
        print("   This fixes compatibility with DeepSeek and other models using transformers < 4.54 API")
    else:
        print("ℹ️  [Cache Compatibility Patch] DynamicCache already has get_usable_length, no patch needed")


# Auto-apply patch when module is imported
patch_dynamic_cache_api()




